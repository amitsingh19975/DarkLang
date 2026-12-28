//! `affine` for MLIR: a loop's bounds are maps with the operands they apply to. A constant bound is the map `() -> (N)`, and a bound that is
//! a value is the identity on one dimension, `(d0) -> (d0)` (a symbol is a valid dimension too, so it needs no telling apart). A bound that
//! an `affine.min` (above) or `affine.max` (below) makes is that op's map over its operands: MLIR takes its result as neither.

use crate::parser::{
    dialects::affine::{AffineMapId, AffineStore},
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::ids::DialectPayload,
        ids::{OpId, ValueId},
        mlir::{MlirAttr, MlirAttrs},
        module::Module,
        value::ValueDef,
    },
};

/// One bound of an `affine.for`: the map of the `affine.min`/`affine.max` that makes it, if one does, and what it applies to.
struct LoopBound {
    map: Option<AffineMapId>,
    operands: Vec<ValueId>,
}

/// The map and operands of the op that makes `value`, if that is a `named` op.
fn extremum(ctx: &Context, module: &Module, value: ValueId, named: &str) -> Option<(AffineMapId, Vec<ValueId>)> {
    let ValueDef::OpResult { op } = module.value(value).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != named {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let key = module.attr_key("map");
    let (_, map) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Dialect { payload, .. } = ctx.get_attr(*map)? else {
        return None;
    };
    let payload: DialectPayload = *payload;
    Some((AffineMapId::new(payload.to_u32s().1 as i32), module.op(op).operands.iter().map(|u| u.value).collect()))
}

/// The lower and upper bound of the `affine.for` `op`, and what it carries.
fn loop_operands(ctx: &Context, module: &Module, op: OpId) -> (LoopBound, LoopBound, Vec<ValueId>) {
    let mut operands = module.op(op).operands.iter().map(|u| u.value);
    let constant = |key: &str| {
        matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == module.attr_key(key)))
    };
    let mut bound = |key: &str, named: &str| {
        let value = if constant(key) { None } else { operands.next() };
        match value.map(|v| (v, extremum(ctx, module, v, named))) {
            Some((_, Some((map, applied)))) => LoopBound { map: Some(map), operands: applied },
            Some((v, None)) => LoopBound { map: None, operands: vec![v] },
            None => LoopBound { map: None, operands: Vec::new() },
        }
    };
    let lower = bound("lower_bound", "affine.max");
    let upper = bound("upper_bound", "affine.min");
    let carried = operands.collect();
    (lower, upper, carried)
}

/// Whether MLIR takes `value` as a dimension of an affine op: an argument or a value of the function's own body, an induction
/// variable of an affine loop, a constant, or an `affine.apply` of such. DIL takes any `index`.
fn dimension(module: &Module, value: ValueId) -> bool {
    let owner = |block| module.region(module.block(block).parent).parent;
    let named = |op: OpId| module.get_string(module.op(op).name);
    match module.value(value).def {
        ValueDef::BlockArg { block, index } => match named(owner(block)) {
            "func.func" | "affine.parallel" => true,
            // (not what an `affine.for` carries, which follows its induction variable)
            "affine.for" => index == 0,
            _ => false,
        },
        ValueDef::OpResult { op } => match named(op) {
            "arith.constant" => true,
            "affine.apply" => module.op(op).operands.iter().all(|u| dimension(module, u.value)),
            _ => {
                let block = module.op(op).parent;
                block.is_valid() && named(owner(block)) == "func.func"
            }
        },
        ValueDef::FuncParam { .. } => true,
        ValueDef::Undefined => false,
    }
}

/// Whether `op` has an index or a bound MLIR would reject, so that it is lowered to `scf` and `memref` first. Inlining can put a
/// value inside a region that was an argument before.
pub(super) fn needs_lowering(ctx: &Context, module: &Module, op: OpId) -> bool {
    let operands = || module.op(op).operands.iter().map(|u| u.value);
    let rejected = |values: Vec<ValueId>| values.into_iter().any(|v| !dimension(module, v));
    match module.get_string(module.op(op).name) {
        "affine.for" => {
            let (lower, upper, _) = loop_operands(ctx, module, op);
            rejected([lower.operands, upper.operands].concat())
        }
        "affine.load" | "affine.vector_load" => rejected(operands().skip(1).collect()),
        "affine.store" | "affine.vector_store" => rejected(operands().skip(2).collect()),
        "affine.apply" | "affine.if" => rejected(operands().collect()),
        _ => false,
    }
}

/// The operands MLIR gets for `op`, when they are not the ones the op has.
pub(super) fn operands(ctx: &Context, module: &Module, op: OpId) -> Option<Vec<ValueId>> {
    if module.get_string(module.op(op).name) != "affine.for" {
        return None;
    }
    let (lower, upper, carried) = loop_operands(ctx, module, op);
    (lower.map.is_some() || upper.map.is_some()).then(|| [lower.operands, upper.operands, carried].concat())
}

pub(super) fn attrs(
    ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    if module.get_string(module.op(op).name) == "affine.parallel" {
        return parallel(ctx, module, op, attrs);
    }
    if module.get_string(module.op(op).name) != "affine.for" {
        return Ok(());
    }
    let store = ctx.extension::<AffineStore>();
    let (lower, upper, carried) = loop_operands(ctx, module, op);
    for (key, map_key, bound) in [("lower_bound", "lowerBoundMap", &lower), ("upper_bound", "upperBoundMap", &upper)] {
        let map = match (attrs.take(key), bound.map) {
            (Some(value), _) => {
                let n = value
                    .as_int(ctx, module)
                    .ok_or_else(|| format!("`{key}` is not an integer"))?;
                store
                    .make_map(0, 0, [store.constant(n)])
                    .map_err(|e| format!("{e:?}"))?
            }
            (None, Some(own)) => own,
            (None, None) => store.identity_map(1),
        };
        attrs.set(map_key, MlirAttr::AffineMap(map));
    }
    attrs.set(
        "operandSegmentSizes",
        MlirAttr::DenseI32(vec![lower.operands.len() as i32, upper.operands.len() as i32, carried.len() as i32]),
    );
    Ok(())
}

/// `affine.parallel`: the bounds of each induction variable are one expression of a map (a number, or a dimension that is the next operand), the steps and the
/// reductions are arrays of integers (the reductions as MLIR numbers the kinds of an atomic update).
fn parallel(ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) -> Result<(), String> {
    use crate::parser::ir::types::Type;
    let store = ctx.extension::<AffineStore>();
    let i64t = ctx.intern_type(Type::Integer(64));
    let data = module.op(op);
    let own = |key: &str| -> Option<Vec<AttrValue>> {
        let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else {
            return None;
        };
        let key = module.attr_key(key);
        let (_, value) = items.iter().find(|(k, _)| *k == key)?;
        match ctx.get_attr(*value)? {
            AttrValue::List(items, _) => Some(items.clone()),
            _ => None,
        }
    };
    let number = |v: &AttrValue| match v {
        AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
        _ => None,
    };
    for (key, map_key, groups_key) in [
        ("lower_bounds", "lowerBoundsMap", "lowerBoundsGroups"),
        ("upper_bounds", "upperBoundsMap", "upperBoundsGroups"),
    ] {
        let entries = own(key).ok_or_else(|| format!("no `{key}`"))?;
        let mut dims = 0;
        let exprs: Vec<_> = entries
            .iter()
            .map(|e| match number(e) {
                Some(n) => store.constant(n),
                None => {
                    dims += 1;
                    store.dim(dims - 1)
                }
            })
            .collect();
        let map = store
            .make_map(dims, 0, exprs)
            .map_err(|e| format!("{e:?}"))?;
        attrs.set(map_key, MlirAttr::AffineMap(map));
        // (the groups are an elements attribute of `i32`, one group of one expression for each variable)
        let i32t = ctx.intern_type(Type::Integer(32));
        attrs.set(groups_key, MlirAttr::DenseInts(vec![1; entries.len()], i32t));
    }
    let steps = own("steps").ok_or("no steps")?;
    attrs.set(
        "steps",
        MlirAttr::Array(
            steps
                .iter()
                .map(|s| MlirAttr::Int(number(s).unwrap_or(1), Some(i64t)))
                .collect(),
        ),
    );
    let kinds = [
        "addf", "addi", "assign", "maximumf", "maxs", "maxu", "minimumf", "mins", "minu", "mulf",
        "muli", "ori", "andi", "maxnumf", "minnumf",
    ];
    let reductions = own("reductions").unwrap_or_default();
    let codes = reductions
        .iter()
        .map(|r| {
            let name = match r {
                AttrValue::Str(s, _) => module.get_string(*s).to_owned(),
                AttrValue::Id(id, _) => module.get_ident(*id).to_owned(),
                _ => return Err("a reduction that is not a name".to_owned()),
            };
            kinds
                .iter()
                .position(|k| *k == name)
                .map(|c| MlirAttr::Int(c as i64, Some(i64t)))
                .ok_or_else(|| format!("MLIR has no reduction `{name}`"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    attrs.set("reductions", MlirAttr::Array(codes));
    Ok(())
}
