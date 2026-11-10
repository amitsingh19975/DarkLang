//! `affine` for MLIR: a loop's bounds are maps with the operands they apply to. A constant bound is the map `() -> (N)`, and a bound that is
//! a value is the identity on one dimension, `(d0) -> (d0)` (a symbol is a valid dimension too, so it needs no telling apart).

use crate::parser::{
    dialects::affine::AffineStore,
    ir::{
        context::Context,
        ids::OpId,
        mlir::{MlirAttr, MlirAttrs},
        module::Module,
    },
};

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
    let bound = |attrs: &mut MlirAttrs, key: &str| -> Result<(MlirAttr, i32), String> {
        Ok(match attrs.take(key) {
            Some(value) => {
                let n = value
                    .as_int(ctx, module)
                    .ok_or_else(|| format!("`{key}` is not an integer"))?;
                let map = store
                    .make_map(0, 0, [store.constant(n)])
                    .map_err(|e| format!("{e:?}"))?;
                (MlirAttr::AffineMap(map), 0)
            }
            None => (MlirAttr::AffineMap(store.identity_map(1)), 1),
        })
    };
    let (lower, lower_operands) = bound(attrs, "lower_bound")?;
    let (upper, upper_operands) = bound(attrs, "upper_bound")?;
    attrs.set("lowerBoundMap", lower);
    attrs.set("upperBoundMap", upper);
    attrs.set(
        "operandSegmentSizes",
        MlirAttr::DenseI32(vec![
            lower_operands,
            upper_operands,
            (module.op(op).operands.len() as i32) - lower_operands - upper_operands,
        ]),
    );
    Ok(())
}

/// `affine.parallel`: the bounds of each induction variable are one expression of a map (a number, or a dimension that is the next operand), the steps and the
/// reductions are arrays of integers (the reductions as MLIR numbers the kinds of an atomic update).
fn parallel(ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) -> Result<(), String> {
    use crate::parser::ir::{attr::AttrValue, types::Type};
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
