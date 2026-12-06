//! `vector` for MLIR. The attributes MLIR wants where the IR has plain lists and names: the constant positions of `extract` and `insert` are
//! `static_position`, the permutation of a `transpose` and the mask of a `shuffle` are integer arrays, a `reduction` or `contract` has a combining kind
//! and a `contract` iterator types that are attributes of the `vector` dialect, and a transfer has its operand segment sizes and (when the IR does not
//! say) the minor identity as its permutation map. `splat` is `broadcast` of a scalar there.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    if matches!(
        module.get_string(module.op(op).name),
        "vector.extract" | "vector.insert"
    ) {
        if let Some(position) = attrs.take("position") {
            let ints = position
                .as_ints(ctx, module)
                .ok_or("the position is not a list of integers")?;
            attrs.set("static_position", MlirAttr::DenseI64(ints));
        }
    }
    match module.get_string(module.op(op).name) {
        "vector.transpose" => {
            if let Some(p) = attrs.take("permutation") {
                attrs.set(
                    "permutation",
                    MlirAttr::DenseI64(
                        p.as_ints(ctx, module)
                            .ok_or("the permutation is not a list of integers")?,
                    ),
                );
            }
        }
        "vector.constant_mask" => {
            if let Some(m) = attrs.take("mask_dim_sizes") {
                attrs.set("mask_dim_sizes", MlirAttr::DenseI64(m.as_ints(ctx, module).ok_or("the sizes are not a list of integers")?));
            }
        }
        "vector.multi_reduction" => {
            let kind = attrs.take("kind").and_then(|k| k.as_str(module)).ok_or("a reduction names its kind")?;
            attrs.set("kind", MlirAttr::VectorKind(kind.to_owned()));
            if let Some(d) = attrs.take("reduction_dims") {
                attrs.set("reduction_dims", MlirAttr::DenseI64(d.as_ints(ctx, module).ok_or("the dimensions are not a list of integers")?));
            }
        }
        "vector.scan" => {
            let kind = attrs.take("kind").and_then(|k| k.as_str(module)).ok_or("a scan names its kind")?;
            attrs.set("kind", MlirAttr::VectorKind(kind.to_owned()));
        }
        "vector.shuffle" => {
            if let Some(m) = attrs.take("mask") {
                attrs.set(
                    "mask",
                    MlirAttr::DenseI64(
                        m.as_ints(ctx, module)
                            .ok_or("the mask is not a list of integers")?,
                    ),
                );
            }
        }
        "vector.reduction" => {
            let kind = attrs
                .take("kind")
                .and_then(|k| k.as_str(module))
                .ok_or("a reduction names its kind")?;
            attrs.set("kind", MlirAttr::VectorKind(kind.to_owned()));
        }
        "vector.contract" => {
            if let Some(kind) = attrs.take("kind").and_then(|k| k.as_str(module)) {
                attrs.set("kind", MlirAttr::VectorKind(kind.to_owned()));
            }
            if let Some(MlirAttr::Ir(crate::parser::ir::attr::AttrValue::List(items, _))) =
                attrs.take("iterator_types")
            {
                let names = items
                    .iter()
                    .map(|i| {
                        MlirAttr::Ir(i.clone())
                            .as_str(module)
                            .map(|n| MlirAttr::IteratorType(n.to_owned()))
                            .ok_or("an iterator type is a name")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                attrs.set("iterator_types", MlirAttr::Array(names));
            }
        }
        "vector.transfer_read" | "vector.transfer_write" => {
            let read = module.get_string(module.op(op).name) == "vector.transfer_read";
            let operands = module.op(op).operands.len() as i32;
            let source_at = if read { 0 } else { 1 };
            let source_ty = module.value(module.op(op).operands[source_at].value).ty;
            let rank = match ctx.get_type(source_ty.base()) {
                Some(crate::parser::ir::types::Type::Memref { dims, .. }) => dims.len() as i32,
                _ => return Err("a transfer reads or writes a memref".into()),
            };
            let vector_ty = if read {
                module.value(module.op(op).results[0].0).ty
            } else {
                module.value(module.op(op).operands[0].value).ty
            };
            let vector_rank = match ctx.get_type(vector_ty.base()) {
                Some(crate::parser::ir::types::Type::Vector { dims, .. }) => dims.len() as u32,
                _ => return Err("a transfer moves a vector".into()),
            };
            let indices = rank.min(operands - if read { 2 } else { 2 });
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(if read {
                    vec![1, indices, 1, 0]
                } else {
                    vec![1, 1, indices, 0]
                }),
            );
            // default: every dimension may be out of bounds (lanes there read the padding and are not written),
            // matching the VM, unless the op explicitly sets `in_bounds`.
            if attrs.get("in_bounds").is_none() {
                attrs.set(
                    "in_bounds",
                    MlirAttr::Array(
                        (0..vector_rank)
                            .map(|_| {
                                MlirAttr::Ir(crate::parser::ir::attr::AttrValue::Bool(
                                    false,
                                    crate::parser::ir::loc::TokenSpanIndex::INVALID,
                                ))
                            })
                            .collect(),
                    ),
                );
            }
            if attrs.get("permutation_map").is_none() {
                attrs.set(
                    "permutation_map",
                    MlirAttr::MinorIdentity {
                        dims: rank as u32,
                        results: vector_rank,
                    },
                );
            }
        }
        _ => {}
    }
    Ok(())
}

/// What MLIR no longer has or will not take, in the ops it has: `splat` is `broadcast` of a scalar; `extractelement` and `insertelement` are
/// `extract` and `insert` with a dynamic position (`i64::MIN` in the static positions); and a `contract` whose indexing maps are not projected
/// permutations (a convolution's `d0 + d1`) is unrolled over its static iteration space.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::parser::ir::mlir::{operands_of, result_type};
    let operands = operands_of(module, op);
    let made = match module.get_string(module.op(op).name) {
        "vector.splat" => emit.op(
            "vector.broadcast",
            &operands,
            &[result_type(module, op, 0).ok_or("no result")?],
            vec![],
        ),
        "vector.extractelement" => emit.op(
            "vector.extract",
            &operands,
            &[result_type(module, op, 0).ok_or("no result")?],
            vec![("static_position", MlirAttr::DenseI64(vec![i64::MIN]))],
        ),
        "vector.insertelement" => emit.op(
            "vector.insert",
            &operands,
            &[result_type(module, op, 0).ok_or("no result")?],
            vec![("static_position", MlirAttr::DenseI64(vec![i64::MIN]))],
        ),
        // MLIR has dropped these (the LLVM dialect has the matrix intrinsics): a transpose is a shuffle of the matrix with itself, a product is arithmetic on
        // the lanes, and a reshape moves the lanes in the order they are, as a shape cast does
        "vector.flat_transpose" => {
            let (rows, columns) = (attr_int(ctx, module, op, "rows").ok_or("no rows")?, attr_int(ctx, module, op, "columns").ok_or("no columns")?);
            let mask: Vec<i64> = (0..rows * columns).map(|k| (k % columns) * rows + k / columns).collect();
            emit.op("vector.shuffle", &[operands[0], operands[0]], &[result_type(module, op, 0).ok_or("no result")?], vec![("mask", MlirAttr::DenseI64(mask))])
        }
        "vector.matrix_multiply" => return unroll_matrix_multiply(ctx, module, op, emit),
        // MLIR's pipeline here has no lowering for these two: they are arithmetic on the lanes
        "vector.multi_reduction" | "vector.scan" => return unroll_folds(ctx, module, op, emit),
        "vector.reshape" => emit.op("vector.shape_cast", &operands[..1], &[result_type(module, op, 0).ok_or("no result")?], vec![]),
        "vector.contract" => return unroll_contract(ctx, module, op, emit),
        "vector.print" => return crate::vm::emu::convert_print(ctx, module, op, emit),
        _ => return Ok(false),
    };
    emit.replace_with(&made);
    Ok(true)
}

/// A `contract` MLIR cannot take (some indexing map result is not a dimension by itself) as arithmetic on the lanes.
fn unroll_contract(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::parser::{
        dialects::affine::{AffineExpr, AffineStore},
        ir::{
            attr::AttrValue,
            mlir::{operands_of, result_type},
            types::{Type, VecDim},
        },
    };
    let Some(AttrValue::List(maps, _)) = super::vm::attr_of(ctx, module, op, "indexing_maps")
    else {
        return Ok(false);
    };
    let store = ctx.extension::<AffineStore>();
    let projected = maps.iter().all(|m| match m {
        AttrValue::Dialect { payload, .. } => {
            let (_, id) = payload.to_u32s();
            store
                .map(crate::parser::dialects::affine::AffineMapId::new(id as i32))
                .results
                .iter()
                .all(|e| matches!(store.expr(*e), AffineExpr::Dim(_)))
        }
        _ => true,
    });
    if projected {
        return Ok(false);
    }
    let operands = operands_of(module, op);
    let types: Vec<_> = module
        .op(op)
        .operands
        .iter()
        .map(|u| module.value(u.value).ty)
        .collect();
    let result = result_type(module, op, 0).ok_or("no result")?;
    let plan = super::vm::contract_plan(ctx, module, op, [types[0], types[1], types[2]])?;
    let dims_of = |t: crate::parser::ir::ids::TypeId| -> Vec<usize> {
        match ctx.get_type(t.base()) {
            Some(Type::Vector { dims, .. }) => dims
                .iter()
                .map(|d| {
                    if let VecDim::Fixed(n) = d {
                        *n as usize
                    } else {
                        1
                    }
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let element = match ctx.get_type(types[2].base()) {
        Some(Type::Vector { elem, .. }) => *elem,
        _ => return Err("a vector accumulator".into()),
    };
    let float = matches!(ctx.get_type(element.base()), Some(Type::Float(_)));
    let (multiply, combine) = (
        if float { "arith.mulf" } else { "arith.muli" },
        super::vm::combine_op(&plan.kind, float)?,
    );
    let position = |dims: &[usize], flat: usize| {
        let mut rest = flat;
        let mut out = vec![0i64; dims.len()];
        for (k, d) in dims.iter().enumerate().rev() {
            out[k] = (rest % d) as i64;
            rest /= d;
        }
        MlirAttr::DenseI64(out)
    };
    let mut acc = operands[2];
    for [ia, ib, ic] in plan.points {
        let a = emit.op(
            "vector.extract",
            &[operands[0]],
            &[element],
            vec![("static_position", position(&dims_of(types[0]), ia))],
        )[0];
        let b = emit.op(
            "vector.extract",
            &[operands[1]],
            &[element],
            vec![("static_position", position(&dims_of(types[1]), ib))],
        )[0];
        let product = emit.op(multiply, &[a, b], &[element], vec![])[0];
        let current = emit.op(
            "vector.extract",
            &[acc],
            &[element],
            vec![("static_position", position(&dims_of(types[2]), ic))],
        )[0];
        let next = emit.op(combine, &[current, product], &[element], vec![])[0];
        acc = emit.op(
            "vector.insert",
            &[next, acc],
            &[result],
            vec![("static_position", position(&dims_of(types[2]), ic))],
        )[0];
    }
    emit.replace_with(&[acc]);
    Ok(true)
}

fn attr_int(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<i64> {
    let k = module.attr_key(key);
    let crate::parser::ir::attr::AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let mut a = ctx.get_attr(items.iter().find(|(x, _)| *x == k)?.1)?;
    loop {
        match a {
            crate::parser::ir::attr::AttrValue::Typed { value, .. } => a = ctx.get_attr(*value)?,
            crate::parser::ir::attr::AttrValue::Int(id, _) => return module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => return None,
        }
    }
}

/// `vector.matrix_multiply` (flat, column-major) as the products and sums of the lanes it is made of.
fn unroll_matrix_multiply(ctx: &Context, module: &Module, op: OpId, emit: &mut crate::parser::ir::mlir::MlirEmit) -> Result<bool, String> {
    use crate::parser::ir::{
        mlir::{operands_of, result_type},
        types::Type,
    };
    let operands = operands_of(module, op);
    let (lr, lc, rc) = (
        attr_int(ctx, module, op, "lhs_rows").ok_or("no lhs_rows")?,
        attr_int(ctx, module, op, "lhs_columns").ok_or("no lhs_columns")?,
        attr_int(ctx, module, op, "rhs_columns").ok_or("no rhs_columns")?,
    );
    let result = result_type(module, op, 0).ok_or("no result")?;
    let element = match ctx.get_type(result.base()) {
        Some(Type::Vector { elem, .. }) => *elem,
        _ => return Err("a vector result".into()),
    };
    let float = matches!(ctx.get_type(element.base()), Some(Type::Float(_)));
    let (multiply, add) = (if float { "arith.mulf" } else { "arith.muli" }, if float { "arith.addf" } else { "arith.addi" });
    let at = |n: i64| MlirAttr::DenseI64(vec![n]);
    let mut lanes = Vec::new();
    for j in 0..rc {
        for i in 0..lr {
            let mut sum = None;
            for k in 0..lc {
                let a = emit.op("vector.extract", &[operands[0]], &[element], vec![("static_position", at(k * lr + i))])[0];
                let b = emit.op("vector.extract", &[operands[1]], &[element], vec![("static_position", at(j * lc + k))])[0];
                let product = emit.op(multiply, &[a, b], &[element], vec![])[0];
                sum = Some(match sum {
                    None => product,
                    Some(s) => emit.op(add, &[s, product], &[element], vec![])[0],
                });
            }
            lanes.push(sum.ok_or("a matrix with no columns")?);
        }
    }
    let made = emit.op("vector.from_elements", &lanes, &[result], vec![]);
    emit.replace_with(&made);
    Ok(true)
}

fn fixed_dims(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> Vec<usize> {
    use crate::parser::ir::types::{Type, VecDim};
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => dims.iter().map(|d| if let VecDim::Fixed(n) = d { *n as usize } else { 1 }).collect(),
        _ => Vec::new(),
    }
}

fn unravel(mut flat: usize, dims: &[usize]) -> Vec<usize> {
    let mut at = vec![0; dims.len()];
    for (k, d) in dims.iter().enumerate().rev() {
        at[k] = flat % d.max(&1);
        flat /= d.max(&1);
    }
    at
}

fn ravel(at: &[usize], dims: &[usize]) -> usize {
    at.iter().zip(dims).fold(0, |flat, (i, d)| flat * d + i)
}

/// `vector.multi_reduction` and `vector.scan` as `extract`s of the lanes, the combining op, and `from_elements`.
fn unroll_folds(ctx: &Context, module: &Module, op: OpId, emit: &mut crate::parser::ir::mlir::MlirEmit) -> Result<bool, String> {
    use crate::parser::ir::{
        mlir::{operands_of, result_type},
        types::Type,
    };
    let operands = operands_of(module, op);
    let name = module.get_string(module.op(op).name);
    let source_ty = module.value(module.op(op).operands[0].value).ty;
    let sd = fixed_dims(ctx, source_ty);
    let element = match ctx.get_type(source_ty.base()) {
        Some(Type::Vector { elem, .. }) => *elem,
        _ => return Err("a vector source".into()),
    };
    let float = matches!(ctx.get_type(element.base()), Some(Type::Float(_)));
    let kind = {
        let k = module.attr_key("kind");
        let crate::parser::ir::attr::AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs).ok_or("no attributes")? else { return Err("no attributes".into()) };
        match ctx.get_attr(items.iter().find(|(x, _)| *x == k).ok_or("no kind")?.1) {
            Some(crate::parser::ir::attr::AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
            Some(crate::parser::ir::attr::AttrValue::Id(s, _)) => module.get_ident(*s).to_owned(),
            _ => return Err("a kind that is not a word".into()),
        }
    };
    let combine = super::vm::combine_op(&kind, float)?;
    let at = |dims: &[usize], flat: usize| MlirAttr::DenseI64(unravel(flat, dims).into_iter().map(|n| n as i64).collect());
    let lane = |emit: &mut crate::parser::ir::mlir::MlirEmit, v, dims: &[usize], flat: usize| emit.op("vector.extract", &[v], &[element], vec![("static_position", at(dims, flat))])[0];
    let n: usize = sd.iter().product();
    if name == "vector.multi_reduction" {
        let reduced: Vec<usize> = attr_ints_list(ctx, module, op, "reduction_dims").ok_or("no reduction_dims")?.into_iter().map(|x| x as usize).collect();
        let kept: Vec<usize> = (0..sd.len()).filter(|i| !reduced.contains(i)).collect();
        let kept_dims: Vec<usize> = kept.iter().map(|&i| sd[i]).collect();
        let outputs: usize = kept_dims.iter().product::<usize>().max(1);
        let acc_ty = module.value(module.op(op).operands[1].value).ty;
        let ad = fixed_dims(ctx, acc_ty);
        let mut current: Vec<_> = (0..outputs).map(|r| if kept.is_empty() { operands[1] } else { lane(emit, operands[1], &ad, r) }).collect();
        for flat in 0..n {
            let idx = unravel(flat, &sd);
            let r = ravel(&kept.iter().map(|&i| idx[i]).collect::<Vec<_>>(), &kept_dims);
            let x = lane(emit, operands[0], &sd, flat);
            current[r] = emit.op(combine, &[current[r], x], &[element], vec![])[0];
        }
        if kept.is_empty() {
            emit.replace_with(&[current[0]]);
        } else {
            let made = emit.op("vector.from_elements", &current, &[result_type(module, op, 0).ok_or("no result")?], vec![]);
            emit.replace_with(&made);
        }
        return Ok(true);
    }
    // scan
    let dim = attr_int(ctx, module, op, "reduction_dim").ok_or("no reduction_dim")? as usize;
    let inclusive = !matches!(super::vm::attr_of(ctx, module, op, "inclusive"), Some(crate::parser::ir::attr::AttrValue::Bool(false, _)));
    let kept: Vec<usize> = (0..sd.len()).filter(|&i| i != dim).collect();
    let kept_dims: Vec<usize> = kept.iter().map(|&i| sd[i]).collect();
    let init_ty = module.value(module.op(op).operands[1].value).ty;
    let id = fixed_dims(ctx, init_ty);
    let outputs: usize = kept_dims.iter().product::<usize>().max(1);
    let mut dest = vec![operands[0]; n];
    let mut finals = Vec::new();
    for line in 0..outputs {
        let outer = unravel(line, &kept_dims);
        let mut running = if kept.is_empty() { operands[1] } else { lane(emit, operands[1], &id, line) };
        for k in 0..sd[dim] {
            let mut idx = vec![0; sd.len()];
            for (m, &i) in kept.iter().enumerate() {
                idx[i] = outer[m];
            }
            idx[dim] = k;
            let flat = ravel(&idx, &sd);
            let x = lane(emit, operands[0], &sd, flat);
            if inclusive {
                running = emit.op(combine, &[running, x], &[element], vec![])[0];
                dest[flat] = running;
            } else {
                dest[flat] = running;
                running = emit.op(combine, &[running, x], &[element], vec![])[0];
            }
        }
        finals.push(running);
    }
    let first = emit.op("vector.from_elements", &dest, &[result_type(module, op, 0).ok_or("no result")?], vec![])[0];
    let second = if kept.is_empty() { finals[0] } else { emit.op("vector.from_elements", &finals, &[result_type(module, op, 1).ok_or("no result")?], vec![])[0] };
    emit.replace_with(&[first, second]);
    Ok(true)
}

fn attr_ints_list(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<Vec<i64>> {
    let k = module.attr_key(key);
    let crate::parser::ir::attr::AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let crate::parser::ir::attr::AttrValue::List(values, _) = ctx.get_attr(items.iter().find(|(x, _)| *x == k)?.1)? else { return None };
    values
        .iter()
        .map(|v| match v {
            crate::parser::ir::attr::AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        })
        .collect()
}
