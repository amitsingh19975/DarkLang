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
            // every dimension may be out of bounds (lanes there read the padding and are not written), which is what the VM does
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
