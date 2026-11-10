//! `memref` for MLIR: an allocation has two operand groups (the dynamic sizes, and the symbols of its layout map), whose sizes it wants as an attribute.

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
    use crate::parser::ir::{attr::AttrValue, types::Type};
    let data = module.op(op);
    // an attribute of the op, as the IR keeps it
    let own = |key: &str| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else {
            return None;
        };
        let key = module.attr_key(key);
        items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
    };
    let int = |v: &AttrValue| match v {
        AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
            Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n as i64),
            _ => None,
        },
        _ => None,
    };
    // a list of integers where an entry that is an operand is a placeholder: the numbers (MLIR's dynamic marker for an operand) and how many are operands
    let entries = |key: &str| -> Option<(Vec<i64>, i32)> {
        let AttrValue::List(items, _) = own(key)? else {
            return None;
        };
        let mut dynamic = 0;
        let numbers = items
            .iter()
            .map(|v| {
                int(v).unwrap_or_else(|| {
                    dynamic += 1;
                    i64::MIN
                })
            })
            .collect();
        Some((numbers, dynamic))
    };
    let i32t = ctx.intern_type(Type::Integer(32));
    let i64t = ctx.intern_type(Type::Integer(64));
    match module.get_string(data.name) {
        // `subview` and `reinterpret_cast`: the static part of the offsets, sizes and strides, and how many of each are operands
        "memref.subview" | "memref.reinterpret_cast" => {
            let (offsets, sizes, strides) = (
                entries("static_offsets").ok_or("no offsets")?,
                entries("static_sizes").ok_or("no sizes")?,
                entries("static_strides").ok_or("no strides")?,
            );
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![1, offsets.1, sizes.1, strides.1]),
            );
            attrs.set("static_offsets", MlirAttr::DenseI64(offsets.0));
            attrs.set("static_sizes", MlirAttr::DenseI64(sizes.0));
            attrs.set("static_strides", MlirAttr::DenseI64(strides.0));
        }
        "memref.expand_shape" => {
            if let Some((shape, _)) = entries("static_output_shape") {
                attrs.set("static_output_shape", MlirAttr::DenseI64(shape));
            }
        }
        "memref.prefetch" => {
            for (ours, theirs) in [("is_write", "isWrite"), ("is_data_cache", "isDataCache")] {
                if let Some(v) = own(ours) {
                    attrs.set(theirs, MlirAttr::Ir(v.clone()));
                }
            }
            if let Some(n) = own("locality_hint").and_then(int) {
                attrs.set("localityHint", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.assume_alignment" => {
            if let Some(n) = own("alignment").and_then(int) {
                attrs.set("alignment", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.transpose" => {
            if let Some(AttrValue::List(order, _)) = own("permutation") {
                let order: Option<Vec<u32>> = order.iter().map(|v| int(v).map(|n| n as u32)).collect();
                attrs.set("permutation", MlirAttr::Permutation(order.ok_or("a permutation that is not numbers")?));
            }
        }
        // the kind is a number of MLIR's enum, in the order MLIR has them
        "memref.atomic_rmw" => {
            let kind = match own("kind") {
                Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                Some(AttrValue::Id(id, _)) => module.get_ident(*id).to_owned(),
                _ => return Err("an atomic update with no kind".into()),
            };
            let code = [
                "addf", "addi", "assign", "maximumf", "maxs", "maxu", "minimumf", "mins", "minu",
                "mulf", "muli", "ori", "andi", "maxnumf", "minnumf",
            ]
            .iter()
            .position(|k| *k == kind)
            .ok_or_else(|| format!("MLIR has no atomic update `{kind}`"))?;
            attrs.set("kind", MlirAttr::Int(code as i64, Some(i64t)));
        }
        _ => {}
    }
    if matches!(
        module.get_string(data.name),
        "memref.alloca" | "memref.alloc"
    ) {
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![data.operands.len() as i32, 0]),
        );
    }
    Ok(())
}

/// `memref.leak` is the ownership dialect's way of giving a buffer up: MLIR has nothing like it (the buffer is simply never freed), so the op is
/// nothing and its result, a view, is the buffer.
pub(super) fn convert(
    _ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    if module.get_string(module.op(op).name) != "memref.leak" {
        return Ok(false);
    }
    let operands = crate::parser::ir::mlir::operands_of(module, op);
    let results = module.op(op).results.len();
    emit.replace_with(&operands[..results.min(operands.len())]);
    Ok(true)
}
