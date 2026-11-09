//! `memref` for MLIR: an allocation has two operand groups (the dynamic sizes, and the symbols of its layout map), whose sizes it wants as an attribute.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    _ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    let data = module.op(op);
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
