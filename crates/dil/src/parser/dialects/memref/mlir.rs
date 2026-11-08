//! `memref` for MLIR: an allocation has two operand groups (the dynamic sizes, and the symbols of its layout map), whose sizes it wants as an attribute.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(_ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) -> Result<(), String> {
    let data = module.op(op);
    if matches!(module.get_string(data.name), "memref.alloca" | "memref.alloc") {
        attrs.set("operandSegmentSizes", MlirAttr::DenseI32(vec![data.operands.len() as i32, 0]));
    }
    Ok(())
}
