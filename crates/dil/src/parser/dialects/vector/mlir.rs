//! `vector` for MLIR: the constant positions of `extract` and `insert` are `static_position`, an array of integers.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) -> Result<(), String> {
    if matches!(module.get_string(module.op(op).name), "vector.extract" | "vector.insert") {
        if let Some(position) = attrs.take("position") {
            let ints = position.as_ints(ctx, module).ok_or("the position is not a list of integers")?;
            attrs.set("static_position", MlirAttr::DenseI64(ints));
        }
    }
    Ok(())
}
