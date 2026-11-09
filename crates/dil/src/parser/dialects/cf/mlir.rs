//! `cf` for MLIR: `cond_br` has three operand groups (the condition and the arguments of each target), whose sizes it wants as an attribute.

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
    if module.get_string(data.name) == "cf.cond_br" {
        let taken = data.successors.first().map_or(0, |s| s.args.len()) as i32;
        let not_taken = data.successors.get(1).map_or(0, |s| s.args.len()) as i32;
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![1, taken, not_taken]),
        );
    }
    Ok(())
}
