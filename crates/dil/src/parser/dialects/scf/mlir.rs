//! `scf` for MLIR: `scf.parallel` and `scf.forall` group their operands (the bounds of each kind, the values to start from), and say how many belong to each group.

use crate::parser::ir::{
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(module: &Module, op: OpId, attrs: &mut MlirAttrs) -> Result<(), String> {
    let data = module.op(op);
    let name = module.get_string(data.name);
    if name != "scf.parallel" && name != "scf.forall" {
        return Ok(());
    }
    // the induction variables are the arguments of the first block of the body
    let n = data
        .regions
        .first()
        .and_then(|&r| module.region(r).blocks.first().copied())
        .map_or(0, |b| module.block(b).args.len());
    let operands = data.operands.len();
    if name == "scf.forall" {
        // MLIR keeps a bound that is a number in `static…` and an operand as a placeholder there: every bound written as a value is one
        let dynamic = i64::MIN;
        if operands == 3 * n {
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![n as i32, n as i32, n as i32, 0]),
            );
            for key in ["staticLowerBound", "staticUpperBound", "staticStep"] {
                attrs.set(key, MlirAttr::DenseI64(vec![dynamic; n]));
            }
        } else if operands == n {
            // only the upper bounds are written: from 0 by 1
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![0, n as i32, 0, 0]),
            );
            attrs.set("staticLowerBound", MlirAttr::DenseI64(vec![0; n]));
            attrs.set("staticUpperBound", MlirAttr::DenseI64(vec![dynamic; n]));
            attrs.set("staticStep", MlirAttr::DenseI64(vec![1; n]));
        } else {
            return Err(format!(
                "a forall with {operands} operands and {n} induction variables"
            ));
        }
        return Ok(());
    }
    // lower bounds, upper bounds, steps, then the values to start the reductions from
    attrs.set(
        "operandSegmentSizes",
        MlirAttr::DenseI32(vec![
            n as i32,
            n as i32,
            n as i32,
            operands.saturating_sub(3 * n) as i32,
        ]),
    );
    Ok(())
}
