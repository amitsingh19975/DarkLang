//! `arith` for MLIR: a comparison's predicate is an integer there (`eq`, `ne`, `slt`, ... and `oeq`, `olt`, ... in the order of its enum), a name here.

use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

const INTEGER: [&str; 10] = [
    "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
];
const FLOAT: [&str; 16] = [
    "false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule",
    "une", "uno", "true",
];

pub(super) fn attrs(
    _ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    let table: &[&str] = match module.get_string(module.op(op).name) {
        "arith.cmpi" => &INTEGER,
        "arith.cmpf" => &FLOAT,
        _ => return Ok(()),
    };
    let word = attrs
        .get("predicate")
        .and_then(|p| p.as_str(module))
        .ok_or("the predicate is not a name")?;
    let n = table
        .iter()
        .position(|p| *p == word)
        .ok_or_else(|| format!("`{word}` is not a predicate"))?;
    attrs.set("predicate", MlirAttr::Int(n as i64, None));
    Ok(())
}

/// An op that computes with a float LLVM cannot (`f80` without x87, `ppcf128`, the remainder of `f128`) is calls of helpers (`vm::emu`); the rest crosses.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    crate::vm::emu::convert(ctx, module, op, emit)
}
