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
    if let Some(flags) = attrs.get("fastmath").map(|f| f.as_str(module).map(str::to_owned)) {
        let flags = flags.ok_or("the fast-math flags are not a name")?;
        let names = crate::parser::dialects::arith::fastmath::parse(&flags)?.names();
        attrs.set("fastmath", MlirAttr::FastMath(names));
        return Ok(());
    }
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
    if crate::vm::emu::convert(ctx, module, op, emit)? {
        return Ok(true);
    }
    // MLIR has no `arith.scaleb`: x · 2ᵉ is the intrinsic `ldexp`
    if module.get_string(module.op(op).name) == "arith.scaleb" {
        use crate::parser::ir::mlir::{operands_of, result_type};
        let operands = operands_of(module, op);
        let ty = result_type(module, op, 0).ok_or("no result")?;
        let made = emit.op("llvm.intr.ldexp", &operands, &[ty], vec![]);
        emit.replace_with(&made);
        return Ok(true);
    }
    Ok(false)
}
