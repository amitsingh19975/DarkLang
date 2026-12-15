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
    let op_name = module.get_string(module.op(op).name);

    // Convert `fastmath` flags without returning early (e.g. `arith.cmpf` carries both `fastmath`
    // and `predicate`).
    super::fastmath::to_mlir(module, attrs)?;

    // Convert `overflowFlags` (`"nsw"`, `"nuw"`, `"nsw,nuw"`, `"none"`) to MLIR's
    // `#arith.overflow<...>` attribute on integer ops that accept it.
    if let Some(raw) = attrs.get("overflowFlags").and_then(|v| v.as_str(module)) {
        let normalized = parse_overflow_flags(raw)?;
        attrs.set("overflowFlags", MlirAttr::OverflowFlags(normalized));
    }

    let table: &[&str] = match op_name {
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

fn parse_overflow_flags(text: &str) -> Result<String, String> {
    let mut nsw = false;
    let mut nuw = false;
    for word in text.split(',').map(str::trim).filter(|w| !w.is_empty()) {
        match word {
            "none" => {}
            "nsw" => nsw = true,
            "nuw" => nuw = true,
            other => {
                return Err(format!(
                    "`{other}` is not an integer overflow flag (nsw, nuw, none)"
                ));
            }
        }
    }
    Ok(match (nsw, nuw) {
        (true, true) => "nsw,nuw".to_owned(),
        (true, false) => "nsw".to_owned(),
        (false, true) => "nuw".to_owned(),
        (false, false) => "none".to_owned(),
    })
}

/// An op that computes with a float LLVM cannot (`f80`, `ppcf128`, the remainder of `f128`) is calls of helpers (`vm::emu`); the rest crosses.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    if crate::vm::emu::convert(ctx, module, op, emit)? {
        return Ok(true);
    }
    let op_name = module.get_string(module.op(op).name);
    // MLIR has no `arith.scaleb`: x · 2ᵉ is the intrinsic `ldexp`
    if op_name == "arith.scaleb" {
        use crate::parser::ir::mlir::{operands_of, result_type};
        let operands = operands_of(module, op);
        let ty = result_type(module, op, 0).ok_or("no result")?;
        let made = emit.op("llvm.intr.ldexp", &operands, &[ty], vec![]);
        emit.replace_with(&made);
        return Ok(true);
    }
    // MLIR `arith.uitofp` / `arith.sitofp` / `arith.fptoui` / `arith.fptosi` require a
    // signless fixed-width integer, not `index`. Bridge `index` through pointer-width int.
    if matches!(op_name, "arith.uitofp" | "arith.sitofp") {
        use crate::parser::ir::{
            mlir::{operands_of, result_type},
            types::Type,
        };
        let src_val = module.op(op).operands.first().map(|u| u.value);
        if let Some(sv) = src_val
            && matches!(ctx.get_type(module.value(sv).ty.base()), Some(Type::Index))
        {
            let operands = operands_of(module, op);
            let dst_ty = result_type(module, op, 0).ok_or("no result")?;
            let int_ty = ctx.intern_type(Type::Integer(module.target.pointer_width()));
            let idx_cast = if op_name == "arith.uitofp" { "arith.index_castui" } else { "arith.index_cast" };
            let as_int = emit.op(idx_cast, &operands, &[int_ty], vec![]);
            let made = emit.op(op_name, &as_int, &[dst_ty], vec![]);
            emit.replace_with(&made);
            return Ok(true);
        }
    }
    if matches!(op_name, "arith.fptoui" | "arith.fptosi") {
        use crate::parser::ir::{
            mlir::{operands_of, result_type},
            types::Type,
        };
        if let Some(dst_ty) = result_type(module, op, 0)
            && matches!(ctx.get_type(dst_ty.base()), Some(Type::Index))
        {
            let operands = operands_of(module, op);
            let int_ty = ctx.intern_type(Type::Integer(module.target.pointer_width()));
            let as_int = emit.op(op_name, &operands, &[int_ty], vec![]);
            let idx_cast = if op_name == "arith.fptoui" { "arith.index_castui" } else { "arith.index_cast" };
            let made = emit.op(idx_cast, &as_int, &[dst_ty], vec![]);
            emit.replace_with(&made);
            return Ok(true);
        }
    }
    Ok(false)
}
