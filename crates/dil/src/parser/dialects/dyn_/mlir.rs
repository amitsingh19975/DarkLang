//! Direct MLIR lowering for the `dyn` dialect (`IrDialect::mlir_convert`).
//!
//! Converts `dyn.slot_word` and `dyn.call` into `llvm.getelementptr`, `llvm.load`,
//! `arith.index_cast` / `builtin.unrealized_conversion_cast` + `func.call_indirect`
//! without mutating the DIL IR, so both `check-mlir` and the ORC JIT handle them directly.

use crate::parser::ir::{
    context::Context,
    ids::{OpId, TypeId},
    mlir::{MlirAttr, MlirEmit, MlirValue, operands_of, result_type},
    module::Module,
    types::{Type, TypeSig},
};

use super::slot_of;

pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let name = module.get_string(module.op(op).name);
    let slot = slot_of(ctx, module, op).ok_or("dyn op missing valid non-negative `slot`")?;
    let operands = operands_of(module, op);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    match name {
        "dyn.slot_word" => {
            let [vt] = operands[..] else {
                return Err("dyn.slot_word expects 1 operand".into());
            };
            let res_ty = result_type(module, op, 0).ok_or("dyn.slot_word missing result")?;
            let word_bits = if module.target.pointer_width() <= 32 { 32 } else { 64 };
            let word_bytes = (word_bits / 8) as i64;
            let i32_ty = ctx.intern_type(Type::Integer(32));
            let i64_ty = ctx.intern_type(Type::Integer(64));
            if matches!(ctx.get_type(res_ty), Some(Type::Ptr)) {
                let slot_ptr = emit.op(
                    "llvm.getelementptr",
                    &[vt],
                    &[ptr_ty],
                    vec![
                        ("elem_type", MlirAttr::Type(ptr_ty)),
                        ("rawConstantIndices", MlirAttr::DenseI32(vec![slot as i32])),
                        ("noWrapFlags", MlirAttr::Int(3, Some(i32_ty))),
                    ],
                )[0];
                let raw = emit.op(
                    "llvm.load",
                    &[slot_ptr],
                    &[ptr_ty],
                    vec![
                        ("invariant", MlirAttr::Unit),
                        ("alignment", MlirAttr::Int(word_bytes, Some(i64_ty))),
                    ],
                )[0];
                emit.replace_with(&[raw]);
                return Ok(true);
            }
            let word_ty = ctx.intern_type(Type::Integer(word_bits));
            let slot_ptr = emit.op(
                "llvm.getelementptr",
                &[vt],
                &[ptr_ty],
                vec![
                    ("elem_type", MlirAttr::Type(word_ty)),
                    ("rawConstantIndices", MlirAttr::DenseI32(vec![slot as i32])),
                    ("noWrapFlags", MlirAttr::Int(3, Some(i32_ty))),
                ],
            )[0];
            let raw = emit.op(
                "llvm.load",
                &[slot_ptr],
                &[word_ty],
                vec![
                    ("invariant", MlirAttr::Unit),
                    ("alignment", MlirAttr::Int(word_bytes, Some(i64_ty))),
                ],
            )[0];
            let idx = emit.op("arith.index_cast", &[raw], &[res_ty], vec![])[0];
            emit.replace_with(&[idx]);
            Ok(true)
        }
        "dyn.call" => {
            if operands.len() < 2 {
                return Err("dyn.call expects at least 2 operands".into());
            }
            let data_ptr = operands[0];
            let vt_ptr = operands[1];
            let extra = &operands[2..];
            let data = module.op(op);
            let res_tys: Vec<TypeId> = data
                .results
                .iter()
                .map(|&(v, _)| module.value(v).ty)
                .collect();
            let ptr_bytes = if module.target.pointer_width() <= 32 { 4i64 } else { 8i64 };
            let i32_ty = ctx.intern_type(Type::Integer(32));
            let i64_ty = ctx.intern_type(Type::Integer(64));
            let slot_ptr = emit.op(
                "llvm.getelementptr",
                &[vt_ptr],
                &[ptr_ty],
                vec![
                    ("elem_type", MlirAttr::Type(ptr_ty)),
                    ("rawConstantIndices", MlirAttr::DenseI32(vec![slot as i32])),
                    ("noWrapFlags", MlirAttr::Int(3, Some(i32_ty))),
                ],
            )[0];
            let raw_fn = emit.op(
                "llvm.load",
                &[slot_ptr],
                &[ptr_ty],
                vec![
                    ("invariant", MlirAttr::Unit),
                    ("alignment", MlirAttr::Int(ptr_bytes, Some(i64_ty))),
                ],
            )[0];
            let mut inputs = Vec::with_capacity(1 + extra.len());
            inputs.push(ptr_ty);
            for u in &data.operands[2..] {
                inputs.push(module.value(u.value).ty);
            }
            let fn_ty = ctx.intern_type(Type::Func(TypeSig {
                inputs: inputs.into(),
                outputs: res_tys.iter().copied().collect(),
            }));
            let fn_val = emit.op(
                "builtin.unrealized_conversion_cast",
                &[raw_fn],
                &[fn_ty],
                vec![],
            )[0];
            let mut call_operands: Vec<MlirValue> = Vec::with_capacity(2 + extra.len());
            call_operands.push(fn_val);
            call_operands.push(data_ptr);
            call_operands.extend_from_slice(extra);
            let results = emit.op("func.call_indirect", &call_operands, &res_tys, vec![]);
            emit.replace_with(&results);
            Ok(true)
        }
        _ => Ok(false),
    }
}
