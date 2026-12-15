//! Direct VM interpretation for the `dyn` dialect (`IrDialect::vm_exec`).

use crate::{
    parser::ir::{
        ids::{OpId, TypeId},
        types::{Type, TypeSig},
    },
    vm::{Flow, Value, VmFrame, ffi, memory},
};

use super::{DynOp, slot_of};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let op_id = frame.op_id();
    let slot = match op_id {
        DynOp::SLOT_WORD | DynOp::CALL => {
            slot_of(frame.ctx, frame.module, op).ok_or("dyn op missing valid `slot`")?
        }
        _ => return Ok(None),
    };
    let pw = frame.module.target.pointer_width() as usize / 8;
    let offset = (slot as usize)
        .checked_mul(pw)
        .ok_or("vtable slot offset overflow")?;
    match op_id {
        DynOp::SLOT_WORD => {
            let vt_addr = frame.operand(op, 0)?.int()? as u64 as usize;
            let res_ty = frame.result_type(op, 0)?;
            let load_ty = if matches!(frame.ctx.get_type(res_ty), Some(Type::Ptr)) {
                res_ty
            } else {
                frame
                    .ctx
                    .intern_type(Type::Integer(frame.module.target.pointer_width()))
            };
            // SAFETY: valid vtable address from the program's runtime data
            let val = unsafe { memory::load(frame.module, frame.ctx, vt_addr + offset, load_ty)? };
            frame.set(op, 0, val)?;
            Ok(Some(Flow::Next))
        }
        DynOp::CALL => {
            let data = frame.operand(op, 0)?;
            let vt_addr = frame.operand(op, 1)?.int()? as u64 as usize;
            let ptr_ty = frame.ctx.intern_type(Type::Ptr);
            // SAFETY: valid vtable address holding a relocated function pointer
            let fn_addr = unsafe {
                memory::load(frame.module, frame.ctx, vt_addr + offset, ptr_ty)?
                    .int()? as u64 as usize
            };
            let op_data = frame.module.op(op);
            let mut inputs: Vec<TypeId> = Vec::with_capacity(op_data.operands.len() - 1);
            inputs.push(ptr_ty);
            let mut args: Vec<Value> = Vec::with_capacity(op_data.operands.len() - 1);
            args.push(data);
            for i in 2..op_data.operands.len() {
                inputs.push(frame.operand_type(op, i)?);
                args.push(frame.operand(op, i)?);
            }
            let outputs: Vec<TypeId> = (0..op_data.results.len())
                .map(|i| frame.result_type(op, i))
                .collect::<Result<_, _>>()?;
            let fn_ty = frame.ctx.intern_type(Type::Func(TypeSig {
                inputs: inputs.into(),
                outputs: outputs.into(),
            }));
            let sig = ffi::Signature::of(frame.ctx, fn_ty, false)?;
            // SAFETY: vtable slot holds a C function pointer matching `sig`
            let returned = unsafe { ffi::call(fn_addr, &sig, &args)? };
            if !op_data.results.is_empty() {
                frame.set(op, 0, returned)?;
            }
            Ok(Some(Flow::Next))
        }
        _ => Ok(None),
    }
}
