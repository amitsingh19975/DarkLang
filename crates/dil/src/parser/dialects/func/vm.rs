//! `func` in the VM: calls and returns. A call goes through the VM, so it reaches IR functions, host functions and native code alike.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, Value, VmFrame},
};

use super::FuncOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    match frame.op_id() {
        FuncOp::CALL => {
            let callee = frame
                .attr_name(op, "callee")
                .ok_or("a call with no callee")?;
            let args = frame.operands(op)?;
            Ok(Some(Flow::Call {
                callee: callee.into(),
                args: args.into(),
            }))
        }
        // a function as a value is a C function pointer (when C-compatible) or a VM function handle
        FuncOp::CONSTANT => {
            let callee = frame
                .attr_name(op, "value")
                .ok_or("a function constant names no function")?;
            let address = frame.vm.fn_pointer(&callee)?;
            frame.set(op, 0, Value::Int(address as i64))?;
            Ok(Some(Flow::Next))
        }
        // a call through a function value: VM-owned functions dispatch directly (supporting aggregate
        // signatures like structs/tuples/enums); foreign addresses call via C FFI.
        FuncOp::CALL_INDIRECT => {
            let address = frame.operand(op, 0)?.int()? as usize;
            let args = (1..frame.module.op(op).operands.len())
                .map(|i| frame.operand(op, i))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(callee) = frame.vm.fn_name_at(address) {
                return Ok(Some(Flow::Call {
                    callee: callee.into(),
                    args: args.into(),
                }));
            }
            let callee_ty = frame.operand_type(op, 0)?;
            let sig = crate::vm::ffi::Signature::of(frame.ctx, callee_ty, false)?;
            // SAFETY: the program says this address is a function of this signature
            let returned = unsafe { crate::vm::ffi::call(address, &sig, &args)? };
            if !frame.module.op(op).results.is_empty() {
                frame.set(op, 0, returned)?;
            }
            Ok(Some(Flow::Next))
        }
        FuncOp::RETURN => Ok(Some(Flow::Return(match frame.module.op(op).operands.len() {
            0 => None,
            1 => Some(frame.operand(op, 0)?),
            // several results go back together, as the fields of one value that the call takes apart
            n => Some(Value::Struct(std::sync::Arc::new((0..n).map(|i| frame.operand(op, i)).collect::<Result<Vec<_>, _>>()?))),
        }))),
        _ => Ok(None),
    }
}
