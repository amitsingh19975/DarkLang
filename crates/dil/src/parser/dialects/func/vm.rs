//! `func` in the VM: calls and returns. A call goes through the VM, so it reaches IR functions, host functions and native code alike.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, Value, VmFrame},
};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    match frame.op_name() {
        "func.call" => {
            let callee = frame
                .attr_name(op, "callee")
                .ok_or("a call with no callee")?;
            let args = frame.operands(op)?;
            Ok(Some(Flow::Call {
                callee: callee.into(),
                args: args.into(),
            }))
        }
        // a function as a value is a C function pointer to it
        "func.constant" => {
            let callee = frame
                .attr_name(op, "value")
                .ok_or("a function constant names no function")?;
            let address = frame.vm.c_pointer(&callee)?;
            frame.set(op, 0, Value::Int(address as i64))?;
            Ok(Some(Flow::Next))
        }
        // a call through a function value: the address is called with C's convention and the signature the op is written with
        "func.call_indirect" => {
            let callee_ty = frame.operand_type(op, 0)?;
            let sig = crate::vm::ffi::Signature::of(frame.ctx, callee_ty, false)?;
            let address = frame.operand(op, 0)?.int()? as usize;
            let args = (1..frame.module.op(op).operands.len())
                .map(|i| frame.operand(op, i))
                .collect::<Result<Vec<_>, _>>()?;
            // SAFETY: the program says this address is a function of this signature
            let returned = unsafe { crate::vm::ffi::call(address, &sig, &args)? };
            if !frame.module.op(op).results.is_empty() {
                frame.set(op, 0, returned)?;
            }
            Ok(Some(Flow::Next))
        }
        "func.return" => Ok(Some(Flow::Return(match frame.module.op(op).operands.len() {
            0 => None,
            1 => Some(frame.operand(op, 0)?),
            // several results go back together, as the fields of one value that the call takes apart
            n => Some(Value::Struct(std::sync::Arc::new((0..n).map(|i| frame.operand(op, i)).collect::<Result<Vec<_>, _>>()?))),
        }))),
        _ => Ok(None),
    }
}
