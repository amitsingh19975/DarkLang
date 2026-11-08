//! `func` in the VM: calls and returns. A call goes through the VM, so it reaches IR functions, host functions and native code alike.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, VmFrame},
};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    match frame.module.get_string(frame.module.op(op).name) {
        "func.call" => {
            let callee = frame.attr_name(op, "callee").ok_or("a call with no callee")?;
            let args = frame.operands(op)?;
            let returned = frame.vm.call(&callee, &args)?;
            if !frame.module.op(op).results.is_empty() {
                frame.set(op, 0, returned)?;
            }
            Ok(Some(Flow::Next))
        }
        "func.return" => Ok(Some(Flow::Return(if frame.module.op(op).operands.is_empty() { None } else { Some(frame.operand(op, 0)?) }))),
        _ => Ok(None),
    }
}
