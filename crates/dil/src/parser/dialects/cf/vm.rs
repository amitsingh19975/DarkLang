//! `cf` in the VM: branches.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, VmFrame},
};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    Ok(Some(match frame.module.get_string(frame.module.op(op).name) {
        "cf.br" => frame.jump(op, 0)?,
        "cf.cond_br" => {
            let taken = frame.operand(op, 0)?.int()? != 0;
            frame.jump(op, if taken { 0 } else { 1 })?
        }
        _ => return Ok(None),
    }))
}
