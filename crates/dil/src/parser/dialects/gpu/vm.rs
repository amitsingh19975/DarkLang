//! `gpu` in the VM: see `vm::gpu`.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, Value, VmFrame, gpu},
};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.op_name();
    match name {
        "gpu.launch" => {
            frame.launch(op)?;
            return Ok(Some(Flow::Next));
        }
        "gpu.barrier" => {
            gpu::barrier()?;
            return Ok(Some(Flow::Next));
        }
        "gpu.shared" => {
            let bytes = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "a negative size")?;
            frame.set(op, 0, Value::Int(gpu::shared(op, bytes)? as i64))?;
            return Ok(Some(Flow::Next));
        }
        "gpu.terminator" => return Ok(Some(Flow::Return(None))),
        "gpu.thread_id" | "gpu.block_id" | "gpu.block_dim" | "gpu.grid_dim" | "gpu.global_id" => {}
        _ => return Ok(None),
    }
    let dim = match frame.attr_name(op, "dim").as_deref() {
        Some("x") => 0,
        Some("y") => 1,
        Some("z") => 2,
        _ => return Err(format!("{name} needs {{dim = \"x\"}}, \"y\" or \"z\"")),
    };
    let here = gpu::current()?;
    let n = match name {
        "gpu.thread_id" => here.thread[dim],
        "gpu.block_id" => here.block[dim],
        "gpu.block_dim" => here.block_dim[dim],
        "gpu.grid_dim" => here.grid_dim[dim],
        _ => here.block[dim] * here.block_dim[dim] + here.thread[dim],
    };
    frame.set(op, 0, Value::Int(n))?;
    Ok(Some(Flow::Next))
}
