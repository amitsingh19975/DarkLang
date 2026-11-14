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
        "gpu.all_reduce" => {
            let kind = frame.attr_name(op, "op").ok_or("gpu.all_reduce has no op")?;
            let ty = frame.result_type(op, 0)?;
            let all = gpu::exchange(op, frame.operand(op, 0)?)?;
            let value = reduce(frame, ty, &kind, &all)?;
            frame.set(op, 0, value)?;
            return Ok(Some(Flow::Next));
        }
        "gpu.shuffle" => {
            let mode = frame.attr_name(op, "mode").ok_or("gpu.shuffle has no mode")?;
            let offset = frame.operand(op, 1)?.int()?;
            let width = frame.operand(op, 2)?.int()?.max(1);
            let (me, _) = gpu::lane()?;
            let all = gpu::exchange(op, frame.operand(op, 0)?)?;
            let (me, group) = (me as i64, me as i64 / width * width);
            let source = match mode.as_str() {
                "idx" => group + offset,
                "up" => me - offset,
                "down" => me + offset,
                _ => me ^ offset,
            };
            let source = if source >= group && source < group + width && (source as usize) < all.len() { source } else { me };
            frame.set(op, 0, all[source as usize].clone())?;
            return Ok(Some(Flow::Next));
        }
        "gpu.alloc" => {
            let bytes = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "a negative size")?;
            let p = frame.vm.heap().calloc(1, bytes.max(1));
            if p.is_null() {
                return Err("gpu.alloc: out of memory".into());
            }
            frame.set(op, 0, Value::Int(p as i64))?;
            return Ok(Some(Flow::Next));
        }
        "gpu.dealloc" => {
            frame.vm.heap().free(frame.operand(op, 0)?.int()? as usize as *mut std::ffi::c_void);
            return Ok(Some(Flow::Next));
        }
        "gpu.memcpy" => {
            let (dst, src) = (frame.operand(op, 0)?.int()? as usize, frame.operand(op, 1)?.int()? as usize);
            let bytes = usize::try_from(frame.operand(op, 2)?.int()?).map_err(|_| "a negative size")?;
            // SAFETY: the program says these ranges are its own and do not overlap
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes) };
            return Ok(Some(Flow::Next));
        }
        "gpu.wait" => return Ok(Some(Flow::Next)),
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

/// The values combined in order with `kind`: integers wrap at their width (`min` and `max` are signed), floats are rounded to their type.
fn reduce(frame: &VmFrame<'_>, ty: crate::parser::ir::ids::TypeId, kind: &str, all: &[Value]) -> Result<Value, String> {
    let mut it = all.iter();
    let mut acc = it.next().ok_or("no thread")?.clone();
    let f32 = matches!(
        frame.ctx.get_type(ty.base()),
        Some(crate::parser::ir::types::Type::Float(crate::parser::ir::types::FloatKind::F32))
    );
    for next in it {
        acc = match (&acc, next) {
            (Value::Int(a), Value::Int(b)) => {
                let bits = frame.int_bits(ty)?.min(64);
                let signed = |x: i64| if bits == 64 { x } else { (x << (64 - bits)) >> (64 - bits) };
                let r = match kind {
                    "add" => a.wrapping_add(*b),
                    "mul" => a.wrapping_mul(*b),
                    "and" => a & b,
                    "or" => a | b,
                    "xor" => a ^ b,
                    "min" => signed(*a).min(signed(*b)),
                    "max" => signed(*a).max(signed(*b)),
                    other => return Err(format!("gpu.all_reduce `{other}`")),
                };
                Value::Int(if bits == 64 { r } else { r & ((1i64 << bits) - 1) })
            }
            (Value::Float(a), Value::Float(b)) => {
                let r = match kind {
                    "add" => a + b,
                    "mul" => a * b,
                    "min" => a.min(*b),
                    "max" => a.max(*b),
                    other => return Err(format!("gpu.all_reduce `{other}` on floats")),
                };
                Value::Float(if f32 { r as f32 as f64 } else { r })
            }
            _ => return Err("gpu.all_reduce of a value that is not a number".into()),
        };
    }
    Ok(acc)
}
