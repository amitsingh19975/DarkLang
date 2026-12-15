//! `gpu` in the VM: see `vm::gpu`.

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, Value, VmFrame, gpu},
};

use super::GpuOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let op_id = frame.op_id();
    match op_id {
        GpuOp::LAUNCH => {
            frame.launch(op)?;
            // (an asynchronous launch is allowed to be finished when it returns: its token is 0, and `gpu.wait` has nothing to wait for)
            if !frame.module.op(op).results.is_empty() {
                frame.set(op, 0, Value::Int(0))?;
            }
            return Ok(Some(Flow::Next));
        }
        GpuOp::BARRIER => {
            gpu::barrier()?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::SHARED => {
            let bytes = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "a negative size")?;
            frame.set(op, 0, Value::Int(gpu::shared(op, bytes)? as i64))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::ALL_REDUCE => {
            let kind = frame.attr_name(op, "op").ok_or("gpu.all_reduce has no op")?;
            let ty = frame.result_type(op, 0)?;
            let all = gpu::exchange(op, frame.operand(op, 0)?)?;
            let value = reduce(frame, ty, &kind, &all)?;
            frame.set(op, 0, value)?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::MMA => {
            let dim = |k: &str| frame.attr_int(op, k).filter(|n| *n > 0).map(|n| n as usize).ok_or_else(|| format!("gpu.mma needs a positive {k}"));
            let (m, n, k) = (dim("m")?, dim("n")?, dim("k")?);
            let (a, b, c) = (frame.operand(op, 0)?.int()? as usize, frame.operand(op, 1)?.int()? as usize, frame.operand(op, 2)?.int()? as usize);
            let (me, threads) = gpu::lane()?;
            gpu::barrier()?;
            let mut e = me;
            while e < m * n {
                let (i, j) = (e / n, e % n);
                // SAFETY: the program gives tiles of the sizes it names
                unsafe {
                    let mut acc = *(c as *const f32).add(e);
                    for t in 0..k {
                        acc = (*(a as *const f32).add(i * k + t)).mul_add(*(b as *const f32).add(t * n + j), acc);
                    }
                    *(c as *mut f32).add(e) = acc;
                }
                e += threads;
            }
            gpu::barrier()?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::SUBGROUP_REDUCE => {
            let kind = frame.attr_name(op, "op").ok_or("gpu.subgroup_reduce has no op")?;
            let ty = frame.result_type(op, 0)?;
            let width = usize::try_from(frame.operand(op, 1)?.int()?).ok().filter(|w| w.is_power_of_two()).ok_or("a gpu.subgroup_reduce whose width is not a power of two")?;
            let (me, _) = gpu::lane()?;
            let all = gpu::exchange(op, frame.operand(op, 0)?)?;
            // the group's values, combined as a tree of pairs (i with i xor 1, then i xor 2, …): the same shape on every thread
            let start = me / width * width;
            let mut level: Vec<Value> = (start..(start + width).min(all.len())).map(|i| all[i].clone()).collect();
            let mut stride = 1;
            while stride < width {
                let mut next = level.clone();
                for i in 0..level.len() {
                    if let Some(other) = level.get(i ^ stride) {
                        // (the lower thread's value first, so the pair is combined the same way from both of its threads)
                        let pair = if i < (i ^ stride) { [level[i].clone(), other.clone()] } else { [other.clone(), level[i].clone()] };
                        next[i] = reduce(frame, ty, &kind, &pair)?;
                    }
                }
                level = next;
                stride *= 2;
            }
            frame.set(op, 0, level[me - start].clone())?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::SHUFFLE => {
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
        GpuOp::ALLOC => {
            let bytes = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "a negative size")?;
            let p = frame.vm.heap().calloc(1, bytes.max(1));
            if p.is_null() {
                return Err("gpu.alloc: out of memory".into());
            }
            frame.set(op, 0, Value::Int(p as i64))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::DEALLOC => {
            let block = frame.operand(op, 0)?.int()? as usize as *mut std::ffi::c_void;
            // SAFETY: the program's word, as `free` says: the block came from `gpu.alloc`
            unsafe { frame.vm.heap().free(block) };
            return Ok(Some(Flow::Next));
        }
        GpuOp::MEMCPY => {
            let (dst, src) = (frame.operand(op, 0)?.int()? as usize, frame.operand(op, 1)?.int()? as usize);
            let bytes = usize::try_from(frame.operand(op, 2)?.int()?).map_err(|_| "a negative size")?;
            // SAFETY: the program says these ranges are its own and do not overlap
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes) };
            return Ok(Some(Flow::Next));
        }
        GpuOp::CREATE_STREAM => {
            static NEXT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(1);
            frame.set(op, 0, Value::Int(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::DESTROY_STREAM | GpuOp::WAIT | GpuOp::WAIT_ON => return Ok(Some(Flow::Next)),
        GpuOp::IS_READY => {
            // Synchronous / already-completed launches report ready immediately.
            frame.set(op, 0, Value::Int(1))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::DEVICE_COUNT => {
            frame.set(op, 0, Value::Int(frame.vm.gpu_device_count() as i64))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::DEVICE_PROP => {
            let idx = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "negative gpu device index")?;
            let prop = frame.attr_name(op, "prop").ok_or("gpu.device_prop has no prop")?;
            let val = match frame.vm.gpu_device_info(idx) {
                None => 0i64,
                Some(info) => match prop.as_str() {
                    "backend" => info.backend as u8 as i64,
                    "kind" => info.kind as u8 as i64,
                    "unified_memory" => i64::from(info.unified_memory),
                    "total_memory" => info.total_memory as i64,
                    "max_threads_per_block" => i64::from(info.max_threads_per_block),
                    "max_block_dim_x" => i64::from(info.max_block_dim[0]),
                    "max_block_dim_y" => i64::from(info.max_block_dim[1]),
                    "max_block_dim_z" => i64::from(info.max_block_dim[2]),
                    "max_grid_dim_x" => i64::from(info.max_grid_dim[0]),
                    "max_grid_dim_y" => i64::from(info.max_grid_dim[1]),
                    "max_grid_dim_z" => i64::from(info.max_grid_dim[2]),
                    "shared_mem_per_block" => i64::from(info.shared_mem_per_block),
                    "subgroup_size" => i64::from(info.subgroup_size),
                    "compute_units" => i64::from(info.compute_units),
                    "has_f16" => i64::from(info.has_f16),
                    "has_f64" => i64::from(info.has_f64),
                    "has_mma" => i64::from(info.has_mma),
                    other => return Err(format!("unknown gpu.device_prop `{other}`")),
                },
            };
            frame.set(op, 0, Value::Int(val))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::DEVICE_NAME => {
            let idx = usize::try_from(frame.operand(op, 0)?.int()?).map_err(|_| "negative gpu device index")?;
            let buf = frame.operand(op, 1)?.int()? as usize as *mut u8;
            let cap = usize::try_from(frame.operand(op, 2)?.int()?).map_err(|_| "negative buffer capacity")?;
            let len = match frame.vm.gpu_device_info(idx) {
                None => 0usize,
                Some(info) => {
                    let bytes = info.name.as_bytes();
                    let n = bytes.len().min(cap);
                    if !buf.is_null() && n > 0 {
                        // SAFETY: caller provides a writable buffer of at least `cap` bytes.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n) };
                    }
                    bytes.len()
                }
            };
            frame.set(op, 0, Value::Int(len as i64))?;
            return Ok(Some(Flow::Next));
        }
        GpuOp::TERMINATOR => return Ok(Some(Flow::Return(None))),
        GpuOp::THREAD_ID | GpuOp::BLOCK_ID | GpuOp::BLOCK_DIM | GpuOp::GRID_DIM | GpuOp::GLOBAL_ID => {}
        _ => return Ok(None),
    }
    let dim = match frame.attr_name(op, "dim").as_deref() {
        Some("x") => 0,
        Some("y") => 1,
        Some("z") => 2,
        _ => return Err(format!("{} needs {{dim = \"x\"}}, \"y\" or \"z\"", frame.op_name())),
    };
    let here = gpu::current()?;
    let n = match op_id {
        GpuOp::THREAD_ID => here.thread[dim],
        GpuOp::BLOCK_ID => here.block[dim],
        GpuOp::BLOCK_DIM => here.block_dim[dim],
        GpuOp::GRID_DIM => here.grid_dim[dim],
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
