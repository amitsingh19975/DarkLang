//! `ptr` in the VM: real memory. Loads and stores go through `vm::memory` (the layout of the type), an `alloca` lives until the function
//! returns, and `ptr.global` data is in the runtime (put there when the source is added, see [`define`]).

use dark_lang_common::runtime::{Runtime, Symbol};

use crate::{
    parser::ir::{
        attr::AttrValue, context::Context, ids::OpId, layout::field_offsets, module::Module,
        types::Type,
    },
    vm::{Flow, Value, VmFrame, memory, num::mask},
};

fn address(frame: &VmFrame<'_>, op: OpId, i: usize) -> Result<usize, String> {
    Ok(frame.operand(op, i)?.int()? as u64 as usize)
}

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.op_name();
    let value = match name {
        "ptr.null" => Value::Int(0),
        "ptr.load" => {
            let ty = frame.result_type(op, 0)?;
            // SAFETY: the program's pointer; a bad one is the program's bug, as in any language with pointers
            unsafe { memory::load(frame.module, frame.ctx, address(frame, op, 0)?, ty)? }
        }
        "ptr.store" => {
            let ty = frame.operand_type(op, 0)?;
            let (value, at) = (frame.operand(op, 0)?, address(frame, op, 1)?);
            // SAFETY: as above
            unsafe { memory::store(frame.module, frame.ctx, at, ty, &value)? };
            return Ok(Some(Flow::Next));
        }
        "ptr.offset" => {
            let Some(AttrValue::Type(elem, _)) = frame.attr(op, "elem") else {
                return Err("ptr.offset has no element type".into());
            };
            let step = memory::size_of(frame.module, frame.ctx, *elem)? as i64;
            let count = frame.operand(op, 1)?.int()?;
            Value::Int((address(frame, op, 0)? as i64).wrapping_add(count.wrapping_mul(step)))
        }
        "ptr.field" => {
            let Some(AttrValue::Type(agg, _)) = frame.attr(op, "type") else {
                return Err("ptr.field has no aggregate type".into());
            };
            let Some(Type::Aggregate { fields, .. }) = frame.ctx.get_type(agg.base()).cloned()
            else {
                return Err("ptr.field of a type that is not an aggregate".into());
            };
            let wanted = match frame.attr(op, "field") {
                Some(AttrValue::Str(s, _)) => *s,
                _ => return Err("ptr.field has no field".into()),
            };
            let index = fields
                .iter()
                .position(|f| f.name == wanted)
                .ok_or("an unknown field")?;
            let offsets = field_offsets(frame.module, frame.ctx, *agg)
                .ok_or("an aggregate with no layout")?;
            Value::Int((address(frame, op, 0)? + offsets[index] as usize) as i64)
        }
        "ptr.to_int" | "ptr.from_int" => {
            let bits = frame.int_bits(frame.result_type(op, 0)?).unwrap_or(64);
            Value::Int((frame.operand(op, 0)?.int()? as u64 & mask(bits)) as i64)
        }
        "ptr.alloca" => {
            let bytes = frame.operand(op, 0)?.int()?;
            Value::Int(frame.alloca(usize::try_from(bytes).map_err(|_| "a negative size")?) as i64)
        }
        "ptr.global_address" => {
            let name = frame
                .attr_name(op, "name")
                .ok_or("ptr.global_address names no global")?;
            match frame.vm.runtime().lookup(&name) {
                Some(Symbol::Data(id)) => {
                    Value::Int(frame.vm.runtime().data_address(id).ok_or("no address")? as i64)
                }
                _ => return Err(format!("no global `{name}`")),
            }
        }
        "ptr.atomic_rmw" => return atomic_rmw(frame, op).map(|()| Some(Flow::Next)),
        "ptr.atomic_cas" => return atomic_cas(frame, op).map(|()| Some(Flow::Next)),
        // a definition: its data went into the runtime when the source was added
        "ptr.global" => return Ok(Some(Flow::Next)),
        _ => return Ok(None),
    };
    frame.set(op, 0, value)?;
    Ok(Some(Flow::Next))
}

/// Puts the bytes of a `ptr.global` in the runtime, where `ptr.global_address` finds them (and the JIT, by symbol).
pub(super) fn define(
    ctx: &Context,
    module: &Module,
    op: OpId,
    runtime: &Runtime,
) -> Result<(), String> {
    if module.get_string(module.op(op).name) != super::static_data::GLOBAL {
        return Ok(());
    }
    let data = super::static_data::global_data(ctx, module, op)?;
    if data.constant {
        runtime.add_data(&data.name, &data.bytes, data.align)?;
    } else {
        let id = runtime.add_zeroed(&data.name, data.bytes.len(), data.align)?;
        // SAFETY: just created, nothing else refers to it yet
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.bytes.as_ptr(),
                runtime.data_address(id).ok_or("no address")? as *mut u8,
                data.bytes.len(),
            )
        };
    }
    Ok(())
}

/// An atomic update of the value at an address: a compare-and-swap loop on the bits, `SeqCst`. The VM's threads (and native code) see one
/// indivisible step. Sizes of 1, 2, 4 and 8 bytes.
fn with_atomic<R>(
    address: usize,
    size: usize,
    f: impl FnOnce(&dyn Fn() -> u64, &dyn Fn(u64, u64) -> Result<u64, u64>) -> R,
) -> Result<R, String> {
    use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};
    if address % size != 0 {
        return Err("an atomic access at an address that is not aligned".into());
    }
    // SAFETY: the program's pointer, aligned for its size; a bad one is the program's bug
    unsafe {
        Ok(match size {
            1 => {
                let a = &*(address as *const AtomicU8);
                f(&|| a.load(SeqCst) as u64, &|old, new| {
                    a.compare_exchange(old as u8, new as u8, SeqCst, SeqCst)
                        .map(u64::from)
                        .map_err(u64::from)
                })
            }
            2 => {
                let a = &*(address as *const AtomicU16);
                f(&|| a.load(SeqCst) as u64, &|old, new| {
                    a.compare_exchange(old as u16, new as u16, SeqCst, SeqCst)
                        .map(u64::from)
                        .map_err(u64::from)
                })
            }
            4 => {
                let a = &*(address as *const AtomicU32);
                f(&|| a.load(SeqCst) as u64, &|old, new| {
                    a.compare_exchange(old as u32, new as u32, SeqCst, SeqCst)
                        .map(u64::from)
                        .map_err(u64::from)
                })
            }
            8 => {
                let a = &*(address as *const AtomicU64);
                f(&|| a.load(SeqCst), &|old, new| {
                    a.compare_exchange(old, new, SeqCst, SeqCst)
                })
            }
            _ => return Err("atomic operations are on values of 1, 2, 4 or 8 bytes".into()),
        })
    }
}

fn scalar_kind(
    frame: &VmFrame<'_>,
    ty: crate::parser::ir::ids::TypeId,
) -> Result<(crate::vm::ffi::Kind, usize), String> {
    let kind = crate::vm::ffi::Kind::of(frame.ctx, ty)?;
    Ok((kind, memory::size_of(frame.module, frame.ctx, ty)?))
}

fn atomic_rmw(frame: &mut VmFrame<'_>, op: OpId) -> Result<(), String> {
    let ty = frame.operand_type(op, 0)?;
    let (kind, size) = scalar_kind(frame, ty)?;
    let (value, at) = (frame.operand(op, 0)?, address(frame, op, 1)?);
    let name = match frame
        .attr_name(op, "kind")
        .ok_or("an atomic update with no kind")?
        .as_str()
    {
        "addf" => "arith.addf",
        "addi" => "arith.addi",
        "assign" => "",
        "maximumf" => "arith.maximumf",
        "maxs" => "arith.maxsi",
        "maxu" => "arith.maxui",
        "minimumf" => "arith.minimumf",
        "mins" => "arith.minsi",
        "minu" => "arith.minui",
        "mulf" => "arith.mulf",
        "muli" => "arith.muli",
        "ori" => "arith.ori",
        "andi" => "arith.andi",
        other => return Err(format!("the atomic update `{other}`")),
    };
    let new_bits = |old_bits: u64| -> Result<u64, String> {
        // SAFETY: a scalar slot
        let old = unsafe {
            crate::vm::boxed::from_raw(
                kind,
                crate::vm::boxed::RawValue {
                    lo: old_bits,
                    hi: 0,
                },
            )
        };
        let new = if name.is_empty() {
            value.clone()
        } else {
            crate::parser::dialects::arith::vm::apply(
                frame,
                op,
                name,
                ty,
                vec![old, value.clone()],
            )?
        };
        Ok(crate::vm::boxed::to_raw(kind, &new, &mut Vec::new())?.lo)
    };
    let old = with_atomic(at, size, |load, cas| -> Result<u64, String> {
        let mut seen = load();
        loop {
            match cas(seen, new_bits(seen)?) {
                Ok(_) => return Ok(seen),
                Err(now) => seen = now,
            }
        }
    })??;
    // SAFETY: a scalar slot
    frame.set(op, 0, unsafe {
        crate::vm::boxed::from_raw(kind, crate::vm::boxed::RawValue { lo: old, hi: 0 })
    })
}

fn atomic_cas(frame: &mut VmFrame<'_>, op: OpId) -> Result<(), String> {
    let ty = frame.operand_type(op, 1)?;
    let (kind, size) = scalar_kind(frame, ty)?;
    let at = address(frame, op, 0)?;
    let bits = |frame: &VmFrame<'_>, i: usize| -> Result<u64, String> {
        Ok(crate::vm::boxed::to_raw(kind, &frame.operand(op, i)?, &mut Vec::new())?.lo)
    };
    let (expected, new) = (bits(frame, 1)?, bits(frame, 2)?);
    let outcome = with_atomic(at, size, |_, cas| cas(expected, new))?;
    let (old, swapped) = match outcome {
        Ok(old) => (old, true),
        Err(old) => (old, false),
    };
    // SAFETY: a scalar slot
    frame.set(op, 0, unsafe {
        crate::vm::boxed::from_raw(kind, crate::vm::boxed::RawValue { lo: old, hi: 0 })
    })?;
    frame.set(op, 1, Value::Int(swapped as i64))
}
