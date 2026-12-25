//! The memory ops of `llvm` in the VM: real memory. Loads and stores go through `vm::memory` (the layout of the type), an `alloca` lives until the
//! function returns, and `llvm.mlir.global` data is in the runtime (put there when the source is added, see [`define`]).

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

/// An integer attribute, written plain or with a type (`8 : i64`).
pub(super) fn int_of(ctx: &Context, module: &Module, value: &AttrValue) -> Option<i128> {
    match value {
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            _ => None,
        },
        _ => None,
    }
}

/// The indices of a `getelementptr`: `None` for one that is an operand.
pub(crate) fn raw_indices(
    ctx: &Context,
    module: &Module,
    value: &AttrValue,
) -> Option<Vec<Option<i64>>> {
    let (AttrValue::DenseArray { values, .. } | AttrValue::List(values, _)) = value else {
        return None;
    };
    values
        .iter()
        .map(|v| {
            let n = int_of(ctx, module, v)?;
            Some((n != i128::from(i32::MIN)).then_some(n as i64))
        })
        .collect()
}

/// The byte offset a `getelementptr` of `elem` with these indices moves by.
pub(crate) fn gep_offset(
    ctx: &Context,
    module: &Module,
    elem: crate::parser::ir::ids::TypeId,
    indices: &[i64],
) -> Result<i64, String> {
    let Some((first, rest)) = indices.split_first() else {
        return Ok(0);
    };
    let mut at = first.wrapping_mul(memory::size_of(module, ctx, elem)? as i64);
    let mut current = elem;
    for &i in rest {
        match ctx.get_type(current.base()).cloned() {
            Some(Type::Struct { fields, .. }) => {
                let field = fields.get(i as usize).ok_or("a field out of range")?;
                let offsets =
                    field_offsets(module, ctx, current).ok_or("an aggregate with no layout")?;
                at += offsets[i as usize] as i64;
                current = field.ty;
            }
            Some(Type::Array { elem, .. }) => {
                at = at.wrapping_add(i.wrapping_mul(memory::size_of(module, ctx, elem)? as i64));
                current = elem;
            }
            _ => return Err("an index into a type that has no parts".into()),
        }
    }
    Ok(at)
}

use super::LlvmOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    if frame.op_name() == "llvm.intr.debugtrap" {
        return Ok(Some(Flow::Next));
    }
    if frame.op_name() == "llvm.intr.memcpy" {
        let dst = address(frame, op, 0)?;
        let src = address(frame, op, 1)?;
        let len = frame.operand(op, 2)?.int()? as u64 as usize;
        if len > 0 {
            if frame.vm.heap().checking() {
                frame.vm.heap().mark_init(dst, len);
            }
            if dst != src {
                // SAFETY: caller's non-overlapping pointers in VM memory
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
        }
        return Ok(Some(Flow::Next));
    }
    let value = match frame.op_id() {
        LlvmOp::LOAD => {
            let ty = frame.result_type(op, 0)?;
            // SAFETY: the program's pointer; a bad one is the program's bug, as in any language with pointers
            unsafe { memory::load(frame.module, frame.ctx, address(frame, op, 0)?, ty)? }
        }
        LlvmOp::STORE => {
            let ty = frame.operand_type(op, 0)?;
            let (value, at) = (frame.operand(op, 0)?, address(frame, op, 1)?);
            // SAFETY: as above
            unsafe { memory::store(frame.module, frame.ctx, at, ty, &value)? };
            return Ok(Some(Flow::Next));
        }
        LlvmOp::GEP => {
            let Some(AttrValue::Type(elem, _)) = frame.attr(op, "elem_type") else {
                return Err("llvm.getelementptr has no element type".into());
            };
            let elem = *elem;
            let raw = frame
                .attr(op, "rawConstantIndices")
                .and_then(|a| raw_indices(frame.ctx, frame.module, a))
                .ok_or("llvm.getelementptr has no indices")?;
            let mut next_operand = 1;
            let mut indices = Vec::with_capacity(raw.len());
            for r in raw {
                indices.push(match r {
                    Some(n) => n,
                    None => {
                        next_operand += 1;
                        frame.operand(op, next_operand - 1)?.int()?
                    }
                });
            }
            let by = gep_offset(frame.ctx, frame.module, elem, &indices)?;
            Value::Int((address(frame, op, 0)? as i64).wrapping_add(by))
        }
        LlvmOp::PTRTOINT | LlvmOp::INTTOPTR => {
            let bits = frame.int_bits(frame.result_type(op, 0)?).unwrap_or(64);
            Value::Int((frame.operand(op, 0)?.int()? as u64 & mask(bits)) as i64)
        }
        LlvmOp::ALLOCA => {
            let Some(AttrValue::Type(elem, _)) = frame.attr(op, "elem_type") else {
                return Err("llvm.alloca has no element type".into());
            };
            let each = memory::size_of(frame.module, frame.ctx, *elem)? as i64;
            let bytes = frame.operand(op, 0)?.int()?.wrapping_mul(each);
            Value::Int(frame.alloca(usize::try_from(bytes).map_err(|_| "a negative size")?) as i64)
        }
        LlvmOp::MLIR_ADDRESSOF => {
            let name = frame
                .attr_name(op, "global_name")
                .ok_or("llvm.mlir.addressof names no global")?;
            match frame.vm.runtime().lookup(&name) {
                Some(Symbol::Data(id)) => {
                    Value::Int(frame.vm.runtime().data_address(id).ok_or("no address")? as i64)
                }
                _ => return Err(format!("no global `{name}`")),
            }
        }
        LlvmOp::ATOMICRMW => return atomic_rmw(frame, op).map(|()| Some(Flow::Next)),
        LlvmOp::CMPXCHG => return atomic_cas(frame, op).map(|()| Some(Flow::Next)),
        LlvmOp::INTR_MEMCPY => {
            let dst = address(frame, op, 0)?;
            let src = address(frame, op, 1)?;
            let len = frame.operand(op, 2)?.int()? as u64 as usize;
            if len > 0 && dst != src {
                // SAFETY: caller's non-overlapping pointers in VM memory
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
            return Ok(Some(Flow::Next));
        }
        // a definition: its data went into the runtime when the source was added
        LlvmOp::MLIR_GLOBAL | LlvmOp::INTR_PREFETCH => return Ok(Some(Flow::Next)),
        LlvmOp::INLINE_ASM => {
            let args = frame.operands(op)?;
            let out = frame.vm.run_llvm_inline_asm(frame.ctx, frame.module, op, &args)?;
            for (i, val) in out.into_iter().enumerate() {
                frame.set(op, i, val)?;
            }
            return Ok(Some(Flow::Next));
        }
        _ => return Ok(None),
    };
    frame.set(op, 0, value)?;
    Ok(Some(Flow::Next))
}

/// Puts the bytes of an `llvm.mlir.global` in the runtime, where `llvm.mlir.addressof` finds them (and the JIT, by symbol).
pub(super) fn define(
    ctx: &Context,
    module: &Module,
    op: OpId,
    runtime: &Runtime,
) -> Result<(), String> {
    if module.op(op).op_id != LlvmOp::MLIR_GLOBAL {
        return Ok(());
    }
    let data = super::memory::global_data(ctx, module, op)?;
    if data.thread_local {
        runtime.add_thread_local(&data.name, &data.bytes, data.align)?;
    } else if data.constant {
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

/// Writes into the data of an `llvm.mlir.global` the addresses its relocations name (`relocs`): of functions, which are C pointers to them, and of other
/// globals. A table of function pointers is data that is written once, here, when every function of the source is there.
pub(super) fn relocate(
    ctx: &Context,
    module: &Module,
    op: OpId,
    runtime: &Runtime,
    resolve: &mut dyn FnMut(&str) -> Result<usize, String>,
) -> Result<(), String> {
    if module.get_string(module.op(op).name) != "llvm.mlir.global" {
        return Ok(());
    }
    let relocs = super::memory::relocations(ctx, module, op)?;
    if relocs.is_empty() {
        return Ok(());
    }
    let name = module.get_ident(module.op(op).sym_name);
    let Some(Symbol::Data(id)) = runtime.lookup(name) else {
        return Err(format!("the global `{name}` has no data to relocate"));
    };
    let base = runtime.template_address(id).ok_or("no address")?;
    let width = module.target.pointer_width() as usize / 8;
    for r in relocs {
        match resolve(&r.symbol) {
            Ok(address) => write_address(base + r.offset, (address as i64).wrapping_add(r.addend) as u64, width),
            // a source added later may define it: the address is written then
            Err(e) if e.starts_with(crate::parser::ir::dialect::dialect::UNDEFINED_SYMBOL) => {
                runtime.defer_relocation(dark_lang_common::runtime::PendingReloc {
                    data: name.to_owned(),
                    offset: r.offset,
                    symbol: r.symbol,
                    addend: r.addend,
                    width,
                });
            }
            Err(e) => return Err(format!("the relocation of `{name}` at byte {}: {e}", r.offset)),
        }
    }
    Ok(())
}

/// Writes `address` as `width` bytes in the machine's order at `at`, inside the data of a global.
pub(crate) fn write_address(at: usize, address: u64, width: usize) {
    let mut bytes = [0u8; 8];
    crate::vm::memory::put_uint(&mut bytes[..width], u128::from(address), crate::vm::memory::NATIVE_LITTLE);
    // SAFETY: inside the data of the global (its relocations were checked against its size)
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, width) };
}

/// Striped lock table used by the VM for 16-byte (`i128`) atomic updates when stable Rust lacks `AtomicU128`.
fn atomic128_lock(address: usize) -> &'static std::sync::Mutex<()> {
    use std::sync::{Mutex, OnceLock};
    static STRIPES: OnceLock<[Mutex<()>; 64]> = OnceLock::new();
    let table = STRIPES.get_or_init(|| std::array::from_fn(|_| Mutex::new(())));
    &table[(address >> 4) & 63]
}

/// An atomic update of the value at an address: a compare-and-swap loop on the bits, `SeqCst`. The VM's threads (and native code) see one
/// indivisible step. Sizes of 1, 2, 4, 8, and 16 bytes.
fn with_atomic<R>(
    address: usize,
    size: usize,
    f: impl FnOnce(&dyn Fn() -> u128, &dyn Fn(u128, u128) -> Result<u128, u128>) -> R,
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
                f(&|| a.load(SeqCst) as u128, &|old, new| {
                    a.compare_exchange(old as u8, new as u8, SeqCst, SeqCst)
                        .map(u128::from)
                        .map_err(u128::from)
                })
            }
            2 => {
                let a = &*(address as *const AtomicU16);
                f(&|| a.load(SeqCst) as u128, &|old, new| {
                    a.compare_exchange(old as u16, new as u16, SeqCst, SeqCst)
                        .map(u128::from)
                        .map_err(u128::from)
                })
            }
            4 => {
                let a = &*(address as *const AtomicU32);
                f(&|| a.load(SeqCst) as u128, &|old, new| {
                    a.compare_exchange(old as u32, new as u32, SeqCst, SeqCst)
                        .map(u128::from)
                        .map_err(u128::from)
                })
            }
            8 => {
                let a = &*(address as *const AtomicU64);
                f(&|| a.load(SeqCst) as u128, &|old, new| {
                    a.compare_exchange(old as u64, new as u64, SeqCst, SeqCst)
                        .map(u128::from)
                        .map_err(u128::from)
                })
            }
            16 => {
                let _guard = atomic128_lock(address).lock().unwrap_or_else(|e| e.into_inner());
                let p = address as *mut u128;
                f(&|| std::ptr::read(p), &|old, new| {
                    let cur = std::ptr::read(p);
                    if cur == old {
                        std::ptr::write(p, new);
                        Ok(cur)
                    } else {
                        Err(cur)
                    }
                })
            }
            _ => return Err("atomic operations are on values of 1, 2, 4, 8 or 16 bytes".into()),
        })
    }
}

fn scalar_kind(
    frame: &VmFrame<'_>,
    ty: crate::parser::ir::ids::TypeId,
) -> Result<(crate::vm::ffi::Kind, usize), String> {
    let kind = crate::vm::ffi::Kind::of_scalar(frame.ctx, ty)?;
    Ok((kind, memory::size_of(frame.module, frame.ctx, ty)?))
}

/// The `arith` op an atomic update of LLVM's `bin_op` is (`""` for a plain exchange).
pub(super) fn update_op(code: i128) -> Option<&'static str> {
    Some(match code {
        0 => "",
        1 => "arith.addi",
        3 => "arith.andi",
        4 => "nand",
        5 => "arith.ori",
        6 => "arith.xori",
        7 => "arith.maxsi",
        8 => "arith.minsi",
        9 => "arith.maxui",
        10 => "arith.minui",
        11 => "arith.addf",
        12 => "arith.subf",
        13 => "arith.maxnumf",
        14 => "arith.minnumf",
        15 => "uinc_wrap",
        16 => "udec_wrap",
        17 => "usub_cond",
        18 => "usub_sat",
        19 => "arith.maximumf",
        20 => "arith.minimumf",
        2 => "arith.subi",
        _ => return None,
    })
}

fn atomic_rmw(frame: &mut VmFrame<'_>, op: OpId) -> Result<(), String> {
    // `llvm.atomicrmw %ptr, %value`
    let ty = frame.operand_type(op, 1)?;
    let (kind, size) = scalar_kind(frame, ty)?;
    let (value, at) = (frame.operand(op, 1)?, address(frame, op, 0)?);
    let code = frame
        .attr(op, "bin_op")
        .and_then(|a| int_of(frame.ctx, frame.module, a))
        .ok_or("an atomic update with no bin_op")?;
    let name = update_op(code).ok_or_else(|| format!("the atomic update {code}"))?;
    let new_bits = |old_bits: u128| -> Result<u128, String> {
        // SAFETY: a scalar slot
        let old = unsafe {
            crate::vm::boxed::from_raw(
                kind,
                crate::vm::boxed::RawValue {
                    lo: old_bits as u64,
                    hi: (old_bits >> 64) as u64,
                },
            )
        };
        if matches!(name, "nand" | "uinc_wrap" | "udec_wrap" | "usub_cond" | "usub_sat") {
            let rv = crate::vm::boxed::to_raw(kind, &value, &mut Vec::new())?;
            let val_bits = u128::from(rv.lo) | (u128::from(rv.hi) << 64);
            let mask = if size >= 16 { u128::MAX } else { (1u128 << (size * 8)) - 1 };
            let old_u = old_bits & mask;
            let val_u = val_bits & mask;
            let next = match name {
                "nand" => !(old_u & val_u),
                "uinc_wrap" => if old_u >= val_u { 0 } else { old_u + 1 },
                "udec_wrap" => if old_u == 0 || old_u > val_u { val_u } else { old_u - 1 },
                "usub_cond" => if old_u >= val_u { old_u - val_u } else { old_u },
                "usub_sat" => old_u.saturating_sub(val_u),
                _ => unreachable!(),
            };
            return Ok(next & mask);
        }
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
        let rv = crate::vm::boxed::to_raw(kind, &new, &mut Vec::new())?;
        Ok(u128::from(rv.lo) | (u128::from(rv.hi) << 64))
    };
    let old = with_atomic(at, size, |load, cas| -> Result<u128, String> {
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
        crate::vm::boxed::from_raw(
            kind,
            crate::vm::boxed::RawValue {
                lo: old as u64,
                hi: (old >> 64) as u64,
            },
        )
    })
}

fn atomic_cas(frame: &mut VmFrame<'_>, op: OpId) -> Result<(), String> {
    let ty = frame.operand_type(op, 1)?;
    let (kind, size) = scalar_kind(frame, ty)?;
    let at = address(frame, op, 0)?;
    let bits = |frame: &VmFrame<'_>, i: usize| -> Result<u128, String> {
        let rv = crate::vm::boxed::to_raw(kind, &frame.operand(op, i)?, &mut Vec::new())?;
        Ok(u128::from(rv.lo) | (u128::from(rv.hi) << 64))
    };
    let (expected, new) = (bits(frame, 1)?, bits(frame, 2)?);
    let outcome = with_atomic(at, size, |_, cas| cas(expected, new))?;
    let (old, swapped) = match outcome {
        Ok(old) => (old, true),
        Err(old) => (old, false),
    };
    // SAFETY: a scalar slot
    let old = unsafe {
        crate::vm::boxed::from_raw(
            kind,
            crate::vm::boxed::RawValue {
                lo: old as u64,
                hi: (old >> 64) as u64,
            },
        )
    };
    // `{old, swapped}`, as the struct MLIR gives
    frame.set(
        op,
        0,
        Value::Struct(std::sync::Arc::new(vec![old, Value::Int(swapped as i64)])),
    )
}
