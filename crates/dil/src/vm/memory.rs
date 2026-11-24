//! Typed memory for the VM: reading and writing a value of an IR type at an address (`llvm.load`, `llvm.store`), by the layout the IR gives the
//! type (`ir::layout`: C rules for a struct, the target's pointer width), so what the VM writes is what native code reads and the other way.
//! Reads and writes are unaligned-safe. Addresses are real addresses: the memory is the program's (allocas, the runtime's data, what the host gave).

use std::sync::Arc;

use super::{
    Value,
    boxed::{RawValue, from_raw, to_raw},
    ffi::Kind,
};
use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    layout::{field_offsets, layout_of},
    module::Module,
    types::{FloatKind, Type, VecDim},
};

/// `vscale`: how many 128-bit granules a scalable vector has on this machine, so `vector<[4]xf32>` is `4 * vscale()` lanes. It is what native code
/// gets: on an Apple M4 the streaming vector length of SME (`hw.optional.arm.sme_max_svl_b`, 64 bytes, so 4), on Linux the SVE vector length
/// (`prctl(PR_SVE_GET_VL)`), 1 where there is neither. `DARK_VSCALE` overrides it (the VM can run any value; native code needs the machine's).
pub fn vscale() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        if let Some(n) = std::env::var("DARK_VSCALE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n >= 1)
        {
            return n;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut bytes: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            let name = c"hw.optional.arm.sme_max_svl_b";
            // SAFETY: a plain sysctl read into a u64
            let status = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    &mut bytes as *mut u64 as *mut std::ffi::c_void,
                    &mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if status == 0 && bytes >= 16 {
                return (bytes / 16) as usize;
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            const HWCAP_SVE: libc::c_ulong = 1 << 22;
            const PR_SVE_GET_VL: libc::c_int = 51;
            // SAFETY: `getauxval` and `prctl` only read
            unsafe {
                if libc::getauxval(libc::AT_HWCAP) & HWCAP_SVE != 0 {
                    let length = libc::prctl(PR_SVE_GET_VL);
                    if length > 0 {
                        return ((length & 0xFFFF) as usize / 16).max(1);
                    }
                }
            }
        }
        1
    })
}

/// Whether scalable vectors run in streaming mode here (SME without SVE: Apple's), which native code enters with `smstart` around a function.
pub fn streaming_sve() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64")) && vscale() >= 1
}

/// The number of lanes of a vector type (a scalable one at `VSCALE`).
pub fn lanes(ctx: &Context, ty: TypeId) -> Option<(usize, TypeId)> {
    match ctx.get_type(ty.base())? {
        Type::Vector { elem, dims } => {
            let mut n = 1usize;
            for d in dims {
                match d {
                    VecDim::Fixed(k) => n = n.checked_mul(*k as usize)?,
                    VecDim::Scalable(k) => n = n.checked_mul(*k as usize * vscale())?,
                    VecDim::Param(_) => return None,
                }
            }
            Some((n, *elem))
        }
        _ => None,
    }
}

/// A vector value of type `ty` from its lanes: a native register when the shape has one (`vm::simd`), else boxed lanes.
pub fn make_vector(ctx: &Context, ty: TypeId, lanes: Vec<Value>) -> Value {
    if let Some((elem, n)) = super::simd::shape(ctx, ty) {
        if n == lanes.len() {
            if let Some(register) = super::simd::Simd::pack(elem, &lanes) {
                return Value::Simd(Arc::new(register));
            }
        }
    }
    Value::Vector(Arc::new(lanes))
}

/// The size of a type in bytes.
pub fn size_of(module: &Module, ctx: &Context, ty: TypeId) -> Result<usize, String> {
    if let Some((n, elem)) = lanes(ctx, ty) {
        return Ok(n * size_of(module, ctx, elem)?);
    }
    if matches!(
        ctx.get_type(ty.base()),
        Some(Type::Float(
            FloatKind::F80 | FloatKind::F128 | FloatKind::PpcF128
        ))
    ) {
        return Ok(16);
    }
    layout_of(module, ctx, ty)
        .map(|l| l.size as usize)
        .ok_or_else(|| {
            "a type with no size in memory (memref values, generics, functions)".to_owned()
        })
}

/// An integer of `bits` (more than 128) from memory: its bytes, the low one first (what the target holds an integer as).
///
/// # Safety
/// `address` must point at `bits.div_ceil(8)` readable bytes.
unsafe fn load_wide(address: usize, bits: u32) -> Value {
    // SAFETY: the caller's contract
    let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, bits.div_ceil(8) as usize) };
    let mut n = rug::Integer::from_digits(bytes, rug::integer::Order::Lsf);
    // the bits of the top byte above `bits` are padding, and the value has none
    n.keep_bits_mut(bits);
    Value::Wide(Arc::new(n))
}

/// Writes an integer of `bits` (more than 128) as its bytes, the low one first, and zero for the padding up to `size`.
///
/// # Safety
/// `address` must point at `size` writable bytes.
unsafe fn store_wide(address: usize, size: usize, bits: u32, value: &Value) -> Result<(), String> {
    let pattern = match value {
        Value::Wide(n) => (**n).clone(),
        // a small value of a wide type: its two's complement pattern at the full width
        Value::Int(n) => {
            let mut n = rug::Integer::from(*n);
            n.keep_bits_mut(bits);
            n
        }
        _ => return Err("an integer wider than 128 bits holds a big integer".into()),
    };
    let digits = pattern.to_digits::<u8>(rug::integer::Order::Lsf);
    if digits.len() > size {
        return Err(format!("a value of {} bytes does not fit an integer of {bits} bits", digits.len()));
    }
    // SAFETY: the caller's contract
    unsafe {
        std::ptr::write_bytes(address as *mut u8, 0, size);
        std::ptr::copy_nonoverlapping(digits.as_ptr(), address as *mut u8, digits.len());
    }
    Ok(())
}

/// Reads a value of type `ty` at `address`.
///
/// # Safety
/// `address` must point at `size_of(ty)` readable bytes.
pub unsafe fn load(
    module: &Module,
    ctx: &Context,
    address: usize,
    ty: TypeId,
) -> Result<Value, String> {
    // with memory checking on, a read is checked against the blocks of the heap first
    if super::heap::active() {
        super::heap::check_access(address, size_of(module, ctx, ty).unwrap_or(1), false)?;
    }
    if let Some((n, elem)) = lanes(ctx, ty) {
        let step = size_of(module, ctx, elem)?;
        // SAFETY: the caller's contract covers every lane
        let items = (0..n)
            .map(|i| unsafe { load(module, ctx, address + i * step, elem) })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(make_vector(ctx, ty, items));
    }
    if let Some(Type::Array { elem, len }) = ctx.get_type(ty.base()).cloned() {
        let step = size_of(module, ctx, elem)?;
        let len = len.value().ok_or("an array of a length that is not known")?;
        // SAFETY: as above
        return Ok(Value::Struct(Arc::new(
            (0..len as usize)
                .map(|i| unsafe { load(module, ctx, address + i * step, elem) })
                .collect::<Result<_, _>>()?,
        )));
    }
    // a complex number: its two parts
    if let Some(Type::Complex(part)) = ctx.get_type(ty.base()).cloned() {
        let step = size_of(module, ctx, part)?;
        // SAFETY: as above
        return Ok(Value::Struct(Arc::new(vec![
            unsafe { load(module, ctx, address, part) }?,
            unsafe { load(module, ctx, address + step, part) }?,
        ])));
    }
    if let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()).cloned() {
        let offsets = field_offsets(module, ctx, ty).ok_or("an aggregate with no layout")?;
        // SAFETY: as above
        return Ok(Value::Struct(Arc::new(
            fields
                .iter()
                .zip(offsets)
                .map(|(f, at)| unsafe { load(module, ctx, address + at as usize, f.ty) })
                .collect::<Result<_, _>>()?,
        )));
    }
    let kind = Kind::of(ctx, ty)?;
    if let Kind::Int { bits, .. } = kind {
        if bits > 128 {
            // SAFETY: the caller's contract covers `size_of(ty)` bytes, which hold the `bits` of the integer
            return Ok(unsafe { load_wide(address, bits as u32) });
        }
    }
    if matches!(kind, Kind::Memref { .. }) {
        return Err(
            "a memref is not read from memory as a value (its descriptor is a struct)".into(),
        );
    }
    let size = size_of(module, ctx, ty)?.min(16);
    let mut bytes = [0u8; 16];
    // SAFETY: the caller's contract
    unsafe { std::ptr::copy_nonoverlapping(address as *const u8, bytes.as_mut_ptr(), size) };
    let raw = RawValue {
        lo: u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")),
        hi: u64::from_le_bytes(bytes[8..].try_into().expect("8 bytes")),
    };
    // SAFETY: a scalar slot: nothing is dereferenced for these kinds
    Ok(unsafe { from_raw(kind, raw) })
}

/// Writes `value`, of type `ty`, at `address`.
///
/// # Safety
/// `address` must point at `size_of(ty)` writable bytes.
pub unsafe fn store(
    module: &Module,
    ctx: &Context,
    address: usize,
    ty: TypeId,
    value: &Value,
) -> Result<(), String> {
    if super::heap::active() {
        super::heap::check_access(address, size_of(module, ctx, ty).unwrap_or(1), true)?;
    }
    if let Some((n, elem)) = lanes(ctx, ty) {
        let items = value.lanes().ok_or("a vector type holds a vector value")?;
        let step = size_of(module, ctx, elem)?;
        for (i, item) in items.iter().take(n).enumerate() {
            // SAFETY: the caller's contract covers every lane
            unsafe { store(module, ctx, address + i * step, elem, item)? };
        }
        return Ok(());
    }
    if let Some(Type::Array { elem, .. }) = ctx.get_type(ty.base()).cloned() {
        let Value::Struct(items) = value else {
            return Err("an array type holds an array value".into());
        };
        let step = size_of(module, ctx, elem)?;
        for (i, item) in items.iter().enumerate() {
            // SAFETY: as above
            unsafe { store(module, ctx, address + i * step, elem, item)? };
        }
        return Ok(());
    }
    if let Some(Type::Complex(part)) = ctx.get_type(ty.base()).cloned() {
        let Value::Struct(items) = value else {
            return Err("a complex type holds two parts".into());
        };
        let step = size_of(module, ctx, part)?;
        for (i, item) in items.iter().take(2).enumerate() {
            // SAFETY: as above
            unsafe { store(module, ctx, address + i * step, part, item)? };
        }
        return Ok(());
    }
    if let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()).cloned() {
        let Value::Struct(items) = value else {
            return Err("a struct type holds a struct value".into());
        };
        let offsets = field_offsets(module, ctx, ty).ok_or("an aggregate with no layout")?;
        for ((f, at), item) in fields.iter().zip(offsets).zip(items.iter()) {
            // SAFETY: as above
            unsafe { store(module, ctx, address + at as usize, f.ty, item)? };
        }
        return Ok(());
    }
    let kind = Kind::of(ctx, ty)?;
    if let Kind::Int { bits, .. } = kind {
        if bits > 128 {
            let size = size_of(module, ctx, ty)?;
            // SAFETY: the caller's contract covers `size_of(ty)` bytes
            return unsafe { store_wide(address, size, bits as u32, value) };
        }
    }
    if matches!(kind, Kind::Memref { .. }) {
        return Err(
            "a memref is not written to memory as a value (its descriptor is a struct)".into(),
        );
    }
    let raw = to_raw(kind, value, &mut Vec::new())?;
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&raw.lo.to_le_bytes());
    bytes[8..].copy_from_slice(&raw.hi.to_le_bytes());
    let size = size_of(module, ctx, ty)?.min(16);
    // SAFETY: the caller's contract
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), address as *mut u8, size) };
    Ok(())
}
