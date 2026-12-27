//! The boxed entry: the one calling convention the VM and the JIT share for now.
//!
//! Every function the VM runs has an entry cell in the shared runtime, and what the cell holds is a C function
//!
//! ```c
//! void f$boxed(RawValue *args, RawValue *ret);
//! ```
//!
//! `args` points at one 16-byte slot per parameter and `ret` at one slot for the result. The types are not in the slots; both sides know
//! the function's signature. A slot holds the value's bits: an integer of up to 64 bits zero extended in `lo`, an `i128` in `lo`/`hi`, a float
//! as its IEEE bits (`f16`/`bf16`/`f32`/`f64` zero extended in `lo`), a pointer as its address. Whatever tier a function is in, its cell holds
//! such a function: the VM's own entry for an interpreted one (a libffi closure that interprets it), the JIT's `f$boxed` wrapper for a
//! compiled one. So VM to native, native to VM and native to native through a cell are the same call, and the physical convention of the
//! function itself (the JIT is free to pick any) stays inside its module. See `dark-lang-mlir` for the wrappers.

use std::sync::Arc;

use rug::{Float, Integer, float::Special};

use crate::parser::ir::types::FloatKind;

use super::{
    Value,
    ffi::{Kind, Signature},
    num::{mask, to_big},
};

/// One slot of the boxed protocol. Native code reads and writes a slot as one `i128`, so `lo` is its low half in memory: first on a little
/// endian machine, second on a big endian one.
#[cfg(target_endian = "little")]
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawValue {
    pub lo: u64,
    pub hi: u64,
}

/// One slot of the boxed protocol (see the little endian one).
#[cfg(target_endian = "big")]
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawValue {
    pub hi: u64,
    pub lo: u64,
}

/// A boxed entry.
pub type BoxedFn = unsafe extern "C" fn(*mut RawValue, *mut RawValue);

/// `arith.maximumf`: a NaN if either is one, and `-0.0` is below `+0.0`. (Rust's `max` leaves the sign of a zero
/// to the target.)
pub(crate) fn float_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { float_maxnum(a, b) }
}

/// `arith.minimumf`, as [`float_maximum`].
pub(crate) fn float_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { float_minnum(a, b) }
}

/// `arith.maxnumf`: the number where one is a NaN, and `-0.0` below `+0.0`.
pub(crate) fn float_maxnum(a: f64, b: f64) -> f64 {
    if a == b { if a.is_sign_positive() { a } else { b } } else { a.max(b) }
}

/// `arith.minnumf`, as [`float_maxnum`].
pub(crate) fn float_minnum(a: f64, b: f64) -> f64 {
    if a == b { if a.is_sign_negative() { a } else { b } } else { a.min(b) }
}

/// `x` (an `f64` holding a value of `f16`) as the 16 IEEE bits.
pub fn f16_bits(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    if x.is_nan() {
        return sign | 0x7E00;
    }
    if x.is_infinite() {
        return sign | 0x7C00;
    }
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    let exponent = a.log2().floor() as i32;
    if exponent < -14 {
        // subnormal: a multiple of 2^-24
        return sign | (a / 2f64.powi(-24)) as u16;
    }
    let mantissa = ((a / 2f64.powi(exponent) - 1.0) * 1024.0) as u16;
    sign | (((exponent + 15) as u16) << 10) | mantissa
}

pub(crate) fn f16_from_bits(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1F) as i32;
    let mantissa = (bits & 0x3FF) as f64;
    sign * match exponent {
        0 => mantissa * 2f64.powi(-24),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

/// Number of 64-bit words of an integer of `bits` bits.
fn words(bits: u32) -> usize {
    (bits as usize).div_ceil(64)
}

/// The words of `n`'s pattern in `bits` bits, least significant first.
fn to_words(n: &Integer, bits: u32) -> Vec<u64> {
    let pattern = n.clone().keep_bits(bits);
    (0..words(bits))
        .map(|i| (pattern.clone() >> (64 * i as u32)).to_u64_wrapping())
        .collect()
}

/// The words an integer wider than 128 bits is passed in (a slot points at them): the bytes memory holds it in, which native code loads as one
/// `iN` (on a little endian machine, its words least significant first).
fn to_memory_words(n: &Integer, bits: u32) -> Result<Box<[u64]>, String> {
    let bytes = super::memory::wide_to_bytes(&n.clone().keep_bits(bits), bits, words(bits) * 8)?;
    Ok(bytes
        .chunks(8)
        .map(|c| u64::from_ne_bytes(c.try_into().expect("8 bytes")))
        .collect())
}

/// The integer of `bits` in words laid out as [`to_memory_words`] lays them out.
fn from_memory_words(words: &[u64], bits: u32) -> Integer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    super::memory::wide_from_bytes(&bytes, bits)
}

fn from_words(words: &[u64], bits: u32) -> Integer {
    let mut n = Integer::new();
    for (i, w) in words.iter().enumerate() {
        n |= Integer::from(*w) << (64 * i as u32);
    }
    n.keep_bits(bits)
}

/// An `f80` (x87: `precision` 64, explicit integer bit) or `f128` (`precision` 113, implicit) as `(sign, biased exponent, significand field)`.
fn encode_float(f: &Float, extended: bool) -> (bool, u32, u128) {
    let (p, stored_fraction): (u32, u32) = if extended { (64, 64) } else { (113, 112) };
    let sign = f.is_sign_negative();
    if f.is_nan() {
        // a quiet NaN
        return (
            sign,
            0x7FFF,
            if extended { 3u128 << 62 } else { 1u128 << 111 },
        );
    }
    if f.is_infinite() {
        return (sign, 0x7FFF, if extended { 1u128 << 63 } else { 0 });
    }
    let Some((m, e)) = f.to_integer_exp() else {
        return (sign, 0, 0);
    };
    if m == 0 {
        return (sign, 0, 0);
    }
    let mut m = m.abs();
    let mut e = e;
    // normalise to exactly `p` significant bits: value = m * 2^e with 2^(p-1) <= m < 2^p
    let length = m.significant_bits();
    if length < p {
        m <<= p - length;
        e -= (p - length) as i32;
    } else if length > p {
        m >>= length - p;
        e += (length - p) as i32;
    }
    let mut biased = e + (p as i32 - 1) + 16383;
    if biased >= 0x7FFF {
        return (sign, 0x7FFF, if extended { 1u128 << 63 } else { 0 });
    }
    if biased <= 0 {
        // subnormal: fewer bits of significand (rounded to nearest, ties to even)
        let shift = (1 - biased) as u32;
        if shift > p + 1 {
            return (sign, 0, 0);
        }
        let dropped = m.clone() & ((Integer::from(1) << shift) - 1);
        m >>= shift;
        let half = Integer::from(1) << (shift - 1);
        if dropped > half || (dropped == half && m.is_odd()) {
            m += 1;
        }
        biased = 0;
        // rounding up may have made it the smallest normal number
        if m.significant_bits() == p {
            biased = 1;
        }
    }
    let field = m.to_u128_wrapping();
    (
        sign,
        biased as u32,
        if extended {
            field
        } else {
            field & ((1u128 << stored_fraction) - 1)
        },
    )
}

fn decode_float(sign: bool, biased: u32, field: u128, extended: bool) -> Float {
    let p: u32 = if extended { 64 } else { 113 };
    let nan_or_inf = biased == 0x7FFF;
    let fraction = if extended {
        field & ((1u128 << 63) - 1)
    } else {
        field
    };
    let magnitude = if nan_or_inf {
        if fraction == 0 {
            Float::with_val(p, Special::Infinity)
        } else {
            Float::with_val(p, Special::Nan)
        }
    } else {
        let (m, e) = if extended {
            (Integer::from(field), biased.max(1) as i32 - 16383 - 63)
        } else if biased == 0 {
            (Integer::from(field), 1 - 16383 - 112)
        } else {
            (
                Integer::from(field | (1u128 << 112)),
                biased as i32 - 16383 - 112,
            )
        };
        let mut x = Float::with_val(p, m);
        x <<= e;
        x
    };
    if sign { -magnitude } else { magnitude }
}

/// The x87 extended bits of a float: the significand (with its explicit leading bit) and the 16 bits of sign and exponent.
pub fn f80_to_bits(f: &Float) -> (u64, u64) {
    let (sign, exponent, field) = encode_float(f, true);
    (field as u64, ((sign as u64) << 15) | exponent as u64)
}

/// The float (of 64 bits of precision) that x87 extended bits are.
pub fn f80_from_bits(lo: u64, hi: u64) -> Float {
    decode_float(hi & 0x8000 != 0, (hi & 0x7FFF) as u32, lo as u128, true)
}

/// The 128 IEEE binary128 bits of a float (as `f128` holds it).
pub fn f128_to_bits(f: &Float) -> u128 {
    let (sign, exponent, field) = encode_float(f, false);
    ((sign as u128) << 127) | ((exponent as u128) << 112) | field
}

/// The float (of 113 bits of precision) that IEEE binary128 bits are.
pub fn f128_from_bits(bits: u128) -> Float {
    decode_float(
        bits >> 127 != 0,
        ((bits >> 112) & 0x7FFF) as u32,
        bits & ((1u128 << 112) - 1),
        false,
    )
}

/// The lanes of a vector value laid out as in memory (`elem.bytes()` each), in words.
fn serialize_lanes(
    elem: super::ffi::Scalar,
    lanes: u32,
    value: &Value,
) -> Result<Vec<u64>, String> {
    let items = value
        .lanes()
        .ok_or("a vector parameter holds a vector value")?;
    if items.len() != lanes as usize {
        return Err(format!(
            "a vector of {} lanes for a type of {lanes}",
            items.len()
        ));
    }
    let size = elem.bytes();
    let mut words = vec![0u64; (size * items.len()).div_ceil(8)];
    let bytes: &mut [u8] = bytemuck_bytes(&mut words);
    for (i, item) in items.iter().enumerate() {
        if let super::ffi::Scalar::Int { bits, .. } = elem {
            if bits > 128 {
                // an integer wider than a slot: its bytes as memory holds it, in the lane's bytes
                let pattern = item.integer()?.keep_bits(bits);
                let lane = super::memory::wide_to_bytes(&pattern, bits, size)?;
                bytes[i * size..(i + 1) * size].copy_from_slice(&lane);
                continue;
            }
        }
        let raw = to_raw(elem.kind(), item, &mut Vec::new())?;
        let v = (u128::from(raw.hi) << 64) | u128::from(raw.lo);
        super::memory::put_uint(&mut bytes[i * size..(i + 1) * size], v, super::memory::NATIVE_LITTLE);
    }
    Ok(words)
}

fn bytemuck_bytes(words: &mut [u64]) -> &mut [u8] {
    // SAFETY: a `u64` slice is also that many times eight bytes
    unsafe {
        std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, std::mem::size_of_val(words))
    }
}

fn lane_from_bytes(elem: super::ffi::Scalar, bytes: &[u8]) -> Value {
    if let super::ffi::Scalar::Int { bits, .. } = elem {
        if bits > 128 {
            return Value::Wide(Arc::new(super::memory::wide_from_bytes(bytes, bits)));
        }
    }
    let v = super::memory::get_uint(&bytes[..elem.bytes().min(16)], super::memory::NATIVE_LITTLE);
    let raw = RawValue {
        lo: v as u64,
        hi: (v >> 64) as u64,
    };
    // SAFETY: a scalar slot: nothing is dereferenced
    unsafe { from_raw(elem.kind(), raw) }
}

/// A value of type `kind` as a slot. An integer wider than 128 bits cannot be in a slot: its words are put in `scratch`, which must stay
/// alive for the call, and the slot points at them.
pub fn to_raw(
    kind: Kind,
    value: &Value,
    scratch: &mut Vec<Box<[u64]>>,
) -> Result<RawValue, String> {
    Ok(match kind {
        Kind::Int { bits, .. } if bits > 128 => {
            let buffer = to_memory_words(&value.integer()?, bits)?;
            let raw = RawValue {
                lo: buffer.as_ptr() as u64,
                hi: 0,
            };
            scratch.push(buffer);
            raw
        }
        Kind::Int { bits, .. } if bits > 64 => {
            let w = to_words(&value.integer()?, bits);
            RawValue {
                lo: w[0],
                hi: w.get(1).copied().unwrap_or(0),
            }
        }
        Kind::Int { bits, .. } => RawValue {
            lo: value.int()? as u64 & mask(bits),
            hi: 0,
        },
        Kind::Narrow(k) => RawValue {
            lo: k.to_storage_bits(value.float()?),
            hi: 0,
        },
        Kind::F16 => RawValue {
            lo: f16_bits(value.float()?) as u64,
            hi: 0,
        },
        Kind::BF16 => RawValue {
            lo: ((value.float()? as f32).to_bits() >> 16) as u64,
            hi: 0,
        },
        Kind::F32 => RawValue {
            lo: (value.float()? as f32).to_bits() as u64,
            hi: 0,
        },
        Kind::F64 => RawValue {
            lo: value.float()?.to_bits(),
            hi: 0,
        },
        Kind::F80 => {
            let (sign, exponent, field) = encode_float(&to_big(value, FloatKind::F80)?, true);
            RawValue {
                lo: field as u64,
                hi: ((sign as u64) << 15) | exponent as u64,
            }
        }
        Kind::F128 => {
            let (sign, exponent, field) = encode_float(&to_big(value, FloatKind::F128)?, false);
            let bits = ((sign as u128) << 127) | ((exponent as u128) << 112) | field;
            RawValue {
                lo: bits as u64,
                hi: (bits >> 64) as u64,
            }
        }
        Kind::Vector { elem, lanes } => {
            let words: Box<[u64]> = serialize_lanes(elem, lanes, value)?.into();
            let raw = RawValue {
                lo: words.as_ptr() as u64,
                hi: 0,
            };
            scratch.push(words);
            raw
        }
        Kind::Memref { rank } => {
            // the descriptor's words, in a buffer the slot points at
            let Value::Struct(fields) = value else {
                return Err("a memref is passed as its descriptor (a struct value)".into());
            };
            let all = descriptor_words(fields)?;
            if all.len() != 3 + 2 * rank {
                return Err(format!(
                    "a descriptor of {} words for a memref of rank {rank}",
                    all.len()
                ));
            }
            let words: Box<[u64]> = all.into_iter().map(|n| n as u64).collect();
            let raw = RawValue {
                lo: words.as_ptr() as u64,
                hi: 0,
            };
            scratch.push(words);
            raw
        }
        Kind::PpcF128 => {
            // double-double: the value is `high + low`, both f64 (the high one the nearest f64 to the value)
            let value = to_big(value, FloatKind::PpcF128)?;
            let high = value.to_f64();
            let low = Float::with_val(106, &value - high).to_f64();
            RawValue {
                lo: high.to_bits(),
                hi: low.to_bits(),
            }
        }
        Kind::Ptr => RawValue {
            lo: value.int()? as u64,
            hi: 0,
        },
        Kind::Void => RawValue::default(),
        // (the signatures of boxed entries are made with `Kind::of_scalar`)
        Kind::Struct(_) => return Err("a struct by value has no slot".into()),
    })
}

/// The value of type `kind` in a slot (an integer wider than 64 bits is a `Wide`, as everywhere in the VM).
///
/// # Safety
/// For an integer wider than 128 bits, or a memref, the slot points at its words, which must be valid.
pub unsafe fn from_raw(kind: Kind, raw: RawValue) -> Value {
    match kind {
        Kind::Int { bits, .. } if bits > 128 => {
            // SAFETY: the caller's contract
            let w = unsafe { std::slice::from_raw_parts(raw.lo as *const u64, words(bits)) };
            Value::Wide(Arc::new(from_memory_words(w, bits)))
        }
        Kind::Int { bits, .. } if bits > 64 => {
            Value::Wide(Arc::new(from_words(&[raw.lo, raw.hi], bits)))
        }
        Kind::Int { bits, .. } => Value::Int((raw.lo & mask(bits)) as i64),
        Kind::Narrow(k) => Value::Float(k.from_storage_bits(raw.lo)),
        Kind::F16 => Value::Float(f16_from_bits(raw.lo as u16)),
        Kind::BF16 => Value::Float(f32::from_bits((raw.lo as u32) << 16) as f64),
        Kind::F32 => Value::Float(f32::from_bits(raw.lo as u32) as f64),
        Kind::F64 => Value::Float(f64::from_bits(raw.lo)),
        Kind::F80 => Value::BigFloat(Arc::new(decode_float(
            raw.hi & 0x8000 != 0,
            (raw.hi & 0x7FFF) as u32,
            raw.lo as u128,
            true,
        ))),
        Kind::F128 => {
            let bits = ((raw.hi as u128) << 64) | raw.lo as u128;
            Value::BigFloat(Arc::new(decode_float(
                bits >> 127 != 0,
                ((bits >> 112) & 0x7FFF) as u32,
                bits & ((1u128 << 112) - 1),
                false,
            )))
        }
        Kind::Vector { elem, lanes } => {
            // SAFETY: the caller's contract: the slot points at the lanes
            let bytes = unsafe {
                std::slice::from_raw_parts(raw.lo as *const u8, elem.bytes() * lanes as usize)
            };
            Value::Vector(Arc::new(
                (0..lanes as usize)
                    .map(|i| lane_from_bytes(elem, &bytes[i * elem.bytes()..]))
                    .collect(),
            ))
        }
        Kind::Memref { rank } => {
            // SAFETY: the caller's contract: the slot points at the descriptor's words
            let words = unsafe { std::slice::from_raw_parts(raw.lo as *const u64, 3 + 2 * rank) };
            let words: Vec<i64> = words.iter().map(|w| *w as i64).collect();
            descriptor_value(&words, rank)
        }
        Kind::PpcF128 => Value::BigFloat(Arc::new(
            Float::with_val(106, f64::from_bits(raw.lo)) + f64::from_bits(raw.hi),
        )),
        Kind::Ptr => Value::Int(raw.lo as i64),
        Kind::Void | Kind::Struct(_) => Value::Int(0),
    }
}

/// The words of a memref descriptor value: `alloc, aligned, offset`, then the `sizes` array and the `strides` array (as MLIR has it),
/// each of which is a struct value of its own, so the words are collected from inside them.
pub fn descriptor_words(fields: &[Value]) -> Result<Vec<i64>, String> {
    let mut words = Vec::new();
    for f in fields {
        match f {
            Value::Struct(inner) => words.extend(descriptor_words(inner)?),
            other => words.push(other.int()?),
        }
    }
    Ok(words)
}

/// The descriptor value of a memref of `rank` from its words: the arrays are values of their own.
pub(crate) fn descriptor_value(words: &[i64], rank: usize) -> Value {
    let mut fields: Vec<Value> = words.iter().take(3).map(|w| Value::Int(*w)).collect();
    if rank > 0 {
        for part in words[3..].chunks(rank) {
            fields.push(Value::Struct(Arc::new(
                part.iter().map(|w| Value::Int(*w)).collect(),
            )));
        }
    }
    Value::Struct(Arc::new(fields))
}

/// Writes a result into the slot `ret`. An integer wider than 128 bits is written into the buffer the caller put in the slot.
///
/// # Safety
/// `ret` is valid; for an integer wider than 128 bits, or a memref, its `lo` points at room for the words.
pub unsafe fn write_ret(kind: Kind, value: &Value, ret: *mut RawValue) -> Result<(), String> {
    match kind {
        Kind::Vector { elem, lanes } => {
            let words = serialize_lanes(elem, lanes, value)?;
            // SAFETY: the caller's contract: `lo` points at room for the lanes
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr() as *const u8,
                    (*ret).lo as *mut u8,
                    elem.bytes() * lanes as usize,
                )
            };
        }
        Kind::Memref { rank } => {
            let Value::Struct(fields) = value else {
                return Err("a memref result is a descriptor (a struct value)".into());
            };
            let words = descriptor_words(fields)?;
            if words.len() != 3 + 2 * rank {
                return Err(format!(
                    "a descriptor of {} words for a memref of rank {rank}",
                    words.len()
                ));
            }
            for (i, word) in words.iter().enumerate() {
                // SAFETY: the caller's contract: `lo` points at room for the descriptor
                unsafe { ((*ret).lo as *mut u64).add(i).write(*word as u64) };
            }
        }
        Kind::Int { bits, .. } if bits > 128 => {
            let w = to_memory_words(&value.integer()?, bits)?;
            // SAFETY: the caller's contract
            unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), (*ret).lo as *mut u64, w.len()) };
        }
        _ => unsafe { *ret = to_raw(kind, value, &mut Vec::new())? },
    }
    Ok(())
}

/// Calls a boxed entry.
///
/// # Safety
/// `entry` must be a boxed function of this signature (the VM's own closure, or a `f$boxed` wrapper of the same function).
pub unsafe fn call(entry: usize, sig: &Signature, args: &[Value]) -> Result<Value, String> {
    if args.len() != sig.params.len() {
        return Err(format!(
            "takes {} arguments, got {}",
            sig.params.len(),
            args.len()
        ));
    }
    let mut scratch = Vec::new();
    let mut slots = args
        .iter()
        .zip(&sig.params)
        .map(|(a, k)| to_raw(*k, a, &mut scratch))
        .collect::<Result<Vec<_>, _>>()?;
    // a function of no parameters still gets a valid pointer
    slots.push(RawValue::default());
    // a result wider than 128 bits is written where the caller says
    let mut room = match sig.ret {
        Kind::Int { bits, .. } if bits > 128 => vec![0u64; words(bits)],
        // a memref result: room for its descriptor
        Kind::Memref { rank } => vec![0u64; 3 + 2 * rank],
        Kind::Vector { elem, lanes } => vec![0u64; (elem.bytes() * lanes as usize).div_ceil(8)],
        _ => Vec::new(),
    };
    let mut ret = RawValue {
        lo: if room.is_empty() {
            0
        } else {
            room.as_mut_ptr() as u64
        },
        hi: 0,
    };
    // SAFETY: the caller's contract
    unsafe { std::mem::transmute::<usize, BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret) };
    // SAFETY: `ret` points at `room` for a wide result
    Ok(unsafe { from_raw(sig.ret, ret) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(kind: Kind, value: &Value) -> Value {
        let mut scratch = Vec::new();
        let raw = to_raw(kind, value, &mut scratch).unwrap();
        unsafe { from_raw(kind, raw) }
    }

    #[test]
    fn slots_round_trip() {
        let int = |bits| Kind::Int { bits, signed: true };
        for (kind, value) in [
            (int(32), Value::Int(0xFFFF_FFFF)),
            (int(8), Value::Int(200)),
            (int(3), Value::Int(5)),
            (int(64), Value::Int(-5)),
            (Kind::F32, Value::Float(0.1f32 as f64)),
            (Kind::F64, Value::Float(-2.5)),
            (Kind::F16, Value::Float(65504.0)),
            (Kind::F16, Value::Float(2f64.powi(-24))),
            (Kind::BF16, Value::Float(1.5)),
            (Kind::Ptr, Value::Int(0x1234)),
        ] {
            let expected = match (kind, &value) {
                (Kind::Int { bits, .. }, Value::Int(n)) => {
                    Value::Int((*n as u64 & mask(bits)) as i64)
                }
                _ => value.clone(),
            };
            assert_eq!(round_trip(kind, &value), expected, "{kind:?}");
        }
        let wide = Value::Wide(Arc::new((Integer::from(1) << 127) + 5));
        assert_eq!(round_trip(int(128), &wide), wide);
        assert_eq!(
            round_trip(int(128), &Value::Int(-1)),
            Value::Wide(Arc::new((Integer::from(1) << 128) - 1))
        );
        // an odd width between 64 and 128, and one wider than 128 (through a buffer)
        let odd = Value::Wide(Arc::new((Integer::from(1) << 99) + 7));
        assert_eq!(round_trip(int(100), &odd), odd);
        let huge = Value::Wide(Arc::new(
            (Integer::from(1) << 250) + (Integer::from(3) << 70) + 1,
        ));
        assert_eq!(round_trip(int(256), &huge), huge);
    }

    #[test]
    fn extended_floats_have_the_ieee_layout() {
        let one_and_a_half = Value::BigFloat(Arc::new(Float::with_val(113, 1.5)));
        let raw = to_raw(Kind::F128, &one_and_a_half, &mut Vec::new()).unwrap();
        assert_eq!(
            (raw.hi, raw.lo),
            (0x3FFF_8000_0000_0000, 0),
            "binary128 1.5"
        );
        let raw = to_raw(
            Kind::F80,
            &Value::BigFloat(Arc::new(Float::with_val(64, 1.0))),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!((raw.hi, raw.lo), (0x3FFF, 0x8000_0000_0000_0000), "x87 1.0");
        for x in [1.5f64, -2.75, 0.1, 1e300, -1e-300, 0.0] {
            for (kind, p) in [(Kind::F128, 113), (Kind::F80, 64)] {
                let value = Value::BigFloat(Arc::new(Float::with_val(p, x)));
                assert_eq!(round_trip(kind, &value), value, "{kind:?} {x}");
            }
        }
        // the precision f64 does not have survives: 1 + 2^-100
        let precise = Value::BigFloat(Arc::new(
            Float::with_val(113, 1) + (Float::with_val(113, 1) >> 100u32),
        ));
        assert_eq!(round_trip(Kind::F128, &precise), precise);
        for special in [Special::Infinity, Special::NegInfinity] {
            let value = Value::BigFloat(Arc::new(Float::with_val(113, special)));
            assert_eq!(round_trip(Kind::F128, &value), value);
        }
        // a double-double: the high f64 and the remainder
        let precise_ppc = Value::BigFloat(Arc::new(
            Float::with_val(106, 1) + (Float::with_val(106, 1) >> 100u32),
        ));
        assert_eq!(round_trip(Kind::PpcF128, &precise_ppc), precise_ppc);
        let Value::BigFloat(nan) = round_trip(
            Kind::F128,
            &Value::BigFloat(Arc::new(Float::with_val(113, Special::Nan))),
        ) else {
            panic!()
        };
        assert!(nan.is_nan());
    }
}
