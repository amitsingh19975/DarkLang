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

use rug::Integer;

use super::{
    Value,
    ffi::{Kind, Signature},
    num::mask,
};

/// One slot of the boxed protocol.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawValue {
    pub lo: u64,
    pub hi: u64,
}

/// A boxed entry.
pub type BoxedFn = unsafe extern "C" fn(*mut RawValue, *mut RawValue);

/// `x` (an `f64` holding a value of `f16`) as the 16 IEEE bits.
fn f16_bits(x: f64) -> u16 {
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

fn f16_from_bits(bits: u16) -> f64 {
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

/// A value of type `kind` as a slot.
pub fn to_raw(kind: Kind, value: &Value) -> Result<RawValue, String> {
    Ok(match kind {
        Kind::Int { bits: 128, .. } => {
            let n = value.integer()?;
            let pattern = n.keep_bits(128);
            RawValue { lo: pattern.to_u64_wrapping(), hi: (pattern >> 64u32).to_u64_wrapping() }
        }
        Kind::Int { bits, .. } => RawValue { lo: value.int()? as u64 & mask(bits), hi: 0 },
        Kind::F16 => RawValue { lo: f16_bits(value.float()?) as u64, hi: 0 },
        Kind::BF16 => RawValue { lo: ((value.float()? as f32).to_bits() >> 16) as u64, hi: 0 },
        Kind::F32 => RawValue { lo: (value.float()? as f32).to_bits() as u64, hi: 0 },
        Kind::F64 => RawValue { lo: value.float()?.to_bits(), hi: 0 },
        Kind::Ptr => RawValue { lo: value.int()? as u64, hi: 0 },
        Kind::Void => RawValue::default(),
    })
}

/// The value of type `kind` in a slot (an integer wider than 64 bits is a `Wide`, as everywhere in the VM).
pub fn from_raw(kind: Kind, raw: RawValue) -> Value {
    match kind {
        Kind::Int { bits: 128, .. } => Value::Wide(Arc::new((Integer::from(raw.hi) << 64u32) | Integer::from(raw.lo))),
        Kind::Int { bits, .. } => Value::Int((raw.lo & mask(bits)) as i64),
        Kind::F16 => Value::Float(f16_from_bits(raw.lo as u16)),
        Kind::BF16 => Value::Float(f32::from_bits((raw.lo as u32) << 16) as f64),
        Kind::F32 => Value::Float(f32::from_bits(raw.lo as u32) as f64),
        Kind::F64 => Value::Float(f64::from_bits(raw.lo)),
        Kind::Ptr => Value::Int(raw.lo as i64),
        Kind::Void => Value::Int(0),
    }
}

/// Calls a boxed entry.
///
/// # Safety
/// `entry` must be a boxed function of this signature (the VM's own closure, or a `f$boxed` wrapper of the same function).
pub unsafe fn call(entry: usize, sig: &Signature, args: &[Value]) -> Result<Value, String> {
    if args.len() != sig.params.len() {
        return Err(format!("takes {} arguments, got {}", sig.params.len(), args.len()));
    }
    let mut slots = args.iter().zip(&sig.params).map(|(a, k)| to_raw(*k, a)).collect::<Result<Vec<_>, _>>()?;
    // a function of no parameters still gets a valid pointer
    slots.push(RawValue::default());
    let mut ret = RawValue::default();
    // SAFETY: the caller's contract
    unsafe { std::mem::transmute::<usize, BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret) };
    Ok(from_raw(sig.ret, ret))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_round_trip() {
        let int = |bits| Kind::Int { bits, signed: true };
        for (kind, value) in [
            (int(32), Value::Int(0xFFFF_FFFF)),
            (int(8), Value::Int(200)),
            (int(64), Value::Int(-5)),
            (Kind::F32, Value::Float(0.1f32 as f64)),
            (Kind::F64, Value::Float(-2.5)),
            (Kind::F16, Value::Float(65504.0)),
            (Kind::F16, Value::Float(2f64.powi(-24))),
            (Kind::BF16, Value::Float(1.5)),
            (Kind::Ptr, Value::Int(0x1234)),
        ] {
            let back = from_raw(kind, to_raw(kind, &value).unwrap());
            let expected = match (kind, &value) {
                (Kind::Int { bits, .. }, Value::Int(n)) => Value::Int((*n as u64 & mask(bits)) as i64),
                _ => value.clone(),
            };
            assert_eq!(back, expected, "{kind:?}");
        }
        let wide = Value::Wide(Arc::new((Integer::from(1) << 127) + 5));
        assert_eq!(from_raw(int(128), to_raw(int(128), &wide).unwrap()), wide);
        assert_eq!(from_raw(int(128), to_raw(int(128), &Value::Int(-1)).unwrap()), Value::Wide(Arc::new((Integer::from(1) << 128) - 1)));
    }
}
