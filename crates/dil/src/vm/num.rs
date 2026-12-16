//! Numbers for the VM: integers of any width and floats of every width, so an op reads and writes values the way its type says.
//!
//! * An integer of up to 64 bits lives in an `i64`; the bits above its width are ignored on reading and zero on writing, so `i32` addition
//!   wraps at 32 bits and `ult` compares the low 32 bits. A wider integer is a non-negative `rug::Integer` (the two's complement pattern).
//! * A float of up to 64 bits is an `f64` rounded to its type after every operation (`f32`, `f16` and `bf16` too: an `f64` has more than twice
//!   their precision, so rounding each result of `+ - * /` once gives the correctly rounded answer). `f80` and `f128` are `rug::Float`s of 64 and
//!   113 bits; their exponent range is MPFR's, not the type's (overflow to infinity and subnormals are not emulated).

use std::sync::Arc;

use rug::{Float, Integer, Rational, ops::Pow};

use super::Value;
use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    types::{FloatKind, Type},
};

/// The width of an integer type (`index` is `index_bits`).
pub fn int_bits(ctx: &Context, ty: TypeId, index_bits: u32) -> Option<u32> {
    match ctx.get_type(ty.base())? {
        Type::Integer(b) => Some(*b),
        Type::Index => Some(index_bits),
        _ => None,
    }
}

pub fn float_kind(ctx: &Context, ty: TypeId) -> Option<FloatKind> {
    match ctx.get_type(ty.base())? {
        Type::Float(k) => Some(*k),
        _ => None,
    }
}

/// Bits of precision of a float type.
pub fn precision(kind: FloatKind) -> Result<u32, String> {
    Ok(match kind {
        FloatKind::F16 => 11,
        FloatKind::BF16 => 8,
        FloatKind::F32 => 24,
        FloatKind::F64 => 53,
        FloatKind::F80 => 64,
        FloatKind::F128 => 113,
        // double-double: a pair of f64 whose sum is the value; computed with 106 bits and split again (see `boxed`)
        FloatKind::PpcF128 => 106,
        other => other.format().map_or(53, |f| f.precision()),
    })
}

pub fn is_big(kind: FloatKind) -> bool {
    matches!(kind, FloatKind::F80 | FloatKind::F128 | FloatKind::PpcF128)
}

pub fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// The low `bits` of `n`, sign extended.
pub fn sext(n: i64, bits: u32) -> i64 {
    if bits == 0 || bits >= 64 {
        n
    } else {
        (n << (64 - bits)) >> (64 - bits)
    }
}

/// The low `bits` of `n`.
pub fn zext(n: i64, bits: u32) -> u64 {
    n as u64 & mask(bits)
}

/// The pattern of `x` in `bits` bits as a value (`x` may be negative: two's complement).
pub fn from_integer(x: Integer, bits: u32) -> Value {
    let pattern = x.keep_bits(bits);
    if bits <= 64 {
        Value::Int(pattern.to_u64_wrapping() as i64)
    } else {
        Value::Wide(Arc::new(pattern))
    }
}

/// The unsigned meaning of an integer value of `bits` bits.
pub fn unsigned(value: &Value, bits: u32) -> Result<Integer, String> {
    Ok(match value {
        Value::Int(n) if bits <= 64 => Integer::from(zext(*n, bits)),
        other => other.integer()?.keep_bits(bits),
    })
}

/// The signed meaning of an integer value of `bits` bits.
pub fn signed(value: &Value, bits: u32) -> Result<Integer, String> {
    Ok(match value {
        Value::Int(n) if bits <= 64 => Integer::from(sext(*n, bits)),
        other => {
            let pattern = other.integer()?.keep_bits(bits);
            if bits > 0 && pattern.get_bit(bits - 1) {
                pattern - (Integer::from(1) << bits)
            } else {
                pattern
            }
        }
    })
}

/// Whether `x` is a value an integer of `bits` bits can hold, as signed or as unsigned.
pub fn fits(x: &Integer, bits: u32) -> bool {
    let low = -(Integer::from(1) << bits.saturating_sub(1));
    let high = Integer::from(1) << bits;
    *x >= low && *x < high
}

/// `x` rounded to a float with `precision` bits of significand and the exponent range given (`emin` is the smallest normal exponent, `max` the
/// largest finite value): nearest, ties to even, subnormals, overflow to infinity.
fn round_small(x: f64, precision: u32, emin: i32, max: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let exponent = (x.abs().log2().floor() as i32).max(emin);
    // the spacing of the values near x: exact powers of two, so the division and product are exact
    let quantum = 2f64.powi(exponent - (precision as i32 - 1));
    let scaled = x / quantum;
    let rounded = scaled.round_ties_even() * quantum;
    if rounded.abs() > max {
        f64::INFINITY.copysign(x)
    } else {
        rounded
    }
}

/// A result of the float type `kind` held in an `f64`.
pub fn round(kind: FloatKind, x: f64) -> f64 {
    match kind {
        FloatKind::F16 => round_small(x, 11, -14, 65504.0),
        FloatKind::BF16 => round_small(x, 8, -126, 3.3895313892515355e38),
        FloatKind::F32 => x as f32 as f64,
        // the 8-bit, 6-bit and 4-bit floats and tf32
        other => match other.format() {
            Some(format) => format.round(x),
            None => x,
        },
    }
}

/// A float value as a big float of `kind`'s precision.
pub fn to_big(value: &Value, kind: FloatKind) -> Result<Float, String> {
    let p = precision(kind)?;
    Ok(match value {
        Value::Float(f) => Float::with_val(p, *f),
        Value::BigFloat(b) => Float::with_val(p, &**b),
        Value::Int(_) | Value::Wide(_) | Value::Struct(_) | Value::Vector(_) | Value::Simd(_) => {
            return Err("expected a float".into());
        }
    })
}

/// A float of `kind` as a value: small kinds in an `f64`, big ones as a `Float`.
pub fn float_value(kind: FloatKind, big: Float) -> Result<Value, String> {
    if is_big(kind) {
        Ok(Value::BigFloat(Arc::new(big)))
    } else {
        Ok(Value::Float(round(kind, big.to_f64())))
    }
}

/// Converts an `f64` into a VM float value of `kind` (`Value::BigFloat` for `f80`/`f128`).
pub fn float_from_f64(kind: FloatKind, x: f64) -> Result<Value, String> {
    if is_big(kind) {
        Ok(Value::BigFloat(Arc::new(Float::with_val(precision(kind)?, x))))
    } else {
        Ok(Value::Float(round(kind, x)))
    }
}

/// Converts a signed 128-bit integer into a VM float value of `kind` with single rounding.
pub fn float_from_i128(kind: FloatKind, x: i128) -> Result<Value, String> {
    float_value(kind, Float::with_val(precision(kind)?, x))
}

/// The float a literal `mantissa * 10^exponent` (or `* 2^exponent`) is, in `kind`.
pub fn literal(
    kind: FloatKind,
    mantissa: &Integer,
    exponent: &Integer,
    decimal: bool,
) -> Result<Value, String> {
    let e = exponent
        .to_i32()
        .filter(|e| e.abs() <= 20_000)
        .ok_or("a float literal with an exponent that large")?;
    let base = Integer::from(if decimal { 10 } else { 2 });
    let scale = Integer::from(base.pow(e.unsigned_abs()));
    let ratio = if e >= 0 {
        Rational::from((mantissa.clone() * scale, Integer::from(1)))
    } else {
        Rational::from((mantissa.clone(), scale))
    };
    let p = precision(kind)?;
    // rounded once, to nearest, at the type's precision (`Rational::to_f64` rounds toward zero)
    let nearest = Float::with_val(p, &ratio);
    Ok(if is_big(kind) {
        Value::BigFloat(Arc::new(nearest))
    } else {
        Value::Float(round(kind, nearest.to_f64()))
    })
}

/// The integer an op gets from a float (round toward zero); NaN, infinity and out of range are errors (the IR calls them poison).
pub fn to_integer(value: &Value, kind: FloatKind) -> Result<Integer, String> {
    let big = to_big(value, if is_big(kind) { kind } else { FloatKind::F64 })?;
    big.to_integer_round(rug::float::Round::Zero)
        .map(|(i, _)| i)
        .ok_or_else(|| "a float that is not finite converted to an integer".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_integers_wrap_and_extend_by_width() {
        assert_eq!(sext(0xFF, 8), -1);
        assert_eq!(sext(0x7F, 8), 127);
        assert_eq!(zext(-1, 32), 0xFFFF_FFFF);
        assert_eq!(sext(-5, 64), -5);
    }

    #[test]
    fn wide_integers_keep_their_pattern() {
        let w = from_integer(Integer::from(-1), 100);
        assert_eq!(signed(&w, 100).unwrap(), -1);
        assert_eq!(unsigned(&w, 100).unwrap(), (Integer::from(1) << 100) - 1);
    }

    #[test]
    fn small_floats_round_like_the_hardware_types() {
        assert_eq!(round(FloatKind::F16, 65520.0), f64::INFINITY);
        assert_eq!(round(FloatKind::F16, 65504.0), 65504.0);
        assert_eq!(round(FloatKind::F16, 1.0 + 2f64.powi(-12)), 1.0);
        assert_eq!(round(FloatKind::F16, 2f64.powi(-24)), 2f64.powi(-24)); // the smallest subnormal
        assert_eq!(round(FloatKind::F16, 2f64.powi(-26)), 0.0);
        assert_eq!(round(FloatKind::BF16, 1.0 + 2f64.powi(-9)), 1.0);
        assert_eq!(round(FloatKind::F32, 0.1), 0.1f32 as f64);
    }
}

/// The zero of a type, for a value that has none to give (`ub.poison`): an integer, a float, a pointer, or a struct, array, or vector of those.
pub fn zero_value(ctx: &Context, ty: TypeId, index_bits: u32) -> Result<Value, String> {
    use crate::parser::ir::types::{Dim, Type, VecDim};
    use std::sync::Arc;
    let base = ty.base();
    match ctx.get_type(base).cloned() {
        Some(Type::Integer(bits) | Type::Signed(bits) | Type::Unsigned(bits)) if bits > 64 => {
            Ok(Value::Wide(Arc::new(Integer::new())))
        }
        Some(
            Type::Integer(_)
            | Type::Signed(_)
            | Type::Unsigned(_)
            | Type::Index
            | Type::Ptr,
        ) => {
            let _ = index_bits;
            Ok(Value::Int(0))
        }
        Some(Type::Float(kind)) => {
            if is_big(kind) {
                float_value(kind, Float::with_val(precision(kind)?, 0))
            } else {
                Ok(Value::Float(0.0))
            }
        }
        Some(Type::Struct {
            fields,
            ..
        }) => Ok(Value::Struct(Arc::new(
            fields
                .iter()
                .map(|f| zero_value(ctx, f.ty, index_bits))
                .collect::<Result<Vec<_>, _>>()?,
        ))),
        Some(Type::Array {
            elem,
            len: Dim::Fixed(n),
        }) => {
            let item = zero_value(ctx, elem, index_bits)?;
            Ok(Value::Struct(Arc::new(vec![item; n as usize])))
        }
        Some(Type::Complex(elem)) => {
            let z = zero_value(ctx, elem, index_bits)?;
            Ok(Value::Struct(Arc::new(vec![z.clone(), z])))
        }
        Some(Type::Vector { elem, dims }) if !dims.is_empty() => {
            let mut total = 1usize;
            for dim in dims.iter() {
                let len = match *dim {
                    VecDim::Fixed(n) => n as usize,
                    VecDim::Scalable(n) => n as usize * crate::vm::memory::vscale(),
                    VecDim::Param(_) => return Err("a poison vector of generic dimension".into()),
                };
                total = total.checked_mul(len).ok_or("a poison vector too large")?;
            }
            let lane = zero_value(ctx, elem, index_bits)?;
            Ok(Value::Vector(Arc::new(vec![lane; total])))
        }
        _ => Err("a poison value of this type".into()),
    }
}
