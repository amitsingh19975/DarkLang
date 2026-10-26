//! Scalar semantics of the `arith` ops. Integers wrap at their width; division and shifts that
//! have no defined result trap instead of picking one.

use std::cmp::Ordering;

use crate::parser::ir::types::{FloatKind, Type};

use super::{
    Trap,
    value::{Value, sign_extend},
};

fn type_error(op: &str) -> Trap {
    Trap::Type(format!("{op}: operands of the wrong type"))
}

pub fn binary_int(op: &str, a: &Value, b: &Value) -> Result<Value, Trap> {
    let (Value::Int { bits, value: x }, Value::Int { bits: bb, value: y }) = (a, b) else {
        return Err(type_error(op));
    };
    if bits != bb {
        return Err(type_error(op));
    }
    let bits = *bits;
    let (x, y) = (*x, *y);
    let (sx, sy) = (sign_extend(bits, x), sign_extend(bits, y));
    let min = if bits >= 128 { i128::MIN } else { -(1i128 << (bits - 1)) };
    let shift = |amount: u128| -> Result<u32, Trap> {
        if amount >= bits as u128 {
            Err(Trap::Overflow("shift amount at least the integer width"))
        } else {
            Ok(amount as u32)
        }
    };
    Ok(match op {
        "arith.addi" => Value::uint(bits, x.wrapping_add(y)),
        "arith.subi" => Value::uint(bits, x.wrapping_sub(y)),
        "arith.muli" => Value::uint(bits, x.wrapping_mul(y)),
        "arith.divsi" | "arith.ceildivsi" | "arith.floordivsi" => {
            if sy == 0 {
                return Err(Trap::DivideByZero);
            }
            if sx == min && sy == -1 {
                return Err(Trap::Overflow("signed division of the minimum by -1"));
            }
            let (q, r) = (sx / sy, sx % sy);
            let q = match op {
                "arith.ceildivsi" if r != 0 && ((r > 0) == (sy > 0)) => q + 1,
                "arith.floordivsi" if r != 0 && ((r < 0) != (sy < 0)) => q - 1,
                _ => q,
            };
            Value::int(bits, q)
        }
        "arith.divui" => {
            if y == 0 {
                return Err(Trap::DivideByZero);
            }
            Value::uint(bits, x / y)
        }
        "arith.remsi" => {
            if sy == 0 {
                return Err(Trap::DivideByZero);
            }
            if sx == min && sy == -1 {
                return Err(Trap::Overflow("signed remainder of the minimum by -1"));
            }
            Value::int(bits, sx % sy)
        }
        "arith.remui" => {
            if y == 0 {
                return Err(Trap::DivideByZero);
            }
            Value::uint(bits, x % y)
        }
        "arith.andi" => Value::uint(bits, x & y),
        "arith.ori" => Value::uint(bits, x | y),
        "arith.xori" => Value::uint(bits, x ^ y),
        "arith.shli" => Value::uint(bits, x << shift(y)?),
        "arith.shrui" => Value::uint(bits, x >> shift(y)?),
        "arith.shrsi" => Value::int(bits, sx >> shift(y)?),
        "arith.maxsi" => Value::int(bits, sx.max(sy)),
        "arith.minsi" => Value::int(bits, sx.min(sy)),
        "arith.maxui" => Value::uint(bits, x.max(y)),
        "arith.minui" => Value::uint(bits, x.min(y)),
        _ => return Err(Trap::Unsupported(format!("the op {op}"))),
    })
}

macro_rules! float_binary {
    ($op:expr, $a:expr, $b:expr, $ty:ident) => {{
        let (a, b) = ($a, $b);
        match $op {
            "arith.addf" => a + b,
            "arith.subf" => a - b,
            "arith.mulf" => a * b,
            "arith.divf" => a / b,
            "arith.remf" => a % b,
            // NaN propagates
            "arith.maximumf" => {
                if a.is_nan() || b.is_nan() { $ty::NAN } else { a.max(b) }
            }
            "arith.minimumf" => {
                if a.is_nan() || b.is_nan() { $ty::NAN } else { a.min(b) }
            }
            // NaN is ignored when the other operand is a number
            "arith.maxnumf" => a.max(b),
            "arith.minnumf" => a.min(b),
            _ => return Err(Trap::Unsupported(format!("the op {}", $op))),
        }
    }};
}

pub fn binary_float(op: &str, a: &Value, b: &Value) -> Result<Value, Trap> {
    match (a, b) {
        (Value::F32(x), Value::F32(y)) => Ok(Value::F32(float_binary!(op, *x, *y, f32))),
        (Value::F64(x), Value::F64(y)) => Ok(Value::F64(float_binary!(op, *x, *y, f64))),
        _ => Err(type_error(op)),
    }
}

pub fn negf(v: &Value) -> Result<Value, Trap> {
    match v {
        Value::F32(x) => Ok(Value::F32(-x)),
        Value::F64(x) => Ok(Value::F64(-x)),
        _ => Err(type_error("arith.negf")),
    }
}

pub fn cmpi(pred: &str, a: &Value, b: &Value) -> Result<Value, Trap> {
    let (Value::Int { bits, value: x }, Value::Int { bits: bb, value: y }) = (a, b) else {
        return Err(type_error("arith.cmpi"));
    };
    if bits != bb {
        return Err(type_error("arith.cmpi"));
    }
    let signed = sign_extend(*bits, *x).cmp(&sign_extend(*bits, *y));
    let unsigned = x.cmp(y);
    let result = match pred {
        "eq" => x == y,
        "ne" => x != y,
        "slt" => signed == Ordering::Less,
        "sle" => signed != Ordering::Greater,
        "sgt" => signed == Ordering::Greater,
        "sge" => signed != Ordering::Less,
        "ult" => unsigned == Ordering::Less,
        "ule" => unsigned != Ordering::Greater,
        "ugt" => unsigned == Ordering::Greater,
        "uge" => unsigned != Ordering::Less,
        other => return Err(Trap::Unsupported(format!("the predicate {other}"))),
    };
    Ok(Value::boolean(result))
}

pub fn cmpf(pred: &str, a: &Value, b: &Value) -> Result<Value, Trap> {
    let (x, y) = match (a, b) {
        (Value::F32(x), Value::F32(y)) => (*x as f64, *y as f64),
        (Value::F64(x), Value::F64(y)) => (*x, *y),
        _ => return Err(type_error("arith.cmpf")),
    };
    let unordered = x.is_nan() || y.is_nan();
    // ordered predicates are false on NaN, unordered ones true
    let (ordered_name, on_nan) = match pred.as_bytes().first() {
        Some(b'o') => (&pred[1..], false),
        Some(b'u') => (&pred[1..], true),
        _ => return Err(Trap::Unsupported(format!("the predicate {pred}"))),
    };
    let result = match ordered_name {
        "rd" => !unordered, // ord
        "no" => unordered,  // uno
        _ if unordered => on_nan,
        "eq" => x == y,
        "gt" => x > y,
        "ge" => x >= y,
        "lt" => x < y,
        "le" => x <= y,
        "ne" => x != y,
        _ => return Err(Trap::Unsupported(format!("the predicate {pred}"))),
    };
    Ok(Value::boolean(result))
}

/// A cast to the scalar type `dst`.
pub fn cast(op: &str, v: &Value, dst: &Type) -> Result<Value, Trap> {
    let dst_bits = match dst {
        Type::Integer(b) => Some(*b),
        Type::Index => Some(64),
        _ => None,
    };
    match (op, v, dst) {
        ("arith.extsi", Value::Int { bits, value }, _) | ("arith.index_cast", Value::Int { bits, value }, _)
            if dst_bits.is_some() =>
        {
            Ok(Value::int(dst_bits.unwrap(), sign_extend(*bits, *value)))
        }
        ("arith.extui", Value::Int { value, .. }, _)
        | ("arith.trunci", Value::Int { value, .. }, _)
        | ("arith.index_castui", Value::Int { value, .. }, _)
            if dst_bits.is_some() =>
        {
            Ok(Value::uint(dst_bits.unwrap(), *value))
        }
        ("arith.sitofp", Value::Int { bits, value }, Type::Float(kind)) => {
            float_of(*kind, sign_extend(*bits, *value) as f64, sign_extend(*bits, *value) as f32)
        }
        ("arith.uitofp", Value::Int { value, .. }, Type::Float(kind)) => {
            float_of(*kind, *value as f64, *value as f32)
        }
        ("arith.fptosi", f, _) if dst_bits.is_some() => {
            let bits = dst_bits.unwrap();
            let x = float_value(f)?;
            // saturating: a float outside the range gives the nearest integer of the type
            let max = if bits >= 128 { i128::MAX } else { (1i128 << (bits - 1)) - 1 };
            let min = if bits >= 128 { i128::MIN } else { -(1i128 << (bits - 1)) };
            Ok(Value::int(bits, (x as i128).clamp(min, max)))
        }
        ("arith.fptoui", f, _) if dst_bits.is_some() => {
            let bits = dst_bits.unwrap();
            let x = float_value(f)?;
            let max = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
            Ok(Value::uint(bits, (x as u128).min(max)))
        }
        ("arith.extf", Value::F32(x), Type::Float(FloatKind::F64)) => Ok(Value::F64(*x as f64)),
        ("arith.truncf", Value::F64(x), Type::Float(FloatKind::F32)) => Ok(Value::F32(*x as f32)),
        ("arith.extf" | "arith.truncf", v @ Value::F32(_), Type::Float(FloatKind::F32)) => Ok(v.clone()),
        ("arith.extf" | "arith.truncf", v @ Value::F64(_), Type::Float(FloatKind::F64)) => Ok(v.clone()),
        ("arith.bitcast", Value::Int { bits: 32, value }, Type::Float(FloatKind::F32)) => {
            Ok(Value::F32(f32::from_bits(*value as u32)))
        }
        ("arith.bitcast", Value::Int { bits: 64, value }, Type::Float(FloatKind::F64)) => {
            Ok(Value::F64(f64::from_bits(*value as u64)))
        }
        ("arith.bitcast", Value::F32(x), Type::Integer(32)) => Ok(Value::uint(32, x.to_bits() as u128)),
        ("arith.bitcast", Value::F64(x), Type::Integer(64) | Type::Index) => {
            Ok(Value::uint(64, x.to_bits() as u128))
        }
        ("arith.bitcast", Value::Int { bits, value }, _) if dst_bits == Some(*bits) => {
            Ok(Value::uint(*bits, *value))
        }
        _ => Err(Trap::Unsupported(format!("{op} for these types"))),
    }
}

fn float_value(v: &Value) -> Result<f64, Trap> {
    match v {
        Value::F32(x) => Ok(*x as f64),
        Value::F64(x) => Ok(*x),
        _ => Err(type_error("a float cast")),
    }
}

fn float_of(kind: FloatKind, as64: f64, as32: f32) -> Result<Value, Trap> {
    match kind {
        FloatKind::F32 => Ok(Value::F32(as32)),
        FloatKind::F64 => Ok(Value::F64(as64)),
        _ => Err(Trap::Unsupported("this float width".into())),
    }
}
