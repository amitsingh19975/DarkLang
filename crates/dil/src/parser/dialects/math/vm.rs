//! `math` in the VM: every op, on scalars and (elementwise) on vectors of any rank.
//!
//! Floats are computed with MPFR at the precision of the type (11 bits for `f16`, 24 for `f32`, 53 for `f64`, 64 for `f80`, 113 for `f128`, 106 for
//! `ppcf128`), so each result is the correctly rounded value of the function: what a perfect libm would return. Integers are computed on their
//! two's complement patterns of any width.

use rug::{Float, Integer, ops::Pow};

use crate::{
    parser::ir::ids::OpId,
    vm::{
        Flow, Value, VmFrame,
        lane::{Lane, elementwise},
        num::{float_kind, float_value, from_integer, precision, signed, to_big, unsigned},
    },
};

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.op_name();
    let value = elementwise(frame, op, &|lane| scalar(frame, name, lane))?;
    match value {
        Some(value) => {
            frame.set(op, 0, value)?;
            Ok(Some(Flow::Next))
        }
        None => Ok(None),
    }
}

fn kind_of(
    frame: &VmFrame<'_>,
    lane: &Lane,
    i: usize,
) -> Result<crate::parser::ir::types::FloatKind, String> {
    float_kind(frame.ctx, lane.ty(i)).ok_or_else(|| "expected a float".to_owned())
}

fn scalar(frame: &VmFrame<'_>, name: &str, a: &Lane) -> Result<Option<Value>, String> {
    // integers
    match name {
        "math.absi" | "math.ctlz" | "math.cttz" | "math.ctpop" | "math.bswap" | "math.ipowi" => {
            return integer(frame, name, a).map(Some);
        }
        _ => {}
    }
    let kind = kind_of(frame, a, 0)?;
    let p = precision(kind)?;
    let x = to_big(&a.v(0)?, kind)?;
    let done = |f: Float| float_value(kind, Float::with_val(p, f));
    let second = |i: usize| -> Result<Float, String> { to_big(&a.v(i)?, kind) };
    let bool_of = |b: bool| Value::Int(b as i64);
    Ok(Some(match name {
        "math.absf" => done(x.abs())?,
        "math.acos" => done(x.acos())?,
        "math.acosh" => done(x.acosh())?,
        "math.asin" => done(x.asin())?,
        "math.asinh" => done(x.asinh())?,
        "math.atan" => done(x.atan())?,
        "math.atanh" => done(x.atanh())?,
        "math.cbrt" => done(x.cbrt())?,
        "math.ceil" => done(x.ceil())?,
        "math.cos" => done(x.cos())?,
        "math.cosh" => done(x.cosh())?,
        "math.erf" => done(x.erf())?,
        "math.erfc" => done(x.erfc())?,
        "math.exp" => done(x.exp())?,
        "math.exp2" => done(x.exp2())?,
        "math.expm1" => done(x.exp_m1())?,
        "math.floor" => done(x.floor())?,
        "math.log" => done(x.ln())?,
        "math.log10" => done(x.log10())?,
        "math.log1p" => done(x.ln_1p())?,
        "math.log2" => done(x.log2())?,
        // halfway cases away from zero, as C's `round`
        "math.round" => done(x.round())?,
        "math.roundeven" => done(x.round_even())?,
        "math.rsqrt" => done(x.recip_sqrt())?,
        "math.sin" => done(x.sin())?,
        "math.sinh" => done(x.sinh())?,
        "math.sqrt" => done(x.sqrt())?,
        "math.tan" => done(x.tan())?,
        "math.tanh" => done(x.tanh())?,
        "math.trunc" => done(x.trunc())?,
        "math.atan2" => done(x.atan2(&second(1)?))?,
        "math.copysign" => done(x.copysign(&second(1)?))?,
        "math.powf" => done(x.pow(&second(1)?))?,
        "math.fma" => done(x.mul_add(&second(1)?, &second(2)?))?,
        "math.fpowi" => {
            // the exponent is an integer of any width
            let bits = match frame.ctx.get_type(a.ty(1).base()) {
                Some(
                    crate::parser::ir::types::Type::Integer(b)
                    | crate::parser::ir::types::Type::Signed(b)
                    | crate::parser::ir::types::Type::Unsigned(b),
                ) => *b,
                _ => return Err("the exponent of fpowi is an integer".into()),
            };
            let n = signed(&a.v(1)?, bits)?;
            done(x.pow(&Float::with_val(p.max(64), n)))?
        }
        "math.isnan" => bool_of(x.is_nan()),
        "math.isinf" => bool_of(x.is_infinite()),
        "math.isfinite" => bool_of(x.is_finite()),
        // normal: finite, not zero, and not subnormal in the type
        "math.isnormal" => bool_of(x.is_normal() && is_normal_in(kind, &x)),
        _ => return Ok(None),
    }))
}

/// Whether a finite non-zero value is at least the smallest normal number of the type.
fn is_normal_in(kind: crate::parser::ir::types::FloatKind, x: &Float) -> bool {
    use crate::parser::ir::types::FloatKind::*;
    let minimum_exponent: i32 = match kind {
        F16 => -14,
        BF16 | F32 => -126,
        F64 => -1022,
        F80 | F128 | PpcF128 => -16382,
    };
    x.get_exp().is_some_and(|e| e - 1 >= minimum_exponent)
}

fn integer(frame: &VmFrame<'_>, name: &str, a: &Lane) -> Result<Value, String> {
    let bits = match frame.ctx.get_type(a.ty(0).base()) {
        Some(
            crate::parser::ir::types::Type::Integer(b)
            | crate::parser::ir::types::Type::Signed(b)
            | crate::parser::ir::types::Type::Unsigned(b),
        ) => *b,
        Some(crate::parser::ir::types::Type::Index) => frame.module.target.pointer_width(),
        _ => return Err("expected an integer".into()),
    };
    let pattern = unsigned(&a.v(0)?, bits)?;
    Ok(match name {
        "math.absi" => from_integer(signed(&a.v(0)?, bits)?.abs(), bits),
        "math.ctlz" => from_integer(
            Integer::from(bits - pattern.significant_bits().min(bits)),
            bits,
        ),
        "math.cttz" => from_integer(
            Integer::from(if pattern == 0 {
                bits
            } else {
                pattern.find_one(0).unwrap_or(bits)
            }),
            bits,
        ),
        "math.ctpop" => from_integer(Integer::from(pattern.count_ones().unwrap_or(0)), bits),
        "math.bswap" => {
            if bits % 8 != 0 {
                return Err(
                    "bswap of an integer whose width is not a whole number of bytes".into(),
                );
            }
            let mut swapped = Integer::new();
            for byte in 0..bits / 8 {
                let b = Integer::from((pattern.clone() >> (8 * byte)) & 0xFF);
                swapped |= b << (bits - 8 - 8 * byte);
            }
            from_integer(swapped, bits)
        }
        "math.ipowi" => {
            let exponent_bits = match frame.ctx.get_type(a.ty(1).base()) {
                Some(
                    crate::parser::ir::types::Type::Integer(b)
                    | crate::parser::ir::types::Type::Signed(b)
                    | crate::parser::ir::types::Type::Unsigned(b),
                ) => *b,
                _ => bits,
            };
            let base = signed(&a.v(0)?, bits)?;
            let n = signed(&a.v(1)?, exponent_bits)?;
            let modulus = Integer::from(1) << bits;
            if n >= 0 {
                from_integer(
                    base.pow_mod(&n, &modulus)
                        .map_err(|_| "a power that cannot be computed".to_owned())?,
                    bits,
                )
            } else if base == 1 {
                from_integer(Integer::from(1), bits)
            } else if base == -1 {
                from_integer(Integer::from(if n.is_even() { 1 } else { -1 }), bits)
            } else if base == 0 {
                return Err("zero to a negative power".into());
            } else {
                from_integer(Integer::new(), bits)
            }
        }
        _ => unreachable!("listed above"),
    })
}
