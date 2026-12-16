//! `arith` in the VM: integers of any width (wrapping at the type's width, signed and unsigned ops reading the same bits differently) and
//! floats of every width. See `crate::vm::num` for how values are held.

use rug::{Float, Integer, ops::DivRounding};

use crate::{
    parser::ir::{
        attr::AttrValue,
        ids::{OpId, TypeId},
        types::FloatKind,
    },
    vm::{
        Flow, Value, VmFrame,
        lane::{Lane, elementwise},
        memory::{lanes, make_vector},
        num::{
            self, float_kind, float_value, from_integer, is_big, mask, precision, round, sext,
            signed, to_big, unsigned, zext,
        },
        simd::{self, Simd},
    },
};

const INT_PREDICATES: [&str; 10] = [
    "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
];
const FLOAT_PREDICATES: [&str; 16] = [
    "false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule",
    "une", "uno", "true",
];

fn predicate(frame: &VmFrame<'_>, op: OpId, names: &[&str]) -> Result<String, String> {
    match frame.attr(op, "predicate") {
        Some(AttrValue::Id(..) | AttrValue::Str(..)) => frame.attr_name(op, "predicate"),
        _ => frame
            .attr_int(op, "predicate")
            .and_then(|i| names.get(i as usize))
            .map(|s| s.to_string()),
    }
    .ok_or_else(|| "a comparison with no predicate".to_owned())
}

use super::ArithOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let op_id = frame.op_id();
    if op_id == ArithOp::CONSTANT {
        let value = constant(frame, op)?;
        return finish(frame, op, value);
    }
    // `arith.assume_range`: optimizer range hint, identity at VM runtime.
    if op_id == ArithOp::ASSUME_RANGE {
        frame.set(op, 0, frame.operand(op, 0)?)?;
        return Ok(Some(Flow::Next));
    }
    // the ops with two results: `(low, high)` of a product, `(sum, overflow)` of a sum
    if matches!(
        op_id,
        ArithOp::ADDUI_EXTENDED | ArithOp::MULSI_EXTENDED | ArithOp::MULUI_EXTENDED
    ) {
        for which in 0..2 {
            let kernel = |a: &Lane| -> Result<Option<Value>, String> {
                let bits = frame.int_bits(a.ty(0))?;
                let (x, y) = (a.v(0)?, a.v(1)?);
                let exact = match op_id {
                    ArithOp::ADDUI_EXTENDED => unsigned(&x, bits)? + unsigned(&y, bits)?,
                    ArithOp::MULSI_EXTENDED => signed(&x, bits)? * signed(&y, bits)?,
                    _ => unsigned(&x, bits)? * unsigned(&y, bits)?,
                };
                Ok(Some(match (op_id, which) {
                    (_, 0) => from_integer(exact, bits),
                    (ArithOp::ADDUI_EXTENDED, _) => {
                        Value::Int((exact.significant_bits() > bits) as i64)
                    }
                    _ => from_integer(exact >> bits, bits),
                }))
            };
            let Some(value) = elementwise(frame, op, &|lane| {
                // the second result of a sum is a boolean, of the shape of the operands
                let mut lane = Lane {
                    operands: lane.operands.clone(),
                    types: lane.types.clone(),
                    result: lane.result,
                };
                if which == 1 && op_id == ArithOp::ADDUI_EXTENDED {
                    lane.result = lane.types[0];
                }
                kernel(&lane)
            })?
            else {
                return Ok(None);
            };
            frame.set(op, which, value)?;
        }
        return Ok(Some(Flow::Next));
    }
    let name = frame.op_name();
    let operands = frame.operands(op)?;
    let types: Vec<TypeId> = (0..operands.len())
        .map(|i| frame.operand_type(op, i))
        .collect::<Result<_, _>>()?;
    let _result = frame.result_type(op, 0)?;
    // two registers of a shape that has one: a single vector instruction
    if operands.len() == 2 {
        if let (Some(a), Some(b)) = (
            register(frame, types[0], &operands[0]),
            register(frame, types[1], &operands[1]),
        ) {
            if let Some(r) = Simd::binary(name, &a, &b) {
                return finish(frame, op, Value::Simd(std::sync::Arc::new(r)));
            }
        }
    }
    let value = elementwise(frame, op, &|lane| scalar(frame, op, name, lane))?;
    match value {
        Some(value) => finish(frame, op, value),
        None => Ok(None),
    }
}

/// An arithmetic op by name on scalars of type `ty` (`op` is the op being interpreted, only for its attributes): what an atomic update and a
/// vector reduction fold with.
pub(crate) fn apply(
    frame: &VmFrame<'_>,
    op: OpId,
    name: &str,
    ty: TypeId,
    operands: Vec<Value>,
) -> Result<Value, String> {
    let lane = Lane {
        types: vec![ty; operands.len()],
        operands,
        result: ty,
    };
    scalar(frame, op, name, &lane)?.ok_or_else(|| format!("`{name}` is not interpreted"))
}

/// The value of op `name` on one lane, or `None` for an op this dialect does not interpret.
fn scalar(frame: &VmFrame<'_>, op: OpId, name: &str, a: &Lane) -> Result<Option<Value>, String> {
    let value = match name {
        "arith.addi" | "arith.subi" | "arith.muli" | "arith.divsi" | "arith.divui"
        | "arith.ceildivsi" | "arith.floordivsi" | "arith.ceildivui" | "arith.remsi"
        | "arith.remui" | "arith.andi" | "arith.ori" | "arith.xori" | "arith.shli"
        | "arith.shrsi" | "arith.shrui" | "arith.maxsi" | "arith.minsi" | "arith.maxui"
        | "arith.minui" => {
            let bits = frame.int_bits(a.result)?;
            let (a, b) = (a.v(0)?, a.v(1)?);
            if bits <= 64 {
                narrow(name, bits, a.int()?, b.int()?)?
            } else {
                wide(name, bits, &a, &b)?
            }
        }
        "arith.cmpi" => {
            let bits = frame.int_bits(a.ty(0))?;
            let (a, b) = (a.v(0)?, a.v(1)?);
            let p = predicate(frame, op, &INT_PREDICATES)?;
            let signed_order = || -> Result<std::cmp::Ordering, String> {
                Ok(signed(&a, bits)?.cmp(&signed(&b, bits)?))
            };
            let unsigned_order = || -> Result<std::cmp::Ordering, String> {
                Ok(unsigned(&a, bits)?.cmp(&unsigned(&b, bits)?))
            };
            use std::cmp::Ordering::*;
            Value::Int(match p.as_str() {
                "eq" => unsigned_order()? == Equal,
                "ne" => unsigned_order()? != Equal,
                "slt" => signed_order()? == Less,
                "sle" => signed_order()? != Greater,
                "sgt" => signed_order()? == Greater,
                "sge" => signed_order()? != Less,
                "ult" => unsigned_order()? == Less,
                "ule" => unsigned_order()? != Greater,
                "ugt" => unsigned_order()? == Greater,
                "uge" => unsigned_order()? != Less,
                other => return Err(format!("the predicate `{other}`")),
            } as i64)
        }
        "arith.select" => {
            if a.v(0)?.int()? & 1 != 0 {
                a.v(1)?
            } else {
                a.v(2)?
            }
        }
        "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast"
        | "arith.index_castui" => {
            let from = frame.int_bits(a.ty(0))?;
            let to = frame.int_bits(a.result)?;
            let v = a.v(0)?;
            let n = if matches!(name, "arith.extui" | "arith.index_castui") {
                unsigned(&v, from)?
            } else {
                signed(&v, from)?
            };
            from_integer(n, to)
        }
        "arith.bitcast" => bitcast(frame, a)?,
        "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.remf"
        | "arith.maximumf" | "arith.minimumf" | "arith.maxnumf" | "arith.minnumf" => {
            let kind = float_kind(frame.ctx, a.result).ok_or("expected a float type")?;
            float_binary(name, kind, &a.v(0)?, &a.v(1)?)?
        }
        "arith.negf" => {
            let kind = float_kind(frame.ctx, a.result).ok_or("expected a float type")?;
            match a.v(0)? {
                Value::Float(f) => Value::Float(-f),
                other => float_value(kind, -to_big(&other, kind)?)?,
            }
        }
        // x · 2ᵉ: rounded once, to the type (a step at a time for a small float, so that an exponent out of the f64 range does not spoil the product)
        "arith.scaleb" => {
            let kind = float_kind(frame.ctx, a.result).ok_or("expected a float type")?;
            let e = signed(&a.v(1)?, frame.int_bits(a.ty(1))?)?;
            let e = e.to_i64().unwrap_or(if e < 0 { i64::MIN } else { i64::MAX });
            let e = e.clamp(-100_000, 100_000);
            if is_big(kind) {
                let x = to_big(&a.v(0)?, kind)?;
                let r = Float::with_val(precision(kind)?, x) << e as i32;
                float_value(kind, r)?
            } else {
                let mut x = a.v(0)?.float()?;
                let mut left = e;
                while left != 0 && x != 0.0 && x.is_finite() {
                    let step = left.clamp(-1000, 1000);
                    x *= 2f64.powi(step as i32);
                    left -= step;
                }
                Value::Float(round(kind, x))
            }
        }
        "arith.cmpf" => {
            let kind = float_kind(frame.ctx, a.ty(0)).ok_or("expected a float type")?;
            let p = predicate(frame, op, &FLOAT_PREDICATES)?;
            let (a, b) = (
                to_big(&a.v(0)?, widest(kind))?,
                to_big(&a.v(1)?, widest(kind))?,
            );
            let unordered = a.is_nan() || b.is_nan();
            let order = a.partial_cmp(&b);
            use std::cmp::Ordering::*;
            let (is_unordered_predicate, test): (bool, Box<dyn Fn() -> bool>) = match p.as_str() {
                "false" => return Ok(Some(Value::Int(0))),
                "true" => return Ok(Some(Value::Int(1))),
                "ord" => (false, Box::new(|| true)),
                "uno" => (true, Box::new(|| true)),
                "oeq" | "ueq" => (p.starts_with('u'), Box::new(move || order == Some(Equal))),
                "ogt" | "ugt" => (p.starts_with('u'), Box::new(move || order == Some(Greater))),
                "oge" | "uge" => (
                    p.starts_with('u'),
                    Box::new(move || matches!(order, Some(Greater | Equal))),
                ),
                "olt" | "ult" => (p.starts_with('u'), Box::new(move || order == Some(Less))),
                "ole" | "ule" => (
                    p.starts_with('u'),
                    Box::new(move || matches!(order, Some(Less | Equal))),
                ),
                "one" | "une" => (
                    p.starts_with('u'),
                    Box::new(move || matches!(order, Some(Less | Greater))),
                ),
                other => return Err(format!("the predicate `{other}`")),
            };
            Value::Int(match p.as_str() {
                "ord" => !unordered,
                "uno" => unordered,
                _ if unordered => is_unordered_predicate,
                _ => test(),
            } as i64)
        }
        "arith.extf" | "arith.truncf" => {
            let from = float_kind(frame.ctx, a.ty(0)).ok_or("expected a float type")?;
            let to = float_kind(frame.ctx, a.result).ok_or("expected a float type")?;
            let big = to_big(&a.v(0)?, widest(from))?;
            float_value(to, Float::with_val(precision(to)?, big))?
        }
        "arith.sitofp" | "arith.uitofp" => {
            let from = frame.int_bits(a.ty(0))?;
            let to = float_kind(frame.ctx, a.result).ok_or("expected a float type")?;
            let v = a.v(0)?;
            let n = if name == "arith.sitofp" {
                signed(&v, from)?
            } else {
                unsigned(&v, from)?
            };
            float_value(to, Float::with_val(precision(to)?, n))?
        }
        "arith.fptosi" | "arith.fptoui" => {
            let from = float_kind(frame.ctx, a.ty(0)).ok_or("expected a float type")?;
            let bits = frame.int_bits(a.result)?;
            let n = num::to_integer(&a.v(0)?, from)?;
            let in_range = if name == "arith.fptosi" {
                n >= -(Integer::from(1) << (bits - 1)) && n < (Integer::from(1) << (bits - 1))
            } else {
                n >= 0 && n < (Integer::from(1) << bits)
            };
            if !in_range {
                return Err("a float out of range converted to an integer".into());
            }
            from_integer(n, bits)
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

fn finish(frame: &mut VmFrame<'_>, op: OpId, value: Value) -> Result<Option<Flow>, String> {
    frame.set(op, 0, value)?;
    Ok(Some(Flow::Next))
}

/// The kind a comparison or conversion reads a float at: its own, or `f64` for the small ones (exact).
fn widest(kind: FloatKind) -> FloatKind {
    if is_big(kind) { kind } else { FloatKind::F64 }
}

fn constant(frame: &VmFrame<'_>, op: OpId) -> Result<Value, String> {
    let ty = frame.result_type(op, 0)?;
    if let Some((n, element)) = lanes(frame.ctx, ty) {
        return dense_constant(frame, op, n, element);
    }
    if let Some(kind) = float_kind(frame.ctx, ty) {
        return match frame.attr(op, "value") {
            Some(AttrValue::Real(id, _)) => real(frame, kind, *id),
            Some(AttrValue::Typed { value, .. }) => match frame.ctx.get_attr(*value) {
                Some(AttrValue::Real(id, _)) => real(frame, kind, *id),
                Some(AttrValue::Int(id, _)) => literal_int(frame, kind, *id),
                _ => Err("a float constant that is not a number".into()),
            },
            Some(AttrValue::Int(id, _)) => literal_int(frame, kind, *id),
            _ => Err("a float constant that is not a number".into()),
        };
    }
    let bits = frame.int_bits(ty)?;
    let n = frame
        .attr_integer(op, "value")
        .ok_or("a constant that is not an integer (vectors and tensors are not interpreted)")?;
    if !num::fits(&n, bits) {
        return Err(format!("the constant {n} does not fit in {bits} bits"));
    }
    Ok(from_integer(n, bits))
}

fn real(
    frame: &VmFrame<'_>,
    kind: FloatKind,
    id: dark_lang_common::value_store::RealId,
) -> Result<Value, String> {
    let r = frame.module.real(id).ok_or("a number that is not there")?;
    num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
}

fn literal_int(
    frame: &VmFrame<'_>,
    kind: FloatKind,
    id: dark_lang_common::value_store::IntId,
) -> Result<Value, String> {
    let n = frame
        .module
        .integer(id)
        .ok_or("a number that is not there")?;
    num::literal(kind, n, &Integer::from(0), true)
}

/// An op on integers of up to 64 bits.
fn narrow(name: &str, bits: u32, a: i64, b: i64) -> Result<Value, String> {
    let (sa, sb) = (sext(a, bits), sext(b, bits));
    let (ua, ub) = (zext(a, bits), zext(b, bits));
    let zero = || "division by zero".to_owned();
    let out: u64 = match name {
        "arith.addi" => ua.wrapping_add(ub),
        "arith.subi" => ua.wrapping_sub(ub),
        "arith.muli" => ua.wrapping_mul(ub),
        "arith.divui" => ua.checked_div(ub).ok_or_else(zero)?,
        "arith.remui" => ua.checked_rem(ub).ok_or_else(zero)?,
        "arith.divsi" | "arith.remsi" | "arith.ceildivsi" | "arith.floordivsi" => {
            if sb == 0 {
                return Err(zero());
            }
            let (x, y) = (sa as i128, sb as i128);
            let r = match name {
                "arith.divsi" => x / y,
                "arith.remsi" => x % y,
                "arith.floordivsi" => x.div_euclid(y) - i128::from(y < 0 && x.rem_euclid(y) != 0),
                _ => -((-x).div_euclid(y) - i128::from(y < 0 && (-x).rem_euclid(y) != 0)),
            };
            if name != "arith.remsi" && r >= (1i128 << (bits - 1)) {
                return Err("signed division overflow".into());
            }
            r as u64
        }
        "arith.ceildivui" => {
            if ub == 0 {
                return Err(zero());
            }
            ua.div_ceil(ub)
        }
        "arith.andi" => ua & ub,
        "arith.ori" => ua | ub,
        "arith.xori" => ua ^ ub,
        "arith.shli" | "arith.shrui" | "arith.shrsi" => {
            if ub >= bits as u64 {
                return Err(format!("a shift by {ub} of an integer of {bits} bits"));
            }
            match name {
                "arith.shli" => ua << ub,
                "arith.shrui" => ua >> ub,
                _ => (sa >> ub) as u64,
            }
        }
        "arith.maxsi" => sa.max(sb) as u64,
        "arith.minsi" => sa.min(sb) as u64,
        "arith.maxui" => ua.max(ub),
        _ => ua.min(ub),
    };
    Ok(Value::Int((out & mask(bits)) as i64))
}

/// An op on integers wider than 64 bits.
fn wide(name: &str, bits: u32, a: &Value, b: &Value) -> Result<Value, String> {
    let (ua, ub) = (unsigned(a, bits)?, unsigned(b, bits)?);
    let (sa, sb) = (signed(a, bits)?, signed(b, bits)?);
    let zero = || "division by zero".to_owned();
    let out = match name {
        "arith.addi" => ua + ub,
        "arith.subi" => ua - ub,
        "arith.muli" => ua * ub,
        "arith.divui" | "arith.remui" => {
            if ub == 0 {
                return Err(zero());
            }
            if name == "arith.divui" {
                ua / ub
            } else {
                ua % ub
            }
        }
        "arith.divsi" | "arith.remsi" | "arith.ceildivsi" | "arith.floordivsi" => {
            if sb == 0 {
                return Err(zero());
            }
            let r = match name {
                "arith.divsi" => Integer::from(&sa / &sb),
                "arith.remsi" => Integer::from(&sa % &sb),
                "arith.floordivsi" => sa.clone().div_floor(sb.clone()),
                _ => sa.clone().div_ceil(sb.clone()),
            };
            if name != "arith.remsi" && r >= (Integer::from(1) << (bits - 1)) {
                return Err("signed division overflow".into());
            }
            r
        }
        "arith.ceildivui" => {
            if ub == 0 {
                return Err(zero());
            }
            ua.div_ceil(ub)
        }
        "arith.andi" => ua & ub,
        "arith.ori" => ua | ub,
        "arith.xori" => ua ^ ub,
        "arith.shli" | "arith.shrui" | "arith.shrsi" => {
            let n = ub
                .to_u32()
                .filter(|n| *n < bits)
                .ok_or_else(|| format!("a shift of an integer of {bits} bits by {ub}"))?;
            match name {
                "arith.shli" => ua << n,
                "arith.shrui" => ua >> n,
                _ => sa >> n,
            }
        }
        "arith.maxsi" => sa.max(sb),
        "arith.minsi" => sa.min(sb),
        "arith.maxui" => ua.max(ub),
        _ => ua.min(ub),
    };
    Ok(from_integer(out, bits))
}

fn float_binary(name: &str, kind: FloatKind, a: &Value, b: &Value) -> Result<Value, String> {
    if !is_big(kind) {
        let (x, y) = (a.float()?, b.float()?);
        let r = match name {
            "arith.addf" => x + y,
            "arith.subf" => x - y,
            "arith.mulf" => x * y,
            "arith.divf" => x / y,
            "arith.remf" => x % y,
            // `maximum`/`minimum` propagate NaN; `maxnum`/`minnum` return the number
            "arith.maximumf" => {
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    x.max(y)
                }
            }
            "arith.minimumf" => {
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    x.min(y)
                }
            }
            "arith.maxnumf" => x.max(y),
            _ => x.min(y),
        };
        return Ok(Value::Float(round(kind, r)));
    }
    let p = precision(kind)?;
    let (x, y) = (to_big(a, kind)?, to_big(b, kind)?);
    let r = match name {
        "arith.addf" => Float::with_val(p, &x + &y),
        "arith.subf" => Float::with_val(p, &x - &y),
        "arith.mulf" => Float::with_val(p, &x * &y),
        "arith.divf" => Float::with_val(p, &x / &y),
        "arith.remf" => Float::with_val(p, &x % &y),
        "arith.maximumf" | "arith.maxnumf" => {
            if x.is_nan() || y.is_nan() {
                Float::with_val(p, f64::NAN)
            } else {
                Float::with_val(p, x.max(&y))
            }
        }
        _ => {
            if x.is_nan() || y.is_nan() {
                Float::with_val(p, f64::NAN)
            } else {
                Float::with_val(p, x.min(&y))
            }
        }
    };
    float_value(kind, r)
}

/// `arith.bitcast` between an integer and a float of the same width, or between two integers.
fn bitcast(frame: &VmFrame<'_>, a: &Lane) -> Result<Value, String> {
    use crate::vm::boxed::{f16_bits, f16_from_bits, f128_from_bits, f128_to_bits};
    let (from, to) = (a.ty(0), a.result);
    let v = a.v(0)?;
    match (float_kind(frame.ctx, from), float_kind(frame.ctx, to)) {
        (None, None) => {
            let bits = frame.int_bits(to)?;
            Ok(from_integer(unsigned(&v, frame.int_bits(from)?)?, bits))
        }
        (Some(kind), None) => {
            let pattern = match kind {
                FloatKind::F16 => Integer::from(f16_bits(v.float()?)),
                // (`bf16` is the top half of an `f32`)
                FloatKind::BF16 => Integer::from((v.float()? as f32).to_bits() >> 16),
                FloatKind::F32 => Integer::from((v.float()? as f32).to_bits()),
                FloatKind::F64 => Integer::from(v.float()?.to_bits()),
                FloatKind::F128 => Integer::from(f128_to_bits(&to_big(&v, kind)?)),
                _ => return Err("this bitcast is not interpreted (`f16`, `bf16`, `f32`, `f64` and `f128`)".into()),
            };
            Ok(from_integer(pattern, frame.int_bits(to)?))
        }
        (None, Some(kind)) => {
            let pattern = unsigned(&v, frame.int_bits(from)?)?;
            let low = pattern.to_u64_wrapping();
            Ok(match kind {
                FloatKind::F16 => Value::Float(f16_from_bits(low as u16)),
                FloatKind::BF16 => Value::Float(f64::from(f32::from_bits((low as u32) << 16))),
                FloatKind::F32 => Value::Float(f64::from(f32::from_bits(low as u32))),
                FloatKind::F64 => Value::Float(f64::from_bits(low)),
                FloatKind::F128 => float_value(kind, f128_from_bits(pattern.to_u128_wrapping()))?,
                _ => return Err("this bitcast is not interpreted (`f16`, `bf16`, `f32`, `f64` and `f128`)".into()),
            })
        }
        _ => Err("this bitcast is not interpreted (between two float types)".into()),
    }
}

/// A `dense<...>` vector constant: every lane from the packed data, or one value splatted.
fn dense_constant(
    frame: &VmFrame<'_>,
    op: OpId,
    n: usize,
    element: TypeId,
) -> Result<Value, String> {
    use crate::parser::ir::{
        attr::DenseData,
        dense::{unpack_float, unpack_int},
    };
    let Some(AttrValue::Dense { data, .. }) = frame.attr(op, "value") else {
        return Err("a vector constant that is not dense".into());
    };
    let one = |attr: &AttrValue| -> Result<Value, String> {
        if let Some(kind) = float_kind(frame.ctx, element) {
            match attr {
                AttrValue::Real(id, _) => real(frame, kind, *id),
                AttrValue::Int(id, _) => literal_int(frame, kind, *id),
                _ => Err("a float lane that is not a number".into()),
            }
        } else {
            let bits = frame.int_bits(element)?;
            match attr {
                AttrValue::Int(id, _) => {
                    let n = frame
                        .module
                        .integer(*id)
                        .ok_or("a number that is not there")?;
                    if !num::fits(n, bits) {
                        Err(format!("the constant {n} does not fit in {bits} bits"))
                    } else {
                        Ok(from_integer(n.clone(), bits))
                    }
                }
                AttrValue::Bool(b, _) => Ok(Value::Int(*b as i64)),
                _ => Err("an integer lane that is not a number".into()),
            }
        }
    };
    let lanes_out = match data {
        DenseData::Splat(value) => {
            let v = one(value)?;
            vec![v; n]
        }
        DenseData::Strings(_) => return Err("a vector constant of strings".into()),
        DenseData::Floats(bits) => bits.iter().map(|b| Value::Float(f64::from_bits(*b))).collect(),
        DenseData::Ints(values) => {
            let bits = frame.int_bits(element)?;
            values.iter().map(|v| from_integer(Integer::from(*v), bits)).collect()
        }
        DenseData::Packed { .. } => (0..n as u64)
            .map(|i| {
                if let Some(kind) = float_kind(frame.ctx, element) {
                    let f = unpack_float(frame.ctx, data, i).ok_or("a lane that is not there")?;
                    Ok(Value::Float(round(kind, f)))
                } else {
                    let bits = frame.int_bits(element)?;
                    let v = unpack_int(frame.ctx, data, i).ok_or("a lane that is not there")?;
                    Ok(from_integer(Integer::from(v), bits))
                }
            })
            .collect::<Result<Vec<_>, String>>()?,
    };
    Ok(make_vector(frame.ctx, frame.result_type(op, 0)?, lanes_out))
}

/// The register an operand of vector type `ty` is: it already is one, or its lanes are packed into one (when the shape has a register).
fn register(frame: &VmFrame<'_>, ty: TypeId, value: &Value) -> Option<Simd> {
    let (elem, _) = simd::shape(frame.ctx, ty)?;
    match value {
        Value::Simd(s) if s.elem() == elem => Some(**s),
        Value::Vector(items) => Simd::pack(elem, items),
        _ => None,
    }
}
