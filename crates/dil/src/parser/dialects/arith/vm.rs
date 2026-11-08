//! `arith` in the VM: integers of any width (wrapping at the type's width, signed and unsigned ops reading the same bits differently) and
//! floats of every width. See `crate::vm::num` for how values are held.

use rug::{Float, Integer};

use crate::{
    parser::ir::{attr::AttrValue, ids::OpId, types::FloatKind},
    vm::{
        Flow, Value, VmFrame,
        num::{self, float_kind, float_value, from_integer, is_big, mask, precision, round, sext, signed, to_big, unsigned, zext},
    },
};

const INT_PREDICATES: [&str; 10] = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
const FLOAT_PREDICATES: [&str; 16] = ["false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno", "true"];

fn predicate(frame: &VmFrame<'_>, op: OpId, names: &[&str]) -> Result<String, String> {
    match frame.attr(op, "predicate") {
        Some(AttrValue::Id(..) | AttrValue::Str(..)) => frame.attr_name(op, "predicate"),
        _ => frame.attr_int(op, "predicate").and_then(|i| names.get(i as usize)).map(|s| s.to_string()),
    }
    .ok_or_else(|| "a comparison with no predicate".to_owned())
}

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.module.get_string(frame.module.op(op).name);
    let value = match name {
        "arith.constant" => constant(frame, op)?,
        "arith.addi" | "arith.subi" | "arith.muli" | "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui" | "arith.andi" | "arith.ori" | "arith.xori" | "arith.shli" | "arith.shrsi"
        | "arith.shrui" | "arith.maxsi" | "arith.minsi" | "arith.maxui" | "arith.minui" => {
            let bits = frame.int_bits(frame.result_type(op, 0)?)?;
            let (a, b) = (frame.operand(op, 0)?, frame.operand(op, 1)?);
            if bits <= 64 { narrow(name, bits, a.int()?, b.int()?)? } else { wide(name, bits, &a, &b)? }
        }
        "arith.cmpi" => {
            let bits = frame.int_bits(frame.operand_type(op, 0)?)?;
            let (a, b) = (frame.operand(op, 0)?, frame.operand(op, 1)?);
            let p = predicate(frame, op, &INT_PREDICATES)?;
            let signed_order = || -> Result<std::cmp::Ordering, String> { Ok(signed(&a, bits)?.cmp(&signed(&b, bits)?)) };
            let unsigned_order = || -> Result<std::cmp::Ordering, String> { Ok(unsigned(&a, bits)?.cmp(&unsigned(&b, bits)?)) };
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
            if frame.operand(op, 0)?.int()? & 1 != 0 { frame.operand(op, 1)? } else { frame.operand(op, 2)? }
        }
        "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast" | "arith.index_castui" => {
            let from = frame.int_bits(frame.operand_type(op, 0)?)?;
            let to = frame.int_bits(frame.result_type(op, 0)?)?;
            let v = frame.operand(op, 0)?;
            let n = if matches!(name, "arith.extui" | "arith.index_castui") { unsigned(&v, from)? } else { signed(&v, from)? };
            from_integer(n, to)
        }
        "arith.bitcast" => bitcast(frame, op)?,
        "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.remf" | "arith.maximumf" | "arith.minimumf" | "arith.maxnumf" | "arith.minnumf" => {
            let kind = float_kind(frame.ctx, frame.result_type(op, 0)?).ok_or("expected a float type")?;
            float_binary(name, kind, &frame.operand(op, 0)?, &frame.operand(op, 1)?)?
        }
        "arith.negf" => {
            let kind = float_kind(frame.ctx, frame.result_type(op, 0)?).ok_or("expected a float type")?;
            match frame.operand(op, 0)? {
                Value::Float(f) => Value::Float(-f),
                other => float_value(kind, -to_big(&other, kind)?)?,
            }
        }
        "arith.cmpf" => {
            let kind = float_kind(frame.ctx, frame.operand_type(op, 0)?).ok_or("expected a float type")?;
            let p = predicate(frame, op, &FLOAT_PREDICATES)?;
            let (a, b) = (to_big(&frame.operand(op, 0)?, widest(kind))?, to_big(&frame.operand(op, 1)?, widest(kind))?);
            let unordered = a.is_nan() || b.is_nan();
            let order = a.partial_cmp(&b);
            use std::cmp::Ordering::*;
            let (is_unordered_predicate, test): (bool, Box<dyn Fn() -> bool>) = match p.as_str() {
                "false" => return finish(frame, op, Value::Int(0)),
                "true" => return finish(frame, op, Value::Int(1)),
                "ord" => (false, Box::new(|| true)),
                "uno" => (true, Box::new(|| true)),
                "oeq" | "ueq" => (p.starts_with('u'), Box::new(move || order == Some(Equal))),
                "ogt" | "ugt" => (p.starts_with('u'), Box::new(move || order == Some(Greater))),
                "oge" | "uge" => (p.starts_with('u'), Box::new(move || matches!(order, Some(Greater | Equal)))),
                "olt" | "ult" => (p.starts_with('u'), Box::new(move || order == Some(Less))),
                "ole" | "ule" => (p.starts_with('u'), Box::new(move || matches!(order, Some(Less | Equal)))),
                "one" | "une" => (p.starts_with('u'), Box::new(move || matches!(order, Some(Less | Greater)))),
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
            let from = float_kind(frame.ctx, frame.operand_type(op, 0)?).ok_or("expected a float type")?;
            let to = float_kind(frame.ctx, frame.result_type(op, 0)?).ok_or("expected a float type")?;
            let big = to_big(&frame.operand(op, 0)?, widest(from))?;
            float_value(to, Float::with_val(precision(to)?, big))?
        }
        "arith.sitofp" | "arith.uitofp" => {
            let from = frame.int_bits(frame.operand_type(op, 0)?)?;
            let to = float_kind(frame.ctx, frame.result_type(op, 0)?).ok_or("expected a float type")?;
            let v = frame.operand(op, 0)?;
            let n = if name == "arith.sitofp" { signed(&v, from)? } else { unsigned(&v, from)? };
            float_value(to, Float::with_val(precision(to)?, n))?
        }
        "arith.fptosi" | "arith.fptoui" => {
            let from = float_kind(frame.ctx, frame.operand_type(op, 0)?).ok_or("expected a float type")?;
            let bits = frame.int_bits(frame.result_type(op, 0)?)?;
            let n = num::to_integer(&frame.operand(op, 0)?, from)?;
            let in_range = if name == "arith.fptosi" { n >= -(Integer::from(1) << (bits - 1)) && n < (Integer::from(1) << (bits - 1)) } else { n >= 0 && n < (Integer::from(1) << bits) };
            if !in_range {
                return Err("a float out of range converted to an integer".into());
            }
            from_integer(n, bits)
        }
        _ => return Ok(None),
    };
    finish(frame, op, value)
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
    let n = frame.attr_integer(op, "value").ok_or("a constant that is not an integer (vectors and tensors are not interpreted)")?;
    if !num::fits(&n, bits) {
        return Err(format!("the constant {n} does not fit in {bits} bits"));
    }
    Ok(from_integer(n, bits))
}

fn real(frame: &VmFrame<'_>, kind: FloatKind, id: dark_lang_common::value_store::RealId) -> Result<Value, String> {
    let r = frame.module.real(id).ok_or("a number that is not there")?;
    num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
}

fn literal_int(frame: &VmFrame<'_>, kind: FloatKind, id: dark_lang_common::value_store::IntId) -> Result<Value, String> {
    let n = frame.module.integer(id).ok_or("a number that is not there")?;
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
        "arith.divsi" | "arith.remsi" => {
            if sb == 0 {
                return Err(zero());
            }
            let (x, y) = (sa as i128, sb as i128);
            let r = if name == "arith.divsi" { x / y } else { x % y };
            if name == "arith.divsi" && r >= (1i128 << (bits - 1)) {
                return Err("signed division overflow".into());
            }
            r as u64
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
            if name == "arith.divui" { ua / ub } else { ua % ub }
        }
        "arith.divsi" | "arith.remsi" => {
            if sb == 0 {
                return Err(zero());
            }
            let r = if name == "arith.divsi" { Integer::from(&sa / &sb) } else { Integer::from(&sa % &sb) };
            if name == "arith.divsi" && r >= (Integer::from(1) << (bits - 1)) {
                return Err("signed division overflow".into());
            }
            r
        }
        "arith.andi" => ua & ub,
        "arith.ori" => ua | ub,
        "arith.xori" => ua ^ ub,
        "arith.shli" | "arith.shrui" | "arith.shrsi" => {
            let n = ub.to_u32().filter(|n| *n < bits).ok_or_else(|| format!("a shift of an integer of {bits} bits by {ub}"))?;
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
            "arith.maximumf" => if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) },
            "arith.minimumf" => if x.is_nan() || y.is_nan() { f64::NAN } else { x.min(y) },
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
        "arith.maximumf" | "arith.maxnumf" => if x.is_nan() || y.is_nan() { Float::with_val(p, f64::NAN) } else { Float::with_val(p, x.max(&y)) },
        _ => if x.is_nan() || y.is_nan() { Float::with_val(p, f64::NAN) } else { Float::with_val(p, x.min(&y)) },
    };
    float_value(kind, r)
}

/// `arith.bitcast` between an integer and a float of the same width (up to 64 bits), or between two integers.
fn bitcast(frame: &VmFrame<'_>, op: OpId) -> Result<Value, String> {
    let (from, to) = (frame.operand_type(op, 0)?, frame.result_type(op, 0)?);
    let v = frame.operand(op, 0)?;
    match (float_kind(frame.ctx, from), float_kind(frame.ctx, to)) {
        (None, None) => {
            let bits = frame.int_bits(to)?;
            Ok(from_integer(unsigned(&v, frame.int_bits(from)?)?, bits))
        }
        (Some(FloatKind::F32), None) => Ok(Value::Int((v.float()? as f32).to_bits() as i64)),
        (Some(FloatKind::F64), None) => Ok(Value::Int(v.float()?.to_bits() as i64)),
        (None, Some(FloatKind::F32)) => Ok(Value::Float(f32::from_bits(v.int()? as u32) as f64)),
        (None, Some(FloatKind::F64)) => Ok(Value::Float(f64::from_bits(v.int()? as u64))),
        _ => Err("this bitcast is not interpreted (f32 and f64 with integers of the same width, and integers with integers)".into()),
    }
}
