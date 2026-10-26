//! `fold-constants`: arithmetic on constants becomes a constant.
//!
//! Integers of a fixed width and booleans; `index` is abstract (its width is the target's, and a
//! lowering decides it) and is left alone, and so are floats. Arithmetic wraps, as it does in
//! the IR. A division by zero, a shift by the width or more, and `INT_MIN / -1` are not folded:
//! what they mean is for whoever runs the program.

use rug::Integer;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{FoldOutcome, Folder, GreedyConfig, Matchers, OpSpec, PatternPass, PatternSet},
};

/// Folds the `arith` integer ops whose operands are all constants, and `arith.select` on a
/// constant condition.
pub struct ArithFolder;

/// A pass that folds with [`ArithFolder`] and erases what that leaves unused.
pub fn fold_constants() -> PatternPass {
    PatternPass::new("fold-constants", PatternSet::new())
        .with_folder(std::sync::Arc::new(ArithFolder))
        .with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
}

impl Folder for ArithFolder {
    fn fold(&self, m: &Matchers<'_>, op: OpId) -> FoldOutcome {
        let name = m.name(op);
        if name == "arith.select" {
            return select(m, op);
        }
        if name == "arith.cmpi" {
            return compare(m, op).unwrap_or(FoldOutcome::None);
        }
        binary(m, op, name).unwrap_or(FoldOutcome::None)
    }

    fn materialize(&self, value: AttrId, ty: TypeId) -> Option<OpSpec> {
        Some(OpSpec::new("arith.constant").result(ty).attr("value", value))
    }
}

/// The width of a fixed-width integer type.
fn width(m: &Matchers<'_>, ty: TypeId) -> Option<u32> {
    match m.ctx.get_type(ty)? {
        Type::Integer(bits) => Some(*bits),
        _ => None,
    }
}

/// `x` as an unsigned number of `bits` bits.
fn unsigned(x: &Integer, bits: u32) -> Integer {
    let modulus = Integer::from(1) << bits;
    let r = Integer::from(x % &modulus);
    if r < 0 { r + modulus } else { r }
}

/// `x` (already unsigned, `bits` wide) read as two's complement.
fn signed(x: &Integer, bits: u32) -> Integer {
    if bits > 0 && x.get_bit(bits - 1) { x.clone() - (Integer::from(1) << bits) } else { x.clone() }
}

/// The constant `x` of the integer type `ty` as an attribute: a boolean for `i1`, a typed integer
/// (the signed reading) otherwise.
fn constant(m: &Matchers<'_>, ty: TypeId, bits: u32, x: &Integer) -> (AttrId, TypeId) {
    let x = unsigned(x, bits);
    let attr = if bits == 1 {
        m.ctx.intern_attr(AttrValue::Bool(x != 0, TokenSpanIndex::INVALID))
    } else {
        let id = m.module.buf.value_store.intern_int(signed(&x, bits));
        let inner = m.ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        m.ctx.intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID })
    };
    (attr, ty)
}

fn result_type(m: &Matchers<'_>, op: OpId) -> Option<TypeId> {
    match m.results(op).as_slice() {
        [r] => Some(m.module.value(*r).ty),
        _ => None,
    }
}

fn binary(m: &Matchers<'_>, op: OpId, name: &str) -> Option<FoldOutcome> {
    let [a, b] = m.operands::<2>(op)?;
    let ty = result_type(m, op)?;
    if m.module.value(a).ty != ty || m.module.value(b).ty != ty {
        return None;
    }
    let bits = width(m, ty)?;
    let (x, y) = (unsigned(&m.const_value(a)?, bits), unsigned(&m.const_value(b)?, bits));
    let (sx, sy) = (signed(&x, bits), signed(&y, bits));
    let shift = || y.to_u32().filter(|s| *s < bits);

    let result = match name {
        "arith.addi" => x + y,
        "arith.subi" => x - y,
        "arith.muli" => x * y,
        "arith.andi" => x & y,
        "arith.ori" => x | y,
        "arith.xori" => x ^ y,
        "arith.shli" => x << shift()?,
        "arith.shrui" => x >> shift()?,
        "arith.shrsi" => sx >> shift()?,
        "arith.divui" if y != 0 => x / y,
        "arith.remui" if y != 0 => x % y,
        "arith.divsi" | "arith.remsi" => {
            let min = -(Integer::from(1) << (bits - 1));
            if sy == 0 || (sx == min && sy == -1) {
                return None;
            }
            if name == "arith.divsi" { sx / sy } else { sx % sy }
        }
        "arith.maxui" => x.max(y),
        "arith.minui" => x.min(y),
        "arith.maxsi" => if sx >= sy { x } else { y },
        "arith.minsi" => if sx <= sy { x } else { y },
        _ => return None,
    };
    Some(FoldOutcome::Constants(vec![constant(m, ty, bits, &result)]))
}

fn compare(m: &Matchers<'_>, op: OpId) -> Option<FoldOutcome> {
    let [a, b] = m.operands::<2>(op)?;
    let operand_ty = m.module.value(a).ty;
    if m.module.value(b).ty != operand_ty {
        return None;
    }
    let bits = width(m, operand_ty)?;
    let result_ty = result_type(m, op)?;
    if width(m, result_ty)? != 1 {
        return None;
    }
    let (x, y) = (unsigned(&m.const_value(a)?, bits), unsigned(&m.const_value(b)?, bits));
    let (sx, sy) = (signed(&x, bits), signed(&y, bits));
    let predicate = match m.attr(op, "predicate")? {
        AttrValue::Str(s, _) => m.module.get_string(*s),
        _ => return None,
    };
    let holds = match predicate {
        "eq" => x == y,
        "ne" => x != y,
        "slt" => sx < sy,
        "sle" => sx <= sy,
        "sgt" => sx > sy,
        "sge" => sx >= sy,
        "ult" => x < y,
        "ule" => x <= y,
        "ugt" => x > y,
        "uge" => x >= y,
        _ => return None,
    };
    Some(FoldOutcome::Constants(vec![constant(m, result_ty, 1, &Integer::from(holds as u8))]))
}

/// `select %c, %a, %b` with a constant `%c` is the operand it picks; with both operands the same
/// value it is that value.
fn select(m: &Matchers<'_>, op: OpId) -> FoldOutcome {
    let Some([cond, a, b]) = m.operands::<3>(op) else { return FoldOutcome::None };
    let picked: Option<ValueId> = match m.const_bool(cond) {
        Some(true) => Some(a),
        Some(false) => Some(b),
        None => (a == b).then_some(a),
    };
    match picked {
        Some(v) if m.results(op).len() == 1 && m.module.value(v).ty == m.module.value(m.results(op)[0]).ty => {
            FoldOutcome::Values(vec![v])
        }
        _ => FoldOutcome::None,
    }
}
