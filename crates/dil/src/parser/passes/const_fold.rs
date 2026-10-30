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
        .with_config(GreedyConfig {
            reseed: false,
            ..GreedyConfig::default()
        })
}

impl Folder for ArithFolder {
    /// Everything it folds is pure, is not itself a constant, and reads constants: all its operands,
    /// or the condition of a `select`.
    fn may_fold(&self, m: &Matchers<'_>, op: OpId) -> bool {
        let data = m.module().op(op);
        if data.flags.has_side_effects()
            || data
                .flags
                .contains(crate::parser::ir::flags::OpFlags::IS_CONST)
            || data.operands.is_empty()
        {
            return false;
        }
        let constant = |v: ValueId| {
            m.defining_op(v).is_some_and(|d| {
                m.module()
                    .op(d)
                    .flags
                    .contains(crate::parser::ir::flags::OpFlags::IS_CONST)
            })
        };
        data.operands.iter().all(|u| constant(u.value))
            || (data.operands.len() == 3 && constant(data.operands[0].value))
            // `x + 0`, `x * 1`: one constant operand of an op that has an identity
            || (data.operands.len() == 2 && data.operands.iter().any(|u| constant(u.value)))
    }

    fn fold(&self, m: &Matchers<'_>, op: OpId) -> FoldOutcome {
        // everything it folds is pure: the flags rule out most ops before their name is looked at
        if m.module().op(op).flags.has_side_effects() {
            return FoldOutcome::None;
        }
        let name = m.name(op);
        if name == "arith.select" {
            return select(m, op);
        }
        if name == "arith.cmpi" {
            return compare(m, op).unwrap_or(FoldOutcome::None);
        }
        if let Some(done) = identity(m, op, name) {
            return done;
        }
        binary(m, op, name).unwrap_or(FoldOutcome::None)
    }

    fn materialize(&self, value: AttrId, ty: TypeId) -> Option<OpSpec> {
        Some(
            OpSpec::new("arith.constant")
                .result(ty)
                .attr("value", value),
        )
    }
}

/// `x + 0`, `0 + x`, `x - 0`, `x * 1`, `x / 1`, `x | 0`, `x ^ 0`, `x << 0` are `x`; `x * 0` and
/// `x & 0` are `0`. Any integer wider than one bit, and `index`: nothing here depends on the width.
fn identity(m: &Matchers<'_>, op: OpId, name: &str) -> Option<FoldOutcome> {
    let [a, b] = m.operands::<2>(op)?;
    let ty = m.module().value(a).ty;
    match m.ctx.get_type(ty)? {
        Type::Integer(bits) if *bits > 1 => {}
        Type::Index => {}
        _ => return None,
    }
    if m.module().value(b).ty != ty {
        return None;
    }
    let (ca, cb) = (m.const_int(a), m.const_int(b));
    let value = |v: ValueId| Some(FoldOutcome::Values(vec![v]));
    let zero = || {
        let id = m.module.buf.value_store.intern_int(Integer::from(0));
        let inner = m.ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let attr = m.ctx.intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        Some(FoldOutcome::Constants(vec![(attr, ty)]))
    };
    match name {
        "arith.addi" | "arith.ori" | "arith.xori" => match (ca, cb) {
            (_, Some(0)) => value(a),
            (Some(0), _) => value(b),
            _ => None,
        },
        "arith.subi" | "arith.shli" | "arith.shrsi" | "arith.shrui" => (cb == Some(0)).then(|| FoldOutcome::Values(vec![a])),
        "arith.muli" => match (ca, cb) {
            (_, Some(1)) => value(a),
            (Some(1), _) => value(b),
            (_, Some(0)) | (Some(0), _) => zero(),
            _ => None,
        },
        "arith.divsi" | "arith.divui" => (cb == Some(1)).then(|| FoldOutcome::Values(vec![a])),
        "arith.andi" => (ca == Some(0) || cb == Some(0)).then(zero).flatten(),
        _ => None,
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
    if bits > 0 && x.get_bit(bits - 1) {
        x.clone() - (Integer::from(1) << bits)
    } else {
        x.clone()
    }
}

/// The constant `x` of the integer type `ty` as an attribute: a boolean for `i1`, a typed integer
/// (the signed reading) otherwise.
fn constant(m: &Matchers<'_>, ty: TypeId, bits: u32, x: &Integer) -> (AttrId, TypeId) {
    let x = unsigned(x, bits);
    let attr = if bits == 1 {
        m.ctx
            .intern_attr(AttrValue::Bool(x != 0, TokenSpanIndex::INVALID))
    } else {
        let id = m.module.buf.value_store.intern_int(signed(&x, bits));
        let inner = m
            .ctx
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        m.ctx.intern_attr(AttrValue::Typed {
            value: inner,
            ty,
            span: TokenSpanIndex::INVALID,
        })
    };
    (attr, ty)
}

/// The low `bits` bits (`bits` is 1 to 64).
fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// `x`, `bits` wide, read as two's complement.
fn sign_extend(x: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((x << shift) as i64) >> shift
}

/// [`constant`] for a result of at most 64 bits, given as its unsigned reading.
fn small_constant(m: &Matchers<'_>, ty: TypeId, bits: u32, x: u64) -> (AttrId, TypeId) {
    let attr = if bits == 1 {
        m.ctx
            .intern_attr(AttrValue::Bool(x & 1 != 0, TokenSpanIndex::INVALID))
    } else {
        let id = m
            .module
            .buf
            .value_store
            .intern_int(Integer::from(sign_extend(x & mask(bits), bits)));
        let inner = m
            .ctx
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        m.ctx.intern_attr(AttrValue::Typed {
            value: inner,
            ty,
            span: TokenSpanIndex::INVALID,
        })
    };
    (attr, ty)
}

/// [`binary`] for operands of at most 64 bits, in machine arithmetic: what it returns for a
/// shift by the width or more, a division by zero and `MIN / -1` is nothing, as for the wide path.
fn small_binary(
    m: &Matchers<'_>,
    name: &str,
    ty: TypeId,
    bits: u32,
    a: i128,
    b: i128,
) -> Option<FoldOutcome> {
    let result = small_compute(name, bits, a, b)?;
    Some(FoldOutcome::Constants(vec![small_constant(
        m, ty, bits, result,
    )]))
}

/// The result of `name` on `a` and `b` (`bits` wide, 1 to 64), as its unsigned reading.
fn small_compute(name: &str, bits: u32, a: i128, b: i128) -> Option<u64> {
    let k = mask(bits);
    let (x, y) = (a as u64 & k, b as u64 & k);
    let (sx, sy) = (sign_extend(x, bits), sign_extend(y, bits));
    let shift = || (y < bits as u64).then_some(y as u32);
    let result: u64 = match name {
        "arith.addi" => x.wrapping_add(y),
        "arith.subi" => x.wrapping_sub(y),
        "arith.muli" => x.wrapping_mul(y),
        "arith.andi" => x & y,
        "arith.ori" => x | y,
        "arith.xori" => x ^ y,
        "arith.shli" => x << shift()?,
        "arith.shrui" => x >> shift()?,
        "arith.shrsi" => (sx >> shift()?) as u64,
        "arith.divui" if y != 0 => x / y,
        "arith.remui" if y != 0 => x % y,
        "arith.divsi" | "arith.remsi" => {
            let min = sign_extend(1u64 << (bits - 1), bits);
            if sy == 0 || (sx == min && sy == -1) {
                return None;
            }
            (if name == "arith.divsi" {
                sx / sy
            } else {
                sx % sy
            }) as u64
        }
        "arith.maxui" => x.max(y),
        "arith.minui" => x.min(y),
        "arith.maxsi" => {
            if sx >= sy {
                x
            } else {
                y
            }
        }
        "arith.minsi" => {
            if sx <= sy {
                x
            } else {
                y
            }
        }
        _ => return None,
    };
    Some(result & k)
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
    if (1..=64).contains(&bits) {
        // the common widths: plain machine arithmetic, no big integers made on the way
        return small_binary(m, name, ty, bits, m.const_i128(a)?, m.const_i128(b)?);
    }
    let result = wide_compute(name, bits, &m.const_value(a)?, &m.const_value(b)?)?;
    Some(FoldOutcome::Constants(vec![constant(m, ty, bits, &result)]))
}

/// [`small_compute`] for any width, in big integers; the result is its unsigned reading.
fn wide_compute(name: &str, bits: u32, a: &Integer, b: &Integer) -> Option<Integer> {
    let (x, y) = (unsigned(a, bits), unsigned(b, bits));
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
            if name == "arith.divsi" {
                sx / sy
            } else {
                sx % sy
            }
        }
        "arith.maxui" => x.max(y),
        "arith.minui" => x.min(y),
        "arith.maxsi" => {
            if sx >= sy {
                x
            } else {
                y
            }
        }
        "arith.minsi" => {
            if sx <= sy {
                x
            } else {
                y
            }
        }
        _ => return None,
    };
    Some(unsigned(&result, bits))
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
    let predicate = match m.attr(op, "predicate")? {
        AttrValue::Str(s, _) => m.module.get_string(*s),
        _ => return None,
    };
    if (1..=64).contains(&bits) {
        let (x, y) = (
            m.const_i128(a)? as u64 & mask(bits),
            m.const_i128(b)? as u64 & mask(bits),
        );
        let (sx, sy) = (sign_extend(x, bits), sign_extend(y, bits));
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
        return Some(FoldOutcome::Constants(vec![small_constant(
            m,
            result_ty,
            1,
            holds as u64,
        )]));
    }
    let (x, y) = (
        unsigned(&m.const_value(a)?, bits),
        unsigned(&m.const_value(b)?, bits),
    );
    let (sx, sy) = (signed(&x, bits), signed(&y, bits));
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
    Some(FoldOutcome::Constants(vec![constant(
        m,
        result_ty,
        1,
        &Integer::from(holds as u8),
    )]))
}

/// `select %c, %a, %b` with a constant `%c` is the operand it picks; with both operands the same
/// value it is that value.
fn select(m: &Matchers<'_>, op: OpId) -> FoldOutcome {
    let Some([cond, a, b]) = m.operands::<3>(op) else {
        return FoldOutcome::None;
    };
    let picked: Option<ValueId> = match m.const_bool(cond) {
        Some(true) => Some(a),
        Some(false) => Some(b),
        None => (a == b).then_some(a),
    };
    match picked {
        Some(v)
            if m.results(op).len() == 1
                && m.module.value(v).ty == m.module.value(m.results(op)[0]).ty =>
        {
            FoldOutcome::Values(vec![v])
        }
        _ => FoldOutcome::None,
    }
}

#[cfg(test)]
mod arithmetic_tests {
    use super::*;

    /// The machine arithmetic for widths up to 64 must agree with the big-integer path.
    #[test]
    fn small_and_wide_arithmetic_agree() {
        const OPS: &[&str] = &[
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.andi",
            "arith.ori",
            "arith.xori",
            "arith.shli",
            "arith.shrui",
            "arith.shrsi",
            "arith.divui",
            "arith.remui",
            "arith.divsi",
            "arith.remsi",
            "arith.maxui",
            "arith.minui",
            "arith.maxsi",
            "arith.minsi",
        ];
        let samples: [i128; 14] = [
            0,
            1,
            2,
            3,
            7,
            8,
            -1,
            -2,
            -128,
            127,
            255,
            i32::MAX as i128,
            i64::MIN as i128,
            u64::MAX as i128,
        ];
        for bits in [1u32, 2, 7, 8, 16, 31, 32, 33, 63, 64] {
            for &name in OPS {
                for &a in &samples {
                    for &b in &samples {
                        let small = small_compute(name, bits, a, b);
                        let wide = wide_compute(name, bits, &Integer::from(a), &Integer::from(b));
                        assert_eq!(
                            small.map(Integer::from),
                            wide,
                            "{name} on {a} and {b}, {bits} bits"
                        );
                    }
                }
            }
        }
    }
}
