//! `fold-constants`: arithmetic on constants becomes a constant.
//!
//! Floats (`f32` and `f64` scalars) in the operations IEEE 754 fixes the result of: the four arithmetic ones, `remf`,
//! `negf`, the minimums and maximums, comparisons, and `math` `absf`, `sqrt`, `fma`, `copysign`, the roundings and the
//! classifications. A result that is `NaN` or infinite is left to whoever runs the program, and so are the
//! functions a library defines (`sin`, `exp`, …).
//!
//! Integers of a fixed width and booleans, with the rounding divisions, the extended add and multiply that give two
//! results, and the integer `math` functions (`absi`, `ctlz`, `cttz`, `ctpop`, `ipowi`); `index` is abstract (its width is the target's, and a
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
    let mut set = PatternSet::new();
    crate::parser::dialects::vector::fold_patterns(&mut set);
    crate::parser::dialects::arith::algebra_patterns(&mut set);
    PatternPass::new("fold-constants", set)
        .with_folder(std::sync::Arc::new(ArithFolder))
        .with_config(GreedyConfig {
            reseed: false,
            ..GreedyConfig::default()
        })
}

/// An op that has no effect but that it may trap (a division): folded when its operands say it does not.
fn only_traps(flags: crate::parser::ir::flags::OpFlags) -> bool {
    use crate::parser::ir::flags::OpFlags;
    flags.contains(OpFlags::MAY_TRAP)
        && !flags.intersects(
            OpFlags::MAY_LOAD | OpFlags::MAY_STORE | OpFlags::CALL | OpFlags::TERMINATOR,
        )
}

impl Folder for ArithFolder {
    /// Everything it folds is pure, is not itself a constant, and reads constants: all its operands,
    /// or the condition of a `select`.
    fn may_fold(&self, m: &Matchers<'_>, op: OpId) -> bool {
        let data = m.module().op(op);
        if (data.flags.has_side_effects() && !only_traps(data.flags))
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
        let flags = m.module().op(op).flags;
        if flags.has_side_effects() && !only_traps(flags) {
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
        if let Some(done) = extra(m, op, name) {
            return done;
        }
        if let Some(done) = float_fold(m, op, name) {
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

/// What the row of the op in `arith::algebra` says (`x + 0` is `x`, `x * 0` is `0`, `x - x` is `0`): any integer, and
/// `index` for the elements that do not depend on the width.
fn identity(m: &Matchers<'_>, op: OpId, name: &str) -> Option<FoldOutcome> {
    use crate::parser::ir::dialect::dialect::Identity;
    let [a, b] = m.operands::<2>(op)?;
    let ty = m.module().value(a).ty;
    if m.module().value(b).ty != ty {
        return None;
    }
    match crate::parser::dialects::arith::algebra_identity(m, name, a, b, ty)? {
        Identity::Operand(v) => Some(FoldOutcome::Values(vec![v])),
        Identity::Int(n) => {
            let value = Integer::from(n);
            Some(match width(m, ty) {
                Some(bits) => FoldOutcome::Constants(vec![constant(m, ty, bits, &value)]),
                // `index`: a typed integer, which is all its constants are
                None => {
                    let id = m.module.buf.value_store.intern_int(value);
                    let inner = m
                        .ctx
                        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                    let attr = m.ctx.intern_attr(AttrValue::Typed {
                        value: inner,
                        ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    FoldOutcome::Constants(vec![(attr, ty)])
                }
            })
        }
    }
}

/// The width of a fixed-width integer type.
fn width(m: &Matchers<'_>, ty: TypeId) -> Option<u32> {
    m.ctx.get_type(ty)?.int_bits()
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
pub(crate) fn constant(m: &Matchers<'_>, ty: TypeId, bits: u32, x: &Integer) -> (AttrId, TypeId) {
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

/// The ops that are not a plain binary operation: the rounding divisions, the ones with two results, and the integer
/// `math` functions. Done in big integers whatever the width.
fn extra(m: &Matchers<'_>, op: OpId, name: &str) -> Option<FoldOutcome> {
    use std::cmp::Ordering;
    let operands = m
        .module
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect::<Vec<_>>();
    let results = m.results(op);
    let first = *operands.first()?;
    let ty = m.module.value(first).ty;
    let bits = width(m, ty)?;
    if bits == 0
        || operands
            .iter()
            .any(|v| m.module.value(*v).ty != ty && name != "math.ipowi")
    {
        return None;
    }
    let value = |v: ValueId| m.const_value(v).map(|x| unsigned(&x, bits));
    let one = |x: &Integer| constant(m, ty, bits, x);
    match name {
        "arith.ceildivsi" | "arith.ceildivui" | "arith.floordivsi" => {
            let [a, b] = operands[..] else { return None };
            let (ua, ub) = (value(a)?, value(b)?);
            let unsigned_op = name == "arith.ceildivui";
            let (x, y) = if unsigned_op {
                (ua, ub)
            } else {
                (signed(&ua, bits), signed(&ub, bits))
            };
            if y == 0 {
                return None;
            }
            let (mut q, r) = x.clone().div_rem(y.clone());
            if r != 0 {
                let same_sign = (r < 0) == (y < 0);
                if name == "floordivsi" || name == "arith.floordivsi" {
                    if !same_sign {
                        q -= 1;
                    }
                } else if same_sign {
                    q += 1;
                }
            }
            // the one quotient that does not fit is not folded
            let limit = if unsigned_op {
                Integer::from(1) << bits
            } else {
                Integer::from(1) << (bits - 1)
            };
            if (unsigned_op && q >= limit) || (!unsigned_op && (q >= limit || q < -limit.clone())) {
                return None;
            }
            Some(FoldOutcome::Constants(vec![one(&q)]))
        }
        "arith.addui_extended" => {
            let [a, b] = operands[..] else { return None };
            let sum = value(a)? + value(b)?;
            let wrapped = sum >= (Integer::from(1) << bits);
            let flag_ty = m.module.value(*results.get(1)?).ty;
            let flag_bits = width(m, flag_ty)?;
            if flag_bits != 1 {
                return None;
            }
            Some(FoldOutcome::Constants(vec![
                one(&sum),
                constant(m, flag_ty, 1, &Integer::from(u8::from(wrapped))),
            ]))
        }
        "arith.mulsi_extended" | "arith.mului_extended" => {
            let [a, b] = operands[..] else { return None };
            let (ua, ub) = (value(a)?, value(b)?);
            let product = if name == "arith.mulsi_extended" {
                signed(&ua, bits) * signed(&ub, bits)
            } else {
                ua * ub
            };
            let high = product.clone() >> bits;
            Some(FoldOutcome::Constants(vec![one(&product), one(&high)]))
        }
        "math.absi" => {
            let x = signed(&value(first)?, bits);
            Some(FoldOutcome::Constants(vec![one(&x.abs())]))
        }
        "math.bswap" => {
            if bits % 8 != 0 {
                return None;
            }
            let x = value(first)?;
            let mut swapped = Integer::new();
            for i in 0..bits / 8 {
                let byte = (x.clone() >> (8 * i)) & Integer::from(0xff);
                swapped |= byte << (bits - 8 - 8 * i);
            }
            Some(FoldOutcome::Constants(vec![one(&swapped)]))
        }
        "math.ctpop" => {
            let x = value(first)?;
            Some(FoldOutcome::Constants(vec![one(&Integer::from(
                x.count_ones()?,
            ))]))
        }
        "math.ctlz" => {
            let x = value(first)?;
            let lead = if x == 0 {
                bits
            } else {
                bits - x.significant_bits()
            };
            Some(FoldOutcome::Constants(vec![one(&Integer::from(lead))]))
        }
        "math.cttz" => {
            let x = value(first)?;
            let trail = if x == 0 { bits } else { x.find_one(0)? };
            Some(FoldOutcome::Constants(vec![one(&Integer::from(trail))]))
        }
        "math.ipowi" => {
            let [a, e] = operands[..] else { return None };
            let (base, exponent) = (value(a)?, signed(&value(e)?, bits));
            let result = match exponent.cmp(&Integer::ZERO) {
                Ordering::Equal => Integer::from(1),
                Ordering::Greater => {
                    let modulus = Integer::from(1) << bits;
                    base.pow_mod(&exponent, &modulus).ok()?
                }
                // a negative power of an integer is 1, -1, or 0 (and of 0 nothing)
                Ordering::Less => {
                    let b = signed(&base, bits);
                    if b == 1 {
                        Integer::from(1)
                    } else if b == -1 {
                        if exponent.is_even() {
                            Integer::from(1)
                        } else {
                            Integer::from(-1)
                        }
                    } else if b == 0 {
                        return None;
                    } else {
                        Integer::ZERO
                    }
                }
            };
            Some(FoldOutcome::Constants(vec![one(&result)]))
        }
        _ => None,
    }
}

#[cfg(test)]
mod extra_tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    use crate::testing::convert::run;

    /// The text of `body` (in a function of `i8` and `i32` arguments) after `fold-constants, symbol-dce`.
    fn folded(body: &str) -> String {
        let mut c = run(&format!("func.func @f() -> i32 {{\n{body}\n}}"));
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager
            .set_pipeline(Pipeline::parse("fold-constants", &registry).unwrap())
            .keep_going(true);
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .expect("folds");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        text
    }

    fn returns(text: &str, value: &str) -> bool {
        // the returned value is a constant with this value
        let ret = text
            .lines()
            .find(|l| l.trim_start().starts_with("func.return"))
            .unwrap_or("");
        let name = ret
            .split_whitespace()
            .nth(1)
            .unwrap_or("")
            .trim_end_matches(',');
        text.lines().any(|l| {
            l.trim_start()
                .starts_with(&format!("{name} = arith.constant {value} :"))
        })
    }

    #[test]
    fn the_rounding_divisions_fold() {
        for (op, a, b, want) in [
            ("ceildivsi", 7, 2, "4"),
            ("ceildivsi", -7, 2, "-3"),
            ("floordivsi", -7, 2, "-4"),
            ("floordivsi", 7, 2, "3"),
            ("ceildivui", 7, 2, "4"),
            ("ceildivui", 6, 3, "2"),
        ] {
            let t = folded(&format!(" %a = arith.constant {a} : i32\\n %b = arith.constant {b} : i32\\n %r = arith.{op} %a, %b : i32\\n func.return %r : i32").replace("\\n", "\n"));
            assert!(returns(&t, want), "{op} {a} {b}: {t}");
        }
        // by zero: left for whoever runs it
        let t = folded(
            " %a = arith.constant 7 : i32\n %b = arith.constant 0 : i32\n %r = arith.ceildivsi %a, %b : i32\n func.return %r : i32",
        );
        assert!(t.contains("arith.ceildivsi"), "{t}");
    }

    #[test]
    fn the_extended_ops_fold_to_two_constants() {
        // 200 + 100 wraps in 8 bits: 44, and it overflowed
        let t = folded(
            " %a = arith.constant -56 : i8\n %b = arith.constant 100 : i8\n %s, %o = arith.addui_extended %a, %b : i8, i1\n %w = arith.extui %s : i8 to i32\n func.return %w : i32",
        );
        assert!(!t.contains("addui_extended"), "{t}");
        let t = folded(
            " %a = arith.constant 100 : i8\n %b = arith.constant 3 : i8\n %lo, %hi = arith.mului_extended %a, %b : i8\n %w = arith.extui %hi : i8 to i32\n func.return %w : i32",
        );
        // 300 = 0x012C: the high half is 1
        assert!(
            !t.contains("mului_extended") && t.contains("arith.constant 1 : i8"),
            "{t}"
        );
        let t = folded(
            " %a = arith.constant -2 : i8\n %b = arith.constant 3 : i8\n %lo, %hi = arith.mulsi_extended %a, %b : i8\n %w = arith.extsi %hi : i8 to i32\n func.return %w : i32",
        );
        // -6 in 16 bits is 0xFFFA: the high half is -1
        assert!(
            !t.contains("mulsi_extended") && t.contains("arith.constant -1 : i8"),
            "{t}"
        );
    }

    #[test]
    fn bswap_reverses_the_bytes() {
        for (a, ty, want) in [
            ("287454020", "i32", "1144201745"),
            ("4660", "i16", "13330"),
            ("1", "i64", "72057594037927936"),
        ] {
            let t = folded_as(
                ty,
                &format!(
                    " %a = arith.constant {a} : {ty}\n %r = math.bswap %a : {ty}\n func.return %r : {ty}"
                ),
            );
            assert!(
                t.contains(&format!("arith.constant {want} : {ty}")),
                "{ty} {a}: {t}"
            );
        }
    }

    #[test]
    fn the_integer_math_functions_fold() {
        for (op, a, want) in [
            ("absi", "-5", "5"),
            ("ctpop", "255", "8"),
            ("ctlz", "1", "31"),
            ("cttz", "8", "3"),
            ("ctpop", "0", "0"),
        ] {
            let t = folded(&format!(
                " %a = arith.constant {a} : i32\n %r = math.{op} %a : i32\n func.return %r : i32"
            ));
            assert!(returns(&t, want), "{op} {a}: {t}");
        }
        for (a, e, want) in [
            ("3", "4", "81"),
            ("2", "0", "1"),
            ("2", "-1", "0"),
            ("-1", "-3", "-1"),
            ("2", "31", "-2147483648"),
        ] {
            let t = folded(&format!(
                " %a = arith.constant {a} : i32\n %e = arith.constant {e} : i32\n %r = math.ipowi %a, %e : i32\n func.return %r : i32"
            ));
            assert!(returns(&t, want), "ipowi {a} {e}: {t}");
        }
    }
    #[test]
    fn a_lane_of_a_splat_or_an_insert_is_what_was_put_there() {
        // splat: any lane is the scalar
        let t = folded_as("f32", " %x = arith.constant 2.5 : f32\n %i = arith.constant 3 : index\n %v = vector.splat %x : vector<4xf32>\n %r = vector.extractelement %v[%i] : vector<4xf32>\n func.return %r : f32".replace("\\n", "\n").as_str());
        assert!(!t.contains("vector."), "{t}");
        // insert then extract at the same lane
        let t = folded_as("f32", " %x = arith.constant 2.5 : f32\n %y = arith.constant 1.5 : f32\n %i = arith.constant 3 : index\n %v = vector.splat %y : vector<4xf32>\n %w = vector.insertelement %x, %v[%i] : vector<4xf32>\n %r = vector.extractelement %w[%i] : vector<4xf32>\n func.return %r : f32".replace("\\n", "\n").as_str());
        assert!(!t.contains("vector."), "{t}");
        // another lane reads through the insert, to the splat under it
        let t = folded_as("f32", " %x = arith.constant 2.5 : f32\n %y = arith.constant 1.5 : f32\n %i = arith.constant 3 : index\n %j = arith.constant 0 : index\n %v = vector.splat %y : vector<4xf32>\n %w = vector.insertelement %x, %v[%i] : vector<4xf32>\n %r = vector.extractelement %w[%j] : vector<4xf32>\n func.return %r : f32".replace("\\n", "\n").as_str());
        assert!(
            !t.contains("vector.extractelement") && !t.contains("vector.insertelement"),
            "{t}"
        );
    }

    fn folded_as(ret: &str, body: &str) -> String {
        let src = format!("func.func @f() -> {ret} {{\n{body}\n}}");
        let mut c = run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager
            .set_pipeline(Pipeline::parse("fold-constants", &registry).unwrap())
            .keep_going(true);
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .expect("folds");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        text
    }

    #[test]
    fn float_arithmetic_and_the_exact_functions_fold() {
        for (op, a, b, want) in [
            ("addf", "0.5", "0.25", "0.75"),
            ("subf", "1.0", "0.25", "0.75"),
            ("mulf", "1.5", "2.0", "3.0"),
            ("divf", "1.0", "4.0", "0.25"),
            ("remf", "7.5", "2.0", "1.5"),
            ("maximumf", "1.0", "2.0", "2.0"),
            ("minnumf", "1.0", "2.0", "1.0"),
        ] {
            let t = folded_as(
                "f32",
                &format!(
                    " %a = arith.constant {a} : f32\n %b = arith.constant {b} : f32\n %r = arith.{op} %a, %b : f32\n func.return %r : f32"
                ),
            );
            assert!(returns(&t, want), "{op} {a} {b}: {t}");
        }
        for (op, a, want) in [
            ("sqrt", "16.0", "4.0"),
            ("floor", "2.7", "2.0"),
            ("ceil", "2.2", "3.0"),
            ("trunc", "-2.7", "-2.0"),
            ("round", "2.5", "3.0"),
            ("roundeven", "2.5", "2.0"),
            ("absf", "-1.5", "1.5"),
        ] {
            let t = folded_as(
                "f64",
                &format!(
                    " %a = arith.constant {a} : f64\n %r = math.{op} %a : f64\n func.return %r : f64"
                ),
            );
            assert!(returns(&t, want), "{op} {a}: {t}");
        }
        let t = folded_as(
            "f32",
            " %a = arith.constant 2.0 : f32\n %b = arith.constant 3.0 : f32\n %c = arith.constant 1.0 : f32\n %r = math.fma %a, %b, %c : f32\n func.return %r : f32",
        );
        assert!(returns(&t, "7.0"), "{t}");
        let t = folded_as(
            "f32",
            " %a = arith.constant 2.0 : f32\n %r = arith.negf %a : f32\n func.return %r : f32",
        );
        assert!(returns(&t, "-2.0"), "{t}");
        // a result that has no literal is left for whoever runs it
        let t = folded_as(
            "f32",
            " %a = arith.constant 1.0 : f32\n %b = arith.constant 0.0 : f32\n %r = arith.divf %a, %b : f32\n func.return %r : f32",
        );
        assert!(t.contains("arith.divf"), "{t}");
        // comparisons and classifications give a boolean
        let t = folded_as(
            "i1",
            " %a = arith.constant 1.0 : f32\n %b = arith.constant 2.0 : f32\n %r = arith.cmpf olt, %a, %b : f32\n func.return %r : i1",
        );
        assert!(!t.contains("cmpf"), "{t}");
        // what a library defines is not folded
        let t = folded_as(
            "f32",
            " %a = arith.constant 1.0 : f32\n %r = math.sin %a : f32\n func.return %r : f32",
        );
        assert!(t.contains("math.sin"), "{t}");
        // f32 is rounded as f32: 0.1 + 0.2 is not the f64 sum
        let t = folded_as(
            "f32",
            " %a = arith.constant 0.1 : f32\n %b = arith.constant 0.2 : f32\n %r = arith.addf %a, %b : f32\n func.return %r : f32",
        );
        assert!(returns(&t, "0.3"), "{t}");
    }
}

/// The constant `value` of a float type (`f32` or `f64`).
pub(crate) fn float_value(m: &Matchers<'_>, ty: TypeId, value: f64) -> Option<(AttrId, TypeId)> {
    match m.ctx.get_type(ty)? {
        Type::Float(crate::parser::ir::types::FloatKind::F32) => float_constant(m, ty, Scalar::F32(value as f32)),
        Type::Float(crate::parser::ir::types::FloatKind::F64) => float_constant(m, ty, Scalar::F64(value)),
        _ => None,
    }
}

/// The constant `0.0` of a float type (`f32` or `f64`).
pub(crate) fn float_zero(m: &Matchers<'_>, ty: TypeId) -> Option<(AttrId, TypeId)> {
    match m.ctx.get_type(ty)? {
        Type::Float(crate::parser::ir::types::FloatKind::F32) => float_constant(m, ty, Scalar::F32(0.0)),
        Type::Float(crate::parser::ir::types::FloatKind::F64) => float_constant(m, ty, Scalar::F64(0.0)),
        _ => None,
    }
}

/// `1 / c` for a float constant `v` that is finite and not zero, (`arcp` licenses the product's rounding being what it is).
pub(crate) fn exact_reciprocal(m: &Matchers<'_>, v: ValueId) -> Option<(AttrId, TypeId)> {
    let ty = m.module.value(v).ty;
    let x = read_float(m, v)?;
    let r = match x {
        Scalar::F32(c) if c.is_finite() && c != 0.0 && c.is_normal() && (1.0 / c).is_normal() => Scalar::F32(1.0 / c),
        Scalar::F64(c) if c.is_finite() && c != 0.0 && c.is_normal() && (1.0 / c).is_normal() => Scalar::F64(1.0 / c),
        _ => return None,
    };
    float_constant(m, ty, r)
}

/// A float constant, exactly as its type holds it.
#[derive(Clone, Copy)]
enum Scalar {
    F32(f32),
    F64(f64),
}

impl Scalar {
    fn get(self) -> f64 {
        match self {
            Scalar::F32(x) => f64::from(x),
            Scalar::F64(x) => x,
        }
    }
}

fn read_float(m: &Matchers<'_>, v: ValueId) -> Option<Scalar> {
    let ty = m.module.value(v).ty;
    let real = m.const_real(v)?;
    match m.ctx.get_type(ty)? {
        Type::Float(crate::parser::ir::types::FloatKind::F32) => {
            let x = if real.is_decimal {
                real.to_string().parse::<f32>().ok()?
            } else {
                crate::parser::convert::attrs::real_to_f64(real) as f32
            };
            Some(Scalar::F32(x))
        }
        Type::Float(crate::parser::ir::types::FloatKind::F64) => Some(Scalar::F64(
            crate::parser::convert::attrs::real_to_f64(real),
        )),
        _ => None,
    }
}

/// `x` as a decimal constant of type `ty`, with the shortest digits that read back as the same value.
fn float_constant(m: &Matchers<'_>, ty: TypeId, x: Scalar) -> Option<(AttrId, TypeId)> {
    // a mantissa and an exponent hold no infinity, NaN or negative zero: those are not folded
    let (writable, text) = match x {
        Scalar::F32(v) => (v.is_finite() && !(v == 0.0 && v.is_sign_negative()), format!("{v:e}")),
        Scalar::F64(v) => (v.is_finite() && !(v == 0.0 && v.is_sign_negative()), format!("{v:e}")),
    };
    if !writable {
        return None;
    }
    let (digits, exp) = text.split_once('e')?;
    let negative = digits.starts_with('-');
    let digits = digits.trim_start_matches('-');
    let (int_part, frac) = digits.split_once('.').unwrap_or((digits, ""));
    let mut mantissa = Integer::from_str_radix(&format!("{int_part}{frac}"), 10).ok()?;
    let mut exponent = exp.parse::<i64>().ok()? - frac.len() as i64;
    // at least one digit after the point, so it reads back as a float
    while exponent > -1 {
        mantissa *= 10;
        exponent -= 1;
    }
    if negative {
        mantissa = -mantissa;
    }
    let real = rug_real(mantissa, exponent);
    let inner = m.ctx.intern_attr(AttrValue::Real(
        m.module.buf.value_store.intern_real(real),
        TokenSpanIndex::INVALID,
    ));
    let attr = m.ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    Some((attr, ty))
}

fn rug_real(mantissa: Integer, exponent: i64) -> dark_lang_common::value_store::Real {
    dark_lang_common::value_store::Real::new(mantissa, Integer::from(exponent), true)
}

fn float_fold(m: &Matchers<'_>, op: OpId, name: &str) -> Option<FoldOutcome> {
    let operands: Vec<ValueId> = m.module.op(op).operands.iter().map(|u| u.value).collect();
    let results = m.results(op);
    let first = *operands.first()?;
    let ty = m.module.value(first).ty;
    if !matches!(m.ctx.get_type(ty)?, Type::Float(_)) {
        return None;
    }
    let args: Vec<Scalar> = operands
        .iter()
        .map(|v| read_float(m, *v))
        .collect::<Option<_>>()?;
    let result_ty = m.module.value(*results.first()?).ty;
    // comparisons and classifications give a boolean
    let boolean = |holds: bool| -> Option<FoldOutcome> {
        (width(m, result_ty)? == 1).then(|| {
            FoldOutcome::Constants(vec![constant(
                m,
                result_ty,
                1,
                &Integer::from(u8::from(holds)),
            )])
        })
    };
    match name {
        "arith.cmpf" => {
            let predicate = match m.attr(op, "predicate")? {
                AttrValue::Str(s, _) => m.module.get_string(*s),
                _ => return None,
            };
            let [a, b] = args[..] else { return None };
            let (x, y) = (a.get(), b.get());
            let unordered = x.is_nan() || y.is_nan();
            let holds = match predicate {
                "oeq" => !unordered && x == y,
                "ogt" => !unordered && x > y,
                "oge" => !unordered && x >= y,
                "olt" => !unordered && x < y,
                "ole" => !unordered && x <= y,
                "one" => !unordered && x != y,
                "ord" => !unordered,
                "ueq" => unordered || x == y,
                "ugt" => unordered || x > y,
                "uge" => unordered || x >= y,
                "ult" => unordered || x < y,
                "ule" => unordered || x <= y,
                "une" => unordered || x != y,
                "uno" => unordered,
                _ => return None,
            };
            return boolean(holds);
        }
        "math.isnan" => return boolean(args[0].get().is_nan()),
        "math.isinf" => return boolean(args[0].get().is_infinite()),
        "math.isfinite" => return boolean(args[0].get().is_finite()),
        "math.isnormal" => {
            return boolean(match args[0] {
                Scalar::F32(x) => x.is_normal(),
                Scalar::F64(x) => x.is_normal(),
            });
        }
        _ => float_unary_or_binary(m, name, &args, result_ty),
    }
}

/// The arithmetic and the exact functions, on `f32` or `f64` by what the operands are.
fn float_unary_or_binary(
    m: &Matchers<'_>,
    name: &str,
    args: &[Scalar],
    result_ty: TypeId,
) -> Option<FoldOutcome> {
    let all32 = args.iter().all(|a| matches!(a, Scalar::F32(_)));
    fn compute<T: Copy + num_like::Float>(name: &str, a: &[T]) -> Option<T> {
        Some(match (name, a) {
            ("arith.addf", [x, y]) => x.add(*y),
            ("arith.subf", [x, y]) => x.sub(*y),
            ("arith.mulf", [x, y]) => x.mul(*y),
            ("arith.divf", [x, y]) => x.div(*y),
            ("arith.remf", [x, y]) => x.rem(*y),
            ("arith.negf", [x]) => x.neg(),
            ("arith.maximumf", [x, y]) => x.maximum(*y),
            ("arith.minimumf", [x, y]) => x.minimum(*y),
            ("arith.maxnumf", [x, y]) => x.maxnum(*y),
            ("arith.minnumf", [x, y]) => x.minnum(*y),
            ("math.absf", [x]) => x.abs(),
            ("math.sqrt", [x]) => x.sqrt(),
            ("math.ceil", [x]) => x.ceil(),
            ("math.floor", [x]) => x.floor(),
            ("math.trunc", [x]) => x.trunc(),
            ("math.round", [x]) => x.round(),
            ("math.roundeven", [x]) => x.round_even(),
            ("math.copysign", [x, y]) => x.copysign(*y),
            ("math.fma", [x, y, z]) => x.fma(*y, *z),
            _ => return None,
        })
    }
    let value = if all32 {
        let a: Vec<f32> = args
            .iter()
            .map(|s| match s {
                Scalar::F32(x) => *x,
                Scalar::F64(x) => *x as f32,
            })
            .collect();
        Scalar::F32(compute(name, &a)?)
    } else {
        let a: Vec<f64> = args.iter().map(|s| s.get()).collect();
        Scalar::F64(compute(name, &a)?)
    };
    Some(FoldOutcome::Constants(vec![float_constant(
        m, result_ty, value,
    )?]))
}

/// The few operations folding needs, the same for `f32` and `f64`.
mod num_like {
    pub trait Float: Sized {
        fn add(self, o: Self) -> Self;
        fn sub(self, o: Self) -> Self;
        fn mul(self, o: Self) -> Self;
        fn div(self, o: Self) -> Self;
        fn rem(self, o: Self) -> Self;
        fn neg(self) -> Self;
        fn abs(self) -> Self;
        fn sqrt(self) -> Self;
        fn ceil(self) -> Self;
        fn floor(self) -> Self;
        fn trunc(self) -> Self;
        fn round(self) -> Self;
        fn round_even(self) -> Self;
        fn copysign(self, o: Self) -> Self;
        fn fma(self, a: Self, b: Self) -> Self;
        fn maximum(self, o: Self) -> Self;
        fn minimum(self, o: Self) -> Self;
        fn maxnum(self, o: Self) -> Self;
        fn minnum(self, o: Self) -> Self;
    }
    macro_rules! float_impl {
        ($t:ty) => {
            impl Float for $t {
                fn add(self, o: Self) -> Self {
                    self + o
                }
                fn sub(self, o: Self) -> Self {
                    self - o
                }
                fn mul(self, o: Self) -> Self {
                    self * o
                }
                fn div(self, o: Self) -> Self {
                    self / o
                }
                fn rem(self, o: Self) -> Self {
                    self % o
                }
                fn neg(self) -> Self {
                    -self
                }
                fn abs(self) -> Self {
                    <$t>::abs(self)
                }
                fn sqrt(self) -> Self {
                    <$t>::sqrt(self)
                }
                fn ceil(self) -> Self {
                    <$t>::ceil(self)
                }
                fn floor(self) -> Self {
                    <$t>::floor(self)
                }
                fn trunc(self) -> Self {
                    <$t>::trunc(self)
                }
                fn round(self) -> Self {
                    <$t>::round(self)
                }
                fn round_even(self) -> Self {
                    <$t>::round_ties_even(self)
                }
                fn copysign(self, o: Self) -> Self {
                    <$t>::copysign(self, o)
                }
                fn fma(self, a: Self, b: Self) -> Self {
                    <$t>::mul_add(self, a, b)
                }
                // a NaN in either wins for maximum/minimum, and loses for maxnum/minnum
                fn maximum(self, o: Self) -> Self {
                    if self.is_nan() || o.is_nan() {
                        <$t>::NAN
                    } else {
                        <$t>::max(self, o)
                    }
                }
                fn minimum(self, o: Self) -> Self {
                    if self.is_nan() || o.is_nan() {
                        <$t>::NAN
                    } else {
                        <$t>::min(self, o)
                    }
                }
                fn maxnum(self, o: Self) -> Self {
                    <$t>::max(self, o)
                }
                fn minnum(self, o: Self) -> Self {
                    <$t>::min(self, o)
                }
            }
        };
    }
    float_impl!(f32);
    float_impl!(f64);
}
