//! `assume-ranges`: what the program says of a value, told to LLVM. An op with `{range = [lo, hi]}` and an integer (or `index`) result is followed by
//! `llvm.intr.assume` of `lo <= result <= hi`, which the JIT's LLVM uses to fold comparisons and bounds it can then see are settled (and which is undefined
//! behaviour when it is false, so the attribute is a promise). The VM ignores it.
//!
//! `arith.assume_range %x {lo, hi} : iN` says the same of a value that has no op of its own to carry the attribute (a parameter, a loaded value, one a
//! type says is in a range). `lo` and `hi` are bit patterns in unsigned order, inclusive; when `lo > hi` the range wraps (`lo` up to the largest value, then
//! the smallest up to `hi`), so `{lo = 1, hi = -1}` is every integer but 0. `assume-ranges` turns it into `llvm.intr.assume` of the tests the range is made of
//! (one for each bound, one `!=` when a single value is left out, an `or` for a range that wraps: the shapes LLVM reads a range from) and takes the op out;
//! `check-ranges`, for the VM, makes them a `cf.assert` that names the value.
//!
//! ```text
//! %i = arith.addi %x, %y {range = [0, 7]} : index           %c0 = arith.cmpi sge, %i, 0     %c1 = arith.cmpi sle, %i, 7
//!                                                     =>    llvm.intr.assume (%c0 and %c1)
//! ```

use crate::parser::{
    ir::{attr::AttrValue, ids::OpId, loc::TokenSpanIndex, types::Type},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

const DONE: &str = "assumed";

/// `llvm.intr.assume (value >= lo and value <= hi)` right after `after`, the ops standing where `after` was written.
pub fn assume_between(
    rw: &mut Rewriter<'_, '_>,
    after: OpId,
    value: crate::parser::ir::ids::ValueId,
    lo: i128,
    hi: i128,
    signed: bool,
) -> Option<()> {
    let ty = rw.module().value(value).ty;
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let constant = |rw: &mut Rewriter<'_, '_>, n: i128| {
        let id = rw.module().intern_int(n);
        let inner = rw
            .ctx()
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let attr = rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty,
            span: TokenSpanIndex::INVALID,
        });
        let next = rw.module().op(after).next;
        rw.constant(next, attr, ty)
    };
    let next = rw.module().op(after).next;
    if !next.is_valid() {
        return None;
    }
    let (low, high) = (constant(rw, lo), constant(rw, hi));
    let predicate = |rw: &mut Rewriter<'_, '_>, name: &str| {
        let id = rw.module().intern_string(name);
        rw.ctx()
            .intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
    };
    let (ge, le) = if signed {
        (predicate(rw, "sge"), predicate(rw, "sle"))
    } else {
        (predicate(rw, "uge"), predicate(rw, "ule"))
    };
    let a = rw.create_before(
        next,
        OpSpec::new("arith.cmpi")
            .operands(&[value, low])
            .result(i1)
            .attr("predicate", ge),
    );
    let b = rw.create_before(
        next,
        OpSpec::new("arith.cmpi")
            .operands(&[value, high])
            .result(i1)
            .attr("predicate", le),
    );
    let both = rw.create_before(
        next,
        OpSpec::new("arith.andi")
            .operands(&[rw.results(a)[0], rw.results(b)[0]])
            .result(i1),
    );
    let made = rw.create_before(
        next,
        OpSpec::new("llvm.intr.assume").operand(rw.results(both)[0]),
    );
    for op in [a, b, both, made] {
        rw.editor.copy_name_span(op, after);
    }
    Some(())
}

fn pattern(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> Option<i128> {
    let bound = |a: &AttrValue| match a {
        AttrValue::Int(id, _) => rw.module().get_int(*id),
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value) {
            Some(AttrValue::Int(id, _)) => rw.module().get_int(*id),
            _ => None,
        },
        _ => None,
    };
    bound(rw.m().attr(op, key)?)
}

/// The tests that `lo <= x <= hi` is made of (as bit patterns, in unsigned order; wrapping when `lo > hi`), before `anchor`. None for a type that is not an
/// integer; an empty list when the range is all of the width.
fn range_tests(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    x: crate::parser::ir::ids::ValueId,
    lo: i128,
    hi: i128,
) -> Option<Vec<crate::parser::ir::ids::ValueId>> {
    let ty = rw.module().value(x).ty;
    let Some(Type::Integer(bits)) = rw.ctx().get_type(ty.base()).cloned() else {
        return None;
    };
    // the patterns as unsigned numbers of the width (a 128-bit one is its two's complement)
    let max: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let (lo, hi) = (lo as u128 & max, hi as u128 & max);
    // `lo` is the pattern after `hi`: every value is in
    if hi.wrapping_add(1) & max == lo {
        return Some(Vec::new());
    }
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let constant = |rw: &mut Rewriter<'_, '_>, n: u128| {
        let id = rw.module().intern_int(n as i128);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let attr = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        rw.constant(anchor, attr, ty)
    };
    let word = |rw: &mut Rewriter<'_, '_>, name: &str| {
        let id = rw.module().intern_string(name);
        rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
    };
    let test = |rw: &mut Rewriter<'_, '_>, predicate: &str, n: u128| {
        let c = constant(rw, n);
        let p = word(rw, predicate);
        let made = rw.create_before(anchor, OpSpec::new("arith.cmpi").operands(&[x, c]).result(i1).attr("predicate", p));
        rw.results(made)[0]
    };
    let mut tests = Vec::new();
    if lo <= hi {
        if lo > 0 {
            tests.push(test(rw, "uge", lo));
        }
        if hi < max {
            tests.push(test(rw, "ule", hi));
        }
    } else if lo == hi.wrapping_add(2) & max {
        // one value left out
        tests.push(test(rw, "ne", hi.wrapping_add(1) & max));
    } else {
        let a = test(rw, "uge", lo);
        let b = test(rw, "ule", hi);
        let either = rw.create_before(anchor, OpSpec::new("arith.ori").operands(&[a, b]).result(i1));
        tests.push(rw.results(either)[0]);
    }
    Some(tests)
}

/// `arith.assume_range`: the tests, told to LLVM (`llvm.intr.assume` of each), and the op is its operand.
fn assume_range_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let (lo, hi) = (pattern(rw, op, "lo")?, pattern(rw, op, "hi")?);
    for t in range_tests(rw, op, x, lo, hi)? {
        let made = rw.create_before(op, OpSpec::new("llvm.intr.assume").operand(t));
        rw.editor.copy_name_span(made, op);
    }
    rw.replace(op, &[x])
}

/// `arith.assume_range`, for the VM: the tests are checked, and the program stops where one fails, naming the value.
fn check_range_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    use crate::parser::ir::template::{Spec, Template};
    let [x] = rw.operands::<1>(op)?;
    let (lo, hi) = (pattern(rw, op, "lo")?, pattern(rw, op, "hi")?);
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let tests = range_tests(rw, op, x, lo, hi)?;
    let mut ok = None;
    for t in tests {
        ok = Some(match ok {
            None => t,
            Some(all) => {
                let both = rw.create_before(op, OpSpec::new("arith.andi").operands(&[all, t]).result(i1));
                rw.results(both)[0]
            }
        });
    }
    if let Some(ok) = ok {
        let ty = rw.module().value(x).ty;
        let bits = match rw.ctx().get_type(ty.base()) {
            Some(Type::Integer(n)) => *n,
            _ => 0,
        };
        let max: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
        let (lo, hi) = (lo as u128 & max, hi as u128 & max);
        let wraps = if lo > hi { " (it wraps)" } else { "" };
        let text = Template::new().text("the value ").value(Spec::Unsigned).text(&format!(" is outside the range {lo} to {hi}{wraps} the program promised")).to_text();
        let id = rw.module().intern_string(&text);
        let msg = rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
        let made = rw.create_before(op, OpSpec::new("cf.assert").operands(&[ok, x]).attr("msg", msg));
        rw.editor.copy_name_span(made, op);
    }
    rw.replace(op, &[x])
}

pub fn check_ranges() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("arith.assume_range").named("check-range").run(check_range_op);
    PatternPass::new("check-ranges", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}

pub fn assume_ranges() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("arith.assume_range").named("assume-range-op").run(assume_range_op);
    set.on_any().named("assume-range").run(|rw, op| {
        if rw.m().attr(op, DONE).is_some() {
            return None;
        }
        let Some(AttrValue::List(bounds, _)) = rw.m().attr(op, "range").cloned() else {
            return None;
        };
        let value = *rw.results(op).first()?;
        let ty = rw.module().value(value).ty;
        if !matches!(
            rw.ctx().get_type(ty.base()),
            Some(Type::Integer(_) | Type::Index)
        ) {
            return None;
        }
        let num = |rw: &Rewriter<'_, '_>, a: &AttrValue| match a {
            AttrValue::Int(id, _) => rw.module().get_int(*id),
            AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value) {
                Some(AttrValue::Int(id, _)) => rw.module().get_int(*id),
                _ => None,
            },
            _ => None,
        };
        let [lo, hi] = &bounds[..] else { return None };
        let (lo, hi) = (num(rw, lo)?, num(rw, hi)?);
        assume_between(rw, op, value, lo, hi, true)?;
        let unit = rw
            .ctx()
            .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        rw.modify(op, |m| m.set_attr(DONE, unit));
        Some(())
    });
    PatternPass::new("assume-ranges", set).with_config(GreedyConfig {
        reseed: false,
        erase_trivially_dead: false,
        ..GreedyConfig::default()
    })
}

#[cfg(test)]
mod tests {
    use crate::vm::{Value, Vm};

    /// `x` through `arith.assume_range {lo, hi}`, as an `i32` (or the width `ty` says).
    fn through(ty: &str, lo: i64, hi: i64, x: i64) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(&format!(
            "func.func @run(%x: {ty}) -> {ty} {{\n  %y = arith.assume_range %x {{lo = {lo} : {ty}, hi = {hi} : {ty}}} : {ty}\n  func.return %y : {ty}\n}}"
        ))?;
        vm.call("run", &[Value::Int(x)])
    }

    #[test]
    fn a_value_in_range_passes_through() {
        assert_eq!(through("i32", 1, 100, 1), Ok(Value::Int(1)));
        assert_eq!(through("i32", 1, 100, 100), Ok(Value::Int(100)));
        assert_eq!(through("i32", 1, 100, 42), Ok(Value::Int(42)));
    }

    #[test]
    fn a_value_out_of_range_stops_the_program_and_is_named() {
        for x in [0, 101, 5000] {
            let r = through("i32", 1, 100, x);
            let message = r.expect_err("outside the range");
            assert!(message.contains(&format!("the value {x} is outside the range 1 to 100")), "{message}");
        }
    }

    #[test]
    fn a_range_that_wraps_leaves_out_what_is_between() {
        // `NonZero(i32)`: 1 up to the largest unsigned pattern, which is -1 (the range wraps in signed order, not in the bit patterns)
        assert_eq!(through("i32", 1, -1, -7), Ok(Value::Int(-7)));
        assert_eq!(through("i32", 1, -1, 9), Ok(Value::Int(9)));
        assert!(through("i32", 1, -1, 0).is_err());
        // -5 ..= 5 as patterns: from 2^32 - 5 up and on to 5 (it wraps)
        assert_eq!(through("i32", -5, 5, -3), Ok(Value::Int(-3)));
        assert_eq!(through("i32", -5, 5, 4), Ok(Value::Int(4)));
        assert!(through("i32", -5, 5, 6).is_err());
        assert!(through("i32", -5, 5, -6).is_err());
    }

    #[test]
    fn a_narrow_width_and_the_whole_width() {
        assert_eq!(through("i8", 0, 31, 31), Ok(Value::Int(31)));
        assert!(through("i8", 0, 31, 32).is_err());
        // every value: no test at all
        assert_eq!(through("i8", 0, -1, 77), Ok(Value::Int(77)));
        assert_eq!(through("i32", 6, 5, 77), Ok(Value::Int(77)));
    }
}
