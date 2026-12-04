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
    let bits = match rw.ctx().get_type(ty.base()) {
        Some(Type::Integer(bits)) => *bits,
        Some(Type::Index) => 64,
        _ => return None,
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

/// The tests of `lo <= x <= hi` before `anchor`: told to LLVM (`llvm.intr.assume` of each), or for the VM checked together (`cf.assert`, naming `what`).
fn emit_tests(rw: &mut Rewriter<'_, '_>, anchor: OpId, x: crate::parser::ir::ids::ValueId, lo: i128, hi: i128, check: bool, what: &str) -> Option<()> {
    use crate::parser::ir::template::{Spec, Template};
    let tests = range_tests(rw, anchor, x, lo, hi)?;
    if !check {
        for t in tests {
            let made = rw.create_before(anchor, OpSpec::new("llvm.intr.assume").operand(t));
            rw.editor.copy_name_span(made, anchor);
        }
        return Some(());
    }
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let mut ok = None;
    for t in tests {
        ok = Some(match ok {
            None => t,
            Some(all) => {
                let both = rw.create_before(anchor, OpSpec::new("arith.andi").operands(&[all, t]).result(i1));
                rw.results(both)[0]
            }
        });
    }
    let Some(ok) = ok else { return Some(()) };
    let ty = rw.module().value(x).ty;
    let bits = match rw.ctx().get_type(ty.base()) {
        Some(Type::Integer(n)) => *n,
        Some(Type::Index) => 64,
        _ => 0,
    };
    let max: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let (lo, hi) = (lo as u128 & max, hi as u128 & max);
    let wraps = if lo > hi { " (it wraps)" } else { "" };
    let text = Template::new().text(&format!("{what}: ")).value(Spec::Unsigned).text(&format!(" is outside the range {lo} to {hi}{wraps} the program promised")).to_text();
    let id = rw.module().intern_string(&text);
    let msg = rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
    let made = rw.create_before(anchor, OpSpec::new("cf.assert").operands(&[ok, x]).attr("msg", msg));
    rw.editor.copy_name_span(made, anchor);
    Some(())
}

/// `arith.assume_range`: the tests, and the op is its operand.
fn assume_range_op(rw: &mut Rewriter<'_, '_>, op: OpId, check: bool) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let (lo, hi) = (pattern(rw, op, "lo")?, pattern(rw, op, "hi")?);
    emit_tests(rw, op, x, lo, hi, check, "the value")?;
    rw.replace(op, &[x])
}

/// The `lo` and `hi` of one entry of a function's `arg_attrs` or `res_attrs`.
fn bounds_of(rw: &Rewriter<'_, '_>, entry: &AttrValue) -> Option<(i128, i128)> {
    let AttrValue::Dict(items, _) = entry else { return None };
    let get = |name: &str| {
        let key = rw.module().attr_key(name);
        let (_, v) = items.iter().find(|(k, _)| *k == key)?;
        match rw.ctx().get_attr(*v)? {
            AttrValue::Int(id, _) => rw.module().get_int(*id),
            AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
                AttrValue::Int(id, _) => rw.module().get_int(*id),
                _ => None,
            },
            _ => None,
        }
    };
    Some((get("lo")?, get("hi")?))
}

/// A function's parameters and results that have a range (`{lo, hi}` in `arg_attrs` and `res_attrs`): the tests at the entry, and before each return.
/// (LLVM also gets them as the `range` of the argument and of the result, where the function is translated.)
fn boundary(rw: &mut Rewriter<'_, '_>, func: OpId, check: bool) -> Option<()> {
    use crate::parser::ir::walk::ops_under;
    if rw.m().attr(func, DONE).is_some() {
        return None;
    }
    let list = |rw: &Rewriter<'_, '_>, key: &str| match rw.m().attr(func, key).cloned() {
        Some(AttrValue::List(entries, _)) => entries.iter().map(|e| bounds_of(rw, e)).collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    let (args, results) = (list(rw, "arg_attrs"), list(rw, "res_attrs"));
    if args.iter().chain(&results).all(Option::is_none) {
        return None;
    }
    let (entry, anchor, returns) = {
        let module = rw.module();
        let region = *module.op(func).regions.first()?;
        let entry = *module.region(region).blocks.first()?;
        let anchor = module.block_ops(entry).next()?;
        let returns: Vec<OpId> = ops_under(module, func).into_iter().filter(|&o| module.get_string(module.op(o).name) == "func.return").collect();
        (entry, anchor, returns)
    };
    let params = rw.block_args(entry);
    for (i, bound) in args.iter().enumerate() {
        if let (Some((lo, hi)), Some(&x)) = (bound, params.get(i)) {
            emit_tests(rw, anchor, x, *lo, *hi, check, &format!("argument {i}"))?;
        }
    }
    for ret in returns {
        let values: Vec<_> = rw.module().op(ret).operands.iter().map(|u| u.value).collect();
        for (j, bound) in results.iter().enumerate() {
            if let (Some((lo, hi)), Some(&x)) = (bound, values.get(j)) {
                emit_tests(rw, ret, x, *lo, *hi, check, "the result")?;
            }
        }
    }
    let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(func, |m| m.set_attr(DONE, unit));
    Some(())
}

pub fn check_ranges() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("arith.assume_range").named("check-range").run(|rw, op| assume_range_op(rw, op, true));
    set.on("func.func").named("check-boundary").run(|rw, op| boundary(rw, op, true));
    PatternPass::new("check-ranges", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}

pub fn assume_ranges() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("arith.assume_range").named("assume-range-op").run(|rw, op| assume_range_op(rw, op, false));
    set.on("func.func").named("assume-boundary").run(|rw, op| boundary(rw, op, false));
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
            assert!(message.contains(&format!("the value: {x} is outside the range 1 to 100")), "{message}");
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

    /// `x + 40` through a function whose parameter and result have ranges.
    fn boundary(x: i64) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(
            "func.func @run(%x: i32 {lo = 1, hi = 100}) -> i32 attributes {res_attrs = [{lo = 0, hi = 120}]} {
  %k = arith.constant 40 : i32
  %y = arith.addi %x, %k : i32
  func.return %y : i32
}",
        )?;
        vm.call("run", &[Value::Int(x)])
    }

    #[test]
    fn the_ranges_of_a_function_are_checked_at_its_entry_and_its_return() {
        assert_eq!(boundary(5), Ok(Value::Int(45)));
        assert_eq!(boundary(80), Ok(Value::Int(120)));
        // the argument is outside
        let message = boundary(0).expect_err("argument 0 is outside 1 to 100");
        assert!(message.contains("argument 0: 0 is outside the range 1 to 100"), "{message}");
        // the argument is in, and the result (121) is not
        let message = boundary(81).expect_err("the result is outside 0 to 120");
        assert!(message.contains("the result: 121 is outside the range 0 to 120"), "{message}");
    }

    /// The lowering and the range library agree: the VM stops on exactly the values `IntRange::holds` says are outside.
    #[test]
    fn the_check_agrees_with_the_range_library() {
        use crate::parser::ir::range::IntRange;
        let marks: [u8; 6] = [0, 1, 5, 127, 128, 255];
        let samples: [u8; 9] = [0, 1, 2, 5, 6, 100, 127, 128, 255];
        for lo in marks {
            for hi in marks {
                let range = IntRange::new(8, i128::from(lo), i128::from(hi)).unwrap();
                for x in samples {
                    // the literals are the patterns as signed `i8`s
                    let result = through("i8", i64::from(lo as i8), i64::from(hi as i8), i64::from(x as i8));
                    assert_eq!(result.is_ok(), range.holds(u128::from(x)), "lo {lo} hi {hi} x {x}: {result:?}");
                }
            }
        }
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
