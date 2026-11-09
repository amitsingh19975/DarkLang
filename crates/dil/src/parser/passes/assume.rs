//! `assume-ranges`: what the program says of a value, told to LLVM. An op with `{range = [lo, hi]}` and an integer (or `index`) result is followed by
//! `llvm.intr.assume` of `lo <= result <= hi`, which the JIT's LLVM uses to fold comparisons and bounds it can then see are settled (and which is undefined
//! behaviour when it is false, so the attribute is a promise). The VM ignores it.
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

pub fn assume_ranges() -> PatternPass {
    let mut set = PatternSet::new();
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
