//! `track-allocations`: next to each call of the heap's functions, the `dbg` ops that tell the debugging runtime what the program allocates and frees.
//!
//! ```text
//! %p = func.call @malloc(%n)         %p = func.call @malloc(%n)
//!                              =>    dbg.mem.track %p, %n : index
//!
//! func.call @free(%p)                dbg.mem.untrack %p
//!                              =>    func.call @free(%p)
//!
//! %q = func.call @realloc(%p, %n)    dbg.mem.untrack %p
//!                              =>    %q = func.call @realloc(%p, %n)
//!                                    dbg.mem.track %q, %n : index
//! ```
//!
//! (`calloc` tracks the product of its two counts, `aligned_alloc` its second operand.) The ops stand where the call was written, so the report
//! of a leak points at the allocation. A call that has its ops already is left alone: the pass can run twice.
//!
//! This is what makes the tracking the program's and not the allocator's: leave the pass out, and the heap does not keep account (see
//! `Accounting::Ops`); a block the program allocates by other means can be told to the runtime by writing the ops.

use crate::parser::{
    ir::{attr::AttrValue, ids::OpId},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

pub const TRACK: &str = "dbg.mem.track";
pub const UNTRACK: &str = "dbg.mem.untrack";

fn callee(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    if rw.m().name(op) != "func.call" {
        return None;
    }
    match rw.m().attr(op, "callee") {
        Some(AttrValue::SymbolRef(path, _)) => path.last().map(|id| rw.module().get_ident(*id).to_owned()),
        _ => None,
    }
}

/// Whether `op` is `name` and reads `value` first.
fn is_op_on(rw: &Rewriter<'_, '_>, op: OpId, name: &str, value: crate::parser::ir::ids::ValueId) -> bool {
    op.is_valid() && rw.m().name(op) == name && rw.module().op(op).operands.first().is_some_and(|o| o.value == value)
}

pub fn track_allocations() -> PatternPass {
    let mut set = PatternSet::new();
    set.on_any().named("track-allocation").run(move |rw, op| {
        let name = callee(rw, op)?;
        // a block `prove-lifetimes` settled needs no record
        if rw.m().attr(op, super::lifetimes::UNTRACKED).is_some() {
            return None;
        }
        let operands: Vec<_> = rw.module().op(op).operands.iter().map(|o| o.value).collect();
        let (prev, next) = (rw.module().op(op).prev, rw.module().op(op).next);
        let mut changed = false;
        // the block that goes before the call
        if matches!(name.as_str(), "free" | "realloc") {
            let &pointer = operands.first()?;
            if !is_op_on(rw, prev, UNTRACK, pointer) {
                rw.create_before(op, OpSpec::new(UNTRACK).operand(pointer));
                changed = true;
            }
        }
        // the block that comes out of it
        if matches!(name.as_str(), "malloc" | "calloc" | "aligned_alloc" | "realloc") && next.is_valid() {
            let &result = rw.results(op).first()?;
            if !is_op_on(rw, next, TRACK, result) {
                // right after the call (after the product of `calloc`'s counts, which is made there)
                let mut after = op;
                let size = match name.as_str() {
                    "malloc" => *operands.first()?,
                    "aligned_alloc" | "realloc" => *operands.get(1)?,
                    _ => {
                        let (&count, &each) = (operands.first()?, operands.get(1)?);
                        let ty = rw.module().value(count).ty;
                        after = rw.create_after(op, OpSpec::new("arith.muli").operands(&[count, each]).result(ty));
                        rw.results(after)[0]
                    }
                };
                rw.create_after(after, OpSpec::new(TRACK).operands(&[result, size]));
                changed = true;
            }
        }
        changed.then_some(())
    });
    PatternPass::new("track-allocations", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}
