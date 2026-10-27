//! `scf-if-dce`: an `scf.if` whose condition is a constant is replaced by the branch it takes.

use dark_lang_adt::sync_bump::ArenaVec;

use crate::parser::rewrite::{GreedyConfig, PatternPass, PatternSet, no_match};

/// `scf.if` on a constant: the ops of the branch taken move to where the `scf.if` was, its
/// yielded values replace the results, and the other branch is erased with everything in it.
/// With a false condition and no `else`, the `scf.if` is just erased.
///
/// This is what removes the code for other targets once `target-eval` and constant folding have
/// made their conditions constant.
pub fn scf_if_dce() -> PatternPass {
    let mut patterns = PatternSet::new();
    add_patterns(&mut patterns);
    // each rewrite re-queues what it touches, so one walk reaches the fixpoint
    PatternPass::new("scf-if-dce", patterns).with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
}

/// The patterns of [`scf_if_dce`], for a pass that runs them together with others.
pub(super) fn add_patterns(patterns: &mut PatternSet) {
    patterns.on("scf.if").named("scf-if-constant").benefit(2).run(|rw, op| {
        let [cond] = rw.operands(op)?;
        let taken = rw.m().const_bool(cond)?;

        // the temporary lists live in the pass's scratch arena: no allocation, and nothing to free
        let scratch = rw.scratch();
        let regions = ArenaVec::from_slice_in(&rw.module().op(op).regions, scratch);
        let Some(&region) = regions.get(if taken { 0 } else { 1 }) else {
            // false with no `else`: nothing runs, and there is nothing to produce
            return if rw.results(op).is_empty() { rw.erase(op) } else { no_match() };
        };

        // one block, ending in the yield, taking no arguments: anything else is not ours to splice
        let module = rw.module();
        let blocks = &module.region(region).blocks;
        let [block] = blocks.as_slice() else { return no_match() };
        if !module.block(*block).args.is_empty() {
            return no_match();
        }
        let mut ops = ArenaVec::new_in(scratch);
        ops.extend(module.block_ops(*block));
        let terminator = ops.pop()?;
        if module.get_string(module.op(terminator).name) != "scf.yield" {
            return no_match();
        }
        let mut yielded = ArenaVec::with_capacity_in(module.op(terminator).operands.len(), scratch);
        yielded.extend(module.op(terminator).operands.iter().map(|u| u.value));
        if yielded.len() != rw.results(op).len() {
            return no_match();
        }

        for &inner in ops.as_slice() {
            rw.move_before(inner, op)?;
        }
        rw.replace(op, yielded.as_slice())
    });
}
