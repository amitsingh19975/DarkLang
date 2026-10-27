//! `target-eval`: a `target.is` query becomes the constant it is for this target, and a function
//! whose `target` attribute does not hold for it is removed.

use dark_lang_adt::sync_bump::ArenaVec;

use crate::parser::{
    dialects::target::{answer, answer_dict, answer_if, target_attribute},
    ir::{attr::AttrValue, loc::TokenSpanIndex},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, no_match},
};

/// Replaces each answerable `target.is` by `arith.constant true` or `false`. A query that cannot
/// be answered (an unknown key) stays, for the dialect verifier to report. A `func.func` with
/// `attributes {target = {...}}` is erased when the target does not satisfy it.
pub fn target_eval() -> PatternPass {
    let mut patterns = PatternSet::new();
    add_patterns(&mut patterns);
    // only the queries: what else is dead is for the passes that follow
    PatternPass::new("target-eval", patterns)
        .with_config(GreedyConfig { erase_trivially_dead: false, reseed: false, ..GreedyConfig::default() })
}

/// The patterns of [`target_eval`], for a pass that runs them together with others.
pub(super) fn add_patterns(patterns: &mut PatternSet) {
    patterns.on("target.is").named("target-is").run(|rw, op| {
        let value = answer(rw.module(), rw.ctx(), op, &rw.module().target).ok()?;
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let constant = rw.ctx().intern_attr(AttrValue::Bool(value, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", constant))
    });
    // the arm the target takes replaces the `target.if`; the others go with it
    patterns.on("target.if").named("target-if").run(|rw, op| {
        let arm = answer_if(rw.module(), rw.ctx(), op, &rw.module().target).ok()?;
        let scratch = rw.scratch();
        let regions = ArenaVec::from_slice_in(&rw.module().op(op).regions, scratch);
        let Some(&region) = regions.get(arm) else { return rw.erase(op) };

        // one block, ending in its `target.yield`, taking no arguments: anything else is not ours
        let module = rw.module();
        let [block] = module.region(region).blocks.as_slice() else { return no_match() };
        if !module.block(*block).args.is_empty() {
            return no_match();
        }
        let mut ops = ArenaVec::new_in(scratch);
        ops.extend(module.block_ops(*block));
        let terminator = ops.pop()?;
        if module.get_string(module.op(terminator).name) != "target.yield" {
            return no_match();
        }
        for &inner in ops.as_slice() {
            rw.move_before(inner, op)?;
        }
        rw.erase(op)
    });
    patterns.on("func.func").named("function-target").run(|rw, op| {
        let dict = target_attribute(rw.module(), rw.ctx(), op)?;
        // a function that does not apply to this target is gone before anything looks at its body
        if answer_dict(rw.module(), rw.ctx(), dict, &rw.module().target).ok()? {
            return None;
        }
        rw.erase(op)
    });
}
