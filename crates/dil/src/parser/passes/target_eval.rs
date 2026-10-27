//! `target-eval`: a `target.is` query becomes the constant it is for this target, and a function
//! whose `target` attribute does not hold for it is removed.

use crate::parser::{
    dialects::target::{answer, answer_dict, target_attribute},
    ir::{attr::AttrValue, loc::TokenSpanIndex},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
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
        let triple = rw.module().target;
        let value = answer(rw.module(), rw.ctx(), op, &triple).ok()?;
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let constant = rw.ctx().intern_attr(AttrValue::Bool(value, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", constant))
    });
    patterns.on("func.func").named("function-target").run(|rw, op| {
        let dict = target_attribute(rw.module(), rw.ctx(), op)?;
        let triple = rw.module().target;
        // a function that does not apply to this target is gone before anything looks at its body
        if answer_dict(rw.module(), rw.ctx(), dict, &triple).ok()? {
            return None;
        }
        rw.erase(op)
    });
}
