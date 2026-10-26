//! `target-eval`: a `target.is` query becomes the constant it is for this target.

use crate::parser::{
    dialects::target::answer,
    ir::{attr::AttrValue, loc::TokenSpanIndex},
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};

/// Replaces each answerable `target.is` by `arith.constant true` or `false`. A query that cannot
/// be answered (an unknown key) stays, for the dialect verifier to report.
pub fn target_eval() -> PatternPass {
    let mut patterns = PatternSet::new();
    patterns.on("target.is").named("target-is").run(|rw, op| {
        let triple = rw.module().target;
        let value = answer(rw.module(), rw.ctx(), op, &triple).ok()?;
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let constant = rw.ctx().intern_attr(AttrValue::Bool(value, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", constant))
    });
    // only the queries: what else is dead is for the passes that follow
    PatternPass::new("target-eval", patterns)
        .with_config(GreedyConfig { erase_trivially_dead: false, ..GreedyConfig::default() })
}
