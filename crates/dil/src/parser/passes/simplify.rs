//! `simplify`: `target-eval`, `fold-constants` and `scf-if-dce` as one pass.
//!
//! The three are stages of one idea: a target query becomes a constant, arithmetic on constants
//! folds, a branch on a constant is the branch taken. Run apart each walks the whole module and
//! reaches its own fixpoint; run together, one walk does it, and a rewrite of one kind queues the
//! ops another kind can then act on, which is what lets the stages overlap. The result is the same.
//! The three stay available by name for a pipeline that wants them apart.

use std::sync::Arc;

use crate::parser::{
    passes::{const_fold::ArithFolder, scf_if, target_eval},
    rewrite::{GreedyConfig, PatternPass, PatternSet},
};

/// Resolves target queries and the functions named for a target, folds constants, and replaces an
/// `scf.if` on a constant by the branch it takes, erasing what that leaves unused.
pub fn simplify() -> PatternPass {
    let mut patterns = PatternSet::new();
    target_eval::add_patterns(&mut patterns);
    scf_if::add_patterns(&mut patterns);
    PatternPass::new("simplify", patterns)
        .with_folder(Arc::new(ArithFolder))
        // every rewrite re-queues what it touches, so one walk reaches the fixpoint
        .with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
}
