//! `simplify`: `target-eval` and `fold-constants` as one pass.
//!
//! Run apart each walks the whole module and reaches its own fixpoint; run together, one walk does
//! it, and a rewrite of one kind queues the ops another kind can then act on, which is what lets
//! the stages overlap. The result is the same. Both stay available by name for a pipeline that
//! wants them apart.

use std::sync::Arc;

use crate::parser::{ir::ids::OpId, pass::{Effect, Pass, PassCx, PassResult}};

use crate::parser::{
    passes::{const_fold::ArithFolder, target_eval},
    rewrite::{GreedyConfig, PatternPass, PatternSet},
};

/// Resolves `target.if` and the functions named for a target, and folds constants.
pub fn simplify() -> PatternPass {
    let mut patterns = PatternSet::new();
    target_eval::add_patterns(&mut patterns);
    PatternPass::new("simplify", patterns)
        .with_folder(Arc::new(ArithFolder))
        // every rewrite re-queues what it touches, so one walk reaches the fixpoint
        .with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
}

/// The second round of simplification: [`simplify`], but only when `specialize` made an instance. With
/// no generic function there is nothing the real types could add, and the module is not walked again.
pub fn simplify_instances() -> impl Pass {
    WhenSpecialized(simplify())
}

struct WhenSpecialized(PatternPass);

impl Pass for WhenSpecialized {
    fn name(&self) -> &'static str {
        "simplify-instances"
    }

    fn effect(&self) -> Effect {
        self.0.effect()
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        if !cx.module().specialized {
            return Ok(());
        }
        self.0.run(cx, target)
    }
}
