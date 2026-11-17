//! `simplify`: `target-eval` and `fold-constants` as one pass.
//!
//! Run apart each walks the whole module and reaches its own fixpoint; run together, one walk does
//! it, and a rewrite of one kind queues the ops another kind can then act on, which is what lets
//! the stages overlap. The result is the same. Both stay available by name for a pipeline that
//! wants them apart.

use std::sync::Arc;

use crate::parser::{
    ir::ids::OpId,
    pass::{Effect, Pass, PassCx, PassResult},
};

use crate::parser::{
    passes::{const_fold::ArithFolder, target_eval},
    rewrite::{GreedyConfig, PatternPass, PatternSet},
};

/// Resolves `target.if` and the functions named for a target, and folds constants.
pub fn simplify() -> PatternPass {
    let mut patterns = PatternSet::new();
    target_eval::add_patterns(&mut patterns);
    super::sroa::add_patterns(&mut patterns);
    crate::parser::dialects::aggregate::add_layout_patterns(&mut patterns);
    crate::parser::dialects::arith::algebra_patterns(&mut patterns);
    PatternPass::new("simplify", patterns)
        .shardable()
        .with_folder(Arc::new(ArithFolder))
        // every rewrite re-queues what it touches, so one walk reaches the fixpoint
        .with_config(GreedyConfig {
            reseed: false,
            ..GreedyConfig::default()
        })
}

/// The second round of simplification: [`simplify`], but only on the functions `specialize` made
/// (the rest was optimized in the first round and has not changed since). With no generic function
/// there is nothing to do, and the module is not walked again.
pub fn simplify_instances() -> impl Pass {
    OnInstances(simplify())
}

struct OnInstances(PatternPass);

impl Pass for OnInstances {
    fn name(&self) -> &'static str {
        "simplify-instances"
    }

    fn effect(&self) -> Effect {
        self.0.effect()
    }

    fn run(&mut self, cx: &mut PassCx<'_>, _target: OpId) -> PassResult {
        let roots: Vec<OpId> = {
            let module = cx.module();
            module
                .instances
                .iter()
                .copied()
                .filter(|&op| module.ops.contains(op))
                .collect()
        };
        if roots.is_empty() {
            return Ok(());
        }
        self.0.run_on(cx, &roots)?;
        // looked at: the next round of anything starts from what changed after this
        cx.edit()?.parts().0.instances.clear();
        Ok(())
    }
}
