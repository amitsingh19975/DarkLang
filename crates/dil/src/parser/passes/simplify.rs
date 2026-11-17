//! `simplify`: `target-eval` and `fold-constants` as one pass.
//!
//! Run apart each walks the whole module and reaches its own fixpoint; run together, one walk does
//! it, and a rewrite of one kind queues the ops another kind can then act on, which is what lets
//! the stages overlap. The result is the same. Both stay available by name for a pipeline that
//! wants them apart. After the patterns the e-graph (`egraph`) rewrites the integer arithmetic of each block into the cheapest equal form, and the
//! patterns run again on what it changed.

use std::sync::Arc;

use crate::parser::{
    ir::ids::OpId,
    pass::{Effect, Pass, PassCx, PassResult, ShardFactory},
};

use crate::parser::{
    passes::{const_fold::ArithFolder, egraph::EGraphPass, target_eval},
    rewrite::{GreedyConfig, PatternPass, PatternSet},
};

/// The patterns of [`simplify`], then the e-graph on what they leave, then the patterns again when the e-graph changed something (they fold
/// the constants it makes and drop what it left unused). The e-graph is what the patterns cannot be: it keeps every form it finds and
/// picks the cheapest, so a rewrite that only pays after another one is not lost (see `passes/egraph`).
pub struct Simplify {
    patterns: PatternPass,
    egraph: EGraphPass,
}

/// Resolves `target.if` and the functions named for a target, folds constants, and rewrites the integer arithmetic of each block
/// into the cheapest form that is equal to it.
pub fn simplify() -> Simplify {
    let mut patterns = PatternSet::new();
    target_eval::add_patterns(&mut patterns);
    super::sroa::add_patterns(&mut patterns);
    crate::parser::dialects::aggregate::add_layout_patterns(&mut patterns);
    crate::parser::dialects::arith::algebra_patterns(&mut patterns);
    Simplify {
        patterns: PatternPass::new("simplify", patterns)
            .shardable()
            .with_folder(Arc::new(ArithFolder))
            // every rewrite re-queues what it touches, so one walk reaches the fixpoint
            .with_config(GreedyConfig {
                reseed: false,
                ..GreedyConfig::default()
            }),
        egraph: EGraphPass,
    }
}

impl Pass for Simplify {
    fn name(&self) -> &'static str {
        "simplify"
    }

    fn effect(&self) -> Effect {
        self.patterns.effect()
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        self.patterns.run(cx, target)?;
        if self.egraph.run_counting(cx, target)? > 0 {
            self.patterns.run(cx, target)?;
        }
        Ok(())
    }

    fn shard_factory(&mut self, module: &crate::parser::ir::module::Module) -> Option<ShardFactory> {
        let copies = self.patterns.shard_copies(module)?;
        Some(Arc::new(move || {
            Box::new(Simplify {
                patterns: copies(),
                egraph: EGraphPass,
            })
        }))
    }
}

impl Simplify {
    /// Runs on just the ops under each of `roots`, not on the module around them.
    pub fn run_on(&mut self, cx: &mut PassCx<'_>, roots: &[OpId]) -> PassResult {
        self.patterns.run_on(cx, roots)?;
        let mut replaced = 0;
        for &root in roots {
            replaced += self.egraph.run_counting(cx, root)?;
        }
        if replaced > 0 {
            self.patterns.run_on(cx, roots)?;
        }
        Ok(())
    }
}

/// The second round of simplification: [`simplify`], but only on the functions `specialize` made
/// (the rest was optimized in the first round and has not changed since). With no generic function
/// there is nothing to do, and the module is not walked again.
pub fn simplify_instances() -> impl Pass {
    OnInstances(simplify())
}

struct OnInstances(Simplify);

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
