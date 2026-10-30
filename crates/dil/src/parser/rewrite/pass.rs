//! A pass that is just a set of patterns: the usual way to use the rewriter.

use std::sync::Arc;

use crate::parser::{
    ir::ids::OpId,
    pass::{Effect, Pass, PassCx, PassResult},
    rewrite::{
        driver::{GreedyConfig, apply_patterns_greedily},
        fold::Folder,
        set::{FrozenPatternSet, PatternSet},
    },
};

/// `PatternPass::new("canonicalize", patterns)` added to a pipeline runs the patterns greedily over
/// each target. The patterns are frozen on the first target (freezing needs the module's interned
/// names) and reused for the rest.
pub struct PatternPass {
    name: &'static str,
    unfrozen: Option<PatternSet>,
    frozen: Option<Arc<FrozenPatternSet>>,
    folder: Option<Arc<dyn Folder>>,
    config: GreedyConfig,
}

impl PatternPass {
    pub fn new(name: &'static str, patterns: PatternSet) -> Self {
        PatternPass {
            name,
            unfrozen: Some(patterns),
            frozen: None,
            folder: None,
            config: GreedyConfig::default(),
        }
    }

    pub fn with_folder(mut self, folder: Arc<dyn Folder>) -> Self {
        self.folder = Some(folder);
        self
    }

    pub fn with_config(mut self, config: GreedyConfig) -> Self {
        self.config = config;
        self
    }
}

impl Pass for PatternPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        if self.frozen.is_none() {
            let set = self.unfrozen.take().expect("frozen on the first run");
            self.frozen = Some(Arc::new(set.freeze(cx.module())));
        }
        let frozen = self.frozen.clone().expect("just set");
        apply_patterns_greedily(cx, target, &frozen, self.folder.as_deref(), &self.config)
            .map(|_| ())
    }
}

impl PatternPass {
    /// Runs on just the ops under each of `roots`, not on the module around them.
    pub fn run_on(&mut self, cx: &mut PassCx<'_>, roots: &[OpId]) -> PassResult {
        if self.frozen.is_none() {
            let set = self.unfrozen.take().expect("frozen on the first run");
            self.frozen = Some(Arc::new(set.freeze(cx.module())));
        }
        let frozen = self.frozen.clone().expect("just set");
        super::driver::apply_patterns_to(
            cx,
            roots,
            OpId::INVALID,
            &frozen,
            self.folder.as_deref(),
            &self.config,
        )
        .map(|_| ())
    }
}
