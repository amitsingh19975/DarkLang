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
    /// The patterns look at one function at a time, so the pass can run on shards.
    shardable: bool,
}

impl PatternPass {
    pub fn new(name: &'static str, patterns: PatternSet) -> Self {
        PatternPass {
            name,
            unfrozen: Some(patterns),
            frozen: None,
            folder: None,
            config: GreedyConfig::default(),
            shardable: false,
        }
    }

    /// Says the patterns (and the folder) read and edit only what is inside the function they are
    /// applied to, which lets the pass run on shards of the module.
    pub fn shardable(mut self) -> Self {
        self.shardable = true;
        self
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

    fn shard_factory(
        &mut self,
        module: &crate::parser::ir::module::Module,
    ) -> Option<crate::parser::pass::ShardFactory> {
        let copies = self.shard_copies(module)?;
        Some(Arc::new(move || Box::new(copies())))
    }
}

/// Makes a copy of a pattern pass for a shard.
pub type ShardCopies = Arc<dyn Fn() -> PatternPass + Send + Sync>;

impl PatternPass {
    /// A way to make a copy of the pass for each shard of a module (see `Pass::shard_factory`), for a pass that has a
    /// pattern pass as one of its parts; `None` unless the pass is `shardable`.
    pub fn shard_copies(&mut self, module: &crate::parser::ir::module::Module) -> Option<ShardCopies> {
        if !self.shardable {
            return None;
        }
        let frozen = self.freeze(module)?;
        let (name, folder, config) = (self.name, self.folder.clone(), self.config.clone());
        Some(Arc::new(move || PatternPass {
            name,
            unfrozen: None,
            frozen: Some(frozen.clone()),
            folder: folder.clone(),
            config: config.clone(),
            shardable: true,
        }))
    }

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

impl PatternPass {
    fn freeze(
        &mut self,
        module: &crate::parser::ir::module::Module,
    ) -> Option<Arc<FrozenPatternSet>> {
        if self.frozen.is_none() {
            let set = self.unfrozen.take()?;
            self.frozen = Some(Arc::new(set.freeze(module)));
        }
        self.frozen.clone()
    }
}
