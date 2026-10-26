//! `PassManager`: owns the root pipeline and the instrumentation, runs them over a module.

use std::sync::Arc;

use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use crate::{
    instrument::{Instrumentation, InstrumentManager},
    parser::{
        analysis::AnalysisManager,
        ir::{context::Context, ids::OpId, module::Module},
        pass::{
            pass::{Pass, PassResult},
            pipeline::{Pipeline, Step},
            target::PassTarget,
        },
    },
};

/// What a run did, for the CLI and for tests.
#[derive(Debug, Default)]
pub struct RunSummary {
    pub passes_run: usize,
    pub passes_changed: usize,
    pub errors: usize,
}

pub struct PassManager {
    root: Pipeline,
    instrument: InstrumentManager,
    /// Run on this many threads for `ReadOnly` passes over isolated targets (`None`: rayon's default).
    threads: Option<usize>,
    /// Stop at the first failed pass (default) or run the rest to collect more diagnostics.
    keep_going: bool,
}

impl PassManager {
    pub fn new() -> Self {
        PassManager {
            root: Pipeline::new(PassTarget::Module),
            instrument: InstrumentManager::new(),
            threads: None,
            keep_going: false,
        }
    }

    pub fn add(&mut self, pass: impl Pass) -> &mut Self {
        self.root.add(pass);
        self
    }

    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.root.nest(target)
    }

    pub fn instrument(&mut self, hook: impl Instrumentation) -> &mut Self {
        self.instrument.add(hook);
        self
    }

    pub fn threads(&mut self, n: usize) -> &mut Self {
        self.threads = Some(n);
        self
    }

    pub fn keep_going(&mut self, on: bool) -> &mut Self {
        self.keep_going = on;
        self
    }

    /// Runs the pipeline over `module`.
    ///
    /// A fresh `AnalysisManager` per run: its keys are arena ids, which mean something only in one
    /// module, so a cache must not outlive the run (or cross to another module).
    pub fn run(
        &mut self,
        _ctx: &Arc<Context>,
        _module: &mut Module,
        _consumer: &Arc<dyn Consumer>,
        _codes: &Arc<DiagnosticCodeRegistry>,
    ) -> Result<RunSummary, RunSummary> {
        todo!("instrument.pipeline_started; run_pipeline(root, module.root); instrument.finish (also on failure); Ok if no errors")
    }
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Runs `pipeline` over every op under `search_root` that matches its target.
///
/// Scheduling rules (the part worth getting right):
/// 1. Targets are collected first, in program order, so the order of diagnostics is fixed.
/// 2. A target erased by an earlier step is skipped (`module.ops.contains`).
/// 3. Consecutive `ReadOnly` passes over an *isolated* target kind run per target on rayon, each
///    with a forked pass and a diagnostics buffer; buffers are flushed in target order afterwards.
///    Anything else is one target at a time.
/// 4. A pass that returns `Err` stops the pipeline unless `keep_going`.
#[allow(clippy::too_many_arguments)]
fn run_pipeline(
    _pipeline: &mut Pipeline,
    _module: &mut Module,
    _analyses: &mut AnalysisManager,
    _instrument: &InstrumentManager,
    _search_root: OpId,
) -> PassResult {
    let _ = Step::Pass;
    todo!()
}

fn collect_targets(_module: &Module, _root: OpId, _target: &PassTarget) -> Vec<OpId> {
    todo!("pre-order walk of the subtree; a rayon prefix filter pays off above ~16k ops, as in convert::typedef")
}
