use std::time::Duration;

use crate::parser::ir::{context::Context, ids::OpId, module::Module};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStatus {
    Unchanged,
    Changed,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    Stop,
}

pub struct PhaseEvent {
    pub name: &'static str,
    pub duration: Duration,
    /// `("tokens", 4096)`
    pub counters: Vec<(&'static str, u64)>,
}

pub struct PipelineEvent<'a> {
    /// `"func.func(cse,dce)"`, from `Pipeline::describe`.
    pub description: &'a str,
    pub target: OpId,

    /// Nesting depth, 0 for the root pipeline.
    pub depth: u32,
}

pub struct PassEvent<'a> {
    pub pass: &'static str,
    pub target: OpId,
    pub module: &'a Module,
    pub ctx: &'a Context,
    pub status: PassStatus,
    pub duration: Duration,
    /// calling thread id is 0
    pub thread: usize,
}

pub struct AnalysisEvent {
    pub analysis: &'static str,
    pub target: OpId,

    /// `None` when reported at the start.
    pub duration: Option<Duration>,
    pub thread: usize,
}

/// A watcher. Every method has an empty default.
pub trait Instrumentation: Send + Sync + 'static {
    fn phase(&self, _event: &PhaseEvent) {}

    fn pipeline_started(&self, _event: &PipelineEvent<'_>) {}
    fn pipeline_finished(&self, _event: &PipelineEvent<'_>) {}

    fn before_pass(&self, _event: &PassEvent<'_>) {}

    /// Also called for a failed pass (`status == Failed`).
    fn after_pass(&self, _event: &PassEvent<'_>) -> Verdict {
        Verdict::Continue
    }

    fn analysis_started(&self, _event: &AnalysisEvent) {}
    fn analysis_finished(&self, _event: &AnalysisEvent) {}

    /// A pass bumped a counter (`cx.stat("folded", 1)`).
    fn statistic(&self, _pass: &'static str, _name: &'static str, _delta: u64) {}

    /// Once, after the run, including a run that stopped early. Print the report here.
    fn finish(&self) {}

    /// Whether the hook reads the whole module in `before_pass`/`after_pass` (it prints it, or
    /// checks it). A pass run on shards of the module shows each of them a part, so a run with
    /// such a hook does not use shards.
    fn needs_whole_module(&self) -> bool {
        false
    }
}

/// A shared hook is a hook: one `Arc` can be handed to the front end and to the pass manager, and
/// both report to the same counters and the same report.
impl Instrumentation for std::sync::Arc<dyn Instrumentation> {
    fn phase(&self, event: &PhaseEvent) {
        (**self).phase(event)
    }
    fn pipeline_started(&self, event: &PipelineEvent<'_>) {
        (**self).pipeline_started(event)
    }
    fn pipeline_finished(&self, event: &PipelineEvent<'_>) {
        (**self).pipeline_finished(event)
    }
    fn before_pass(&self, event: &PassEvent<'_>) {
        (**self).before_pass(event)
    }
    fn after_pass(&self, event: &PassEvent<'_>) -> Verdict {
        (**self).after_pass(event)
    }
    fn analysis_started(&self, event: &AnalysisEvent) {
        (**self).analysis_started(event)
    }
    fn analysis_finished(&self, event: &AnalysisEvent) {
        (**self).analysis_finished(event)
    }
    fn statistic(&self, pass: &'static str, name: &'static str, delta: u64) {
        (**self).statistic(pass, name, delta)
    }
    fn finish(&self) {
        (**self).finish()
    }
    fn needs_whole_module(&self) -> bool {
        (**self).needs_whole_module()
    }
}
