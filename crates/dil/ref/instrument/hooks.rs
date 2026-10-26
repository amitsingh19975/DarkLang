//! The hook trait and the events it receives.

use std::time::Duration;

use crate::parser::ir::{context::Context, ids::OpId, module::Module};

/// How a pass ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStatus {
    Unchanged,
    Changed,
    Failed,
}

/// What a hook says after a pass: keep going, or stop the pipeline (a verifier that found the
/// pass's output invalid). Stopping is reported by the hook itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    Stop,
}

/// A front-end phase: `lex`, `cst`, `convert`.
pub struct PhaseEvent {
    pub name: &'static str,
    pub duration: Duration,
    /// `("tokens", 4096)`, pulled from the artifact the phase produced.
    pub counters: Vec<(&'static str, u64)>,
}

/// One run of a (nested) pipeline over one target.
pub struct PipelineEvent<'a> {
    /// `"func.func(cse,dce)"`, from `Pipeline::describe`.
    pub description: &'a str,
    pub target: OpId,
    /// Nesting depth, 0 for the root pipeline.
    pub depth: u32,
}

/// One pass on one target. `module` is the IR as the pass saw it (`before_pass`) or left it
/// (`after_pass`).
pub struct PassEvent<'a> {
    pub pass: &'static str,
    pub target: OpId,
    pub module: &'a Module,
    pub ctx: &'a Context,
    pub status: PassStatus,
    pub duration: Duration,
    /// Which worker ran it (0 = the calling thread); for traces of parallel runs.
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
}
