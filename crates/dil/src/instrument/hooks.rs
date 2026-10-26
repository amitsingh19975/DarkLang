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
}
