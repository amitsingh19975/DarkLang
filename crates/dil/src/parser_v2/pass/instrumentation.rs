use std::time::Duration;

use crate::parser::ir::ids::OpId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStatus {
    Unchanged,
    Changed,
    Failed,
}

#[derive(Debug, Clone, Copy)]
pub struct PassEvent {
    pub pass: &'static str,
    pub target: OpId,
    pub status: PassStatus,
    pub duration: Duration,
}

pub trait PassInstrumentation: Send + 'static {
    fn before_pass(&mut self, _pass: &'static str, _target: OpId) {}
    fn after_pass(&mut self, _event: PassEvent) {}

    /// Called once after a pipeline run, including runs stopped by a failed
    /// pass. Instrumentation can use this to flush an aggregate report.
    fn finish(&mut self) {}
}
