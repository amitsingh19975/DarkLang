//! `InstrumentManager`: fans events out to the hooks.

use std::time::Instant;

use super::hooks::{
    AnalysisEvent, Instrumentation, PassEvent, PhaseEvent, PipelineEvent, Verdict,
};

#[derive(Default)]
pub struct InstrumentManager {
    hooks: Vec<Box<dyn Instrumentation>>,
}

impl InstrumentManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, hook: impl Instrumentation) {
        self.hooks.push(Box::new(hook));
    }

    /// True when nothing is watching. Callers use it to skip building an event (taking a
    /// timestamp, formatting a description), not only the dispatch.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    /// Runs a front-end phase, timing it and taking its counters only if someone is watching.
    pub fn phase<T>(
        &self,
        name: &'static str,
        body: impl FnOnce() -> T,
        count: impl FnOnce(&T) -> Vec<(&'static str, u64)>,
    ) -> T {
        if self.is_empty() {
            return body();
        }
        let start = Instant::now();
        let out = body();
        let event = PhaseEvent { name, duration: start.elapsed(), counters: count(&out) };
        for h in &self.hooks {
            h.phase(&event);
        }
        out
    }

    pub fn pipeline_started(&self, event: &PipelineEvent<'_>) {
        for h in &self.hooks {
            h.pipeline_started(event);
        }
    }

    pub fn pipeline_finished(&self, event: &PipelineEvent<'_>) {
        for h in &self.hooks {
            h.pipeline_finished(event);
        }
    }

    pub fn before_pass(&self, event: &PassEvent<'_>) {
        for h in &self.hooks {
            h.before_pass(event);
        }
    }

    /// `Stop` if any hook said so (all hooks still see the event).
    pub fn after_pass(&self, event: &PassEvent<'_>) -> Verdict {
        let mut verdict = Verdict::Continue;
        for h in &self.hooks {
            if h.after_pass(event) == Verdict::Stop {
                verdict = Verdict::Stop;
            }
        }
        verdict
    }

    pub fn analysis_started(&self, event: &AnalysisEvent) {
        for h in &self.hooks {
            h.analysis_started(event);
        }
    }

    pub fn analysis_finished(&self, event: &AnalysisEvent) {
        for h in &self.hooks {
            h.analysis_finished(event);
        }
    }

    pub fn statistic(&self, pass: &'static str, name: &'static str, delta: u64) {
        for h in &self.hooks {
            h.statistic(pass, name, delta);
        }
    }

    pub fn finish(&self) {
        for h in &self.hooks {
            h.finish();
        }
    }
}
