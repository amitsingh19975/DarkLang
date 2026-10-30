use std::time::Instant;

use crate::instrument::hooks::{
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

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    /// Whether some hook reads the whole module around each pass.
    pub fn needs_whole_module(&self) -> bool {
        self.hooks.iter().any(|h| h.needs_whole_module())
    }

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
        let event = PhaseEvent {
            name,
            duration: start.elapsed(),
            counters: count(&out),
        };

        for h in &self.hooks {
            h.phase(&event);
        }
        out
    }

    /// Reports a phase that was timed elsewhere (the [`Instrument`](super::Instrument) facade).
    pub fn notify_phase(&self, event: &PhaseEvent) {
        for h in &self.hooks {
            h.phase(event);
        }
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

    pub fn after_pass(&self, event: &PassEvent<'_>) -> Verdict {
        let mut v = Verdict::Continue;
        for h in &self.hooks {
            if h.after_pass(event) == Verdict::Stop {
                v = Verdict::Stop;
            }
        }
        v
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
