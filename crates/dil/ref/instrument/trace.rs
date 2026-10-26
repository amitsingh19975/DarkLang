//! A Chrome trace (`chrome://tracing`, Perfetto) of the run: one lane per worker thread, a bar
//! per pass and per analysis. This is how you see whether a parallel pass was parallel.

use super::hooks::{AnalysisEvent, Instrumentation, PassEvent, PhaseEvent};

pub struct ChromeTraceHook {
    // events: Mutex<Vec<TraceEvent>>, path: PathBuf, epoch: Instant
}

impl ChromeTraceHook {
    pub fn new(_path: impl Into<std::path::PathBuf>) -> Self {
        todo!()
    }
}

impl Instrumentation for ChromeTraceHook {
    fn phase(&self, _e: &PhaseEvent) {
        todo!("complete event (ph: \"X\") on thread 0")
    }

    fn after_pass(&self, _e: &PassEvent<'_>) -> super::Verdict {
        todo!("start = now - duration; tid = e.thread; name = e.pass; args = target op, status")
    }

    fn analysis_finished(&self, _e: &AnalysisEvent) {
        todo!()
    }

    fn finish(&self) {
        todo!("write {{\"traceEvents\": [...]}} to the path")
    }
}
