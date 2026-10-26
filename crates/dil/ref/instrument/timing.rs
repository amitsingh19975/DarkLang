//! Where the time went, as a tree: pipeline > pass > analysis.

use std::sync::Mutex;

use super::hooks::{AnalysisEvent, Instrumentation, PassEvent, PhaseEvent};

/// Collects durations per name and prints a table in `finish`.
///
/// Two numbers per row: *wall* (the span from start to end, what the user waits for) and *cpu*
/// (the sum over threads). For a sequential pass they match; for a read-only pass run on eight
/// threads cpu is about eight times wall, which is the number that says the parallelism worked.
pub struct TimingHook {
    // rows: Mutex<Vec<Row>> keyed by (depth, name), merged across targets and threads
    _rows: Mutex<()>,
}

impl TimingHook {
    pub fn new() -> Self {
        todo!("also takes the output (stderr / a Write) so tests can capture it")
    }
}

impl Instrumentation for TimingHook {
    fn phase(&self, _e: &PhaseEvent) {
        todo!("front-end phases are the top rows")
    }

    fn after_pass(&self, _e: &PassEvent<'_>) -> super::Verdict {
        todo!("add e.duration to the row of e.pass")
    }

    fn analysis_finished(&self, _e: &AnalysisEvent) {
        todo!("indent analyses under the pass that asked: needs a thread-local 'current pass' set in before_pass")
    }

    fn finish(&self) {
        todo!("sort rows by first occurrence, print with the box-drawing renderer from the old Instrument::report")
    }
}
