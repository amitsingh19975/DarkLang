use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use dark_lang_diagnostics::consumer::Consumer;

use crate::parser::ir::context::Context;

/// Shared context passed to every pass.
///
/// Does not hold an `Emitter` — the emitter borrows the module's token buffer
/// so it is constructed once per `PassManager::run` call and passed as a
/// separate parameter to `Pass::run`.
pub struct PassContext {
    pub ir_ctx: Arc<Context>,
    /// Diagnostic sink shared with the emitter created in `PassManager::run`.
    pub consumer: Arc<dyn Consumer>,
    pub stats: PassStatistics,
}

impl PassContext {
    pub fn new(ir_ctx: Arc<Context>, consumer: Arc<dyn Consumer>) -> Self {
        Self { ir_ctx, consumer, stats: PassStatistics::default() }
    }
}

/// Per-pass timing and counter statistics.
#[derive(Debug, Default)]
pub struct PassStatistics {
    timings: HashMap<&'static str, Duration>,
    pass_runs: usize,
}

impl PassStatistics {
    pub fn record(&mut self, name: &'static str, elapsed: Duration) {
        *self.timings.entry(name).or_default() += elapsed;
        self.pass_runs += 1;
    }

    pub fn time_for(&self, name: &'static str) -> Option<Duration> {
        self.timings.get(name).copied()
    }

    pub fn total_runs(&self) -> usize {
        self.pass_runs
    }

    pub fn start_timer() -> Instant {
        Instant::now()
    }
}
