//! Counters passes bump: "folded 31 constants", "erased 12 dead ops".

use super::hooks::Instrumentation;

/// Sums `(pass, name)` counters; prints them sorted in `finish`. Counters are atomics in a
/// `DashMap`, so parallel targets bump them without a lock around the whole table.
pub struct StatisticsHook {
    // counters: DashMap<(&'static str, &'static str), AtomicU64>
}

impl StatisticsHook {
    pub fn new() -> Self {
        todo!()
    }

    /// The value, for tests: `hook.get("dce", "erased")`.
    pub fn get(&self, _pass: &str, _name: &str) -> u64 {
        todo!()
    }
}

impl Instrumentation for StatisticsHook {
    fn statistic(&self, _pass: &'static str, _name: &'static str, _delta: u64) {
        todo!()
    }

    fn finish(&self) {
        todo!("skip passes whose counters are all zero unless asked")
    }
}
