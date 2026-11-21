//! Counters passes bump: "folded 31 constants", "erased 12 dead ops".

use std::{
    io::Write,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use dark_lang_adt::map::ConcurrentMap;

use crate::instrument::hooks::Instrumentation;

/// Sums `(pass, name)` counters and prints them, sorted, in `finish`.
///
/// A counter is an atomic in a sharded map, so passes running on several threads bump them
/// without a lock around the whole table, and the totals do not depend on scheduling.
pub struct StatisticsHook {
    counters: ConcurrentMap<(&'static str, &'static str), AtomicU64>,
    /// Print counters that stayed at zero too (a pass that registered one and never bumped it).
    show_zero: bool,
    out: Mutex<Box<dyn Write + Send>>,
}

impl StatisticsHook {
    /// Prints to stderr.
    pub fn new() -> Self {
        Self::with_output(std::io::stderr())
    }

    pub fn with_output(out: impl Write + Send + 'static) -> Self {
        Self {
            counters: ConcurrentMap::default(),
            show_zero: false,
            out: Mutex::new(Box::new(out)),
        }
    }

    pub fn show_zero(mut self, on: bool) -> Self {
        self.show_zero = on;
        self
    }

    /// The value of a counter, 0 if nothing bumped it: `hook.get("dce", "erased")`.
    pub fn get(&self, pass: &str, name: &str) -> u64 {
        self.counters
            .iter()
            .find(|e| e.key().0 == pass && e.key().1 == name)
            .map_or(0, |e| e.value().load(Ordering::Relaxed))
    }

    /// Every counter as `(pass, name, value)`, sorted by pass then name.
    pub fn snapshot(&self) -> Vec<(&'static str, &'static str, u64)> {
        let mut all: Vec<_> = self
            .counters
            .iter()
            .map(|e| (e.key().0, e.key().1, e.value().load(Ordering::Relaxed)))
            .filter(|&(_, _, value)| self.show_zero || value > 0)
            .collect();
        all.sort_unstable_by_key(|&(pass, name, _)| (pass, name));
        all
    }

    /// The report: counters grouped under their pass, values right-aligned.
    pub fn render(&self) -> String {
        let rows = self.snapshot();
        if rows.is_empty() {
            return String::new();
        }
        let name_width = rows
            .iter()
            .map(|&(_, name, _)| name.len())
            .max()
            .unwrap_or(0);
        let value_width = rows
            .iter()
            .map(|&(_, _, v)| v.to_string().len())
            .max()
            .unwrap_or(0);
        let mut out = String::from("Pass statistics\n");
        let mut current = "";
        for (pass, name, value) in rows {
            if pass != current {
                out.push_str(&format!("  {pass}\n"));
                current = pass;
            }
            out.push_str(&format!("    {name:<name_width$}  {value:>value_width$}\n"));
        }
        out
    }
}

impl Default for StatisticsHook {
    fn default() -> Self {
        Self::new()
    }
}

impl Instrumentation for StatisticsHook {
    fn statistic(&self, pass: &'static str, name: &'static str, delta: u64) {
        // the common case is a counter that exists: a shared lookup, then one atomic add
        if let Some(counter) = self.counters.get(&(pass, name)) {
            counter.fetch_add(delta, Ordering::Relaxed);
            return;
        }
        self.counters
            .entry((pass, name))
            .or_insert_with(|| AtomicU64::new(0))
            .fetch_add(delta, Ordering::Relaxed);
    }

    fn finish(&self) {
        let report = self.render();
        if !report.is_empty() {
            if let Ok(mut out) = self.out.lock() {
                out.write_all(report.as_bytes()).ok();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex as StdMutex};

    use super::*;

    #[derive(Clone, Default)]
    struct Capture(Arc<StdMutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn counters_add_up() {
        let hook = StatisticsHook::with_output(Capture::default());
        hook.statistic("dce", "erased", 2);
        hook.statistic("dce", "erased", 3);
        hook.statistic("fold", "constants", 1);
        assert_eq!(hook.get("dce", "erased"), 5);
        assert_eq!(hook.get("fold", "constants"), 1);
        assert_eq!(hook.get("dce", "nothing"), 0);
    }

    #[test]
    fn totals_do_not_depend_on_threads() {
        let hook = Arc::new(StatisticsHook::with_output(Capture::default()));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let hook = hook.clone();
                s.spawn(move || {
                    for _ in 0..1000 {
                        hook.statistic("cse", "replaced", 1);
                    }
                });
            }
        });
        assert_eq!(hook.get("cse", "replaced"), 8000);
    }

    #[test]
    fn the_report_is_sorted_and_grouped() {
        let out = Capture::default();
        let hook = StatisticsHook::with_output(out.clone());
        hook.statistic("fold", "constants", 31);
        hook.statistic("dce", "erased", 12);
        hook.statistic("dce", "blocks", 2);
        hook.statistic("zero", "never", 0);
        hook.finish();
        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        // names are padded to the widest, values right-aligned
        assert_eq!(
            text,
            "Pass statistics\n  dce\n    blocks      2\n    erased     12\n  fold\n    constants  31\n"
        );
        assert!(!text.contains("zero"), "{text}");
    }

    #[test]
    fn zero_counters_can_be_shown() {
        let hook = StatisticsHook::with_output(Capture::default()).show_zero(true);
        hook.statistic("pass", "idle", 0);
        assert!(hook.render().contains("idle"));
    }

    #[test]
    fn nothing_counted_prints_nothing() {
        let out = Capture::default();
        StatisticsHook::with_output(out.clone()).finish();
        assert!(out.0.lock().unwrap().is_empty());
    }
}
