//! The front-end facade: the `Instrument` the CLI and `lex` / `parse_module` use.
//!
//! One handle threaded through the front end. It records a [`PhaseTrace`] per phase for the
//! `--trace` table, and forwards every phase to the hooks of an [`InstrumentManager`], so the same
//! phases reach a timing hook or a Chrome trace when those are attached.
//!
//! Disabled and without hooks it is a plain call of the wrapped work: no `Instant::now`, no
//! allocation, no counting.

use std::time::{Duration, Instant};

use crate::instrument::{
    hooks::{Instrumentation, PhaseEvent},
    manager::InstrumentManager,
};

/// One measured phase.
pub struct PhaseTrace {
    pub name: &'static str,
    pub duration: Duration,
    /// `("tokens", 4096)`, pulled from the artifact the phase produced.
    pub counters: Vec<(&'static str, u64)>,
}

pub struct Instrument {
    enabled: bool,
    phases: Vec<PhaseTrace>,
    manager: InstrumentManager,
}

impl Instrument {
    /// `enabled` records phases for [`report`](Self::report).
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            phases: Vec::new(),
            manager: InstrumentManager::new(),
        }
    }

    /// Measures nothing (until a hook is added).
    pub fn disabled() -> Self {
        Self::new(false)
    }

    /// Also sends every phase to `hook`.
    pub fn with_hook(mut self, hook: impl Instrumentation) -> Self {
        self.manager.add(hook);
        self
    }

    /// The manager the phases are forwarded to, to share with the pass manager.
    pub fn manager(&self) -> &InstrumentManager {
        &self.manager
    }

    pub fn manager_mut(&mut self) -> &mut InstrumentManager {
        &mut self.manager
    }

    /// Whether phases are recorded for the table.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Runs `body`; when someone is watching, times it and takes the counters from what it made
    /// (`count`), so a hot loop is not instrumented, only its result is read.
    pub fn phase<T>(
        &mut self,
        name: &'static str,
        body: impl FnOnce() -> T,
        count: impl FnOnce(&T) -> Vec<(&'static str, u64)>,
    ) -> T {
        if !self.enabled && self.manager.is_empty() {
            return body();
        }
        let start = Instant::now();
        let output = body();
        let duration = start.elapsed();
        let counters = count(&output);
        if !self.manager.is_empty() {
            self.manager.notify_phase(&PhaseEvent {
                name,
                duration,
                counters: counters.clone(),
            });
        }
        if self.enabled {
            self.phases.push(PhaseTrace {
                name,
                duration,
                counters,
            });
        }
        output
    }

    pub fn phases(&self) -> &[PhaseTrace] {
        &self.phases
    }

    /// Prints the per-phase table to stderr. Nothing when disabled or empty.
    pub fn report(&self) {
        if self.enabled && !self.phases.is_empty() {
            eprint!("{}", render_table(&self.phases));
        }
    }
}

/// The table `--trace` prints: phase, time, counters, and a total row.
pub fn render_table(phases: &[PhaseTrace]) -> String {
    let mut rows: Vec<[String; 3]> = phases
        .iter()
        .map(|phase| {
            let counters = phase
                .counters
                .iter()
                .map(|(label, value)| format!("{label}={value}"))
                .collect::<Vec<_>>()
                .join(", ");
            [phase.name.into(), format!("{:?}", phase.duration), counters]
        })
        .collect();
    let total: Duration = phases.iter().map(|p| p.duration).sum();
    rows.push(["total".into(), format!("{total:?}"), String::new()]);

    let headings = ["Phase", "Time", "Counters"];
    let widths: [usize; 3] = std::array::from_fn(|column| {
        rows.iter()
            .map(|row| row[column].chars().count())
            .max()
            .unwrap_or(0)
            .max(headings[column].len())
    });

    let border = |left: char, joint: char, right: char| {
        let cells = widths
            .iter()
            .map(|width| "─".repeat(width + 2))
            .collect::<Vec<_>>()
            .join(&joint.to_string());
        format!("{left}{cells}{right}\n")
    };
    let row_text = |row: &[String; 3]| {
        format!(
            "│ {:<w0$} │ {:>w1$} │ {:<w2$} │\n",
            row[0],
            row[1],
            row[2],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
        )
    };

    let mut out = String::from("Front-end trace\n");
    out.push_str(&border('┌', '┬', '┐'));
    out.push_str(&row_text(&[
        headings[0].into(),
        headings[1].into(),
        headings[2].into(),
    ]));
    out.push_str(&border('├', '┼', '┤'));
    for row in &rows {
        out.push_str(&row_text(row));
    }
    out.push_str(&border('└', '┴', '┘'));
    out
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    #[test]
    fn disabled_runs_the_body_and_records_nothing() {
        let mut i = Instrument::disabled();
        let mut counted = false;
        let out = i.phase(
            "lex",
            || 7,
            |_| {
                counted = true;
                vec![]
            },
        );
        assert_eq!(out, 7);
        assert!(!counted, "counters are not even computed");
        assert!(i.phases().is_empty() && !i.is_enabled());
    }

    #[test]
    fn enabled_records_each_phase_with_its_counters() {
        let mut i = Instrument::new(true);
        let tokens = i.phase(
            "lex",
            || vec![1, 2, 3],
            |t| vec![("tokens", t.len() as u64)],
        );
        i.phase("cst", || (), |_| vec![("nodes", 10), ("edges", 9)]);
        assert_eq!(tokens.len(), 3);
        let names: Vec<_> = i.phases().iter().map(|p| p.name).collect();
        assert_eq!(names, ["lex", "cst"]);
        assert_eq!(i.phases()[0].counters, [("tokens", 3)]);
        let table = render_table(i.phases());
        assert!(
            table.contains("Front-end trace") && table.contains("tokens=3"),
            "{table}"
        );
        assert!(
            table.contains("nodes=10, edges=9") && table.contains("total"),
            "{table}"
        );
    }

    #[test]
    fn hooks_see_phases_even_when_the_table_is_off() {
        struct Count(Arc<AtomicUsize>);
        impl Instrumentation for Count {
            fn phase(&self, e: &PhaseEvent) {
                assert_eq!(e.name, "lex");
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let seen = Arc::new(AtomicUsize::new(0));
        let mut i = Instrument::disabled().with_hook(Count(seen.clone()));
        i.phase("lex", || (), |_| vec![]);
        assert_eq!(seen.load(Ordering::Relaxed), 1);
        assert!(i.phases().is_empty());
    }
}
