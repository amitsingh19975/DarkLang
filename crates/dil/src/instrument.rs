//! Optional front-end instrumentation for the `lex → CST → convert` pipeline.
//!
//! An [`Instrument`] records wall-clock time and a handful of throughput
//! counters per phase. It is driven from the pipeline entry points ([`lex`],
//! [`parse_module`]) so a single `--trace` flag lights up the whole front end.
//!
//! When disabled, every hook collapses to a direct call of the wrapped work:
//! no `Instant::now`, no allocation, no counting. The instrumented build only
//! pays for what it measures.
//!
//! [`lex`]: crate::lexer::lex::lex
//! [`parse_module`]: crate::parser::cst::parse_module

use std::time::{Duration, Instant};

/// One measured pipeline phase.
pub struct PhaseTrace {
    pub name: &'static str,
    pub duration: Duration,
    /// `(label, value)` throughput counters, e.g. `("tokens", 4096)`.
    pub counters: Vec<(&'static str, u64)>,
}

/// Collects [`PhaseTrace`]s while the front end runs.
///
/// Construct with [`Instrument::new(true)`](Instrument::new) to measure, or
/// [`Instrument::disabled`] to keep the hooks inert. The same handle is threaded
/// through every phase; call [`report`](Instrument::report) at the end.
pub struct Instrument {
    enabled: bool,
    phases: Vec<PhaseTrace>,
}

impl Instrument {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            phases: Vec::new(),
        }
    }

    /// A handle that measures nothing. Use when the `--trace` flag is off.
    pub fn disabled() -> Self {
        Self::new(false)
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Run `body`, and when tracing is on, time it and record the counters
    /// derived from its output under `name`.
    ///
    /// The counters are pulled from the produced artifact (`count`) instead of
    /// being incremented in the hot loops, so a disabled `Instrument` reduces to
    /// a plain `body()` call with no measurement code on the path.
    pub fn phase<T>(
        &mut self,
        name: &'static str,
        body: impl FnOnce() -> T,
        count: impl FnOnce(&T) -> Vec<(&'static str, u64)>,
    ) -> T {
        if !self.enabled {
            return body();
        }
        let start = Instant::now();
        let output = body();
        let duration = start.elapsed();
        self.phases.push(PhaseTrace {
            name,
            duration,
            counters: count(&output),
        });
        output
    }

    pub fn phases(&self) -> &[PhaseTrace] {
        &self.phases
    }

    /// Print a compact per-phase table to stderr. No-op when disabled or empty.
    pub fn report(&self) {
        if !self.enabled || self.phases.is_empty() {
            return;
        }

        let rows: Vec<[String; 3]> = self
            .phases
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

        let total: Duration = self.phases.iter().map(|phase| phase.duration).sum();
        let mut all_rows = rows;
        all_rows.push(["total".into(), format!("{total:?}"), String::new()]);

        let headings = ["Phase", "Time", "Counters"];
        let widths: [usize; 3] = std::array::from_fn(|column| {
            all_rows
                .iter()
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
            eprintln!("{left}{cells}{right}");
        };
        let print_row = |row: &[String; 3]| {
            eprintln!(
                "│ {:<w0$} │ {:>w1$} │ {:<w2$} │",
                row[0],
                row[1],
                row[2],
                w0 = widths[0],
                w1 = widths[1],
                w2 = widths[2],
            );
        };

        eprintln!("Front-end trace");
        border('┌', '┬', '┐');
        print_row(&[headings[0].into(), headings[1].into(), headings[2].into()]);
        border('├', '┼', '┤');
        for row in &all_rows {
            print_row(row);
        }
        border('└', '┴', '┘');
    }
}
