use std::time::Duration;

use crate::parser::pass::instrumentation::{PassEvent, PassInstrumentation, PassStatus};

/// Prints a compact summary of the passes executed by a pipeline.
///
/// The report aggregates repeated runs of the same pass. A function pipeline
/// may invoke one pass hundreds of times, and one useful line is easier to scan
/// than hundreds of timing messages.
#[derive(Default)]
pub struct PassReport {
    entries: Vec<PassReportEntry>,
}

#[derive(Debug, Clone, Copy)]
struct PassReportEntry {
    name: &'static str,
    runs: usize,
    changed: usize,
    failed: usize,
    duration: Duration,
}

impl PassReport {
    pub fn new() -> Self {
        Self::default()
    }

    fn print(&self) {
        let rows: Vec<[String; 5]> = self
            .entries
            .iter()
            .map(|entry| {
                [
                    entry.name.into(),
                    entry.runs.to_string(),
                    entry.changed.to_string(),
                    entry.failed.to_string(),
                    format!("{:?}", entry.duration),
                ]
            })
            .collect();
        let headings = ["Pass", "Runs", "Changed", "Failed", "Time"];
        let widths: [usize; 5] = std::array::from_fn(|column| {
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
            eprintln!("{left}{cells}{right}");
        };

        eprintln!("Pass report");
        border('┌', '┬', '┐');
        eprintln!(
            "│ {:<pass_width$} │ {:>runs_width$} │ {:>changed_width$} │ {:>failed_width$} │ {:>time_width$} │",
            headings[0],
            headings[1],
            headings[2],
            headings[3],
            headings[4],
            pass_width = widths[0],
            runs_width = widths[1],
            changed_width = widths[2],
            failed_width = widths[3],
            time_width = widths[4],
        );
        border('├', '┼', '┤');
        for row in rows {
            eprintln!(
                "│ {:<pass_width$} │ {:>runs_width$} │ {:>changed_width$} │ {:>failed_width$} │ {:>time_width$} │",
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                pass_width = widths[0],
                runs_width = widths[1],
                changed_width = widths[2],
                failed_width = widths[3],
                time_width = widths[4],
            );
        }
        border('└', '┴', '┘');
    }
}

impl PassInstrumentation for PassReport {
    fn after_pass(&mut self, event: PassEvent) {
        let entry = match self
            .entries
            .iter_mut()
            .find(|entry| entry.name == event.pass)
        {
            Some(entry) => entry,
            None => {
                self.entries.push(PassReportEntry {
                    name: event.pass,
                    runs: 0,
                    changed: 0,
                    failed: 0,
                    duration: Duration::ZERO,
                });
                self.entries.last_mut().unwrap()
            }
        };

        entry.runs += 1;
        entry.changed += usize::from(event.status == PassStatus::Changed);
        entry.failed += usize::from(event.status == PassStatus::Failed);
        entry.duration += event.duration;
    }

    fn finish(&mut self) {
        if self.entries.is_empty() {
            return;
        }

        self.print();

        // A manager may be run more than once. Do not mix measurements from
        // separate compilations.
        self.entries.clear();
    }
}
