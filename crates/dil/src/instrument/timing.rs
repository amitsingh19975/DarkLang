//! Where the time went: front-end phases, then each pass with the analyses it asked for.
//!
//! Two numbers per pass, because they answer different questions:
//! - **wall**: the time during which at least one run of the pass was active (the union of the
//!   intervals), which is what the user waits for;
//! - **cpu**: the sum of every run's own duration, over all threads.
//!
//! For a sequential pass they match. For a read-only pass run on eight threads, cpu is about eight
//! times wall, and that ratio is how you see the parallelism worked.

use std::{
    cell::Cell,
    io::Write,
    sync::Mutex,
    time::{Duration, Instant},
};

use ahash::AHashMap;

use crate::instrument::hooks::{AnalysisEvent, Instrumentation, PassEvent, PhaseEvent, Verdict};

thread_local! {
    /// The pass running on this thread, so an analysis it asks for is listed under it.
    static CURRENT_PASS: Cell<Option<&'static str>> = const { Cell::new(None) };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Phase,
    Pass,
    Analysis,
}

#[derive(Default)]
struct Row {
    calls: u64,
    wall: Duration,
    cpu: Duration,
    /// Runs in flight, and when the first of them started: the union of intervals is accumulated
    /// into `wall` as the count returns to zero.
    active: usize,
    since: Option<Instant>,
    counters: Vec<(&'static str, u64)>,
}

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct Key {
    kind: Kind,
    /// The pass an analysis was asked for by.
    parent: &'static str,
    name: &'static str,
}

#[derive(Default)]
struct State {
    /// Rows in order of first appearance.
    order: Vec<Key>,
    rows: AHashMap<Key, Row>,
}

impl State {
    fn row(&mut self, key: Key) -> &mut Row {
        if !self.rows.contains_key(&key) {
            self.order.push(key);
        }
        self.rows.entry(key).or_default()
    }
}

pub struct TimingHook {
    state: Mutex<State>,
    out: Mutex<Box<dyn Write + Send>>,
}

impl TimingHook {
    /// Prints to stderr in `finish`.
    pub fn new() -> Self {
        Self::with_output(std::io::stderr())
    }

    pub fn with_output(out: impl Write + Send + 'static) -> Self {
        Self {
            state: Mutex::new(State::default()),
            out: Mutex::new(Box::new(out)),
        }
    }

    /// The report as text.
    pub fn render(&self) -> String {
        let state = self.state.lock().expect("timing state");
        let mut rows: Vec<[String; 4]> = Vec::new();
        let (mut wall_total, mut cpu_total) = (Duration::ZERO, Duration::ZERO);
        let mut add = |label: String, row: &Row, total: bool, rows: &mut Vec<[String; 4]>| {
            if total {
                wall_total += row.wall;
                cpu_total += row.cpu;
            }
            let mut label = label;
            if !row.counters.is_empty() {
                let counters: Vec<String> = row
                    .counters
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                label = format!("{label}  ({})", counters.join(", "));
            }
            rows.push([
                label,
                format!("{:?}", row.wall),
                format!("{:?}", row.cpu),
                row.calls.to_string(),
            ]);
        };

        for key in state.order.iter().filter(|k| k.kind == Kind::Phase) {
            add(key.name.to_owned(), &state.rows[key], true, &mut rows);
        }
        for pass in state.order.iter().filter(|k| k.kind == Kind::Pass) {
            add(pass.name.to_owned(), &state.rows[pass], true, &mut rows);
            for analysis in state
                .order
                .iter()
                .filter(|k| k.kind == Kind::Analysis && k.parent == pass.name)
            {
                add(
                    format!("  {}", analysis.name),
                    &state.rows[analysis],
                    false,
                    &mut rows,
                );
            }
        }
        // analyses asked for outside any pass
        for analysis in state
            .order
            .iter()
            .filter(|k| k.kind == Kind::Analysis && k.parent.is_empty())
        {
            add(
                format!("{} (outside a pass)", analysis.name),
                &state.rows[analysis],
                false,
                &mut rows,
            );
        }
        if rows.is_empty() {
            return String::new();
        }
        rows.push([
            "total".into(),
            format!("{wall_total:?}"),
            format!("{cpu_total:?}"),
            String::new(),
        ]);
        grid("Timing", ["Name", "Wall", "CPU", "Runs"], &rows)
    }
}

impl Default for TimingHook {
    fn default() -> Self {
        Self::new()
    }
}

impl Instrumentation for TimingHook {
    fn phase(&self, e: &PhaseEvent) {
        let mut state = self.state.lock().expect("timing state");
        let row = state.row(Key {
            kind: Kind::Phase,
            parent: "",
            name: e.name,
        });
        row.calls += 1;
        row.wall += e.duration;
        row.cpu += e.duration;
        row.counters = e.counters.clone();
    }

    fn before_pass(&self, e: &PassEvent<'_>) {
        CURRENT_PASS.with(|c| c.set(Some(e.pass)));
        let now = Instant::now();
        let mut state = self.state.lock().expect("timing state");
        let row = state.row(Key {
            kind: Kind::Pass,
            parent: "",
            name: e.pass,
        });
        if row.active == 0 {
            row.since = Some(now);
        }
        row.active += 1;
    }

    fn after_pass(&self, e: &PassEvent<'_>) -> Verdict {
        CURRENT_PASS.with(|c| c.set(None));
        let now = Instant::now();
        let mut state = self.state.lock().expect("timing state");
        let row = state.row(Key {
            kind: Kind::Pass,
            parent: "",
            name: e.pass,
        });
        row.calls += 1;
        row.cpu += e.duration;
        row.active = row.active.saturating_sub(1);
        if row.active == 0 {
            if let Some(since) = row.since.take() {
                row.wall += now.duration_since(since);
            }
        }
        Verdict::Continue
    }

    fn analysis_finished(&self, e: &AnalysisEvent) {
        let parent = CURRENT_PASS.with(|c| c.get()).unwrap_or("");
        let duration = e.duration.unwrap_or_default();
        let mut state = self.state.lock().expect("timing state");
        let row = state.row(Key {
            kind: Kind::Analysis,
            parent,
            name: e.analysis,
        });
        row.calls += 1;
        row.wall += duration;
        row.cpu += duration;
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

/// A box-drawn table: first column left-aligned, the rest right-aligned.
fn grid(title: &str, headings: [&str; 4], rows: &[[String; 4]]) -> String {
    let widths: [usize; 4] = std::array::from_fn(|c| {
        rows.iter()
            .map(|r| r[c].chars().count())
            .max()
            .unwrap_or(0)
            .max(headings[c].len())
    });
    let border = |l: char, j: char, r: char| {
        let cells: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        format!("{l}{}{r}\n", cells.join(&j.to_string()))
    };
    let line = |cells: [&str; 4]| {
        format!(
            "│ {:<w0$} │ {:>w1$} │ {:>w2$} │ {:>w3$} │\n",
            cells[0],
            cells[1],
            cells[2],
            cells[3],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3]
        )
    };
    let mut out = format!("{title}\n");
    out.push_str(&border('┌', '┬', '┐'));
    out.push_str(&line(headings));
    out.push_str(&border('├', '┼', '┤'));
    for r in rows {
        out.push_str(&line([&r[0], &r[1], &r[2], &r[3]]));
    }
    out.push_str(&border('└', '┴', '┘'));
    out
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex as StdMutex};

    use super::*;
    use crate::{builder::prelude::*, instrument::hooks::PassStatus};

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

    fn module() -> crate::builder::Built {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("a", i32).define(|b, a| {
            b.addi(a[0], a[0]);
        });
        b.finish().expect("builds")
    }

    fn pass_event<'a>(
        built: &'a crate::builder::Built,
        pass: &'static str,
        took: Duration,
    ) -> PassEvent<'a> {
        PassEvent {
            pass,
            target: built.module.root,
            module: &built.module,
            ctx: &built.ctx,
            status: PassStatus::Changed,
            duration: took,
            thread: 0,
        }
    }

    #[test]
    fn phases_passes_and_their_analyses_are_listed_in_order() {
        let built = module();
        let out = Capture::default();
        let hook = TimingHook::with_output(out.clone());
        hook.phase(&PhaseEvent {
            name: "lex",
            duration: Duration::from_millis(3),
            counters: vec![("tokens", 40)],
        });
        let e = pass_event(&built, "cse", Duration::from_millis(5));
        hook.before_pass(&e);
        hook.analysis_finished(&AnalysisEvent {
            analysis: "dominance",
            target: built.module.root,
            duration: Some(Duration::from_millis(2)),
            thread: 0,
        });
        hook.after_pass(&e);
        hook.finish();

        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        let (lex, cse, dom, total) = (
            text.find("lex  (tokens=40)").expect("phase row"),
            text.find("│ cse").expect("pass row"),
            text.find("  dominance").expect("analysis row"),
            text.find("total").expect("total row"),
        );
        assert!(lex < cse && cse < dom && dom < total, "{text}");
    }

    #[test]
    fn cpu_counts_every_thread_and_wall_counts_the_overlap_once() {
        let built = Arc::new(module());
        let hook = Arc::new(TimingHook::with_output(Capture::default()));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        std::thread::scope(|s| {
            for _ in 0..4 {
                let (built, hook, barrier) = (built.clone(), hook.clone(), barrier.clone());
                s.spawn(move || {
                    let e = pass_event(&built, "verify", Duration::from_millis(20));
                    hook.before_pass(&e);
                    barrier.wait(); // all four are in the pass at once
                    std::thread::sleep(Duration::from_millis(20));
                    hook.after_pass(&e);
                });
            }
        });
        let state = hook.state.lock().unwrap();
        let row = &state.rows[&Key {
            kind: Kind::Pass,
            parent: "",
            name: "verify",
        }];
        assert_eq!(row.calls, 4);
        assert_eq!(row.cpu, Duration::from_millis(80));
        assert!(row.wall >= Duration::from_millis(20), "{:?}", row.wall);
        assert!(
            row.wall < Duration::from_millis(70),
            "overlap counted once: {:?}",
            row.wall
        );
    }

    #[test]
    fn an_analysis_outside_a_pass_is_still_listed() {
        let hook = TimingHook::with_output(Capture::default());
        hook.analysis_finished(&AnalysisEvent {
            analysis: "use-def",
            target: module().module.root,
            duration: Some(Duration::from_millis(1)),
            thread: 0,
        });
        assert!(hook.render().contains("use-def (outside a pass)"));
    }

    #[test]
    fn nothing_recorded_prints_nothing() {
        let out = Capture::default();
        TimingHook::with_output(out.clone()).finish();
        assert!(out.0.lock().unwrap().is_empty());
    }
}
