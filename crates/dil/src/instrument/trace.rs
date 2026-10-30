//! A Chrome trace of the run (`chrome://tracing`, <https://ui.perfetto.dev>): one lane per worker
//! thread, a bar per phase, pass and analysis. This is how you see whether a parallel pass was
//! parallel.

use std::{
    io::Write,
    path::PathBuf,
    sync::Mutex,
    time::{Duration, Instant},
};

use dark_lang_adt::arena::ArenaKey;

use crate::instrument::hooks::{AnalysisEvent, Instrumentation, PassEvent, PhaseEvent, Verdict};

/// A finished span ("complete event", `ph: "X"`).
struct Span {
    name: String,
    category: &'static str,
    start: Duration,
    duration: Duration,
    thread: usize,
    args: Vec<(&'static str, String)>,
}

enum Destination {
    File(PathBuf),
    Writer(Mutex<Box<dyn Write + Send>>),
}

pub struct ChromeTraceHook {
    /// Time zero of the trace: when the hook was made.
    epoch: Instant,
    spans: Mutex<Vec<Span>>,
    to: Destination,
}

impl ChromeTraceHook {
    /// Writes the trace to `path` in `finish`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            epoch: Instant::now(),
            spans: Mutex::new(Vec::new()),
            to: Destination::File(path.into()),
        }
    }

    pub fn with_writer(out: impl Write + Send + 'static) -> Self {
        Self {
            epoch: Instant::now(),
            spans: Mutex::new(Vec::new()),
            to: Destination::Writer(Mutex::new(Box::new(out))),
        }
    }

    /// A span that just ended and lasted `duration`: it started `duration` ago.
    fn record(
        &self,
        name: &str,
        category: &'static str,
        duration: Duration,
        thread: usize,
        args: Vec<(&'static str, String)>,
    ) {
        let start = self.epoch.elapsed().saturating_sub(duration);
        self.spans.lock().expect("trace spans").push(Span {
            name: name.to_owned(),
            category,
            start,
            duration,
            thread,
            args,
        });
    }

    /// The trace as JSON text.
    pub fn render(&self) -> String {
        let spans = self.spans.lock().expect("trace spans");
        let mut events: Vec<String> = Vec::new();

        // name the lanes: thread 0 is the caller, the others its workers
        let mut threads: Vec<usize> = spans.iter().map(|s| s.thread).collect();
        threads.sort_unstable();
        threads.dedup();
        for t in threads {
            let name = if t == 0 {
                "main".to_owned()
            } else {
                format!("worker {t}")
            };
            events.push(format!(
                r#"{{"name":"thread_name","ph":"M","pid":1,"tid":{t},"args":{{"name":{}}}}}"#,
                json_string(&name)
            ));
        }
        for s in spans.iter() {
            let args: Vec<String> = s
                .args
                .iter()
                .map(|(k, v)| format!("{}:{}", json_string(k), json_string(v)))
                .collect();
            events.push(format!(
                r#"{{"name":{},"cat":"{}","ph":"X","ts":{},"dur":{},"pid":1,"tid":{},"args":{{{}}}}}"#,
                json_string(&s.name),
                s.category,
                s.start.as_micros(),
                s.duration.as_micros(),
                s.thread,
                args.join(",")
            ));
        }
        format!(
            "{{\"traceEvents\":[\n{}\n],\"displayTimeUnit\":\"ms\"}}\n",
            events.join(",\n")
        )
    }
}

impl Instrumentation for ChromeTraceHook {
    fn phase(&self, e: &PhaseEvent) {
        let args = e
            .counters
            .iter()
            .map(|(k, v)| (*k, v.to_string()))
            .collect();
        self.record(e.name, "phase", e.duration, 0, args);
    }

    fn after_pass(&self, e: &PassEvent<'_>) -> Verdict {
        let args = vec![
            ("target", format!("op{}", ArenaKey::index(e.target))),
            ("status", format!("{:?}", e.status)),
        ];
        self.record(e.pass, "pass", e.duration, e.thread, args);
        Verdict::Continue
    }

    fn analysis_finished(&self, e: &AnalysisEvent) {
        let args = vec![("target", format!("op{}", ArenaKey::index(e.target)))];
        self.record(
            e.analysis,
            "analysis",
            e.duration.unwrap_or_default(),
            e.thread,
            args,
        );
    }

    fn finish(&self) {
        let json = self.render();
        match &self.to {
            Destination::File(path) => {
                if let Err(error) = std::fs::write(path, json) {
                    eprintln!("could not write the trace to {}: {error}", path.display());
                }
            }
            Destination::Writer(out) => {
                if let Ok(mut out) = out.lock() {
                    out.write_all(json.as_bytes()).ok();
                }
            }
        }
    }
}

/// `text` as a JSON string literal.
fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{builder::prelude::*, instrument::hooks::PassStatus};

    fn module() -> crate::builder::Built {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("a", i32).define(|b, a| {
            b.addi(a[0], a[0]);
        });
        b.finish().expect("builds")
    }

    #[test]
    fn strings_are_escaped() {
        assert_eq!(json_string("a\"b\\c\n"), r#""a\"b\\c\n""#);
        assert_eq!(json_string("\u{1}"), r#""\u0001""#);
    }

    #[test]
    fn each_thread_gets_a_named_lane_and_each_span_a_bar() {
        let built = Arc::new(module());
        let hook = ChromeTraceHook::with_writer(std::io::sink());
        hook.phase(&PhaseEvent {
            name: "lex",
            duration: Duration::from_micros(500),
            counters: vec![("tokens", 9)],
        });
        for thread in [0, 1, 2] {
            hook.after_pass(&PassEvent {
                pass: "verify",
                target: built.module.root,
                module: &built.module,
                ctx: &built.ctx,
                status: PassStatus::Changed,
                duration: Duration::from_micros(100),
                thread,
            });
        }
        hook.analysis_finished(&AnalysisEvent {
            analysis: "dominance",
            target: built.module.root,
            duration: Some(Duration::from_micros(20)),
            thread: 1,
        });

        let json = hook.render();
        assert!(json.starts_with("{\"traceEvents\":["), "{json}");
        assert_eq!(
            json.matches(r#""ph":"M""#).count(),
            3,
            "three lanes: {json}"
        );
        assert!(
            json.contains(r#""name":"main""#) && json.contains(r#""name":"worker 2""#),
            "{json}"
        );
        assert_eq!(json.matches(r#""ph":"X""#).count(), 5, "{json}");
        assert!(
            json.contains(r#""cat":"analysis""#) && json.contains(r#""tokens":"9""#),
            "{json}"
        );
        assert!(json.contains(r#""status":"Changed""#), "{json}");
        // brackets and braces balance, so it is at least well-formed
        assert_eq!(json.matches('{').count(), json.matches('}').count());
        assert_eq!(json.matches('[').count(), json.matches(']').count());
    }

    #[test]
    fn finish_writes_the_file() {
        let path = std::env::temp_dir().join(format!("dil-trace-test-{}.json", std::process::id()));
        let hook = ChromeTraceHook::new(&path);
        hook.phase(&PhaseEvent {
            name: "cst",
            duration: Duration::from_micros(10),
            counters: vec![],
        });
        hook.finish();
        let written = std::fs::read_to_string(&path).expect("the trace was written");
        std::fs::remove_file(&path).ok();
        assert!(written.contains(r#""name":"cst""#), "{written}");
    }
}
