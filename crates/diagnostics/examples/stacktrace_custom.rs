//! How to drive the stacktrace renderer from YOUR own data + converter.
//!
//! The renderer is generic: it takes `Frame`s you build. It does not impose a
//! converter trait — you resolve your locations however you like (a line table,
//! debug info, an existing `LocationConverter`, …) while building frames.
//!
//! Run: `cargo run -p dark-lang-diagnostics --example stacktrace_custom`

use std::ops::Range;

use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    config::RendererConfig,
    location::Location,
    span::Span,
    stacktrace::{
        Frame, FrameVar, StackTrace, StackTraceOptions, Thread, ThreadInfo, write_thread,
    },
};
use termcolor::{ColorChoice, StandardStream};

// ── 1. Your domain — whatever your VM / runtime unwinder produces ──────────────
#[derive(Clone, Copy)]
struct VmFrame {
    func: &'static str,
    pc: usize, // program counter / instruction index
}

// ── 2. Your converter — a trait YOU define and implement ───────────────────────
//
// Turn a program counter into source info. Back it with your line table, DWARF,
// or an adapter over your existing `LocationConverter`.
struct SourceLine {
    file: String,
    line: usize,
    col: usize,
    text: String,       // the source line to show
    call: Range<usize>, // byte range within `text` to underline
}

trait SourceResolver {
    fn resolve(&self, pc: usize) -> Option<SourceLine>;
    /// name, type, value — shown on rich frames. Optional.
    fn locals(&self, _pc: usize) -> Vec<(String, String, String)> {
        Vec::new()
    }
}

// ── 3. A mock implementation (yours would read real debug info) ────────────────
struct MockSource;

impl SourceResolver for MockSource {
    fn resolve(&self, pc: usize) -> Option<SourceLine> {
        let line = |file: &str, line, col, text: &str, call: Range<usize>| {
            Some(SourceLine {
                file: file.into(),
                line,
                col,
                text: text.into(),
                call,
            })
        };
        match pc {
            12 => line(
                "src/math.dil",
                12,
                5,
                "%r = arith.div %a, %b : !i32;",
                5..19,
            ),
            20 => line(
                "src/math.dil",
                20,
                9,
                "%ratio = divide(%total, %count);",
                9..31,
            ),
            4 => line("src/main.dil", 4, 1, "compute_ratio(%config);", 0..22),
            _ => None, // runtime frames have no user source
        }
    }

    fn locals(&self, pc: usize) -> Vec<(String, String, String)> {
        match pc {
            12 => vec![
                ("%a".into(), "!i32".into(), "10".into()),
                ("%b".into(), "!i32".into(), "0".into()),
            ],
            _ => Vec::new(),
        }
    }
}

// ── 4. Glue: your frames + your resolver → a `StackTrace` ──────────────────────
fn build_trace<R: SourceResolver>(message: &str, frames: &[VmFrame], resolver: &R) -> StackTrace {
    let mut trace = StackTrace::new(message);
    for vf in frames {
        let mut frame = Frame::new(vf.func);

        if let Some(src) = resolver.resolve(vf.pc) {
            frame = frame
                // Location carries only file:line:col for the header — the shown
                // code is `snippet`, so a minimal Location is fine.
                .at(Location::plain(&src.file, src.line, 0, "", src.col))
                .snippet(src.text)
                .call_span(Span::new(src.call.start, src.call.end));

            for (name, ty, value) in resolver.locals(vf.pc) {
                frame = frame.var(FrameVar::typed(
                    name,
                    AnnotatedString::builder().code(ty).build(),
                    value,
                ));
            }
        } else {
            // No user source → it's runtime noise; collapse it.
            frame = frame.hidden();
        }

        trace = trace.frame(frame);
    }
    trace
}

fn main() {
    // What your unwinder gives you (innermost first).
    let frames = [
        VmFrame {
            func: "divide",
            pc: 12,
        },
        VmFrame {
            func: "compute_ratio",
            pc: 20,
        },
        VmFrame {
            func: "rt::trampoline",
            pc: 99,
        }, // runtime → resolves to None → hidden
        VmFrame {
            func: "rt::enter",
            pc: 98,
        }, // runtime → hidden
        VmFrame {
            func: "main",
            pc: 4,
        },
    ];

    let trace = build_trace("division by zero", &frames, &MockSource);
    let thread = Thread::new(ThreadInfo::named("main").id(1).state("panicked"), trace);

    let mut out = StandardStream::stdout(ColorChoice::Always);
    write_thread(
        &mut out,
        &thread,
        &StackTraceOptions::default(),
        &RendererConfig::default(),
    )
    .expect("write stacktrace");
}
