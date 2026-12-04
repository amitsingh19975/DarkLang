//! Where in the program something happened: the call stack of the VM at an error or at an allocation, with each frame's function, the line of
//! the source it was at, and the values the op there reads. Captured only when it is needed (an error, an allocation of a tracked heap), so
//! running costs nothing for it.
//!
//! A stack that goes through native code (the JIT, a C library) has a marker frame where the VM was left and entered again: the frames of the
//! native code itself are not known.

use dark_lang_diagnostics::{
    config::RendererConfig,
    location::Location,
    span::Span,
    stacktrace::{
        Frame, FrameVar, StackTrace, StackTraceOptions, Thread, ThreadInfo, thread_to_string,
        write_thread,
    },
};

use super::{Activation, Value, debug::DebugUnit};
use crate::parser::ir::ids::{OpId, ValueId};

/// One call of the stack.
#[derive(Clone)]
pub struct TraceFrame {
    pub function: String,
    /// The IR the function is in; `None` for a marker of native code.
    pub unit: Option<DebugUnit>,
    /// The op the function was at (the call, for a function that is not the innermost).
    pub op: OpId,
    /// The `func.func` op of the function (to find a position for an op that has none of its own).
    pub func: OpId,
    /// The values the op reads, as they were: their names, types and text are made when a report is drawn ([`TraceFrame::vars`]), not at every allocation.
    raw: Vec<(ValueId, Value)>,
    /// A marker: the VM was left for native code here.
    pub native: bool,
}

impl TraceFrame {
    /// A frame of `function`, at `op` of it, that shows no values.
    pub(super) fn at(function: String, unit: DebugUnit, op: OpId, func: OpId) -> TraceFrame {
        TraceFrame {
            function,
            unit: Some(unit),
            op,
            func,
            raw: Vec::new(),
            native: false,
        }
    }

    /// The values the op reads: `(name, type, value)`.
    pub fn vars(&self) -> Vec<(String, String, String)> {
        let Some(unit) = &self.unit else {
            return Vec::new();
        };
        self.raw
            .iter()
            .map(|(id, v)| {
                let ty = unit.value_type(*id);
                // a pointer is read in hex
                let value = match (v, ty.as_str()) {
                    (Value::Int(n), "ptr") => format!("{:#x}", *n as u64),
                    (other, _) => show(other),
                };
                (unit.value_name(*id), ty, value)
            })
            .collect()
    }

    /// The line (0 based), column (0 based) and length of the op's name in the source, when the op comes from it.
    /// Where the frame is, for a trace: the front end's source when the op has a place there, else the IR text.
    pub fn located(&self) -> Option<crate::parser::ir::source::SourcePosition> {
        self.unit.as_ref()?.located(self.func, self.op)
    }

    pub fn position(&self) -> Option<(usize, usize, usize)> {
        self.unit.as_ref()?.nearest_position(self.func, self.op)
    }
}

/// The frames, innermost first.
#[derive(Clone, Default)]
pub struct Backtrace {
    pub frames: Vec<TraceFrame>,
    /// The failure is in native code that continued the innermost frame of the run that goes on to record it (a hot loop): that frame is the same as the
    /// one the native code has, and there is no jump to show.
    continued: bool,
}

fn show(v: &Value) -> String {
    let text = match v {
        Value::Int(n) => n.to_string(),
        Value::Float(f) => f.to_string(),
        other => format!("{other:?}"),
    };
    if text.chars().count() > 48 {
        format!("{}…", text.chars().take(47).collect::<String>())
    } else {
        text
    }
}

impl Backtrace {
    /// A stack of these frames, innermost first.
    pub(super) fn of(frames: Vec<TraceFrame>) -> Backtrace {
        Backtrace {
            frames,
            continued: false,
        }
    }

    /// The stack of a run that is stopped where `acts` says (the top is the innermost).
    pub(super) fn capture(acts: &[Activation], regs: &[Value]) -> Backtrace {
        let frames = acts
            .iter()
            .rev()
            .map(|a| {
                let block = &a.code.blocks[a.block];
                let op = block
                    .instrs
                    .get(a.pc)
                    .map(|i| i.op)
                    .unwrap_or(OpId::INVALID);
                let unit = DebugUnit(a.unit.clone());
                let mut raw = Vec::new();
                if op.is_valid() {
                    for used in unit.module().op(op).operands.iter() {
                        // a value a pass made (`%r87`) is nobody's name: only what the program named is shown
                        let named = dark_lang_common::index::Index::is_valid(
                            &unit.module().value(used.value).name_span,
                        ) || !matches!(
                            unit.module().value(used.value).def,
                            crate::parser::ir::value::ValueDef::OpResult { .. }
                        );
                        if !named {
                            continue;
                        }
                        // (a value a message names twice is shown once)
                        if raw.iter().any(|(id, _)| *id == used.value) {
                            continue;
                        }
                        if let Some(slot) = a.code.slot(used.value) {
                            raw.push((used.value, regs[a.base + slot].clone()));
                        }
                    }
                }
                TraceFrame {
                    function: a.name.to_string(),
                    unit: Some(unit),
                    op,
                    func: a.func,
                    raw,
                    native: false,
                }
            })
            .collect();
        Backtrace {
            frames,
            continued: false,
        }
    }

    /// The innermost frames of a run, without the values they read: where a block was made (taken at every allocation, so it holds only what a report of
    /// the place needs).
    pub(super) fn capture_site(acts: &[Activation]) -> Backtrace {
        let frames = acts
            .iter()
            .rev()
            .take(8)
            .map(|a| {
                let op = a.code.blocks[a.block]
                    .instrs
                    .get(a.pc)
                    .map(|i| i.op)
                    .unwrap_or(OpId::INVALID);
                TraceFrame::at(a.name.to_string(), DebugUnit(a.unit.clone()), op, a.func)
            })
            .collect();
        Backtrace::of(frames)
    }

    /// A marker for the place where the VM was left for native code and entered again, then the frames of the outer run.
    pub(super) fn append_outer(&mut self, mut outer: Backtrace) {
        if std::mem::take(&mut self.continued) {
            // (the frame of the run that was left is the function the native code is in)
            if !outer.frames.is_empty() {
                outer.frames.remove(0);
            }
            self.frames.extend(outer.frames);
            return;
        }
        self.frames.push(TraceFrame {
            function: "‹native code›".into(),
            unit: None,
            op: OpId::INVALID,
            func: OpId::INVALID,
            raw: Vec::new(),
            native: true,
        });
        self.frames.extend(outer.frames);
    }

    /// The stack as the diagnostics crate's stack trace (what [`VmError::render`] draws), `message` first.
    pub fn to_stack_trace(&self, message: &str) -> StackTrace {
        let mut trace = StackTrace::new(message);
        let mut i = 0;
        while i < self.frames.len() {
            let f = &self.frames[i];
            i += 1;
            // a recursion is one frame until something changes: the same function at the same op, again and again
            let mut again = 0;
            while !f.native
                && self.frames.get(i).is_some_and(|g| {
                    !g.native && g.function == f.function && g.op == f.op && g.func == f.func
                })
            {
                again += 1;
                i += 1;
            }
            if f.native {
                trace =
                    trace.frame(Frame::new(f.function.as_str()).note(
                        "the VM was left for native code here (its own frames are not known)",
                    ));
                continue;
            }
            let mut frame = Frame::new(format!("@{}", f.function).as_str());
            if let Some(p) = f.located() {
                let trimmed = p.text.trim_start();
                let lead_chars = p.text[..(p.text.len() - trimmed.len())].chars().count();
                let rel_col = p.col.saturating_sub(lead_chars);
                let span_start = trimmed
                    .char_indices()
                    .nth(rel_col)
                    .map(|(i, _)| i)
                    .unwrap_or(trimmed.len());
                let span_end = trimmed
                    .char_indices()
                    .nth(rel_col + p.len.max(1))
                    .map(|(i, _)| i)
                    .unwrap_or(trimmed.len());
                frame = frame
                    .at(Location::plain(
                        p.file.as_str(),
                        p.line + 1,
                        0,
                        "",
                        p.col + 1,
                    ))
                    .snippet(trimmed)
                    .call_span(Span::new(span_start, span_end.max(span_start)));
            }
            for (name, ty, value) in &f.vars() {
                frame = frame.var(FrameVar::typed(name.as_str(), ty.as_str(), value.as_str()));
            }
            if again > 0 {
                frame = frame.note(
                    format!(
                        "the same call again {again} more time{}",
                        if again == 1 { "" } else { "s" }
                    )
                    .as_str(),
                );
            }
            trace = trace.frame(frame);
        }
        trace
    }
}

/// A failure of a call, and where it happened.
#[derive(Clone)]
pub struct VmError {
    /// What went wrong, without the names of the functions it passed through.
    pub message: String,
    pub backtrace: Backtrace,
    /// The name of the thread it happened on, if it has one.
    pub thread: Option<String>,
    /// What a panic points at and says about the source, when it is one (`cf.panic`, `cf.assert`, a refused access of checked code).
    pub report: Option<super::panic::PanicReport>,
}

impl VmError {
    pub(crate) fn bare(message: String) -> VmError {
        VmError {
            message,
            backtrace: Backtrace::default(),
            thread: std::thread::current().name().map(str::to_owned),
            report: None,
        }
    }

    /// The error as a stack trace for the diagnostics renderer.
    pub fn to_thread(&self) -> Thread {
        let mut info = ThreadInfo::new().crashed();
        if let Some(name) = &self.thread {
            info = ThreadInfo::named(name.clone()).crashed();
        }
        Thread::new(info, self.backtrace.to_stack_trace(&self.message))
    }

    /// Plain text: the message, then the frames (the innermost with its source line, a caret and the values it reads).
    pub fn render(&self) -> String {
        // a message of several lines is the report of native code that was stopped: it has its frames already
        if self.message.contains('\n') {
            return self.message.trim_end().to_owned();
        }
        // a panic: its report (the message and the source it marks), then the stack
        if let Some(report) = &self.report {
            let mut info = ThreadInfo::new().crashed();
            if let Some(name) = &self.thread {
                info = ThreadInfo::named(name.clone()).crashed();
            }
            let stack = Thread::new(info, self.backtrace.to_stack_trace("backtrace"));
            let stack = thread_to_string(
                &stack,
                &StackTraceOptions::default(),
                &RendererConfig::default(),
            );
            return format!("{}\n\n{}", report.render(), stack.trim_end());
        }
        thread_to_string(
            &self.to_thread(),
            &StackTraceOptions::default(),
            &RendererConfig::default(),
        )
    }

    /// Two lines, as Rust writes a panic: where it happened and the message (`thread 'main' panicked at game.dk:42:3:`).
    pub fn render_short(&self) -> String {
        let thread = self.thread.as_deref().unwrap_or("main");
        let place = self
            .report
            .as_ref()
            .and_then(|r| r.primary.clone())
            .or_else(|| {
                self.backtrace
                    .frames
                    .iter()
                    .find(|f| !f.native)
                    .and_then(|f| f.located())
            });
        match place {
            Some(p) => format!(
                "thread '{thread}' panicked at {}:{}:{}:\n{}",
                p.file,
                p.line + 1,
                p.col + 1,
                self.message
            ),
            None => format!("thread '{thread}' panicked:\n{}", self.message),
        }
    }

    /// Coloured, to a terminal.
    pub fn render_to<W: termcolor::WriteColor>(
        &self,
        w: &mut W,
        options: &StackTraceOptions,
    ) -> std::io::Result<()> {
        write_thread(w, &self.to_thread(), options, &RendererConfig::default())
    }
}

impl std::fmt::Display for VmError {
    /// The one-line form the string errors of [`super::Vm::call`] have: the functions it passed through, then the message.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for frame in self.backtrace.frames.iter().rev().filter(|f| !f.native) {
            write!(f, "{}: ", frame.function)?;
        }
        write!(f, "{}", self.message)
    }
}

impl std::fmt::Debug for VmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self}")
    }
}

impl std::error::Error for VmError {}

thread_local! {
    /// The failure of the call that is going out through this thread's runs: set where it began (the innermost run), added to by each outer run
    /// that it goes through (native code in between).
    static FAILURE: std::cell::RefCell<Option<VmError>> = const { std::cell::RefCell::new(None) };
}

/// Records that a run failed with `message` at `backtrace`: the first record is the failure; a later one (an outer run the error went through)
/// adds its frames to it.
pub(super) fn record(message: &str, backtrace: Backtrace) {
    FAILURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        match slot.as_mut() {
            Some(failure) => failure.backtrace.append_outer(backtrace),
            None => {
                *slot = Some(VmError {
                    message: message.to_owned(),
                    backtrace,
                    thread: std::thread::current().name().map(str::to_owned),
                    report: super::panic::take_pending(message),
                })
            }
        }
    });
}

/// Puts back a failure that was taken from another thread (see `take`): a parallel loop hands the failure of one of its threads to the thread that ran it.
pub(super) fn restore(error: VmError) {
    FAILURE.with(|slot| *slot.borrow_mut() = Some(error));
}

/// The failure being recorded is in native code that continued the frame of the run that will record it next.
pub(super) fn continued_in_native() {
    FAILURE.with(|slot| {
        if let Some(failure) = slot.borrow_mut().as_mut() {
            failure.backtrace.continued = true;
        }
    });
}

/// Forgets a failure that nobody took (a call that started afresh).
pub(super) fn clear() {
    FAILURE.with(|slot| *slot.borrow_mut() = None);
}

/// The failure of the call that just failed, if it was recorded.
pub(super) fn take() -> Option<VmError> {
    FAILURE.with(|slot| slot.borrow_mut().take())
}
