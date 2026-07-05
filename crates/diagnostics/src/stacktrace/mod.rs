//! Terminal renderer for call stacks (panics, comptime traces, deadlock dumps).
//!
//! Generic: the caller builds [`Frame`]s from wherever, with values already
//! formatted as [`AnnotatedString`]. See `crates/diagnostics/docs/stacktrace.md`.

use crate::annotated_string::AnnotatedString;
use crate::location::Location;
use crate::span::Span;

mod render;
pub use render::{thread_to_string, write_dump, write_thread};

/// How a frame counts toward the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameKind {
    #[default]
    Normal,
    /// Noise (std/runtime/framework); collapses into a `⋮` run unless `--full`.
    Hidden,
    /// Inlined into its caller by the compiler.
    Inlined,
}

/// A thread's relationship to the failure, driving emphasis in a dump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadRole {
    #[default]
    Normal,
    /// The thread that panicked / deadlocked — highlighted, ordered first.
    Crashed,
    /// The thread the report is being produced from.
    Current,
}

/// Frame ordering: innermost (error site) first, or outermost (entry) first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameOrder {
    #[default]
    InnermostFirst,
    OutermostFirst,
}

/// A local/argument shown on a rich frame. `value` is caller-formatted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameVar {
    pub(crate) name: AnnotatedString,
    pub(crate) ty: Option<AnnotatedString>,
    pub(crate) value: AnnotatedString,
}

impl FrameVar {
    pub fn new(name: impl Into<AnnotatedString>, value: impl Into<AnnotatedString>) -> Self {
        Self {
            name: name.into(),
            ty: None,
            value: value.into(),
        }
    }

    pub fn typed(
        name: impl Into<AnnotatedString>,
        ty: impl Into<AnnotatedString>,
        value: impl Into<AnnotatedString>,
    ) -> Self {
        Self {
            name: name.into(),
            ty: Some(ty.into()),
            value: value.into(),
        }
    }
}

/// One call-stack frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub(crate) function: AnnotatedString,
    pub(crate) location: Option<Location>,
    pub(crate) snippet: Option<AnnotatedString>,
    pub(crate) call_span: Option<Span>,
    pub(crate) vars: Vec<FrameVar>,
    pub(crate) kind: FrameKind,
    pub(crate) note: Option<AnnotatedString>,
    /// Force a rich render even when the adaptive rule would keep it compact.
    pub(crate) expand: bool,
}

impl Frame {
    pub fn new(function: impl Into<AnnotatedString>) -> Self {
        Self {
            function: function.into(),
            location: None,
            snippet: None,
            call_span: None,
            vars: Vec::new(),
            kind: FrameKind::Normal,
            note: None,
            expand: false,
        }
    }

    /// Source position of the call site / current instruction.
    pub fn at(mut self, location: Location) -> Self {
        self.location = Some(location);
        self
    }

    /// The call-site source line to show on a rich frame.
    pub fn snippet(mut self, snippet: impl Into<AnnotatedString>) -> Self {
        self.snippet = Some(snippet.into());
        self
    }

    /// Region of the snippet to underline.
    pub fn call_span(mut self, span: Span) -> Self {
        self.call_span = Some(span);
        self
    }

    pub fn var(mut self, var: FrameVar) -> Self {
        self.vars.push(var);
        self
    }

    pub fn vars<I: IntoIterator<Item = FrameVar>>(mut self, vars: I) -> Self {
        self.vars.extend(vars);
        self
    }

    pub fn note(mut self, note: impl Into<AnnotatedString>) -> Self {
        self.note = Some(note.into());
        self
    }

    /// Mark as noise — collapses into a `⋮` run unless expanded.
    pub fn hidden(mut self) -> Self {
        self.kind = FrameKind::Hidden;
        self
    }

    pub fn inlined(mut self) -> Self {
        self.kind = FrameKind::Inlined;
        self
    }

    /// Force this frame to render rich (snippet + values).
    pub fn expanded(mut self) -> Self {
        self.expand = true;
        self
    }
}

/// A call stack with an optional chained cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackTrace {
    pub(crate) message: AnnotatedString,
    pub(crate) frames: Vec<Frame>,
    pub(crate) cause: Option<Box<StackTrace>>,
}

impl StackTrace {
    pub fn new(message: impl Into<AnnotatedString>) -> Self {
        Self {
            message: message.into(),
            frames: Vec::new(),
            cause: None,
        }
    }

    pub fn frame(mut self, frame: Frame) -> Self {
        self.frames.push(frame);
        self
    }

    pub fn frames<I: IntoIterator<Item = Frame>>(mut self, frames: I) -> Self {
        self.frames.extend(frames);
        self
    }

    /// Chain the underlying cause (`caused by: …`).
    pub fn caused_by(mut self, cause: StackTrace) -> Self {
        self.cause = Some(Box::new(cause));
        self
    }
}

/// Identity and state of a thread.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ThreadInfo {
    pub(crate) name: Option<String>,
    pub(crate) id: Option<u64>,
    pub(crate) state: Option<AnnotatedString>,
    pub(crate) role: ThreadRole,
}

impl ThreadInfo {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::default()
        }
    }

    pub fn id(mut self, id: u64) -> Self {
        self.id = Some(id);
        self
    }

    /// Free-form state (e.g. `blocked on mutex M1`, `running`, `panicked`).
    pub fn state(mut self, state: impl Into<AnnotatedString>) -> Self {
        self.state = Some(state.into());
        self
    }

    pub fn crashed(mut self) -> Self {
        self.role = ThreadRole::Crashed;
        self
    }

    pub fn current(mut self) -> Self {
        self.role = ThreadRole::Current;
        self
    }
}

/// A thread paired with its stack trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thread {
    pub(crate) info: ThreadInfo,
    pub(crate) trace: StackTrace,
}

impl Thread {
    pub fn new(info: ThreadInfo, trace: StackTrace) -> Self {
        Self { info, trace }
    }
}

/// Render-time knobs (typically wired to CLI flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTraceOptions {
    pub order: FrameOrder,
    /// Render every frame rich, not just the innermost.
    pub verbose: bool,
    /// Expand `Hidden` frames instead of collapsing them.
    pub full: bool,
}

impl Default for StackTraceOptions {
    fn default() -> Self {
        Self {
            order: FrameOrder::InnermostFirst,
            verbose: false,
            full: false,
        }
    }
}
