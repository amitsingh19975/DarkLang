use compact_str::CompactString;
use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::SmallVec;

use crate::{
    annotated_string::AnnotatedString, emitter::Emitter, location::Location,
    renderer::style::Color, span::Span,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Informational note (e.g., "note: candidate function defined here")
    Note = 0,
    /// Helpful suggestion for improvement
    Help = 1,
    /// Warning that doesn't prevent compilation
    Warning = 2,
    /// Error that prevents successful compilation
    Error = 3,
    /// Fatal error that stops compilation immediately
    Fatal = 4,
}

impl Level {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Help => "help",
            Self::Warning => "warning",
            Self::Error => "error",
            Self::Fatal => "fatal error",
        }
    }

    pub fn color(&self) -> Color {
        match self {
            Self::Note => Color::Cyan,
            Self::Help => Color::Green,
            Self::Warning => Color::Yellow,
            Self::Error => Color::Red,
            Self::Fatal => Color::Magenta,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub(crate) span: Option<Span>,
    pub(crate) message: AnnotatedString,
    pub(crate) level: Level,
    pub(crate) is_primary: bool,
}

impl Label {
    pub fn primary(span: Option<Span>, message: impl Into<AnnotatedString>, level: Level) -> Self {
        Self {
            span,
            message: message.into(),
            level,
            is_primary: true,
        }
    }

    pub fn secondary(
        span: Option<Span>,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        Self {
            span,
            message: message.into(),
            level,
            is_primary: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fix {
    pub(super) description: Option<AnnotatedString>,
    pub(super) edits: SmallVec<[Edit; 1]>,
    pub(super) confidence: Confidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Confidence {
    /// Almost certainly correct (95%+)
    VeryHigh,
    /// Likely correct (80-95%)
    High,
    /// Probably correct (50-80%)
    Medium,
    /// Might be correct (20-50%)
    Low,
}

impl Confidence {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::VeryHigh => "very high confidence",
            Self::High => "high confidence",
            Self::Medium => "medium confidence",
            Self::Low => "low confidence",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// Insert text at a position
    Insert { at: u32, text: ImmutableStr },
    /// Replace a span with new text
    Replace { span: Span, text: ImmutableStr },
    /// Delete a span
    Delete { span: Span },
}

impl Edit {
    pub(crate) fn span(&self) -> Span {
        match self {
            Edit::Insert { at, text: _ } => Span::from_size(*at as usize, 1),
            Edit::Replace { span, text: _ } => *span,
            Edit::Delete { span } => *span,
        }
    }
}

impl Default for Edit {
    fn default() -> Self {
        Self::Delete {
            span: Span::default(),
        }
    }
}

impl Fix {
    pub fn new(description: Option<impl Into<AnnotatedString>>, confidence: Confidence) -> Self {
        Self {
            description: description.map(Into::into),
            edits: SmallVec::new(),
            confidence,
        }
    }

    pub fn with_edit(mut self, edit: Edit) -> Self {
        self.edits.push(edit);
        self
    }

    pub fn insert(
        at: u32,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::new(description.map(Into::into), Confidence::High).with_edit(Edit::Insert {
            at,
            text: text.into(),
        })
    }

    pub fn replace(
        span: Span,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::new(description.map(Into::into), Confidence::High).with_edit(Edit::Replace {
            span,
            text: text.into(),
        })
    }

    pub fn delete(span: Span, description: Option<impl Into<AnnotatedString>>) -> Self {
        Self::new(description.map(Into::into), Confidence::High).with_edit(Edit::Delete { span })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Diagnostic {
    /// Contains multiple lines will be rendered if label span intersects the line range.
    pub(crate) lines: SmallVec<[Location; 1]>,
    /// Error code
    pub(crate) code: Option<AnnotatedString>,
    /// Collection of spans indicating markers.
    pub(crate) labels: SmallVec<[Label; 2]>,
    pub(crate) notes: Vec<AnnotatedString>,
    pub(crate) help: Vec<AnnotatedString>,
    /// Fix recommendation
    pub(crate) fixit: Vec<Fix>,
}

impl Diagnostic {
    pub fn builder<'a, L>(
        emitter: &'a Emitter<L>,
        loc: L,
        level: Level,
        message: impl Into<AnnotatedString>,
    ) -> DiagnosticBuilder<'a, L> {
        let mut b = DiagnosticBuilder::new(Self::default(), emitter);
        let (loc, span) = emitter.converter.convert(loc, &mut b);
        b.add_primary_message(loc, span, level, message);
        b
    }

    pub(crate) fn insert_line(&mut self, loc: Location) -> bool {
        for line in &self.lines {
            if line == &loc {
                return false;
            }
        }
        self.lines.push(loc);
        true
    }
}

pub struct DiagnosticBuilder<'a, L>(Diagnostic, &'a Emitter<L>);

impl<'a, L> DiagnosticBuilder<'a, L> {
    fn new(d: Diagnostic, e: &'a Emitter<L>) -> Self {
        Self(d, e)
    }

    fn add_primary_message(
        &mut self,
        loc: Location,
        span: Span,
        level: Level,
        message: impl Into<AnnotatedString>,
    ) {
        self.0.lines.push(loc);
        self.0.labels.push(Label::primary(
            if span.is_empty() { None } else { Some(span) },
            message,
            level,
        ));
    }

    pub fn emit(self) -> std::io::Result<()> {
        self.1
            .consumer
            .lock()
            .expect("Unable to emit diagnostics")
            .consume(self.0)
    }

    /// Set or replace the diagnostic code.
    pub fn code(mut self, code: impl Into<AnnotatedString>) -> Self {
        self.0.code = Some(code.into());
        self
    }

    pub fn begin_annotation(self) -> AnnotationBuilder<'a, L> {
        AnnotationBuilder(self)
    }

    /// Add a note.
    pub fn note(mut self, note: impl Into<AnnotatedString>) -> Self {
        self.0.notes.push(note.into());
        self
    }

    /// Add multiple notes.
    pub fn notes<I, S>(mut self, notes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<AnnotatedString>,
    {
        self.0.notes.extend(notes.into_iter().map(Into::into));
        self
    }

    /// Add a help message.
    pub fn help(mut self, help: impl Into<AnnotatedString>) -> Self {
        self.0.help.push(help.into());
        self
    }

    /// Add multiple help messages.
    pub fn helps<I, S>(mut self, help: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<AnnotatedString>,
    {
        self.0.help.extend(help.into_iter().map(Into::into));
        self
    }

    /// Add a fix-it suggestion.
    pub fn fixit(mut self, fix: Fix) -> Self {
        self.0.fixit.push(fix);
        self
    }

    /// Add multiple fix-it suggestions.
    pub fn fixits<I>(mut self, fixes: I) -> Self
    where
        I: IntoIterator<Item = Fix>,
    {
        self.0.fixit.extend(fixes);
        self
    }
}

pub struct AnnotationBuilder<'a, L>(DiagnosticBuilder<'a, L>);

impl<'a, L> AnnotationBuilder<'a, L> {
    /// Add a secondary error annotation
    ///
    /// - `loc`: Optional location for the annotation. If `None`, the annotation will
    ///   point to the primary diagnostic marker span.
    /// - `note`: The error message to display at this location
    pub fn error(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = if let Some(loc) = loc {
            // Convert location to span and register the source line
            let (loc, span) = self.0.1.converter.convert(loc, &mut self.0);
            self.0.0.insert_line(loc);
            Some(span)
        } else {
            // No span = use primary marker
            None
        };
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Error));
        self
    }

    /// Add a secondary warning annotation
    ///
    /// - `loc`: Optional location for the annotation. If `None`, the annotation will
    ///   point to the primary diagnostic marker span.
    /// - `note`: The warning message to display at this location
    pub fn warn(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = if let Some(loc) = loc {
            // Convert location to span and register the source line
            let (loc, span) = self.0.1.converter.convert(loc, &mut self.0);
            self.0.0.insert_line(loc);
            Some(span)
        } else {
            // No span = use primary marker
            None
        };
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Warning));
        self
    }

    /// Add a help annotation with suggested fix or guidance
    ///
    /// - `loc`: Optional location for the annotation. If `None`, the annotation will
    ///   point to the primary diagnostic marker span.
    /// - `note`: The help message suggesting how to fix the issue
    pub fn help(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = if let Some(loc) = loc {
            // Convert location to span and register the source line
            let (loc, span) = self.0.1.converter.convert(loc, &mut self.0);
            self.0.0.insert_line(loc);
            Some(span)
        } else {
            // No span = use primary marker
            None
        };
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Help));
        self
    }

    /// Add an informational note providing additional context
    ///
    /// - `loc`: Optional location for the annotation. If `None`, the annotation will
    ///   point to the primary diagnostic marker span.
    /// - `note`: Additional information about the diagnostic
    pub fn note(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = if let Some(loc) = loc {
            // Convert location to span and register the source line
            let (loc, span) = self.0.1.converter.convert(loc, &mut self.0);
            self.0.0.insert_line(loc);
            Some(span)
        } else {
            // No span = use primary marker
            None
        };
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Note));
        self
    }

    /// Finish adding annotations and return to the diagnostic builder
    pub fn end_annotation(self) -> DiagnosticBuilder<'a, L> {
        self.0
    }
}
