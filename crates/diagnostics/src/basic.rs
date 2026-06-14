use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::SmallVec;

use crate::{
    annotated_string::AnnotatedString,
    emitter::Emitter,
    location::Location,
    renderer::style::{Color, Style},
    span::Span,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Informational note (e.g., "note: candidate function defined here")
    Note = 1,
    /// Helpful suggestion for improvement
    Help = 2,
    /// Warning that doesn't prevent compilation
    Warning = 4,
    /// Error that prevents successful compilation
    Error = 8,
    /// Fatal error that stops compilation immediately
    Fatal = 16,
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
            Self::VeryHigh => "Recommended",
            Self::High => "Suggested",
            Self::Medium => "Possible",
            Self::Low => "Maybe",
        }
    }

    pub fn style(&self) -> Style {
        match self {
            Self::VeryHigh => Style::default().with_fg(Some(Color::Green)).with_bold(true),
            Self::High => Style::default().with_fg(Some(Color::Cyan)),
            Self::Medium => Style::default().with_fg(Some(Color::Yellow)),
            Self::Low => Style::default()
                .with_fg(Some(Color::White))
                .with_dimmed(true),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// Insert text at a position
    Insert {
        at: u32,
        text: ImmutableStr,
        padding: (u16 /*left*/, u16 /*right*/),
        relative: bool,
    },
    /// Replace a span with new text
    Replace {
        span: Span,
        text: ImmutableStr,
        relative: bool,
    },
    /// Delete a span
    Delete { span: Span, relative: bool },
}

impl Edit {
    pub(crate) fn span(&self) -> Span {
        match self {
            Edit::Insert { at, .. } => Span::from_size(*at as usize, 1),
            Edit::Replace { span, .. } => *span,
            Edit::Delete { span, .. } => *span,
        }
    }
}

impl Default for Edit {
    fn default() -> Self {
        Self::Delete {
            span: Span::default(),
            relative: false,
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

    pub fn with_relative_edit(mut self, mut edit: Edit) -> Self {
        match &mut edit {
            Edit::Insert { relative, .. } => *relative = true,
            Edit::Replace { relative, .. } => *relative = true,
            Edit::Delete { relative, .. } => *relative = true,
        };
        self.edits.push(edit);
        self
    }

    pub fn with_confidence(mut self, confidence: Confidence) -> Self {
        self.confidence = confidence;
        self
    }

    pub fn insert_with_padding(
        at: u32,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
        padding: (u16, u16),
        relative: bool,
    ) -> Self {
        Self::new(description, Confidence::High).with_edit(Edit::Insert {
            at,
            text: text.into(),
            padding,
            relative,
        })
    }

    pub fn insert(
        at: u32,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::insert_with_padding(at, text, description, (0, 0), false)
    }

    pub fn rel_insert(
        at: u32,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::insert_with_padding(at, text, description, (0, 0), true)
    }

    pub fn replace(
        span: Span,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::new(description, Confidence::High).with_edit(Edit::Replace {
            span,
            text: text.into(),
            relative: false,
        })
    }

    pub fn rel_replace(
        span: Span,
        text: impl Into<ImmutableStr>,
        description: Option<impl Into<AnnotatedString>>,
    ) -> Self {
        Self::new(description, Confidence::High).with_edit(Edit::Replace {
            span,
            text: text.into(),
            relative: true,
        })
    }

    pub fn delete(span: Span, description: Option<impl Into<AnnotatedString>>) -> Self {
        Self::new(description, Confidence::High).with_edit(Edit::Delete {
            span,
            relative: false,
        })
    }

    pub fn rel_delete(span: Span, description: Option<impl Into<AnnotatedString>>) -> Self {
        Self::new(description, Confidence::High).with_edit(Edit::Delete {
            span,
            relative: true,
        })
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
        let span = emitter.converter.convert(loc, &mut b);
        b.add_primary_message(span, level, message);
        b
    }

    pub(crate) fn insert_line(&mut self, loc: Location) -> bool {
        for line in &self.lines {
            if line.span().contains(&loc.span()) || line == &loc {
                return false;
            }
        }
        self.lines.push(loc);
        true
    }

    pub fn is_error(&self) -> bool {
        assert_eq!(self.labels[0].is_primary, true);
        matches!(self.labels[0].level, Level::Error | Level::Fatal)
    }
}

pub trait DiagnosticBuilderContext {
    fn add_line(&mut self, line: Location);
    fn add_note(&mut self, note: AnnotatedString);
    fn add_help(&mut self, note: AnnotatedString);
    fn add_fixit(&mut self, fix: Fix);
}

pub struct DiagnosticBuilder<'a, L>(Diagnostic, &'a Emitter<'a, L>);

impl<'a, L> DiagnosticBuilder<'a, L> {
    fn new(d: Diagnostic, e: &'a Emitter<L>) -> Self {
        Self(d, e)
    }

    fn add_primary_message(
        &mut self,
        span: Option<Span>,
        level: Level,
        message: impl Into<AnnotatedString>,
    ) {
        self.0.labels.push(Label::primary(span, message, level));
    }

    pub fn emit(self) -> std::io::Result<()> {
        self.1.consumer.consume(self.0)
    }

    pub fn set_primary_marker_len(mut self, len: usize) -> Self {
        if let Some(l) = self.0.labels.iter_mut().find(|l| l.is_primary) {
            if let Some(s) = l.span.as_mut() {
                *s = Span::from_size(s.start(), len);
            }
        }
        self
    }

    pub fn with_line(mut self, line: Location) -> Self {
        self.0.insert_line(line);
        self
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

impl<'a, L> DiagnosticBuilderContext for DiagnosticBuilder<'a, L> {
    fn add_line(&mut self, line: Location) {
        self.0.insert_line(line);
    }

    fn add_note(&mut self, note: AnnotatedString) {
        self.0.notes.push(note.into());
    }

    fn add_help(&mut self, note: AnnotatedString) {
        self.0.help.push(note.into());
    }

    fn add_fixit(&mut self, fix: Fix) {
        self.0.fixit.push(fix);
    }
}

pub struct AnnotationBuilder<'a, L>(DiagnosticBuilder<'a, L>);

impl<'a, L> AnnotationBuilder<'a, L> {
    /// Helper to resolve a relative span against the primary label's span
    fn resolve_relative_span(&self, span: Span) -> Span {
        let primary = self
            .0
            .0
            .labels
            .iter()
            .find(|l| l.is_primary)
            .map(|l| l.span)
            .flatten()
            .expect("Primary label must exist before adding relative annotations");
        span.resolve_relative(primary.start())
    }

    /// Add a secondary error annotation
    ///
    /// - `loc`: Optional location for the annotation. If `None`, creates an unspanned
    ///   annotation (message without a specific source location).
    /// - `note`: The error message to display at this location
    pub fn error(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = loc.and_then(|loc| self.0.1.converter.convert(loc, &mut self.0));
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Error));
        self
    }

    /// Add a secondary error annotation with a direct span (no location conversion)
    ///
    /// - `span`: Span for the annotation
    /// - `note`: The error message to display at this location
    pub fn error_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        self.0
            .0
            .labels
            .push(Label::secondary(Some(span), note, Level::Error));
        self
    }

    /// Add a secondary error annotation with a span relative to the primary label
    ///
    /// - `span`: Span relative to the start of the primary label's span
    /// - `note`: The error message to display at this location
    pub fn error_rel_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        let resolved = self.resolve_relative_span(span);
        self.0
            .0
            .labels
            .push(Label::secondary(Some(resolved), note, Level::Error));
        self
    }

    /// Add a secondary warning annotation
    ///
    /// - `loc`: Optional location for the annotation. If `None`, creates an unspanned
    ///   annotation (message without a specific source location).
    /// - `note`: The warning message to display at this location
    pub fn warn(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = loc.and_then(|loc| self.0.1.converter.convert(loc, &mut self.0));
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Warning));
        self
    }

    /// Add a secondary warning annotation with a direct span (no location conversion)
    ///
    /// - `span`: Span for the annotation
    /// - `note`: The warning message to display at this location
    pub fn warn_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        self.0
            .0
            .labels
            .push(Label::secondary(Some(span), note, Level::Warning));
        self
    }

    /// Add a secondary warning annotation with a span relative to the primary label
    ///
    /// - `span`: Span relative to the start of the primary label's span
    /// - `note`: The warning message to display at this location
    pub fn warn_rel_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        let resolved = self.resolve_relative_span(span);
        self.0
            .0
            .labels
            .push(Label::secondary(Some(resolved), note, Level::Warning));
        self
    }

    /// Add a help annotation with suggested fix or guidance
    ///
    /// - `loc`: Optional location for the annotation. If `None`, creates an unspanned
    ///   annotation (message without a specific source location).
    /// - `note`: The help message suggesting how to fix the issue
    pub fn help(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = loc.and_then(|loc| self.0.1.converter.convert(loc, &mut self.0));
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Help));
        self
    }

    /// Add a help annotation with a direct span (no location conversion)
    ///
    /// - `span`: Span for the annotation
    /// - `note`: The help message suggesting how to fix the issue
    pub fn help_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        self.0
            .0
            .labels
            .push(Label::secondary(Some(span), note, Level::Help));
        self
    }

    /// Add a help annotation with a span relative to the primary label
    ///
    /// - `span`: Span relative to the start of the primary label's span
    /// - `note`: The help message suggesting how to fix the issue
    pub fn help_rel_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        let resolved = self.resolve_relative_span(span);
        self.0
            .0
            .labels
            .push(Label::secondary(Some(resolved), note, Level::Help));
        self
    }

    /// Add an informational note providing additional context
    ///
    /// - `loc`: Optional location for the annotation. If `None`, creates an unspanned
    ///   annotation (message without a specific source location).
    /// - `note`: Additional information about the diagnostic
    pub fn note(mut self, loc: Option<L>, note: impl Into<AnnotatedString>) -> Self {
        let span = loc.and_then(|loc| self.0.1.converter.convert(loc, &mut self.0));
        self.0
            .0
            .labels
            .push(Label::secondary(span, note, Level::Note));
        self
    }

    /// Add an informational note with a direct span (no location conversion)
    ///
    /// - `span`: Span for the annotation
    /// - `note`: Additional information about the diagnostic
    pub fn note_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        self.0
            .0
            .labels
            .push(Label::secondary(Some(span), note, Level::Note));
        self
    }

    /// Add an informational note with a span relative to the primary label
    ///
    /// - `span`: Span relative to the start of the primary label's span
    /// - `note`: Additional information about the diagnostic
    pub fn note_rel_span(mut self, span: Span, note: impl Into<AnnotatedString>) -> Self {
        let resolved = self.resolve_relative_span(span);
        self.0
            .0
            .labels
            .push(Label::secondary(Some(resolved), note, Level::Note));
        self
    }

    /// Set the marker length of the most recently added annotation, widening its
    /// span from its start (e.g. to underline a whole `@name`, not just one
    /// char). No-op if the last annotation has no span.
    pub fn set_marker_len(mut self, len: usize) -> Self {
        if let Some(label) = self.0.0.labels.last_mut() {
            if let Some(span) = label.span {
                label.span = Some(Span::from_size(span.start(), len));
            }
        }
        self
    }

    /// Finish adding annotations and return to the diagnostic builder
    pub fn end_annotation(self) -> DiagnosticBuilder<'a, L> {
        self.0
    }
}
