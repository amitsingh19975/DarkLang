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
    /// A program that ended in a panic: its message and the source it marks. Written `panic:`; it is not a compile error, and stops nothing else.
    Panic = 32,
}

impl Level {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "note",
            Self::Help => "help",
            Self::Warning => "warning",
            Self::Error => "error",
            Self::Fatal => "fatal error",
            Self::Panic => "panic",
        }
    }

    pub fn color(&self) -> Color {
        match self {
            Self::Note => Color::Cyan,
            Self::Help => Color::Green,
            Self::Warning => Color::Yellow,
            Self::Error => Color::Red,
            Self::Fatal | Self::Panic => Color::Magenta,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub(crate) source: Option<ImmutableStr>,
    pub(crate) span: Option<Span>,
    pub(crate) message: AnnotatedString,
    pub(crate) level: Level,
    pub(crate) is_primary: bool,
    pub(crate) group: Option<LabelGroupId>,
    pub(crate) relation: LabelRelation,
    pub(crate) role: LabelRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LabelGroupId(u16);

impl LabelGroupId {
    pub fn new(id: u16) -> Self {
        Self(id)
    }

    pub fn get(self) -> u16 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LabelRelation {
    #[default]
    Standalone,
    GroupAnchor,
    GroupChild,
    /// One step of an ordered sequence (added via
    /// [`DiagnosticBuilder::sequence`]); rendered as a numbered timeline.
    SequenceStep,
}

/// Semantic role of a label's underline, which selects its glyph so a
/// type-mismatch's two sides read differently from ordinary markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LabelRole {
    /// Ordinary marker (`^` primary / `~` secondary).
    #[default]
    Normal,
    /// The "expected" side of a mismatch (`═`).
    Expected,
    /// The "found" / actual side of a mismatch (`╍`).
    Found,
}

impl Label {
    pub fn primary(span: Option<Span>, message: impl Into<AnnotatedString>, level: Level) -> Self {
        Self {
            source: None,
            span,
            message: message.into(),
            level,
            is_primary: true,
            group: None,
            relation: LabelRelation::Standalone,
            role: LabelRole::Normal,
        }
    }

    pub fn secondary(
        span: Option<Span>,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        Self {
            source: None,
            span,
            message: message.into(),
            level,
            is_primary: false,
            group: None,
            relation: LabelRelation::Standalone,
            role: LabelRole::Normal,
        }
    }

    /// Set the label's semantic underline role (see [`LabelRole`]).
    pub fn with_role(mut self, role: LabelRole) -> Self {
        self.role = role;
        self
    }

    /// A secondary label marking the "expected" side of a mismatch (`═`).
    pub fn expected(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Note).with_role(LabelRole::Expected)
    }

    /// A secondary label marking the "found" / actual side of a mismatch (`╍`).
    pub fn found(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Error).with_role(LabelRole::Found)
    }

    pub fn role(&self) -> LabelRole {
        self.role
    }

    /// Secondary error label. `span` accepts a `Span` or an `Option<Span>`.
    pub fn error(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Error)
    }

    /// Secondary warning label. `span` accepts a `Span` or an `Option<Span>`.
    pub fn warning(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Warning)
    }

    /// Secondary note label. `span` accepts a `Span` or an `Option<Span>`.
    pub fn note(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Note)
    }

    /// Secondary help label. `span` accepts a `Span` or an `Option<Span>`.
    pub fn help(span: impl Into<Option<Span>>, message: impl Into<AnnotatedString>) -> Self {
        Self::secondary(span.into(), message, Level::Help)
    }

    pub fn span(&self) -> Option<Span> {
        self.span
    }

    pub fn source(&self) -> Option<&str> {
        self.source.as_ref().map(ImmutableStr::as_str)
    }

    pub fn primary_in(
        source: impl Into<ImmutableStr>,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        let mut label = Self::primary(Some(span), message, level);
        label.source = Some(source.into());
        label
    }

    pub fn secondary_in(
        source: impl Into<ImmutableStr>,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        let mut label = Self::secondary(Some(span), message, level);
        label.source = Some(source.into());
        label
    }

    pub fn message(&self) -> &AnnotatedString {
        &self.message
    }

    pub fn level(&self) -> Level {
        self.level
    }

    pub fn is_primary(&self) -> bool {
        self.is_primary
    }

    pub fn group(&self) -> Option<LabelGroupId> {
        self.group
    }

    pub fn relation(&self) -> LabelRelation {
        self.relation
    }

    pub(crate) fn grouped(mut self, group: LabelGroupId, relation: LabelRelation) -> Self {
        self.group = Some(group);
        self.relation = relation;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fix {
    pub(super) description: Option<AnnotatedString>,
    pub(super) edits: SmallVec<[SourceEdit; 1]>,
    pub(super) confidence: Confidence,
    pub(super) applicability: Applicability,
}

/// One text edit together with the source file it targets.
///
/// An absent source means "the diagnostic's primary source". Keeping these
/// values together makes it impossible for source metadata and edits to get
/// out of sync.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceEdit {
    source: Option<ImmutableStr>,
    edit: Edit,
}

impl SourceEdit {
    pub fn primary(edit: Edit) -> Self {
        Self { source: None, edit }
    }

    pub fn in_source(source: impl Into<ImmutableStr>, edit: Edit) -> Self {
        Self {
            source: Some(source.into()),
            edit,
        }
    }

    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    pub fn edit(&self) -> &Edit {
        &self.edit
    }

    pub fn into_edit(self) -> Edit {
        self.edit
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Applicability {
    MachineApplicable,
    MaybeIncorrect,
    HasPlaceholders,
    #[default]
    Unspecified,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditValidationError {
    EmptyFix,
    MissingPrimarySpan,
    OffsetOverflow,
    OutOfBounds { span: Span, source_len: usize },
    NotCharBoundary { offset: usize },
    OverlappingEdits { first: Span, second: Span },
    MissingEditSource,
    UnknownSource { source: String },
}

impl std::fmt::Display for EditValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyFix => formatter.write_str("fix contains no edits"),
            Self::MissingPrimarySpan => {
                formatter.write_str("relative edit requires a primary span")
            }
            Self::OffsetOverflow => formatter.write_str("relative edit offset overflowed"),
            Self::OutOfBounds { span, source_len } => write!(
                formatter,
                "edit span {}..{} is outside source length {source_len}",
                span.start(),
                span.end()
            ),
            Self::NotCharBoundary { offset } => {
                write!(formatter, "edit offset {offset} is not a UTF-8 boundary")
            }
            Self::OverlappingEdits { first, second } => write!(
                formatter,
                "edit spans {}..{} and {}..{} overlap",
                first.start(),
                first.end(),
                second.start(),
                second.end()
            ),
            Self::MissingEditSource => formatter.write_str("multi-file edit has no source"),
            Self::UnknownSource { source } => write!(formatter, "unknown edit source `{source}`"),
        }
    }
}

impl std::error::Error for EditValidationError {}

impl Edit {
    pub(crate) fn span(&self) -> Span {
        match self {
            Edit::Insert { at, .. } => Span::from_size(*at as usize, 0),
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
            applicability: Applicability::Unspecified,
        }
    }

    pub fn with_edit(mut self, edit: Edit) -> Self {
        self.edits.push(SourceEdit::primary(edit));
        self
    }

    pub fn with_edit_in(mut self, source: impl Into<ImmutableStr>, edit: Edit) -> Self {
        self.edits.push(SourceEdit::in_source(source, edit));
        self
    }

    pub fn with_relative_edit(mut self, mut edit: Edit) -> Self {
        match &mut edit {
            Edit::Insert { relative, .. } => *relative = true,
            Edit::Replace { relative, .. } => *relative = true,
            Edit::Delete { relative, .. } => *relative = true,
        };
        self.edits.push(SourceEdit::primary(edit));
        self
    }

    pub fn with_confidence(mut self, confidence: Confidence) -> Self {
        self.confidence = confidence;
        self
    }

    pub fn with_applicability(mut self, applicability: Applicability) -> Self {
        self.applicability = applicability;
        self
    }

    pub fn description(&self) -> Option<&AnnotatedString> {
        self.description.as_ref()
    }

    pub fn edits(&self) -> impl ExactSizeIterator<Item = &Edit> + DoubleEndedIterator {
        self.edits.iter().map(SourceEdit::edit)
    }

    pub fn source_edits(&self) -> &[SourceEdit] {
        &self.edits
    }

    pub fn edit_source(&self, index: usize) -> Option<&str> {
        self.edits.get(index).and_then(SourceEdit::source)
    }

    pub fn confidence(&self) -> Confidence {
        self.confidence
    }

    pub fn applicability(&self) -> Applicability {
        self.applicability
    }

    pub fn validate_against(
        &self,
        source: &str,
        primary: Option<Span>,
    ) -> Result<(), EditValidationError> {
        if self.edits.is_empty() {
            return Err(EditValidationError::EmptyFix);
        }

        let mut spans = Vec::with_capacity(self.edits.len());
        for source_edit in &self.edits {
            let edit = source_edit.edit();
            let span = match edit {
                Edit::Insert { at, relative, .. } => {
                    let at = if *relative {
                        primary
                            .ok_or(EditValidationError::MissingPrimarySpan)?
                            .start_u32()
                            .checked_add(*at)
                            .ok_or(EditValidationError::OffsetOverflow)?
                    } else {
                        *at
                    };
                    Span::from_size(at as usize, 0)
                }
                Edit::Replace { span, relative, .. } | Edit::Delete { span, relative } => {
                    if *relative {
                        let base = primary
                            .ok_or(EditValidationError::MissingPrimarySpan)?
                            .start();
                        let start = base
                            .checked_add(span.start())
                            .ok_or(EditValidationError::OffsetOverflow)?;
                        let end = base
                            .checked_add(span.end())
                            .ok_or(EditValidationError::OffsetOverflow)?;
                        Span::new(start, end)
                    } else {
                        *span
                    }
                }
            };
            if span.end() > source.len() {
                return Err(EditValidationError::OutOfBounds {
                    span,
                    source_len: source.len(),
                });
            }
            for offset in [span.start(), span.end()] {
                if !source.is_char_boundary(offset) {
                    return Err(EditValidationError::NotCharBoundary { offset });
                }
            }
            spans.push(span);
        }

        spans.sort_by_key(|span| (span.start(), span.end()));
        for pair in spans.windows(2) {
            let first = pair[0];
            let second = pair[1];
            if first.end() > second.start()
                || (first.is_empty() && second.is_empty() && first.start() == second.start())
            {
                return Err(EditValidationError::OverlappingEdits { first, second });
            }
        }
        Ok(())
    }

    pub fn is_machine_applicable(&self) -> bool {
        self.applicability == Applicability::MachineApplicable
    }

    pub fn apply_to(
        &self,
        source: &str,
        primary: Option<Span>,
    ) -> Result<String, EditValidationError> {
        self.validate_against(source, primary)?;
        let mut edits: Vec<(Span, Option<&str>)> = self
            .edits
            .iter()
            .map(|source_edit| match source_edit.edit() {
                Edit::Insert {
                    at, text, relative, ..
                } => {
                    let at = if *relative {
                        primary.unwrap().start_u32() + *at
                    } else {
                        *at
                    };
                    (Span::from_size(at as usize, 0), Some(text.as_str()))
                }
                Edit::Replace {
                    span,
                    text,
                    relative,
                } => (
                    if *relative {
                        span.resolve_relative(primary.unwrap().start())
                    } else {
                        *span
                    },
                    Some(text.as_str()),
                ),
                Edit::Delete { span, relative } => (
                    if *relative {
                        span.resolve_relative(primary.unwrap().start())
                    } else {
                        *span
                    },
                    None,
                ),
            })
            .collect();
        edits.sort_by_key(|(span, _)| std::cmp::Reverse((span.start(), span.end())));

        let mut output = source.to_owned();
        for (span, replacement) in edits {
            output.replace_range(span.as_range(), replacement.unwrap_or_default());
        }
        Ok(output)
    }

    pub fn validate_sources(
        &self,
        sources: &std::collections::BTreeMap<String, String>,
        primary_source: Option<&str>,
        primary: Option<Span>,
    ) -> Result<(), EditValidationError> {
        let grouped = self.edits_by_source(primary_source)?;
        for (source, fix) in grouped {
            let text = sources
                .get(&source)
                .ok_or_else(|| EditValidationError::UnknownSource {
                    source: source.clone(),
                })?;
            let relative_primary = (Some(source.as_str()) == primary_source)
                .then_some(primary)
                .flatten();
            fix.validate_against(text, relative_primary)?;
        }
        Ok(())
    }

    pub fn apply_to_sources(
        &self,
        sources: &std::collections::BTreeMap<String, String>,
        primary_source: Option<&str>,
        primary: Option<Span>,
    ) -> Result<std::collections::BTreeMap<String, String>, EditValidationError> {
        self.validate_sources(sources, primary_source, primary)?;
        let mut output = sources.clone();
        for (source, fix) in self.edits_by_source(primary_source)? {
            let text = output.get(&source).expect("source was validated").clone();
            let relative_primary = (Some(source.as_str()) == primary_source)
                .then_some(primary)
                .flatten();
            output.insert(source, fix.apply_to(&text, relative_primary)?);
        }
        Ok(output)
    }

    fn edits_by_source(
        &self,
        primary_source: Option<&str>,
    ) -> Result<std::collections::BTreeMap<String, Fix>, EditValidationError> {
        let mut grouped = std::collections::BTreeMap::<String, Fix>::new();
        for source_edit in self.edits.iter().cloned() {
            let source = source_edit
                .source()
                .or(primary_source)
                .ok_or(EditValidationError::MissingEditSource)?
                .to_owned();
            let target = grouped.entry(source).or_insert_with(|| {
                Fix::new(self.description.clone(), self.confidence)
                    .with_applicability(self.applicability)
            });
            target
                .edits
                .push(SourceEdit::primary(source_edit.into_edit()));
        }
        Ok(grouped)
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
    pub fn message(level: Level, message: impl Into<AnnotatedString>) -> Self {
        let mut diagnostic = Self::default();
        diagnostic.labels.push(Label::primary(None, message, level));
        diagnostic
    }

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

    /// The file and place of what this is about, for putting diagnostics in source order: a label says it by offset, a
    /// location that was already resolved by line.
    pub fn position(&self) -> (&str, u32, u32) {
        let at = self.primary_label().or_else(|| self.labels.first());
        if let Some((source, span)) = at.and_then(|l| Some((l.source.as_ref()?, l.span?))) {
            return (source.as_ref(), 0, span.start() as u32);
        }
        self.lines.first().map_or(("", 0, 0), |l| (l.filename.as_ref(), l.line, l.span().start() as u32))
    }

    /// The source lines this label shows (each with its syntax-classified tokens).
    pub fn lines(&self) -> &[Location] {
        &self.lines
    }

    pub(crate) fn insert_line(&mut self, loc: Location) -> bool {
        for line in &self.lines {
            if line == &loc
                || (line.filename == loc.filename
                    && line.line == loc.line
                    && line.span().contains(&loc.span()))
            {
                return false;
            }
        }
        self.lines.push(loc);
        true
    }

    pub fn is_error(&self) -> bool {
        self.primary_label()
            .is_some_and(|label| matches!(label.level, Level::Error | Level::Fatal | Level::Panic))
    }

    pub fn primary_label(&self) -> Option<&Label> {
        self.labels.iter().find(|label| label.is_primary)
    }

    pub fn labels(&self) -> &[Label] {
        &self.labels
    }

    pub fn code(&self) -> Option<&AnnotatedString> {
        self.code.as_ref()
    }

    pub fn notes(&self) -> &[AnnotatedString] {
        &self.notes
    }

    pub fn help(&self) -> &[AnnotatedString] {
        &self.help
    }

    pub fn fixes(&self) -> &[Fix] {
        &self.fixit
    }
}

pub trait DiagnosticBuilderContext {
    fn add_line(&mut self, line: Location);
    fn add_note(&mut self, note: AnnotatedString);
    fn add_help(&mut self, note: AnnotatedString);
    fn add_fixit(&mut self, fix: Fix);
}

/// Reasons a diagnostic cannot be finalized. Collected lazily (relative-span
/// resolution records instead of panicking) and surfaced by
/// [`DiagnosticBuilder::try_build`]/[`DiagnosticBuilder::try_emit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticBuildError {
    /// No primary label was present.
    MissingPrimaryLabel,
    /// A relative annotation was added but the primary label has no span.
    MissingPrimarySpan,
    /// A relative span could not be resolved against the primary span.
    InvalidRelativeSpan,
    /// The diagnostic code is not present in the emitter's registry.
    UnknownDiagnosticCode(String),
}

impl std::fmt::Display for DiagnosticBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingPrimaryLabel => f.write_str("diagnostic has no primary label"),
            Self::MissingPrimarySpan => {
                f.write_str("relative annotation requires a primary label with a span")
            }
            Self::InvalidRelativeSpan => f.write_str("relative span could not be resolved"),
            Self::UnknownDiagnosticCode(code) => {
                write!(f, "diagnostic code `{code}` is not registered")
            }
        }
    }
}

impl std::error::Error for DiagnosticBuildError {}

/// Error returned by [`DiagnosticBuilder::try_emit`]: either the diagnostic
/// failed validation, or the consumer's I/O failed.
#[derive(Debug)]
pub enum EmitError {
    Build(DiagnosticBuildError),
    Io(std::io::Error),
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Build(error) => write!(f, "invalid diagnostic: {error}"),
            Self::Io(error) => write!(f, "failed to emit diagnostic: {error}"),
        }
    }
}

impl std::error::Error for EmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Build(error) => Some(error),
            Self::Io(error) => Some(error),
        }
    }
}

impl From<EmitError> for std::io::Error {
    fn from(error: EmitError) -> Self {
        match error {
            EmitError::Io(io) => io,
            EmitError::Build(build) => std::io::Error::new(std::io::ErrorKind::InvalidInput, build),
        }
    }
}

pub struct DiagnosticBuilder<'a, L>(
    Diagnostic,
    &'a Emitter<'a, L>,
    SmallVec<[DiagnosticBuildError; 1]>,
);

impl<'a, L> DiagnosticBuilder<'a, L> {
    fn new(d: Diagnostic, e: &'a Emitter<L>) -> Self {
        Self(d, e, SmallVec::new())
    }

    /// Re-open an already-built [`Diagnostic`] so callers can attach more labels,
    /// notes, help, or fixes (or emit it through `emitter`).
    pub fn from_diagnostic(emitter: &'a Emitter<'a, L>, diagnostic: Diagnostic) -> Self {
        Self::new(diagnostic, emitter)
    }

    // --- Shared helpers -------------------------------------------------

    /// Span of the primary label, if any.
    fn primary_span(&self) -> Option<Span> {
        self.0
            .labels
            .iter()
            .find(|label| label.is_primary)
            .and_then(|label| label.span)
    }

    /// Record a deferred build error, surfaced at `try_build`/`try_emit` time.
    fn record_error(&mut self, error: DiagnosticBuildError) {
        self.2.push(error);
    }

    /// Resolve a span expressed relative to the primary label's start. Records
    /// [`DiagnosticBuildError::MissingPrimarySpan`] and returns `None` when
    /// there is no primary span (instead of panicking).
    fn resolve_relative(&mut self, span: Span) -> Option<Span> {
        match self.primary_span() {
            Some(primary) => Some(span.resolve_relative(primary.start())),
            None => {
                self.record_error(DiagnosticBuildError::MissingPrimarySpan);
                None
            }
        }
    }

    fn resolve_source(&self, span: Option<Span>) -> Option<ImmutableStr> {
        span.and_then(|span| {
            self.0
                .lines
                .iter()
                .rev()
                .find(|line| line.span().contains(&span))
                .map(|line| line.filename.clone())
        })
    }

    fn add_primary_message(
        &mut self,
        span: Option<Span>,
        level: Level,
        message: impl Into<AnnotatedString>,
    ) {
        let mut label = Label::primary(span, message, level);
        label.source = self.resolve_source(span);
        self.0.labels.push(label);
    }

    /// Validate and finalize into a [`Diagnostic`].
    pub fn try_build(self) -> Result<Diagnostic, DiagnosticBuildError> {
        self.validate()?;
        Ok(self.0)
    }

    /// Finalize without validation. Prefer [`try_build`](Self::try_build) when
    /// the diagnostic might be malformed.
    pub fn build(self) -> Diagnostic {
        self.0
    }

    /// Borrow the diagnostic under construction (e.g. to inspect it in tests).
    pub fn diagnostic(&self) -> &Diagnostic {
        &self.0
    }

    /// Mutably borrow the diagnostic under construction.
    pub fn diagnostic_mut(&mut self) -> &mut Diagnostic {
        &mut self.0
    }

    fn validate(&self) -> Result<(), DiagnosticBuildError> {
        if let Some(error) = self.2.first() {
            return Err(error.clone());
        }
        if self.0.primary_label().is_none() {
            return Err(DiagnosticBuildError::MissingPrimaryLabel);
        }
        if let (Some(registry), Some(code)) = (self.1.registry(), self.0.code.as_ref()) {
            let code = code.to_plain_string();
            if !registry.contains(&code) {
                return Err(DiagnosticBuildError::UnknownDiagnosticCode(code));
            }
        }
        Ok(())
    }

    /// Validate the diagnostic, then hand it to the consumer.
    pub fn try_emit(self) -> Result<(), EmitError> {
        let emitter = self.1;
        let diagnostic = self.try_build().map_err(EmitError::Build)?;
        emitter.consumer.consume(diagnostic).map_err(EmitError::Io)
    }

    /// Emit the diagnostic, validating it first. A malformed diagnostic surfaces
    /// as [`std::io::ErrorKind::InvalidInput`].
    pub fn emit(self) -> std::io::Result<()> {
        self.try_emit().map_err(Into::into)
    }

    pub fn set_primary_marker_len(mut self, len: usize) -> Self {
        if let Some(l) = self.0.labels.iter_mut().find(|l| l.is_primary) {
            if let Some(s) = l.span.as_mut() {
                *s = Span::from_size(s.start(), len);
            }
        }
        self
    }

    /// Widen the most recently added label to `len` columns from its start (to underline a
    /// whole `%name`, not its first token). No-op if it has no span.
    pub fn set_label_marker_len(mut self, len: usize) -> Self {
        if let Some(label) = self.0.labels.last_mut() {
            if let Some(span) = label.span {
                label.span = Some(Span::from_size(span.start(), len));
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

    // --- Secondary labels ------------------------------------------------

    /// Push a fully-constructed secondary [`Label`].
    pub fn label(mut self, label: Label) -> Self {
        self.0.labels.push(label);
        self
    }

    /// Attach a secondary label in a named source file.
    pub fn label_in(
        mut self,
        source: impl Into<ImmutableStr>,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        self.0
            .labels
            .push(Label::secondary_in(source, span, message, level));
        self
    }

    fn secondary_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        self.0
            .labels
            .push(Label::secondary(span.into(), message, level));
        self
    }

    fn secondary_at_loc(
        mut self,
        loc: L,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        let emitter = self.1;
        let span = emitter.converter.convert(loc, &mut self);
        let mut label = Label::secondary(span, message, level);
        label.source = self.resolve_source(span);
        self.0.labels.push(label);
        self
    }

    fn secondary_relative(
        mut self,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        if let Some(resolved) = self.resolve_relative(span) {
            self.0
                .labels
                .push(Label::secondary(Some(resolved), message, level));
        }
        self
    }

    /// Add a secondary error label at `span` (a `Span` or an `Option<Span>`).
    pub fn error_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.secondary_at(span, message, Level::Error)
    }

    /// Add a secondary warning label at `span`.
    pub fn warning_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.secondary_at(span, message, Level::Warning)
    }

    /// Add a secondary note label at `span`.
    pub fn note_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.secondary_at(span, message, Level::Note)
    }

    /// Add a secondary help label at `span`.
    pub fn help_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.secondary_at(span, message, Level::Help)
    }

    /// Mark the "expected" side of a mismatch at `span` (underlined `═`).
    pub fn expected_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.label(Label::expected(span, message))
    }

    /// Mark the "found" / actual side of a mismatch at `span` (underlined `╍`).
    pub fn found_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.label(Label::found(span, message))
    }

    /// Mark the "expected" side of a mismatch at `loc` (underlined `═`).
    pub fn expected_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        let span = self.1.converter.convert(loc, &mut self);
        let mut label = Label::expected(span, message);
        label.source = self.resolve_source(span);
        self.label(label)
    }

    /// Mark the "found" / actual side of a mismatch at `loc` (underlined `╍`).
    pub fn found_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        let span = self.1.converter.convert(loc, &mut self);
        let mut label = Label::found(span, message);
        label.source = self.resolve_source(span);
        self.label(label)
    }

    /// Add a secondary error label, converting `loc` to a span.
    pub fn error_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_at_loc(loc, message, Level::Error)
    }

    /// Add a secondary warning label, converting `loc` to a span.
    pub fn warning_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_at_loc(loc, message, Level::Warning)
    }

    /// Add a secondary note label, converting `loc` to a span.
    pub fn note_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_at_loc(loc, message, Level::Note)
    }

    /// Add a secondary help label, converting `loc` to a span.
    pub fn help_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_at_loc(loc, message, Level::Help)
    }

    /// Add a secondary error label whose span is relative to the primary
    /// label's start. Records a build error (instead of panicking) if there is
    /// no primary span.
    pub fn error_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_relative(span, message, Level::Error)
    }

    /// Add a secondary warning label with a span relative to the primary label.
    pub fn warning_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_relative(span, message, Level::Warning)
    }

    /// Add a secondary note label with a span relative to the primary label.
    pub fn note_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_relative(span, message, Level::Note)
    }

    /// Add a secondary help label with a span relative to the primary label.
    pub fn help_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.secondary_relative(span, message, Level::Help)
    }

    // --- Grouped / scoped annotations ------------------------------------

    /// Add secondary annotations through a closure — no begin/end bookkeeping.
    pub fn annotations<F>(self, build: F) -> Self
    where
        F: FnOnce(AnnotationScope<'a, L>) -> AnnotationScope<'a, L>,
    {
        build(AnnotationScope { builder: self }).builder
    }

    /// Add a group of related child annotations anchored on the primary label,
    /// through a closure. The primary label becomes the group anchor.
    pub fn group<F>(mut self, build: F) -> Self
    where
        F: FnOnce(GroupScope<'a, L>) -> GroupScope<'a, L>,
    {
        let id = self.next_group_id();
        if let Some(primary) = self.0.labels.iter_mut().find(|label| label.is_primary) {
            primary.group = Some(id);
            primary.relation = LabelRelation::GroupAnchor;
        }
        build(GroupScope { builder: self, id }).builder
    }

    /// Declare the diagnostic as an ordered sequence of steps (e.g. a
    /// definition and a later redefinition). The renderer numbers the steps in
    /// source order as a timeline. Opt-in — geometry alone can't tell a
    /// sequence from independent labels.
    pub fn sequence<F>(self, build: F) -> Self
    where
        F: FnOnce(SequenceScope<'a, L>) -> SequenceScope<'a, L>,
    {
        build(SequenceScope { builder: self }).builder
    }

    fn next_group_id(&self) -> LabelGroupId {
        let next = self
            .0
            .labels
            .iter()
            .filter_map(|label| label.group)
            .map(LabelGroupId::get)
            .max()
            .map_or(0, |id| id.saturating_add(1));
        LabelGroupId(next)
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
    pub fn fix(mut self, fix: Fix) -> Self {
        self.0.fixit.push(fix);
        self
    }

    /// Add multiple fix-it suggestions.
    pub fn fixes<I>(mut self, fixes: I) -> Self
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

/// Ordered-sequence scope, entered via [`DiagnosticBuilder::sequence`]. Each
/// `step` becomes a numbered timeline entry in source order.
pub struct SequenceScope<'a, L> {
    builder: DiagnosticBuilder<'a, L>,
}

impl<'a, L> SequenceScope<'a, L> {
    fn push(mut self, span: Option<Span>, message: impl Into<AnnotatedString>) -> Self {
        let mut label = Label::secondary(span, message, Level::Note);
        label.relation = LabelRelation::SequenceStep;
        self.builder.0.labels.push(label);
        self
    }

    /// Add a step at `loc` (converted to a span).
    pub fn step(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        let emitter = self.builder.1;
        let span = emitter.converter.convert(loc, &mut self.builder);
        self.push(span, message)
    }

    /// Add a step at an explicit `span`.
    pub fn step_span(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.push(Some(span), message)
    }
}

/// Secondary-annotation scope, entered via [`DiagnosticBuilder::annotations`].
///
/// Every method mirrors the sugar on [`DiagnosticBuilder`] (`error_at`,
/// `warning_at_loc`, `note_relative`, …) so annotations read the same inside
/// and outside the closure.
pub struct AnnotationScope<'a, L> {
    builder: DiagnosticBuilder<'a, L>,
}

impl<'a, L> AnnotationScope<'a, L> {
    /// Push a fully-constructed secondary [`Label`].
    pub fn label(mut self, label: Label) -> Self {
        self.builder = self.builder.label(label);
        self
    }

    /// Add a secondary error label at `span` (a `Span` or an `Option<Span>`).
    pub fn error_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.error_at(span, message);
        self
    }

    /// Add a secondary warning label at `span`.
    pub fn warning_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.warning_at(span, message);
        self
    }

    /// Add a secondary note label at `span`.
    pub fn note_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.note_at(span, message);
        self
    }

    /// Add a secondary help label at `span`.
    pub fn help_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.help_at(span, message);
        self
    }

    /// Mark the "expected" side of a mismatch at `span` (underlined `═`).
    pub fn expected_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.expected_at(span, message);
        self
    }

    /// Mark the "found" / actual side of a mismatch at `span` (underlined `╍`).
    pub fn found_at(
        mut self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.builder = self.builder.found_at(span, message);
        self
    }

    /// Add a secondary error label, converting `loc` to a span.
    pub fn error_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.error_at_loc(loc, message);
        self
    }

    /// Add a secondary warning label, converting `loc` to a span.
    pub fn warning_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.warning_at_loc(loc, message);
        self
    }

    /// Add a secondary note label, converting `loc` to a span.
    pub fn note_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.note_at_loc(loc, message);
        self
    }

    /// Add a secondary help label, converting `loc` to a span.
    pub fn help_at_loc(mut self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.help_at_loc(loc, message);
        self
    }

    /// Add a secondary error label with a span relative to the primary label.
    pub fn error_relative(mut self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.error_relative(span, message);
        self
    }

    /// Add a secondary warning label with a span relative to the primary label.
    pub fn warning_relative(mut self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.warning_relative(span, message);
        self
    }

    /// Add a secondary note label with a span relative to the primary label.
    pub fn note_relative(mut self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.note_relative(span, message);
        self
    }

    /// Add a secondary help label with a span relative to the primary label.
    pub fn help_relative(mut self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.builder = self.builder.help_relative(span, message);
        self
    }

    /// Add an unspanned secondary error label (a message with no location).
    pub fn error(self, message: impl Into<AnnotatedString>) -> Self {
        self.error_at(None::<Span>, message)
    }

    /// Add an unspanned secondary warning label.
    pub fn warning(self, message: impl Into<AnnotatedString>) -> Self {
        self.warning_at(None::<Span>, message)
    }

    /// Add an unspanned secondary note label.
    pub fn note(self, message: impl Into<AnnotatedString>) -> Self {
        self.note_at(None::<Span>, message)
    }

    /// Add an unspanned secondary help label.
    pub fn help(self, message: impl Into<AnnotatedString>) -> Self {
        self.help_at(None::<Span>, message)
    }

    /// Widen the most-recently added annotation's marker to `len` columns from
    /// its start (e.g. to underline a whole `@name`). No-op if it has no span.
    pub fn set_marker_len(mut self, len: usize) -> Self {
        if let Some(label) = self.builder.0.labels.last_mut() {
            if let Some(span) = label.span {
                label.span = Some(Span::from_size(span.start(), len));
            }
        }
        self
    }
}

/// Grouped child-annotation scope, entered via [`DiagnosticBuilder::group`].
///
/// Children are tagged as members of the same group (the primary label is the
/// anchor), so the renderer draws them as one related cluster.
pub struct GroupScope<'a, L> {
    builder: DiagnosticBuilder<'a, L>,
    id: LabelGroupId,
}

impl<'a, L> GroupScope<'a, L> {
    fn push(
        mut self,
        span: Option<Span>,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        self.builder.0.labels.push(
            Label::secondary(span, message, level).grouped(self.id, LabelRelation::GroupChild),
        );
        self
    }

    fn push_loc(mut self, loc: L, message: impl Into<AnnotatedString>, level: Level) -> Self {
        let emitter = self.builder.1;
        let span = emitter.converter.convert(loc, &mut self.builder);
        self.push(span, message, level)
    }

    fn push_relative(
        mut self,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        match self.builder.resolve_relative(span) {
            Some(resolved) => self.push(Some(resolved), message, level),
            None => self,
        }
    }

    /// Add a grouped error child at `span` (a `Span` or an `Option<Span>`).
    pub fn error_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.push(span.into(), message, Level::Error)
    }

    /// Add a grouped warning child at `span`.
    pub fn warning_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.push(span.into(), message, Level::Warning)
    }

    /// Add a grouped note child at `span`.
    pub fn note_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.push(span.into(), message, Level::Note)
    }

    /// Add a grouped help child at `span`.
    pub fn help_at(
        self,
        span: impl Into<Option<Span>>,
        message: impl Into<AnnotatedString>,
    ) -> Self {
        self.push(span.into(), message, Level::Help)
    }

    /// Add a grouped error child, converting `loc` to a span.
    pub fn error_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.push_loc(loc, message, Level::Error)
    }

    /// Add a grouped warning child, converting `loc` to a span.
    pub fn warning_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.push_loc(loc, message, Level::Warning)
    }

    /// Add a grouped note child, converting `loc` to a span.
    pub fn note_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.push_loc(loc, message, Level::Note)
    }

    /// Add a grouped help child, converting `loc` to a span.
    pub fn help_at_loc(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.push_loc(loc, message, Level::Help)
    }

    /// Add a grouped error child with a span relative to the primary label.
    pub fn error_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.push_relative(span, message, Level::Error)
    }

    /// Add a grouped warning child with a span relative to the primary label.
    pub fn warning_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.push_relative(span, message, Level::Warning)
    }

    /// Add a grouped note child with a span relative to the primary label.
    pub fn note_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.push_relative(span, message, Level::Note)
    }

    /// Add a grouped help child with a span relative to the primary label.
    pub fn help_relative(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.push_relative(span, message, Level::Help)
    }

    /// Add an unspanned grouped error child (a message with no location).
    pub fn error(self, message: impl Into<AnnotatedString>) -> Self {
        self.push(None, message, Level::Error)
    }

    /// Add an unspanned grouped warning child.
    pub fn warning(self, message: impl Into<AnnotatedString>) -> Self {
        self.push(None, message, Level::Warning)
    }

    /// Add an unspanned grouped note child.
    pub fn note(self, message: impl Into<AnnotatedString>) -> Self {
        self.push(None, message, Level::Note)
    }

    /// Add an unspanned grouped help child.
    pub fn help(self, message: impl Into<AnnotatedString>) -> Self {
        self.push(None, message, Level::Help)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{consumer::Consumer, converter::LocationConverter};

    #[derive(Default)]
    struct CaptureConsumer(Mutex<Option<Diagnostic>>);

    impl Consumer for CaptureConsumer {
        fn consume(&self, diagnostic: Diagnostic) -> std::io::Result<()> {
            *self.0.lock().unwrap() = Some(diagnostic);
            Ok(())
        }
    }

    struct SpanConverter;

    impl LocationConverter for SpanConverter {
        type LocT = Span;

        fn convert(&self, span: Span, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
            context.add_line(Location::plain("test.dl", 1, 0, "call @f(%a, %b)", 0));
            Some(span)
        }
    }

    #[test]
    fn empty_diagnostic_is_not_an_error() {
        assert!(!Diagnostic::default().is_error());
    }

    #[test]
    fn public_builder_preserves_groups_and_fix_metadata() {
        let capture = Arc::new(CaptureConsumer::default());
        let consumer: Arc<dyn Consumer> = capture.clone();
        let emitter = Emitter::new(&consumer, &SpanConverter);

        emitter
            .error(Span::from_size(5, 2), "wrong argument count")
            .group(|group| {
                group
                    .note_at(Span::from_size(8, 2), "first argument")
                    .error_at(Span::from_size(12, 2), "unexpected argument")
            })
            .fix(
                Fix::delete(Span::from_size(12, 2), Some("remove it"))
                    .with_confidence(Confidence::VeryHigh)
                    .with_applicability(Applicability::MachineApplicable),
            )
            .emit()
            .unwrap();

        let diagnostic = capture.0.lock().unwrap().take().unwrap();
        assert!(diagnostic.is_error());
        assert_eq!(diagnostic.labels().len(), 3);
        assert_eq!(
            diagnostic.labels()[0].relation(),
            LabelRelation::GroupAnchor
        );
        assert!(
            diagnostic.labels()[1..]
                .iter()
                .all(|label| label.relation() == LabelRelation::GroupChild)
        );
        assert!(
            diagnostic
                .labels()
                .iter()
                .all(|label| label.group().is_some())
        );
        assert_eq!(diagnostic.fixes()[0].confidence(), Confidence::VeryHigh);
        assert_eq!(
            diagnostic.fixes()[0].applicability(),
            Applicability::MachineApplicable
        );
    }

    #[test]
    fn edit_validation_rejects_invalid_boundaries_and_overlaps() {
        let unicode = "aλb";
        let invalid_boundary = Fix::replace(Span::from_size(2, 1), "x", None::<&str>);
        assert!(matches!(
            invalid_boundary.validate_against(unicode, None),
            Err(EditValidationError::NotCharBoundary { offset: 2 })
        ));

        let overlap = Fix::new(None::<AnnotatedString>, Confidence::High)
            .with_edit(Edit::Delete {
                span: Span::new(0, 2),
                relative: false,
            })
            .with_edit(Edit::Replace {
                span: Span::new(1, 3),
                text: "x".into(),
                relative: false,
            });
        assert!(matches!(
            overlap.validate_against("abcd", None),
            Err(EditValidationError::OverlappingEdits { .. })
        ));
    }

    #[test]
    fn edit_validation_resolves_relative_spans() {
        let fix = Fix::rel_replace(Span::from_size(1, 2), "ok", None::<&str>);
        assert!(
            fix.validate_against("012345", Some(Span::from_size(2, 3)))
                .is_ok()
        );
        assert_eq!(
            fix.validate_against("012345", None),
            Err(EditValidationError::MissingPrimarySpan)
        );
    }

    #[test]
    fn validated_fix_can_be_applied_atomically() {
        let fix = Fix::new(Some("rewrite"), Confidence::VeryHigh)
            .with_applicability(Applicability::MachineApplicable)
            .with_edit(Edit::Replace {
                span: Span::new(0, 3),
                text: "new".into(),
                relative: false,
            })
            .with_edit(Edit::Insert {
                at: 7,
                text: "!".into(),
                padding: (0, 0),
                relative: false,
            });
        assert!(fix.is_machine_applicable());
        assert_eq!(fix.apply_to("old text", None).unwrap(), "new tex!t");
    }

    #[test]
    fn source_qualified_fix_applies_atomically_across_files() {
        let fix = Fix::new(Some("rename symbol"), Confidence::VeryHigh)
            .with_applicability(Applicability::MachineApplicable)
            .with_edit_in(
                "a.dl",
                Edit::Replace {
                    span: Span::new(0, 3),
                    text: "new".into(),
                    relative: false,
                },
            )
            .with_edit_in(
                "b.dl",
                Edit::Replace {
                    span: Span::new(4, 7),
                    text: "new".into(),
                    relative: false,
                },
            );
        let sources = std::collections::BTreeMap::from([
            ("a.dl".to_owned(), "old def".to_owned()),
            ("b.dl".to_owned(), "use old".to_owned()),
        ]);
        let output = fix.apply_to_sources(&sources, None, None).unwrap();
        assert_eq!(output["a.dl"], "new def");
        assert_eq!(output["b.dl"], "use new");

        let incomplete = std::collections::BTreeMap::from([sources.into_iter().next().unwrap()]);
        assert!(matches!(
            fix.apply_to_sources(&incomplete, None, None),
            Err(EditValidationError::UnknownSource { .. })
        ));
        assert_eq!(fix.source_edits()[0].source(), Some("a.dl"));
        assert_eq!(fix.source_edits()[1].source(), Some("b.dl"));
    }

    #[test]
    fn builder_accepts_only_registered_codes_when_requested() {
        let capture = Arc::new(CaptureConsumer::default());
        let consumer: Arc<dyn Consumer> = capture;
        let registry = Arc::new(crate::code_registry::DiagnosticCodeRegistry::new());
        registry.register("E001").unwrap();
        let emitter = Emitter::with_registry(&consumer, &SpanConverter, registry);

        // A registered code validates.
        assert!(
            emitter
                .error(Span::new(0, 1), "message")
                .code("E001")
                .try_build()
                .is_ok()
        );
        // An unknown code fails validation at build time.
        assert_eq!(
            emitter
                .error(Span::new(0, 1), "message")
                .code("E002")
                .try_build()
                .err(),
            Some(DiagnosticBuildError::UnknownDiagnosticCode(
                "E002".to_owned()
            ))
        );
    }

    #[test]
    fn annotations_closure_adds_secondary_labels() {
        let capture = Arc::new(CaptureConsumer::default());
        let consumer: Arc<dyn Consumer> = capture.clone();
        let emitter = Emitter::new(&consumer, &SpanConverter);

        emitter
            .error(Span::from_size(0, 4), "type mismatch")
            .annotations(|labels| {
                labels
                    .warning_at(Span::from_size(4, 2), "left is `!i32`")
                    .error_at(Span::from_size(7, 2), "right is `!f32`")
            })
            .emit()
            .unwrap();

        let diagnostic = capture.0.lock().unwrap().take().unwrap();
        assert_eq!(diagnostic.labels().len(), 3);
        assert_eq!(diagnostic.labels()[1].level(), Level::Warning);
        assert_eq!(diagnostic.labels()[2].level(), Level::Error);
    }

    #[test]
    fn relative_annotation_without_primary_span_records_error() {
        let capture = Arc::new(CaptureConsumer::default());
        let consumer: Arc<dyn Consumer> = capture;
        let emitter = Emitter::new(&consumer, &SpanConverter);

        // Primary has no span (unspanned message), so a relative child cannot
        // resolve — this must record an error, not panic.
        let result = Diagnostic::message(Level::Error, "no span here");
        let mut builder = DiagnosticBuilder::new(result, &emitter);
        builder = builder.error_relative(Span::from_size(1, 2), "relative child");
        assert_eq!(
            builder.try_build().err(),
            Some(DiagnosticBuildError::MissingPrimarySpan)
        );
    }
}
