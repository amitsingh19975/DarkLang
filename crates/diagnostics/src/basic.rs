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
    pub(crate) source: Option<ImmutableStr>,
    pub(crate) span: Option<Span>,
    pub(crate) message: AnnotatedString,
    pub(crate) level: Level,
    pub(crate) is_primary: bool,
    pub(crate) group: Option<LabelGroupId>,
    pub(crate) relation: LabelRelation,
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
        }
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
        self.primary_label()
            .is_some_and(|label| matches!(label.level, Level::Error | Level::Fatal))
    }

    pub fn primary_label(&self) -> Option<&Label> {
        self.labels.iter().find(|label| label.is_primary)
    }

    pub fn labels(&self) -> &[Label] {
        &self.labels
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
        let mut label = Label::primary(span, message, level);
        label.source = span.and_then(|span| {
            self.0
                .lines
                .iter()
                .rev()
                .find(|line| line.span().contains(&span))
                .map(|line| line.filename.clone())
        });
        self.0.labels.push(label);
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

    /// Attach a code only when it is present in the supplied registry.
    pub fn registered_code(
        self,
        registry: &crate::code_registry::DiagnosticCodeRegistry,
        code: impl Into<String>,
    ) -> Result<Self, crate::code_registry::CodeRegistryError> {
        let code = code.into();
        registry.require(&code)?;
        Ok(self.code(code))
    }

    pub fn begin_annotation(self) -> AnnotationBuilder<'a, L> {
        AnnotationBuilder(self)
    }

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

    /// Start a group whose anchor is the primary label. Child annotations in
    /// the group describe related parts of the same source construct.
    pub fn begin_group(mut self) -> GroupAnnotationBuilder<'a, L> {
        let id = self.next_group_id();
        if let Some(primary) = self.0.labels.iter_mut().find(|label| label.is_primary) {
            primary.group = Some(id);
            primary.relation = LabelRelation::GroupAnchor;
        }
        GroupAnnotationBuilder { builder: self, id }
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

pub struct GroupAnnotationBuilder<'a, L> {
    builder: DiagnosticBuilder<'a, L>,
    id: LabelGroupId,
}

impl<'a, L> GroupAnnotationBuilder<'a, L> {
    fn resolve_relative_span(&self, span: Span) -> Span {
        let primary = self
            .builder
            .0
            .labels
            .iter()
            .find(|label| label.is_primary)
            .and_then(|label| label.span)
            .expect("primary label must have a span before adding relative group children");
        span.resolve_relative(primary.start())
    }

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

    pub fn child(mut self, loc: L, message: impl Into<AnnotatedString>, level: Level) -> Self {
        let span = self.builder.1.converter.convert(loc, &mut self.builder);
        self.push(span, message, level)
    }

    pub fn child_span(self, span: Span, message: impl Into<AnnotatedString>, level: Level) -> Self {
        self.push(Some(span), message, level)
    }

    pub fn child_rel_span(
        self,
        span: Span,
        message: impl Into<AnnotatedString>,
        level: Level,
    ) -> Self {
        let span = self.resolve_relative_span(span);
        self.push(Some(span), message, level)
    }

    pub fn error(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.child(loc, message, Level::Error)
    }

    pub fn warn(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.child(loc, message, Level::Warning)
    }

    pub fn warning(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.warn(loc, message)
    }

    pub fn note(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.child(loc, message, Level::Note)
    }

    pub fn help(self, loc: L, message: impl Into<AnnotatedString>) -> Self {
        self.child(loc, message, Level::Help)
    }

    pub fn error_span(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.child_span(span, message, Level::Error)
    }

    pub fn warn_span(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.child_span(span, message, Level::Warning)
    }

    pub fn note_span(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.child_span(span, message, Level::Note)
    }

    pub fn help_span(self, span: Span, message: impl Into<AnnotatedString>) -> Self {
        self.child_span(span, message, Level::Help)
    }

    pub fn end_group(self) -> DiagnosticBuilder<'a, L> {
        self.builder
    }
}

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
            .begin_group()
            .note(Span::from_size(8, 2), "first argument")
            .error(Span::from_size(12, 2), "unexpected argument")
            .end_group()
            .fixit(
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
        let emitter = Emitter::new(&consumer, &SpanConverter);
        let registry = crate::code_registry::DiagnosticCodeRegistry::new();
        registry.register("E001").unwrap();

        assert!(
            emitter
                .error(Span::new(0, 1), "message")
                .registered_code(&registry, "E001")
                .is_ok()
        );
        assert!(matches!(
            emitter
                .error(Span::new(0, 1), "message")
                .registered_code(&registry, "E002"),
            Err(crate::code_registry::CodeRegistryError::Unknown(_))
        ));
    }
}
