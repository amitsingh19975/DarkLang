//! Data model for Dark documentation: normalized Markdown blocks, exact source line maps,
//! structured callouts, intra-doc links, fenced code blocks, and unified function docs.

use std::ops::Range;
use std::sync::Arc;

use dark_lang_diagnostics::span::Span;

/// Maps byte offsets in a normalized [`DocBlock::raw_markdown`] string back to exact byte spans
/// in the original `.dk` source file (so diagnostics and LSP features land on the exact character
/// inside `///` or `//!` comments).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LineMap {
    entries: Vec<LineMapEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineMapEntry {
    /// Start byte offset in `raw_markdown`.
    pub md_start: usize,
    /// End byte offset in `raw_markdown` (excluding the trailing `\n`).
    pub md_end: usize,
    /// Corresponding content byte span in the original source file.
    pub source: Span,
}

impl LineMap {
    pub fn push(&mut self, md_start: usize, md_end: usize, source: Span) {
        self.entries.push(LineMapEntry {
            md_start,
            md_end,
            source,
        });
    }

    pub fn entries(&self) -> &[LineMapEntry] {
        &self.entries
    }

    /// Maps a byte range in `raw_markdown` back to the covering [`Span`] in the original file.
    pub fn source_span(&self, range: Range<usize>) -> Option<Span> {
        if self.entries.is_empty() {
            return None;
        }
        // Find the first entry whose line contains or follows `range.start`.
        let first_idx = self
            .entries
            .partition_point(|e| e.md_end < range.start)
            .min(self.entries.len() - 1);
        let first = self.entries[first_idx];
        let start_delta = range.start.saturating_sub(first.md_start).min(first.source.size());
        let src_start = first.source.start() + start_delta;

        let end_target = range.end.max(range.start);
        let last_idx = self
            .entries
            .partition_point(|e| e.md_end < end_target)
            .min(self.entries.len() - 1);
        let last = self.entries[last_idx];
        let end_delta = end_target.saturating_sub(last.md_start).min(last.source.size());
        let src_end = (last.source.start() + end_delta).max(src_start);

        Some(Span::new(src_start, src_end))
    }
}

/// Recognized GFM and semantic API callout kinds (`> [!KIND]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CalloutKind {
    Note,
    Tip,
    Important,
    Warning,
    Caution,
    Returns,
    Safety,
    Panics,
    Errors,
    Complexity,
}

impl CalloutKind {
    pub fn parse(tag: &str) -> Option<Self> {
        match tag.to_ascii_uppercase().as_str() {
            "NOTE" => Some(Self::Note),
            "TIP" => Some(Self::Tip),
            "IMPORTANT" => Some(Self::Important),
            "WARNING" => Some(Self::Warning),
            "CAUTION" => Some(Self::Caution),
            "RETURNS" => Some(Self::Returns),
            "SAFETY" => Some(Self::Safety),
            "PANICS" => Some(Self::Panics),
            "ERRORS" => Some(Self::Errors),
            "COMPLEXITY" => Some(Self::Complexity),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Note => "NOTE",
            Self::Tip => "TIP",
            Self::Important => "IMPORTANT",
            Self::Warning => "WARNING",
            Self::Caution => "CAUTION",
            Self::Returns => "RETURNS",
            Self::Safety => "SAFETY",
            Self::Panics => "PANICS",
            Self::Errors => "ERRORS",
            Self::Complexity => "COMPLEXITY",
        }
    }
}

/// A parsed `> [!KIND]` callout block inside a [`DocBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocCallout {
    pub kind: CalloutKind,
    pub body: String,
    pub span: Span,
}

/// An intra-doc link (`` [`target`] `` or `` [label][`target`] ``) inside a [`DocBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocLink {
    pub raw_target: String,
    pub label: Option<String>,
    pub span: Span,
}

/// Typed fence modifiers on a ```` ```dark ... ```` doctest block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FenceModifier {
    Check,
    Error(Option<String>),
    Panic(Option<String>),
    Exit(i32),
    Abort,
    Ignore,
    Setup,
}

/// A fenced code block extracted from a [`DocBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocCodeBlock {
    pub lang: String,
    pub modifiers: Vec<FenceModifier>,
    pub code: String,
    pub span: Span,
    pub line_map: LineMap,
}

/// Normalized documentation attached to a file, declaration, parameter, field, variant, or form item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocBlock {
    pub raw_markdown: String,
    pub line_map: LineMap,
    /// First paragraph (up to the first blank line, heading, callout, or code fence).
    pub summary: Option<String>,
    pub callouts: Vec<DocCallout>,
    pub links: Vec<DocLink>,
    pub code_blocks: Vec<DocCodeBlock>,
    /// Set by `@doc(hidden)`.
    pub hidden: bool,
    /// Set by `@doc(opaque)` — keeps the type documented while hiding its struct/union/enum body.
    pub opaque: bool,
    /// Source spans of the raw `///` / `//!` comments (or `@doc` attributes) contributing to this block.
    pub source_spans: Vec<Span>,
}

impl DocBlock {
    /// Returns the first callout of `kind`, if any.
    pub fn callout(&self, kind: CalloutKind) -> Option<&DocCallout> {
        self.callouts.iter().find(|c| c.kind == kind)
    }

    pub fn is_empty(&self) -> bool {
        self.raw_markdown.trim().is_empty() && !self.hidden && !self.opaque
    }
}

/// Complete documentation for a function declaration: item prose, per-parameter docs, return doc
/// (unified from inline `/// -> R` or `> [!RETURNS]`), and named tuple return field docs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnDoc {
    pub item: Option<Arc<DocBlock>>,
    pub params: Vec<Option<Arc<DocBlock>>>,
    pub return_doc: Option<Arc<DocBlock>>,
    pub return_field_docs: Vec<Option<Arc<DocBlock>>>,
    /// Present when both inline `/// -> R` and `> [!RETURNS]` were written on the same function.
    pub duplicate_return_doc: Option<(Span, Span)>,
}

/// Documentation diagnostics produced by [`super::extract::check_file_docs`],
/// [`super::links::check_file_links`], and [`super::facts::check_safety_docs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DocDiagnostic {
    DetachedDocComment {
        span: Span,
    },
    MisplacedInnerDoc {
        span: Span,
    },
    DuplicateReturnDoc {
        inline: Span,
        callout: Span,
    },
    InvalidDocAttr {
        span: Span,
        what: String,
    },
    BrokenDocLink {
        target: String,
        span: Span,
        suggestion: Option<String>,
    },
    MissingSafetyDoc {
        name: String,
        span: Span,
    },
}
