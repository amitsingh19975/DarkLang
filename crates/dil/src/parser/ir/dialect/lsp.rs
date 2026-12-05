//! Optional LSP participation trait for dialects ([`DialectLsp`]).
//!
//! Uses plain DIL/Rust types so core and external dialects can contribute rich hover docs,
//! context-aware completions, signature help, inlay hints, code actions, and custom semantic
//! highlights without pulling LSP protocol crates into `dark-lang-dil`.

use dark_lang_diagnostics::span::Span;

use crate::parser::{
    cst::Cst,
    ir::{
        context::Context,
        ids::OpId,
        module::Module,
    },
};

/// Read-only view of the analyzed document passed to [`DialectLsp`] hooks.
pub struct LspContext<'a> {
    pub ctx: &'a Context,
    pub module: &'a Module,
    pub cst: &'a Cst,
    pub source: &'a str,
}

impl<'a> LspContext<'a> {
    /// Looks up a string or identifier attribute on `op` by key name.
    pub fn op_attr_str(&self, op: OpId, key: &str) -> Option<&'a str> {
        crate::parser::ir::mlir::ir_attr(self.ctx, self.module, op, key)?.as_str(self.module)
    }

    /// Returns `true` if `op` has an attribute entry named `key`.
    pub fn has_op_attr(&self, op: OpId, key: &str) -> bool {
        crate::parser::ir::mlir::ir_attr(self.ctx, self.module, op, key).is_some()
    }
}

/// Semantic kind of a dialect-supplied completion item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LspCompletionKind {
    Op,
    Keyword,
    Type,
    Attribute,
    Register,
    EnumMember,
    Snippet,
}

/// A completion item contributed by a dialect.
#[derive(Debug, Clone)]
pub struct LspCompletionItem {
    pub label: String,
    pub kind: LspCompletionKind,
    pub detail: Option<String>,
    pub documentation: Option<String>,
    pub insert_text: Option<String>,
    pub is_snippet: bool,
    pub filter_text: Option<String>,
}

impl LspCompletionItem {
    pub fn new(label: impl Into<String>, kind: LspCompletionKind) -> Self {
        Self {
            label: label.into(),
            kind,
            detail: None,
            documentation: None,
            insert_text: None,
            is_snippet: false,
            filter_text: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn with_doc(mut self, doc: impl Into<String>) -> Self {
        self.documentation = Some(doc.into());
        self
    }

    pub fn with_snippet(mut self, snippet: impl Into<String>) -> Self {
        self.insert_text = Some(snippet.into());
        self.is_snippet = true;
        self
    }
}

/// Signature help contributed by a dialect for custom-syntax operations.
#[derive(Debug, Clone)]
pub struct LspSignature {
    pub label: String,
    pub documentation: Option<String>,
    pub parameters: Vec<String>,
    pub active_parameter: Option<u32>,
}

/// Kind of a dialect-supplied inlay hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LspInlayKind {
    Type,
    Parameter,
}

/// An inline editor annotation positioned at a UTF-8 byte `offset`.
#[derive(Debug, Clone)]
pub struct LspInlayHint {
    pub offset: usize,
    pub label: String,
    pub kind: LspInlayKind,
    pub tooltip: Option<String>,
}

/// A single source text replacement over byte `span`.
#[derive(Debug, Clone)]
pub struct LspTextEdit {
    pub span: Span,
    pub new_text: String,
}

/// A code action / quick fix contributed by a dialect.
#[derive(Debug, Clone)]
pub struct LspCodeAction {
    pub title: String,
    pub edits: Vec<LspTextEdit>,
    pub is_preferred: bool,
}

/// Semantic token category for dialect-supplied highlights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LspTokenKind {
    Comment,
    Keyword,
    Namespace,
    Function,
    Variable,
    Type,
    Label,
    Decorator,
    Number,
    String,
    Operator,
    Macro,
    Parameter,
}

/// A highlighted byte span contributed by a dialect.
#[derive(Debug, Clone, Copy)]
pub struct LspSemanticToken {
    pub span: Span,
    pub kind: LspTokenKind,
}

/// Extension trait allowing any [`IrDialect`](super::dialect::IrDialect) to participate in
/// `dark-lsp` features. All methods have empty defaults so dialects only implement what they need.
pub trait DialectLsp: Send + Sync {
    /// Additional markdown documentation shown when hovering an op owned by this dialect.
    fn hover_op(&self, _lsp: &LspContext<'_>, _op: OpId, _op_name: &str) -> Option<String> {
        None
    }

    /// Markdown documentation shown when hovering a dialect type (`!dialect.name<...>`).
    fn hover_type(&self, _lsp: &LspContext<'_>, _type_name: &str) -> Option<String> {
        None
    }

    /// Context-aware completions contributed by this dialect at byte `offset`.
    /// `line_prefix` is the slice of the current line up to `offset`; `token` is the word/sigil
    /// currently being typed at the cursor.
    fn completions(
        &self,
        _lsp: &LspContext<'_>,
        _offset: usize,
        _line_prefix: &str,
        _token: &str,
        _out: &mut Vec<LspCompletionItem>,
    ) {
    }

    /// Signature help for custom-syntax ops owned by this dialect.
    fn signature_help(
        &self,
        _lsp: &LspContext<'_>,
        _offset: usize,
        _line_prefix: &str,
    ) -> Option<LspSignature> {
        None
    }

    /// Extra inlay hints for an op owned by this dialect.
    fn inlay_hints(
        &self,
        _lsp: &LspContext<'_>,
        _op: OpId,
        _op_name: &str,
        _out: &mut Vec<LspInlayHint>,
    ) {
    }

    /// Dialect-specific code actions for an op intersecting byte `range`.
    fn code_actions(
        &self,
        _lsp: &LspContext<'_>,
        _op: OpId,
        _op_name: &str,
        _range: Span,
        _out: &mut Vec<LspCodeAction>,
    ) {
    }

    /// Extra semantic tokens inside an op owned by this dialect.
    fn semantic_tokens(
        &self,
        _lsp: &LspContext<'_>,
        _op: OpId,
        _op_name: &str,
        _out: &mut Vec<LspSemanticToken>,
    ) {
    }
}

/// Strips an optional `%res = ` binding from `line_prefix` and returns `(op_name, rest_after_op)`.
/// Supports both custom syntax (`dialect.op ...`) and generic syntax (`"dialect.op"(...)`).
pub fn line_op_and_rest(line_prefix: &str) -> Option<(&str, &str)> {
    let trimmed = line_prefix.trim_start();
    let stmt = if trimmed.starts_with('%') {
        match trimmed.find('=') {
            Some(eq) => trimmed[eq + 1..].trim_start(),
            None => trimmed,
        }
    } else {
        trimmed
    };
    if let Some(quoted) = stmt.strip_prefix('"') {
        let end = quoted.find('"')?;
        let name = &quoted[..end];
        let rest = &quoted[end + 1..];
        return Some((name, rest));
    }
    let end = stmt
        .find(|c: char| c.is_whitespace() || matches!(c, '(' | '{' | '[' | '<'))
        .unwrap_or(stmt.len());
    let name = &stmt[..end];
    if name.is_empty() {
        None
    } else {
        Some((name, &stmt[end..]))
    }
}

/// Counts top-level commas in `s` (ignoring nested `(...)`, `[...]`, `{...}`, `<...>`).
pub fn active_comma_index(s: &str) -> u32 {
    let mut depth = 0i32;
    let mut commas = 0u32;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth = (depth - 1).max(0),
            ',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    commas
}

/// Pushes `(label, detail)` enum/keyword completion items matching `token` prefix.
pub fn push_matching_items(
    entries: &[(&str, &str)],
    kind: LspCompletionKind,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    for &(label, detail) in entries {
        if token.is_empty() || label.starts_with(token) {
            out.push(LspCompletionItem::new(label, kind).with_detail(detail));
        }
    }
}

/// Pushes `(label, snippet, detail)` snippet completion items matching `token` prefix.
pub fn push_matching_snippets(
    entries: &[(&str, &str, &str)],
    kind: LspCompletionKind,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    for &(label, snippet, detail) in entries {
        if token.is_empty() || label.starts_with(token) {
            out.push(
                LspCompletionItem::new(label, kind)
                    .with_detail(detail)
                    .with_snippet(snippet),
            );
        }
    }
}
