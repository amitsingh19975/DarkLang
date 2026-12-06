//! Compile-time `Token` and `TokenStream` / `TokenTree` evaluation, balanced generic lexing,
//! comment trivia preservation, and LSP semantic-token extraction.
//!
//! Supports both:
//! - Converting Dark [`CtCode`] fragments to `Slice(Token)` (`Code.tokens()`) and balanced
//!   [`CtTokenStream`] (`TokenStream.fromCode(code)` / `code.tokenStream()`), and
//! - Lexing arbitrary UTF-8 text (including embedded `fn.lang` `"""lang ... """` blocks) via
//!   [`lex_token_stream_with_base`] / [`lex_token_stream`], preserving exact `(file, byte_start,
//!   byte_len, line, col)` spans and comment trivia so tokens can travel straight to the LSP for
//!   semantic highlighting, hover, diagnostics, and autocomplete.

use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::fold::{Env, Folder, Stop};
use super::value::{
    CtCode, CtDelimiter, CtSemanticKind, CtSemanticModifier, CtSpacing, CtToken, CtTokenKind,
    CtTokenSpan, CtTokenStream, CtTokenTree, CtValue,
};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::ty::Type;

/// Lexes arbitrary UTF-8 source text at offset `0` (line `1`, col `1`) into a balanced [`CtTokenStream`].
pub fn lex_token_stream(src: &str) -> CtTokenStream {
    lex_token_stream_with_base(src, None, 0, 1, 1)
}

/// Lexes arbitrary UTF-8 source text starting at `(file, base_byte, base_line, base_col)` into a
/// balanced [`CtTokenStream`].
///
/// - Groups `(...)`, `[...]`, and `{...}` with exact group spans.
/// - Preserves `// ...` and `/* ... */` comments in `trivia` with exact spans for LSP syntax coloring.
/// - Distinguishes `.ident`, `.number`, `.string`, `.char`, `.punct` (with `.joint` / `.alone`), and `.comment`.
/// - Unmatched delimiters degrade gracefully to `.punct` rather than panicking.
pub fn lex_token_stream_with_base(
    src: &str,
    file: Option<FileId>,
    base_byte: u32,
    base_line: u32,
    base_col: u32,
) -> CtTokenStream {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = base_line.max(1);
    let mut col = base_col.max(1);

    struct Frame {
        delim: CtDelimiter,
        start_byte: u32,
        start_line: u32,
        start_col: u32,
        trees: Vec<CtTokenTree>,
        trivia: Vec<CtToken>,
    }

    let mut stack: Vec<Frame> = Vec::new();
    let mut current_trees: Vec<CtTokenTree> = Vec::new();
    let mut current_trivia: Vec<CtToken> = Vec::new();

    let advance_slice = |s: &str, line: &mut u32, col: &mut u32| {
        for ch in s.chars() {
            if ch == '\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
        }
    };

    let make_span = |start: usize, end: usize, tok_line: u32, tok_col: u32| CtTokenSpan::ByteRange {
        file,
        byte_start: base_byte + start as u32,
        byte_len: (end - start) as u32,
        line: tok_line,
        col: tok_col,
    };

    while i < len {
        let b = bytes[i];
        // Skip whitespace while tracking 1-based (line, col).
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        let tok_line = line;
        let tok_col = col;

        // Preserve `//` line comments in trivia for LSP coloring.
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            let text = &src[start..i];
            advance_slice(text, &mut line, &mut col);
            current_trivia.push(CtToken {
                kind: CtTokenKind::Comment,
                text: Arc::from(text),
                spacing: CtSpacing::Alone,
                span: make_span(start, i, tok_line, tok_col),
                semantic: Some(CtSemanticKind::Comment),
                modifier: None,
            });
            continue;
        }
        // Preserve `/* ... */` block comments in trivia for LSP coloring.
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            let text = &src[start..i];
            advance_slice(text, &mut line, &mut col);
            current_trivia.push(CtToken {
                kind: CtTokenKind::Comment,
                text: Arc::from(text),
                spacing: CtSpacing::Alone,
                span: make_span(start, i, tok_line, tok_col),
                semantic: Some(CtSemanticKind::Comment),
                modifier: None,
            });
            continue;
        }
        // Opening delimiters push a new group frame.
        if let Some(delim) = match b {
            b'(' => Some(CtDelimiter::Parenthesis),
            b'[' => Some(CtDelimiter::Bracket),
            b'{' => Some(CtDelimiter::Brace),
            _ => None,
        } {
            stack.push(Frame {
                delim,
                start_byte: base_byte + i as u32,
                start_line: tok_line,
                start_col: tok_col,
                trees: std::mem::take(&mut current_trees),
                trivia: std::mem::take(&mut current_trivia),
            });
            i += 1;
            col += 1;
            continue;
        }
        // Closing delimiters pop a matching group frame (or emit punct if unmatched).
        if let Some(close) = match b {
            b')' => Some(CtDelimiter::Parenthesis),
            b']' => Some(CtDelimiter::Bracket),
            b'}' => Some(CtDelimiter::Brace),
            _ => None,
        } {
            let close_end = base_byte + (i + 1) as u32;
            if let Some(pos) = stack.iter().rposition(|f| f.delim == close) {
                while stack.len() > pos + 1 {
                    let mut outer = stack.pop().expect("in bounds");
                    let span = CtTokenSpan::ByteRange {
                        file,
                        byte_start: outer.start_byte,
                        byte_len: close_end.saturating_sub(outer.start_byte),
                        line: outer.start_line,
                        col: outer.start_col,
                    };
                    let inner_stream = CtTokenStream {
                        trees: Arc::from(std::mem::take(&mut current_trees)),
                        trivia: Arc::from(std::mem::take(&mut current_trivia)),
                        span,
                    };
                    outer.trees.push(CtTokenTree::Group { delim: outer.delim, stream: inner_stream });
                    current_trees = outer.trees;
                    current_trivia = outer.trivia;
                }
                let mut outer = stack.pop().expect("matched");
                let span = CtTokenSpan::ByteRange {
                    file,
                    byte_start: outer.start_byte,
                    byte_len: close_end.saturating_sub(outer.start_byte),
                    line: outer.start_line,
                    col: outer.start_col,
                };
                let inner_stream = CtTokenStream {
                    trees: Arc::from(std::mem::take(&mut current_trees)),
                    trivia: Arc::from(std::mem::take(&mut current_trivia)),
                    span,
                };
                outer.trees.push(CtTokenTree::Group { delim: outer.delim, stream: inner_stream });
                current_trees = outer.trees;
                current_trivia = outer.trivia;
            } else {
                let s = &src[i..i + 1];
                current_trees.push(CtTokenTree::Punct(CtToken {
                    kind: CtTokenKind::Punct,
                    text: Arc::from(s),
                    spacing: CtSpacing::Alone,
                    span: make_span(i, i + 1, tok_line, tok_col),
                    semantic: None,
                    modifier: None,
                }));
            }
            i += 1;
            col += 1;
            continue;
        }
        // Quoted string / char / backtick literals (`"..."`, `'...'`, `` `...` ``).
        if matches!(b, b'"' | b'\'' | b'`') {
            let quote = b;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let text = &src[start..i];
            advance_slice(text, &mut line, &mut col);
            let inner = text.strip_prefix(quote as char).and_then(|s| s.strip_suffix(quote as char));
            let kind = if quote == b'\''
                && inner.is_some_and(|s| s.chars().count() == 1 || (s.starts_with('\\') && s.chars().count() == 2))
            {
                CtTokenKind::Char
            } else {
                CtTokenKind::String
            };
            current_trees.push(CtTokenTree::Literal(CtToken {
                kind,
                text: Arc::from(text),
                spacing: CtSpacing::Alone,
                span: make_span(start, i, tok_line, tok_col),
                semantic: None,
                modifier: None,
            }));
            continue;
        }
        // Numeric literals (integers, floats, hex/bin/oct, optional unit/type suffix like `10px`, `42i64`).
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')) {
                i += 2;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if bytes.get(i) == Some(&b'.') && bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    let save = i;
                    i += 1;
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    } else {
                        i = save;
                    }
                }
            }
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let text = &src[start..i];
            col += text.chars().count() as u32;
            current_trees.push(CtTokenTree::Literal(CtToken {
                kind: CtTokenKind::Number,
                text: Arc::from(text),
                spacing: CtSpacing::Alone,
                span: make_span(start, i, tok_line, tok_col),
                semantic: None,
                modifier: None,
            }));
            continue;
        }
        // Identifiers (ASCII or Unicode alphabetic, or `_`).
        let ch = src[i..].chars().next().expect("non-empty");
        if ch == '_' || ch.is_alphabetic() {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let c = src[i..].chars().next().expect("non-empty");
                if c == '_' || c.is_alphanumeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            let text = &src[start..i];
            col += text.chars().count() as u32;
            current_trees.push(CtTokenTree::Ident(CtToken {
                kind: CtTokenKind::Ident,
                text: Arc::from(text),
                spacing: CtSpacing::Alone,
                span: make_span(start, i, tok_line, tok_col),
                semantic: None,
                modifier: None,
            }));
            continue;
        }
        // Single punctuation character with `Joint` vs `Alone` spacing.
        let ch_len = ch.len_utf8();
        let next_i = i + ch_len;
        let is_joint = next_i < len && {
            let nb = bytes[next_i];
            let starts_comment = nb == b'/' && matches!(bytes.get(next_i + 1), Some(b'/' | b'*'));
            !starts_comment && is_non_delim_punct(nb)
        };
        let spacing = if is_joint { CtSpacing::Joint } else { CtSpacing::Alone };
        current_trees.push(CtTokenTree::Punct(CtToken {
            kind: CtTokenKind::Punct,
            text: Arc::from(&src[i..next_i]),
            spacing,
            span: make_span(i, next_i, tok_line, tok_col),
            semantic: None,
            modifier: None,
        }));
        i = next_i;
        col += 1;
    }

    // Flush any unclosed delimiter groups gracefully.
    let eof_byte = base_byte + len as u32;
    while let Some(mut outer) = stack.pop() {
        let span = CtTokenSpan::ByteRange {
            file,
            byte_start: outer.start_byte,
            byte_len: eof_byte.saturating_sub(outer.start_byte),
            line: outer.start_line,
            col: outer.start_col,
        };
        let inner_stream = CtTokenStream {
            trees: Arc::from(std::mem::take(&mut current_trees)),
            trivia: Arc::from(std::mem::take(&mut current_trivia)),
            span,
        };
        outer.trees.push(CtTokenTree::Group { delim: outer.delim, stream: inner_stream });
        current_trees = outer.trees;
        current_trivia = outer.trivia;
    }

    CtTokenStream {
        trees: Arc::from(current_trees),
        trivia: Arc::from(current_trivia),
        span: CtTokenSpan::ByteRange {
            file,
            byte_start: base_byte,
            byte_len: len as u32,
            line: base_line.max(1),
            col: base_col.max(1),
        },
    }
}

#[inline]
fn is_non_delim_punct(b: u8) -> bool {
    b.is_ascii_punctuation() && !matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'"' | b'\'' | b'`')
}

/// Renders a [`CtTokenStream`] back to clean UTF-8 source text.
pub fn render_token_stream(stream: &CtTokenStream) -> String {
    let mut out = String::new();
    write_token_stream(stream, &mut out);
    out
}

fn write_token_stream(stream: &CtTokenStream, out: &mut String) {
    let mut prev_joint = false;
    for (idx, tt) in stream.trees.iter().enumerate() {
        if idx > 0 && !prev_joint {
            out.push(' ');
        }
        match tt {
            CtTokenTree::Ident(tok) | CtTokenTree::Literal(tok) => {
                out.push_str(&tok.text);
                prev_joint = false;
            }
            CtTokenTree::Punct(tok) => {
                out.push_str(&tok.text);
                prev_joint = tok.spacing == CtSpacing::Joint;
            }
            CtTokenTree::Group { delim, stream: inner } => {
                let (open, close) = match delim {
                    CtDelimiter::Parenthesis => ("(", ")"),
                    CtDelimiter::Bracket => ("[", "]"),
                    CtDelimiter::Brace => ("{", "}"),
                    CtDelimiter::None => ("", ""),
                };
                out.push_str(open);
                if *delim == CtDelimiter::Brace && !inner.trees.is_empty() {
                    out.push(' ');
                    write_token_stream(inner, out);
                    out.push(' ');
                } else {
                    write_token_stream(inner, out);
                }
                out.push_str(close);
                prev_joint = false;
            }
        }
    }
}

/// Flattens every leaf token (including nested groups and comment trivia) in source order.
pub fn collect_all_tokens(stream: &CtTokenStream) -> Vec<CtToken> {
    fn go(stream: &CtTokenStream, out: &mut Vec<CtToken>) {
        out.extend(stream.trivia.iter().cloned());
        for tt in stream.trees.iter() {
            match tt {
                CtTokenTree::Ident(t) | CtTokenTree::Punct(t) | CtTokenTree::Literal(t) => {
                    out.push(t.clone());
                }
                CtTokenTree::Group { stream: inner, .. } => go(inner, out),
            }
        }
    }
    let mut out = Vec::new();
    go(stream, &mut out);
    out.sort_by_key(|t| match t.span {
        CtTokenSpan::ByteRange { byte_start, .. } => (0u8, byte_start),
        CtTokenSpan::FileToken { index, .. } => (1u8, index.value() as u32),
        CtTokenSpan::FileRange { start, .. } => (1u8, start.value() as u32),
        CtTokenSpan::Synthetic => (2u8, 0),
    });
    out
}

/// Default semantic role for a lexical [`CtTokenKind`] when no explicit `.withSemantic(...)` was set.
#[inline]
pub fn default_semantic_for_kind(kind: CtTokenKind) -> Option<CtSemanticKind> {
    match kind {
        CtTokenKind::Comment => Some(CtSemanticKind::Comment),
        CtTokenKind::Keyword => Some(CtSemanticKind::Keyword),
        CtTokenKind::Number => Some(CtSemanticKind::Number),
        CtTokenKind::String | CtTokenKind::Char => Some(CtSemanticKind::String),
        CtTokenKind::Punct => Some(CtSemanticKind::Operator),
        CtTokenKind::Ident | CtTokenKind::Delim | CtTokenKind::Whitespace | CtTokenKind::Other => None,
    }
}

impl<'a> Folder<'a> {
    /// Converts a Dark lexed token `(file, index)` into a rich [`CtToken`].
    fn dark_token(&self, file: FileId, index: TokenIndex) -> CtToken {
        let tokens = self.tokens(file);
        let tok_kind = tokens.get_kind(index);
        let txt = tokens.get_token_text(index);
        let kind = match tok_kind {
            Tok::Identifier | Tok::RawIdentifier => CtTokenKind::Ident,
            Tok::TrueLiteral | Tok::FalseLiteral => CtTokenKind::Keyword,
            Tok::IntLiteral | Tok::RealLiteral => CtTokenKind::Number,
            Tok::StringLiteral | Tok::FormatText => CtTokenKind::String,
            Tok::CharLiteral => CtTokenKind::Char,
            Tok::LParen
            | Tok::RParen
            | Tok::LBracket
            | Tok::RBracket
            | Tok::LBrace
            | Tok::RBrace => CtTokenKind::Delim,
            k if is_punct_tok(k) => CtTokenKind::Punct,
            _ => CtTokenKind::Other,
        };
        CtToken {
            kind,
            text: Arc::from(txt.as_ref()),
            spacing: CtSpacing::Alone,
            span: CtTokenSpan::FileToken { file, index },
            semantic: None,
            modifier: None,
        }
    }

    /// Evaluates `Code.tokens()` returning `Slice(Token)`.
    pub(crate) fn eval_code_tokens(&self, code: &CtCode) -> CtValue {
        let (file, node) = match code {
            CtCode::Empty => return CtValue::Array(Box::new([])),
            CtCode::Node { file, node } => (*file, *node),
            CtCode::Quote { file, body, .. } => (*file, *body),
        };
        let tree = self.tree(file);
        let tokens = self.tokens(file);
        let span = tree.span(node);
        let start = span.start_index().value();
        let end = span.end_index().value();
        let mut out = Vec::with_capacity((end - start + 1).max(0) as usize);
        for idx in start..=end {
            let ti = TokenIndex::new(idx);
            let kind = tokens.get_kind(ti);
            if matches!(kind, Tok::FileStart | Tok::FileEnd) {
                continue;
            }
            out.push(CtValue::Token(Box::new(self.dark_token(file, ti))));
        }
        CtValue::Array(out.into_boxed_slice())
    }

    /// Converts a Dark [`CtCode`] fragment directly into a balanced [`CtTokenStream`].
    pub(crate) fn code_to_token_stream(&self, code: &CtCode) -> CtTokenStream {
        let (file, node) = match code {
            CtCode::Empty => return CtTokenStream::default(),
            CtCode::Node { file, node } => (*file, *node),
            CtCode::Quote { file, body, splices } => {
                if !splices.is_empty() {
                    let (rendered, _) =
                        crate::comptime::expansion::render_quote_expansion(self.s, *file, *body, splices);
                    return lex_token_stream(&rendered);
                }
                (*file, *body)
            }
        };
        let tree = self.tree(file);
        let tokens = self.tokens(file);
        let span = tree.span(node);
        let start = span.start_index().value();
        let end = span.end_index().value();

        let mut stack: Vec<(CtDelimiter, TokenIndex, Vec<CtTokenTree>)> = Vec::new();
        let mut current: Vec<CtTokenTree> = Vec::new();

        for idx in start..=end {
            let ti = TokenIndex::new(idx);
            let kind = tokens.get_kind(ti);
            if matches!(kind, Tok::FileStart | Tok::FileEnd) {
                continue;
            }
            match kind {
                Tok::LParen => stack.push((CtDelimiter::Parenthesis, ti, std::mem::take(&mut current))),
                Tok::LBracket => stack.push((CtDelimiter::Bracket, ti, std::mem::take(&mut current))),
                Tok::LBrace => stack.push((CtDelimiter::Brace, ti, std::mem::take(&mut current))),
                Tok::RParen | Tok::RBracket | Tok::RBrace => {
                    let close = match kind {
                        Tok::RParen => CtDelimiter::Parenthesis,
                        Tok::RBracket => CtDelimiter::Bracket,
                        _ => CtDelimiter::Brace,
                    };
                    if let Some(pos) = stack.iter().rposition(|(d, _, _)| *d == close) {
                        while stack.len() > pos + 1 {
                            let (inner_d, open_ti, mut outer) = stack.pop().expect("in bounds");
                            let inner_stream = CtTokenStream {
                                trees: Arc::from(std::mem::take(&mut current)),
                                trivia: Arc::from([]),
                                span: CtTokenSpan::FileToken { file, index: open_ti },
                            };
                            outer.push(CtTokenTree::Group { delim: inner_d, stream: inner_stream });
                            current = outer;
                        }
                        let (d, open_ti, mut outer) = stack.pop().expect("matched");
                        let inner_stream = CtTokenStream {
                            trees: Arc::from(std::mem::take(&mut current)),
                            trivia: Arc::from([]),
                            span: CtTokenSpan::FileToken { file, index: open_ti },
                        };
                        outer.push(CtTokenTree::Group { delim: d, stream: inner_stream });
                        current = outer;
                    } else {
                        current.push(CtTokenTree::Punct(self.dark_token(file, ti)));
                    }
                }
                Tok::Identifier | Tok::RawIdentifier | Tok::TrueLiteral | Tok::FalseLiteral => {
                    current.push(CtTokenTree::Ident(self.dark_token(file, ti)));
                }
                Tok::IntLiteral
                | Tok::RealLiteral
                | Tok::StringLiteral
                | Tok::CharLiteral
                | Tok::FormatText => {
                    current.push(CtTokenTree::Literal(self.dark_token(file, ti)));
                }
                _ => {
                    let txt = tokens.get_token_text(ti);
                    let chars: SmallVec<[char; 4]> = txt.chars().collect();
                    let next_glued = idx < end && {
                        let next_ti = TokenIndex::new(idx + 1);
                        let end_off = tokens.get_token_offset(ti) as usize + txt.len();
                        let next_off = tokens.get_token_offset(next_ti) as usize;
                        next_off == end_off && is_punct_tok(tokens.get_kind(next_ti))
                    };
                    let tok_off = tokens.get_token_offset(ti);
                    let tok_line = tokens.get_line_number_from_token_index(ti) as u32 + 1;
                    let tok_col = tokens.get_column_number(ti) as u32;
                    let mut byte_off = 0u32;
                    for (ci, ch) in chars.iter().enumerate() {
                        let mut buf = [0u8; 4];
                        let s = ch.encode_utf8(&mut buf);
                        let joint = ci + 1 < chars.len() || next_glued;
                        let sp = if joint { CtSpacing::Joint } else { CtSpacing::Alone };
                        current.push(CtTokenTree::Punct(CtToken {
                            kind: CtTokenKind::Punct,
                            text: Arc::from(s as &str),
                            spacing: sp,
                            span: CtTokenSpan::ByteRange {
                                file: Some(file),
                                byte_start: tok_off + byte_off,
                                byte_len: s.len() as u32,
                                line: tok_line,
                                col: tok_col + ci as u32,
                            },
                            semantic: None,
                            modifier: None,
                        }));
                        byte_off += s.len() as u32;
                    }
                }
            }
        }

        while let Some((d, open_ti, mut outer)) = stack.pop() {
            let inner_stream = CtTokenStream {
                trees: Arc::from(std::mem::take(&mut current)),
                trivia: Arc::from([]),
                span: CtTokenSpan::FileToken { file, index: open_ti },
            };
            outer.push(CtTokenTree::Group { delim: d, stream: inner_stream });
            current = outer;
        }
        CtTokenStream {
            trees: Arc::from(current),
            trivia: Arc::from([]),
            span: CtTokenSpan::FileToken { file, index: span.start_index() },
        }
    }

    /// Converts a [`CtTokenSpan`] into a [`CtValue`] (`Span` or `ByteSpan`).
    fn ct_value_of_token_span(&self, span: CtTokenSpan) -> CtValue {
        match span {
            CtTokenSpan::FileToken { file, index } => CtValue::Span { file, start: index, end: index },
            CtTokenSpan::FileRange { file, start, end } => CtValue::Span { file, start, end },
            CtTokenSpan::ByteRange { file, byte_start, byte_len, line, col } => {
                CtValue::ByteSpan { file, byte_start, byte_len, line, col }
            }
            CtTokenSpan::Synthetic => CtValue::ByteSpan {
                file: None,
                byte_start: 0,
                byte_len: 0,
                line: 1,
                col: 1,
            },
        }
    }

    /// Evaluates static methods on `core.syntax.Token` (`new`, `ident`, `keyword`, `punct`, `number`, `string`, `charLit`, `comment`).
    pub(crate) fn eval_token_type_method(
        &mut self,
        env: &Env,
        n: NodeId,
        ty: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let Some(tok_entity) = self.s.well_known.token_stream.token else {
            return Ok(None);
        };
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else {
            return Ok(None);
        };
        if *entity != tok_entity {
            return Ok(None);
        }
        let m = self.text(method_name);
        match (m, args) {
            ("new", &[a0, a1]) => {
                let kv = self.fold(env, a0)?;
                let tv = self.fold(env, a1)?;
                self.generic_stop(&[kv.clone(), tv.clone()])?;
                let kind = self.decode_token_kind(&kv).ok_or(Stop::Failed)?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Token.new`").map(Some);
                };
                Ok(Some(CtValue::Token(Box::new(CtToken {
                    kind,
                    text: Arc::from(text),
                    spacing: CtSpacing::Alone,
                    span: CtTokenSpan::Synthetic,
                    semantic: None,
                    modifier: None,
                }))))
            }
            ("new", &[a0, a1, a2]) => {
                let kv = self.fold(env, a0)?;
                let tv = self.fold(env, a1)?;
                let sv = self.fold(env, a2)?;
                self.generic_stop(&[kv.clone(), tv.clone(), sv.clone()])?;
                let kind = self.decode_token_kind(&kv).ok_or(Stop::Failed)?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Token.new`").map(Some);
                };
                let spacing = self.decode_spacing(&sv).ok_or(Stop::Failed)?;
                Ok(Some(CtValue::Token(Box::new(CtToken {
                    kind,
                    text: Arc::from(text),
                    spacing,
                    span: CtTokenSpan::Synthetic,
                    semantic: None,
                    modifier: None,
                }))))
            }
            ("ident" | "keyword" | "number" | "string" | "charLit" | "comment", &[a0]) => {
                let tv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&tv))?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Token` constructor").map(Some);
                };
                let kind = match m {
                    "ident" => CtTokenKind::Ident,
                    "keyword" => CtTokenKind::Keyword,
                    "number" => CtTokenKind::Number,
                    "string" => CtTokenKind::String,
                    "charLit" => CtTokenKind::Char,
                    _ => CtTokenKind::Comment,
                };
                Ok(Some(CtValue::Token(Box::new(CtToken {
                    kind,
                    text: Arc::from(text),
                    spacing: CtSpacing::Alone,
                    span: CtTokenSpan::Synthetic,
                    semantic: if kind == CtTokenKind::Comment { Some(CtSemanticKind::Comment) } else { None },
                    modifier: None,
                }))))
            }
            ("punct", &[a0]) => {
                let tv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&tv))?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Token.punct`").map(Some);
                };
                Ok(Some(CtValue::Token(Box::new(CtToken {
                    kind: CtTokenKind::Punct,
                    text: Arc::from(text),
                    spacing: CtSpacing::Alone,
                    span: CtTokenSpan::Synthetic,
                    semantic: None,
                    modifier: None,
                }))))
            }
            ("punct", &[a0, a1]) => {
                let tv = self.fold(env, a0)?;
                let sv = self.fold(env, a1)?;
                self.generic_stop(&[tv.clone(), sv.clone()])?;
                let Some(text) = tv.text() else {
                    return self.bad(env, n, "a `str` for `Token.punct`").map(Some);
                };
                let spacing = self.decode_spacing(&sv).ok_or(Stop::Failed)?;
                Ok(Some(CtValue::Token(Box::new(CtToken {
                    kind: CtTokenKind::Punct,
                    text: Arc::from(text),
                    spacing,
                    span: CtTokenSpan::Synthetic,
                    semantic: None,
                    modifier: None,
                }))))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates methods on `CtValue::Token`.
    pub(crate) fn eval_token_method(
        &mut self,
        env: &Env,
        n: NodeId,
        tok: &CtToken,
        method_name: IdentifierId,
        args: &[CtValue],
    ) -> Result<Option<CtValue>, Stop> {
        let m = self.text(method_name);
        match (m, args) {
            ("text", []) => Ok(Some(CtValue::Bytes(Arc::from(tok.text.as_bytes())))),
            ("span", []) => Ok(Some(self.ct_value_of_token_span(tok.span))),
            ("kind", []) => self.syntax_enum_variant("TokenKind", token_kind_name(tok.kind), Vec::new()).map(Some),
            ("spacing", []) => self.syntax_enum_variant("Spacing", spacing_name(tok.spacing), Vec::new()).map(Some),
            ("isJoint", []) => Ok(Some(CtValue::Bool(tok.spacing == CtSpacing::Joint))),
            ("isAlone", []) => Ok(Some(CtValue::Bool(tok.spacing == CtSpacing::Alone))),
            ("isIdent", [v]) => Ok(Some(CtValue::Bool(
                tok.kind == CtTokenKind::Ident && v.text().as_deref() == Some(tok.text.as_ref()),
            ))),
            ("isKeyword", [v]) => Ok(Some(CtValue::Bool(
                tok.kind == CtTokenKind::Keyword && v.text().as_deref() == Some(tok.text.as_ref()),
            ))),
            ("isPunct", [v]) => Ok(Some(CtValue::Bool(
                tok.kind == CtTokenKind::Punct && v.text().as_deref() == Some(tok.text.as_ref()),
            ))),
            ("semantic", []) => match tok.semantic {
                Some(role) => {
                    let v = self.syntax_enum_variant("SemanticKind", semantic_kind_name(role), Vec::new())?;
                    Ok(Some(self.option_some_val(v)?))
                }
                None => Ok(Some(self.option_none_val()?)),
            },
            ("modifier", []) => match tok.modifier {
                Some(md) => {
                    let v = self.syntax_enum_variant("SemanticModifier", semantic_modifier_name(md), Vec::new())?;
                    Ok(Some(self.option_some_val(v)?))
                }
                None => Ok(Some(self.option_none_val()?)),
            },
            ("withSemantic", [role_v]) => {
                let Some(role) = self.decode_semantic_kind(role_v) else {
                    return self.bad(env, n, "a `SemanticKind` for `Token.withSemantic`").map(Some);
                };
                let mut next = tok.clone();
                next.semantic = Some(role);
                Ok(Some(CtValue::Token(Box::new(next))))
            }
            ("withModifier", [mod_v]) => {
                let Some(md) = self.decode_semantic_modifier(mod_v) else {
                    return self.bad(env, n, "a `SemanticModifier` for `Token.withModifier`").map(Some);
                };
                let mut next = tok.clone();
                next.modifier = Some(md);
                Ok(Some(CtValue::Token(Box::new(next))))
            }
            ("withSpan", [sp_v]) => {
                let mut next = tok.clone();
                next.span = match sp_v {
                    CtValue::Span { file, start, .. } => CtTokenSpan::FileToken { file: *file, index: *start },
                    CtValue::ByteSpan { file, byte_start, byte_len, line, col } => CtTokenSpan::ByteRange {
                        file: *file,
                        byte_start: *byte_start,
                        byte_len: *byte_len,
                        line: *line,
                        col: *col,
                    },
                    _ => return self.bad(env, n, "a `Span` for `Token.withSpan`").map(Some),
                };
                Ok(Some(CtValue::Token(Box::new(next))))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates static methods on `core.syntax.TokenStream` (`empty`, `lex`, `fromCode`, `fromTrees`).
    pub(crate) fn eval_token_stream_type_method(
        &mut self,
        env: &Env,
        n: NodeId,
        ty: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let Some(ts_entity) = self.s.well_known.token_stream.stream else {
            return Ok(None);
        };
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else {
            return Ok(None);
        };
        if *entity != ts_entity {
            return Ok(None);
        }
        match (self.text(method_name), args) {
            ("empty", []) => Ok(Some(CtValue::TokenStream(Box::default()))),
            ("lex", &[a0]) => {
                let v = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&v))?;
                let Some(src) = v.text() else {
                    return self.bad(env, n, "a `str` for `TokenStream.lex`").map(Some);
                };
                Ok(Some(CtValue::TokenStream(Box::new(lex_token_stream(&src)))))
            }
            ("fromCode", &[a0]) => {
                let v = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&v))?;
                let CtValue::Code(code) = v else {
                    return self.bad(env, n, "a `Code` for `TokenStream.fromCode`").map(Some);
                };
                Ok(Some(CtValue::TokenStream(Box::new(self.code_to_token_stream(&code)))))
            }
            ("fromTrees", &[a0]) => {
                let trees = self.eval_token_tree_list(env, n, a0)?;
                Ok(Some(CtValue::TokenStream(Box::new(CtTokenStream {
                    trees: Arc::from(trees),
                    trivia: Arc::from([]),
                    span: CtTokenSpan::Synthetic,
                }))))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates direct function calls to `@compiler(TokenStream.*)` / `@compiler(Token.new)` bindings.
    pub(crate) fn eval_token_stream_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let ts = &self.s.well_known.token_stream;
        if Some(f) == ts.empty && args.is_empty() {
            return Ok(Some(CtValue::TokenStream(Box::default())));
        }
        if Some(f) == ts.lex && args.len() == 1 {
            let v = self.fold(env, args[0])?;
            self.generic_stop(std::slice::from_ref(&v))?;
            let Some(src) = v.text() else {
                return self.bad(env, n, "a `str` for `TokenStream.lex`").map(Some);
            };
            return Ok(Some(CtValue::TokenStream(Box::new(lex_token_stream(&src)))));
        }
        if Some(f) == ts.from_code && args.len() == 1 {
            let v = self.fold(env, args[0])?;
            self.generic_stop(std::slice::from_ref(&v))?;
            let CtValue::Code(code) = v else {
                return self.bad(env, n, "a `Code` for `TokenStream.fromCode`").map(Some);
            };
            return Ok(Some(CtValue::TokenStream(Box::new(self.code_to_token_stream(&code)))));
        }
        if Some(f) == ts.from_trees && args.len() == 1 {
            let trees = self.eval_token_tree_list(env, n, args[0])?;
            return Ok(Some(CtValue::TokenStream(Box::new(CtTokenStream {
                trees: Arc::from(trees),
                trivia: Arc::from([]),
                span: CtTokenSpan::Synthetic,
            }))));
        }
        if Some(f) == ts.token_new && matches!(args.len(), 2 | 3) {
            let kv = self.fold(env, args[0])?;
            let tv = self.fold(env, args[1])?;
            let sv = if args.len() == 3 { Some(self.fold(env, args[2])?) } else { None };
            self.generic_stop(&[kv.clone(), tv.clone()])?;
            let kind = self.decode_token_kind(&kv).ok_or(Stop::Failed)?;
            let Some(text) = tv.text() else {
                return self.bad(env, n, "a `str` for `Token.new`").map(Some);
            };
            let spacing = match sv {
                Some(ref s) => self.decode_spacing(s).ok_or(Stop::Failed)?,
                None => CtSpacing::Alone,
            };
            return Ok(Some(CtValue::Token(Box::new(CtToken {
                kind,
                text: Arc::from(text),
                spacing,
                span: CtTokenSpan::Synthetic,
                semantic: None,
                modifier: None,
            }))));
        }
        Ok(None)
    }

    /// Evaluates instance methods on `CtValue::TokenStream`.
    pub(crate) fn eval_token_stream_method(
        &mut self,
        env: &Env,
        n: NodeId,
        stream: &CtTokenStream,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        match (self.text(method_name), args) {
            ("len", []) => Ok(Some(CtValue::Int(stream.trees.len() as i128))),
            ("isEmpty", []) => Ok(Some(CtValue::Bool(stream.trees.is_empty()))),
            ("text", []) => Ok(Some(CtValue::Bytes(Arc::from(render_token_stream(stream).as_bytes())))),
            ("span", []) => Ok(Some(self.ct_value_of_token_span(stream.span))),
            ("trees", []) => {
                let mut out = Vec::with_capacity(stream.trees.len());
                for tt in stream.trees.iter() {
                    out.push(self.token_tree_to_ct_value(tt)?);
                }
                Ok(Some(CtValue::Array(out.into_boxed_slice())))
            }
            ("at", &[a0]) => {
                let iv = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&iv))?;
                let CtValue::Int(idx) = iv else {
                    return self.bad(env, n, "an integer index for `TokenStream.at`").map(Some);
                };
                if idx >= 0 && (idx as usize) < stream.trees.len() {
                    let v = self.token_tree_to_ct_value(&stream.trees[idx as usize])?;
                    Ok(Some(self.option_some_val(v)?))
                } else {
                    Ok(Some(self.option_none_val()?))
                }
            }
            ("comments", []) => {
                let out: Box<[CtValue]> = stream
                    .trivia
                    .iter()
                    .map(|t| CtValue::Token(Box::new(t.clone())))
                    .collect();
                Ok(Some(CtValue::Array(out)))
            }
            ("allTokens", []) => {
                let out: Box<[CtValue]> = collect_all_tokens(stream)
                    .into_iter()
                    .map(|t| CtValue::Token(Box::new(t)))
                    .collect();
                Ok(Some(CtValue::Array(out)))
            }
            ("semanticTokens", []) => {
                let span_id = self.s.stores.identifiers().intern("span");
                let kind_id = self.s.stores.identifiers().intern("kind");
                let mod_id = self.s.stores.identifiers().intern("modifier");
                let mut out = Vec::new();
                for tok in collect_all_tokens(stream) {
                    let Some(role) = tok.semantic.or_else(|| default_semantic_for_kind(tok.kind)) else {
                        continue;
                    };
                    let kind_val = self.syntax_enum_variant("SemanticKind", semantic_kind_name(role), Vec::new())?;
                    let mod_val = match tok.modifier {
                        Some(md) => {
                            let mv = self.syntax_enum_variant(
                                "SemanticModifier",
                                semantic_modifier_name(md),
                                Vec::new(),
                            )?;
                            self.option_some_val(mv)?
                        }
                        None => self.option_none_val()?,
                    };
                    out.push(CtValue::Record(Box::new([
                        (span_id, self.ct_value_of_token_span(tok.span)),
                        (kind_id, kind_val),
                        (mod_id, mod_val),
                    ])));
                }
                Ok(Some(CtValue::Array(out.into_boxed_slice())))
            }
            ("push", &[a0]) => {
                let tt = self.eval_token_tree_arg(env, n, a0)?;
                let mut items = Vec::with_capacity(stream.trees.len() + 1);
                items.extend(stream.trees.iter().cloned());
                items.push(tt);
                Ok(Some(CtValue::TokenStream(Box::new(CtTokenStream {
                    trees: Arc::from(items),
                    trivia: stream.trivia.clone(),
                    span: stream.span,
                }))))
            }
            ("append", &[a0]) => {
                let v = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&v))?;
                let CtValue::TokenStream(other) = v else {
                    return self.bad(env, n, "a `TokenStream` for `TokenStream.append`").map(Some);
                };
                let mut items = Vec::with_capacity(stream.trees.len() + other.trees.len());
                items.extend(stream.trees.iter().cloned());
                items.extend(other.trees.iter().cloned());
                let mut trivia = Vec::with_capacity(stream.trivia.len() + other.trivia.len());
                trivia.extend(stream.trivia.iter().cloned());
                trivia.extend(other.trivia.iter().cloned());
                Ok(Some(CtValue::TokenStream(Box::new(CtTokenStream {
                    trees: Arc::from(items),
                    trivia: Arc::from(trivia),
                    span: stream.span,
                }))))
            }
            ("slice", &[a0, a1]) => {
                let lo_v = self.fold(env, a0)?;
                let hi_v = self.fold(env, a1)?;
                self.generic_stop(&[lo_v.clone(), hi_v.clone()])?;
                let (CtValue::Int(lo), CtValue::Int(hi)) = (lo_v, hi_v) else {
                    return self.bad(env, n, "integer bounds for `TokenStream.slice`").map(Some);
                };
                let len = stream.trees.len();
                let start = (lo.max(0) as usize).min(len);
                let end = (hi.max(0) as usize).min(len).max(start);
                Ok(Some(CtValue::TokenStream(Box::new(CtTokenStream {
                    trees: Arc::from(&stream.trees[start..end]),
                    trivia: Arc::from([]),
                    span: stream.span,
                }))))
            }
            _ => Ok(None),
        }
    }

    fn option_none_val(&self) -> Result<CtValue, Stop> {
        let Some(opt) = self.s.well_known.option else {
            return Err(Stop::Failed);
        };
        Ok(CtValue::Variant { ty: opt, index: 0 })
    }

    fn option_some_val(&self, inner: CtValue) -> Result<CtValue, Stop> {
        let Some(opt) = self.s.well_known.option else {
            return Err(Stop::Failed);
        };
        Ok(CtValue::VariantOf { ty: opt, index: 1, payload: Box::new([inner]) })
    }

    fn token_tree_to_ct_value(&self, tt: &CtTokenTree) -> Result<CtValue, Stop> {
        match tt {
            CtTokenTree::Group { delim, stream } => {
                let d_val = self.syntax_enum_variant("Delimiter", delimiter_name(*delim), Vec::new())?;
                self.syntax_enum_variant("TokenTree", "group", vec![d_val, CtValue::TokenStream(Box::new(stream.clone()))])
            }
            CtTokenTree::Ident(tok) => {
                self.syntax_enum_variant("TokenTree", "ident", vec![CtValue::Token(Box::new(tok.clone()))])
            }
            CtTokenTree::Punct(tok) => {
                self.syntax_enum_variant("TokenTree", "punct", vec![CtValue::Token(Box::new(tok.clone()))])
            }
            CtTokenTree::Literal(tok) => {
                self.syntax_enum_variant("TokenTree", "literal", vec![CtValue::Token(Box::new(tok.clone()))])
            }
        }
    }

    fn eval_token_tree_list(&mut self, env: &Env, n: NodeId, arg: NodeId) -> Result<Vec<CtTokenTree>, Stop> {
        let tree = self.tree(env.file);
        if tree.kind(arg) == K::Array {
            let elems: SmallVec<[NodeId; 8]> = tree.nodes(arg).collect();
            let mut out = Vec::with_capacity(elems.len());
            for elem in elems {
                out.push(self.eval_token_tree_arg(env, n, elem)?);
            }
            return Ok(out);
        }
        let v = self.fold(env, arg)?;
        self.generic_stop(std::slice::from_ref(&v))?;
        let CtValue::Array(items) = v else {
            return self.bad(env, n, "a `Slice(TokenTree)` for `TokenStream.fromTrees`");
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items.iter() {
            out.push(self.ct_value_to_token_tree(env, n, item)?);
        }
        Ok(out)
    }

    fn eval_token_tree_arg(&mut self, env: &Env, n: NodeId, arg: NodeId) -> Result<CtTokenTree, Stop> {
        let tree = self.tree(env.file);
        // Support shorthand `.ident(tok)`, `.punct(tok)`, `.literal(tok)`, `.group(.brace, body)`.
        if tree.kind(arg) == K::Call && tree.kind(tree.child(arg, 0)) == K::ImplicitMember {
            let callee = tree.child(arg, 0);
            let Some(tok) = tree
                .tokens(callee)
                .find(|&t| self.tokens(env.file).get_kind(t) == Tok::Identifier)
            else {
                return self.bad(env, n, "a `TokenTree` variant");
            };
            let variant_name = self.tokens(env.file).get_token_text(tok).to_owned();
            let call_args: SmallVec<[NodeId; 2]> = tree.nodes(arg).skip(1).collect();
            let mut vals = SmallVec::<[CtValue; 2]>::with_capacity(call_args.len());
            for a in call_args {
                vals.push(self.fold(env, a)?);
            }
            self.generic_stop(&vals)?;
            return self.decode_token_tree_variant(env, n, &variant_name, &vals);
        }
        let v = self.fold(env, arg)?;
        self.generic_stop(std::slice::from_ref(&v))?;
        self.ct_value_to_token_tree(env, n, &v)
    }

    fn ct_value_to_token_tree(&mut self, env: &Env, n: NodeId, val: &CtValue) -> Result<CtTokenTree, Stop> {
        let CtValue::VariantOf { ty, index, payload } = val else {
            return self.bad(env, n, "a `TokenTree`");
        };
        let crate::types::header::Header::Enum(h) = self.header(*ty)? else {
            return self.bad(env, n, "a `TokenTree`");
        };
        let Some(var) = h.variants.get(*index as usize) else {
            return self.bad(env, n, "a `TokenTree`");
        };
        let name = self.text(var.name).to_owned();
        self.decode_token_tree_variant(env, n, &name, payload)
    }

    fn decode_token_tree_variant(
        &mut self,
        env: &Env,
        n: NodeId,
        variant: &str,
        payload: &[CtValue],
    ) -> Result<CtTokenTree, Stop> {
        match (variant, payload) {
            ("ident", [CtValue::Token(tok)]) => Ok(CtTokenTree::Ident((**tok).clone())),
            ("punct", [CtValue::Token(tok)]) => Ok(CtTokenTree::Punct((**tok).clone())),
            ("literal", [CtValue::Token(tok)]) => Ok(CtTokenTree::Literal((**tok).clone())),
            ("group", [delim_v, CtValue::TokenStream(inner)]) => {
                let delim = self.decode_delimiter(delim_v).ok_or(Stop::Failed)?;
                Ok(CtTokenTree::Group { delim, stream: (**inner).clone() })
            }
            _ => self.bad(env, n, "a valid `TokenTree` variant"),
        }
    }

    fn decode_token_kind(&self, val: &CtValue) -> Option<CtTokenKind> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "ident" => Some(CtTokenKind::Ident),
                "keyword" => Some(CtTokenKind::Keyword),
                "number" => Some(CtTokenKind::Number),
                "string" => Some(CtTokenKind::String),
                "char" => Some(CtTokenKind::Char),
                "punct" => Some(CtTokenKind::Punct),
                "delim" => Some(CtTokenKind::Delim),
                "comment" => Some(CtTokenKind::Comment),
                "whitespace" => Some(CtTokenKind::Whitespace),
                "other" => Some(CtTokenKind::Other),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtTokenKind::Ident),
                1 => Some(CtTokenKind::Keyword),
                2 => Some(CtTokenKind::Number),
                3 => Some(CtTokenKind::String),
                4 => Some(CtTokenKind::Char),
                5 => Some(CtTokenKind::Punct),
                6 => Some(CtTokenKind::Delim),
                7 => Some(CtTokenKind::Comment),
                8 => Some(CtTokenKind::Whitespace),
                9 => Some(CtTokenKind::Other),
                _ => None,
            },
            _ => None,
        }
    }

    fn decode_semantic_kind(&self, val: &CtValue) -> Option<CtSemanticKind> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "comment" => Some(CtSemanticKind::Comment),
                "keyword" => Some(CtSemanticKind::Keyword),
                "namespace" => Some(CtSemanticKind::Namespace),
                "function" => Some(CtSemanticKind::Function),
                "variable" => Some(CtSemanticKind::Variable),
                "type" => Some(CtSemanticKind::Type),
                "label" => Some(CtSemanticKind::Label),
                "decorator" => Some(CtSemanticKind::Decorator),
                "number" => Some(CtSemanticKind::Number),
                "string" => Some(CtSemanticKind::String),
                "operator" => Some(CtSemanticKind::Operator),
                "macro" => Some(CtSemanticKind::Macro),
                "parameter" => Some(CtSemanticKind::Parameter),
                "property" => Some(CtSemanticKind::Property),
                "enumMember" => Some(CtSemanticKind::EnumMember),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtSemanticKind::Comment),
                1 => Some(CtSemanticKind::Keyword),
                2 => Some(CtSemanticKind::Namespace),
                3 => Some(CtSemanticKind::Function),
                4 => Some(CtSemanticKind::Variable),
                5 => Some(CtSemanticKind::Type),
                6 => Some(CtSemanticKind::Label),
                7 => Some(CtSemanticKind::Decorator),
                8 => Some(CtSemanticKind::Number),
                9 => Some(CtSemanticKind::String),
                10 => Some(CtSemanticKind::Operator),
                11 => Some(CtSemanticKind::Macro),
                12 => Some(CtSemanticKind::Parameter),
                13 => Some(CtSemanticKind::Property),
                14 => Some(CtSemanticKind::EnumMember),
                _ => None,
            },
            _ => None,
        }
    }

    fn decode_semantic_modifier(&self, val: &CtValue) -> Option<CtSemanticModifier> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "declaration" => Some(CtSemanticModifier::Declaration),
                "readonly" => Some(CtSemanticModifier::Readonly),
                "static" => Some(CtSemanticModifier::Static),
                "defaultLibrary" => Some(CtSemanticModifier::DefaultLibrary),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtSemanticModifier::Declaration),
                1 => Some(CtSemanticModifier::Readonly),
                2 => Some(CtSemanticModifier::Static),
                3 => Some(CtSemanticModifier::DefaultLibrary),
                _ => None,
            },
            _ => None,
        }
    }

    fn decode_spacing(&self, val: &CtValue) -> Option<CtSpacing> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "alone" => Some(CtSpacing::Alone),
                "joint" => Some(CtSpacing::Joint),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtSpacing::Alone),
                1 => Some(CtSpacing::Joint),
                _ => None,
            },
            _ => None,
        }
    }

    fn decode_delimiter(&self, val: &CtValue) -> Option<CtDelimiter> {
        match val {
            CtValue::Member(id) => match self.text(*id) {
                "parenthesis" => Some(CtDelimiter::Parenthesis),
                "bracket" => Some(CtDelimiter::Bracket),
                "brace" => Some(CtDelimiter::Brace),
                "none" => Some(CtDelimiter::None),
                _ => None,
            },
            CtValue::Variant { index, .. } => match index {
                0 => Some(CtDelimiter::Parenthesis),
                1 => Some(CtDelimiter::Bracket),
                2 => Some(CtDelimiter::Brace),
                3 => Some(CtDelimiter::None),
                _ => None,
            },
            _ => None,
        }
    }
}

#[inline]
fn token_kind_name(k: CtTokenKind) -> &'static str {
    match k {
        CtTokenKind::Ident => "ident",
        CtTokenKind::Keyword => "keyword",
        CtTokenKind::Number => "number",
        CtTokenKind::String => "string",
        CtTokenKind::Char => "char",
        CtTokenKind::Punct => "punct",
        CtTokenKind::Delim => "delim",
        CtTokenKind::Comment => "comment",
        CtTokenKind::Whitespace => "whitespace",
        CtTokenKind::Other => "other",
    }
}

#[inline]
fn semantic_kind_name(k: CtSemanticKind) -> &'static str {
    match k {
        CtSemanticKind::Comment => "comment",
        CtSemanticKind::Keyword => "keyword",
        CtSemanticKind::Namespace => "namespace",
        CtSemanticKind::Function => "function",
        CtSemanticKind::Variable => "variable",
        CtSemanticKind::Type => "type",
        CtSemanticKind::Label => "label",
        CtSemanticKind::Decorator => "decorator",
        CtSemanticKind::Number => "number",
        CtSemanticKind::String => "string",
        CtSemanticKind::Operator => "operator",
        CtSemanticKind::Macro => "macro",
        CtSemanticKind::Parameter => "parameter",
        CtSemanticKind::Property => "property",
        CtSemanticKind::EnumMember => "enumMember",
    }
}

#[inline]
fn semantic_modifier_name(m: CtSemanticModifier) -> &'static str {
    match m {
        CtSemanticModifier::Declaration => "declaration",
        CtSemanticModifier::Readonly => "readonly",
        CtSemanticModifier::Static => "static",
        CtSemanticModifier::DefaultLibrary => "defaultLibrary",
    }
}

#[inline]
fn spacing_name(s: CtSpacing) -> &'static str {
    match s {
        CtSpacing::Alone => "alone",
        CtSpacing::Joint => "joint",
    }
}

#[inline]
fn delimiter_name(d: CtDelimiter) -> &'static str {
    match d {
        CtDelimiter::Parenthesis => "parenthesis",
        CtDelimiter::Bracket => "bracket",
        CtDelimiter::Brace => "brace",
        CtDelimiter::None => "none",
    }
}

#[inline]
fn is_punct_tok(k: Tok) -> bool {
    matches!(
        k,
        Tok::Operator
            | Tok::Comma
            | Tok::Semi
            | Tok::Colon
            | Tok::ColonColon
            | Tok::Dot
            | Tok::Eq
            | Tok::At
            | Tok::Hash
            | Tok::Dollar
            | Tok::Backslash
    )
}
