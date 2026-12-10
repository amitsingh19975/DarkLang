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

use std::sync::{Arc, OnceLock};

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use smallvec::SmallVec;

use super::value::{
    CtCode, CtDelimiter, CtSemanticKind, CtSpacing, CtToken, CtTokenKind,
    CtTokenSpan, CtTokenStream, CtTokenText, CtTokenTree, CtTreeSeq, CtValue,
};
use crate::ids::FileId;
use crate::syntax::{NodeId, NodeKind as K, Tok};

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
                text: CtTokenText::from(text),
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
                text: CtTokenText::from(text),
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
                    let inner_stream = CtTokenStream::from_vecs(
                        std::mem::take(&mut current_trees),
                        std::mem::take(&mut current_trivia),
                        span,
                    );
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
                let inner_stream = CtTokenStream::from_vecs(
                    std::mem::take(&mut current_trees),
                    std::mem::take(&mut current_trivia),
                    span,
                );
                outer.trees.push(CtTokenTree::Group { delim: outer.delim, stream: inner_stream });
                current_trees = outer.trees;
                current_trivia = outer.trivia;
            } else {
                let s = &src[i..i + 1];
                current_trees.push(CtTokenTree::Punct(CtToken {
                    kind: CtTokenKind::Punct,
                    text: CtTokenText::from(s),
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
                text: CtTokenText::from(text),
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
                text: CtTokenText::from(text),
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
                text: CtTokenText::from(text),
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
            text: CtTokenText::from(&src[i..next_i]),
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
        let inner_stream = CtTokenStream::from_vecs(
            std::mem::take(&mut current_trees),
            std::mem::take(&mut current_trivia),
            span,
        );
        outer.trees.push(CtTokenTree::Group { delim: outer.delim, stream: inner_stream });
        current_trees = outer.trees;
        current_trivia = outer.trivia;
    }

    CtTokenStream::from_vecs(
        current_trees,
        current_trivia,
        CtTokenSpan::ByteRange {
            file,
            byte_start: base_byte,
            byte_len: len as u32,
            line: base_line.max(1),
            col: base_col.max(1),
        },
    )
}

#[inline]
fn is_non_delim_punct(b: u8) -> bool {
    b.is_ascii_punctuation() && !matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'"' | b'\'' | b'`')
}

/// Renders a [`CtTokenStream`] back to clean UTF-8 source text.
pub fn render_token_stream(stream: &CtTokenStream) -> String {
    let mut out = String::with_capacity(stream.len().saturating_mul(4).max(16));
    write_token_stream(stream, &mut out);
    out
}

pub(crate) fn write_token_stream(stream: &CtTokenStream, out: &mut String) {
    let mut idx = 0usize;
    let mut prev_joint = false;
    stream.for_each(&mut |tt| {
        if idx > 0 && !prev_joint {
            out.push(' ');
        }
        idx += 1;
        match tt {
            CtTokenTree::Ident(tok) | CtTokenTree::Literal(tok) => {
                out.push_str(tok.text.as_str());
                prev_joint = false;
            }
            CtTokenTree::Punct(tok) => {
                out.push_str(tok.text.as_str());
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
                if *delim == CtDelimiter::Brace && !inner.is_empty() {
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
    });
}

/// Source position summary of a [`CtTokenTree`] used to preserve newlines and exact adjacency
/// when rendering a [`CtTokenStream`] back into parseable Dark source (`TokenStream.toCode`).
#[derive(Clone, Copy)]
struct TreeLoc {
    file: Option<FileId>,
    start_line: u32,
    end_line: u32,
    start_byte: u32,
    end_byte: u32,
}

fn token_loc(s: &crate::session::Session, span: CtTokenSpan) -> Option<TreeLoc> {
    match span {
        CtTokenSpan::ByteRange { file, byte_start, byte_len, line, .. } => Some(TreeLoc {
            file,
            start_line: line,
            end_line: line,
            start_byte: byte_start,
            end_byte: byte_start.saturating_add(byte_len),
        }),
        CtTokenSpan::FileToken { file, index } => {
            let tokens = s.sources.lexed(file);
            let line = tokens.get_line_number_from_token_index(index) as u32 + 1;
            let start_byte = tokens.get_token_offset(index) as u32;
            let byte_len = tokens.get_token_text(index).len() as u32;
            Some(TreeLoc {
                file: Some(file),
                start_line: line,
                end_line: line,
                start_byte,
                end_byte: start_byte.saturating_add(byte_len),
            })
        }
        CtTokenSpan::FileRange { file, start, end } => {
            let tokens = s.sources.lexed(file);
            let start_line = tokens.get_line_number_from_token_index(start) as u32 + 1;
            let end_line = tokens.get_line_number_from_token_index(end) as u32 + 1;
            let start_byte = tokens.get_token_offset(start) as u32;
            let end_byte = tokens.get_token_offset(end) as u32 + tokens.get_token_text(end).len() as u32;
            Some(TreeLoc { file: Some(file), start_line, end_line, start_byte, end_byte })
        }
        CtTokenSpan::Synthetic => None,
    }
}

fn tree_loc(s: &crate::session::Session, tt: &CtTokenTree) -> Option<TreeLoc> {
    match tt {
        CtTokenTree::Ident(tok) | CtTokenTree::Punct(tok) | CtTokenTree::Literal(tok) => token_loc(s, tok.span),
        CtTokenTree::Group { stream, .. } => {
            let outer = token_loc(s, stream.span);
            let first = stream.first().and_then(|t| tree_loc(s, t));
            let last = stream.last().and_then(|t| tree_loc(s, t));
            match (outer, first, last) {
                (Some(mut o), Some(f), Some(l)) if o.file == f.file && o.file == l.file => {
                    o.start_line = o.start_line.min(f.start_line);
                    o.end_line = o.end_line.max(l.end_line);
                    o.end_byte = o.end_byte.max(l.end_byte);
                    Some(o)
                }
                (Some(o), _, _) => Some(o),
                (None, Some(f), Some(l)) if f.file == l.file => Some(TreeLoc {
                    file: f.file,
                    start_line: f.start_line,
                    end_line: l.end_line,
                    start_byte: f.start_byte,
                    end_byte: l.end_byte,
                }),
                _ => None,
            }
        }
    }
}

/// Renders a [`CtTokenStream`] into parseable Dark source for `TokenStream.toCode()`,
/// preserving multi-line statement newlines, original token adjacency, and Dark punctuation rules.
pub(crate) fn render_token_stream_for_code(s: &crate::session::Session, stream: &CtTokenStream) -> String {
    let mut out = String::with_capacity(stream.len().saturating_mul(4).max(16));
    write_token_stream_for_code(s, stream, &mut out);
    out
}

enum PrevSummary {
    Ident { control_kw: bool },
    Punct { joint: bool, glue_prefix: bool, dot: bool },
    Literal,
    Group,
}

fn summarize_prev(tt: &CtTokenTree) -> PrevSummary {
    match tt {
        CtTokenTree::Ident(tok) => {
            let control_kw = matches!(
                tok.text.as_str(),
                "if" | "else" | "while" | "for" | "match" | "return" | "in" | "is" | "fn" | "using" | "unsafe"
            );
            PrevSummary::Ident { control_kw }
        }
        CtTokenTree::Punct(tok) => {
            let s = tok.text.as_str();
            PrevSummary::Punct {
                joint: tok.spacing == CtSpacing::Joint,
                glue_prefix: matches!(s, "@" | "#" | "."),
                dot: s == ".",
            }
        }
        CtTokenTree::Literal(_) => PrevSummary::Literal,
        CtTokenTree::Group { .. } => PrevSummary::Group,
    }
}

fn write_token_stream_for_code(s: &crate::session::Session, stream: &CtTokenStream, out: &mut String) {
    let mut prev: Option<PrevSummary> = None;
    let mut prev_loc: Option<TreeLoc> = None;
    stream.for_each(&mut |tt| {
        let curr_loc = tree_loc(s, tt);
        if let Some(p) = prev.as_ref() {
            let sep = decide_separator(p, tt, prev_loc, curr_loc);
            out.push_str(sep);
        }
        match tt {
            CtTokenTree::Ident(tok) | CtTokenTree::Literal(tok) | CtTokenTree::Punct(tok) => {
                out.push_str(tok.text.as_str());
            }
            CtTokenTree::Group { delim, stream: inner } => {
                let (open, close) = match delim {
                    CtDelimiter::Parenthesis => ("(", ")"),
                    CtDelimiter::Bracket => ("[", "]"),
                    CtDelimiter::Brace => ("{", "}"),
                    CtDelimiter::None => ("", ""),
                };
                out.push_str(open);
                if *delim == CtDelimiter::Brace && !inner.is_empty() {
                    let multiline = inner
                        .first()
                        .and_then(|t| tree_loc(s, t))
                        .zip(inner.last().and_then(|t| tree_loc(s, t)))
                        .is_some_and(|(a, b)| a.file == b.file && b.end_line > a.start_line);
                    if multiline {
                        out.push('\n');
                        write_token_stream_for_code(s, inner, out);
                        out.push('\n');
                    } else {
                        out.push(' ');
                        write_token_stream_for_code(s, inner, out);
                        out.push(' ');
                    }
                } else {
                    write_token_stream_for_code(s, inner, out);
                }
                out.push_str(close);
            }
        }
        prev = Some(summarize_prev(tt));
        prev_loc = curr_loc;
    });
}

fn decide_separator(
    prev: &PrevSummary,
    curr: &CtTokenTree,
    prev_loc: Option<TreeLoc>,
    curr_loc: Option<TreeLoc>,
) -> &'static str {
    // 1. Explicit `Spacing::Joint` punctuation always glues to the next token.
    if let PrevSummary::Punct { joint: true, .. } = prev {
        return "";
    }
    // 2. Preserve source newlines and exact byte adjacency when both tokens share a source.
    if let (Some(p), Some(c)) = (prev_loc, curr_loc)
        && p.file == c.file
    {
        if c.start_line > p.end_line {
            return "\n";
        }
        if p.end_byte == c.start_byte {
            return "";
        }
    }
    // 3. Dark-specific gluing for synthetic tokens: `@attr`, `#code`, `a.b`, `p.*`, `a[i]`, `f(x)`.
    match (prev, curr) {
        (PrevSummary::Punct { glue_prefix: true, .. }, CtTokenTree::Ident(_)) => "",
        (PrevSummary::Punct { dot: true, .. }, CtTokenTree::Literal(_)) => "",
        (PrevSummary::Punct { dot: true, .. }, CtTokenTree::Punct(c)) if c.text.as_str() == "*" => "",
        (
            PrevSummary::Ident { .. } | PrevSummary::Group | PrevSummary::Literal,
            CtTokenTree::Punct(c),
        ) if c.text.as_str() == "." => "",
        (
            PrevSummary::Ident { .. } | PrevSummary::Group,
            CtTokenTree::Group { delim: CtDelimiter::Bracket, .. },
        ) => "",
        (
            PrevSummary::Ident { control_kw: false },
            CtTokenTree::Group { delim: CtDelimiter::Parenthesis, .. },
        ) => "",
        _ => " ",
    }
}

/// Flattens every leaf token (including nested groups and comment trivia) in source order.
pub fn collect_all_tokens(stream: &CtTokenStream) -> Vec<CtToken> {
    fn go(stream: &CtTokenStream, out: &mut Vec<CtToken>, has_trivia: &mut bool) {
        if !stream.trivia.is_empty() {
            *has_trivia = true;
            out.extend(stream.trivia.iter().cloned());
        }
        stream.for_each(&mut |tt| match tt {
            CtTokenTree::Ident(t) | CtTokenTree::Punct(t) | CtTokenTree::Literal(t) => {
                out.push(t.clone());
            }
            CtTokenTree::Group { stream: inner, .. } => go(inner, out, has_trivia),
        });
    }
    let mut out = Vec::with_capacity(stream.len());
    let mut has_trivia = false;
    go(stream, &mut out, &mut has_trivia);
    // Without comment trivia, `for_each` already visits every token in exact source order: skip the O(N log N) sort.
    if has_trivia {
        out.sort_by_key(|t| match t.span {
            CtTokenSpan::ByteRange { byte_start, .. } => (0u8, byte_start),
            CtTokenSpan::FileToken { index, .. } => (1u8, index.value() as u32),
            CtTokenSpan::FileRange { start, .. } => (1u8, start.value() as u32),
            CtTokenSpan::Synthetic => (2u8, 0),
        });
    }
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

/// Converts a Dark lexed token `(file, index)` into a rich [`CtToken`].
pub(crate) fn dark_token_in(s: &crate::session::Session, file: FileId, index: TokenIndex) -> CtToken {
    let tokens = s.sources.lexed(file);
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
        text: CtTokenText::from(txt.as_ref()),
        spacing: CtSpacing::Alone,
        span: CtTokenSpan::FileToken { file, index },
        semantic: None,
        modifier: None,
    }
}

/// Evaluates `Code.tokens()` returning `Slice(Token)` without requiring a `Folder`.
pub(crate) fn code_to_tokens_in(s: &crate::session::Session, code: &CtCode) -> CtValue {
    let (file, node) = match code {
        CtCode::Empty => return CtValue::Array(std::sync::Arc::from([])),
        CtCode::Node { file, node } => (*file, *node),
        CtCode::Quote { file, body, .. } => (*file, *body),
    };
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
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
        out.push(CtValue::Token(Box::new(dark_token_in(s, file, ti))));
    }
    CtValue::Array(out.into())
}

/// Converts a Dark [`CtCode`] fragment directly into a balanced [`CtTokenStream`].
pub(crate) fn code_to_token_stream_in(s: &crate::session::Session, code: &CtCode) -> CtTokenStream {
    let (file, node) = match code {
        CtCode::Empty => return CtTokenStream::default(),
        CtCode::Node { file, node } => (*file, *node),
        CtCode::Quote { file, body, splices } => {
            if !splices.is_empty() {
                let (rendered, _) =
                    crate::comptime::expansion::render_quote_expansion(s, *file, *body, splices);
                return lex_token_stream(&rendered);
            }
            (*file, *body)
        }
    };
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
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
                        let inner_stream = CtTokenStream::from_vecs(
                            std::mem::take(&mut current),
                            Vec::new(),
                            CtTokenSpan::FileToken { file, index: open_ti },
                        );
                        outer.push(CtTokenTree::Group { delim: inner_d, stream: inner_stream });
                        current = outer;
                    }
                    let (d, open_ti, mut outer) = stack.pop().expect("matched");
                    let inner_stream = CtTokenStream::from_vecs(
                        std::mem::take(&mut current),
                        Vec::new(),
                        CtTokenSpan::FileToken { file, index: open_ti },
                    );
                    outer.push(CtTokenTree::Group { delim: d, stream: inner_stream });
                    current = outer;
                } else {
                    current.push(CtTokenTree::Punct(dark_token_in(s, file, ti)));
                }
            }
            Tok::Identifier | Tok::RawIdentifier | Tok::TrueLiteral | Tok::FalseLiteral => {
                current.push(CtTokenTree::Ident(dark_token_in(s, file, ti)));
            }
            Tok::IntLiteral
            | Tok::RealLiteral
            | Tok::StringLiteral
            | Tok::CharLiteral
            | Tok::FormatText => {
                current.push(CtTokenTree::Literal(dark_token_in(s, file, ti)));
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
                    let ch_s = ch.encode_utf8(&mut buf);
                    let joint = ci + 1 < chars.len() || next_glued;
                    let sp = if joint { CtSpacing::Joint } else { CtSpacing::Alone };
                    current.push(CtTokenTree::Punct(CtToken {
                        kind: CtTokenKind::Punct,
                        text: CtTokenText::from(ch_s as &str),
                        spacing: sp,
                        span: CtTokenSpan::ByteRange {
                            file: Some(file),
                            byte_start: tok_off + byte_off,
                            byte_len: ch_s.len() as u32,
                            line: tok_line,
                            col: tok_col + ci as u32,
                        },
                        semantic: None,
                        modifier: None,
                    }));
                    byte_off += ch_s.len() as u32;
                }
            }
        }
    }

    while let Some((d, open_ti, mut outer)) = stack.pop() {
        let inner_stream = CtTokenStream::from_vecs(
            std::mem::take(&mut current),
            Vec::new(),
            CtTokenSpan::FileToken { file, index: open_ti },
        );
        outer.push(CtTokenTree::Group { delim: d, stream: inner_stream });
        current = outer;
    }
    CtTokenStream::from_vecs(
        current,
        Vec::new(),
        CtTokenSpan::FileToken { file, index: span.start_index() },
    )
}

/// Converts a [`CtTokenSpan`] into a [`CtValue`] (`Span` or `ByteSpan`).
pub(crate) fn ct_value_of_token_span(span: CtTokenSpan) -> CtValue {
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

/// Pre-compiled template for a `#tokens { ... }` quote site (`(FileId, NodeId)`), built once
/// from the file's already-lexed token buffer and cached session-wide in [`crate::vm::CtHandles`].
pub enum TokenQuoteTemplate {
    /// Unspliced `#tokens { ... }`: evaluates in O(1) to a single cached `TokenStream` handle.
    Static {
        stream: CtTokenStream,
        handle: OnceLock<i64>,
    },
    /// Spliced `#tokens { ... #insert(e) ... }`: joins pre-built static `CtTreeSeq` runs and dynamic splices.
    Dynamic {
        span: CtTokenSpan,
        parts: Box<[TokenTemplatePart]>,
    },
}

/// One element of a compiled [`TokenQuoteTemplate::Dynamic`].
pub enum TokenTemplatePart {
    /// Pre-built static slice of token trees (O(1) rope `append`).
    Static(CtTreeSeq),
    /// Dynamic splice `index` (from the `index`-th direct `K::Insert` child) with its call-site `span`.
    Splice { index: u32, span: CtTokenSpan },
    /// Delimited group containing at least one `#insert(...)` splice (groups without splices are folded into `Static`).
    Group {
        delim: CtDelimiter,
        span: CtTokenSpan,
        parts: Box<[TokenTemplatePart]>,
    },
}

/// Converts a single non-delimiter lexed token `ti` in `(file, tokens)` into one or more [`CtTokenTree`]s
/// (splitting multi-character punctuation with `Joint`/`Alone` spacing).
fn push_lexed_leaf_token(
    s: &crate::session::Session,
    file: FileId,
    tokens: &crate::syntax::lex::Tokens,
    ti: TokenIndex,
    idx: i32,
    end: i32,
    out: &mut Vec<CtTokenTree>,
) {
    match tokens.get_kind(ti) {
        Tok::FileStart | Tok::FileEnd => {}
        Tok::Identifier | Tok::RawIdentifier | Tok::TrueLiteral | Tok::FalseLiteral => {
            out.push(CtTokenTree::Ident(dark_token_in(s, file, ti)));
        }
        Tok::IntLiteral
        | Tok::RealLiteral
        | Tok::StringLiteral
        | Tok::CharLiteral
        | Tok::FormatText => {
            out.push(CtTokenTree::Literal(dark_token_in(s, file, ti)));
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
                let ch_s = ch.encode_utf8(&mut buf);
                let joint = ci + 1 < chars.len() || next_glued;
                let sp = if joint { CtSpacing::Joint } else { CtSpacing::Alone };
                out.push(CtTokenTree::Punct(CtToken {
                    kind: CtTokenKind::Punct,
                    text: CtTokenText::from(ch_s as &str),
                    spacing: sp,
                    span: CtTokenSpan::ByteRange {
                        file: Some(file),
                        byte_start: tok_off + byte_off,
                        byte_len: ch_s.len() as u32,
                        line: tok_line,
                        col: tok_col + ci as u32,
                    },
                    semantic: None,
                    modifier: None,
                }));
                byte_off += ch_s.len() as u32;
            }
        }
    }
}

/// Returns the cached pre-compiled [`TokenQuoteTemplate`] for `#tokens { ... }` node `(file, quote_node)`.
pub(crate) fn get_or_build_token_quote_template(
    s: &crate::session::Session,
    file: FileId,
    quote_node: NodeId,
) -> Arc<TokenQuoteTemplate> {
    let handles = s.vm.handles();
    if let Some(hit) = handles.cached_token_quote_template(file, quote_node) {
        return hit;
    }
    let tmpl = Arc::new(build_token_quote_template(s, file, quote_node));
    handles.cache_token_quote_template(file, quote_node, Arc::clone(&tmpl));
    tmpl
}

fn build_token_quote_template(
    s: &crate::session::Session,
    file: FileId,
    quote_node: NodeId,
) -> TokenQuoteTemplate {
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let node_span = tree.span(quote_node);
    let mut open_idx = node_span.start_index().value();
    let close_idx = node_span.end_index().value();
    while open_idx <= close_idx && tokens.get_kind(TokenIndex::new(open_idx)) != Tok::LBrace {
        open_idx += 1;
    }
    let inner_start = open_idx + 1;
    let inner_end = close_idx - 1;
    let outer_span = CtTokenSpan::FileRange {
        file,
        start: node_span.start_index(),
        end: node_span.end_index(),
    };

    let mut splice_spans: SmallVec<[(i32, i32); 4]> = SmallVec::new();
    for ins in tree.nodes(quote_node) {
        if tree.kind(ins) == K::Insert {
            let sp = tree.span(ins);
            splice_spans.push((sp.start_index().value(), sp.end_index().value()));
        }
    }

    if inner_start > inner_end {
        return TokenQuoteTemplate::Static {
            stream: CtTokenStream { seq: CtTreeSeq::Empty, trivia: super::value::empty_trivia(), span: outer_span },
            handle: OnceLock::new(),
        };
    }

    struct Frame {
        delim: CtDelimiter,
        open_ti: TokenIndex,
        has_splice: bool,
        parts: Vec<TokenTemplatePart>,
        pending: Vec<CtTokenTree>,
    }

    #[inline]
    fn flush(pending: &mut Vec<CtTokenTree>, parts: &mut Vec<TokenTemplatePart>) {
        if !pending.is_empty() {
            parts.push(TokenTemplatePart::Static(CtTreeSeq::from_vec(std::mem::take(pending))));
        }
    }

    let mut stack: Vec<Frame> = Vec::new();
    let mut root_has_splice = false;
    let mut root_parts: Vec<TokenTemplatePart> = Vec::new();
    let mut root_pending: Vec<CtTokenTree> = Vec::new();

    let mut splice_cursor = 0usize;
    let mut idx = inner_start;
    while idx <= inner_end {
        if splice_cursor < splice_spans.len() && idx == splice_spans[splice_cursor].0 {
            let sidx = splice_cursor as u32;
            let (start_s, end_s) = splice_spans[splice_cursor];
            let sspan = CtTokenSpan::FileToken { file, index: TokenIndex::new(start_s) };
            if let Some(top) = stack.last_mut() {
                flush(&mut top.pending, &mut top.parts);
                top.parts.push(TokenTemplatePart::Splice { index: sidx, span: sspan });
                top.has_splice = true;
            } else {
                flush(&mut root_pending, &mut root_parts);
                root_parts.push(TokenTemplatePart::Splice { index: sidx, span: sspan });
                root_has_splice = true;
            }
            idx = end_s + 1;
            splice_cursor += 1;
            continue;
        }
        let ti = TokenIndex::new(idx);
        let kind = tokens.get_kind(ti);
        match kind {
            Tok::LParen | Tok::LBracket | Tok::LBrace => {
                let delim = match kind {
                    Tok::LParen => CtDelimiter::Parenthesis,
                    Tok::LBracket => CtDelimiter::Bracket,
                    _ => CtDelimiter::Brace,
                };
                stack.push(Frame {
                    delim,
                    open_ti: ti,
                    has_splice: false,
                    parts: Vec::new(),
                    pending: Vec::new(),
                });
            }
            Tok::RParen | Tok::RBracket | Tok::RBrace => {
                let close = match kind {
                    Tok::RParen => CtDelimiter::Parenthesis,
                    Tok::RBracket => CtDelimiter::Bracket,
                    _ => CtDelimiter::Brace,
                };
                if let Some(pos) = stack.iter().rposition(|f| f.delim == close) {
                    while stack.len() > pos {
                        let mut frame = stack.pop().expect("in bounds");
                        let gspan = CtTokenSpan::FileToken { file, index: frame.open_ti };
                        if !frame.has_splice {
                            let inner_stream = CtTokenStream::from_vecs(frame.pending, Vec::new(), gspan);
                            let tt = CtTokenTree::Group { delim: frame.delim, stream: inner_stream };
                            if let Some(parent) = stack.last_mut() {
                                parent.pending.push(tt);
                            } else {
                                root_pending.push(tt);
                            }
                        } else {
                            flush(&mut frame.pending, &mut frame.parts);
                            let gpart = TokenTemplatePart::Group {
                                delim: frame.delim,
                                span: gspan,
                                parts: frame.parts.into_boxed_slice(),
                            };
                            if let Some(parent) = stack.last_mut() {
                                flush(&mut parent.pending, &mut parent.parts);
                                parent.parts.push(gpart);
                                parent.has_splice = true;
                            } else {
                                flush(&mut root_pending, &mut root_parts);
                                root_parts.push(gpart);
                                root_has_splice = true;
                            }
                        }
                    }
                } else {
                    let target = stack.last_mut().map(|f| &mut f.pending).unwrap_or(&mut root_pending);
                    target.push(CtTokenTree::Punct(dark_token_in(s, file, ti)));
                }
            }
            _ => {
                let target = stack.last_mut().map(|f| &mut f.pending).unwrap_or(&mut root_pending);
                push_lexed_leaf_token(s, file, tokens, ti, idx, inner_end, target);
            }
        }
        idx += 1;
    }

    // Flush any unclosed frames gracefully.
    while let Some(mut frame) = stack.pop() {
        let gspan = CtTokenSpan::FileToken { file, index: frame.open_ti };
        if !frame.has_splice {
            let inner_stream = CtTokenStream::from_vecs(frame.pending, Vec::new(), gspan);
            let tt = CtTokenTree::Group { delim: frame.delim, stream: inner_stream };
            if let Some(parent) = stack.last_mut() {
                parent.pending.push(tt);
            } else {
                root_pending.push(tt);
            }
        } else {
            flush(&mut frame.pending, &mut frame.parts);
            let gpart = TokenTemplatePart::Group {
                delim: frame.delim,
                span: gspan,
                parts: frame.parts.into_boxed_slice(),
            };
            if let Some(parent) = stack.last_mut() {
                flush(&mut parent.pending, &mut parent.parts);
                parent.parts.push(gpart);
                parent.has_splice = true;
            } else {
                flush(&mut root_pending, &mut root_parts);
                root_parts.push(gpart);
                root_has_splice = true;
            }
        }
    }

    if !root_has_splice {
        let stream = CtTokenStream::from_vecs(root_pending, Vec::new(), outer_span);
        TokenQuoteTemplate::Static { stream, handle: OnceLock::new() }
    } else {
        flush(&mut root_pending, &mut root_parts);
        TokenQuoteTemplate::Dynamic {
            span: outer_span,
            parts: root_parts.into_boxed_slice(),
        }
    }
}

/// Evaluates a slice of [`TokenTemplatePart`]s into a [`CtTreeSeq`], invoking `splice_fn` for each `#insert(...)`.
pub(crate) fn eval_token_quote_parts(
    parts: &[TokenTemplatePart],
    splice_fn: &mut impl FnMut(u32, CtTokenSpan, &mut CtTreeSeq) -> Result<(), String>,
) -> Result<CtTreeSeq, String> {
    let mut seq = CtTreeSeq::Empty;
    for part in parts {
        match part {
            TokenTemplatePart::Static(chunk) => {
                seq = seq.append(chunk);
            }
            TokenTemplatePart::Splice { index, span } => {
                splice_fn(*index, *span, &mut seq)?;
            }
            TokenTemplatePart::Group { delim, span, parts: inner } => {
                let inner_seq = eval_token_quote_parts(inner, splice_fn)?;
                let inner_stream = CtTokenStream {
                    seq: inner_seq,
                    trivia: super::value::empty_trivia(),
                    span: *span,
                };
                seq = seq.push(CtTokenTree::Group { delim: *delim, stream: inner_stream });
            }
        }
    }
    Ok(seq)
}

/// Pushes a single [`CtToken`] into a [`CtTreeSeq`] under its matching [`CtTokenTree`] variant,
/// inheriting `fallback_span` when the token has a [`CtTokenSpan::Synthetic`] span (preserving
/// template line boundaries for `TokenStream.toCode()`).
#[inline]
pub(crate) fn push_token_to_seq(seq: &mut CtTreeSeq, tok: &CtToken, fallback_span: CtTokenSpan) {
    let mut t = tok.clone();
    if matches!(t.span, CtTokenSpan::Synthetic) {
        t.span = fallback_span;
    }
    let tt = match t.kind {
        CtTokenKind::Ident | CtTokenKind::Keyword => CtTokenTree::Ident(t),
        CtTokenKind::Punct | CtTokenKind::Delim => CtTokenTree::Punct(t),
        _ => CtTokenTree::Literal(t),
    };
    *seq = seq.push(tt);
}

/// Appends a [`CtCode`] fragment's tokens into `seq` (using the session `fromCode` handle cache when unspliced).
pub(crate) fn append_code_to_seq(s: &crate::session::Session, seq: &mut CtTreeSeq, code: &CtCode) {
    let handles = s.vm.handles();
    match code {
        CtCode::Empty => {}
        CtCode::Node { file, node } => {
            if let Some(h) = handles.cached_code_token_stream(*file, *node)
                && let Some(CtValue::TokenStream(ts)) = handles.get_ref(h)
            {
                *seq = seq.append(&ts.seq);
                return;
            }
            let ts = code_to_token_stream_in(s, code);
            *seq = seq.append(&ts.seq);
            let id = handles.intern(CtValue::TokenStream(Box::new(ts)));
            handles.cache_code_token_stream(*file, *node, id);
        }
        CtCode::Quote { file, body, splices } if splices.is_empty() => {
            if let Some(h) = handles.cached_code_token_stream(*file, *body)
                && let Some(CtValue::TokenStream(ts)) = handles.get_ref(h)
            {
                *seq = seq.append(&ts.seq);
                return;
            }
            let ts = code_to_token_stream_in(s, code);
            *seq = seq.append(&ts.seq);
            let id = handles.intern(CtValue::TokenStream(Box::new(ts)));
            handles.cache_code_token_stream(*file, *body, id);
        }
        _ => {
            let ts = code_to_token_stream_in(s, code);
            *seq = seq.append(&ts.seq);
        }
    }
}

fn format_quoted_string_literal(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Appends any supported `#insert(expr)` value into `seq` inside `#tokens { ... }`.
pub(crate) fn append_ct_value_to_seq(
    s: &crate::session::Session,
    seq: &mut CtTreeSeq,
    val: &CtValue,
    splice_span: CtTokenSpan,
) -> Result<(), String> {
    match val {
        CtValue::TokenStream(ts) => {
            *seq = seq.append(&ts.seq);
            Ok(())
        }
        CtValue::Token(tok) => {
            push_token_to_seq(seq, tok, splice_span);
            Ok(())
        }
        CtValue::Code(code) => {
            append_code_to_seq(s, seq, code);
            Ok(())
        }
        CtValue::VariantOf { index, payload, .. } => {
            // `TokenTree` variant: 0=ident(Token), 1=punct(Token), 2=literal(Token), 3=group(Delimiter, TokenStream)
            let stamp = |t: &CtToken| {
                let mut out = t.clone();
                if matches!(out.span, CtTokenSpan::Synthetic) {
                    out.span = splice_span;
                }
                out
            };
            match (*index, payload.as_ref()) {
                (0, [CtValue::Token(t)]) => {
                    *seq = seq.push(CtTokenTree::Ident(stamp(t)));
                    Ok(())
                }
                (1, [CtValue::Token(t)]) => {
                    *seq = seq.push(CtTokenTree::Punct(stamp(t)));
                    Ok(())
                }
                (2, [CtValue::Token(t)]) => {
                    *seq = seq.push(CtTokenTree::Literal(stamp(t)));
                    Ok(())
                }
                (3, [CtValue::Variant { index: d, .. }, CtValue::TokenStream(ts)]) => {
                    let delim = match *d {
                        0 => CtDelimiter::Parenthesis,
                        1 => CtDelimiter::Bracket,
                        2 => CtDelimiter::Brace,
                        _ => CtDelimiter::None,
                    };
                    *seq = seq.push(CtTokenTree::Group { delim, stream: (**ts).clone() });
                    Ok(())
                }
                _ => Err("unsupported variant spliced into `#tokens { ... }`".into()),
            }
        }
        CtValue::Int(v) => {
            if *v < 0 {
                *seq = seq.push(CtTokenTree::Punct(CtToken {
                    kind: CtTokenKind::Punct,
                    text: CtTokenText::from("-"),
                    spacing: CtSpacing::Joint,
                    span: splice_span,
                    semantic: None,
                    modifier: None,
                }));
                let abs = v.unsigned_abs();
                *seq = seq.push(CtTokenTree::Literal(CtToken {
                    kind: CtTokenKind::Number,
                    text: CtTokenText::from(abs.to_string()),
                    spacing: CtSpacing::Alone,
                    span: splice_span,
                    semantic: None,
                    modifier: None,
                }));
            } else {
                *seq = seq.push(CtTokenTree::Literal(CtToken {
                    kind: CtTokenKind::Number,
                    text: CtTokenText::from(v.to_string()),
                    spacing: CtSpacing::Alone,
                    span: splice_span,
                    semantic: None,
                    modifier: None,
                }));
            }
            Ok(())
        }
        CtValue::Bool(b) => {
            *seq = seq.push(CtTokenTree::Ident(CtToken {
                kind: CtTokenKind::Keyword,
                text: CtTokenText::from(if *b { "true" } else { "false" }),
                spacing: CtSpacing::Alone,
                span: splice_span,
                semantic: None,
                modifier: None,
            }));
            Ok(())
        }
        CtValue::Float(bits) => {
            let f = f64::from_bits(*bits);
            let txt = format!("{f}");
            *seq = seq.push(CtTokenTree::Literal(CtToken {
                kind: CtTokenKind::Number,
                text: CtTokenText::from(txt),
                spacing: CtSpacing::Alone,
                span: splice_span,
                semantic: None,
                modifier: None,
            }));
            Ok(())
        }
        CtValue::Bytes(bs) => {
            let quoted = format_quoted_string_literal(bs);
            *seq = seq.push(CtTokenTree::Literal(CtToken {
                kind: CtTokenKind::String,
                text: CtTokenText::from(quoted),
                spacing: CtSpacing::Alone,
                span: splice_span,
                semantic: None,
                modifier: None,
            }));
            Ok(())
        }
        CtValue::Type(ty) => {
            let name = crate::types::display::name(s, *ty);
            let ts = lex_token_stream(&name);
            if ts.len() == 1
                && let Some(CtTokenTree::Ident(tok)) = ts.first()
            {
                let mut t = tok.clone();
                t.span = splice_span;
                *seq = seq.push(CtTokenTree::Ident(t));
            } else {
                *seq = seq.append(&ts.seq);
            }
            Ok(())
        }
        _ => Err("unsupported value spliced into `#tokens { ... }` (expected TokenStream, Token, TokenTree, Code, type, int, bool, float, or str)".into()),
    }
}
