//! Single Jai-style generated code-expansion file (`ExpansionFile`).
//!
//! Every compile-time `Code` expansion (`assert`, `debugAssert`, user `Code` macros, `#insert(...)`)
//! is appended deterministically to one unified expansion buffer (default `.dark/expansions.dk`),
//! giving:
//! - Readable, jump-to-able source locations (`expansions.dk:line:col`) for compiler errors,
//! - Exact per-node `ExpansionRange` spans on `core::Body` nodes, and
//! - `loc(callsite(".dark/expansions.dk":line:col to ... at <caller>))` debug locations on DIL IR ops,
//! all without re-lexing or re-parsing on the hot path.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};

use dark_lang_diagnostics::basic::DiagnosticBuilderContext;
use dark_lang_diagnostics::converter::LocationConverter;
use dark_lang_diagnostics::location::Location;
use dark_lang_diagnostics::span::Span as DiagSpan;

use super::value::{CtCode, CtValue};
use crate::ids::{FileId, TypeId};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K};

/// Default path for the generated single code-expansion file.
pub const DEFAULT_EXPANSION_PATH: &str = ".dark/expansions.dk";

/// Compact 1-based `(line, col) to (end_line, end_col)` span inside the single expansion file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpansionRange {
    pub line: u32,
    pub col: u32,
    pub end_line: u32,
    pub end_col: u32,
}

/// Full location of one expanded `Code` block inside [`ExpansionFile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpansionLoc {
    /// 0-based index into [`ExpansionFile::entries`].
    pub id: u32,
    /// 1-based starting line in the expansion file.
    pub start_line: u32,
    /// 1-based starting column in the expansion file.
    pub start_col: u32,
    /// 1-based ending line in the expansion file.
    pub end_line: u32,
    /// 1-based ending column (exclusive) in the expansion file.
    pub end_col: u32,
    /// Starting byte offset of the expanded code inside [`ExpansionFile::text`].
    pub byte_start: u32,
    /// Ending byte offset of the expanded code inside [`ExpansionFile::text`].
    pub byte_end: u32,
}

impl ExpansionLoc {
    #[inline]
    pub const fn as_range(self) -> ExpansionRange {
        ExpansionRange {
            line: self.start_line,
            col: self.start_col,
            end_line: self.end_line,
            end_col: self.end_col,
        }
    }
}

/// Metadata for a single appended expansion in [`ExpansionFile`].
#[derive(Clone, Debug)]
pub struct ExpansionEntry {
    pub loc: ExpansionLoc,
    pub macro_name: String,
    pub caller_file: FileId,
    pub caller_line: u32,
    pub caller_col: u32,
}

/// Lightweight offset map from a `#code { ... }` template's byte offsets in its defining file
/// to the corresponding byte offsets in its rendered expanded text.
///
/// Typically holds 0-4 splice entries (~64 bytes) and maps any CST node inside the quote to its
/// exact byte range in the expansion file in O(k) with zero reparsing.
#[derive(Clone, Debug, Default)]
pub struct SpliceSpanMap {
    /// Starting byte offset in `quote_file` of the rendered slice.
    pub orig_start: u32,
    /// Ending byte offset in `quote_file` of the rendered slice.
    pub orig_end: u32,
    /// Sorted splice replacements: `(orig_start, orig_end, new_start, new_end)`.
    pub splices: Box<[(u32, u32, u32, u32)]>,
}

impl SpliceSpanMap {
    /// Maps an original byte span `(s, e)` in `quote_file` to its relative byte span `(ns, ne)`
    /// inside the rendered expansion string (clamped to `0..=rendered_len`).
    #[inline]
    pub fn map_span(&self, orig_s: u32, orig_e: u32, rendered_len: u32) -> (u32, u32) {
        // Exact splice hit (e.g. error directly on `#insert(cond)`).
        for &(os, oe, ns, ne) in self.splices.iter() {
            if orig_s == os && orig_e == oe {
                return (ns.min(rendered_len), ne.min(rendered_len));
            }
        }
        let map_point = |pos: u32, is_end: bool| -> u32 {
            if pos <= self.orig_start {
                return 0;
            }
            if pos >= self.orig_end {
                return rendered_len;
            }
            let mut delta: i64 = -(self.orig_start as i64);
            for &(os, oe, ns, ne) in self.splices.iter() {
                if pos < os {
                    break;
                }
                if pos <= oe {
                    return if is_end { ne } else { ns };
                }
                delta += (ne as i64 - ns as i64) - (oe as i64 - os as i64);
            }
            ((pos as i64 + delta).clamp(0, rendered_len as i64)) as u32
        };
        let ns = map_point(orig_s, false);
        let ne = map_point(orig_e, true).max(ns);
        (ns, ne)
    }
}

/// Single Jai-style generated file holding all compile-time `Code` expansions for a session.
pub struct ExpansionFile {
    path: String,
    text: String,
    next_line: u32,
    /// Byte offset of each 0-based line start inside `text`.
    line_starts: Vec<u32>,
    entries: Vec<ExpansionEntry>,
}

impl Default for ExpansionFile {
    fn default() -> Self {
        Self::new(DEFAULT_EXPANSION_PATH)
    }
}

impl ExpansionFile {
    pub fn new(path: impl Into<String>) -> Self {
        ExpansionFile {
            path: path.into(),
            text: String::new(),
            next_line: 1,
            line_starts: vec![0],
            entries: Vec::new(),
        }
    }

    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn set_path(&mut self, path: impl Into<String>) {
        self.path = path.into();
    }

    #[inline]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[inline]
    pub fn entries(&self) -> &[ExpansionEntry] {
        &self.entries
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Appends one rendered expansion to the single expansion file and returns its exact [`ExpansionLoc`].
    pub fn append(
        &mut self,
        macro_name: &str,
        caller_file: FileId,
        caller_file_name: &str,
        caller_line: u32,
        caller_col: u32,
        rendered: &str,
    ) -> ExpansionLoc {
        if self.text.is_empty() {
            self.push_str(
                "// Auto-generated by the Dark compiler — compile-time `Code` expansions.\n\
                 // Compiler diagnostics and DIL IR locations point directly into this file.\n\n",
            );
        }
        let id = self.entries.len() as u32;
        let header = format!(
            "// === expansion #{}: {} (from {}:{}:{}) ===\n",
            id + 1,
            macro_name,
            caller_file_name,
            caller_line,
            caller_col
        );
        self.push_str(&header);

        let byte_start = self.text.len() as u32;
        let start_line = self.next_line;
        let start_col = 1;
        let trimmed = rendered.trim_end_matches('\n');
        self.push_str(trimmed);
        let byte_end = self.text.len() as u32;
        let (end_line, end_col) = self.line_col(byte_end);
        self.push_str("\n\n");

        let loc = ExpansionLoc {
            id,
            start_line,
            start_col,
            end_line,
            end_col,
            byte_start,
            byte_end,
        };
        self.entries.push(ExpansionEntry {
            loc,
            macro_name: macro_name.to_owned(),
            caller_file,
            caller_line,
            caller_col,
        });
        loc
    }

    fn push_str(&mut self, s: &str) {
        let base = self.text.len() as u32;
        self.text.push_str(s);
        for (i, b) in s.bytes().enumerate() {
            if b == b'\n' {
                self.next_line += 1;
                self.line_starts.push(base + i as u32 + 1);
            }
        }
    }

    /// Converts a byte offset in `self.text` into 1-based `(line, col)` in O(log L).
    #[inline]
    pub fn line_col(&self, byte_offset: u32) -> (u32, u32) {
        let clamped = byte_offset.min(self.text.len() as u32);
        let idx = match self.line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[idx];
        let col = clamped.saturating_sub(line_start) + 1;
        (idx as u32 + 1, col)
    }

    /// Converts a byte range `(start, end)` in `self.text` to a 1-based [`ExpansionRange`].
    #[inline]
    pub fn range_of_bytes(&self, start: u32, end: u32) -> ExpansionRange {
        let (line, col) = self.line_col(start);
        let (end_line, end_col) = self.line_col(end.max(start));
        ExpansionRange { line, col, end_line, end_col }
    }

    /// Returns `(line_byte_offset, line_text_without_newline)` for a 1-based line number.
    pub fn line_text(&self, line_1based: u32) -> Option<(u32, &str)> {
        let idx = line_1based.checked_sub(1)? as usize;
        let start = *self.line_starts.get(idx)? as usize;
        let end = self
            .line_starts
            .get(idx + 1)
            .map(|&n| n as usize)
            .unwrap_or(self.text.len());
        let raw = self.text.get(start..end)?;
        Some((start as u32, raw.trim_end_matches(['\r', '\n'])))
    }

    /// Writes the single expansion file to `path` (creating parent directories as needed).
    pub fn write_to(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &self.text)
    }

    /// Writes the expansion file to `self.path` if at least one expansion was recorded.
    pub fn write_if_non_empty(&self) -> io::Result<Option<PathBuf>> {
        if self.is_empty() {
            return Ok(None);
        }
        let path = PathBuf::from(&self.path);
        self.write_to(&path)?;
        Ok(Some(path))
    }
}

/// Diagnostic [`LocationConverter`] backed directly by [`ExpansionFile`] (zero re-lexing).
pub struct ExpansionConverter<'a> {
    file: &'a ExpansionFile,
}

impl<'a> ExpansionConverter<'a> {
    #[inline]
    pub fn new(file: &'a ExpansionFile) -> Self {
        ExpansionConverter { file }
    }
}

impl<'a> LocationConverter for ExpansionConverter<'a> {
    type LocT = (u32, u32);

    fn convert(&self, loc: (u32, u32), context: &mut dyn DiagnosticBuilderContext) -> Option<DiagSpan> {
        let (start, end) = loc;
        let (line, _) = self.file.line_col(start);
        let (line_offset, line_text) = self.file.line_text(line)?;
        context.add_line(Location::plain(
            self.file.path(),
            line as usize,
            line_offset as usize,
            line_text,
            line_offset as usize,
        ));
        let line_end = line_offset + line_text.len() as u32;
        let clamped_start = start.clamp(line_offset, line_end);
        let clamped_end = end.max(clamped_start + 1).min(line_end.max(clamped_start));
        Some(DiagSpan::new_u32(clamped_start, clamped_end))
    }
}

/// Renders a `#code { ... }` quote with its evaluated splices into clean Dark source text in one linear pass,
/// returning `(rendered_text, splice_span_map)`.
pub fn render_quote_expansion(
    s: &Session,
    quote_file: FileId,
    quote_body: NodeId,
    raw_splices: &[(NodeId, CtValue, Option<TypeId>)],
) -> (String, SpliceSpanMap) {
    let tree = s.sources.tree(quote_file);
    let tokens = s.sources.lexed(quote_file);
    let src = s.sources.get(quote_file).text.as_str();

    // Unwrap outer `{ ... }` when rendering a single-statement quote (e.g. `#code { builtin.assert(...) }`).
    let render_root = if tree.kind(quote_body) == K::Block {
        let mut iter = tree.nodes(quote_body);
        match (iter.next(), iter.next()) {
            (Some(only), None) => only,
            _ => quote_body,
        }
    } else {
        quote_body
    };
    let (orig_start, orig_end) = node_byte_span(tree, tokens, render_root, src.len());

    // Collect top-level splice spans within `[orig_start..orig_end]`, sorted by original byte offset.
    let mut splice_items: Vec<(u32, u32, &CtValue)> = Vec::with_capacity(raw_splices.len());
    for (ins, val, _) in raw_splices {
        let (is, ie) = node_byte_span(tree, tokens, *ins, src.len());
        if is >= orig_start && ie <= orig_end {
            splice_items.push((is, ie, val));
        }
    }
    splice_items.sort_by_key(|&(is, _, _)| is);

    // Compute common leading indentation of lines after the first line so multi-line `#code { ... }`
    // blocks written inside deeply indented macro bodies render cleanly at column 0 in `.dark/expansions.dk`.
    let dedent = src
        .get(orig_start as usize..orig_end as usize)
        .map(|slice| {
            slice
                .split('\n')
                .skip(1)
                .filter_map(|line| {
                    let trimmed = line.trim_start_matches([' ', '\t']);
                    if trimmed.is_empty() || trimmed == "\r" {
                        None
                    } else {
                        Some(line.len() - trimmed.len())
                    }
                })
                .min()
                .unwrap_or(0)
        })
        .unwrap_or(0);

    let mut out = String::with_capacity((orig_end.saturating_sub(orig_start) as usize) + 32);
    let mut deltas = Vec::with_capacity(splice_items.len());
    let mut cursor = orig_start;

    let push_chunk = |out: &mut String,
                      deltas: &mut Vec<(u32, u32, u32, u32)>,
                      src: &str,
                      from: u32,
                      to: u32,
                      dedent: usize| {
        let Some(chunk) = src.get(from as usize..to as usize) else {
            return;
        };
        if dedent == 0 || !chunk.contains('\n') {
            out.push_str(chunk);
            return;
        }
        let bytes = chunk.as_bytes();
        let mut i = 0;
        let mut seg_start = 0;
        while i < bytes.len() {
            if bytes[i] == b'\n' {
                let mut strip = 0;
                while strip < dedent
                    && i + 1 + strip < bytes.len()
                    && matches!(bytes[i + 1 + strip], b' ' | b'\t')
                {
                    strip += 1;
                }
                if strip > 0 {
                    out.push_str(&chunk[seg_start..=i]);
                    let out_pos = out.len() as u32;
                    let orig_ws_start = from + (i + 1) as u32;
                    deltas.push((orig_ws_start, orig_ws_start + strip as u32, out_pos, out_pos));
                    i += 1 + strip;
                    seg_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if seg_start < bytes.len() {
            out.push_str(&chunk[seg_start..]);
        }
    };

    for (is, ie, val) in splice_items {
        if is < cursor {
            continue;
        }
        push_chunk(&mut out, &mut deltas, src, cursor, is, dedent);
        let new_start = out.len() as u32;
        render_splice_value(s, val, &mut out);
        let new_end = out.len() as u32;
        deltas.push((is, ie, new_start, new_end));
        cursor = ie;
    }
    push_chunk(&mut out, &mut deltas, src, cursor, orig_end, dedent);

    (
        out,
        SpliceSpanMap {
            orig_start,
            orig_end,
            splices: deltas.into_boxed_slice(),
        },
    )
}

#[inline]
pub fn node_byte_span(
    tree: &crate::syntax::Tree,
    tokens: &crate::syntax::Tokens,
    node: NodeId,
    src_len: usize,
) -> (u32, u32) {
    let span = tree.span(node);
    let start = tokens.get_token_offset(span.start_index()) as usize;
    let end_tok = span.end_index();
    let end = (tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len()).min(src_len);
    (start.min(src_len) as u32, end.max(start.min(src_len)) as u32)
}

fn render_splice_value(s: &Session, val: &CtValue, out: &mut String) {
    match val {
        CtValue::Code(code) => match code.as_ref() {
            CtCode::Empty => {}
            CtCode::Node { file, node } => {
                let tree = s.sources.tree(*file);
                let tokens = s.sources.lexed(*file);
                let src = s.sources.get(*file).text.as_str();
                let (ns, ne) = node_byte_span(tree, tokens, *node, src.len());
                if let Some(text) = src.get(ns as usize..ne as usize) {
                    out.push_str(text);
                }
            }
            CtCode::Quote { file, body, splices } => {
                let (rendered, _) = render_quote_expansion(s, *file, *body, splices);
                out.push_str(&rendered);
            }
        },
        CtValue::Ident(id) => out.push_str(s.stores.identifiers().get(*id)),
        CtValue::Bytes(bytes) => {
            out.push('"');
            for ch in String::from_utf8_lossy(bytes).chars() {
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
        }
        CtValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        CtValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        CtValue::Float(bits) => {
            let _ = write!(out, "{}", f64::from_bits(*bits));
        }
        CtValue::Loc { file, start, .. } => {
            let src = s.sources.get(*file);
            let tokens = s.sources.lexed(*file);
            let line = tokens.get_line_number_from_token_index(*start) + 1;
            let col = tokens.get_column_number(*start);
            let _ = write!(out, "#loc /* {}:{}:{} */", src.text.id(), line, col);
        }
        CtValue::Span { file, start, .. } => {
            let src = s.sources.get(*file);
            let tokens = s.sources.lexed(*file);
            let line = tokens.get_line_number_from_token_index(*start) + 1;
            let col = tokens.get_column_number(*start);
            let _ = write!(
                out,
                "Span.{{ file = \"{}\", line = {}, col = {} }}",
                src.text.id(),
                line,
                col
            );
        }
        CtValue::ByteSpan { file, line, col, .. } => {
            let path = file.map(|f| s.sources.get(f).text.id()).unwrap_or("");
            let _ = write!(
                out,
                "Span.{{ file = \"{}\", line = {}, col = {} }}",
                path,
                line,
                col
            );
        }
        CtValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                render_splice_value(s, item, out);
            }
            out.push(']');
        }
        CtValue::Tuple(items) => {
            out.push('(');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                render_splice_value(s, item, out);
            }
            out.push(')');
        }
        CtValue::Type(ty) => out.push_str(&crate::types::display::name(s, *ty)),
        CtValue::Member(id) => out.push_str(s.stores.identifiers().get(*id)),
        CtValue::Token(tok) => out.push_str(&tok.text),
        CtValue::TokenStream(ts) => out.push_str(&super::token_stream::render_token_stream(ts)),
        CtValue::Record(fields) => {
            out.push_str(".{ ");
            for (idx, (k, v)) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(s.stores.identifiers().get(*k));
                out.push_str(" = ");
                render_splice_value(s, v, out);
            }
            out.push_str(" }");
        }
        _ => out.push_str("_"),
    }
}
