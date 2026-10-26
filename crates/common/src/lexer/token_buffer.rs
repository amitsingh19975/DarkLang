use std::{borrow::Cow, fmt::Display, sync::Arc};

use dark_lang_adt::sync_bump::SyncBump;
use dark_lang_adt::bit_vec::BitVector;
use dark_lang_diagnostics::{
    converter::LocationConverter,
    location::{Location, LocationBuilder},
    span::Span,
};
use smallvec::{SmallVec, smallvec};

use crate::{
    define_index,
    index::{Index, IndexType},
    lexer::{number_literal::NumberLiteral, string_literal::StringLiteral},
    string_ext::string_contains_ptr,
    value_store::{IdentifierId, IntId, RealId, SharedValueStores, StringLiteralId},
};

use super::{source_manager::SourceManager, token_info::TokenInfo};

define_index!(TokenIndex {
    const NON_FIRST_COMMENT_TOKEN = 1;
    const MAX = IndexType::MAX;
});
define_index!(LineIndex {});
define_index!(CommentIndex {});

pub trait TokenKind: Display + Sized {
    fn is_opening_symbol(&self) -> bool;
    fn is_closing_symbol(&self) -> bool;
    fn fixed_spelling(&self) -> &'static str;
    fn is_error(&self) -> bool;
    fn is_bool_type(&self) -> bool;
    fn is_char_type(&self) -> bool;
    fn is_integer_type(&self) -> bool;
    fn is_unsigned_integer_type(&self) -> bool;
    fn is_float_type(&self) -> bool;
    fn is_bfloat_type(&self) -> bool;
    fn is_real_literal(&self) -> bool;
    fn is_integer_literal(&self) -> bool;
    fn is_string_literal(&self) -> bool;
    fn is_char_literal(&self) -> bool;
    fn is_bool_literal(&self) -> bool;
    fn is_file_start(&self) -> bool;
    fn is_file_end(&self) -> bool;
    fn is_identifier(&self) -> bool;
    fn is_sized_type_literal(&self) -> bool;
    fn expected_max_parse_tree_size(&self) -> i32 {
        0
    }
    fn opening_symbol(&self) -> Option<Self> {
        None
    }
    fn closing_symbol(&self) -> Option<Self> {
        None
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineInfo {
    pub start: u32,
    pub indent: u32,
}

impl LineInfo {
    pub fn new(start: u32, indent: u32) -> Self {
        Self { start, indent }
    }

    pub fn from_start(start: u32) -> Self {
        Self::new(start, 0)
    }
}

struct PrintWidths {
    index: u32,
    kind: u32,
    line: u32,
    column: u32,
    indent: u32,
}

impl PrintWidths {
    fn widen(&mut self, other: &Self) {
        self.index = other.index.max(self.index);
        self.kind = other.kind.max(self.kind);
        self.line = other.line.max(self.line);
        self.column = other.column.max(self.column);
        self.indent = other.indent.max(self.indent);
    }
}

#[derive(Debug)]
pub struct TokenizedBuffer<K> {
    /// Where the lexer puts literal values (unescaped strings). Thread-safe, so a finished
    /// buffer can be read from several threads and several lexers could share one.
    pub allocator: SyncBump,
    pub value_store: Arc<SharedValueStores>,
    pub source: Arc<SourceManager>,
    pub computed_strings: SmallVec<[Box<str>; 2]>,
    pub token_infos: SmallVec<[TokenInfo<K>; 2]>,
    pub line_infos: SmallVec<[LineInfo; 2]>,
    pub expected_parse_tree_size: i32,
    pub has_errors: bool,
    pub recovery_tokens: BitVector,
    pub comments: SmallVec<[Span; 2]>,
}

impl<K> TokenizedBuffer<K> {
    pub fn new(value_store: Arc<SharedValueStores>, source: Arc<SourceManager>) -> Self {
        Self {
            allocator: SyncBump::new(),
            value_store,
            source,
            computed_strings: smallvec![],
            token_infos: smallvec![],
            line_infos: smallvec![],
            expected_parse_tree_size: 0,
            has_errors: false,
            recovery_tokens: BitVector::new(),
            comments: smallvec![],
        }
    }
}

impl<K: TokenKind> TokenizedBuffer<K> {
    pub fn get_identifier(&self, index: TokenIndex) -> IdentifierId {
        debug_assert!(self.get_token_info(index).kind.is_identifier());
        let idx = self.get_token_info(index).payload;
        IdentifierId::new(idx)
    }

    pub fn get_int_literal(&self, index: TokenIndex) -> IntId {
        debug_assert!(self.get_token_info(index).kind.is_integer_literal());
        let idx = self.get_token_info(index).payload;
        IntId::new(idx)
    }

    pub fn get_real_literal(&self, index: TokenIndex) -> RealId {
        debug_assert!(self.get_token_info(index).kind.is_real_literal());
        let idx = self.get_token_info(index).payload;
        RealId::new(idx)
    }

    pub fn get_string_literal(&self, index: TokenIndex) -> StringLiteralId {
        debug_assert!(self.get_token_info(index).kind.is_string_literal());
        let idx = self.get_token_info(index).payload;
        StringLiteralId::new(idx)
    }

    pub fn get_type_literal_size(&self, index: TokenIndex) -> IntId {
        debug_assert!(self.get_token_info(index).kind.is_sized_type_literal());
        let idx = self.get_token_info(index).payload;
        IntId::new(idx)
    }

    pub fn get_error_length(&self, index: TokenIndex) -> usize {
        debug_assert!(self.get_token_info(index).kind.is_error());
        let len = self.get_token_info(index).payload;
        debug_assert!(len >= 0);
        len as usize
    }

    pub fn get_matched_closing_token(&self, index: TokenIndex) -> TokenIndex {
        let info = self.get_token_info(index);
        debug_assert!(
            info.kind.is_opening_symbol(),
            "Token is not an opening token!"
        );
        let idx = self.get_token_info(index).payload;
        TokenIndex::new(idx)
    }

    pub fn get_matched_opening_token(&self, index: TokenIndex) -> TokenIndex {
        let info = self.get_token_info(index);
        debug_assert!(
            info.kind.is_closing_symbol(),
            "Token is not an closing token!"
        );
        let idx = self.get_token_info(index).payload;
        TokenIndex::new(idx)
    }

    pub fn get_token_text<'a>(&'a self, index: TokenIndex) -> Cow<'a, str> {
        let info = self.get_token_info(index);
        let spelling = info.kind.fixed_spelling();

        if !spelling.is_empty() {
            return Cow::Borrowed(spelling);
        };

        if info.kind.is_error() {
            return Cow::Borrowed(
                self.source
                    .text_at(info.offset as usize, self.get_error_length(index))
                    .expect("offset should be valid"),
            );
        }

        let text: &str = self.source.as_ref().as_ref();
        if info.kind.is_integer_literal() || info.kind.is_real_literal() {
            let text = &text[info.offset as usize..];
            let relaxed_token = NumberLiteral::lex(text, info.kind.is_real_literal())
                .expect("Could not form number literal");
            return Cow::Borrowed(relaxed_token.text());
        }

        if info.kind.is_string_literal() || info.kind.is_char_literal() {
            let text = &text[info.offset as usize..];
            let relaxed_token = StringLiteral::lex(text).expect("Could not form string literal");
            return Cow::Borrowed(relaxed_token.text());
        }

        if info.kind.is_file_start() || info.kind.is_file_end() {
            return Cow::Borrowed("");
        }

        let prefix = if info.kind.is_integer_type() {
            Some("i")
        } else if info.kind.is_unsigned_integer_type() {
            Some("u")
        } else if info.kind.is_float_type() {
            Some("f")
        } else if info.kind.is_bfloat_type() {
            Some("bf")
        } else if info.kind.is_char_type() {
            Some("char")
        } else if info.kind.is_bool_type() {
            Some("bool")
        } else {
            None
        };

        if let Some(t) = prefix {
            let (iw, sw) = info.integer_width();
            let prefix = if iw == 0 {
                format!("{t}")
            } else {
                format!("{t}{iw}")
            };
            if sw == 1 {
                return Cow::Owned(format!("{prefix}"));
            } else if sw == u16::MAX {
                return Cow::Owned(format!("{prefix}x_"));
            } else {
                return Cow::Owned(format!("{prefix}x{sw}"));
            }
        }

        debug_assert!(
            info.kind.is_identifier(),
            "Expected identifier got '{}'",
            info.kind
        );

        let id = self.get_identifier(index);
        Cow::Borrowed(self.value_store.identifiers_ref().get(id))
    }

    pub fn get_end_loc(&self, index: TokenIndex) -> (LineIndex, u32) {
        let mut line = self.get_line(index);
        let mut offset = self.get_token_offset(index);
        let text = self.get_token_text(index);

        if let Some((first, last)) = text.rsplit_once('\n') {
            if last.is_empty() {
                // Text ends with '\n' - we're at the start of a new line
                line = LineIndex::new(line.value() + (first.matches('\n').count() as i32) + 1);
                offset += text.len() as u32; // Points past the final '\n'
            } else {
                // Text has content after the last '\n'
                line = LineIndex::new(line.value() + (first.matches('\n').count() as i32) + 1);
                offset += (first.len() + 1) as u32; // Points to start of last line
            }
        } else {
            // No newline - stays on same line
            // offset unchanged (or += text.len() if tracking end position)
        }

        (line, offset)
    }
}

impl<K: Copy> TokenizedBuffer<K> {
    pub fn get_kind(&self, index: TokenIndex) -> K {
        self.get_token_info(index).kind
    }

    pub fn try_get_kind(&self, index: TokenIndex) -> Option<K> {
        self.try_get_token_info(index).map(|t| t.kind)
    }
}

impl<K> TokenizedBuffer<K> {
    pub fn get_line(&self, index: TokenIndex) -> LineIndex {
        self.find_line(self.get_token_info(index).offset)
    }

    pub fn get_line_number_from_token_index(&self, index: TokenIndex) -> u32 {
        self.get_line_number_from_line_index(self.get_line(index))
    }

    pub fn get_line_number_from_line_index(&self, index: LineIndex) -> u32 {
        assert!(index.is_valid());
        index.as_unsigned()
    }

    pub fn get_column_number(&self, index: TokenIndex) -> u32 {
        let line_offset = self.get_line_offset(self.get_line(index));
        let token_offset = self.get_token_offset(index);
        token_offset - line_offset + 1
    }

    pub fn get_token_offset(&self, index: TokenIndex) -> u32 {
        self.get_token_info(index).offset
    }

    pub fn get_line_offset(&self, index: LineIndex) -> u32 {
        self.get_line_info(index).start
    }

    pub fn get_indent_column_number(&self, index: LineIndex) -> u32 {
        self.get_line_info(index).indent + 1
    }

    pub fn has_leading_whitespace(&self, index: TokenIndex) -> bool {
        self.get_token_info(index).has_leading_space
    }

    pub fn has_trailing_space(&self, index: TokenIndex) -> bool {
        if index.value() as usize + 1 >= self.token_infos.len() {
            return false;
        }

        self.get_token_info(TokenIndex::new(index.value() + 1))
            .has_leading_space
    }

    pub fn get_next_line(&self, index: LineIndex) -> LineIndex {
        let idx = index.value();
        debug_assert!(
            (index.as_unsigned() as usize) < self.line_infos.len(),
            "Line overflow"
        );
        LineIndex::new(idx + 1)
    }

    pub fn get_prev_line(&self, index: LineIndex) -> LineIndex {
        let idx = index.value();
        debug_assert!((index.as_unsigned() as usize) > 0, "Line underflow");
        LineIndex::new(idx - 1)
    }

    pub fn has_error(&self) -> bool {
        self.has_errors
    }

    pub fn size(&self) -> usize {
        self.token_infos.len()
    }

    pub fn is_recovery_token(&self, index: TokenIndex) -> bool {
        if self.recovery_tokens.is_empty() {
            return false;
        }
        debug_assert!(index.is_valid());
        self.recovery_tokens.test(index.value() as usize)
    }

    pub fn source(&self) -> &SourceManager {
        &self.source
    }

    pub fn add_line(&mut self, info: LineInfo) -> LineIndex {
        let idx = self.line_infos.len() as i32;
        self.line_infos.push(info);
        LineIndex::new(idx)
    }

    pub fn is_after_comment(&self, token: TokenIndex, comment: CommentIndex) -> bool {
        debug_assert!(token.is_valid());
        debug_assert!(comment.is_valid());
        let data = &self.comments[comment.value() as usize];
        let info = &self.get_token_info(token);
        info.offset >= data.start_u32()
    }

    pub fn get_comment_text(&self, index: CommentIndex) -> &str {
        debug_assert!(index.is_valid());
        let data = &self.comments[index.value() as usize];
        self.source
            .text_at(data.start(), data.size())
            .expect("range must be valid")
    }

    pub fn add_comment(&mut self, indent: u32, start: u32, end: u32) {
        if let Some(last) = self.comments.last_mut() {
            if last.end_u32() == start.saturating_sub(indent) {
                *last = Span::new(last.start(), end as usize);
                return;
            }
        }

        self.comments.push(Span::new(start as usize, end as usize));
    }

    pub fn get_token_info(&self, index: TokenIndex) -> &TokenInfo<K> {
        debug_assert!(index.is_valid());
        &self.token_infos[index.value() as usize]
    }

    pub fn try_get_token_info(&self, index: TokenIndex) -> Option<&TokenInfo<K>> {
        self.token_infos.get(index.value() as usize)
    }

    pub fn get_token_info_mut(&mut self, index: TokenIndex) -> &mut TokenInfo<K> {
        debug_assert!(index.is_valid());
        &mut self.token_infos[index.value() as usize]
    }

    pub fn get_line_info(&self, index: LineIndex) -> &LineInfo {
        debug_assert!(index.is_valid(), "{index}");
        &self.line_infos[index.value() as usize]
    }

    pub fn try_get_line_info(&self, index: LineIndex) -> Option<&LineInfo> {
        self.line_infos.get(index.value() as usize)
    }

    pub fn get_line_info_mut(&mut self, index: LineIndex) -> &mut LineInfo {
        debug_assert!(index.is_valid());
        &mut self.line_infos[index.value() as usize]
    }

    fn find_line(&self, offset: u32) -> LineIndex {
        debug_assert!(!self.line_infos.is_empty());
        let mut index = self.line_infos.partition_point(|l| l.start <= offset);
        debug_assert_ne!(index, 0);
        index -= 1;

        if index != 0 && self.line_infos[index].start as usize == self.source.len() {
            index -= 1;
        }

        let line_info = &self.line_infos[index];
        debug_assert!(line_info.start <= offset);
        return LineIndex::new(index as i32);
    }
}

impl<K: TokenKind> TokenizedBuffer<K> {
    pub fn add_token(&mut self, info: TokenInfo<K>) -> TokenIndex {
        let idx = self.token_infos.len() as i32;
        self.expected_parse_tree_size += info.kind.expected_max_parse_tree_size();
        self.token_infos.push(info);
        TokenIndex::new(idx)
    }
}

/// Classifies a single source line into styled tokens. The callback owns the
/// language's syntax rules; this crate stays language-agnostic. It receives the
/// (already trimmed) line text and the absolute byte offset of its first char,
/// and pushes tokens (with absolute carets) onto the builder.
pub type LineHighlighter = fn(&mut LocationBuilder, &str, u32);

pub struct SourceBufferDiagnosticConverter<'a, K> {
    buffer: &'a TokenizedBuffer<K>,
    highlighter: Option<LineHighlighter>,
}

impl<'a, K> SourceBufferDiagnosticConverter<'a, K> {
    pub fn new(buffer: &'a TokenizedBuffer<K>) -> Self {
        Self {
            buffer,
            highlighter: None,
        }
    }

    /// Attach a syntax highlighter; without one, the source line is emitted as a
    /// single unstyled token (previous behaviour).
    pub fn with_highlighter(mut self, highlighter: LineHighlighter) -> Self {
        self.highlighter = Some(highlighter);
        self
    }
}

impl<'a, K> LocationConverter for SourceBufferDiagnosticConverter<'a, K> {
    type LocT = (*const u8, usize);

    fn convert(
        &self,
        loc: Self::LocT,
        context: &mut dyn dark_lang_diagnostics::basic::DiagnosticBuilderContext,
    ) -> Option<dark_lang_diagnostics::span::Span> {
        let (loc, len) = loc;
        let len = len.max(1);
        debug_assert!(
            string_contains_ptr(self.buffer.source.as_ref().as_ref(), loc),
            "location is not in the buffer"
        );
        let offset = (loc as usize - self.buffer.source.as_ptr() as usize) as u32;
        let line_end = self
            .buffer
            .line_infos
            .partition_point(|l| l.start <= offset);
        debug_assert_ne!(line_end, 0, "location preceeds the start of the first line");
        let line_start = line_end - 1;
        let line_number = line_start;
        let line_offset = self.buffer.line_infos[line_start].start as usize;
        let text: &str = self.buffer.source.as_ref().as_ref();

        // Clamp end to the current line only — renderer computes span.start - line.byte_offset
        // for every Location entry; subsequent lines would have byte_offset > span.start → underflow.
        let line_end_offset = if line_end < self.buffer.line_infos.len() {
            (self.buffer.line_infos[line_end].start as usize).min(text.len())
        } else {
            text.len()
        };
        let line_text = &text[line_offset..line_end_offset.max(line_offset)];

        // Take only the first (and typically only) line
        let line = line_text.lines().next().unwrap_or("");
        let trimmed = line.trim();
        let leading_ws = line.len() - line.trim_start().len();
        // byte_offset of the trimmed text start — renderer does span.start - byte_offset = col
        let trimmed_abs_start = line_offset + leading_ws;
        let col = (offset as usize)
            .saturating_sub(trimmed_abs_start)
            .min(trimmed.len());
        // Clamp len to not exceed the trimmed line from col
        let clamped_len = len.min(trimmed.len().saturating_sub(col));

        // tok.caret must be absolute: renderer draws marker where span overlaps [tok.caret, tok.caret+len).
        // col is relative — passing it here made the token span [0..n] miss the span [offset..offset+len).
        let mut builder =
            Location::builder(self.buffer.source.id(), line_number + 1, trimmed_abs_start);
        match self.highlighter {
            Some(highlight) => highlight(&mut builder, trimmed, trimmed_abs_start as u32),
            None => {
                builder.add_plain(trimmed, trimmed_abs_start);
            }
        }
        context.add_line(builder.build());

        Some(Span::from_size(offset as usize, clamped_len))
    }
}

pub struct TokenDiagnosticConverter<'a, K>(&'a TokenizedBuffer<K>);

impl<'a, K> TokenDiagnosticConverter<'a, K> {
    pub fn new(buffer: &'a TokenizedBuffer<K>) -> Self {
        Self(buffer)
    }
}

impl<'a, K: TokenKind> LocationConverter for TokenDiagnosticConverter<'a, K> {
    type LocT = TokenIndex;

    fn convert(
        &self,
        loc: Self::LocT,
        context: &mut dyn dark_lang_diagnostics::basic::DiagnosticBuilderContext,
    ) -> Option<dark_lang_diagnostics::span::Span /*marker*/> {
        let offset = self.0.get_token_info(loc).offset as usize;
        let token_ptr = self.0.source.as_bytes()[offset..].as_ptr();
        let text = self.0.get_token_text(loc);
        SourceBufferDiagnosticConverter::new(self.0).convert((token_ptr, text.len()), context)
    }
}

#[derive(Debug)]
pub struct CommentInfo<'a> {
    pub text: &'a str,
    pub indent: u32,
    pub start_line: LineIndex,
}

impl<K: TokenKind> Display for TokenizedBuffer<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Pre-format every row so we can measure column widths accurately.
        struct Row {
            index: String,
            kind: String,
            line: String,
            column: String,
            indent: String,
            recovery: bool,
            leading: bool,
            text: String,
        }

        let rows: Vec<Row> = (0..self.token_infos.len())
            .map(|i| {
                let token = TokenIndex::new(i as i32);
                let info = self.get_token_info(token);
                let line = self.get_line(token);
                let line_no = self.get_line_number_from_line_index(line);
                let col_no = self.get_column_number(token);
                let indent = self.get_line_info(line).indent;
                let text = self
                    .get_token_text(token)
                    .replace('\n', "\\n")
                    .replace('\r', "\\r")
                    .replace('\t', "\\t");

                Row {
                    index: i.to_string(),
                    kind: info.kind.to_string(),
                    line: line_no.to_string(),
                    column: col_no.to_string(),
                    indent: indent.to_string(),
                    recovery: self.is_recovery_token(token),
                    leading: info.has_leading_space,
                    text,
                }
            })
            .collect();

        // Measure each column.
        let iw = rows
            .iter()
            .map(|r| r.index.len())
            .max()
            .unwrap_or(0)
            .max("index".len());
        let kw = rows
            .iter()
            .map(|r| r.kind.len())
            .max()
            .unwrap_or(0)
            .max("kind".len());
        let lw = rows
            .iter()
            .map(|r| r.line.len())
            .max()
            .unwrap_or(0)
            .max("line".len());
        let cw = rows
            .iter()
            .map(|r| r.column.len())
            .max()
            .unwrap_or(0)
            .max("column".len());
        let nw = rows
            .iter()
            .map(|r| r.indent.len())
            .max()
            .unwrap_or(0)
            .max("indent".len());
        // flags column: "* " or "  " (2 chars)
        let fw = 2usize;

        // Header
        writeln!(
            f,
            "{:<iw$}  {:<kw$}  {:>lw$}  {:>cw$}  {:>nw$}  {:<fw$}text",
            "index", "kind", "line", "column", "indent", "",
        )?;
        writeln!(
            f,
            "{:-<iw$}  {:-<kw$}  {:-<lw$}  {:-<cw$}  {:-<nw$}  {:-<fw$}{:-<16}",
            "", "", "", "", "", "", "",
        )?;

        for r in &rows {
            let flag = if r.recovery { '*' } else { ' ' };
            let lead = if r.leading { ' ' } else { ' ' }; // always 1 space for alignment
            writeln!(
                f,
                "{:<iw$}  {:<kw$}  {:>lw$}  {:>cw$}  {:>nw$}  {flag}{lead}`{}`",
                r.index, r.kind, r.line, r.column, r.indent, r.text,
            )?;
        }

        writeln!(
            f,
            "\n{} token(s), {} line(s), {} comment(s){}",
            self.token_infos.len(),
            self.line_infos.len(),
            self.comments.len(),
            if self.has_errors { ", HAS ERRORS" } else { "" },
        )
    }
}
