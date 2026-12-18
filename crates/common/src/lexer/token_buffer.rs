use std::{borrow::Cow, fmt::Display, sync::Arc};

use dark_lang_adt::bit_vec::BitVector;
use dark_lang_diagnostics::{
    converter::LocationConverter,
    location::{Location, LocationBuilder},
    span::Span,
};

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
    /// The text between the placeholders of a format string: its payload is a string, like a string literal's, but the token is not one.
    fn is_format_text(&self) -> bool {
        false
    }
    fn is_char_literal(&self) -> bool;
    fn is_bool_literal(&self) -> bool;
    fn is_file_start(&self) -> bool;
    fn is_file_end(&self) -> bool;
    fn is_identifier(&self) -> bool;
    fn is_sized_type_literal(&self) -> bool;
    /// Whether an identifier's `text` is a reserved word of the language (used to colour diagnostic snippets).
    fn is_keyword_text(_text: &str) -> bool
    where
        Self: Sized,
    {
        false
    }
    /// A token with no text of its own (where a section of another language begins or ends).
    fn is_marker(&self) -> bool {
        false
    }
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

/// What kind of comment a [`CommentEntry`] holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CommentKind {
    /// Plain `//`, `////...` divider, or `/* ... */` comment.
    Plain,
    /// Outer doc comment (`/// ...`, not `////...`), documenting the item that follows.
    OuterDoc,
    /// Inner doc comment (`//! ...`), documenting the enclosing file/module.
    InnerDoc,
}

impl CommentKind {
    #[inline]
    pub const fn is_doc(self) -> bool {
        matches!(self, Self::OuterDoc | Self::InnerDoc)
    }
}

/// A comment (or merged contiguous run of line comments of the same kind) stored side-channel
/// in [`TokenizedBuffer::comments`] with zero CST overhead on normal compiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct CommentEntry {
    pub span: Span,
    pub kind: CommentKind,
    /// Leading horizontal whitespace byte count on the comment's starting line.
    pub indent: u32,
    /// True when the comment starts at the beginning of its line (only indentation before it).
    pub own_line: bool,
}

impl CommentEntry {
    #[inline]
    pub const fn new(span: Span, kind: CommentKind, indent: u32, own_line: bool) -> Self {
        Self {
            span,
            kind,
            indent,
            own_line,
        }
    }

    /// Whether `next` continues `self` directly on the next line and should be merged into one
    /// contiguous entry (shared between sequential lexing and parallel chunk stitching).
    #[inline]
    pub fn can_merge(&self, next: &Self) -> bool {
        if self.kind != next.kind || !next.own_line {
            return false;
        }
        if self.kind.is_doc() && (!self.own_line || self.indent != next.indent) {
            return false;
        }
        self.span.end_u32() == next.span.start_u32().saturating_sub(next.indent)
    }
}

#[derive(Debug)]
pub struct TokenizedBuffer<K> {
    pub value_store: Arc<SharedValueStores>,
    pub source: Arc<SourceManager>,
    pub token_infos: Vec<TokenInfo<K>>,
    pub line_infos: Vec<LineInfo>,
    pub expected_parse_tree_size: i32,
    pub has_errors: bool,
    pub recovery_tokens: BitVector,
    pub comments: Vec<CommentEntry>,
}

impl<K> TokenizedBuffer<K> {
    pub fn new(value_store: Arc<SharedValueStores>, source: Arc<SourceManager>) -> Self {
        Self {
            value_store,
            source,
            token_infos: Vec::new(),
            line_infos: Vec::new(),
            expected_parse_tree_size: 0,
            has_errors: false,
            recovery_tokens: BitVector::new(),
            comments: Vec::new(),
        }
    }

    pub fn with_capacity(
        value_store: Arc<SharedValueStores>,
        source: Arc<SourceManager>,
        tokens: usize,
        lines: usize,
    ) -> Self {
        Self {
            value_store,
            source,
            token_infos: Vec::with_capacity(tokens),
            line_infos: Vec::with_capacity(lines),
            expected_parse_tree_size: 0,
            has_errors: false,
            recovery_tokens: BitVector::new(),
            comments: Vec::new(),
        }
    }
}

impl<K: TokenKind> TokenizedBuffer<K> {
    /// The identifier of an identifier token. Total: asked of any other token (error recovery leaves a format string
    /// or a stray symbol where a name should be) it is the empty identifier, which names nothing, never a payload that
    /// means something else.
    pub fn get_identifier(&self, index: TokenIndex) -> IdentifierId {
        let info = self.get_token_info(index);
        if info.kind.is_identifier() {
            IdentifierId::new(info.payload)
        } else {
            self.value_store.identifiers().intern("")
        }
    }

    /// The value of an integer literal token; `0` for any other token (see [`Self::get_identifier`]).
    pub fn get_int_literal(&self, index: TokenIndex) -> IntId {
        let info = self.get_token_info(index);
        if info.kind.is_integer_literal() {
            IntId::new(info.payload)
        } else {
            self.value_store.intern_int_i64(0)
        }
    }

    pub fn get_real_literal(&self, index: TokenIndex) -> RealId {
        debug_assert!(self.get_token_info(index).kind.is_real_literal());
        let idx = self.get_token_info(index).payload;
        RealId::new(idx)
    }

    /// The text of a string literal token; the empty string for any other token (see [`Self::get_identifier`]).
    pub fn get_string_literal(&self, index: TokenIndex) -> StringLiteralId {
        let info = self.get_token_info(index);
        if info.kind.is_string_literal() {
            StringLiteralId::new(info.payload)
        } else {
            self.value_store.string_literals().intern("")
        }
    }

    /// The character of a char literal token; `'\0'` for any other token (see [`Self::get_identifier`]).
    pub fn get_char_literal(&self, index: TokenIndex) -> char {
        let info = self.get_token_info(index);
        if info.kind.is_char_literal() {
            char::from(info.char_literal())
        } else {
            '\0'
        }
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

        if info.kind.is_identifier() {
            let id = self.get_identifier(index);
            return Cow::Borrowed(self.value_store.identifiers().get(id));
        }

        if info.kind.is_file_start() || info.kind.is_file_end() || info.kind.is_marker() {
            return Cow::Borrowed("");
        }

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

        if info.kind.is_format_text() {
            let id = StringLiteralId::new(info.payload);
            return Cow::Borrowed(self.value_store.string_literals().get(id));
        }

        if info.kind.is_string_literal() || info.kind.is_char_literal() {
            let text = &text[info.offset as usize..];
            let span = StringLiteral::lex_span(text).expect("Could not form string literal");
            return Cow::Borrowed(span);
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
                return Cow::Owned(prefix);
            } else if sw == u16::MAX {
                return Cow::Owned(format!("{prefix}x_"));
            } else {
                return Cow::Owned(format!("{prefix}x{sw}"));
            }
        }

        unreachable!("unexpected token kind '{}'", info.kind)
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

    pub fn has_newline_before(&self, index: TokenIndex) -> bool {
        self.get_token_info(index).has_newline_before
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
        info.offset >= data.span.start_u32()
    }

    pub fn get_comment(&self, index: CommentIndex) -> CommentEntry {
        debug_assert!(index.is_valid());
        self.comments[index.value() as usize]
    }

    pub fn get_comment_text(&self, index: CommentIndex) -> &str {
        debug_assert!(index.is_valid());
        let data = &self.comments[index.value() as usize];
        self.source
            .text_at(data.span.start(), data.span.size())
            .expect("range must be valid")
    }

    /// Slice of all comments ending at or before `byte_offset`, found in O(log N).
    pub fn comments_before(&self, byte_offset: u32) -> &[CommentEntry] {
        let idx = self
            .comments
            .partition_point(|c| c.span.end_u32() <= byte_offset);
        &self.comments[..idx]
    }

    pub fn add_comment(&mut self, kind: CommentKind, indent: u32, own_line: bool, start: u32, end: u32) {
        let next = CommentEntry::new(Span::new(start as usize, end as usize), kind, indent, own_line);
        if let Some(last) = self.comments.last_mut() {
            if last.can_merge(&next) {
                last.span = Span::new(last.span.start(), next.span.end());
                return;
            }
        }
        self.comments.push(next);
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
    /// Colours a snippet line from the buffer's own tokens (set by [`TokenDiagnosticConverter`]).
    painter: Option<fn(&TokenizedBuffer<K>, &mut LocationBuilder, &str, usize)>,
}

impl<'a, K> SourceBufferDiagnosticConverter<'a, K> {
    pub fn new(buffer: &'a TokenizedBuffer<K>) -> Self {
        Self {
            buffer,
            highlighter: None,
            painter: None,
        }
    }

    /// Colour source lines from the buffer's tokens instead of emitting one plain token.
    pub fn with_painter(
        mut self,
        painter: fn(&TokenizedBuffer<K>, &mut LocationBuilder, &str, usize),
    ) -> Self {
        self.painter = Some(painter);
        self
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
        match (self.painter, self.highlighter) {
            (Some(paint), _) => paint(self.buffer, &mut builder, trimmed, trimmed_abs_start),
            (None, Some(highlight)) => highlight(&mut builder, trimmed, trimmed_abs_start as u32),
            (None, None) => {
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
        SourceBufferDiagnosticConverter::new(self.0)
            .with_painter(paint_line::<K>)
            .convert((token_ptr, text.len()), context)
    }
}

/// Colours one source line (`line`, starting at absolute byte `abs`) from the buffer's lexed tokens and
/// comment spans: comments and strings first (exact), then each remaining token by what the lexer made of it
/// (keyword, type, function call, number, `@attribute`), everything else plain. A string that began on an
/// earlier line is continued, and the `{...}` holes of an interpolated string are coloured as code. Text is
/// only ever sliced and re-emitted in order, so the rendered line is byte-identical to the plain one, and the
/// work is linear in the line (a byte mask replaces span searches).
fn paint_line<K: TokenKind>(
    buf: &TokenizedBuffer<K>,
    b: &mut LocationBuilder,
    line: &str,
    abs: usize,
) {
    use dark_lang_diagnostics::location::TokenKind as Paint;
    let end = abs + line.len();
    let bytes = line.as_bytes();
    let mut spans: Vec<(usize, usize, Paint)> = Vec::new();
    let mut mask = vec![false; bytes.len()];

    // `[a, c)` relative to the line, marked as taken.
    fn take(mask: &mut [bool], a: usize, c: usize) {
        let len = mask.len();
        for m in &mut mask[a.min(c).min(len)..c.min(len)] {
            *m = true;
        }
    }
    // A string range `[a, c)` (relative): its text pieces are strings, its `{...}` holes are left for the
    // token pass (`{{` is a literal brace).
    fn add_string(
        spans: &mut Vec<(usize, usize, Paint)>,
        mask: &mut [bool],
        bytes: &[u8],
        abs: usize,
        a: usize,
        c: usize,
    ) {
        let mut push = |spans: &mut Vec<(usize, usize, Paint)>, s: usize, e: usize| {
            if e > s {
                take(mask, s, e);
                spans.push((abs + s, abs + e, Paint::StringLiteral));
            }
        };
        let (mut i, mut piece) = (a, a);
        while i < c {
            match bytes[i] {
                b'\\' => i += 2,
                b'{' if bytes.get(i + 1) == Some(&b'{') => i += 2,
                b'{' => {
                    let mut depth = 0usize;
                    let mut j = i;
                    let mut close = None;
                    while j < c {
                        match bytes[j] {
                            b'{' => depth += 1,
                            b'}' => {
                                depth -= 1;
                                if depth == 0 {
                                    close = Some(j);
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    match close {
                        Some(j) => {
                            push(spans, piece, i);
                            piece = j + 1;
                            i = j + 1;
                        }
                        None => i += 1,
                    }
                }
                _ => i += 1,
            }
        }
        push(spans, piece, c.min(bytes.len()));
    }

    // 1. comments (the lexer keeps them out of the token stream)
    for c in &buf.comments {
        let (s, e) = (c.span.start(), c.span.end());
        if e > abs && s < end {
            let (s, e) = (s.max(abs), e.min(end));
            take(&mut mask, s - abs, e - abs);
            spans.push((s, e, Paint::Comment));
        }
    }

    // 2. a string that began on an earlier line runs into this one
    let mut i = 0;
    if let Some(close) = open_string_end(buf, abs) {
        let c = (close.min(end) - abs).min(bytes.len());
        if !mask[..c.max(1).min(mask.len())].iter().any(|&m| m) {
            add_string(&mut spans, &mut mask, bytes, abs, 0, c);
        }
        i = c;
    }

    // 3. string and character literals, scanned from the text of the line
    while i < bytes.len() {
        if mask[i] {
            i += 1;
            continue;
        }
        let q = bytes[i];
        let is_char = q == b'\'' && i + 2 < bytes.len() && (bytes[i + 2] == b'\'' || bytes[i + 1] == b'\\');
        if q == b'"' || is_char {
            let mut j = i + 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'\\' => j += 2,
                    c if c == q => {
                        j += 1;
                        break;
                    }
                    _ => j += 1,
                }
            }
            let j = j.min(bytes.len());
            // include a glued prefix (`f"..."`, `sql"..."`)
            let mut s = i;
            while q == b'"' && s > 0 && !mask[s - 1] && (bytes[s - 1].is_ascii_alphanumeric() || bytes[s - 1] == b'_') {
                s -= 1;
            }
            if q == b'"' {
                add_string(&mut spans, &mut mask, bytes, abs, s, j);
            } else {
                take(&mut mask, s, j);
                spans.push((abs + s, abs + j, Paint::StringLiteral));
            }
            i = j;
        } else {
            i += 1;
        }
    }

    // 4. everything else from the token stream
    let first = buf.token_infos.partition_point(|t| (t.offset as usize) < abs);
    for (idx, info) in buf.token_infos.iter().enumerate().skip(first) {
        let s = info.offset as usize;
        if s >= end {
            break;
        }
        let k = &info.kind;
        // (a token the parser made while recovering from an error may sit before the line: it is not on it)
        if s < abs || k.is_file_start() || k.is_file_end() || k.is_marker() || mask[s - abs] {
            continue;
        }
        let tok = TokenIndex::new(idx as i32);
        let mut start = s;
        let (len, paint) = if k.is_integer_literal() || k.is_real_literal() {
            let mut j = s - abs;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric()
                    || bytes[j] == b'_'
                    || (bytes[j] == b'.' && bytes.get(j + 1).is_some_and(|c| c.is_ascii_digit())))
            {
                j += 1;
            }
            (j - (s - abs), Paint::NumberLiteral)
        } else if k.is_bool_literal() {
            let w = line[s - abs..].chars().take_while(|c| c.is_alphanumeric()).count();
            (w, Paint::Keyword)
        } else if k.is_identifier() {
            let text = buf.get_token_text(tok);
            let len = text.len();
            let after = line.get(s - abs + len..).unwrap_or("").trim_start();
            let sigil = start > abs && matches!(bytes[s - abs - 1], b'@' | b'#') && !mask[s - abs - 1];
            let paint = if sigil {
                start -= 1;
                Paint::Attribute
            } else if K::is_keyword_text(&text) {
                Paint::Keyword
            } else if text.starts_with(|c: char| c.is_uppercase()) || is_primitive_type(&text) {
                Paint::Type
            } else if after.starts_with('(') {
                Paint::Function
            } else {
                Paint::Plain
            };
            (len + (s - start), paint)
        } else {
            continue;
        };
        let stop = (s + len.max(1)).min(end);
        if len > 0 && stop > start && paint != Paint::Plain {
            spans.push((start, stop, paint));
        }
    }

    // 5. emit in order, filling the gaps with plain text
    spans.sort_by_key(|&(s, e, _)| (s, std::cmp::Reverse(e)));
    let mut cur = abs;
    for (s, e, paint) in spans {
        if s < cur || e <= s {
            continue;
        }
        if s > cur {
            if let Some(t) = line.get(cur - abs..s - abs) {
                b.add_plain(t, cur);
            }
        }
        if let Some(t) = line.get(s - abs..e - abs) {
            b.add_token(t, s, paint);
            cur = e;
        }
    }
    if cur < end {
        if let Some(t) = line.get(cur - abs..) {
            b.add_plain(t, cur);
        }
    }
}

/// If a string literal opened before byte `abs` is still open there, the absolute byte just past its closing
/// quote (`usize::MAX` when it never closes): the line at `abs` then starts inside that string. Scans the
/// source up to `abs` once, skipping comments and character literals.
fn open_string_end<K>(buf: &TokenizedBuffer<K>, abs: usize) -> Option<usize> {
    if abs == 0 || abs > (8 << 20) {
        return None;
    }
    let text = buf.source.source().as_bytes();
    let abs = abs.min(text.len());
    let mut c = 0usize; // next comment to consider
    let mut i = 0usize;
    while i < abs {
        while c < buf.comments.len() && buf.comments[c].span.end() <= i {
            c += 1;
        }
        if let Some(cm) = buf.comments.get(c)
            && cm.span.start() <= i
        {
            i = cm.span.end();
            continue;
        }
        match text[i] {
            b'\'' if i + 2 < text.len() && (text[i + 2] == b'\'' || text[i + 1] == b'\\') => {
                let mut j = i + 1;
                while j < text.len() && text[j] != b'\'' {
                    j += if text[j] == b'\\' { 2 } else { 1 };
                }
                i = j + 1;
            }
            b'"' => {
                let mut j = i + 1;
                while j < text.len() {
                    match text[j] {
                        b'\\' => j += 2,
                        b'"' => break,
                        _ => j += 1,
                    }
                }
                if j >= abs {
                    return Some(if j < text.len() { j + 1 } else { usize::MAX });
                }
                i = j + 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn is_primitive_type(w: &str) -> bool {
    if matches!(w, "bool" | "str" | "char" | "usize" | "isize" | "type") {
        return true;
    }
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    match w.as_bytes().first() {
        Some(b'i') | Some(b'u') => digits(&w[1..]),
        Some(b'f') => matches!(&w[1..], "16" | "32" | "64" | "128"),
        _ => false,
    }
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
            writeln!(
                f,
                "{:<iw$}  {:<kw$}  {:>lw$}  {:>cw$}  {:>nw$}  {flag} `{}`",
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
