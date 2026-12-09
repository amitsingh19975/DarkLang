//! The shared lexer. A [`Language`] gives the token kinds and the rules that differ; this does everything else: lines
//! and their indents, the space and line-end flags, comments, names, numbers, strings, raw strings and format strings,
//! brackets (linked, and made to balance after an error), unknown text, and lexing a chunk of a file on its own
//! ([`super::chunks`] joins chunks lexed in parallel).

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_diagnostics::{
    basic::Fix,
    code_registry::DiagnosticCodeRegistry,
    consumer::{Consumer, ErrorTrackingConsumer},
    emitter::Emitter,
    errors::{
        Diag,
        diganostic_error::{
            InvalidRawIdentifier, NoSpaceAfterCommentSlashes, TooManyTokens, UnclosedPlaceholder,
            UnknownEscapeSequence, UnmatchedClosing, UnmatchedFormatClose, UnmatchedOpening,
            UnrecognizedCharacters, UnsupportedCrLineEnding, UnsupportedLfCrLineEnding,
            Unterminated, UnterminatedBlockComment, UnterminatedString,
        },
    },
};
use memchr::memchr2;
use smallvec::{SmallVec, smallvec};
use wide::u8x16;

use super::{
    char_utils::{ascii_id_mask_16, is_valid_id_start_byte_seq, scan_identifier_prefix},
    language::Language,
    number_literal::{NumberLiteral, NumberLiteralParseResult},
    source_manager::SourceManager,
    string_literal::{StringLiteral, StringMode},
    token_buffer::{
        CommentKind, LineIndex, LineInfo, SourceBufferDiagnosticConverter,
        TokenDiagnosticConverter, TokenIndex, TokenKind, TokenizedBuffer,
    },
    token_info::TokenInfo,
};
use crate::{
    index::Index,
    likely::{likely, unlikely},
    value_store::{IdentifierId, IntId, Radix, Real, SharedValueStores},
};

/// Lexes a whole file.
pub fn lex<L: Language>(
    store: Arc<SharedValueStores>,
    source: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> TokenizedBuffer<L::Kind> {
    let text_owner = source.clone();
    let text = text_owner.as_str();
    debug_assert!(text.len() < i32::MAX as usize);
    let mut lx = Lexer::<L>::new(text, store, source, consumer, codes, text.len());
    lx.make_lines();

    let mut position = 0usize;
    lx.lex_file_start(&mut position);
    lx.skip_shebang(&mut position);
    lx.lex_helper(&mut position);
    lx.close_format_strings();
    lx.lex_file_end(&mut position);
    lx.finalize();

    if lx.consumer.seen_error() {
        lx.buffer.has_errors = true;
    }
    lx.buffer
}

/// One chunk of a file, lexed on its own.
pub(super) struct ChunkLex<K> {
    /// Tokens (local indices, local value ids), the chunk's lines (plus the entry that follows it) and its comments.
    pub buffer: TokenizedBuffer<K>,
    /// It ended where the next chunk starts, balanced, and stayed within its own lines. The parts that cross the cut
    /// (brackets left open or closed, values numbered from zero) are joined by `chunks`.
    pub clean: bool,
    /// Lines the chunk owns (its line entries minus the one that names what follows it).
    pub lines: usize,
    pub orphan_openers: Vec<TokenIndex>,
    pub orphan_closers: Vec<TokenIndex>,
}

/// Lexes the chunk `start..end` of the file on its own. Ids of values are the chunk's own (its buffer has its own
/// store), and token indices are local.
#[allow(clippy::too_many_arguments)]
pub(super) fn lex_chunk<L: Language>(
    store: Arc<SharedValueStores>,
    source: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    start: usize,
    end: usize,
    first: bool,
    last: bool,
) -> ChunkLex<L::Kind> {
    let text_owner = source.clone();
    let text = text_owner.as_str();
    let mut lx = Lexer::<L>::new(text, store, source, consumer, codes, end - start);
    lx.chunk_mode = true;
    lx.make_chunk_lines(start, end);
    let lines = lx.buffer.line_infos.len() - 1;

    let mut position = start;
    if first {
        lx.lex_file_start(&mut position);
        lx.skip_shebang(&mut position);
    } else {
        // a chunk starts at a line start, so a line ended before its first token
        lx.note_whitespace();
        lx.newline_pending = true;
        lx.advance_to_line(&mut position, LineIndex::new(0));
    }

    let bytes = text.as_bytes();
    while position < end {
        let byte = bytes[position];
        lx.step(&mut position, byte);
    }
    // a format string that crosses the cut cannot be lexed on its own
    if !lx.format_stack.is_empty() {
        lx.overran.set(true);
    }
    if last {
        lx.lex_file_end(&mut position);
    }

    // it ended where the next chunk starts, and the brackets inside it that it matched do match (the ones left over
    // are for the join to link)
    let clean = !lx.overran.get()
        && !lx.has_mismatched_bracket
        && (last || lx.line_index.value() as usize == lines);
    ChunkLex {
        orphan_openers: std::mem::take(&mut lx.open_groups).into_vec(),
        orphan_closers: std::mem::take(&mut lx.orphan_closers),
        buffer: lx.buffer,
        clean,
        lines,
    }
}

/// What the lexer is reading in a format string.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// The text between placeholders.
    Text,
    /// A placeholder's tokens, until its `}` (or, with a format spec, its `:`).
    Expr,
    /// A placeholder's format spec after its `:`: text, and `{w}` holes.
    Spec,
}

/// Where the lexer is in a format string, or in a hole of a format spec.
#[derive(Clone, Copy)]
struct FormatState {
    mode: Mode,
    /// A `{w}` inside a format spec: its `}` goes back to the spec, not to the string's text.
    hole: bool,
    /// `open_groups.len()` just after the `{` that opened the placeholder (or hole) being lexed.
    depth: usize,
    /// Where the string starts, for the report of one that never ends.
    begin: u32,
    /// The `#` around a raw string: its placeholders are `#{`, its escapes `\#`, and it ends at `"#`.
    hashes: u8,
    /// A `{` that never closes on its line (reported): text, not a placeholder.
    text_brace: Option<u32>,
}

pub struct Lexer<'a, L: Language> {
    text: &'a str,
    buffer: TokenizedBuffer<L::Kind>,
    line_index: LineIndex,
    has_leading_space: bool,
    /// A line ended since the last token: the next one gets `has_newline_before`.
    newline_pending: bool,
    open_groups: SmallVec<[TokenIndex; 16]>,
    has_mismatched_bracket: bool,
    consumer: Arc<ErrorTrackingConsumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    /// Set when lexing a chunk needed lines past its own (a comment or string that crosses into the next chunk); the
    /// chunk is then not usable. Never set when lexing a whole file.
    overran: std::cell::Cell<bool>,
    /// Lexing a chunk of a file: a closing bracket with nothing open is not a mismatch but a link to be made when the
    /// chunks are joined (`orphan_closers`).
    chunk_mode: bool,
    orphan_closers: Vec<TokenIndex>,
    /// The format strings being lexed, innermost last.
    format_stack: SmallVec<[FormatState; 2]>,
    /// Direct O(1) lookup for 1-byte ASCII identifiers & operators (`+`, `-`, `*`, `x`, `i`, `_`, ...).
    ascii_1_cache: [IdentifierId; 128],
    /// Direct O(1) lookup for small non-negative integer literals `0..128` (`0`, `1`, `2`, `8`, `32`, `64`, ...).
    small_int_cache: [IntId; 128],
    /// Names repeat; interning goes through a lock-free store, and this skips it.
    ident_cache: FastMap<&'a str, IdentifierId>,
    /// Larger integers repeat too, and skip `DashMap` and `rug::Integer`.
    int_cache: FastMap<i64, IntId>,
    /// The last `Language::SECTION` word seen and the depth it was at: a `{` at that depth may open a section.
    section_word: Option<(TokenIndex, usize)>,
}

// ---- what a language's `punctuation` uses ----
impl<'a, L: Language> Lexer<'a, L> {
    /// The whole source text.
    pub fn text(&self) -> &'a str {
        self.text
    }

    /// Adds a token with no payload.
    #[inline(always)]
    pub fn token(&mut self, kind: L::Kind, offset: usize) -> TokenIndex {
        self.token_with(kind, offset, -1)
    }

    #[inline(always)]
    pub fn token_with(&mut self, kind: L::Kind, offset: usize, payload: i32) -> TokenIndex {
        let info = TokenInfo {
            kind,
            has_leading_space: self.has_leading_space,
            has_newline_before: self.newline_pending,
            offset: offset as u32,
            payload,
        };
        self.has_leading_space = false;
        self.newline_pending = false;
        self.buffer.add_token(info)
    }

    /// The kind of the last token, if any.
    pub fn last_kind(&self) -> Option<L::Kind> {
        self.buffer.token_infos.last().map(|t| t.kind)
    }

    /// Whitespace comes before the next token.
    pub fn has_leading_space(&self) -> bool {
        self.has_leading_space
    }

    #[inline(always)]
    pub fn intern(&mut self, text: &'a str) -> IdentifierId {
        if text.len() == 1 {
            let b = text.as_bytes()[0];
            if b < 128 {
                let cached = self.ascii_1_cache[b as usize];
                if cached.is_valid() {
                    return cached;
                }
                let id = self.buffer.value_store.identifiers().intern(text);
                self.ascii_1_cache[b as usize] = id;
                return id;
            }
        }
        if let Some(&id) = self.ident_cache.get(text) {
            return id;
        }
        let id = self.buffer.value_store.identifiers().intern(text);
        self.ident_cache.insert(text, id);
        id
    }

    /// A name starting at `pos` (its first byte may be `_`, which only a language's `punctuation` sees).
    #[inline(always)]
    pub fn identifier(&mut self, pos: usize) -> usize {
        let mut p = pos;
        self.lex_ascii_identifier(&mut p);
        p
    }

    /// Unknown text at `pos`, up to the next byte that starts a token; reported, and kept as an error token.
    pub fn error(&mut self, pos: usize) -> usize {
        let mut p = pos;
        self.lex_error(&mut p);
        p
    }

    /// Reports `diag` at `len` bytes from `at`.
    pub fn report(&self, at: usize, len: usize, diag: Diag) {
        let bytes = self.text.as_bytes();
        self.use_source_emitter(|e| {
            e.error((bytes[at..].as_ptr(), len.max(1)), diag)
                .emit()
                .expect("should not fail")
        });
    }
}

impl<'a, L: Language> Lexer<'a, L> {
    fn new(
        text: &'a str,
        store: Arc<SharedValueStores>,
        source: Arc<SourceManager>,
        consumer: Arc<dyn Consumer>,
        codes: Arc<DiagnosticCodeRegistry>,
        byte_len: usize,
    ) -> Self {
        let buffer = TokenizedBuffer::with_capacity(
            store,
            source,
            (byte_len / 4).max(16),
            (byte_len / 32).max(8),
        );
        Self {
            text,
            buffer,
            line_index: LineIndex::default(),
            has_leading_space: false,
            newline_pending: false,
            open_groups: SmallVec::new(),
            has_mismatched_bracket: false,
            consumer: Arc::new(ErrorTrackingConsumer::new(consumer)),
            codes,
            overran: std::cell::Cell::new(false),
            chunk_mode: false,
            orphan_closers: Vec::new(),
            format_stack: SmallVec::new(),
            ascii_1_cache: [IdentifierId::INVALID; 128],
            small_int_cache: [IntId::INVALID; 128],
            ident_cache: FastMap::with_capacity((byte_len / 64).clamp(16, 4096)),
            int_cache: FastMap::default(),
            section_word: None,
        }
    }

    fn use_source_emitter<R>(&self, f: impl FnOnce(&Emitter<'_, (*const u8, usize)>) -> R) -> R {
        let converter = SourceBufferDiagnosticConverter::new(&self.buffer);
        let consumer = self.consumer.clone() as Arc<dyn Consumer>;
        f(&Emitter::with_registry(&consumer, &converter, self.codes.clone()))
    }

    fn use_token_emitter<R>(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer<L::Kind>,
        codes: &Arc<DiagnosticCodeRegistry>,
        f: impl FnOnce(&Emitter<'_, TokenIndex>) -> R,
    ) -> R {
        let converter = TokenDiagnosticConverter::new(buffer);
        let consumer = consumer.clone() as Arc<dyn Consumer>;
        f(&Emitter::with_registry(&consumer, &converter, codes.clone()))
    }

    // ---- lines ----

    /// Scans `bytes[start..end]` with portable 16-byte SIMD (`wide::u8x16`) to record every line start in one pass,
    /// avoiding per-line `memchr2` call overhead.
    fn scan_lines_simd(&mut self, start: usize, end: usize) {
        let bytes = self.text.as_bytes();
        self.buffer.add_line(LineInfo::new(start as u32, 0));
        let nl_v = u8x16::splat(b'\n');
        let cr_v = u8x16::splat(b'\r');
        let mut i = start;
        while i + 16 <= end {
            let chunk = u8x16::from(<[u8; 16]>::try_from(&bytes[i..i + 16]).unwrap());
            let mut mask = (chunk.simd_eq(nl_v) | chunk.simd_eq(cr_v)).to_bitmask() as u32;
            let mut next_i = i + 16;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                let pos = i + tz;
                let mut next = pos + 1;
                if unlikely(bytes[pos] == b'\r') && next < end && bytes[next] == b'\n' {
                    next += 1;
                    if tz + 1 < 16 {
                        mask &= !(1u32 << (tz + 1));
                    } else {
                        next_i += 1;
                    }
                }
                if next < end {
                    self.buffer.add_line(LineInfo::new(next as u32, 0));
                }
                mask &= mask - 1;
            }
            i = next_i;
        }
        while i < end {
            let term = bytes[i];
            i += 1;
            if term == b'\n' || term == b'\r' {
                if unlikely(term == b'\r') && i < end && bytes[i] == b'\n' {
                    i += 1;
                }
                if i < end {
                    self.buffer.add_line(LineInfo::new(i as u32, 0));
                }
            }
        }
        // a line start at the end, so the last line's end is known (the location converter and `get_line` both
        // expect a `start == end` entry)
        self.buffer.add_line(LineInfo::new(end as u32, 0));
        self.line_index = LineIndex::new(0);
    }

    fn make_lines(&mut self) {
        let text = self.text;
        if text.is_empty() {
            let info = LineInfo::default();
            self.line_index = self.buffer.add_line(info);
            return;
        }
        self.scan_lines_simd(0, text.len());
    }

    /// Lines of the chunk `start..end` (which starts and, unless it is the last, ends at a line start): one entry per
    /// line, then one for what follows the chunk, which the last newline advances to (the next chunk's first line, or
    /// the end of the file).
    fn make_chunk_lines(&mut self, start: usize, end: usize) {
        self.scan_lines_simd(start, end);
    }

    fn current_line(&self) -> LineIndex {
        self.line_index
    }

    fn next_line(&self) -> LineIndex {
        LineIndex::new(self.line_index.value() + 1)
    }

    fn next_line_info(&self) -> &LineInfo {
        /// What a line past the chunk looks like: it starts after everything.
        static PAST_END: LineInfo = LineInfo {
            start: u32::MAX,
            indent: 0,
        };
        match self.buffer.try_get_line_info(self.next_line()) {
            Some(info) => info,
            None => {
                self.overran.set(true);
                &PAST_END
            }
        }
    }

    fn current_line_info(&self) -> &LineInfo {
        self.buffer.get_line_info(self.current_line())
    }

    fn current_line_info_mut(&mut self) -> &mut LineInfo {
        self.buffer.get_line_info_mut(self.current_line())
    }

    fn note_whitespace(&mut self) {
        self.has_leading_space = true
    }

    #[inline(always)]
    fn skip_horizontal_whitespace(&self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        let mut p = *position;
        if p >= len || !matches!(bytes[p], b' ' | b'\t') {
            return;
        }
        p += 1;
        // Fast exit for the ~90% common single-space separator between tokens.
        if likely(p >= len || !matches!(bytes[p], b' ' | b'\t')) {
            *position = p;
            return;
        }
        // Portable 16-byte SIMD (`wide::u8x16`) for multi-space indentation runs.
        let spaces = u8x16::splat(b' ');
        while p + 16 <= len {
            let chunk = u8x16::from(<[u8; 16]>::try_from(&bytes[p..p + 16]).unwrap());
            let non_space = !(chunk.simd_eq(spaces).to_bitmask() as u16);
            if non_space != 0 {
                p += non_space.trailing_zeros() as usize;
                break;
            }
            p += 16;
        }
        while p < len && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
        *position = p;
    }

    #[inline]
    fn advance_to_line(&mut self, position: &mut usize, to_line_index: LineIndex) {
        debug_assert!(to_line_index >= self.current_line());
        if unlikely(to_line_index.value() as usize >= self.buffer.line_infos.len()) {
            // only a chunk can run out of lines; it is discarded
            self.overran.set(true);
            *position = self.text.len();
            return;
        }
        if to_line_index != self.line_index {
            self.newline_pending = true;
        }
        self.line_index = to_line_index;

        let offset = self.current_line_info().start;
        *position = offset as usize;
        self.skip_horizontal_whitespace(position);

        self.current_line_info_mut().indent = (*position - offset as usize) as u32;
    }

    #[inline(always)]
    fn lex_horizontal_whitespace(&mut self, position: &mut usize) {
        self.note_whitespace();
        self.skip_horizontal_whitespace(position);
    }

    #[inline(always)]
    fn lex_vertical_whitespace(&mut self, position: &mut usize) {
        self.note_whitespace();
        self.advance_to_line(position, self.next_line());
    }

    #[cold]
    #[inline(never)]
    fn lex_cr(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'\n') {
            self.lex_vertical_whitespace(position);
            return;
        }
        let is_lfcr = *position > 0 && bytes[*position - 1] == b'\n';
        let diagnostic = if is_lfcr {
            UnsupportedLfCrLineEnding::diag()
        } else {
            UnsupportedCrLineEnding::diag()
        };
        self.report(*position, 1, diagnostic);
        self.note_whitespace();
        *position += 1;
    }

    /// Everything before `end` has been consumed: makes the line holding its last byte the current one, giving each
    /// line entered its indent (the whitespace it starts with).
    fn enter_lines_through(&mut self, end: usize) {
        let last = end.saturating_sub(1);
        while (self.next_line_info().start as usize) <= last {
            self.newline_pending = true;
            self.line_index = self.next_line();
            let start = self.current_line_info().start as usize;
            let indent = self.text.as_bytes()[start..]
                .iter()
                .take_while(|&&b| matches!(b, b' ' | b'\t'))
                .count();
            self.current_line_info_mut().indent = indent as u32;
        }
    }

    fn line_start(&self, line: LineIndex) -> usize {
        self.buffer.line_infos[line.value() as usize].start as usize
    }

    // ---- comments ----

    #[cold]
    #[inline(never)]
    fn lex_comment(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        debug_assert!(bytes[*position] == b'/');
        match bytes.get(*position + 1) {
            Some(b'/') => self.lex_line_comment(position),
            Some(b'*') => self.lex_block_comment(position),
            _ => unreachable!("lex_comment called on non-comment"),
        }
    }

    /// Classifies a line comment starting at `pos` (`bytes[pos..pos+2] == b"//"`):
    /// - `////...` (4+ slashes) -> `Plain` (divider banner, never a doc comment)
    /// - `///` (followed by non-`/` or EOF) -> `OuterDoc`
    /// - `//!` -> `InnerDoc`
    /// - `//` -> `Plain`
    #[inline]
    fn classify_line_comment(bytes: &[u8], pos: usize) -> CommentKind {
        match bytes.get(pos + 2) {
            Some(b'/') if bytes.get(pos + 3) != Some(&b'/') => CommentKind::OuterDoc,
            Some(b'!') => CommentKind::InnerDoc,
            _ => CommentKind::Plain,
        }
    }

    /// `//`, `///`, or `//!` to the end of the line. On a line of its own, following lines that
    /// start with the same indent and the same [`CommentKind`] merge into one comment entry
    /// (allowing bare `///` / `//!` blank lines inside a doc block without merging across kinds).
    fn lex_line_comment(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        debug_assert!(bytes[*position] == b'/' && bytes[*position + 1] == b'/');

        let comment_start = *position;
        let line_info = self.current_line_info();
        let line_start = line_info.start as usize;
        let indent = line_info.indent as usize;
        let kind = Self::classify_line_comment(bytes, comment_start);

        if L::COMMENT_NEEDS_SPACE && kind == CommentKind::Plain {
            let has_space = bytes
                .get(comment_start + 2)
                .is_none_or(|&b| b.is_ascii_whitespace());
            if !has_space {
                self.report(comment_start + 2, 1, NoSpaceAfterCommentSlashes::diag());
            }
        }

        let mut line_index = self.next_line();
        if line_index.value() as usize >= self.buffer.line_infos.len() {
            self.overran.set(true);
            *position = bytes.len();
            return;
        }
        *position = self.line_start(line_index);

        // a trailing comment (code before it on the line) never continues onto the next lines
        let own_line = comment_start == line_start + indent;
        while own_line && *position + indent + 2 <= bytes.len() {
            if bytes[*position..*position + indent] != bytes[line_start..line_start + indent] {
                break;
            }
            let next_start = *position + indent;
            if bytes[next_start] != b'/' || bytes[next_start + 1] != b'/' {
                break;
            }
            if Self::classify_line_comment(bytes, next_start) != kind {
                break;
            }

            if line_index.value() as usize + 1 >= self.buffer.line_infos.len() {
                self.overran.set(true);
                break;
            }
            line_index = LineIndex::new(line_index.value() + 1);
            *position = self.line_start(line_index);
        }

        self.buffer.add_comment(
            kind,
            indent as u32,
            own_line,
            comment_start as u32,
            *position as u32,
        );
        self.advance_to_line(position, line_index);
    }

    /// `/* ... */`, nested.
    fn lex_block_comment(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        debug_assert!(bytes[*position] == b'/' && bytes[*position + 1] == b'*');

        let comment_start = *position;
        *position += 2;
        let mut depth: usize = 1;

        loop {
            let found = memchr2(b'*', b'/', &bytes[*position..]);
            let next = found.and_then(|i| bytes.get(*position + i + 1).copied());
            let (Some(i), Some(next)) = (found, next) else {
                self.report(comment_start, 2, UnterminatedBlockComment::diag());
                *position = bytes.len();
                self.enter_lines_through(*position);
                return;
            };
            *position += i;
            match (bytes[*position], next) {
                (b'*', b'/') => {
                    *position += 2;
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                (b'/', b'*') => {
                    *position += 2;
                    depth += 1;
                }
                // a lone `*` or `/`
                _ => *position += 1,
            }
        }
        self.buffer.add_comment(
            CommentKind::Plain,
            0,
            false,
            comment_start as u32,
            *position as u32,
        );
        // the lines it spans are behind us: the next newline continues from the line it ends on
        self.enter_lines_through(*position);
        self.note_whitespace();
    }

    // ---- numbers ----

    #[inline]
    fn lex_number_literal(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        let start = *position;
        let first = bytes[start];

        // the common case: a short ASCII decimal integer (`0`, `42`); leading zeros with more digits (`0123`, `0x`)
        // take the slow path
        let mut p = start + 1;
        let mut val: i64 = (first - b'0') as i64;
        if first != b'0' {
            while p < bytes.len() && bytes[p].is_ascii_digit() {
                if p - start >= 18 {
                    break;
                }
                val = val * 10 + (bytes[p] - b'0') as i64;
                p += 1;
            }
        }
        let next_b = bytes.get(p).copied().unwrap_or(0);
        let is_plain_int = p - start < 18
            && !next_b.is_ascii_alphanumeric()
            && next_b != b'_'
            && !(next_b == b'.' && L::can_form_real(self, start, p));
        if likely(is_plain_int) {
            *position = p;
            let id = if (0..128).contains(&val) {
                let cached = self.small_int_cache[val as usize];
                if cached.is_valid() {
                    cached
                } else {
                    let id = self.buffer.value_store.intern_int_i64(val);
                    self.small_int_cache[val as usize] = id;
                    id
                }
            } else {
                match self.int_cache.get(&val) {
                    Some(&id) => id,
                    None => {
                        let id = self.buffer.value_store.intern_int_i64(val);
                        self.int_cache.insert(val, id);
                        id
                    }
                }
            };
            self.token_with(L::INT_LITERAL, start, id.value());
            return;
        }

        self.lex_number_literal_slow(position);
    }

    #[cold]
    #[inline(never)]
    fn lex_number_literal_slow(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        let start = *position;
        let digits_end = start
            + bytes[start..]
                .iter()
                .take_while(|&&b| b.is_ascii_alphanumeric() || b == b'_')
                .count();
        let can_form_real = L::can_form_real(self, start, digits_end);
        let Some(literal) = NumberLiteral::lex(&self.text[start..], can_form_real) else {
            self.lex_error(position);
            return;
        };

        let size = literal.text().len();
        *position += size;

        let res = self.use_source_emitter(|emitter| literal.compute_value(emitter));
        match res {
            NumberLiteralParseResult::Int(integer) => {
                let index = self.buffer.value_store.intern_int(integer);
                self.token_with(L::INT_LITERAL, start, index.value());
            }
            NumberLiteralParseResult::Real {
                radix,
                mantissa,
                exponent,
            } => {
                let real = Real::new(mantissa, exponent, radix == Radix::Decimal);
                let index = self.buffer.value_store.intern_real(real);
                self.token_with(L::REAL_LITERAL, start, index.value());
            }
            NumberLiteralParseResult::UnrecoverableError => {
                self.token_with(L::ERROR, start, size as i32);
            }
        }
    }

    // ---- strings ----

    fn unterminated_string(&self, at: usize, len: usize, is_char: bool) {
        // a raw string ends at `"` and as many `#` as it starts with
        let text = &self.text[at..at + len];
        let hashes = text.bytes().take_while(|&b| b == b'#').count();
        let closing = format!("\"{}", "#".repeat(hashes));
        let (type_, terminator) = if is_char {
            ("character", "'")
        } else {
            ("string", closing.as_str())
        };
        let bytes = self.text.as_bytes();
        self.use_source_emitter(|e| {
            e.error((bytes[at..].as_ptr(), len), UnterminatedString::diag(type_))
                .fix(Fix::rel_insert(
                    len as u32,
                    terminator,
                    Some(format!("Insert `{terminator}` to close the {type_} literal")),
                ))
                .emit()
                .expect("should not fail")
        })
    }

    #[cold]
    #[inline(never)]
    fn lex_string_literal(&mut self, position: &mut usize) {
        self.lex_string_with_mode(position, StringMode::Plain);
    }

    #[cold]
    #[inline(never)]
    fn lex_string_with_mode(&mut self, position: &mut usize, mode: StringMode) {
        let Some(literal) = StringLiteral::lex_with(&self.text[*position..], mode) else {
            self.lex_error(position);
            return;
        };

        let start = *position;
        let text_brace = literal.unclosed_placeholder().map(|o| (start + o) as u32);
        if let Some(at) = text_brace {
            self.report(at as usize, literal.hash_level() + 1, UnclosedPlaceholder::diag());
        }

        // a format string with a placeholder: its text and its placeholders are lexed as format tokens, starting after
        // the opening `f` + `#*` + `"`
        if !literal.is_char() && literal.has_interpolation() {
            let f_prefix = usize::from(mode == StringMode::FString);
            let hashes = literal.hash_level();
            self.token(L::FORMAT_BEGIN, start);
            *position += f_prefix + hashes + 1;
            self.format_stack.push(FormatState {
                mode: Mode::Text,
                hole: false,
                depth: 0,
                begin: start as u32,
                hashes: hashes as u8,
                text_brace,
            });
            return;
        }
        let size = literal.text().len();
        *position += size;

        let column_start = start as u32 - self.current_line_info().start;

        if literal.is_char() {
            if !literal.is_terminated() {
                self.unterminated_string(start, size, true);
                self.token_with(L::ERROR, start, size as i32);
                return;
            }
            match self.use_source_emitter(|e| literal.compute_char_value(e)) {
                Some(value) => self.token_with(L::CHAR_LITERAL, start, value.value),
                None => self.token_with(L::ERROR, start, size as i32),
            };
            return;
        }

        if literal.is_multiline() {
            while (self.next_line_info().start as usize) < *position {
                self.line_index = self.next_line();
                self.current_line_info_mut().indent = column_start;
            }
        }

        if !literal.is_terminated() {
            self.unterminated_string(start, size, false);
            self.token_with(L::ERROR, start, size as i32);
            return;
        }

        let index = self.use_source_emitter(|e| {
            let value = literal.compute_value(e);
            self.buffer.value_store.string_literals().intern(&*value)
        });
        self.token_with(L::STRING_LITERAL, start, index.value());
    }

    /// The text of a format string up to its next placeholder or its end. In a string with N `#`, a placeholder opens
    /// with N `#` and `{`, an escape is `\` and N `#`, and the string ends at `"` and N `#`; any other `{`, `}`, `"` or
    /// `#` is text. The escapes are `\n`, `\t`, `\r`, `\0`, `\"`, `\'`, `\\`, `\{`, `\xNN` and `\u{N}`, as in a
    /// plain string; `\{` makes its group text up to the matching `}`. The token's payload is the text with them resolved.
    /// A format string is on one line.
    fn lex_format_text(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        let (hashes, text_brace) = self
            .format_stack
            .last()
            .map_or((0, None), |f| {
                (f.hashes as usize, f.text_brace.map(|b| b as usize))
            });
        let rust_braces = hashes == 0;
        let hashes_at = |at: usize| {
            hashes == 0
                || bytes
                    .get(at..at + hashes)
                    .is_some_and(|h| h.iter().all(|&b| b == b'#'))
        };
        let start = *position;
        let len = bytes.len();
        let mut owned: Option<String> = None;
        let mut run_start = start;
        let mut at = start;
        let nl_v = u8x16::splat(b'\n');
        let cr_v = u8x16::splat(b'\r');
        let quote_v = u8x16::splat(b'"');
        let slash_v = u8x16::splat(b'\\');
        let open_v = u8x16::splat(if hashes == 0 { b'{' } else { b'#' });
        let rbrace_v = u8x16::splat(b'}');
        enum End {
            Quote,
            Placeholder,
            Line,
        }
        let end = loop {
            // Portable 16-byte SIMD fast-skip over plain format text bytes (zero-copy when unescaped).
            while at + 16 <= len {
                let chunk = u8x16::from(<[u8; 16]>::try_from(&bytes[at..at + 16]).unwrap());
                let mut hit = chunk.simd_eq(nl_v)
                    | chunk.simd_eq(cr_v)
                    | chunk.simd_eq(quote_v)
                    | chunk.simd_eq(slash_v)
                    | chunk.simd_eq(open_v);
                if rust_braces {
                    hit |= chunk.simd_eq(rbrace_v);
                }
                let mask = hit.to_bitmask() as u32;
                if mask == 0 {
                    at += 16;
                } else {
                    at += mask.trailing_zeros() as usize;
                    break;
                }
            }
            let Some(&byte) = bytes.get(at) else {
                break End::Line;
            };
            match byte {
                b'\n' | b'\r' => break End::Line,
                b'"' if hashes_at(at + 1) => break End::Quote,
                // the `{` that never closes: text (reported with the string)
                b'{' | b'#' if text_brace == Some(at) => {
                    at += hashes + 1;
                }
                // Rust-style `{{` and `}}` literal brace escapes in `f"..."`
                b'{' if rust_braces && bytes.get(at + 1) == Some(&b'{') => {
                    let buf = owned.get_or_insert_with(String::new);
                    buf.push_str(&self.text[run_start..at]);
                    buf.push('{');
                    at += 2;
                    run_start = at;
                }
                b'}' if rust_braces && bytes.get(at + 1) == Some(&b'}') => {
                    let buf = owned.get_or_insert_with(String::new);
                    buf.push_str(&self.text[run_start..at]);
                    buf.push('}');
                    at += 2;
                    run_start = at;
                }
                b'}' if rust_braces => {
                    self.report(at, 1, UnmatchedFormatClose::diag());
                    let buf = owned.get_or_insert_with(String::new);
                    buf.push_str(&self.text[run_start..at]);
                    buf.push('}');
                    at += 1;
                    run_start = at;
                }
                b'{' if hashes == 0 => break End::Placeholder,
                b'#' if hashes > 0 && hashes_at(at) && bytes.get(at + hashes) == Some(&b'{') => {
                    break End::Placeholder;
                }
                b'\\' if hashes_at(at + 1) => {
                    let buf = owned.get_or_insert_with(String::new);
                    buf.push_str(&self.text[run_start..at]);
                    at = self.escape(at, 1 + hashes, buf);
                    run_start = at;
                }
                _ => {
                    at += 1;
                }
            }
        };
        if let Some(mut buf) = owned {
            buf.push_str(&self.text[run_start..at]);
            if !buf.is_empty() {
                let id = self.buffer.value_store.string_literals().intern(buf);
                self.token_with(L::FORMAT_TEXT, start, id.value());
            }
        } else if at > start {
            let id = self.buffer.value_store.string_literals().intern(&self.text[start..at]);
            self.token_with(L::FORMAT_TEXT, start, id.value());
        }
        *position = at.min(bytes.len());
        match end {
            End::Quote => {
                self.token(L::FORMAT_END, at);
                *position = at + 1 + hashes;
                self.format_stack.pop();
            }
            End::Placeholder => {
                *position = at + hashes;
                self.lex_opening_symbol_token(L::L_BRACE, position);
                if let Some(top) = self.format_stack.last_mut() {
                    top.mode = Mode::Expr;
                    top.depth = self.open_groups.len();
                }
            }
            // the line ended inside the string
            End::Line => {
                let begin = self
                    .format_stack
                    .pop()
                    .map_or(start as u32, |f| f.begin) as usize;
                self.unterminated_string(begin, at.min(bytes.len()) - begin, false);
            }
        }
    }

    /// One escape at `at` (`\`, then `prefix - 1` `#`): pushes what it stands for and returns where the text goes on.
    /// Unknown escapes (including `\{`) are reported with `E019`.
    fn escape(&mut self, at: usize, prefix: usize, text: &mut String) -> usize {
        let bytes = self.text.as_bytes();
        let after = at + prefix;
        let simple = match bytes.get(after) {
            Some(b'n') => Some('\n'),
            Some(b't') => Some('\t'),
            Some(b'r') => Some('\r'),
            Some(b'0') => Some('\0'),
            Some(&c @ (b'"' | b'\'' | b'\\')) => Some(c as char),
            _ => None,
        };
        if let Some(c) = simple {
            text.push(c);
            return after + 1;
        }
        let decoded = match bytes.get(after) {
            // `\xNN`: an ASCII byte
            Some(b'x') => bytes
                .get(after + 1..after + 3)
                .and_then(|h| std::str::from_utf8(h).ok())
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .filter(|&v| v < 0x80)
                .map(|v| (v as char, after + 3)),
            // `\u{N}`: a code point
            Some(b'u') if bytes.get(after + 1) == Some(&b'{') => {
                let digits = after + 2;
                bytes[digits..]
                    .iter()
                    .take(7)
                    .position(|&b| b == b'}')
                    .and_then(|close| {
                        u32::from_str_radix(&self.text[digits..digits + close], 16)
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| (c, digits + close + 1))
                    })
            }
            _ => None,
        };
        match decoded {
            Some((c, next)) => {
                text.push(c);
                next
            }
            None => {
                let end = self.text.ceil_char_boundary((after + 1).min(bytes.len()));
                if let Some(ch) = self.text.get(after..end).and_then(|s| s.chars().next()) {
                    self.report(after, end - after, UnknownEscapeSequence::diag(ch));
                }
                text.push_str(&self.text[at..end]);
                end
            }
        }
    }

    /// A placeholder's format spec up to its next hole (`{`), its end (`}`), or the end of the line. The spec is
    /// written as is: no escapes.
    fn lex_format_spec(&mut self, position: &mut usize, kind: L::Kind) {
        let bytes = self.text.as_bytes();
        let start = *position;
        let end = bytes[start..]
            .iter()
            .position(|&b| matches!(b, b'{' | b'}' | b'\n' | b'\r' | b'"'))
            .map_or(bytes.len(), |i| start + i);
        if end > start {
            let id = self
                .buffer
                .value_store
                .string_literals()
                .intern(&self.text[start..end]);
            self.token_with(kind, start, id.value());
        }
        *position = end;
        match bytes.get(end) {
            Some(b'}') => self.lex_closing_symbol_token(L::R_BRACE, position),
            Some(b'{') => {
                self.lex_opening_symbol_token(L::L_BRACE, position);
                let outer = *self.format_stack.last().expect("in a format string");
                self.format_stack.push(FormatState {
                    mode: Mode::Expr,
                    hole: true,
                    depth: self.open_groups.len(),
                    ..outer
                });
            }
            // the string ends inside the placeholder: the `}` is missing; one is put in so the string still ends here
            Some(b'"') if self.format_stack.last().is_some_and(|f| !f.hole) => {
                let hashes = self.format_stack.last().map_or(0, |f| f.hashes as usize);
                self.report(end, 1, Unterminated::diag("placeholder", "}"));
                let mut at = end;
                self.lex_closing_symbol_token(L::R_BRACE, &mut at);
                let closer = self.buffer.token_infos.len() - 1;
                self.buffer.recovery_tokens.set_growing(closer);
                self.token(L::FORMAT_END, end);
                self.format_stack.pop();
                *position = end + 1 + hashes;
            }
            // the line ended inside the placeholder
            _ => {
                while self.format_stack.last().is_some_and(|f| f.hole) {
                    self.format_stack.pop();
                }
                let begin = self.format_stack.pop().map_or(start, |f| f.begin as usize);
                self.unterminated_string(begin, end - begin, false);
            }
        }
    }

    /// Format strings still open at the end of the file are reported.
    fn close_format_strings(&mut self) {
        while let Some(open) = self.format_stack.pop() {
            if open.hole {
                continue;
            }
            let shown = &self.text[open.begin as usize..];
            let len = shown.find('\n').unwrap_or(shown.len());
            self.unterminated_string(open.begin as usize, len, false);
        }
    }

    // ---- brackets ----

    /// A `{`: a group, or the start of a section of another language ([`Language::SECTION`]).
    #[inline(always)]
    fn lex_brace(&mut self, position: &mut usize) {
        if let Some(section) = &L::SECTION
            && let Some((word, depth)) = self.section_word
            && depth == self.open_groups.len()
        {
            self.section_word = None;
            if let Some(begin) = (section.header)(&self.buffer, word) {
                *position = (section.lex)(self, *position, begin);
                return;
            }
        }
        self.lex_opening_symbol_token(L::L_BRACE, position);
    }

    /// Switches to the rules of the language `E` for the group whose `{` is at `start` (a section, `Language::SECTION`),
    /// and back after its `}`. `E` lexes into this buffer: a `begin` token, its own tokens, and `begin`'s closing kind
    /// after the `}`, the two a pair as brackets are. Its tokens are in place, with the file's indices and lines, so a
    /// parser of `E` reads them where they are (from the `{` to the `}`). Returns where the group ends.
    pub fn embed<E: Language<Kind = L::Kind>>(&mut self, start: usize, begin: L::Kind) -> usize {
        let end = begin.closing_symbol().expect("a section's begin token has a closing kind");
        let begin_at = self.token(begin, start);

        // `E`'s mode: the buffer, the line and the flags go over to its lexer and come back
        let consumer: Arc<dyn Consumer> = self.consumer.clone();
        let empty = TokenizedBuffer::new(self.buffer.value_store.clone(), self.buffer.source.clone());
        let mut lx = Lexer::<E>::new(self.text, empty.value_store.clone(), empty.source.clone(), consumer, self.codes.clone(), 0);
        lx.buffer = std::mem::replace(&mut self.buffer, empty);
        lx.chunk_mode = self.chunk_mode;
        lx.line_index = self.line_index;
        lx.has_leading_space = false;

        let bytes = self.text.as_bytes();
        let mut position = start;
        // the `{`, then up to the `}` that closes it
        while position < bytes.len() {
            let byte = bytes[position];
            lx.step(&mut position, byte);
            if lx.open_groups.is_empty() && lx.format_stack.is_empty() {
                break;
            }
        }
        lx.close_format_strings();
        // a group left open at the end of the file is this lexer's to report, with the rest
        if !lx.open_groups.is_empty() || lx.has_mismatched_bracket {
            self.has_mismatched_bracket = true;
        }
        if lx.overran.get() {
            self.overran.set(true);
        }
        self.buffer = std::mem::replace(
            &mut lx.buffer,
            TokenizedBuffer::new(self.buffer.value_store.clone(), self.buffer.source.clone()),
        );
        self.line_index = lx.line_index;
        self.has_leading_space = lx.has_leading_space;
        self.newline_pending = lx.newline_pending;

        let end_at = self.token(end, position);
        self.buffer.get_token_info_mut(begin_at).payload = end_at.value();
        self.buffer.get_token_info_mut(end_at).payload = begin_at.value();
        position
    }

    #[inline(always)]
    fn lex_opening_symbol_token(&mut self, kind: L::Kind, position: &mut usize) {
        debug_assert!(kind.is_opening_symbol());
        let token = self.token(kind, *position);
        self.open_groups.push(token);
        *position += 1;
    }

    #[inline(always)]
    fn lex_closing_symbol_token(&mut self, kind: L::Kind, position: &mut usize) {
        debug_assert!(kind.is_closing_symbol());
        let offset = *position;
        *position += 1;

        if unlikely(self.open_groups.is_empty()) {
            let token = self.token(kind, offset);
            if self.chunk_mode {
                self.orphan_closers.push(token);
            } else {
                self.has_mismatched_bracket = true;
            }
            return;
        }

        let opening_token = self.open_groups.pop().expect("not empty");
        let token = self.token_with(kind, offset, opening_token.value());

        let info = self.buffer.get_token_info(opening_token);
        if unlikely(info.kind != kind.opening_symbol().expect("a closing symbol")) {
            self.has_mismatched_bracket = true;
            self.buffer
                .get_token_info_mut(token)
                .set_opening_token_index(TokenIndex::INVALID);
            return;
        }

        self.buffer
            .get_token_info_mut(opening_token)
            .set_closing_token_index(token);

        // the `}` that ends a placeholder (back to the string's text) or a hole of a spec (back to the spec)
        if unlikely(kind == L::R_BRACE && !self.format_stack.is_empty())
            && let Some(top) = self.format_stack.last_mut()
            && top.mode != Mode::Text
            && self.open_groups.len() + 1 == top.depth
        {
            if top.hole {
                self.format_stack.pop();
                if let Some(spec) = self.format_stack.last_mut() {
                    spec.mode = Mode::Spec;
                }
            } else {
                top.mode = Mode::Text;
            }
        }
    }

    // ---- the file ----

    fn lex_file_start(&mut self, position: &mut usize) {
        debug_assert_eq!(*position, 0);
        self.token(L::FILE_START, 0);
        self.note_whitespace();

        debug_assert_eq!(self.current_line_info().start, 0);
        self.advance_to_line(position, LineIndex::new(0));
    }

    /// A `#!` line at the very start is whitespace.
    fn skip_shebang(&mut self, position: &mut usize) {
        if self.text.as_bytes().starts_with(b"#!") {
            *position = self.text.find('\n').map(|i| i + 1).unwrap_or(self.text.len());
            self.note_whitespace();
            self.advance_to_line(position, self.next_line());
        }
    }

    fn lex_file_end(&mut self, position: &mut usize) {
        debug_assert_eq!(*position, self.text.len());

        if self.current_line_info().start == *position as u32 && self.current_line().value() != 0 {
            self.line_index = LineIndex::new(self.current_line().value() - 1);
            *position -= 1;
        }

        self.note_whitespace();
        self.token(L::FILE_END, *position);
    }

    fn finalize(&mut self) {
        if self.has_mismatched_bracket || !self.open_groups.is_empty() {
            self.diagnose_and_fix_mismatched_brackets();
        }

        if self.buffer.token_infos.len() as isize > TokenIndex::MAX.value() as isize {
            let last_valid = TokenIndex::new(TokenIndex::MAX.value() - 1);
            Self::use_token_emitter(&self.consumer, &self.buffer, &self.codes, |e| {
                e.error(last_valid, TooManyTokens::diag())
                    .emit()
                    .expect("should not fail");
            });
            self.token(L::ERROR, TokenIndex::MAX.as_unsigned() as usize);
        }
    }

    // ---- names and unknown text ----

    #[inline(always)]
    fn lex_ascii_identifier(&mut self, position: &mut usize) {
        // 256-byte LUT: 1 for ASCII identifier-continue (`[A-Za-z0-9_$]`), 0 otherwise.
        // Single table lookup per byte with zero multi-branch range tests in the hot loop.
        const ID_CONT: [u8; 256] = {
            let mut t = [0u8; 256];
            let mut b = b'A';
            while b <= b'Z' {
                t[b as usize] = 1;
                b += 1;
            }
            b = b'a';
            while b <= b'z' {
                t[b as usize] = 1;
                b += 1;
            }
            b = b'0';
            while b <= b'9' {
                t[b as usize] = 1;
                b += 1;
            }
            t[b'_' as usize] = 1;
            t[b'$' as usize] = 1;
            t
        };
        let text = self.text;
        let bytes = text.as_bytes();
        let len = bytes.len();
        let start = *position;
        let mut p = start + 1;
        // Fast scalar LUT for short identifiers (most tokens are <= 8 bytes), kicking into portable
        // `wide::u8x16` SIMD for longer identifiers.
        let scalar_end = (start + 8).min(len);
        while p < scalar_end && ID_CONT[bytes[p] as usize] != 0 {
            p += 1;
        }
        if p == scalar_end {
            while p + 16 <= len {
                let chunk = u8x16::from(<[u8; 16]>::try_from(&bytes[p..p + 16]).unwrap());
                let stop_bits = !ascii_id_mask_16(chunk);
                if stop_bits != 0 {
                    p += stop_bits.trailing_zeros() as usize;
                    break;
                }
                p += 16;
            }
            while p < len && ID_CONT[bytes[p] as usize] != 0 {
                p += 1;
            }
        }
        if unlikely(p < len && bytes[p] >= 0x80) {
            p = start + scan_identifier_prefix(&bytes[start..]).len();
        }

        // `b'a'`: a byte literal
        if L::BYTE_LITERAL && p == start + 1 && bytes[start] == b'b' && bytes.get(p) == Some(&b'\'') {
            self.lex_byte_literal(position);
            return;
        }

        // `f"..."` / `f#"..."#`: Python-style interpolated format string
        if p == start + 1
            && bytes[start] == b'f'
            && bytes[p..].iter().find(|&&b| b != b'#') == Some(&b'"')
        {
            self.lex_string_with_mode(position, StringMode::FString);
            return;
        }

        *position = p;
        let word = &text[start..p];
        if let Some(kind) = L::word(word) {
            self.token(kind, start);
            return;
        }
        let id = self.intern(word);
        let token = self.token_with(L::IDENTIFIER, start, id.value());
        if let Some(section) = &L::SECTION
            && word == section.word
        {
            self.section_word = Some((token, self.open_groups.len()));
        }
    }

    /// `b'a'` / `b'\xFF'`: the char literal after a `b`, lexed as one char-literal token that starts at the `b` and
    /// carries the byte.
    #[cold]
    #[inline(never)]
    fn lex_byte_literal(&mut self, position: &mut usize) {
        let start = *position;
        let Some(literal) = StringLiteral::lex_with(&self.text[start + 1..], StringMode::Plain) else {
            self.lex_error(position);
            return;
        };
        let size = 1 + literal.text().len();
        *position += size;
        if !literal.is_terminated() {
            self.unterminated_string(start, size, true);
            self.token_with(L::ERROR, start, size as i32);
            return;
        }
        match self.use_source_emitter(|e| literal.compute_byte_value(e)) {
            Some(byte) => {
                let value: super::token_info::CharLiteralValue = char::from(byte).into();
                self.token_with(L::CHAR_LITERAL, start, value.value)
            }
            None => self.token_with(L::ERROR, start, size as i32),
        };
    }

    /// `` `name` ``: Kotlin/Swift-style backtick raw identifier.
    #[cold]
    #[inline(never)]
    fn lex_raw_identifier(&mut self, position: &mut usize) {
        let raw = L::RAW_IDENTIFIER.expect("only called when RAW_IDENTIFIER is Some");
        let text = self.text;
        let bytes = text.as_bytes();
        let start = *position;
        let body = start + 1;
        if bytes.get(body..).is_some_and(|rest| {
            rest.first() == Some(&b'_') || is_valid_id_start_byte_seq(rest)
        }) {
            let name_len = scan_identifier_prefix(&bytes[body..]).len();
            let name_end = body + name_len;
            if name_len > 0 && bytes.get(name_end) == Some(&b'`') {
                let id = self.intern(&text[body..name_end]);
                self.token_with(raw, start, id.value());
                *position = name_end + 1;
                return;
            }
        }
        let mut end = body;
        while let Some(&b) = bytes.get(end) {
            if b == b'\n' || b == b'\r' {
                break;
            }
            if b == b'`' {
                end += 1;
                break;
            }
            end += 1;
        }
        let len = end - start;
        self.token_with(L::ERROR, start, len as i32);
        self.report(start, len, InvalidRawIdentifier::diag());
        *position = end;
    }

    #[cold]
    #[inline(never)]
    fn lex_unicode(&mut self, position: &mut usize) {
        let text = self.text;
        let bytes = &text.as_bytes()[*position..];
        if !is_valid_id_start_byte_seq(bytes) {
            *position = L::punctuation(self, *position);
            return;
        }
        let start = *position;
        let len = scan_identifier_prefix(bytes).len();
        *position += len;
        let id = self.intern(&text[start..start + len]);
        self.token_with(L::IDENTIFIER, start, id.value());
    }

    #[cold]
    #[inline(never)]
    fn lex_error(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        let start = *position;

        // an unknown run ends where a token can start: a name, whitespace, a non-ASCII character, or a byte the
        // language starts a token with
        let end = bytes[start..]
            .iter()
            .position(|&b| {
                b.is_ascii_alphanumeric()
                    || matches!(b, b'_' | b' ' | b'\t' | b'\n' | b'\r')
                    || b >= 0x80
                    || matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'"' | b'\'' | b'/')
                    || L::starts_token(b)
            })
            .map(|i| start + i)
            .unwrap_or(bytes.len());
        // at least one character, never part of one
        let end = self
            .text
            .ceil_char_boundary(end.max(start + 1).min(bytes.len()));
        let len = end - start;

        self.token_with(L::ERROR, start, len as i32);
        self.report(start, len, UnrecognizedCharacters::diag());
        *position = end;
    }

    // ---- the loop ----

    fn lex_helper(&mut self, position: &mut usize) {
        let bytes = self.text.as_bytes();
        // a local, so it can stay in a register through the inlined step
        let mut pos = *position;
        while pos < bytes.len() {
            let byte = bytes[pos];
            self.step(&mut pos, byte);
        }
        *position = pos;
    }

    /// One token: in a format string, its text or spec; else what the first byte says.
    #[inline(always)]
    fn step(&mut self, position: &mut usize, byte: u8) {
        if unlikely(!self.format_stack.is_empty()) {
            match self.format_stack.last().map(|f| f.mode) {
                Some(Mode::Text) => return self.lex_format_text(position),
                Some(Mode::Spec) => {
                    let kind = L::FORMAT_SPEC.expect("only a language with format specs gets here");
                    return self.lex_format_spec(position, kind);
                }
                _ => {}
            }
            // the `:` that starts a placeholder's format spec: at the placeholder's own depth
            if L::FORMAT_SPEC.is_some()
                && byte == b':'
                && self.text.as_bytes().get(*position + 1) != Some(&b':')
                && let Some(top) = self.format_stack.last_mut()
                && top.mode == Mode::Expr
                && self.open_groups.len() == top.depth
            {
                top.mode = Mode::Spec;
            }
        }
        let bytes = self.text.as_bytes();
        match byte {
            b' ' | b'\t' => self.lex_horizontal_whitespace(position),
            b'\n' => self.lex_vertical_whitespace(position),
            b'\r' => self.lex_cr(position),
            b'a'..=b'z' | b'A'..=b'Z' => self.lex_ascii_identifier(position),
            b'0'..=b'9' => self.lex_number_literal(position),
            b'(' => self.lex_opening_symbol_token(L::L_PAREN, position),
            b')' => self.lex_closing_symbol_token(L::R_PAREN, position),
            b'{' => self.lex_brace(position),
            b'}' => self.lex_closing_symbol_token(L::R_BRACE, position),
            b'[' => match L::bracket_token(self, *position) {
                Some(next) => *position = next,
                None => self.lex_opening_symbol_token(L::L_BRACKET, position),
            },
            b']' => self.lex_closing_symbol_token(L::R_BRACKET, position),
            b'/' if matches!(bytes.get(*position + 1), Some(b'/' | b'*')) => self.lex_comment(position),
            b'"' | b'\'' => self.lex_string_literal(position),
            // `#"..."#`, `##"..."##`: a raw string; a `#` before a quote is never a token of its own
            b'#' if bytes[*position..].iter().find(|&&b| b != b'#') == Some(&b'"') => {
                self.lex_string_literal(position)
            }
            // `` `name` ``: Kotlin/Swift-style raw identifier
            b'`' if L::RAW_IDENTIFIER.is_some() => self.lex_raw_identifier(position),
            0x80..=0xFF => self.lex_unicode(position),
            _ => *position = L::punctuation(self, *position),
        }
    }

    // ---- bracket recovery ----

    fn diagnose_and_fix_mismatched_brackets(&mut self) {
        let consumer = self.consumer.clone();
        let codes = self.codes.clone();
        let mut fixes = ErrorRecoveryBuffer::<L> {
            buffer: &mut self.buffer,
            new_tokens: smallvec![],
            any_error_token: false,
        };

        self.open_groups.clear();

        let token_count = fixes.buffer.token_infos.len();
        for i in 0..token_count {
            let token = TokenIndex::new(i as i32);
            let kind = fixes.buffer.get_kind(token);

            if kind.is_opening_symbol() {
                self.open_groups.push(token);
                continue;
            }
            if !kind.is_closing_symbol() {
                continue;
            }

            // the innermost opener of this kind
            let opening_pos = self.open_groups.iter().rposition(|&opening_token| {
                fixes
                    .buffer
                    .get_token_info(opening_token)
                    .kind
                    .closing_symbol()
                    == Some(kind)
            });

            let Some(opening_pos) = opening_pos else {
                // no opener: this closer is unmatched
                Self::diagnose(&consumer, fixes.buffer, &codes, token, false);
                fixes.replace_with_error(token);
                continue;
            };

            // every group opened after it has no closer: close them innermost-first (LIFO) before this token
            let unmatched: SmallVec<[TokenIndex; 2]> =
                self.open_groups[opening_pos + 1..].iter().copied().rev().collect();
            for &unclosed in &unmatched {
                Self::diagnose(&consumer, fixes.buffer, &codes, unclosed, true);
                let closing = fixes
                    .buffer
                    .get_token_info(unclosed)
                    .kind
                    .closing_symbol()
                    .expect("an opening symbol has a closing one");
                fixes.insert_before(token, closing);
            }
            self.open_groups.truncate(opening_pos);
        }

        // groups never closed anywhere: there is no good place for a closer, so the opener becomes an error token
        let remaining: SmallVec<[TokenIndex; 2]> = self.open_groups.drain(..).collect();
        for token in remaining {
            Self::diagnose(&consumer, fixes.buffer, &codes, token, true);
            fixes.replace_with_error(token);
        }

        debug_assert!(
            fixes.any_error_token || !fixes.new_tokens.is_empty(),
            "diagnose_and_fix_mismatched_brackets: didn't find anything to fix"
        );

        fixes.apply();
        fixes.fix_token_cross_refs();
    }

    fn diagnose(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer<L::Kind>,
        codes: &Arc<DiagnosticCodeRegistry>,
        token: TokenIndex,
        opening: bool,
    ) {
        Self::use_token_emitter(consumer, buffer, codes, |e| {
            let diag = if opening {
                UnmatchedOpening::diag()
            } else {
                UnmatchedClosing::diag()
            };
            e.error(token, diag).emit().expect("should not fail");
        });
    }
}

struct ErrorRecoveryBuffer<'a, L: Language> {
    buffer: &'a mut TokenizedBuffer<L::Kind>,
    new_tokens: SmallVec<[(TokenIndex, TokenInfo<L::Kind>); 2]>,
    any_error_token: bool,
}

impl<L: Language> ErrorRecoveryBuffer<'_, L> {
    fn insert_before(&mut self, token_index: TokenIndex, kind: L::Kind) {
        let index = token_index.value() as usize;
        debug_assert!(index > 0, "cannot insert token before file start.");
        debug_assert!(
            index < self.buffer.token_infos.len(),
            "cannot insert token after file end."
        );
        debug_assert!(
            self.new_tokens
                .last()
                .is_none_or(|(i, _)| *i <= token_index),
            "insertion is performed out of order"
        );

        let insert_leading_space = self.buffer.has_trailing_space(token_index);
        let token_after = TokenIndex::new(index as i32 - 1);
        let prev_info = self.buffer.get_token_info(token_after);
        let offset = prev_info.offset + self.buffer.get_token_text(token_after).len() as u32;
        self.new_tokens.push((
            token_index,
            TokenInfo {
                kind,
                has_leading_space: insert_leading_space,
                has_newline_before: false,
                offset,
                payload: 0,
            },
        ));
    }

    fn replace_with_error(&mut self, index: TokenIndex) {
        let len = self.buffer.get_token_text(index).len();
        let info = self.buffer.get_token_info_mut(index);
        info.kind = L::ERROR;
        info.payload = len as i32;
        self.any_error_token = true;
    }

    fn apply(&mut self) {
        let old_tokens = std::mem::take(&mut self.buffer.token_infos);
        let new_size = old_tokens.len() + self.new_tokens.len();
        self.buffer.token_infos.reserve(new_size);
        self.buffer.recovery_tokens.resize(new_size);

        let mut old_iter = old_tokens.iter().enumerate();
        let mut old_current = old_iter.next();

        for (next_offset, info) in &self.new_tokens {
            let next_offset = next_offset.value() as usize;

            while let Some((idx, old_info)) = old_current {
                if idx >= next_offset {
                    break;
                }
                self.buffer.token_infos.push(*old_info);
                old_current = old_iter.next();
            }

            let inserted_index = self.buffer.token_infos.len();
            self.buffer.token_infos.push(*info);
            self.buffer.recovery_tokens.set(inserted_index);
        }

        if let Some((_, old_info)) = old_current {
            self.buffer.token_infos.push(*old_info);
        }
        for (_, old_info) in old_iter {
            self.buffer.token_infos.push(*old_info);
        }
    }

    fn fix_token_cross_refs(&mut self) {
        let mut open_groups: SmallVec<[TokenIndex; 4]> = smallvec![];
        for i in 0..self.buffer.token_infos.len() {
            let close_token = TokenIndex::new(i as i32);
            let kind = self.buffer.token_infos[i].kind;
            if kind.is_opening_symbol() {
                open_groups.push(close_token);
            } else if kind.is_closing_symbol() {
                let open_token = open_groups.pop().expect("failed to balance brackets");
                assert!(
                    Some(kind) == self.buffer.get_token_info(open_token).kind.closing_symbol(),
                    "failed to balance brackets"
                );

                self.buffer
                    .get_token_info_mut(open_token)
                    .set_closing_token_index(close_token);
                self.buffer
                    .get_token_info_mut(close_token)
                    .set_opening_token_index(open_token);
            }
        }
    }
}
