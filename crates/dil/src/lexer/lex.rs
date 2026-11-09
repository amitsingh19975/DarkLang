use std::sync::Arc;

use dark_lang_common::{
    index::Index,
    lexer::{
        char_utils::{is_valid_id_start_byte_seq, scan_identifier_prefix},
        number_literal::{NumberLiteral, NumberLiteralParseResult},
        source_manager::SourceManager,
        string_literal::StringLiteral,
        token_buffer::{
            LineIndex, LineInfo, SourceBufferDiagnosticConverter, TokenDiagnosticConverter,
            TokenIndex, TokenKind,
        },
    },
    likely::{likely, unlikely},
    value_store::{Radix, Real, SharedValueStores},
};
use dark_lang_diagnostics::{
    basic::Fix,
    code_registry::DiagnosticCodeRegistry,
    consumer::{Consumer, ErrorTrackingConsumer},
    emitter::Emitter,
    errors::diganostic_error::{
        NoSpaceAfterCommentSlashes, TooManyTokens, UnmatchedClosing, UnmatchedOpening,
        UnrecognizedCharacters, UnsupportedCrLineEnding, UnsupportedLfCrLineEnding,
        UnterminatedBlockComment, UnterminatedString,
    },
};
use memchr::memchr2;
use smallvec::{SmallVec, smallvec};

use super::tokens::IrTokenKind;
use crate::parser::cst::parallel::ParallelConfig;

pub(crate) type TokenizedBuffer =
    dark_lang_common::lexer::token_buffer::TokenizedBuffer<IrTokenKind>;
pub(crate) type TokenInfo = dark_lang_common::lexer::token_info::TokenInfo<IrTokenKind>;

pub fn lex<'a>(
    store: Arc<SharedValueStores>,
    source_buffer: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> TokenizedBuffer {
    lex_with(
        store,
        source_buffer,
        consumer,
        codes,
        &ParallelConfig::default(),
    )
}

/// [`lex`] with control over when to lex on several threads. The buffer is the same either way,
/// value ids included.
pub fn lex_with(
    store: Arc<SharedValueStores>,
    source_buffer: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    cfg: &ParallelConfig,
) -> TokenizedBuffer {
    if let Some(buffer) = super::parallel::lex_parallel(&store, &source_buffer, &codes, cfg) {
        return buffer;
    }
    Lexer::new(store, source_buffer, consumer, codes).lex()
}

type LexFn<'a> = fn(&mut Lexer, &'a str, &mut usize) -> LexResult;

const fn build_dispatch<'a>() -> [LexFn<'a>; 256] {
    let mut t: [LexFn<'a>; 256] = [Lexer::lex_error; 256];

    t[b' ' as usize] = Lexer::lex_horizontal_whitespace;
    t[b'\t' as usize] = Lexer::lex_horizontal_whitespace;
    t[b'\n' as usize] = Lexer::lex_vertical_whitespace;
    t[b'\r' as usize] = Lexer::lex_cr;

    // comments or slash
    t[b'/' as usize] = Lexer::lex_comment_or_slash;

    // Symbols
    t[b'(' as usize] = Lexer::lex_symbol_token;
    t[b')' as usize] = Lexer::lex_symbol_token;
    t[b'[' as usize] = Lexer::lex_symbol_token;
    t[b']' as usize] = Lexer::lex_symbol_token;
    t[b'{' as usize] = Lexer::lex_symbol_token;
    t[b'}' as usize] = Lexer::lex_symbol_token;
    t[b'<' as usize] = Lexer::lex_symbol_token;
    t[b'>' as usize] = Lexer::lex_symbol_token;
    t[b',' as usize] = Lexer::lex_symbol_token;
    t[b':' as usize] = Lexer::lex_symbol_token;
    t[b'=' as usize] = Lexer::lex_symbol_token;
    t[b';' as usize] = Lexer::lex_symbol_token;
    t[b'?' as usize] = Lexer::lex_symbol_token;
    t[b'$' as usize] = Lexer::lex_symbol_token;
    t[b'.' as usize] = Lexer::lex_symbol_token;
    t[b'@' as usize] = Lexer::lex_symbol_token;
    t[b'!' as usize] = Lexer::lex_symbol_token;
    t[b'^' as usize] = Lexer::lex_symbol_token;
    t[b'#' as usize] = Lexer::lex_symbol_token;
    t[b'~' as usize] = Lexer::lex_symbol_token;
    t[b'%' as usize] = Lexer::lex_symbol_token;
    t[b'-' as usize] = Lexer::lex_symbol_token;
    t[b'+' as usize] = Lexer::lex_symbol_token;
    t[b'*' as usize] = Lexer::lex_symbol_token;

    // literals
    t[b'"' as usize] = Lexer::lex_string_literal;
    t[b'\'' as usize] = Lexer::lex_string_literal;

    let mut d = b'0';
    while d <= b'9' {
        t[d as usize] = Lexer::lex_number_literal;
        d += 1;
    }

    // ASCII letters
    let mut c = b'a';
    while c <= b'z' {
        t[c as usize] = Lexer::lex_keyword_or_identifier;
        c += 1;
    }
    c = b'A';
    while c <= b'Z' {
        t[c as usize] = Lexer::lex_keyword_or_identifier;
        c += 1;
    }

    // unicode lead bytes
    let mut u = 0x80usize;
    while u <= 0xFF {
        t[u] = Lexer::lex_keyword_or_identifier;
        u += 1;
    }

    t
}

static DISPATCH: [LexFn<'static>; 256] = build_dispatch();

pub(super) struct Lexer {
    buffer: TokenizedBuffer,
    line_index: LineIndex,
    has_leading_space: bool,
    open_groups: SmallVec<[TokenIndex; 2]>,
    has_mismatched_bracket: bool,
    consumer: Arc<ErrorTrackingConsumer>,
    diagnostic_codes: Arc<DiagnosticCodeRegistry>,
    /// Set when lexing a chunk needed lines past its own (a comment or string that crosses
    /// into the next chunk); the chunk is then not usable. Never set when lexing a whole file.
    overran: std::cell::Cell<bool>,
    /// The indent the first comment was added with (`add_comment` joins a comment that starts
    /// where the last ended, by that indent, which a join of chunks has to repeat).
    first_comment_indent: u32,
    /// Lexing a chunk of a file: a closing bracket with nothing open is not a mismatch but a
    /// link to be made when the chunks are joined (`orphan_closers`).
    chunk_mode: bool,
    orphan_closers: Vec<TokenIndex>,
    /// The format strings (`f"…"`) being lexed, innermost last: in the text between placeholders, or inside the braces of one.
    format_stack: SmallVec<[FormatState; 2]>,
}

/// Where the lexer is in a format string.
#[derive(Clone, Copy)]
struct FormatState {
    /// Between placeholders (else inside the braces of one, lexing ordinary tokens until the `}` that closes it).
    in_text: bool,
    /// `open_groups.len()` just after the `{` that opened the placeholder being lexed.
    depth: usize,
    /// Where the `f"` is, for the report of one that never ends.
    begin: u32,
}

impl Lexer {
    fn new(
        value_store: Arc<SharedValueStores>,
        source: Arc<SourceManager>,
        consumer: Arc<dyn Consumer>,
        codes: Arc<DiagnosticCodeRegistry>,
    ) -> Self {
        let buffer = TokenizedBuffer::new(value_store, source);
        Self {
            buffer,
            line_index: LineIndex::default(),
            has_leading_space: false,
            open_groups: smallvec![],
            has_mismatched_bracket: false,
            consumer: Arc::new(ErrorTrackingConsumer::new(consumer)),
            diagnostic_codes: codes,
            overran: std::cell::Cell::new(false),
            first_comment_indent: 0,
            chunk_mode: false,
            orphan_closers: Vec::new(),
            format_stack: SmallVec::new(),
        }
    }

    fn use_source_emitter<R>(&self, f: impl FnOnce(&Emitter<'_, (*const u8, usize)>) -> R) -> R {
        let converter = SourceBufferDiagnosticConverter::new(&self.buffer);
        let consumer = self.consumer.clone() as Arc<dyn Consumer>;
        return f(&Emitter::with_registry(
            &consumer,
            &converter,
            self.diagnostic_codes.clone(),
        ));
    }

    fn use_token_emitter<R>(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer,
        f: impl FnOnce(&Emitter<'_, TokenIndex>) -> R,
    ) -> R {
        let converter = TokenDiagnosticConverter::new(buffer);
        let consumer = consumer.clone() as Arc<dyn Consumer>;
        return f(&Emitter::with_registry(
            &consumer,
            &converter,
            dark_lang_diagnostics::code_registry(),
        ));
    }

    fn make_line(&mut self, source: &str) {
        if source.is_empty() {
            let info = LineInfo::default();
            self.line_index = self.buffer.add_line(info);
            return;
        }

        let bytes = source.as_bytes();
        // Absolute byte offset of the current line's start.
        let mut offset = 0usize;
        loop {
            self.buffer.add_line(LineInfo::new(offset as u32, 0));
            match memchr2(b'\r', b'\n', &bytes[offset..]) {
                Some(i) => {
                    let term = bytes[offset + i];
                    offset += i + 1;
                    if unlikely(term == b'\r') && bytes.get(offset).copied() == Some(b'\n') {
                        offset += 1;
                    }
                    // A terminator on the final byte leaves no trailing line; the
                    // EOF sentinel below covers it.
                    if offset == bytes.len() {
                        break;
                    }
                }
                // Unterminated final line.
                None => break,
            }
        }

        // Sentinel line-start at EOF so the last line's end is known (the
        // location converter and `get_line` both expect a `start == source.len()`
        // entry).
        self.buffer.add_line(LineInfo::new(bytes.len() as u32, 0));

        self.line_index = LineIndex::new(0);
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
        let index = self.next_line();
        match self.buffer.try_get_line_info(index) {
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

    fn add_lexed_token(&mut self, info: TokenInfo) -> TokenIndex {
        self.has_leading_space = false;
        return self.buffer.add_token(info);
    }

    fn lex_token(&mut self, kind: IrTokenKind, offset: u32) -> TokenIndex {
        debug_assert!(
            !matches!(
                kind,
                IrTokenKind::Identifier
                    | IrTokenKind::StringLiteral
                    | IrTokenKind::IntLiteral
                    | IrTokenKind::FloatLiteral
                    | IrTokenKind::CharLiteral
                    | IrTokenKind::Error
            ),
            "lex_token called with a kind that always requires a payload: {kind:?}"
        );
        let info = TokenInfo {
            kind,
            has_leading_space: self.has_leading_space,
            offset,
            payload: -1,
        };
        self.add_lexed_token(info)
    }

    fn lex_token_with_payload(
        &mut self,
        kind: IrTokenKind,
        offset: u32,
        payload: i32,
    ) -> TokenIndex {
        let info = TokenInfo {
            kind,
            has_leading_space: self.has_leading_space,
            offset,
            payload,
        };
        self.add_lexed_token(info)
    }

    fn skip_horizontal_whitespace(&mut self, source: &str, position: &mut usize) {
        let bytes = source.as_bytes();
        while *position < bytes.len() && matches!(bytes[*position as usize], b' ' | b'\t') {
            *position += 1
        }
    }

    fn advance_to_line(&mut self, source: &str, position: &mut usize, to_line_index: LineIndex) {
        debug_assert!(to_line_index >= self.current_line());
        if to_line_index.value() as usize >= self.buffer.line_infos.len() {
            // only a chunk can run out of lines; it is discarded
            self.overran.set(true);
            *position = source.len();
            return;
        }
        self.line_index = to_line_index;

        let info = self.current_line_info_mut();
        let offset = info.start;
        *position = offset as usize;
        self.skip_horizontal_whitespace(source, position);

        let info = self.current_line_info_mut();
        info.indent = (*position - offset as usize) as u32;
    }

    fn lex_horizontal_whitespace(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(matches!(bytes[*position], b' ' | b'\t'));
        self.note_whitespace();
        self.skip_horizontal_whitespace(source, position);
        LexResult::no_match()
    }

    fn lex_vertical_whitespace(&mut self, source: &str, position: &mut usize) -> LexResult {
        self.note_whitespace();
        self.advance_to_line(source, position, self.next_line());
        LexResult::no_match()
    }

    fn lex_cr(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'\n') {
            return self.lex_vertical_whitespace(source, position);
        }
        let is_lfcr = *position > 0 && bytes[*position - 1] == b'\n';
        self.use_source_emitter(|e| {
            let diagnostic = if is_lfcr {
                UnsupportedLfCrLineEnding::diag()
            } else {
                UnsupportedCrLineEnding::diag()
            };
            e.error((bytes[*position..].as_ptr(), 1), diagnostic)
                .emit()
                .expect("Should not fail")
        });

        self.note_whitespace();
        *position += 1;
        LexResult::no_match()
    }

    fn lex_comment_or_slash(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');

        if likely(*position + 1 < bytes.len()) && matches!(bytes[*position + 1], b'/' | b'*') {
            return self.lex_comment(source, position);
        }

        return self.lex_symbol_token(source, position);
    }

    fn lex_comment(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');
        match bytes.get(*position + 1) {
            Some(b'/') => self.lex_line_comment(source, position),
            Some(b'*') => self.lex_block_comment(source, position),
            _ => unreachable!("lex_comment called on non-comment"),
        }
    }

    fn lex_line_comment(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/' && bytes[*position + 1] == b'/');

        let comment_start = *position;
        let line_info = self.current_line_info();
        let line_start = line_info.start as usize;
        let indent = line_info.indent as usize;

        let has_space = bytes
            .get(*position + 2)
            .map_or(true, |&b| b.is_ascii_whitespace());

        if !has_space {
            self.use_source_emitter(|e| {
                e.error(
                    (bytes[*position + 2..].as_ptr(), 1),
                    NoSpaceAfterCommentSlashes::diag(),
                )
                .emit()
                .expect("Should not fail")
            });
        }

        let prefix_size = indent + if has_space { 3 } else { 2 };

        let mut line_index = self.next_line();
        if line_index.value() as usize >= self.buffer.line_infos.len() {
            self.overran.set(true);
            *position = bytes.len();
            return LexResult::new(true);
        }
        *position = self.line_start(line_index);

        // a trailing comment (code before it on the line) never continues onto the next lines
        let own_line = comment_start == line_start + indent;
        while own_line && *position + prefix_size <= bytes.len() {
            if bytes[*position..*position + prefix_size]
                != bytes[line_start..line_start + prefix_size]
            {
                break;
            }

            if line_index.value() as usize + 1 >= self.buffer.line_infos.len() {
                self.overran.set(true);
                break;
            }
            line_index = self.advance_line_index(line_index);
            *position = self.line_start(line_index);
        }

        if self.buffer.comments.is_empty() {
            self.first_comment_indent = indent as u32;
        }
        self.buffer
            .add_comment(indent as u32, comment_start as u32, *position as u32);
        self.advance_to_line(source, position, line_index);
        LexResult::new(true)
    }

    fn line_start(&self, line: LineIndex) -> usize {
        self.buffer.line_infos[line.value() as usize].start as usize
    }

    fn advance_line_index(&self, line: LineIndex) -> LineIndex {
        LineIndex::new(line.value() + 1)
    }

    fn lex_block_comment(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/' && bytes[*position + 1] == b'*');

        let comment_start = *position;
        *position += 2;
        let mut depth: usize = 1;

        loop {
            let Some(i) = memchr2(b'*', b'/', &bytes[*position..]) else {
                self.use_source_emitter(|e| {
                    e.error(
                        (bytes[comment_start..].as_ptr(), 2),
                        UnterminatedBlockComment::diag(),
                    )
                    .emit()
                    .expect("Should not fail")
                });
                *position = bytes.len();
                self.enter_lines_through(source, *position);
                return LexResult::no_match();
            };

            *position += i;

            let Some(&next) = bytes.get(*position + 1) else {
                self.use_source_emitter(|e| {
                    e.error(
                        (bytes[comment_start..].as_ptr(), 2),
                        UnterminatedBlockComment::diag(),
                    )
                    .emit()
                    .expect("Should not fail")
                });
                *position = bytes.len();
                self.enter_lines_through(source, *position);
                return LexResult::no_match();
            };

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
                // Lone '*' or '/' that isn't part of a meaningful sequence.
                _ => {
                    *position += 1;
                }
            }
        }
        if self.buffer.comments.is_empty() {
            self.first_comment_indent = 0;
        }
        self.buffer
            .add_comment(0, comment_start as u32, *position as u32);
        // the lines it spans are behind us: the next newline continues from the line it ends on
        self.enter_lines_through(source, *position);
        self.note_whitespace();
        LexResult::new(true)
    }

    /// Everything before `end` has been consumed: makes the line holding its last byte the
    /// current one, giving each line entered its indent (the whitespace it starts with).
    fn enter_lines_through(&mut self, source: &str, end: usize) {
        let last = end.saturating_sub(1);
        while (self.next_line_info().start as usize) <= last {
            self.line_index = self.next_line();
            let start = self.current_line_info().start as usize;
            let indent = source.as_bytes()[start..]
                .iter()
                .take_while(|&&b| matches!(b, b' ' | b'\t'))
                .count();
            self.current_line_info_mut().indent = indent as u32;
        }
    }

    fn can_form_real_literal(&self) -> bool {
        if self.has_leading_space {
            return true;
        }

        match self.buffer.token_infos.last() {
            Some(info) => {
                // Glued to a sigil or a name (`#2.5`, `%1.2`, `a.1.2`) the dots separate
                // path components, so only operators, separators and openers let a real
                // form: `[1.0, 2.0]`, `<0.5>`, `(1.5)`, `k = 2.5`, `-1.5`.
                matches!(
                    info.kind,
                    IrTokenKind::Dot
                        | IrTokenKind::Arrow
                        | IrTokenKind::Plus
                        | IrTokenKind::Minus
                        | IrTokenKind::LBracket
                        | IrTokenKind::LParen
                        | IrTokenKind::LBrace
                        | IrTokenKind::LAngle
                        | IrTokenKind::Comma
                        | IrTokenKind::Colon
                        | IrTokenKind::Eq
                        | IrTokenKind::Semi
                        | IrTokenKind::Star
                        | IrTokenKind::Divide
                )
            }
            None => false,
        }
    }

    fn lex_number_literal(&mut self, source: &str, position: &mut usize) -> LexResult {
        let Some(literal) = NumberLiteral::lex(&source[*position..], self.can_form_real_literal())
        else {
            return self.lex_error(source, position);
        };

        let start_offset = *position as u32;
        let size = literal.text().len();
        *position += size;

        let res = self.use_source_emitter(|emitter| literal.compute_value(emitter));

        LexResult::from_token(match res {
            NumberLiteralParseResult::Int(integer) => {
                let index = self.buffer.value_store.intern_int(integer);
                self.lex_token_with_payload(IrTokenKind::IntLiteral, start_offset, index.value())
            }
            NumberLiteralParseResult::Real {
                radix,
                mantissa,
                exponent,
            } => {
                let real = Real::new(mantissa, exponent, radix == Radix::Decimal);
                let index = self.buffer.value_store.intern_real(real);
                self.lex_token_with_payload(IrTokenKind::FloatLiteral, start_offset, index.value())
            }
            NumberLiteralParseResult::UnrecoverableError => {
                // the payload of an error token is its length in the source
                self.lex_token_with_payload(IrTokenKind::Error, start_offset, size as i32)
            }
        })
    }

    fn undeterminated_string(&self, loc: (*const u8, usize), is_char: bool) {
        let (type_, terminator) = if is_char {
            ("character", "'")
        } else {
            ("string", "\"")
        };
        self.use_source_emitter(|e| {
            e.error(loc, UnterminatedString::diag(type_))
                .fix(Fix::rel_insert(
                    loc.1 as u32,
                    terminator,
                    Some(format!(
                        "Insert `{terminator}` to close the {type_} literal"
                    )),
                ))
                .emit()
                .expect("should not fail")
        })
    }

    fn lex_string_literal(&mut self, source: &str, position: &mut usize) -> LexResult {
        let Some(literal) = StringLiteral::lex(&source[*position..]) else {
            return self.lex_error(source, position);
        };

        let start_offset = *position as u32;
        let size = literal.text().len();
        *position += size;

        let column_start = start_offset - self.current_line_info().start;

        let lex_err = |this: &mut Self| {
            this.lex_token_with_payload(
                IrTokenKind::Error,
                start_offset,
                literal.text().len() as i32,
            )
        };

        if literal.is_char() {
            if !literal.is_terminated() {
                self.undeterminated_string((literal.text().as_ptr(), literal.text().len()), true);
                return lex_err(self).into();
            }

            if let Some(value) = self.use_source_emitter(|e| literal.compute_char_value(e)) {
                return self
                    .lex_token_with_payload(IrTokenKind::CharLiteral, start_offset, value.value)
                    .into();
            }
            return lex_err(self).into();
        }

        if literal.is_multiline() {
            while (self.next_line_info().start as usize) < *position {
                self.line_index = self.next_line();
                self.current_line_info_mut().indent = column_start;
            }
        }

        if !literal.is_terminated() {
            self.undeterminated_string((literal.text().as_ptr(), literal.text().len()), false);
            return lex_err(self).into();
        }

        let value = self.use_source_emitter(|e| literal.compute_value(&self.buffer.allocator, e));
        let index = self.buffer.value_store.string_literals().intern(value);
        self.lex_token_with_payload(IrTokenKind::StringLiteral, start_offset, index.value())
            .into()
    }

    fn lex_one_char_symbol_token(
        &mut self,
        source: &str,
        kind: IrTokenKind,
        position: &mut usize,
    ) -> LexResult {
        debug_assert!(!kind.is_error());
        debug_assert!(kind.fixed_spelling().chars().count() == 1);
        debug_assert!(
            source[*position..].starts_with(kind.fixed_spelling()),
            "Source text starts with {} instead of {} of incoming token kind {}",
            &source[*position
                ..(*position + kind.fixed_spelling().len().min(source.len() - *position))],
            kind.fixed_spelling(),
            kind
        );

        let token = self.lex_token(kind, *position as u32);
        *position += kind.fixed_spelling().len();
        return LexResult::from_token(token);
    }

    fn lex_opening_symbol_token(
        &mut self,
        source: &str,
        kind: IrTokenKind,
        position: &mut usize,
    ) -> LexResult {
        debug_assert!(kind.is_opening_symbol());
        debug_assert!(kind.fixed_spelling().chars().count() == 1);
        debug_assert!(
            source[*position..].starts_with(kind.fixed_spelling()),
            "Source text starts with {} instead of {} of incoming token kind {}",
            &source[*position
                ..(*position + kind.fixed_spelling().len().min(source.len() - *position))],
            kind.fixed_spelling(),
            kind
        );

        let token = self.lex_token(kind, *position as u32);
        self.open_groups.push(token);
        *position += kind.fixed_spelling().len();
        return LexResult::from_token(token);
    }

    fn lex_closing_symbol_token(
        &mut self,
        source: &str,
        kind: IrTokenKind,
        position: &mut usize,
    ) -> LexResult {
        debug_assert!(kind.is_closing_symbol());
        debug_assert!(kind.fixed_spelling().chars().count() == 1);
        debug_assert!(
            source[*position..].starts_with(kind.fixed_spelling()),
            "Source text starts with {} instead of {} of incoming token kind {}",
            &source[*position
                ..(*position + kind.fixed_spelling().len().min(source.len() - *position))],
            kind.fixed_spelling(),
            kind
        );

        let offset = *position as u32;
        *position += kind.fixed_spelling().len();

        if unlikely(self.open_groups.is_empty()) {
            let token = self.lex_token(kind, offset);
            if self.chunk_mode {
                self.orphan_closers.push(token);
            } else {
                self.has_mismatched_bracket = true;
            }
            return LexResult::from_token(token);
        }

        let opening_token = self.open_groups.pop().unwrap();
        let token = self.lex_token_with_payload(kind, offset, opening_token.value());

        let info = self.buffer.get_token_info(opening_token);
        if unlikely(info.kind != kind.opening_symbol().expect("is valid opening character")) {
            self.has_mismatched_bracket = true;
            self.buffer
                .get_token_info_mut(token)
                .set_opening_token_index(TokenIndex::INVALID);
            return LexResult::from_token(token);
        }

        self.buffer
            .get_token_info_mut(opening_token)
            .set_closing_token_index(token);

        // the `}` that ends a placeholder: back to the text of the format string
        if kind == IrTokenKind::RBrace {
            if let Some(top) = self.format_stack.last_mut() {
                if !top.in_text && self.open_groups.len() + 1 == top.depth {
                    top.in_text = true;
                }
            }
        }

        return LexResult::from_token(token);
    }

    fn lex_file_start(&mut self, source: &str, position: &mut usize) {
        debug_assert_eq!(*position, 0);
        self.lex_token(IrTokenKind::FileStart, 0);
        self.note_whitespace();

        debug_assert_eq!(self.current_line_info().start, 0);
        self.advance_to_line(source, position, LineIndex::new(0));
    }

    fn lex_file_end(&mut self, source: &str, position: &mut usize) {
        debug_assert_eq!(*position, source.len());

        if self.current_line_info().start == *position as u32 && self.current_line().value() != 0 {
            self.line_index = LineIndex::new(self.current_line().value() - 1);
            *position -= 1;
        }

        self.note_whitespace();
        self.lex_token(IrTokenKind::FileEnd, *position as u32);
    }

    fn finilize(&mut self) {
        if self.has_mismatched_bracket || !self.open_groups.is_empty() {
            self.diagnose_and_fix_mismatched_brackets();
        }

        if self.buffer.token_infos.len() as isize > TokenIndex::MAX.value() as isize {
            let last_valid = TokenIndex::new(TokenIndex::MAX.value() - 1);
            Self::use_token_emitter(&self.consumer, &self.buffer, |e| {
                e.error(last_valid, TooManyTokens::diag())
                    .emit()
                    .expect("should not fail");
            });

            self.lex_token(IrTokenKind::Error, TokenIndex::MAX.as_unsigned());
        }
    }

    fn lex_symbol_token(&mut self, source: &str, position: &mut usize) -> LexResult {
        let remaining: &str = &source[*position..];

        let (kind, len) = if remaining.starts_with("->") {
            (IrTokenKind::Arrow, 2)
        } else if remaining.starts_with("=>") {
            (IrTokenKind::FatArrow, 2)
        } else if remaining.starts_with("...") {
            (IrTokenKind::DotDotDot, 3)
        } else if remaining.starts_with("::") {
            (IrTokenKind::ColonColon, 2)
        } else if remaining.starts_with("<=") {
            (IrTokenKind::LAngleEq, 2)
        } else if remaining.starts_with(">=") {
            (IrTokenKind::RAngleEq, 2)
        } else {
            let kind = match remaining.as_bytes().first() {
                Some(b'(') => IrTokenKind::LParen,
                Some(b')') => IrTokenKind::RParen,
                Some(b'{') => IrTokenKind::LBrace,
                Some(b'}') => IrTokenKind::RBrace,
                Some(b'[') => IrTokenKind::LBracket,
                Some(b']') => IrTokenKind::RBracket,
                Some(b'<') => IrTokenKind::LAngle,
                Some(b'>') => IrTokenKind::RAngle,
                Some(b',') => IrTokenKind::Comma,
                Some(b':') => IrTokenKind::Colon,
                Some(b'=') => IrTokenKind::Eq,
                Some(b';') => IrTokenKind::Semi,
                Some(b'?') => IrTokenKind::Question,
                Some(b'$') => IrTokenKind::Dollar,
                Some(b'.') => IrTokenKind::Dot,
                Some(b'@') => IrTokenKind::At,
                Some(b'!') => IrTokenKind::Bang,
                Some(b'^') => IrTokenKind::Caret,
                Some(b'#') => IrTokenKind::Hash,
                Some(b'~') => IrTokenKind::Tilde,
                Some(b'%') => IrTokenKind::Percentage,
                Some(b'-') => IrTokenKind::Minus,
                Some(b'+') => IrTokenKind::Plus,
                Some(b'*') => IrTokenKind::Star,
                Some(b'/') => IrTokenKind::Divide,
                _ => IrTokenKind::Error,
            };

            if kind.is_opening_symbol() {
                return self.lex_opening_symbol_token(source, kind, position);
            }

            if kind.is_closing_symbol() {
                return self.lex_closing_symbol_token(source, kind, position);
            }

            return self.lex_one_char_symbol_token(source, kind, position);
        };
        let offset = *position as u32;
        *position += len;
        self.lex_token(kind, offset).into()
    }

    fn lex_keyword_or_identifier(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes: &[u8] = source[*position..].as_bytes();
        if !is_valid_id_start_byte_seq(bytes) {
            return self.lex_error(source, position).into();
        }

        let offset = *position as u32;
        let text = unsafe { std::str::from_utf8_unchecked(scan_identifier_prefix(bytes)) };
        *position += text.len();

        debug_assert!(!text.is_empty(), "must have at least one character");
        let kind = match text {
            "true" => IrTokenKind::TrueBoolLiteral,
            "false" => IrTokenKind::FalseBoolLiteral,
            _ => IrTokenKind::Error,
        };

        if !kind.is_error() {
            return self.lex_token(kind, offset).into();
        }

        // `f"`: a format string begins
        if text == "f" && bytes.get(1) == Some(&b'"') {
            *position += 1;
            let token = self.lex_token(IrTokenKind::FormatBegin, offset);
            self.format_stack.push(FormatState {
                in_text: true,
                depth: 0,
                begin: offset,
            });
            return token.into();
        }

        let id = self.buffer.value_store.identifiers().intern(text);
        return self
            .lex_token_with_payload(IrTokenKind::Identifier, offset, id.value())
            .into();
    }

    fn lex_error(&mut self, source: &str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        let start = *position;

        let end = bytes[start..]
            .iter()
            .position(|&b| {
                // Alphanumeric, underscore, and whitespace all start valid tokens.
                if b.is_ascii_alphanumeric() || b == b'_' || b == b'\t' || b == b'\n' || b == b'\r'
                {
                    return true;
                }
                // Non-ASCII lead bytes start a Unicode identifier.
                if b >= 0x80 {
                    return true;
                }
                // Any byte that begins a known symbol spelling stops the error.
                matches!(
                    b,
                    b'(' | b')'
                        | b'['
                        | b']'
                        | b'{'
                        | b'}'
                        | b','
                        | b';'
                        | b':'
                        | b'@'
                        | b'`'
                        | b'\''
                        | b'"'
                        | b'#'
                        | b'~'
                        | b'*'
                        | b'/'
                        | b'%'
                        | b'^'
                        | b'<'
                        | b'>'
                        | b'!'
                        | b'='
                        | b'.'
                        | b'?'
                        | b'$'
                        | b'+'
                        | b'-'
                )
            })
            .map(|i| start + i)
            .unwrap_or(bytes.len());

        let end = end.max(start + 1).min(bytes.len());
        let error_len = end - start;

        let offset = start as u32;
        let token = self.lex_token_with_payload(IrTokenKind::Error, offset, error_len as i32);

        self.use_source_emitter(|e| {
            e.error(
                (bytes[start..].as_ptr(), error_len),
                UnrecognizedCharacters::diag(),
            )
            .emit()
            .expect("should not fail");
        });

        *position = end;
        token.into()
    }

    fn lex(mut self) -> TokenizedBuffer {
        // SAFETY: Lexer cannot modify the token buffer and buffer should be pined stable address.
        let source: &'static str = unsafe { std::mem::transmute(self.buffer.source.as_str()) };
        debug_assert!(source.len() < i32::MAX as usize);

        self.make_line(source);

        let mut position = 0usize;

        self.lex_file_start(source, &mut position);

        // Skip shebang line — #! only valid at byte 0
        if source.as_bytes().starts_with(b"#!") {
            position = source.find('\n').map(|i| i + 1).unwrap_or(source.len());
            self.note_whitespace();
            self.advance_to_line(source, &mut position, self.next_line());
        }

        self.lex_helper(source, &mut position);

        self.finilize();

        if self.consumer.seen_error() {
            self.buffer.has_errors = true;
        }

        self.buffer
    }

    /// Lines of the chunk `start..end` (which starts and, unless it is the last, ends at a line
    /// start): one entry per line, then one for what follows the chunk, which the last newline
    /// advances to (the next chunk's first line, or the end of the file).
    fn make_chunk_lines(&mut self, source: &str, start: usize, end: usize) {
        let bytes = source.as_bytes();
        let mut offset = start;
        loop {
            self.buffer.add_line(LineInfo::new(offset as u32, 0));
            match memchr2(b'\r', b'\n', &bytes[offset..end]) {
                Some(i) => {
                    let term = bytes[offset + i];
                    offset += i + 1;
                    if unlikely(term == b'\r') && offset < end && bytes[offset] == b'\n' {
                        offset += 1;
                    }
                    if offset == end {
                        break;
                    }
                }
                None => break,
            }
        }
        self.buffer.add_line(LineInfo::new(end as u32, 0));
        self.line_index = LineIndex::new(0);
    }

    /// Lexes the chunk `start..end` of the file on its own (see `lexer::parallel`). Ids of
    /// values are the chunk's own (its buffer has its own store), and token indices are local.
    pub(super) fn lex_chunk(
        store: Arc<SharedValueStores>,
        source: Arc<SourceManager>,
        consumer: Arc<dyn Consumer>,
        codes: Arc<DiagnosticCodeRegistry>,
        start: usize,
        end: usize,
        first: bool,
        last: bool,
    ) -> ChunkLex {
        let mut lexer = Lexer::new(store, source, consumer, codes);
        lexer.chunk_mode = true;
        // SAFETY: as in `lex`: the buffer keeps the source alive and in place.
        let source: &'static str = unsafe { std::mem::transmute(lexer.buffer.source.as_str()) };
        debug_assert!(source.len() < i32::MAX as usize);

        lexer.make_chunk_lines(source, start, end);
        let lines = lexer.buffer.line_infos.len() - 1;

        let mut position = start;
        if first {
            lexer.lex_file_start(source, &mut position);
            if source.as_bytes().starts_with(b"#!") {
                position = source.find('\n').map(|i| i + 1).unwrap_or(source.len());
                lexer.note_whitespace();
                lexer.advance_to_line(source, &mut position, lexer.next_line());
            }
        } else {
            lexer.note_whitespace();
            lexer.advance_to_line(source, &mut position, LineIndex::new(0));
        }

        let bytes = source.as_bytes();
        while position < end {
            let byte = bytes[position];
            lexer.step(source, &mut position, byte);
        }
        // a format string that crosses the cut cannot be lexed on its own
        if !lexer.format_stack.is_empty() {
            lexer.overran.set(true);
        }
        if last {
            lexer.lex_file_end(source, &mut position);
        }

        // it ended where the next chunk starts, and the brackets inside it that it matched do
        // match (the ones left over are for the join to link)
        let clean = !lexer.overran.get()
            && !lexer.has_mismatched_bracket
            && (last || lexer.line_index.value() as usize == lines);
        ChunkLex {
            orphan_openers: std::mem::take(&mut lexer.open_groups).into_vec(),
            orphan_closers: std::mem::take(&mut lexer.orphan_closers),
            buffer: lexer.buffer,
            clean,
            lines,
            first_comment_indent: lexer.first_comment_indent,
        }
    }

    fn lex_helper(&mut self, source: &str, position: &mut usize) {
        let bytes = source.as_bytes();
        while *position < bytes.len() {
            self.step(source, position, bytes[*position]);
        }

        self.close_format_strings(source);
        self.lex_file_end(source, position);
    }

    /// One token: the text of a format string when inside one (between its placeholders), else what the first byte says.
    #[inline(always)]
    fn step(&mut self, source: &str, position: &mut usize, byte: u8) {
        if unlikely(self.format_stack.last().is_some_and(|f| f.in_text)) {
            self.lex_format_text(source, position);
            return;
        }
        // SAFETY: table has 256 entries; byte 0..=255.
        // transmute: 'static fn → 'a fn, safe — handlers only use 'a data.
        let f: LexFn = unsafe { std::mem::transmute(*DISPATCH.get_unchecked(byte as usize)) };
        f(self, source, position);
    }

    /// The text of a format string up to its next placeholder or its end. `{{` and `}}` are one brace each and `\"`, `\\`, `\n` and `\t` are escapes; the
    /// token's payload is the text with those resolved. A format string is on one line.
    fn lex_format_text(&mut self, source: &str, position: &mut usize) {
        let bytes = source.as_bytes();
        let start = *position;
        let mut text = String::new();
        let mut at = start;
        enum End {
            Quote,
            Placeholder,
            Stray,
            Line,
        }
        let end = loop {
            let Some(&byte) = bytes.get(at) else {
                break End::Line;
            };
            match byte {
                b'\n' | b'\r' => break End::Line,
                b'"' => break End::Quote,
                b'{' if bytes.get(at + 1) == Some(&b'{') => {
                    text.push('{');
                    at += 2;
                }
                b'{' => break End::Placeholder,
                b'}' if bytes.get(at + 1) == Some(&b'}') => {
                    text.push('}');
                    at += 2;
                }
                b'}' => break End::Stray,
                b'\\' => {
                    match bytes.get(at + 1) {
                        Some(b'n') => text.push('\n'),
                        Some(b't') => text.push('\t'),
                        Some(b'"') => text.push('"'),
                        Some(b'\\') => text.push('\\'),
                        Some(&other) => {
                            text.push('\\');
                            text.push(other as char);
                        }
                        None => text.push('\\'),
                    }
                    at += 2;
                }
                _ => {
                    let c = source[at..].chars().next().expect("a character");
                    text.push(c);
                    at += c.len_utf8();
                }
            }
        };
        if !text.is_empty() {
            let id = self.buffer.value_store.string_literals().intern(text);
            self.lex_token_with_payload(IrTokenKind::FormatText, start as u32, id.value());
        }
        *position = at.min(bytes.len());
        match end {
            End::Quote => {
                self.lex_token(IrTokenKind::FormatEnd, at as u32);
                *position = at + 1;
                self.format_stack.pop();
            }
            End::Placeholder => {
                self.lex_opening_symbol_token(source, IrTokenKind::LBrace, position);
                if let Some(top) = self.format_stack.last_mut() {
                    top.in_text = false;
                    top.depth = self.open_groups.len();
                }
            }
            // a `}` that closes nothing: an error token, and the text goes on
            End::Stray => {
                self.lex_token_with_payload(IrTokenKind::Error, at as u32, 1);
                *position = at + 1;
            }
            // the line ended inside the string
            End::Line => {
                let begin = self.format_stack.pop().map_or(start as u32, |f| f.begin) as usize;
                let shown = &source[begin..at.min(source.len())];
                self.undeterminated_string((shown.as_ptr(), shown.len()), false);
            }
        }
    }

    /// Format strings still open at the end of the file are reported.
    fn close_format_strings(&mut self, source: &str) {
        while let Some(open) = self.format_stack.pop() {
            let shown = &source[open.begin as usize..];
            let shown = &shown[..shown.find('\n').unwrap_or(shown.len())];
            self.undeterminated_string((shown.as_ptr(), shown.len()), false);
        }
    }

    fn diagnose_and_fix_mismatched_brackets(&mut self) {
        let consumer = self.consumer.clone();
        let mut fixes = ErrorRecoveryBuffer {
            buffer: &mut self.buffer,
            new_tokens: smallvec![],
            any_error_token: false,
        };

        self.open_groups.clear();

        let token_count = fixes.buffer.token_infos.len();
        let mut i = 0;
        while i < token_count {
            let token = TokenIndex::new(i as i32);
            let kind = fixes.buffer.get_kind(token);

            if kind.is_opening_symbol() {
                self.open_groups.push(token);
                i += 1;
                continue;
            }

            if !kind.is_closing_symbol() {
                i += 1;
                continue;
            }

            // Find the innermost matching opening symbol by scanning from the back.
            let opening_pos = self.open_groups.iter().rposition(|&opening_token| {
                fixes
                    .buffer
                    .get_token_info(opening_token)
                    .kind
                    .closing_symbol()
                    .map(|s| s == kind)
                    .unwrap_or(false)
            });

            let Some(opening_pos) = opening_pos else {
                // No matching opener — this closer is unmatched.
                Self::diagnose_unmatched_closing(&consumer, &fixes.buffer, token);
                fixes.replace_with_error(token);
                i += 1;
                continue;
            };

            // All groups opened after the matching opener have no matching closer.
            // Insert synthetic closing tokens for each of them before this token.
            let unmatched: SmallVec<[TokenIndex; 2]> = self.open_groups[opening_pos + 1..]
                .iter()
                .copied()
                .collect();

            for &unclosed in &unmatched {
                Self::diagnose_unmatched_opening(&consumer, &fixes.buffer, unclosed);
                let closing = fixes
                    .buffer
                    .get_token_info(unclosed)
                    .kind
                    .closing_symbol()
                    .expect("opening symbol must have a closing symbol");
                fixes.insert_before(token, closing);
            }

            // Remove the matched opener and everything after it.
            self.open_groups.truncate(opening_pos);

            i += 1;
        }

        // Any remaining open groups have no matching closer anywhere in the file.
        // Convert them to error tokens in place — we have no good location to
        // insert a synthetic closer.
        let remaining: SmallVec<[TokenIndex; 2]> = self.open_groups.drain(..).collect();
        for token in remaining {
            Self::diagnose_unmatched_opening(&consumer, &fixes.buffer, token);
            fixes.replace_with_error(token);
        }

        debug_assert!(
            fixes.any_error_token || !fixes.new_tokens.is_empty(),
            "diagnose_and_fix_mismatched_brackets: didn't find anything to fix"
        );

        fixes.apply();
        fixes.fix_token_cross_refs();
    }

    fn diagnose_unmatched_opening(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer,
        opening_token: TokenIndex,
    ) {
        Self::use_token_emitter(consumer, buffer, |e| {
            e.error(opening_token, UnmatchedOpening::diag())
                .emit()
                .expect("should not fail");
        });
    }

    fn diagnose_unmatched_closing(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer,
        opening_token: TokenIndex,
    ) {
        Self::use_token_emitter(consumer, buffer, |e| {
            e.error(opening_token, UnmatchedClosing::diag())
                .emit()
                .expect("should not fail");
        });
    }
}

/// One chunk of a file, lexed on its own.
pub(super) struct ChunkLex {
    /// Tokens (local indices, local value ids), the chunk's lines (plus the entry that follows
    /// it) and its comments.
    pub buffer: TokenizedBuffer,
    /// It ended where the next chunk starts, balanced, and stayed within its own lines. The
    /// caller also checks that nothing was reported.
    pub clean: bool,
    /// Lines in the chunk (the buffer holds one entry more).
    pub lines: usize,
    pub first_comment_indent: u32,
    /// Brackets (local token indices) opened and never closed in the chunk, and closed with
    /// nothing open: the first are closed by a later chunk, the second open in an earlier one.
    pub orphan_openers: Vec<TokenIndex>,
    pub orphan_closers: Vec<TokenIndex>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LexResult {
    formed_token: bool,
}

impl LexResult {
    fn new(formed_token: bool) -> Self {
        Self { formed_token }
    }

    fn from_token(_token_index: TokenIndex) -> Self {
        Self::new(true)
    }

    fn no_match() -> Self {
        Self::new(false)
    }
}

impl From<TokenIndex> for LexResult {
    fn from(value: TokenIndex) -> Self {
        LexResult::from_token(value)
    }
}

struct ErrorRecoveryBuffer<'a> {
    buffer: &'a mut TokenizedBuffer,
    new_tokens: SmallVec<[(TokenIndex, TokenInfo); 2]>,
    any_error_token: bool,
}

impl<'a> ErrorRecoveryBuffer<'a> {
    fn insert_before(&mut self, token_index: TokenIndex, kind: IrTokenKind) {
        let index = token_index.value() as usize;
        debug_assert!(index > 0, "cannot insert token before file start.");
        debug_assert!(
            index < self.buffer.token_infos.len(),
            "cannot insert token after file end."
        );
        debug_assert!(
            self.new_tokens
                .last()
                .map(|(i, _)| *i <= token_index)
                .unwrap_or(true),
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
                offset,
                payload: 0,
            },
        ));
    }

    fn replace_with_error(&mut self, index: TokenIndex) {
        let len = self.buffer.get_token_text(index).len();
        let info = self.buffer.get_token_info_mut(index);
        info.kind = IrTokenKind::Error;
        info.payload = len as i32;
        self.any_error_token = true;
    }

    fn apply(&mut self) {
        let old_tokens = std::mem::replace(&mut self.buffer.token_infos, smallvec![]);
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
