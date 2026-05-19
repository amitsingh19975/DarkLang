use std::sync::{Arc, RwLock};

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

pub(crate) type TokenizedBuffer<'a> =
    dark_lang_common::lexer::token_buffer::TokenizedBuffer<'a, IrTokenKind>;
pub(crate) type TokenInfo = dark_lang_common::lexer::token_info::TokenInfo<IrTokenKind>;

pub fn lex<'a>(
    store: Arc<RwLock<SharedValueStores>>,
    source_buffer: &'a SourceManager,
    consumer: Arc<dyn Consumer>,
) -> TokenizedBuffer<'a> {
    let tokens = Lexer::new(store, source_buffer, consumer).lex();
    tokens
}

type LexFn<'a> = fn(&mut Lexer<'a>, &'a str, &mut usize) -> LexResult;

const fn build_dispatch<'a>() -> [LexFn<'a>; 256] {
    let mut t: [LexFn<'a>; 256] = [Lexer::lex_error; 256];

    t[b' ' as usize] = Lexer::lex_horizontal_whitespace;
    t[b'\t' as usize] = Lexer::lex_horizontal_whitespace;
    t[b'\n' as usize] = Lexer::lex_vertical_whitespace;
    t[b'\r' as usize] = Lexer::lex_vertical_whitespace;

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

struct Lexer<'a> {
    buffer: TokenizedBuffer<'a>,
    line_index: LineIndex,
    has_leading_space: bool,
    open_groups: SmallVec<[TokenIndex; 2]>,
    has_mismatched_bracket: bool,
    consumer: Arc<ErrorTrackingConsumer>,
}

impl<'a> Lexer<'a> {
    fn new(
        value_store: Arc<RwLock<SharedValueStores>>,
        source: &'a SourceManager,
        consumer: Arc<dyn Consumer>,
    ) -> Self {
        let buffer = TokenizedBuffer::new(value_store, source);
        Self {
            buffer,
            line_index: LineIndex::default(),
            has_leading_space: false,
            open_groups: smallvec![],
            has_mismatched_bracket: false,
            consumer: Arc::new(ErrorTrackingConsumer::new(consumer)),
        }
    }

    fn use_source_emitter<R>(&self, f: impl FnOnce(&Emitter<'_, (*const u8, usize)>) -> R) -> R {
        let converter = SourceBufferDiagnosticConverter::new(&self.buffer);
        let consumer = self.consumer.clone() as Arc<dyn Consumer>;
        return f(&Emitter::new(&consumer, &converter));
    }

    fn use_token_emitter<R>(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer<'a>,
        f: impl FnOnce(&Emitter<'_, TokenIndex>) -> R,
    ) -> R {
        let converter = TokenDiagnosticConverter::new(buffer);
        let consumer = consumer.clone() as Arc<dyn Consumer>;
        return f(&Emitter::new(&consumer, &converter));
    }

    fn make_line(&mut self, source: &'a str) {
        if source.is_empty() {
            let info = LineInfo::default();
            self.line_index = self.buffer.add_line(info);
            return;
        }

        let mut bytes = source.as_bytes();
        let mut start = 0usize;
        let mut line_start = start;
        while !bytes.is_empty() {
            self.buffer.add_line(LineInfo::new(line_start as u32, 0));
            match memchr2(b'\r', b'\n', bytes) {
                Some(i) => {
                    let term = bytes[i];
                    start = i + 1;
                    bytes = &bytes[start..];
                    if unlikely(term == b'\r') && bytes.first().copied() == Some(b'\n') {
                        bytes = &bytes[1..];
                        start += 1;
                    }
                }
                None => {
                    start += bytes.len();
                    bytes = &bytes[0..0];
                }
            };
            line_start += start;
        }

        // Last line ends with the offset equals to the source length
        self.buffer.add_line(LineInfo::new(line_start as u32, 0));

        if start != source.len() {
            self.buffer.add_line(LineInfo::new(source.len() as u32, 0));
        }

        self.line_index = LineIndex::new(0);
    }

    fn current_line(&self) -> LineIndex {
        self.line_index
    }

    fn next_line(&self) -> LineIndex {
        LineIndex::new(self.line_index.value() + 1)
    }

    fn next_line_info(&self) -> &LineInfo {
        let index = self.next_line();
        debug_assert!((index.value() as usize) < self.buffer.line_infos.len());
        self.buffer.get_line_info(self.next_line())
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

    fn skip_horizontal_whitespace(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        while *position < bytes.len() && matches!(bytes[*position as usize], b' ' | b'\t') {
            *position += 1
        }
    }

    fn advance_to_line(&mut self, source: &'a str, position: &mut usize, to_line_index: LineIndex) {
        debug_assert!(to_line_index >= self.current_line());
        self.line_index = to_line_index;

        let info = self.current_line_info_mut();
        let offset = info.start;
        *position = offset as usize;
        self.skip_horizontal_whitespace(source, position);

        let info = self.current_line_info_mut();
        info.indent = (*position - offset as usize) as u32;
    }

    fn lex_horizontal_whitespace(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(matches!(bytes[*position], b' ' | b'\t'));
        self.note_whitespace();
        self.skip_horizontal_whitespace(source, position);
        LexResult::no_match()
    }

    fn lex_vertical_whitespace(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        self.note_whitespace();
        self.advance_to_line(source, position, self.next_line());
        LexResult::no_match()
    }

    fn lex_cr(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'\n') {
            return self.lex_vertical_whitespace(source, position);
        }
        let is_lfcr = *position > 0 && bytes[*position - 1] == b'\n';
        self.use_source_emitter(|e| {
            let (code, message) = if is_lfcr {
                (
                    UnsupportedLfCrLineEnding::CODE,
                    UnsupportedLfCrLineEnding::message(),
                )
            } else {
                (
                    UnsupportedCrLineEnding::CODE,
                    UnsupportedCrLineEnding::message(),
                )
            };
            e.error((bytes[*position..].as_ptr(), 1), message)
                .code(code)
                .emit()
                .expect("Should not fail")
        });

        self.note_whitespace();
        *position += 1;
        LexResult::no_match()
    }

    fn lex_comment_or_slash(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');

        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'/') {
            return self.lex_comment(source, position);
        }

        return self.lex_symbol_token(source, position);
    }

    fn lex_comment(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');
        match bytes.get(*position + 1) {
            Some(b'/') => self.lex_line_comment(source, position),
            Some(b'*') => self.lex_block_comment(source, position),
            _ => unreachable!("lex_comment called on non-comment"),
        }
    }

    fn lex_line_comment(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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
                    NoSpaceAfterCommentSlashes::message(),
                )
                .code(NoSpaceAfterCommentSlashes::CODE)
                .emit()
                .expect("Should not fail")
            });
        }

        let prefix_size = indent + if has_space { 3 } else { 2 };

        let mut line_index = self.next_line();
        *position = self.line_start(line_index);

        while *position + prefix_size <= bytes.len() {
            if bytes[*position..*position + prefix_size]
                != bytes[line_start..line_start + prefix_size]
            {
                break;
            }

            line_index = self.advance_line_index(line_index);
            *position = self.line_start(line_index);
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

    fn lex_block_comment(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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
                        UnterminatedBlockComment::message(),
                    )
                    .code(UnterminatedBlockComment::CODE)
                    .emit()
                    .expect("Should not fail")
                });
                *position = bytes.len();
                return LexResult::no_match();
            };

            *position += i;

            let Some(&next) = bytes.get(*position + 1) else {
                self.use_source_emitter(|e| {
                    e.error(
                        (bytes[comment_start..].as_ptr(), 2),
                        UnterminatedBlockComment::message(),
                    )
                    .code(UnterminatedBlockComment::CODE)
                    .emit()
                    .expect("Should not fail")
                });
                *position = bytes.len();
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
        self.buffer
            .add_comment(0, comment_start as u32, *position as u32);
        LexResult::new(true)
    }

    fn can_form_real_literal(&self) -> bool {
        if self.has_leading_space {
            return true;
        }

        match self.buffer.token_infos.last() {
            Some(info) => {
                matches!(info.kind, IrTokenKind::Dot | IrTokenKind::Arrow)
            }
            None => false,
        }
    }

    fn lex_number_literal(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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
                let index = self
                    .buffer
                    .value_store
                    .write()
                    .expect("write lock not fail")
                    .get_ints_mut()
                    .add(integer);
                self.lex_token_with_payload(IrTokenKind::IntLiteral, start_offset, index.value())
            }
            NumberLiteralParseResult::Real {
                radix,
                mantissa,
                exponent,
            } => {
                let real = Real::new(mantissa, exponent, radix == Radix::Decimal);
                let index = self
                    .buffer
                    .value_store
                    .write()
                    .expect("write lock not fail")
                    .get_reals_mut()
                    .add(real);
                self.lex_token_with_payload(IrTokenKind::FloatLiteral, start_offset, index.value())
            }
            NumberLiteralParseResult::UnrecoverableError => {
                self.lex_token_with_payload(IrTokenKind::Error, start_offset, start_offset as i32)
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
            e.error(loc, UnterminatedString::message(type_))
                .code(UnterminatedString::CODE)
                .fixit(Fix::rel_insert(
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

    fn lex_string_literal(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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
        let index = self
            .buffer
            .value_store
            .write()
            .expect("lock should not fail")
            .get_strings_mut()
            .add(value);
        self.lex_token_with_payload(IrTokenKind::StringLiteral, start_offset, index.value())
            .into()
    }

    fn lex_one_char_symbol_token(
        &mut self,
        source: &'a str,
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
        source: &'a str,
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
        source: &'a str,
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
            self.has_mismatched_bracket = true;
            return LexResult::from_token(self.lex_token(kind, offset));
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

        return LexResult::from_token(token);
    }

    fn lex_file_start(&mut self, source: &'a str, position: &mut usize) {
        debug_assert_eq!(*position, 0);
        self.lex_token(IrTokenKind::FileStart, 0);
        self.note_whitespace();

        debug_assert_eq!(self.current_line_info().start, 0);
        self.advance_to_line(source, position, LineIndex::new(0));
    }

    fn lex_file_end(&mut self, source: &'a str, position: &mut usize) {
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
                e.error(last_valid, TooManyTokens::message())
                    .code(TooManyTokens::CODE)
                    .emit()
                    .expect("should not fail");
            });

            self.lex_token(IrTokenKind::Error, TokenIndex::MAX.as_unsigned());
        }
    }

    fn lex_symbol_token(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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

    fn lex_keyword_or_identifier(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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

        let id = self
            .buffer
            .value_store
            .write()
            .expect("lock should not fail")
            .identifiers()
            .intern(text);
        return self
            .lex_token_with_payload(IrTokenKind::Identifier, offset, id.value())
            .into();
    }

    fn lex_error(&mut self, source: &'a str, position: &mut usize) -> LexResult {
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
                UnrecognizedCharacters::message(),
            )
            .code(UnrecognizedCharacters::CODE)
            .emit()
            .expect("should not fail");
        });

        *position = end;
        token.into()
    }

    fn lex(mut self) -> TokenizedBuffer<'a> {
        let source = self.buffer.source.as_str();
        debug_assert!(source.len() < i32::MAX as usize);

        self.make_line(source);

        self.buffer
            .value_store
            .write()
            .expect("write lock should fail")
            .identifiers()
            .reserve(self.buffer.line_infos.len());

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

    fn lex_helper(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        while *position < bytes.len() {
            let byte = bytes[*position];

            // SAFETY: table has 256 entries; byte 0..=255.
            // transmute: 'static fn → 'a fn, safe — handlers only use 'a data.
            let f: LexFn<'a> =
                unsafe { std::mem::transmute(*DISPATCH.get_unchecked(byte as usize)) };
            f(self, source, position);
        }

        self.lex_file_end(source, position);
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
        buffer: &TokenizedBuffer<'a>,
        opening_token: TokenIndex,
    ) {
        Self::use_token_emitter(consumer, buffer, |e| {
            e.error(opening_token, UnmatchedOpening::message())
                .code(UnmatchedOpening::CODE)
                .emit()
                .expect("should not fail");
        });
    }

    fn diagnose_unmatched_closing(
        consumer: &Arc<ErrorTrackingConsumer>,
        buffer: &TokenizedBuffer<'a>,
        opening_token: TokenIndex,
    ) {
        Self::use_token_emitter(consumer, buffer, |e| {
            e.error(opening_token, UnmatchedClosing::message())
                .code(UnmatchedClosing::CODE)
                .emit()
                .expect("should not fail");
        });
    }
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

    fn is_valid(&self) -> bool {
        self.formed_token
    }
}

impl From<TokenIndex> for LexResult {
    fn from(value: TokenIndex) -> Self {
        LexResult::from_token(value)
    }
}

struct ErrorRecoveryBuffer<'a, 'b> {
    buffer: &'a mut TokenizedBuffer<'b>,
    new_tokens: SmallVec<[(TokenIndex, TokenInfo); 2]>,
    any_error_token: bool,
}

impl<'a, 'b> ErrorRecoveryBuffer<'a, 'b> {
    fn is_empty(&self) -> bool {
        self.new_tokens.is_empty() && !self.any_error_token
    }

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
