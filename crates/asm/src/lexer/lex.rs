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
    value_store::{IdentifierId, Radix, Real, SharedValueStores},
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

use super::tokens::AsmTokenKind;

pub(crate) type TokenizedBuffer<'a> =
    dark_lang_common::lexer::token_buffer::TokenizedBuffer<'a, AsmTokenKind>;
pub(crate) type TokenInfo = dark_lang_common::lexer::token_info::TokenInfo<AsmTokenKind>;

pub fn lex<'a>(
    store: Arc<RwLock<SharedValueStores>>,
    source_buffer: &'a SourceManager,
    consumer: Arc<dyn Consumer>,
) -> TokenizedBuffer<'a> {
    let tokens = Lexer::new(store, source_buffer, consumer).lex();
    tokens
}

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

    fn lex_token(&mut self, kind: AsmTokenKind, offset: u32) -> TokenIndex {
        debug_assert!(
            !matches!(
                kind,
                AsmTokenKind::Identifier
                    | AsmTokenKind::StringLiteral
                    | AsmTokenKind::IntegerLiteral
                    | AsmTokenKind::FloatLiteral
                    | AsmTokenKind::Error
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
        kind: AsmTokenKind,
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
    fn lex_horizontal_whitespace(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        debug_assert!(matches!(bytes[*position], b' ' | b'\t'));
        self.note_whitespace();
        self.skip_horizontal_whitespace(source, position);
    }
    fn lex_vertical_whitespace(&mut self, source: &'a str, position: &mut usize) {
        self.note_whitespace();
        self.advance_to_line(source, position, self.next_line());
    }
    fn lex_cr(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'\n') {
            self.lex_vertical_whitespace(source, position);
            return;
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
    }
    fn lex_comment_or_slash(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');

        if likely(*position + 1 < bytes.len()) && likely(bytes[*position + 1] == b'/') {
            self.lex_comment(source, position);
            return;
        }

        let result = self.lex_symbol_token(source, position);
        debug_assert!(result.is_valid(), "failed to form token");
    }
    fn lex_comment(&mut self, source: &'a str, position: &mut usize) {
        let bytes = source.as_bytes();
        debug_assert!(bytes[*position] == b'/');
        match bytes.get(*position + 1) {
            Some(b'/') => self.lex_line_comment(source, position),
            Some(b'*') => self.lex_block_comment(source, position),
            _ => unreachable!("lex_comment called on non-comment"),
        }
    }

    fn lex_line_comment(&mut self, source: &'a str, position: &mut usize) {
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
    }

    fn line_start(&self, line: LineIndex) -> usize {
        self.buffer.line_infos[line.value() as usize].start as usize
    }

    fn advance_line_index(&self, line: LineIndex) -> LineIndex {
        LineIndex::new(line.value() + 1)
    }

    fn lex_block_comment(&mut self, source: &'a str, position: &mut usize) {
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
                return;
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
                return;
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
    }

    fn can_form_real_literal(&self) -> bool {
        if self.has_leading_space {
            return true;
        }

        match self.buffer.token_infos.last() {
            Some(info) => {
                matches!(info.kind, AsmTokenKind::Dot | AsmTokenKind::Arrow)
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
                self.lex_token_with_payload(
                    AsmTokenKind::IntegerLiteral,
                    start_offset,
                    index.value(),
                )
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
                self.lex_token_with_payload(AsmTokenKind::FloatLiteral, start_offset, index.value())
            }
            NumberLiteralParseResult::UnrecoverableError => {
                self.lex_token_with_payload(AsmTokenKind::Error, start_offset, start_offset as i32)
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
                AsmTokenKind::Error,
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
                    .lex_token_with_payload(AsmTokenKind::CharLiteral, start_offset, value.value)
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
        self.lex_token_with_payload(AsmTokenKind::StringLiteral, start_offset, index.value())
            .into()
    }

    fn lex_one_char_symbol_token(
        &mut self,
        source: &'a str,
        kind: AsmTokenKind,
        position: &mut usize,
    ) -> TokenIndex {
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
        return token;
    }

    fn lex_opening_symbol_token(
        &mut self,
        source: &'a str,
        kind: AsmTokenKind,
        position: &mut usize,
    ) -> TokenIndex {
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
        return token;
    }

    fn lex_closing_symbol_token(
        &mut self,
        source: &'a str,
        kind: AsmTokenKind,
        position: &mut usize,
    ) -> TokenIndex {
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
            return self.lex_token(kind, offset);
        }

        let opening_token = self.open_groups.pop().unwrap();
        let token = self.lex_token_with_payload(kind, offset, opening_token.value());

        let info = self.buffer.get_token_info(opening_token);
        if unlikely(info.kind != kind.opening_symbol().expect("is valid opening character")) {
            self.has_mismatched_bracket = true;
            self.buffer
                .get_token_info_mut(token)
                .set_opening_token_index(TokenIndex::INVALID);
            return token;
        }

        self.buffer
            .get_token_info_mut(opening_token)
            .set_closing_token_index(token);

        return token;
    }

    fn lex_symbol_token(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let remaining = &source[*position..];

        let (kind, len) = if remaining.starts_with("<<") {
            (AsmTokenKind::LShift, 2)
        } else if remaining.starts_with(">>") {
            (AsmTokenKind::RShift, 2)
        } else if remaining.starts_with("==") {
            (AsmTokenKind::Eq, 2)
        } else if remaining.starts_with("!=") {
            (AsmTokenKind::Ne, 2)
        } else if remaining.starts_with("<=") {
            (AsmTokenKind::Le, 2)
        } else if remaining.starts_with(">=") {
            (AsmTokenKind::Ge, 2)
        } else if remaining.starts_with("&&") {
            (AsmTokenKind::And, 2)
        } else if remaining.starts_with("||") {
            (AsmTokenKind::Or, 2)
        } else if remaining.starts_with("->") {
            (AsmTokenKind::Arrow, 2)
        } else {
            let kind = match remaining.as_bytes().first() {
                // Delimiters
                Some(b'(') => AsmTokenKind::LParen,
                Some(b')') => AsmTokenKind::RParen,
                Some(b'[') => AsmTokenKind::LBracket,
                Some(b']') => AsmTokenKind::RBracket,
                Some(b'{') => AsmTokenKind::LBrace,
                Some(b'}') => AsmTokenKind::RBrace,
                // Punctuation
                Some(b',') => AsmTokenKind::Comma,
                Some(b';') => AsmTokenKind::Semi,
                Some(b':') => AsmTokenKind::Colon,
                Some(b'@') => AsmTokenKind::At,
                Some(b'`') => AsmTokenKind::Backtick,
                Some(b'\'') => AsmTokenKind::SingleQuote,
                Some(b'"') => AsmTokenKind::DoubleQuote,
                // Arithmetic
                Some(b'+') => AsmTokenKind::Plus,
                Some(b'-') => AsmTokenKind::Minus,
                Some(b'*') => AsmTokenKind::Star,
                Some(b'/') => AsmTokenKind::Slash,
                // Bitwise
                Some(b'&') => AsmTokenKind::Amp,
                Some(b'|') => AsmTokenKind::Pipe,
                Some(b'^') => AsmTokenKind::Caret,
                Some(b'~') => AsmTokenKind::Tilde,
                // Comparison (single-char)
                Some(b'<') => AsmTokenKind::Lt,
                Some(b'>') => AsmTokenKind::Gt,
                // Logical
                Some(b'!') => AsmTokenKind::Not,
                // Assignment
                Some(b'=') => AsmTokenKind::Assign,
                // Other
                Some(b'.') => AsmTokenKind::Dot,
                _ => AsmTokenKind::Error,
            };
            (kind, 1)
        };

        let offset = *position as u32;
        *position += len;
        self.lex_token(kind, offset).into()
    }

    // fn lex_word_as_type_literal_token(
    //     &mut self,
    //     source: &'a str,
    //     position: &mut usize,
    // ) -> LexResult {
    //     LexResult::no_match()
    // }

    fn lex_keyword_or_identifier(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes: &[u8] = source[*position..].as_bytes();
        if !is_valid_id_start_byte_seq(bytes) {
            return self.lex_error(source, position).into();
        }

        let offset = *position as u32;
        let text = unsafe { std::str::from_utf8_unchecked(scan_identifier_prefix(bytes)) };
        *position += text.len();

        debug_assert!(!text.is_empty(), "must have at least one character");

        let is_last_token_at = self
            .buffer
            .token_infos
            .last()
            .map(|t| t.kind == AsmTokenKind::At)
            .unwrap_or(false)
            && !self.has_leading_space;

        // Parse keyword
        let kind = match (is_last_token_at, text) {
            // '@' directives (last token was `@`)
            (true, "import") => AsmTokenKind::AtImport,
            (true, "target") => AsmTokenKind::AtTarget,
            (true, "entry") => AsmTokenKind::AtEntry,
            (true, "export") => AsmTokenKind::AtExport,
            (true, "extern") => AsmTokenKind::AtExtern,
            (true, "const") => AsmTokenKind::AtConst,
            (true, "alias") => AsmTokenKind::AtAlias,
            (true, "map") => AsmTokenKind::AtMap,
            (true, "if") => AsmTokenKind::AtIf,
            (true, "elif") => AsmTokenKind::AtElif,
            (true, "else") => AsmTokenKind::AtElse,
            (true, "convention") => AsmTokenKind::AtConvention,
            (true, "public") => AsmTokenKind::AtPublic,
            (true, "private") => AsmTokenKind::AtPrivate,
            (true, "inline") => AsmTokenKind::AtInline,
            (true, "noinline") => AsmTokenKind::AtNoInline,
            (true, "alloc") => AsmTokenKind::AtAlloc,
            (true, "emit") => AsmTokenKind::AtEmit,
            (true, "unroll") => AsmTokenKind::AtUnroll,
            (true, "define") => AsmTokenKind::AtDefine,

            // keyword without '@'
            (false, "fn") => AsmTokenKind::Function,
            (false, "struct") => AsmTokenKind::Struct,
            (false, "enum") => AsmTokenKind::Enum,
            (false, "union") => AsmTokenKind::Union,
            (false, "if") => AsmTokenKind::If,
            (false, "else") => AsmTokenKind::Else,
            (false, "switch") => AsmTokenKind::Switch,
            (false, "case") => AsmTokenKind::Case,
            (false, "default") => AsmTokenKind::Default,
            (false, "for") => AsmTokenKind::For,
            (false, "in") => AsmTokenKind::In,
            (false, "repeat") => AsmTokenKind::Repeat,
            (false, "step") => AsmTokenKind::Step,
            (false, "break") => AsmTokenKind::Break,
            (false, "continue") => AsmTokenKind::Continue,
            (false, "ret") => AsmTokenKind::Return,
            (false, "as") => AsmTokenKind::As,
            (false, "sizeof") => AsmTokenKind::SizeOf,
            (false, "alignof") => AsmTokenKind::AlignOf,
            (false, "offsetof") => AsmTokenKind::OffsetOf,
            (false, "typeof") => AsmTokenKind::TypeOf,
            (false, "call") => AsmTokenKind::Call,
            (false, "true") => AsmTokenKind::True,
            (false, "false") => AsmTokenKind::False,
            (false, "i8") => AsmTokenKind::Int8,
            (false, "i16") => AsmTokenKind::Int16,
            (false, "i32") => AsmTokenKind::Int32,
            (false, "i64") => AsmTokenKind::Int64,
            (false, "ui8") => AsmTokenKind::UInt8,
            (false, "ui16") => AsmTokenKind::UInt16,
            (false, "ui32") => AsmTokenKind::UInt32,
            (false, "ui64") => AsmTokenKind::UInt64,
            (false, "f32") => AsmTokenKind::Float32,
            (false, "f64") => AsmTokenKind::Float64,
            (false, "ptr") => AsmTokenKind::Ptr,
            (false, "bool") => AsmTokenKind::Bool,
            (false, "char") => AsmTokenKind::Char,
            _ => AsmTokenKind::Error,
        };

        if kind.is_directive() {
            let info = self.buffer.token_infos.last_mut().unwrap();
            info.kind = kind;
            return LexResult::new(true);
        }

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
            .lex_token_with_payload(AsmTokenKind::Identifier, offset, id.value())
            .into();
    }

    fn lex_hash(&mut self, source: &'a str, position: &mut usize) -> LexResult {
        let bytes = source.as_bytes();

        // For `r#`, we already lexed an `r` identifier token. Detect that case
        // and replace it with a raw identifier to keep the hot path fast.
        let prev_token_index = self.buffer.token_infos.len().wrapping_sub(1);
        let Some(prev_token) = self.buffer.token_infos.last().copied() else {
            return self.lex_string_literal(source, position);
        };

        let is_raw_identifier = prev_token.kind.is_identifier()
            && bytes.get(position.wrapping_sub(1)).copied() == Some(b'r')
            && *position + 1 < source.len()
            && is_valid_id_start_byte_seq(&bytes[*position + 1..])
            && prev_token.offset == (*position as u32).wrapping_sub(1);

        if !is_raw_identifier {
            return self.lex_string_literal(source, position);
        }

        debug_assert_eq!(
            self.buffer
                .value_store
                .read()
                .expect("lock should not fail")
                .identifiers_ref()
                .get(IdentifierId::new(prev_token.payload)),
            "r",
            "previous token should be the `r` identifier"
        );

        let text = unsafe {
            std::str::from_utf8_unchecked(scan_identifier_prefix(&bytes[*position + 1..]))
        };
        debug_assert!(!text.is_empty(), "must have at least one character");

        *position += 1 + text.len();

        let new_id = self
            .buffer
            .value_store
            .write()
            .expect("lock should not fail")
            .identifiers()
            .intern(text);

        self.buffer.token_infos[prev_token_index].payload = new_id.value();

        LexResult::from_token(TokenIndex::new(prev_token_index as i32))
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
                        | b'+'
                        | b'-'
                        | b'*'
                        | b'/'
                        | b'%'
                        | b'&'
                        | b'|'
                        | b'^'
                        | b'~'
                        | b'<'
                        | b'>'
                        | b'!'
                        | b'='
                        | b'.'
                        | b'?'
                        | b'$'
                )
            })
            .map(|i| start + i)
            .unwrap_or(bytes.len());

        let end = end.max(start + 1).min(bytes.len());
        let error_len = end - start;

        let offset = start as u32;
        let token = self.lex_token_with_payload(AsmTokenKind::Error, offset, error_len as i32);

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

    fn lex_file_start(&mut self, source: &'a str, position: &mut usize) {
        debug_assert_eq!(*position, 0);
        self.lex_token(AsmTokenKind::FileStart, 0);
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
        self.lex_token(AsmTokenKind::FileEnd, *position as u32);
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

            self.lex_token(AsmTokenKind::Error, TokenIndex::MAX.as_unsigned());
        }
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
            match bytes[*position] {
                // Whitespace
                b' ' | b'\t' => self.lex_horizontal_whitespace(source, position),
                b'\n' => self.lex_vertical_whitespace(source, position),
                b'\r' => self.lex_cr(source, position),

                // Comments or slash operator
                b'/' => {
                    self.lex_comment_or_slash(source, position);
                }

                // Numeric literals
                b'0'..=b'9' => {
                    self.lex_number_literal(source, position);
                }

                // String / char literals
                b'"' => {
                    self.lex_string_literal(source, position);
                }
                b'\'' => {
                    self.lex_string_literal(source, position);
                }

                // Raw identifier or raw string
                b'#' => {
                    self.lex_hash(source, position);
                }

                // Opening delimiters — need bracket tracking
                b'(' => {
                    self.lex_opening_symbol_token(source, AsmTokenKind::LParen, position);
                }
                b'[' => {
                    self.lex_opening_symbol_token(source, AsmTokenKind::LBracket, position);
                }
                b'{' => {
                    self.lex_opening_symbol_token(source, AsmTokenKind::LBrace, position);
                }

                // Closing delimiters — need bracket matching
                b')' => {
                    self.lex_closing_symbol_token(source, AsmTokenKind::RParen, position);
                }
                b']' => {
                    self.lex_closing_symbol_token(source, AsmTokenKind::RBracket, position);
                }
                b'}' => {
                    self.lex_closing_symbol_token(source, AsmTokenKind::RBrace, position);
                }

                // Single-char punctuation — can never start a multi-char token
                b',' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::Comma, position);
                }
                b';' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::Semi, position);
                }
                b':' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::Colon, position);
                }
                b'`' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::Backtick, position);
                }
                b'~' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::Tilde, position);
                }

                // @ — always a single-char token; the *next* identifier decides the directive
                b'@' => {
                    self.lex_one_char_symbol_token(source, AsmTokenKind::At, position);
                }

                b'+' | b'-' | b'*' | b'&' | b'|' | b'^' | b'<' | b'>' | b'!' | b'=' | b'.' => {
                    self.lex_symbol_token(source, position);
                }

                // Identifiers, keywords, and directives
                // ASCII start bytes + UTF-8 lead bytes (0x80–0xFF)
                b'A'..=b'Z' | b'a'..=b'z' | b'_' | b'$' | 0x80..=0xFF => {
                    self.lex_keyword_or_identifier(source, position);
                }

                // Anything else is an unrecognised character
                _ => {
                    self.lex_error(source, position);
                }
            }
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

    fn insert_before(&mut self, token_index: TokenIndex, kind: AsmTokenKind) {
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
        info.kind = AsmTokenKind::Error;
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
