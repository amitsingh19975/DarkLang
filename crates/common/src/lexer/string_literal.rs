use std::borrow::Cow;

use compact_str::CompactString;
use wide::u8x16;
use dark_lang_diagnostics::{
    basic::Fix,
    emitter::Emitter,
    errors::diganostic_error::{
        ByteLiteralNotAscii, CharLiteralControlCharacter, CharLiteralHexEscape, CharLiteralOverflow, CharLiteralRaw,
        ContentBeforeStringTerminator, DecimalEscapeSequence, EmptyCharLiteral,
        HexadecimalEscapeMissingDigits, HexadecimalEscapeNotValid,
        InvalidHorizontalWhitespaceInString, MismatchedIndentInString, UnicodeEscapeDigitsTooLarge,
        UnicodeEscapeInvalidDigits, UnicodeEscapeMissingBracedDigits,
        UnicodeEscapeMissingClosingBrace, UnicodeEscapeMissingOpeningBrace, UnicodeEscapeSurrogate,
        UnicodeEscapeTooLarge, UnknownEscapeSequence, UnmatchedFormatClose,
    },
    span::Span,
};

use super::token_info::CharLiteralValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MultiLineKind {
    Char,
    NotMultiLine,
    MultiLine,
    MaybeMultiLine,
    // Reflection,
    // ReflectionDoubleQuotes,
}

/// Controls whether a string literal supports interpolation and Rust-style `{{`/`}}` brace escapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringMode {
    /// Plain string (`"..."`, `#"..."#`): never interpolates; `{` and `}` are literal characters.
    Plain,
    /// Format string (`f"..."`, `f#"..."#`): `{expr}` / `#{expr}` interpolation with Rust-style `{{`/`}}` escapes.
    FString,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringLiteral<'a> {
    source: &'a str,
    content: &'a str,
    multi_line_kind: MultiLineKind,
    mode: StringMode,
    hash_level: i32,
    content_needs_validation: bool,
    has_interpolation: bool,
    /// Where (from the start of the literal) a `{` opens a placeholder that never closes on its line: it is text, and an
    /// error (the writer meant `{{`, or forgot the `}`).
    unclosed_placeholder: Option<u32>,
    is_terminated: bool,
}

impl<'a> StringLiteral<'a> {
    /// Lexes one string or character literal at the start of `input`: `f"..."` / `f#"..."#` as [`StringMode::FString`],
    /// and plain `"..."` / `#"..."#` / `'c'` as [`StringMode::Plain`].
    pub fn lex(input: &'a str) -> Option<Self> {
        let bytes = input.as_bytes();
        let mode = if bytes.first() == Some(&b'f')
            && bytes[1..].iter().find(|&&b| b != b'#') == Some(&b'"')
        {
            StringMode::FString
        } else {
            StringMode::Plain
        };
        Self::lex_with(input, mode)
    }

    /// Scans the exact source span of a non-interpolated string/char literal (including optional leading `f` for an
    /// `f"..."` with no placeholders). Used by `TokenizedBuffer::get_token_text`.
    pub fn lex_span(input: &'a str) -> Option<&'a str> {
        let bytes = input.as_bytes();
        if bytes.first() == Some(&b'f') && bytes[1..].iter().find(|&&b| b != b'#') == Some(&b'"') {
            let inner = Self::lex_with(&input[1..], StringMode::Plain)?;
            return Some(&input[..1 + inner.text().len()]);
        }
        // `b'a'`: a byte literal is its `b` and the char literal after it
        if bytes.first() == Some(&b'b') && bytes.get(1) == Some(&b'\'') {
            let inner = Self::lex_with(&input[1..], StringMode::Plain)?;
            return Some(&input[..1 + inner.text().len()]);
        }
        Self::lex_with(input, StringMode::Plain).map(|lit| lit.text())
    }

    /// Lexes one string or character literal at the start of `input` according to `mode`.
    pub fn lex_with(input: &'a str, mode: StringMode) -> Option<Self> {
        let size = input.len();
        let bytes = input.as_bytes();
        let f_prefix = usize::from(mode == StringMode::FString && bytes.first() == Some(&b'f'));
        let hash_level = bytes[f_prefix..].iter().take_while(|&&b| b == b'#').count();

        let introducer: Introducer = Introducer::lex(&input[f_prefix + hash_level..])?;
        let is_char = introducer.kind == MultiLineKind::Char;
        if f_prefix == 1 && is_char {
            return None;
        }
        let prefix_len = f_prefix + hash_level + introducer.prefix_size;
        let quote = introducer.terminator.as_bytes()[0];

        let mut content_needs_validation = is_char;
        let mut has_interpolation = false;
        let mut unclosed_placeholder = None;
        let mut cursor = prefix_len;

        let use_interp = !is_char && mode == StringMode::FString;
        let rust_braces = use_interp && hash_level == 0;

        let quote_v = u8x16::splat(quote);
        let backslash_v = u8x16::splat(b'\\');
        let lbrace_v = u8x16::splat(b'{');
        let rbrace_v = u8x16::splat(b'}');
        let hash_v = u8x16::splat(b'#');

        while cursor < size {
            // Portable 16-byte SIMD fast-skip over plain string body bytes (no quote, escape, or interpolation opener).
            while cursor + 16 <= size {
                let chunk = u8x16::from(<[u8; 16]>::try_from(&bytes[cursor..cursor + 16]).unwrap());
                let mut hit = chunk.simd_eq(quote_v) | chunk.simd_eq(backslash_v);
                if rust_braces {
                    hit |= chunk.simd_eq(lbrace_v) | chunk.simd_eq(rbrace_v);
                } else if use_interp {
                    hit |= chunk.simd_eq(hash_v);
                }
                let mask = hit.to_bitmask() as u32;
                if mask == 0 {
                    cursor += 16;
                } else {
                    cursor += mask.trailing_zeros() as usize;
                    break;
                }
            }
            if cursor >= size {
                break;
            }
            let byte = bytes[cursor];
            if byte == quote && Self::hashes_follow(bytes, cursor + 1, hash_level) {
                let content = &input[prefix_len..cursor];
                return Some(Self {
                    source: &input[..cursor + 1 + hash_level],
                    content,
                    content_needs_validation,
                    mode,
                    hash_level: hash_level as i32,
                    multi_line_kind: Self::kind_of(introducer.kind, content),
                    has_interpolation,
                    unclosed_placeholder,
                    is_terminated: true,
                });
            }
            if byte == b'\\' && Self::hashes_follow(bytes, cursor + 1, hash_level) {
                // the escape and the character it escapes, so `\"` and `\\` neither end the string nor start another escape;
                // `\u{...}` as a whole, so its braces are not a placeholder.
                content_needs_validation = true;
                cursor = Self::skip_escape(input, cursor, hash_level);
                continue;
            }
            if rust_braces {
                if byte == b'{' && bytes.get(cursor + 1) == Some(&b'{') {
                    content_needs_validation = true;
                    cursor += 2;
                    continue;
                }
                if byte == b'}' {
                    content_needs_validation = true;
                    cursor += if bytes.get(cursor + 1) == Some(&b'}') { 2 } else { 1 };
                    continue;
                }
                if byte == b'{' {
                    match Self::skip_placeholder(input, cursor + 1) {
                        Some(end) => {
                            has_interpolation = true;
                            cursor = end;
                            continue;
                        }
                        None => {
                            unclosed_placeholder.get_or_insert(cursor as u32);
                            cursor += 1;
                            continue;
                        }
                    }
                }
            } else if use_interp && Self::placeholder_at(bytes, cursor, hash_level) {
                match Self::skip_placeholder(input, cursor + hash_level + 1) {
                    Some(end) => {
                        has_interpolation = true;
                        cursor = end;
                        continue;
                    }
                    // a `{` that never closes on its line: text, and reported
                    None => {
                        unclosed_placeholder.get_or_insert(cursor as u32);
                        cursor += hash_level + 1;
                        continue;
                    }
                }
            }
            cursor += 1;
        }

        // Unterminated string literal
        let content = &input[prefix_len..];
        Some(Self {
            source: input,
            content,
            content_needs_validation,
            mode,
            hash_level: hash_level as i32,
            multi_line_kind: Self::kind_of(introducer.kind, content),
            has_interpolation,
            unclosed_placeholder,
            is_terminated: false,
        })
    }

    /// A string is multi-line when its content has a line end; the introducer only knows whether it is a character literal.
    fn kind_of(introduced: MultiLineKind, content: &str) -> MultiLineKind {
        match introduced {
            MultiLineKind::Char => MultiLineKind::Char,
            _ if memchr::memchr(b'\n', content.as_bytes()).is_some() => MultiLineKind::MultiLine,
            _ => MultiLineKind::NotMultiLine,
        }
    }

    /// After the escape at `at` (`\`, the string's `#`, a character): `\u{...}` as a whole.
    fn skip_escape(input: &str, at: usize, hash_level: usize) -> usize {
        let bytes = input.as_bytes();
        let mut cursor = at + 1 + hash_level;
        if let Some(c) = input.get(cursor..).and_then(|rest| rest.chars().next()) {
            cursor += c.len_utf8();
            if c == 'u'
                && bytes.get(cursor) == Some(&b'{')
                && let Some(close) = bytes[cursor..].iter().take(10).position(|&b| b == b'}')
            {
                cursor += close + 1;
            }
        }
        cursor
    }

    /// `n` `#` at `at`.
    #[inline]
    fn hashes_follow(bytes: &[u8], at: usize, n: usize) -> bool {
        n == 0 || bytes.get(at..at + n).is_some_and(|h| h.iter().all(|&b| b == b'#'))
    }

    /// The opener of a placeholder at `at`: `{` in an `f"..."` string, `#{` with one `#`, `##{` with two.
    #[inline]
    fn placeholder_at(bytes: &[u8], at: usize, hash_level: usize) -> bool {
        Self::hashes_follow(bytes, at, hash_level) && bytes.get(at + hash_level) == Some(&b'{')
    }

    /// Where the placeholder that starts just after its `{` at `start` ends (after its `}`), or `None` when its line ends first.
    /// Braces nest, and a string or character literal (or nested `f"..."`) inside it is skipped as a whole (and must end on the line too).
    fn skip_placeholder(input: &'a str, start: usize) -> Option<usize> {
        let bytes = input.as_bytes();
        let mut depth = 1usize;
        let mut at = start;
        while at < bytes.len() {
            match bytes[at] {
                b'\n' | b'\r' => return None,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(at + 1);
                    }
                }
                b'f' if bytes[at + 1..].iter().find(|&&b| b != b'#') == Some(&b'"') => {
                    let inner = Self::lex_with(&input[at..], StringMode::FString)?;
                    if !inner.is_terminated() || inner.text().contains('\n') {
                        return None;
                    }
                    at += inner.text().len();
                    continue;
                }
                b'"' | b'\'' | b'#' => {
                    let hashes = bytes[at..].iter().take_while(|&&b| b == b'#').count();
                    if matches!(bytes.get(at + hashes), Some(b'"' | b'\'')) {
                        let inner = Self::lex_with(&input[at..], StringMode::Plain)?;
                        if !inner.is_terminated() || inner.text().contains('\n') {
                            return None;
                        }
                        at += inner.text().len();
                        continue;
                    }
                    at += hashes.max(1);
                    continue;
                }
                _ => {}
            }
            at += 1;
        }
        None
    }

    pub fn text(&self) -> &'a str {
        self.source
    }

    pub fn content(&self) -> &'a str {
        self.content
    }

    pub fn is_char(&self) -> bool {
        self.multi_line_kind == MultiLineKind::Char
    }

    pub fn is_single_line(&self) -> bool {
        self.multi_line_kind == MultiLineKind::NotMultiLine
    }

    pub fn is_multiline(&self) -> bool {
        self.multi_line_kind == MultiLineKind::MultiLine
    }

    pub fn is_terminated(&self) -> bool {
        self.is_terminated
    }

    /// The string has a placeholder (`{x}`, or `#{x}` in `#"..."#`): its value is not its text, so `compute_value` is not for it.
    pub fn has_interpolation(&self) -> bool {
        self.has_interpolation
    }

    /// Where (from the start of the literal) a `{` opens a placeholder that never closes on its line.
    pub fn unclosed_placeholder(&self) -> Option<usize> {
        self.unclosed_placeholder.map(|o| o as usize)
    }

    /// The number of `#` around a raw string (0 for a plain one).
    pub fn hash_level(&self) -> usize {
        self.hash_level as usize
    }

    pub fn compute_value(
        &self,
        emitter: &'a Emitter<'a, (*const u8, usize)>,
    ) -> Cow<'a, str> {
        debug_assert!(self.is_terminated());
        debug_assert!(!self.has_interpolation(), "an interpolated string has no single value");

        let terminator = Introducer::STRING_INDICATOR;
        let indent = if self.multi_line_kind == MultiLineKind::MultiLine {
            Self::check_indent(emitter, self.source, self.content, terminator)
        } else {
            ""
        };

        if !self.content_needs_validation && indent.is_empty() {
            return Cow::Borrowed(self.content);
        }

        let mut buffer = String::with_capacity(self.content.len());
        let mut tmp = self.content;
        Self::expand_escape_sequence_and_remove_indent(
            emitter,
            &mut tmp,
            indent,
            self.hash_level,
            self.mode,
            terminator,
            &mut buffer,
        );

        Cow::Owned(buffer)
    }

    pub fn compute_char_value(
        &self,
        emitter: &'a Emitter<'a, (*const u8, usize)>,
    ) -> Option<CharLiteralValue> {
        self.single_char(emitter, false).map(Into::into)
    }

    /// The value of the char literal after a `b` prefix (`b'a'`, `b'\xFF'`): one ASCII character, or a `\xNN` escape
    /// (any byte). Anything else (`b'é'`, `b'\u{1F600}'`) is [`ByteLiteralNotAscii`].
    pub fn compute_byte_value(&self, emitter: &'a Emitter<'a, (*const u8, usize)>) -> Option<u8> {
        let ch = self.single_char(emitter, true)?;
        // `\xNN` has two hex digits, so it never exceeds U+00FF: it is the byte itself.
        if self.content.starts_with("\\x") || (ch as u32) <= 0x7F {
            return u8::try_from(ch as u32).ok();
        }
        let loc = (self.source.as_ptr(), self.source.len());
        let mut error = emitter.error(loc, ByteLiteralNotAscii::diag(ch.to_string()));
        if (ch as u32) <= 0xFF {
            // a Latin-1 character is a byte that has to be spelled `\xNN`
            error = error.fix(Fix::rel_replace(
                Span::from_size(0, loc.1),
                format!("'\\x{:02X}'", ch as u32),
                Some(format!("Write the byte as `\\x{:02X}`", ch as u32)),
            ));
        }
        error.emit().expect("should not fail");
        None
    }

    /// The one character a char literal holds, after escapes; `\x` escapes are an error unless `allow_hex_escape`
    /// (a byte literal's).
    fn single_char(
        &self,
        emitter: &'a Emitter<'a, (*const u8, usize)>,
        allow_hex_escape: bool,
    ) -> Option<char> {
        debug_assert!(self.is_char());
        debug_assert!(self.is_terminated());
        if self.hash_level != 0 {
            emitter
                .error(
                    (self.source.as_ptr(), self.source.len()),
                    CharLiteralRaw::diag(),
                )
                .emit()
                .expect("should not fail");
            return None;
        }

        let mut buffer = String::with_capacity(self.content.len());
        let mut tmp = self.content;
        Self::expand_escape_sequence_and_remove_indent(
            emitter,
            &mut tmp,
            "",
            self.hash_level,
            StringMode::Plain,
            Introducer::CHAR_INDICATOR,
            &mut buffer,
        );

        let expanded: &str = buffer.as_str();

        let loc = (self.source.as_ptr(), self.source.len());

        let mut chars = expanded.chars();
        let first = chars.next();
        let second = chars.next();

        let ch = match (first, second) {
            (None, _) => {
                emitter
                    .error(loc, EmptyCharLiteral::diag())
                    .emit()
                    .expect("should not fail");
                return None;
            }
            (Some(_), Some(_)) => {
                emitter
                    .error(loc, CharLiteralOverflow::diag())
                    .emit()
                    .expect("should not fail");
                return None;
            }
            (Some(c), None) => c,
        };

        let first_content_byte = self.content.as_bytes().first().copied().unwrap_or(0);
        if (ch as u32) < 0x20 || ch == '\x7F' {
            let is_escape = first_content_byte == b'\\';
            let is_horizontal_ws = matches!(first_content_byte, b' ' | b'\t' | 0x0B | 0x0C);
            if !is_escape && !is_horizontal_ws {
                let escape = format!("\\u{{{:X}}}", ch as u32);
                emitter
                    .error(
                        loc,
                        CharLiteralControlCharacter::diag(format!("{:02X}", ch as u32)),
                    )
                    .fix(Fix::rel_replace(
                        Span::from_size(0, loc.1),
                        escape.clone(),
                        Some(format!("Replace control character with `{escape}`")),
                    ))
                    .emit()
                    .expect("should not fail");
                return None;
            }
        }

        // \x escape in a char literal — must use \u{NN} instead.
        if !allow_hex_escape && self.content.starts_with("\\x") {
            emitter
                .error(
                    loc,
                    CharLiteralHexEscape::diag(format!("{:02X}", ch as u32)),
                )
                .fix(Fix::rel_replace(
                    Span::from_size(0, loc.1),
                    format!("\\u{{{:X}}}", ch as u32),
                    None::<&str>,
                ))
                .emit()
                .expect("should not fail");
            return None;
        }

        Some(ch)
    }

    pub fn decode_unicode_escape(
        emitter: &'a Emitter<'a, (*const u8, usize)>,
        input: &mut &'a str,
        should_check_prefix: bool,
    ) -> Option<char> {
        let mut cp = None;
        Self::decode_unicode_escape_helper(emitter, input, should_check_prefix, |bs| {
            cp = Self::get_and_check_code_point(emitter, bs);
            cp.is_some()
        });
        cp
    }

    fn decode_unicode_escape_helper(
        emitter: &'a Emitter<'_, (*const u8, usize)>,
        input: &mut &'a str,
        should_check_prefix: bool,
        f: impl FnOnce(&[u8]) -> bool,
    ) -> bool {
        if should_check_prefix {
            if let Some(s) = input.strip_prefix("\\u") {
                *input = s;
            }
        }

        let mut remaining = input.as_bytes();

        if remaining.starts_with(b"{") {
            let start = remaining.as_ptr();
            let end = remaining
                .iter()
                .position(|&b| b == b'}')
                .unwrap_or(remaining.len());
            let digits: &[u8] = &remaining[1..end];
            remaining = if remaining.len() <= end {
                &remaining[end..end]
            } else {
                &remaining[end..]
            };

            if !remaining.starts_with(b"}") {
                emitter
                    .error((start, 1), UnicodeEscapeMissingClosingBrace::diag())
                    .annotations(|labels| labels.help("Add missing '}'"))
                    .emit()
                    .expect("should not fail");
                return false;
            }

            remaining = &remaining[1..];

            if digits.is_empty() {
                emitter
                    .error((start, 1), UnicodeEscapeMissingBracedDigits::diag())
                    .annotations(|labels| {
                        labels
                    .error("Expected hex digits after this brace")
                    .help("Unicode escape sequences require at least one hex digit inside braces",
                    )
                    .note("Valid examples: '\\u{0}', '\\u{41}' (A), '\\u{1F499}' (💙)",
                    )
                    })
                    .emit()
                    .expect("should not fail");
                return false;
            }

            if f(digits) {
                *input = unsafe { std::str::from_utf8_unchecked(remaining) };
                return true;
            }
        } else {
            emitter
                .error(
                    (remaining.as_ptr(), 1),
                    UnicodeEscapeMissingOpeningBrace::diag(),
                )
                .emit()
                .expect("should not fail");
        }

        false
    }
}

impl<'a> StringLiteral<'a> {
    pub fn get_and_check_code_point(
        emitter: &Emitter<'_, (*const u8, usize)>,
        digits: &[u8],
    ) -> Option<char> {
        if digits.len() > 6 {
            emitter
                .error(
                    (digits.as_ptr(), digits.len()),
                    UnicodeEscapeDigitsTooLarge::diag(),
                )
                .annotations(|labels| {
                    labels.note(
                        "Unicode code points range from U+0 to U+10FFFF (at most 6 hex digits)",
                    )
                })
                .fix(Fix::rel_delete(
                    Span::from_size(6, digits.len() - 6),
                    Some(format!("Remove these {} excess digit(s)", digits.len() - 6)),
                ))
                .emit()
                .expect("should not fail");
            return None;
        }

        let code_point =
            match u32::from_str_radix(unsafe { std::str::from_utf8_unchecked(digits) }, 16) {
                Ok(value) => value,
                Err(_) => {
                    emitter
                        .error(
                            (digits.as_ptr(), digits.len()),
                            UnicodeEscapeInvalidDigits::diag(),
                        )
                        .set_primary_marker_len(digits.len().max(1))
                        .annotations(|labels| {
                            labels.error("Expected valid hexadecimal digits (0-9, a-f, A-F)")
                        })
                        .emit()
                        .expect("should not fail");
                    return None;
                }
            };

        if code_point > 0x10FFFF {
            emitter
                .error((digits.as_ptr(), 1), UnicodeEscapeTooLarge::diag())
                .annotations(|labels| {
                    labels
                        .error(format!(
                            "Code point U+{:X} exceeds maximum U+10FFFF",
                            code_point
                        ))
                        .note("Unicode code points must be in the range U+0 to U+10FFFF")
                })
                .emit()
                .expect("should not fail");
            return None;
        }

        if (0xD800..0xE000).contains(&code_point) {
            emitter
            .error((digits.as_ptr(), 1), UnicodeEscapeSurrogate::diag())
            .annotations(|labels| labels
            .error(format!(
                    "Code point U+{:X} is a surrogate",
                    code_point
                ),
            )
            .note("Unicode code points in the range U+D800 to U+DFFF are reserved for surrogates and are not valid"
            )
            )
            .emit()
            .expect("should not fail");
            return None;
        }

        // SAFETY: We've verified the code point is valid Unicode (not a surrogate, within range)
        Some(unsafe { char::from_u32_unchecked(code_point) })
    }

    fn expand_and_consume_escape_sequence(
        emitter: &'a Emitter<'a, (*const u8, usize)>,
        content: &mut &'a str,
        buffer: &mut String,
    ) {
        assert!(!content.is_empty(), "should have escaped closing delimiter");

        let bytes = content.as_bytes();
        let ch = bytes[0] as char;
        let base_ptr = content.as_ptr();

        // Consume the escape character
        *content = &content[1..];

        match ch {
            't' => {
                buffer.push('\t');
            }
            'n' => {
                buffer.push('\n');
            }
            'r' => {
                buffer.push('\r');
            }
            '"' => {
                buffer.push('"');
            }
            '\'' => {
                buffer.push('\'');
            }
            '\\' => {
                buffer.push('\\');
            }

            '0' => {
                buffer.push('\0');
                // Check if the next character is an octal digit (which would be ambiguous)
                if let Some(&next) = content.as_bytes().first() {
                    if next.is_ascii_digit() && next < b'8' {
                        emitter
                            .error((content.as_ptr(), 1), DecimalEscapeSequence::diag())
                            .annotations(|labels| {
                                labels.error(format!(
                                    "Expected an octal digit, but got '{}'",
                                    next as char
                                ))
                            })
                            .emit()
                            .expect("should not fail");
                    }
                }
            }

            'x' => {
                let hex_bytes = content.as_bytes();
                let hex_ptr = content.as_ptr();

                // Must have exactly 2 hex digits
                if hex_bytes.len() < 2 {
                    emitter
                        .error((base_ptr, 1), HexadecimalEscapeMissingDigits::diag())
                        .annotations(|labels| {
                            labels
                        .error_relative(
                            Span::from_size(0, 2),
                            format!(
                                "Expected 2 hexadecimal digits after '\\x', but got {} digit(s)",
                                hex_bytes.len()
                            ),
                        )
                        })
                        .emit()
                        .expect("should not fail");
                    buffer.push(ch);
                    return;
                }

                let is_valid = [
                    (hex_bytes[0] as char).is_ascii_hexdigit(),
                    (hex_bytes[1] as char).is_ascii_hexdigit(),
                ];

                if !is_valid[0] {
                    emitter
                        .error((hex_ptr, 1), HexadecimalEscapeNotValid::diag())
                        .annotations(|labels| {
                            labels.error_relative(
                                Span::from_size(0, 1),
                                format!(
                                    "Expected a hexadecimal digit (0-9, a-f, A-F), but got '{}'",
                                    hex_bytes[0] as char
                                ),
                            )
                        })
                        .emit()
                        .expect("should not fail");
                    buffer.push(ch);
                    return;
                }

                if !is_valid[1] {
                    emitter
                        .error(
                            (hex_bytes[1..].as_ptr(), 1),
                            HexadecimalEscapeNotValid::diag(),
                        )
                        .annotations(|labels| {
                            labels.error(format!(
                                "Expected a hexadecimal digit (0-9, a-f, A-F), but got '{}'",
                                hex_bytes[1] as char
                            ))
                        })
                        .emit()
                        .expect("should not fail");
                    buffer.push(ch);
                    return;
                }

                // Convert the two hex digits to a byte
                let high = Self::hex_digit_value(hex_bytes[0]);
                let low = Self::hex_digit_value(hex_bytes[1]);
                let byte_val = (high << 4) | low;
                buffer.push(byte_val as char);

                // Consume the two hex digits
                *content = &content[2..];
                return;
            }

            'u' => {
                if let Some(c) = Self::decode_unicode_escape(emitter, content, false) {
                    buffer.push(c);
                } else {
                    buffer.push(ch);
                }
            }

            _ => {
                emitter
                    .error((base_ptr, 1), UnknownEscapeSequence::diag(ch))
                    .annotations(|labels| {
                        labels.help(
                            "Valid escape sequences are: \\t, \\n, \\r, \\\", \\', \\\\, \\0, \\x, \\u",
                        )
                    })
                    .emit()
                    .expect("should not fail");
                buffer.push(ch);
                return;
            }
        }
    }

    // Convert a single hex digit byte to its numeric value
    #[inline]
    fn hex_digit_value(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => unreachable!("Invalid hex digit"),
        }
    }

    fn expand_escape_sequence_and_remove_indent(
        emitter: &'a Emitter<'a, (*const u8, usize)>,
        content: &mut &'a str,
        indent: &str,
        hash_level: i32,
        mode: StringMode,
        terminator: &str,
        buffer: &mut String,
    ) {
        let mut escape = CompactString::new("\\");
        (0..hash_level).for_each(|_| escape.push('#'));
        let rust_braces = mode == StringMode::FString && hash_level == 0;

        loop {
            // Try to consume the indent prefix
            if let Some(rest) = content.strip_prefix(indent) {
                *content = rest;
            } else {
                // Indent mismatch - skip horizontal whitespace
                let line_start = content.as_ptr();
                let non_space = content
                    .find(|c: char| !c.is_ascii_horizontal_space())
                    .unwrap_or(content.len());
                let actual_indent = &content[..non_space];
                *content = &content[non_space..];

                // Only emit error if not a blank line
                if !content.starts_with('\n') {
                    emitter
                    .error((line_start, non_space), MismatchedIndentInString::diag(terminator))
                    .annotations(|labels| labels
                    .error(format!(
                            "Expected at least '{}' characters of indentation, but found '{}'",
                            indent.len(),
                            actual_indent.len()
                        ),
                    )
                    .note(format!(
                            "Indentation does not match that of the closing `{}` in multi-line string literal.",
                            terminator
                        ),
                    )
                    )
                    .emit()
                    .expect("should not fail");
                }
            }

            // Track buffer length before processing this line (for trailing space removal)
            let last_buffer_len = buffer.len();

            loop {
                // Find the next special character
                let end_pos = content
                    .find(|c: char| {
                        c == '\n'
                            || c == '\\'
                            || (rust_braces && (c == '{' || c == '}'))
                            || (c.is_ascii_horizontal_space() && c != ' ')
                    })
                    .unwrap_or(content.len());

                // Push regular text up to the special character
                buffer.push_str(&content[..end_pos]);

                if end_pos == content.len() {
                    // Reached end of content
                    return;
                }

                *content = &content[end_pos..];

                // Handle newline
                if let Some(rest) = content.strip_prefix('\n') {
                    // Remove trailing whitespace from current line
                    while buffer.len() > last_buffer_len {
                        let back = buffer.chars().next_back().unwrap();
                        if back == '\n' || !back.is_ascii_whitespace() {
                            break;
                        }
                        buffer.pop();
                    }
                    buffer.push('\n');
                    *content = rest;
                    break; // Continue outer loop (process next line)
                }

                // Handle non-space horizontal whitespace (tabs, etc.)
                if content
                    .chars()
                    .next()
                    .map(|c| c.is_ascii_horizontal_space() && c != ' ')
                    .unwrap_or(false)
                {
                    let non_space = content
                        .find(|c: char| !c.is_ascii_horizontal_space())
                        .unwrap_or(content.len());

                    // If whitespace is followed by newline, it's trailing whitespace - ok
                    if content.as_bytes().get(non_space) == Some(&b'\n') {
                        buffer.push_str(&content[..non_space]);
                        *content = &content[non_space..];
                        continue;
                    }

                    // Non-space whitespace that isn't trailing - emit error
                    let ws_ptr = content.as_ptr();
                    let ws_len = non_space.min(content.len());
                    emitter
                    .error((ws_ptr, ws_len), InvalidHorizontalWhitespaceInString::diag())
                    .annotations(|labels| labels
                    .error("Use an escape sequence to express the whitespace",
                    )
                    .help("Whitespace other than plain space must be expressed with an escape sequence in a string literal (e.g., '\\t' for tab)",
                    )
                    )
                    .emit()
                    .expect("should not fail");

                    buffer.push_str(&content[..non_space]);
                    *content = &content[non_space..];
                    continue;
                }

                // Handle Rust-style `{{` / `}}` brace escapes in an `f"..."` with no placeholders
                if rust_braces {
                    if let Some(rest) = content.strip_prefix("{{") {
                        buffer.push('{');
                        *content = rest;
                        continue;
                    }
                    if let Some(rest) = content.strip_prefix("}}") {
                        buffer.push('}');
                        *content = rest;
                        continue;
                    }
                    if let Some(rest) = content.strip_prefix('{') {
                        buffer.push('{');
                        *content = rest;
                        continue;
                    }
                    if let Some(rest) = content.strip_prefix('}') {
                        emitter
                            .error((content.as_ptr(), 1), UnmatchedFormatClose::diag())
                            .emit()
                            .expect("should not fail");
                        buffer.push('}');
                        *content = rest;
                        continue;
                    }
                }

                // Handle escape sequence
                if let Some(rest) = content.strip_prefix(escape.as_str()) {
                    *content = rest;

                    // Line continuation - backslash followed by newline
                    if let Some(rest) = content.strip_prefix('\n') {
                        *content = rest;
                        break; // Continue outer loop (process next line)
                    }

                    // Expand the escape sequence
                    Self::expand_and_consume_escape_sequence(emitter, content, buffer);
                    // Update last_buffer_len after processing escape
                    // (escape sequences are part of the same "line")
                    continue;
                }

                // Not our escape sequence - push the backslash literally
                buffer.push(content.chars().next().unwrap());
                *content = &content[content.chars().next().unwrap().len_utf8()..];
            }
        }
    }

    fn compute_indent_from_final_line(text: &str) -> &str {
        let mut end = text.len();
        let bytes = text.as_bytes();
        for i in (0..end).rev() {
            let ch: u8 = bytes[i];
            if ch == b'\n' {
                let start = i + 1;
                return &text[start..end];
            }
            if !ch.is_ascii_whitespace() {
                end = i;
            }
        }
        unreachable!("Given text does not contain a newline character")
    }

    fn check_indent(
        emitter: &Emitter<'a, (*const u8, usize)>,
        text: &'a str,
        content: &'a str,
        terminator: &str,
    ) -> &'a str {
        let indent = Self::compute_indent_from_final_line(text);

        let indent_end = indent.as_ptr() as usize + indent.len();
        let content_end = content.as_ptr() as usize + content.len();

        if indent_end != content_end && terminator != "\"" {
            emitter
                .error(
                    (
                        indent[indent.len()..indent.len()].as_ptr(),
                        content_end - indent_end,
                    ),
                    ContentBeforeStringTerminator::diag(terminator),
                )
                .annotations(|labels| {
                    labels
                        .error(format!(
                            "This content must be removed before the closing `{}`",
                            terminator
                        ))
                        .help("Move all content to lines before the closing delimiter")
                })
                .emit()
                .expect("should not fail");
        }

        indent
    }
}

trait AsciiCharExt {
    fn is_ascii_horizontal_space(self) -> bool;
}

impl AsciiCharExt for char {
    fn is_ascii_horizontal_space(self) -> bool {
        matches!(self, ' ' | '\t' | '\x0B' | '\x0C') // space, tab, vertical tab, form feed
    }
}

// """xyz ... """
struct Introducer {
    kind: MultiLineKind,
    terminator: &'static str,
    prefix_size: usize,
}

impl Introducer {
    const STRING_INDICATOR: &'static str = r#"""#;
    const CHAR_INDICATOR: &'static str = "'";

    fn lex(input: &str) -> Option<Introducer> {
        let mut kind = MultiLineKind::NotMultiLine;

        if input.is_empty() {
            return None;
        }

        // TODO: need to add reflection strings
        let indicator = if input.starts_with(Self::STRING_INDICATOR) {
            kind = MultiLineKind::MaybeMultiLine;
            Self::STRING_INDICATOR
        } else if input.starts_with(Self::CHAR_INDICATOR) {
            kind = MultiLineKind::Char;
            Self::CHAR_INDICATOR
        } else {
            ""
        };

        if kind == MultiLineKind::MaybeMultiLine {
            let input: &[u8] = &input.as_bytes()[indicator.len()..];
            if let Some(b) = input.iter().find(|&&b| b == b'\n' || b == b'"').copied() {
                kind = if b == b'\n' {
                    MultiLineKind::MultiLine
                } else {
                    MultiLineKind::NotMultiLine
                };

                return Some(Introducer {
                    kind,
                    terminator: indicator,
                    prefix_size: indicator.len(),
                });
            }
        } else if kind == MultiLineKind::Char {
            return Some(Introducer {
                kind,
                terminator: indicator,
                prefix_size: indicator.len(),
            });
        }

        if !input.is_empty() && input.as_bytes()[0] == b'"' {
            return Some(Introducer {
                kind,
                terminator: Self::STRING_INDICATOR,
                prefix_size: Self::STRING_INDICATOR.len(),
            });
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::StringLiteral;

    fn lexed(src: &str) -> (String, bool, bool) {
        let l = StringLiteral::lex(src).expect("a literal");
        (l.text().to_string(), l.is_terminated(), l.has_interpolation())
    }

    #[test]
    fn an_escaped_quote_does_not_end_the_string() {
        assert_eq!(lexed(r#""a\"b" rest"#), (r#""a\"b""#.into(), true, false));
    }

    #[test]
    fn an_escaped_backslash_does_not_escape_the_quote() {
        assert_eq!(lexed(r#""a\\" rest"#), (r#""a\\""#.into(), true, false));
    }

    #[test]
    fn a_unicode_escapes_braces_are_not_a_placeholder() {
        assert_eq!(lexed(r#"f"\u{1F600} {x}" rest"#), (r#"f"\u{1F600} {x}""#.into(), true, true));
        assert_eq!(lexed(r#"f"\u{41}" rest"#), (r#"f"\u{41}""#.into(), true, false));
        assert_eq!(lexed(r##"f#"\#u{41}"# rest"##), (r##"f#"\#u{41}"#"##.into(), true, false));
    }

    #[test]
    fn doubled_braces_in_f_string_are_not_a_placeholder() {
        assert_eq!(lexed(r#"f"a {{x}} b" rest"#), (r#"f"a {{x}} b""#.into(), true, false));
        assert_eq!(lexed(r#""a {x} b" rest"#), (r#""a {x} b""#.into(), true, false));
    }

    #[test]
    fn a_placeholder_is_skipped_with_the_strings_and_braces_in_it() {
        let src = r#"f"a {f("}", { 1 })} b" rest"#;
        assert_eq!(lexed(src), (r#"f"a {f("}", { 1 })} b""#.into(), true, true));
    }

    #[test]
    fn a_raw_string_interpolates_with_its_hashes_only() {
        assert_eq!(lexed(r##"#"{"id": #{id}}"# rest"##), (r##"#"{"id": #{id}}"#"##.into(), true, false));
        assert_eq!(lexed(r##"f#"{"id": 1}"# rest"##), (r##"f#"{"id": 1}"#"##.into(), true, false));
        assert_eq!(lexed(r##"f#"{"id": #{id}}"# rest"##), (r##"f#"{"id": #{id}}"#"##.into(), true, true));
        assert_eq!(lexed(r###"f##"a #{x} ##{y}"## rest"###), (r###"f##"a #{x} ##{y}"##"###.into(), true, true));
    }

    #[test]
    fn a_raw_string_ends_only_at_its_hashes() {
        assert_eq!(lexed(r##"#"say "hi" \n"# rest"##), (r##"#"say "hi" \n"#"##.into(), true, false));
    }

    #[test]
    fn a_placeholder_that_never_closes_on_its_line_is_text() {
        let (text, terminated, interpolated) = lexed(r#"f"a {x b" rest"#);
        assert_eq!((text.as_str(), terminated, interpolated), (r#"f"a {x b""#, true, false));
        assert_eq!(StringLiteral::lex(r#"f"a {x b""#).unwrap().unclosed_placeholder(), Some(4));
        // a string nested in a placeholder must end on the line too
        assert_eq!(StringLiteral::lex("f\"{f(\"x\n\")}\"").unwrap().unclosed_placeholder(), Some(2));
        // one that closes is a placeholder, and other text braces stay reported
        let l = StringLiteral::lex(r#"f"{a} {b" rest"#).unwrap();
        assert!(l.has_interpolation());
        assert_eq!(l.unclosed_placeholder(), Some(6));
    }

    #[test]
    fn a_character_literal_has_no_placeholder() {
        assert_eq!(lexed("'{' rest"), ("'{'".into(), true, false));
    }
}
