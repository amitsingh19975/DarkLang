use bumpalo::Bump;
use compact_str::CompactString;
use dark_lang_adt::string::{AString, BumpAlloc};
use dark_lang_diagnostics::{
    basic::Fix,
    emitter::Emitter,
    errors::diganostic_error::{
        CharLiteralControlCharacter, CharLiteralHexEscape, CharLiteralOverflow, CharLiteralRaw,
        ContentBeforeStringTerminator, DecimalEscapeSequence, EmptyCharLiteral,
        HexadecimalEscapeMissingDigits, HexadecimalEscapeNotValid,
        InvalidHorizontalWhitespaceInString, MismatchedIndentInString, MultipleCharsInCharLiteral,
        UnicodeEscapeDigitsTooLarge, UnicodeEscapeInvalidDigits, UnicodeEscapeMissingBracedDigits,
        UnicodeEscapeMissingClosingBrace, UnicodeEscapeMissingOpeningBrace, UnicodeEscapeSurrogate,
        UnicodeEscapeTooLarge, UnknownEscapeSequence,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringLiteral<'a> {
    source: &'a str,
    content: &'a str,
    multi_line_kind: MultiLineKind,
    hash_level: i32,
    content_needs_validation: bool,
    is_terminated: bool,
    indent_error_pos: i32,
}

impl<'a> StringLiteral<'a> {
    pub fn lex(input: &'a str) -> Option<Self> {
        let mut cursor = 0usize;
        let source_text_size = input.len();

        cursor = input.find(|c: char| c != '#').unwrap_or(0);
        let hash_level = cursor;

        let introducer: Introducer = Introducer::lex(&input[cursor..])?;
        cursor += introducer.prefix_size;
        let prefix_len = cursor;

        let mut terminator = CompactString::new(introducer.terminator);
        let mut escape = CompactString::new("\\");
        (0..hash_level).for_each(|_| {
            escape.push('#');
            terminator.push('#');
        });

        let mut content_needs_validation = introducer.kind == MultiLineKind::Char;
        let mut found_char = false;
        let bytes = input.as_bytes();

        while cursor < source_text_size {
            let ch = bytes[cursor] as char;

            // Fast path: skip non-interesting characters
            let is_interesting = matches!(ch, '\\' | '"' | '\n' | ' ' | '\t' | '\'');
            if found_char && !is_interesting {
                cursor += 1;
                continue;
            }

            match ch {
                '"' | '\'' => {
                    if input[cursor..].starts_with(terminator.as_str()) {
                        let content = &input[prefix_len..cursor];
                        let text = &input[..cursor + terminator.len()];
                        return Some(Self {
                            source: text,
                            content,
                            content_needs_validation,
                            hash_level: hash_level as i32,
                            multi_line_kind: introducer.kind,
                            is_terminated: true,
                            indent_error_pos: -1,
                        });
                    }
                    found_char = true;
                }

                ' ' | '\n' => {
                    // Not interesting - don't set found_char
                }

                '\\' => {
                    let after_backslash = &input[cursor + 1..];
                    let escape_suffix = &escape[1..]; // Everything after the leading '\'

                    if escape.len() == 1 || after_backslash.starts_with(escape_suffix) {
                        // Consume the full escape prefix
                        cursor += escape.len();
                        content_needs_validation = true;

                        // Skip past 'u' for unicode escapes
                        if cursor < source_text_size && bytes[cursor] == b'u' {
                            cursor += 1;
                        }
                        continue;
                    }

                    // Not our escape sequence - treat as regular char
                    found_char = true;
                }

                _ => {
                    found_char = true;
                }
            }

            cursor += 1;
        }

        // Unterminated string literal
        Some(Self {
            source: input,
            content: &input[prefix_len..],
            content_needs_validation,
            hash_level: hash_level as i32,
            multi_line_kind: introducer.kind,
            is_terminated: false,
            indent_error_pos: -1,
        })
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

    #[inline]
    unsafe fn reborrow<'b>(s: &str) -> &'b str {
        std::mem::transmute(s)
    }

    pub fn compute_value<'b>(
        &self,
        allocator: &'b Bump,
        emitter: &'a Emitter<'a, (*const u8, usize)>,
    ) -> &'b str {
        debug_assert!(self.is_terminated());

        let terminator = Introducer::STRING_INDICATOR;
        let indent = if self.multi_line_kind == MultiLineKind::MultiLine {
            Self::check_indent(emitter, self.source, self.content, terminator)
        } else {
            ""
        };

        let mut buffer = AString::with_capacity_in(self.content.len(), BumpAlloc::new(allocator));

        if !self.content_needs_validation && indent.is_empty() {
            buffer.push_str(self.content);
            return unsafe { Self::reborrow(buffer.as_str()) };
        }

        let mut tmp = self.content;
        Self::expand_escape_sequence_and_remove_indent(
            emitter,
            &mut tmp,
            indent,
            self.hash_level,
            terminator,
            &mut buffer,
        );

        return unsafe { Self::reborrow(buffer.as_str()) };
    }

    pub fn compute_char_value<'b>(
        &self,
        emitter: &'a Emitter<'a, (*const u8, usize)>,
    ) -> Option<CharLiteralValue> {
        debug_assert!(self.is_char());
        debug_assert!(self.is_terminated());
        if self.hash_level != 0 {
            emitter
                .error(
                    (self.source.as_ptr(), self.source.len()),
                    CharLiteralRaw::message(),
                )
                .code(CharLiteralRaw::CODE)
                .emit()
                .expect("should not fail");
            return None;
        }

        // Expand escape sequences into a temporary bump arena.
        let arena = Bump::new();
        let mut buffer = AString::with_capacity_in(self.content.len(), BumpAlloc::new(&arena));
        let mut tmp = self.content;
        Self::expand_escape_sequence_and_remove_indent(
            emitter,
            &mut tmp,
            /*indent=*/ "",
            self.hash_level,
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
                    .error(loc, EmptyCharLiteral::message())
                    .code(EmptyCharLiteral::CODE)
                    .emit()
                    .expect("should not fail");
                return None;
            }
            (Some(_), Some(_)) => {
                emitter
                    .error(loc, CharLiteralOverflow::message())
                    .code(CharLiteralOverflow::CODE)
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
                        CharLiteralControlCharacter::message(format!("{:02X}", ch as u32)),
                    )
                    .code(CharLiteralControlCharacter::CODE)
                    .fixit(Fix::rel_replace(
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
        if self.content.starts_with("\\x") {
            emitter
                .error(
                    loc,
                    CharLiteralHexEscape::message(format!("{:02X}", ch as u32)),
                )
                .code(CharLiteralHexEscape::CODE)
                .fixit(Fix::rel_replace(
                    Span::from_size(0, loc.1),
                    format!("\\u{{{:X}}}", ch as u32),
                    None::<&str>,
                ))
                .emit()
                .expect("should not fail");
            return None;
        }

        Some(ch.into())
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
                    .error((start, 1), UnicodeEscapeMissingClosingBrace::message())
                    .code(UnicodeEscapeMissingClosingBrace::CODE)
                    .begin_annotation()
                    .help(None, "Add missing '}'")
                    .end_annotation()
                    .emit()
                    .expect("should not fail");
                return false;
            }

            remaining = &remaining[1..];

            if digits.is_empty() {
                emitter
                    .error((start, 1), UnicodeEscapeMissingBracedDigits::message())
                    .code(UnicodeEscapeMissingBracedDigits::CODE)
                    .begin_annotation()
                    .error(None, "Expected hex digits after this brace")
                    .help(
                        None,
                        "Unicode escape sequences require at least one hex digit inside braces",
                    )
                    .note(
                        None,
                        "Valid examples: '\\u{0}', '\\u{41}' (A), '\\u{1F499}' (💙)",
                    )
                    .end_annotation()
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
                    UnicodeEscapeMissingOpeningBrace::message(),
                )
                .code(UnicodeEscapeMissingOpeningBrace::CODE)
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
                    UnicodeEscapeDigitsTooLarge::message(),
                )
                .code(UnicodeEscapeDigitsTooLarge::CODE)
                .begin_annotation()
                .note(
                    None,
                    "Unicode code points range from U+0 to U+10FFFF (at most 6 hex digits)",
                )
                .end_annotation()
                .fixit(Fix::rel_delete(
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
                            UnicodeEscapeInvalidDigits::message(),
                        )
                        .set_primary_marker_len(digits.len().max(1))
                        .code(UnicodeEscapeInvalidDigits::CODE)
                        .begin_annotation()
                        .error(None, "Expected valid hexadecimal digits (0-9, a-f, A-F)")
                        .end_annotation()
                        .emit()
                        .expect("should not fail");
                    return None;
                }
            };

        if code_point > 0x10FFFF {
            emitter
                .error((digits.as_ptr(), 1), UnicodeEscapeTooLarge::message())
                .code(UnicodeEscapeTooLarge::CODE)
                .begin_annotation()
                .error(
                    None,
                    format!("Code point U+{:X} exceeds maximum U+10FFFF", code_point),
                )
                .note(
                    None,
                    "Unicode code points must be in the range U+0 to U+10FFFF",
                )
                .end_annotation()
                .emit()
                .expect("should not fail");
            return None;
        }

        if (0xD800..0xE000).contains(&code_point) {
            emitter
            .error((digits.as_ptr(), 1), UnicodeEscapeSurrogate::message())
            .code(UnicodeEscapeSurrogate::CODE)
            .begin_annotation()
            .error(
                None,
                format!(
                    "Code point U+{:X} is a surrogate",
                    code_point
                ),
            )
            .note(
                None,
                "Unicode code points in the range U+D800 to U+DFFF are reserved for surrogates and are not valid"
            )
            .end_annotation()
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
        buffer: &mut AString<BumpAlloc>,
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
                            .error((content.as_ptr(), 1), DecimalEscapeSequence::message())
                            .code(DecimalEscapeSequence::CODE)
                            .begin_annotation()
                            .error(
                                None,
                                format!("Expected an octal digit, but got '{}'", next as char),
                            )
                            .end_annotation()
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
                        .error((base_ptr, 1), HexadecimalEscapeMissingDigits::message())
                        .code(HexadecimalEscapeMissingDigits::CODE)
                        .begin_annotation()
                        .error_rel_span(
                            Span::from_size(0, 2),
                            format!(
                                "Expected 2 hexadecimal digits after '\\x', but got {} digit(s)",
                                hex_bytes.len()
                            ),
                        )
                        .end_annotation()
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
                        .error((hex_ptr, 1), HexadecimalEscapeNotValid::message())
                        .code(HexadecimalEscapeNotValid::CODE)
                        .begin_annotation()
                        .error_rel_span(
                            Span::from_size(0, 1),
                            format!(
                                "Expected a hexadecimal digit (0-9, a-f, A-F), but got '{}'",
                                hex_bytes[0] as char
                            ),
                        )
                        .end_annotation()
                        .emit()
                        .expect("should not fail");
                    buffer.push(ch);
                    return;
                }

                if !is_valid[1] {
                    emitter
                        .error(
                            (hex_bytes[1..].as_ptr(), 1),
                            HexadecimalEscapeNotValid::message(),
                        )
                        .code(HexadecimalEscapeNotValid::CODE)
                        .begin_annotation()
                        .error(
                            None,
                            format!(
                                "Expected a hexadecimal digit (0-9, a-f, A-F), but got '{}'",
                                hex_bytes[1] as char
                            ),
                        )
                        .end_annotation()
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
                    .error((base_ptr, 1), UnknownEscapeSequence::message(ch))
                    .code(UnknownEscapeSequence::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        "Valid escape sequences are: \\t, \\n, \\r, \\\", \\', \\\\, \\0, \\x, \\u",
                    )
                    .end_annotation()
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
        terminator: &str,
        buffer: &mut AString<BumpAlloc>,
    ) {
        let mut escape = CompactString::new("\\");
        (0..hash_level).for_each(|_| escape.push('#'));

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
                    .error((line_start, non_space), MismatchedIndentInString::message(terminator))
                    .code(MismatchedIndentInString::CODE)
                    .begin_annotation()
                    .error(
                        None,
                        format!(
                            "Expected at least '{}' characters of indentation, but found '{}'",
                            indent.len(),
                            actual_indent.len()
                        ),
                    )
                    .note(
                        None,
                        format!(
                            "Indentation does not match that of the closing `{}` in multi-line string literal.",
                            terminator
                        ),
                    )
                    .end_annotation()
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
                        c == '\n' || c == '\\' || (c.is_ascii_horizontal_space() && c != ' ')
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
                    .error((ws_ptr, ws_len), InvalidHorizontalWhitespaceInString::message())
                    .code(InvalidHorizontalWhitespaceInString::CODE)
                    .begin_annotation()
                    .error(
                        None,
                        "Use an escape sequence to express the whitespace",
                    )
                    .help(
                        None,
                        "Whitespace other than plain space must be expressed with an escape sequence in a string literal (e.g., '\\t' for tab)",
                    )
                    .end_annotation()
                    .emit()
                    .expect("should not fail");

                    buffer.push_str(&content[..non_space]);
                    *content = &content[non_space..];
                    continue;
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
                    ContentBeforeStringTerminator::message(terminator),
                )
                .code(ContentBeforeStringTerminator::CODE)
                .begin_annotation()
                .error(
                    None,
                    format!(
                        "This content must be removed before the closing `{}`",
                        terminator
                    ),
                )
                .help(
                    None,
                    "Move all content to lines before the closing delimiter",
                )
                .end_annotation()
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
