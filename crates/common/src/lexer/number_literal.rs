use compact_str::CompactString;
use dark_lang_diagnostics::{
    basic::Fix,
    emitter::Emitter,
    errors::diganostic_error::{
        BinaryRealLiteral, EmptyDigitSequence, InvalidDigit, InvalidDigitSeparator,
        IrregularDigitSeparators, OctalRealLiteral, UnknownBaseSpecifier, WrongRealLiteralExponent,
    },
    span::Span,
};
use rug::{Integer, ops::NegAssign};

use crate::value_store::Radix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumberLiteral<'a> {
    source: &'a str,
    radix_point: u32,
    exponent: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumberLiteralParseResult {
    Int(Integer),
    Real {
        radix: Radix,
        mantissa: Integer,
        exponent: Integer,
    },
    UnrecoverableError,
}

impl<'a> NumberLiteral<'a> {
    pub fn lex(input: &'a str, can_form_real_literal: bool) -> Option<Self> {
        let mut radix_point = None;
        let mut exponent = None;
        let mut seen_radix_point = false;
        let mut seen_potential_exponent = false;
        let mut is_hex = false;

        if input.is_empty() || !input.as_bytes()[0].is_ascii_digit() {
            return None;
        }

        let bytes = input.as_bytes();
        let mut i = 0;

        // Detect 0x / 0b / 0o prefix
        if bytes[0] == b'0' && bytes.len() > 1 {
            match bytes[1] {
                b'x' | b'X' => {
                    i = 2;
                    is_hex = true;
                }
                b'b' | b'B' | b'o' | b'O' => {
                    i = 2;
                }
                _ => {}
            }
        }

        while i < bytes.len() {
            let c = bytes[i];

            if c.is_ascii_alphanumeric() || c == b'_' {
                // Stop before `_` when it introduces a suffix (`5_u3`, `0xff_u8`, `1_000_usize`, `100_ms`):
                // `_` followed by an ASCII letter that is not a valid digit/exponent for the current radix.
                if c == b'_' {
                    if let Some(&next) = bytes.get(i + 1) {
                        if next.is_ascii_alphabetic() {
                            let next_is_hex_digit = is_hex
                                && !seen_radix_point
                                && matches!(next, b'a'..=b'f' | b'A'..=b'F');
                            if !next_is_hex_digit {
                                break;
                            }
                        }
                    }
                    i += 1;
                    continue;
                }

                // Alphabetic that is not a valid digit or exponent marker
                // = type suffix (i32, u64, f32, f64, i64, usize, …) → stop.
                //
                // Valid alphabetics inside a literal:
                //   hex prefix context: a-f A-F are digits
                //   exponent marker:    e E p P (only after radix point)
                //   exponent sign:      handled separately
                // Everything else after a digit run = suffix → stop.

                if c.is_ascii_alphabetic() {
                    let is_hex_digit = matches!(c, b'a'..=b'f' | b'A'..=b'F')
                        && is_hex
                        && !seen_radix_point;

                    let is_exponent_marker = matches!(c, b'e' | b'E' | b'p' | b'P')
                        && seen_radix_point
                        && !seen_potential_exponent;

                    if !is_hex_digit && !is_exponent_marker {
                        break; // type suffix
                    }

                    if is_exponent_marker {
                        exponent = Some(i);
                        seen_potential_exponent = true;
                    }
                }

                i += 1;
                continue;
            }

            if c == b'.' && !seen_radix_point && can_form_real_literal {
                if i + 1 < bytes.len()
                    && (bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_')
                {
                    radix_point = Some(i);
                    seen_radix_point = true;
                    i += 1;
                    continue;
                } else {
                    break;
                }
            }

            if matches!(c, b'-' | b'+') && seen_potential_exponent {
                if let Some(exp_pos) = exponent {
                    if exp_pos == i - 1 {
                        if i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric() {
                            i += 1;
                            continue;
                        }
                    }
                }
                break;
            }

            break;
        }

        if i == 0 {
            return None;
        }

        Some(Self {
            source: &input[0..i],
            radix_point: radix_point.unwrap_or(i) as u32,
            exponent: exponent.unwrap_or(i) as u32,
        })
    }

    pub fn text(&self) -> &'a str {
        self.source
    }

    pub fn compute_value(
        self,
        emitter: &Emitter<'a, (*const u8, usize)>,
    ) -> NumberLiteralParseResult {
        let mut parser = Parser::new(emitter, self);

        if !parser.check() {
            return NumberLiteralParseResult::UnrecoverableError;
        }

        if parser.is_integer() {
            return NumberLiteralParseResult::Int(parser.get_mantissa());
        }

        return NumberLiteralParseResult::Real {
            radix: parser.get_radix(),
            mantissa: parser.get_mantissa(),
            exponent: parser.get_exponent(),
        };
    }
}

fn parse_int(input: &str, radix: Radix, need_cleaning: bool) -> Integer {
    if !need_cleaning {
        if let Ok(v) = u64::from_str_radix(input, radix as u32) {
            return Integer::from(v);
        }
        return Integer::parse_radix(input, radix as i32)
            .expect("it's a valid number")
            .into();
    }
    let mut cleaned = CompactString::with_capacity(input.len());
    for b in input.bytes() {
        if b != b'_' && b != b'.' {
            cleaned.push(b as char);
        }
    }
    if let Ok(v) = u64::from_str_radix(&cleaned, radix as u32) {
        return Integer::from(v);
    }
    Integer::parse_radix(&cleaned, radix as i32)
        .expect("it's a valid number")
        .into()
}

struct Parser<'a> {
    emitter: &'a Emitter<'a, (*const u8, usize)>,
    literal: NumberLiteral<'a>,
    radix: Radix,
    int_part: &'a str,
    frac_part: &'a str,
    exp_part: &'a str,
    mantissa_needs_cleaning: bool,
    exponent_needs_cleaning: bool,
    exponent_is_negative: bool,
}

impl<'a> Parser<'a> {
    fn new(emitter: &'a Emitter<'a, (*const u8, usize)>, literal: NumberLiteral<'a>) -> Self {
        let mut int_part: &str = &literal.source[0..literal.radix_point as usize];
        let frac_part: &str = if literal.radix_point < literal.exponent {
            let frac_start = (literal.radix_point + 1) as usize;
            let frac_end = literal.exponent as usize;
            if frac_start <= frac_end && frac_end <= literal.source.len() {
                &literal.source[frac_start..frac_end]
            } else {
                &literal.source[literal.radix_point as usize..literal.radix_point as usize]
            }
        } else {
            &literal.source[literal.radix_point as usize..literal.radix_point as usize]
        };

        let exp_part: &str = if (literal.exponent as usize) < literal.source.len() {
            &literal.source[(literal.exponent + 1) as usize..]
        } else {
            &literal.source[literal.source.len()..literal.source.len()]
        };

        let mut radix = Radix::Decimal;
        if int_part.starts_with("0x") || int_part.starts_with("0X") {
            int_part = &int_part[2..];
            radix = Radix::Hexadecimal;
        } else if int_part.starts_with("0b") || int_part.starts_with("0B") {
            int_part = &int_part[2..];
            radix = Radix::Binary;
        } else if int_part.starts_with("0o") || int_part.starts_with("0O") {
            int_part = &int_part[2..];
            radix = Radix::Octal;
        }

        Self {
            emitter,
            literal,
            radix,
            int_part,
            frac_part,
            exp_part,
            mantissa_needs_cleaning: false,
            exponent_needs_cleaning: false,
            exponent_is_negative: if !exp_part.starts_with("+") {
                exp_part.starts_with("-")
            } else {
                false
            },
        }
    }

    fn is_integer(&self) -> bool {
        self.literal.radix_point as usize == self.literal.source.len()
    }

    fn check(&mut self) -> bool {
        return self.check_leading_zeros()
            && self.check_integer_part()
            && self.check_fractional_part()
            && self.check_exponent_part();
    }

    fn get_radix(&self) -> Radix {
        self.radix
    }

    fn get_mantissa(&self) -> Integer {
        let digits = if self.is_integer() {
            self.int_part
        } else {
            // int_part and frac_part are from the same source string,
            // they're contiguous (separated by '.')
            // We can create a slice from int_part.start to frac_part.end
            let start = self.int_part.as_ptr() as usize;
            let end = unsafe { self.frac_part.as_ptr().add(self.frac_part.len()) } as usize;
            let full_source = self.literal.source;
            let offset = start - full_source.as_ptr() as usize;
            let len = end - start;
            &full_source[offset..offset + len]
        };

        // if '.' is present it'll be removed by 'parse_int'
        parse_int(digits, self.radix, self.mantissa_needs_cleaning)
    }

    fn get_exponent(&self) -> Integer {
        let mut exponent = if self.exp_part.is_empty() {
            Integer::from(0)
        } else {
            parse_int(self.exp_part, Radix::Decimal, self.exponent_needs_cleaning)
        };

        if self.exponent_is_negative {
            exponent.neg_assign(); // or: exponent = -exponent;
        }

        let excess_exponent = self.frac_part.len() as i32;
        let excess = if self.radix == Radix::Hexadecimal {
            Integer::from(excess_exponent * 4)
        } else {
            Integer::from(excess_exponent)
        };

        exponent -= excess;

        // Ensure sign is correct
        if self.exponent_is_negative && exponent > 0 {
            exponent.neg_assign();
        }

        exponent
    }

    fn check_digit_sequence(
        &self,
        source: &str,
        radix: Radix,
        allow_digit_separators: bool,
    ) -> CheckDigitSequenceResult {
        let is_valid = |c: u8| match radix {
            Radix::Binary => c == b'0' || c == b'1',
            Radix::Octal => (b'0'..b'8').contains(&c),
            Radix::Decimal => c.is_ascii_digit(),
            Radix::Hexadecimal => c.is_ascii_hexdigit(),
        };

        let mut num_digit_separators = 0usize;
        let bytes = source.as_bytes();
        let n = bytes.len();

        for i in 0..n {
            let c = bytes[i];
            if is_valid(c) {
                continue;
            }

            if c == b'_' {
                if !allow_digit_separators || i == 0 || i + 1 >= n || bytes[i - 1] == b'_' {
                    self.emitter
                        .error((source[i..].as_ptr(), 1), InvalidDigitSeparator::diag())
                        .emit()
                        .expect("should not fail");
                }
                num_digit_separators += 1;
                continue;
            }

            self.emitter
                .error(
                    (source[i..].as_ptr(), 1),
                    InvalidDigit::diag(c as char, radix as usize),
                )
                .annotations(|labels| {
                    labels.help(format!(
                        "Digit must be {}",
                        match radix {
                            Radix::Binary => "0 or 1",
                            Radix::Octal => "in range 0 to 7",
                            Radix::Decimal => "in range 0 to 9",
                            Radix::Hexadecimal => "in range 0 to 9 or a to f or A to F",
                        }
                    ))
                })
                .emit()
                .expect("should not fail");

            return CheckDigitSequenceResult::ok(false);
        }

        if num_digit_separators == source.len() && !source.is_empty() {
            self.emitter
                .error((source.as_ptr(), 1), EmptyDigitSequence::diag())
                .emit()
                .expect("should not fail");
            return CheckDigitSequenceResult::ok(false);
        }

        if num_digit_separators != 0 {
            self.check_digit_separator_position(source, radix, num_digit_separators);
        }

        return CheckDigitSequenceResult {
            ok: true,
            has_digit_separators: num_digit_separators != 0,
        };
    }

    fn check_digit_separator_position(
        &self,
        source: &str,
        radix: Radix,
        num_digit_separators: usize,
    ) {
        assert_eq!(
            num_digit_separators,
            source.chars().filter(|&c| c == '_').count(),
            "num_digit_separators is incorrect"
        );

        if radix == Radix::Binary {
            return;
        }

        let stride = match radix {
            Radix::Decimal => 4,
            Radix::Octal => 3,
            Radix::Hexadecimal => 5,
            Radix::Binary => unreachable!(),
        };

        let base_ptr = source.as_ptr() as usize;
        let bytes = source.as_bytes();

        let is_expected_position = |pos: usize| -> bool {
            let mut check_pos = bytes.len();
            while check_pos >= stride {
                check_pos -= stride;
                if check_pos == pos {
                    return true;
                }
            }
            false
        };

        let all_correct = bytes
            .iter()
            .enumerate()
            .filter(|(_, b)| **b == b'_')
            .all(|(i, _)| is_expected_position(i));

        let expected_count = bytes.len() / stride;

        if all_correct && num_digit_separators == expected_count {
            return; // All good
        }

        let mut last_position = None;
        for (i, &byte) in bytes.iter().enumerate() {
            if byte == b'_' && !is_expected_position(i) {
                last_position = Some(i);
                break;
            }
        }

        if let Some(last_pos) = last_position {
            self
                .emitter
                .error(
                    (bytes[last_pos..].as_ptr(), 1),
                    IrregularDigitSeparators::diag(radix as usize, stride - 1),
                )
                .annotations(|labels| labels
                    .error_at(Span::from_size(base_ptr + last_pos, 1), "Misplaced digit separator")
                    .note(match radix {
                            Radix::Decimal => {
                                "Digit separators should appear every 3 digits from the right (e.g., 1_000_000)"
                            }
                            Radix::Octal => {
                                "Digit separators should appear every 2 digits from the right (e.g., 0o755_377)"
                            }
                            Radix::Hexadecimal => {
                                "Digit separators should appear every 4 digits from the right (e.g., 0xDEAD_BEEF)"
                            }
                            Radix::Binary => unreachable!(),
                        },
                    ))
                .emit()
                .expect("should not fail");
        }
    }

    fn check_leading_zeros(&self) -> bool {
        if self.radix == Radix::Decimal && self.int_part.starts_with("0") && self.int_part.len() > 1
        {
            // try to get best possible base specifier so we recommend to the user.
            let inferred_radix = if self.int_part.chars().all(|c| matches!(c, '0' | '1' | '_')) {
                Some("b")
            } else if self.int_part.chars().all(|c| matches!(c, '0'..='7' | '_')) {
                Some("o")
            } else if self
                .int_part
                .chars()
                .all(|c| c.is_ascii_hexdigit() || c == '_')
            {
                Some("x")
            } else {
                None
            };

            let mut b = self
                .emitter
                .error((self.int_part.as_ptr(), 1), UnknownBaseSpecifier::diag());
            if let Some(ir) = inferred_radix {
                let radix_name = match ir {
                    "b" => "binary",
                    "o" => "octal",
                    "x" => "hexadecimal",
                    _ => unreachable!(),
                };
                b = b.fix(
                    Fix::rel_insert(1, ir, Some(format!("Specify as {} literal", radix_name)))
                        .with_confidence(dark_lang_diagnostics::basic::Confidence::Medium),
                );
            }
            b.emit().expect("should not fail");
            return false;
        }
        true
    }

    fn check_integer_part(&mut self) -> bool {
        // `0x`, `0b`, `0o` with nothing after the prefix (a hex float `0x.8p1` has a fraction)
        if self.int_part.is_empty() && self.frac_part.is_empty() {
            self.emitter
                .error(
                    (self.literal.source.as_ptr(), self.literal.source.len()),
                    EmptyDigitSequence::diag(),
                )
                .emit()
                .expect("should not fail");
            return false;
        }

        let result = self.check_digit_sequence(self.int_part, self.radix, true);
        self.mantissa_needs_cleaning |= result.has_digit_separators;
        result.ok
    }

    fn check_fractional_part(&mut self) -> bool {
        if self.is_integer() {
            return true;
        }

        match self.radix {
            Radix::Binary => {
                self.emitter
                    .error(
                        (
                            self.literal.source[..self.literal.radix_point as usize].as_ptr(),
                            1,
                        ),
                        BinaryRealLiteral::diag(),
                    )
                    .annotations(|labels| labels.help("Remove the binary fractional part."))
                    .emit()
                    .expect("should not fail");
                return false;
            }
            Radix::Octal => {
                self.emitter
                    .error(
                        (
                            self.literal.source[..self.literal.radix_point as usize].as_ptr(),
                            1,
                        ),
                        OctalRealLiteral::diag(),
                    )
                    .annotations(|labels| labels.help("Remove the octal fractional part."))
                    .emit()
                    .expect("should not fail");
                return false;
            }
            _ => {}
        }

        self.mantissa_needs_cleaning = true;

        self.check_digit_sequence(&self.frac_part, self.radix, false)
            .ok
    }

    fn check_exponent_part(&mut self) -> bool {
        if self.literal.exponent as usize == self.literal.source.len() {
            return true;
        }

        let expected_exponent_char = if self.radix == Radix::Decimal {
            b'e'
        } else {
            b'p'
        };

        let base_ptr = self.literal.source.as_ptr() as usize;
        let offset = base_ptr - self.literal.source.as_ptr() as usize;
        if self.literal.source.as_bytes()[self.literal.exponent as usize] != expected_exponent_char
        {
            self.emitter
                .error(
                    (
                        self.literal.source[..self.literal.exponent as usize].as_ptr(),
                        1,
                    ),
                    WrongRealLiteralExponent::diag(expected_exponent_char as char),
                )
                .fix(Fix::rel_replace(
                    Span::from_size(offset, 1),
                    format!("{}", expected_exponent_char as char),
                    None::<&str>,
                ))
                .emit()
                .expect("should not fail");
            return false;
        }

        let result = self.check_digit_sequence(&self.exp_part, Radix::Decimal, true);

        self.exponent_needs_cleaning |= result.has_digit_separators;
        result.ok
    }
}

#[derive(Debug, Default)]
struct CheckDigitSequenceResult {
    ok: bool,
    has_digit_separators: bool,
}

impl CheckDigitSequenceResult {
    fn ok(k: bool) -> Self {
        Self {
            ok: k,
            has_digit_separators: false,
        }
    }
}
