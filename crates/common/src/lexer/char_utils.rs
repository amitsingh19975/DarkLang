use wide::u8x16;

const BIT_SET_SIZE: usize = 1024;

struct BitSet([u64; BIT_SET_SIZE]);

impl BitSet {
    const EMPTY: Self = Self([0u64; BIT_SET_SIZE]);

    const fn set(&mut self, i: u32) {
        let i = i as usize;
        let block = i / 64;
        let index = i % 64;
        self.0[block] |= 1u64 << index;
    }

    const fn set_range(&mut self, lo: u32, hi: u32) {
        let mut i = lo;
        while i <= hi {
            self.set(i);
            i += 1;
        }
    }

    #[inline(always)]
    pub const fn get(&self, i: u32) -> bool {
        let i = i as usize;
        let block = i / 64;
        let index = i % 64;
        self.0[block] & (1u64 << index) != 0
    }
}

const ID_BMP: BitSet = {
    let mut t = BitSet::EMPTY;
    t.set_range(b'A' as u32, b'Z' as u32);
    t.set_range(b'a' as u32, b'z' as u32);
    t.set(b'_' as u32);

    t.set(0x00A8);
    t.set(0x00AA);
    t.set(0x00AD);
    t.set(0x00AF);
    t.set_range(0x00B2, 0x00B5);
    t.set_range(0x00B7, 0x00BA);
    t.set_range(0x00BC, 0x00BE);
    t.set_range(0x00C0, 0x00D6);
    t.set_range(0x00D8, 0x00F6);
    t.set_range(0x00F8, 0x00FF);

    t.set_range(0x0100, 0x167F);
    t.set_range(0x1681, 0x180D);
    t.set_range(0x180F, 0x1FFF);

    t.set_range(0x200B, 0x200D);
    t.set_range(0x202A, 0x202E);
    t.set_range(0x203F, 0x2040);
    t.set(0x2054);
    t.set_range(0x2060, 0x206F);

    t.set_range(0x2070, 0x218F);
    t.set_range(0x2460, 0x24FF);
    t.set_range(0x2776, 0x2793);
    t.set_range(0x2C00, 0x2DFF);
    t.set_range(0x2E80, 0x2FFF);

    t.set_range(0x3004, 0x3007);
    t.set_range(0x3021, 0x302F);
    t.set_range(0x3031, 0x303F);
    t.set_range(0x3040, 0xD7FF);

    t.set_range(0xF900, 0xFD3D);
    t.set_range(0xFD40, 0xFDCF);
    t.set_range(0xFDF0, 0xFE44);
    t.set_range(0xFE47, 0xFFF8);
    t
};

const OP_BMP: BitSet = {
    let mut t = BitSet::EMPTY;

    // ASCII operators: /=-+*%<>!&|^~.?
    t.set(b'/' as u32);
    t.set(b'=' as u32);
    t.set(b'-' as u32);
    t.set(b'+' as u32);
    t.set(b'*' as u32);
    t.set(b'%' as u32);
    t.set(b'<' as u32);
    t.set(b'>' as u32);
    t.set(b'!' as u32);
    t.set(b'&' as u32);
    t.set(b'|' as u32);
    t.set(b'^' as u32);
    t.set(b'~' as u32);
    t.set(b'.' as u32);
    t.set(b'?' as u32);

    // Unicode math, symbol, arrow, dingbat, line/box drawing
    t.set_range(0x00A1, 0x00A7);
    t.set(0x00A9);
    t.set(0x00AB);
    t.set(0x00AC);
    t.set(0x00AE);
    t.set(0x00B0);
    t.set(0x00B1);
    t.set(0x00B6);
    t.set(0x00BB);
    t.set(0x00BF);
    t.set(0x00D7);
    t.set(0x00F7);
    t.set(0x2016);
    t.set(0x2017);
    t.set_range(0x2020, 0x2027);
    t.set_range(0x2030, 0x203E);
    t.set_range(0x2041, 0x2053);
    t.set_range(0x2055, 0x205E);
    t.set_range(0x2190, 0x23FF);
    t.set_range(0x2500, 0x2775);
    t.set_range(0x2794, 0x2BFF);
    t.set_range(0x2E00, 0x2E7F);
    t.set_range(0x3001, 0x3003);
    t.set_range(0x3008, 0x3030);

    t
};

#[inline(always)]
const fn is_id_supplementary(c: u32) -> bool {
    let lower = c & 0x0000_FFFF;
    c >= 0x10000 && c <= 0xEFFFD && lower != 0xFFFE && lower != 0xFFFF
}

/// True iff `c` may *start* an identifier.
/// Start chars are the same as continuation chars minus digits.
#[inline]
pub fn is_id_start(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        matches!(c, 'A'..='Z' | 'a'..='z' | '_')
    } else if cp <= 0xFFFF {
        ID_BMP.get(cp)
    } else {
        is_id_supplementary(cp)
    }
}

/// True iff `c` may *continue* an identifier (same as start plus digits).
#[inline]
pub fn is_id_continue(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '$')
    } else if cp <= 0xFFFF {
        ID_BMP.get(cp)
    } else {
        is_id_supplementary(cp)
    }
}

/// True iff `c` is a Unicode operator character.
#[inline]
pub fn is_op_char(c: char) -> bool {
    let cp = c as u32;
    if cp <= 0xFFFF {
        OP_BMP.get(cp)
    } else {
        false // No operator chars in supplementary planes
    }
}

// MARK: ASCII-only tables for the SIMD fast path

const ASCII_ID_START: [bool; 128] = {
    let mut t = [false; 128];
    let mut c = b'A';
    while c <= b'Z' {
        t[c as usize] = true;
        c += 1;
    }
    let mut c = b'a';
    while c <= b'z' {
        t[c as usize] = true;
        c += 1;
    }
    t[b'_' as usize] = true;
    t
};

const ASCII_ID_CONTINUE: [bool; 128] = {
    let mut t = ASCII_ID_START;
    let mut c = b'0';
    while c <= b'9' {
        t[c as usize] = true;
        c += 1;
    }
    // `$` continues an identifier but never starts one, so `$T` is `$` then `T`.
    t[b'$' as usize] = true;
    t
};

#[inline(always)]
fn in_range_simd(chunk: u8x16, lo: u8, hi: u8) -> u8x16 {
    let shifted = chunk - u8x16::splat(lo);
    let limit = u8x16::splat(hi.wrapping_sub(lo));
    shifted.saturating_sub(limit).simd_eq(u8x16::splat(0))
}

#[inline(always)]
pub(super) fn ascii_id_mask_16(chunk: u8x16) -> u16 {
    let is_upper = in_range_simd(chunk, b'A', b'Z');
    let is_lower = in_range_simd(chunk, b'a', b'z');
    let is_digit = in_range_simd(chunk, b'0', b'9');
    let is_under = chunk.simd_eq(u8x16::splat(b'_'));
    let is_dolla = chunk.simd_eq(u8x16::splat(b'$'));
    let is_id = is_upper | is_lower | is_digit | is_under | is_dolla;
    is_id.to_bitmask() as u16
}

#[inline]
fn decode_utf8(bytes: &[u8]) -> Option<(char, usize)> {
    // Only the first scalar is needed. `utf8_chunks()` validates the whole valid prefix of the
    // slice, which is the entire rest of the file here, making every call O(n) and lexing O(n^2).
    let first = *bytes.first()?;
    let len = match first {
        0x00..=0x7F => return Some((first as char, 1)),
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    let head = bytes.get(..len)?;
    let c = std::str::from_utf8(head).ok()?.chars().next()?;
    Some((c, len))
}

const SIMD_LEN: usize = 16;

pub fn scan_identifier_prefix(text: &[u8]) -> &[u8] {
    let mut i = 0usize;

    while i + SIMD_LEN <= text.len() {
        let chunk = u8x16::from(<[u8; 16]>::try_from(&text[i..i + 16]).unwrap());
        let id_bits = ascii_id_mask_16(chunk);
        let stop_bits = !id_bits;

        if stop_bits != 0 {
            // First 0-bit: either a non-id ASCII byte or a non-ASCII byte.
            i += stop_bits.trailing_zeros() as usize;
            // If it's non-ASCII we hand off to the scalar Unicode path below.
            break;
        }
        i += SIMD_LEN;
    }

    while i < text.len() {
        let b = text[i];
        if b < 0x80 {
            if ASCII_ID_CONTINUE[b as usize] {
                i += 1
            } else {
                break;
            }
        } else {
            match decode_utf8(&text[i..]) {
                Some((c, len)) => {
                    let cp = c as u32;
                    let is_id = if cp <= 0xFFFF {
                        ID_BMP.get(cp)
                    } else {
                        is_id_supplementary(cp)
                    };

                    if is_id {
                        i += len;
                    } else {
                        break;
                    }
                }
                None => break,
            }
        }
    }

    &text[..i]
}

/// The longest run of operator characters at the start of `text`.
///
/// A `.` is part of the run only if the run starts with one (Swift's rule): `..`, `...`, `..<`
/// and `.+` are operators, while `+.+` is `+` and then `.+`, and `a+.b` is `a + .b`. A lone `.`
/// is the member-access token, so the two never meet.
pub fn scan_operator_prefix(text: &[u8]) -> &[u8] {
    let mut i = 0;
    let starts_with_dot = text.first() == Some(&b'.');
    while i < text.len() {
        let b = text[i];
        if b < 0x80 {
            if OP_BMP.get(b as u32) && (b != b'.' || starts_with_dot) {
                i += 1;
            } else {
                break;
            }
        } else {
            match decode_utf8(&text[i..]) {
                Some((c, len)) if c as u32 <= 0xFFFF && OP_BMP.get(c as u32) => i += len,
                _ => break,
            }
        }
    }
    &text[..i]
}

pub fn is_valid_id_start_byte_seq(text: &[u8]) -> bool {
    match decode_utf8(text) {
        Some((c, _)) => {
            let cp = c as u32;
            if cp < 0x80 {
                ASCII_ID_START[cp as usize]
            } else if cp <= 0xFFFF {
                ID_BMP.get(cp)
            } else {
                is_id_supplementary(cp)
            }
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(s: &str) -> &str {
        let b = scan_identifier_prefix(s.as_bytes());
        std::str::from_utf8(b).unwrap()
    }

    fn scan_op(s: &str) -> &str {
        let b = scan_operator_prefix(s.as_bytes());
        std::str::from_utf8(b).unwrap()
    }

    #[test]
    fn ascii_simple() {
        assert_eq!(scan("hello_World123"), "hello_World123");
    }
    #[test]
    fn ascii_stop_space() {
        assert_eq!(scan("foo bar"), "foo");
    }
    #[test]
    fn ascii_stop_punct() {
        assert_eq!(scan("foo+bar"), "foo");
    }
    #[test]
    fn ascii_dollar() {
        // `$` continues an identifier but never starts one.
        assert_eq!(scan("foo$bar"), "foo$bar");
        assert!(!is_valid_id_start_byte_seq(b"$foo"));
    }
    #[test]
    fn ascii_underscore() {
        assert_eq!(scan("___"), "___");
    }
    #[test]
    fn ascii_empty() {
        assert_eq!(scan(""), "");
    }
    #[test]
    fn ascii_exactly_16() {
        assert_eq!(scan("abcdefghijklmnop"), "abcdefghijklmnop");
    }
    #[test]
    fn ascii_stop_in_chunk() {
        assert_eq!(scan("abcdef!ghijklmno"), "abcdef");
    }
    #[test]
    fn ascii_long() {
        let s = "x".repeat(200);
        assert_eq!(scan(&s), s.as_str());
    }

    #[test]
    fn unicode_latin_extended() {
        // 'é' = U+00E9, in range 0x00F8–0x00FF → valid id char
        assert_eq!(scan("café"), "café");
    }

    #[test]
    fn unicode_japanese() {
        // Hiragana (0x3040–0xD7FF) — all valid id chars
        assert_eq!(scan("関数名abc"), "関数名abc");
    }

    #[test]
    fn unicode_stops_at_non_id() {
        // U+2603 SNOWMAN is not in any id range
        assert_eq!(scan("foo☃bar"), "foo");
    }

    #[test]
    fn unicode_supplementary_valid() {
        // U+1F499 💙 (0x1F499) — in range 0x10000–0xEFFFD → valid
        let s = "foo\u{1F499}bar";
        assert_eq!(scan(s), s); // whole string is valid id
    }

    #[test]
    fn unicode_supplementary_invalid() {
        // U+FFFFE is excluded (lower == 0xFFFE)
        let s = "foo\u{FFFFE}bar";
        assert_eq!(scan(s), "foo");
    }

    #[test]
    fn unicode_surrogate_invalid() {
        // Surrogates (0xD800–0xDFFF) are invalid in UTF-8, decode_utf8 returns None
        let invalid_bytes = b"foo\xED\xA0\x80bar"; // U+D800 as CESU-8
        let result = scan_identifier_prefix(invalid_bytes);
        assert_eq!(result, b"foo");
    }

    #[test]
    fn op_ascii() {
        assert_eq!(scan_op("+=-<>"), "+=-<>");
    }
    #[test]
    fn op_stops_at_alpha() {
        assert_eq!(scan_op("+-abc"), "+-");
    }
    #[test]
    fn op_unicode_arrow() {
        // U+2192 → (RIGHTWARDS ARROW) is in 0x2190–0x23FF
        assert_eq!(scan_op("\u{2192}+"), "\u{2192}+");
    }
    #[test]
    fn op_dot_only_in_a_run_that_starts_with_one() {
        assert_eq!(scan_op("..<x"), "..<");
        assert_eq!(scan_op("...x"), "...");
        assert_eq!(scan_op(".+ x"), ".+");
        assert_eq!(scan_op(".+.*"), ".+.*");
        assert_eq!(scan_op("+.+"), "+");
        assert_eq!(scan_op("+.b"), "+");
        assert_eq!(scan_op("<=.x"), "<=");
        assert_eq!(scan_op("\u{2192}.+"), "\u{2192}");
        assert_eq!(scan_op(".b"), ".");
    }

    #[test]
    fn op_supplementary_excluded() {
        // No operator chars in supplementary planes
        assert_eq!(scan_op("\u{1F600}+"), "");
    }

    #[test]
    fn op_stops_before_supplementary() {
        // '+' first, then emoji → prefix is just '+'.
        assert_eq!(scan_op("+\u{1F600}"), "+");
    }

    #[test]
    fn id_start_ascii() {
        assert!(is_id_start('a'));
        assert!(is_id_start('Z'));
        assert!(is_id_start('_'));
        assert!(!is_id_start('$'));
        assert!(is_id_continue('$'));
        assert!(!is_id_start('0'));
        assert!(!is_id_start('+'));
    }

    #[test]
    fn id_continue_includes_digits() {
        assert!(is_id_continue('5'));
        assert!(!is_id_start('5'));
    }

    #[test]
    fn id_bmp_spot_checks() {
        assert!(is_id_continue('é')); // U+00E9
        assert!(is_id_continue('α')); // U+03B1 Greek
        assert!(is_id_continue('字')); // U+5B57 CJK
        assert!(!is_id_continue('©')); // U+00A9 — in OP table, not ID table
    }

    #[test]
    fn bitset_set_range() {
        let mut bs = BitSet::EMPTY;
        bs.set_range(10, 15);
        for i in 0..=9u32 {
            assert!(!bs.get(i), "bit {i} should be 0");
        }
        for i in 10..=15u32 {
            assert!(bs.get(i), "bit {i} should be 1");
        }
        for i in 16..=20u32 {
            assert!(!bs.get(i), "bit {i} should be 0");
        }
    }

    #[test]
    fn decode_utf8_is_constant_time_in_input_length() {
        // A long valid tail used to be re-validated on every call.
        let text = "a".repeat(5_000_000);
        let t = std::time::Instant::now();
        for _ in 0..100_000 {
            assert_eq!(decode_utf8(text.as_bytes()), Some(('a', 1)));
        }
        assert!(t.elapsed().as_millis() < 1000);
        assert_eq!(decode_utf8("é!".as_bytes()), Some(('é', 2)));
        assert_eq!(decode_utf8(&[0xE2, 0x82]), None);
        assert_eq!(decode_utf8(&[0xFF]), None);
        assert_eq!(decode_utf8(b""), None);
    }
}
