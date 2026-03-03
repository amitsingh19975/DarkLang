pub trait Pattern {
    fn is_prefix_of(&self, s: &str) -> bool;
    fn is_suffix_of(&self, s: &str) -> bool;
    fn find_in(&self, s: &str) -> Option<(usize, usize)>;
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str>;
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str>;
}

impl Pattern for char {
    fn is_prefix_of(&self, s: &str) -> bool {
        s.starts_with(*self)
    }
    fn is_suffix_of(&self, s: &str) -> bool {
        s.ends_with(*self)
    }
    fn find_in(&self, s: &str) -> Option<(usize, usize)> {
        s.find(*self).map(|i| (i, self.len_utf8()))
    }
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_prefix(*self)
    }
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_suffix(*self)
    }
}

impl Pattern for &str {
    fn is_prefix_of(&self, s: &str) -> bool {
        s.starts_with(self)
    }
    fn is_suffix_of(&self, s: &str) -> bool {
        s.ends_with(self)
    }
    fn find_in(&self, s: &str) -> Option<(usize, usize)> {
        s.find(self).map(|i| (i, self.len()))
    }
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_prefix(self)
    }
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_suffix(self)
    }
}

impl Pattern for String {
    fn is_prefix_of(&self, s: &str) -> bool {
        s.starts_with(self.as_str())
    }
    fn is_suffix_of(&self, s: &str) -> bool {
        s.ends_with(self.as_str())
    }
    fn find_in(&self, s: &str) -> Option<(usize, usize)> {
        s.find(self.as_str()).map(|i| (i, self.len()))
    }
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_prefix(self.as_str())
    }
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_suffix(self.as_str())
    }
}

impl<F: Fn(char) -> bool> Pattern for F {
    fn is_prefix_of(&self, s: &str) -> bool {
        s.chars().next().map(|c| self(c)).unwrap_or(false)
    }
    fn is_suffix_of(&self, s: &str) -> bool {
        s.chars().next_back().map(|c| self(c)).unwrap_or(false)
    }
    fn find_in(&self, s: &str) -> Option<(usize, usize)> {
        s.char_indices()
            .find(|(_, c)| self(*c))
            .map(|(i, c)| (i, c.len_utf8()))
    }
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        let mut chars = s.char_indices();
        match chars.next() {
            Some((_, c)) if self(c) => {
                let end = chars.next().map(|(i, _)| i).unwrap_or(s.len());
                Some(&s[end..])
            }
            _ => None,
        }
    }
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        match s.char_indices().next_back() {
            Some((i, c)) if self(c) => Some(&s[..i]),
            _ => None,
        }
    }
}

impl Pattern for &[char] {
    fn is_prefix_of(&self, s: &str) -> bool {
        s.starts_with(self.as_ref())
    }
    fn is_suffix_of(&self, s: &str) -> bool {
        s.ends_with(self.as_ref())
    }
    fn find_in(&self, s: &str) -> Option<(usize, usize)> {
        s.char_indices()
            .find(|(_, c)| self.contains(c))
            .map(|(i, c)| (i, c.len_utf8()))
    }
    fn strip_prefix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_prefix(self.as_ref())
    }
    fn strip_suffix_of<'a>(&self, s: &'a str) -> Option<&'a str> {
        s.strip_suffix(self.as_ref())
    }
}

pub trait StringExt {
    /// Remove a leading match in-place (like `consume_front` in LLVM).
    fn consume_front<P: Pattern>(&mut self, pat: P) -> bool;
    /// Remove a trailing match in-place.
    fn consume_back<P: Pattern>(&mut self, pat: P) -> bool;

    /// Trim all leading matches.
    fn trim_front<P: Pattern + Copy>(&mut self, pat: P);
    /// Trim all trailing matches.
    fn trim_back<P: Pattern + Copy>(&mut self, pat: P);

    fn starts_with_pat<P: Pattern>(&self, pat: P) -> bool;
    fn ends_with_pat<P: Pattern>(&self, pat: P) -> bool;

    /// Split at the *first* occurrence; returns `(before, after_pat)`.
    /// If the pattern is absent the whole string is `before` and `after` is `""`.
    fn split_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str);
    /// Split at the *last* occurrence.
    fn rsplit_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str);

    fn take_front(&self, n: usize) -> &str;
    fn take_back(&self, n: usize) -> &str;
    fn drop_front(&self, n: usize) -> &str;
    fn drop_back(&self, n: usize) -> &str;

    fn find_pat<P: Pattern>(&self, pat: P) -> Option<usize>;
    fn rfind_pat<P: Pattern>(&self, pat: P) -> Option<usize>;
    fn contains_pat<P: Pattern>(&self, pat: P) -> bool;

    fn is_blank(&self) -> bool; // only whitespace / empty
    fn count_occurrences<P: Pattern>(&self, pat: P) -> usize;

    fn parse_int<T: std::str::FromStr>(&self) -> Option<T>;

    fn as_str_ref(&self) -> &str;
}

fn str_split_once_pat<P: Pattern>(s: &str, pat: P) -> (&str, &str) {
    match pat.find_in(s) {
        Some((start, len)) => (&s[..start], &s[start + len..]),
        None => (s, ""),
    }
}

fn str_rsplit_once_pat<P: Pattern>(s: &str, pat: P) -> (&str, &str) {
    // We try every valid char boundary from the right.
    let mut last: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < s.len() {
        if s.is_char_boundary(i) {
            if let Some((_, len)) = pat.find_in(&s[i..]) {
                // make sure match starts exactly at i
                if pat.is_prefix_of(&s[i..]) {
                    last = Some((i, len));
                }
            }
        }
        i += 1;
    }
    match last {
        Some((start, len)) => (&s[..start], &s[start + len..]),
        None => (s, ""),
    }
}

fn byte_offset(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map(|(i, _)| i).unwrap_or(s.len())
}

fn byte_offset_from_end(s: &str, n: usize) -> usize {
    let total = s.chars().count();
    if n >= total {
        return 0;
    }
    byte_offset(s, total - n)
}

impl StringExt for String {
    fn consume_front<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_prefix_of(self.as_str()) {
            let rest = rest.to_owned();
            *self = rest;
            true
        } else {
            false
        }
    }

    fn consume_back<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_suffix_of(self.as_str()) {
            let rest = rest.to_owned();
            *self = rest;
            true
        } else {
            false
        }
    }

    fn trim_front<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_front(pat) {}
    }

    fn trim_back<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_back(pat) {}
    }

    fn starts_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_prefix_of(self)
    }
    fn ends_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_suffix_of(self)
    }

    fn split_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_split_once_pat(self, pat)
    }
    fn rsplit_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_rsplit_once_pat(self, pat)
    }

    fn take_front(&self, n: usize) -> &str {
        &self[..byte_offset(self, n)]
    }
    fn take_back(&self, n: usize) -> &str {
        &self[byte_offset_from_end(self, n)..]
    }
    fn drop_front(&self, n: usize) -> &str {
        &self[byte_offset(self, n)..]
    }
    fn drop_back(&self, n: usize) -> &str {
        &self[..byte_offset_from_end(self, n)]
    }

    fn find_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        pat.find_in(self).map(|(i, _)| i)
    }
    fn rfind_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        let (before, _after) = str_rsplit_once_pat(self, pat);
        if before.len() == self.len() {
            None
        } else {
            Some(before.len())
        }
    }
    fn contains_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.find_in(self).is_some()
    }

    fn is_blank(&self) -> bool {
        self.chars().all(|c| c.is_whitespace())
    }

    fn count_occurrences<P: Pattern>(&self, pat: P) -> usize {
        let mut count = 0;
        let mut s = self.as_str();
        while let Some((start, len)) = pat.find_in(s) {
            count += 1;
            s = &s[start + len.max(1)..];
        }
        count
    }

    fn parse_int<T: std::str::FromStr>(&self) -> Option<T> {
        self.trim().parse().ok()
    }

    fn as_str_ref(&self) -> &str {
        self.as_str()
    }
}

pub struct StrSlice<'a>(pub &'a str);

impl<'a> StrSlice<'a> {
    pub fn consume_front<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_prefix_of(self.0) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    pub fn consume_back<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_suffix_of(self.0) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    pub fn trim_front<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_front(pat) {}
    }
    pub fn trim_back<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_back(pat) {}
    }
}

impl StringExt for &str {
    fn consume_front<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_prefix_of(self) {
            *self = rest;
            true
        } else {
            false
        }
    }
    fn consume_back<P: Pattern>(&mut self, pat: P) -> bool {
        if let Some(rest) = pat.strip_suffix_of(self) {
            *self = rest;
            true
        } else {
            false
        }
    }
    fn trim_front<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_front(pat) {}
    }
    fn trim_back<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_back(pat) {}
    }

    fn starts_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_prefix_of(self)
    }
    fn ends_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_suffix_of(self)
    }

    fn split_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_split_once_pat(self, pat)
    }
    fn rsplit_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_rsplit_once_pat(self, pat)
    }

    fn take_front(&self, n: usize) -> &str {
        &self[..byte_offset(self, n)]
    }
    fn take_back(&self, n: usize) -> &str {
        &self[byte_offset_from_end(self, n)..]
    }
    fn drop_front(&self, n: usize) -> &str {
        &self[byte_offset(self, n)..]
    }
    fn drop_back(&self, n: usize) -> &str {
        &self[..byte_offset_from_end(self, n)]
    }

    fn find_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        pat.find_in(self).map(|(i, _)| i)
    }
    fn rfind_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        let (before, _after) = str_rsplit_once_pat(self, pat);
        if before.len() == self.len() {
            None
        } else {
            Some(before.len())
        }
    }
    fn contains_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.find_in(self).is_some()
    }

    fn is_blank(&self) -> bool {
        self.chars().all(|c| c.is_whitespace())
    }

    fn count_occurrences<P: Pattern>(&self, pat: P) -> usize {
        let mut count = 0;
        let mut s = *self;
        while let Some((start, len)) = pat.find_in(s) {
            count += 1;
            s = &s[start + len.max(1)..];
        }
        count
    }

    fn parse_int<T: std::str::FromStr>(&self) -> Option<T> {
        self.trim().parse().ok()
    }

    fn as_str_ref(&self) -> &str {
        self
    }
}

use std::borrow::Cow;

impl StringExt for Cow<'_, str> {
    fn consume_front<P: Pattern>(&mut self, pat: P) -> bool {
        let owned: String = self.as_ref().to_owned();
        if let Some(rest) = pat.strip_prefix_of(&owned) {
            *self = Cow::Owned(rest.to_owned());
            true
        } else {
            false
        }
    }
    fn consume_back<P: Pattern>(&mut self, pat: P) -> bool {
        let owned: String = self.as_ref().to_owned();
        if let Some(rest) = pat.strip_suffix_of(&owned) {
            *self = Cow::Owned(rest.to_owned());
            true
        } else {
            false
        }
    }
    fn trim_front<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_front(pat) {}
    }
    fn trim_back<P: Pattern + Copy>(&mut self, pat: P) {
        while self.consume_back(pat) {}
    }

    fn starts_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_prefix_of(self.as_ref())
    }
    fn ends_with_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.is_suffix_of(self.as_ref())
    }
    fn split_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_split_once_pat(self.as_ref(), pat)
    }
    fn rsplit_once_pat<P: Pattern>(&self, pat: P) -> (&str, &str) {
        str_rsplit_once_pat(self.as_ref(), pat)
    }
    fn take_front(&self, n: usize) -> &str {
        let s = self.as_ref();
        &s[..byte_offset(s, n)]
    }
    fn take_back(&self, n: usize) -> &str {
        let s = self.as_ref();
        &s[byte_offset_from_end(s, n)..]
    }
    fn drop_front(&self, n: usize) -> &str {
        let s = self.as_ref();
        &s[byte_offset(s, n)..]
    }
    fn drop_back(&self, n: usize) -> &str {
        let s = self.as_ref();
        &s[..byte_offset_from_end(s, n)]
    }
    fn find_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        pat.find_in(self.as_ref()).map(|(i, _)| i)
    }
    fn rfind_pat<P: Pattern>(&self, pat: P) -> Option<usize> {
        let s = self.as_ref();
        let (before, _after) = str_rsplit_once_pat(s, pat);
        if before.len() == s.len() {
            None
        } else {
            Some(before.len())
        }
    }
    fn contains_pat<P: Pattern>(&self, pat: P) -> bool {
        pat.find_in(self.as_ref()).is_some()
    }
    fn is_blank(&self) -> bool {
        self.as_ref().chars().all(|c| c.is_whitespace())
    }
    fn count_occurrences<P: Pattern>(&self, pat: P) -> usize {
        let mut count = 0;
        let mut s = self.as_ref();
        while let Some((start, len)) = pat.find_in(s) {
            count += 1;
            s = &s[start + len.max(1)..];
        }
        count
    }
    fn parse_int<T: std::str::FromStr>(&self) -> Option<T> {
        self.as_ref().trim().parse().ok()
    }
    fn as_str_ref(&self) -> &str {
        self.as_ref()
    }
}

pub fn string_contains_ptr(s: &str, ptr: *const u8) -> bool {
    let start = s.as_ptr();
    let end = unsafe { start.offset(s.len() as isize) };
    return ptr >= start && ptr <= end;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consume_front_str_literal() {
        let mut s = "hello world";
        assert!(s.consume_front("hello "));
        assert_eq!(s, "world");
        assert!(!s.consume_front("xyz"));
    }

    #[test]
    fn test_consume_back_char() {
        let mut s = String::from("hello!");
        assert!(s.consume_back('!'));
        assert_eq!(s, "hello");
    }

    #[test]
    fn test_trim_front_predicate() {
        let mut s = "   \t  hello";
        s.trim_front(|c: char| c.is_whitespace());
        assert_eq!(s, "hello");
    }

    #[test]
    fn test_trim_back_predicate() {
        let mut s = String::from("hello   ");
        s.trim_back(|c: char| c.is_whitespace());
        assert_eq!(s, "hello");
    }

    #[test]
    fn test_take_drop() {
        let s = "hello";
        assert_eq!(s.take_front(3), "hel");
        assert_eq!(s.take_back(2), "lo");
        assert_eq!(s.drop_front(2), "llo");
        assert_eq!(s.drop_back(3), "he");
    }

    #[test]
    fn test_unicode_take_drop() {
        let s = "héllo"; // 'é' is 2 bytes
        assert_eq!(s.take_front(2), "hé");
        assert_eq!(s.drop_front(2), "llo");
    }

    #[test]
    fn test_split_once_pat() {
        let s = "foo::bar::baz";
        let (a, b) = s.split_once_pat("::");
        assert_eq!(a, "foo");
        assert_eq!(b, "bar::baz");
    }

    #[test]
    fn test_rsplit_once_pat() {
        let s = "foo::bar::baz";
        let (a, b) = s.rsplit_once_pat("::");
        assert_eq!(a, "foo::bar");
        assert_eq!(b, "baz");
    }

    #[test]
    fn test_split_no_match() {
        let s = "foobar";
        let (a, b) = s.split_once_pat("::");
        assert_eq!(a, "foobar");
        assert_eq!(b, "");
    }

    #[test]
    fn test_find_pat() {
        let s = "abcabc";
        assert_eq!(s.find_pat('b'), Some(1));
        assert_eq!(s.rfind_pat('b'), Some(4));
    }

    #[test]
    fn test_contains_pat() {
        let s = "hello world";
        assert!(s.contains_pat("world"));
        assert!(!s.contains_pat("xyz"));
    }

    #[test]
    fn test_count_occurrences() {
        let s = "banana";
        assert_eq!(s.count_occurrences('a'), 3);
        assert_eq!(s.count_occurrences("an"), 2);
    }

    #[test]
    fn test_is_blank() {
        assert!("   ".is_blank());
        assert!("".is_blank());
        assert!(!"  x ".is_blank());
    }

    #[test]
    fn test_parse_int() {
        let s = "  42  ";
        assert_eq!(s.parse_int::<i32>(), Some(42));
        assert_eq!("nope".parse_int::<i32>(), None);

        let owned = String::from("-7");
        assert_eq!(owned.parse_int::<i64>(), Some(-7));
    }

    #[test]
    fn test_cow() {
        let mut s: Cow<str> = Cow::Borrowed("--flag");
        assert!(s.consume_front("--"));
        assert_eq!(s.as_str_ref(), "flag");
    }

    #[test]
    fn test_char_slice_pattern() {
        let chars = &['(', '[', '{'][..];
        let s = "(hello)";
        assert!(s.starts_with_pat(chars));
        assert_eq!(s.split_once_pat(chars), ("", "hello)"));
    }
}
