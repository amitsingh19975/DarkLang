use std::{
    borrow::Borrow,
    hash::{Hash, Hasher},
    mem::ManuallyDrop,
    ops::Deref,
};

use compact_str::CompactString;

const SMALL_CAP: usize = 32;

union Inner {
    buffer: [u8; SMALL_CAP],
    ptr: ManuallyDrop<Box<[u8]>>,
}

pub struct ImmutableStr {
    inner: Inner,
    len: usize, // length in bytes
}

impl ImmutableStr {
    pub fn new(s: impl AsRef<str>) -> Self {
        let s = s.as_ref();
        let bytes = s.as_bytes();

        if bytes.len() <= SMALL_CAP {
            let mut tmp = Self {
                inner: Inner {
                    buffer: [0u8; SMALL_CAP],
                },
                len: bytes.len(),
            };

            // Safety:
            // - `buffer` has capacity for `SMALL_CAP` bytes
            // - `bytes.len() <= SMALL_CAP`
            // - Source and destination do not overlap
            // - `tmp` is not observable by safe code yet
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    tmp.inner.buffer.as_mut_ptr(),
                    bytes.len(),
                );
            }

            tmp
        } else {
            let mut v = Vec::<u8>::with_capacity(bytes.len());

            // Safety:
            // - `v` has sufficient capacity
            // - Memory is fully initialized by the copy
            // - Length is set immediately after initialization
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr(), bytes.len());
                v.set_len(bytes.len());
            }

            Self {
                inner: Inner {
                    ptr: ManuallyDrop::new(v.into_boxed_slice()),
                },
                len: bytes.len(),
            }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn as_str(&self) -> &str {
        // Safety:
        // - Data was originally sourced from a valid `str`
        // - `len` tracks the exact byte length
        // - Storage invariant guarantees initialized UTF-8 bytes
        unsafe { std::str::from_utf8_unchecked(self.as_bytes()) }
    }

    fn as_bytes(&self) -> &[u8] {
        if self.len <= SMALL_CAP {
            unsafe { &self.inner.buffer[..self.len] }
        } else {
            unsafe { &self.inner.ptr }
        }
    }
}

impl Default for ImmutableStr {
    fn default() -> Self {
        Self {
            inner: Inner {
                buffer: [0u8; SMALL_CAP],
            },
            len: 0,
        }
    }
}

impl Drop for ImmutableStr {
    fn drop(&mut self) {
        if self.len > SMALL_CAP {
            // Safety:
            // - `len` is the discriminant for heap storage
            // - `inner.ptr` was initialized iff `len > SMALL_CAP`
            // - This invariant is upheld by all constructors
            unsafe {
                ManuallyDrop::drop(&mut self.inner.ptr);
            }
        }
    }
}

impl ImmutableStr {
    /// Converts into an owned `String` (allocates).
    pub fn to_string(&self) -> String {
        self.as_str().to_owned()
    }

    /// Converts into an owned boxed str (allocates).
    pub fn into_boxed_str(&self) -> Box<str> {
        self.as_str().into()
    }
}

impl Deref for ImmutableStr {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for ImmutableStr {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for ImmutableStr {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for ImmutableStr {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for ImmutableStr {}

impl PartialEq<str> for ImmutableStr {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl Hash for ImmutableStr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl ImmutableStr {
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_blank(&self) -> bool {
        self.as_str().trim().len() == 0
    }

    /// Character count (O(n))
    pub fn chars_len(&self) -> usize {
        self.as_str().chars().count()
    }
}

impl ImmutableStr {
    /// Creates from raw bytes, validating UTF-8.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, std::str::Utf8Error> {
        let s = std::str::from_utf8(bytes)?;
        Ok(Self::new(s))
    }
}

impl ImmutableStr {
    /// Returns the byte at `idx`, or `None` if out of bounds.
    pub fn byte(&self, idx: usize) -> Option<u8> {
        self.as_bytes().get(idx).copied()
    }

    /// Returns the `char` starting at byte index `idx` (UTF-8 aware).
    pub fn char_at(&self, idx: usize) -> Option<char> {
        self.as_str().get(idx..)?.chars().next()
    }
}

impl ImmutableStr {
    /// Returns a substring by byte range.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Option<&str> {
        self.as_str().get(range)
    }

    /// Returns a substring by byte range (unchecked).
    ///
    /// # Safety
    /// Caller must ensure the range lies on UTF-8 boundaries.
    pub unsafe fn slice_unchecked(&self, range: std::ops::Range<usize>) -> &str {
        unsafe { self.as_str().get_unchecked(range) }
    }
}

impl ImmutableStr {
    pub fn bytes(&self) -> std::slice::Iter<'_, u8> {
        self.as_bytes().iter()
    }

    pub fn chars(&self) -> std::str::Chars<'_> {
        self.as_str().chars()
    }

    pub fn char_indices(&self) -> std::str::CharIndices<'_> {
        self.as_str().char_indices()
    }

    pub fn lines(&self) -> std::str::Lines<'_> {
        self.as_str().lines()
    }
}

impl ImmutableStr {
    pub fn starts_with(&self, s: &str) -> bool {
        self.as_str().starts_with(s)
    }

    pub fn ends_with(&self, s: &str) -> bool {
        self.as_str().ends_with(s)
    }

    pub fn contains(&self, s: &str) -> bool {
        self.as_str().contains(s)
    }

    pub fn find(&self, s: &str) -> Option<usize> {
        self.as_str().find(s)
    }

    pub fn rfind(&self, s: &str) -> Option<usize> {
        self.as_str().rfind(s)
    }
}

impl ImmutableStr {
    /// Explicit UTF-8 view.
    pub fn utf8(&self) -> &str {
        self.as_str()
    }

    /// Explicit raw-byte view.
    pub fn raw(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl From<&str> for ImmutableStr {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for ImmutableStr {
    fn from(s: String) -> Self {
        Self::new(&s)
    }
}

impl From<CompactString> for ImmutableStr {
    fn from(value: CompactString) -> Self {
        Self::new(&value)
    }
}

impl From<ImmutableStr> for CompactString {
    fn from(value: ImmutableStr) -> Self {
        Self::new(value.as_str())
    }
}

impl Clone for ImmutableStr {
    fn clone(&self) -> Self {
        Self::new(self.as_str())
    }
}

impl std::fmt::Debug for ImmutableStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long_str() -> String {
        // definitely > SMALL_CAP bytes
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".to_string()
    }

    #[test]
    fn empty_string() {
        let s = ImmutableStr::new("");
        assert_eq!(s.len(), 0);
        assert!(s.is_empty());
        assert_eq!(s.as_str(), "");
    }

    #[test]
    fn small_string_inline() {
        let s = ImmutableStr::new("hello");
        assert_eq!(s.len(), 5);
        assert_eq!(s.as_str(), "hello");
        assert!(s.len() <= SMALL_CAP);
    }

    #[test]
    fn exact_small_cap_boundary() {
        let input = "a".repeat(SMALL_CAP);
        let s = ImmutableStr::new(&input);
        assert_eq!(s.len(), SMALL_CAP);
        assert_eq!(s.as_str(), input);
    }

    #[test]
    fn heap_string() {
        let input = long_str();
        let s = ImmutableStr::new(&input);
        assert!(s.len() > SMALL_CAP);
        assert_eq!(s.as_str(), input);
    }

    #[test]
    fn utf8_multibyte() {
        let input = "héllö 🌍";
        let s = ImmutableStr::new(input);
        assert_eq!(s.as_str(), input);
        assert_eq!(s.len(), input.len()); // byte length
        assert_eq!(s.chars_len(), input.chars().count());
    }

    #[test]
    fn from_impls() {
        let a: ImmutableStr = "hello".into();
        let b: ImmutableStr = String::from("hello").into();
        assert_eq!(a, b);
        assert_eq!(a.as_str(), "hello");
    }

    #[test]
    fn clone_inline() {
        let s1 = ImmutableStr::new("inline");
        let s2 = s1.clone();
        assert_eq!(s1, s2);
        assert_eq!(s1.as_str(), s2.as_str());
    }

    #[test]
    fn clone_heap() {
        let s1 = ImmutableStr::new(&long_str());
        let s2 = s1.clone();
        assert_eq!(s1, s2);
        assert_eq!(s1.as_str(), s2.as_str());
    }

    #[test]
    fn debug_format() {
        let s: ImmutableStr = "hi\nthere".into();
        let dbg = format!("{:?}", s);
        assert_eq!(dbg, "\"hi\\nthere\"");
    }

    #[test]
    fn starts_ends_contains() {
        let s = ImmutableStr::new("hello world");
        assert!(s.starts_with("hello"));
        assert!(s.ends_with("world"));
        assert!(s.contains("lo wo"));
        assert!(!s.contains("xyz"));
    }

    #[test]
    fn byte_and_char_access() {
        let s = ImmutableStr::new("hé");
        assert_eq!(s.byte(0), Some(b'h'));
        assert_eq!(s.char_at(0), Some('h'));
        assert_eq!(s.char_at(1), Some('é'));
        assert_eq!(s.char_at(2), None); // invalid UTF-8 boundary
    }

    #[test]
    fn slicing() {
        let s = ImmutableStr::new("hello world");
        assert_eq!(s.slice(0..5), Some("hello"));
        assert_eq!(s.slice(6..11), Some("world"));
        assert!(s.slice(1..100).is_none());
    }

    #[test]
    fn deref_and_asref() {
        let s = ImmutableStr::new("hello");
        fn takes_str(x: &str) -> &str {
            x
        }
        assert_eq!(takes_str(&s), "hello");
        assert_eq!(takes_str(s.as_ref()), "hello");
    }

    #[test]
    fn hash_and_eq() {
        use std::collections::HashSet;

        let mut set = HashSet::new();
        set.insert(ImmutableStr::new("hello"));
        println!("{set:?}");
        assert!(set.contains("hello"));
        assert!(!set.contains("world"));
    }
}
