use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr::NonNull;

/// # Safety
///
/// `allocate` returns null or a block of at least `layout.size()` bytes aligned to `layout.align()`, which stays
/// valid until it is given to `deallocate` or `grow`.
pub unsafe trait Allocator {
    fn allocate(&self, layout: Layout) -> *mut u8;

    /// # Safety
    ///
    /// `ptr` was returned by this allocator for `layout` and has not been freed or grown since.
    unsafe fn deallocate(&self, ptr: *mut u8, layout: Layout);

    /// Grow the allocation in-place if possible, otherwise alloc+copy+dealloc.
    ///
    /// # Safety
    ///
    /// `ptr` is null, or was returned by this allocator for `old_layout` and has not been freed or grown since;
    /// `new_layout` is at least as large.
    unsafe fn grow(&self, ptr: *mut u8, old_layout: Layout, new_layout: Layout) -> *mut u8 {
        let new_ptr = self.allocate(new_layout);
        if !new_ptr.is_null() && !ptr.is_null() {
            // SAFETY: the caller's contract; the new block is fresh, so the two do not overlap
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, new_ptr, old_layout.size());
                self.deallocate(ptr, old_layout);
            }
        }
        new_ptr
    }
}

pub struct SystemAlloc;

unsafe impl Allocator for SystemAlloc {
    fn allocate(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }
    unsafe fn deallocate(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract: `ptr` came from `System.alloc` with `layout`
        unsafe { System.dealloc(ptr, layout) }
    }
}

pub struct AString<A: Allocator = SystemAlloc> {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
    alloc: A,
}

// Safety: MyString owns its buffer; sharing across threads is sound if A is Send+Sync.
unsafe impl<A: Allocator + Send> Send for AString<A> {}
unsafe impl<A: Allocator + Sync> Sync for AString<A> {}

const MIN_CAP: usize = 8;

impl<A: Allocator> AString<A> {
    pub fn new_in(alloc: A) -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            alloc,
        }
    }

    pub fn with_capacity_in(cap: usize, alloc: A) -> Self {
        let mut s = Self::new_in(alloc);
        s.grow_to(cap);
        s
    }

    pub fn from_str_in(s: &str, alloc: A) -> Self {
        let mut ms = Self::with_capacity_in(s.len(), alloc);
        ms.push_str(s);
        ms
    }

    fn grow_to(&mut self, needed: usize) {
        let new_cap = needed.max(MIN_CAP).next_power_of_two();
        let new_layout = Layout::array::<u8>(new_cap).expect("layout overflow");

        let new_ptr = if self.cap == 0 {
            self.alloc.allocate(new_layout)
        } else {
            let old_layout = Layout::array::<u8>(self.cap).unwrap();
            // SAFETY: the buffer came from this allocator with `old_layout`, and `new_cap` > `self.cap`
            unsafe { self.alloc.grow(self.ptr.as_ptr(), old_layout, new_layout) }
        };

        assert!(!new_ptr.is_null(), "allocation failed");
        self.ptr = unsafe { NonNull::new_unchecked(new_ptr) };
        self.cap = new_cap;
    }

    fn ensure_cap(&mut self, extra: usize) {
        if self.len + extra > self.cap {
            self.grow_to(self.len + extra);
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn as_str(&self) -> &str {
        unsafe {
            let slice = std::slice::from_raw_parts(self.ptr.as_ptr(), self.len);
            std::str::from_utf8_unchecked(slice)
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Append a single `char` (encodes to UTF-8).
    pub fn push(&mut self, c: char) {
        let mut buf = [0u8; 4];
        let encoded = c.encode_utf8(&mut buf);
        self.push_str(encoded);
    }

    /// Remove and return the last `char`, or `None` if empty.
    pub fn pop(&mut self) -> Option<char> {
        let ch = self.chars().rev().next()?;
        let newlen = self.len() - ch.len_utf8();
        self.len = newlen;
        Some(ch)
    }

    /// Append a string slice.
    pub fn push_str(&mut self, s: &str) {
        self.ensure_cap(s.len());
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr.as_ptr().add(self.len), s.len());
        }
        self.len += s.len();
    }

    /// Remove the char at byte index `idx`. Panics if `idx` is not a char boundary.
    pub fn remove(&mut self, idx: usize) -> char {
        assert!(idx < self.len, "index out of bounds");
        let c = self.as_str()[idx..].chars().next().expect("invalid index");
        let c_len = c.len_utf8();
        unsafe {
            let ptr = self.ptr.as_ptr();
            std::ptr::copy(ptr.add(idx + c_len), ptr.add(idx), self.len - idx - c_len);
        }
        self.len -= c_len;
        c
    }

    /// Insert a char at byte index `idx`. Panics if not a char boundary.
    pub fn insert(&mut self, idx: usize, c: char) {
        assert!(idx <= self.len, "index out of bounds");
        assert!(
            self.as_str().is_char_boundary(idx),
            "byte index {idx} is not a char boundary"
        );
        let mut buf = [0u8; 4];
        let encoded = c.encode_utf8(&mut buf);
        let c_len = encoded.len();
        self.ensure_cap(c_len);
        unsafe {
            let ptr = self.ptr.as_ptr();
            std::ptr::copy(ptr.add(idx), ptr.add(idx + c_len), self.len - idx);
            std::ptr::copy_nonoverlapping(encoded.as_ptr(), ptr.add(idx), c_len);
        }
        self.len += c_len;
    }

    /// Insert a string slice at byte index `idx`. Panics if not a char boundary.
    pub fn insert_str(&mut self, idx: usize, s: &str) {
        assert!(idx <= self.len, "index out of bounds");
        assert!(
            self.as_str().is_char_boundary(idx),
            "byte index {idx} is not a char boundary"
        );
        self.ensure_cap(s.len());
        unsafe {
            let ptr = self.ptr.as_ptr();
            std::ptr::copy(ptr.add(idx), ptr.add(idx + s.len()), self.len - idx);
            std::ptr::copy_nonoverlapping(s.as_ptr(), ptr.add(idx), s.len());
        }
        self.len += s.len();
    }

    /// Clear all contents (keeps allocation).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Truncate to `new_len` bytes. Panics if not a char boundary.
    pub fn truncate(&mut self, new_len: usize) {
        assert!(new_len <= self.len, "new_len > current len");
        assert!(
            self.as_str().is_char_boundary(new_len),
            "not a char boundary"
        );
        self.len = new_len;
    }

    /// Retain only chars for which `f` returns true.
    pub fn retain<F: FnMut(char) -> bool>(&mut self, mut f: F) {
        let mut write = 0usize;
        let mut read = 0usize;
        while read < self.len {
            // SAFETY: we always keep [0..write] valid UTF-8.
            let c = self.as_str()[read..].chars().next().unwrap();
            let c_len = c.len_utf8();
            if f(c) {
                if write != read {
                    unsafe {
                        std::ptr::copy(
                            self.ptr.as_ptr().add(read),
                            self.ptr.as_ptr().add(write),
                            c_len,
                        );
                    }
                }
                write += c_len;
            }
            read += c_len;
        }
        self.len = write;
    }

    /// Returns true if the string contains the given pattern.
    pub fn contains(&self, pat: &str) -> bool {
        self.as_str().contains(pat)
    }

    /// Returns true if the string starts with `prefix`.
    pub fn starts_with(&self, prefix: &str) -> bool {
        self.as_str().starts_with(prefix)
    }

    /// Returns true if the string ends with `suffix`.
    pub fn ends_with(&self, suffix: &str) -> bool {
        self.as_str().ends_with(suffix)
    }
}

impl AString<SystemAlloc> {
    pub fn new() -> Self {
        Self::new_in(SystemAlloc)
    }

    pub fn from_str(s: &str) -> Self {
        Self::from_str_in(s, SystemAlloc)
    }
}

impl<A: Allocator> Drop for AString<A> {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Layout::array::<u8>(self.cap).unwrap();
            // SAFETY: the buffer came from this allocator with `layout` and is freed once, here
            unsafe { self.alloc.deallocate(self.ptr.as_ptr(), layout) };
        }
    }
}

impl<A: Allocator> std::fmt::Display for AString<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<A: Allocator> std::fmt::Debug for AString<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

impl<A: Allocator> std::ops::Deref for AString<A> {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl<A: Allocator> PartialEq for AString<A> {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl<A: Allocator> PartialEq<str> for AString<A> {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_pop() {
        let mut s = AString::new();
        s.push('h');
        s.push('i');
        s.push('!');
        assert_eq!(s.as_str(), "hi!");
        assert_eq!(s.pop(), Some('!'));
        assert_eq!(s.as_str(), "hi");
    }

    #[test]
    fn push_str() {
        let mut s = AString::from_str("hello");
        s.push_str(", world");
        assert_eq!(s.as_str(), "hello, world");
    }

    #[test]
    fn insert_remove() {
        let mut s = AString::from_str("hllo");
        s.insert(1, 'e');
        assert_eq!(s.as_str(), "hello");
        let removed = s.remove(0);
        assert_eq!(removed, 'h');
        assert_eq!(s.as_str(), "ello");
    }

    #[test]
    fn retain() {
        let mut s = AString::from_str("h3ll0 w0rld");
        s.retain(|c| c.is_alphabetic());
        assert_eq!(s.as_str(), "hllwrld");
    }

    #[test]
    fn unicode() {
        let mut s = AString::from_str("café");
        assert_eq!(s.pop(), Some('é'));
        assert_eq!(s.as_str(), "caf");
    }

    #[test]
    fn clear_truncate() {
        let mut s = AString::from_str("hello");
        s.truncate(3);
        assert_eq!(s.as_str(), "hel");
        s.clear();
        assert!(s.is_empty());
    }
}
