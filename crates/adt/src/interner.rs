//! Single-threaded value and string interners backed by `Vec` + [`FastMap`].

use std::hash::Hash;

use crate::{map::FastMap, sync_bump::SyncBump};

/// Deduplicating table mapping unique values `T` to dense `u32` ids.
#[derive(Debug, Clone)]
pub struct Interner<T> {
    items: Vec<T>,
    index: FastMap<T, u32>,
}

impl<T> Default for Interner<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            index: FastMap::default(),
        }
    }
}

impl<T: Eq + Hash + Clone> Interner<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
            index: FastMap::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn intern(&mut self, value: T) -> u32 {
        if let Some(&id) = self.index.get(&value) {
            return id;
        }
        let id = self.items.len() as u32;
        self.items.push(value.clone());
        self.index.insert(value, id);
        id
    }

    #[inline]
    pub fn get(&self, id: u32) -> &T {
        &self.items[id as usize]
    }

    #[inline]
    pub fn lookup(&self, value: &T) -> Option<u32> {
        self.index.get(value).copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }
}

/// Arena-backed string interner: stores each unique string once in a [`SyncBump`]
/// instead of allocating two heap `String`s per entry.
pub struct StringInterner {
    arena: SyncBump,
    items: Vec<&'static str>,
    index: FastMap<&'static str, u32>,
}

impl Default for StringInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl StringInterner {
    pub fn new() -> Self {
        Self {
            arena: SyncBump::new(),
            items: Vec::new(),
            index: FastMap::default(),
        }
    }

    /// Interns `s`, returning its dense `u32` id.
    #[inline]
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let stored = self.arena.alloc_str(s);
        // SAFETY: `self.arena` is never reset while `self` is alive, and we only hand out
        // borrows tied to `&self` from `get`/`iter`.
        let static_ref: &'static str = unsafe { std::mem::transmute::<&str, &'static str>(stored) };
        let id = self.items.len() as u32;
        self.items.push(static_ref);
        self.index.insert(static_ref, id);
        id
    }

    #[inline]
    pub fn get(&self, id: u32) -> &str {
        self.items[id as usize]
    }

    #[inline]
    pub fn lookup(&self, s: &str) -> Option<u32> {
        self.index.get(s).copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        self.items.iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_dedups() {
        let mut i = Interner::new();
        let a = i.intern(10u64);
        let b = i.intern(20u64);
        assert_eq!(i.intern(10u64), a);
        assert_ne!(a, b);
        assert_eq!(*i.get(b), 20);
        assert_eq!(i.len(), 2);
    }

    #[test]
    fn string_interner_dedups() {
        let mut s = StringInterner::new();
        let a = s.intern("arith.addi");
        let b = s.intern("func.func");
        assert_eq!(s.intern("arith.addi"), a);
        assert_eq!(s.get(a), "arith.addi");
        assert_eq!(s.get(b), "func.func");
        assert_eq!(s.len(), 2);
    }
}
