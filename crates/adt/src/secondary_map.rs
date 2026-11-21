//! Side tables keyed by [`ArenaKey`].
//!
//! - [`SecondaryMap`]: flat dense `Vec` indexed by `key.index()` for whole-arena passes.
//! - [`PagedMap`]: lazily allocated pages matching [`Arena`](crate::arena::Arena)'s segment size,
//!   so passes over a single shard only allocate pages for the segments they touch.

use std::marker::PhantomData;

use crate::arena::{ArenaKey, SEGMENT_SHIFT, SEGMENT_SIZE};

const PAGE_MASK: usize = SEGMENT_SIZE - 1;

/// Dense side table indexed by `K::index()`.
#[derive(Debug, Clone)]
pub struct SecondaryMap<K: ArenaKey, V> {
    slots: Vec<V>,
    _key: PhantomData<K>,
}

impl<K: ArenaKey, V> Default for SecondaryMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: ArenaKey, V> SecondaryMap<K, V> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            _key: PhantomData,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            _key: PhantomData,
        }
    }

    #[inline]
    pub fn get(&self, key: K) -> Option<&V> {
        self.slots.get(key.index() as usize)
    }

    #[inline]
    pub fn get_mut(&mut self, key: K) -> Option<&mut V> {
        self.slots.get_mut(key.index() as usize)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

impl<K: ArenaKey, V: Default> SecondaryMap<K, V> {
    pub fn with_len(len: usize) -> Self {
        let mut slots = Vec::with_capacity(len);
        slots.resize_with(len, V::default);
        Self {
            slots,
            _key: PhantomData,
        }
    }

    /// Returns a mutable reference to `key`'s slot, growing with `V::default()` if needed.
    #[inline]
    pub fn get_or_default_mut(&mut self, key: K) -> &mut V {
        let idx = key.index() as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, V::default);
        }
        &mut self.slots[idx]
    }

    #[inline]
    pub fn insert(&mut self, key: K, value: V) {
        *self.get_or_default_mut(key) = value;
    }
}

/// Lazily paged side table matching [`Arena`](crate::arena::Arena)'s segment layout.
///
/// Only pages containing at least one touched key are allocated, making per-shard side tables
/// proportional to the shard's size rather than the maximum arena index.
#[derive(Debug, Clone)]
pub struct PagedMap<K: ArenaKey, V> {
    pages: Vec<Option<Box<[V]>>>,
    _key: PhantomData<K>,
}

impl<K: ArenaKey, V> Default for PagedMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: ArenaKey, V> PagedMap<K, V> {
    pub fn new() -> Self {
        Self {
            pages: Vec::new(),
            _key: PhantomData,
        }
    }

    #[inline]
    pub fn get(&self, key: K) -> Option<&V> {
        let idx = key.index() as usize;
        self.get_raw(idx)
    }

    #[inline]
    pub fn get_raw(&self, idx: usize) -> Option<&V> {
        self.pages
            .get(idx >> SEGMENT_SHIFT)?
            .as_deref()
            .map(|page| &page[idx & PAGE_MASK])
    }

    #[inline]
    pub fn get_mut(&mut self, key: K) -> Option<&mut V> {
        let idx = key.index() as usize;
        self.pages
            .get_mut(idx >> SEGMENT_SHIFT)?
            .as_deref_mut()
            .map(|page| &mut page[idx & PAGE_MASK])
    }

    pub fn clear(&mut self) {
        self.pages.clear();
    }
}

impl<K: ArenaKey, V: Default> PagedMap<K, V> {
    /// Returns a mutable reference to `key`'s slot, allocating its page on first access.
    #[inline]
    pub fn get_or_default_mut(&mut self, key: K) -> &mut V {
        self.get_or_default_raw_mut(key.index() as usize)
    }

    /// Returns a mutable reference to raw slot `idx`, allocating its page on first access.
    #[inline]
    pub fn get_or_default_raw_mut(&mut self, idx: usize) -> &mut V {
        let page_idx = idx >> SEGMENT_SHIFT;
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let page = self.pages[page_idx].get_or_insert_with(|| {
            let mut v = Vec::with_capacity(SEGMENT_SIZE);
            v.resize_with(SEGMENT_SIZE, V::default);
            v.into_boxed_slice()
        });
        &mut page[idx & PAGE_MASK]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::DefaultKey;

    fn key(i: u32) -> DefaultKey {
        DefaultKey::new(i, 1)
    }

    #[test]
    fn secondary_map_basic() {
        let mut m: SecondaryMap<DefaultKey, u32> = SecondaryMap::new();
        assert_eq!(m.get(key(5)), None);
        m.insert(key(5), 42);
        assert_eq!(m.get(key(5)), Some(&42));
        assert_eq!(m.get(key(0)), Some(&0));
    }

    #[test]
    fn paged_map_sparse_pages() {
        let mut m: PagedMap<DefaultKey, Vec<u32>> = PagedMap::new();
        let high = key((SEGMENT_SIZE as u32) * 3 + 7);
        assert!(m.get(high).is_none());
        m.get_or_default_mut(high).push(99);
        assert_eq!(m.get(high).map(Vec::as_slice), Some(&[99][..]));
        // Untouched lower pages stay unallocated.
        assert!(m.get(key(0)).is_none());
    }
}
