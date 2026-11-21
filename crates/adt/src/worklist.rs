//! Deduplicated LIFO worklist for [`ArenaKey`] handles, backed by [`BitVector`].

use crate::{arena::ArenaKey, bit_vec::BitVector};

/// A LIFO worklist with O(1) duplicate suppression using a [`BitVector`].
#[derive(Debug, Clone)]
pub struct Worklist<K: ArenaKey> {
    stack: Vec<K>,
    queued: BitVector,
}

impl<K: ArenaKey> Default for Worklist<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: ArenaKey> Worklist<K> {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            queued: BitVector::new(),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            stack: Vec::with_capacity(capacity),
            queued: BitVector::with_size(capacity),
        }
    }

    /// Pushes `key` if it is not already queued. Returns `true` if newly added.
    #[inline]
    pub fn push(&mut self, key: K) -> bool {
        if self.queued.set_growing(key.index() as usize) {
            self.stack.push(key);
            true
        } else {
            false
        }
    }

    /// Pops the most recently pushed key.
    #[inline]
    pub fn pop(&mut self) -> Option<K> {
        let key = self.stack.pop()?;
        self.queued.reset(key.index() as usize);
        Some(key)
    }

    /// Pops the next key satisfying `keep`, skipping any that do not.
    #[inline]
    pub fn pop_while(&mut self, mut keep: impl FnMut(K) -> bool) -> Option<K> {
        while let Some(key) = self.pop() {
            if keep(key) {
                return Some(key);
            }
        }
        None
    }

    #[inline]
    pub fn contains(&self, key: K) -> bool {
        self.queued.test_or_false(key.index() as usize)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.stack.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Empties the worklist while retaining its backing allocations.
    pub fn clear(&mut self) {
        self.stack.clear();
        self.queued.reset_all();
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
    fn dedup_lifo_and_clear() {
        let mut wl = Worklist::new();
        assert!(wl.push(key(3)));
        assert!(!wl.push(key(3)));
        assert!(wl.push(key(100)));
        assert!(wl.contains(key(3)));
        assert_eq!(wl.len(), 2);

        assert_eq!(wl.pop(), Some(key(100)));
        assert!(!wl.contains(key(100)));
        assert_eq!(wl.pop(), Some(key(3)));
        assert_eq!(wl.pop(), None);

        assert!(wl.push(key(3)));
        wl.clear();
        assert!(wl.is_empty());
        assert!(!wl.contains(key(3)));
        assert!(wl.push(key(3)));
    }
}
