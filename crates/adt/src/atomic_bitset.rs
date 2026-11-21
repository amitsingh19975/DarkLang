//! Lock-free, dynamically growing atomic bitset.
//!
//! Bits `0..256` live inline with zero heap allocation. Larger bit indices spill into a lazily
//! allocated table of fixed 4096-bit pages installed via CAS, giving wait-free `contains` and
//! lock-free `insert`/`remove`.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

const INLINE_WORDS: usize = 4;
const INLINE_BITS: usize = INLINE_WORDS * 64;

const PAGE_WORDS: usize = 64;
const PAGE_BITS: usize = PAGE_WORDS * 64;
const MAX_PAGES: usize = 1024;
const MAX_BITS: usize = INLINE_BITS + MAX_PAGES * PAGE_BITS;

type Page = [AtomicU64; PAGE_WORDS];
type PageTable = [AtomicPtr<Page>; MAX_PAGES];

/// Lock-free atomic bitset keyed by dense `usize` indices.
pub struct AtomicBitSet {
    inline: [AtomicU64; INLINE_WORDS],
    pages: AtomicPtr<PageTable>,
}

impl Default for AtomicBitSet {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicBitSet {
    pub const fn new() -> Self {
        Self {
            inline: [const { AtomicU64::new(0) }; INLINE_WORDS],
            pages: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// Returns `true` if `bit` is currently set. Wait-free.
    #[inline]
    pub fn contains(&self, bit: usize) -> bool {
        let Some((word, mask)) = self.word_read(bit) else {
            return false;
        };
        (word.load(Ordering::Acquire) & mask) != 0
    }

    /// Sets `bit`. Returns `true` if it was **not** previously set (matching `HashSet::insert`).
    #[inline]
    pub fn insert(&self, bit: usize) -> bool {
        let (word, mask) = self.word_write(bit);
        (word.fetch_or(mask, Ordering::AcqRel) & mask) == 0
    }

    /// Clears `bit`. Returns `true` if it was previously set (matching `HashSet::remove`).
    #[inline]
    pub fn remove(&self, bit: usize) -> bool {
        let Some((word, mask)) = self.word_read(bit) else {
            return false;
        };
        (word.fetch_and(!mask, Ordering::AcqRel) & mask) != 0
    }

    /// Clears all bits. Requires exclusive access.
    pub fn clear(&mut self) {
        for word in &mut self.inline {
            *word.get_mut() = 0;
        }
        let table = *self.pages.get_mut();
        if !table.is_null() {
            // SAFETY: `&mut self` guarantees exclusive access to the table and all installed pages.
            let table = unsafe { &mut *table };
            for slot in table.iter_mut() {
                let page = *slot.get_mut();
                if !page.is_null() {
                    let page = unsafe { &mut *page };
                    for word in page.iter_mut() {
                        *word.get_mut() = 0;
                    }
                }
            }
        }
    }

    #[inline]
    fn word_read(&self, bit: usize) -> Option<(&AtomicU64, u64)> {
        if bit < INLINE_BITS {
            return Some((&self.inline[bit >> 6], 1u64 << (bit & 63)));
        }
        let overflow = bit - INLINE_BITS;
        let page_idx = overflow / PAGE_BITS;
        if page_idx >= MAX_PAGES {
            return None;
        }
        let table = self.pages.load(Ordering::Acquire);
        if table.is_null() {
            return None;
        }
        // SAFETY: `table` is heap-allocated and lives until `Drop`.
        let page = unsafe { (*table)[page_idx].load(Ordering::Acquire) };
        if page.is_null() {
            return None;
        }
        let within = overflow % PAGE_BITS;
        // SAFETY: `page` is heap-allocated and lives until `Drop`.
        Some((unsafe { &(*page)[within >> 6] }, 1u64 << (within & 63)))
    }

    #[inline]
    fn word_write(&self, bit: usize) -> (&AtomicU64, u64) {
        if bit < INLINE_BITS {
            return (&self.inline[bit >> 6], 1u64 << (bit & 63));
        }
        assert!(
            bit < MAX_BITS,
            "AtomicBitSet index {bit} exceeds capacity {MAX_BITS}"
        );
        let overflow = bit - INLINE_BITS;
        let page_idx = overflow / PAGE_BITS;
        let table = self.ensure_table();
        // SAFETY: `table` is valid for the lifetime of `self`.
        let slot = unsafe { &(*table)[page_idx] };
        let mut page = slot.load(Ordering::Acquire);
        if page.is_null() {
            let fresh = Box::into_raw(Box::new([const { AtomicU64::new(0) }; PAGE_WORDS]));
            match slot.compare_exchange(
                ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => page = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                    page = existing;
                }
            }
        }
        let within = overflow % PAGE_BITS;
        // SAFETY: `page` is valid for the lifetime of `self`.
        (unsafe { &(*page)[within >> 6] }, 1u64 << (within & 63))
    }

    #[cold]
    fn ensure_table(&self) -> *mut PageTable {
        let existing = self.pages.load(Ordering::Acquire);
        if !existing.is_null() {
            return existing;
        }
        let fresh = Box::into_raw(Box::new([const { AtomicPtr::new(ptr::null_mut()) }; MAX_PAGES]));
        match self.pages.compare_exchange(
            ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => fresh,
            Err(winner) => {
                // SAFETY: `fresh` was never published.
                unsafe { drop(Box::from_raw(fresh)) };
                winner
            }
        }
    }
}

impl Drop for AtomicBitSet {
    fn drop(&mut self) {
        let table = *self.pages.get_mut();
        if !table.is_null() {
            // SAFETY: exclusive ownership in `Drop`; every non-null page was allocated with `Box::into_raw`.
            let table = unsafe { Box::from_raw(table) };
            for mut slot in table.into_iter() {
                let page = *slot.get_mut();
                if !page.is_null() {
                    unsafe { drop(Box::from_raw(page)) };
                }
            }
        }
    }
}

// SAFETY: All interior state is synchronized via atomics.
unsafe impl Send for AtomicBitSet {}
unsafe impl Sync for AtomicBitSet {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn inline_and_overflow_bits() {
        let mut set = AtomicBitSet::new();
        for bit in [0, 1, 63, 64, 255, 256, 4096, 10_000, 100_000] {
            assert!(!set.contains(bit));
            assert!(set.insert(bit));
            assert!(!set.insert(bit));
            assert!(set.contains(bit));
        }
        assert!(set.remove(256));
        assert!(!set.contains(256));
        assert!(!set.remove(256));
        assert!(set.contains(100_000));
        set.clear();
        assert!(!set.contains(0));
        assert!(!set.contains(100_000));
    }

    #[test]
    fn concurrent_inserts_claim_each_bit_once() {
        let set = Arc::new(AtomicBitSet::new());
        let threads = 8;
        let bits = 10_000;
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let set = set.clone();
                thread::spawn(move || {
                    let mut won = 0usize;
                    for b in 0..bits {
                        if set.insert(b) {
                            won += 1;
                        }
                    }
                    won
                })
            })
            .collect();
        let total_won: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_won, bits);
        for b in 0..bits {
            assert!(set.contains(b));
        }
    }
}
