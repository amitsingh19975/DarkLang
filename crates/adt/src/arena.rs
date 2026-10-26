//! Generational arena — dense slab storage with stable, ABA-safe handles.
//!
//! Stores `T` in a contiguous `Vec`; hands back lightweight `Copy` keys made of
//! a slot `index` plus a `generation` counter. Removing a value frees its slot
//! (O(1)) onto an intrusive free list and bumps the slot's generation, so any
//! key minted before the removal fails to resolve afterwards — a stale handle
//! reads `None`/panics loudly instead of silently aliasing whatever value later
//! reused the slot. Inserting reuses a freed slot when one exists (O(1)), so
//! churn-heavy workloads (rewrite-to-fixpoint, worklist drivers) don't grow the
//! backing `Vec` unboundedly.
//!
//! This is the storage + identity subset of an ECS — no component tables, no
//! queries, no scheduler. Order between elements is *not* modeled here; callers
//! that need sequence (e.g. ops within a block) thread their own intrusive
//! links of keys through the stored values.
//!
//! Keys are typed: define a distinct newtype per arena with [`new_arena_key!`]
//! so an `OpId` can never index a `Block` arena. [`DefaultKey`] is provided for
//! one-off uses.

use std::marker::PhantomData;

/// Sentinel for "no slot" in the free list / for an empty arena's head.
const NIL: u32 = u32::MAX;

/// A handle into an [`Arena`]: a slot index plus the generation that slot held
/// when the key was minted. Resolving checks the generation still matches.
///
/// Implement via [`new_arena_key!`] to get a distinct type per arena.
pub trait ArenaKey: Copy + Eq {
    /// Build a key from its raw parts. Called by the arena on insert.
    fn new(index: u32, generation: u32) -> Self;
    /// Slot index this key points at.
    fn index(self) -> u32;
    /// Generation stamp captured at mint time.
    fn generation(self) -> u32;
}

/// One backing slot: either holds a live value (with its current generation) or
/// is free and links to the next free slot. The free-list link lives inside the
/// dead slot, so an empty slot costs no more than an occupied one.
#[derive(Debug, Clone)]
enum Entry<T> {
    Occupied { generation: u32, value: T },
    Free { generation: u32, next_free: u32 },
}

/// Dense generational storage. See module docs.
#[derive(Debug, Clone)]
pub struct Arena<T, K: ArenaKey = DefaultKey> {
    entries: Vec<Entry<T>>,
    /// Head of the intrusive free list (`NIL` when full/empty).
    free_head: u32,
    /// Count of occupied slots.
    len: u32,
    _key: PhantomData<fn() -> K>,
}

impl<T, K: ArenaKey> Default for Arena<T, K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, K: ArenaKey> Arena<T, K> {
    /// Empty arena, no allocation until first insert.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            free_head: NIL,
            len: 0,
            _key: PhantomData,
        }
    }

    /// Empty arena with room for `cap` slots preallocated.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            free_head: NIL,
            len: 0,
            _key: PhantomData,
        }
    }

    /// Number of live values.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// No live values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Insert `value`, returning its fresh key. Reuses a freed slot if any,
    /// else grows the slab. O(1).
    pub fn insert(&mut self, value: T) -> K {
        let head = self.free_head;
        if head != NIL {
            // Reuse a freed slot; its generation was already bumped on removal.
            let slot = &mut self.entries[head as usize];
            let Entry::Free {
                generation,
                next_free,
            } = *slot
            else {
                unreachable!("free list pointed at an occupied slot");
            };
            self.free_head = next_free;
            *slot = Entry::Occupied { generation, value };
            self.len += 1;
            K::new(head, generation)
        } else {
            let index = self.entries.len();
            debug_assert!(index < NIL as usize, "arena slot index space exhausted");
            self.entries.push(Entry::Occupied {
                generation: 0,
                value,
            });
            self.len += 1;
            K::new(index as u32, 0)
        }
    }

    /// Number of slots, live or free: the index the next insert gets when nothing was removed.
    pub fn slots(&self) -> usize {
        self.entries.len()
    }

    /// Moves the values of slots `from..` out, in slot order, and shrinks the arena to `from`
    /// slots. For arenas nothing was ever removed from: `None` (and nothing moved) if a slot in
    /// the range is free or the free list is not empty.
    pub fn take_tail(&mut self, from: usize) -> Option<Vec<T>> {
        if self.free_head != NIL || from > self.entries.len() {
            return None;
        }
        let tail = self.entries.split_off(from);
        let mut out = Vec::with_capacity(tail.len());
        for e in tail {
            match e {
                Entry::Occupied { value, .. } => out.push(value),
                Entry::Free { .. } => unreachable!("free slot with an empty free list"),
            }
        }
        self.len -= out.len() as u32;
        Some(out)
    }

    /// Appends `values` as new live slots (generation 0). Only for an arena with an empty free
    /// list, where the new keys are the next indices in order.
    pub fn extend_dense(&mut self, values: impl IntoIterator<Item = T>) {
        debug_assert_eq!(self.free_head, NIL, "extend_dense on an arena with free slots");
        for value in values {
            self.entries.push(Entry::Occupied { generation: 0, value });
            self.len += 1;
        }
    }

    /// [`extend_dense`](Self::extend_dense) for values that come in several vectors, filled in by
    /// several threads: each vector goes where it falls in the order, so the keys are the same
    /// as if they were pushed one after the other.
    pub fn extend_dense_par(&mut self, parts: Vec<Vec<T>>)
    where
        T: Send,
    {
        use rayon::prelude::*;
        debug_assert_eq!(self.free_head, NIL, "extend_dense_par on an arena with free slots");
        let total: usize = parts.iter().map(Vec::len).sum();
        if total < 1 << 16 {
            self.extend_dense(parts.into_iter().flatten());
            return;
        }
        let before = self.entries.len();
        self.entries.reserve(total);
        let mut room = &mut self.entries.spare_capacity_mut()[..total];
        let mut slots = Vec::with_capacity(parts.len());
        for part in &parts {
            let (mine, rest) = std::mem::take(&mut room).split_at_mut(part.len());
            slots.push(mine);
            room = rest;
        }
        parts.into_par_iter().zip(slots).for_each(|(part, slot)| {
            for (dst, value) in slot.iter_mut().zip(part) {
                dst.write(Entry::Occupied { generation: 0, value });
            }
        });
        // SAFETY: the slots tile `before..before + total` and each was written in full.
        unsafe { self.entries.set_len(before + total) };
        self.len += total as u32;
    }

    /// Remove the value `key` points at, returning it. `None` if the key is
    /// stale (generation mismatch) or out of range. Bumps the slot's generation
    /// so `key` never resolves again.
    pub fn remove(&mut self, key: K) -> Option<T> {
        let slot = self.entries.get_mut(key.index() as usize)?;
        match slot {
            Entry::Occupied { generation, .. } if *generation == key.generation() => {
                let next_gen = generation.wrapping_add(1);
                let old = std::mem::replace(
                    slot,
                    Entry::Free {
                        generation: next_gen,
                        next_free: self.free_head,
                    },
                );
                self.free_head = key.index();
                self.len -= 1;
                match old {
                    Entry::Occupied { value, .. } => Some(value),
                    Entry::Free { .. } => unreachable!(),
                }
            }
            _ => None,
        }
    }

    /// Is `key` live (in range and generation matches)?
    pub fn contains(&self, key: K) -> bool {
        matches!(
            self.entries.get(key.index() as usize),
            Some(Entry::Occupied { generation, .. }) if *generation == key.generation()
        )
    }

    /// Borrow the value `key` points at, or `None` if stale/out of range.
    pub fn get(&self, key: K) -> Option<&T> {
        match self.entries.get(key.index() as usize) {
            Some(Entry::Occupied { generation, value }) if *generation == key.generation() => {
                Some(value)
            }
            _ => None,
        }
    }

    /// Mutably borrow the value `key` points at, or `None` if stale.
    pub fn get_mut(&mut self, key: K) -> Option<&mut T> {
        match self.entries.get_mut(key.index() as usize) {
            Some(Entry::Occupied { generation, value }) if *generation == key.generation() => {
                Some(value)
            }
            _ => None,
        }
    }

    /// Drop all values; generations are reset (existing keys all go stale on the
    /// next reuse). Keeps the allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.free_head = NIL;
        self.len = 0;
    }

    /// Iterate `(key, &value)` over live slots, in slot order (not insertion or
    /// any logical order).
    pub fn iter(&self) -> impl Iterator<Item = (K, &T)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match e {
                Entry::Occupied { generation, value } => {
                    Some((K::new(i as u32, *generation), value))
                }
                Entry::Free { .. } => None,
            })
    }

    /// Iterate `(key, &mut value)` over live slots.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (K, &mut T)> {
        self.entries
            .iter_mut()
            .enumerate()
            .filter_map(|(i, e)| match e {
                Entry::Occupied { generation, value } => {
                    Some((K::new(i as u32, *generation), value))
                }
                Entry::Free { .. } => None,
            })
    }

    /// Keys of all live slots.
    pub fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().map(|(k, _)| k)
    }

    /// Shared references to all live values.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.iter().map(|(_, v)| v)
    }

    /// Mutable references to all live values.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.iter_mut().map(|(_, v)| v)
    }
}

impl<T, K: ArenaKey> std::ops::Index<K> for Arena<T, K> {
    type Output = T;
    fn index(&self, key: K) -> &T {
        self.get(key).expect("arena: stale or out-of-range key")
    }
}

impl<T, K: ArenaKey> std::ops::IndexMut<K> for Arena<T, K> {
    fn index_mut(&mut self, key: K) -> &mut T {
        self.get_mut(key).expect("arena: stale or out-of-range key")
    }
}

/// A ready-made key type for arenas that don't need a domain-specific newtype.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DefaultKey {
    index: u32,
    generation: u32,
}

impl ArenaKey for DefaultKey {
    fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
    fn index(self) -> u32 {
        self.index
    }
    fn generation(self) -> u32 {
        self.generation
    }
}

/// Define a distinct, type-safe [`ArenaKey`] newtype.
///
/// The generated type also carries an [`INVALID`](Self::INVALID) sentinel (slot
/// index `u32::MAX`, which the arena never allocates), an `is_valid()` query,
/// and a `Default` of `INVALID` — so it drops in for code that uses an
/// invalid/placeholder handle (forward declarations, transient construction).
/// Resolving `INVALID` against any arena yields `None` (out of range).
///
/// ```ignore
/// new_arena_key! {
///     /// Handle into the op arena.
///     pub struct OpId;
/// }
/// let mut a: Arena<Op, OpId> = Arena::new();
/// ```
#[macro_export]
macro_rules! new_arena_key {
    ($(#[$meta:meta])* $vis:vis struct $name:ident;) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        $vis struct $name {
            index: u32,
            generation: u32,
        }

        impl $name {
            /// Sentinel handle that resolves to nothing in any arena.
            pub const INVALID: Self = Self {
                index: u32::MAX,
                generation: 0,
            };

            /// Is this a real handle (not the [`INVALID`](Self::INVALID) sentinel)?
            #[inline]
            #[allow(dead_code)] // part of the handle's API; not every arena type calls it
            pub fn is_valid(self) -> bool {
                self.index != u32::MAX
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl $crate::arena::ArenaKey for $name {
            #[inline]
            fn new(index: u32, generation: u32) -> Self {
                Self { index, generation }
            }
            #[inline]
            fn index(self) -> u32 {
                self.index
            }
            #[inline]
            fn generation(self) -> u32 {
                self.generation
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    new_arena_key! {
        struct TestId;
    }

    #[test]
    fn insert_get_remove() {
        let mut a: Arena<i32, TestId> = Arena::new();
        let k = a.insert(42);
        assert_eq!(a.get(k), Some(&42));
        assert_eq!(a.len(), 1);
        assert_eq!(a.remove(k), Some(42));
        assert_eq!(a.get(k), None);
        assert!(a.is_empty());
    }

    #[test]
    fn stale_key_after_reuse() {
        let mut a: Arena<&str, TestId> = Arena::new();
        let k1 = a.insert("first");
        a.remove(k1);
        // Reuses the same slot, but the generation advanced.
        let k2 = a.insert("second");
        assert_eq!(k1.index(), k2.index());
        assert_ne!(k1.generation(), k2.generation());
        assert_eq!(a.get(k1), None, "stale key must not resolve");
        assert_eq!(a.get(k2), Some(&"second"));
    }

    #[test]
    fn slot_reuse_keeps_vec_small() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let mut k = a.insert(0);
        for i in 1..1000 {
            a.remove(k);
            k = a.insert(i);
        }
        assert_eq!(a.len(), 1);
        assert_eq!(a.entries.len(), 1, "churn must reuse the single slot");
    }

    #[test]
    fn double_remove_is_none() {
        let mut a: Arena<i32, TestId> = Arena::new();
        let k = a.insert(7);
        assert_eq!(a.remove(k), Some(7));
        assert_eq!(a.remove(k), None);
    }

    #[test]
    fn iter_visits_live_only() {
        let mut a: Arena<i32, TestId> = Arena::new();
        let _k0 = a.insert(10);
        let k1 = a.insert(20);
        let _k2 = a.insert(30);
        a.remove(k1);
        let mut vals: Vec<i32> = a.values().copied().collect();
        vals.sort();
        assert_eq!(vals, vec![10, 30]);
    }

    #[test]
    fn index_op() {
        let mut a: Arena<i32, TestId> = Arena::new();
        let k = a.insert(5);
        assert_eq!(a[k], 5);
        a[k] = 9;
        assert_eq!(a[k], 9);
    }
}
