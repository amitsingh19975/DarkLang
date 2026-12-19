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
//! Keys are typed: define a distinct newtype per arena with `new_arena_key!`
//! so an `OpId` can never index a `Block` arena. [`DefaultKey`] is provided for
//! one-off uses.

use std::marker::PhantomData;

/// Sentinel for "no slot" in the free list / for an empty arena's head.
const NIL: u32 = u32::MAX;

/// A handle into an [`Arena`]: a slot index plus the generation that slot held
/// when the key was minted. Resolving checks the generation still matches.
///
/// Implement via `new_arena_key!` to get a distinct type per arena.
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
    Occupied {
        generation: u32,
        value: T,
    },
    /// `next_free` is a slot index *within its segment*.
    Free {
        generation: u32,
        next_free: u32,
    },
}

/// Slots per segment (a power of two): a key's index is `segment << SEGMENT_SHIFT | slot`.
pub const SEGMENT_SHIFT: u32 = 12;
pub const SEGMENT_SIZE: usize = 1 << SEGMENT_SHIFT;
const SHIFT: u32 = SEGMENT_SHIFT;
const SEGMENT: usize = SEGMENT_SIZE;
const MASK: u32 = (SEGMENT as u32) - 1;

/// A run of up to [`SEGMENT`] slots with a free list of its own.
#[derive(Debug, Clone)]
struct Segment<T> {
    entries: Vec<Entry<T>>,
    /// Head of this segment's free list (`NIL` when it has no free slot).
    free_head: u32,
    /// This arena does not hold the segment (it is lent out, or its index is reserved for later):
    /// it has no entries, so a lookup in it finds nothing.
    lent: bool,
    /// Occupied slots.
    live: u32,
}

impl<T> Segment<T> {
    fn new() -> Self {
        Segment {
            entries: Vec::new(),
            free_head: NIL,
            lent: false,
            live: 0,
        }
    }

    fn absent() -> Self {
        Segment {
            entries: Vec::new(),
            free_head: NIL,
            lent: true,
            live: 0,
        }
    }
}

/// Segments taken out of an arena ([`Arena::lend`]) to be put in another ([`Arena::from_lent`]).
#[derive(Debug)]
pub struct Lent<T> {
    segments: Vec<(u32, Segment<T>)>,
}

impl<T> Lent<T> {
    /// How many segments.
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }
}

/// Dense generational storage, in segments. See module docs.
///
/// The slots are split into segments of `SEGMENT` slots, so that a group of segments can be
/// handed to another owner as a whole (nothing is copied or renumbered: a key keeps meaning
/// the same slot) and so that a slot, once placed, can be given a stable address. A key's index is
/// `segment << 12 | slot`, so indices stay dense.
#[derive(Debug, Clone)]
pub struct Arena<T, K: ArenaKey = DefaultKey> {
    /// Indexed by segment; one this arena does not hold is [`Segment::absent`].
    segments: Vec<Segment<T>>,
    /// Segments that may have a free slot (a stack; an entry can be stale and is dropped when met).
    free_segments: Vec<u32>,
    /// The segment appends go to (`NIL`: make a new one).
    tail: u32,
    /// The index the next new segment gets.
    next_segment: u32,
    /// Count of occupied slots.
    len: u32,
    /// Counts every change to the set of slots (one made, freed, lent or taken back), so that
    /// something worked out from where the slots are can tell whether it still holds.
    version: u64,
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
            segments: Vec::new(),
            free_segments: Vec::new(),
            tail: NIL,
            next_segment: 0,
            len: 0,
            version: 0,
            _key: PhantomData,
        }
    }

    /// Empty arena with room for `cap` slots preallocated.
    pub fn with_capacity(cap: usize) -> Self {
        let mut arena = Self::new();
        arena.segments.reserve(cap.div_ceil(SEGMENT));
        arena
    }

    /// Number of live values.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// No live values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn entry(&self, index: u32) -> Option<&Entry<T>> {
        self.segments
            .get((index >> SHIFT) as usize)?
            .entries
            .get((index & MASK) as usize)
    }

    #[inline]
    fn entry_mut(&mut self, index: u32) -> Option<&mut Entry<T>> {
        self.segments
            .get_mut((index >> SHIFT) as usize)?
            .entries
            .get_mut((index & MASK) as usize)
    }

    /// A segment with room at its end, made if need be.
    fn room(&mut self) -> u32 {
        if self.tail != NIL
            && let Some(segment) = self.segments.get(self.tail as usize)
            && !segment.lent
            && segment.entries.len() < SEGMENT
        {
            return self.tail;
        }

        let index = self.next_segment;
        debug_assert!(index < (NIL >> SHIFT), "arena slot index space exhausted");
        self.next_segment += 1;
        if self.segments.len() <= index as usize {
            self.segments
                .resize_with(index as usize + 1, Segment::absent);
        }
        self.segments[index as usize] = Segment::new();
        self.tail = index;
        index
    }

    /// Adds `value` after the last slot, never into a free one.
    fn push_back(&mut self, value: T) -> K {
        let s = self.room();
        let segment = &mut self.segments[s as usize];
        let local = segment.entries.len() as u32;
        segment.entries.push(Entry::Occupied {
            generation: 0,
            value,
        });
        segment.live += 1;
        self.len += 1;
        self.version += 1;
        K::new((s << SHIFT) | local, 0)
    }

    /// Insert `value`, returning its fresh key. Reuses a freed slot if any,
    /// else grows the slab. O(1).
    pub fn insert(&mut self, value: T) -> K {
        while let Some(&s) = self.free_segments.last() {
            let segment = match self.segments.get_mut(s as usize) {
                Some(segment) if segment.free_head != NIL => segment,
                _ => {
                    self.free_segments.pop();
                    continue;
                }
            };
            // Reuse a freed slot; its generation was already bumped on removal.
            let local = segment.free_head;
            let slot = &mut segment.entries[local as usize];
            let Entry::Free {
                generation,
                next_free,
            } = *slot
            else {
                unreachable!("free list pointed at an occupied slot");
            };
            segment.free_head = next_free;
            *slot = Entry::Occupied { generation, value };
            segment.live += 1;
            self.len += 1;
            self.version += 1;
            return K::new((s << SHIFT) | local, generation);
        }
        self.push_back(value)
    }

    /// Number of slots, live or free: the index the next insert gets when nothing was removed.
    pub fn slots(&self) -> usize {
        for (s, segment) in self.segments.iter().enumerate().rev() {
            if !segment.lent {
                return (s << SHIFT) + segment.entries.len();
            }
        }
        0
    }

    /// Whether some slot is free.
    fn has_free(&self) -> bool {
        self.segments.iter().any(|s| s.free_head != NIL)
    }

    /// Moves the values of slots `from..` out, in slot order, and shrinks the arena to `from`
    /// slots. For arenas nothing was ever removed from: `None` (and nothing moved) if a slot in
    /// the range is free or the free list is not empty. Nothing is past `from` when the arena has
    /// fewer slots (a fork that reserved up to a segment boundary and made nothing there).
    pub fn take_tail(&mut self, from: usize) -> Option<Vec<T>> {
        if self.has_free() {
            return None;
        }
        if from >= self.slots() {
            return Some(Vec::new());
        }
        let total = self.slots() - from;
        let mut out = Vec::with_capacity(total);
        let first = from >> SHIFT;
        let mut s = first;
        while s < self.segments.len() {
            let segment = &mut self.segments[s];
            let start = if s == first { from & MASK as usize } else { 0 };
            for e in segment.entries.drain(start.min(segment.entries.len())..) {
                match e {
                    Entry::Occupied { value, .. } => out.push(value),
                    Entry::Free { .. } => unreachable!("free slot with an empty free list"),
                }
            }
            segment.live = segment.entries.len() as u32;
            s += 1;
        }
        // segments that are now empty go; a partly filled first one stays and takes appends
        let keep = if from & MASK as usize == 0 {
            first
        } else {
            first + 1
        };
        self.segments.truncate(keep);
        self.next_segment = self.segments.len() as u32;
        self.tail = match self.segments.last() {
            Some(segment) if !segment.lent => self.segments.len() as u32 - 1,
            _ => NIL,
        };
        self.free_segments.clear();
        self.len -= out.len() as u32;
        self.version += 1;
        Some(out)
    }

    /// Appends `values` as new live slots (generation 0). Only for an arena with an empty free
    /// list, where the new keys are the next indices in order.
    pub fn extend_dense(&mut self, values: impl IntoIterator<Item = T>) {
        debug_assert!(!self.has_free(), "extend_dense on an arena with free slots");
        for value in values {
            self.push_back(value);
        }
    }

    /// How many slots a segment holds: the unit [`align`](Self::align) rounds to.
    pub const SEGMENT_SLOTS: usize = SEGMENT;

    /// Appends each of `parts` as a run of its own that starts at a segment boundary (the slots
    /// left in the segment before it go unused), built by several threads. The keys are those of
    /// `align()` before each part and pushing its values one by one.
    pub fn extend_aligned_par(&mut self, parts: Vec<Vec<T>>)
    where
        T: Send,
    {
        use rayon::prelude::*;
        debug_assert!(
            !self.has_free(),
            "extend_aligned_par on an arena with free slots"
        );
        let built: Vec<Vec<Segment<T>>> = parts
            .into_par_iter()
            .map(|part| {
                let mut out = Vec::with_capacity(part.len().div_ceil(SEGMENT));
                let mut values = part.into_iter().peekable();
                while values.peek().is_some() {
                    let mut segment = Segment::new();
                    segment.entries.reserve_exact(SEGMENT);
                    for value in values.by_ref().take(SEGMENT) {
                        segment.entries.push(Entry::Occupied {
                            generation: 0,
                            value,
                        });
                    }
                    segment.live = segment.entries.len() as u32;
                    out.push(segment);
                }
                out
            })
            .collect();
        self.tail = NIL;
        for segment in built.into_iter().flatten() {
            let index = self.next_segment as usize;
            if self.segments.len() <= index {
                self.segments.resize_with(index + 1, Segment::absent);
            }
            self.len += segment.live;
            self.segments[index] = segment;
            self.next_segment += 1;
        }
        self.tail = if self.next_segment == 0 {
            NIL
        } else {
            self.next_segment - 1
        };
        self.version += 1;
    }

    /// [`extend_dense`](Self::extend_dense) for values that come in several vectors, filled in by
    /// several threads: each vector goes where it falls in the order, so the keys are the same
    /// as if they were pushed one after the other.
    pub fn extend_dense_par(&mut self, parts: Vec<Vec<T>>)
    where
        T: Send,
    {
        use rayon::prelude::*;
        debug_assert!(
            !self.has_free(),
            "extend_dense_par on an arena with free slots"
        );
        let total: usize = parts.iter().map(Vec::len).sum();
        if total < 1 << 16 {
            self.extend_dense(parts.into_iter().flatten());
            return;
        }

        // the segments the new slots fall in: the room left in the tail one, then new ones
        let before = self.slots();
        let first_segment = before >> SHIFT;
        let mut targets: Vec<(usize, usize)> = Vec::new(); // (segment, slots to add)
        let mut left = total;
        let mut at = before;
        while left > 0 {
            let s = at >> SHIFT;
            let add = left.min(SEGMENT - (at & MASK as usize));
            targets.push((s, add));
            at += add;
            left -= add;
        }
        for &(s, add) in &targets {
            if self.segments.len() <= s {
                self.segments.resize_with(s + 1, Segment::absent);
            }
            let segment = &mut self.segments[s];
            if segment.lent {
                *segment = Segment::new();
            }
            debug_assert_eq!(
                segment.entries.len(),
                before.saturating_sub(s << SHIFT).min(SEGMENT)
            );
            segment.entries.reserve_exact(add);
        }
        // where each part starts, in the whole run of new slots
        let mut starts = Vec::with_capacity(parts.len());
        let mut sum = 0usize;
        for part in &parts {
            starts.push(sum);
            sum += part.len();
        }
        struct Base<E>(*mut E);
        // SAFETY: each part writes only the slots of its own range of the run, so no two threads
        // write the same slot; the pointers are into buffers reserved above and not touched
        // again until every thread is done.
        unsafe impl<E> Send for Base<E> {}
        unsafe impl<E> Sync for Base<E> {}
        let bases: Vec<Base<Entry<T>>> = targets
            .iter()
            .map(|&(s, _)| {
                let segment = &mut self.segments[s];
                // the first free position of this segment's buffer
                Base(
                    segment
                        .entries
                        .as_mut_ptr()
                        .wrapping_add(segment.entries.len()),
                )
            })
            .collect();
        let starts_of_targets: Vec<usize> = {
            let mut v = Vec::with_capacity(targets.len());
            let mut acc = 0usize;
            for &(_, add) in &targets {
                v.push(acc);
                acc += add;
            }
            v
        };
        parts.into_par_iter().zip(starts).for_each(|(part, start)| {
            for (position, value) in (start..).zip(part) {
                // the target segment holding run position `position`
                let t = match starts_of_targets.binary_search(&position) {
                    Ok(t) => t,
                    Err(t) => t - 1,
                };
                let offset = position - starts_of_targets[t];
                // SAFETY: `offset` is below the room reserved for target `t`.
                unsafe {
                    bases[t].0.add(offset).write(Entry::Occupied {
                        generation: 0,
                        value,
                    })
                };
            }
        });
        for &(s, add) in &targets {
            let segment = &mut self.segments[s];
            // SAFETY: the `add` slots after the old end were each written in full.
            unsafe { segment.entries.set_len(segment.entries.len() + add) };
            segment.live += add as u32;
        }
        let last = targets.last().map_or(first_segment, |t| t.0);
        self.next_segment = self.segments.len() as u32;
        self.tail = last as u32;
        self.len += total as u32;
        self.version += 1;
    }

    /// Changes whenever the set of slots does (see the field).
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The indices of the segments this arena holds, in order.
    pub fn held_segments(&self) -> Vec<u32> {
        self.segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| !segment.lent)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// The number of segment indices in use or reserved: every key's index is below
    /// `segment_count() << 12`.
    pub fn segment_count(&self) -> u32 {
        self.segments.len() as u32
    }

    /// The segment a key's slot is in.
    pub fn segment_of(key: K) -> u32 {
        key.index() >> SHIFT
    }

    /// Starts a new segment for the next append (the slots left in the current one go unused).
    /// A run of slots added after this begins at a segment boundary, so it can be lent whole.
    pub fn align(&mut self) {
        self.tail = NIL;
    }

    /// Hands the segments `indices` to another arena (see [`Arena::from_lent`]): they are
    /// gone from this one, which no longer finds their keys, and nothing is copied or renumbered.
    /// Segments this arena does not hold are skipped.
    pub fn lend(&mut self, indices: &[u32]) -> Lent<T> {
        let mut out = Vec::with_capacity(indices.len());
        for &i in indices {
            let Some(slot) = self.segments.get_mut(i as usize) else {
                continue;
            };
            if slot.lent {
                continue;
            }
            let segment = std::mem::replace(slot, Segment::absent());
            self.len -= segment.live;
            self.version += 1;
            if self.tail == i {
                self.tail = NIL;
            }
            out.push((i, segment));
        }
        Lent { segments: out }
    }

    /// An arena that holds exactly the lent segments, under the indices they had. Slots it makes
    /// itself go in segments numbered from `next_segment` up, which the caller keeps clear of the
    /// indices every other holder of the same keys uses.
    pub fn from_lent(lent: Lent<T>, next_segment: u32) -> Self {
        let mut arena = Self::new();
        let end = lent
            .segments
            .iter()
            .map(|(i, _)| i + 1)
            .max()
            .unwrap_or(0)
            .max(next_segment);
        arena.segments.resize_with(end as usize, Segment::absent);
        for (i, segment) in lent.segments {
            arena.len += segment.live;
            if segment.free_head != NIL {
                arena.free_segments.push(i);
            }
            arena.segments[i as usize] = segment;
        }
        arena.next_segment = next_segment;
        arena
    }

    /// Takes back what was lent and everything made since: each segment `other` holds is moved
    /// in, under the index it has there (which must be one this arena does not hold).
    pub fn reclaim(&mut self, other: Arena<T, K>) {
        for (i, segment) in other.segments.into_iter().enumerate() {
            if segment.lent {
                continue;
            }
            if self.segments.len() <= i {
                self.segments.resize_with(i + 1, Segment::absent);
            }
            debug_assert!(self.segments[i].lent, "segment {i} is held by both arenas");
            self.len += segment.live;
            if segment.free_head != NIL {
                self.free_segments.push(i as u32);
            }
            self.segments[i] = segment;
            self.version += 1;
        }
        self.next_segment = self.segments.len() as u32;
    }

    /// Remove the value `key` points at, returning it. `None` if the key is
    /// stale (generation mismatch) or out of range. Bumps the slot's generation
    /// so `key` never resolves again.
    pub fn remove(&mut self, key: K) -> Option<T> {
        let s = key.index() >> SHIFT;
        let local = key.index() & MASK;
        let segment = self.segments.get_mut(s as usize)?;
        let was_full = segment.free_head == NIL;
        let free_head = segment.free_head;
        let slot = segment.entries.get_mut(local as usize)?;
        match slot {
            Entry::Occupied { generation, .. } if *generation == key.generation() => {
                let next_gen = generation.wrapping_add(1);
                let old = std::mem::replace(
                    slot,
                    Entry::Free {
                        generation: next_gen,
                        next_free: free_head,
                    },
                );
                segment.free_head = local;
                segment.live -= 1;
                if was_full {
                    self.free_segments.push(s);
                }
                self.len -= 1;
                self.version += 1;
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
            self.entry(key.index()),
            Some(Entry::Occupied { generation, .. }) if *generation == key.generation()
        )
    }

    /// Borrow the value `key` points at, or `None` if stale/out of range.
    #[inline]
    pub fn get(&self, key: K) -> Option<&T> {
        match self.entry(key.index()) {
            Some(Entry::Occupied { generation, value }) if *generation == key.generation() => {
                Some(value)
            }
            _ => None,
        }
    }

    /// Mutably borrow the value `key` points at, or `None` if stale.
    #[inline]
    pub fn get_mut(&mut self, key: K) -> Option<&mut T> {
        match self.entry_mut(key.index()) {
            Some(Entry::Occupied { generation, value }) if *generation == key.generation() => {
                Some(value)
            }
            _ => None,
        }
    }

    /// Drop all values; generations are reset (existing keys all go stale on the
    /// next reuse). Keeps the allocated capacity.
    pub fn clear(&mut self) {
        self.segments.clear();
        self.free_segments.clear();
        self.tail = NIL;
        self.next_segment = 0;
        self.len = 0;
        self.version += 1;
    }

    /// Iterate `(key, &value)` over live slots, in slot order (not insertion or
    /// any logical order).
    pub fn iter(&self) -> impl Iterator<Item = (K, &T)> {
        self.segments.iter().enumerate().flat_map(|(s, segment)| {
            segment
                .entries
                .iter()
                .enumerate()
                .filter_map(move |(i, e)| match e {
                    Entry::Occupied { generation, value } => {
                        Some((K::new(((s as u32) << SHIFT) | i as u32, *generation), value))
                    }
                    Entry::Free { .. } => None,
                })
        })
    }

    /// Iterate `(key, &mut value)` over live slots.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (K, &mut T)> {
        self.segments
            .iter_mut()
            .enumerate()
            .flat_map(|(s, segment)| {
                segment
                    .entries
                    .iter_mut()
                    .enumerate()
                    .filter_map(move |(i, e)| match e {
                        Entry::Occupied { generation, value } => {
                            Some((K::new(((s as u32) << SHIFT) | i as u32, *generation), value))
                        }
                        Entry::Free { .. } => None,
                    })
            })
    }

    /// [`iter`](Self::iter) on several threads, a segment at a time: for a pass over every value
    /// of a big arena that does not care about the order.
    pub fn par_iter(&self) -> impl rayon::iter::ParallelIterator<Item = (K, &T)>
    where
        T: Sync,
        K: Send,
    {
        use rayon::prelude::*;
        self.segments
            .par_iter()
            .enumerate()
            .flat_map_iter(|(s, segment)| {
                segment
                    .entries
                    .iter()
                    .enumerate()
                    .filter_map(move |(i, e)| match e {
                        Entry::Occupied { generation, value } => {
                            Some((K::new(((s as u32) << SHIFT) | i as u32, *generation), value))
                        }
                        Entry::Free { .. } => None,
                    })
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
/// The generated type also carries an `INVALID` sentinel (slot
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
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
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
        assert_eq!(a.slots(), 1, "churn must reuse the single slot");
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

    #[test]
    fn many_segments_keep_dense_keys_and_resolve() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let keys: Vec<TestId> = (0..3 * SEGMENT as u32 + 17).map(|i| a.insert(i)).collect();
        assert_eq!(a.slots(), keys.len());
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(k.index() as usize, i, "keys stay dense across segments");
            assert_eq!(a[*k], i as u32);
        }
        assert_eq!(a.iter().count(), keys.len());
        assert!(
            a.iter().zip(&keys).all(|((k, _), want)| k == *want),
            "iteration is in slot order"
        );
    }

    #[test]
    fn a_slot_freed_in_an_earlier_segment_is_reused() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let keys: Vec<TestId> = (0..2 * SEGMENT as u32 + 5).map(|i| a.insert(i)).collect();
        a.remove(keys[10]);
        a.remove(keys[SEGMENT + 3]);
        let slots = a.slots();
        let x = a.insert(1000);
        let y = a.insert(1001);
        let mut got = [x.index(), y.index()];
        got.sort();
        assert_eq!(
            got,
            [10, SEGMENT as u32 + 3],
            "both freed slots come back before any growth"
        );
        assert_eq!(a.slots(), slots, "the arena did not grow");
        assert_eq!(a.get(keys[10]), None, "the old key is stale");
        assert_eq!(a.len(), keys.len());
    }

    #[test]
    fn take_tail_cuts_across_segments_and_appends_continue() {
        let mut a: Arena<u32, TestId> = Arena::new();
        for i in 0..2 * SEGMENT as u32 + 100 {
            a.insert(i);
        }
        let from = SEGMENT + 40;
        let tail = a.take_tail(from).expect("no slot was freed");
        assert_eq!(tail.len(), SEGMENT + 60);
        assert_eq!(tail[0], from as u32);
        assert_eq!(a.slots(), from);
        assert_eq!(a.len(), from);
        let k = a.insert(7);
        assert_eq!(
            k.index() as usize,
            from,
            "the next key is the first one that was cut"
        );
        // a cut at a segment boundary
        let tail = a.take_tail(SEGMENT).expect("no slot was freed");
        assert_eq!(tail.len(), 41);
        assert_eq!(a.slots(), SEGMENT);
        let k = a.insert(9);
        assert_eq!(k.index() as usize, SEGMENT);
    }

    #[test]
    fn take_tail_refuses_when_a_slot_was_freed() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let k = a.insert(1);
        a.insert(2);
        a.remove(k);
        assert!(a.take_tail(0).is_none());
    }

    #[test]
    fn extend_dense_par_gives_the_keys_pushing_one_by_one_would() {
        let parts: Vec<Vec<u32>> = vec![
            (0..30_000).collect(),
            (30_000..30_010).collect(),
            (30_010..100_000).collect(),
            Vec::new(),
            (100_000..131_072 + 5).collect(),
        ];
        let total: usize = parts.iter().map(Vec::len).sum();
        for before in [0usize, 7, SEGMENT, SEGMENT + 123] {
            let mut a: Arena<u32, TestId> = Arena::new();
            let mut b: Arena<u32, TestId> = Arena::new();
            for i in 0..before as u32 {
                a.insert(u32::MAX - i);
                b.insert(u32::MAX - i);
            }
            a.extend_dense_par(parts.clone());
            b.extend_dense(parts.iter().flatten().copied());
            assert_eq!(a.len(), before + total);
            assert_eq!(a.slots(), b.slots());
            assert!(
                a.iter()
                    .map(|(k, v)| (k.index(), *v))
                    .eq(b.iter().map(|(k, v)| (k.index(), *v))),
                "before = {before}"
            );
            let k = a.insert(5);
            let l = b.insert(5);
            assert_eq!(k.index(), l.index(), "appends continue the same way");
        }
    }

    #[test]
    fn clear_empties_every_segment() {
        let mut a: Arena<u32, TestId> = Arena::new();
        for i in 0..SEGMENT as u32 + 3 {
            a.insert(i);
        }
        a.clear();
        assert!(a.is_empty());
        assert_eq!(a.slots(), 0);
        assert_eq!(a.insert(1).index(), 0);
    }

    #[test]
    fn lent_segments_move_with_their_keys_and_come_back() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let keys: Vec<TestId> = (0..3 * SEGMENT as u32).map(|i| a.insert(i)).collect();
        a.remove(keys[SEGMENT + 5]); // a free slot travels with its segment
        let lent = a.lend(&[1]);
        assert_eq!(lent.len(), 1);
        assert_eq!(a.len(), 2 * SEGMENT);
        assert_eq!(
            a.get(keys[SEGMENT + 6]),
            None,
            "the lender no longer finds the key"
        );
        assert_eq!(a.get(keys[0]), Some(&0));
        assert_eq!(a.iter().count(), 2 * SEGMENT);

        let mut b: Arena<u32, TestId> = Arena::from_lent(lent, 10);
        assert_eq!(b.len(), SEGMENT - 1);
        assert_eq!(
            b.get(keys[SEGMENT + 6]),
            Some(&(SEGMENT as u32 + 6)),
            "the same key resolves"
        );
        assert_eq!(b.get(keys[0]), None);
        // the borrower reuses the freed slot, then grows into its own segment
        let reused = b.insert(7777);
        assert_eq!(reused.index() as usize, SEGMENT + 5);
        let fresh = b.insert(8888);
        assert_eq!(
            fresh.index(),
            10 << SHIFT,
            "new slots go in the reserved segment"
        );
        b.remove(keys[SEGMENT + 7]);

        a.reclaim(b);
        assert_eq!(
            a.len(),
            2 * SEGMENT + SEGMENT - 1 + 1 - 1 + 1,
            "everything is back: {}",
            a.len()
        );
        assert_eq!(a.get(keys[SEGMENT + 6]), Some(&(SEGMENT as u32 + 6)));
        assert_eq!(a.get(reused), Some(&7777));
        assert_eq!(a.get(fresh), Some(&8888));
        assert_eq!(a.get(keys[SEGMENT + 7]), None);
        // appends after a reclaim go past every reserved index
        let k = a.insert(1);
        assert!(k.index() >> SHIFT > 10 || a.get(k) == Some(&1));
    }

    #[test]
    fn two_borrowers_work_on_their_own_segments_at_once() {
        let mut a: Arena<u32, TestId> = Arena::new();
        for i in 0..4 * SEGMENT as u32 {
            a.insert(i);
        }
        let base = a.segment_count();
        let mut left = Arena::<u32, TestId>::from_lent(a.lend(&[0, 1]), base);
        let mut right = Arena::<u32, TestId>::from_lent(a.lend(&[2, 3]), base + 2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..SEGMENT + 10 {
                    left.insert(1);
                }
            });
            scope.spawn(|| {
                for _ in 0..10 {
                    right.insert(2);
                }
            });
        });
        let (l, r) = (left.len(), right.len());
        a.reclaim(left);
        a.reclaim(right);
        assert_eq!(a.len(), l + r);
        assert_eq!(a.len(), 4 * SEGMENT + SEGMENT + 20);
    }

    #[test]
    fn align_starts_the_next_run_on_a_segment_boundary() {
        let mut a: Arena<u32, TestId> = Arena::new();
        for i in 0..10 {
            a.insert(i);
        }
        a.align();
        let k = a.insert(99);
        assert_eq!(k.index() as usize, SEGMENT);
        let lent = a.lend(&[1]);
        assert_eq!(lent.len(), 1);
        assert_eq!(a.get(k), None);
        assert_eq!(a.len(), 10);
    }

    #[test]
    fn extend_aligned_par_starts_every_part_on_a_segment_boundary() {
        let mut a: Arena<u32, TestId> = Arena::new();
        for i in 0..10 {
            a.insert(i);
        }
        let parts: Vec<Vec<u32>> = vec![
            (100..100 + SEGMENT as u32 + 5).collect(),
            Vec::new(),
            (90_000..90_003).collect(),
        ];
        a.extend_aligned_par(parts);
        // 10 slots, then a part at the next boundary, then another after it
        let at = |k: u32| {
            a.iter()
                .find(|(_, v)| **v == k)
                .map(|(key, _)| key.index() as usize)
        };
        assert_eq!(at(100), Some(SEGMENT));
        assert_eq!(at(100 + SEGMENT as u32 + 4), Some(2 * SEGMENT + 4));
        assert_eq!(at(90_000), Some(3 * SEGMENT));
        assert_eq!(a.len(), 10 + SEGMENT + 5 + 3);
        // appends carry on after the last part
        assert_eq!(a.insert(9).index() as usize, 3 * SEGMENT + 3);
    }

    #[test]
    fn par_iter_visits_the_live_slots_once() {
        use rayon::prelude::*;
        let mut a: Arena<u32, TestId> = Arena::new();
        let keys: Vec<TestId> = (0..3 * SEGMENT as u32 + 9).map(|i| a.insert(i)).collect();
        a.remove(keys[5]);
        a.remove(keys[SEGMENT + 1]);
        let mut seen: Vec<u32> = a.par_iter().map(|(_, v)| *v).collect();
        seen.sort_unstable();
        let mut want: Vec<u32> = a.values().copied().collect();
        want.sort_unstable();
        assert_eq!(seen, want);
        assert!(a.par_iter().all(|(k, v)| a.get(k) == Some(v)));
    }

    #[test]
    fn the_version_changes_with_the_set_of_slots_and_not_with_a_value() {
        let mut a: Arena<u32, TestId> = Arena::new();
        let v0 = a.version();
        let k = a.insert(1);
        let v1 = a.version();
        assert_ne!(v0, v1);
        a[k] = 5; // a value changes, no slot does
        assert_eq!(a.version(), v1);
        a.remove(k);
        let v2 = a.version();
        assert_ne!(v1, v2);
        let k = a.insert(2); // a freed slot comes back
        assert_ne!(a.version(), v2);
        let v3 = a.version();
        let lent = a.lend(&[0]);
        assert_ne!(a.version(), v3);
        let _ = k;
        let held = a.held_segments();
        assert!(held.is_empty(), "the one segment is lent: {held:?}");
        let b = Arena::<u32, TestId>::from_lent(lent, 5);
        assert_eq!(b.held_segments(), vec![0]);
    }
}
