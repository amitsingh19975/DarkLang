use std::{
    fmt::{Debug, Display},
    marker::PhantomData,
    ops::Range,
    sync::Arc,
};

use dark_lang_adt::map::{FastBuildHasher, FastMap};
use dashmap::DashMap;
use rug::Integer;

use crate::{define_index, index::Index};

define_index!(IntId {});
define_index!(RealId {});
define_index!(StringId {});
define_index!(IdentifierId {});
define_index!(StringLiteralId {});

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Radix {
    Binary = 2,
    Octal = 8,
    Decimal = 10,
    Hexadecimal = 16,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
pub struct Real {
    pub mantissa: Integer,
    pub exponent: Integer,
    pub is_decimal: bool,
}

impl Real {
    pub fn new(mantissa: Integer, exponent: Integer, is_decimal: bool) -> Self {
        Self {
            mantissa,
            exponent,
            is_decimal,
        }
    }
}

impl Display for Real {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.is_decimal {
            // Binary float — keep scientific notation
            return write!(f, "{} * 2^{}", self.mantissa, self.exponent);
        }

        let neg = self.mantissa < 0;
        let digits = if neg {
            (-self.mantissa.clone()).to_string()
        } else {
            self.mantissa.to_string()
        };

        let exp = self.exponent.to_i64().unwrap_or(0);
        let result = if exp >= 0 {
            // e.g. mantissa=314, exp=2 → "31400"
            let mut s = digits;
            for _ in 0..exp {
                s.push('0');
            }
            s
        } else {
            let shift = (-exp) as usize;
            if shift < digits.len() {
                // Insert decimal point
                let (int_part, frac_part) = digits.split_at(digits.len() - shift);
                format!("{}.{}", int_part, frac_part)
            } else {
                // Need leading zeros: e.g. mantissa=314, exp=-5 → "0.00314"
                let zeros = shift - digits.len();
                format!("0.{}{}", "0".repeat(zeros), digits)
            }
        };

        if neg {
            write!(f, "-{}", result)
        } else {
            write!(f, "{}", result)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ValueStore<V, I> {
    values: Vec<V>,
    _dummy: PhantomData<I>,
}

impl<V, I: Index> ValueStore<V, I> {
    pub fn new() -> Self {
        Self {
            values: Vec::new(),
            _dummy: PhantomData,
        }
    }
}

impl<V, I: Index> ValueStore<V, I> {
    pub fn add(&mut self, value: V) -> I {
        let id = I::from_raw(crate::index::checked_index(self.values.len()));
        assert!(id.is_valid());
        self.values.push(value);
        id
    }

    /// Adds `values` in order: the ids are the next ones, as if each had been added.
    pub fn extend(&mut self, values: impl IntoIterator<Item = V>) {
        self.values.extend(values);
        // the last id must fit
        let _ = I::from_raw(crate::index::checked_index(
            self.values.len().saturating_sub(1),
        ));
    }

    pub fn get(&self, id: &I) -> &V {
        assert!(id.is_valid());
        &self.values[id.value() as usize]
    }

    pub fn try_get(&self, id: &I) -> Option<&V> {
        assert!(id.is_valid());
        self.values.get(id.value() as usize)
    }

    pub fn get_mut(&mut self, id: &I) -> &mut V {
        assert!(id.is_valid());
        &mut self.values[id.value() as usize]
    }

    pub fn try_get_mut(&mut self, id: &I) -> Option<&mut V> {
        assert!(id.is_valid());
        self.values.get_mut(id.value() as usize)
    }

    pub fn mut_address_of(&mut self, id: &I) -> *mut V {
        unsafe { self.values.as_mut_ptr().add(id.value() as usize) }
    }

    pub fn address_of(&self, id: &I) -> *const V {
        unsafe { self.values.as_ptr().add(id.value() as usize) }
    }

    pub fn address_range(&self) -> Range<usize> {
        let start = self.values.as_ptr() as usize;
        let end = start + self.len() * std::mem::size_of::<V>();
        start..end
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn as_slice(&self) -> &[V] {
        &self.values
    }

    pub fn as_mut_slice(&mut self) -> &mut [V] {
        &mut self.values
    }

    pub fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &V> {
        self.as_slice().iter()
    }
}

/// Lock-free, append-only, deduplicating string interner.
///
/// Interning takes `&self`, so multiple lexer threads can share one store with
/// no external locking. `boxcar::Vec` gives stable addresses for the lifetime of
/// the store (strings are never removed), and the `DashMap` deduplicates. The
/// fast path (already interned) is a `&str` lookup with no allocation; only a
/// first-seen string allocates.
#[derive(Debug)]
pub struct ConcurrentStringStore {
    storage: boxcar::Vec<Arc<str>>,
    index: DashMap<Arc<str>, StringId, FastBuildHasher>,
    /// Names this store apart from every other, for the per-thread caches.
    uid: u64,
}

impl Default for ConcurrentStringStore {
    fn default() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            storage: boxcar::Vec::new(),
            index: DashMap::with_hasher(FastBuildHasher::new()),
            uid: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// Strings this thread interned lately, by store. Ids never change once given out, so a hit
    /// is always right, and it spares the shared map (whose lock word every thread would
    /// otherwise bounce between cores for the same few names). Stores `Arc<str>` clones of the
    /// backing `storage` entries so per-thread cache fills perform zero extra heap allocations.
    static RECENT: std::cell::RefCell<Vec<(u64, FastMap<Arc<str>, u32>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A thread remembers at most this many strings per store.
const RECENT_LIMIT: usize = 1 << 16;

impl ConcurrentStringStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&self, value: &str) -> StringId {
        let cached = RECENT.with(|r| {
            let r = r.borrow();
            if let Some((uid, map)) = r.last() {
                if *uid == self.uid {
                    return map.get(value).copied();
                }
            }
            r.iter()
                .rev()
                .skip(1)
                .find(|(uid, _)| *uid == self.uid)
                .and_then(|(_, map)| map.get(value).copied())
        });
        if let Some(raw) = cached {
            return StringId::new(raw as i32);
        }
        let (id, arc) = self.intern_shared(value);
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            let slot = match r.iter().rposition(|(uid, _)| *uid == self.uid) {
                Some(i) => i,
                None => {
                    if r.len() >= 8 {
                        // Reuse the oldest map's bucket allocation instead of freeing & reallocating it.
                        r.rotate_left(1);
                        let last = r.last_mut().expect("non-empty");
                        last.0 = self.uid;
                        last.1.clear();
                        r.len() - 1
                    } else {
                        r.push((self.uid, FastMap::default()));
                        r.len() - 1
                    }
                }
            };
            let last = r.len() - 1;
            if slot != last {
                r.swap(slot, last);
            }
            let map = &mut r[last].1;
            if map.len() >= RECENT_LIMIT {
                map.clear();
            }
            map.insert(arc, id.value() as u32);
        });
        id
    }

    fn intern_shared(&self, value: &str) -> (StringId, Arc<str>) {
        if let Some(id) = self.index.get(value) {
            let id = *id;
            let arc = Arc::clone(self.storage.get(id.value() as usize).expect("string id is live"));
            return (id, arc);
        }
        let key: Arc<str> = Arc::from(value);
        // `entry` serialises racing first-inserts of the same string on one
        // shard, so the push runs at most once and both threads see one id.
        let id = *self
            .index
            .entry(Arc::clone(&key))
            .or_insert_with(|| {
                StringId::new(crate::index::checked_index(
                    self.storage.push(Arc::clone(&key)),
                ))
            });
        (id, key)
    }

    /// Interns an already-allocated `Arc<str>` with zero extra heap allocation on cache miss
    /// (used by [`SharedValueStores::absorb`] and cached AST/token template instantiation).
    pub fn intern_arc(&self, arc: &Arc<str>) -> StringId {
        let value: &str = arc.as_ref();
        let cached = RECENT.with(|r| {
            let r = r.borrow();
            if let Some((uid, map)) = r.last() {
                if *uid == self.uid {
                    return map.get(value).copied();
                }
            }
            r.iter()
                .rev()
                .skip(1)
                .find(|(uid, _)| *uid == self.uid)
                .and_then(|(_, map)| map.get(value).copied())
        });
        if let Some(raw) = cached {
            return StringId::new(raw as i32);
        }
        let (id, stored) = if let Some(id) = self.index.get(value) {
            let id = *id;
            let s = Arc::clone(self.storage.get(id.value() as usize).expect("string id is live"));
            (id, s)
        } else {
            let id = *self
                .index
                .entry(Arc::clone(arc))
                .or_insert_with(|| {
                    StringId::new(crate::index::checked_index(
                        self.storage.push(Arc::clone(arc)),
                    ))
                });
            (id, Arc::clone(arc))
        };
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            let slot = match r.iter().rposition(|(uid, _)| *uid == self.uid) {
                Some(i) => i,
                None => {
                    if r.len() >= 8 {
                        r.rotate_left(1);
                        let last = r.last_mut().expect("non-empty");
                        last.0 = self.uid;
                        last.1.clear();
                        r.len() - 1
                    } else {
                        r.push((self.uid, FastMap::default()));
                        r.len() - 1
                    }
                }
            };
            let last = r.len() - 1;
            if slot != last {
                r.swap(slot, last);
            }
            let map = &mut r[last].1;
            if map.len() >= RECENT_LIMIT {
                map.clear();
            }
            map.insert(stored, id.value() as u32);
        });
        id
    }

    /// Batch-interns every string from `local` into `self` under a single TLS `RECENT` borrow,
    /// returning the remapped `StringId` raw values in `local`'s index order.
    pub fn intern_arc_batch(&self, local: &ConcurrentStringStore) -> Vec<i32> {
        let len = local.len();
        if len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(len);
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            let slot = match r.iter().rposition(|(uid, _)| *uid == self.uid) {
                Some(i) => i,
                None => {
                    if r.len() >= 8 {
                        r.rotate_left(1);
                        let last = r.last_mut().expect("non-empty");
                        last.0 = self.uid;
                        last.1.clear();
                        r.len() - 1
                    } else {
                        r.push((self.uid, FastMap::default()));
                        r.len() - 1
                    }
                }
            };
            let last = r.len() - 1;
            if slot != last {
                r.swap(slot, last);
            }
            let map = &mut r[last].1;
            for i in 0..len {
                let arc = local.storage.get(i).expect("string id is live");
                let value: &str = arc.as_ref();
                if let Some(&raw) = map.get(value) {
                    out.push(raw as i32);
                    continue;
                }
                let (id, stored) = if let Some(id) = self.index.get(value) {
                    let id = *id;
                    let s = Arc::clone(self.storage.get(id.value() as usize).expect("string id is live"));
                    (id, s)
                } else {
                    let id = *self.index.entry(Arc::clone(arc)).or_insert_with(|| {
                        StringId::new(crate::index::checked_index(self.storage.push(Arc::clone(arc))))
                    });
                    (id, Arc::clone(arc))
                };
                if map.len() >= RECENT_LIMIT {
                    map.clear();
                }
                map.insert(stored, id.value() as u32);
                out.push(id.value());
            }
        });
        out
    }

    pub fn get(&self, id: StringId) -> &str {
        self.storage
            .get(id.value() as usize)
            .expect("string id is not live")
    }

    pub fn get_arc(&self, id: StringId) -> Arc<str> {
        Arc::clone(
            self.storage
                .get(id.value() as usize)
                .expect("string id is not live"),
        )
    }

    pub fn try_get(&self, id: StringId) -> Option<&str> {
        self.storage.get(id.value() as usize).map(Arc::as_ref)
    }

    pub fn find(&self, pattern: &str) -> StringId {
        self.index.get(pattern).map_or(StringId::INVALID, |id| *id)
    }

    pub fn len(&self) -> usize {
        self.storage.count()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.count() == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.storage.iter().map(|(_, s)| Arc::as_ref(s))
    }
}

/// Lock-free, append-only store for values interned by identity (no dedup),
/// mirroring [`ValueStore`] but with `&self` insertion for concurrent use.
#[derive(Debug)]
pub struct ConcurrentVec<V, I> {
    storage: boxcar::Vec<V>,
    _phantom: PhantomData<I>,
}

impl<V, I> Default for ConcurrentVec<V, I> {
    fn default() -> Self {
        Self {
            storage: boxcar::Vec::new(),
            _phantom: PhantomData,
        }
    }
}

impl<V: Send + Sync + 'static, I: Index> ConcurrentVec<V, I> {
    pub fn new() -> Self {
        Self {
            storage: boxcar::Vec::new(),
            _phantom: PhantomData,
        }
    }

    pub fn push(&self, value: V) -> I {
        I::from_raw(crate::index::checked_index(self.storage.push(value)))
    }

    pub fn get(&self, id: &I) -> &V {
        self.storage
            .get(id.value() as usize)
            .expect("value id is not live")
    }

    pub fn try_get(&self, id: &I) -> Option<&V> {
        self.storage.get(id.value() as usize)
    }

    pub fn len(&self) -> usize {
        self.storage.count()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.count() == 0
    }
}

/// Typed `&self` view over the shared [`ConcurrentStringStore`]. The `I` type
/// parameter distinguishes identifier and string-literal id spaces even though
/// both share one underlying interner.
pub struct StringStoreView<'a, I: Index> {
    store: &'a ConcurrentStringStore,
    _phantom: PhantomData<I>,
}

impl<'a, I: Index> StringStoreView<'a, I> {
    pub fn new(store: &'a ConcurrentStringStore) -> Self {
        Self {
            store,
            _phantom: PhantomData,
        }
    }

    pub fn intern(&self, value: impl AsRef<str>) -> I {
        I::from_raw(self.store.intern(value.as_ref()).value())
    }

    pub fn intern_arc(&self, value: &Arc<str>) -> I {
        I::from_raw(self.store.intern_arc(value).value())
    }

    pub fn get_arc(&self, id: I) -> Arc<str> {
        self.store.get_arc(StringId::new(id.value()))
    }

    pub fn get(&self, id: I) -> &'static str {
        let s = self.store.get(StringId::new(id.value()));
        // SAFETY: strings are stored as `Arc<str>` in an append-only store and
        // never removed, so the backing allocation outlives any reference the
        // caller can observe. The store lives for the program duration.
        unsafe { std::mem::transmute::<&str, &'static str>(s) }
    }

    pub fn find(&self, pattern: &str) -> I {
        I::from_raw(self.store.find(pattern).value())
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.store.iter()
    }
}

#[derive(Debug, Default)]
pub struct SharedValueStores {
    ints: ConcurrentVec<Integer, IntId>,
    /// Literals that fit an `i64` are deduplicated, so repeated `0`, `1`, `4096`, ... share one id.
    small_ints: DashMap<i64, IntId, FastBuildHasher>,
    reals: ConcurrentVec<Real, RealId>,
    /// A real written the same way twice is one id, so equal constants are equal attributes.
    real_ids: DashMap<Real, RealId, FastBuildHasher>,
    strings: ConcurrentStringStore,
}

/// Entry counts of each id space, for capacity checks in long-lived processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreUsage {
    pub ints: usize,
    pub reals: usize,
    pub strings: usize,
}

impl StoreUsage {
    /// The largest of the counts.
    pub fn max(&self) -> usize {
        self.ints.max(self.reals).max(self.strings)
    }
}

/// Where each id of a store [absorbed](SharedValueStores::absorb) into another landed.
#[derive(Debug, Default)]
pub struct IdMap {
    /// Identifier and string-literal ids (one id space), indexed by the local id.
    pub strings: Vec<i32>,
    pub ints: Vec<i32>,
    pub reals: Vec<i32>,
}

impl SharedValueStores {
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns everything `local` holds into this store, in `local`'s id order, and says where
    /// each id went.
    ///
    /// Stores filled by consecutive pieces of one file, absorbed in file order, end up with the
    /// ids one store filled by the whole file would have: ids are given in order of first
    /// occurrence, and so is the replay.
    pub fn absorb(&self, local: &SharedValueStores) -> IdMap {
        let strings = self.strings.intern_arc_batch(&local.strings);
        let ints = if local.ints.is_empty() {
            Vec::new()
        } else {
            (0..local.ints.len())
                .map(|i| {
                    let v = local.ints.get(&IntId::new(i as i32));
                    if let Some(small) = v.to_i64() {
                        self.intern_int_i64(small).value()
                    } else {
                        self.intern_int(v.clone()).value()
                    }
                })
                .collect()
        };
        let reals = if local.reals.is_empty() {
            Vec::new()
        } else {
            (0..local.reals.len())
                .map(|i| {
                    self.intern_real(local.reals.get(&RealId::new(i as i32)).clone())
                        .value()
                })
                .collect()
        };
        IdMap {
            strings,
            ints,
            reals,
        }
    }

    pub fn identifiers(&self) -> StringStoreView<'_, IdentifierId> {
        StringStoreView::new(&self.strings)
    }

    pub fn string_literals(&self) -> StringStoreView<'_, StringLiteralId> {
        StringStoreView::new(&self.strings)
    }

    pub fn identifiers_ref(&self) -> StringStoreView<'_, IdentifierId> {
        StringStoreView::new(&self.strings)
    }

    pub fn string_literals_ref(&self) -> StringStoreView<'_, StringLiteralId> {
        StringStoreView::new(&self.strings)
    }

    /// Fast path for integers that already fit in `i64`: avoids allocating a `rug::Integer`
    /// on cache hits.
    pub fn intern_int_i64(&self, small: i64) -> IntId {
        if let Some(id) = self.small_ints.get(&small) {
            return *id;
        }
        *self
            .small_ints
            .entry(small)
            .or_insert_with(|| self.ints.push(Integer::from(small)))
    }

    pub fn intern_int(&self, value: Integer) -> IntId {
        let Some(small) = value.to_i64() else {
            return self.ints.push(value);
        };
        if let Some(id) = self.small_ints.get(&small) {
            return *id;
        }
        *self
            .small_ints
            .entry(small)
            .or_insert_with(|| self.ints.push(value))
    }

    pub fn usage(&self) -> StoreUsage {
        StoreUsage {
            ints: self.ints.len(),
            reals: self.reals.len(),
            strings: self.strings.len(),
        }
    }

    pub fn get_int(&self, id: &IntId) -> &Integer {
        self.ints.get(id)
    }

    pub fn try_get_int(&self, id: &IntId) -> Option<&Integer> {
        self.ints.try_get(id)
    }

    pub fn intern_real(&self, value: Real) -> RealId {
        if let Some(id) = self.real_ids.get(&value) {
            return *id;
        }
        *self
            .real_ids
            .entry(value.clone())
            .or_insert_with(|| self.reals.push(value))
    }

    pub fn get_real(&self, id: &RealId) -> &Real {
        self.reals.get(id)
    }

    pub fn try_get_real(&self, id: &RealId) -> Option<&Real> {
        self.reals.try_get(id)
    }
}

#[cfg(test)]
mod small_int_tests {
    use super::*;

    #[test]
    fn small_ints_are_deduplicated() {
        let s = SharedValueStores::new();
        let a = s.intern_int(Integer::from(42));
        let b = s.intern_int(Integer::from(42));
        let c = s.intern_int(Integer::from(-1));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(*s.get_int(&c), -1);
        assert_eq!(s.usage().ints, 2);
    }

    #[test]
    fn big_ints_keep_their_own_ids() {
        let s = SharedValueStores::new();
        let big: Integer = Integer::from(1) << 100u32;
        let a = s.intern_int(big.clone());
        let b = s.intern_int(big.clone());
        assert_ne!(a, b);
        assert_eq!(*s.get_int(&a), big);
    }
}

#[cfg(test)]
mod interning_tests {
    use super::*;

    #[test]
    fn equal_numbers_are_one_id() {
        let stores = SharedValueStores::default();
        assert_eq!(
            stores.intern_int(Integer::from(7)),
            stores.intern_int(Integer::from(7))
        );
        assert_ne!(
            stores.intern_int(Integer::from(7)),
            stores.intern_int(Integer::from(8))
        );
        let real = || Real::new(Integer::from(15), Integer::from(-1), true);
        assert_eq!(stores.intern_real(real()), stores.intern_real(real()));
    }
}
