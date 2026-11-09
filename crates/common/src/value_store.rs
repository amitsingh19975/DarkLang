use std::{
    collections::HashMap,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    ops::Range,
    sync::Arc,
};

use ahash::AHashMap;
use dashmap::DashMap;
use rug::Integer;
use smallvec::SmallVec;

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
    values: SmallVec<[V; 8]>,
    _dummy: PhantomData<I>,
}

impl<V, I: Index> ValueStore<V, I> {
    pub fn new() -> Self {
        Self {
            values: SmallVec::new(),
            _dummy: PhantomData,
        }
    }
}

impl<V, I: Index> ValueStore<V, I> {
    pub fn add(&mut self, value: V) -> I {
        let id = I::from_raw(crate::index::checked_index(self.values.len()));
        assert!(id.is_valid());
        self.values.push(value.into());
        return id;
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
        let end = start + self.len();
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

const TRANSITION_THRESHOLD: usize = 32;

#[derive(Debug, Clone)]
struct PtrKey<V>(*const V);

impl<V: Hash> Hash for PtrKey<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        unsafe { (*self.0).hash(state) }
    }
}

impl<V: PartialEq> PartialEq for PtrKey<V> {
    fn eq(&self, other: &Self) -> bool {
        unsafe { (*self.0) == (*other.0) }
    }
}

impl<V: Eq> Eq for PtrKey<V> {}

// SAFETY: PtrKey is only used inside UniqueValueStore, which enforces the
// pointer validity invariant (Box lives as long as the store).
unsafe impl<V: Send> Send for PtrKey<V> {}
unsafe impl<V: Sync> Sync for PtrKey<V> {}

#[derive(Debug, Clone)]
pub struct UniqueValueStore<V: Hash + Eq, I> {
    values: Vec<Box<V>>,
    map: Option<HashMap<PtrKey<V>, I>>,
}

impl<V: Hash + Eq, I: Index> Default for UniqueValueStore<V, I> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            map: None,
        }
    }
}

impl<V: Hash + Eq + Send, I: Send> UniqueValueStore<V, I> {
    // The raw pointers in `PtrKey` point into our owned `Vec<Box<V>>`, so
    // they are valid for the lifetime of `self`.  We assert Send/Sync manually
    // because raw pointers suppress the auto-impls.
}

unsafe impl<V: Hash + Eq + Send, I: Send> Send for UniqueValueStore<V, I> {}
unsafe impl<V: Hash + Eq + Sync, I: Sync> Sync for UniqueValueStore<V, I> {}

impl<V: Hash + Eq, I: Index> UniqueValueStore<V, I> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, value: V) -> I {
        // --- existence check ---
        if let Some(map) = &self.map {
            // Fast path: O(1) hash lookup.
            // We need a PtrKey but we only have `value` on the stack.
            // Temporarily point at the stack value — we never store this key.
            let probe = PtrKey(&value as *const V);
            if let Some(id) = map.get(&probe) {
                return id.clone();
            }
        } else {
            // Slow path: linear scan (cheap for small n).
            if let Some(id) = self.find_linear(&value) {
                return id;
            }
        }

        let id = I::from_raw(crate::index::checked_index(self.values.len()));
        assert!(id.is_valid(), "index overflow");

        let b = Box::new(value);
        let ptr: *const V = &*b;
        self.values.push(b);

        if let Some(map) = &mut self.map {
            map.insert(PtrKey(ptr), id.clone());
        } else if self.values.len() >= TRANSITION_THRESHOLD {
            // Just crossed the threshold — build the map for the first time
            // (or rebuild it after a get_mut invalidation).
            self.rebuild_map();
        }

        id
    }

    pub fn get(&self, id: &I) -> &V {
        assert!(id.is_valid());
        &self.values[id.value() as usize]
    }

    pub fn try_get(&self, id: &I) -> Option<&V> {
        if !id.is_valid() {
            return None;
        }
        self.values.get(id.value() as usize).map(|v| &**v)
    }

    pub fn get_mut(&mut self, id: &I) -> &mut V {
        assert!(id.is_valid());
        self.map = None;
        &mut self.values[id.value() as usize]
    }

    pub fn iter(&self) -> impl Iterator<Item = &V> {
        self.values.iter().map(|b| b.as_ref())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.map = None;
        self.values.iter_mut().map(|b| b.as_mut())
    }

    pub fn as_slice(&self) -> &[Box<V>] {
        self.values.as_slice()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
        if let Some(map) = &mut self.map {
            map.reserve(additional);
        }
    }

    pub fn clear(&mut self) {
        self.map = None;
        self.values.clear();
    }

    fn find_linear(&self, value: &V) -> Option<I> {
        self.values.iter().enumerate().find_map(|(i, b)| {
            if b.as_ref() == value {
                Some(I::from_raw(crate::index::checked_index(i)))
            } else {
                None
            }
        })
    }

    fn rebuild_map(&mut self) {
        let mut map = HashMap::with_capacity(self.values.len());
        for (i, b) in self.values.iter().enumerate() {
            map.insert(
                PtrKey(b.as_ref() as *const V),
                I::from_raw(crate::index::checked_index(i)),
            );
        }
        self.map = Some(map);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VecValueStore<V: Hash + Eq + 'static, I> {
    values: SmallVec<[Box<[V]>; 2]>,
    map: AHashMap<&'static [V], I>,
}

impl<V: Hash + Eq + 'static + Default, I: Index> VecValueStore<V, I> {
    pub fn new() -> Self {
        Self::default()
    }
}

#[allow(dead_code)] // lookups for a store that is only filled so far
impl<V: Hash + Eq + 'static, I: Index> VecValueStore<V, I> {
    pub fn add(&mut self, value: Vec<V>) -> I {
        // Check if already exists
        if let Some(id) = self.map.get(value.as_slice()) {
            return id.clone();
        }
        // Create new ID
        let id = I::from_raw(crate::index::checked_index(self.values.len()));
        debug_assert!(id.is_valid());
        // Convert to Box<[V]> for stable heap address
        let boxed: Box<[V]> = value.into_boxed_slice();
        // SAFETY: We never remove entries from the store, so this reference
        // remains valid for the lifetime of the BytesValueStore.
        // The Box<[V]> guarantees stable heap storage.
        let static_ref: &'static [V] =
            unsafe { std::mem::transmute::<&[V], &'static [V]>(&*boxed) };
        // Store the boxed bytes
        self.values.push(boxed);
        // Map the static reference to the ID
        self.map.insert(static_ref, id.clone());
        id
    }

    fn get(&self, id: &I) -> &[V] {
        assert!(id.is_valid());
        &self.values[id.value() as usize]
    }

    fn get_mut(&mut self, id: &I) -> &mut [V] {
        assert!(id.is_valid());
        &mut self.values[id.value() as usize]
    }

    fn find(&self, pattern: &[V]) -> I {
        let Some(id) = self.map.get(pattern) else {
            return I::from_raw(-1);
        };
        id.clone()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn as_slice(&self) -> &[Box<[V]>] {
        &self.values
    }

    fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
        self.map.reserve(additional);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.values.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StringValueStore {
    values: SmallVec<[Box<str>; 8]>,
    map: AHashMap<&'static str, StringId>,
}

impl StringValueStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl StringValueStore {
    pub fn add(&mut self, value: impl Into<String>) -> StringId {
        let value = value.into();

        // Check if already exists
        if let Some(&id) = self.map.get(value.as_str()) {
            return id;
        }

        // Create new ID
        let id = StringId::new(crate::index::checked_index(self.values.len()));
        debug_assert!(id.is_valid());

        // Convert to Box<str> for stable heap address
        let boxed: Box<str> = value.into_boxed_str();

        // SAFETY: We never remove strings from the store, so this reference
        // remains valid for the lifetime of the StringValueStore.
        // The Box<str> guarantees stable heap storage.
        let static_ref: &'static str =
            unsafe { std::mem::transmute::<&str, &'static str>(&*boxed) };

        // Store the boxed string
        self.values.push(boxed);

        // Map the static reference to the ID
        self.map.insert(static_ref, id);

        id
    }

    pub fn get(&self, id: &StringId) -> &str {
        assert!(id.is_valid());
        &self.values[id.value() as usize]
    }

    pub fn get_mut(&mut self, id: &StringId) -> &mut str {
        assert!(id.is_valid());
        &mut self.values[id.value() as usize]
    }

    pub fn find(&self, pattern: &str) -> StringId {
        let Some(id) = self.map.get(pattern) else {
            return StringId::INVALID;
        };
        *id
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn as_slice(&self) -> &[Box<str>] {
        &self.values
    }

    pub fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
        self.map.reserve(additional);
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.values.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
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
    index: DashMap<Arc<str>, StringId, ahash::RandomState>,
    /// Names this store apart from every other, for the per-thread caches.
    uid: u64,
}

impl Default for ConcurrentStringStore {
    fn default() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            storage: boxcar::Vec::new(),
            index: DashMap::with_hasher(ahash::RandomState::new()),
            uid: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// Strings this thread interned lately, by store. Ids never change once given out, so a hit
    /// is always right, and it spares the shared map (whose lock word every thread would
    /// otherwise bounce between cores for the same few names).
    static RECENT: std::cell::RefCell<Vec<(u64, ahash::AHashMap<Box<str>, u32>)>> =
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
            r.borrow()
                .iter()
                .find(|(uid, _)| *uid == self.uid)
                .and_then(|(_, map)| map.get(value).copied())
        });
        if let Some(raw) = cached {
            return StringId::new(raw as i32);
        }
        let id = self.intern_shared(value);
        RECENT.with(|r| {
            let mut r = r.borrow_mut();
            let slot = match r.iter().position(|(uid, _)| *uid == self.uid) {
                Some(i) => i,
                None => {
                    // a few stores at a time is the norm; drop the oldest beyond that
                    if r.len() >= 8 {
                        r.remove(0);
                    }
                    r.push((self.uid, ahash::AHashMap::new()));
                    r.len() - 1
                }
            };
            let map = &mut r[slot].1;
            if map.len() >= RECENT_LIMIT {
                map.clear();
            }
            map.insert(value.into(), id.value() as u32);
        });
        id
    }

    fn intern_shared(&self, value: &str) -> StringId {
        if let Some(id) = self.index.get(value) {
            return *id;
        }
        let key: Arc<str> = Arc::from(value);
        // `entry` serialises racing first-inserts of the same string on one
        // shard, so the push runs at most once and both threads see one id.
        *self
            .index
            .entry(Arc::clone(&key))
            .or_insert_with(|| StringId::new(crate::index::checked_index(self.storage.push(key))))
    }

    pub fn get(&self, id: StringId) -> &str {
        self.storage
            .get(id.value() as usize)
            .expect("string id is not live")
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

/// Retained as an alias: the interner is now `&self`, so the mutable and
/// immutable views are the same type.
pub type StringStoreViewRef<'a, I> = StringStoreView<'a, I>;

/// Process-wide interners for identifiers, string literals, and numeric
/// literals. Every operation takes `&self`: the store is shared behind a plain
/// `Arc` (no `RwLock`) so concurrent lexers can intern without contending on a
/// global lock.
#[derive(Debug, Default)]
pub struct SharedValueStores {
    ints: ConcurrentVec<Integer, IntId>,
    /// Literals that fit an `i64` are deduplicated, so repeated `0`, `1`, `4096`, ... share one id.
    small_ints: DashMap<i64, IntId, ahash::RandomState>,
    reals: ConcurrentVec<Real, RealId>,
    /// A real written the same way twice is one id, so equal constants are equal attributes.
    real_ids: DashMap<Real, RealId, ahash::RandomState>,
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
        let strings = (0..local.strings.len())
            .map(|i| {
                self.strings
                    .intern(local.strings.get(StringId::new(i as i32)))
                    .value()
            })
            .collect();
        let ints = (0..local.ints.len())
            .map(|i| {
                self.intern_int(local.ints.get(&IntId::new(i as i32)).clone())
                    .value()
            })
            .collect();
        let reals = (0..local.reals.len())
            .map(|i| {
                self.intern_real(local.reals.get(&RealId::new(i as i32)).clone())
                    .value()
            })
            .collect();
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
