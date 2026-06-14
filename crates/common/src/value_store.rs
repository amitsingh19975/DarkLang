use std::{
    collections::HashMap,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    ops::Range,
};

use ahash::AHashMap;
use rug::Integer;
use smallvec::SmallVec;

use crate::index::{Index, IndexType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IntId(IndexType);

impl Index for IntId {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl IntId {
    pub const INVALID: IntId = IntId::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for IntId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "int({})", self.value())
        } else {
            write!(f, "int(<invalid>)")
        }
    }
}

impl Default for IntId {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RealId(IndexType);

impl Index for RealId {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl RealId {
    pub const INVALID: RealId = RealId::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for RealId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "real({})", self.value())
        } else {
            write!(f, "real(<invalid>)")
        }
    }
}

impl Default for RealId {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StringId(IndexType);

impl Index for StringId {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl StringId {
    pub const INVALID: StringId = StringId::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for StringId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "string({})", self.value())
        } else {
            write!(f, "string(<invalid>)")
        }
    }
}

impl Default for StringId {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IdentifierId(IndexType);

impl Index for IdentifierId {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl IdentifierId {
    pub const INVALID: IdentifierId = IdentifierId::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Display for IdentifierId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "string({})", self.value())
        } else {
            write!(f, "string(<invalid>)")
        }
    }
}

impl Default for IdentifierId {
    fn default() -> Self {
        Self::INVALID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StringLiteralId(IndexType);

impl Index for StringLiteralId {
    fn value(&self) -> IndexType {
        self.0
    }

    fn from_raw(value: IndexType) -> Self {
        Self::new(value)
    }
}

impl StringLiteralId {
    pub const INVALID: StringLiteralId = StringLiteralId::new(-1);

    pub const fn new(id: IndexType) -> Self {
        Self(id)
    }
}

impl Default for StringLiteralId {
    fn default() -> Self {
        Self::INVALID
    }
}

impl Display for StringLiteralId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "string_literal({})", self.value())
        } else {
            write!(f, "string_literal(<invalid>)")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Radix {
    Binary = 2,
    Octal = 8,
    Decimal = 10,
    Hexadecimal = 16,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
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
        let id = I::from_raw(self.values.len() as IndexType);
        assert!(id.is_valid());
        self.values.push(value.into());
        return id;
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

        let id = I::from_raw(self.values.len() as IndexType);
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
                Some(I::from_raw(i as IndexType))
            } else {
                None
            }
        })
    }

    fn rebuild_map(&mut self) {
        let mut map = HashMap::with_capacity(self.values.len());
        for (i, b) in self.values.iter().enumerate() {
            map.insert(PtrKey(b.as_ref() as *const V), I::from_raw(i as IndexType));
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

impl<V: Hash + Eq + 'static, I: Index> VecValueStore<V, I> {
    pub fn add(&mut self, value: Vec<V>) -> I {
        // Check if already exists
        if let Some(id) = self.map.get(value.as_slice()) {
            return id.clone();
        }
        // Create new ID
        let id = I::from_raw(self.values.len() as IndexType);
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
        let id = StringId::new(self.values.len() as IndexType);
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

pub struct StringStoreView<'a, I: Index> {
    store: &'a mut StringValueStore,
    _phantom: PhantomData<I>,
}

impl<'a, I: Index> StringStoreView<'a, I> {
    pub fn new(store: &'a mut StringValueStore) -> Self {
        Self {
            store,
            _phantom: PhantomData,
        }
    }

    pub fn intern(&mut self, value: impl Into<String>) -> I {
        let id = self.store.add(value);
        I::from_raw(id.value())
    }

    pub fn get(&self, id: I) -> &'static str {
        let s = self.store.get(&StringId::new(id.value()));
        // SAFETY: Strings in StringValueStore are stored as Box<str> and never removed.
        // The store itself is wrapped in Arc<Mutex<...>> and lives for the program duration.
        // Therefore, these string references are effectively 'static.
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

    pub fn reserve(&mut self, additional: usize) {
        self.store.reserve(additional);
    }
}

// Immutable view with typed index
pub struct StringStoreViewRef<'a, I: Index> {
    store: &'a StringValueStore,
    _phantom: PhantomData<I>,
}

impl<'a, I: Index> StringStoreViewRef<'a, I> {
    pub fn new(store: &'a StringValueStore) -> Self {
        Self {
            store,
            _phantom: PhantomData,
        }
    }

    pub fn get(&self, id: I) -> &'static str {
        let s = self.store.get(&StringId::new(id.value()));
        // SAFETY: Strings in StringValueStore are stored as Box<str> and never removed.
        // The store itself is wrapped in Arc<Mutex<...>> and lives for the program duration.
        // Therefore, these string references are effectively 'static.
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
        self.store.as_slice().iter().map(|s| &**s)
    }
}

#[derive(Debug, Clone)]
pub struct SharedValueStores {
    ints: ValueStore<Integer, IntId>,
    reals: ValueStore<Real, RealId>,
    strings: StringValueStore,
}

impl SharedValueStores {
    pub fn new() -> Self {
        Self {
            ints: ValueStore::new(),
            reals: ValueStore::new(),
            strings: StringValueStore::new(),
        }
    }

    pub fn identifiers(&mut self) -> StringStoreView<'_, IdentifierId> {
        StringStoreView::new(&mut self.strings)
    }

    pub fn string_literals(&mut self) -> StringStoreView<'_, StringLiteralId> {
        StringStoreView::new(&mut self.strings)
    }

    pub fn identifiers_ref(&self) -> StringStoreViewRef<'_, IdentifierId> {
        StringStoreViewRef::new(&self.strings)
    }

    pub fn string_literals_ref(&self) -> StringStoreViewRef<'_, StringLiteralId> {
        StringStoreViewRef::new(&self.strings)
    }

    pub fn get_ints(&self) -> &ValueStore<Integer, IntId> {
        &self.ints
    }

    pub fn get_ints_mut(&mut self) -> &mut ValueStore<Integer, IntId> {
        &mut self.ints
    }

    pub fn get_reals(&self) -> &ValueStore<Real, RealId> {
        &self.reals
    }

    pub fn get_reals_mut(&mut self) -> &mut ValueStore<Real, RealId> {
        &mut self.reals
    }

    pub fn get_strings(&self) -> &StringValueStore {
        &self.strings
    }

    pub fn get_strings_mut(&mut self) -> &mut StringValueStore {
        &mut self.strings
    }
}

impl Default for SharedValueStores {
    fn default() -> Self {
        Self::new()
    }
}
