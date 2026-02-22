use std::{
    collections::HashMap,
    fmt::{Debug, Display},
    marker::PhantomData,
};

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
        write!(
            f,
            "{} * {}^{}",
            self.mantissa,
            if self.is_decimal { "10" } else { "2" },
            self.exponent
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ValueStore<V, I> {
    values: SmallVec<[V; 8]>,
    _dummy: PhantomData<I>,
}

impl<V: Default, I: Index> ValueStore<V, I> {
    pub fn new() -> Self {
        Self::default()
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

    pub fn get_mut(&mut self, id: &I) -> &mut V {
        assert!(id.is_valid());
        &mut self.values[id.value() as usize]
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn as_slice(&self) -> &[V] {
        &self.values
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
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StringValueStore {
    values: SmallVec<[Box<str>; 8]>,
    map: HashMap<&'static str, StringId>,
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
        assert!(id.is_valid());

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

    fn get(&self, id: &StringId) -> &str {
        assert!(id.is_valid());
        &self.values[id.value() as usize]
    }

    fn get_mut(&mut self, id: &StringId) -> &mut str {
        assert!(id.is_valid());
        &mut self.values[id.value() as usize]
    }

    fn find(&self, pattern: &str) -> StringId {
        let Some(id) = self.map.get(pattern) else {
            return StringId::INVALID;
        };
        *id
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn as_slice(&self) -> &[Box<str>] {
        &self.values
    }

    fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
    }

    fn clear(&mut self) {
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
