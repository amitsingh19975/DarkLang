use boxcar::Vec;
use dashmap::DashMap;

use crate::index::Index;

pub struct ConcurrentPool<V, I> {
    /// Stable storage — indices are valid for the program lifetime.
    storage: Vec<V>,
    /// Value → index dedup map.
    index: DashMap<V, I, ahash::RandomState>,
}

impl<V, I> ConcurrentPool<V, I>
where
    V: std::hash::Hash + Eq + Clone + Send + Sync + 'static,
    I: Copy + Send + Sync + std::fmt::Debug,
    I: Index,
{
    pub fn new() -> Self {
        Self {
            storage: Vec::new(),
            index: DashMap::with_hasher(ahash::RandomState::new()),
        }
    }

    /// Intern a value — returns existing id if already present.
    /// Two threads racing to intern the same value both get the same id.
    pub fn intern(&self, value: V) -> I {
        // Fast path — already interned
        if let Some(id) = self.index.get(&value) {
            return *id;
        }
        // Slow path — use entry API to avoid race between check and insert
        *self.index.entry(value.clone()).or_insert_with(|| {
            let idx = self.storage.push(value);
            I::from_raw(crate::index::checked_index(idx))
        })
    }

    /// O(1) lock-free read — stable pointer into AppendVec.
    pub fn get(&self, id: I) -> &V {
        debug_assert!(id.is_valid());
        self.storage.get(id.value() as usize).unwrap()
    }

    pub fn try_get(&self, id: I) -> Option<&V> {
        self.storage.get(id.value() as usize)
    }

    pub fn iter(&self) -> boxcar::Iter<'_, V> {
        self.storage.iter()
    }

    pub fn clear(&mut self) {
        self.index.clear();
        self.storage.clear();
    }

    pub fn len(&self) -> usize {
        self.storage.count()
    }
}

impl<V, I> Default for ConcurrentPool<V, I>
where
    V: std::hash::Hash + Eq + Clone + Send + Sync + 'static,
    I: Copy + Send + Sync + std::fmt::Debug + From<i32>,
    I: Index,
{
    fn default() -> Self {
        Self::new()
    }
}
