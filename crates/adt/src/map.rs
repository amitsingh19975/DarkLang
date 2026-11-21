//! Hash maps and sets backed by `ahash`, both single-threaded and concurrent (`DashMap`).

pub use ahash::{AHashMap as FastMap, AHashSet as FastSet, RandomState as FastBuildHasher};

/// Sharded concurrent hash map using [`FastBuildHasher`] (`ahash`).
pub type ConcurrentMap<K, V> = dashmap::DashMap<K, V, FastBuildHasher>;

/// Sharded concurrent hash set using [`FastBuildHasher`] (`ahash`).
pub type ConcurrentSet<K> = dashmap::DashSet<K, FastBuildHasher>;

/// Entry handle for [`ConcurrentMap`].
pub type ConcurrentEntry<'a, K, V> = dashmap::Entry<'a, K, V>;

/// Lock-free append-only vector with wait-free `O(1)` indexed reads and stable element addresses.
pub use boxcar::Vec as AppendVec;
