use std::{any::Any, sync::Arc};

use dark_lang_common::concurrent_pool::ConcurrentPool;
use dark_lang_adt::map::ConcurrentMap;
use parking_lot::RwLock;

use super::{
    attr::{AttrKey, AttrValue},
    dialect::{
        reg::{ArcDialect, DialectRegistry},
        register_builtins,
    },
    ids::{AttrId, BlobId, TypeId},
    types::Type,
};

/// Pool size, in entries, past which [`Context::check_capacity`] reports the context as full
/// (three quarters of the `i32` id space).
pub const CAPACITY_WARN: usize = (i32::MAX as usize / 4) * 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextUsage {
    pub types: usize,
    pub attrs: usize,
    pub blobs: usize,
}

/// A pool is nearly out of 32-bit ids: start a fresh `Context` for the next compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextFull {
    pub pool: &'static str,
    pub used: usize,
}

impl std::fmt::Display for ContextFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "context is nearly full: the {} pool holds {} entries of a 32-bit id space; use a new Context",
            self.pool, self.used
        )
    }
}

impl std::error::Error for ContextFull {}

/// What one thread interned lately in one context. Ids never change once given out, so a hit is
/// always right, and it spares the shared pool, whose lock word every thread would otherwise
/// bounce between cores for the same few types and attributes.
struct Recent<K, V> {
    uid: u64,
    map: ahash::AHashMap<K, V>,
}

/// A thread remembers at most this many entries.
const RECENT_LIMIT: usize = 1 << 16;

impl<K: std::hash::Hash + Eq + Clone, V: Copy> Recent<K, V> {
    fn new() -> Self {
        Recent {
            uid: u64::MAX,
            map: ahash::AHashMap::new(),
        }
    }

    fn intern(&mut self, uid: u64, key: K, pool: impl FnOnce(K) -> V) -> V {
        if self.uid != uid {
            self.uid = uid;
            self.map.clear();
        }
        if let Some(&v) = self.map.get(&key) {
            return v;
        }
        if self.map.len() >= RECENT_LIMIT {
            self.map.clear();
        }
        let v = pool(key.clone());
        self.map.insert(key, v);
        v
    }
}

thread_local! {
    static TYPES: std::cell::RefCell<Recent<Type, TypeId>> = std::cell::RefCell::new(Recent::new());
    static ATTRS: std::cell::RefCell<Recent<AttrValue, AttrId>> = std::cell::RefCell::new(Recent::new());
}

pub struct Context {
    /// Names this context apart from every other, for the per-thread caches.
    uid: u64,
    pub registry: RwLock<DialectRegistry>,
    pub types: ConcurrentPool<Type, TypeId>,
    pub attrs: ConcurrentPool<AttrValue, AttrId>,
    /// Uniqued bulk bytes (dense element data). Attributes hold a `BlobId`, not one node per element.
    pub blobs: ConcurrentPool<Arc<[u8]>, BlobId>,
    pub extensions: ConcurrentMap<std::any::TypeId, Arc<dyn Any + Send + Sync>>,
    /// The identifiers, string literals and numbers of every module made in this context. Attributes and dialect payloads hold their ids, so modules
    /// that share this context share the store too (lex with it: `TokenizedBuffer::new(ctx.value_store().clone(), …)`); that is what lets a module be
    /// absorbed into another without rewriting a single id (see [`super::absorb`]).
    value_store: Arc<dark_lang_common::value_store::SharedValueStores>,
}

impl Context {
    pub fn new() -> Self {
        Context::with_value_store(Arc::new(dark_lang_common::value_store::SharedValueStores::new()))
    }

    /// A context whose modules are lexed with `store`: the one a front end's tokens are in, so IR text it lexed (an
    /// `fn.ir` body in a `.dk` file) parses and converts here as it is.
    pub fn with_value_store(store: Arc<dark_lang_common::value_store::SharedValueStores>) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut ctx = Self {
            uid: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            registry: Default::default(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            blobs: ConcurrentPool::new(),
            extensions: ConcurrentMap::default(),
            value_store: store,
        };

        let mut dialects = DialectRegistry::new();
        register_builtins(&mut dialects, &ctx);
        ctx.registry = RwLock::new(dialects);

        let pending = ctx.intern_type(Type::Pending);
        let poison = ctx.intern_type(Type::Poison);
        debug_assert_eq!(pending, TypeId::PENDING);
        debug_assert_eq!(poison, TypeId::POISON);
        ctx
    }

    /// The value store the modules of this context are lexed with.
    pub fn value_store(&self) -> &Arc<dark_lang_common::value_store::SharedValueStores> {
        &self.value_store
    }

    /// Get or lazily constructs a dialect's store
    pub fn extension<T: Default + Any + Send + Sync + 'static>(&self) -> Arc<T> {
        let key = std::any::TypeId::of::<T>();
        if let Some(existing) = self.extensions.get(&key) {
            return existing
                .clone()
                .downcast::<T>()
                .expect("extension type id mismatch");
        }
        self.extensions
            .entry(key)
            .or_insert_with(|| Arc::new(T::default()))
            .clone()
            .downcast::<T>()
            .expect("extension type id mismatch")
    }

    pub fn intern_type(&self, ty: Type) -> TypeId {
        TYPES.with(|c| {
            c.borrow_mut()
                .intern(self.uid, ty, |t| self.types.intern(t))
        })
    }

    pub fn get_type(&self, id: TypeId) -> Option<&Type> {
        self.types.try_get(id.base())
    }

    pub fn is_pending(&self, id: TypeId) -> bool {
        id.base() == TypeId::PENDING
    }

    pub fn is_poison(&self, id: TypeId) -> bool {
        id.base() == TypeId::POISON
    }

    /// Entry counts of every append-only pool. Ids are never reclaimed, so a process that keeps
    /// one `Context` alive across many compilations should watch these (see [`Self::check_capacity`]).
    pub fn usage(&self) -> ContextUsage {
        ContextUsage {
            types: self.types.len(),
            attrs: self.attrs.len(),
            blobs: self.blobs.len(),
        }
    }

    /// Fails when a pool has passed [`CAPACITY_WARN`] of the 32-bit id space, so a long-lived
    /// host can retire the context between compilations instead of hitting the overflow panic.
    pub fn check_capacity(&self) -> Result<(), ContextFull> {
        let usage = self.usage();
        let (pool, used) = [
            ("types", usage.types),
            ("attrs", usage.attrs),
            ("blobs", usage.blobs),
        ]
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .unwrap();
        if used > CAPACITY_WARN {
            Err(ContextFull { pool, used })
        } else {
            Ok(())
        }
    }

    pub fn intern_blob(&self, bytes: impl Into<Arc<[u8]>>) -> BlobId {
        self.blobs.intern(bytes.into())
    }

    pub fn get_blob(&self, id: BlobId) -> Option<&[u8]> {
        self.blobs.try_get(id).map(|b| &**b)
    }

    pub fn intern_attr(&self, value: AttrValue) -> AttrId {
        ATTRS.with(|c| {
            c.borrow_mut()
                .intern(self.uid, value, |v| self.attrs.intern(v))
        })
    }

    /// The dictionary `dict` (or an empty one, if it is not a dictionary) with each of `set` put in
    /// it, interned once: setting the entries one at a time interns a dictionary for each step.
    pub fn attr_dict_with(
        &self,
        dict: AttrId,
        set: &[(dark_lang_common::value_store::StringLiteralId, AttrId)],
    ) -> AttrId {
        let mut entries = match self.get_attr(dict) {
            Some(AttrValue::Dict(items, _)) => items.clone(),
            _ => Vec::with_capacity(set.len()),
        };
        for &(key, value) in set {
            match entries.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => entries.push((key, value)),
            }
        }
        self.intern_attr(AttrValue::Dict(
            entries,
            crate::parser::ir::loc::TokenSpanIndex::INVALID,
        ))
    }

    pub fn get_attr(&self, id: AttrId) -> Option<&AttrValue> {
        self.attrs.try_get(id)
    }

    pub fn get_attr_key(&self, id: AttrId, key: &AttrKey) -> Option<&AttrValue> {
        let value = self.get_attr(id)?;
        match value {
            AttrValue::Dict(dict, _) => {
                let Some((_, id)) = dict.iter().find(|(k, _)| k == key).copied() else {
                    return None;
                };
                return self.get_attr(id);
            }
            _ => None,
        }
    }

    pub fn register_dialect(&self, dialect: ArcDialect) {
        dialect.init_store(self);
        self.registry.write().register(dialect);
    }

    pub fn register_dialects(&self, dialects: Vec<ArcDialect>) {
        for d in &dialects {
            d.init_store(self);
        }
        self.registry.write().register_all(dialects);
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;

    #[test]
    fn fresh_context_has_room() {
        let ctx = Context::new();
        assert!(ctx.check_capacity().is_ok());
        let u = ctx.usage();
        assert!(u.types >= 2, "pending + poison are pre-interned");
        ctx.intern_blob(vec![1u8, 2]);
        assert_eq!(ctx.usage().blobs, 1);
    }

    #[test]
    fn full_error_names_the_pool() {
        let e = ContextFull {
            pool: "attrs",
            used: CAPACITY_WARN + 1,
        };
        assert!(e.to_string().contains("attrs"));
    }
}
