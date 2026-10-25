use dark_lang_common::concurrent_pool::ConcurrentPool;
use dashmap::DashMap;
use parking_lot::RwLock;
use std::any::{Any, TypeId as StdTypeId};

use crate::parser_v2::{
    dialect_reg::{ArcDialect, DialectRegistry},
    dialects::register_builtins,
};

use super::{
    attr::{AttrDict, AttrKey, AttrValue},
    ids::{AttrId, TypeId},
    types::Type,
};

pub struct Context {
    pub arena: bumpalo::Bump,
    pub dialects: RwLock<DialectRegistry>,
    pub types: ConcurrentPool<Type, TypeId>,
    pub attrs: ConcurrentPool<AttrDict, AttrId>,

    /// Per-dialect extension stores, keyed by the store's concrete `TypeId`.
    /// Each value is an `Arc<T>` where `T: Default + Any + Send + Sync`.
    /// Access via `ctx.extension::<T>()` — lazily created on first call.
    pub extensions: DashMap<StdTypeId, std::sync::Arc<dyn Any + Send + Sync>>,
    // /// Lowered register-bytecode functions, indexed by `VmFunctionIndex`. A
    // /// `#const` `FuncInfo` whose SSA body was replaced points here (no dedup —
    // /// each instance is distinct).
    // pub vm_funcs: boxcar::Vec<crate::vm::VmFunction>,
}

impl Context {
    pub fn new() -> Self {
        let mut dialects = DialectRegistry::new();
        register_builtins(&mut dialects);
        let ctx = Self {
            arena: bumpalo::Bump::new(),
            dialects: dialects.into(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            extensions: DashMap::new(),
            // vm_funcs: boxcar::Vec::new(),
        };
        // Reserve the well-known type slots so `TypeId::PENDING`/`POISON` are
        // stable and `is_pending`/`is_poison` are a single id comparison.
        let pending = ctx.intern_type(Type::Pending);
        let poison = ctx.intern_type(Type::Poison);
        debug_assert_eq!(pending, TypeId::PENDING);
        debug_assert_eq!(poison, TypeId::POISON);
        ctx
    }

    /// Get (or lazily create) a dialect extension store.
    ///
    /// `T` must implement `Default + Any + Send + Sync`.
    /// Two callers racing on the same `T` both get the same `Arc<T>`.
    pub fn extension<T: Default + Any + Send + Sync + 'static>(&self) -> std::sync::Arc<T> {
        let key = StdTypeId::of::<T>();
        self.extensions
            .entry(key)
            .or_insert_with(|| std::sync::Arc::new(T::default()))
            .clone()
            .downcast::<T>()
            .expect("extension TypeId mismatch — impossible")
    }

    pub fn intern_type(&self, ty: Type) -> TypeId {
        self.types.intern(ty)
    }

    /// Qualify `inner` with `!const`. The qualifier is a transparent bit on the
    /// id (not a distinct interned `Type`), so this is idempotent for free:
    /// `const(const(x))` == `const(x)`.
    pub fn intern_const(&self, inner: TypeId) -> TypeId {
        inner.with_const()
    }

    /// The underlying `Type`. `!const` is transparent, so a const id resolves to
    /// its base type — callers that care about const-ness test [`TypeId::is_const`].
    pub fn get_type(&self, id: TypeId) -> Option<&Type> {
        self.types.try_get(id.base())
    }

    pub fn is_pending(&self, id: TypeId) -> bool {
        id.base() == TypeId::PENDING
    }

    pub fn is_poison(&self, id: TypeId) -> bool {
        id.base() == TypeId::POISON
    }

    pub fn intern_attr(&self, dict: AttrDict) -> AttrId {
        if dict.is_empty() {
            return AttrId::INVALID;
        }
        self.attrs.intern(dict)
    }

    pub fn get_attr(&self, id: AttrId) -> Option<&AttrDict> {
        self.attrs.try_get(id)
    }

    pub fn get_attr_key(&self, id: AttrId, key: &AttrKey) -> Option<&AttrValue> {
        self.get_attr(id)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn register_dialect(&self, dialect: ArcDialect) {
        dialect.init_store(self);
        self.dialects.write().register(dialect);
    }

    pub fn register_dialects(&self, dialects: Vec<ArcDialect>) {
        for d in &dialects {
            d.init_store(self);
        }
        self.dialects.write().register_all(dialects);
    }
}
