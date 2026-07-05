use dark_lang_common::concurrent_pool::ConcurrentPool;
use dashmap::DashMap;
use parking_lot::RwLock;
use std::any::{Any, TypeId as StdTypeId};

use crate::parser::{
    dialect_reg::{ArcDialect, DialectRegistry},
    dialects::{self, register_builtins},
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
        Self {
            arena: bumpalo::Bump::new(),
            dialects: dialects.into(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            extensions: DashMap::new(),
            // vm_funcs: boxcar::Vec::new(),
        }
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

    pub fn get_type(&self, id: TypeId) -> Option<&Type> {
        self.types.try_get(id)
    }

    pub fn is_pending(&self, id: TypeId) -> bool {
        matches!(self.types.try_get(id), Some(Type::Pending))
    }

    pub fn is_poison(&self, id: TypeId) -> bool {
        matches!(self.types.try_get(id), Some(Type::Poison))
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
