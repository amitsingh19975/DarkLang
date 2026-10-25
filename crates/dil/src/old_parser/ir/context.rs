use std::any::{Any, TypeId as StdTypeId};

use dark_lang_common::concurrent_pool::ConcurrentPool;
use dashmap::DashMap;
use parking_lot::RwLock;

use crate::old_parser::op::{ArcDialect, DialectRegistry};

use super::{
    attr::{IrAttrDict, IrAttrKey, IrAttrValue},
    ids::{AttrId, TypeId},
    types::IrType,
};

pub struct Context {
    pub arena: bumpalo::Bump,
    pub dialects: RwLock<DialectRegistry>,
    pub types: ConcurrentPool<IrType, TypeId>,
    pub attrs: ConcurrentPool<IrAttrDict, AttrId>,
    /// Per-dialect extension stores, keyed by the store's concrete `TypeId`.
    /// Each value is an `Arc<T>` where `T: Default + Any + Send + Sync`.
    /// Access via `ctx.extension::<T>()` — lazily created on first call.
    pub extensions: DashMap<StdTypeId, std::sync::Arc<dyn Any + Send + Sync>>,
    /// Lowered register-bytecode functions, indexed by `VmFunctionIndex`. A
    /// `#const` `FuncInfo` whose SSA body was replaced points here (no dedup —
    /// each instance is distinct).
    pub vm_funcs: boxcar::Vec<crate::vm::VmFunction>,
}

impl Context {
    pub fn new() -> Self {
        Self {
            arena: bumpalo::Bump::new(),
            dialects: Default::default(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            extensions: DashMap::new(),
            vm_funcs: boxcar::Vec::new(),
        }
    }

    /// Store a lowered `VmFunction`, returning its `VmFunctionIndex`.
    pub fn add_vm_func(&self, f: crate::vm::VmFunction) -> super::ids::VmFunctionIndex {
        use dark_lang_common::index::Index;
        super::ids::VmFunctionIndex::from_raw(self.vm_funcs.push(f) as i32)
    }

    /// The `VmFunction` at `idx`.
    pub fn vm_func(&self, idx: super::ids::VmFunctionIndex) -> &crate::vm::VmFunction {
        use dark_lang_common::index::Index;
        self.vm_funcs
            .get(idx.index())
            .expect("valid VmFunctionIndex")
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

    pub fn intern_type(&self, ty: IrType) -> TypeId {
        self.types.intern(ty)
    }

    pub fn get_type(&self, id: TypeId) -> Option<&IrType> {
        self.types.try_get(id)
    }

    pub fn is_pending(&self, id: TypeId) -> bool {
        matches!(self.types.try_get(id), Some(IrType::Pending))
    }

    pub fn is_poison(&self, id: TypeId) -> bool {
        matches!(self.types.try_get(id), Some(IrType::Poison))
    }

    pub fn intern_attr(&self, dict: IrAttrDict) -> AttrId {
        if dict.is_empty() {
            return AttrId::INVALID;
        }
        self.attrs.intern(dict)
    }

    pub fn get_attr(&self, id: AttrId) -> Option<&IrAttrDict> {
        self.attrs.try_get(id)
    }

    pub fn get_attr_key(&self, id: AttrId, key: &IrAttrKey) -> Option<&IrAttrValue> {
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
