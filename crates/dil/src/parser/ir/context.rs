use std::{any::Any, sync::Arc};

use dark_lang_common::concurrent_pool::ConcurrentPool;
use dashmap::DashMap;
use parking_lot::RwLock;

use super::{
    attr::{AttrKey, AttrValue},
    dialect::{
        reg::{ArcDialect, DialectRegistry},
        register_builtins,
    },
    ids::{AttrId, TypeId},
    types::Type,
};

pub struct Context {
    pub alloc: bumpalo::Bump,
    pub registry: RwLock<DialectRegistry>,
    pub types: ConcurrentPool<Type, TypeId>,
    pub attrs: ConcurrentPool<AttrValue, AttrId>,
    pub extensions: DashMap<std::any::TypeId, Arc<dyn Any + Send + Sync>>,
}

impl Context {
    pub fn new() -> Self {
        let mut ctx = Self {
            alloc: bumpalo::Bump::new(),
            registry: Default::default(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            extensions: DashMap::new(),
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

    /// Get or lazily constructs a dialect's store
    pub fn extension<T: Default + Any + Send + Sync + 'static>(&self) -> Arc<T> {
        let key = std::any::TypeId::of::<T>();
        self.extensions
            .entry(key)
            .or_insert_with(|| Arc::new(T::default()))
            .clone()
            .downcast::<T>()
            .expect("extension type id mismatch")
    }

    pub fn intern_type(&self, ty: Type) -> TypeId {
        self.types.intern(ty)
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

    pub fn intern_attr(&self, value: AttrValue) -> AttrId {
        self.attrs.intern(value)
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
