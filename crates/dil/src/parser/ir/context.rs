use dark_lang_common::concurrent_pool::ConcurrentPool;
use parking_lot::RwLock;

use crate::parser::op::{ArcDialect, DialectRegistry};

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
}

impl Context {
    pub fn new() -> Self {
        Self {
            arena: bumpalo::Bump::new(),
            dialects: Default::default(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
        }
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
        self.dialects.write().register(dialect);
    }

    pub fn register_dialects(&self, dialects: Vec<ArcDialect>) {
        self.dialects.write().register_all(dialects);
    }
}
