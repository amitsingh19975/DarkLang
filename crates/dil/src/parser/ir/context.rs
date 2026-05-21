use dark_lang_common::{concurrent_pool::ConcurrentPool, value_store::IdentifierId};
use parking_lot::RwLock;

use crate::parser::op::{ArcDialect, DialectRegistry};

use super::{
    attr::{IrAttrDict, IrAttrKey, IrAttrValue},
    ids::{AttrId, MetaId, TypeId},
    types::IrType,
};

pub struct Context {
    pub dialects: RwLock<DialectRegistry>,
    pub types: ConcurrentPool<IrType, TypeId>,
    pub attrs: ConcurrentPool<IrAttrDict, AttrId>,
    pub meta: ConcurrentPool<IrAttrDict, MetaId>,
}

impl Context {
    pub fn new() -> Self {
        Self {
            dialects: Default::default(),
            types: ConcurrentPool::new(),
            attrs: ConcurrentPool::new(),
            meta: ConcurrentPool::new(),
        }
    }

    pub fn intern_type(&self, ty: IrType) -> TypeId {
        self.types.intern(ty)
    }

    pub fn get_type(&self, id: TypeId) -> Option<&IrType> {
        self.types.get(id)
    }

    pub fn is_pending(&self, id: TypeId) -> bool {
        matches!(self.types.get(id), Some(IrType::Pending))
    }

    pub fn is_poison(&self, id: TypeId) -> bool {
        matches!(self.types.get(id), Some(IrType::Poison))
    }

    pub fn intern_attr(&self, dict: IrAttrDict) -> AttrId {
        if dict.is_empty() {
            return AttrId::INVALID;
        }
        self.attrs.intern(dict)
    }

    pub fn get_attr(&self, id: AttrId) -> Option<&IrAttrDict> {
        self.attrs.get(id)
    }

    pub fn get_attr_key(&self, id: AttrId, key: &IrAttrKey) -> Option<&IrAttrValue> {
        self.get_attr(id)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn intern_meta(&self, dict: IrAttrDict) -> MetaId {
        if dict.is_empty() {
            return MetaId::INVALID;
        }
        self.meta.intern(dict)
    }

    pub fn get_meta(&self, id: MetaId) -> Option<&IrAttrDict> {
        self.meta.get(id)
    }

    pub fn get_meta_key(&self, id: MetaId, key: &IrAttrKey) -> Option<&IrAttrValue> {
        self.get_meta(id)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_meta_ident_key(&self, id: MetaId, name: IdentifierId) -> Option<&IrAttrValue> {
        self.get_meta_key(id, &IrAttrKey::Ident(name))
    }

    pub fn register_dialect(&self, dialect: ArcDialect) {
        self.dialects.write().register(dialect);
    }

    pub fn register_dialects(&self, dialects: Vec<ArcDialect>) {
        self.dialects.write().register_all(dialects);
    }
}
