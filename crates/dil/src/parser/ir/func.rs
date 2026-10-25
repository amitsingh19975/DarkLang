use dark_lang_common::{index::Index, value_store::IdentifierId};
use smallvec::{SmallVec, smallvec};

use super::{
    ids::{AttrId, OpId, RegionId, TypeId},
    loc::TokenSpanIndex,
    op::Param,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    #[default]
    Public,
    Private,
    Nested,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FuncFlags: u32 {
        const GENERIC    = 1 << 0;
        const INLINE     = 1 << 1;
        const NORETURN   = 1 << 2;
        const VARIADIC   = 1 << 3;  // trailing `...`: accepts >= params.len() args
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncInfo {
    pub name: IdentifierId,
    pub name_span: TokenSpanIndex,
    pub params: SmallVec<[Param; 1]>,
    pub ret_ty: SmallVec<[(TypeId, TokenSpanIndex); 1]>,
    pub flags: FuncFlags,
    pub visibility: Visibility,
    pub attrs: AttrId,

    pub body: RegionId,
    pub parent: OpId,
}

impl FuncInfo {
    pub fn new_empty(name: IdentifierId, attrs: AttrId) -> Self {
        Self {
            name,
            name_span: TokenSpanIndex::INVALID,
            params: smallvec![],
            ret_ty: smallvec![],
            flags: FuncFlags::empty(),
            visibility: Visibility::default(),
            attrs,
            body: RegionId::INVALID,
            parent: OpId::INVALID,
        }
    }

    pub fn is_extern(&self) -> bool {
        return !self.body.is_valid();
    }

    pub fn is_generic(&self) -> bool {
        return self.flags.contains(FuncFlags::GENERIC);
    }

    pub fn is_inline(&self) -> bool {
        return self.flags.contains(FuncFlags::INLINE);
    }

    pub fn is_noreturn(&self) -> bool {
        return self.flags.contains(FuncFlags::NORETURN);
    }

    pub fn is_variadic(&self) -> bool {
        return self.flags.contains(FuncFlags::VARIADIC);
    }
}
