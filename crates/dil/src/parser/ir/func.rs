use dark_lang_common::value_store::IdentifierId;

use super::{
    block::{IrBlock, IrOp, IrParam},
    ids::{AttrId, MetaId, TypeId},
    types::IrTypeParam,
    value::IrValue,
};

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FuncFlags: u32 {
        const EXTERN     = 1 << 0;
        const GENERIC    = 1 << 1;
        const INLINE     = 1 << 2;
        const NORETURN   = 1 << 3;
        const CONST_EVAL = 1 << 4;  // #const func.def — all calls must be CT
    }
}

#[derive(Debug)]
pub struct IrFunction {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub params: Vec<IrParam>,
    pub ret_ty: Vec<TypeId>,
    pub flags: FuncFlags,
    pub meta: MetaId,
    pub attrs: AttrId,

    // Flat storage
    pub blocks: Vec<IrBlock>,
    pub values: Vec<IrValue>,
    pub ops: Vec<IrOp>,
}
