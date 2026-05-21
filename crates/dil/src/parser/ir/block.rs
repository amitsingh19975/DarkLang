use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use super::{
    ids::{AttrId, BlockId, MetaId, OpId, TypeId, ValueId},
    loc::IrLoc,
    operand::IrOperand,
    types::{IrTypeParam, IrTypeSig},
};

#[derive(Debug)]
pub struct IrBlock {
    pub label: IdentifierId,
    pub args: Vec<ValueId>,
    pub ops: Vec<OpId>,
    pub preds: Vec<BlockId>,
    pub meta: MetaId,
}

#[derive(Debug)]
pub struct IrOp {
    pub block: BlockId,
    pub results: Vec<ValueId>,
    pub op_name: StringLiteralId,
    pub dialect: Option<&'static str>,
    pub operands: Vec<IrOperand>,
    pub attrs: AttrId,
    pub type_sig: Option<IrTypeSig>,
    pub regions: Vec<IrRegion>,
    pub meta: MetaId,
    pub loc: Option<IrLoc>,
    pub is_const: bool,
}

#[derive(Debug)]
pub struct IrRegion {
    pub blocks: Vec<BlockId>,
}

#[derive(Debug)]
pub struct IrParam {
    pub value: ValueId,
    pub ty: TypeId,
    pub name: IdentifierId,
    pub reg_hint: Option<IdentifierId>,
    pub is_const: bool,
}

#[derive(Debug)]
pub struct IrStructField {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub meta: MetaId,
}

#[derive(Debug)]
pub struct IrStructDef {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub fields: Vec<IrStructField>,
    pub meta: MetaId,
    pub attrs: AttrId,
}
