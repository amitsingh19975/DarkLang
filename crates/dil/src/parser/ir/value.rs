use dark_lang_common::value_store::IdentifierId;

use super::{
    ids::{BlockId, OpId, TypeId},
    loc::{LocId, TokenSpanIndex},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueDef {
    BlockArg {
        block: BlockId,
        index: u32,
    },
    OpResult {
        op: OpId,
    },
    FuncParam {
        index: u32,
    },
    /// Placeholder for a name used but never defined in scope.
    Undefined,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub ty: TypeId,
    pub ty_span: TokenSpanIndex,

    pub def: ValueDef,

    pub name: IdentifierId,
    pub name_span: TokenSpanIndex,

    /// Where the front end made it (a variable's name): what a message calls it. Invalid when
    /// nobody said.
    pub loc: LocId,
}
