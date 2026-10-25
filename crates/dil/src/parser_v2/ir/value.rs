use dark_lang_common::value_store::IdentifierId;

use super::{
    ids::{BlockId, OpId, TypeId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueDef {
    BlockArg {
        block: BlockId,
        index: u32,
    },
    OpResult {
        op: OpId,
        index: u32,
    },
    FuncParam {
        index: u32,
    },
    /// Placeholder for a name used but never defined in scope. The converter no
    /// longer enforces use-def; the verify pass reports these as E054.
    Undefined,
}

#[derive(Debug)]
pub struct Value {
    /// TypeId::INVALID until the type inference pass runs.
    pub ty: TypeId,
    pub def: ValueDef,

    /// Original source name
    pub name: IdentifierId,

    pub name_token: TokenSpanIndex,
    /// Source span of the declaration that supplies this SSA value's type.
    pub ty_token: TokenSpanIndex,
}
