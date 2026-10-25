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
pub struct IrValue {
    /// TypeId::INVALID until the type inference pass runs.
    pub ty: TypeId,
    pub def: ValueDef,

    /// Original source name
    pub name: IdentifierId,

    /// True if this param or value is annotated with `#const`
    pub is_const: bool,

    pub name_token: TokenSpanIndex,
}
