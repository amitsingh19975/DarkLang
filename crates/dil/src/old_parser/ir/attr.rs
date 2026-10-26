use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};

use crate::parser::{dialect::DialectPayload, dialect_reg::DialectId};

use super::{
    ids::{AttrId, TypeId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AttrValue {
    Int(IntId, TokenSpanIndex),
    Real(RealId, TokenSpanIndex),
    Bool(bool, TokenSpanIndex),
    Str(StringLiteralId, TokenSpanIndex),
    Id(IdentifierId, TokenSpanIndex),
    Type(TypeId, TokenSpanIndex),
    Alias(IdentifierId, TokenSpanIndex),
    Global(IdentifierId, TokenSpanIndex),
    List(Vec<AttrValue>, TokenSpanIndex),
    Dict(AttrId, TokenSpanIndex),
    Unit(TokenSpanIndex),

    /// `#dialect.name { key = val, ... }`
    Dialect {
        name: StringLiteralId,
        dialect: DialectId,
        /// Native `{ key = val }` body; `AttrId::INVALID` if dialect owns the
        /// data via `payload` instead.
        body: AttrId,
        /// Dialect-specific index into the dialect's `ContextStore`.
        /// `INVALID_PAYLOAD` when unused (dialect uses `body` instead).
        payload: DialectPayload,
    },
}

impl Default for AttrValue {
    fn default() -> Self {
        AttrValue::Unit(TokenSpanIndex::INVALID)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AttrKey {
    /// Plain or dotted identifier key: nsw  own.mut  dbg.var
    Ident(IdentifierId, TokenSpanIndex),
    /// String literal key: "my-key"  "min_opt_level"
    Str(StringLiteralId, TokenSpanIndex),
    /// Global reference key: @handler  @MyFn
    Global(IdentifierId, TokenSpanIndex),
}

pub type AttrDict = Box<[(AttrKey, AttrValue)]>;
