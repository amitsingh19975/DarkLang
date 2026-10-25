use ahash::HashMap;
use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};
use smallvec::SmallVec;

use super::{
    dialect::{ids::DialectPayload, reg::DialectId},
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
    SymbolRef(SmallVec<[IdentifierId; 1]>, TokenSpanIndex),
    List(Vec<AttrValue>, TokenSpanIndex),
    Dict(Vec<(AttrKey, AttrId)>, TokenSpanIndex),
    Dialect {
        name: IdentifierId,

        /// if id is invalid then it's not resolved.
        id: DialectId,

        /// native attribute valud if dialect converts it's dialect to it.
        body: AttrId,
        /// Payload value stored here which is only usable by the dialect.
        /// `INVALID_PAYLOAD` when there is not payload.
        payload: DialectPayload,
    },
}

impl Default for AttrValue {
    fn default() -> Self {
        AttrValue::Bool(false, TokenSpanIndex::INVALID)
    }
}

/// The identifier will be converted to string literal for the attribute key.
/// Plain or dotted identifier key: nsw  own.mut  dbg.var
/// String literal key: "my-key"  "min_opt_level"
pub type AttrKey = StringLiteralId;
