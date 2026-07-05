use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};

use super::{
    ids::{AttrId, TypeId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrAttrValue {
    Int(IntId, TokenSpanIndex),
    Real(RealId, TokenSpanIndex),
    Bool(bool, TokenSpanIndex),
    Str(StringLiteralId, TokenSpanIndex),
    Id(IdentifierId, TokenSpanIndex),
    Type(TypeId, TokenSpanIndex),
    Global(IdentifierId, TokenSpanIndex),
    List(Vec<IrAttrValue>, TokenSpanIndex),
    Dict(AttrId, TokenSpanIndex),
    Unit(TokenSpanIndex),

    /// `#dialect.name { key = val, ... }` — named dialect attribute.
    ///
    /// `name` is the interned string `"dialect.name"` (without `#`).
    /// `body` is the parsed attr dict contents (`AttrId::INVALID` if no body).
    /// Dialects that register a `convert_attr_value` hook receive this node and
    /// can produce a fully-resolved `IrAttrValue`; if they don't, this variant
    /// is stored as-is and the dumper reconstructs `#name { ... }` from it.
    Dialect {
        name: StringLiteralId,
        dialect: &'static str,
        /// Native `{ key = val }` body — `AttrId::INVALID` if dialect owns the
        /// data via `payload` instead.
        body: AttrId,
        /// Dialect-specific index into the dialect's `IrContextStore`.
        /// `INVALID_PAYLOAD` when unused (dialect uses `body` instead).
        payload: u64,
    },
}

impl Default for IrAttrValue {
    fn default() -> Self {
        IrAttrValue::Unit(TokenSpanIndex::INVALID)
    }
}

impl IrAttrValue {
    /// Sentinel `payload` value — both halves are `-1` (packed as two `i32`s).
    /// Matches the `pack_ids(-1, -1)` convention used elsewhere.
    pub const INVALID_PAYLOAD: u64 = 0xFFFF_FFFF_FFFF_FFFF;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrAttrKey {
    /// Plain or dotted identifier key: nsw  own.mut  dbg.var
    Ident(IdentifierId, TokenSpanIndex),
    /// String literal key: "my-key"  "min_opt_level"
    Str(StringLiteralId, TokenSpanIndex),
    /// Global reference key: @handler  @MyFn
    Global(IdentifierId, TokenSpanIndex),
}

pub type IrAttrDict = Box<[(IrAttrKey, IrAttrValue)]>;
