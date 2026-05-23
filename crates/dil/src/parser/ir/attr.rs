use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};

use super::ids::{AttrId, TypeId};

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub enum IrAttrValue {
    Int(IntId),
    Real(RealId),
    Bool(bool),
    Str(StringLiteralId),
    Id(IdentifierId),
    Type(TypeId),
    Global(IdentifierId),
    List(Vec<IrAttrValue>),
    Dict(AttrId),
    #[default]
    Unit,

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
        body: AttrId,
    },

}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrAttrKey {
    /// Plain or dotted identifier key: nsw  own.mut  dbg.var
    Ident(IdentifierId),
    /// String literal key: "my-key"  "min_opt_level"
    Str(StringLiteralId),
    /// Global reference key: @handler  @MyFn
    Global(IdentifierId),
}

pub type IrAttrDict = Box<[(IrAttrKey, IrAttrValue)]>;
