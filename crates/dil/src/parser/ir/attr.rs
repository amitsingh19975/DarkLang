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

    Dialect {
        kind: StringLiteralId,
        dialect: &'static str,
        first_token: i32,
        last_token: i32,
        payload: u64,
        resolved: bool,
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
