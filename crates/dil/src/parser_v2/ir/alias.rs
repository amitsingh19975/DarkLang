use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use crate::parser::{dialect::DialectPayload, dialect_reg::DialectId};

use super::{
    attr::AttrValue,
    ids::{OpId, TypeId},
    loc::TokenSpanIndex,
    types::TypeParam,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AliasKind {
    Type,
    Attr,
}

#[derive(Debug, Clone)]
pub enum AliasValue {
    /// !Vec3 = !array(!f32, 3)
    Type(TypeId, TokenSpanIndex),
    /// @Main = @main
    Global(IdentifierId, TokenSpanIndex),
    /// #attr = { cpu = "x86" }
    AttrValue(AttrValue, TokenSpanIndex),
    /// A dialect-defined value whose structure the native IR does not interpret.
    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        token: TokenSpanIndex,
        payload: DialectPayload,
        resolved: bool,
    },
}

impl AliasValue {
    pub fn resolve_dialect(&mut self, p: u64) {
        if let Self::Dialect {
            payload, resolved, ..
        } = self
        {
            *payload = DialectPayload::from_bits(p);
            *resolved = true;
        }
    }
}

#[derive(Debug)]
pub struct Alias {
    pub name: IdentifierId,
    pub kind: AliasKind,
    pub owner: OpId,
    pub value: AliasValue,

    /// Source token of the alias name (first identifier token after the sigil).
    pub name_token: TokenSpanIndex,

    /// Parameters of a parameterized type alias (`!Pair(%T: !type, %U: !type)`).
    /// Empty for plain aliases. The `value` body references these by
    /// `IrType::TypeParam(name)`; they are substituted at resolve time.
    pub params: Vec<TypeParam>,
}
