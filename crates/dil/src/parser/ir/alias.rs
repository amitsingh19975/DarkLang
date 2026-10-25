use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use super::attr::AttrValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AliasKind {
    Type,
    Attr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Alias {
    pub name: IdentifierId,
    pub kind: AliasKind,
    pub value: AttrValue,
}
