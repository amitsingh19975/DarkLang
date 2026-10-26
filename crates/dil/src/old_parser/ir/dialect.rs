use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use crate::parser::{dialect::DialectPayload, dialect_reg::DialectId};

#[derive(Debug)]
pub struct DialectDecl {
    pub kind: StringLiteralId,
    pub dialect: DialectId,
    pub name: IdentifierId,
    pub first_token: i32,
    pub last_token: i32,
    pub payload: DialectPayload,
    pub resolved: bool,
}

impl DialectDecl {
    pub fn unresolved(
        kind: StringLiteralId,
        dialect: DialectId,
        name: IdentifierId,
        first_token: i32,
        last_token: i32,
    ) -> Self {
        Self {
            kind,
            dialect,
            name,
            first_token,
            last_token,
            payload: DialectPayload::INVALID,
            resolved: false,
        }
    }

    pub fn resolve(&mut self, payload: DialectPayload) {
        self.payload = payload;
        self.resolved = true;
    }
}
