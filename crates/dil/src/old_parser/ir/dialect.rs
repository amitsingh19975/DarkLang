use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

#[derive(Debug)]
pub struct IrDialectDecl {
    pub kind: StringLiteralId,
    pub dialect: &'static str,
    pub name: IdentifierId,
    pub first_token: i32,
    pub last_token: i32,
    pub payload: u64,
    pub resolved: bool,
}

impl IrDialectDecl {
    pub fn unresolved(
        kind: StringLiteralId,
        dialect: &'static str,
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
            payload: 0,
            resolved: false,
        }
    }

    pub fn resolve(&mut self, payload: u64) {
        self.payload = payload;
        self.resolved = true;
    }
}
