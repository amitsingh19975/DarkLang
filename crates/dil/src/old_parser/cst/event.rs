use dark_lang_common::lexer::token_buffer::TokenIndex;

use crate::parser::op_flags::OpFlags;

use super::kind::{NodeKind, OpKind};

#[derive(Debug)]
pub enum Event {
    Start {
        kind: NodeKind,
        op_kind: OpKind,
        op_flags: OpFlags,
        op_name_token: TokenIndex,
        op_name_last_token: TokenIndex,
        // points to the start of next start
        forward_parent: Option<u32>,
    },
    Token(TokenIndex),
    Finish,
    /// An abandoned start
    Tombstone,
}

impl Event {
    pub fn error() -> Self {
        Self::Start {
            kind: NodeKind::Error,
            op_kind: OpKind::Unknown,
            op_flags: OpFlags::empty(),
            op_name_token: TokenIndex::new(0),
            op_name_last_token: TokenIndex::new(0),
            forward_parent: None,
        }
    }

    pub fn tombstone() -> Self {
        Self::Tombstone
    }
}
