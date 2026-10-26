use std::num::NonZeroU32;

use dark_lang_common::lexer::token_buffer::TokenIndex;

use super::node::{NodeKind, OpInfo};

/// Flat, append-only log the parser writes; `builder::build` turns it into a tree.
///
/// Kept small (op payload lives in a side table) because there is one `Start` per node.
#[derive(Debug, Clone, Copy)]
pub enum Event {
    Start {
        kind: NodeKind,
        /// Relative offset to the `Start` that wraps this one (`CompletedMarker::precede`).
        forward_parent: Option<NonZeroU32>,
        /// 1-based index into `EventStream::ops`.
        op: Option<NonZeroU32>,
    },
    Token(TokenIndex),
    Finish,
    /// A tree parsed apart (a chunk of the file, see `parallel`) goes here: its top-level nodes
    /// become children of the node open at this point. The number says which chunk.
    Splice(u32),
    /// An abandoned `Start`.
    Tombstone,
}

impl Event {
    pub(super) fn start() -> Self {
        Self::Start {
            kind: NodeKind::Error,
            forward_parent: None,
            op: None,
        }
    }
}

/// Everything the parser produced; input of the tree builder.
#[derive(Debug, Default)]
pub struct EventStream {
    pub events: Vec<Event>,
    pub ops: Vec<OpInfo>,
}
