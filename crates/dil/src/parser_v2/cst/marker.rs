use crate::parser::op_flags::OpFlags;
use dark_lang_common::lexer::token_buffer::TokenIndex;

use super::{
    event::Event,
    kind::{NodeKind, OpKind},
    parser::Parser,
};

/// An open, not-yet-completed node.
#[must_use]
pub struct Marker {
    pos: u32,

    // debug: must be completed or abandoned
    bomb: bool,
}

/// A finished node — can still be `precede`d.
#[derive(Clone, Copy)]
pub struct CompletedMarker {
    pos: u32,
    kind: NodeKind,
}

impl Marker {
    pub(super) fn new(pos: u32) -> Self {
        Marker { pos, bomb: true }
    }

    pub fn complete(mut self, p: &mut Parser, kind: NodeKind) -> CompletedMarker {
        self.bomb = false;
        match &mut p.events[self.pos as usize] {
            Event::Start { kind: k, .. } => *k = kind, // backpatch
            _ => unreachable!("marker points at a start"),
        }

        p.events.push(Event::Finish);

        CompletedMarker {
            pos: self.pos,
            kind,
        }
    }

    pub fn complete_op(
        mut self,
        p: &mut Parser,
        kind: NodeKind,
        op: OpKind,
        flags: OpFlags,
        op_name_token: TokenIndex,
        op_name_last_token: TokenIndex,
    ) -> CompletedMarker {
        self.bomb = false;
        match &mut p.events[self.pos as usize] {
            Event::Start {
                kind: k,
                op_kind,
                op_flags,
                op_name_token: name_token,
                op_name_last_token: name_last_token,
                ..
            } => {
                // backpatch
                *k = kind;
                *op_kind = op;
                *op_flags = flags;
                *name_token = op_name_token;
                *name_last_token = op_name_last_token;
            }
            _ => unreachable!("marker points at a start"),
        }

        p.events.push(Event::Finish);

        CompletedMarker {
            pos: self.pos,
            kind,
        }
    }

    pub fn abandon(mut self, p: &mut Parser) {
        self.bomb = false;
        if self.pos as usize + 1 == p.events.len() {
            p.events.pop();
        } else {
            p.events[self.pos as usize] = Event::tombstone();
        }
    }
}

impl CompletedMarker {
    /// Wrap this node in a new parent opened *now* (left-recursion / postfix).
    pub fn precede(self, p: &mut Parser) -> Marker {
        let new = p.start();
        if let Event::Start { forward_parent, .. } = &mut p.events[self.pos as usize] {
            *forward_parent = Some(new.pos - self.pos);
        }
        new
    }
}

#[cfg(debug_assertions)]
impl Drop for Marker {
    fn drop(&mut self) {
        assert!(!self.bomb, "marker dropped without complete/abandon");
    }
}
