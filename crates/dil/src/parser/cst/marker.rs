use std::num::NonZeroU32;

use super::{
    event::Event,
    node::{NodeKind, OpInfo},
    parser::Parser,
};

/// An open, not-yet-completed node. Must be completed or abandoned.
#[must_use = "a marker must be completed or abandoned"]
pub struct Marker {
    pos: u32,
    armed: bool,
}

/// A finished node: can still be wrapped with [`CompletedMarker::precede`].
#[derive(Clone, Copy)]
pub struct CompletedMarker {
    pos: u32,
    kind: NodeKind,
}

impl Marker {
    pub(super) fn new(pos: u32) -> Self {
        Marker { pos, armed: true }
    }

    pub fn complete(self, p: &mut Parser, kind: NodeKind) -> CompletedMarker {
        self.finish(p, kind, None)
    }

    pub fn complete_op(self, p: &mut Parser, kind: NodeKind, op: OpInfo) -> CompletedMarker {
        p.events.ops.push(op);
        let id = NonZeroU32::new(p.events.ops.len() as u32);
        self.finish(p, kind, id)
    }

    /// Drop the node; whatever was parsed since `start` becomes part of the parent.
    pub fn abandon(mut self, p: &mut Parser) {
        self.armed = false;
        let log = &mut p.events.events;
        if self.pos as usize + 1 == log.len() {
            log.pop();
        } else {
            log[self.pos as usize] = Event::Tombstone;
        }
    }

    fn finish(
        mut self,
        p: &mut Parser,
        kind: NodeKind,
        op_id: Option<NonZeroU32>,
    ) -> CompletedMarker {
        self.armed = false;
        match &mut p.events.events[self.pos as usize] {
            Event::Start { kind: k, op, .. } => {
                *k = kind;
                *op = op_id;
            }
            _ => unreachable!("marker points at a start"),
        }
        p.events.events.push(Event::Finish);
        CompletedMarker {
            pos: self.pos,
            kind,
        }
    }
}

impl CompletedMarker {
    pub fn kind(self) -> NodeKind {
        self.kind
    }

    /// Open a new node that will become this node's parent.
    pub fn precede(self, p: &mut Parser) -> Marker {
        let new = p.start();
        let rel = NonZeroU32::new(new.pos - self.pos).expect("parent starts after child");
        match &mut p.events.events[self.pos as usize] {
            Event::Start { forward_parent, .. } => *forward_parent = Some(rel),
            _ => unreachable!("completed marker points at a start"),
        }
        new
    }
}

impl Drop for Marker {
    fn drop(&mut self) {
        debug_assert!(
            !self.armed || std::thread::panicking(),
            "marker dropped without complete/abandon"
        );
    }
}
