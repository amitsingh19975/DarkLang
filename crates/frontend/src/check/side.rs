//! Side tables (frontend-arch.md sections 5.1 and 12.4): what the checker knows of each node of a file, dense vectors
//! by node id, sized once. A task writes only its own range; a parent reads its children's entries, already filled
//! because the walk is post-order.

use dark_lang_common::index::Index;

use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum NodeState {
    #[default]
    Unvisited,
    /// An untyped literal: the parent gives it its type (section 5.3).
    Soft,
    /// It waits for another unit, or for a child or a local that waits.
    Deferred,
    Done,
    /// Its error was reported: what reads it reports nothing more.
    Poison,
    /// Not a value: a name its parent reads (a declaration's, a field's), or a type written in a body.
    Skipped,
}

/// What a name or a call resolved to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Resolution {
    #[default]
    None,
    /// A local: its declaration node.
    Local(NodeId),
    /// The function's `i`-th parameter.
    Param(u16),
    Entity(EntityId),
}

pub struct Side {
    pub state: Vec<NodeState>,
    pub ty: Vec<Option<TypeId>>,
    pub res: Vec<Resolution>,
}

impl Side {
    pub fn new(nodes: usize) -> Self {
        Side {
            state: vec![NodeState::Unvisited; nodes],
            ty: vec![None; nodes],
            res: vec![Resolution::None; nodes],
        }
    }

    pub fn state(&self, n: NodeId) -> NodeState {
        self.state[n.index()]
    }

    pub fn ty(&self, n: NodeId) -> Option<TypeId> {
        self.ty[n.index()]
    }

    pub fn res(&self, n: NodeId) -> Resolution {
        self.res[n.index()]
    }

    pub(crate) fn set(&mut self, n: NodeId, state: NodeState, ty: Option<TypeId>) {
        self.state[n.index()] = state;
        self.ty[n.index()] = ty;
    }

    pub(crate) fn resolve(&mut self, n: NodeId, res: Resolution) {
        self.res[n.index()] = res;
    }
}
