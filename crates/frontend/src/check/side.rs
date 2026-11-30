//! Side tables (frontend-arch.md sections 5.1 and 12.4): what the checker knows of each node of a file, dense vectors
//! by node id, sized once. A task writes only its own range; a parent reads its children's entries, already filled
//! because the walk is post-order.
//!
//! Layout: 9 bytes per node (`NodeState` 1 B + `TypeId` 4 B + `PackedRes` 4 B), well under section 11's 32 B/node gate.

use dark_lang_common::index::Index;

use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;

#[repr(u8)]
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

/// 4-byte packed [`Resolution`] (2-bit tag in the high bits + 30-bit payload, arch 5.1).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct PackedRes(u32);

impl PackedRes {
    const TAG_SHIFT: u32 = 30;
    const PAYLOAD_MASK: u32 = (1 << 30) - 1;
    const TAG_NONE: u32 = 0;
    const TAG_LOCAL: u32 = 1;
    const TAG_PARAM: u32 = 2;
    const TAG_ENTITY: u32 = 3;

    #[inline(always)]
    pub fn pack(r: Resolution) -> Self {
        match r {
            Resolution::None => PackedRes(0),
            Resolution::Local(n) => {
                let raw = n.value() as u32;
                debug_assert!(raw <= Self::PAYLOAD_MASK);
                PackedRes((Self::TAG_LOCAL << Self::TAG_SHIFT) | raw)
            }
            Resolution::Param(i) => PackedRes((Self::TAG_PARAM << Self::TAG_SHIFT) | (i as u32)),
            Resolution::Entity(e) => {
                let raw = e.value() as u32;
                debug_assert!(raw <= Self::PAYLOAD_MASK);
                PackedRes((Self::TAG_ENTITY << Self::TAG_SHIFT) | raw)
            }
        }
    }

    #[inline(always)]
    pub const fn unpack(self) -> Resolution {
        let payload = self.0 & Self::PAYLOAD_MASK;
        match self.0 >> Self::TAG_SHIFT {
            Self::TAG_NONE => Resolution::None,
            Self::TAG_LOCAL => Resolution::Local(NodeId::new(payload as i32)),
            Self::TAG_PARAM => Resolution::Param(payload as u16),
            _ => Resolution::Entity(EntityId::new(payload as i32)),
        }
    }
}

/// How a `for` iterates its iterable (the checker found it): what desugaring calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Iteration {
    /// `next(inout self) -> Option(E)` until `.none`, on `iter(self)`'s iterator or the value itself.
    Next { iter: Option<EntityId>, next: EntityId },
    /// `len(self)` and `at(self, i)`: counted, `0..len`.
    Indexed { iter: Option<EntityId>, len: EntityId, at: EntityId },
}

pub struct Side {
    pub state: Vec<NodeState>,
    /// `TypeId::INVALID` when unset (4 bytes per node instead of `Option<TypeId>`'s 8).
    pub ty: Vec<TypeId>,
    pub res: Vec<PackedRes>,
    /// Each `for` clause's iterable -> how it iterates (few per file).
    pub iterations: dark_lang_adt::map::FastMap<NodeId, Iteration>,
    /// An `if` arm's condition known at compile time in an instance (`if T == i32`): only the arm it picks is checked.
    pub known: dark_lang_adt::map::FastMap<NodeId, bool>,
}

const _: () = {
    assert!(std::mem::size_of::<NodeState>() == 1);
    assert!(std::mem::size_of::<TypeId>() == 4);
    assert!(std::mem::size_of::<PackedRes>() == 4);
};

impl Side {
    pub fn new(nodes: usize) -> Self {
        Side {
            state: vec![NodeState::Unvisited; nodes],
            ty: vec![TypeId::INVALID; nodes],
            res: vec![PackedRes::default(); nodes],
            iterations: Default::default(),
            known: Default::default(),
        }
    }

    #[inline(always)]
    pub fn state(&self, n: NodeId) -> NodeState {
        self.state[n.index()]
    }

    #[inline(always)]
    pub fn ty(&self, n: NodeId) -> Option<TypeId> {
        let t = self.ty[n.index()];
        t.is_valid().then_some(t)
    }

    #[inline(always)]
    pub fn res(&self, n: NodeId) -> Resolution {
        self.res[n.index()].unpack()
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, n: NodeId, state: NodeState, ty: Option<TypeId>) {
        let i = n.index();
        self.state[i] = state;
        self.ty[i] = ty.unwrap_or(TypeId::INVALID);
    }

    /// Whether the `if` arm condition `c` is known at compile time to hold (or not).
    pub fn known(&self, c: NodeId) -> Option<bool> {
        self.known.get(&c).copied()
    }

    /// How the `for` clause over `iterable` iterates.
    pub fn iteration(&self, iterable: NodeId) -> Option<Iteration> {
        self.iterations.get(&iterable).copied()
    }

    #[inline(always)]
    pub(crate) fn resolve(&mut self, n: NodeId, res: Resolution) {
        self.res[n.index()] = PackedRes::pack(res);
    }
}
