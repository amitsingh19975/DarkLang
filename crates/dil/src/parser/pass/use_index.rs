//! Who uses a value, kept current while a pass edits.
//!
//! Operands only point from user to value, so "every use of `v`" needs an index. This one is
//! mutable: built once from a walk of the module, then updated by the [`Editor`](super::Editor)
//! on every edit, never rebuilt. That is what makes `replace_all_uses` cost the number of uses of
//! the value instead of a scan of the region that defines it.
//!
//! (`analysis::UseDefInfo` in the scaffold is the immutable CSR snapshot for read-only passes;
//! this is the one a rewriting pass owns.)

use dark_lang_adt::arena::ArenaKey;
use smallvec::SmallVec;

use crate::parser::ir::{
    ids::{OpId, RegionId, ValueId},
    module::Module,
};

/// Which slot of the user holds the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseSlot {
    /// `op.operands[i]`
    Operand(u32),
    /// `op.successors[succ].args[arg]`: a value passed to a successor block.
    Successor { succ: u32, arg: u32 },
}

/// One use: `op` holds the value in `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UseSite {
    pub op: OpId,
    pub slot: UseSlot,
}

/// Uses by value. Indexed by the value's arena slot (a slot is reused only after its value is
/// erased, which requires it to have no uses, so a slot's list is empty when it is reused): most values have one or two uses, which
/// stay inline, so the index is one allocation however many values there are.
#[derive(Debug, Default)]
pub struct UseIndex {
    /// By segment of value slots (the arena's segments): one is made when a value in it is first
    /// used, so an index over the values of one shard of a module costs what they do and not what
    /// the largest value index does.
    segments: Vec<Option<Vec<SmallVec<[UseSite; 2]>>>>,
}

/// Value slots per segment (the arena's, see `Arena`).
const SHIFT: usize = 12;
const SEGMENT: usize = 1 << SHIFT;

impl UseIndex {
    /// Indexes every op under `root` (the module op, or one isolated function).
    pub fn build(module: &Module, root: OpId) -> Self {
        let mut index = UseIndex {
            segments: Vec::new(),
        };
        index.add_tree(module, root);
        index
    }

    pub fn uses_of(&self, v: ValueId) -> &[UseSite] {
        let i = ArenaKey::index(v) as usize;
        match self.segments.get(i >> SHIFT) {
            Some(Some(segment)) => segment[i & (SEGMENT - 1)].as_slice(),
            _ => &[],
        }
    }

    pub fn has_uses(&self, v: ValueId) -> bool {
        !self.uses_of(v).is_empty()
    }

    pub fn use_count(&self, v: ValueId) -> usize {
        self.uses_of(v).len()
    }

    /// An index from already collected lists, by value arena slot (see `UseDefInfo::to_index`).
    pub(crate) fn from_lists(uses: Vec<SmallVec<[UseSite; 2]>>) -> Self {
        let mut index = UseIndex {
            segments: Vec::new(),
        };
        for (i, list) in uses.into_iter().enumerate() {
            if !list.is_empty() {
                *index.slot_at(i) = list;
            }
        }
        index
    }

    // MARK: Keeping it current (the editor's side)

    /// Registers the uses made by `op` and by every op below it. For new ops: calling it again
    /// for an op already indexed would list its uses twice.
    pub(crate) fn add_tree(&mut self, module: &Module, op: OpId) {
        self.add_op(module, op);
        let mut regions: Vec<RegionId> = module.op(op).regions.to_vec();
        while let Some(r) = regions.pop() {
            for &block in &module.region(r).blocks {
                for inner in module.block_ops(block) {
                    self.add_op(module, inner);
                    regions.extend_from_slice(&module.op(inner).regions);
                }
            }
        }
    }

    /// Registers the uses made by `op` itself, not by the ops in its regions.
    pub(crate) fn add_op(&mut self, module: &Module, op: OpId) {
        let o = module.op(op);
        for (i, u) in o.operands.iter().enumerate() {
            self.add(
                u.value,
                UseSite {
                    op,
                    slot: UseSlot::Operand(i as u32),
                },
            );
        }
        for (s, succ) in o.successors.iter().enumerate() {
            for (a, u) in succ.args.iter().enumerate() {
                self.add(
                    u.value,
                    UseSite {
                        op,
                        slot: UseSlot::Successor {
                            succ: s as u32,
                            arg: a as u32,
                        },
                    },
                );
            }
        }
    }

    /// Forgets the uses made by `op` and by every op below it. Called before they are erased.
    pub(crate) fn remove_tree(&mut self, module: &Module, op: OpId) {
        self.remove_op(module, op);
        let mut regions: Vec<RegionId> = module.op(op).regions.to_vec();
        while let Some(r) = regions.pop() {
            for &block in &module.region(r).blocks {
                for inner in module.block_ops(block) {
                    self.remove_op(module, inner);
                    regions.extend_from_slice(&module.op(inner).regions);
                }
            }
        }
    }

    /// Forgets the uses made by `op` itself.
    pub(crate) fn remove_op(&mut self, module: &Module, op: OpId) {
        let o = module.op(op);
        for (i, u) in o.operands.iter().enumerate() {
            self.remove(
                u.value,
                UseSite {
                    op,
                    slot: UseSlot::Operand(i as u32),
                },
            );
        }
        for (s, succ) in o.successors.iter().enumerate() {
            for (a, u) in succ.args.iter().enumerate() {
                self.remove(
                    u.value,
                    UseSite {
                        op,
                        slot: UseSlot::Successor {
                            succ: s as u32,
                            arg: a as u32,
                        },
                    },
                );
            }
        }
    }

    /// The use at `site` now reads `new` instead of `old`.
    pub(crate) fn retarget(&mut self, site: UseSite, old: ValueId, new: ValueId) {
        self.remove(old, site);
        self.add(new, site);
    }

    /// Moves every use of `from` to `to`; the caller rewrites the operands the sites name.
    /// Returns the sites that moved.
    pub(crate) fn take_uses(&mut self, from: ValueId) -> SmallVec<[UseSite; 2]> {
        let i = ArenaKey::index(from) as usize;
        match self.segments.get_mut(i >> SHIFT) {
            Some(Some(segment)) => std::mem::take(&mut segment[i & (SEGMENT - 1)]),
            _ => SmallVec::new(),
        }
    }

    pub(crate) fn extend(&mut self, to: ValueId, sites: &[UseSite]) {
        self.slot(to).extend_from_slice(sites);
    }

    fn slot(&mut self, v: ValueId) -> &mut SmallVec<[UseSite; 2]> {
        self.slot_at(ArenaKey::index(v) as usize)
    }

    fn slot_at(&mut self, i: usize) -> &mut SmallVec<[UseSite; 2]> {
        let s = i >> SHIFT;
        if s >= self.segments.len() {
            self.segments.resize_with(s + 1, || None);
        }
        let segment = self.segments[s].get_or_insert_with(|| {
            let mut v = Vec::with_capacity(SEGMENT);
            v.resize_with(SEGMENT, SmallVec::new);
            v
        });
        &mut segment[i & (SEGMENT - 1)]
    }

    fn add(&mut self, v: ValueId, site: UseSite) {
        if !v.is_valid() {
            return;
        }
        self.slot(v).push(site);
    }

    fn remove(&mut self, v: ValueId, site: UseSite) {
        if !v.is_valid() {
            return;
        }
        let list = self.slot(v);
        match list.iter().position(|s| *s == site) {
            // order of the rest does not matter, and swap keeps this O(1) after the search
            Some(at) => {
                list.swap_remove(at);
            }
            None => debug_assert!(
                false,
                "use index out of date: {site:?} is not a use of {v:?}"
            ),
        }
    }
}
