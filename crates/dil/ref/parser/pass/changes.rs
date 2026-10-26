//! What a pass changed: the mutation log and the editor that writes it.
//!
//! Every mutation of the module during a pass goes through [`Editor`]. The editor appends to a
//! [`MutationLog`]; the analysis manager reads the log from where it last stopped and drops only
//! the results the new events can affect. A pass that asks for `&mut Module` directly cannot do
//! this, which is why `PassCx` hides the module's mutable half behind `edit()`.

use bitflags::bitflags;

use crate::parser::ir::{
    ids::{BlockId, OpId, RegionId, ValueId},
    module::Module,
};

bitflags! {
    /// The kinds of fact an analysis can depend on.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ChangeSet: u8 {
        /// Ops, regions or blocks added, removed or moved.
        const STRUCTURE = 1 << 0;
        /// Terminators or successors changed.
        const CFG       = 1 << 1;
        /// Operands, results or block arguments changed (the use-def graph).
        const SSA       = 1 << 2;
        /// A value or attribute type changed.
        const TYPES     = 1 << 3;
        /// A symbol was defined, renamed, removed or a symbol reference changed.
        const SYMBOLS   = 1 << 4;
        /// An op's effect flags or attributes that decide effects changed.
        const EFFECTS   = 1 << 5;
    }
}

/// One edit: what kind, and the op whose subtree it touched.
#[derive(Debug, Clone, Copy)]
pub struct MutationEvent {
    pub changes: ChangeSet,
    /// The op whose subtree changed (the nearest op above the edit).
    pub op: OpId,
}

/// Events in order. Not a set: a consumer keeps a cursor, so an analysis replaced after an edit
/// survives a later unrelated edit.
#[derive(Debug, Default)]
pub struct MutationLog {
    events: Vec<MutationEvent>,
}

impl MutationLog {
    pub fn push(&mut self, event: MutationEvent) {
        self.events.push(event);
    }

    pub fn since(&self, cursor: usize) -> &[MutationEvent] {
        &self.events[cursor..]
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Everything that changed so far, for the pass status (changed / unchanged).
    pub fn changes(&self) -> ChangeSet {
        self.events
            .iter()
            .fold(ChangeSet::empty(), |all, e| all | e.changes)
    }
}

/// The only way a pass edits the module. Each method does the edit and logs it.
///
/// This is deliberately small: replace-all-uses, erase, insert, move, set operand, set attribute.
/// Patterns and a greedy driver (`rewrite/`) are built on top of it later, not part of it.
pub struct Editor<'m> {
    module: &'m mut Module,
    log: &'m mut MutationLog,
}

impl<'m> Editor<'m> {
    pub(crate) fn new(module: &'m mut Module, log: &'m mut MutationLog) -> Self {
        Editor { module, log }
    }

    pub fn module(&self) -> &Module {
        self.module
    }

    pub fn erase_op(&mut self, _op: OpId) {
        todo!(
            "unlink and remove the op, drop its results' uses; log STRUCTURE | SSA (| CFG if a terminator, | SYMBOLS if it defines one)"
        )
    }

    pub fn insert_before(&mut self, _anchor: OpId, _op: OpId) {
        todo!("log STRUCTURE")
    }

    pub fn insert_after(&mut self, _anchor: OpId, _op: OpId) {
        todo!("log STRUCTURE")
    }

    /// Makes every use of `from` use `to` instead, and returns the ops that changed (so a driver
    /// can queue them). Operands and the arguments passed to successor blocks both count as uses.
    ///
    /// Only the region that defines `from` is searched: SSA scoping means a value is visible
    /// there and in what is nested in it, nowhere else. A value with no known scope (a function
    /// parameter, a placeholder) falls back to the whole module. Logs one `SSA` event on the op
    /// that owns that region, or nothing if there was no use.
    ///
    /// The caller guarantees `to` is visible (dominates) at every use and has the same type; the
    /// type is checked in debug builds.
    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) -> Vec<OpId> {
        if from == to {
            return Vec::new();
        }
        debug_assert_eq!(
            self.module.value(from).ty,
            self.module.value(to).ty,
            "replace_all_uses: the replacement has a different type"
        );
        let (roots, scope) = self.use_scope(from);

        // find the users first: the walk borrows the module, the rewrite needs it mutably
        let mut users: Vec<OpId> = Vec::new();
        let mut regions: Vec<RegionId> = roots;
        while let Some(region) = regions.pop() {
            for &block in &self.module.region(region).blocks {
                for op in self.module.block_ops(block) {
                    let o = self.module.op(op);
                    let uses = o.operands.iter().any(|u| u.value == from)
                        || o.successors
                            .iter()
                            .any(|s| s.args.iter().any(|u| u.value == from));
                    if uses {
                        users.push(op);
                    }
                    regions.extend_from_slice(&o.regions);
                }
            }
        }

        for &op in &users {
            let o = self.module.op_mut(op);
            for u in o.operands.iter_mut().filter(|u| u.value == from) {
                u.value = to;
            }
            for s in &mut o.successors {
                for u in s.args.iter_mut().filter(|u| u.value == from) {
                    u.value = to;
                }
            }
        }
        if !users.is_empty() {
            self.log.push(MutationEvent {
                changes: ChangeSet::SSA,
                op: scope,
            });
        }
        users
    }

    /// The regions to search for uses of `v` and the op that owns the defining region.
    fn use_scope(&self, v: ValueId) -> (Vec<RegionId>, OpId) {
        let region = match self.module.value(v).def {
            ValueDef::OpResult { op } => {
                let block = self.module.op(op).parent;
                block.is_valid().then(|| self.module.block(block).parent)
            }
            ValueDef::BlockArg { block, .. } => Some(self.module.block(block).parent),
            ValueDef::FuncParam { .. } | ValueDef::Undefined => None,
        };
        match region {
            Some(r) => (vec![r], self.module.region(r).parent),
            None => {
                let root = self.module.root;
                (self.module.op(root).regions.to_vec(), root)
            }
        }
    }

    pub fn set_operand(&mut self, _op: OpId, _index: usize, _value: ValueId) {
        todo!("log SSA")
    }

    pub fn split_block(&mut self, _at: OpId) -> BlockId {
        todo!("log STRUCTURE | CFG")
    }

    pub fn erase_region(&mut self, _region: RegionId) {
        todo!("log STRUCTURE | CFG")
    }

    /// Records an edit the editor did not do itself (a pass that changed an attribute through
    /// `module()` after all). Prefer a method above.
    pub fn note(&mut self, changes: ChangeSet, op: OpId) {
        self.log.push(MutationEvent { changes, op });
    }
}
