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
        self.events.iter().fold(ChangeSet::empty(), |all, e| all | e.changes)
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
        todo!("unlink and remove the op, drop its results' uses; log STRUCTURE | SSA (| CFG if a terminator, | SYMBOLS if it defines one)")
    }

    pub fn insert_before(&mut self, _anchor: OpId, _op: OpId) {
        todo!("log STRUCTURE")
    }

    pub fn insert_after(&mut self, _anchor: OpId, _op: OpId) {
        todo!("log STRUCTURE")
    }

    pub fn replace_all_uses(&mut self, _from: ValueId, _to: ValueId) {
        todo!("needs the use-def graph: walk uses of `from`; log SSA")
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
