//! Low-level, policy-free IR mutations.
//!
//! This type only keeps arena links and mutation metadata coherent. Use
//! [`Rewriter`](super::Rewriter) from passes and patterns so SSA uses and the
//! rewrite worklist are maintained as well.

use crate::parser::ir::{
    ids::{BlockId, OpId, RegionId, ValueId},
    module::Module,
    op::{Block, Op, Region},
    operand::Operand,
    value::Value,
};

use super::mutation::{ChangeSet, MutationSummary};

pub(crate) struct Editor<'m> {
    module: &'m mut Module,
    summary: MutationSummary,
}

impl<'m> Editor<'m> {
    pub(crate) fn new(module: &'m mut Module) -> Self {
        Self {
            module,
            summary: MutationSummary::default(),
        }
    }

    pub(crate) fn module(&self) -> &Module {
        self.module
    }

    pub(crate) fn module_mut_untracked(&mut self) -> &mut Module {
        self.module
    }

    pub(crate) fn summary(&self) -> &MutationSummary {
        &self.summary
    }

    pub(crate) fn record(&mut self, changes: ChangeSet, op: Option<OpId>) {
        let region = op.and_then(|op| {
            let block = self.module.ops.get(op)?.parent;
            self.module.blocks.get(block).map(|block| block.parent)
        });
        self.summary.record(changes, op, region);
    }

    pub(crate) fn record_global(&mut self, changes: ChangeSet) {
        self.summary.record_global(changes);
    }

    pub(crate) fn add_op(&mut self, op: Op) -> OpId {
        let id = self.module.add_op(op);
        self.record(ChangeSet::ALL, Some(id));
        id
    }

    pub(crate) fn add_region(&mut self, region: Region) -> RegionId {
        let id = self.module.add_region(region);
        self.summary.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            None,
            Some(id),
        );
        id
    }

    pub(crate) fn add_block(&mut self, block: Block) -> BlockId {
        let region = block.parent;
        let id = self.module.add_block(block);
        self.summary.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            None,
            Some(region),
        );
        id
    }

    pub(crate) fn add_value(&mut self, value: Value) -> ValueId {
        let id = self.module.add_value(value);
        self.summary
            .record(ChangeSet::SSA | ChangeSet::TYPES, None, None);
        id
    }

    pub(crate) fn append_op(&mut self, block: BlockId, op: OpId) {
        self.assert_detached(op);
        self.module.append_op(block, op);
        self.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            Some(op),
        );
    }

    pub(crate) fn insert_before(&mut self, anchor: OpId, op: OpId) {
        self.assert_detached(op);
        self.module.insert_op_before(anchor, op);
        self.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            Some(op),
        );
    }

    pub(crate) fn insert_after(&mut self, anchor: OpId, op: OpId) {
        self.assert_detached(op);
        self.module.insert_op_after(anchor, op);
        self.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            Some(op),
        );
    }

    pub(crate) fn unlink(&mut self, op: OpId) -> bool {
        let Some(current) = self.module.ops.get(op) else {
            return false;
        };
        if !current.parent.is_valid() {
            return false;
        }
        self.record(
            ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            Some(op),
        );
        self.module.unlink_op(op);
        true
    }

    pub(crate) fn replace_operand(
        &mut self,
        op: OpId,
        index: usize,
        replacement: Operand,
    ) -> Option<Operand> {
        let operand = self.module.ops.get_mut(op)?.operands.get_mut(index)?;
        let old = std::mem::replace(operand, replacement);
        self.record(
            ChangeSet::CFG | ChangeSet::SSA | ChangeSet::TYPES | ChangeSet::EFFECTS,
            Some(op),
        );
        Some(old)
    }

    fn assert_detached(&self, op: OpId) {
        let op = self.module.ops.get(op).expect("operation is not live");
        assert!(
            !op.parent.is_valid() && !op.prev.is_valid() && !op.next.is_valid(),
            "operation must be unlinked before insertion"
        );
    }
}
