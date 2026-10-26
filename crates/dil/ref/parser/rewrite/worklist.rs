//! The op worklist: a stack with O(1) membership, so an op is queued at most once.

use crate::parser::ir::{ids::OpId, module::Module};

/// LIFO, deduplicated.
///
/// Membership is a bitset indexed by the op's arena index, not a hash set: pushing an op that is
/// already queued is a bit test. The driver seeds it in *reverse* program order, so popping
/// visits ops top to bottom, and ops created or re-queued by a rewrite are visited next (they
/// are on top). Ids of erased ops are skipped lazily at pop (`module.ops.contains`) instead of
/// being searched for and removed, which would make erasing O(n).
pub struct Worklist {
    stack: Vec<OpId>,
    queued: Vec<u64>,
}

impl Worklist {
    pub fn with_capacity(_ops: usize) -> Self {
        todo!("reserve the stack; size the bitset from the arena's highest index / 64")
    }

    pub fn push(&mut self, _op: OpId) {
        todo!("grow the bitset on demand (ops created during rewriting have new indices); test-and-set")
    }

    /// The next live op, skipping erased ones.
    pub fn pop(&mut self, _module: &Module) -> Option<OpId> {
        todo!("loop: pop; clear its bit; return if module.ops.contains")
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Empties the list but keeps the allocations for the next iteration or run.
    pub fn clear(&mut self) {
        self.stack.clear();
        self.queued.fill(0);
    }
}
