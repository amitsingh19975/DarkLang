//! The op worklist: a stack with O(1) membership, so an op is queued at most once.

use dark_lang_adt::arena::ArenaKey;

use crate::parser::ir::{ids::OpId, module::Module};

/// LIFO, deduplicated.
///
/// Membership is a bitset indexed by the op's arena slot, not a hash set: pushing an op that is
/// already queued is one bit test. The driver seeds it in *reverse* program order, so popping
/// visits ops top to bottom, and ops created or re-queued by a rewrite are on top, so they are
/// visited next. Ids of erased ops are skipped at pop (`module.ops.contains`) instead of being
/// searched for and removed, which would make erasing O(n).
#[derive(Default)]
pub struct Worklist {
    stack: Vec<OpId>,
    queued: Vec<u64>,
}

#[allow(dead_code)] // the rest of the container's API
impl Worklist {
    pub fn with_capacity(ops: usize) -> Self {
        Worklist {
            stack: Vec::with_capacity(ops),
            queued: vec![0; ops.div_ceil(64)],
        }
    }

    /// Queues `op` unless it is already queued. Returns whether it was added.
    pub fn push(&mut self, op: OpId) -> bool {
        let slot = ArenaKey::index(op) as usize;
        let (word, bit) = (slot / 64, 1u64 << (slot % 64));
        // ops created during rewriting have slots past the ones sized for
        if word >= self.queued.len() {
            self.queued.resize(word + 1, 0);
        }
        if self.queued[word] & bit != 0 {
            return false;
        }
        self.queued[word] |= bit;
        self.stack.push(op);
        true
    }

    /// The next live op, skipping erased ones.
    pub fn pop(&mut self, module: &Module) -> Option<OpId> {
        while let Some(op) = self.stack.pop() {
            let slot = ArenaKey::index(op) as usize;
            self.queued[slot / 64] &= !(1u64 << (slot % 64));
            if module.ops.contains(op) {
                return Some(op);
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    /// Empties the list but keeps the allocations for the next round or run.
    pub fn clear(&mut self) {
        self.stack.clear();
        self.queued.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::prelude::*;

    fn ops() -> (crate::builder::Built, Vec<OpId>) {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("a", i32).define(|b, a| {
            b.addi(a[0], a[0]);
            b.addi(a[0], a[0]);
        });
        let built = b.finish().expect("builds");
        let func = built.module.body_ops(built.module.root).next().unwrap();
        let entry = built.module.region(built.module.op(func).regions[0]).blocks[0];
        let list: Vec<OpId> = built.module.block_ops(entry).collect();
        (built, list)
    }

    #[test]
    fn an_op_is_queued_once_and_popped_last_in_first_out() {
        let (built, list) = ops();
        let mut w = Worklist::default();
        assert!(w.push(list[0]));
        assert!(!w.push(list[0]), "already queued");
        w.push(list[1]);
        assert_eq!(w.len(), 2);
        assert_eq!(w.pop(&built.module), Some(list[1]));
        assert_eq!(w.pop(&built.module), Some(list[0]));
        assert_eq!(w.pop(&built.module), None);
        // popped ops can be queued again
        assert!(w.push(list[0]));
    }

    #[test]
    fn erased_ops_are_skipped_at_pop() {
        let (mut built, list) = ops();
        let mut w = Worklist::with_capacity(8);
        w.push(list[0]);
        w.push(list[1]);
        built.module.remove_op(list[1]);
        assert_eq!(
            w.pop(&built.module),
            Some(list[0]),
            "the erased one is skipped"
        );
    }

    #[test]
    fn clear_keeps_the_room_and_forgets_membership() {
        let (built, list) = ops();
        let mut w = Worklist::with_capacity(8);
        w.push(list[0]);
        w.clear();
        assert!(w.is_empty());
        assert!(w.push(list[0]));
        assert_eq!(w.pop(&built.module), Some(list[0]));
    }
}
