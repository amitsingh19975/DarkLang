//! The op worklist: a deduplicated LIFO stack backed by [`dark_lang_adt::worklist::Worklist`].

use crate::parser::ir::{ids::OpId, module::Module};

#[derive(Default)]
pub struct Worklist(dark_lang_adt::worklist::Worklist<OpId>);

impl Worklist {
    /// Queues `op` unless it is already queued. Returns whether it was added.
    #[inline]
    pub fn push(&mut self, op: OpId) -> bool {
        self.0.push(op)
    }

    /// The next live op, skipping erased ones.
    #[inline]
    pub fn pop(&mut self, module: &Module) -> Option<OpId> {
        self.0.pop_while(|op| module.ops.contains(op))
    }
}

#[cfg(test)]
impl Worklist {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Empties the list but keeps the allocations.
    fn clear(&mut self) {
        self.0.clear();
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
        let mut w = Worklist::default();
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
        let mut w = Worklist::default();
        w.push(list[0]);
        w.clear();
        assert!(w.is_empty());
        assert!(w.push(list[0]));
        assert_eq!(w.pop(&built.module), Some(list[0]));
    }
}
