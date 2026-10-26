//! A mutable use-def index, kept current by the rewriter.
//!
//! `analysis::UseDefInfo` is an immutable CSR snapshot: perfect for reading, wrong for rewriting,
//! where every edit changes the uses. The rewriter owns one `UseIndex` for the duration of a
//! greedy run, builds it once (from the same walk), and updates it on each edit. It is why
//! `replace_all_uses` costs the number of uses of the value, not a scan of the function.

use smallvec::SmallVec;

use crate::parser::ir::{
    ids::{OpId, ValueId},
    module::Module,
};

/// One use: `op` takes the value as operand `index` (successor arguments are indexed after the
/// ordinary operands, in successor order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UseSite {
    pub op: OpId,
    pub index: u32,
}

pub struct UseIndex {
    /// Indexed by the value's arena index. Most values have one or two uses, so they stay inline.
    uses: Vec<SmallVec<[UseSite; 2]>>,
}

impl UseIndex {
    pub fn build(_module: &Module, _root: OpId) -> Self {
        todo!("one walk over the subtree; parallelise over isolated children above a size threshold")
    }

    pub fn uses_of(&self, _v: ValueId) -> &[UseSite] {
        todo!()
    }

    pub fn has_uses(&self, v: ValueId) -> bool {
        !self.uses_of(v).is_empty()
    }

    // — kept current by the rewriter; nothing else calls these —

    pub(crate) fn add_op(&mut self, _module: &Module, _op: OpId) {
        todo!("register each operand of a newly created op; grow `uses` for its new result values")
    }

    pub(crate) fn remove_op(&mut self, _module: &Module, _op: OpId) {
        todo!("unregister each operand (swap-remove the site)")
    }

    pub(crate) fn set_operand(&mut self, _op: OpId, _index: u32, _old: ValueId, _new: ValueId) {
        todo!()
    }

    /// Moves every use of `from` to `to` and returns the ops that changed, so the driver can
    /// re-queue them.
    pub(crate) fn replace_all_uses(&mut self, _module: &mut Module, _from: ValueId, _to: ValueId, _touched: &mut Vec<OpId>) {
        todo!("write the new operand into each user, then append from's sites to to's")
    }
}
