//! Dominators of the blocks of each region, and dominance between ops.

use dark_lang_adt::dom_tree::DomTree;

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::ids::{BlockId, OpId, RegionId},
    pass::{ChangeSet, PassResult},
};

/// A dominator tree per region of the subtree, built lazily per region (most passes ask about
/// one region of one function). Regions of kind `Asm` and `Graph` have no CFG and no tree.
pub struct DominanceInfo {
    trees: std::sync::Mutex<ahash::AHashMap<RegionId, std::sync::Arc<DomTree<BlockId>>>>,
}

impl DominanceInfo {
    /// Whether block `a` dominates block `b` (a block dominates itself). Both in one region.
    pub fn block_dominates(&self, _a: BlockId, _b: BlockId) -> bool {
        todo!("look the region's tree up (build it with DomTree::compute over a Cfg adapter of Region), then dominates()")
    }

    /// Whether the definition of `value_def_op` is visible at `user`: same block and earlier, or
    /// its block strictly dominates the user's block, or the def is in an enclosing region.
    pub fn properly_dominates(&self, _def: OpId, _user: OpId) -> bool {
        todo!("this is what VerifyPass needs; take care of block arguments (defined at block entry)")
    }
}

impl Analysis for DominanceInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE.union(ChangeSet::CFG);

    fn name() -> &'static str {
        "dominance"
    }

    fn compute(_cx: &mut AnalysisCx<'_>, _op: OpId) -> PassResult<Self> {
        todo!("start empty: trees are built per region on first query")
    }
}
