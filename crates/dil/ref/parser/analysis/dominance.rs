//! Dominators of the blocks of each region, and dominance between ops.

use dark_lang_adt::dom_tree::KeyedDomTree;

use crate::parser::{
    analysis::{Analysis, AnalysisCx},
    ir::ids::{BlockId, OpId, RegionId},
    pass::{ChangeSet, PassResult},
};

/// A dominator tree per region of the subtree, built lazily per region (most passes ask about one
/// region of one function). Regions of kind `Asm` and `Graph` have no CFG and no tree.
///
/// The tree is `adt::dom_tree::KeyedDomTree<BlockId>`: it needs only the region's entry block and
/// a successor callback, and discovers the rest, so there is no `Cfg` adapter to write:
///
/// ```ignore
/// KeyedDomTree::build(entry_block, |block, out| {
///     // the successors of the block's terminator
///     out.extend(module.block_tail_successors(block));
/// })
/// ```
///
/// `dominates` is two integer compares, so `properly_dominates` over every operand of every op of
/// a function (what the verifier does) is linear.
pub struct DominanceInfo {
    trees: std::sync::Mutex<ahash::AHashMap<RegionId, std::sync::Arc<KeyedDomTree<BlockId>>>>,
}

impl DominanceInfo {
    /// Whether block `a` dominates block `b` (a block dominates itself). Both in one region.
    pub fn block_dominates(&self, _a: BlockId, _b: BlockId) -> bool {
        todo!("find the region of a, get-or-build its tree, tree.dominates(a, b)")
    }

    /// Whether the definition of `def` is visible at `user`: same block and earlier, or its block
    /// strictly dominates the user's block, or the def is in an enclosing region.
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
