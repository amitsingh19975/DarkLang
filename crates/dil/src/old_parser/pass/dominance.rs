//! Dominator-tree analysis — cached per function in the `AnalysisManager`,
//! consumed by verify (SSA dominance) and, later, lowering / LICM / GVN / the
//! rewrite driver. One `DomTree` per `SsaCfg` region (graph regions have no
//! dominance); keyed by `RegionId`.

use std::cell::RefCell;

use ahash::AHashMap;
use dark_lang_adt::dom_tree::{Cfg, DomTree, NodeIndex};
use dark_lang_common::value_store::IdentifierId;

use crate::old_parser::ir::{
    block::RegionKind,
    ids::{BlockId, RegionId},
    module::IrModule,
    operand::IrOperand,
};

use super::{
    analysis::{Analysis, AnalysisManager},
    context::PassContext,
    op_ref::OpRef,
};

/// Region-local CFG node — dense index into a region's block list, entry = 0.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CfgNode(pub u32);

impl NodeIndex for CfgNode {
    fn entry() -> Self {
        CfgNode(0)
    }
    fn index(self) -> usize {
        self.0 as usize
    }
    fn from_index(i: usize) -> Self {
        CfgNode(i as u32)
    }
}

/// CFG over one region's blocks, derived from terminator `BlockRef` targets
/// (`Block::preds` is not populated). `block_ids[0]` must be the entry.
pub struct RegionCfg {
    preds: Vec<Vec<CfgNode>>,
    succs: Vec<Vec<CfgNode>>,
    rpo: Vec<CfgNode>,
}

impl Cfg for RegionCfg {
    type Node = CfgNode;
    fn node_count(&self) -> usize {
        self.succs.len()
    }
    fn preds(&self, b: CfgNode) -> &[CfgNode] {
        &self.preds[b.index()]
    }
    fn succs(&self, b: CfgNode) -> &[CfgNode] {
        &self.succs[b.index()]
    }
    fn rpo(&self) -> Vec<CfgNode> {
        self.rpo.clone()
    }
}

impl RegionCfg {
    pub fn build(module: &IrModule, block_ids: &[BlockId]) -> Self {
        let n = block_ids.len();
        let label_to_idx: AHashMap<IdentifierId, usize> = block_ids
            .iter()
            .enumerate()
            .map(|(i, &bid)| (module.block(bid).label, i))
            .collect();

        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (i, &bid) in block_ids.iter().enumerate() {
            for oid in module.block_ops(bid) {
                for operand in &module.op(oid).operands {
                    if let IrOperand::BlockRef { label, .. } = operand {
                        if let Some(&j) = label_to_idx.get(label) {
                            if !succs[i].contains(&CfgNode(j as u32)) {
                                succs[i].push(CfgNode(j as u32));
                                preds[j].push(CfgNode(i as u32));
                            }
                        }
                    }
                }
            }
        }

        let rpo = reverse_post_order(&succs);
        RegionCfg { preds, succs, rpo }
    }
}

/// Reverse post-order from the entry (node 0); unreachable nodes excluded.
fn reverse_post_order(succs: &[Vec<CfgNode>]) -> Vec<CfgNode> {
    let n = succs.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(CfgNode, usize)> = vec![(CfgNode(0), 0)];
    if n > 0 {
        visited[0] = true;
    }
    while let Some(&mut (node, ref mut next)) = stack.last_mut() {
        let s = &succs[node.index()];
        if *next < s.len() {
            let child = s[*next];
            *next += 1;
            if !visited[child.index()] {
                visited[child.index()] = true;
                stack.push((child, 0));
            }
        } else {
            post.push(node);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Per-function dominance, **lazy per region**: a region's `DomTree` is built on
/// first query and cached. `Some(tree)` for `SsaCfg`, `None` for graph/empty
/// (cached so we don't retry). Query methods return values (no `&DomTree`
/// escapes), so the interior-mutable cache stays sound.
///
/// Cached by the `AnalysisManager`. CFG-mutating passes invalidate via
/// `preserved_analyses` (coarse, drops the whole analysis) or `dirty(region)`
/// (scalpel, drops one region's tree); later the rewriter can update `DomTree`
/// incrementally instead.
pub struct DominanceInfo {
    trees: RefCell<AHashMap<RegionId, Option<DomTree<CfgNode>>>>,
}

impl DominanceInfo {
    /// Ensure `region`'s tree is computed (or cached as `None` for non-SsaCfg).
    fn ensure(&self, module: &IrModule, region: RegionId) {
        let mut cache = self.trees.borrow_mut();
        if cache.contains_key(&region) {
            return;
        }
        let r = module.region(region);
        let tree = if r.kind == RegionKind::SsaCfg && !r.blocks.is_empty() {
            Some(DomTree::compute(&RegionCfg::build(module, &r.blocks)))
        } else {
            None
        };
        cache.insert(region, tree);
    }

    /// Does block `a` dominate block `b` (region-local indices) in `region`?
    /// `false` for graph/empty regions (no dominance relation).
    pub fn dominates(&self, module: &IrModule, region: RegionId, a: usize, b: usize) -> bool {
        self.ensure(module, region);
        self.trees
            .borrow()
            .get(&region)
            .and_then(|o| o.as_ref())
            .is_some_and(|t| t.dominates(CfgNode(a as u32), CfgNode(b as u32)))
    }

    /// Immediate dominator of block `b` (region-local index), if any. `None` for
    /// the entry, unreachable blocks, and graph/empty regions.
    pub fn idom(&self, module: &IrModule, region: RegionId, b: usize) -> Option<usize> {
        self.ensure(module, region);
        self.trees
            .borrow()
            .get(&region)
            .and_then(|o| o.as_ref())
            .and_then(|t| t.idom(CfgNode(b as u32)))
            .map(|n| n.index())
    }

    /// Drop one region's cached tree (after a localized CFG mutation).
    pub fn dirty(&self, region: RegionId) {
        self.trees.borrow_mut().remove(&region);
    }
}

impl Analysis for DominanceInfo {
    fn name() -> &'static str {
        "dominance-info"
    }

    fn compute(_op: OpRef<'_>, _am: &AnalysisManager, _ctx: &PassContext) -> Self {
        // Empty — trees are built lazily per region on first query.
        DominanceInfo {
            trees: RefCell::new(AHashMap::new()),
        }
    }
}
