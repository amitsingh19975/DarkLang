//! Lazy dominance information for the CFG regions owned by one pass target.

use std::sync::Mutex;

use ahash::AHashMap;
use dark_lang_adt::dom_tree::{Cfg, DomTree, NodeIndex};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, RegionId},
        module::Module,
        op::RegionKind,
        operand::Operand,
    },
    op_flags::OpFlags,
    pass::{Analysis, AnalysisManager, PassResult},
    rewrite::ChangeSet,
};

/// Dense, region-local node used by the generic dominator-tree implementation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CfgNode(u32);

impl NodeIndex for CfgNode {
    fn entry() -> Self {
        Self(0)
    }

    fn index(self) -> usize {
        self.0 as usize
    }

    fn from_index(index: usize) -> Self {
        Self(u32::try_from(index).expect("a region cannot contain more than u32::MAX blocks"))
    }
}

/// A CFG projected from the blocks of one region.
///
/// Only block references on the block's terminator are edges. Block references
/// on ordinary operations are data and must not influence dominance.
pub struct RegionCfg {
    blocks: Vec<BlockId>,
    indices: AHashMap<BlockId, CfgNode>,
    preds: Vec<Vec<CfgNode>>,
    succs: Vec<Vec<CfgNode>>,
    rpo: Vec<CfgNode>,
}

impl RegionCfg {
    pub fn build(module: &Module, blocks: &[BlockId]) -> Self {
        assert!(
            blocks.len() <= u32::MAX as usize,
            "a region cannot contain more than u32::MAX blocks"
        );

        let indices: AHashMap<_, _> = blocks
            .iter()
            .enumerate()
            .map(|(index, &block)| (block, CfgNode::from_index(index)))
            .collect();
        // On a duplicate block label keep the first occurrence, matching the
        // "first definition is here" block reported by verification. A last-wins
        // collapse would silently retarget edges to the wrong block.
        let mut labels: AHashMap<IdentifierId, CfgNode> = AHashMap::with_capacity(blocks.len());
        for (index, &block) in blocks.iter().enumerate() {
            labels
                .entry(module.block(block).label)
                .or_insert_with(|| CfgNode::from_index(index));
        }
        let mut succs = vec![Vec::new(); blocks.len()];
        let mut preds = vec![Vec::new(); blocks.len()];

        for (index, &block) in blocks.iter().enumerate() {
            let terminator = module.block(block).last;
            if !module.ops.contains(terminator)
                || !module.op(terminator).flags.contains(OpFlags::TERMINATOR)
            {
                continue;
            }

            let from = CfgNode::from_index(index);
            for operand in &module.op(terminator).operands {
                let Operand::BlockRef { label, .. } = operand else {
                    continue;
                };
                let Some(&to) = labels.get(label) else {
                    // Verification owns the diagnostic for an unknown label.
                    continue;
                };
                if !succs[from.index()].contains(&to) {
                    succs[from.index()].push(to);
                    preds[to.index()].push(from);
                }
            }
        }

        let rpo = reverse_post_order(&succs);
        Self {
            blocks: blocks.to_vec(),
            indices,
            preds,
            succs,
            rpo,
        }
    }

    pub fn node(&self, block: BlockId) -> Option<CfgNode> {
        self.indices.get(&block).copied()
    }

    pub fn block(&self, node: CfgNode) -> Option<BlockId> {
        self.blocks.get(node.index()).copied()
    }
}

impl Cfg for RegionCfg {
    type Node = CfgNode;

    fn node_count(&self) -> usize {
        self.blocks.len()
    }

    fn preds(&self, node: CfgNode) -> &[CfgNode] {
        &self.preds[node.index()]
    }

    fn succs(&self, node: CfgNode) -> &[CfgNode] {
        &self.succs[node.index()]
    }

    fn rpo(&self) -> Vec<CfgNode> {
        self.rpo.clone()
    }
}

/// Reverse post-order from the entry block. Unreachable blocks are omitted.
fn reverse_post_order(succs: &[Vec<CfgNode>]) -> Vec<CfgNode> {
    if succs.is_empty() {
        return Vec::new();
    }

    let mut visited = vec![false; succs.len()];
    let mut postorder = Vec::with_capacity(succs.len());
    let mut stack = vec![(CfgNode::entry(), 0)];
    visited[CfgNode::entry().index()] = true;

    while let Some((node, next_successor)) = stack.last_mut() {
        if let Some(&successor) = succs[node.index()].get(*next_successor) {
            *next_successor += 1;
            if !visited[successor.index()] {
                visited[successor.index()] = true;
                stack.push((successor, 0));
            }
        } else {
            postorder.push(*node);
            stack.pop();
        }
    }

    postorder.reverse();
    postorder
}

struct RegionDominance {
    cfg: RegionCfg,
    tree: DomTree<CfgNode>,
}

/// Dominator trees computed on demand and cached independently per region.
///
/// Graph and assembly regions deliberately cache `None`: neither has SSA
/// dominance. Callable regions are CFGs and follow the same rules as `SsaCfg`.
pub struct DominanceInfo {
    regions: Mutex<AHashMap<RegionId, Option<RegionDominance>>>,
}

impl DominanceInfo {
    fn ensure(&self, module: &Module, region: RegionId) {
        let mut regions = self.regions.lock().expect("dominance cache was poisoned");
        if regions.contains_key(&region) {
            return;
        }

        let region_data = module.region(region);
        let dominance = match region_data.kind {
            RegionKind::SsaCfg | RegionKind::Callable if !region_data.blocks.is_empty() => {
                let cfg = RegionCfg::build(module, &region_data.blocks);
                let tree = DomTree::compute(&cfg);
                Some(RegionDominance { cfg, tree })
            }
            RegionKind::SsaCfg | RegionKind::Callable | RegionKind::Graph | RegionKind::Asm => None,
        };
        regions.insert(region, dominance);
    }

    /// Returns whether `a` dominates `b`. Blocks outside `region`, and regions
    /// without SSA dominance, return `false`.
    pub fn dominates(&self, module: &Module, region: RegionId, a: BlockId, b: BlockId) -> bool {
        self.ensure(module, region);
        let regions = self.regions.lock().expect("dominance cache was poisoned");
        let Some(Some(dominance)) = regions.get(&region) else {
            return false;
        };
        let (Some(a), Some(b)) = (dominance.cfg.node(a), dominance.cfg.node(b)) else {
            return false;
        };
        dominance.tree.dominates(a, b)
    }

    /// Returns the immediate dominator as an arena block ID.
    pub fn idom(&self, module: &Module, region: RegionId, block: BlockId) -> Option<BlockId> {
        self.ensure(module, region);
        let regions = self.regions.lock().expect("dominance cache was poisoned");
        let dominance = regions.get(&region)?.as_ref()?;
        dominance
            .tree
            .idom(dominance.cfg.node(block)?)
            .and_then(|node| dominance.cfg.block(node))
    }

    /// Recompute one region on its next query after an incremental CFG edit.
    pub fn invalidate_region(&self, region: RegionId) {
        self.regions
            .lock()
            .expect("dominance cache was poisoned")
            .remove(&region);
    }
}

impl Analysis for DominanceInfo {
    const INVALIDATED_BY: ChangeSet = ChangeSet::CFG.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "dominance-info"
    }

    fn compute(
        _module: &Module,
        _target: OpId,
        _analyses: &mut AnalysisManager,
    ) -> PassResult<Self> {
        Ok(Self {
            regions: Mutex::new(AHashMap::new()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CfgNode, reverse_post_order};
    use dark_lang_adt::dom_tree::NodeIndex;

    fn node(index: usize) -> CfgNode {
        CfgNode::from_index(index)
    }

    #[test]
    fn reverse_post_order_handles_an_empty_region() {
        assert!(reverse_post_order(&[]).is_empty());
    }

    #[test]
    fn reverse_post_order_omits_unreachable_blocks() {
        let successors = vec![vec![node(1)], vec![], vec![node(1)]];

        assert_eq!(reverse_post_order(&successors), vec![node(0), node(1)]);
    }

    #[test]
    fn reverse_post_order_handles_cycles() {
        let successors = vec![vec![node(1)], vec![node(2)], vec![node(1)]];

        assert_eq!(
            reverse_post_order(&successors),
            vec![node(0), node(1), node(2)]
        );
    }
}
