use dark_lang_adt::dom_tree::DomTree;
use dark_lang_common::analysis::{liveness::LivenessInfo, r#loop::LoopInfo};

use super::hir::{BlockId, HirAliasInfo, HirFunc, HirLiveness};

#[derive(Debug, Default)]
pub struct FuncAnalysis {
    dom_tree: Option<DomTree<BlockId>>,
    loop_info: Option<LoopInfo<BlockId>>,
    liveness: Option<HirLiveness>,
    alias: Option<HirAliasInfo>,
}

impl FuncAnalysis {
    pub fn new() -> Self {
        Self {
            dom_tree: None,
            loop_info: None,
            liveness: None,
            alias: None,
        }
    }

    pub fn dom_tree(&mut self, func: &HirFunc) -> &DomTree<BlockId> {
        self.dom_tree.get_or_insert_with(|| DomTree::compute(func))
    }

    pub fn dom_tree_ref(&self) -> &DomTree<BlockId> {
        self.dom_tree.as_ref().unwrap()
    }

    pub fn loop_info(&mut self, func: &HirFunc) -> &LoopInfo<BlockId> {
        if self.loop_info.is_none() {
            if self.dom_tree.is_none() {
                self.dom_tree = Some(DomTree::compute(func));
            }
            let info = LoopInfo::compute(func, self.dom_tree.as_ref().unwrap());
            self.loop_info = Some(info);
        }
        self.loop_info.as_ref().unwrap()
    }

    pub fn loop_info_ref(&self) -> &LoopInfo<BlockId> {
        self.loop_info.as_ref().unwrap()
    }

    pub fn liveness(&mut self, func: &HirFunc) -> &HirLiveness {
        self.liveness
            .get_or_insert_with(|| HirLiveness(LivenessInfo::compute(func)))
    }

    pub fn liveness_ref(&self) -> &HirLiveness {
        self.liveness.as_ref().unwrap()
    }

    pub fn alias(&mut self, func: &HirFunc) -> &HirAliasInfo {
        self.alias.get_or_insert_with(|| func.compute_alias())
    }

    pub fn alias_ref(&self) -> &HirAliasInfo {
        self.alias.as_ref().unwrap()
    }

    /// An edge was added to the CFG.
    /// DomTree handles this incrementally; everything downstream is dropped.
    pub fn on_edge_inserted(&mut self, func: &HirFunc, from: BlockId, to: BlockId) {
        if let Some(dt) = &mut self.dom_tree {
            dt.edge_inserted(func, from, to);
            // loop_info depends on back-edges which may have changed.
            self.loop_info = None;
        }
        // Liveness changes whenever the CFG changes.
        self.liveness = None;
        // Alias is unaffected by CFG edges (depends on node kinds).
    }

    /// An edge was removed from the CFG.
    pub fn on_edge_removed(&mut self, func: &HirFunc, from: BlockId, to: BlockId) {
        if let Some(dt) = &mut self.dom_tree {
            dt.edge_removed(func, from, to);
            self.loop_info = None;
        }
        self.liveness = None;
    }

    /// A new block was added (no edges yet).
    pub fn on_block_added(&mut self, block: BlockId) {
        if let Some(dt) = &mut self.dom_tree {
            dt.node_added(block);
        }
        // loop_info and liveness unchanged until edges arrive.
    }

    /// A node was added or removed inside `block` without changing CFG edges.
    /// Only liveness and alias need recomputing.
    pub fn on_node_changed(&mut self) {
        self.liveness = None;
        self.alias = None;
    }

    /// A store/load/alloc was promoted to SSA (mem2reg).
    /// Alias info is now stale; liveness is stale; dom tree is intact.
    pub fn on_mem2reg(&mut self) {
        self.liveness = None;
        self.alias = None;
        // loop_info and dom_tree are unaffected.
    }

    /// Nuclear option — drop everything.
    pub fn invalidate_all(&mut self) {
        self.dom_tree = None;
        self.loop_info = None;
        self.liveness = None;
        self.alias = None;
    }
}
