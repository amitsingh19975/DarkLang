use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::{Cfg, NodeIndex};

// =============================================================================
// MARK: BlockDefs — per-block use/def/phi information
// =============================================================================

/// Everything the liveness algorithm needs to know about one block.
#[derive(Debug, Default)]
pub struct BlockDefs<I: NodeIndex, V: NodeIndex> {
    /// Values *used* in this block before being defined here.
    pub upward_uses: AHashSet<V>,
    /// Values *defined* in this block.
    pub defs: AHashSet<V>,
    /// φ-operands: for each predecessor P, the set of values this block's
    /// φ-nodes consume from P.  These are placed into live_out\[P\] directly,
    /// not live_in of this block.
    pub phi_uses: AHashMap<I, AHashSet<V>>,
}

/// Implemented by any IR that can supply block-level use/def/phi info.
pub trait LiveDefs {
    type Block: NodeIndex;
    type Value: NodeIndex;

    fn block_defs(&self, block: Self::Block) -> BlockDefs<Self::Block, Self::Value>;
}

// =============================================================================
// MARK: LivenessInfo
// =============================================================================

#[derive(Debug)]
pub struct LivenessInfo<I: NodeIndex, V: NodeIndex> {
    /// live_in\[b\]  = values live at the entry of block b.
    pub live_in: AHashMap<I, AHashSet<V>>,
    /// live_out\[b\] = values live at the exit of block b.
    pub live_out: AHashMap<I, AHashSet<V>>,
}

impl<I: NodeIndex, V: NodeIndex> LivenessInfo<I, V> {
    pub fn compute<G>(graph: &G) -> Self
    where
        G: Cfg<Node = I> + LiveDefs<Block = I, Value = V>,
    {
        let n = graph.node_count();
        let mut live_in: AHashMap<I, AHashSet<V>> = AHashMap::with_capacity(n);
        let mut live_out: AHashMap<I, AHashSet<V>> = AHashMap::with_capacity(n);

        // ── Step 1: collect use/def/phi for every block ───────────────────────
        let mut all_defs: AHashMap<I, BlockDefs<I, V>> = AHashMap::with_capacity(n);
        // phi_uses[pred] = union of φ-operands that successor blocks pull from pred.
        let mut phi_uses: AHashMap<I, AHashSet<V>> = AHashMap::with_capacity(n);

        // We need to iterate all blocks. Use the rpo for a stable order.
        let rpo = graph.rpo();
        for &bid in &rpo {
            live_in.insert(bid, AHashSet::new());
            live_out.insert(bid, AHashSet::new());

            let bd = graph.block_defs(bid);

            // Merge this block's phi_uses into the global phi_uses map.
            for (pred, vals) in &bd.phi_uses {
                phi_uses.entry(*pred).or_default().extend(vals);
            }
            all_defs.insert(bid, bd);
        }

        // ── Step 2: worklist fixed-point in post-order ────────────────────────
        // Post-order (reverse of RPO) means successor live_in sets are usually
        // ready when we visit a block, minimising the number of re-visits.
        let mut worklist: Vec<I> = rpo.iter().rev().copied().collect();
        let mut in_wl: AHashSet<I> = worklist.iter().copied().collect();

        while let Some(bid) = worklist.pop() {
            in_wl.remove(&bid);

            // live_out[B] = ∪ live_in[S] for each successor S.
            let mut new_out = AHashSet::new();
            for &succ in graph.succs(bid) {
                if let Some(s_in) = live_in.get(&succ) {
                    new_out.extend(s_in);
                }
            }

            // Inject φ-operands from this predecessor into live_out.
            if let Some(phis) = phi_uses.get(&bid) {
                new_out.extend(phis);
            }

            // live_in[B] = use[B] ∪ (live_out[B] − def[B])
            let bd = all_defs.get(&bid).unwrap();
            let mut new_in: AHashSet<V> = bd.upward_uses.clone();

            for &v in &new_out {
                if !bd.defs.contains(&v) {
                    new_in.insert(v);
                }
            }

            let out_changed = new_out != *live_out.get(&bid).unwrap();
            let in_changed = new_in != *live_in.get(&bid).unwrap();

            if out_changed {
                *live_out.get_mut(&bid).unwrap() = new_out;
            }

            if in_changed {
                *live_in.get_mut(&bid).unwrap() = new_in;
                // Propagate change to all predecessors.
                for &pred in graph.preds(bid) {
                    if in_wl.insert(pred) {
                        worklist.push(pred);
                    }
                }
            }
        }

        Self { live_in, live_out }
    }

    #[inline]
    pub fn is_live_in(&self, block: I, val: V) -> bool {
        self.live_in.get(&block).map_or(false, |s| s.contains(&val))
    }

    #[inline]
    pub fn is_live_out(&self, block: I, val: V) -> bool {
        self.live_out
            .get(&block)
            .map_or(false, |s| s.contains(&val))
    }

    #[inline]
    pub fn is_live_through(&self, block: I, val: V) -> bool {
        self.is_live_in(block, val) || self.is_live_out(block, val)
    }

    pub fn live_in_set(&self, block: I) -> impl Iterator<Item = V> + '_ {
        self.live_in
            .get(&block)
            .into_iter()
            .flat_map(|s| s.iter().copied())
    }

    pub fn live_out_set(&self, block: I) -> impl Iterator<Item = V> + '_ {
        self.live_out
            .get(&block)
            .into_iter()
            .flat_map(|s| s.iter().copied())
    }
}

pub trait LivenessOp {
    type Func;
    type BlockId;
    type ValueId;

    /// True if `val` is live across any `Call` instruction in `block`.
    /// Used by SpillPass to decide which values need callee-saved registers.
    fn is_live_across_call(
        &self,
        func: &Self::Func,
        block: Self::BlockId,
        val: Self::ValueId,
    ) -> bool;

    /// Live interval for `val`: list of `(block, first_inst_idx, last_inst_idx)`.
    /// Used by linear-scan regalloc to build precise per-block intervals.
    fn live_range(
        &self,
        func: &Self::Func,
        val: Self::ValueId,
    ) -> Vec<(Self::BlockId, usize, usize)>;
}
