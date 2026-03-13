use std::hash::Hash;

use ahash::AHashSet;

const LOG: usize = 16; // 2^16 = 65 536 nodes max per function

/// A back-edge in the CFG: the latch block (`from`) jumps back to the loop
/// header (`to`), where `to` dominates `from`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BackEdge<I> {
    from: I,
    to: I,
}

impl<I: NodeIndex> BackEdge<I> {
    pub fn from(self) -> I {
        self.from
    }
    pub fn to(self) -> I {
        self.to
    }
}

/// The complete dominator tree for one function.
#[derive(Debug)]
pub struct DomTree<I> {
    /// idom[b] = immediate dominator of block b.
    /// `None` only for the entry block (BB_ENTRY).
    idom: Vec<Option<I>>,

    /// children[b] = direct children of b in the dom tree
    /// (blocks whose idom is b).
    children: Vec<Vec<I>>,

    /// depth[b] = distance from the entry in the dom tree.
    /// entry.depth == 0, idom(entry).children.depth == 1, ...
    depth: Vec<u32>,

    /// Dominance frontier sets.
    /// frontier[b] = DF(b) as described above.
    frontier: Vec<AHashSet<I>>,

    /// All back-edges in the CFG (to dom from).
    back_edges: Vec<BackEdge<I>>,

    /// Total number of blocks — used for bounds checks.
    n_blocks: usize,

    /// Binary lifting table.
    /// anc[k][b.index()] = 2^k-th ancestor of b.
    /// anc[0][b] = idom[b] (or b itself for the entry sentinel).
    anc: Vec<Vec<u32>>,
}

impl<I: NodeIndex> DomTree<I> {
    /// Full construction using Semi-NCA.
    ///
    /// Semi-NCA overview
    /// -----------------
    /// 1. DFS to produce a spanning tree, pre-order numbering, and parent[].
    /// 2. For each node b in *reverse* pre-order, compute its semi-dominator:
    ///      sdno[b] = min pre-order over all predecessors p of:
    ///        - pre[p]           if p is a tree-ancestor of b (pre[p] < pre[b])
    ///        - sdno[eval(p)]    otherwise (compress the path to find the
    ///                            node with the smallest sdno reachable from p
    ///                            without passing through any tree-ancestor of b)
    /// 3. NCA step: walk up the spanning tree from b's parent until reaching
    ///    the node at depth sdno[b] -- that node is idom[b].
    ///
    /// Path compression in step 2 uses path-halving, giving O(log n) amortised
    /// per eval call.
    pub fn compute<G: Cfg<Node = I>>(graph: &G) -> Self {
        let n = graph.node_count();
        let mut res = Self::empty(n);
        res.full_build(graph);
        res
    }

    fn empty(n: usize) -> Self {
        Self {
            idom: vec![None; n],
            children: vec![Vec::new(); n],
            depth: vec![0; n],
            frontier: (0..n).map(|_| AHashSet::new()).collect(),
            back_edges: Vec::new(),
            anc: Vec::new(),
            n_blocks: n,
        }
    }

    fn full_build<G: Cfg<Node = I>>(&mut self, graph: &G) {
        let n = self.n_blocks;
        if n == 0 {
            return;
        }

        // Step 1: DFS spanning tree
        // pre[b]   = DFS pre-order index of block b
        // parent[b]= index of DFS tree parent of b  (MAX = no parent / entry)
        // order[i] = which block has pre-order index i
        let mut pre = vec![usize::MAX; n];
        let mut parent = vec![usize::MAX; n]; // indexed by block index
        let mut order = Vec::with_capacity(n);

        {
            let mut stack = vec![(I::entry(), usize::MAX)];
            // timestamp
            let mut ctr = 0usize;

            while let Some((b, par)) = stack.pop() {
                let bi = b.index();
                if pre[bi] != usize::MAX {
                    continue;
                }

                pre[bi] = ctr;
                parent[bi] = par;
                order.push(b);

                ctr += 1;
                for &s in graph.succs(b).iter().rev() {
                    if pre[s.index()] == usize::MAX {
                        stack.push((s, bi));
                    }
                }
            }
        }

        let m = order.len(); // number of reachable nodes

        // Step 2: Semi-dominator computation
        // sdno[i]  = semi-dominator pre-order index for order[i]
        // label[i] = the node with smallest sdno reachable from order[i]
        //            under path compression
        let mut sdno: Vec<usize> = (0..m).collect();
        let mut label: Vec<usize> = (0..m).collect();

        // idom_pre[i] = pre-order index of idom(order[i])
        // We compute this in the NCA step below.
        let mut idom_pre = vec![0usize; m];

        for i in (1..m).rev() {
            let b = order[i];
            let bi = b.index();

            for &pred in graph.preds(b) {
                let pi = pred.index();
                if pre[pi] == usize::MAX {
                    continue;
                } // unreachable pred
                let pre_pi = pre[pi];

                let candidate = if pre_pi < pre[bi] {
                    // Tree-ancestor or forward edge.
                    // pre_pi -> pre_bi
                    pre_pi
                } else {
                    // Back or cross edge: compress to minimum sdno on path
                    let root = Self::eval_compress(&mut label, &mut sdno, pre_pi);
                    sdno[root]
                };

                if candidate < sdno[i] {
                    sdno[i] = candidate;
                }
            }

            // Step 3: NCA — walk up spanning tree from parent(b) to depth sdno[i].
            // The node at depth sdno[i] on that path is idom[b].
            let par_bi = parent[bi];
            if par_bi != usize::MAX {
                let mut anc = pre[par_bi]; // pre-order index of parent
                while sdno[anc] > sdno[i] {
                    let anc_node = order[anc];
                    let anc_par = parent[anc_node.index()];
                    if anc_par == usize::MAX {
                        break;
                    }
                    anc = pre[anc_par];
                }

                idom_pre[i] = anc;
            }
        }

        // Convert pre-order idoms to NodeIndex idoms.
        for b_idx in 0..n {
            let pre_b = pre[b_idx];
            if pre_b == usize::MAX {
                continue;
            } // unreachable
            if pre_b == 0 {
                self.idom[b_idx] = None; // entry
                continue;
            }
            self.idom[b_idx] = Some(order[idom_pre[pre_b]]);
        }

        self.rebuild_children_and_depth();
        self.rebuild_frontiers(graph);
        self.rebuild_back_edges(graph);
        self.rebuild_anc();
    }

    /// Path-halving eval.
    /// Returns the pre-order index of the root of the compressed path from `v`.
    fn eval_compress(
        label: &mut [usize],
        sdno: &mut [usize],
        v_pre: usize, // pre-order index of v
    ) -> usize {
        // We need block index to look up parent, and pre-order index for sdno.
        // The mapping is: order[pre_idx] -> block index; but we don't have order
        // here. Use the fact that label[] and sdno[] are indexed by pre-order.
        //
        // This simplified version works on pre-order indices directly.
        let mut v = v_pre;
        while label[v] != v && sdno[label[v]] < sdno[v] {
            // Path halving: skip every other link.
            if label[label[v]] != label[v] {
                label[v] = label[label[v]];
            }
            v = label[v];
        }
        v
    }
}

// =============================================================================
// MARK: Incremental API
// =============================================================================

impl<I: NodeIndex> DomTree<I> {
    /// Reserve a slot for a newly allocated node.
    ///
    /// Call this before any `edge_inserted` call that references `node`.
    /// The node sits at depth 0 with idom = None until an incoming edge exists.
    pub fn node_added(&mut self, node: I) {
        let needed = node.index() + 1;
        if needed > self.n_blocks {
            self.idom.resize(needed, None);
            self.children.resize_with(needed, Vec::new);
            self.depth.resize(needed, 0);
            self.frontier.resize_with(needed, AHashSet::new);
            for row in &mut self.anc {
                row.resize(needed, u32::MAX);
            }
            self.n_blocks = needed;
        }
    }

    /// Notify the dom tree that edge (`from` -> `to`) was added to the graph.
    ///
    /// Insertion can only raise idoms (move them closer to the entry).
    /// Cost is O(k log n) where k = size of the affected subtree, plus
    /// O(n log n) to rebuild the lifting table.  Batch multiple insertions
    /// and call `rebuild_anc` once afterwards for bulk updates.
    pub fn edge_inserted<G: Cfg<Node = I>>(&mut self, graph: &G, from: I, to: I) {
        // If `to` has no idom yet this is its first incoming edge.
        if self.idom[to.index()].is_none() && to != I::entry() {
            self.set_idom(to, Some(from));
            self.rebuild_frontiers(graph);
            self.rebuild_back_edges(graph);
            self.rebuild_anc();
            return;
        }

        let cur_idom = match self.idom[to.index()] {
            Some(d) => d,
            None => return, // `to` is entry
        };

        // If `from` is already dominated by idom(to), the new edge adds
        // no new paths that could shorten any idom.
        if self.dominates(cur_idom, from) {
            if self.dominates(to, from) {
                self.back_edges.push(BackEdge { from, to });
            }
            return;
        }

        // New idom candidate for `to` = NCA(from, current idom(to)).
        let nca = self.lca(from, cur_idom);
        if nca == cur_idom {
            return;
        }

        // Update idom(to) and propagate through its subtree.
        self.set_idom(to, Some(nca));

        let mut worklist: Vec<I> = self.children[to.index()].clone();
        while let Some(w) = worklist.pop() {
            let new_idom = self.recompute_idom(graph, w);
            if new_idom != self.idom[w.index()] {
                let old_children = self.children[w.index()].clone();
                self.set_idom(w, new_idom);
                worklist.extend_from_slice(&old_children);
            }
        }

        self.rebuild_frontiers(graph);
        self.rebuild_back_edges(graph);
        self.rebuild_anc();
    }

    /// Notify the dom tree that edge (`from` -> `to`) was removed from the graph.
    ///
    /// Removal can only lower idoms (move them further from the entry).
    /// Back-edge removal is O(1). idom-edge removal re-derives the affected
    /// subtree and is O(n log n) worst case.
    pub fn edge_removed<G: Cfg<Node = I>>(&mut self, graph: &G, from: I, to: I) {
        // Removing a back-edge never touches the dom tree for reducible CFGs.
        if self.is_back_edge(from, to) {
            self.back_edges.retain(|e| !(e.from == from && e.to == to));
            return;
        }

        // Recompute idom(to) without the removed edge.
        let new_idom_to = self.recompute_idom(graph, to);
        if new_idom_to == self.idom[to.index()] {
            return;
        }

        // Collect old dominated subtree *before* we mutate idom[].
        let affected = self.dominated_set(to);

        // Clear all idoms in the affected set so recompute_idom starts clean.
        for &node in &affected {
            // Detach from current parent in children list.
            if let Some(old_par) = self.idom[node.index()] {
                self.children[old_par.index()].retain(|&c| c != node);
            }
            self.idom[node.index()] = None;
        }

        // Re-derive idoms from the top of the affected set downward.
        // `affected` is in pre-order so parents are processed before children.
        self.set_idom(to, new_idom_to);
        for &node in affected.iter().skip(1) {
            let new_idom = self.recompute_idom(graph, node);
            self.set_idom(node, new_idom);
        }

        self.rebuild_frontiers(graph);
        self.rebuild_back_edges(graph);
        self.rebuild_anc();
    }

    // Rebuild the binary lifting table after batched structural changes.
    ///
    /// Called automatically by `edge_inserted` / `edge_removed`.
    /// Call manually if you've done many raw `set_idom` mutations.
    pub fn rebuild_anc(&mut self) {
        let n = self.n_blocks;
        let log = ((usize::BITS - n.leading_zeros()) as usize + 1).min(LOG);
        self.anc = vec![vec![0u32; n]; log];

        // Level 0: direct parent; entry is its own sentinel.
        for b in 0..n {
            self.anc[0][b] = match self.idom[b] {
                Some(p) => p.index() as u32,
                None => b as u32,
            };
        }
        // Level k: two hops of level k-1.
        for k in 1..log {
            for b in 0..n {
                let mid = self.anc[k - 1][b] as usize;
                self.anc[k][b] = self.anc[k - 1][mid];
            }
        }
    }
}

// =============================================================================
// MARK: Queries
// =============================================================================

impl<I: NodeIndex> DomTree<I> {
    #[inline]
    pub fn idom(&self, b: I) -> Option<I> {
        self.idom[b.index()]
    }
    #[inline]
    pub fn children(&self, b: I) -> &[I] {
        &self.children[b.index()]
    }
    #[inline]
    pub fn depth(&self, b: I) -> u32 {
        self.depth[b.index()]
    }
    #[inline]
    pub fn frontier(&self, b: I) -> &AHashSet<I> {
        &self.frontier[b.index()]
    }
    #[inline]
    pub fn back_edges(&self) -> &[BackEdge<I>] {
        &self.back_edges
    }

    pub fn is_back_edge(&self, from: I, to: I) -> bool {
        self.back_edges.iter().any(|e| e.from == from && e.to == to)
    }

    /// True if `dom` dominates `block` (including dom == block).
    pub fn dominates(&self, dom: I, mut block: I) -> bool {
        let dd = self.depth[dom.index()];
        loop {
            if block == dom {
                return true;
            }
            if self.depth[block.index()] <= dd {
                return false;
            }
            match self.idom[block.index()] {
                Some(p) => block = p,
                None => return false,
            }
        }
    }

    #[inline]
    pub fn strictly_dominates(&self, dom: I, block: I) -> bool {
        dom != block && self.dominates(dom, block)
    }

    /// O(log n) LCA via binary lifting.
    ///
    /// Algorithm
    /// ---------
    /// 1. Lift the deeper node until both are at the same depth.
    /// 2. If equal, that is the LCA.
    /// 3. Simultaneously lift both by decreasing powers of 2, skipping any
    ///    jump where anc[k][a] == anc[k][b] (would overshoot).
    ///    After the loop both nodes sit one step below the LCA.
    pub fn lca(&self, a: I, b: I) -> I {
        let (mut a, mut b) = self.equalize_depth(a, b);
        if a == b {
            return a;
        }

        for k in (0..self.anc.len()).rev() {
            let pa = self.anc[k][a.index()];
            let pb = self.anc[k][b.index()];
            if pa != pb {
                a = I::from_index(pa as usize);
                b = I::from_index(pb as usize);
            }
        }
        // Both are now direct children of the LCA.
        I::from_index(self.anc[0][a.index()] as usize)
    }

    /// Lift `b` by exactly `steps` hops up the dom tree.
    /// Decomposes `steps` in binary — O(log steps).
    pub fn lift_by(&self, mut b: I, mut steps: u32) -> I {
        let mut k = 0;
        while steps > 0 && k < self.anc.len() {
            if steps & 1 == 1 {
                b = I::from_index(self.anc[k][b.index()] as usize);
            }
            steps >>= 1;
            k += 1;
        }
        b
    }

    /// Lift `b` until its depth equals `target`.
    #[inline]
    pub fn lift_to_depth(&self, b: I, target: u32) -> I {
        let d = self.depth[b.index()];
        debug_assert!(target <= d, "lift_to_depth: target {target} > depth {d}");
        self.lift_by(b, d - target)
    }

    /// Iterated dominance frontier — all phi-insertion sites for a variable
    /// defined in every block in `roots`.
    pub fn idf(&self, roots: impl IntoIterator<Item = I>) -> AHashSet<I> {
        let mut result = AHashSet::new();
        let mut worklist: Vec<I> = roots.into_iter().collect();
        while let Some(b) = worklist.pop() {
            for &y in self.frontier(b) {
                if result.insert(y) {
                    worklist.push(y);
                }
            }
        }
        result
    }

    /// All nodes dominated by `root` (inclusive), in dom-tree pre-order.
    pub fn dominated_set(&self, root: I) -> Vec<I> {
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            out.push(b);
            for &child in self.children(b).iter().rev() {
                stack.push(child);
            }
        }
        out
    }

    /// Pre-order traversal of the entire dom tree.
    pub fn preorder(&self, mut visit: impl FnMut(I)) {
        let mut stack = vec![I::entry()];
        while let Some(b) = stack.pop() {
            visit(b);
            for &child in self.children(b).iter().rev() {
                stack.push(child);
            }
        }
    }
}

// =============================================================================
// MARK: Internal helpers
// =============================================================================

impl<I: NodeIndex> DomTree<I> {
    /// Recompute idom(w) as NCA over all predecessors that have a defined idom.
    fn recompute_idom<G: Cfg<Node = I>>(&self, graph: &G, w: I) -> Option<I> {
        let mut candidate: Option<I> = None;
        for &pred in graph.preds(w) {
            let has_idom = self.idom[pred.index()].is_some() || pred == I::entry();
            if !has_idom {
                continue;
            }
            candidate = Some(match candidate {
                None => pred,
                Some(c) => self.lca(c, pred),
            });
        }
        candidate
    }

    /// Set idom[node] = new, updating children lists and depths.
    fn set_idom(&mut self, node: I, new: Option<I>) {
        let old = self.idom[node.index()];

        if let Some(old_par) = old {
            self.children[old_par.index()].retain(|&c| c != node);
        }
        self.idom[node.index()] = new;
        if let Some(new_par) = new {
            if !self.children[new_par.index()].contains(&node) {
                self.children[new_par.index()].push(node);
            }
        }
        self.recompute_depth_subtree(node);
    }

    fn recompute_depth_subtree(&mut self, root: I) {
        let root_depth = match self.idom[root.index()] {
            Some(p) => self.depth[p.index()] + 1,
            None => 0,
        };
        let mut stack = vec![(root, root_depth)];
        while let Some((b, d)) = stack.pop() {
            self.depth[b.index()] = d;
            for &child in self.children[b.index()].clone().iter() {
                stack.push((child, d + 1));
            }
        }
    }

    fn rebuild_children_and_depth(&mut self) {
        for v in &mut self.children {
            v.clear();
        }
        for b in 0..self.n_blocks {
            if let Some(dom) = self.idom[b] {
                self.children[dom.index()].push(I::from_index(b));
            }
        }
        let mut stack = vec![(I::entry(), 0u32)];
        while let Some((b, d)) = stack.pop() {
            self.depth[b.index()] = d;
            for &child in self.children[b.index()].clone().iter() {
                stack.push((child, d + 1));
            }
        }
    }

    fn rebuild_frontiers<G: Cfg<Node = I>>(&mut self, graph: &G) {
        for f in &mut self.frontier {
            f.clear();
        }
        for b in 0..self.n_blocks {
            let y = I::from_index(b);
            if graph.preds(y).len() < 2 {
                continue;
            }
            let idom_y = match self.idom[b] {
                Some(d) => d,
                None => continue,
            };
            for &pred in graph.preds(y) {
                let mut runner = pred;
                while runner != idom_y {
                    self.frontier[runner.index()].insert(y);
                    match self.idom[runner.index()] {
                        Some(p) => runner = p,
                        None => break,
                    }
                }
            }
        }
    }

    fn rebuild_back_edges<G: Cfg<Node = I>>(&mut self, graph: &G) {
        self.back_edges.clear();
        for b in 0..self.n_blocks {
            let from = I::from_index(b);
            for &to in graph.succs(from) {
                if self.dominates(to, from) {
                    self.back_edges.push(BackEdge { from, to });
                }
            }
        }
    }

    fn equalize_depth(&self, a: I, b: I) -> (I, I) {
        let da = self.depth[a.index()];
        let db = self.depth[b.index()];
        match da.cmp(&db) {
            std::cmp::Ordering::Greater => (self.lift_by(a, da - db), b),
            std::cmp::Ordering::Less => (a, self.lift_by(b, db - da)),
            std::cmp::Ordering::Equal => (a, b),
        }
    }
}

// =============================================================================
// MARK: Display
// =============================================================================

impl<I: NodeIndex + std::fmt::Display> std::fmt::Display for DomTree<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "DomTree ({} nodes):", self.n_blocks)?;
        self.preorder(|b| {
            let d = self.depth(b);
            let indent = "  ".repeat(d as usize);
            let idom_str = match self.idom(b) {
                Some(p) => format!("idom={p}"),
                None => "root".into(),
            };
            let _ = writeln!(f, "{indent}{b}  [{idom_str}, depth={d}]");
        });
        if !self.back_edges.is_empty() {
            writeln!(f, "Back-edges:")?;
            for e in &self.back_edges {
                writeln!(f, "  {} -> {}", e.from, e.to)?;
            }
        }
        Ok(())
    }
}

// =============================================================================
// MARK: Traits querying the IR
// =============================================================================

pub trait NodeIndex: Copy + Clone + Eq + PartialEq + Hash + std::fmt::Debug {
    /// The entry node (root of the dominator tree).
    fn entry() -> Self;

    /// Dense index into the node array. Must be in [0, n_blocks).
    fn index(self) -> usize;

    /// Reconstruct from a dense index.
    fn from_index(i: usize) -> Self;
}

/// The dominator tree algorithm only needs to read predecessor and successor
/// lists, the total node count, and to iterate nodes in RPO.
pub trait Cfg {
    type Node: NodeIndex;

    fn node_count(&self) -> usize;

    /// Predecessor nodes of `b`.
    fn preds(&self, b: Self::Node) -> &[Self::Node];

    /// Successor nodes of `b`.
    fn succs(&self, b: Self::Node) -> &[Self::Node];

    /// Nodes in reverse post-order, entry first.
    /// The implementation may compute this however it likes.
    fn rpo(&self) -> Vec<Self::Node>;
}
