//! Dominators.
//!
//! - [`DomTree`]: the dominator tree of a graph, built with Semi-NCA in near-linear time. Queries
//!   are O(1) (`dominates`) or O(log n) (`lca`, level ancestors).
//! - [`KeyedDomTree`]: the same for graphs whose nodes are arbitrary keys (an IR's block ids).
//!   Give it the entry and a successor callback; it discovers the graph itself.
//! - [`DenseCfg`]: a compact graph (CSR successors and predecessors) for the cases that already
//!   have edge lists.
//! - [`DomFrontiers`]: dominance frontiers and iterated frontiers, computed on request, because
//!   most users of a dominator tree never need them.
//!
//! # Layout
//!
//! Everything is a dense `u32` array indexed by node: no `Vec` or hash set per node. A numbering
//! of the tree in pre-order gives each node an interval `[tin, last]` covering its subtree, which
//! is what makes `dominates(a, b)` two integer compares. Nodes that cannot be reached from the
//! entry are in no interval, and are dominated by nothing and dominate nothing.

use std::hash::Hash;

use ahash::AHashMap;

const NONE: u32 = u32::MAX;

// =============================================================================
// MARK: Graph traits
// =============================================================================

pub trait NodeIndex: Copy + Clone + Eq + PartialEq + Hash + std::fmt::Debug {
    /// The entry node (root of the dominator tree).
    fn entry() -> Self;

    /// Dense index into the node array. Must be in `[0, node_count)`.
    fn index(self) -> usize;

    /// Reconstruct from a dense index.
    fn from_index(i: usize) -> Self;
}

/// What the algorithms read of a graph.
pub trait Cfg {
    type Node: NodeIndex;

    fn node_count(&self) -> usize;

    /// The entry node. Defaults to `Node::entry()`; a graph whose entry is not a fixed index
    /// overrides it.
    fn entry(&self) -> Self::Node {
        Self::Node::entry()
    }

    /// Predecessor nodes of `b`.
    fn preds(&self, b: Self::Node) -> &[Self::Node];

    /// Successor nodes of `b`.
    fn succs(&self, b: Self::Node) -> &[Self::Node];

    /// Reachable nodes in reverse post-order, entry first.
    fn rpo(&self) -> Vec<Self::Node> {
        let n = self.node_count();
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let entry = self.entry();
        if n == 0 {
            return post;
        }
        seen[entry.index()] = true;
        let mut stack = vec![(entry, 0usize)];
        while let Some(&(v, pos)) = stack.last() {
            let succs = self.succs(v);
            if pos < succs.len() {
                stack.last_mut().expect("just peeked").1 += 1;
                let s = succs[pos];
                if !seen[s.index()] {
                    seen[s.index()] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(v);
                stack.pop();
            }
        }
        post.reverse();
        post
    }
}

/// A back-edge in the CFG: the latch block (`from`) jumps back to the loop header (`to`), where
/// `to` dominates `from`.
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

// =============================================================================
// MARK: DomTree
// =============================================================================

/// The dominator tree of one graph.
#[derive(Debug)]
pub struct DomTree<I> {
    n: usize,
    entry: u32,
    /// Immediate dominator; `NONE` for the entry and for unreachable nodes.
    idom: Vec<u32>,
    /// Distance from the entry in the tree; meaningful for reachable nodes only.
    depth: Vec<u32>,
    /// Pre-order number in the tree; `NONE` for unreachable nodes.
    tin: Vec<u32>,
    /// Pre-order number of the last node of the subtree. `a` dominates `b` iff
    /// `tin[a] <= tin[b] <= last[a]`.
    last: Vec<u32>,
    /// Reachable nodes in tree pre-order (`order[tin[v]] == v`).
    order: Vec<u32>,
    /// Children, CSR: `child_list[child_start[v]..child_start[v + 1]]`, in node-index order.
    child_start: Vec<u32>,
    child_list: Vec<u32>,
    /// Skew-binary jump pointers: a level-ancestor and LCA structure that costs one `u32` per
    /// node and answers in O(log n).
    jump: Vec<u32>,
    back_edges: Vec<BackEdge<I>>,
}

impl<I: NodeIndex> DomTree<I> {
    /// Builds the tree with Semi-NCA (Georgiadis): a DFS numbering, semidominators by path
    /// compression over the DFS forest, then immediate dominators by walking up from each node's
    /// parent. Near-linear, with no recursion.
    pub fn compute<G: Cfg<Node = I>>(graph: &G) -> Self {
        let n = graph.node_count();
        let mut tree = DomTree {
            n,
            entry: 0,
            idom: vec![NONE; n],
            depth: vec![0; n],
            tin: vec![NONE; n],
            last: vec![NONE; n],
            order: Vec::new(),
            child_start: vec![0; n + 1],
            child_list: Vec::new(),
            jump: vec![0; n],
            back_edges: Vec::new(),
        };
        if n == 0 {
            return tree;
        }
        tree.entry = graph.entry().index() as u32;
        tree.semi_nca(graph);
        tree.number();
        tree.find_back_edges(graph);
        tree
    }

    /// Recomputes after the graph changed. There is no incremental update: a rebuild is one
    /// linear pass, cheaper than most ways of repairing the tree, and always right.
    pub fn rebuild<G: Cfg<Node = I>>(&mut self, graph: &G) {
        *self = Self::compute(graph);
    }

    fn semi_nca<G: Cfg<Node = I>>(&mut self, graph: &G) {
        let n = self.n;
        // 1. DFS: `pre[v]` is the pre-order number, `vertex[i]` the node numbered `i`,
        //    `parent[i]` the number of the DFS parent of the node numbered `i`.
        let mut pre = vec![NONE; n];
        let mut vertex: Vec<u32> = Vec::with_capacity(n);
        let mut parent: Vec<u32> = Vec::with_capacity(n);
        let mut stack: Vec<(u32, u32)> = Vec::new();
        pre[self.entry as usize] = 0;
        vertex.push(self.entry);
        parent.push(NONE);
        stack.push((self.entry, 0));
        while let Some(&(v, pos)) = stack.last() {
            let succs = graph.succs(I::from_index(v as usize));
            if (pos as usize) < succs.len() {
                stack.last_mut().expect("just peeked").1 += 1;
                let s = succs[pos as usize].index();
                if pre[s] == NONE {
                    pre[s] = vertex.len() as u32;
                    parent.push(pre[v as usize]);
                    vertex.push(s as u32);
                    stack.push((s as u32, 0));
                }
            } else {
                stack.pop();
            }
        }
        let m = vertex.len();

        // 2. Semidominators, in reverse pre-order. `ancestor`/`label` are the path-compressed
        //    forest: nodes are linked to their DFS parent once processed.
        let mut semi: Vec<u32> = (0..m as u32).collect();
        let mut label: Vec<u32> = (0..m as u32).collect();
        let mut ancestor = vec![NONE; m];
        let mut path: Vec<u32> = Vec::new();

        let eval = |v: u32,
                    semi: &[u32],
                    label: &mut [u32],
                    ancestor: &mut [u32],
                    path: &mut Vec<u32>|
         -> u32 {
            if ancestor[v as usize] == NONE {
                return v;
            }
            // compress: walk up to the node just below the root of v's tree, then fix labels
            // from the top down
            path.clear();
            let mut x = v;
            while ancestor[ancestor[x as usize] as usize] != NONE {
                path.push(x);
                x = ancestor[x as usize];
            }
            while let Some(w) = path.pop() {
                let a = ancestor[w as usize];
                if semi[label[a as usize] as usize] < semi[label[w as usize] as usize] {
                    label[w as usize] = label[a as usize];
                }
                ancestor[w as usize] = ancestor[a as usize];
            }
            label[v as usize]
        };

        for i in (1..m).rev() {
            let v = I::from_index(vertex[i] as usize);
            for p in graph.preds(v) {
                let pj = pre[p.index()];
                if pj == NONE {
                    continue; // unreachable predecessor
                }
                let u = eval(pj, &semi, &mut label, &mut ancestor, &mut path);
                if semi[u as usize] < semi[i] {
                    semi[i] = semi[u as usize];
                }
            }
            ancestor[i] = parent[i];
        }

        // 3. Immediate dominators: start at the DFS parent and walk up the already final
        //    dominators until at or above the semidominator.
        let mut idom_pre: Vec<u32> = parent;
        for i in 1..m {
            let mut d = idom_pre[i];
            while d > semi[i] {
                d = idom_pre[d as usize];
            }
            idom_pre[i] = d;
        }
        for i in 1..m {
            self.idom[vertex[i] as usize] = vertex[idom_pre[i] as usize];
        }
    }

    /// Children lists, the pre-order numbering with subtree intervals, depths, jump pointers.
    fn number(&mut self) {
        let n = self.n;
        // children (CSR), in node-index order so the result does not depend on edge order
        let mut count = vec![0u32; n + 1];
        for v in 0..n {
            if self.idom[v] != NONE {
                count[self.idom[v] as usize + 1] += 1;
            }
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        self.child_start = count.clone();
        self.child_list = vec![0; self.child_start[n] as usize];
        let mut fill = count;
        for v in 0..n {
            let p = self.idom[v];
            if p != NONE {
                self.child_list[fill[p as usize] as usize] = v as u32;
                fill[p as usize] += 1;
            }
        }

        // pre-order over the tree
        self.order.clear();
        let mut stack = vec![self.entry];
        while let Some(v) = stack.pop() {
            self.tin[v as usize] = self.order.len() as u32;
            self.order.push(v);
            let (s, e) = (
                self.child_start[v as usize] as usize,
                self.child_start[v as usize + 1] as usize,
            );
            for &c in self.child_list[s..e].iter().rev() {
                stack.push(c);
            }
        }

        // subtree sizes -> interval ends; depths and jump pointers (parents come first)
        let mut size = vec![1u32; self.order.len()];
        for k in (1..self.order.len()).rev() {
            let v = self.order[k] as usize;
            let p = self.idom[v] as usize;
            size[self.tin[p] as usize] += size[k];
        }
        for k in 0..self.order.len() {
            let v = self.order[k] as usize;
            self.last[v] = k as u32 + size[k] - 1;
            if k == 0 {
                self.depth[v] = 0;
                self.jump[v] = v as u32;
                continue;
            }
            let p = self.idom[v] as usize;
            self.depth[v] = self.depth[p] + 1;
            let jp = self.jump[p] as usize;
            let jjp = self.jump[jp] as usize;
            self.jump[v] = if self.depth[p] - self.depth[jp] == self.depth[jp] - self.depth[jjp] {
                jjp as u32
            } else {
                p as u32
            };
        }
    }

    fn find_back_edges<G: Cfg<Node = I>>(&mut self, graph: &G) {
        self.back_edges.clear();
        for &u in &self.order {
            let from = I::from_index(u as usize);
            for &to in graph.succs(from) {
                if self.dom(to.index(), u as usize) {
                    self.back_edges.push(BackEdge { from, to });
                }
            }
        }
    }

    #[inline]
    fn dom(&self, a: usize, b: usize) -> bool {
        let (ta, tb) = (self.tin[a], self.tin[b]);
        ta != NONE && tb != NONE && ta <= tb && tb <= self.last[a]
    }
}

// =============================================================================
// MARK: Queries
// =============================================================================

impl<I: NodeIndex> DomTree<I> {
    /// Number of nodes in the graph (reachable or not).
    pub fn node_count(&self) -> usize {
        self.n
    }

    /// Whether `b` can be reached from the entry. Only reachable nodes are in the tree.
    #[inline]
    pub fn is_reachable(&self, b: I) -> bool {
        self.tin[b.index()] != NONE
    }

    /// The reachable nodes, in tree pre-order (a dominator before everything it dominates).
    pub fn reachable(&self) -> impl ExactSizeIterator<Item = I> + '_ {
        self.order.iter().map(|&v| I::from_index(v as usize))
    }

    #[inline]
    pub fn idom(&self, b: I) -> Option<I> {
        match self.idom[b.index()] {
            NONE => None,
            p => Some(I::from_index(p as usize)),
        }
    }

    pub fn children(&self, b: I) -> impl ExactSizeIterator<Item = I> + '_ {
        let (s, e) = (
            self.child_start[b.index()] as usize,
            self.child_start[b.index() + 1] as usize,
        );
        self.child_list[s..e]
            .iter()
            .map(|&c| I::from_index(c as usize))
    }

    /// Distance from the entry in the tree (0 for the entry and for unreachable nodes).
    #[inline]
    pub fn depth(&self, b: I) -> u32 {
        self.depth[b.index()]
    }

    #[inline]
    pub fn back_edges(&self) -> &[BackEdge<I>] {
        &self.back_edges
    }

    pub fn is_back_edge(&self, from: I, to: I) -> bool {
        self.back_edges.iter().any(|e| e.from == from && e.to == to)
    }

    /// True if `dom` dominates `block` (a reachable block dominates itself). O(1). An unreachable
    /// block dominates nothing and is dominated by nothing.
    #[inline]
    pub fn dominates(&self, dom: I, block: I) -> bool {
        self.dom(dom.index(), block.index())
    }

    #[inline]
    pub fn strictly_dominates(&self, dom: I, block: I) -> bool {
        dom != block && self.dom(dom.index(), block.index())
    }

    /// The nearest block that dominates both, or `None` if either is unreachable. O(log n).
    pub fn lca(&self, a: I, b: I) -> Option<I> {
        let (ai, bi) = (a.index(), b.index());
        if self.tin[ai] == NONE || self.tin[bi] == NONE {
            return None;
        }
        if self.dom(ai, bi) {
            return Some(a);
        }
        if self.dom(bi, ai) {
            return Some(b);
        }
        // The predicate "dominates b" is monotone going up from a, so a jump that lands below the
        // answer is safe and one that overshoots is not taken.
        let mut x = ai;
        while !self.dom(x, bi) {
            let j = self.jump[x] as usize;
            x = if self.dom(j, bi) {
                self.idom[x] as usize
            } else {
                j
            };
        }
        Some(I::from_index(x))
    }

    /// The ancestor of `b` that is `steps` levels up (the entry if there are fewer). O(log n).
    pub fn lift_by(&self, b: I, steps: u32) -> I {
        let target = self.depth[b.index()].saturating_sub(steps);
        self.lift_to_depth(b, target)
    }

    /// The ancestor of `b` at depth `target` (`b` itself if it is not deeper).
    pub fn lift_to_depth(&self, b: I, target: u32) -> I {
        let mut x = b.index();
        if self.tin[x] == NONE {
            return b;
        }
        while self.depth[x] > target {
            let j = self.jump[x] as usize;
            x = if self.depth[j] >= target {
                j
            } else {
                self.idom[x] as usize
            };
        }
        I::from_index(x)
    }

    /// All nodes dominated by `root` (inclusive), in tree pre-order. A slice of the numbering, so
    /// O(k) with no traversal.
    pub fn dominated_set(&self, root: I) -> Vec<I> {
        let r = root.index();
        if self.tin[r] == NONE {
            return Vec::new();
        }
        self.order[self.tin[r] as usize..=self.last[r] as usize]
            .iter()
            .map(|&v| I::from_index(v as usize))
            .collect()
    }

    /// Pre-order traversal of the whole tree.
    pub fn preorder(&self, mut visit: impl FnMut(I)) {
        for &v in &self.order {
            visit(I::from_index(v as usize));
        }
    }
}

// =============================================================================
// MARK: Dominance frontiers
// =============================================================================

/// Dominance frontiers of every node, in one flat array. Compute them when a pass needs them
/// (SSA construction); a verifier or a hoisting pass never does.
#[derive(Debug)]
pub struct DomFrontiers<I> {
    start: Vec<u32>,
    list: Vec<u32>,
    _node: std::marker::PhantomData<I>,
}

impl<I: NodeIndex> DomFrontiers<I> {
    /// `DF(x)` = blocks `y` such that `x` dominates a predecessor of `y` but does not strictly
    /// dominate `y` (Cytron et al.: walk up from each predecessor of a join to its idom).
    pub fn compute<G: Cfg<Node = I>>(tree: &DomTree<I>, graph: &G) -> Self {
        let n = tree.n;
        let walk = |emit: &mut dyn FnMut(usize, u32)| {
            // a runner's list gets the same join from several predecessors: joins are visited
            // one at a time, so remembering the last join added to each runner removes them
            let mut seen_join = vec![NONE; n];
            for &y in &tree.order {
                let yi = I::from_index(y as usize);
                let preds = graph.preds(yi);
                // the entry counts as a join when something branches back to it
                if preds.is_empty() || (preds.len() < 2 && y != tree.entry) {
                    continue;
                }
                let stop = tree.idom[y as usize];
                for &p in preds {
                    if tree.tin[p.index()] == NONE {
                        continue;
                    }
                    let mut runner = p.index() as u32;
                    while runner != stop {
                        if seen_join[runner as usize] != y {
                            seen_join[runner as usize] = y;
                            emit(runner as usize, y);
                        }
                        runner = tree.idom[runner as usize];
                        if runner == NONE {
                            break;
                        }
                    }
                }
            }
        };
        let mut start = vec![0u32; n + 1];
        walk(&mut |r, _| start[r + 1] += 1);
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut list = vec![0u32; start[n] as usize];
        let mut fill = start.clone();
        walk(&mut |r, y| {
            list[fill[r] as usize] = y;
            fill[r] += 1;
        });
        DomFrontiers {
            start,
            list,
            _node: std::marker::PhantomData,
        }
    }

    pub fn frontier(&self, b: I) -> impl ExactSizeIterator<Item = I> + '_ {
        let (s, e) = (
            self.start[b.index()] as usize,
            self.start[b.index() + 1] as usize,
        );
        self.list[s..e].iter().map(|&y| I::from_index(y as usize))
    }

    /// Iterated dominance frontier: every block that needs a phi for a variable defined in
    /// `roots`. In discovery order, each once.
    pub fn idf(&self, roots: impl IntoIterator<Item = I>) -> Vec<I> {
        let mut seen = vec![false; self.start.len() - 1];
        let mut out = Vec::new();
        let mut work: Vec<I> = roots.into_iter().collect();
        while let Some(b) = work.pop() {
            for y in self.frontier(b) {
                if !seen[y.index()] {
                    seen[y.index()] = true;
                    out.push(y);
                    work.push(y);
                }
            }
        }
        out
    }
}

// =============================================================================
// MARK: Dense graphs
// =============================================================================

/// A node of a [`DenseCfg`]: a position `0..n`, the entry is 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Local(pub u32);

impl NodeIndex for Local {
    fn entry() -> Self {
        Local(0)
    }
    fn index(self) -> usize {
        self.0 as usize
    }
    fn from_index(i: usize) -> Self {
        Local(i as u32)
    }
}

/// A graph from an edge list, stored as two CSR arrays (successors, predecessors): two
/// allocations however many nodes. Node 0 is the entry.
#[derive(Debug, Clone)]
pub struct DenseCfg {
    n: usize,
    succ_start: Vec<u32>,
    succs: Vec<Local>,
    pred_start: Vec<u32>,
    preds: Vec<Local>,
}

impl DenseCfg {
    /// `edges` are `(from, to)`; parallel edges and self loops are fine. Order within a node's
    /// lists follows the order of `edges`.
    pub fn from_edges(n: usize, edges: &[(u32, u32)]) -> Self {
        let csr = |key: fn(&(u32, u32)) -> u32, val: fn(&(u32, u32)) -> u32| {
            let mut start = vec![0u32; n + 1];
            for e in edges {
                start[key(e) as usize + 1] += 1;
            }
            for i in 0..n {
                start[i + 1] += start[i];
            }
            let mut fill = start.clone();
            let mut list = vec![Local(0); edges.len()];
            for e in edges {
                list[fill[key(e) as usize] as usize] = Local(val(e));
                fill[key(e) as usize] += 1;
            }
            (start, list)
        };
        let (succ_start, succs) = csr(|e| e.0, |e| e.1);
        let (pred_start, preds) = csr(|e| e.1, |e| e.0);
        DenseCfg {
            n,
            succ_start,
            succs,
            pred_start,
            preds,
        }
    }
}

impl Cfg for DenseCfg {
    type Node = Local;

    fn node_count(&self) -> usize {
        self.n
    }

    fn preds(&self, b: Local) -> &[Local] {
        &self.preds[self.pred_start[b.index()] as usize..self.pred_start[b.index() + 1] as usize]
    }

    fn succs(&self, b: Local) -> &[Local] {
        &self.succs[self.succ_start[b.index()] as usize..self.succ_start[b.index() + 1] as usize]
    }
}

// =============================================================================
// MARK: Keyed trees
// =============================================================================

/// A dominator tree over any hashable key: the integration point for an IR whose blocks are ids
/// in a shared arena (so not `0..n` per region).
///
/// ```ignore
/// let tree = KeyedDomTree::build(region_entry, |block, out| out.extend(successors_of(block)));
/// tree.dominates(a, b)
/// ```
///
/// Only blocks reachable from the entry are in the tree; for any other key every query answers
/// "no" (`dominates` false, `idom` `None`). Local numbering is discovery order, so results do not
/// depend on hashing.
#[derive(Debug)]
pub struct KeyedDomTree<K> {
    keys: Vec<K>,
    index: AHashMap<K, u32>,
    tree: DomTree<Local>,
}

impl<K: Copy + Eq + Hash> KeyedDomTree<K> {
    /// Discovers the graph from `entry` by calling `successors(node, &mut out)` once per node,
    /// then builds the tree. `out` is cleared before each call and reused, so the callback does
    /// not allocate.
    pub fn build(entry: K, mut successors: impl FnMut(K, &mut Vec<K>)) -> Self {
        let mut keys = vec![entry];
        let mut index: AHashMap<K, u32> = AHashMap::new();
        index.insert(entry, 0);
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut out: Vec<K> = Vec::new();
        let mut at = 0;
        while at < keys.len() {
            let from = keys[at];
            out.clear();
            successors(from, &mut out);
            for &to in &out {
                let next = keys.len() as u32;
                let id = *index.entry(to).or_insert_with(|| {
                    keys.push(to);
                    next
                });
                edges.push((at as u32, id));
            }
            at += 1;
        }
        let graph = DenseCfg::from_edges(keys.len(), &edges);
        let tree = DomTree::compute(&graph);
        KeyedDomTree { keys, index, tree }
    }

    fn local(&self, k: K) -> Option<Local> {
        self.index.get(&k).map(|&i| Local(i))
    }

    fn key(&self, l: Local) -> K {
        self.keys[l.index()]
    }

    /// In the tree (reachable from the entry).
    pub fn contains(&self, k: K) -> bool {
        self.local(k).is_some()
    }

    pub fn entry(&self) -> K {
        self.keys[0]
    }

    /// `a` dominates `b` (a block dominates itself, if it is in the tree).
    pub fn dominates(&self, a: K, b: K) -> bool {
        match (self.local(a), self.local(b)) {
            (Some(a), Some(b)) => self.tree.dominates(a, b),
            _ => false,
        }
    }

    pub fn strictly_dominates(&self, a: K, b: K) -> bool {
        a != b && self.dominates(a, b)
    }

    pub fn idom(&self, k: K) -> Option<K> {
        self.tree.idom(self.local(k)?).map(|l| self.key(l))
    }

    pub fn depth(&self, k: K) -> Option<u32> {
        self.local(k).map(|l| self.tree.depth(l))
    }

    pub fn lca(&self, a: K, b: K) -> Option<K> {
        self.tree
            .lca(self.local(a)?, self.local(b)?)
            .map(|l| self.key(l))
    }

    pub fn children(&self, k: K) -> impl Iterator<Item = K> + '_ {
        self.local(k)
            .into_iter()
            .flat_map(move |l| self.tree.children(l))
            .map(|l| self.key(l))
    }

    /// The blocks in the tree, dominators first.
    pub fn preorder(&self) -> impl Iterator<Item = K> + '_ {
        self.tree.reachable().map(|l| self.key(l))
    }

    /// `(latch, header)` pairs.
    pub fn back_edges(&self) -> impl Iterator<Item = (K, K)> + '_ {
        self.tree
            .back_edges()
            .iter()
            .map(|e| (self.key(e.from()), self.key(e.to())))
    }

    /// The underlying tree and the numbering, for [`DomFrontiers`] and loop analysis.
    pub fn dense(&self) -> &DomTree<Local> {
        &self.tree
    }

    pub fn to_local(&self, k: K) -> Option<Local> {
        self.local(k)
    }

    pub fn from_local(&self, l: Local) -> K {
        self.key(l)
    }
}

// =============================================================================
// MARK: Display
// =============================================================================

impl<I: NodeIndex + std::fmt::Display> std::fmt::Display for DomTree<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "DomTree ({} nodes, {} reachable):",
            self.n,
            self.order.len()
        )?;
        for &v in &self.order {
            let b = I::from_index(v as usize);
            let d = self.depth(b);
            let indent = "  ".repeat(d as usize);
            let idom_str = match self.idom(b) {
                Some(p) => format!("idom={p}"),
                None => "root".into(),
            };
            writeln!(f, "{indent}{b}  [{idom_str}, depth={d}]")?;
        }
        if !self.back_edges.is_empty() {
            writeln!(f, "Back-edges:")?;
            for e in &self.back_edges {
                writeln!(f, "  {} -> {}", e.from, e.to)?;
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for Local {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "n{}", self.0)
    }
}

// =============================================================================
// MARK: Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift, so the random graphs are the same on every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn random_graph(rng: &mut Rng, n: usize, extra: usize) -> Vec<(u32, u32)> {
        let mut edges = Vec::new();
        for v in 1..n {
            // mostly reachable, some not
            if rng.below(10) != 0 {
                edges.push((rng.below(v) as u32, v as u32));
            }
        }
        for _ in 0..extra {
            edges.push((rng.below(n) as u32, rng.below(n) as u32));
        }
        edges
    }

    /// The textbook definition by iterating `dom(v) = {v} ∪ ⋂ dom(pred)` to a fixed point.
    fn brute_dominators(g: &DenseCfg) -> Vec<Option<Vec<bool>>> {
        let n = g.node_count();
        let reach: Vec<bool> = {
            let mut seen = vec![false; n];
            for v in g.rpo() {
                seen[v.index()] = true;
            }
            seen
        };
        let mut dom: Vec<Option<Vec<bool>>> = (0..n)
            .map(|v| {
                if !reach[v] {
                    None
                } else if v == 0 {
                    let mut s = vec![false; n];
                    s[0] = true;
                    Some(s)
                } else {
                    Some(vec![true; n])
                }
            })
            .collect();
        loop {
            let mut changed = false;
            for v in 1..n {
                if !reach[v] {
                    continue;
                }
                let mut new = vec![true; n];
                for p in g.preds(Local(v as u32)) {
                    if let Some(dp) = &dom[p.index()] {
                        for i in 0..n {
                            new[i] &= dp[i];
                        }
                    }
                }
                new[v] = true;
                if dom[v].as_ref() != Some(&new) {
                    dom[v] = Some(new);
                    changed = true;
                }
            }
            if !changed {
                return dom;
            }
        }
    }

    #[test]
    fn matches_the_definition_on_random_graphs() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for round in 0..400 {
            let n = 1 + rng.below(40);
            let extra = rng.below(2 * n + 1);
            let g = DenseCfg::from_edges(n, &random_graph(&mut rng, n, extra));
            let tree = DomTree::compute(&g);
            let dom = brute_dominators(&g);
            for a in 0..n {
                for b in 0..n {
                    let want = dom[b].as_ref().is_some_and(|d| d[a]) && dom[a].is_some();
                    assert_eq!(
                        tree.dominates(Local(a as u32), Local(b as u32)),
                        want,
                        "round {round}: dominates({a}, {b}) in {g:?}"
                    );
                }
            }
            // immediate dominator: the strict dominator that all the others dominate
            for b in 1..n {
                let Some(d) = &dom[b] else {
                    assert_eq!(tree.idom(Local(b as u32)), None);
                    continue;
                };
                let strict: Vec<usize> = (0..n).filter(|&a| a != b && d[a]).collect();
                let want = strict
                    .iter()
                    .copied()
                    .find(|&c| strict.iter().all(|&a| dom[c].as_ref().unwrap()[a]));
                assert_eq!(
                    tree.idom(Local(b as u32)).map(|l| l.index()),
                    want,
                    "round {round}: idom({b})"
                );
            }
        }
    }

    #[test]
    fn lca_and_level_ancestors_match_walking_up() {
        let mut rng = Rng(12345);
        for _ in 0..200 {
            let n = 2 + rng.below(60);
            let extra = rng.below(n + 1);
            let g = DenseCfg::from_edges(n, &random_graph(&mut rng, n, extra));
            let t = DomTree::compute(&g);
            let ups = |mut v: Local| {
                let mut chain = vec![v];
                while let Some(p) = t.idom(v) {
                    chain.push(p);
                    v = p;
                }
                chain
            };
            for a in 0..n {
                for b in 0..n {
                    let (la, lb) = (Local(a as u32), Local(b as u32));
                    if !t.is_reachable(la) || !t.is_reachable(lb) {
                        assert_eq!(t.lca(la, lb), None);
                        continue;
                    }
                    let (ca, cb) = (ups(la), ups(lb));
                    let want = ca.iter().find(|x| cb.contains(x)).copied();
                    assert_eq!(t.lca(la, lb), want, "lca({a}, {b})");
                }
                let la = Local(a as u32);
                if t.is_reachable(la) {
                    let chain = ups(la);
                    for (steps, want) in chain.iter().enumerate() {
                        assert_eq!(t.lift_by(la, steps as u32), *want);
                    }
                }
            }
        }
    }

    #[test]
    fn frontiers_match_their_definition() {
        let mut rng = Rng(777);
        for _ in 0..200 {
            let n = 1 + rng.below(30);
            let extra = rng.below(2 * n + 1);
            let g = DenseCfg::from_edges(n, &random_graph(&mut rng, n, extra));
            let t = DomTree::compute(&g);
            let df = DomFrontiers::compute(&t, &g);
            for x in 0..n {
                let lx = Local(x as u32);
                let mut want: Vec<u32> = (0..n as u32)
                    .filter(|&y| {
                        let ly = Local(y);
                        t.is_reachable(lx)
                            && t.is_reachable(ly)
                            && !t.strictly_dominates(lx, ly)
                            && g.preds(ly)
                                .iter()
                                .any(|&p| t.is_reachable(p) && t.dominates(lx, p))
                    })
                    .collect();
                let mut got: Vec<u32> = df.frontier(lx).map(|l| l.0).collect();
                want.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, want, "DF({x}) in {g:?}");
            }
        }
    }

    #[test]
    fn a_diamond_with_a_loop() {
        //   0 -> 1 -> 2 -> 4
        //        1 -> 3 -> 4,  4 -> 1 (back edge)
        let g = DenseCfg::from_edges(5, &[(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 1)]);
        let t = DomTree::compute(&g);
        assert_eq!(t.idom(Local(4)), Some(Local(1)));
        assert_eq!(t.idom(Local(2)), Some(Local(1)));
        assert_eq!(t.back_edges().len(), 1);
        assert_eq!(
            (t.back_edges()[0].from(), t.back_edges()[0].to()),
            (Local(4), Local(1))
        );
        assert_eq!(t.dominated_set(Local(1)).len(), 4);
        let df = DomFrontiers::compute(&t, &g);
        assert_eq!(df.idf([Local(2)]).len(), 2); // 4, then 1
    }

    #[test]
    fn unreachable_nodes_are_outside_the_tree() {
        let g = DenseCfg::from_edges(4, &[(0, 1), (2, 3)]);
        let t = DomTree::compute(&g);
        assert!(!t.is_reachable(Local(2)));
        assert!(!t.dominates(Local(2), Local(3)));
        assert!(!t.dominates(Local(0), Local(3)));
        assert_eq!(t.idom(Local(3)), None);
        assert_eq!(t.reachable().count(), 2);
    }

    #[test]
    fn keyed_trees_discover_their_graph() {
        // keys are not dense: 100 -> 205 -> 7, 100 -> 7
        let succ = |k: u32, out: &mut Vec<u32>| match k {
            100 => out.extend([205, 7]),
            205 => out.push(7),
            _ => {}
        };
        let t = KeyedDomTree::build(100u32, succ);
        assert!(t.dominates(100, 7));
        assert!(!t.dominates(205, 7));
        assert_eq!(t.idom(7), Some(100));
        assert_eq!(t.lca(205, 7), Some(100));
        assert!(!t.contains(9999));
        assert!(!t.dominates(9999, 7));
        assert_eq!(t.preorder().next(), Some(100));
    }

    #[test]
    fn a_long_chain_is_fast_and_deep() {
        let n = 200_000;
        let edges: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
        let g = DenseCfg::from_edges(n, &edges);
        let t = DomTree::compute(&g);
        assert_eq!(t.depth(Local(n as u32 - 1)), n as u32 - 1);
        assert!(t.dominates(Local(10), Local(n as u32 - 1)));
        assert_eq!(t.lift_by(Local(n as u32 - 1), 199_990), Local(9));
        assert_eq!(t.lca(Local(50), Local(150_000)), Some(Local(50)));
    }
}
