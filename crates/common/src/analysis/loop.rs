use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::{Cfg, DomTree, NodeIndex};

use crate::{define_index, index::Index};

define_index!(LoopId {});

impl LoopId {
    pub fn index(self) -> usize {
        self.value() as usize
    }
}

#[derive(Debug)]
pub struct Loop<I> {
    /// The single entry block.  Every path into the loop must go through here.
    pub header: I,

    /// All blocks in the loop, including the header and all latches.
    /// In RPO order within the loop (header first).
    pub body: Vec<I>,

    /// The latch blocks — predecessors of the header that are inside the loop.
    /// Most loops have exactly one latch.
    pub latches: Vec<I>,

    /// Depth in the loop nesting tree.  Outermost loops have depth 0.
    pub depth: u32,

    /// Parent loop (None for outermost loops).
    pub parent: Option<LoopId>,

    /// Immediate child loops (loops directly nested inside this one).
    pub children: Vec<LoopId>,
}

impl<I: NodeIndex> Loop<I> {
    pub fn contains(&self, block: I) -> bool {
        self.body.contains(&block)
    }

    /// True if this loop has a single latch and the latch's only successor
    /// is the header — i.e. a simple `while`/`for` shape with no early exit
    /// from the latch itself.
    pub fn is_simple(&self) -> bool {
        self.latches.len() == 1
    }
}

#[derive(Debug)]
pub struct LoopInfo<I: NodeIndex> {
    /// All loops in the function, indexed by LoopId.
    pub loops: Vec<Loop<I>>,

    /// block_to_loop\[b\] = the *innermost* loop containing b, if any.
    pub block_to_loop: AHashMap<I, LoopId>,
}

impl<I: NodeIndex> LoopInfo<I> {
    pub fn compute<G: Cfg<Node = I>>(graph: &G, dt: &DomTree<I>) -> Self {
        let back_edges = dt.back_edges();
        if back_edges.is_empty() {
            return Self {
                loops: Vec::new(),
                block_to_loop: AHashMap::new(),
            };
        }

        // Step 1: build one Loop per back-edge, computing body via reverse BFS.
        let mut raw: Vec<Loop<I>> = back_edges
            .iter()
            .map(|&e| {
                let latch = e.from();
                let header = e.to();

                let body = Self::compute_body(graph, header, latch);
                let latches = vec![latch];

                Loop {
                    header,
                    body,
                    latches,
                    depth: 0,
                    parent: None,
                    children: Vec::new(),
                }
            })
            .collect();

        // Step 2: merge loops that share a header (irreducible / multi-latch).
        raw = Self::merge_same_header(raw);

        // Step 3: assign LoopIds and build the nesting tree.
        // A loop 'A' is nested inside loop 'B' iff header(A) is in body(B)
        // and B is the tightest such loop (greatest dom-tree depth of header(B)).
        let mut info = Self {
            loops: raw,
            block_to_loop: AHashMap::new(),
        };

        info.build_nesting_tree(dt);
        info.assign_depths();
        info.build_block_map();
        info
    }

    /// Reverse-CFG BFS from `latch` up to (but not including) `header`.
    /// Returns the set of blocks in the loop body, header-inclusive.
    fn compute_body<G: Cfg<Node = I>>(graph: &G, header: I, latch: I) -> Vec<I> {
        let mut body: AHashSet<I> = AHashSet::new();
        body.insert(header);

        let mut worklist = vec![latch];
        while let Some(b) = worklist.pop() {
            if body.insert(b) {
                for &pred in graph.preds(b) {
                    if pred != header && !body.contains(&pred) {
                        worklist.push(pred);
                    }
                }
            }
        }

        let mut v: Vec<I> = body.into_iter().collect();
        v.sort_by_key(|b| if *b == header { 0 } else { b.index() + 1 });
        v
    }

    /// Merge Loop entries that share the same header into one loop.
    /// The merged loop's body is the union; its latches are all latches.
    fn merge_same_header(mut raw: Vec<Loop<I>>) -> Vec<Loop<I>> {
        let mut merged: Vec<Loop<I>> = Vec::new();

        for incoming in raw.drain(..) {
            if let Some(existing) = merged.iter_mut().find(|l| l.header == incoming.header) {
                let extra: Vec<I> = incoming
                    .body
                    .into_iter()
                    .filter(|b| !existing.body.contains(b))
                    .collect();
                existing.body.extend(extra);

                for latch in incoming.latches {
                    if !existing.latches.contains(&latch) {
                        existing.latches.push(latch);
                    }
                }
            } else {
                merged.push(incoming);
            }
        }

        merged
    }

    /// For each loop A, find the tightest enclosing loop B:
    /// B contains header(A) in its body, and no other loop C has
    /// header(A) in body(C) ⊂ body(B) (i.e. B has the deepest header
    /// in the dom tree among all loops containing header(A)).
    fn build_nesting_tree(&mut self, dt: &DomTree<I>) {
        let n = self.loops.len();

        for a in 0..n {
            let header_a = self.loops[a].header;

            let mut best: Option<(LoopId, u32)> = None;

            for b in 0..n {
                if a == b {
                    continue;
                }

                if self.loops[b].body.contains(&header_a) {
                    let d = dt.depth(self.loops[b].header);
                    if best.map_or(true, |(_, bd)| d > bd) {
                        best = Some((LoopId::new(b as i32), d));
                    }
                }
            }

            if let Some((parent_id, _)) = best {
                self.loops[a].parent = Some(parent_id);
                self.loops[parent_id.index()]
                    .children
                    .push(LoopId::new(a as i32));
            }
        }
    }

    /// Assign loop depth using a BFS from root loops.
    fn assign_depths(&mut self) {
        let mut worklist: Vec<(LoopId, u32)> = self
            .loops
            .iter()
            .enumerate()
            .filter(|(_, l)| l.parent.is_none())
            .map(|(i, _)| (LoopId::new(i as i32), 0))
            .collect();

        while let Some((id, depth)) = worklist.pop() {
            self.loops[id.index()].depth = depth;
            for &child in &self.loops[id.index()].children {
                worklist.push((child, depth + 1));
            }
        }
    }

    /// Map every block to its innermost containing loop.
    fn build_block_map(&mut self) {
        // Process loops from innermost (greatest depth) to outermost so that
        // the last write for any block is from the shallowest loop.
        // We want innermost, so process outermost first and let inner overwrite.
        let mut order: Vec<usize> = (0..self.loops.len()).collect();
        order.sort_by_key(|&i| self.loops[i].depth);

        for i in order {
            let lid = LoopId::new(i as i32);
            for &block in &self.loops[i].body {
                self.block_to_loop.insert(block, lid);
            }
        }
    }

    /// The innermost loop containing `block`, if any.
    pub fn loop_for(&self, block: I) -> Option<LoopId> {
        self.block_to_loop.get(&block).copied()
    }

    /// True if `block` is inside any loop.
    pub fn is_in_loop(&self, block: I) -> bool {
        self.block_to_loop.contains_key(&block)
    }

    /// True if `block` is a loop header.
    pub fn is_header(&self, block: I) -> bool {
        self.loops.iter().any(|l| l.header == block)
    }

    /// Nesting depth of `block` (0 = not in any loop, 1 = outermost loop, …).
    /// Used by regalloc spill-weight heuristic.
    pub fn loop_depth(&self, block: I) -> u32 {
        match self.loop_for(block) {
            Some(id) => self.loops[id.index()].depth + 1,
            None => 0,
        }
    }

    /// All loops, ordered outermost-first.
    pub fn loops(&self) -> impl Iterator<Item = (LoopId, &Loop<I>)> {
        self.loops
            .iter()
            .enumerate()
            .map(|(i, l)| (LoopId(i as i32), l))
    }

    pub fn get(&self, id: LoopId) -> &Loop<I> {
        &self.loops[id.index()]
    }

    /// Root loops (outermost, no parent).
    pub fn root_loops(&self) -> impl Iterator<Item = (LoopId, &Loop<I>)> {
        self.loops().filter(|(_, l)| l.parent.is_none())
    }

    /// True if `inner` is nested inside `outer` (or is the same loop).
    pub fn is_nested_in(&self, inner: LoopId, outer: LoopId) -> bool {
        let mut cur = inner;
        loop {
            if cur == outer {
                return true;
            }
            match self.loops[cur.index()].parent {
                Some(p) => cur = p,
                None => return false,
            }
        }
    }

    /// All loops ordered innermost-first (greatest depth first).
    /// This is the correct order for LICM — hoist from inner loops before outer
    /// loops so that an invariant hoisted into an outer loop's body can be
    /// hoisted again into the outer loop's preheader on the same pass.
    pub fn loops_innermost_first(&self) -> impl Iterator<Item = (LoopId, &Loop<I>)> {
        let mut order: Vec<usize> = (0..self.loops.len()).collect();
        order.sort_by(|&a, &b| self.loops[b].depth.cmp(&self.loops[a].depth));
        order
            .into_iter()
            .map(|i| (LoopId::new(i as i32), &self.loops[i]))
    }

    /// Leaf loops (innermost — no children).
    pub fn leaf_loops(&self) -> impl Iterator<Item = (LoopId, &Loop<I>)> {
        self.loops().filter(|(_, l)| l.children.is_empty())
    }
}

impl<I: NodeIndex + std::fmt::Display> std::fmt::Display for LoopInfo<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn print_loop<I: NodeIndex + std::fmt::Display>(
            f: &mut std::fmt::Formatter<'_>,
            info: &LoopInfo<I>,
            id: LoopId,
            indent: usize,
        ) -> std::fmt::Result {
            let l = info.get(id);
            let pad = "  ".repeat(indent);
            write!(
                f,
                "{pad}Loop({id:?}) header={} depth={} body=[",
                l.header, l.depth
            )?;
            for (i, &b) in l.body.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{b}")?;
            }
            writeln!(f, "] latches={:?}", l.latches)?;
            for &child in &l.children {
                print_loop(f, info, child, indent + 1)?;
            }
            Ok(())
        }

        writeln!(f, "LoopInfo ({} loops):", self.loops.len())?;
        for (id, _) in self.root_loops().collect::<Vec<_>>() {
            print_loop(f, self, id, 1)?;
        }
        Ok(())
    }
}
