//! The e-graph: classes of expressions known to be equal, and the expressions in them.
//!
//! A class holds nodes; a node is one operation whose operands are classes, so one class stands for
//! every way of writing the value. An associative-commutative op (`+`, `*`, `&`, `|`, `^`, `max`,
//! `min`) is one **flat** node whose operands are a sorted multiset, so `a + b + c` in any order or
//! nesting is one node: the rules of commutativity and associativity are the shape of the data.
//!
//! The graph knows one integer width, and every value of it is a `u128` holding that many bits.

use ahash::{AHashMap, AHashSet};

pub type Id = u32;

/// The associative-commutative ops, in the names of `arith`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ac {
    Add,
    Mul,
    And,
    Or,
    Xor,
    MaxS,
    MaxU,
    MinS,
    MinU,
}

impl Ac {
    pub const ALL: [Ac; 9] = [
        Ac::Add,
        Ac::Mul,
        Ac::And,
        Ac::Or,
        Ac::Xor,
        Ac::MaxS,
        Ac::MaxU,
        Ac::MinS,
        Ac::MinU,
    ];

    /// The op in `arith`.
    pub fn name(self) -> &'static str {
        match self {
            Ac::Add => "arith.addi",
            Ac::Mul => "arith.muli",
            Ac::And => "arith.andi",
            Ac::Or => "arith.ori",
            Ac::Xor => "arith.xori",
            Ac::MaxS => "arith.maxsi",
            Ac::MaxU => "arith.maxui",
            Ac::MinS => "arith.minsi",
            Ac::MinU => "arith.minui",
        }
    }

    pub fn from_name(name: &str) -> Option<Ac> {
        Ac::ALL.into_iter().find(|a| a.name() == name)
    }
}

/// The shifts: not commutative, and they only fold with a constant amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shift {
    Shl,
    ShrS,
    ShrU,
}

impl Shift {
    pub const ALL: [Shift; 3] = [Shift::Shl, Shift::ShrS, Shift::ShrU];

    pub fn name(self) -> &'static str {
        match self {
            Shift::Shl => "arith.shli",
            Shift::ShrS => "arith.shrsi",
            Shift::ShrU => "arith.shrui",
        }
    }

    pub fn from_name(name: &str) -> Option<Shift> {
        Shift::ALL.into_iter().find(|s| s.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node {
    /// A value the graph does not look into: a block argument, a load, anything it has no rule for.
    Leaf(u32),
    Const(u128),
    /// `-x`. A subtraction `a - b` is `a + (-b)`, so one rule set covers both.
    Neg(Id),
    /// A flat associative-commutative op over a sorted multiset of classes.
    Ac(Ac, Box<[Id]>),
    Shift(Shift, Id, Id),
}

impl Node {
    fn map(&self, mut f: impl FnMut(Id) -> Id) -> Node {
        match self {
            Node::Leaf(_) | Node::Const(_) => self.clone(),
            Node::Neg(x) => Node::Neg(f(*x)),
            Node::Ac(op, kids) => {
                let mut kids: Vec<Id> = kids.iter().map(|&k| f(k)).collect();
                kids.sort_unstable();
                Node::Ac(*op, kids.into())
            }
            Node::Shift(op, a, b) => Node::Shift(*op, f(*a), f(*b)),
        }
    }

    /// Calls `f` for each class this node reads.
    fn each_operand(&self, mut f: impl FnMut(Id)) {
        self.any_operand(|k| {
            f(k);
            false
        });
    }

    /// Whether `f` holds for a class this node reads.
    fn any_operand(&self, mut f: impl FnMut(Id) -> bool) -> bool {
        match self {
            Node::Leaf(_) | Node::Const(_) => false,
            Node::Neg(x) => f(*x),
            Node::Ac(_, kids) => kids.iter().any(|&k| f(k)),
            Node::Shift(_, a, b) => f(*a) || f(*b),
        }
    }
}

#[derive(Debug)]
pub struct EGraph {
    bits: u32,
    parent: Vec<Id>,
    /// The nodes of each class (empty for a class that was merged into another).
    classes: Vec<Vec<Node>>,
    memo: AHashMap<Node, Id>,
    /// How many classes were ever made: each starts with one node, so this is how much the node count grew.
    made: usize,
    /// The round each class last changed in (a node added, a merge, a node that now reads other classes).
    stamp: Vec<u32>,
    /// The round each node of `classes` was made in, or last changed what it reads.
    born: Vec<Vec<u32>>,
    /// For each class, the classes that hold a node that reads it (more than once or stale ids are possible: they are looked up with `find`).
    parents: Vec<Vec<Id>>,
    /// The classes whose nodes read one that was merged away, and so are not in their canonical form until `rebuild`.
    todo: Vec<Id>,
    round: u32,
}

/// The bits of a width: `bits` ones.
pub fn mask(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

/// `x` (already masked, `bits` wide) as a signed number.
pub fn signed(x: u128, bits: u32) -> i128 {
    if bits < 128 && x >> (bits - 1) & 1 == 1 {
        (x as i128) - (1i128 << bits)
    } else {
        x as i128
    }
}

/// `a op b` in `bits` bits, with arithmetic that wraps.
pub fn eval_ac(op: Ac, a: u128, b: u128, bits: u32) -> u128 {
    let m = mask(bits);
    let r = match op {
        Ac::Add => a.wrapping_add(b),
        Ac::Mul => a.wrapping_mul(b),
        Ac::And => a & b,
        Ac::Or => a | b,
        Ac::Xor => a ^ b,
        Ac::MaxS => {
            if signed(a, bits) >= signed(b, bits) { a } else { b }
        }
        Ac::MinS => {
            if signed(a, bits) <= signed(b, bits) { a } else { b }
        }
        Ac::MaxU => a.max(b),
        Ac::MinU => a.min(b),
    };
    r & m
}

/// `a op b` for a shift by an amount below the width; `None` for one that is not (what that means is
/// for whoever runs the program).
pub fn eval_shift(op: Shift, a: u128, b: u128, bits: u32) -> Option<u128> {
    if b >= bits as u128 {
        return None;
    }
    let r = match op {
        Shift::Shl => a << b,
        Shift::ShrU => a >> b,
        Shift::ShrS => (signed(a, bits) >> b) as u128,
    };
    Some(r & mask(bits))
}

impl EGraph {
    pub fn new(bits: u32) -> Self {
        assert!((1..=128).contains(&bits), "a width of 1 to 128 bits");
        EGraph {
            bits,
            parent: Vec::new(),
            classes: Vec::new(),
            memo: AHashMap::new(),
            made: 0,
            stamp: Vec::new(),
            born: Vec::new(),
            parents: Vec::new(),
            todo: Vec::new(),
            round: 1,
        }
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn find(&self, mut id: Id) -> Id {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }

    fn canonical(&self, node: &Node) -> Node {
        node.map(|k| self.find(k))
    }

    /// The class of `node`, made if there is none. Operands are taken to their classes first, and a
    /// constant is kept to the width.
    pub fn add(&mut self, node: Node) -> Id {
        let node = match node {
            Node::Const(c) => Node::Const(c & mask(self.bits)),
            other => self.canonical(&other),
        };
        if let Some(&id) = self.memo.get(&node) {
            return self.find(id);
        }
        let id = self.parent.len() as Id;
        self.parent.push(id);
        self.classes.push(vec![node.clone()]);
        self.stamp.push(self.round);
        self.born.push(vec![self.round]);
        self.parents.push(Vec::new());
        node.each_operand(|k| self.parents[k as usize].push(id));
        self.memo.insert(node, id);
        self.made += 1;
        id
    }

    /// Makes two classes one. Call [`rebuild`](Self::rebuild) before reading again.
    pub fn union(&mut self, a: Id, b: Id) -> Id {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return a;
        }
        // the older class is the root, so the classes of the input keep their ids
        let (root, gone) = if a < b { (a, b) } else { (b, a) };
        self.parent[gone as usize] = root;
        let moved = std::mem::take(&mut self.classes[gone as usize]);
        let moved_born = std::mem::take(&mut self.born[gone as usize]);
        // what read the class that went now reads the one that stays, and the nodes of both may now be equal
        let readers = std::mem::take(&mut self.parents[gone as usize]);
        self.todo.push(root);
        self.todo.extend(readers.iter().copied());
        self.parents[root as usize].extend(readers);
        self.classes[root as usize].extend(moved);
        self.born[root as usize].extend(moved_born);
        self.stamp[root as usize] = self.round;
        root
    }

    /// Makes the graph consistent again after unions: nodes read the classes they now are, equal nodes
    /// are one, and two nodes that became equal make their classes one (congruence). Only the classes that read
    /// a class that was merged away are looked at, so a graph that did not change costs nothing.
    pub fn rebuild(&mut self) {
        while !self.todo.is_empty() {
            let mut batch: Vec<Id> = std::mem::take(&mut self.todo)
                .into_iter()
                .map(|id| self.find(id))
                .collect();
            batch.sort_unstable();
            batch.dedup();
            for id in batch {
                if self.find(id) != id {
                    continue;
                }
                self.recanonicalize(id);
            }
        }
    }

    fn recanonicalize(&mut self, id: Id) {
        let nodes = std::mem::take(&mut self.classes[id as usize]);
        let ages = std::mem::take(&mut self.born[id as usize]);
        let mut kept: Vec<Node> = Vec::with_capacity(nodes.len());
        let mut kept_born: Vec<u32> = Vec::with_capacity(nodes.len());
        let mut merges: Vec<(Id, Id)> = Vec::new();
        // two nodes that read different classes before may be one node now (the table cannot say: it holds it for this class either way)
        let mut held: AHashSet<Node> = AHashSet::with_capacity(nodes.len());
        for (node, born) in nodes.into_iter().zip(ages) {
            let canonical = self.canonical(&node);
            if !held.insert(canonical.clone()) {
                continue;
            }
            // a node that reads other classes than it did is a new node to the rules
            let born = if canonical != node {
                self.stamp[id as usize] = self.round;
                self.round
            } else {
                born
            };
            match self.memo.get(&canonical) {
                Some(&other) if self.find(other) == id => {}
                Some(&other) => {
                    // the same node is in another class: the two classes are one, and the node is kept there
                    merges.push((other, id));
                    continue;
                }
                None => {
                    self.memo.insert(canonical.clone(), id);
                }
            }
            // the classes it reads now are the ones that are left: they are read by this one
            canonical.each_operand(|k| self.parents[k as usize].push(id));
            kept.push(canonical);
            kept_born.push(born);
        }
        self.classes[id as usize] = kept;
        self.born[id as usize] = kept_born;
        for (a, b) in merges {
            self.union(a, b);
        }
    }

    /// Whether the graph is in its canonical form (for tests): every node reads classes that are left, no two nodes are equal, and each is in
    /// the table under the class that holds it.
    pub fn check(&self) -> Result<(), String> {
        let mut seen: AHashMap<Node, Id> = AHashMap::new();
        for id in self.class_ids() {
            if self.classes[id as usize].len() != self.born[id as usize].len() {
                return Err(format!("class {id}: nodes and ages differ"));
            }
            for node in &self.classes[id as usize] {
                if self.canonical(node) != *node {
                    return Err(format!("class {id}: {node:?} reads a class that was merged away"));
                }
                if let Some(other) = seen.insert(node.clone(), id) {
                    return Err(format!("{node:?} is in class {other} and in class {id}"));
                }
                match self.memo.get(node) {
                    Some(&m) if self.find(m) == id => {}
                    other => return Err(format!("{node:?} of class {id} is in the table as {other:?}")),
                }
            }
        }
        Ok(())
    }

    /// The classes, each once.
    pub fn class_ids(&self) -> Vec<Id> {
        (0..self.parent.len() as Id)
            .filter(|&id| self.find(id) == id)
            .collect()
    }

    pub fn nodes(&self, id: Id) -> &[Node] {
        &self.classes[self.find(id) as usize]
    }

    /// The nodes of a class the rules have not seen: made after round `since`, or reading a class that changed after it.
    /// (A rule reads its node, the classes the node reads, and the nodes of those, so nothing else can say something new.)
    pub fn fresh_nodes(&self, id: Id, since: u32) -> impl Iterator<Item = &Node> {
        let id = self.find(id) as usize;
        let changed = move |k: Id| self.stamp[self.find(k) as usize] > since;
        self.classes[id]
            .iter()
            .zip(&self.born[id])
            .filter(move |(node, born)| **born > since || node.any_operand(changed))
            .map(|(node, _)| node)
    }

    /// Starts a new round: what changes from now on is stamped with it. Returns it.
    pub fn advance(&mut self) -> u32 {
        self.round += 1;
        self.round
    }

    /// The classes that changed after round `since`, or read a class that did: the only ones a rule can say something
    /// new about, because a rule reads a node, the classes it reads, and the nodes of those.
    pub fn changed_since(&self, since: u32) -> Vec<Id> {
        let mut out = Vec::new();
        for id in 0..self.parent.len() as Id {
            if self.find(id) != id {
                continue;
            }
            let changed = |k: Id| self.stamp[self.find(k) as usize] > since;
            if self.stamp[id as usize] > since
                || self.classes[id as usize].iter().any(|n| n.any_operand(changed))
            {
                out.push(id);
            }
        }
        out
    }

    /// The number of classes ever made (grows by one for each new node `add` makes).
    pub fn made(&self) -> usize {
        self.made
    }

    pub fn class_count(&self) -> usize {
        self.class_ids().len()
    }

    pub fn node_count(&self) -> usize {
        self.classes.iter().map(Vec::len).sum()
    }

    /// The constant the class is known to be.
    pub fn const_of(&self, id: Id) -> Option<u128> {
        self.nodes(id).iter().find_map(|n| match n {
            Node::Const(c) => Some(*c),
            _ => None,
        })
    }

    /// Whether `node` is already in the graph (read-only).
    pub fn lookup(&self, node: &Node) -> Option<Id> {
        let node = match node {
            Node::Const(c) => Node::Const(c & mask(self.bits)),
            other => self.canonical(other),
        };
        self.memo.get(&node).map(|&id| self.find(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_nodes_are_one_class_and_an_ac_node_ignores_order() {
        let mut g = EGraph::new(8);
        let (a, b) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)));
        let ab = g.add(Node::Ac(Ac::Add, vec![a, b].into()));
        let ba = g.add(Node::Ac(Ac::Add, vec![b, a].into()));
        assert_eq!(ab, ba);
        assert_eq!(g.class_count(), 3);
    }

    #[test]
    fn a_constant_is_kept_to_the_width() {
        let mut g = EGraph::new(8);
        let (x, y) = (g.add(Node::Const(0x1ff)), g.add(Node::Const(0xff)));
        assert_eq!(x, y);
        assert_eq!(g.const_of(x), Some(0xff));
    }

    #[test]
    fn unions_make_nodes_that_read_them_equal() {
        let mut g = EGraph::new(8);
        let (a, b, c) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)), g.add(Node::Leaf(2)));
        let fa = g.add(Node::Neg(a));
        let fb = g.add(Node::Neg(b));
        let _ = c;
        assert_ne!(g.find(fa), g.find(fb));
        g.union(a, b);
        g.rebuild();
        // congruence: -a and -b became one class
        assert_eq!(g.find(fa), g.find(fb));
    }

    /// Merging two classes merges what reads them, and what reads that, up a chain.
    #[test]
    fn a_merge_runs_up_a_chain_of_readers() {
        let mut g = EGraph::new(8);
        let (a, b) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)));
        let (mut x, mut y) = (a, b);
        let mut tops = Vec::new();
        for _ in 0..50 {
            x = g.add(Node::Neg(x));
            y = g.add(Node::Neg(y));
            tops.push((x, y));
        }
        assert_ne!(g.find(x), g.find(y));
        g.union(a, b);
        g.rebuild();
        g.check().unwrap();
        for (x, y) in tops {
            assert_eq!(g.find(x), g.find(y));
        }
        // 2 leaves and 50 negations on each side are 51 classes now
        assert_eq!(g.class_count(), 51);
    }

    /// An associative-commutative node whose operands merge is the same node as one that had them merged all along.
    #[test]
    fn a_node_with_merged_operands_meets_the_one_that_was_there() {
        let mut g = EGraph::new(8);
        let (a, b, c) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)), g.add(Node::Leaf(2)));
        let ac = g.add(Node::Ac(Ac::Add, vec![a, c].into()));
        let bc = g.add(Node::Ac(Ac::Add, vec![b, c].into()));
        assert_ne!(g.find(ac), g.find(bc));
        g.union(a, b);
        g.rebuild();
        g.check().unwrap();
        assert_eq!(g.find(ac), g.find(bc));
    }

    /// Random adds and merges: after every rebuild the graph is canonical, whatever happened.
    #[test]
    fn a_graph_is_canonical_after_any_merges() {
        let mut seed = 0xdead_beef_cafe_f00du64;
        let mut roll = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for _ in 0..40 {
            let mut g = EGraph::new(16);
            let mut ids: Vec<Id> = (0..6).map(|i| g.add(Node::Leaf(i))).collect();
            for _ in 0..60 {
                match roll(4) {
                    0 | 1 => {
                        let (x, y) = (ids[roll(ids.len() as u64) as usize], ids[roll(ids.len() as u64) as usize]);
                        let op = Ac::ALL[roll(3) as usize];
                        let mut kids = vec![x, y];
                        kids.sort_unstable();
                        ids.push(g.add(Node::Ac(op, kids.into())));
                    }
                    2 => {
                        let x = ids[roll(ids.len() as u64) as usize];
                        ids.push(g.add(Node::Neg(x)));
                    }
                    _ => {
                        let (x, y) = (ids[roll(ids.len() as u64) as usize], ids[roll(ids.len() as u64) as usize]);
                        g.union(x, y);
                        if roll(3) == 0 {
                            g.rebuild();
                            g.check().unwrap();
                        }
                    }
                }
            }
            g.rebuild();
            g.check().unwrap();
        }
    }

    #[test]
    fn the_arithmetic_wraps_and_the_shifts_check_the_amount() {
        assert_eq!(eval_ac(Ac::Add, 200, 100, 8), 44);
        assert_eq!(eval_ac(Ac::Mul, 16, 16, 8), 0);
        assert_eq!(eval_ac(Ac::MaxS, 0x80, 0x01, 8), 0x01);
        assert_eq!(eval_ac(Ac::MaxU, 0x80, 0x01, 8), 0x80);
        assert_eq!(eval_shift(Shift::Shl, 1, 7, 8), Some(0x80));
        assert_eq!(eval_shift(Shift::Shl, 1, 8, 8), None);
        assert_eq!(eval_shift(Shift::ShrS, 0x80, 1, 8), Some(0xc0));
        assert_eq!(eval_shift(Shift::ShrU, 0x80, 1, 8), Some(0x40));
        assert_eq!(signed(0xff, 8), -1);
        assert_eq!(signed(u128::MAX, 128), -1);
    }
}
