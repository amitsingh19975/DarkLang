//! The e-graph: classes of expressions known to be equal, and the expressions in them.
//!
//! A class holds nodes; a node is one operation whose operands are classes, so one class stands for
//! every way of writing the value. An associative-commutative op (`+`, `*`, `&`, `|`, `^`, `max`,
//! `min`) is one **flat** node whose operands are a sorted multiset, so `a + b + c` in any order or
//! nesting is one node: the rules of commutativity and associativity are the shape of the data.
//!
//! The graph knows one integer width, and every value of it is a `u128` holding that many bits.

use ahash::AHashMap;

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
    fn children(&self) -> &[Id] {
        match self {
            Node::Leaf(_) | Node::Const(_) => &[],
            Node::Neg(x) => std::slice::from_ref(x),
            Node::Ac(_, kids) => kids,
            Node::Shift(..) => &[],
        }
    }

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

    /// The classes this node reads.
    pub fn operands(&self) -> Vec<Id> {
        match self {
            Node::Shift(_, a, b) => vec![*a, *b],
            other => other.children().to_vec(),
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
        self.classes[root as usize].extend(moved);
        root
    }

    /// Makes the graph consistent again after unions: nodes read the classes they now are, equal nodes
    /// are one, and two nodes that became equal make their classes one (congruence).
    pub fn rebuild(&mut self) {
        loop {
            self.memo.clear();
            let mut pending: Vec<(Id, Id)> = Vec::new();
            for id in 0..self.parent.len() as Id {
                if self.find(id) != id {
                    continue;
                }
                let nodes = std::mem::take(&mut self.classes[id as usize]);
                let mut kept: Vec<Node> = Vec::with_capacity(nodes.len());
                for node in nodes {
                    let node = self.canonical(&node);
                    match self.memo.get(&node) {
                        Some(&other) if self.find(other) == id => {}
                        Some(&other) => {
                            pending.push((other, id));
                            continue;
                        }
                        None => {
                            self.memo.insert(node.clone(), id);
                        }
                    }
                    kept.push(node);
                }
                self.classes[id as usize] = kept;
            }
            if pending.is_empty() {
                break;
            }
            for (a, b) in pending {
                self.union(a, b);
            }
        }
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
