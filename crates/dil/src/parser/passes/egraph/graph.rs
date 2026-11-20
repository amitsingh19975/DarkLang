//! The e-graph: classes of expressions known to be equal, and the expressions in them.
//!
//! A class holds nodes; a node is one operation whose operands are classes, so one class stands for
//! every way of writing the value. An associative-commutative op (`+`, `*`, `&`, `|`, `^`, `max`,
//! `min`) is one **flat** node whose operands are a sorted multiset, so `a + b + c` in any order or
//! nesting is one node: the rules of commutativity and associativity are the shape of the data.
//!
//! The graph knows one integer width, and every value of it is a `u128` holding that many bits.

use ahash::AHashMap;
use dark_lang_adt::sync_bump::{ArenaVec, SyncBump};

use super::cost::CostModel;
use smallvec::SmallVec;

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

/// The shifts, and the unsigned division and remainder: not commutative, and they only fold with a constant (a shift amount below the width, a divisor that is
/// not zero, which is also what makes a division an op that cannot trap).
/// A change of width: zero-extend, sign-extend, or keep the low bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CastKind {
    ExtU,
    ExtS,
    Trunc,
}

impl CastKind {
    pub fn name(self) -> &'static str {
        match self {
            CastKind::ExtU => "arith.extui",
            CastKind::ExtS => "arith.extsi",
            CastKind::Trunc => "arith.trunci",
        }
    }

    pub fn from_name(name: &str) -> Option<CastKind> {
        [CastKind::ExtU, CastKind::ExtS, CastKind::Trunc].into_iter().find(|c| c.name() == name)
    }
}

/// The predicates of `arith.cmpi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Pred {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl Pred {
    pub const ALL: [Pred; 10] = [Pred::Eq, Pred::Ne, Pred::Slt, Pred::Sle, Pred::Sgt, Pred::Sge, Pred::Ult, Pred::Ule, Pred::Ugt, Pred::Uge];

    pub fn name(self) -> &'static str {
        match self {
            Pred::Eq => "eq",
            Pred::Ne => "ne",
            Pred::Slt => "slt",
            Pred::Sle => "sle",
            Pred::Sgt => "sgt",
            Pred::Sge => "sge",
            Pred::Ult => "ult",
            Pred::Ule => "ule",
            Pred::Ugt => "ugt",
            Pred::Uge => "uge",
        }
    }

    pub fn from_name(name: &str) -> Option<Pred> {
        Pred::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The predicate that says the same of the operands the other way round (`a < b` is `b > a`).
    pub fn swapped(self) -> Pred {
        match self {
            Pred::Eq | Pred::Ne => self,
            Pred::Slt => Pred::Sgt,
            Pred::Sle => Pred::Sge,
            Pred::Sgt => Pred::Slt,
            Pred::Sge => Pred::Sle,
            Pred::Ult => Pred::Ugt,
            Pred::Ule => Pred::Uge,
            Pred::Ugt => Pred::Ult,
            Pred::Uge => Pred::Ule,
        }
    }

    /// The predicate that says the opposite (`!(a < b)` is `a >= b`).
    pub fn negated(self) -> Pred {
        match self {
            Pred::Eq => Pred::Ne,
            Pred::Ne => Pred::Eq,
            Pred::Slt => Pred::Sge,
            Pred::Sle => Pred::Sgt,
            Pred::Sgt => Pred::Sle,
            Pred::Sge => Pred::Slt,
            Pred::Ult => Pred::Uge,
            Pred::Ule => Pred::Ugt,
            Pred::Ugt => Pred::Ule,
            Pred::Uge => Pred::Ult,
        }
    }

    /// Whether `a pred b` for numbers of `bits` bits.
    pub fn eval(self, a: u128, b: u128, bits: u32) -> bool {
        let (x, y) = (signed(a, bits), signed(b, bits));
        match self {
            Pred::Eq => a == b,
            Pred::Ne => a != b,
            Pred::Slt => x < y,
            Pred::Sle => x <= y,
            Pred::Sgt => x > y,
            Pred::Sge => x >= y,
            Pred::Ult => a < b,
            Pred::Ule => a <= b,
            Pred::Ugt => a > b,
            Pred::Uge => a >= b,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shift {
    Shl,
    ShrS,
    ShrU,
    DivU,
    RemU,
    DivS,
    RemS,
}

impl Shift {
    pub const ALL: [Shift; 7] = [Shift::Shl, Shift::ShrS, Shift::ShrU, Shift::DivU, Shift::RemU, Shift::DivS, Shift::RemS];

    pub fn name(self) -> &'static str {
        match self {
            Shift::Shl => "arith.shli",
            Shift::ShrS => "arith.shrsi",
            Shift::ShrU => "arith.shrui",
            Shift::DivU => "arith.divui",
            Shift::RemU => "arith.remui",
            Shift::DivS => "arith.divsi",
            Shift::RemS => "arith.remsi",
        }
    }

    pub fn from_name(name: &str) -> Option<Shift> {
        Shift::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// `'a` is the arena the operands of an `Ac` node are in: a node is two words and a slice, and copying it allocates nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node<'a> {
    /// A value the graph does not look into: a block argument, a load, anything it has no rule for.
    Leaf(u32),
    /// A number of this many bits (kept to them).
    Const(u128, u8),
    /// `-x`. A subtraction `a - b` is `a + (-b)`, so one rule set covers both.
    Neg(Id),
    /// A flat associative-commutative op over a sorted multiset of classes.
    Ac(Ac, &'a [Id]),
    Shift(Shift, Id, Id),
    /// The same number in another width: `Cast(kind, x, to)` is of `to` bits.
    Cast(CastKind, Id, u8),
    /// A comparison of two numbers of one width: a bit.
    Cmp(Pred, Id, Id),
    /// `Select(c, a, b)` is `a` when the bit `c` is one, else `b`.
    Select(Id, Id, Id),
}

impl Node<'_> {
    /// Calls `f` for each class this node reads.
    pub(super) fn each_operand(&self, mut f: impl FnMut(Id)) {
        self.any_operand(|k| {
            f(k);
            false
        });
    }

    /// Whether `f` holds for a class this node reads.
    fn any_operand(&self, mut f: impl FnMut(Id) -> bool) -> bool {
        match self {
            Node::Leaf(_) | Node::Const(..) => false,
            Node::Neg(x) | Node::Cast(_, x, _) => f(*x),
            Node::Ac(_, kids) => kids.iter().any(|&k| f(k)),
            Node::Shift(_, a, b) | Node::Cmp(_, a, b) => f(*a) || f(*b),
            Node::Select(c, a, b) => f(*c) || f(*a) || f(*b),
        }
    }
}

#[derive(Debug)]
pub struct EGraph<'a> {
    /// The width of a leaf that was not given one.
    bits: u32,
    /// The width of each class.
    widths: Vec<u8>,
    /// The width of each leaf (absent is `bits`).
    leaf_widths: Vec<u8>,
    /// What an op costs (extraction reads it).
    model: CostModel,
    /// Where the operands of the nodes are (and what a rule makes while it looks, see `rules`): owned by whoever made the graph, and freed with it.
    bump: &'a SyncBump,
    parent: Vec<Id>,
    /// The nodes of each class (empty for a class that was merged into another).
    classes: Vec<ArenaVec<'a, Node<'a>>>,
    memo: AHashMap<Node<'a>, Id>,
    /// How many classes were ever made: each starts with one node, so this is how much the node count grew.
    made: usize,
    /// The round each class last changed in (a node added, a merge, a node that now reads other classes).
    stamp: Vec<u32>,
    /// The round each node of `classes` was made in, or last changed what it reads.
    born: Vec<ArenaVec<'a, u32>>,
    /// For each class, the classes that hold a node that reads it (more than once or stale ids are possible: they are looked up with `find`).
    parents: Vec<ArenaVec<'a, Id>>,
    /// The classes whose nodes read one that was merged away, and so are not in their canonical form until `rebuild`.
    /// A bound on the unsigned value of a leaf, when the IR says one (a value zero-extended from a narrower integer): by leaf number.
    leaf_bounds: Vec<u128>,
    /// What is known of the bits of a leaf: the bits that may be one, and the bits that are one (by leaf number; absent is nothing known).
    leaf_bits: Vec<(u128, u128)>,
    todo: Vec<Id>,
    /// What `rebuild` is looking at (kept so its room is used again).
    batch: Vec<Id>,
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

/// `a op b` for a shift by an amount below the width, or a division by something that is not zero; `None` for one that is not (what that means is
/// for whoever runs the program).
pub fn eval_shift(op: Shift, a: u128, b: u128, bits: u32) -> Option<u128> {
    match op {
        Shift::DivU => return a.checked_div(b),
        Shift::RemU => return a.checked_rem(b),
        // the signed ones: not zero, and not the smallest number by -1 (which is what traps)
        Shift::DivS | Shift::RemS => {
            let (x, y) = (signed(a, bits), signed(b, bits));
            let r = if op == Shift::DivS { x.checked_div(y)? } else { x.checked_rem(y)? };
            if x == -(1i128 << (bits - 1)).max(i128::MIN + 1) && y == -1 && bits < 128 {
                return None;
            }
            return Some(r as u128 & mask(bits));
        }
        _ => {}
    }
    if b >= bits as u128 {
        return None;
    }
    let r = match op {
        Shift::Shl => a << b,
        Shift::ShrU => a >> b,
        Shift::ShrS => (signed(a, bits) >> b) as u128,
        Shift::DivU | Shift::RemU | Shift::DivS | Shift::RemS => unreachable!("returned above"),
    };
    Some(r & mask(bits))
}

impl<'a> EGraph<'a> {
    pub fn new(bits: u32, bump: &'a SyncBump) -> Self {
        assert!((1..=128).contains(&bits), "a width of 1 to 128 bits");
        EGraph {
            bits,
            widths: Vec::new(),
            leaf_widths: Vec::new(),
            model: CostModel::GENERIC,
            bump,
            parent: Vec::new(),
            classes: Vec::new(),
            memo: AHashMap::new(),
            made: 0,
            stamp: Vec::new(),
            born: Vec::new(),
            parents: Vec::new(),
            leaf_bounds: Vec::new(),
            leaf_bits: Vec::new(),
            todo: Vec::new(),
            batch: Vec::new(),
            round: 1,
        }
    }

    /// Room for about `classes` more classes, so the tables do not grow one doubling at a time while the graph is searched.
    pub fn reserve(&mut self, classes: usize) {
        self.parent.reserve(classes);
        self.classes.reserve(classes);
        self.stamp.reserve(classes);
        self.born.reserve(classes);
        self.parents.reserve(classes);
        self.memo.reserve(classes);
    }

    /// Says that leaf `leaf` is at most `bound` (as an unsigned number).
    pub fn set_leaf_bound(&mut self, leaf: u32, bound: u128) {
        if self.leaf_bounds.len() <= leaf as usize {
            self.leaf_bounds.resize(leaf as usize + 1, u128::MAX);
        }
        self.leaf_bounds[leaf as usize] = bound.min(mask(self.leaf_width(leaf)));
    }

    /// Says which bits of leaf `leaf` may be one, and which are.
    pub fn set_leaf_bits(&mut self, leaf: u32, maybe: u128, must: u128) {
        if self.leaf_bits.len() <= leaf as usize {
            self.leaf_bits.resize(leaf as usize + 1, (u128::MAX, 0));
        }
        let m = mask(self.leaf_width(leaf));
        self.leaf_bits[leaf as usize] = (maybe & m, must & maybe & m);
    }

    /// The bits of leaf `leaf` that may be one, and the bits that are one.
    pub fn leaf_bits(&self, leaf: u32) -> (u128, u128) {
        let m = mask(self.leaf_width(leaf));
        self.leaf_bits.get(leaf as usize).map_or((m, 0), |&(maybe, must)| (maybe & m, must & m))
    }

    /// What is known of leaf `leaf`: at most this, as an unsigned number.
    pub fn leaf_bound(&self, leaf: u32) -> u128 {
        self.leaf_bounds.get(leaf as usize).map_or(mask(self.leaf_width(leaf)), |&b| b.min(mask(self.leaf_width(leaf))))
    }

    /// Says what ops cost, for the extraction.
    pub fn set_model(&mut self, model: CostModel) {
        self.model = model;
    }

    pub fn model(&self) -> CostModel {
        self.model
    }

    /// The width of a leaf that was not given one (what a graph of one width is).
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The class of the number `value` of `bits` bits.
    pub fn konst(&mut self, value: u128, bits: u32) -> Id {
        self.add(Node::Const(value, bits as u8))
    }

    /// Says that leaf `leaf` has `bits` bits.
    pub fn set_leaf_width(&mut self, leaf: u32, bits: u32) {
        if self.leaf_widths.len() <= leaf as usize {
            self.leaf_widths.resize(leaf as usize + 1, self.bits as u8);
        }
        self.leaf_widths[leaf as usize] = bits as u8;
    }

    pub fn leaf_width(&self, leaf: u32) -> u32 {
        u32::from(self.leaf_widths.get(leaf as usize).copied().unwrap_or(self.bits as u8))
    }

    /// The width of class `id`.
    pub fn width(&self, id: Id) -> u32 {
        u32::from(self.widths[self.find(id) as usize])
    }

    /// The width a node has: what it reads, or what it says.
    fn node_width(&self, node: &Node<'_>) -> u32 {
        match node {
            Node::Leaf(l) => self.leaf_width(*l),
            Node::Const(_, bits) | Node::Cast(_, _, bits) => u32::from(*bits),
            Node::Neg(x) => self.width(*x),
            Node::Ac(_, kids) => self.width(kids[0]),
            Node::Shift(_, a, _) => self.width(*a),
            Node::Cmp(..) => 1,
            Node::Select(_, a, _) => self.width(*a),
        }
    }

    pub fn find(&self, mut id: Id) -> Id {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }

    /// The arena the graph is made in.
    pub fn bump(&self) -> &'a SyncBump {
        self.bump
    }

    /// The node reading the classes that are left, with its operands sorted. The same node (no allocation) when it already does.
    fn canonical(&self, node: &Node<'a>) -> Node<'a> {
        match *node {
            Node::Leaf(_) | Node::Const(..) => *node,
            Node::Neg(x) => Node::Neg(self.find(x)),
            Node::Shift(op, a, b) => Node::Shift(op, self.find(a), self.find(b)),
            Node::Cast(kind, x, to) => Node::Cast(kind, self.find(x), to),
            Node::Cmp(pred, a, b) => Node::Cmp(pred, self.find(a), self.find(b)),
            Node::Select(c, a, b) => Node::Select(self.find(c), self.find(a), self.find(b)),
            Node::Ac(op, kids) => {
                if kids.windows(2).all(|w| w[0] <= w[1]) && kids.iter().all(|&k| self.find(k) == k) {
                    return *node;
                }
                let mut ids: SmallVec<[Id; 16]> = kids.iter().map(|&k| self.find(k)).collect();
                ids.sort_unstable();
                Node::Ac(op, self.bump.alloc_slice_copy(&ids))
            }
        }
    }

    /// The class of the flat op `op` over `kids` (in any order), made if there is none.
    pub fn add_ac(&mut self, op: Ac, kids: &[Id]) -> Id {
        let mut ids: SmallVec<[Id; 16]> = kids.iter().map(|&k| self.find(k)).collect();
        ids.sort_unstable();
        let slice: &'a [Id] = self.bump.alloc_slice_copy(&ids);
        self.add(Node::Ac(op, slice))
    }

    /// The class of `node`, made if there is none. Operands are taken to their classes first, and a
    /// constant is kept to the width.
    pub fn add(&mut self, node: Node<'a>) -> Id {
        let node = match node {
            Node::Const(c, bits) => Node::Const(c & mask(u32::from(bits)), bits),
            other => self.canonical(&other),
        };
        if let Some(&id) = self.memo.get(&node) {
            return self.find(id);
        }
        let id = self.parent.len() as Id;
        self.parent.push(id);
        let width = self.node_width(&node);
        self.widths.push(width as u8);
        let mut nodes = ArenaVec::with_capacity_in(2, self.bump);
        nodes.push(node);
        self.classes.push(nodes);
        self.stamp.push(self.round);
        let mut ages = ArenaVec::with_capacity_in(2, self.bump);
        ages.push(self.round);
        self.born.push(ages);
        self.parents.push(ArenaVec::new_in(self.bump));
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
        debug_assert_eq!(self.widths[a as usize], self.widths[b as usize], "two classes of different widths are not one");
        // the older class is the root, so the classes of the input keep their ids
        let (root, gone) = if a < b { (a, b) } else { (b, a) };
        self.parent[gone as usize] = root;
        let bump = self.bump;
        let moved = std::mem::replace(&mut self.classes[gone as usize], ArenaVec::new_in(bump));
        let moved_born = std::mem::replace(&mut self.born[gone as usize], ArenaVec::new_in(bump));
        // what read the class that went now reads the one that stays, and the nodes of both may now be equal
        let readers = std::mem::replace(&mut self.parents[gone as usize], ArenaVec::new_in(bump));
        self.todo.push(root);
        self.todo.extend(readers.iter().copied());
        self.parents[root as usize].extend_from_slice(&readers);
        self.classes[root as usize].extend_from_slice(&moved);
        self.born[root as usize].extend_from_slice(&moved_born);
        self.stamp[root as usize] = self.round;
        root
    }

    /// Makes the graph consistent again after unions: nodes read the classes they now are, equal nodes
    /// are one, and two nodes that became equal make their classes one (congruence). Only the classes that read
    /// a class that was merged away are looked at, so a graph that did not change costs nothing.
    pub fn rebuild(&mut self) {
        while !self.todo.is_empty() {
            // the classes to look at are in `batch`, and what the looking finds goes in `todo`: both keep their room from one round to the next
            std::mem::swap(&mut self.todo, &mut self.batch);
            for i in 0..self.batch.len() {
                self.batch[i] = self.find(self.batch[i]);
            }
            self.batch.sort_unstable();
            self.batch.dedup();
            for i in 0..self.batch.len() {
                let id = self.batch[i];
                if self.find(id) == id {
                    self.recanonicalize(id);
                }
            }
            self.batch.clear();
        }
    }

    /// Makes the nodes of a class read the classes that are left, in place: the class keeps the room it has.
    fn recanonicalize(&mut self, id: Id) {
        let class = id as usize;
        let count = self.classes[class].len();
        let mut kept = 0;
        let mut merges: SmallVec<[(Id, Id); 2]> = SmallVec::new();
        for at in 0..count {
            let (node, born) = (self.classes[class][at], self.born[class][at]);
            let canonical = self.canonical(&node);
            // two nodes that read different classes before may be one node now (the table cannot say: it holds it for this class either way)
            if self.classes[class][..kept].contains(&canonical) {
                continue;
            }
            // a node that reads other classes than it did is a new node to the rules
            let born = if canonical != node {
                self.stamp[class] = self.round;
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
                    self.memo.insert(canonical, id);
                }
            }
            // the classes it reads now are the ones that are left: they are read by this one
            canonical.each_operand(|k| self.parents[k as usize].push(id));
            self.classes[class][kept] = canonical;
            self.born[class][kept] = born;
            kept += 1;
        }
        self.classes[class].truncate(kept);
        self.born[class].truncate(kept);
        for (a, b) in merges {
            self.union(a, b);
        }
    }

    /// Whether the graph is in its canonical form (for tests): every node reads classes that are left, no two nodes are equal, and each is in
    /// the table under the class that holds it.
    pub fn check(&self) -> Result<(), String> {
        let mut seen: AHashMap<Node<'a>, Id> = AHashMap::new();
        for id in self.class_ids() {
            if self.classes[id as usize].len() != self.born[id as usize].len() {
                return Err(format!("class {id}: nodes and ages differ"));
            }
            for node in self.classes[id as usize].iter() {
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

    /// The classes that hold a node reading class `id` (a class may be named more than once).
    pub fn readers(&self, id: Id) -> impl Iterator<Item = Id> + '_ {
        self.parents[self.find(id) as usize].iter().map(|&p| self.find(p))
    }

    /// One more than the largest class id: what a table with a slot for each class must hold.
    pub fn id_bound(&self) -> usize {
        self.parent.len()
    }

    /// The classes, each once.
    pub fn class_ids(&self) -> Vec<Id> {
        (0..self.parent.len() as Id)
            .filter(|&id| self.find(id) == id)
            .collect()
    }

    pub fn nodes(&self, id: Id) -> &[Node<'a>] {
        &self.classes[self.find(id) as usize]
    }

    /// The nodes of a class the rules have not seen: made after round `since`, or reading a class that changed after it.
    /// (A rule reads its node, the classes the node reads, and the nodes of those, so nothing else can say something new.)
    pub fn fresh_nodes(&self, id: Id, since: u32) -> impl Iterator<Item = &Node<'a>> {
        let id = self.find(id) as usize;
        let changed = move |k: Id| self.stamp[self.find(k) as usize] > since;
        self.classes[id]
            .iter()
            .zip(self.born[id].iter())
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

    /// [`changed_since`](Self::changed_since) into a vector of an arena (the round's), so a round takes nothing from the heap for the list.
    pub fn changed_since_in<'b>(&self, since: u32, out: &mut ArenaVec<'b, Id>) {
        for id in 0..self.parent.len() as Id {
            if self.find(id) != id {
                continue;
            }
            let changed = |k: Id| self.stamp[self.find(k) as usize] > since;
            if self.stamp[id as usize] > since || self.classes[id as usize].iter().any(|n| n.any_operand(changed)) {
                out.push(id);
            }
        }
    }

    /// The number of classes ever made (grows by one for each new node `add` makes).
    pub fn made(&self) -> usize {
        self.made
    }

    pub fn class_count(&self) -> usize {
        self.class_ids().len()
    }

    pub fn node_count(&self) -> usize {
        self.classes.iter().map(|c| c.len()).sum()
    }

    /// The constant the class is known to be.
    pub fn const_of(&self, id: Id) -> Option<u128> {
        self.nodes(id).iter().find_map(|n| match n {
            Node::Const(c, _) => Some(*c),
            _ => None,
        })
    }

    /// Whether `node` is already in the graph (read-only).
    pub fn lookup(&self, node: &Node<'a>) -> Option<Id> {
        let node = match node {
            Node::Const(c, bits) => Node::Const(c & mask(u32::from(*bits)), *bits),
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
        let bump = SyncBump::new();
        let mut g = EGraph::new(8, &bump);
        let (a, b) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)));
        let ab = g.add_ac(Ac::Add, &[a, b]);
        let ba = g.add_ac(Ac::Add, &[b, a]);
        assert_eq!(ab, ba);
        assert_eq!(g.class_count(), 3);
    }

    #[test]
    fn a_constant_is_kept_to_the_width() {
        let bump = SyncBump::new();
        let mut g = EGraph::new(8, &bump);
        let (x, y) = (g.add(Node::Const(0x1ff, 8)), g.add(Node::Const(0xff, 8)));
        assert_eq!(x, y);
        assert_eq!(g.const_of(x), Some(0xff));
    }

    #[test]
    fn unions_make_nodes_that_read_them_equal() {
        let bump = SyncBump::new();
        let mut g = EGraph::new(8, &bump);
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
        let bump = SyncBump::new();
        let mut g = EGraph::new(8, &bump);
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
        let bump = SyncBump::new();
        let mut g = EGraph::new(8, &bump);
        let (a, b, c) = (g.add(Node::Leaf(0)), g.add(Node::Leaf(1)), g.add(Node::Leaf(2)));
        let ac = g.add_ac(Ac::Add, &[a, c]);
        let bc = g.add_ac(Ac::Add, &[b, c]);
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
            let bump = SyncBump::new();
        let mut g = EGraph::new(16, &bump);
            let mut ids: Vec<Id> = (0..6).map(|i| g.add(Node::Leaf(i))).collect();
            for _ in 0..60 {
                match roll(4) {
                    0 | 1 => {
                        let (x, y) = (ids[roll(ids.len() as u64) as usize], ids[roll(ids.len() as u64) as usize]);
                        let op = Ac::ALL[roll(3) as usize];
                        ids.push(g.add_ac(op, &[x, y]));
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
