//! The rewrites, and the loop that runs them until nothing new appears (equality saturation).
//!
//! A rule looks at one node of one class and says what else that class is, as a [`Term`]. The loop
//! reads the whole graph, collects what every rule says, then adds all of it and rebuilds: a rule
//! never edits the graph it reads, so the order of the rules does not matter.
//!
//! What the rules know is the row of each op in [`dialects::arith::algebra`](crate::parser::dialects::arith) (its
//! identity, absorbing element, and what `x op x` is), plus the three things that need more than one op:
//! flattening a nested op into its parent, distributing a product over a sum, and factoring a common
//! factor out of a sum (the reverse).

use dark_lang_adt::sync_bump::{ArenaVec, SyncBump};
use smallvec::SmallVec;

use super::graph::{Ac, EGraph, Id, Node, Shift, eval_ac, eval_shift, mask};
use crate::parser::dialects::arith::{Elem, Same, algebra_of};

/// An expression to add to the graph: classes that are there, and nodes made of them. The operands of a node are in the arena of the round
/// that found it (a [`Mk`]), so a term is two words and a slice, and a rewrite allocates nothing from the system.
#[derive(Debug, Clone, Copy)]
pub enum Term<'t> {
    Id(Id),
    Const(u128),
    Neg(&'t Term<'t>),
    Ac(Ac, &'t [Term<'t>]),
    Shift(Shift, &'t Term<'t>, &'t Term<'t>),
}

/// What is known of how big each class is (an upper bound on its unsigned value), made when a rule first asks in a round.
pub type Bounds<'t> = std::cell::OnceCell<ArenaVec<'t, Known>>;

/// What is known of a value: at most `upper` (unsigned), only the bits of `maybe` can be one, and the bits of `must` are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Known {
    pub upper: u128,
    pub maybe: u128,
    pub must: u128,
}

impl Known {
    fn nothing(m: u128) -> Known {
        Known { upper: m, maybe: m, must: 0 }
    }

    /// What it is when only its size is known: the bits up to the highest the bound allows, less the low bits that are zero.
    fn sized(upper: u128, low_zero: u32, m: u128) -> Known {
        let maybe = ceil_mask(upper.min(m)) & !((1u128 << low_zero.min(127)) - 1);
        Known { upper: upper.min(m), maybe, must: 0 }
    }
}

/// Makes terms in an arena that is emptied after each round.
#[derive(Clone, Copy)]
pub struct Mk<'t> {
    bump: &'t SyncBump,
    bounds: &'t Bounds<'t>,
}

impl<'t> Mk<'t> {
    pub fn new(bump: &'t SyncBump, bounds: &'t Bounds<'t>) -> Self {
        Mk { bump, bounds }
    }

    /// An upper bound on the unsigned value of class `class`.
    fn known(&self, g: &EGraph<'_>, class: Id) -> Known {
        self.bounds.get_or_init(|| bounds_of(g, self.bump))[g.find(class) as usize]
    }

    /// An upper bound on the unsigned value of class `class`.
    fn bound(&self, g: &EGraph<'_>, class: Id) -> u128 {
        self.known(g, class).upper
    }

    /// The op over `terms`: with one operand it is that operand (a node with one operand would be the same class as it, and only a way to loop).
    fn ac(&self, op: Ac, terms: &[Term<'t>]) -> Term<'t> {
        match terms {
            [only] => *only,
            _ => Term::Ac(op, self.bump.alloc_slice_copy(terms)),
        }
    }

    /// A list of terms with these in it.
    fn collect(&self, terms: impl IntoIterator<Item = Term<'t>>) -> Terms<'t> {
        let mut list = ArenaVec::new_in(self.bump);
        for term in terms {
            list.push(term);
        }
        list
    }

    fn neg(&self, term: Term<'t>) -> Term<'t> {
        Term::Neg(self.bump.alloc(term))
    }

    fn shift(&self, op: Shift, a: Term<'t>, b: Term<'t>) -> Term<'t> {
        Term::Shift(op, self.bump.alloc(a), self.bump.alloc(b))
    }
}

/// A list of terms being made: in the arena of the round, so it takes nothing from the heap however long it gets.
type Terms<'t> = ArenaVec<'t, Term<'t>>;
type Ids = SmallVec<[Id; 16]>;

pub fn add_term<'a>(g: &mut EGraph<'a>, term: &Term<'_>) -> Id {
    match term {
        Term::Id(id) => g.find(*id),
        Term::Const(c) => g.add(Node::Const(*c)),
        Term::Neg(x) => {
            let x = add_term(g, x);
            g.add(Node::Neg(x))
        }
        Term::Ac(op, kids) => {
            let ids: Ids = kids.iter().map(|k| add_term(g, k)).collect();
            g.add_ac(*op, &ids)
        }
        Term::Shift(op, a, b) => {
            let (a, b) = (add_term(g, a), add_term(g, b));
            g.add(Node::Shift(*op, a, b))
        }
    }
}

/// The most operands a flat node may be given by a rewrite, and the largest sum a product is
/// distributed over: the rules that grow a node stop here.
const FAN_IN: usize = 12;
const DISTRIBUTE_OVER: usize = 6;
/// The forms of one term of a sum that factoring tries, and the terms of a sum it looks at.
const FACTOR_VIEWS: usize = 3;
const FACTOR_TERMS: usize = 6;
/// The most rewrites one node may say: a node with many operands has quadratically many ways to factor.
const PER_NODE: usize = 64;
/// How many readers of a product, and forms of a term, `cancels` looks at.
const READERS: usize = 8;

/// The bits a number needs: the smallest `2^k - 1` that is at least `x`.
fn ceil_mask(x: u128) -> u128 {
    if x == 0 { 0 } else { u128::MAX >> x.leading_zeros() }
}

/// What is known of each class: the most that any of its nodes says. A node says it from what the nodes it reads are known to be: a constant is itself, a mask keeps the bits
/// both sides may have, a shift moves them, a sum is at most the sum and has the low zeros the least of its terms has. A few passes, in the order of the ids (what a node reads
/// is mostly before it): everything said is true after any of them, so it does not have to run to a fixpoint.
fn bounds_of<'b>(g: &EGraph<'_>, bump: &'b SyncBump) -> ArenaVec<'b, Known> {
    let m = mask(g.bits());
    let n = g.id_bound();
    let mut table: ArenaVec<'b, Known> = ArenaVec::with_capacity_in(n, bump);
    for _ in 0..n {
        table.push(Known::nothing(m));
    }
    for _ in 0..3 {
        let mut changed = false;
        for c in 0..n {
            if g.find(c as Id) != c as Id {
                continue;
            }
            for node in g.nodes(c as Id) {
                let said = node_known(g, node, &table, m);
                let was = table[c];
                // every node is true of the class: what is known is all of it together
                let now = Known { upper: was.upper.min(said.upper), maybe: was.maybe & said.maybe, must: was.must | said.must };
                if now != was {
                    table[c] = now;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    table
}

fn low_zeros(k: Known) -> u32 {
    if k.maybe == 0 { 127 } else { k.maybe.trailing_zeros() }
}

fn node_known(g: &EGraph<'_>, node: &Node<'_>, table: &[Known], m: u128) -> Known {
    let of = |k: Id| table[g.find(k) as usize];
    let bits = g.bits();
    match node {
        Node::Leaf(l) => {
            let (maybe, must) = g.leaf_bits(*l);
            let upper = g.leaf_bound(*l);
            Known { upper, maybe: maybe & ceil_mask(upper), must }
        }
        Node::Const(c) => Known { upper: *c, maybe: *c, must: *c },
        Node::Neg(_) => Known::nothing(m),
        Node::Shift(op, a, b) => {
            let x = of(*a);
            match (op, g.const_of(*b)) {
                (Shift::ShrU, Some(k)) if k < bits as u128 => Known { upper: x.upper >> k, maybe: x.maybe >> k, must: x.must >> k },
                (Shift::Shl, Some(k)) if k < bits as u128 => {
                    let upper = x.upper.checked_shl(k as u32).filter(|&u| u <= m && u >> k == x.upper).unwrap_or(m);
                    Known { upper, maybe: (x.maybe << k) & m, must: (x.must << k) & m }
                }
                // an arithmetic shift of a value that cannot have its top bit set is a shift of the bits
                (Shift::ShrS, Some(k)) if k < bits as u128 && x.maybe >> (bits - 1) == 0 => Known { upper: x.upper >> k, maybe: x.maybe >> k, must: x.must >> k },
                (Shift::DivU, Some(d)) if d > 0 => Known::sized(x.upper / d, 0, m),
                (Shift::RemU, Some(d)) if d > 0 && d.is_power_of_two() => Known { upper: x.upper.min(d - 1), maybe: x.maybe & (d - 1), must: x.must & (d - 1) },
                (Shift::RemU, Some(d)) if d > 0 => Known::sized(x.upper.min(d - 1), 0, m),
                (Shift::ShrU | Shift::DivU | Shift::RemU, _) => Known::sized(x.upper, 0, m),
                _ => Known::nothing(m),
            }
        }
        Node::Ac(op, kids) => {
            let ks: SmallVec<[Known; 8]> = kids.iter().map(|&k| of(k)).collect();
            let and = |f: fn(u128, u128) -> u128, init: u128, pick: fn(&Known) -> u128| ks.iter().fold(init, |acc, k| f(acc, pick(k)));
            match op {
                Ac::And => {
                    let maybe = and(|a, b| a & b, m, |k| k.maybe);
                    let must = and(|a, b| a & b, m, |k| k.must);
                    let upper = ks.iter().map(|k| k.upper).min().unwrap_or(m).min(maybe);
                    Known { upper, maybe, must }
                }
                Ac::Or => {
                    let maybe = and(|a, b| a | b, 0, |k| k.maybe);
                    let must = and(|a, b| a | b, 0, |k| k.must);
                    Known { upper: ceil_mask(ks.iter().map(|k| k.upper).max().unwrap_or(m)).min(maybe | must).max(must), maybe, must }
                }
                Ac::Xor => {
                    let maybe = and(|a, b| a | b, 0, |k| k.maybe);
                    Known { upper: ceil_mask(ks.iter().map(|k| k.upper).max().unwrap_or(m)).min(maybe), maybe, must: 0 }
                }
                Ac::MinU => {
                    let upper = ks.iter().map(|k| k.upper).min().unwrap_or(m);
                    Known { upper, maybe: and(|a, b| a | b, 0, |k| k.maybe), must: and(|a, b| a & b, m, |k| k.must) }
                }
                Ac::MaxU => {
                    let upper = ks.iter().map(|k| k.upper).max().unwrap_or(m);
                    Known { upper, maybe: and(|a, b| a | b, 0, |k| k.maybe), must: and(|a, b| a & b, m, |k| k.must) }
                }
                Ac::MaxS | Ac::MinS => Known { upper: m, maybe: and(|a, b| a | b, 0, |k| k.maybe), must: and(|a, b| a & b, m, |k| k.must) },
                Ac::Add => {
                    let upper = ks.iter().try_fold(0u128, |acc, k| acc.checked_add(k.upper)).filter(|&s| s <= m).unwrap_or(m);
                    Known::sized(upper, ks.iter().map(|k| low_zeros(*k)).min().unwrap_or(0), m)
                }
                Ac::Mul => {
                    let upper = ks.iter().try_fold(1u128, |acc, k| acc.checked_mul(k.upper)).filter(|&p| p <= m).unwrap_or(m);
                    Known::sized(upper, ks.iter().map(|k| low_zeros(*k)).fold(0u32, |a, z| a.saturating_add(z)).min(127), m)
                }
            }
        }
    }
}

/// The value of an element of the algebra table in `bits` bits.
fn element(e: Elem, bits: u32) -> u128 {
    match e {
        Elem::Zero => 0,
        Elem::One => 1,
        Elem::AllOnes => mask(bits),
        Elem::SignedMin => 1u128 << (bits - 1),
        Elem::SignedMax => (1u128 << (bits - 1)) - 1,
    }
}

/// What else the class that holds `node` is.
/// What else the class that holds `node` is.
pub fn rewrites<'t>(g: &EGraph<'_>, class: Id, node: &Node<'_>, limits: &Limits, grow: bool, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    match node {
        Node::Leaf(_) | Node::Const(_) => {}
        Node::Neg(x) => {
            // -x is -1 * x: what a product knows (distributing, folding, factoring) then applies
            out.push(mk.ac(Ac::Mul, &[Term::Const(mask(g.bits())), Term::Id(*x)]));
        }
        Node::Shift(op, a, b) => shift(g, *op, *a, *b, mk, out),
        // a node that reads the class it is in (`x + 0` in the class of `x`) says nothing the graph does not already hold, and rewriting it only makes a bigger copy of the class each round
        Node::Ac(_, kids) if kids.iter().any(|&k| g.find(k) == class) => {}
        Node::Ac(op, kids) => {
            ac(g, class, *op, kids, limits, grow, mk, out);
        }
    }
}

fn shift<'t>(g: &EGraph<'_>, op: Shift, a: Id, b: Id, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let bits = g.bits();
    let Some(k) = g.const_of(b) else { return };
    if let Some(c) = g.const_of(a) {
        if let Some(v) = eval_shift(op, c, k, bits) {
            out.push(Term::Const(v));
        }
        return;
    }
    // a value that is smaller than what it is shifted out by or divided by is nothing, and one smaller than what it is divided into is itself
    match op {
        Shift::ShrU if k < bits as u128 && mk.known(g, a).maybe >> k == 0 => {
            out.push(Term::Const(0));
            return;
        }
        // an arithmetic shift of a value whose top bit is not set is a logical one (the same value; the bits it knows are then known to the rules)
        Shift::ShrS if k > 0 && k < bits as u128 && mk.known(g, a).maybe >> (bits - 1) == 0 => {
            out.push(mk.shift(Shift::ShrU, Term::Id(a), Term::Const(k)));
            return;
        }
        Shift::DivU if k > 0 && mk.bound(g, a) < k => {
            out.push(Term::Const(0));
            return;
        }
        Shift::RemU if k > 0 && mk.bound(g, a) < k => {
            out.push(Term::Id(a));
            return;
        }
        _ => {}
    }
    match op {
        // a signed division by a power of two is a shift of the value with what makes it round toward zero added, and a remainder is what the division leaves
        Shift::DivS | Shift::RemS => {
            let j = k.trailing_zeros() as u128;
            if k == 0 || bits < 3 {
                return;
            }
            if k == 1 {
                out.push(if op == Shift::DivS { Term::Id(a) } else { Term::Const(0) });
            } else if k.is_power_of_two() && j + 2 <= bits as u128 {
                // (x + ((x >> (bits - 1)) >>> (bits - j))) >> j: the bias is 2^j - 1 for a negative x and 0 for the rest
                let sign = mk.shift(Shift::ShrS, Term::Id(a), Term::Const(bits as u128 - 1));
                let bias = mk.shift(Shift::ShrU, sign, Term::Const(bits as u128 - j));
                let sum = mk.ac(Ac::Add, &[Term::Id(a), bias]);
                let quotient = mk.shift(Shift::ShrS, sum, Term::Const(j));
                out.push(if op == Shift::DivS {
                    quotient
                } else {
                    mk.ac(Ac::Add, &[Term::Id(a), mk.neg(mk.shift(Shift::Shl, quotient, Term::Const(j)))])
                });
            }
        }
        // a division by a power of two is a shift, and a remainder by one is a mask (the divisor is not zero, or there is no op to say)
        Shift::DivU | Shift::RemU => {
            if k == 0 {
                return;
            }
            if k == 1 {
                out.push(if op == Shift::DivU { Term::Id(a) } else { Term::Const(0) });
            } else if k.is_power_of_two() {
                out.push(if op == Shift::DivU {
                    mk.shift(Shift::ShrU, Term::Id(a), Term::Const(k.trailing_zeros() as u128))
                } else {
                    mk.ac(Ac::And, &[Term::Id(a), Term::Const(k - 1)])
                });
            }
        }
        _ if k == 0 => out.push(Term::Id(a)),
        // x << k is x * 2^k: a product can then meet other products and constants
        Shift::Shl if k < bits as u128 => out.push(mk.ac(Ac::Mul, &[Term::Id(a), Term::Const(1u128 << k)])),
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn ac<'t>(g: &EGraph<'_>, class: Id, op: Ac, kids: &[Id], limits: &Limits, grow: bool, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let alg = algebra_of(op.name());
    normalize(g, op, kids, alg, mk, out);
    flatten(g, class, op, kids, mk, out);
    bounded(g, op, kids, mk, out);
    match op {
        Ac::Mul => {
            negation_and_strength(g, kids, mk, out);
            if grow && limits.distribute {
                distribute(g, class, kids, mk, out);
            }
        }
        Ac::Add => {
            repeated(g, kids, mk, out);
            if grow && limits.factor {
                factor(g, kids, mk, out);
            }
        }
        _ => {}
    }
}

/// What the row of the op says of the operands: constants fold into one, the identity goes, the absorbing element
/// swallows the rest, an idempotent op keeps one of two equal operands, and `x ^ x` cancels.
fn normalize<'t>(
    g: &EGraph<'_>,
    op: Ac,
    kids: &[Id],
    alg: Option<&crate::parser::dialects::arith::Algebra>,
    mk: Mk<'t>,
    out: &mut ArenaVec<'t, Term<'t>>,
) {
    let bits = g.bits();
    let Some(alg) = alg else { return };
    let mut folded: Option<u128> = None;
    let mut rest: Ids = Ids::new();
    let mut consts = 0;
    for &k in kids {
        match g.const_of(k) {
            Some(c) => {
                consts += 1;
                folded = Some(match folded {
                    None => c,
                    Some(a) => eval_ac(op, a, c, bits),
                });
            }
            None => rest.push(k),
        }
    }
    let identity = alg.identity.map(|e| element(e, bits));
    let absorbing = alg.absorbing.map(|e| element(e, bits));
    if let (Some(f), Some(a)) = (folded, absorbing) {
        if f == a {
            out.push(Term::Const(a));
            return;
        }
    }
    let mut changed = consts > 1 || kids.len() < 2;
    if folded.is_some() && folded == identity {
        folded = None;
        changed = true;
    }
    rest.sort_unstable();
    if alg.same == Same::Operand {
        let before = rest.len();
        rest.dedup();
        changed |= rest.len() != before;
    }
    if alg.same == Same::Zero {
        // x ^ x is 0, and 0 is the identity: equal operands go in pairs
        let mut kept: Ids = Ids::new();
        for k in rest.iter().copied() {
            if kept.last() == Some(&k) {
                kept.pop();
                changed = true;
            } else {
                kept.push(k);
            }
        }
        rest = kept;
    }
    if !changed {
        return;
    }
    let mut terms = mk.collect(rest.into_iter().map(Term::Id));
    if let Some(f) = folded {
        terms.push(Term::Const(f));
    }
    out.push(match terms.len() {
        0 => Term::Const(identity.unwrap_or(0)),
        1 => terms.pop().expect("one term"),
        _ => mk.ac(op, &terms),
    });
}

/// The operands of the node of op `op` in class `k` that has the most (the flattest form of it). Forms of one class are the
/// same value, so flattening against one of them says all that flattening against each would; taking each makes the
/// number of rewrites the product of the forms of the operands.
fn flattest<'a>(g: &EGraph<'a>, k: Id, op: Ac) -> Option<&'a [Id]> {
    let mut best: Option<&'a [Id]> = None;
    for node in g.nodes(k) {
        if let Node::Ac(inner, ks) = node {
            if *inner == op && ks.len() >= 2 && best.is_none_or(|b| ks.len() > b.len()) {
                best = Some(ks);
            }
        }
    }
    best
}

/// What is known of the bits of an operand makes of a mask, an or, a minimum or a maximum with a constant: `x & c` is `x` when `x` has no bit outside `c` and `0` when it has
/// none inside, `x | c` is `x` when `x` has all the bits of `c` and `c` when `c` has all of `x`, `min(x, c)` is `x` when `x` is at most `c`, and `max(x, c)` is `c`.
fn bounded<'t>(g: &EGraph<'_>, op: Ac, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    if !matches!(op, Ac::And | Ac::Or | Ac::MinU | Ac::MaxU) {
        return;
    }
    let Some(at) = kids.iter().position(|&k| g.const_of(k).is_some()) else {
        return;
    };
    let c = g.const_of(kids[at]).expect("found as a constant");
    let others: Ids = kids.iter().enumerate().filter(|&(i, _)| i != at).map(|(_, &k)| k).collect();
    if others.is_empty() {
        return;
    }
    let rest = |mk: Mk<'t>| -> Term<'t> {
        if others.len() == 1 { Term::Id(others[0]) } else { mk.ac(op, &mk.collect(others.iter().map(|&k| Term::Id(k)))) }
    };
    let said = |&k: &Id| mk.known(g, k);
    match op {
        Ac::And => {
            // a bit of the mask that no operand can have is no use, and a mask that keeps nothing that an operand can have is zero
            if others.iter().map(said).any(|x| x.maybe & !c == 0) {
                out.push(rest(mk));
            }
            if others.iter().map(said).any(|x| x.maybe & c == 0) {
                out.push(Term::Const(0));
            }
        }
        Ac::Or => {
            // what the constant sets that an operand has already is no use, and a constant that has every bit an operand can have is the answer
            if others.iter().map(said).any(|x| c & !x.must == 0) {
                out.push(rest(mk));
            }
            if others.iter().map(said).all(|x| x.maybe & !c == 0) {
                out.push(Term::Const(c));
            }
        }
        Ac::MinU => {
            if others.iter().any(|&k| mk.bound(g, k) <= c) {
                out.push(rest(mk));
            }
        }
        _ => {
            if others.iter().all(|&k| mk.bound(g, k) <= c) {
                out.push(Term::Const(c));
            }
        }
    }
}

/// `a + (b + c)` is `a + b + c`: a node of the same op in an operand's class gives its operands to this one.
///
/// Every operand that is itself a node of this op gives its operands, and so on down, in one step (a chain of `k` products would otherwise be flattened one
/// level a round and leave a form of every length behind), as long as the node stays within a budget of operands ([`FAN_IN`] times two while it is made, and
/// [`FAN_IN`] when it is said). What does not fit is left as it is, which makes a window of a long chain, and the next round, which reads the widest form each
/// class has, a wider one. The walk is a stack of its own, in the order a recursion would visit: a node takes a bounded number of steps and nothing recurses.
fn flatten<'t>(g: &EGraph<'_>, _class: Id, op: Ac, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let mut flat: ArenaVec<'t, Id> = ArenaVec::with_capacity_in(FAN_IN * 3, mk.bump);
    let mut changed = false;
    // classes still to look at, with how far down each is: the next to look at is the last
    let mut work: ArenaVec<'t, (Id, u8)> = ArenaVec::with_capacity_in(64, mk.bump);
    for &k in kids {
        work.push((k, 0));
        while let Some((class, depth)) = work.pop() {
            match flattest(g, class, op) {
                Some(ks) if depth < 32 && flat.len() + ks.len() <= FAN_IN * 2 => {
                    changed |= depth == 0;
                    for &inner in ks.iter().rev() {
                        work.push((inner, depth + 1));
                    }
                }
                _ => flat.push(class),
            }
        }
    }
    if changed && (2..=FAN_IN).contains(&flat.len()) {
        let terms = mk.collect(flat.iter().map(|&k| Term::Id(k)));
        out.push(mk.ac(op, &terms));
    }
}

/// `k * (a + b)` is `k*a + k*b`.
fn distribute<'t>(g: &EGraph<'_>, class: Id, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    for (i, &k) in kids.iter().enumerate() {
        if out.len() > PER_NODE {
            return;
        }
        let Some(ss) = flattest(g, k, Ac::Add) else { continue };
        if ss.len() > DISTRIBUTE_OVER {
            continue;
        }
        let others: Ids = kids
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &k)| k)
            .collect();
        // only where it can pay: where it makes something fold (a product by a constant of a sum with a constant, `3 * (x + 5)` is `3x + 15`), or where the
        // product is a term of a sum that has a term to cancel against (`a*(b + c) - a*b`). Anywhere else it makes a bigger graph for nothing.
        if others.is_empty() {
            continue;
        }
        let folds = others.iter().any(|&o| g.const_of(o).is_some()) && ss.iter().any(|&s| g.const_of(s).is_some());
        if !folds && !cancels(g, class, &others, ss) {
            continue;
        }
        let terms = mk.collect(ss.iter().map(|&s| {
            let mut factors = mk.collect(others.iter().map(|&o| Term::Id(o)));
            factors.push(Term::Id(s));
            mk.ac(Ac::Mul, &factors)
        }));
        out.push(mk.ac(Ac::Add, &terms));
    }
}

/// Whether the product `class` (of `others` and a sum of `parts`) is a term of a sum that has a term to cancel against: `others` times one of the parts, with a constant
/// (a sign) or not. That is what `a*(b + c) - a*b` is, and distributing it is what lets the two meet; a sum whose terms only share a factor with the product is
/// what factoring makes, and distributing it again is a loop.
fn cancels(g: &EGraph<'_>, class: Id, others: &[Id], parts: &[Id]) -> bool {
    // whether a product `fs` is `others` times one of `parts`, with constants (a sign) or not
    let meets = |fs: &[Id]| -> bool {
        let mut rest: SmallVec<[Id; 8]> = fs.iter().map(|&f| g.find(f)).filter(|&f| g.const_of(f).is_none()).collect();
        for &o in others {
            match rest.iter().position(|&f| f == g.find(o)) {
                Some(at) => {
                    rest.remove(at);
                }
                None => return false,
            }
        }
        rest.len() == 1 && parts.iter().any(|&p| g.find(p) == rest[0])
    };
    // only the first few that read it: a product has a sum to meet among them or not at all, and a class read by many (a ladder of forms) is not worth walking
    for reader in g.readers(class).take(READERS) {
        for node in g.nodes(reader).iter().take(READERS) {
            let Node::Ac(Ac::Add, kids) = node else { continue };
            // a sum of a few terms: a long one has too many ways to meet to look at them all
            if kids.len() > FACTOR_TERMS || !kids.iter().any(|&k| g.find(k) == class) {
                continue;
            }
            for &q in kids.iter().filter(|&&q| g.find(q) != class) {
                for form in g.nodes(q).iter().take(READERS) {
                    if let Node::Ac(Ac::Mul, fs) = form {
                        if meets(fs) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// A product with `-1` among its factors is a negation, and a product by a power of two is a shift
/// (and `x * 2` is `x + x`): the same value, cheaper to compute.
fn negation_and_strength<'t>(g: &EGraph<'_>, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let bits = g.bits();
    let (mut minus_one, mut power) = (None, None);
    for (i, &k) in kids.iter().enumerate() {
        if let Some(c) = g.const_of(k) {
            if c == mask(bits) && bits > 1 {
                minus_one = Some(i);
            } else if c > 1 && c.is_power_of_two() {
                power = Some((i, c.trailing_zeros()));
            }
        }
    }
    let others = |skip: usize| -> Terms<'t> {
        mk.collect(kids.iter().enumerate().filter(|&(j, _)| j != skip).map(|(_, &k)| Term::Id(k)))
    };
    if let Some(i) = minus_one {
        let mut rest = others(i);
        let inner = match rest.len() {
            0 => return,
            1 => rest.pop().expect("one"),
            _ => mk.ac(Ac::Mul, &rest),
        };
        out.push(mk.neg(inner));
    }
    if let Some((i, k)) = power {
        let mut rest = others(i);
        if rest.len() == 1 {
            let x = rest.pop().expect("one");
            out.push(mk.shift(Shift::Shl, x, Term::Const(k as u128)));
            if k == 1 {
                out.push(mk.ac(Ac::Add, &[x, x]));
            }
        }
    }
}

/// `x + x + y` is `2 * x + y`.
fn repeated<'t>(g: &EGraph<'_>, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let mut i = 0;
    while i < kids.len() {
        let mut j = i;
        while j < kids.len() && kids[j] == kids[i] {
            j += 1;
        }
        let count = j - i;
        if count > 1 {
            let mut terms = mk.collect(kids[..i].iter().chain(&kids[j..]).map(|&k| Term::Id(k)));
            terms.push(mk.ac(
                Ac::Mul,
                &[Term::Id(kids[i]), Term::Const(count as u128 & mask(g.bits()))],
            ));
            out.push(mk.ac(Ac::Add, &terms));
        }
        i = j;
    }
}

/// The factors of a term of a sum: the operands of a product in its class (one at a time), or the class itself.
fn factor_views(g: &EGraph<'_>, term: Id) -> SmallVec<[Ids; 4]> {
    let mut views: SmallVec<[Ids; 4]> = SmallVec::new();
    views.push(SmallVec::from_slice(&[term]));
    for node in g.nodes(term) {
        if let Node::Ac(Ac::Mul, fs) = node {
            if views.len() > FACTOR_VIEWS {
                break;
            }
            views.push(SmallVec::from_slice(fs));
        }
    }
    views
}

/// `a*b + a*c` is `a * (b + c)`: a factor that two terms of a sum share is taken out of both.
fn factor<'t>(g: &EGraph<'_>, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    if kids.len() > FACTOR_TERMS {
        return;
    }
    for i in 0..kids.len() {
        for j in i + 1..kids.len() {
            if out.len() > PER_NODE {
                return;
            }
            for view_i in factor_views(g, kids[i]) {
                for view_j in factor_views(g, kids[j]) {
                    for (pi, &f) in view_i.iter().enumerate() {
                        // a constant is not worth a product of its own, and one operand alone is no factoring
                        if view_i.len() < 2 && view_j.len() < 2 {
                            continue;
                        }
                        let Some(pj) = view_j.iter().position(|&x| g.find(x) == g.find(f)) else {
                            continue;
                        };
                        let remainder = |view: &[Id], skip: usize| -> Term<'t> {
                            let mut rest = mk.collect(view.iter().enumerate().filter(|&(p, _)| p != skip).map(|(_, &k)| Term::Id(k)));
                            match rest.len() {
                                0 => Term::Const(1),
                                1 => rest.pop().expect("one"),
                                _ => mk.ac(Ac::Mul, &rest),
                            }
                        };
                        let sum = mk.ac(Ac::Add, &[remainder(&view_i, pi), remainder(&view_j, pj)]);
                        let product = mk.ac(Ac::Mul, &[Term::Id(f), sum]);
                        let mut terms = mk.collect(kids.iter().enumerate().filter(|&(p, _)| p != i && p != j).map(|(_, &k)| Term::Id(k)));
                        terms.push(product);
                        out.push(if terms.len() == 1 {
                            terms.pop().expect("one")
                        } else {
                            mk.ac(Ac::Add, &terms)
                        });
                    }
                }
            }
        }
    }
}

/// How far the loop went.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Stats {
    pub iterations: usize,
    /// The graph stopped growing: nothing new can be found.
    pub saturated: bool,
    pub nodes: usize,
    pub classes: usize,
    /// Where the time went: looking for rewrites, adding what was found, and making the graph consistent.
    pub scan: std::time::Duration,
    pub apply: std::time::Duration,
    pub rebuild: std::time::Duration,
    /// For each round: the classes it looked at, the rewrites it found, and the nodes the graph had after it.
    pub rounds: Vec<(usize, usize, usize)>,
    /// What the cheapest form cost after each round (when the loop was given a way to say).
    pub costs: Vec<u32>,
    /// (test builds) what each phase asked of the system allocator: allocations
    pub allocs: [u64; 3],
}

/// How far the loop may go, and which of the rules that make a graph grow it runs.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub iterations: usize,
    pub nodes: usize,
    pub distribute: bool,
    pub factor: bool,
}

impl Limits {
    /// The same limits with the rules that make a graph grow switched.
    pub fn with_rules(self, distribute: bool, factor: bool) -> Self {
        Limits { distribute, factor, ..self }
    }

    /// The limits for a graph that starts with `initial` nodes: a graph may grow to a few times what it was given, so a
    /// small expression is not searched as deep as a big one is allowed to.
    ///
    /// Measured on random expressions: 32 times the input and 8 rounds finds nearly all of what 64 times and 16 rounds do, in a
    /// fifth of the time; the time of a graph is linear in its input up to this bound (`measure_scaling`).
    pub fn scaled(initial: usize, per_node: usize) -> Self {
        Limits {
            nodes: (initial * per_node).clamp(400, 20_000),
            ..Limits::default()
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            iterations: 8,
            nodes: 500,
            distribute: true,
            factor: true,
        }
    }
}

/// Runs the rules until the graph stops changing or a limit is reached.
/// How many cycles (the cheap rules to the end, then one round of the rules that grow the graph) may pass without the cheapest form
/// getting cheaper before the loop stops.
pub const PATIENCE: usize = 2;

pub fn saturate(g: &mut EGraph<'_>, limits: Limits) -> Stats {
    saturate_measured(g, limits, usize::MAX, &mut |_| 0)
}

/// [`saturate`], and after each cycle `cost` says what the cheapest form costs now: the loop stops when that has not gone down for a few cycles,
/// because what it still finds is not paying for the time it takes.
pub fn saturate_measured(g: &mut EGraph<'_>, limits: Limits, patience: usize, cost: &mut dyn FnMut(&EGraph<'_>) -> u32) -> Stats {
    use std::time::Instant;
    let mut stats = Stats::default();
    g.rebuild();
    // what it may grow to, as far as it is likely to: a graph that stays small does not take the room of the limit
    g.reserve(limits.nodes.min(g.node_count() * 8));
    // the rules that shrink or keep a graph (folding, identities, flattening, strength) run until they find nothing
    // new; only then the ones that make it grow (distributing, factoring), and then the first ones again on what
    // those made. A graph that is run to the end by the first rules never pays for the others.
    // what the rules make while they look (the terms) is in an arena of its own that is emptied after each round, and returns its memory to the pool
    let mut scratch = g.bump().scratch();
    let (mut since_cheap, mut since_grow) = (0, 0);
    let mut grow = false;
    let mut best = u32::MAX;
    let mut stale = 0;
    for _ in 0..limits.iterations * 2 {
        scratch.reset();
        #[cfg(test)]
        let mark = super::tests::counting::now().0;
        let round = g.advance();
        let started = Instant::now();
        let mut dirty = ArenaVec::new_in(&scratch);
        g.changed_since_in(if grow { since_grow } else { since_cheap }, &mut dirty);
        if dirty.is_empty() {
            if grow {
                stats.saturated = true;
                break;
            }
            grow = true;
            continue;
        }
        let size = g.node_count();
        let seen = if grow { since_grow } else { since_cheap };
        let bounds = Bounds::new();
        let mk = Mk::new(&scratch, &bounds);
        let mut found: ArenaVec<'_, (Id, Term<'_>)> = ArenaVec::new_in(&scratch);
        let mut produced: ArenaVec<'_, Term<'_>> = ArenaVec::new_in(&scratch);
        for &class in dirty.iter() {
            for node in g.fresh_nodes(class, seen) {
                rewrites(g, class, node, &limits, grow, mk, &mut produced);
                for &term in produced.iter() {
                    found.push((class, term));
                }
                produced.clear();
            }
            // a rewrite that would not fit in the graph is not worth finding
            if found.len() + size > limits.nodes * 2 {
                break;
            }
        }
        stats.iterations += 1;
        stats.scan += started.elapsed();
        #[cfg(test)]
        {
            stats.allocs[0] += super::tests::counting::now().0 - mark;
        }
        #[cfg(test)]
        let mark = super::tests::counting::now().0;
        let started = Instant::now();
        let before = (size, g.class_count());
        let made = g.made();
        let found_len = found.len();
        for &(class, term) in found.iter() {
            if size + (g.made() - made) > limits.nodes {
                break;
            }
            let id = add_term(g, &term);
            g.union(class, id);
        }
        stats.apply += started.elapsed();
        #[cfg(test)]
        {
            stats.allocs[1] += super::tests::counting::now().0 - mark;
        }
        #[cfg(test)]
        let mark = super::tests::counting::now().0;
        let started = Instant::now();
        g.rebuild();
        stats.rebuild += started.elapsed();
        #[cfg(test)]
        {
            stats.allocs[2] += super::tests::counting::now().0 - mark;
        }
        stats.rounds.push((dirty.len(), found_len, g.node_count()));
        let unchanged = (g.node_count(), g.class_count()) == before;
        since_cheap = round - 1;
        if grow {
            since_grow = round - 1;
            if unchanged {
                stats.saturated = true;
                break;
            }
            grow = false;
        } else if unchanged {
            // the cheap rules are done: this is what the graph is worth before the ones that make it grow, or after the last of them
            let now = cost(g);
            stats.costs.push(now);
            if now < best {
                best = now;
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    break;
                }
            }
            grow = true;
        }
        if g.node_count() > limits.nodes {
            break;
        }
    }
    stats.nodes = g.node_count();
    stats.classes = g.class_count();
    stats
}
