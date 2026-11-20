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

use super::graph::{Ac, CastKind, EGraph, Id, Node, Pred, Shift, eval_ac, eval_shift, mask, signed};
use crate::parser::dialects::arith::{Elem, Same, algebra_of};

/// An expression to add to the graph: classes that are there, and nodes made of them. The operands of a node are in the arena of the round
/// that found it (a [`Mk`]), so a term is two words and a slice, and a rewrite allocates nothing from the system.
#[derive(Debug, Clone, Copy)]
pub enum Term<'t> {
    Id(Id),
    /// A number of this many bits.
    Const(u128, u32),
    Neg(&'t Term<'t>),
    Ac(Ac, &'t [Term<'t>]),
    Shift(Shift, &'t Term<'t>, &'t Term<'t>),
    Cast(CastKind, &'t Term<'t>, u32),
    Cmp(Pred, &'t Term<'t>, &'t Term<'t>),
    Select(&'t Term<'t>, &'t Term<'t>, &'t Term<'t>),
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

    fn cast(&self, kind: CastKind, x: Term<'t>, to: u32) -> Term<'t> {
        Term::Cast(kind, self.bump.alloc(x), to)
    }

    fn cmp(&self, pred: Pred, a: Term<'t>, b: Term<'t>) -> Term<'t> {
        Term::Cmp(pred, self.bump.alloc(a), self.bump.alloc(b))
    }

    fn select(&self, c: Term<'t>, a: Term<'t>, b: Term<'t>) -> Term<'t> {
        Term::Select(self.bump.alloc(c), self.bump.alloc(a), self.bump.alloc(b))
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
        Term::Const(c, bits) => g.konst(*c, *bits),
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
        Term::Cast(kind, x, to) => {
            let x = add_term(g, x);
            g.add(Node::Cast(*kind, x, *to as u8))
        }
        Term::Cmp(pred, a, b) => {
            let (a, b) = (add_term(g, a), add_term(g, b));
            g.add(Node::Cmp(*pred, a, b))
        }
        Term::Select(c, a, b) => {
            let (c, a, b) = (add_term(g, c), add_term(g, a), add_term(g, b));
            g.add(Node::Select(c, a, b))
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
    let n = g.id_bound();
    let mut table: ArenaVec<'b, Known> = ArenaVec::with_capacity_in(n, bump);
    for c in 0..n {
        table.push(Known::nothing(mask(g.width(c as Id))));
    }
    for _ in 0..3 {
        let mut changed = false;
        for c in 0..n {
            if g.find(c as Id) != c as Id {
                continue;
            }
            let bits = g.width(c as Id);
            for node in g.nodes(c as Id) {
                let said = node_known(g, node, &table, bits);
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

/// The bits `from..to`: what an extension of a number of `from` bits to `to` bits adds.
fn high_bits(from: u32, to: u32) -> u128 {
    mask(to) & !mask(from)
}

fn node_known(g: &EGraph<'_>, node: &Node<'_>, table: &[Known], bits: u32) -> Known {
    let of = |k: Id| table[g.find(k) as usize];
    let m = mask(bits);
    match node {
        Node::Leaf(l) => {
            let (maybe, must) = g.leaf_bits(*l);
            let upper = g.leaf_bound(*l);
            Known { upper, maybe: maybe & ceil_mask(upper), must }
        }
        Node::Const(c, _) => Known { upper: *c, maybe: *c, must: *c },
        // -x has the zeros at the low end that x has, and is zero when x is
        Node::Neg(x) => {
            let k = of(*x);
            if k.maybe == 0 {
                Known { upper: 0, maybe: 0, must: 0 }
            } else {
                Known { upper: m, maybe: m & !((1u128 << low_zeros(k).min(127)) - 1), must: 0 }
            }
        }
        Node::Cast(kind, x, to) => {
            let (k, from, to) = (of(*x), g.width(*x), u32::from(*to));
            match kind {
                CastKind::ExtU => k,
                // a number whose top bit cannot be set is extended with zeros, and one that may be, with whatever the top bit is
                CastKind::ExtS if k.maybe >> (from - 1) == 0 => k,
                CastKind::ExtS => Known {
                    upper: mask(to),
                    maybe: k.maybe | high_bits(from, to),
                    must: k.must | if k.must >> (from - 1) & 1 == 1 { high_bits(from, to) } else { 0 },
                },
                CastKind::Trunc => {
                    let mt = mask(to);
                    Known { upper: if k.upper <= mt { k.upper } else { mt }, maybe: k.maybe & mt, must: k.must & mt }
                }
            }
        }
        Node::Cmp(..) => Known { upper: 1, maybe: 1, must: 0 },
        Node::Select(_, a, b) => {
            let (x, y) = (of(*a), of(*b));
            Known { upper: x.upper.max(y.upper), maybe: x.maybe | y.maybe, must: x.must & y.must }
        }
        Node::Shift(op, a, b) => {
            let x = of(*a);
            let k = g.const_of(*b);
            // a signed division or remainder of a number that cannot be negative is the unsigned one
            let op = match op {
                Shift::DivS if x.maybe >> (bits - 1) == 0 => &Shift::DivU,
                Shift::RemS if x.maybe >> (bits - 1) == 0 => &Shift::RemU,
                other => other,
            };
            match (op, k) {
                (Shift::ShrU, Some(k)) if k < bits as u128 => Known { upper: x.upper >> k, maybe: x.maybe >> k, must: x.must >> k },
                (Shift::Shl, Some(k)) if k < bits as u128 => {
                    let upper = x.upper.checked_shl(k as u32).filter(|&u| u <= m && u >> k == x.upper).unwrap_or(m);
                    Known { upper, maybe: (x.maybe << k) & m, must: (x.must << k) & m }
                }
                // an arithmetic shift of a number that cannot be negative is a shift of the bits
                (Shift::ShrS, Some(k)) if k < bits as u128 && x.maybe >> (bits - 1) == 0 => Known { upper: x.upper >> k, maybe: x.maybe >> k, must: x.must >> k },
                // and of one that may be, a shift of the bits with the top ones copied (a one at the top stays one)
                (Shift::ShrS, Some(k)) if k > 0 && k < bits as u128 => {
                    let top = high_bits(bits - k as u32, bits);
                    Known { upper: m, maybe: (x.maybe >> k) | top, must: (x.must >> k) | if x.must >> (bits - 1) & 1 == 1 { top } else { 0 } }
                }
                (Shift::DivU, Some(d)) if d > 0 => Known::sized(x.upper / d, 0, m),
                (Shift::RemU, Some(d)) if d > 0 && d.is_power_of_two() => Known { upper: x.upper.min(d - 1), maybe: x.maybe & (d - 1), must: x.must & (d - 1) },
                (Shift::RemU, Some(d)) if d > 0 => Known::sized(x.upper.min(d - 1), 0, m),
                // a signed remainder by a positive constant is less than it in size: its bits are the low ones, and the sign of the dividend above them
                (Shift::RemS, Some(1)) => Known { upper: 0, maybe: 0, must: 0 },
                (Shift::RemS, Some(d)) if d > 0 && d < 1u128 << (bits - 1) => {
                    let w = 128 - (d - 1).leading_zeros();
                    Known { upper: m, maybe: ceil_mask(d - 1) | high_bits(w, bits), must: 0 }
                }
                // a left shift by an amount not known keeps the zeros at the low end of what is shifted
                (Shift::Shl, None) => Known { upper: m, maybe: m & !((1u128 << low_zeros(x).min(127)) - 1), must: 0 },
                (Shift::ShrS, None) if x.maybe >> (bits - 1) == 0 => Known::sized(x.upper, 0, m),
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
        Node::Leaf(_) | Node::Const(..) => {}
        Node::Cast(kind, x, to) => cast(g, *kind, *x, u32::from(*to), grow, mk, out),
        Node::Cmp(pred, a, b) => compare(g, *pred, *a, *b, mk, out),
        Node::Select(c, a, b) => select(g, *c, *a, *b, mk, out),
        Node::Neg(x) => {
            // -x is -1 * x: what a product knows (distributing, folding, factoring) then applies
            let bits = g.width(class);
            out.push(mk.ac(Ac::Mul, &[Term::Const(mask(bits), bits), Term::Id(*x)]));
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
    let bits = g.width(a);
    let Some(k) = g.const_of(b) else { return };
    if let Some(c) = g.const_of(a) {
        if let Some(v) = eval_shift(op, c, k, bits) {
            out.push(Term::Const(v, bits));
        }
        return;
    }
    // a value that is smaller than what it is shifted out by or divided by is nothing, and one smaller than what it is divided into is itself
    match op {
        Shift::ShrU if k < bits as u128 && mk.known(g, a).maybe >> k == 0 => {
            out.push(Term::Const(0, bits));
            return;
        }
        // an arithmetic shift of a value whose top bit is not set is a logical one (the same value; the bits it knows are then known to the rules)
        Shift::ShrS if k > 0 && k < bits as u128 && mk.known(g, a).maybe >> (bits - 1) == 0 => {
            out.push(mk.shift(Shift::ShrU, Term::Id(a), Term::Const(k, bits)));
            return;
        }
        Shift::DivU if k > 0 && mk.bound(g, a) < k => {
            out.push(Term::Const(0, bits));
            return;
        }
        Shift::RemU if k > 0 && mk.bound(g, a) < k => {
            out.push(Term::Id(a));
            return;
        }
        _ => {}
    }
    match op {
        // a signed division or remainder is not rewritten: the sequence of shifts it would become is what the back ends make of it themselves, and they know the
        // idioms that use it (`x % 2 == 1`); here it is only folded, and what is known of it is known
        Shift::DivS | Shift::RemS => {}
        // a division by a power of two is a shift, and a remainder by one is a mask (the divisor is not zero, or there is no op to say)
        Shift::DivU | Shift::RemU => {
            if k == 0 {
                return;
            }
            if k == 1 {
                out.push(if op == Shift::DivU { Term::Id(a) } else { Term::Const(0, bits) });
            } else if k.is_power_of_two() {
                out.push(if op == Shift::DivU {
                    mk.shift(Shift::ShrU, Term::Id(a), Term::Const(k.trailing_zeros() as u128, bits))
                } else {
                    mk.ac(Ac::And, &[Term::Id(a), Term::Const(k - 1, bits)])
                });
            }
        }
        _ if k == 0 => out.push(Term::Id(a)),
        // x << k is x * 2^k: a product can then meet other products and constants
        Shift::Shl if k < bits as u128 => out.push(mk.ac(Ac::Mul, &[Term::Id(a), Term::Const(1u128 << k, bits)])),
        _ => {}
    }
}

/// A change of width: of a number, it is a number; of a change of width, it is one change (or none); of arithmetic, a truncation is the arithmetic of the truncated.
fn cast<'t>(g: &EGraph<'_>, kind: CastKind, x: Id, to: u32, grow: bool, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let from = g.width(x);
    if let Some(c) = g.const_of(x) {
        out.push(Term::Const(
            match kind {
                CastKind::ExtU => c,
                CastKind::ExtS => signed(c, from) as u128 & mask(to),
                CastKind::Trunc => c & mask(to),
            },
            to,
        ));
        return;
    }
    // a sign extension of a number that cannot be negative is a zero extension: the same number, and what the rules know of zero extensions is then known
    if kind == CastKind::ExtS && mk.known(g, x).maybe >> (from - 1) == 0 {
        out.push(mk.cast(CastKind::ExtU, Term::Id(x), to));
    }
    for inner in g.nodes(x).iter().take(READERS) {
        match *inner {
            Node::Cast(k2, y, _) => {
                let wy = g.width(y);
                match (kind, k2) {
                    // the low bits of an extension: the number, a truncation of it, or an extension of it
                    (CastKind::Trunc, CastKind::ExtU | CastKind::ExtS) => out.push(if to == wy {
                        Term::Id(y)
                    } else if to < wy {
                        mk.cast(CastKind::Trunc, Term::Id(y), to)
                    } else {
                        mk.cast(k2, Term::Id(y), to)
                    }),
                    (CastKind::Trunc, CastKind::Trunc) => out.push(mk.cast(CastKind::Trunc, Term::Id(y), to)),
                    (CastKind::ExtU, CastKind::ExtU) | (CastKind::ExtS, CastKind::ExtS) => out.push(mk.cast(kind, Term::Id(y), to)),
                    // a sign extension of a zero extension is a zero extension (the top bit is zero)
                    (CastKind::ExtS, CastKind::ExtU) => out.push(mk.cast(CastKind::ExtU, Term::Id(y), to)),
                    _ => {}
                }
            }
            // arithmetic that is done in the wide width and read in the narrow one is done in the narrow one (the low bits of a sum, a product,
            // a mask, an or, an xor, a negation, a left shift or a select depend on the low bits only)
            Node::Ac(op @ (Ac::Add | Ac::Mul | Ac::And | Ac::Or | Ac::Xor), kids) if kind == CastKind::Trunc && grow && kids.len() <= 4 => {
                let narrowed = mk.collect(kids.iter().map(|&k| mk.cast(CastKind::Trunc, Term::Id(k), to)));
                out.push(mk.ac(op, &narrowed));
            }
            Node::Shift(Shift::Shl, a, b) if kind == CastKind::Trunc && grow => {
                if let Some(k) = g.const_of(b).filter(|&k| k < to as u128) {
                    out.push(mk.shift(Shift::Shl, mk.cast(CastKind::Trunc, Term::Id(a), to), Term::Const(k, to)));
                }
            }
            Node::Neg(y) if kind == CastKind::Trunc && grow => out.push(mk.neg(mk.cast(CastKind::Trunc, Term::Id(y), to))),
            Node::Select(c, a, b) if kind == CastKind::Trunc && grow => {
                out.push(mk.select(Term::Id(c), mk.cast(CastKind::Trunc, Term::Id(a), to), mk.cast(CastKind::Trunc, Term::Id(b), to)));
            }
            _ => {}
        }
    }
}

/// A comparison: of two numbers it is a bit; of what is known of the bits of both it may be decided; and it says the same the other way round.
fn compare<'t>(g: &EGraph<'_>, pred: Pred, a: Id, b: Id, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let bits = g.width(a);
    let bit = |v: bool| Term::Const(u128::from(v), 1);
    if let (Some(x), Some(y)) = (g.const_of(a), g.const_of(b)) {
        out.push(bit(pred.eval(x, y, bits)));
        return;
    }
    if g.find(a) == g.find(b) {
        out.push(bit(matches!(pred, Pred::Eq | Pred::Sle | Pred::Sge | Pred::Ule | Pred::Uge)));
        return;
    }
    // the same comparison with the operands the other way round (a form a select of it is matched against)
    if !matches!(pred, Pred::Eq | Pred::Ne) {
        out.push(mk.cmp(pred.swapped(), Term::Id(b), Term::Id(a)));
    }
    let (ka, kb) = (mk.known(g, a), mk.known(g, b));
    // numbers that cannot be negative are compared as the unsigned numbers they are
    if ka.maybe >> (bits - 1) == 0 && kb.maybe >> (bits - 1) == 0 {
        let unsigned = match pred {
            Pred::Slt => Some(Pred::Ult),
            Pred::Sle => Some(Pred::Ule),
            Pred::Sgt => Some(Pred::Ugt),
            Pred::Sge => Some(Pred::Uge),
            _ => None,
        };
        if let Some(u) = unsigned {
            out.push(mk.cmp(u, Term::Id(a), Term::Id(b)));
        }
    }
    // the least and the most each can be: the bits that are one, and the bound
    let (low_a, up_a, low_b, up_b) = (ka.must, ka.upper, kb.must, kb.upper);
    let decided = match pred {
        Pred::Ult if up_a < low_b => Some(true),
        Pred::Ult if low_a >= up_b => Some(false),
        Pred::Ule if up_a <= low_b => Some(true),
        Pred::Ule if low_a > up_b => Some(false),
        Pred::Ugt if low_a > up_b => Some(true),
        Pred::Ugt if up_a <= low_b => Some(false),
        Pred::Uge if low_a >= up_b => Some(true),
        Pred::Uge if up_a < low_b => Some(false),
        // equal numbers have the same bits: one that has a bit the other cannot, or that is out of the other's range, is not equal
        Pred::Eq | Pred::Ne if (ka.must & !kb.maybe) != 0 || (kb.must & !ka.maybe) != 0 || up_a < low_b || up_b < low_a => Some(pred == Pred::Ne),
        _ => None,
    };
    if let Some(v) = decided {
        out.push(bit(v));
    }
    // the same comparison of what was widened: in the width it was (both zero-extended from one width, or one and a number that fits)
    for na in g.nodes(a).iter().take(READERS) {
        let Node::Cast(CastKind::ExtU, x, _) = *na else { continue };
        let wx = g.width(x);
        let unsigned = match pred {
            Pred::Slt => Pred::Ult,
            Pred::Sle => Pred::Ule,
            Pred::Sgt => Pred::Ugt,
            Pred::Sge => Pred::Uge,
            other => other,
        };
        if let Some(c) = g.const_of(b).filter(|&c| c <= mask(wx)) {
            out.push(mk.cmp(unsigned, Term::Id(x), Term::Const(c, wx)));
        }
        for nb in g.nodes(b).iter().take(READERS) {
            if let Node::Cast(CastKind::ExtU, y, _) = *nb {
                if g.width(y) == wx {
                    out.push(mk.cmp(unsigned, Term::Id(x), Term::Id(y)));
                }
            }
        }
    }
}

/// A select: on a constant it is an arm; of one value twice it is the value; of a bit it is a logic op; of a comparison of what it picks between it is a
/// minimum or a maximum.
fn select<'t>(g: &EGraph<'_>, c: Id, a: Id, b: Id, mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let bits = g.width(a);
    if let Some(k) = g.const_of(c) {
        out.push(Term::Id(if k & 1 == 1 { a } else { b }));
        return;
    }
    if g.find(a) == g.find(b) {
        out.push(Term::Id(a));
        return;
    }
    let (ca, cb) = (g.const_of(a), g.const_of(b));
    if bits == 1 {
        match (ca, cb) {
            (Some(1), Some(0)) => out.push(Term::Id(c)),
            (Some(0), Some(1)) => out.push(mk.ac(Ac::Xor, &[Term::Id(c), Term::Const(1, 1)])),
            (Some(1), None) => out.push(mk.ac(Ac::Or, &[Term::Id(c), Term::Id(b)])),
            (None, Some(0)) => out.push(mk.ac(Ac::And, &[Term::Id(c), Term::Id(a)])),
            _ => {}
        }
    } else if (ca, cb) == (Some(1), Some(0)) {
        // a bit as a number
        out.push(mk.cast(CastKind::ExtU, Term::Id(c), bits));
    }
    for cmp in g.nodes(c).iter().take(READERS) {
        let Node::Cmp(pred, p, q) = *cmp else { continue };
        let (fa, fb) = (g.find(a), g.find(b));
        let same = (fa, fb) == (g.find(p), g.find(q));
        let flipped = (fa, fb) == (g.find(q), g.find(p));
        if !same && !flipped {
            continue;
        }
        // the comparison says which of the two it is: the smaller, the larger, or (for equal and not equal) one of them
        let (ordered, signed_cmp, wants_small) = match pred {
            Pred::Slt | Pred::Sle => (true, true, true),
            Pred::Sgt | Pred::Sge => (true, true, false),
            Pred::Ult | Pred::Ule => (true, false, true),
            Pred::Ugt | Pred::Uge => (true, false, false),
            Pred::Eq => {
                // when they are equal either is the answer, and otherwise it is the second
                out.push(Term::Id(b));
                continue;
            }
            Pred::Ne => {
                out.push(Term::Id(a));
                continue;
            }
        };
        debug_assert!(ordered);
        // `a` is picked when the comparison holds: the smaller of `p` and `q` when `p < q` picks `p`, and when it picks `q` the larger
        let picks_small = wants_small == same;
        let op = match (signed_cmp, picks_small) {
            (true, true) => Ac::MinS,
            (true, false) => Ac::MaxS,
            (false, true) => Ac::MinU,
            (false, false) => Ac::MaxU,
        };
        out.push(mk.ac(op, &[Term::Id(a), Term::Id(b)]));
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
    let bits = g.width(kids[0]);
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
            out.push(Term::Const(a, bits));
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
        terms.push(Term::Const(f, bits));
    }
    out.push(match terms.len() {
        0 => Term::Const(identity.unwrap_or(0), bits),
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
    let bits = g.width(kids[0]);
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
                out.push(Term::Const(0, bits));
            }
        }
        Ac::Or => {
            // what the constant sets that an operand has already is no use, and a constant that has every bit an operand can have is the answer
            if others.iter().map(said).any(|x| c & !x.must == 0) {
                out.push(rest(mk));
            }
            if others.iter().map(said).all(|x| x.maybe & !c == 0) {
                out.push(Term::Const(c, bits));
            }
        }
        Ac::MinU => {
            if others.iter().any(|&k| mk.bound(g, k) <= c) {
                out.push(rest(mk));
            }
        }
        _ => {
            if others.iter().all(|&k| mk.bound(g, k) <= c) {
                out.push(Term::Const(c, bits));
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
    let bits = g.width(kids[0]);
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
            out.push(mk.shift(Shift::Shl, x, Term::Const(k as u128, bits)));
            if k == 1 {
                out.push(mk.ac(Ac::Add, &[x, x]));
            }
        }
    }
}

/// `x + x + y` is `2 * x + y`.
fn repeated<'t>(g: &EGraph<'_>, kids: &[Id], mk: Mk<'t>, out: &mut ArenaVec<'t, Term<'t>>) {
    let bits = g.width(kids[0]);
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
                &[Term::Id(kids[i]), Term::Const(count as u128 & mask(bits), bits)],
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
    let bits = g.width(kids[0]);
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
                                0 => Term::Const(1, bits),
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

#[cfg(test)]
mod known_tests {
    use super::*;

    /// What is known of `x op y` (a leaf for `x`, a constant or a second leaf for `y`) holds for every pair of values at 6 bits.
    #[test]
    fn known_bits_of_signed_remainders_and_variable_shifts_hold() {
        let bits = 6;
        for op in [Shift::RemS, Shift::DivS, Shift::Shl, Shift::ShrS, Shift::ShrU] {
            for d in std::iter::once(None).chain((0..mask(bits) + 1).map(Some)) {
                let bump = SyncBump::new();
                let mut g = EGraph::new(bits, &bump);
                g.set_leaf_width(0, bits);
                g.set_leaf_width(1, bits);
                let x = g.add(Node::Leaf(0));
                let y = match d {
                    Some(d) => g.konst(d, bits),
                    None => g.add(Node::Leaf(1)),
                };
                let s = g.add(Node::Shift(op, x, y));
                let table = bounds_of(&g, &bump);
                let k = table[g.find(s) as usize];
                for a in 0..=mask(bits) {
                    for b in 0..=mask(bits) {
                        if d.is_some_and(|d| d != b) {
                            continue;
                        }
                        if let Some(v) = eval_shift(op, a, b, bits) {
                            assert!(v <= k.upper && v & !k.maybe == 0 && v & k.must == k.must, "{op:?} {a} {b} = {v}: {k:?}");
                        }
                    }
                }
            }
        }
    }
}
