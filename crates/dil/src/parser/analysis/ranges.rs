//! Ranges and relations between integer values: the first layer of the prover (`doc/prover.md`).
//!
//! A **value number** stands for one unchanging value. Its range comes from how it was computed and holds everywhere; what a
//! branch or a check adds is a [`Facts`] of the program point. [`Values::holds`] answers only "true": `false` means "not shown".

use std::collections::VecDeque;

use ahash::{AHashMap, AHashSet};
use smallvec::SmallVec;

pub type Vn = u32;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Rel {
    Ult,
    Ule,
    Slt,
    Sle,
    Eq,
    Ne,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Arith {
    Add,
    Sub,
    Mul,
}

/// How a value was computed, where that says more than its range.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expr {
    Cmp(Rel, Vn, Vn),
    Not(Vn),
    And(Vn, Vn),
    Or(Vn, Vn),
    /// Whether `a op b` leaves the width, read as signed (`true`) or unsigned.
    Overflows(Arith, bool, Vn, Vn),
}

struct Value {
    width: u32,
    /// The unsigned range.
    lo: u128,
    hi: u128,
    expr: Option<Expr>,
}

/// What is known to be so at a program point.
#[derive(Clone, Default, PartialEq)]
pub struct Facts {
    relations: AHashSet<(Rel, Vn, Vn)>,
    /// The relations each value is on either side of, so a question about one does not read them all.
    about: AHashMap<Vn, SmallVec<[(Rel, Vn, Vn); 2]>>,
    /// Booleans whose value is known.
    bools: AHashMap<Vn, bool>,
}

impl Facts {
    /// What both know.
    pub fn meet(&mut self, other: &Facts) {
        let had = self.relations.len();
        self.relations.retain(|r| other.relations.contains(r));
        if self.relations.len() != had {
            let relations = &self.relations;
            self.about.retain(|_, of| {
                of.retain(|r| relations.contains(r));
                !of.is_empty()
            });
        }
        self.bools.retain(|v, b| other.bools.get(v) == Some(b));
    }

    fn insert(&mut self, rel: Rel, a: Vn, b: Vn) {
        if self.relations.insert((rel, a, b)) {
            self.about.entry(a).or_default().push((rel, a, b));
            if a != b {
                self.about.entry(b).or_default().push((rel, a, b));
            }
        }
    }

    fn about(&self, v: Vn) -> &[(Rel, Vn, Vn)] {
        self.about.get(&v).map_or(&[], |of| of)
    }
}

/// How far a chain of relations is followed.
const DEPTH: usize = 8;

#[derive(Default)]
pub struct Values {
    values: Vec<Value>,
    constants: AHashMap<(u32, u128), Vn>,
}

pub fn max_of(width: u32) -> u128 {
    if width >= 128 { u128::MAX } else { (1u128 << width) - 1 }
}

impl Values {
    /// An arbitrary value of `width` bits (0: not an integer).
    pub fn any(&mut self, width: u32) -> Vn {
        self.ranged(width, 0, max_of(width))
    }

    pub fn ranged(&mut self, width: u32, lo: u128, hi: u128) -> Vn {
        self.values.push(Value { width, lo, hi, expr: None });
        (self.values.len() - 1) as Vn
    }

    pub fn constant(&mut self, width: u32, n: u128) -> Vn {
        let n = n & max_of(width);
        if let Some(&v) = self.constants.get(&(width, n)) {
            return v;
        }
        let v = self.ranged(width, n, n);
        self.constants.insert((width, n), v);
        v
    }

    pub fn computed(&mut self, width: u32, expr: Expr) -> Vn {
        let v = self.any(width);
        self.values[v as usize].expr = Some(expr);
        v
    }

    pub fn width(&self, v: Vn) -> u32 {
        self.values[v as usize].width
    }

    pub fn expr(&self, v: Vn) -> Option<Expr> {
        self.values[v as usize].expr
    }

    fn known(&self, v: Vn) -> Option<u128> {
        let value = &self.values[v as usize];
        // (a value of no width is not a number: nothing is known of it, not that it is 0)
        (value.width > 0 && value.lo == value.hi).then_some(value.lo)
    }

    /// The least upper bound, unsigned, that `facts` give `v`.
    pub fn upper(&self, facts: &Facts, v: Vn) -> u128 {
        self.bound(facts, v, DEPTH, true, &mut AHashMap::new())
    }

    /// The greatest lower bound, unsigned.
    pub fn lower(&self, facts: &Facts, v: Vn) -> u128 {
        self.bound(facts, v, DEPTH, false, &mut AHashMap::new())
    }

    fn bound(&self, facts: &Facts, v: Vn, depth: usize, upper: bool, found: &mut AHashMap<(Vn, usize), u128>) -> u128 {
        let value = &self.values[v as usize];
        let mut best = if upper { value.hi } else { value.lo };
        let about = facts.about(v);
        if depth == 0 || about.is_empty() {
            return best;
        }
        if let Some(&known) = found.get(&(v, depth)) {
            return known;
        }
        for &(rel, a, b) in about {
            let strict = match rel {
                Rel::Ult => 1,
                Rel::Ule | Rel::Eq => 0,
                _ => continue,
            };
            // `v <= other` bounds it from above, `other <= v` from below; an equality does both
            let other = match (upper, rel) {
                (true, _) if a == v => b,
                (false, _) if b == v => a,
                (true, Rel::Eq) if b == v => a,
                (false, Rel::Eq) if a == v => b,
                _ => continue,
            };
            let at = self.bound(facts, other, depth - 1, upper, found);
            best = if upper { best.min(at.saturating_sub(strict)) } else { best.max(at.saturating_add(strict)) };
        }
        found.insert((v, depth), best);
        best
    }

    /// Whether `a` reaches `b` through `<=` steps, and if `strict`, through at least one `<`.
    fn chain(&self, facts: &Facts, signed: bool, a: Vn, b: Vn, strict: bool) -> bool {
        let mut seen = AHashSet::new();
        let mut work = VecDeque::from([(a, false, 0)]);
        while let Some((at, less, steps)) = work.pop_front() {
            if at == b && (less || !strict) {
                return true;
            }
            if steps == DEPTH || !seen.insert((at, less)) {
                continue;
            }
            for &(rel, x, y) in facts.about(at) {
                let below = match (signed, rel) {
                    (false, Rel::Ult) | (true, Rel::Slt) => true,
                    (false, Rel::Ule) | (true, Rel::Sle) | (_, Rel::Eq) => false,
                    _ => continue,
                };
                if x == at {
                    work.push_back((y, less || below, steps + 1));
                } else if rel == Rel::Eq && y == at {
                    work.push_back((x, less, steps + 1));
                }
            }
        }
        false
    }

    /// The signed range `facts` give `v`; `None` for a width this does not reason about as signed.
    pub fn signed_range(&self, facts: &Facts, v: Vn) -> Option<(i128, i128)> {
        let width = self.width(v);
        if width == 0 || width > 127 {
            return None;
        }
        Some((self.signed_bound(facts, v, DEPTH, false, &mut AHashMap::new()), self.signed_bound(facts, v, DEPTH, true, &mut AHashMap::new())))
    }

    fn signed_bound(&self, facts: &Facts, v: Vn, depth: usize, upper: bool, found: &mut AHashMap<(Vn, usize), i128>) -> i128 {
        let width = self.width(v);
        let half = 1i128 << (width - 1);
        let signed = |n: u128| if (n as i128) < half { n as i128 } else { n as i128 - 2 * half };
        let value = &self.values[v as usize];
        // (a range that does not cross the sign bit reads the same either way)
        let one_sign = (value.lo as i128) >= half || (value.hi as i128) < half;
        let mut best = match (one_sign, upper) {
            (true, true) => signed(value.hi),
            (true, false) => signed(value.lo),
            (false, true) => half - 1,
            (false, false) => -half,
        };
        // an unsigned bound below the sign bit holds as signed too
        let unsigned = self.upper(facts, v);
        if (unsigned as i128) < half {
            best = if upper { best.min(unsigned as i128) } else { best.max(self.lower(facts, v) as i128) };
        }
        let about = facts.about(v);
        if depth == 0 || about.is_empty() {
            return best;
        }
        if let Some(&known) = found.get(&(v, depth)) {
            return known;
        }
        for &(rel, a, b) in about {
            let strict = match rel {
                Rel::Slt => 1,
                Rel::Sle | Rel::Eq => 0,
                _ => continue,
            };
            let other = match (upper, rel) {
                (true, _) if a == v => b,
                (false, _) if b == v => a,
                (true, Rel::Eq) if b == v => a,
                (false, Rel::Eq) if a == v => b,
                _ => continue,
            };
            let at = self.signed_bound(facts, other, depth - 1, upper, found);
            best = if upper { best.min(at - strict) } else { best.max(at + strict) };
        }
        found.insert((v, depth), best);
        best
    }

    /// Whether `a rel b` is shown.
    pub fn compare(&self, facts: &Facts, rel: Rel, a: Vn, b: Vn) -> bool {
        if facts.relations.contains(&(rel, a, b)) {
            return true;
        }
        if self.width(a) == 0 || self.width(b) == 0 {
            return a == b && matches!(rel, Rel::Ule | Rel::Sle | Rel::Eq);
        }
        match rel {
            Rel::Ult => self.upper(facts, a) < self.lower(facts, b) || self.chain(facts, false, a, b, true) || self.as_signed(facts, a, b, true),
            Rel::Ule => a == b || self.upper(facts, a) <= self.lower(facts, b) || self.chain(facts, false, a, b, false) || self.as_signed(facts, a, b, false),
            Rel::Slt => {
                self.chain(facts, true, a, b, true)
                    || self.signed_range(facts, a).zip(self.signed_range(facts, b)).is_some_and(|(x, y)| x.1 < y.0)
                    || (self.natural(facts, a) && self.natural(facts, b) && self.chain(facts, false, a, b, true))
            }
            Rel::Sle => {
                a == b
                    || self.chain(facts, true, a, b, false)
                    || self.signed_range(facts, a).zip(self.signed_range(facts, b)).is_some_and(|(x, y)| x.1 <= y.0)
                    || (self.natural(facts, a) && self.natural(facts, b) && self.chain(facts, false, a, b, false))
            }
            Rel::Eq => a == b || self.known(a).is_some_and(|x| self.known(b) == Some(x)) || facts.relations.contains(&(Rel::Eq, b, a)),
            Rel::Ne => {
                facts.relations.contains(&(Rel::Ne, b, a))
                    || self.upper(facts, a) < self.lower(facts, b)
                    || self.upper(facts, b) < self.lower(facts, a)
                    || self.chain(facts, false, a, b, true)
                    || self.chain(facts, false, b, a, true)
                    || self.chain(facts, true, a, b, true)
                    || self.chain(facts, true, b, a, true)
            }
        }
    }

    /// Whether `v` is not negative when read as signed.
    fn natural(&self, facts: &Facts, v: Vn) -> bool {
        self.signed_range(facts, v).is_some_and(|(lo, _)| lo >= 0)
    }

    /// `a` below `b` unsigned because both are not negative and `a` is below `b` signed.
    fn as_signed(&self, facts: &Facts, a: Vn, b: Vn, strict: bool) -> bool {
        self.natural(facts, a) && self.natural(facts, b) && self.chain(facts, true, a, b, strict)
    }

    /// Whether the Boolean `v` is shown to be `want`.
    pub fn holds(&self, facts: &Facts, v: Vn, want: bool) -> bool {
        self.decide(facts, v, want, DEPTH)
    }

    fn decide(&self, facts: &Facts, v: Vn, want: bool, depth: usize) -> bool {
        if facts.bools.get(&v) == Some(&want) || self.known(v) == Some(u128::from(want)) {
            return true;
        }
        let Some(expr) = self.expr(v).filter(|_| depth > 0) else { return false };
        match expr {
            Expr::Not(x) => self.decide(facts, x, !want, depth - 1),
            Expr::And(x, y) if want => self.decide(facts, x, true, depth - 1) && self.decide(facts, y, true, depth - 1),
            Expr::And(x, y) => self.decide(facts, x, false, depth - 1) || self.decide(facts, y, false, depth - 1),
            Expr::Or(x, y) if want => self.decide(facts, x, true, depth - 1) || self.decide(facts, y, true, depth - 1),
            Expr::Or(x, y) => self.decide(facts, x, false, depth - 1) && self.decide(facts, y, false, depth - 1),
            Expr::Cmp(rel, a, b) => {
                let (rel, a, b) = if want { (rel, a, b) } else { negated(rel, a, b) };
                self.compare(facts, rel, a, b)
            }
            Expr::Overflows(op, signed, a, b) => !want && self.fits(facts, op, signed, a, b),
        }
    }

    /// Whether `a op b` is shown to stay inside the width.
    pub fn fits(&self, facts: &Facts, op: Arith, signed: bool, a: Vn, b: Vn) -> bool {
        let width = self.width(a);
        if width == 0 {
            return false;
        }
        if !signed {
            let (x, y) = (self.upper(facts, a), self.upper(facts, b));
            return match op {
                Arith::Add => x.checked_add(y).is_some_and(|n| n <= max_of(width)),
                Arith::Sub => self.compare(facts, Rel::Ule, b, a),
                Arith::Mul => x.checked_mul(y).is_some_and(|n| n <= max_of(width)),
            };
        }
        let (Some((al, ah)), Some((bl, bh))) = (self.signed_range(facts, a), self.signed_range(facts, b)) else { return false };
        let half = 1i128 << (width - 1);
        let inside = |n: Option<i128>| n.is_some_and(|n| n >= -half && n < half);
        match op {
            Arith::Add => inside(al.checked_add(bl)) && inside(ah.checked_add(bh)),
            Arith::Sub => inside(al.checked_sub(bh)) && inside(ah.checked_sub(bl)),
            Arith::Mul => [al.checked_mul(bl), al.checked_mul(bh), ah.checked_mul(bl), ah.checked_mul(bh)].into_iter().all(inside),
        }
    }

    /// Takes the Boolean `v` to be `is` from here on.
    pub fn assume(&self, facts: &mut Facts, v: Vn, is: bool) {
        self.learn(facts, v, is, DEPTH);
    }

    fn learn(&self, facts: &mut Facts, v: Vn, is: bool, depth: usize) {
        facts.bools.insert(v, is);
        let Some(expr) = self.expr(v).filter(|_| depth > 0) else { return };
        match expr {
            Expr::Not(x) => self.learn(facts, x, !is, depth - 1),
            Expr::And(x, y) if is => {
                self.learn(facts, x, true, depth - 1);
                self.learn(facts, y, true, depth - 1);
            }
            Expr::Or(x, y) if !is => {
                self.learn(facts, x, false, depth - 1);
                self.learn(facts, y, false, depth - 1);
            }
            Expr::Cmp(rel, a, b) => {
                let (rel, a, b) = if is { (rel, a, b) } else { negated(rel, a, b) };
                facts.insert(rel, a, b);
            }
            _ => {}
        }
    }

    /// `next` is `a + 1` without overflow: what `a` is below, `next` is at most.
    pub fn successor(facts: &mut Facts, a: Vn, next: Vn) {
        let above: Vec<(Rel, Vn)> = facts.about(a).iter().filter(|r| r.1 == a).filter_map(|&(rel, _, y)| match rel {
            Rel::Ult => Some((Rel::Ule, y)),
            Rel::Slt => Some((Rel::Sle, y)),
            _ => None,
        }).collect();
        for (rel, y) in above {
            facts.insert(rel, next, y);
        }
    }

    pub fn relate(facts: &mut Facts, rel: Rel, a: Vn, b: Vn) {
        facts.insert(rel, a, b);
    }
}

fn negated(rel: Rel, a: Vn, b: Vn) -> (Rel, Vn, Vn) {
    match rel {
        Rel::Ult => (Rel::Ule, b, a),
        Rel::Ule => (Rel::Ult, b, a),
        Rel::Slt => (Rel::Sle, b, a),
        Rel::Sle => (Rel::Slt, b, a),
        Rel::Eq => (Rel::Ne, a, b),
        Rel::Ne => (Rel::Eq, a, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every relation and overflow the facts claim is true of every pair of 4-bit values that satisfies them.
    #[test]
    fn nothing_is_claimed_that_a_value_breaks() {
        const W: u32 = 4;
        let rels = [Rel::Ult, Rel::Ule, Rel::Slt, Rel::Sle, Rel::Eq, Rel::Ne];
        let signed = |n: u128| if n < 8 { n as i128 } else { n as i128 - 16 };
        let truth = |rel: Rel, a: u128, b: u128| match rel {
            Rel::Ult => a < b,
            Rel::Ule => a <= b,
            Rel::Slt => signed(a) < signed(b),
            Rel::Sle => signed(a) <= signed(b),
            Rel::Eq => a == b,
            Rel::Ne => a != b,
        };
        // three values: two arbitrary and a constant; facts relate any two of them
        for k in 0..16u128 {
            let mut values = Values::default();
            let v = [values.any(W), values.any(W), values.constant(W, k)];
            let pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
            let all: Vec<(Rel, usize, usize)> = rels.iter().flat_map(|&r| pairs.iter().map(move |&(a, b)| (r, a, b))).collect();
            for (i, &first) in all.iter().enumerate() {
                for &second in &all[i..] {
                    let mut facts = Facts::default();
                    let given = [first, second];
                    for (rel, a, b) in given {
                        Values::relate(&mut facts, rel, v[a], v[b]);
                    }
                    let models: Vec<[u128; 3]> = (0..16u128)
                        .flat_map(|x| (0..16u128).map(move |y| [x, y, k]))
                        .filter(|m| given.iter().all(|&(rel, a, b)| truth(rel, m[a], m[b])))
                        .collect();
                    for &(rel, a, b) in &all {
                        if values.compare(&facts, rel, v[a], v[b]) {
                            assert!(models.iter().all(|m| truth(rel, m[a], m[b])), "{given:?} with {k} do not give {:?}", (rel, a, b));
                        }
                    }
                    for (a, b) in pairs {
                        for op in [Arith::Add, Arith::Sub, Arith::Mul] {
                            let exact = |x: i128, y: i128| match op {
                                Arith::Add => x + y,
                                Arith::Sub => x - y,
                                Arith::Mul => x * y,
                            };
                            if values.fits(&facts, op, false, v[a], v[b]) {
                                assert!(models.iter().all(|m| (0..16).contains(&exact(m[a] as i128, m[b] as i128))), "{given:?} with {k}: unsigned {op:?} {a} {b}");
                            }
                            if values.fits(&facts, op, true, v[a], v[b]) {
                                assert!(models.iter().all(|m| (-8..8).contains(&exact(signed(m[a]), signed(m[b])))), "{given:?} with {k}: signed {op:?} {a} {b}");
                            }
                        }
                    }
                }
            }
        }
    }
}
