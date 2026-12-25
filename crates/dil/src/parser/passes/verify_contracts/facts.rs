//! Answers a query from what is known of its values, before any circuit is built (`doc/prover.md`, layers 0 and 1, the ranges and
//! relations of `check-elim`). It only ever says that the assertions cannot hold together; anything else goes to the solver.
//!
//! All the assertions but the last, which is the goal, are taken as facts: any part of a conjunction can be, since a model of the
//! whole satisfies each. The goal is then shown false from them.

use ahash::AHashMap;

use crate::parser::{
    analysis::ranges::{max_of, Expr, Facts, Rel, Values, Vn},
    dialects::tables::smt_solver::{BvBin, Node, Sort, Store, T},
};

/// Whether no values satisfy every one of `assertions`, as far as the ranges show.
pub(super) fn contradiction(store: &Store, assertions: &[T]) -> bool {
    let Some((&goal, given)) = assertions.split_last() else { return false };
    let mut known = Known { store, values: Values::default(), facts: Facts::default(), of: AHashMap::new() };
    for &fact in given {
        known.take(fact, true);
    }
    let goal = known.number(goal);
    known.values.holds(&known.facts, goal, false)
}

struct Known<'a> {
    store: &'a Store,
    values: Values,
    facts: Facts,
    of: AHashMap<T, Vn>,
}

impl Known<'_> {
    /// Takes the Boolean `t` to be `is`.
    fn take(&mut self, t: T, is: bool) {
        match self.store.node(t) {
            // a fact guarded by where it holds, which is shown to be reached
            Node::Implies(when, then) if is => {
                let (when, then) = (*when, *then);
                let reached = self.number(when);
                if self.values.holds(&self.facts, reached, true) {
                    self.take(then, true);
                }
            }
            _ => {
                let v = self.number(t);
                self.values.assume(&mut self.facts, v, is);
            }
        }
    }

    /// The value number of `t`. Terms are worked out parts first, without recursion: a chain of them may be long.
    fn number(&mut self, root: T) -> Vn {
        let mut work = vec![root];
        let mut parts = Vec::new();
        while let Some(&t) = work.last() {
            if self.of.contains_key(&t) {
                work.pop();
                continue;
            }
            parts.clear();
            self.store.node(t).parts(&mut parts);
            let before = work.len();
            work.extend(parts.iter().copied().filter(|p| !self.of.contains_key(p)));
            if work.len() == before {
                let v = self.work_out(t);
                self.of.insert(t, v);
                work.pop();
            }
        }
        self.of[&root]
    }

    fn boolean(&mut self, expr: Expr) -> Vn {
        self.values.computed(1, expr)
    }

    /// The width of a bit-vector term; 0 for anything the ranges do not reason about.
    fn width(&self, t: T) -> u32 {
        let v = self.of.get(&t);
        v.map_or(0, |&v| self.values.width(v))
    }

    fn work_out(&mut self, t: T) -> Vn {
        let store = self.store;
        let of = |known: &Self, t: &T| known.of[t];
        match store.node(t) {
            Node::BoolC(b) => self.values.constant(1, u128::from(*b)),
            Node::BvC(width, n) if *width <= 128 => self.values.constant(*width, *n),
            Node::Var(_, Sort::Bool) => self.values.any(1),
            Node::Var(_, Sort::Bv(width)) if *width <= 128 => self.values.any(*width),
            Node::Not(a) => {
                let a = of(self, a);
                self.boolean(Expr::Not(a))
            }
            Node::And(items) | Node::Or(items) => {
                let and = matches!(store.node(t), Node::And(_));
                // what a join of two branches is reached by: `(x and c) or (x and not c)` is `x`
                if let (false, [a, b]) = (and, items.as_slice())
                    && let Some(both) = self.either_way(*a, *b)
                {
                    return both;
                }
                let mut all = self.values.constant(1, u128::from(and));
                for (i, item) in items.iter().enumerate() {
                    let item = of(self, item);
                    all = match (i, and) {
                        (0, _) => item,
                        (_, true) => self.boolean(Expr::And(all, item)),
                        (_, false) => self.boolean(Expr::Or(all, item)),
                    };
                }
                all
            }
            Node::Xor(items) => match items.as_slice() {
                [a, b] if matches!(store.node(*b), Node::BoolC(true)) => {
                    let a = of(self, a);
                    self.boolean(Expr::Not(a))
                }
                _ => self.values.any(1),
            },
            Node::Eq(items) | Node::Distinct(items) => {
                let rel = if matches!(store.node(t), Node::Eq(_)) { Rel::Eq } else { Rel::Ne };
                match items.as_slice() {
                    // (a value that is not reasoned about has no range to compare)
                    [a, b] if self.width(*a) > 0 && self.width(*a) == self.width(*b) => {
                        if rel == Rel::Eq && (self.is_itself(*a, *b) || self.is_itself(*b, *a)) {
                            return self.values.constant(1, 1);
                        }
                        let (a, b) = (of(self, a), of(self, b));
                        self.boolean(Expr::Cmp(rel, a, b))
                    }
                    _ => self.values.any(1),
                }
            }
            Node::BvCmp(predicate, a, b) => {
                if self.width(*a) == 0 || self.width(*a) != self.width(*b) {
                    return self.values.any(1);
                }
                let (a, b) = (of(self, a), of(self, b));
                // slt, sle, sgt, sge, ult, ule, ugt, uge: a greater one is the lesser the other way round
                let (rel, a, b) = match predicate {
                    0 => (Rel::Slt, a, b),
                    1 => (Rel::Sle, a, b),
                    2 => (Rel::Slt, b, a),
                    3 => (Rel::Sle, b, a),
                    4 => (Rel::Ult, a, b),
                    5 => (Rel::Ule, a, b),
                    6 => (Rel::Ult, b, a),
                    _ => (Rel::Ule, b, a),
                };
                self.boolean(Expr::Cmp(rel, a, b))
            }
            Node::Ite(c, a, b) => {
                let (c, a, b) = (of(self, c), of(self, a), of(self, b));
                if self.values.holds(&self.facts, c, true) {
                    a
                } else if self.values.holds(&self.facts, c, false) {
                    b
                } else {
                    let width = if self.values.width(a) == self.values.width(b) { self.values.width(a) } else { 0 };
                    let (lo, hi) = (self.values.lower(&self.facts, a).min(self.values.lower(&self.facts, b)), self.values.upper(&self.facts, a).max(self.values.upper(&self.facts, b)));
                    if width == 0 { self.values.any(0) } else { self.values.ranged(width, lo, hi) }
                }
            }
            Node::Bv(op, a, b) => self.arithmetic(*op, *a, *b),
            Node::Extract(a, low, width) => {
                let v = of(self, a);
                // a number that fits keeps its value
                if *low == 0 && self.values.width(v) > 0 && self.values.upper(&self.facts, v) <= max_of(*width) {
                    let (lo, hi) = (self.values.lower(&self.facts, v), self.values.upper(&self.facts, v));
                    // (no relation between the two: equal as unsigned numbers of two widths is not equal as signed ones)
                    self.values.ranged(*width, lo, hi)
                } else {
                    self.values.any(if *width <= 128 { *width } else { 0 })
                }
            }
            Node::BvNot(a) | Node::BvNeg(a) => {
                let width = self.width(*a);
                self.values.any(width)
            }
            _ => self.values.any(0),
        }
    }

    /// `(x and c) or (x and not c)`, which is `x`.
    fn either_way(&mut self, a: T, b: T) -> Option<Vn> {
        let (Node::And(a), Node::And(b)) = (self.store.node(a), self.store.node(b)) else { return None };
        let ([x, c], [y, d]) = (a.as_slice(), b.as_slice()) else { return None };
        let negates = |c: T, d: T| matches!(self.store.node(d), Node::Not(n) if *n == c);
        (x == y && (negates(*c, *d) || negates(*d, *c))).then(|| self.of[x])
    }

    /// Whether `b` is `a` cut to a width it fits and widened with zeros again: how an overflow is asked about.
    fn is_itself(&mut self, a: T, b: T) -> bool {
        let Node::Bv(BvBin::Concat, high, low) = self.store.node(b) else { return false };
        let Node::Extract(of, 0, width) = self.store.node(*low) else { return false };
        let (high, of, width) = (*high, *of, *width);
        let v = self.of[&a];
        matches!(self.store.node(high), Node::BvC(_, 0)) && of == a && self.values.upper(&self.facts, v) <= max_of(width)
    }

    fn arithmetic(&mut self, op: BvBin, a: T, b: T) -> Vn {
        // (a difference is written as a sum with the negation)
        let subtracted = match self.store.node(b) {
            Node::BvNeg(n) if op == BvBin::Add => Some(*n),
            _ => None,
        };
        let (x, y) = (self.of[&a], self.of[&b]);
        let width = match op {
            BvBin::Concat => self.values.width(x) + self.values.width(y),
            _ => self.values.width(x),
        };
        if width == 0 || width > 128 || self.values.width(x) == 0 || (subtracted.is_none() && self.values.width(y) == 0) {
            return self.values.any(0);
        }
        let max = max_of(width);
        let range = |known: &Self, v: Vn| (known.values.lower(&known.facts, v), known.values.upper(&known.facts, v));
        let (al, ah) = range(self, x);
        if let Some(n) = subtracted {
            let n = self.of[&n];
            if !self.values.compare(&self.facts, Rel::Ule, n, x) {
                return self.values.any(width);
            }
            let (bl, bh) = range(self, n);
            let v = self.values.ranged(width, al.saturating_sub(bh), ah.saturating_sub(bl));
            Values::relate(&mut self.facts, Rel::Ule, v, x);
            return v;
        }
        let (bl, bh) = range(self, y);
        let (lo, hi) = match op {
            BvBin::Add => match ah.checked_add(bh).filter(|&h| h <= max) {
                Some(high) => (al.saturating_add(bl), high),
                None => (0, max),
            },
            BvBin::Mul => match ah.checked_mul(bh).filter(|&h| h <= max) {
                Some(high) => (al.saturating_mul(bl), high),
                None => (0, max),
            },
            BvBin::Udiv if bl > 0 && bl <= bh => (al / bh, ah / bl),
            BvBin::Urem if bl > 0 && bl <= bh => (0, ah.min(bh - 1)),
            BvBin::And => (0, ah.min(bh)),
            BvBin::Concat => {
                let shift = self.values.width(y);
                match (shift < 128, ah.checked_shl(shift)) {
                    (true, Some(high)) if ah <= (max >> shift) => ((al << shift).saturating_add(bl), high.saturating_add(bh)),
                    _ => (0, max),
                }
            }
            _ => (0, max),
        };
        let v = self.values.ranged(width, lo, hi);
        match op {
            BvBin::Udiv if bl > 0 => Values::relate(&mut self.facts, Rel::Ule, v, x),
            BvBin::Urem if bl > 0 => Values::relate(&mut self.facts, Rel::Ult, v, y),
            BvBin::And => {
                Values::relate(&mut self.facts, Rel::Ule, v, x);
                Values::relate(&mut self.facts, Rel::Ule, v, y);
            }
            _ => {}
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::dialects::tables::smt_solver::Verdict;

    /// Every operation and comparison on 4-bit values under every kind of fact: what the ranges refute, the solver refutes.
    #[test]
    fn nothing_is_refuted_that_has_a_model() {
        let ops = [BvBin::Add, BvBin::Mul, BvBin::Udiv, BvBin::Urem, BvBin::And];
        let (mut refuted, mut asked) = (0, 0);
        // the operations above, and `7` for a difference
        for op in 0..=ops.len() {
            for bound in [0u128, 1, 3, 7, 8, 12, 15] {
                for fact in 0..8u8 {
                    for goal in 0..8u8 {
                        let mut st = Store::new();
                        let (x, y) = (st.var(Sort::Bv(4)), st.var(Sort::Bv(4)));
                        let k = st.add(Node::BvC(4, bound));
                        let zero = st.add(Node::BvC(4, 0));
                        let facts = [st.add(Node::BvCmp(fact, x, y)), st.add(Node::BvCmp(5, y, k)), st.add(Node::BvCmp(6, y, zero))];
                        let result = match ops.get(op) {
                            Some(&op) => st.add(Node::Bv(op, x, y)),
                            None => {
                                let negated = st.add(Node::BvNeg(y));
                                st.add(Node::Bv(BvBin::Add, x, negated))
                            }
                        };
                        for of in [x, y, k] {
                            let last = st.add(Node::BvCmp(goal, result, of));
                            let all = [facts[0], facts[1], facts[2], last];
                            asked += 1;
                            if contradiction(&st, &all) {
                                refuted += 1;
                                assert_eq!(st.check(&all), Verdict::Unsat, "op {op} bound {bound} fact {fact} goal {goal}");
                            }
                        }
                    }
                }
            }
        }
        assert!(refuted > asked / 20, "only {refuted} of {asked} decided: the test shows little");
    }
}
