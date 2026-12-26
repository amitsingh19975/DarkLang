//! The second layer of `check-elim`: what the ranges leave, asked of the solver (`doc/prover.md`).
//!
//! Every value number has a bit-vector term (a Bool is one bit). One computed by an op the walk knows is that operation on the
//! terms of its operands; any other is a variable, which may be anything. A point of the program is reached under a condition,
//! and a check is gone where "reached, and the check fails" has no values. A model more than the program has only proves less.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    analysis::ranges::{Arith, Expr, Rel, Values, Vn},
    dialects::tables::{
        smt_eval::Samples,
        smt_solver::{BvBin, Node, Session, Sort, Store, T},
    },
};

/// How long a search for one check may go on: a build waits for it, so only what is found quickly is taken.
const CONFLICTS: u64 = 500;
const WORK: u64 = 120_000;

/// The condition of a point, `TRUE` at a function's entry.
pub(super) type Reach = T;
/// (the first term of every store, so that a state that says nothing yet is reached)
pub(super) const TRUE: Reach = 0;

/// The widest multiplication or division a question may hold: a wider one costs more to build than a check is worth, and a
/// search rarely gets through it.
const WIDEST: u32 = 16;

pub(super) struct Terms {
    store: Store,
    /// The solver for this function's questions, and the inputs that rule one out before it is asked.
    session: Session,
    samples: Samples,
    of: AHashMap<Vn, T>,
    /// The terms that hold one wider than [`WIDEST`], which no question is asked with.
    costly: AHashSet<T>,
}

impl Terms {
    pub(super) fn new() -> Self {
        let mut store = Store::new();
        let always = store.add(Node::BoolC(true));
        debug_assert_eq!(always, TRUE);
        Terms { store, session: Session::default(), samples: Samples::default(), of: AHashMap::new(), costly: AHashSet::new() }
    }

    /// The term of `v`, of `values.width(v)` bits; `None` for what is not a number.
    pub(super) fn of(&mut self, values: &Values, v: Vn) -> Option<T> {
        let width = values.width(v);
        if width == 0 {
            return None;
        }
        if let Some(&t) = self.of.get(&v) {
            return Some(t);
        }
        let t = self.computed(values, v).unwrap_or_else(|| self.store.var(Sort::Bv(width)));
        self.of.insert(v, t);
        Some(t)
    }

    /// The term of a comparison or a connective, from what the value numbers say it is of.
    fn computed(&mut self, values: &Values, v: Vn) -> Option<T> {
        let holds = match values.expr(v)? {
            Expr::Cmp(rel, a, b) => {
                let (a, b) = self.pair(values, a, b)?;
                self.compare(rel, a, b)
            }
            Expr::Not(a) => {
                let a = self.of(values, a)?;
                return Some(self.add(Node::BvNot(a), 0));
            }
            Expr::And(a, b) => {
                let (a, b) = self.pair(values, a, b)?;
                return Some(self.add(Node::Bv(BvBin::And, a, b), 0));
            }
            Expr::Or(a, b) => {
                let (a, b) = self.pair(values, a, b)?;
                return Some(self.add(Node::Bv(BvBin::Or, a, b), 0));
            }
            Expr::Overflows(op, signed, a, b) => {
                let width = values.width(a);
                let (a, b) = self.pair(values, a, b)?;
                // (a product is worked out at twice the width)
                let costly = (op == Arith::Mul && width > WIDEST) || self.costly.contains(&a) || self.costly.contains(&b);
                let t = self.store.overflows(op, signed, width, a, b);
                self.note(t, costly)
            }
        };
        Some(self.bit(holds))
    }

    /// Whether `a rel b`.
    fn compare(&mut self, rel: Rel, a: T, b: T) -> T {
        let node = match rel {
            Rel::Ult => Node::BvCmp(4, a, b),
            Rel::Ule => Node::BvCmp(5, a, b),
            Rel::Slt => Node::BvCmp(0, a, b),
            Rel::Sle => Node::BvCmp(1, a, b),
            Rel::Eq => Node::Eq(vec![a, b]),
            Rel::Ne => Node::Distinct(vec![a, b]),
        };
        self.add(node, 0)
    }

    fn pair(&mut self, values: &Values, a: Vn, b: Vn) -> Option<(T, T)> {
        (values.width(a) == values.width(b)).then(|| ())?;
        self.of(values, a).zip(self.of(values, b))
    }

    /// One bit that says whether the Bool `t` holds.
    fn bit(&mut self, t: T) -> T {
        let (one, zero) = (self.add(Node::BvC(1, 1), 0), self.add(Node::BvC(1, 0), 0));
        self.add(Node::Ite(t, one, zero), 0)
    }

    /// `node`, noting whether it is too costly to ask with. `wide` is the width it multiplies or divides at, else 0.
    fn add(&mut self, node: Node, wide: u32) -> T {
        let mut parts = Vec::new();
        node.parts(&mut parts);
        let costly = wide > WIDEST || parts.iter().any(|p| self.costly.contains(p));
        let t = self.store.add(node);
        self.note(t, costly)
    }

    fn note(&mut self, t: T, costly: bool) -> T {
        if costly {
            self.costly.insert(t);
        }
        t
    }

    /// Says that `v` is the number `n`.
    pub(super) fn constant(&mut self, values: &Values, v: Vn, n: u128) {
        let width = values.width(v);
        if width > 0 {
            let n = n & crate::parser::analysis::ranges::max_of(width);
            let t = self.add(Node::BvC(width, n), 0);
            self.of.entry(v).or_insert(t);
        }
    }

    /// Says what the op `name` computes `out` from. An op not listed leaves it a variable.
    pub(super) fn operation(&mut self, values: &Values, name: &str, out: Vn, operands: &[Vn]) {
        let width = values.width(out);
        if width == 0 || self.of.contains_key(&out) {
            return;
        }
        let kind = |name| match name {
            "arith.addi" | "arith.subi" => Some(BvBin::Add),
            "arith.muli" => Some(BvBin::Mul),
            "arith.andi" => Some(BvBin::And),
            "arith.ori" => Some(BvBin::Or),
            "arith.xori" => Some(BvBin::Xor),
            "arith.divui" => Some(BvBin::Udiv),
            "arith.remui" => Some(BvBin::Urem),
            "arith.divsi" => Some(BvBin::Sdiv),
            "arith.remsi" => Some(BvBin::Srem),
            _ => None,
        };
        let t = match (name, operands) {
            (_, &[a, b]) if kind(name).is_some() && values.width(a) == width => {
                let Some((x, mut y)) = self.pair(values, a, b) else { return };
                if name == "arith.subi" {
                    y = self.add(Node::BvNeg(y), 0);
                }
                kind(name).map(|kind| {
                    let wide = matches!(kind, BvBin::Mul | BvBin::Udiv | BvBin::Urem | BvBin::Sdiv | BvBin::Srem);
                    self.add(Node::Bv(kind, x, y), if wide { width } else { 0 })
                })
            }
            // (a shift of the width or more is poison, not zero: only one by a written number is followed)
            ("arith.shli" | "arith.shrui" | "arith.shrsi", &[a, b]) if values.width(a) == width => {
                let Some((x, y)) = self.pair(values, a, b) else { return };
                let kind = match name {
                    "arith.shli" => BvBin::Shl,
                    "arith.shrui" => BvBin::Lshr,
                    _ => BvBin::Ashr,
                };
                matches!(self.store.node(y), &Node::BvC(_, n) if n < u128::from(width)).then(|| self.add(Node::Bv(kind, x, y), 0))
            }
            ("arith.extui" | "arith.extsi" | "arith.trunci" | "arith.index_cast" | "arith.index_castui", &[a]) => {
                let from = values.width(a);
                let signed = matches!(name, "arith.extsi" | "arith.index_cast");
                self.of(values, a).map(|x| {
                    let costly = self.costly.contains(&x);
                    let t = self.store.extend(x, from, width, signed);
                    self.note(t, costly)
                })
            }
            ("arith.select", &[c, a, b]) if values.width(a) == width && values.width(b) == width => {
                let Some(c) = self.truth(values, c, true) else { return };
                self.pair(values, a, b).map(|(a, b)| self.add(Node::Ite(c, a, b), 0))
            }
            _ => None,
        };
        if let Some(t) = t {
            self.of.insert(out, t);
        }
    }

    /// Says that `out` is the value of `from` whose way was taken. `from` has each way's condition and value.
    pub(super) fn joined(&mut self, values: &Values, out: Vn, from: &[(Reach, Vn)]) {
        let width = values.width(out);
        if width == 0 || self.of.contains_key(&out) || from.iter().any(|&(_, v)| values.width(v) != width) {
            return;
        }
        let Some((&(_, last), others)) = from.split_last() else { return };
        let Some(mut t) = self.of(values, last) else { return };
        for &(reach, v) in others {
            let Some(v) = self.of(values, v) else { return };
            t = self.add(Node::Ite(reach, v, t), 0);
        }
        self.of.insert(out, t);
    }

    /// The Bool that says the one-bit value `v` is `is`.
    fn truth(&mut self, values: &Values, v: Vn, is: bool) -> Option<T> {
        if values.width(v) != 1 {
            return None;
        }
        // (a fact that is left out, and a check that is not asked about, only prove less)
        let t = self.of(values, v).filter(|t| !self.costly.contains(t))?;
        let wanted = self.add(Node::BvC(1, u128::from(is)), 0);
        Some(self.add(Node::Eq(vec![t, wanted]), 0))
    }

    /// `reach`, and `v` is `is` too.
    ///
    /// A condition that is left out is not forgotten but unknown ([`some_way`](Self::some_way)): a path condition also says
    /// which value arrives where ways meet, and one that lost a condition would claim its way for every input.
    pub(super) fn and(&mut self, values: &Values, reach: Reach, v: Vn, is: bool) -> Reach {
        match self.truth(values, v, is) {
            Some(holds) => self.add(Node::And(vec![reach, holds]), 0),
            None => self.some_way(reach),
        }
    }

    /// `reach`, and `a rel b` too, where both are numbers of one width.
    pub(super) fn related(&mut self, values: &Values, reach: Reach, rel: Rel, a: Vn, b: Vn) -> Reach {
        let Some((a, b)) = self.pair(values, a, b).filter(|(a, b)| !self.costly.contains(a) && !self.costly.contains(b)) else { return self.some_way(reach) };
        let holds = self.compare(rel, a, b);
        self.add(Node::And(vec![reach, holds]), 0)
    }

    /// `reach`, and one of several ways on that nothing says which.
    pub(super) fn some_way(&mut self, reach: Reach) -> Reach {
        let taken = self.store.var(Sort::Bool);
        self.add(Node::And(vec![reach, taken]), 0)
    }

    pub(super) fn either(&mut self, reaches: Vec<Reach>) -> Reach {
        self.add(Node::Or(reaches), 0)
    }

    /// Whether `v` is shown to be true wherever `reach` is.
    pub(super) fn holds(&mut self, values: &Values, reach: Reach, v: Vn) -> bool {
        let Some(fails) = self.truth(values, v, false) else { return false };
        let question = [reach, fails];
        // (most checks that stay can fail on some plain input, which is far cheaper found than searched for)
        !self.samples.satisfy(&self.store, &question) && self.session.refutes(&self.store, &question, CONFLICTS, WORK)
    }
}
