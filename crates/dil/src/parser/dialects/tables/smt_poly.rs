//! Bit-vector arithmetic as polynomials: the words-level half of the solver. Sum, product, negation, complement and a shift by a
//! constant are the operations of the ring of numbers modulo `2^width`, so two terms with the same polynomial are equal for every
//! value of their variables, and two whose difference is a constant that is not zero are never equal. A search does not find
//! either in the circuits of wide multipliers.

use ahash::AHashMap;

use super::smt_solver::{BvBin, Node, Store, T};
use crate::parser::analysis::ranges::max_of;

/// Beyond these a term is left as one unknown: multiplying out can double the size with every factor.
const TERMS: usize = 64;
const DEGREE: usize = 8;

/// What a polynomial is a polynomial in.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Atom {
    Term(T),
    /// The quotient of two terms, signed or not: named by what it divides, so that a remainder can speak of it.
    Quot(bool, T, T),
}

/// The products of atoms, each with its coefficient modulo `2^width`; in order, and none with the coefficient 0.
#[derive(Clone, PartialEq, Debug)]
struct Poly(Vec<(Vec<Atom>, u128)>);

impl Poly {
    fn constant(n: u128) -> Poly {
        Poly(if n == 0 { Vec::new() } else { vec![(Vec::new(), n)] })
    }

    fn atom(atom: Atom) -> Poly {
        Poly(vec![(vec![atom], 1)])
    }

    /// From products in any order, the same one any number of times.
    fn collect(mut terms: Vec<(Vec<Atom>, u128)>, mask: u128) -> Poly {
        terms.sort_unstable();
        let mut out: Vec<(Vec<Atom>, u128)> = Vec::with_capacity(terms.len());
        for (of, by) in terms {
            match out.last_mut() {
                Some(last) if last.0 == of => last.1 = last.1.wrapping_add(by),
                _ => out.push((of, by)),
            }
        }
        out.retain_mut(|(_, by)| {
            *by &= mask;
            *by != 0
        });
        Poly(out)
    }

    fn add(&self, other: &Poly, mask: u128) -> Poly {
        Poly::collect(self.0.iter().chain(&other.0).cloned().collect(), mask)
    }

    fn scale(&self, by: u128, mask: u128) -> Poly {
        Poly::collect(self.0.iter().map(|(of, c)| (of.clone(), c.wrapping_mul(by))).collect(), mask)
    }

    /// `None` where the product is too large to multiply out.
    fn mul(&self, other: &Poly, mask: u128) -> Option<Poly> {
        if self.0.len() * other.0.len() > TERMS {
            return None;
        }
        let mut out = Vec::with_capacity(self.0.len() * other.0.len());
        for (x, c) in &self.0 {
            for (y, d) in &other.0 {
                if x.len() + y.len() > DEGREE {
                    return None;
                }
                let mut of: Vec<Atom> = x.iter().chain(y).copied().collect();
                of.sort_unstable();
                out.push((of, c.wrapping_mul(*d)));
            }
        }
        Some(Poly::collect(out, mask))
    }
}

/// The polynomials of the terms asked about, each worked out once.
#[derive(Default)]
pub(super) struct Polys {
    of: AHashMap<T, Poly>,
}

impl Polys {
    /// Whether `a` and `b`, bit-vectors of `width` bits, are equal for every value (`Some(true)`), for none (`Some(false)`), or
    /// it is not seen from their form.
    pub(super) fn equal(&mut self, store: &Store, width: u32, a: T, b: T) -> Option<bool> {
        if width == 0 || width > 128 {
            return None;
        }
        let mask = max_of(width);
        self.work_out(store, width, mask, a);
        self.work_out(store, width, mask, b);
        let difference = self.of[&a].add(&self.of[&b].scale(mask, mask), mask);
        match difference.0.as_slice() {
            [] => Some(true),
            [(of, _)] if of.is_empty() => Some(false),
            _ => None,
        }
    }

    /// The parts of `t` whose polynomials its own is made of. All have its width.
    fn operands(store: &Store, t: T, out: &mut Vec<T>) {
        match store.node(t) {
            Node::Bv(BvBin::Add | BvBin::Mul | BvBin::Shl | BvBin::Urem | BvBin::Srem, a, b) => out.extend([*a, *b]),
            Node::BvNeg(a) | Node::BvNot(a) => out.push(*a),
            _ => {}
        }
    }

    /// Parts first and without recursion: a chain of terms may be long.
    fn work_out(&mut self, store: &Store, width: u32, mask: u128, root: T) {
        let mut work = vec![root];
        let mut parts = Vec::new();
        while let Some(&t) = work.last() {
            if self.of.contains_key(&t) {
                work.pop();
                continue;
            }
            parts.clear();
            Self::operands(store, t, &mut parts);
            let before = work.len();
            work.extend(parts.iter().copied().filter(|p| !self.of.contains_key(p)));
            if work.len() == before {
                let poly = self.of_term(store, width, mask, t).filter(|p| p.0.len() <= TERMS).unwrap_or_else(|| Poly::atom(Atom::Term(t)));
                self.of.insert(t, poly);
                work.pop();
            }
        }
    }

    /// `None` for a term that is an unknown of its own.
    fn of_term(&self, store: &Store, width: u32, mask: u128, t: T) -> Option<Poly> {
        let of = |t: &T| &self.of[t];
        Some(match store.node(t) {
            Node::BvC(_, n) => Poly::constant(n & mask),
            Node::BvNeg(a) => of(a).scale(mask, mask),
            // `!x` is `-x - 1`
            Node::BvNot(a) => of(a).scale(mask, mask).add(&Poly::constant(mask), mask),
            Node::Bv(BvBin::Add, a, b) => of(a).add(of(b), mask),
            Node::Bv(BvBin::Mul, a, b) => of(a).mul(of(b), mask)?,
            Node::Bv(BvBin::Shl, a, b) => match of(b).0.as_slice() {
                [] => of(a).clone(),
                [(atoms, by)] if atoms.is_empty() => {
                    if *by >= u128::from(width) { Poly::constant(0) } else { of(a).scale(1 << *by, mask) }
                }
                _ => return None,
            },
            Node::Bv(BvBin::Udiv, a, b) => Poly::atom(Atom::Quot(false, *a, *b)),
            Node::Bv(BvBin::Sdiv, a, b) => Poly::atom(Atom::Quot(true, *a, *b)),
            // `a % b` is `a - (a / b) * b`, as SMT-LIB defines both, by zero and for the least number by -1 too
            Node::Bv(op @ (BvBin::Urem | BvBin::Srem), a, b) => {
                let quotient = Poly::atom(Atom::Quot(*op == BvBin::Srem, *a, *b));
                let product = quotient.mul(of(b), mask)?;
                of(a).add(&product.scale(mask, mask), mask)
            }
            _ => return None,
        })
    }
}
