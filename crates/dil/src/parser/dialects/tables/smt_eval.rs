//! Terms on concrete numbers, many inputs at once: the cheap way to see that assertions *can* hold, before a search for why they
//! can't. An input that satisfies them is one the search would have to find; none found says nothing.

use super::smt_solver::{BvBin, Node, Sort, Store, T};
use crate::parser::analysis::ranges::max_of;

/// How many inputs are tried.
const INPUTS: usize = 16;

/// A term's value on each input, a Bool as 0 or 1.
type Values = [u128; INPUTS];

/// The values of a [`Store`]'s terms, each worked out once.
#[derive(Default)]
pub struct Samples {
    /// `None` for a term with no number: wider than 128 bits, or of a kind that is not followed.
    of: Vec<Option<Values>>,
    widths: Vec<u32>,
}

impl Samples {
    /// Whether one of the inputs makes every one of `assertions`, Bools, true.
    pub fn satisfy(&mut self, store: &Store, assertions: &[T]) -> bool {
        // (a term is made after its parts, so in number order)
        for t in self.of.len()..store.len() {
            let (values, width) = self.work_out(store, t as T).unzip();
            self.of.push(values);
            self.widths.push(width.unwrap_or(0));
        }
        (0..INPUTS).any(|i| assertions.iter().all(|&t| self.of[t as usize].is_some_and(|v| v[i] == 1)))
    }

    /// The values of `t` and its width, 1 for a Bool.
    fn work_out(&self, store: &Store, t: T) -> Option<(Values, u32)> {
        let of = |t: &T| self.of[*t as usize].map(|v| (v, self.widths[*t as usize]));
        let each = |width: u32, value: &dyn Fn(usize) -> u128| {
            let mask = max_of(width);
            (std::array::from_fn(|i| value(i) & mask), width)
        };
        // the values of `items` put together by `join`, from `first`
        let fold = |items: &[T], first: u128, join: fn(u128, u128) -> u128| {
            items.iter().try_fold([first; INPUTS], |all, t| of(t).map(|(v, _)| std::array::from_fn(|i| join(all[i], v[i])))).map(|v| (v, 1))
        };
        match store.node(t) {
            Node::BoolC(b) => Some(([u128::from(*b); INPUTS], 1)),
            &Node::BvC(width, n) if width <= 128 => Some(each(width, &|_| n)),
            Node::Var(id, Sort::Bool) => Some(each(1, &|i| input(*id, i, 1))),
            &Node::Var(id, Sort::Bv(width)) if width <= 128 => Some(each(width, &|i| input(id, i, width))),
            Node::Not(a) => of(a).map(|(a, _)| each(1, &|i| a[i] ^ 1)),
            Node::And(items) => fold(items, 1, |x, y| x & y),
            Node::Or(items) => fold(items, 0, |x, y| x | y),
            Node::Xor(items) => fold(items, 0, |x, y| x ^ y),
            Node::Implies(a, b) => of(a).zip(of(b)).map(|((a, _), (b, _))| each(1, &|i| (a[i] ^ 1) | b[i])),
            Node::Eq(items) | Node::Distinct(items) => {
                let &[a, b] = items.as_slice() else { return None };
                let differ = matches!(store.node(t), Node::Distinct(_));
                of(&a).zip(of(&b)).map(|((a, _), (b, _))| each(1, &|i| u128::from((a[i] != b[i]) == differ)))
            }
            Node::Ite(c, a, b) => {
                let ((c, _), (a, width), (b, _)) = (of(c)?, of(a)?, of(b)?);
                Some(each(width, &|i| if c[i] == 1 { a[i] } else { b[i] }))
            }
            Node::BvNeg(a) => of(a).map(|(a, width)| each(width, &|i| a[i].wrapping_neg())),
            Node::BvNot(a) => of(a).map(|(a, width)| each(width, &|i| !a[i])),
            &Node::Extract(a, low, width) => of(&a).map(|(a, _)| each(width, &|i| a[i] >> low)),
            &Node::Repeat(a, times) => {
                let (a, part) = of(&a)?;
                let width = part.checked_mul(times).filter(|&w| w <= 128)?;
                Some(each(width, &|i| (0..times).fold(0, |all, n| all | (a[i] << (n * part)))))
            }
            &Node::BvCmp(predicate, a, b) => {
                let ((a, width), (b, _)) = (of(&a)?, of(&b)?);
                // (with the sign bit turned over, signed order is unsigned order)
                let turn = if predicate < 4 { 1 << (width - 1) } else { 0 };
                Some(each(1, &|i| {
                    let (x, y) = (a[i] ^ turn, b[i] ^ turn);
                    u128::from(match predicate % 4 {
                        0 => x < y,
                        1 => x <= y,
                        2 => x > y,
                        _ => x >= y,
                    })
                }))
            }
            &Node::Bv(op, a, b) => {
                let ((a, width), (b, other)) = (of(&a)?, of(&b)?);
                let out = if op == BvBin::Concat { width + other } else { width };
                (out <= 128).then(|| each(out, &|i| binary(op, a[i], b[i], width, other)))
            }
            _ => None,
        }
    }
}

/// The splitmix64 mixer: numbers with no pattern, the same from the same seed everywhere.
pub(crate) fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// The `i`th input of the variable `id`: the numbers where arithmetic changes its mind, small ones and any, mixed differently
/// for each variable, and the same in every build.
fn input(id: u32, i: usize, width: u32) -> u128 {
    let z = mix(u64::from(id) << 8 | i as u64);
    let top = 1u128 << (width - 1);
    match z % 8 {
        0 => 0,
        1 => 1,
        2 => max_of(width),
        3 => top,
        4 => top - 1,
        5 | 6 => u128::from(z >> 8) % 200,
        _ => u128::from(z) << 64 | u128::from(z.rotate_left(17)),
    }
}

/// `a op b` as SMT-LIB defines it, on numbers of `width` bits (`b` of `other`, for a concatenation).
fn binary(op: BvBin, a: u128, b: u128, width: u32, other: u32) -> u128 {
    let mask = max_of(width);
    let negative = |n: u128| n >> (width - 1) == 1;
    let negate = |n: u128| n.wrapping_neg() & mask;
    let size = |n: u128| if negative(n) { negate(n) } else { n };
    let quotient = |a: u128, b: u128| a.checked_div(b).unwrap_or(mask);
    let remainder = |a: u128, b: u128| a.checked_rem(b).unwrap_or(a);
    let amount = u32::try_from(b).ok().filter(|&n| n < width);
    match op {
        BvBin::Add => a.wrapping_add(b),
        BvBin::Mul => a.wrapping_mul(b),
        BvBin::And => a & b,
        BvBin::Or => a | b,
        BvBin::Xor => a ^ b,
        BvBin::Shl => amount.map_or(0, |n| a << n),
        BvBin::Lshr => amount.map_or(0, |n| a >> n),
        BvBin::Ashr => {
            let fill = if negative(a) { mask } else { 0 };
            amount.map_or(fill, |n| (a >> n) | (fill & !(mask >> n)))
        }
        BvBin::Udiv => quotient(a, b),
        BvBin::Urem => remainder(a, b),
        BvBin::Sdiv => {
            let q = quotient(size(a), size(b));
            if negative(a) != negative(b) { negate(q) } else { q }
        }
        BvBin::Srem => {
            let r = remainder(size(a), size(b));
            if negative(a) { negate(r) } else { r }
        }
        BvBin::Smod => {
            let r = remainder(size(a), size(b));
            match (r == 0, negative(a), negative(b)) {
                (true, ..) | (false, false, false) => r,
                (false, true, false) => negate(r).wrapping_add(b),
                (false, false, true) => r.wrapping_add(b),
                (false, true, true) => negate(r),
            }
        }
        BvBin::Concat => a << other | b,
    }
}

#[cfg(test)]
mod tests {
    use super::super::smt_solver::Verdict;
    use super::*;

    /// Every operation and comparison on every pair of 4-bit numbers: what is worked out here is what the circuits say.
    #[test]
    fn numbers_and_circuits_agree() {
        use BvBin::*;
        for op in [Add, Mul, And, Or, Xor, Shl, Lshr, Ashr, Udiv, Urem, Sdiv, Srem, Smod, Concat] {
            for a in 0..16u128 {
                for b in 0..16u128 {
                    let mut st = Store::new();
                    let (x, y) = (st.add(Node::BvC(4, a)), st.add(Node::BvC(4, b)));
                    let result = st.add(Node::Bv(op, x, y));
                    let n = binary(op, a, b, 4, 4) & max_of(if op == Concat { 8 } else { 4 });
                    let n = st.add(Node::BvC(if op == Concat { 8 } else { 4 }, n));
                    let same = st.add(Node::Eq(vec![result, n]));
                    let not = st.add(Node::Not(same));
                    assert_eq!(st.check(&[not]), Verdict::Unsat, "{op:?} {a} {b}");
                    assert!(Samples::default().satisfy(&st, &[same]), "{op:?} {a} {b}");
                }
            }
        }
    }

    #[test]
    fn an_input_is_found_where_many_are_and_not_where_none_is() {
        let mut st = Store::new();
        let (a, b) = (st.var(Sort::Bv(32)), st.var(Sort::Bv(32)));
        let below = st.add(Node::BvCmp(4, a, b));
        let same = st.add(Node::Eq(vec![a, b]));
        let mut samples = Samples::default();
        assert!(samples.satisfy(&st, &[below]));
        assert!(!samples.satisfy(&st, &[below, same]));
    }
}
