//! A cheap look at a block before the e-graph is built: is there anything in it the rules could use?
//!
//! The rules of the graph need a site: constants that are not next to each other (`(x + 1) + y + 2`), a product by a power of two,
//! a product by a constant of a sum with a constant (`(i + 1) * 4`), a sum whose terms share a factor (`a*b + a*c`), a term that is
//! there twice or with both signs (`x + x`, `x - x`), an operand of an idempotent op that is there twice. A block with none of them
//! (a hash, a blend, a chain of unrelated ops) has nothing for the graph, and building it only costs. The look is one pass over the
//! ops and a few operands of each, where the graph is a few rounds over every node of it.
//!
//! It may say "yes" when the graph then finds nothing (the graph only replaces what gets cheaper), and it must not say "no" when the
//! graph would find something: `measure_against_the_canonicalizer` counts the second.

use super::{
    extract::Op,
    graph::{Ac, CastKind, Pred, Shift},
};

/// An operand of an op of the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Src {
    Const(u128),
    /// The result of the op of the block with this number.
    Value(usize),
    /// Anything else (a block argument, a load, a value of another block), by a number that is the same for the same value.
    Leaf(usize),
    /// A leaf the IR says is small (zero-extended from a narrower integer): a mask, a shift or a division of it is something to look at.
    Narrow(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Ac(Ac),
    Sub,
    Shift(Shift),
    Cast(CastKind),
    Cmp(Pred),
    /// The condition is `a`, the value when it is one `b`, the other `c`.
    Select,
}

impl Kind {
    pub fn cost_in(self, model: &super::cost::CostModel) -> u32 {
        match self {
            Kind::Ac(op) => Op::Ac(op).cost_in(model),
            Kind::Sub => Op::Sub.cost_in(model),
            Kind::Shift(s) => Op::Shift(s).cost_in(model),
            Kind::Cast(_) => model.cast,
            Kind::Cmp(_) => model.compare,
            Kind::Select => model.select,
        }
    }
}

/// An op of the block with up to three operands (the ones it has not are `Const(0)`).
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub kind: Kind,
    pub a: Src,
    pub b: Src,
    pub c: Src,
}

/// The most terms or factors looked at for one op: a sum of more is looked at as the part of it that is.
const REACH: usize = 16;

fn is_add(kind: Kind) -> bool {
    matches!(kind, Kind::Ac(Ac::Add) | Kind::Sub)
}

/// The terms of the sum an op starts, with their signs, going down through adds and subtractions.
fn terms(ops: &[Site], at: usize, negative: bool, out: &mut Vec<(Src, bool)>, depth: usize) {
    let op = ops[at];
    for (src, flips) in [(op.a, false), (op.b, op.kind == Kind::Sub)] {
        let sign = negative ^ flips;
        match src {
            Src::Value(i) if depth < 8 && out.len() < REACH && is_add(ops[i].kind) => terms(ops, i, sign, out, depth + 1),
            _ => out.push((src, sign)),
        }
    }
}

/// The operands of the chain of `op` an op starts (the leaves of the nested ops of the same kind).
fn chain(ops: &[Site], at: usize, op: Ac, out: &mut Vec<Src>, depth: usize) {
    for src in [ops[at].a, ops[at].b] {
        match src {
            Src::Value(i) if depth < 8 && out.len() < REACH && ops[i].kind == Kind::Ac(op) => chain(ops, i, op, out, depth + 1),
            _ => out.push(src),
        }
    }
}

/// The factors of a term: the operands of the product it is (a shift left by a constant is a product by a power of two), or itself.
fn factors(ops: &[Site], term: Src) -> Vec<Src> {
    if let Src::Value(i) = term {
        match (ops[i].kind, ops[i].b) {
            (Kind::Ac(Ac::Mul), _) => {
                let mut out = Vec::new();
                chain(ops, i, Ac::Mul, &mut out, 0);
                return out;
            }
            (Kind::Shift(Shift::Shl), Src::Const(k)) if k < 128 => return vec![ops[i].a, Src::Const(1u128 << k)],
            _ => {}
        }
    }
    vec![term]
}

fn has_const(srcs: &[(Src, bool)]) -> bool {
    srcs.iter().any(|(s, _)| matches!(s, Src::Const(_)))
}

/// Whether an operand is known to be small: a leaf the IR bounds, or what a mask, a shift right, a division or a remainder makes.
fn is_small(ops: &[Site], src: Src) -> bool {
    match src {
        Src::Narrow(_) => true,
        Src::Value(i) if matches!(ops[i].kind, Kind::Cast(CastKind::ExtU | CastKind::Trunc)) => true,
        Src::Value(i) => matches!(
            ops[i].kind,
            Kind::Ac(Ac::And | Ac::Or | Ac::MinU) | Kind::Shift(Shift::ShrU | Shift::ShrS | Shift::Shl | Shift::DivU | Shift::RemU)
        ) && (matches!(ops[i].a, Src::Const(_)) || matches!(ops[i].b, Src::Const(_))),
        _ => false,
    }
}

/// Whether anything in `ops` is a site for a rule of the graph.
pub fn has_site(ops: &[Site]) -> bool {
    // the same op on the same operands twice (in either order for an op that does not mind): one in the graph, whatever the rest is
    let mut seen: ahash::AHashSet<(Kind, Src, Src, Src)> = ahash::AHashSet::with_capacity(ops.len());
    for op in ops {
        let key = match op.kind {
            Kind::Ac(_) if op.a > op.b => (op.kind, op.b, op.a, op.c),
            _ => (op.kind, op.a, op.b, op.c),
        };
        if !seen.insert(key) {
            return true;
        }
    }
    for (at, op) in ops.iter().enumerate() {
        // a mask, a minimum, a maximum, a shift right, a division or a remainder by a constant of something that is small: the bound makes it nothing or the value
        let by_constant = matches!(op.kind, Kind::Ac(Ac::And | Ac::Or | Ac::MinU | Ac::MaxU) | Kind::Shift(Shift::ShrU | Shift::ShrS | Shift::DivU | Shift::RemU));
        if by_constant {
            let (small, constant) = match (op.a, op.b) {
                (x, Src::Const(_)) => (x, true),
                (Src::Const(_), x) => (x, true),
                (x, _) => (x, false),
            };
            if constant && is_small(ops, small) {
                return true;
            }
        }
        match op.kind {
            // a change of width of a constant, of a change of width, or a truncation of arithmetic (which is done in the narrow width)
            Kind::Cast(kind) => {
                if matches!(op.a, Src::Const(_)) {
                    return true;
                }
                if let Src::Value(i) = op.a {
                    let narrows = kind == CastKind::Trunc
                        && matches!(ops[i].kind, Kind::Ac(Ac::Add | Ac::Mul | Ac::And | Ac::Or | Ac::Xor) | Kind::Sub | Kind::Shift(Shift::Shl) | Kind::Select);
                    if narrows || matches!(ops[i].kind, Kind::Cast(_)) {
                        return true;
                    }
                }
            }
            // a comparison with a constant, with itself, of something small, or of something that changed width
            Kind::Cmp(_) => {
                let changed = |s: Src| matches!(s, Src::Value(i) if matches!(ops[i].kind, Kind::Cast(_)));
                if op.a == op.b
                    || matches!(op.a, Src::Const(_))
                    || matches!(op.b, Src::Const(_))
                    || is_small(ops, op.a)
                    || is_small(ops, op.b)
                    || changed(op.a)
                    || changed(op.b)
                {
                    return true;
                }
            }
            // a select of what it compares (a minimum or a maximum), of one value twice, on a constant, or between constants
            Kind::Select => {
                if op.b == op.c || matches!(op.a, Src::Const(_)) || (matches!(op.b, Src::Const(_)) && matches!(op.c, Src::Const(_))) {
                    return true;
                }
                if let Src::Value(i) = op.a {
                    if matches!(ops[i].kind, Kind::Cmp(_)) && ((ops[i].a, ops[i].b) == (op.b, op.c) || (ops[i].a, ops[i].b) == (op.c, op.b)) {
                        return true;
                    }
                }
            }
            Kind::Ac(ac) => {
                // `x * 2^k` is a shift
                if ac == Ac::Mul {
                    for src in [op.a, op.b] {
                        if matches!(src, Src::Const(c) if c > 1 && c.is_power_of_two()) {
                            return true;
                        }
                    }
                    // `k * (x + c)`
                    for (k, other) in [(op.a, op.b), (op.b, op.a)] {
                        if let (Src::Const(_), Src::Value(i)) = (k, other) {
                            if is_add(ops[i].kind) {
                                let mut ts = Vec::new();
                                terms(ops, i, false, &mut ts, 0);
                                if has_const(&ts) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                // constants that are not next to each other, and an operand that is there twice
                let mut flat = Vec::new();
                chain(ops, at, ac, &mut flat, 0);
                let consts = flat.iter().filter(|s| matches!(s, Src::Const(_))).count();
                if consts >= 2 {
                    return true;
                }
                for (i, s) in flat.iter().enumerate() {
                    if flat[..i].contains(s) {
                        return true;
                    }
                }
            }
            // a division or a remainder by a power of two (or one) is a shift or a mask
            Kind::Shift(Shift::DivU | Shift::RemU) => {
                if matches!(op.b, Src::Const(c) if c.is_power_of_two()) {
                    return true;
                }
            }
            Kind::Shift(Shift::Shl) => {
                // `(x + c) << k` is a product by a constant of a sum with a constant
                if let (Src::Value(i), Src::Const(_)) = (op.a, op.b) {
                    if is_add(ops[i].kind) {
                        let mut ts = Vec::new();
                        terms(ops, i, false, &mut ts, 0);
                        if has_const(&ts) {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
        if is_add(op.kind) {
            let mut ts = Vec::new();
            terms(ops, at, false, &mut ts, 0);
            // constants that are not next to each other, in a sum that has both signs (`1 - x - (128 + y)`)
            if ts.iter().filter(|(s, _)| matches!(s, Src::Const(_))).count() >= 2 {
                return true;
            }
            // a zero in a sum of three terms or more (`a + (0 - b)` is `a - b`)
            if ts.len() >= 3 && ts.iter().any(|(s, _)| *s == Src::Const(0)) {
                return true;
            }
            // a term with both signs cancels
            for (i, (s, neg)) in ts.iter().enumerate() {
                if ts[..i].iter().any(|(t, n)| t == s && n != neg) {
                    return true;
                }
            }
            // two terms with a factor in common
            let all: Vec<Vec<Src>> = ts.iter().map(|(s, _)| factors(ops, *s)).collect();
            for i in 0..all.len() {
                for j in i + 1..all.len() {
                    if all[i].iter().any(|f| all[j].contains(f)) && (all[i].len() > 1 || all[j].len() > 1 || all[i] == all[j]) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kind: Kind, a: Src, b: Src) -> Site {
        Site { kind, a, b, c: Src::Const(0) }
    }
    use Kind::{Ac as A, Shift as Sh, Sub};
    use Src::{Const as C, Leaf as L, Value as V};

    #[test]
    fn a_chain_with_nothing_in_it_is_no_site() {
        // (x ^ y) * 3, then ^ z, then * 5
        let ops = [
            op(A(Ac::Xor), L(0), L(1)),
            op(A(Ac::Mul), V(0), C(3)),
            op(A(Ac::Xor), V(1), L(2)),
            op(A(Ac::Mul), V(2), C(5)),
        ];
        assert!(!has_site(&ops));
    }

    #[test]
    fn each_site_the_rules_use_is_seen() {
        // (x + 1) + y + 2: constants apart
        assert!(has_site(&[
            op(A(Ac::Add), L(0), C(1)),
            op(A(Ac::Add), V(0), L(1)),
            op(A(Ac::Add), V(1), C(2)),
        ]));
        // x * 8
        assert!(has_site(&[op(A(Ac::Mul), L(0), C(8))]));
        // (i + 1) * 4
        assert!(has_site(&[op(A(Ac::Add), L(0), C(1)), op(A(Ac::Mul), V(0), C(4))]));
        // (i + 1) << 2
        assert!(has_site(&[op(A(Ac::Add), L(0), C(1)), op(Sh(Shift::Shl), V(0), C(2))]));
        // a*b - a*c
        assert!(has_site(&[
            op(A(Ac::Mul), L(0), L(1)),
            op(A(Ac::Mul), L(0), L(2)),
            op(Sub, V(0), V(1)),
        ]));
        // a*b + a
        assert!(has_site(&[op(A(Ac::Mul), L(0), L(1)), op(A(Ac::Add), V(0), L(0))]));
        // x + x, x - x, (x + y) - x
        assert!(has_site(&[op(A(Ac::Add), L(0), L(0))]));
        assert!(has_site(&[op(Sub, L(0), L(0))]));
        assert!(has_site(&[op(A(Ac::Add), L(0), L(1)), op(Sub, V(0), L(0))]));
        // x & y & x
        assert!(has_site(&[op(A(Ac::And), L(0), L(1)), op(A(Ac::And), V(0), L(0))]));
        // x * 2 - x, and a + (0 - b)
        assert!(has_site(&[op(Sh(Shift::Shl), L(0), C(1)), op(Sub, V(0), L(0))]));
        assert!(has_site(&[op(Sub, C(0), L(1)), op(A(Ac::Add), L(0), V(0))]));
        // 1 - x - (128 + y): two constants in a sum of both signs
        assert!(has_site(&[
            op(Sub, C(1), L(0)),
            op(A(Ac::Add), C(128), L(1)),
            op(Sub, V(0), V(1)),
        ]));
    }

    #[test]
    fn the_same_op_on_the_same_operands_twice_is_a_site() {
        assert!(has_site(&[op(Sub, L(0), L(1)), op(A(Ac::Xor), V(0), L(2)), op(Sub, L(0), L(1))]));
        // either way round for an op that does not mind, and not for one that does
        assert!(has_site(&[op(A(Ac::Xor), L(0), L(1)), op(A(Ac::Xor), L(1), L(0))]));
        assert!(!has_site(&[op(Sub, L(0), L(1)), op(Sub, L(1), L(0))]));
    }

    #[test]
    fn products_of_different_things_added_are_no_site() {
        // a*b + c*d
        assert!(!has_site(&[
            op(A(Ac::Mul), L(0), L(1)),
            op(A(Ac::Mul), L(2), L(3)),
            op(A(Ac::Add), V(0), V(1)),
        ]));
        // a one-term-apart sum by a variable: (x + y) * z
        assert!(!has_site(&[op(A(Ac::Add), L(0), L(1)), op(A(Ac::Mul), V(0), L(2))]));
    }
}
