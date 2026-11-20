//! The graph with more than one width in it: changes of width, comparisons and selects, checked on every value at small widths.

use dark_lang_adt::sync_bump::SyncBump;

use super::{
    extract::{Plan, Step, extract},
    graph::{Ac, CastKind, EGraph, Id, Node, Pred, mask, signed},
    rules::{Limits, saturate},
};

/// An expression with a width for each part.
#[derive(Debug, Clone)]
enum W {
    /// Leaf `n` of this many bits.
    Leaf(u32, u32),
    Const(u128, u32),
    Bin(Ac, Box<W>, Box<W>),
    Cast(CastKind, Box<W>, u32),
    Cmp(Pred, Box<W>, Box<W>),
    Select(Box<W>, Box<W>, Box<W>),
}

use W::*;

fn leaf(n: u32, bits: u32) -> Box<W> {
    Box::new(Leaf(n, bits))
}
fn konst(c: u128, bits: u32) -> Box<W> {
    Box::new(Const(c, bits))
}
fn bin(op: Ac, a: Box<W>, b: Box<W>) -> Box<W> {
    Box::new(Bin(op, a, b))
}
fn cast(kind: CastKind, x: Box<W>, to: u32) -> Box<W> {
    Box::new(Cast(kind, x, to))
}
fn cmp(pred: Pred, a: Box<W>, b: Box<W>) -> Box<W> {
    Box::new(Cmp(pred, a, b))
}
fn select(c: Box<W>, a: Box<W>, b: Box<W>) -> Box<W> {
    Box::new(Select(c, a, b))
}

fn width(e: &W) -> u32 {
    match e {
        Leaf(_, b) | Const(_, b) | Cast(_, _, b) => *b,
        Bin(_, a, _) => width(a),
        Cmp(..) => 1,
        Select(_, a, _) => width(a),
    }
}

fn import(g: &mut EGraph<'_>, e: &W) -> Id {
    match e {
        Leaf(n, bits) => {
            g.set_leaf_width(*n, *bits);
            g.add(Node::Leaf(*n))
        }
        Const(c, bits) => g.konst(*c, *bits),
        Bin(op, a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            g.add_ac(*op, &[a, b])
        }
        Cast(kind, x, to) => {
            let x = import(g, x);
            g.add(Node::Cast(*kind, x, *to as u8))
        }
        Cmp(pred, a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            g.add(Node::Cmp(*pred, a, b))
        }
        Select(c, a, b) => {
            let (c, a, b) = (import(g, c), import(g, a), import(g, b));
            g.add(Node::Select(c, a, b))
        }
    }
}

fn eval(e: &W, leaves: &[u128]) -> u128 {
    let bits = width(e);
    match e {
        Leaf(n, b) => leaves[*n as usize] & mask(*b),
        Const(c, b) => c & mask(*b),
        Bin(op, a, b) => super::graph::eval_ac(*op, eval(a, leaves), eval(b, leaves), bits),
        Cast(kind, x, to) => {
            let v = eval(x, leaves);
            match kind {
                CastKind::ExtU => v,
                CastKind::ExtS => signed(v, width(x)) as u128 & mask(*to),
                CastKind::Trunc => v & mask(*to),
            }
        }
        Cmp(pred, a, b) => u128::from(pred.eval(eval(a, leaves), eval(b, leaves), width(a))),
        Select(c, a, b) => {
            if eval(c, leaves) & 1 == 1 {
                eval(a, leaves)
            } else {
                eval(b, leaves)
            }
        }
    }
}

/// The plan for `e`, and what the graph knows about leaf `n`: `bits` of it and nothing else.
fn optimize(e: &W) -> Plan {
    let bump = SyncBump::new();
    let mut g = EGraph::new(8, &bump);
    let root = import(&mut g, e);
    let limits = Limits::scaled(g.node_count(), 32);
    saturate(&mut g, limits);
    g.check().expect("the graph is canonical after saturating");
    extract(&g, &[root], &|_, _| true).expect("the input itself is in the graph")
}

/// Every assignment of the leaves (of `bits` bits each, `count` leaves): the plan gives what the expression gives.
fn same_on_all(e: &W, plan: &Plan, widths: &[u32]) {
    let total: u128 = widths.iter().map(|&b| 1u128 << b).product();
    for n in 0..total {
        let mut rest = n;
        let leaves: Vec<u128> = widths
            .iter()
            .map(|&b| {
                let v = rest & mask(b);
                rest >>= b;
                v
            })
            .collect();
        assert_eq!(plan.eval(&|l| leaves[l as usize])[0], Some(eval(e, &leaves)), "{e:?} at {leaves:?}\n{plan:?}");
    }
}

fn check(e: Box<W>, widths: &[u32]) -> Plan {
    let plan = optimize(&e);
    same_on_all(&e, &plan, widths);
    plan
}

#[test]
fn a_truncation_of_an_extension_is_the_number_or_a_change_of_width() {
    for kind in [CastKind::ExtU, CastKind::ExtS] {
        // the width it was: nothing
        assert_eq!(check(cast(CastKind::Trunc, cast(kind, leaf(0, 4), 8), 4), &[4]).ops(), 0);
        // narrower than it was: one truncation, not two changes of width
        assert_eq!(check(cast(CastKind::Trunc, cast(kind, leaf(0, 6), 12), 3), &[6]).ops(), 1);
        // between: one extension
        let plan = check(cast(CastKind::Trunc, cast(kind, leaf(0, 3), 12), 7), &[3]);
        assert_eq!(plan.ops(), 1, "{plan:?}");
    }
    // a chain of extensions is one
    assert_eq!(check(cast(CastKind::ExtU, cast(CastKind::ExtU, leaf(0, 3), 6), 9), &[3]).ops(), 1);
    assert_eq!(check(cast(CastKind::ExtS, cast(CastKind::ExtS, leaf(0, 3), 6), 9), &[3]).ops(), 1);
    // a sign extension of a zero extension is a zero extension
    let plan = check(cast(CastKind::ExtS, cast(CastKind::ExtU, leaf(0, 3), 6), 9), &[3]);
    assert!(matches!(plan.steps.last(), Some(Step::Cast(CastKind::ExtU, ..))), "{plan:?}");
}

#[test]
fn arithmetic_that_is_read_in_a_narrow_width_is_done_in_it() {
    // trunc(extu(x) + extu(y)): one addition in 4 bits, not two extensions, an addition and a truncation
    let e = cast(CastKind::Trunc, bin(Ac::Add, cast(CastKind::ExtU, leaf(0, 4), 8), cast(CastKind::ExtU, leaf(1, 4), 8)), 4);
    let plan = check(e, &[4, 4]);
    assert_eq!(plan.ops(), 1, "{plan:?}");
    // a product and a mask the same way
    let e = cast(CastKind::Trunc, bin(Ac::Mul, cast(CastKind::ExtS, leaf(0, 4), 8), cast(CastKind::ExtS, leaf(1, 4), 8)), 4);
    assert_eq!(check(e, &[4, 4]).ops(), 1);
    let e = cast(CastKind::Trunc, bin(Ac::And, cast(CastKind::ExtU, leaf(0, 4), 8), konst(0x0b, 8)), 4);
    assert_eq!(check(e, &[4]).ops(), 1);
}

#[test]
fn a_comparison_is_decided_by_what_is_known_and_is_made_in_the_narrow_width() {
    // x & 7 < 8 for every x: always
    let plan = check(cmp(Pred::Ult, bin(Ac::And, leaf(0, 6), konst(7, 6)), konst(8, 6)), &[6]);
    assert_eq!(plan.ops(), 0);
    assert!(matches!(plan.steps[plan.roots[0]], Step::Const(1, 1)));
    // a number is not less than itself, and is equal to itself
    assert!(matches!(check(cmp(Pred::Slt, leaf(0, 4), leaf(0, 4)), &[4]).steps[0], Step::Const(0, 1)));
    assert!(matches!(check(cmp(Pred::Eq, leaf(0, 4), leaf(0, 4)), &[4]).steps[0], Step::Const(1, 1)));
    // two numbers widened by zeros are compared in the width they were, signed or not
    let e = cmp(Pred::Slt, cast(CastKind::ExtU, leaf(0, 4), 8), cast(CastKind::ExtU, leaf(1, 4), 8));
    let plan = check(e, &[4, 4]);
    assert_eq!(plan.ops(), 1, "{plan:?}");
    // and a widened number and a constant that fits
    let e = cmp(Pred::Ult, cast(CastKind::ExtU, leaf(0, 4), 8), konst(11, 8));
    assert_eq!(check(e, &[4]).ops(), 1);
    // a number widened by zeros is less than what no 4-bit number reaches
    let e = cmp(Pred::Ult, cast(CastKind::ExtU, leaf(0, 4), 8), konst(16, 8));
    assert_eq!(check(e, &[4]).ops(), 0);
}

#[test]
fn a_select_of_a_comparison_of_what_it_picks_is_a_minimum_or_a_maximum() {
    for (pred, picks_first, op) in [
        (Pred::Slt, true, Ac::MinS),
        (Pred::Sle, true, Ac::MinS),
        (Pred::Sgt, true, Ac::MaxS),
        (Pred::Sge, true, Ac::MaxS),
        (Pred::Ult, true, Ac::MinU),
        (Pred::Ugt, true, Ac::MaxU),
        (Pred::Slt, false, Ac::MaxS),
        (Pred::Ugt, false, Ac::MinU),
    ] {
        let (a, b) = (leaf(0, 4), leaf(1, 4));
        let c = cmp(pred, a.clone(), b.clone());
        let e = if picks_first { select(c, a, b) } else { select(c, b, a) };
        let plan = check(e, &[4, 4]);
        assert_eq!(plan.ops(), 1, "{pred:?} {picks_first}: {plan:?}");
        assert!(matches!(plan.steps.last(), Some(Step::Bin(super::extract::Op::Ac(found), ..)) if *found == op), "{pred:?} {picks_first}: {plan:?}");
    }
    // equal or not equal: one of the two
    let (a, b) = (leaf(0, 4), leaf(1, 4));
    assert_eq!(check(select(cmp(Pred::Eq, a.clone(), b.clone()), a.clone(), b.clone()), &[4, 4]).ops(), 0);
    assert_eq!(check(select(cmp(Pred::Ne, a.clone(), b.clone()), a, b), &[4, 4]).ops(), 0);
}

#[test]
fn a_select_of_bits_is_logic_and_of_constants_is_a_bit_as_a_number() {
    let c = cmp(Pred::Slt, leaf(0, 4), leaf(1, 4));
    assert_eq!(check(select(c.clone(), konst(1, 1), konst(0, 1)), &[4, 4]).ops(), 1);
    // a select of one and zero and an extension of the bit cost the same: either is the answer
    let plan = check(select(c.clone(), konst(1, 8), konst(0, 8)), &[4, 4]);
    assert_eq!(plan.ops(), 2, "{plan:?}");
    // the same arm twice, and a condition that is a constant
    assert_eq!(check(select(c, leaf(0, 4), leaf(0, 4)), &[4, 4]).ops(), 0);
    assert_eq!(check(select(konst(1, 1), leaf(0, 4), leaf(1, 4)), &[4, 4]).ops(), 0);
}

/// Every expression of a few shapes over a few widths is what the plan says.
#[test]
fn what_it_finds_is_the_value_across_widths() {
    let kinds = [CastKind::ExtU, CastKind::ExtS, CastKind::Trunc];
    let mut count = 0;
    for &k1 in &kinds {
        for &k2 in &kinds {
            for pred in [Pred::Eq, Pred::Slt, Pred::Ule, Pred::Ugt] {
                // a leaf of 4 bits taken to 3, 4, 6 and 8 bits and back, compared with another leaf taken the same way
                for (w1, w2) in [(6, 3), (8, 6), (3, 6), (6, 8)] {
                    let a = |n| {
                        let first = if (k1 == CastKind::Trunc) == (w1 < 4) { w1 } else { 8 };
                        let x = cast(if first < 4 { CastKind::Trunc } else { k1.max_ext() }, leaf(n, 4), first);
                        let back = if w2 < first { CastKind::Trunc } else if k2 == CastKind::Trunc { CastKind::ExtU } else { k2 };
                        cast(back, x, w2)
                    };
                    let e = select(cmp(pred, a(0), a(1)), a(0), a(1));
                    let plan = optimize(&e);
                    same_on_all(&e, &plan, &[4, 4]);
                    count += 1;
                }
            }
        }
    }
    assert!(count > 100, "{count}");
}

trait MaxExt {
    fn max_ext(self) -> CastKind;
}

impl MaxExt for CastKind {
    /// An extension (a truncation is made an unsigned extension).
    fn max_ext(self) -> CastKind {
        if self == CastKind::Trunc { CastKind::ExtU } else { self }
    }
}
