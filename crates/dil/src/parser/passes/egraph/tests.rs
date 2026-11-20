//! The e-graph on small expressions: it finds the cheap form, and what it finds computes the same value.

use dark_lang_adt::sync_bump::SyncBump;

use super::{
    extract::{Op, Plan, Step, extract},
    graph::{Ac, EGraph, Id, Node, Shift, eval_ac, eval_shift, mask},
    rules::{Limits, saturate, saturate_measured},
};

#[derive(Debug, Clone)]
pub(super) enum E {
    Var(u32),
    Const(u128),
    Bin(Ac, Box<E>, Box<E>),
    Sub(Box<E>, Box<E>),
    Neg(Box<E>),
    Shl(Box<E>, u32),
    DivU(Box<E>, u128),
    RemU(Box<E>, u128),
    DivS(Box<E>, u128),
    RemS(Box<E>, u128),
}

use E::*;

fn var(i: u32) -> Box<E> {
    Box::new(Var(i))
}
fn k(c: u128) -> Box<E> {
    Box::new(Const(c))
}
fn bin(op: Ac, a: Box<E>, b: Box<E>) -> Box<E> {
    Box::new(Bin(op, a, b))
}
fn add(a: Box<E>, b: Box<E>) -> Box<E> {
    bin(Ac::Add, a, b)
}
fn mul(a: Box<E>, b: Box<E>) -> Box<E> {
    bin(Ac::Mul, a, b)
}
fn sub(a: Box<E>, b: Box<E>) -> Box<E> {
    Box::new(Sub(a, b))
}

fn import<'a>(g: &mut EGraph<'a>, e: &E) -> Id {
    match e {
        Var(i) => g.add(Node::Leaf(*i)),
        Const(c) => g.add(Node::Const(*c)),
        Bin(op, a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            g.add_ac(*op, &[a, b])
        }
        Sub(a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            let nb = g.add(Node::Neg(b));
            g.add_ac(Ac::Add, &[a, nb])
        }
        Neg(a) => {
            let a = import(g, a);
            g.add(Node::Neg(a))
        }
        Shl(a, n) => {
            let a = import(g, a);
            let n = g.add(Node::Const(*n as u128));
            g.add(Node::Shift(Shift::Shl, a, n))
        }
        DivU(a, d) | RemU(a, d) | DivS(a, d) | RemS(a, d) => {
            let a = import(g, a);
            let d = g.add(Node::Const(*d));
            let op = match e {
                DivU(..) => Shift::DivU,
                RemU(..) => Shift::RemU,
                DivS(..) => Shift::DivS,
                _ => Shift::RemS,
            };
            g.add(Node::Shift(op, a, d))
        }
    }
}

fn eval(e: &E, vars: &[u128], bits: u32) -> Option<u128> {
    let m = mask(bits);
    Some(match e {
        Var(i) => vars[*i as usize] & m,
        Const(c) => c & m,
        Bin(op, a, b) => eval_ac(*op, eval(a, vars, bits)?, eval(b, vars, bits)?, bits),
        Sub(a, b) => eval(a, vars, bits)?.wrapping_sub(eval(b, vars, bits)?) & m,
        Neg(a) => 0u128.wrapping_sub(eval(a, vars, bits)?) & m,
        Shl(a, n) => eval_shift(Shift::Shl, eval(a, vars, bits)?, *n as u128, bits)?,
        DivU(a, d) => eval_shift(Shift::DivU, eval(a, vars, bits)?, *d, bits)?,
        RemU(a, d) => eval_shift(Shift::RemU, eval(a, vars, bits)?, *d, bits)?,
        DivS(a, d) => eval_shift(Shift::DivS, eval(a, vars, bits)?, *d, bits)?,
        RemS(a, d) => eval_shift(Shift::RemS, eval(a, vars, bits)?, *d, bits)?,
    })
}

/// The plan for `e`: saturated and extracted.
fn optimize(e: &E, bits: u32) -> (Plan, super::rules::Stats) {
    let bump = SyncBump::new();
    let mut g = EGraph::new(bits, &bump);
    let root = import(&mut g, e);
    let limits = Limits::scaled(g.node_count(), 32);
    let stats = saturate(&mut g, limits);
    g.check().expect("the graph is canonical after saturating");
    let plan = extract(&g, &[root], &|_, _| true).expect("the input itself is in the graph");
    (plan, stats)
}

/// What `e` costs written as it is (its ops, each counted once).
fn written_cost(e: &E) -> u32 {
    match e {
        Var(_) | Const(_) => 0,
        Bin(op, a, b) => Op::Ac(*op).cost() + written_cost(a) + written_cost(b),
        Sub(a, b) => 1 + written_cost(a) + written_cost(b),
        Neg(a) => 1 + written_cost(a),
        Shl(a, _) => 1 + written_cost(a),
        DivU(a, _) | RemU(a, _) | DivS(a, _) | RemS(a, _) => 20 + written_cost(a),
    }
}

fn same_value(e: &E, plan: &Plan, bits: u32, samples: u64) {
    let mut seed = 0x9e3779b97f4a7c15u64 ^ samples;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..samples {
        let vars: Vec<u128> = (0..4)
            .map(|_| ((next() as u128) << 64 | next() as u128) & mask(bits))
            .collect();
        // edge values as well as random ones
        for vars in [
            vars.clone(),
            vec![0, 1, mask(bits), 1u128 << (bits - 1)],
            vec![mask(bits); 4],
        ] {
            let want = eval(e, &vars, bits);
            let got = plan.eval(bits, &|l| vars[l as usize])[0];
            if want.is_some() {
                assert_eq!(got, want, "{e:?} at {bits} bits with {vars:?}\nplan {plan:?}");
            }
        }
    }
}

fn check(e: Box<E>, bits: u32) -> Plan {
    let (plan, _) = optimize(&e, bits);
    same_value(&e, &plan, bits, 64);
    plan
}

#[test]
fn x_minus_x_is_zero() {
    let plan = check(sub(var(0), var(0)), 32);
    assert_eq!(plan.ops(), 0, "{plan:?}");
}

#[test]
fn a_chain_with_a_variable_between_its_constants_folds_them() {
    // ((x + 1) + y) + 2: the canonicalizer cannot, the constants are not next to each other
    let e = add(add(add(var(0), k(1)), var(1)), k(2));
    let plan = check(e, 32);
    assert_eq!(plan.ops(), 2, "x + y + 3: {plan:?}");
}

#[test]
fn what_cancels_after_distributing_is_a_constant() {
    // 2 * (x + 3) - 2 * x is 6
    let e = sub(mul(k(2), add(var(0), k(3))), mul(k(2), var(0)));
    let plan = check(e, 32);
    assert_eq!(plan.ops(), 0, "{plan:?}");
    assert_eq!(plan.steps[plan.roots[0]], Step::Const(6));
}

#[test]
fn a_common_factor_is_taken_out() {
    // a*b - a*c is a * (b - c): two ops and a multiply, not three and two multiplies
    let e = sub(mul(var(0), var(1)), mul(var(0), var(2)));
    let written = written_cost(&e);
    let plan = check(e, 32);
    assert!(plan.cost() < written, "{} < {written}: {plan:?}", plan.cost());
    assert_eq!(plan.ops(), 2, "{plan:?}");
}

#[test]
fn a_product_by_a_power_of_two_is_a_shift() {
    let plan = check(mul(var(0), k(8)), 32);
    assert!(
        matches!(plan.steps.last(), Some(Step::Bin(Op::Shift(Shift::Shl), ..))),
        "{plan:?}"
    );
    assert_eq!(plan.cost(), 1);
}

#[test]
fn a_sum_of_the_same_value_is_a_product_or_a_shift() {
    // x + x + x + x is x << 2 (one op) and not three adds
    let e = add(add(add(var(0), var(0)), var(0)), var(0));
    let plan = check(e, 32);
    assert_eq!(plan.cost(), 1, "{plan:?}");
}

#[test]
fn a_negation_inside_a_sum_is_a_subtraction() {
    let plan = check(add(var(0), Box::new(Neg(var(1)))), 32);
    assert_eq!(plan.ops(), 1, "{plan:?}");
    assert!(
        plan.steps.iter().any(|s| matches!(s, Step::Bin(Op::Sub, ..))),
        "{plan:?}"
    );
}

#[test]
fn a_mask_with_nothing_in_common_is_zero_and_idempotent_ops_collapse() {
    assert_eq!(check(bin(Ac::And, bin(Ac::And, var(0), k(2)), k(5)), 32).ops(), 0);
    assert_eq!(check(bin(Ac::Or, var(0), var(0)), 32).ops(), 0);
    assert_eq!(check(bin(Ac::Xor, bin(Ac::Xor, var(0), var(1)), var(1)), 32).ops(), 0);
    assert_eq!(check(bin(Ac::MaxU, var(0), bin(Ac::MaxU, var(0), var(1))), 32).ops(), 1);
}

#[test]
fn the_graph_grows_by_a_bounded_amount() {
    // a sum of eight products: the rules that grow a node stop at their limits
    let mut e = mul(var(0), var(1));
    for i in 2..9 {
        e = add(e, mul(var(i % 4), var((i + 1) % 4)));
    }
    let (plan, stats) = optimize(&e, 32);
    assert!(stats.nodes <= 20_000, "{stats:?}");
    same_value(&e, &plan, 32, 32);
}

/// A chain of products flattens in one step: it does not leave a form of every length behind.
#[test]
fn a_chain_of_products_is_flattened_in_one_step() {
    let mut term = k(3);
    for _ in 0..24 {
        term = mul(term, var(0));
    }
    let bump = SyncBump::new();
    let mut g = EGraph::new(64, &bump);
    let root = import(&mut g, &term);
    let initial = g.node_count();
    saturate(&mut g, Limits::scaled(initial, 32));
    g.check().unwrap();
    // 24 products and a few forms of each, not the 24 * 24 / 2 of one more level a round
    assert!(g.node_count() < initial * 4, "{} nodes from {initial}", g.node_count());
    let plan = extract(&g, &[root], &|_, _| true).unwrap();
    same_value(&term, &plan, 64, 8);
}

/// A graph where nothing gets cheaper stops after two cycles of the rules that make it grow, not at the limit.
#[test]
fn a_graph_with_nothing_to_find_stops_early() {
    // a mix the rules can do nothing with: xor and multiply by constants that are not powers of two
    let mut e = var(0);
    for i in 0..30u128 {
        e = bin(Ac::Xor, mul(e, k(3 + 2 * i)), var((i % 3) as u32 + 1));
    }
    let bump = SyncBump::new();
    let mut g = EGraph::new(64, &bump);
    let root = import(&mut g, &e);
    let initial = g.node_count();
    let stats = super::rules::saturate_measured(
        &mut g,
        Limits::scaled(initial, 32),
        super::rules::PATIENCE,
        &mut |g| super::extract::cost(g, &[root], &|_, _| true),
    );
    assert!(stats.iterations < 16, "{stats:?}");
    assert!(stats.nodes < initial * 3, "{stats:?}");
}

/// `a*(b + c) - a*b - a*c` is zero: distributing is worth it when the sum has terms to meet.
#[test]
fn a_product_over_a_sum_cancels_against_its_parts() {
    let e = sub(sub(mul(var(0), add(var(1), var(2))), mul(var(0), var(1))), mul(var(0), var(2)));
    let plan = check(e, 32);
    assert_eq!(plan.ops(), 0, "{plan:?}");
    assert_eq!(plan.steps[plan.roots[0]], Step::Const(0));
}

/// What it does not cancel is left: a product over a sum with nothing to meet is not distributed (the graph stays small).
#[test]
fn a_product_over_a_sum_with_nothing_to_meet_is_left_alone() {
    let e = mul(var(0), add(var(1), var(2)));
    let bump = SyncBump::new();
    let mut g = EGraph::new(32, &bump);
    let root = import(&mut g, &e);
    let initial = g.node_count();
    saturate(&mut g, Limits::scaled(initial, 32));
    assert!(g.node_count() <= initial + 2, "{} from {initial}", g.node_count());
    let plan = extract(&g, &[root], &|_, _| true).unwrap();
    assert_eq!(plan.ops(), 2);
}

/// An unsigned division or remainder by a power of two is a shift or a mask, whatever the width.
#[test]
fn a_division_by_a_power_of_two_is_a_shift_and_a_remainder_a_mask() {
    for bits in [8u32, 32, 64] {
        let plan = check(Box::new(DivU(var(0), 8)), bits);
        assert_eq!(plan.ops(), 1, "{plan:?}");
        assert!(matches!(plan.steps.last(), Some(Step::Bin(Op::Shift(Shift::ShrU), ..))), "{plan:?}");
        let plan = check(Box::new(RemU(var(0), 16)), bits);
        assert_eq!(plan.ops(), 1, "{plan:?}");
        assert!(matches!(plan.steps.last(), Some(Step::Bin(Op::Ac(Ac::And), ..))), "{plan:?}");
        // by 1: the value, and zero
        assert_eq!(check(Box::new(DivU(var(0), 1)), bits).ops(), 0);
        assert_eq!(check(Box::new(RemU(var(0), 1)), bits).ops(), 0);
    }
    // by something else it stays a division, and by zero it is not folded at all
    let plan = check(Box::new(DivU(var(0), 10)), 32);
    assert!(matches!(plan.steps.last(), Some(Step::Bin(Op::Shift(Shift::DivU), ..))), "{plan:?}");
}

/// A value that is known to be small makes a mask, a shift, a division and a remainder nothing: they are checked on the values it can be.
#[test]
fn a_bound_on_a_leaf_makes_what_it_cannot_reach_nothing() {
    let cases: Vec<(Box<E>, Option<u128>, &str)> = vec![
        (bin(Ac::And, var(0), k(255)), None, "x & 255 is x"),
        (bin(Ac::MinU, var(0), k(255)), None, "min(x, 255) is x"),
        (bin(Ac::MaxU, var(0), k(255)), Some(255), "max(x, 255) is 255"),
        (Box::new(RemU(var(0), 256)), None, "x % 256 is x"),
        (Box::new(DivU(var(0), 256)), Some(0), "x / 256 is 0"),
        // a shift right by a number of bits that leaves nothing: no E for it, so a division by the power of two it is
        (Box::new(DivU(bin(Ac::And, var(0), k(255)), 256)), Some(0), "(x & 255) / 256 is 0"),
    ];
    for (e, constant, what) in cases {
        let bump = SyncBump::new();
        let mut g = EGraph::new(32, &bump);
        let root = import(&mut g, &e);
        g.set_leaf_bound(0, 255);
        let limits = Limits::scaled(g.node_count(), 32);
        saturate(&mut g, limits);
        let plan = extract(&g, &[root], &|_, _| true).unwrap();
        assert_eq!(plan.ops(), 0, "{what}: {plan:?}");
        if let Some(c) = constant {
            assert_eq!(plan.steps[plan.roots[0]], Step::Const(c), "{what}");
        }
        // and it is the value, for every value the leaf can be
        for x in 0..=255u128 {
            assert_eq!(plan.eval(32, &|_| x)[0], eval(&e, &[x, 0, 0, 0], 32), "{what} at {x}");
        }
    }
    // without the bound it is what it was
    let e = bin(Ac::And, var(0), k(255));
    let bump = SyncBump::new();
    let mut g = EGraph::new(32, &bump);
    let root = import(&mut g, &e);
    let limits = Limits::scaled(g.node_count(), 32);
    saturate(&mut g, limits);
    assert_eq!(extract(&g, &[root], &|_, _| true).unwrap().ops(), 1);
}

/// What an op costs decides which form is taken: on a core where a product is cheaper than a shift `x * 8` stays a product, and where it is dearer it is a shift.
#[test]
fn the_cost_model_decides_between_a_product_and_a_shift() {
    use super::cost::CostModel;
    let run = |model: CostModel| {
        let bump = SyncBump::new();
        let mut g = EGraph::new(32, &bump);
        g.set_model(model);
        let root = import(&mut g, &mul(var(0), k(8)));
        let limits = Limits::scaled(g.node_count(), 32);
        saturate(&mut g, limits);
        extract(&g, &[root], &|_, _| true).unwrap()
    };
    let shifts = run(CostModel::GENERIC);
    assert!(matches!(shifts.steps.last(), Some(Step::Bin(Op::Shift(Shift::Shl), ..))), "{shifts:?}");
    let products = run(CostModel::new(1, 4, 1, 2, 20));
    assert!(matches!(products.steps.last(), Some(Step::Bin(Op::Ac(Ac::Mul), ..))), "{products:?}");
    // and the plan says what it costs in the model it was made in
    assert_eq!(products.cost(), 1);
    assert_eq!(shifts.cost(), 1);
}

/// A signed division or remainder by a power of two is a few cheap ops, and means what the division means (rounding toward zero) for every number: checked on all of them at small widths.
#[test]
fn a_signed_division_by_a_power_of_two_rounds_toward_zero() {
    for bits in [4u32, 8] {
        // a divisor below the sign bit (8 in 4 bits is the smallest number, which is negative)
        for d in [2u128, 4, 8].into_iter().filter(|&d| d < 1 << (bits - 1)) {
            for e in [Box::new(DivS(var(0), d)), Box::new(RemS(var(0), d))] {
                let (plan, _) = optimize(&e, bits);
                assert!(plan.cost() < 20, "{e:?} at {bits}: {plan:?}");
                for x in 0..1u128 << bits {
                    assert_eq!(plan.eval(bits, &|_| x)[0], eval(&e, &[x, 0, 0, 0], bits), "{e:?} at {bits} bits, x = {x}");
                }
            }
        }
    }
    // by one, the value and zero; by a number that is not a power of two, the division stays
    assert_eq!(check(Box::new(DivS(var(0), 1)), 32).ops(), 0);
    assert_eq!(check(Box::new(RemS(var(0), 1)), 32).ops(), 0);
    let plan = check(Box::new(DivS(var(0), 10)), 32);
    assert!(matches!(plan.steps.last(), Some(Step::Bin(Op::Shift(Shift::DivS), ..))), "{plan:?}");
}

/// What is known of the bits of a value decides masks, ors and shifts with constants, whatever the constant is: checked on every value the bits allow.
#[test]
fn known_bits_decide_masks_ors_and_shifts() {
    // the leaf is `0000 0000 .... ...1` in 16 bits: any of the low eight bits may be one, and the lowest is
    let (maybe, must) = (0x00ffu128, 0x0001u128);
    let cases: Vec<(Box<E>, Option<u128>, usize, &str)> = vec![
        (bin(Ac::And, var(0), k(0x00ff)), None, 0, "x & 0xff is x"),
        (bin(Ac::And, var(0), k(0x07ff)), None, 0, "a mask with every bit x can have, and more, is x"),
        (bin(Ac::And, var(0), k(0xff00)), Some(0), 0, "x & 0xff00 is 0"),
        (bin(Ac::Or, var(0), k(1)), None, 0, "x | 1 is x (the lowest bit is one)"),
        (bin(Ac::Or, var(0), k(0x01ff)), Some(0x01ff), 0, "x | 0x1ff is 0x1ff"),
        (Box::new(Shl(var(0), 4)), None, 1, "x << 4 is a shift"),
        (bin(Ac::And, Box::new(Shl(var(0), 4)), k(0x000f)), Some(0), 0, "(x << 4) & 0xf is 0: the low four bits are zero"),
        (bin(Ac::And, bin(Ac::Add, Box::new(Shl(var(0), 4)), k(16)), k(0x000f)), Some(0), 0, "a sum of multiples of 16 is one"),
    ];
    for (e, constant, ops, what) in cases {
        let bump = SyncBump::new();
        let mut g = EGraph::new(16, &bump);
        let root = import(&mut g, &e);
        g.set_leaf_bits(0, maybe, must);
        g.set_leaf_bound(0, maybe);
        let limits = Limits::scaled(g.node_count(), 32);
        saturate(&mut g, limits);
        let plan = extract(&g, &[root], &|_, _| true).unwrap();
        assert_eq!(plan.ops(), ops, "{what}: {plan:?}");
        if let Some(c) = constant {
            assert_eq!(plan.steps[plan.roots[0]], Step::Const(c), "{what}");
        }
        for x in (0..=0xffu128).filter(|x| x & must == must) {
            assert_eq!(plan.eval(16, &|_| x)[0], eval(&e, &[x, 0, 0, 0], 16), "{what} at {x:#x}");
        }
    }
}

/// A random expression of `depth` levels over four variables and a few constants.
pub(super) fn random(seed: &mut u64, depth: u32) -> Box<E> {
    let mut next = |n: u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed % n
    };
    if depth == 0 || next(5) == 0 {
        return match next(3) {
            0 => k([0, 1, 2, 3, 5, 8, 255, 0x80][next(8) as usize]),
            _ => var(next(4) as u32),
        };
    }
    let a = random(seed, depth - 1);
    let b = random(seed, depth - 1);
    let mut next = |n: u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed % n
    };
    match next(12) {
        0 | 1 | 2 => add(a, b),
        3 | 4 => sub(a, b),
        5 | 6 => mul(a, b),
        7 => bin(Ac::And, a, b),
        8 => bin(Ac::Or, a, b),
        9 => bin(Ac::Xor, a, b),
        10 => Box::new(Neg(a)),
        _ => match next(2) {
            0 => bin(Ac::MaxS, a, b),
            _ => Box::new(Shl(a, next(5) as u32)),
        },
    }
}

/// What the graph finds is the same value, for expressions nobody wrote by hand, at several widths.
#[test]
fn what_it_finds_is_the_value_it_was_given() {
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut cheaper = 0;
    let mut total = 0;
    for bits in [1u32, 4, 8, 32, 64, 128] {
        for _ in 0..12 {
            let e = random(&mut seed, 3);
            let (plan, _) = optimize(&e, bits);
            same_value(&e, &plan, bits, 16);
            total += 1;
            cheaper += usize::from(plan.cost() < written_cost(&e));
        }
    }
    assert!(cheaper > 0, "{cheaper} of {total}");
}

/// Where the time of one graph goes, and what each rule that grows it buys:
/// `cargo test --release -p dark-lang-dil --lib measure_saturation -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_saturation() {
    use std::time::{Duration, Instant};
    let base = Limits::default();
    let variants = [
        ("x16, 8 rounds", Limits { nodes: 16, iterations: 8, ..base }),
        ("x16, 12 rounds", Limits { nodes: 16, iterations: 12, ..base }),
        ("x32, 8 rounds", Limits { nodes: 32, iterations: 8, ..base }),
        ("x32, 12 rounds", Limits { nodes: 32, iterations: 12, ..base }),
        ("x64, 16 rounds", Limits { nodes: 64, iterations: 16, ..base }),
    ];
    for (label, limits) in variants {
        let mut seed = 0x0bad_cafe_f00d_1234u64;
        let (mut saturated, mut nodes, mut iterations, mut cost, mut written) = (0, 0usize, 0usize, 0u32, 0u32);
        let mut t_sat = Duration::ZERO;
        let (mut t_scan, mut t_apply, mut t_rebuild) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let mut worst = Duration::ZERO;
        for _ in 0..200 {
            let e = random(&mut seed, 5);
            let bump = SyncBump::new();
            let mut g = EGraph::new(32, &bump);
            let root = import(&mut g, &e);
            let t = Instant::now();
            // `nodes` of a variant is how many times the input the graph may grow to
            let limits = Limits { iterations: limits.iterations, ..Limits::scaled(g.node_count(), limits.nodes) };
            let stats = saturate(&mut g, limits);
            let d = t.elapsed();
            t_sat += d;
            worst = worst.max(d);
            let plan = extract(&g, &[root], &|_, _| true).expect("plan");
            cost += plan.cost();
            written += written_cost(&e);
            t_scan += stats.scan;
            t_apply += stats.apply;
            t_rebuild += stats.rebuild;
            saturated += usize::from(stats.saturated);
            nodes += stats.nodes;
            iterations += stats.iterations;
        }
        println!(
            "{label:26} cost {cost}/{written}  saturated {saturated:3}/200  nodes {:5}  rounds {:2}  time {t_sat:>9.1?}  worst {worst:>9.1?}",
            nodes / 200,
            iterations / 200
        );
        println!("{:26} scan {t_scan:>9.1?}  apply {t_apply:>9.1?}  rebuild {t_rebuild:>9.1?}", "");
    }
}

/// The next number below `m`.
fn roll(seed: &mut u64, m: u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed % m
}

/// A random expression with `n` leaves.
fn random_leaves(seed: &mut u64, n: usize) -> Box<E> {
    if n == 1 {
        return match roll(seed, 3) {
            0 => k([1, 2, 3, 5, 8, 255][roll(seed, 6) as usize]),
            _ => var(roll(seed, 4) as u32),
        };
    }
    let left = 1 + roll(seed, n as u64 - 1) as usize;
    let a = random_leaves(seed, left);
    let b = random_leaves(seed, n - left);
    match roll(seed, 8) {
        0 | 1 | 2 => add(a, b),
        3 | 4 => sub(a, b),
        5 | 6 => mul(a, b),
        _ => bin(Ac::Xor, a, b),
    }
}

/// How the time grows with the size of the input: `cargo test --release -p dark-lang-dil --lib measure_scaling -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_scaling() {
    use std::time::Instant;
    println!("{:>7} {:>9} {:>9} {:>11} {:>11} {:>10} {:>16}", "leaves", "nodes in", "nodes out", "saturate", "extract", "us/node in", "cost: written -> found");
    for n in [4usize, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        let mut seed = 0x1357_9bdf_2468_ace0u64 ^ n as u64;
        let reps = (2000 / n).max(3);
        let (mut t_sat, mut t_ext) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let (mut n_in, mut n_out, mut written, mut found) = (0, 0, 0, 0);
        for _ in 0..reps {
            let e = random_leaves(&mut seed, n);
            let bump = SyncBump::new();
            let mut g = EGraph::new(32, &bump);
            let root = import(&mut g, &e);
            n_in += g.node_count();
            let limits = Limits::scaled(g.node_count(), 32);
            let t = Instant::now();
            let stats = saturate(&mut g, limits);
            t_sat += t.elapsed();
            n_out += stats.nodes;
            if n >= 1024 && reps > 0 && n_out == stats.nodes {
                println!("          scan {:?} apply {:?} rebuild {:?} rounds {} saturated {}", stats.scan, stats.apply, stats.rebuild, stats.iterations, stats.saturated);
            }
            let t = Instant::now();
            let plan = extract(&g, &[root], &|_, _| true).unwrap();
            t_ext += t.elapsed();
            written += written_cost(&e);
            found += plan.cost();
        }
        println!(
            "{n:>7} {:>9} {:>9} {:>11.1?} {:>11.1?} {:>10.2} {:>8} -> {:>5}",
            n_in / reps,
            n_out / reps,
            t_sat / reps as u32,
            t_ext / reps as u32,
            (t_sat + t_ext).as_secs_f64() * 1e6 / n_in as f64,
            written / reps as u32,
            found / reps as u32,
        );
    }
}

/// Which rule grows a polynomial `sum c_k x^k` written term by term: `cargo test --release -p dark-lang-dil --lib measure_polynomial -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_polynomial() {
    let degree = 24;
    let mut e = k(7);
    for d in 1..=degree {
        let mut term = k(3 + 5 * d as u128);
        for _ in 0..d {
            term = mul(term, var(0));
        }
        e = add(e, term);
    }
    let base = Limits::default();
    for (label, limits) in [
        ("all", base),
        ("no factor", Limits { factor: false, ..base }),
        ("no distribute", Limits { distribute: false, ..base }),
        ("neither", Limits { factor: false, distribute: false, ..base }),
    ] {
        let bump = SyncBump::new();
        let mut g = EGraph::new(64, &bump);
        let root = import(&mut g, &e);
        let initial = g.node_count();
        let limits = Limits { iterations: limits.iterations, ..Limits::scaled(initial, 32) }
            .with_rules(limits.distribute, limits.factor);
        let t = std::time::Instant::now();
        let stats = saturate_measured(&mut g, limits, super::rules::PATIENCE, &mut |g| super::extract::cost(g, &[root], &|_, _| true));
        let took = t.elapsed();
        let plan = extract(&g, &[root], &|_, _| true).unwrap();
        println!(
            "{label:14} {initial} -> {} nodes in {} rounds{} {took:>9.1?}   cost {} (written {})   costs by round {:?}",
            stats.nodes,
            stats.iterations,
            if stats.saturated { "" } else { " (limit)" },
            plan.cost(),
            written_cost(&e),
            stats.costs
        );
    }
}

/// A graph of 2048 leaves, over and over, to be looked at with a profiler.
#[test]
#[ignore = "a profiling harness"]
fn profile_big() {
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    for _ in 0..400 {
        let e = random_leaves(&mut seed, 2048);
        let bump = SyncBump::new();
        let mut g = EGraph::new(32, &bump);
        let _ = import(&mut g, &e);
        let limits = Limits::scaled(g.node_count(), 32);
        saturate(&mut g, limits);
    }
}

/// What is in a graph after saturating, for one small expression: `cargo test -p dark-lang-dil --lib dump_small -- --ignored --nocapture`.
#[test]
#[ignore = "a debugging harness"]
fn dump_small() {
    let mut seed = 0x1357_9bdf_2468_ace0u64 ^ 4;
    let e = random_leaves(&mut seed, 4);
    println!("{e:?}");
    let bump = SyncBump::new();
    let mut g = EGraph::new(32, &bump);
    let root = import(&mut g, &e);
    let limits = Limits::scaled(g.node_count(), 32);
    let stats = saturate(&mut g, limits);
    println!("root {root}, {} nodes in {} classes, rounds {:?}", stats.nodes, stats.classes, stats.rounds);
    for id in g.class_ids() {
        println!("  class {id}: {:?}", g.nodes(id));
    }
}


/// Counts what is asked of the system allocator, to see what a graph still takes from the heap.
pub(super) mod counting {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicU64, Ordering},
    };

    pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
    pub static BYTES: AtomicU64 = AtomicU64::new(0);
    /// Allocations by size: `HIST[i]` took `2^i .. 2^(i+1)` bytes.
    pub static HIST: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];

    fn bucket(size: usize) -> usize {
        (usize::BITS - size.max(1).leading_zeros() - 1).min(23) as usize
    }

    pub struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            HIST[bucket(layout.size())].fetch_add(1, Ordering::Relaxed);
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            HIST[bucket(new_size)].fetch_add(1, Ordering::Relaxed);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub fn now() -> (u64, u64) {
        (ALLOCS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
    }
}

#[global_allocator]
static COUNTING: counting::Counting = counting::Counting;

/// What a graph takes from the heap: `cargo test --release -p dark-lang-dil --lib measure_allocations -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_allocations() {
    let mut poly = k(7);
    for d in 1..=24u128 {
        let mut term = k(3 + 5 * d);
        for _ in 0..d {
            term = mul(term, var(0));
        }
        poly = add(poly, term);
    }
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    let randoms: Vec<Box<E>> = [16usize, 256, 1024].iter().map(|&n| random_leaves(&mut seed, n)).collect();
    println!("{:>22} {:>9} {:>9} {:>9} {:>9}   (allocations, kilobytes)", "", "import", "saturate", "extract", "nodes");
    let mut cases: Vec<(String, &E)> = vec![("polynomial, degree 24".into(), &poly)];
    for (i, e) in randoms.iter().enumerate() {
        cases.push((format!("random, {} leaves", [16, 256, 1024][i]), e));
    }
    for (label, e) in cases {
        let hist_before: Vec<u64> = counting::HIST.iter().map(|h| h.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let before = counting::now();
        let bump = SyncBump::new();
        let mut g = EGraph::new(32, &bump);
        let root = import(&mut g, e);
        let built = counting::now();
        let limits = Limits::scaled(g.node_count(), 32);
        let stats = saturate(&mut g, limits);
        let saturated = counting::now();
        let _ = extract(&g, &[root], &|_, _| true).unwrap();
        let extracted = counting::now();
        let show = |a: (u64, u64), b: (u64, u64)| format!("{} / {}", b.0 - a.0, (b.1 - a.1) / 1024);
        println!("{label:>22} {:>9} {:>9} {:>9} {:>9}   scan/apply/rebuild allocations {:?}", show(before, built), show(built, saturated), show(saturated, extracted), stats.nodes, stats.allocs);
        let sizes: Vec<String> = counting::HIST.iter().enumerate().filter_map(|(i, h)| {
            let n = h.load(std::sync::atomic::Ordering::Relaxed) - hist_before[i];
            (n > 0).then(|| format!("{}B:{n}", 1usize << i))
        }).collect();
        println!("{:>22} by size {}", "", sizes.join(" "));
    }
}

/// A class with two forms, one that reads a class that is read anyway: the tree cost sees it dearer, the plan made again with what is shared taken as free takes it.
#[test]
fn a_form_that_reads_what_is_read_anyway_is_taken() {
    use super::extract::extract_with;
    let bump = SyncBump::new();
    let mut g = EGraph::new(32, &bump);
    let [a, b, e, p, q] = [0, 1, 2, 3, 4].map(|i| g.add(Node::Leaf(i)));
    let s = g.add_ac(Ac::Mul, &[a, b]); // 3, and read twice below
    let f1 = g.add_ac(Ac::Add, &[s, e]); // 1 and what it reads: 4 by the tree cost
    let f2 = g.add_ac(Ac::Mul, &[p, q]); // 3
    g.union(f1, f2);
    g.rebuild();
    let root = g.add_ac(Ac::Add, &[f1, s]);
    let ok = |_: u32, _: usize| true;
    // f2: s (3) + f2 (3) + root (1); f1: s (3) + f1 (1) + root (1)
    assert_eq!(extract_with(&g, &[root], &ok, 0).unwrap().cost(), 7);
    let refined = extract_with(&g, &[root], &ok, 2).unwrap();
    assert_eq!(refined.cost(), 5, "{refined:?}");
}

/// What making the plan again with what it shares taken as free buys: `cargo test --release -p dark-lang-dil --lib measure_sharing -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_sharing() {
    use super::extract::{REFINEMENTS, extract_with};
    let mut seed = 0x5eed_0f5a_4ed1_2345u64;
    let (mut alone, mut refined, mut better, mut worse) = (0u32, 0u32, 0, 0);
    for _ in 0..300 {
        // two expressions that share a random subexpression, as a block with two results does
        let common = random(&mut seed, 3);
        let e1 = add(common.clone(), random(&mut seed, 2));
        let e2 = mul(common, random(&mut seed, 2));
        let bump = SyncBump::new();
        let mut g = EGraph::new(32, &bump);
        let (r1, r2) = (import(&mut g, &e1), import(&mut g, &e2));
        let limits = Limits::scaled(g.node_count(), 32);
        saturate(&mut g, limits);
        let ok = |_: u32, _: usize| true;
        let (a, b) = (extract_with(&g, &[r1, r2], &ok, 0).unwrap(), extract_with(&g, &[r1, r2], &ok, REFINEMENTS).unwrap());
        alone += a.cost();
        refined += b.cost();
        better += usize::from(b.cost() < a.cost());
        worse += usize::from(b.cost() > a.cost());
    }
    println!("300 pairs sharing a subexpression: cost {alone} with the tree cost alone, {refined} refined; cheaper on {better}, dearer on {worse}");
}
