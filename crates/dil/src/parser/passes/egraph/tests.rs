//! The e-graph on small expressions: it finds the cheap form, and what it finds computes the same value.

use super::{
    extract::{Op, Plan, Step, extract},
    graph::{Ac, EGraph, Id, Node, Shift, eval_ac, eval_shift, mask},
    rules::{Limits, saturate},
};

#[derive(Debug, Clone)]
pub(super) enum E {
    Var(u32),
    Const(u128),
    Bin(Ac, Box<E>, Box<E>),
    Sub(Box<E>, Box<E>),
    Neg(Box<E>),
    Shl(Box<E>, u32),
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

fn import(g: &mut EGraph, e: &E) -> Id {
    match e {
        Var(i) => g.add(Node::Leaf(*i)),
        Const(c) => g.add(Node::Const(*c)),
        Bin(op, a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            let mut kids = vec![a, b];
            kids.sort_unstable();
            g.add(Node::Ac(*op, kids.into()))
        }
        Sub(a, b) => {
            let (a, b) = (import(g, a), import(g, b));
            let nb = g.add(Node::Neg(b));
            let mut kids = vec![a, nb];
            kids.sort_unstable();
            g.add(Node::Ac(Ac::Add, kids.into()))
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
    })
}

/// The plan for `e`: saturated and extracted.
fn optimize(e: &E, bits: u32) -> (Plan, super::rules::Stats) {
    let mut g = EGraph::new(bits);
    let root = import(&mut g, e);
    let limits = Limits::scaled(g.node_count(), 16);
    let stats = saturate(&mut g, limits);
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
    assert!(stats.nodes <= 2400, "{stats:?}");
    same_value(&e, &plan, 32, 32);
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
        ("scaled x16 (min 400), 6", Limits { nodes: usize::MAX, iterations: 6, ..base }),
        ("scaled x16 (min 400), 8", Limits { nodes: usize::MAX, iterations: 8, ..base }),
        ("scaled x16 (min 400), 10", Limits { nodes: usize::MAX, iterations: 10, ..base }),
    ];
    for (label, limits) in variants {
        let mut seed = 0x0bad_cafe_f00d_1234u64;
        let (mut saturated, mut nodes, mut iterations, mut cost, mut written) = (0, 0usize, 0usize, 0u32, 0u32);
        let mut t_sat = Duration::ZERO;
        let mut worst = Duration::ZERO;
        for _ in 0..200 {
            let e = random(&mut seed, 4);
            let mut g = EGraph::new(32);
            let root = import(&mut g, &e);
            let t = Instant::now();
            let limits = match limits.nodes {
                usize::MAX => Limits { iterations: limits.iterations, ..Limits::scaled(g.node_count(), 16) },
                _ => limits,
            };
            let stats = saturate(&mut g, limits);
            let d = t.elapsed();
            t_sat += d;
            worst = worst.max(d);
            let plan = extract(&g, &[root], &|_, _| true).expect("plan");
            cost += plan.cost();
            written += written_cost(&e);
            saturated += usize::from(stats.saturated);
            nodes += stats.nodes;
            iterations += stats.iterations;
        }
        println!(
            "{label:26} cost {cost}/{written}  saturated {saturated:3}/200  nodes {:5}  rounds {:2}  time {t_sat:>9.1?}  worst {worst:>9.1?}",
            nodes / 200,
            iterations / 200
        );
    }
}
