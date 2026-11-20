//! The float graph: what it leaves, and that the VM gives the same answers before and after (small whole numbers, so every step is exact and a regrouping cannot change a result).

use super::pass_tests::after;
use crate::vm::{Value, Vm};

const F: &str = "{fastmath = \"reassoc\"}";
const ALL: &str = "{fastmath = \"reassoc,nnan,ninf,nsz\"}";
const RUN: &str = "float-egraph, symbol-dce, verify-structure, verify-types";

fn count(text: &str, op: &str) -> usize {
    text.matches(op).count()
}

fn ops(text: &str) -> usize {
    count(text, "arith.addf") + count(text, "arith.subf") + count(text, "arith.mulf") + count(text, "arith.negf")
}

fn func(body: &str) -> String {
    format!("func.func @f(%x: f64, %y: f64, %z: f64, %w: f64) -> f64 {{\n{body}\n}}")
}

#[test]
fn a_shared_sum_times_two_constants_is_one_product() {
    // t = x + y;  2t + 3t  is  5t: 4 ops to 2, which the patterns cannot see (t is read twice)
    let src = func(&format!(
        " %two = arith.constant 2.0 : f64\n %three = arith.constant 3.0 : f64\n %t = arith.addf %x, %y {F} : f64\n %a = arith.mulf %t, %two {F} : f64\n %b = arith.mulf %t, %three {F} : f64\n %r = arith.addf %a, %b {F} : f64\n func.return %r : f64"
    ));
    let t = after(&src, RUN);
    assert_eq!(ops(&t), 2, "{t}");
    assert!(t.contains("5.0"), "{t}");
}

#[test]
fn a_common_factor_comes_out_and_the_rest_stays() {
    let src = func(&format!(
        " %p = arith.mulf %x, %y {F} : f64\n %q = arith.mulf %x, %z {F} : f64\n %r = arith.mulf %x, %w {F} : f64\n %s = arith.addf %p, %q {F} : f64\n %t = arith.addf %s, %r {F} : f64\n func.return %t : f64"
    ));
    let t = after(&src, RUN);
    assert_eq!(ops(&t), 3 + 1 - 1, "{t}");
    assert_eq!(count(&t, "arith.mulf"), 1, "{t}");
}

#[test]
fn a_cancelling_sum_needs_every_flag() {
    let body = |f: &str| func(&format!(" %s = arith.addf %x, %y {f} : f64\n %t = arith.subf %s, %x {f} : f64\n %u = arith.addf %t, %z {f} : f64\n func.return %u : f64"));
    let t = after(&body(ALL), RUN);
    assert_eq!(ops(&t), 1, "{t}");
    let t = after(&body(F), RUN);
    assert_eq!(ops(&t), 3, "{t}");
}

#[test]
fn nothing_changes_without_reassoc() {
    let src = func(" %s = arith.addf %x, %y : f64\n %t = arith.addf %s, %x : f64\n %u = arith.addf %t, %x : f64\n func.return %u : f64");
    let t = after(&src, RUN);
    assert_eq!(ops(&t), 3, "{t}");
}

/// A random sum of products of the arguments and small whole numbers.
fn random_source(seed: &mut u64, flags: &str) -> String {
    let mut next = |n: u64| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed % n
    };
    let mut body = String::new();
    let mut values: Vec<String> = vec!["%x".into(), "%y".into(), "%z".into(), "%w".into()];
    for c in 1..=3 {
        body += &format!(" %k{c} = arith.constant {c}.0 : f64\n");
        values.push(format!("%k{c}"));
    }
    let count = 4 + next(8);
    for i in 0..count {
        let a = values[next(values.len() as u64) as usize].clone();
        let b = values[next(values.len() as u64) as usize].clone();
        let name = ["arith.addf", "arith.subf", "arith.mulf", "arith.addf"][next(4) as usize];
        body += &format!(" %v{i} = {name} {a}, {b} {flags} : f64\n");
        // a product of two products grows fast: keep the values small by not feeding products back often
        if name != "arith.mulf" || next(3) == 0 {
            values.push(format!("%v{i}"));
        }
    }
    let last = values[values.len() - 1].clone();
    // read the last two values so there is more than one root
    let other = values[values.len().saturating_sub(2)].clone();
    body += &format!(" %out = arith.addf {last}, {other} {flags} : f64\n func.return %out : f64");
    func(&body)
}

fn run_value(src: &str, args: [f64; 4]) -> f64 {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src).expect("loads");
    let args: Vec<Value> = args.iter().map(|&a| Value::Float(a)).collect();
    match vm.call("f", &args).expect("runs") {
        Value::Float(v) => v,
        other => panic!("not a float: {other:?}"),
    }
}

#[test]
fn the_vm_gives_the_same_answers_before_and_after() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut changed = 0;
    for round in 0..300 {
        let flags = ["{fastmath = \"reassoc\"}", ALL, "{fastmath = \"reassoc,contract\"}"][round % 3];
        let src = random_source(&mut seed, flags);
        let text = after(&src, RUN);
        if ops(&text) < ops(&src) {
            changed += 1;
        }
        for args in [[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 5.0, 1.0], [3.0, -1.0, 2.0, -4.0]] {
            let (a, b) = (run_value(&src, args), run_value(&text, args));
            // small whole numbers: exact unless an intermediate leaves the range of exact integers, which these do not
            assert!(a == b || (a.is_nan() && b.is_nan()), "round {round}: {a} vs {b} for {args:?}\n{src}\n{text}");
        }
    }
    assert!(changed > 30, "only {changed} of 300 got smaller");
}

/// What the graph finds that the patterns (the normal form of `floatpoly` and the rules for a constant) do not: over random sums, never more ops, and fewer for some.
#[test]
fn the_graph_beats_the_patterns_on_some_and_loses_on_none() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let (mut fewer, mut more, mut total_patterns, mut total_graph) = (0, 0, 0, 0);
    for round in 0..300 {
        let flags = if round % 2 == 0 { F } else { ALL };
        let src = random_source(&mut seed, flags);
        let patterns = after(&src, "fold-constants, symbol-dce");
        let both = after(&src, "fold-constants, float-egraph, symbol-dce");
        let (p, b) = (ops(&patterns), ops(&both));
        total_patterns += p;
        total_graph += b;
        fewer += usize::from(b < p);
        more += usize::from(b > p);
    }
    eprintln!("patterns {total_patterns} ops, patterns + graph {total_graph}; fewer on {fewer}, more on {more} of 300");
    assert_eq!(more, 0);
    assert!(fewer > 0);
}

#[test]
fn a_value_of_another_block_is_seen_as_what_made_it() {
    // t = x + y in the entry; below, (t - x) + z + w is y + z + w: 3 ops to 2, which needs t to be known as x + y
    let src = format!(
        "func.func @f(%x: f64, %y: f64, %z: f64, %w: f64) -> f64 {{\n %t = arith.addf %x, %y {ALL} : f64\n cf.br ^next\n^next:\n %p = arith.subf %t, %x {ALL} : f64\n %q = arith.addf %p, %z {ALL} : f64\n %r = arith.addf %q, %w {ALL} : f64\n func.return %r : f64\n}}"
    );
    let t = after(&src, RUN);
    assert_eq!(ops(&t), 3, "{t}"); // the sum in the entry and the two below
    assert!(!t.contains("arith.subf"), "{t}");
}

#[test]
fn contract_makes_a_fused_op_of_a_product_and_the_rest_of_a_sum() {
    let flags = "{fastmath = \"reassoc,contract\"}";
    let src = func(&format!(" %p = arith.mulf %x, %y {flags} : f64\n %s = arith.addf %p, %z {flags} : f64\n %t = arith.addf %s, %w {flags} : f64\n func.return %t : f64"));
    let t = after(&src, RUN);
    assert_eq!(count(&t, "math.fma"), 1, "{t}");
    assert!(!t.contains("arith.mulf"), "{t}");
    // without contract it is not
    let t = after(&func(&format!(" %p = arith.mulf %x, %y {F} : f64\n %s = arith.addf %p, %z {F} : f64\n %t = arith.addf %s, %w {F} : f64\n func.return %t : f64")), RUN);
    assert_eq!(count(&t, "math.fma"), 0, "{t}");
}
