//! The pass on IR: what it leaves, and that the VM gives the same answers before and after.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::tests::{E, random};
use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    },
    testing::convert::run,
    vm::{Value, Vm},
};

pub(super) fn after(src: &str, passes: &str) -> String {
    let mut c = run(src);
    assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    let ok = manager
        .run(&c.ctx, &mut c.module, &consumer, &codes)
        .is_ok();
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    assert!(ok, "{}\n{text}", capture.take());
    text
}

const RUN: &str = "egraph, verify-structure, verify-types";

fn count(text: &str, op: &str) -> usize {
    text.matches(op).count()
}

#[test]
fn a_constant_between_two_variables_meets_the_one_after() {
    let src = "func.func @f(%x: i32, %y: i32) -> i32 {\n %a = arith.constant 1 : i32\n %b = arith.constant 2 : i32\n \
        %r1 = arith.addi %x, %a : i32\n %r2 = arith.addi %r1, %y : i32\n %r3 = arith.addi %r2, %b : i32\n func.return %r3 : i32\n}";
    let text = after(src, RUN);
    assert_eq!(count(&text, "arith.addi"), 2, "{text}");
    assert!(text.contains("arith.constant 3 : i32"), "{text}");
}

/// `simplify-patterns` is `simplify` without the e-graph: the constants are not next to each other, so only the e-graph folds them.
#[test]
fn the_patterns_alone_leave_what_the_graph_folds() {
    let src = "func.func @f(%x: i32, %y: i32) -> i32 {\n %a = arith.constant 1 : i32\n %b = arith.constant 2 : i32\n \
        %r1 = arith.addi %x, %a : i32\n %r2 = arith.addi %r1, %y : i32\n %r3 = arith.addi %r2, %b : i32\n func.return %r3 : i32\n}";
    assert_eq!(count(&after(src, "simplify-patterns, verify-structure"), "arith.addi"), 3);
    assert_eq!(count(&after(src, "simplify, verify-structure"), "arith.addi"), 2);
}

#[test]
fn a_difference_of_products_with_a_common_factor_is_one_product() {
    let src = "func.func @f(%a: i32, %b: i32, %c: i32) -> i32 {\n %p = arith.muli %a, %b : i32\n %q = arith.muli %a, %c : i32\n %r = arith.subi %p, %q : i32\n func.return %r : i32\n}";
    let text = after(src, RUN);
    assert_eq!(count(&text, "arith.muli"), 1, "{text}");
    assert_eq!(count(&text, "arith.subi"), 1, "{text}");
}

#[test]
fn what_cancels_is_a_constant() {
    let src = "func.func @f(%x: i32) -> i32 {\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n \
        %s = arith.addi %x, %three : i32\n %p = arith.muli %two, %s : i32\n %q = arith.muli %two, %x : i32\n %r = arith.subi %p, %q : i32\n func.return %r : i32\n}";
    let text = after(src, RUN);
    assert!(
        !text.contains("arith.addi") && !text.contains("arith.muli") && !text.contains("arith.subi"),
        "{text}"
    );
    assert!(text.contains("arith.constant 6 : i32"), "{text}");
}

#[test]
fn a_product_over_a_sum_is_zero_beside_its_parts() {
    let src = "func.func @f(%a: i32, %b: i32, %c: i32) -> i32 {\n %s = arith.addi %b, %c : i32\n %p = arith.muli %a, %s : i32\n %q = arith.muli %a, %b : i32\n %r = arith.muli %a, %c : i32\n \
        %d = arith.subi %p, %q : i32\n %e = arith.subi %d, %r : i32\n func.return %e : i32\n}";
    let text = after(src, RUN);
    assert!(
        !text.contains("arith.muli") && !text.contains("arith.addi") && !text.contains("arith.subi"),
        "{text}"
    );
    assert!(text.contains("arith.constant 0 : i32"), "{text}");
    for args in [[1, 2, 3], [-5, 100, 7], [1 << 20, 3, -9]] {
        assert_eq!(exec(&text, "f", &args), Ok(Value::Int(0)));
    }
}

#[test]
fn an_unsigned_division_or_remainder_by_a_power_of_two_is_a_shift_or_a_mask() {
    let src = "func.func @f(%x: i32) -> (i32, i32, i32, i32) {\n %c8 = arith.constant 8 : i32\n %c16 = arith.constant 16 : i32\n %c10 = arith.constant 10 : i32\n %c0 = arith.constant 0 : i32\n \
        %a = arith.divui %x, %c8 : i32\n %b = arith.remui %x, %c16 : i32\n %c = arith.divui %x, %c10 : i32\n %d = arith.divui %x, %c0 : i32\n func.return %a, %b, %c, %d : i32, i32, i32, i32\n}";
    let text = after(src, RUN);
    assert!(text.contains("arith.shrui"), "{text}");
    assert!(text.contains("arith.andi"), "{text}");
    // a divisor that is not a power of two is a division still, and zero is left to whoever runs it
    assert_eq!(count(&text, "arith.divui"), 2, "{text}");
    let live = "func.func @g(%x: i32) -> i32 {\n %c8 = arith.constant 8 : i32\n %c16 = arith.constant 16 : i32\n %a = arith.divui %x, %c8 : i32\n %b = arith.remui %x, %c16 : i32\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}";
    let optimized = after(live, RUN);
    assert_eq!(count(&optimized, "arith.divui") + count(&optimized, "arith.remui"), 0, "{optimized}");
    for x in [0, 1, 7, 8, 100, 12345, -1, -100, i32::MAX as i128, i32::MIN as i128] {
        assert_eq!(exec(live, "g", &[x]), exec(&optimized, "g", &[x]), "{x}");
    }
}

#[test]
fn a_value_zero_extended_from_a_narrower_integer_needs_no_mask() {
    let src = "func.func @f(%b: i8) -> (i32, i32, i32) {\n %z = arith.extui %b : i8 to i32\n %m = arith.constant 255 : i32\n %s = arith.constant 256 : i32\n \
        %a = arith.andi %z, %m : i32\n %d = arith.divui %z, %s : i32\n %r = arith.remui %z, %s : i32\n func.return %a, %d, %r : i32, i32, i32\n}";
    let text = after(src, RUN);
    assert!(!text.contains("arith.andi") && !text.contains("arith.divui") && !text.contains("arith.remui"), "{text}");
    for b in [0, 1, 127, -1, -128, 200] {
        assert_eq!(exec(src, "f", &[b]), exec(&text, "f", &[b]), "{b}");
    }
    // a value that is not narrower keeps its mask
    let wide = "func.func @g(%x: i32) -> i32 {\n %m = arith.constant 255 : i32\n %a = arith.andi %x, %m : i32\n func.return %a : i32\n}";
    assert_eq!(count(&after(wide, RUN), "arith.andi"), 1);
}

#[test]
fn what_another_block_made_is_read_with_what_it_is_made_of() {
    // a mask of what a block above has already masked
    let masked = "func.func @f(%z: i32, %c: i1) -> i32 {\n %m15 = arith.constant 15 : i32\n %v = arith.andi %z, %m15 : i32\n cf.cond_br %c, ^t, ^e\n^t:\n %m255 = arith.constant 255 : i32\n %r = arith.andi %v, %m255 : i32\n func.return %r : i32\n^e:\n func.return %v : i32\n}";
    let text = after(masked, RUN);
    assert_eq!(count(&text, "arith.andi"), 1, "{text}");
    for (z, c) in [(0, 1), (7, 1), (-1, 1), (12345, 0), (255, 1), (-4096, 0)] {
        assert_eq!(exec32(masked, "f", &[z, c]), exec32(&text, "f", &[z, c]), "{z} {c}");
    }
    // a sum with what a block above took away
    let undone = "func.func @g(%x: i32, %y: i32, %c: i1) -> i32 {\n %v = arith.subi %x, %y : i32\n cf.cond_br %c, ^t, ^e\n^t:\n %r = arith.addi %v, %y : i32\n func.return %r : i32\n^e:\n func.return %v : i32\n}";
    let text = after(undone, RUN);
    assert_eq!(count(&text, "arith.addi"), 0, "{text}");
    for (x, y, c) in [(5, 3, 1), (-9, 100, 1), (7, 7, 0), (1 << 30, -(1 << 30), 1)] {
        assert_eq!(exec32(undone, "g", &[x, y, c]), exec32(&text, "g", &[x, y, c]), "{x} {y} {c}");
    }
    // what is only read, not made, in the block below is not changed
    let plain = "func.func @h(%x: i32, %c: i1) -> i32 {\n %k = arith.constant 3 : i32\n %v = arith.muli %x, %k : i32\n cf.cond_br %c, ^t, ^e\n^t:\n %r = arith.addi %v, %x : i32\n func.return %r : i32\n^e:\n func.return %v : i32\n}";
    let before = after(plain, "verify-structure");
    assert_eq!(after(plain, RUN).matches("arith.").count(), before.matches("arith.").count());
}

#[test]
fn a_signed_division_or_remainder_by_a_power_of_two_is_shifts_and_adds() {
    let src = "func.func @f(%x: i32) -> (i32, i32, i32, i32) {\n %c8 = arith.constant 8 : i32\n %c10 = arith.constant 10 : i32\n %m1 = arith.constant -1 : i32\n %c0 = arith.constant 0 : i32\n \
        %a = arith.divsi %x, %c8 : i32\n %b = arith.remsi %x, %c8 : i32\n %c = arith.divsi %x, %c10 : i32\n %d = arith.divsi %x, %m1 : i32\n func.return %a, %b, %c, %d : i32, i32, i32, i32\n}";
    let text = after(src, RUN);
    // by 8 neither is a division now; by 10 and by -1 they are (-1 can trap on the smallest number: it is left to whoever runs it)
    assert_eq!(count(&text, "arith.divsi"), 2, "{text}");
    assert_eq!(count(&text, "arith.remsi"), 0, "{text}");
    for x in [0, 1, 7, 8, 9, -1, -7, -8, -9, 100, -100, 12345, -12345, i32::MAX as i128] {
        assert_eq!(exec32(src, "f", &[x]), exec32(&text, "f", &[x]), "{x}");
    }
}

#[test]
fn a_graph_that_is_not_cheaper_is_left_as_it_was() {
    let src = "func.func @f(%x: i32, %y: i32) -> i32 {\n %a = arith.addi %x, %y : i32\n %b = arith.muli %a, %y : i32\n func.return %b : i32\n}";
    let before = after(src, "verify-structure");
    let text = after(src, RUN);
    assert_eq!(before, text);
}

#[test]
fn values_read_in_two_places_are_made_once() {
    // both results are read outside the graph, and share what they compute
    let src = "func.func @f(%x: i32, %y: i32) -> (i32, i32) {\n %a = arith.constant 4 : i32\n %p = arith.muli %x, %a : i32\n \
        %q = arith.addi %p, %y : i32\n %r = arith.addi %q, %p : i32\n func.return %q, %r : i32, i32\n}";
    let text = after(src, RUN);
    assert!(count(&text, "arith.shli") + count(&text, "arith.muli") <= 1, "{text}");
}

/// The answer of `name` with `args`, as the number it is in 32 bits (the VM leaves what is passed through as it was given, and a result of arithmetic as an unsigned number).
pub(super) fn exec32(src: &str, name: &str, args: &[i128]) -> Result<i64, String> {
    match exec(src, name, args)? {
        Value::Int(v) => Ok(i64::from(v as i32)),
        other => Err(format!("not an integer: {other:?}")),
    }
}

pub(super) fn exec(src: &str, name: &str, args: &[i128]) -> Result<Value, String> {
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_source(src)?;
    let args: Vec<Value> = args.iter().map(|&a| Value::Int(a as _)).collect();
    vm.call(name, &args)
}

/// An expression as the text of a function of four arguments.
fn function(e: &E, ty: &str) -> String {
    fn emit(e: &E, ty: &str, n: &mut usize, body: &mut String) -> String {
        use super::graph::Ac;
        let name = |n: &mut usize| {
            *n += 1;
            format!("%t{n}")
        };
        match e {
            E::Var(i) => format!("%v{i}"),
            E::Const(c) => {
                let t = name(n);
                body.push_str(&format!(" {t} = arith.constant {c} : {ty}\n"));
                t
            }
            E::Bin(op, a, b) => {
                let (a, b) = (emit(a, ty, n, body), emit(b, ty, n, body));
                let t = name(n);
                let op = match op {
                    Ac::Add => "addi",
                    Ac::Mul => "muli",
                    Ac::And => "andi",
                    Ac::Or => "ori",
                    Ac::Xor => "xori",
                    Ac::MaxS => "maxsi",
                    Ac::MaxU => "maxui",
                    Ac::MinS => "minsi",
                    Ac::MinU => "minui",
                };
                body.push_str(&format!(" {t} = arith.{op} {a}, {b} : {ty}\n"));
                t
            }
            E::Sub(a, b) => {
                let (a, b) = (emit(a, ty, n, body), emit(b, ty, n, body));
                let t = name(n);
                body.push_str(&format!(" {t} = arith.subi {a}, {b} : {ty}\n"));
                t
            }
            E::Neg(a) => {
                let a = emit(a, ty, n, body);
                let z = name(n);
                body.push_str(&format!(" {z} = arith.constant 0 : {ty}\n"));
                let t = name(n);
                body.push_str(&format!(" {t} = arith.subi {z}, {a} : {ty}\n"));
                t
            }
            E::DivU(a, d) | E::RemU(a, d) | E::DivS(a, d) | E::RemS(a, d) => {
                let a = emit(a, ty, n, body);
                let c = name(n);
                body.push_str(&format!(" {c} = arith.constant {d} : {ty}\n"));
                let t = name(n);
                let op = match e {
                    E::DivU(..) => "divui",
                    E::RemU(..) => "remui",
                    E::DivS(..) => "divsi",
                    _ => "remsi",
                };
                body.push_str(&format!(" {t} = arith.{op} {a}, {c} : {ty}\n"));
                t
            }
            E::Shl(a, k) => {
                let a = emit(a, ty, n, body);
                let c = name(n);
                body.push_str(&format!(" {c} = arith.constant {k} : {ty}\n"));
                let t = name(n);
                body.push_str(&format!(" {t} = arith.shli {a}, {c} : {ty}\n"));
                t
            }
        }
    }
    let (mut n, mut body) = (0, String::new());
    let result = emit(e, ty, &mut n, &mut body);
    format!(
        "func.func @f(%v0: {ty}, %v1: {ty}, %v2: {ty}, %v3: {ty}) -> {ty} {{\n{body} func.return {result} : {ty}\n}}"
    )
}

/// The same answers before and after, for expressions nobody wrote by hand, in the VM.
#[test]
fn the_vm_gives_the_same_answers_after_the_pass() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut changed = 0;
    let inputs: [[i128; 4]; 6] = [
        [0, 0, 0, 0],
        [1, 2, 3, 4],
        [-1, -1, -1, -1],
        [100, -7, 5, 300],
        [i32::MAX as i128, i32::MIN as i128, 1, -2],
        [123_456_789, 987_654_321, -55, 17],
    ];
    for ty in ["i32", "i64"] {
        for _ in 0..40 {
            let e = random(&mut seed, 3);
            let src = function(&e, ty);
            let optimized = after(&src, RUN);
            changed += usize::from(optimized != after(&src, "verify-structure"));
            for args in inputs {
                assert_eq!(
                    exec(&src, "f", &args),
                    exec(&optimized, "f", &args),
                    "{ty} {args:?}\nbefore:\n{src}\nafter:\n{optimized}"
                );
            }
        }
    }
    assert!(changed > 10, "the pass changed {changed} of 80");
}

/// The cost of the integer ops of a text, by the model of the e-graph (a product 3, a maximum 2, the rest 1).
pub(super) fn text_cost(text: &str) -> u32 {
    let mut cost = 0;
    for line in text.lines() {
        let Some(rest) = line.split("= arith.").nth(1) else { continue };
        cost += match rest.split_whitespace().next().unwrap_or("") {
            "muli" => 3,
            "maxsi" | "maxui" | "minsi" | "minui" => 2,
            "addi" | "subi" | "andi" | "ori" | "xori" | "shli" | "shrsi" | "shrui" => 1,
            _ => 0,
        };
    }
    cost
}

/// Against what `simplify` (the canonicalizer) leaves, on random expressions:
/// `cargo test --release -p dark-lang-dil --lib measure_against -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_against_the_canonicalizer() {
    let mut seed = 0x0bad_cafe_f00d_1234u64;
    let (mut written, mut simple, mut graph) = (0u32, 0u32, 0u32);
    let (mut better, mut worse, mut same) = (0, 0, 0);
    let started = std::time::Instant::now();
    let mut egraph_time = std::time::Duration::ZERO;
    for _ in 0..200 {
        let e = random(&mut seed, 4);
        let src = function(&e, "i32");
        let base = after(&src, "verify-structure");
        let by_simplify = after(&src, "simplify-patterns, verify-structure");
        let t = std::time::Instant::now();
        let by_graph = after(&src, "simplify, verify-structure");
        egraph_time += t.elapsed();
        let (w, s, g) = (text_cost(&base), text_cost(&by_simplify), text_cost(&by_graph));
        written += w;
        simple += s;
        graph += g;
        match g.cmp(&s) {
            std::cmp::Ordering::Less => better += 1,
            std::cmp::Ordering::Greater => worse += 1,
            std::cmp::Ordering::Equal => same += 1,
        }
    }
    // what the look at the ops (`sites`) loses: the same expressions with no look, and how many came out cheaper
    super::pass::PRECHECK.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut seed = 0x0bad_cafe_f00d_1234u64;
    let (mut unchecked, mut lost) = (0u32, 0);
    for _ in 0..200 {
        let e = random(&mut seed, 4);
        let src = function(&e, "i32");
        let with_graph = text_cost(&after(&src, "simplify, verify-structure"));
        unchecked += with_graph;
    }
    super::pass::PRECHECK.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut seed = 0x0bad_cafe_f00d_1234u64;
    for _ in 0..200 {
        let e = random(&mut seed, 4);
        let src = function(&e, "i32");
        let checked = text_cost(&after(&src, "simplify, verify-structure"));
        super::pass::PRECHECK.store(false, std::sync::atomic::Ordering::Relaxed);
        let unchecked_one = text_cost(&after(&src, "simplify, verify-structure"));
        super::pass::PRECHECK.store(true, std::sync::atomic::Ordering::Relaxed);
        lost += u32::from(checked > unchecked_one);
        if checked > unchecked_one && lost <= 4 {
            println!("lost: {checked} against {unchecked_one}\n{:?}", e);
        }
    }
    println!("without the look at the ops: cost {unchecked}; the look loses something on {lost} of 200");
    println!("200 random i32 expressions of depth 4");
    println!("cost as written       {written}");
    println!("after the patterns    {simple}");
    println!("after simplify (+egraph) {graph}");
    println!("with the egraph cheaper than the patterns alone on {better}, same on {same}, dearer on {worse}");
    println!("time: {:?} in all, {:?} in the egraph runs", started.elapsed(), egraph_time);
}
