//! What the e-graph costs and finds in `simplify`, on code that looks like code: hashing, index arithmetic, polynomials, blending, and the
//! example programs. `cargo test --release -p dark-lang-dil --lib bench:: -- --ignored --nocapture --test-threads=1`.

use std::{sync::Arc, time::{Duration, Instant}};

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::pass_tests::{after, exec, text_cost};
use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    },
    testing::convert::run,
};

/// The time of the passes alone (the source is converted before and printed after), the best of three runs, and the text they leave.
fn timed(src: &str, passes: &str) -> (Duration, String) {
    let mut best = Duration::MAX;
    for _ in 0..3 {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(passes, &registry).expect("a known pipeline")).keep_going(true);
        let t = Instant::now();
        let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
        best = best.min(t.elapsed());
    }
    (best, after(src, passes))
}

fn ops(text: &str) -> usize {
    text.lines().filter(|l| l.contains("= arith.") && !l.contains("arith.constant")).count()
}

/// The 64-bit finalizer of a hash, `rounds` times over the lanes of a value, and the lanes combined.
fn hash(lanes: usize, rounds: usize) -> String {
    let mut body = String::new();
    let mut n = 0;
    let mut t = |body: &mut String, text: String| {
        n += 1;
        body.push_str(&format!(" %t{n} = {text}\n"));
        format!("%t{n}")
    };
    let c33 = t(&mut body, "arith.constant 33 : i64".into());
    let k1 = t(&mut body, "arith.constant -49064778989728563 : i64".into());
    let k2 = t(&mut body, "arith.constant -4265267296055464877 : i64".into());
    let mut outs = Vec::new();
    for lane in 0..lanes {
        let seed = t(&mut body, format!("arith.constant {} : i64", 1000 + lane * 7919));
        let mut h = t(&mut body, format!("arith.addi %x, {seed} : i64"));
        for _ in 0..rounds {
            let s = t(&mut body, format!("arith.shrui {h}, {c33} : i64"));
            h = t(&mut body, format!("arith.xori {h}, {s} : i64"));
            h = t(&mut body, format!("arith.muli {h}, {k1} : i64"));
            let s = t(&mut body, format!("arith.shrui {h}, {c33} : i64"));
            h = t(&mut body, format!("arith.xori {h}, {s} : i64"));
            h = t(&mut body, format!("arith.muli {h}, {k2} : i64"));
        }
        outs.push(h);
    }
    let mut acc = outs[0].clone();
    for o in &outs[1..] {
        acc = t(&mut body, format!("arith.xori {acc}, {o} : i64"));
    }
    format!("func.func @f(%x: i64) -> i64 {{\n{body} func.return {acc} : i64\n}}")
}

/// Addresses of a 2-D array of 4-byte cells: `base + (i * width + j) * 4 + offset`, for many (i, j), summed (a stencil).
fn indexing(points: usize) -> String {
    let mut body = String::new();
    let mut n = 0;
    let mut t = |body: &mut String, text: String| {
        n += 1;
        body.push_str(&format!(" %t{n} = {text}\n"));
        format!("%t{n}")
    };
    let width = t(&mut body, "arith.constant 1920 : i64".into());
    let four = t(&mut body, "arith.constant 4 : i64".into());
    let mut acc = t(&mut body, "arith.constant 0 : i64".into());
    for k in 0..points {
        let (di, dj) = ((k % 5) as i64 - 2, (k / 5 % 5) as i64 - 2);
        let ci = t(&mut body, format!("arith.constant {di} : i64"));
        let cj = t(&mut body, format!("arith.constant {dj} : i64"));
        let i = t(&mut body, format!("arith.addi %i, {ci} : i64"));
        let j = t(&mut body, format!("arith.addi %j, {cj} : i64"));
        let row = t(&mut body, format!("arith.muli {i}, {width} : i64"));
        let cell = t(&mut body, format!("arith.addi {row}, {j} : i64"));
        let bytes = t(&mut body, format!("arith.muli {cell}, {four} : i64"));
        let addr = t(&mut body, format!("arith.addi %base, {bytes} : i64"));
        acc = t(&mut body, format!("arith.addi {acc}, {addr} : i64"));
    }
    format!("func.func @f(%i: i64, %j: i64, %base: i64) -> i64 {{\n{body} func.return {acc} : i64\n}}")
}

/// A polynomial of `degree` written term by term (`c_k * x * x * … `), as a person would write it before Horner.
fn polynomial(degree: usize) -> String {
    let mut body = String::new();
    let mut n = 0;
    let mut t = |body: &mut String, text: String| {
        n += 1;
        body.push_str(&format!(" %t{n} = {text}\n"));
        format!("%t{n}")
    };
    let mut acc = t(&mut body, "arith.constant 7 : i64".into());
    for k in 1..=degree {
        let c = t(&mut body, format!("arith.constant {} : i64", 3 + k * 5));
        let mut term = c;
        for _ in 0..k {
            term = t(&mut body, format!("arith.muli {term}, %x : i64"));
        }
        acc = t(&mut body, format!("arith.addi {acc}, {term} : i64"));
    }
    format!("func.func @f(%x: i64) -> i64 {{\n{body} func.return {acc} : i64\n}}")
}

/// Blending of `pixels` channels: `(a * alpha + b * (255 - alpha) + 128) >> 8`.
fn blend(pixels: usize) -> String {
    let mut body = String::new();
    let mut n = 0;
    let mut t = |body: &mut String, text: String| {
        n += 1;
        body.push_str(&format!(" %t{n} = {text}\n"));
        format!("%t{n}")
    };
    let c255 = t(&mut body, "arith.constant 255 : i32".into());
    let c128 = t(&mut body, "arith.constant 128 : i32".into());
    let c8 = t(&mut body, "arith.constant 8 : i32".into());
    let inverse = t(&mut body, format!("arith.subi {c255}, %alpha : i32"));
    let mut acc = t(&mut body, "arith.constant 0 : i32".into());
    for k in 0..pixels {
        let ka = t(&mut body, format!("arith.constant {k} : i32"));
        let kb = t(&mut body, format!("arith.constant {} : i32", k * 3));
        let a = t(&mut body, format!("arith.addi %a, {ka} : i32"));
        let b = t(&mut body, format!("arith.addi %b, {kb} : i32"));
        let pa = t(&mut body, format!("arith.muli {a}, %alpha : i32"));
        let pb = t(&mut body, format!("arith.muli {b}, {inverse} : i32"));
        let sum = t(&mut body, format!("arith.addi {pa}, {pb} : i32"));
        let rounded = t(&mut body, format!("arith.addi {sum}, {c128} : i32"));
        let px = t(&mut body, format!("arith.shrui {rounded}, {c8} : i32"));
        acc = t(&mut body, format!("arith.addi {acc}, {px} : i32"));
    }
    format!("func.func @f(%a: i32, %b: i32, %alpha: i32) -> i32 {{\n{body} func.return {acc} : i32\n}}")
}

/// The same row of the table for every kernel: ops and cost as written, after the patterns alone, after the patterns and the e-graph.
fn compare(label: &str, src: &str, inputs: &[Vec<i128>]) {
    let (t_base, base) = timed(src, "verify-structure");
    let _ = t_base;
    let (t_patterns, patterns) = timed(src, "simplify-patterns");
    let (t_graph, graph) = timed(src, "simplify");
    for args in inputs {
        assert_eq!(exec(&patterns, "f", args), exec(&graph, "f", args), "{label} {args:?}");
    }
    println!(
        "{label:20} ops {:5} -> {:5} -> {:5}   cost {:6} -> {:6} -> {:6}   time {:>9.2?} -> {:>9.2?}  (+{:.0}%)",
        ops(&base),
        ops(&patterns),
        ops(&graph),
        text_cost(&base),
        text_cost(&patterns),
        text_cost(&graph),
        t_patterns,
        t_graph,
        (t_graph.as_secs_f64() / t_patterns.as_secs_f64() - 1.0) * 100.0,
    );
}

#[test]
#[ignore = "a measurement, not a check"]
fn kernels() {
    println!("{:20} {:30}   {:32}   {}", "", "ops: as written, patterns, +egraph", "cost (product 3)", "time of simplify: patterns, +egraph");
    let one = vec![vec![0], vec![1], vec![-1], vec![123_456_789_012], vec![i64::MAX as i128]];
    compare("hash 4 lanes x 3", &hash(4, 3), &one);
    compare("hash 16 lanes x 8", &hash(16, 8), &one);
    let three: Vec<Vec<i128>> = vec![vec![0, 0, 0], vec![5, 7, 4096], vec![-3, 100, 1 << 40], vec![1079, 1919, 99]];
    compare("stencil 25 points", &indexing(25), &three);
    compare("stencil 400 points", &indexing(400), &three);
    compare("polynomial deg 8", &polynomial(8), &one);
    compare("polynomial deg 24", &polynomial(24), &one);
    let blend_in: Vec<Vec<i128>> = vec![vec![0, 0, 0], vec![200, 17, 99], vec![255, 255, 255], vec![-5, 1000, 256]];
    compare("blend 16 pixels", &blend(16), &blend_in);
    compare("blend 256 pixels", &blend(256), &blend_in);
}

/// The programs of `examples/dil`, the ones that run through the pipeline alone: the same table as `kernels`.
#[test]
#[ignore = "a measurement, not a check"]
fn examples() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "dil")).collect();
    files.sort();
    let (mut total_patterns, mut total_graph) = (Duration::ZERO, Duration::ZERO);
    for path in files {
        let src = std::fs::read_to_string(&path).unwrap();
        if run(&src).has_error {
            println!("{:28} not alone (it needs the files or the target around it)", path.file_name().unwrap().to_string_lossy());
            continue;
        }
        let (t_patterns, patterns) = timed(&src, "simplify-patterns");
        let (t_graph, graph) = timed(&src, "simplify");
        total_patterns += t_patterns;
        total_graph += t_graph;
        println!(
            "{:28} ops {:4} -> {:4}   cost {:5} -> {:5}   time {:>9.2?} -> {:>9.2?}",
            path.file_name().unwrap().to_string_lossy(),
            ops(&patterns),
            ops(&graph),
            text_cost(&patterns),
            text_cost(&graph),
            t_patterns,
            t_graph
        );
    }
    println!("all the examples: {total_patterns:?} -> {total_graph:?}");
}
