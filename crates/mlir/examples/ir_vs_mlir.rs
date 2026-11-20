//! Our front end against MLIR's on the same program, by stage: lexing and parsing the text, building the IR, verifying it, and optimizing it.
//!
//! ```text
//! cargo run --release -p dark-lang-mlir --example ir_vs_mlir            # 1000 functions
//! cargo run --release -p dark-lang-mlir --example ir_vs_mlir -- 5000    # more
//! ```
//!
//! The text is plain `func`, `arith` and `cf`, which both read. Ours: `lex`, `parse_cst`, `convert` (the IR), the standard checks, and `simplify, gvn`.
//! MLIR's: `Module::parse` (it lexes, parses and builds in one), `verify`, and `canonicalize, cse`. The context of MLIR is made once, and its cost is shown.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::{
    lexer::lex::lex,
    parser::{
        convert::convert,
        cst::parse_cst,
        ir::context::Context,
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{STANDARD, register_standard},
    },
};
use melior::{ir::{Module, operation::OperationLike}, pass};

/// `functions` functions of about `ops` ops each, with a branch and a call: text both front ends read.
fn program(functions: usize, ops: usize) -> String {
    let mut out = String::new();
    for f in 0..functions {
        out += &format!("func.func @f{f}(%a: i32, %b: i32, %c: i1) -> i32 {{\n");
        let mut last = "%a".to_owned();
        let mut other = "%b".to_owned();
        out += " %k = arith.constant 7 : i32\n";
        for i in 0..ops / 2 {
            let name = ["arith.addi", "arith.muli", "arith.xori", "arith.subi", "arith.andi", "arith.ori"][i % 6];
            out += &format!(" %t{i} = {name} {last}, {other} : i32\n");
            other = last;
            last = format!("%t{i}");
        }
        out += &format!(" cf.cond_br %c, ^x, ^y\n^x:\n");
        let mut left = last.clone();
        for i in 0..ops / 4 {
            out += &format!(" %x{i} = arith.addi {left}, %k : i32\n");
            left = format!("%x{i}");
        }
        out += &format!(" cf.br ^j({left} : i32)\n^y:\n");
        let mut right = last.clone();
        for i in 0..ops / 4 {
            out += &format!(" %y{i} = arith.muli {right}, %k : i32\n");
            right = format!("%y{i}");
        }
        out += &format!(" cf.br ^j({right} : i32)\n^j(%r: i32):\n");
        if f > 0 {
            out += &format!(" %q = func.call @f{}(%r, %r, %c) : (i32, i32, i1) -> i32\n func.return %q : i32\n}}\n", f - 1);
        } else {
            out += " func.return %r : i32\n}\n";
        }
    }
    out
}

fn best<T>(times: usize, mut run: impl FnMut() -> T) -> (Duration, T) {
    let mut best = Duration::MAX;
    let mut last = None;
    for _ in 0..times {
        let start = Instant::now();
        let value = run();
        best = best.min(start.elapsed());
        last = Some(value);
    }
    (best, last.unwrap())
}

fn ms(d: Duration) -> String {
    format!("{:8.2} ms", d.as_secs_f64() * 1e3)
}

fn main() {
    let functions: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1000);
    let text = program(functions, 40);
    let ops = text.lines().filter(|l| l.contains(" = ") || l.contains("cf.") || l.contains("func.return")).count();
    println!("{functions} functions, {ops} ops, {} KiB of text\n", text.len() / 1024);

    // ---- ours ----
    let codes = dark_lang_diagnostics::code_registry();
    let (t_lex, buf) = best(5, || {
        let ctx = Arc::new(Context::new());
        let source = Arc::new(SourceManager::from_string("<input>", text.clone()));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture;
        let buf = lex(ctx.value_store().clone(), source, consumer, codes.clone());
        (ctx, buf)
    });
    let (ctx, buf) = buf;
    let buf = Arc::new(buf);
    let (t_parse, _) = best(5, || {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture;
        let bump = dark_lang_adt::sync_bump::SyncBump::new();
        let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
        assert!(!parsed.has_error);
        parsed.has_error
    });
    // everything from the text to a checked IR, so the stages add up
    let (t_front, ()) = best(5, || {
        let ctx = Arc::new(Context::new());
        let source = Arc::new(SourceManager::from_string("<input>", text.clone()));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let buf = lex(ctx.value_store().clone(), source, consumer.clone(), codes.clone());
        let bump = dark_lang_adt::sync_bump::SyncBump::new();
        let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
        let converted = convert(&ctx, Arc::new(buf), &parsed.cst, parsed.registry, &consumer, codes.clone());
        assert!(!converted.has_error, "{}", capture.take());
    });
    let run_pipeline = |passes: &str| {
        let ctx = Arc::new(Context::new());
        let source = Arc::new(SourceManager::from_string("<input>", text.clone()));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let buf = lex(ctx.value_store().clone(), source, consumer.clone(), codes.clone());
        let bump = dark_lang_adt::sync_bump::SyncBump::new();
        let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
        let mut converted = convert(&ctx, Arc::new(buf), &parsed.cst, parsed.registry, &consumer, codes.clone());
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(passes, &registry).unwrap()).keep_going(true);
        let start = Instant::now();
        manager.run(&ctx, &mut converted.module, &consumer, &codes).expect("passes");
        start.elapsed()
    };
    if let Ok(p) = std::env::var("PIPE") {
        println!("{p}: {}", ms((0..3).map(|_| run_pipeline(&p)).min().unwrap()));
        return;
    }
    let t_checks = (0..5).map(|_| run_pipeline(STANDARD)).min().unwrap();
    let t_opt = (0..5).map(|_| run_pipeline("simplify, gvn")).min().unwrap();
    let t_opt_patterns = (0..5).map(|_| run_pipeline("simplify-patterns, gvn")).min().unwrap();

    // ---- MLIR ----
    let start = Instant::now();
    let context = dark_lang_mlir::jit::context();
    let t_context = start.elapsed();
    let (t_mparse, _) = best(5, || Module::parse(&context, &text).expect("MLIR reads the text"));
    let module = Module::parse(&context, &text).unwrap();
    let (t_verify, ok) = best(5, || module.as_operation().verify());
    assert!(ok);
    let t_mopt = (0..5)
        .map(|_| {
            let mut module = Module::parse(&context, &text).unwrap();
            let manager = pass::PassManager::new(&context);
            manager.add_pass(pass::transform::create_canonicalizer());
            manager.add_pass(pass::transform::create_cse());
            let start = Instant::now();
            manager.run(&mut module).expect("passes");
            start.elapsed()
        })
        .min()
        .unwrap();

    println!("{:<34}{:>12}   {:<34}{:>12}", "ours", "", "MLIR", "");
    println!("{:<34}{:>12}   {:<34}{:>12}", "lex", ms(t_lex), "context (once)", ms(t_context));
    println!("{:<34}{:>12}   {:<34}{:>12}", "parse to the syntax tree", ms(t_parse), "", "");
    println!("{:<34}{:>12}   {:<34}{:>12}", "text to IR (lex+parse+convert)", ms(t_front), "parse (lex+parse+build)", ms(t_mparse));
    println!("{:<34}{:>12}   {:<34}{:>12}", "standard checks", ms(t_checks), "verify", ms(t_verify));
    println!("{:<34}{:>12}   {:<34}{:>12}", "simplify + gvn", ms(t_opt), "canonicalize + cse", ms(t_mopt));
    println!("{:<34}{:>12}", "simplify-patterns + gvn (no graph)", ms(t_opt_patterns));
    println!(
        "\ntext to checked IR: ours {}, MLIR {}   ({:.1}x)",
        ms(t_front + t_checks),
        ms(t_mparse + t_verify),
        (t_front + t_checks).as_secs_f64() / (t_mparse + t_verify).as_secs_f64()
    );
    println!("optimize:           ours {}, MLIR {}   ({:.1}x)", ms(t_opt), ms(t_mopt), t_opt.as_secs_f64() / t_mopt.as_secs_f64());
}
