//! `pre cond` before a function's body: what its caller owes. Any `bool` expression over the parameters and what is in scope, checked
//! on entry with safety checks on (an `assert`), and a fact for the optimizer without them.

use std::process::Command;

fn dark(source: &str, extra: &[&str]) -> String {
    static RUN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark-pre-{}-{run}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        // (about the checks as the program runs: these clauses are not all provable)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit", "--verify=off"])
        .args(extra)
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const PROGRAM: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.io.{ println }

Range :: struct { lo: i64, hi: i64 }
extend Range {
    ordered :: fn(self) -> bool = self.lo <= self.hi
}

// two clauses, one of them a method call on a parameter and one a comparison of two parameters
width :: fn(r: Range, limit: i64) -> i64
pre r.ordered()
pre r.hi <= limit
{
    return r.hi - r.lo
}

main :: fn() -> i32 {
    println(f\"{width(Range.{ lo = %LO%, hi = %HI% }, 10i64)}\")
    return 0
}
";

fn program(lo: &str, hi: &str) -> String {
    PROGRAM.replace("%LO%", lo).replace("%HI%", hi)
}

#[test]
fn a_clause_is_checked_on_entry() {
    let fine = dark(&program("2i64", "7i64"), &[]);
    assert!(fine.starts_with("5\n"), "{fine}");
    let unordered = dark(&program("7i64", "2i64"), &[]);
    assert!(unordered.contains("pre r.ordered()"), "{unordered}");
    let over = dark(&program("2i64", "20i64"), &[]);
    assert!(over.contains("pre r.hi <= limit"), "{over}");
}

#[test]
fn without_safety_checks_nothing_is_checked() {
    let fine = dark(&program("2i64", "7i64"), &["--no-safety-checks"]);
    assert!(fine.starts_with("5\n"), "{fine}");
}

#[test]
fn a_clause_is_a_bool() {
    let source = program("2i64", "7i64").replace("pre r.ordered()", "pre r.lo + 1i64");
    let out = dark(&source, &[]);
    assert!(out.contains("error[") && out.contains("bool"), "{out}");
}

const EXPRESSION_BODY: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.io.{ println }

half :: fn(n: i64) -> i64
pre n > 0i64
= n / 2i64

caller :: fn(n: i64) -> i64 = half(n)

main :: fn() -> i32 {
    println(f\"{caller(8i64)}\")
    println(f\"{caller(-2i64)}\")
    return 0
}
";

#[test]
fn a_body_written_with_eq_takes_clauses_and_the_backtrace_names_the_caller() {
    let out = dark(EXPRESSION_BODY, &[]);
    assert!(out.starts_with("4\n"), "{out}");
    assert!(out.contains("pre n > 0i64") && out.contains("@caller"), "{out}");
}

const POSTS: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.io.{ println }

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

// two exits
absIt :: fn(n: i64) -> i64
post result >= 0i64
{
    if n < 0i64 { return n }
    return n
}

double :: fn(n: i64) -> i64
post result == n * 2i64
= n + n

make :: fn(n: i64) -> Big
post result.a == n
post result.d >= n
{
    return Big.{ a = n, b = 0i64, c = 0i64, d = 10i64 }
}

say :: fn(n: i64)
post n > 0i64
{
    println(f"say {n}")
}

half :: fn(n: i64) -> Option(i64) {
    if n % 2i64 != 0i64 { return .none }
    return .some(n / 2i64)
}

quarter :: fn(n: i64) -> Option(i64)
post n > 0i64
{
    h := half(n)?
    return half(h)
}

main :: fn() -> i32 {
    println(f"{absIt(3i64)} {double(4i64)}")
    println(f"{make(2i64).d}")
    say(5i64)
    if quarter(8i64) is .some(q) { println(f"q={q}") }
    %CALL%
    return 0
}
"#;

const MOVED: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.collections.vec.{ Vec }

take :: fn(v: move Vec(i64)) -> usize
post v.len() == 0usize
{
    return v.len()
}

main :: fn() -> i32 {
    return 0
}
"#;

#[test]
fn a_post_clause_is_checked_wherever_the_function_returns() {
    let run = |call: &str| dark(&POSTS.replace("%CALL%", call), &[]);
    let fine = run("x := 0i64");
    assert!(fine.starts_with("3 8\n10\nsay 5\nq=2\n"), "{fine}");
    // an early `return`
    let early = run("println(f\"{absIt(-3i64)}\")");
    assert!(early.contains("post result >= 0i64"), "{early}");
    // an aggregate result
    let aggregate = run("println(f\"{make(20i64).d}\")");
    assert!(aggregate.contains("post result.d >= n"), "{aggregate}");
    // a unit function that falls off its end: the body ran first
    let unit = run("say(-1i64)");
    assert!(unit.contains("say -1") && unit.contains("post n > 0i64"), "{unit}");
    // the early return of `?`
    let question = run("if quarter(-3i64) is .some(q) { println(f\"q={q}\") }");
    assert!(question.contains("post n > 0i64"), "{question}");
}

#[test]
fn a_post_clause_cannot_name_a_moved_parameter() {
    let out = dark(MOVED, &[]);
    assert!(out.contains("E367"), "{out}");
}

const MOVES_RESULT: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.collections.vec.{ Vec }
use std.io.{ println }

eats :: fn(v: move Vec(i64)) -> bool = v.len() > 0usize

make :: fn() -> Vec(i64)
post eats(result)
{
    v := Vec(i64).new()
    v.push(7)
    return v
}

main :: fn() -> i32 {
    v := make()
    println(f"{v.len()}")
    return 0
}
"#;

const MOVES_PARAM: &str = r#"use std.core.base
use std.core.ops
use std.core.index
use std.collections.vec.{ Vec }
use std.io.{ println }

eats :: fn(v: move Vec(i64)) -> bool = v.len() > 0usize

use2 :: fn(v: move Vec(i64)) -> usize
pre eats(v)
{
    return v.len()
}

main :: fn() -> i32 {
    return 0
}
"#;

#[test]
fn a_clause_is_held_to_the_modes_like_any_expression() {
    // `result` is still returned after the clause looked at it
    let post = dark(MOVES_RESULT, &[]);
    assert!(post.contains("cannot move `result`"), "{post}");
    // what a `pre` gives away is gone for the body
    let pre = dark(MOVES_PARAM, &[]);
    assert!(pre.contains("use of moved value"), "{pre}");
}
