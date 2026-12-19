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
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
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
