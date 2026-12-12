//! An `fn.ir`'s `Ptr(Context)` parameter is the context: its one, last parameter of that type, carried in the context
//! register. A plain `fn` has the context without writing it, so there a `Ptr(Context)` is ordinary data.

use std::process::Command;

// each callee compares the address it was given with the one that was passed, so a lost register is seen
const PROGRAM: &str = r#"use std.core.ptr.{ Ptr }
use std.context.{ Context }

got :: fn.ir(%want: i64, %ctx: Ptr(Context)) -> i64 {
    %a = llvm.ptrtoint %ctx : !llvm.ptr to i64
    %eq = arith.cmpi eq, %a, %want : i64
    %r = arith.extui %eq : i1 to i64
    func.return %r : i64
}
@inline(.never)
indirect :: fn(f: fn(i64, Ptr(Context)) -> i64, want: i64, c: Ptr(Context)) -> i64 = f(want, c)

// a plain function: there the pointer is data and may stand anywhere
@inline(.never)
same :: fn(c: Ptr(Context), a: i64) -> i64 = if c.addr() != 0u64 { a } else { 0 }

main :: fn() -> i64 {
    c := Context.default()
    p := Ptr.of(c)
    want := p.addr().to(i64, .wrap)
    n: i64 = 0
    for i in 0..3000 {
        n += got(want, p) + indirect(got, want, p)
    }
    return n * 10 + same(p, 7)
}
"#;

fn dark(dir: &std::path::Path, name: &str, source: &str, args: &[&str]) -> String {
    let file = dir.join(name);
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

#[test]
fn the_context_reaches_an_fn_ir_and_is_checked_where_it_is_declared() {
    let dir = std::env::temp_dir().join(format!("dark-context-slot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "slot.dk", PROGRAM, &["--run", "main", mode]);
        assert!(said.trim() == "60007" || said.contains("Int(60007)"), "{mode}: {said}");
    }
    let binary = dir.join("slot.bin");
    let said = dark(&dir, "slot.dk", PROGRAM, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(60007 % 256));
    let ir = "f :: fn.ir(%a: Ptr(Context), %b: Ptr(Context)) {\n    func.return\n}\n";
    let head = "use std.core.ptr.{ Ptr }\nuse std.context.{ Context }\n";
    let said = dark(&dir, "two.dk", &format!("{head}{ir}"), &[]);
    assert!(said.contains("E354"), "{said}");
    let ir = "f :: fn.ir(%ctx: Ptr(Context), %n: i64) {\n    func.return\n}\n";
    let said = dark(&dir, "first.dk", &format!("{head}{ir}"), &[]);
    assert!(said.contains("E355"), "{said}");
    // a C function has no context to hand over, one it builds itself included
    let source = format!(
        "{head}f :: fn.ir(%ctx: Ptr(Context)) {{\n    func.return\n}}\n@export(cc = .c)\ncb :: fn() {{\n    c := Context.default()\n    f(Ptr.of(c))\n}}\n"
    );
    let said = dark(&dir, "c.dk", &source, &[]);
    assert!(said.contains("E356"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}

// calls of every kind between the two reads: direct, through a function value, and through a `dyn`
const CURRENT: &str = r#"use std.context.{ currentContext }
use std.core.ptr.{ Ptr }
use std.core.dyn.{ Dyn }

Reads :: trait { at :: fn(in self) -> u64 }
S :: struct { n: i32 }
extend S: Reads { at :: fn(in self) -> u64 = currentContext().addr() }

@inline(.never)
direct :: fn() -> u64 = currentContext().addr()
@inline(.never)
through :: fn(f: fn() -> u64) -> u64 = f()

main :: fn() -> i64 {
    here := currentContext().addr()
    s := S.{ n = 1 }
    d := s.asDyn(Reads)
    n: i64 = 0
    for i in 0..3000 {
        if here != 0u64 && direct() == here && through(direct) == here && d.at() == here { n += 1 }
    }
    return n
}
"#;

#[test]
fn the_context_a_program_starts_with_reaches_every_call() {
    let dir = std::env::temp_dir().join(format!("dark-context-current-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark(&dir, "current.dk", CURRENT, &["--run", "main", mode]);
        assert!(said.trim() == "3000" || said.contains("Int(3000)"), "{mode}: {said}");
    }
    let binary = dir.join("current.bin");
    let said = dark(&dir, "current.dk", CURRENT, &["--release", "-o", binary.to_str().unwrap()]);
    let status = Command::new(&binary).status().unwrap_or_else(|e| panic!("{e}: {said}"));
    assert_eq!(status.code(), Some(3000 % 256));
    std::fs::remove_dir_all(&dir).ok();
}
