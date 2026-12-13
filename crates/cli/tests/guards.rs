//! A name bound by `x !is p` is read after an `if` whose block leaves; and a variant made for one call is freed.

use std::process::Command;

fn run(name: &str, source: &str, args: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("dark-guard-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib]).args(args).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const GUARDS: &str = r#"use std.io.{ println }
use std.collections.{ Vec }

Shape :: enum { circle(i64), rect(i64, i64), empty }

area :: fn(s: Shape) -> i64 {
    if s !is .rect(w, h) { return -1 }
    return w * h
}
both :: fn(a: Option(i64), b: Option(i64)) -> i64 {
    if a !is .some(x) || b !is .some(y) { return -1 }
    return x * 10 + y
}
loops :: fn() -> i64 {
    total: i64 = 0
    for o in [Option(i64).some(1), Option(i64).none, Option(i64).some(5)] {
        if o !is .some(v) { continue }
        total += v
    }
    return total
}
panics :: fn(o: Option(i64)) -> i64 {
    if o !is .some(v) { panic("none") }
    return v
}
named :: fn(o: Option(String)) -> usize {
    if o !is .some(s) { return 0 }
    return s.len()
}
shadow :: fn(o: Option(i64)) -> i64 {
    v: i64 = 100
    if o !is .some(v) { println("kept") }
    return v
}
main :: fn() {
    t: String = .new()
    t.push("abc")
    println(f"{area(.rect(3, 4))} {area(.empty)} {both(.some(1), .some(2))} {both(.none, .some(2))} {loops()} {panics(.some(9))} {named(.some(t))} {shadow(.some(5))}")
}
"#;

const VARIANT_ARGUMENTS: &str = r#"use std.io.{ println }
use std.collections.{ Vec }
Box2 :: struct { name: String }
peek :: fn(o: Option(String)) -> usize = match o { .some(s) => s.len(), .none => 0 }
mk :: fn(n: str) -> String { s: String = .new()
    s.push(n)
    return s }
moved :: fn(move s: String) -> usize = peek(.some(s))
main :: fn() {
    a := mk("aa")
    b := mk("bbb")
    c := mk("cccc")
    d := Box2.{ name = mk("ddddd") }
    e := mk("e")
    x := peek(.some(a))
    y := b.len()
    z := moved(c)
    w := d.name.len()
    n := peek(.some(mk("nnnnnn")))
    local: String = mk("ff")
    loc := local
    v := peek(.some(loc))
    println(f"{x} {y} {z} {w} {n} {v} {e}")
}
"#;

#[test]
fn a_guard_binds_for_the_rest_of_its_block() {
    for (i, mode) in ["--no-jit", "--jit-eager"].into_iter().enumerate() {
        let said = run(&format!("bind{i}"), GUARDS, &["--run", "main", mode]);
        assert!(said.starts_with("12 -1 12 -1 6 9 3 100\n"), "{mode}: {said}");
        assert!(!said.contains("never freed"), "{mode}: {said}");
    }
}

#[test]
fn a_guard_that_can_fall_through_binds_nothing_after_it() {
    let source = "f :: fn(o: Option(i64)) -> i64 {\n    if o !is .some(v) { _ = 1 }\n    return v\n}\ng :: fn(a: Option(i64), b: Option(i64)) -> i64 {\n    if a !is .some(x) && b !is .some(y) { return 0 }\n    return x\n}\nmain :: fn() {}\n";
    let said = run("refused", source, &["--check"]);
    for name in ["no v here", "no x here"] {
        assert!(said.contains(name), "missing {name}: {said}");
    }
}

#[test]
fn a_variant_made_for_a_call_is_freed_once() {
    for (i, mode) in ["--no-jit", "--jit-eager", "--check-memory"].into_iter().enumerate() {
        let said = run(&format!("free{i}"), VARIANT_ARGUMENTS, &["--run", "main", mode, "--fail-on-leaks"]);
        assert!(said.starts_with("2 3 4 5 6 2 e\n"), "{mode}: {said}");
        assert!(!said.contains("never freed") && !said.contains("bad free:"), "{mode}: {said}");
    }
}

const LET_ELSE: &str = r#"use std.io.{ println }

Shape :: enum { circle(i64), rect(i64, i64), empty }
Cfg :: struct { n: i64 }

area :: fn(s: Shape) -> i64 {
    .rect(w, h) := s else { return -1 }
    return w * h
}
same :: fn(cfg: Option(i64)) -> i64 {
    .some(cfg) := cfg else { return 0 }
    return cfg + 1
}
loops :: fn() -> i64 {
    total: i64 = 0
    for o in [Option(i64).some(1), Option(i64).none, Option(i64).some(5)] {
        .some(v) := o else { continue }
        total += v
    }
    return total
}
named :: fn(move o: Option(String)) -> usize {
    .some(s) := o else { panic("none") }
    return s.len()
}
unit :: fn(s: Shape) -> i64 {
    .empty := s else { return 0 }
    return 1
}
main :: fn() {
    t: String = .new()
    t.push("abcd")
    println(f"{area(.rect(3, 4))} {area(.empty)} {same(.some(6))} {same(.none)} {loops()} {named(.some(t))} {unit(.empty)} {unit(.circle(1))}")
}
"#;

#[test]
fn a_declaration_with_an_else_binds_after_it() {
    for (i, mode) in ["--no-jit", "--jit-eager"].into_iter().enumerate() {
        let said = run(&format!("let{i}"), LET_ELSE, &["--run", "main", mode, "--fail-on-leaks"]);
        assert!(said.starts_with("12 -1 7 0 6 4 1 0\n"), "{mode}: {said}");
        assert!(!said.contains("never freed"), "{mode}: {said}");
    }
}

#[test]
fn a_declarations_else_leaves_and_does_not_see_its_names() {
    let source = "f :: fn(o: Option(i64)) -> i64 {\n    .some(v) := o else { _ = 1 }\n    return v\n}\nmain :: fn() {}\n";
    let said = run("goes-on", source, &["--check"]);
    assert!(said.contains("expected a block that leaves"), "{said}");
    let source = "f :: fn(o: Option(i64)) -> i64 {\n    .some(v) := o else { return v }\n    return v\n}\nmain :: fn() {}\n";
    let said = run("unseen", source, &["--check"]);
    assert!(said.contains("no v here"), "{said}");
}

const INTERPOLATED_PARAMETERS: &str = r#"use std.core.base
use std.io.{ println }
S :: struct { out: String, n: i64 }
mk :: fn() -> String { x: String = .new()
    x.push("abc")
    return x }
a :: fn(x: String) { println(f"{x}/a") }
b :: fn(s: S) { t: String = f"{s.out}/b"
    println(t.view()) }
c :: fn(s: inout S) { println(f"{s.out}/c") }
e :: fn(move x: String) { println(f"{x}/e") }
main :: fn() {
    x := mk()
    a(x)
    s := S.{ out = mk(), n = 1 }
    b(s)
    c(&s)
    y := mk()
    e(y)
    println(f"[{x}] [{s.out}]")
}
"#;

#[test]
fn interpolating_a_borrowed_string_does_not_free_it() {
    for (i, mode) in ["--no-jit", "--jit-eager", "--check-memory"].into_iter().enumerate() {
        let said = run(&format!("interp{i}"), INTERPOLATED_PARAMETERS, &["--run", "main", mode, "--fail-on-leaks"]);
        assert!(said.starts_with("abc/a\nabc/b\nabc/c\nabc/e\n[abc] [abc]\n"), "{mode}: {said}");
        assert!(!said.contains("bad free:") && !said.contains("that was freed") && !said.contains("never freed"), "{mode}: {said}");
    }
}
