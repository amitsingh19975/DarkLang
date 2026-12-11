//! `a ?? b`: a value, a way out, or a block that may name the error; in the VM and every native path.

use std::path::Path;
use std::process::Command;

const PROGRAM: &str = r#"use std.io.{ println }
use std.box.{ Box }

Bad :: enum { empty, other }

port :: fn(x: Option(i64)) -> i64 = x ?? 800
find :: fn(x: Option(i64)) -> Result(i64, Bad) {
    u := x ?? return .err(.empty)
    return .ok(u * 2)
}
block :: fn(x: Result(i64, str)) -> i64 {
    v := x ?? { 4 }
    // a `return` in the braces leaves the function
    w := x ?? { return -4 }
    return v + w
}
named :: fn(x: Result(i64, str)) -> i64 = x ?? { |e| e.len().to(i64) }
// `$err` is the error too: here converted on the way out, and the inner `??`'s inside another
convert :: fn(x: Result(i64, str)) -> Result(i64, usize) {
    v := x ?? return .err($err.len())
    return .ok(v)
}
nested :: fn(x: Result(i64, i64), y: Result(i64, i64)) -> i64 = x ?? { (y ?? $err) * 100 + $err }
boxed :: fn(n: i64) -> Result(Box(i64), Box(i64)) {
    if n > 0 { return .ok(Box.new(n)) }
    return .err(Box.new(-n))
}
noisy :: fn() -> i64 {
    println(f"read {1}")
    return 1
}

NONE :: Option(i64).none
FOLDED :: NONE ?? 4

main :: fn() -> i64 {
    println(f"{port(.some(3))} {port(.none)} {find(.some(4)):?} {find(.none):?}")
    println(f"{block(.ok(1))} {block(.err("x"))} {named(.err("oops"))} {FOLDED}")
    a: Option(i64) = .some(5)
    println(f"{a ?? noisy()}")
    total: i64 = 0
    for i in 0..5 {
        x: Option(i64) = if i < 3 { .some(i.to(i64, .wrap)) } else { .none }
        total += x ?? continue
    }
    // a `$0` of a closure inside the braces is that closure's
    owned := boxed(0) ?? { |e| Box.new(e.* + 1000) }
    println(f"{total} {owned.*}")
    println(f"{convert(.err("abc")):?} {nested(.err(1), .err(2))}")
    return 0
}
"#;

const SAID: &str = "3 800 .ok(8) .err(empty)\n2 -4 4 4\n5\n3 1000\n.err(3) 201\n";

fn run(program: &Path, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {} {}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn a_fallback_gives_the_value_or_does_what_it_says() {
    let dir = std::env::temp_dir().join(format!("dark-coalesce-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("coalesce.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let file = file.to_str().unwrap();
    let dark = Path::new(env!("CARGO_BIN_EXE_dark"));
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let said = run(dark, &[file, "--lib-dir", lib, "--run", "main", mode]);
        assert!(said.starts_with(SAID), "{mode}: {said}");
    }
    let binary = dir.join("program");
    run(dark, &[file, "--lib-dir", lib, "--release", "-o", binary.to_str().unwrap()]);
    assert_eq!(run(&binary, &[]), SAID, "the compiled binary");
    std::fs::remove_dir_all(&dir).ok();
}
