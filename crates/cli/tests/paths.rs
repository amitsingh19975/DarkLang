//! `std.path` on the VM, natively and at compile time; and the value one branch of an `if` gives when the other leaves.

use std::process::Command;

fn run(name: &str, source: &str, mode: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-path-{name}{mode}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib, "--run", "main", mode]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const PATHS: &str = r#"use std.io.{ println }
use std.path.{ Path, PathBuf, PosixPath, WindowsPath }
use std.core.assert.{ assert }

name :: fn(o: Option(str)) -> str = o.unwrapOr("-")

main :: fn() {
    p := Path.new("/usr/local/lib/libz.tar.gz")
    println(f"{p.isAbsolute()} {name(p.fileName())} {name(p.stem())} {name(p.extension())}")
    if p.parent() is .some(up) { println(f"{up}") }
    e := p.withExtension("xz")
    n := p.withFileName("a.o")
    println(f"{e} | {n}")
    j1 := Path.new("src").join("x/y.txt")
    j2 := Path.new("a").join("/abs")
    println(f"{j1} | {j2}")
    println(f"{Path.new("/a/b").startsWith("/a")} {Path.new("/ab").startsWith("/a")} {Path.new("a/b.c").endsWith("b.c")} {Path.new("a//b/./") == Path.new("a/b")}")
    if Path.new("/a/b/c").stripPrefix("/a") is .some(rest) { println(f"{rest}") }
    n1 := Path.new("./a/../../b//c/.").normalized()
    n2 := Path.new("/../x").normalized()
    n3 := Path.new("a/..").normalized()
    println(f"{n1} | {n2} | {n3}")
    match Path.new("dir").child("../etc") { .ok(_) => println("escaped"), .err(_) => println("refused") }
    match Path.new("dir").child("ok.txt") { .ok(c) => println(c.asStr()), .err(_) => println("refused") }
    b := PathBuf.fromStr("a/b.c")
    _ = b.setExtension("d")
    println(f"{b} {name(b.fileName())}")
    popped := b.pop()
    println(f"{popped} {b}")
    println(f"[{name(Path.new("").fileName())}] [{name(Path.new("/").fileName())}] [{name(Path.new(".gitignore").extension())}] [{name(Path.new("a/b/").fileName())}]")
    println(f"{Path.new("/").parent() is .none} [{Path.new("a").parent().unwrapOr(Path.new("?"))}]")
    for part in Path.new("./a/../b").components() {
        match part { .root => println("root"), .cur => println("cur"), .parent => println("up"), .prefix(_) => println("prefix"), .normal(n) => println(n) }
    }
    w := WindowsPath.new("C:\\Users\\me\\a.txt")
    wj := w.join(WindowsPath.new("b"))
    share := WindowsPath.new("\\\\srv\\share\\x").normalized()
    println(f"{w.isAbsolute()} {name(w.fileName())} {w.parent().unwrapOr(w)} {wj} {share} {PosixPath.new("a\\b").fileName().unwrapOr("-")}")
}
"#;

const PATHS_SAY: &str = r#"true libz.tar.gz libz.tar gz
/usr/local/lib
/usr/local/lib/libz.tar.xz | /usr/local/lib/a.o
src/x/y.txt | /abs
true false true true
b/c
../b/c | /x | .
refused
dir/ok.txt
a/b.d b.d
true a
[-] [-] [-] [b]
true []
cur
a
up
b
true a.txt C:\Users\me C:\Users\me\a.txt\b \\srv\share\x a\b
"#;

const AT_COMPILE_TIME: &str = r#"use std.io.{ println }
use std.path.{ Path }

name :: fn() -> str = Path.new("vendor/zlib/adler32.c").stem().unwrapOr("-")
count :: fn() -> usize {
    parts := Path.new("/a/./b//c").components()
    n := 0usize
    for _ in parts { n += 1 }
    return n
}
joined :: fn() -> bool = Path.new("build").join("x86").join("app").asStr() == "build/x86/app"
NAME :: #run name()
N :: #run count()
J :: #run joined()
main :: fn() { println(f"{NAME} {N} {J}") }
"#;

/// A struct or an enum the `if` gives, when the other branch returns: it was built into its slot and then dropped.
const LEAVING_BRANCH: &str = r#"
S :: struct { x: i64, y: str }
pick :: fn(c: bool) -> i64 {
    a := S.{ x = 7, y = "s" }
    p := if c { a } else { return -1 }
    return p.x * 10 + p.y.len().to(i64)
}
main :: fn() -> i64 = pick(true) * 1000 + pick(false)
"#;

#[test]
fn paths_are_taken_apart_and_put_together() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("parts", PATHS, mode);
        assert!(said.starts_with(PATHS_SAY), "{mode}:\n{said}");
        let said = run("comptime", AT_COMPILE_TIME, mode);
        assert!(said.starts_with("adler32 4 true\n"), "{mode}:\n{said}");
    }
}

#[test]
fn an_if_with_a_branch_that_leaves_keeps_the_value_of_the_other() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run("leaving", LEAVING_BRANCH, mode);
        assert!(said.contains("70999"), "{mode}: {said}");
    }
}
