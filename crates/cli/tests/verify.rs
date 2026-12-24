//! `@verified`: what is proved, what is refused, and that neither changes what a program does.

use std::path::PathBuf;
use std::process::{Command, Output};

const HEAD: &str = "use std.io.{ println }\n";

const CLAMP: &str = "@verified
clampIndex :: fn(i: usize, n: usize) -> usize
pre n > 0
post result < n
= if i < n { i } else { n - 1 }
";

struct Program {
    dir: PathBuf,
}

impl Program {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dark-verify-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Program { dir }
    }

    fn dark(&self, source: &str, args: &[&str]) -> Output {
        std::fs::write(self.dir.join("main.dk"), format!("{HEAD}{source}\n")).unwrap();
        Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(&self.dir).args(args).output().unwrap()
    }

    fn accepts(&self, source: &str, args: &[&str]) -> String {
        let out = self.dark(source, args);
        assert!(out.status.success(), "{source}\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn refuses(&self, source: &str, args: &[&str], wanted: &[&str]) {
        let out = self.dark(source, args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "accepted:\n{source}");
        for w in wanted {
            assert!(err.contains(w), "no `{w}` for:\n{source}\n{err}");
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

#[test]
fn a_proof_and_its_broken_twin() {
    let p = Program::new("twin");
    let main = "main :: fn() { println(f\"{clampIndex(7, 3)} {clampIndex(0, 1)} {clampIndex(18446744073709551615, 18446744073709551615)}\") }";
    let run = p.accepts(&format!("{CLAMP}{main}"), &["main.dk", "--run", "main"]);
    assert!(run.starts_with("2 0 18446744073709551614"), "{run}");
    let broken = CLAMP.replace("{ n - 1 }", "{ n }");
    p.refuses(&format!("{broken}{main}"), &["main.dk", "--run", "main"], &["E379", "the `post`", "false when i = "]);
    // a check that builds nothing proves too
    p.refuses(&format!("{broken}{main}"), &["main.dk"], &["E379"]);
}

/// Each accepted function is then run on edge values that satisfy its `pre`: a panic would be a proof of something false.
#[test]
fn what_is_accepted_does_not_panic() {
    let p = Program::new("edges");
    let source = "@verified
mix :: fn(a: i32, f: bool) -> i32
pre a >= 0 && a < 100
post result >= 0
{
    x := a
    if f { x += 1 } else { assert(a < 100, \"small\") }
    y := x * 2
    z := y / 2
    return z.to(i64).to(i32)
}
@verified
mean :: fn(a: u32, b: u32) -> u32 pre a <= b post result >= a && result <= b = a + (b - a) / 2
@verified
quotient :: fn(a: i32, b: i32) -> i32 pre b > 0 = a / b
@verified
shifted :: fn(a: u8, by: u8) -> u8 pre by < 8 = a >> by
main :: fn() {
    println(f\"{mix(0, true)} {mix(99, true)} {mix(99, false)}\")
    println(f\"{mean(0, 4294967295)} {mean(4294967295, 4294967295)}\")
    println(f\"{quotient(-2147483648, 1)} {quotient(2147483647, 2147483647)} {shifted(255, 7)}\")
}";
    let run = p.accepts(source, &["main.dk", "--run", "main"]);
    assert!(run.starts_with("1 100 99\n2147483647 4294967295\n-2147483648 1 1\n"), "{run}");
}

#[test]
fn what_cannot_be_proved_is_refused() {
    let p = Program::new("refused");
    let cases: [(&str, &[&str]); 7] = [
        ("@verified\nf :: fn(a: u32, b: u32) -> u32 = (a + b) / 2", &["E379", "integer overflow"]),
        ("@verified\nf :: fn(a: u32, b: u32) -> u32 = a / b", &["E379", "division by zero"]),
        ("use std.core.assert.{ assume }\n@verified\nf :: fn(a: u32, b: u32) -> u32 { unsafe { assume(a < b) }\n return a }", &["E379", "assertion"]),
        ("@verified\nf :: fn(a: u32, b: u32) -> u32 pre a > 5 pre a < 5 post result == 7 = a", &["E381"]),
        ("@verified\nf :: fn(a: u32, b: u32) -> u32 { i: u32 = 0\n while i < a { i += 1 }\n return i }", &["E380"]),
        ("g :: fn(a: u32) -> u32 = a\n@verified\nf :: fn(a: u32, b: u32) -> u32 = g(a)", &["E380", "call"]),
        // an inlined callee's `pre` is the caller's to prove
        (
            "@inline(.always)\ng :: fn(a: u32) -> u32 pre a > 0 = a - 1\n@verified\nf :: fn(a: u32, b: u32) -> u32 = g(a)",
            &["E379", "pre"],
        ),
    ];
    for (function, wanted) in cases {
        p.refuses(&format!("{function}\nmain :: fn() {{ println(f\"{{f(1, 2)}}\") }}"), &["main.dk"], wanted);
    }
}

/// A release build leaves overflow checks and asserts out: they are proved all the same, and code nothing proves is as it was.
#[test]
fn a_release_build_proves_as_much_and_does_the_same() {
    let p = Program::new("release");
    let main = "main :: fn() { println(f\"{f(1, 2)}\") }";
    for function in [
        "@verified\nf :: fn(a: u32, b: u32) -> u32 = (a + b) / 2",
        "@verified\nf :: fn(a: u32, b: u32) -> u32 { assert(a < b)\n return a }",
    ] {
        p.refuses(&format!("{function}\n{main}"), &["main.dk", "--release", "-o", "out"], &["E379"]);
    }
    let unproved = "@verified
half :: fn(a: u32) -> u32 = a / 2
main :: fn() {
    x: u32 = 4294967295
    y := x + 2
    z: i32 = 2147483647
    assert(y == 7, \"left out of a release build\")
    debugAssert(false, \"so is this\")
    println(f\"{half(10)} {y} {z + 1}\")
}";
    p.accepts(unproved, &["main.dk", "--release", "-o", "out"]);
    let out = Command::new(p.dir.join("out")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "5 1 -2147483648\n");
}

#[test]
fn a_function_nothing_calls_is_proved_only_when_asked() {
    let p = Program::new("unused");
    std::fs::create_dir_all(p.dir.join("src")).unwrap();
    let source = "use std.io.{ println }\n@verified\nunused :: fn(a: u32) -> u32 = a + 1\nmain :: fn() { println(\"ran\") }\n";
    std::fs::write(p.dir.join("src/main.dk"), source).unwrap();
    let dark = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(&p.dir).args(args).output().unwrap();
    let init = dark(&["init"]);
    assert!(init.status.success(), "{}", String::from_utf8_lossy(&init.stderr));
    std::fs::write(p.dir.join("src/main.dk"), source).unwrap();
    for (args, proved) in [
        (&["check"][..], false),
        (&["build"], false),
        (&["check", "--verify-unused"], true),
        (&["build", "--verify-unused"], true),
        (&["build", "--verify-unused", "--verify", "off"], false),
    ] {
        let out = dark(args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(!out.status.success(), proved, "{args:?}\n{err}");
        assert_eq!(err.contains("E379"), proved, "{args:?}\n{err}");
    }
}
