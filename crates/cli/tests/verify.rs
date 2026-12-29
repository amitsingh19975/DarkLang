//! Contracts: what is proved, what is refused, and that neither changes what a program does.

use std::path::PathBuf;
use std::process::{Command, Output};

const HEAD: &str = "use std.io.{ println }\n";

const CLAMP: &str = "clampIndex :: fn(i: usize, n: usize) -> usize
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
        Command::new(env!("CARGO_BIN_EXE_dark"))
            .current_dir(&self.dir)
            .env("DARK_CACHE_DIR", self.dir.join(".cache"))
            .args(args)
            .output()
            .unwrap()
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
    let source = "mix :: fn(a: i32, f: bool) -> i32
pre a >= 0 && a < 100
post result >= 0
{
    x := a
    if f { x += 1 } else { assert(a < 100, \"small\") }
    y := x * 2
    z := y / 2
    return z.to(i64).to(i32)
}
mean :: fn(a: u32, b: u32) -> u32 pre a <= b post result >= a && result <= b = a + (b - a) / 2
quotient :: fn(a: i32, b: i32) -> i32 pre b > 0 = a / b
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
    let cases: [(&str, &[&str]); 6] = [
        ("f :: fn(a: u32, b: u32) -> u32 pre true = (a + b) / 2", &["E379", "integer overflow"]),
        ("f :: fn(a: u32, b: u32) -> u32 pre true = a / b", &["E379", "division by zero"]),
        ("f :: fn(a: u32, b: u32) -> u32 pre a > 5 pre a < 5 post result == 7 = a", &["E381"]),
        ("f :: fn(a: u32, b: u32) -> u32 pre true { i: u32 = 0\n for { if i >= a { break }\n i += 1 }\n return i }", &["E380", "neither"]),
        ("f :: fn(a: u32, b: u32) -> u32 pre true { x: f32 = 1.0\n y := x + x\n return a }", &["E380"]),
        // an inlined callee's `pre` is the caller's to prove
        (
            "@inline(.always)\ng :: fn(a: u32) -> u32 pre a > 0 = a - 1\nf :: fn(a: u32, b: u32) -> u32 pre true = g(a)",
            &["E379", "pre"],
        ),
    ];
    for (function, wanted) in cases {
        p.refuses(&format!("{function}\nmain :: fn() {{ println(f\"{{f(1, 2)}}\") }}"), &["main.dk"], wanted);
    }
    // `assume` is an `assert` where safety checks are on; off, nothing checks it, so it has to be shown
    let assumed = "use std.core.assert.{ assume }\nf :: fn(a: u32, b: u32) -> u32 pre true { unsafe { assume(a < b) }\n return a }\nmain :: fn() { println(f\"{f(1, 2)}\") }";
    let warned = p.dark(assumed, &["main.dk"]);
    let err = String::from_utf8_lossy(&warned.stderr);
    assert!(warned.status.success() && err.contains("warning[E390]"), "{err}");
    p.refuses(assumed, &["main.dk", "--release", "-o", "out"], &["E379", "assumed"]);
}

/// A release build leaves overflow checks and asserts out: they are proved all the same, and code nothing proves is as it was.
#[test]
fn a_release_build_proves_as_much_and_does_the_same() {
    let p = Program::new("release");
    let main = "main :: fn() { println(f\"{f(1, 2)}\") }";
    let function = "f :: fn(a: u32, b: u32) -> u32 pre true = (a + b) / 2";
    p.refuses(&format!("{function}\n{main}"), &["main.dk", "--release", "-o", "out"], &["E379"]);
    // an `assert` not shown is no failure, and the build that strips it still says so
    let function = "f :: fn(a: u32, b: u32) -> u32 pre true { c := a\n assert(c < b)\n return a }";
    let warned = p.dark(&format!("{function}\n{main}"), &["main.dk", "--release", "-o", "out"]);
    let err = String::from_utf8_lossy(&warned.stderr);
    assert!(warned.status.success() && err.contains("warning[E390]"), "{err}");
    let unproved = "half :: fn(a: u32) -> u32 pre true = a / 2
main :: fn() {
    x: u32 = 4294967295
    y := x + 2
    z: i32 = 2147483647
    assert(y == 7, \"left out of a release build\")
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
    let source = "use std.io.{ println }\nunused :: fn(a: u32) -> u32 pre true = a + 1\nmain :: fn() { println(\"ran\") }\n";
    std::fs::write(p.dir.join("src/main.dk"), source).unwrap();
    let dark = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(&p.dir).env("DARK_CACHE_DIR", p.dir.join("cache")).args(args).output().unwrap()
    };
    let init = dark(&["init"]);
    assert!(init.status.success(), "{}", String::from_utf8_lossy(&init.stderr));
    std::fs::write(p.dir.join("src/main.dk"), source).unwrap();
    for (args, proved) in [
        (&["build"][..], false),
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

/// What the solver answered for one project is not asked again by another with the same question.
#[cfg(unix)]
#[test]
fn a_proof_is_shared_between_projects() {
    let (one, two) = (Program::new("cache-one"), Program::new("cache-two"));
    let proofs = one.dir.join(".cache").join("proofs");
    // what is asked of the solver is written down; what is remembered is left as it is
    let remembered = || {
        let mut files: Vec<_> = std::fs::read_dir(&proofs)
            .map(|d| d.map(|f| f.unwrap()).map(|f| (f.file_name(), f.metadata().unwrap().modified().unwrap())).collect())
            .unwrap_or_default();
        files.sort();
        files
    };
    let check = |p: &Program, source: &str| {
        std::fs::write(p.dir.join("main.dk"), format!("{HEAD}{source}\n")).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .current_dir(&p.dir)
            .env("DARK_CACHE_DIR", one.dir.join(".cache"))
            .arg("main.dk")
            .output()
            .unwrap();
        (out.status.success(), remembered())
    };
    let main = "main :: fn() { println(f\"{clampIndex(7, 3)}\") }";
    let good = format!("{CLAMP}{main}");
    let (ok, first) = check(&one, &good);
    assert!(ok && !first.is_empty());
    assert_eq!(check(&two, &good), (true, first.clone()));
    let bad = good.replace("{ n - 1 }", "{ n }");
    // a changed function is asked about again, and refused again from what was remembered
    let (ok, once) = check(&one, &bad);
    assert!(!ok && once.len() > first.len(), "{} then {}", first.len(), once.len());
    assert_eq!(check(&two, &bad), (false, once));
}

/// `min`, `max` and `clamp` of the library are followed, signed and unsigned.
#[test]
fn library_bounds_are_followed() {
    let p = Program::new("bounds");
    let source = "low :: fn(a: u32, b: u32) -> u32 post result <= a && result <= b = a.min(b)
high :: fn(a: i32, b: i32) -> i32 post result >= a && result >= b = a.max(b)
within :: fn(a: i32) -> i32 post result >= -5 && result <= 5 = a.clamp(-5, 5)
main :: fn() { println(f\"{low(7, 3)} {high(-7, 3)} {within(-9)}\") }";
    let out = p.accepts(source, &["main.dk", "--run", "main"]);
    assert!(out.starts_with("3 3 -5"), "{out}");
    p.refuses(&source.replace("result <= a && result <= b", "result < a"), &["main.dk"], &["E379"]);
    p.refuses(&source.replace("result <= 5 =", "result < 5 ="), &["main.dk"], &["E379"]);
}

/// A `post` that was proved leaves no check in the program, here one the optimizer alone keeps.
#[test]
fn a_proved_post_costs_nothing() {
    let p = Program::new("free");
    let source = "@export pick :: fn(i: usize, n: usize) -> usize
post n == 0 || result < n
= if i < n { i } else if n == 0 { 0 } else { n - 1 }
main :: fn() { println(f\"{pick(7, 3)}\") }";
    let checked = |source: &str, verify: &str| {
        p.accepts(source, &["main.dk", verify, "--release", "--emit-llvm", "out.ll", "-o", "out"]);
        let ir = std::fs::read_to_string(p.dir.join("out.ll")).unwrap();
        let body = ir.split("@pick(").nth(1).and_then(|rest| rest.split("\n}").next()).expect("`pick` is exported");
        body.contains("dark_panic")
    };
    assert!(!checked(source, "--verify=contracts"));
    assert!(checked(source, "--verify=off"));
}

/// A check the build leaves out is written and then taken out whole: its condition, which may do anything, never runs.
#[test]
fn a_left_out_assert_does_not_run_its_condition() {
    let p = Program::new("stripped");
    let source = "noisy :: fn(x: i32) -> bool {
    println(\"ran\")
    return x > 0
}
main :: fn() {
    assert(noisy(1))
    assert(noisy(2), \"with a message\")
    println(\"done\")
}";
    assert_eq!(p.accepts(source, &["main.dk", "--run", "main"]).lines().take(3).collect::<Vec<_>>(), ["ran", "ran", "done"]);
    assert_eq!(p.accepts(source, &["main.dk", "--release", "--run", "main"]).lines().next(), Some("done"));
}

/// A macro marked as a check is told when this build leaves it out.
#[test]
fn a_marked_macro_knows_it_is_stripped() {
    let p = Program::new("marked-macro");
    let source = "use std.core.compiler.{ isStripped }
use std.core.syntax.{ Code }
@semantics(check(safety))
note :: fn(c: Code) -> Code {
    #if isStripped() { return #code { assert(#insert(c)) } }
    return #code {
        println(\"checked\")
        assert(#insert(c))
    }
}
main :: fn() {
    note(true)
    println(\"done\")
}";
    assert!(p.accepts(source, &["main.dk", "--run", "main"]).starts_with("checked\ndone"));
    assert!(p.accepts(source, &["main.dk", "--release", "--run", "main"]).starts_with("done"));
    p.refuses(&source.replace("@semantics(check(safety))\n", ""), &["main.dk"], &["E383"]);
}

/// An `assert` before anything else, of parameters alone, counts as a `pre`: the body is proved with it.
#[test]
fn a_leading_assert_is_taken_as_given() {
    let p = Program::new("lifted");
    let main = "main :: fn() { println(f\"{f(1, 2)}\") }";
    let given = "f :: fn(a: u32, b: u32) -> u32 pre true {\n    assert(a < b)\n    assert(a > 0, \"no zero\")\n    return b - a\n}";
    for args in [&["main.dk", "--run", "main"][..], &["main.dk", "--release", "--run", "main"]] {
        assert!(p.accepts(&format!("{given}\n{main}"), args).starts_with('1'), "{args:?}");
    }
    // after another statement it is no `pre`: one not shown warns and stays
    let late = "f :: fn(a: u32, b: u32) -> u32 pre true {\n    c := a\n    assert(c < b)\n    return b - c\n}";
    let warned = p.dark(&format!("{late}\n{main}"), &["main.dk", "-o", "out"]);
    let err = String::from_utf8_lossy(&warned.stderr);
    assert!(warned.status.success() && err.contains("warning[E390]"), "{err}");
    // and what its condition computes is still proved
    let overflows = "f :: fn(a: u32, b: u32) -> u32 pre true {\n    assert(a + 1 < b)\n    return b\n}";
    p.refuses(&format!("{overflows}\n{main}"), &["main.dk"], &["E379", "overflow"]);
}

/// A proved caller has a leading `assert` to prove, as it has a `pre`; where a build leaves the assert out, a `post`
/// that rests on it is still checked.
#[test]
fn a_leading_assert_is_the_callers_to_prove() {
    let p = Program::new("lifted-caller");
    let callee = "@inline\nf :: fn(a: u32, b: u32) -> u32\npost result <= b\n{\n    assert(a < b)\n    return b - a\n}";
    let caller = "g :: fn() -> u32 pre true = f(3, 1)\nmain :: fn() { println(f\"{g()}\") }";
    p.refuses(&format!("{callee}\n{caller}"), &["main.dk"], &["E379", "leading `assert`"]);
    // nothing proves this caller: the release build has no assert, so the `post` has to catch it
    let unproved = format!("{callee}\nmain :: fn() {{ println(f\"{{f(3, 1)}}\") }}");
    let out = p.dark(&unproved, &["main.dk", "--release", "--run", "main"]);
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
}

/// A `#[test]` function is neither proved nor assumed from: its asserts are checked as it runs.
#[test]
fn a_test_is_not_proved() {
    let p = Program::new("tests-skipped");
    let source = "#[test]\nwraps :: fn() pre true {\n    x: u32 = 4294967295\n    assert(x + 1 == 0)\n}\nmain :: fn() { println(\"ran\") }";
    for args in [&["main.dk", "--run", "main"][..], &["main.dk", "--verify", "all", "--run", "main"]] {
        let out = p.dark(source, args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("E379") && !err.contains("E380"), "{args:?}\n{err}");
    }
}

/// A proved check is gone from a build that keeps checks, one the optimizer can't see through itself included (no square
/// is 3 modulo 7); a leading assert, taken as given by the proof, stays.
#[test]
fn a_proved_check_is_deleted() {
    let p = Program::new("deleted");
    let source = "@export f :: fn(a: u8, b: u8) -> u8 pre true {
    assert(a < b)
    x := (b - a) % 7
    assert((x * x) % 7 != 3, \"not a square\")
    return x
}
main :: fn() { println(f\"{f(1, 9)}\") }";
    let panics = |verify: &str| {
        p.accepts(source, &["main.dk", verify, "--emit-llvm", "out.ll"]);
        let ir = std::fs::read_to_string(p.dir.join("out.ll")).unwrap();
        let body = ir.split("@f(").nth(1).and_then(|rest| rest.split("\n}").next()).expect("`f` is exported");
        body.matches("call void @__internal_dark_panic").count()
    };
    assert_eq!(panics("--verify=contracts"), 1);
    assert!(panics("--verify=off") > 1);
}

/// Functions are proved side by side and reported in their order, and a question the solver gave up on is not asked again:
/// the answer is remembered with the others.
#[test]
fn a_give_up_is_remembered() {
    let p = Program::new("gave-up");
    let source = "hard :: fn(a: u32, b: u32) -> u32 pre true {
    assert(a < b)
    x := b - a
    assert((((a *% b) *% x) ^ a) == ((a *% (b *% x)) ^ a), \"in either order\")
    return x
}
first :: fn(a: u32) -> u32 pre true = a + 1
second :: fn(a: u32) -> u32 pre true = a - 1
main :: fn() { println(f\"{hard(1, 9)} {first(1)} {second(1)}\") }";
    let refused = || {
        let out = p.dark(source, &["main.dk", "--emit-llvm", "out.ll"]);
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let first = refused();
    let at = |what: &str| first.find(what).unwrap_or_else(|| panic!("no `{what}`:\n{first}"));
    assert!(at("could not decide") < at("4294967295"), "{first}");
    assert!(at("4294967295") < at("a = 0"), "{first}");
    let proofs = std::fs::read_dir(p.dir.join(".cache/proofs")).unwrap();
    assert!(proofs.map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap()).any(|held| held.contains("\0unknown\n")));
    assert_eq!(refused(), first);
}

/// A `@caller` function is spliced into its caller by the front end: its `pre` is still the caller's to prove, not to
/// assume, and its `post` and `old` are about what it gives back.
#[test]
fn a_spliced_callee_keeps_its_clauses() {
    let p = Program::new("spliced");
    let owed = "@inline
g :: fn(a: u32, @caller ret: Return($R)) -> u32
pre a > 0
= a - 1
f :: fn(a: u32) -> u32 pre true = g(a)
main :: fn() { println(f\"{f(8)}\") }";
    p.refuses(owed, &["main.dk", "--run", "main"], &["the callee's `pre`"]);
    let own = "@inline
g :: fn(a: u32, @caller ret: Return($R)) -> u32
post result == old(a) + 1
= a + 1
f :: fn(a: u32) -> u32 {
    x := g(a)
    y := g(x)
    return y + 100
}
main :: fn() { println(f\"{f(3)}\") }";
    assert!(p.accepts(own, &["main.dk", "--run", "main"]).starts_with("105"));
}

/// A call of anything but an operator or an `@inline` function is known by its contract: the `pre` and the leading
/// asserts are the caller's to prove, what comes back is anything, and the `post` holds, the callee proved or not.
#[test]
fn a_call_is_proved_from_the_contract() {
    let p = Program::new("calls");
    let main = "main :: fn() { println(f\"{f(8)}\") }";
    let good = "small :: fn(n: u32) -> bool
post result == (n < 10)
= n < 10
show :: fn(n: u32) = println(f\"{n}\")
say :: fn(n: u32)
pre n < 10
= show(n)
dbl :: fn(n: u32) -> u32
pre n < 100
post result == n * 2
= n * 2
pos :: fn(n: u32) -> u32
pre n > 0
post result == old(n) - 1
= n - 1
f :: fn(a: u32) -> u32 pre true {
    if small(a) && a > 1 {
        say(a)
        return dbl(dbl(pos(pos(a))))
    }
    return 0
}";
    p.accepts(&format!("{good}\n{main}"), &["main.dk", "--emit-llvm", "out.ll"]);
    let ir = std::fs::read_to_string(p.dir.join("out.ll")).unwrap();
    assert!(!ir.contains("$pre") && !ir.contains("$post"), "a contract function was left in");
    assert!(p.accepts(&format!("{good}\n{main}"), &["main.dk", "--run", "main"]).starts_with("8\n24\n"));
    let refused = |source: &str, wanted: &[&str]| p.refuses(&format!("{source}\n{main}"), &["main.dk"], wanted);
    // the body is not looked at: without a `post`, anything comes back
    refused("half :: fn(n: u32) -> u32 = n / 2\nf :: fn(a: u32) -> u32 pre true = a - half(a)", &["E379", "overflow"]);
    refused(&good.replace("small(a) && a > 1", "a > 1"), &["E379", "the callee's `pre`"]);
    refused("h :: fn(n: u32) -> u32 pre true {\n    assert(n < 10)\n    return n\n}\nf :: fn(a: u32) -> u32 pre true = h(a)", &[
        "E379",
        "leading `assert`",
    ]);
    refused("f :: fn(a: u32) -> u32 pre true = if a == 0 { 0 } else { f(a - 1) }", &["E380", "recursion"]);
    refused(
        "g :: fn(a: u32) -> u32 = f(a)\nf :: fn(a: u32) -> u32 pre true = if a == 0 { 0 } else { g(0) }",
        &["E380", "recursion"],
    );
}

/// A call that is lent a variable leaves it unknown but for what the `post` says, with `old` read from before the call.
#[test]
fn a_lent_variable_is_known_by_the_post() {
    let p = Program::new("lent");
    let bump = "bump :: fn(inout n: u32)\npre n < 100\npost n == old(n) + 1\n{ n = n + 1 }\n";
    let main = "main :: fn() { println(f\"{f(1)}\") }";
    let twice = format!("{bump}f :: fn(a: u32) -> u32\npre a < 50\npost result == a + 2\n{{ x := a\n bump(&x)\n bump(&x)\n return x }}\n{main}");
    assert!(p.accepts(&twice, &["main.dk", "--run", "main"]).starts_with("3\n"));
    p.refuses(&twice.replace("pre a < 50\n", ""), &["main.dk"], &["E379", "the callee's `pre`"]);
    let silent = format!("set :: fn(inout n: u32) {{ n = 7 }}\nf :: fn(a: u32) -> u32\npost result == a\n{{ x := a\n set(&x)\n return x }}\n{main}");
    p.refuses(&silent, &["main.dk"], &["E379", "the `post`"]);
}

/// A declaration with no body: its `pre` is the caller's to prove, its `post` is taken on trust, and the report says so.
#[test]
fn a_declaration_with_no_body_is_trusted_and_reported() {
    let p = Program::new("trusted");
    let source = "libc :: @library(\"c\")\n@import(libc)\nabs :: fn(x: i32) -> i32\npre x > -1000 && x < 1000\npost result >= 0 && result < 1000\n\nf :: fn() -> i32\npost result >= 0\n= unsafe { abs(-3) }\nmain :: fn() { println(f\"{f()}\") }";
    assert!(p.accepts(source, &["main.dk", "--run", "main"]).starts_with("3\n"));
    let report = p.dark(source, &["main.dk", "--verify-report"]);
    let report = String::from_utf8_lossy(&report.stderr);
    assert!(report.contains("trusted: `abs` is relied on by `f` for its `post`"), "{report}");
    p.refuses(&source.replace("abs(-3)", "abs(-3000)"), &["main.dk"], &["E379", "the declared `pre`"]);
    p.refuses(&source.replace("post result >= 0\n= unsafe", "post result > 0\n= unsafe"), &["main.dk"], &["E379", "the `post`"]);
}

#[test]
fn recursion_ends_by_its_measure() {
    let p = Program::new("recursion");
    let main = "main :: fn() { println(f\"{f(5)}\") }";
    let down = "f :: fn(a: u32) -> u32\npre a < 1000\ndecreases a\n= if a == 0 { 0 } else { g(a - 1) }\ng :: fn(n: u32) -> u32\npre n < 1000\ndecreases n\n= if n == 0 { 1 } else { f(n - 1) }";
    p.accepts(&format!("{down}\n{main}"), &["main.dk", "--run", "main"]);
    p.refuses(&format!("{}\n{main}", down.replace("f(n - 1)", "f(n)")), &["main.dk"], &["E379", "brings `decreases` down"]);
    let up = "up :: fn(i: u32) -> u32\npre i <= 5\nincreases i\n= if i == 5 { i } else { up(i + 1) }\nf :: fn(a: u32) -> u32 pre true = up(0)";
    assert!(p.accepts(&format!("{up}\n{main}"), &["main.dk", "--run", "main"]).starts_with("5\n"));
    p.refuses(&format!("{}\n{main}", up.replace("up(i + 1)", "up(i)")), &["main.dk"], &["E379", "takes `increases` up"]);
    p.refuses(&format!("f :: fn(a: i32) -> i32\ndecreases a\n= a\n{main}"), &["main.dk"], &["E384"]);
}

/// Loops that are proved as written, each then run; and the same loops with one thing wrong.
#[test]
fn a_loop_is_proved_from_its_header() {
    let p = Program::new("loops");
    let main = "main :: fn() { println(f\"{f(9)}\") }";
    let f = |post: &str, body: &str| format!("f :: fn(n: u32) -> u32\npre n < 100\n{post}\n{{\n{body}\n}}\n{main}");
    // nothing written but the condition: the counter's limit and way are read off it
    for (post, body, said) in [
        ("post result == n", "i: u32 = 0\n while i < n { i += 1 }\n return i", "9"),
        ("post result == 0", "i := n\n while i > 0 { i -= 1 }\n return i", "0"),
        ("post result == n", "i: u32 = 0\n while i != n { i += 1 }\n return i", "9"),
        ("post result >= n", "i: u32 = 0\n while i < n { i += 2 }\n return i", "10"),
        ("post result == n", "s: u32 = 0\n for k in 0..n\n invariant s == k\n { s += 1 }\n return s", "9"),
        ("post result == n", "i: u32 = 0\n for\n invariant i <= n\n increases i\n { if i >= n { break }\n i += 1 }\n return i", "9"),
        ("post result <= n", "i := n\n while i > 0\n invariant i <= n\n decreases i\n { if i == 3 { break }\n i -= 1 }\n return i", "3"),
    ] {
        let run = p.accepts(&f(post, body), &["main.dk", "--run", "main"]);
        assert!(run.starts_with(&format!("{said}\n")), "{body}\n{run}");
    }
    let refused = |post: &str, body: &str, wanted: &[&str]| p.refuses(&f(post, body), &["main.dk"], wanted);
    // what the loop writes is not what it was before it, straight or through a call
    refused("post result == 0", "x: u32 = 0\n for k in 0..n { x = 1 }\n return x", &["E379", "the `post`"]);
    refused("post result == n", "i: u32 = 0\n while i < n { i += 2 }\n return i", &["E379", "the `post`"]);
    refused("post result == n", "i: u32 = 50\n while i < n { i += 1 }\n return i", &["E379", "the `post`"]);
    refused("post result == n", "i: u32 = 0\n while i < n { if i == 3 { break }\n i += 1 }\n return i", &["E379", "the `post`"]);
    refused("", "i: u32 = 0\n while i < n { i = i +% 0 }\n return i", &["E379", "takes its counter up"]);
    refused("", "i: u32 = 0\n while i < n\n invariant i < n\n { i += 1 }\n return i", &["E379", "holds on entry", "holds again"]);
    refused("", "i: u32 = 0\n for { if i >= n { break }\n i += 1 }\n return i", &["E380", "neither"]);
    // unproved, a loop's clauses are checks like any other
    let unproved = f("", "i: u32 = 0\n while i < n\n invariant i < 4\n { i += 1 }\n return i");
    let out = p.dark(&unproved, &["main.dk", "--verify=off", "--run", "main"]);
    assert!(!out.status.success(), "the invariant was not checked");
}

#[test]
fn a_contract_is_read_across_modules() {
    let p = Program::new("modules");
    std::fs::create_dir_all(p.dir.join("src/util")).unwrap();
    let main = "use std.io.{ println }\nuse .util.math.{ half }\nf :: fn(a: u32) -> u32 pre true = a - half(a)\nmain :: fn() { println(f\"{f(9)}\") }\n";
    std::fs::write(p.dir.join("src/main.dk"), main).unwrap();
    let run = |clauses: &str| {
        std::fs::write(p.dir.join("src/util/math.dk"), format!("half :: fn(n: u32) -> u32\n{clauses}= n / 2\n")).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(&p.dir).env("DARK_CACHE_DIR", p.dir.join(".cache")).arg("run").output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let (ok, said, err) = run("post result <= n\n");
    assert!(ok && said.contains("5\n"), "{said}\n{err}");
    let (ok, _, err) = run("");
    assert!(!ok && err.contains("overflow"), "{err}");
}

#[test]
fn a_binary_search_is_proved_and_its_two_classic_bugs_are_not() {
    let p = Program::new("search");
    let source = "lowerBound :: fn(n: u32, target: u32) -> u32
post result <= n
{
    lo: u32 = 0
    hi := n
    while lo < hi
    invariant lo <= hi && hi <= n
    decreases hi - lo
    {
        mid := lo + (hi - lo) / 2
        if mid < target { lo = mid + 1 } else { hi = mid }
    }
    return lo
}
main :: fn() { println(f\"{lowerBound(100, 37)} {lowerBound(4294967295, 4294967295)}\") }";
    assert!(p.accepts(source, &["main.dk", "--run", "main"]).starts_with("37 4294967295\n"));
    p.refuses(&source.replace("lo + (hi - lo) / 2", "(lo + hi) / 2"), &["main.dk"], &["E379", "integer overflow"]);
    p.refuses(&source.replace("lo = mid + 1", "lo = mid"), &["main.dk"], &["E379", "brings `decreases` down"]);
}

/// Fields, elements and slices: what is written is read back, and what may have changed is not trusted.
#[test]
fn structs_arrays_and_slices() {
    let p = Program::new("parts");
    // (a project, so functions nothing calls can be asked for too)
    std::fs::create_dir_all(p.dir.join("src")).unwrap();
    let dark = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(&p.dir).env("DARK_CACHE_DIR", p.dir.join(".cache")).args(args).output().unwrap()
    };
    let init = dark(&["init"]);
    assert!(init.status.success(), "{}", String::from_utf8_lossy(&init.stderr));
    let check = |functions: &str| {
        let source = format!("Point :: struct {{ x: u32, y: u32 }}\nBox :: struct {{ p: Point, n: u32 }}\n{functions}\nmain :: fn() {{}}\n");
        std::fs::write(p.dir.join("src/main.dk"), source).unwrap();
        let out = dark(&["check", "--verify-unused"]);
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let proved = [
        "f :: fn(a: u32) -> u32 post result == a { p := Point.{ x = a, y = 2 }\n p.y = 3\n return p.x }",
        "f :: fn(inout b: Box) post b.p.x == 1 post b.n == old(b.n) { b.p.x = 1 }",
        "f :: fn(x: Box) -> u32 post result == x.p.y = x.p.y",
        "f :: fn() -> u32 post result == 2 { a: [3]u32 = [1, 2, 3]\n return a[1] }",
        "f :: fn(inout a: [4]u32, i: usize) pre true { if i < 4 { a[i] = 1 } }",
        "f :: fn(xs: []u32, i: usize) -> u32 pre true = if i < xs.len() { xs[i] } else { 0 }",
        "f :: fn(inout xs: []u32) pre true { for i in 0..xs.len() { xs[i] = 0 } }",
        "f :: fn(xs: []u32) -> usize post result <= xs.len() { if xs.len() < 3 { return 0 }\n t := xs[1..3]\n return t.len() }",
    ];
    // (all at once: each is proved on its own)
    let all: Vec<String> = proved.iter().enumerate().map(|(i, f)| f.replacen("f ::", &format!("f{i} ::"), 1)).collect();
    let (ok, err) = check(&all.join("\n"));
    assert!(ok, "{err}");
    let refused: [&str; 8] = [
        "f :: fn(a: u32) -> u32 post result == a { p := Point.{ x = a, y = 2 }\n p.x = 3\n return p.x }",
        "f :: fn(inout b: Box) post b.n == old(b.n) { b.n = 1 }",
        "f :: fn(xs: []u32, i: usize) -> u32 pre true = xs[i]",
        "f :: fn(inout a: [4]u32, i: usize) pre true { a[i] = 1 }",
        "f :: fn(inout a: [4]u32, i: usize) post a[0] == old(a[0]) { if i < 4 { a[i] = 1 } }",
        // an element can be anything, whatever was last written
        "f :: fn(inout xs: []u32) -> u32 post result == 1 { if xs.len() == 0 { return 1 }\n xs[0] = 1\n return xs[0] }",
        // a loop that writes a field leaves nothing known of it
        "f :: fn(a: u32) -> u32 post result == 0 { p := Point.{ x = 0, y = 0 }\n for i in 0..a { p.x = i }\n return p.x }",
        "g :: fn(inout p: Point) { p.x = 9 }\nf :: fn() -> u32 post result == 0 { p := Point.{ x = 0, y = 0 }\n g(&p)\n return p.x }",
    ];
    for function in refused {
        let (ok, err) = check(function);
        assert!(!ok && err.contains("E379"), "{function}\n{err}");
    }
}

/// A path that ends the program has nothing left to prove: `panic`, `exit`, `abort`, anything of type `never`, a loop with
/// no way out. An `assert` or `unreachable()` is left out of some builds, so only a build that keeps an `assert` relies on it.
#[test]
fn a_path_that_never_returns_has_nothing_to_prove() {
    let p = Program::new("never");
    let source = |body: &str| {
        format!(
            "use std.process.{{ exit, abort }}\nuse std.core.assert.{{ unreachable }}\nsmall :: fn(i: u32) pre i < 10 {{}}\n\
             forever :: fn() -> never {{ for {{}} }}\nf :: fn(i: u32, k: bool)\npre true\n{{\n{body}\n}}\nmain :: fn() {{ f(1, true) }}\n"
        )
    };
    for end in ["panic(\"no\")", "exit(1)", "abort()", "forever()", "for {}"] {
        let body = source(&format!("if i >= 10 {{ {end} }}\n small(i)"));
        p.accepts(&body, &["main.dk"]);
        p.accepts(&body, &["main.dk", "--release", "-o", "out"]);
    }
    p.accepts(&source("if i >= 10 || !k { panic(\"no\") }\n small(i)"), &["main.dk"]);
    p.refuses(&source("if i >= 10 && !k { panic(\"no\") }\n small(i)"), &["main.dk"], &["E379", "the callee's `pre`"]);
    for end in ["assert(false, \"no\")", "assert(false)"] {
        let body = source(&format!("if i >= 10 {{ {end} }}\n small(i)"));
        // kept, it stops the program there; stripped, the path goes on to the call
        p.accepts(&body, &["main.dk"]);
        p.refuses(&body, &["main.dk", "--release", "-o", "out"], &["warning[E390]", "E379", "the callee's `pre`"]);
        p.accepts(&source(&format!("if i < 10 {{ small(i) }} else if i < 10 {{ {end} }}")), &["main.dk"]);
    }
    let body = source("if i >= 10 { unreachable() }\n small(i)");
    p.refuses(&body, &["main.dk"], &["E379", "never reached"]);
    p.refuses(&body, &["main.dk", "--release", "-o", "out"], &["E379", "never reached"]);
}

/// `--unproven` reports the program's own `assert`s that nothing shows, as warnings or errors.
#[test]
fn an_unproven_assert_is_reported_when_asked() {
    let p = Program::new("unproven");
    // (the middle one can fail, though the condition of one of its ways is more than the solver takes on)
    let source = "f :: fn(a: u32, b: u32) {
    assert(a < b)
    assert(a % 2 == 0 || a > 1, \"odd\")
    if a < 5 { assert(a < 6) }
}
main :: fn() { f(1, 9) }";
    for args in [&["main.dk", "-o", "out"][..], &["main.dk", "--run", "main"]] {
        let warned = p.dark(source, &[args, &["--unproven", "warn"]].concat());
        let err = String::from_utf8_lossy(&warned.stderr);
        assert_eq!(err.matches("warning[E386]").count(), 2, "{args:?}\n{err}");
        let silent = p.dark(source, args);
        assert!(!String::from_utf8_lossy(&silent.stderr).contains("E386"));
    }
    p.refuses(source, &["main.dk", "--unproven", "error", "-o", "out"], &["E386"]);
    let ran = p.dark(source, &["main.dk", "--unproven", "warn", "--run", "main"]);
    assert!(!ran.status.success(), "an assert that fails was deleted");
}

/// An `assert` that is not shown stays with a warning, and what follows relies on it: the program stops there when it is false.
#[test]
fn an_assert_not_shown_stays_and_is_relied_on() {
    let p = Program::new("kept");
    // (the first assert of the body counts as `pre`, so the one under test comes after a statement)
    let source = "f :: fn(a: i32) -> i32
post result > 0
{
    b := a
    assert(b > 0, \"positive\")
    return b
}
main :: fn() { println(f\"{f(0 - 5)}\") }";
    let built = p.dark(source, &["main.dk", "-o", "out"]);
    let err = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success() && err.matches("warning[E390]").count() == 1, "{err}");
    // proved, and the assert is still there to stop it
    let ran = p.dark(source, &["main.dk", "--run", "main"]);
    assert!(!ran.status.success() && String::from_utf8_lossy(&ran.stderr).contains("positive"), "{}", String::from_utf8_lossy(&ran.stderr));
    // where the build strips it nothing is taken from it
    p.refuses(source, &["main.dk", "--release", "-o", "out"], &["warning[E390]", "E379", "the `post`"]);
    // the same from inside a helper that is followed
    let helped = source.replace("assert(b > 0, \"positive\")", "must(b)") + "\n@inline\nmust :: fn(x: i32) {\n    y := x\n    assert(y > 0, \"positive\")\n}";
    let ran = p.dark(&helped, &["main.dk", "--run", "main"]);
    let err = String::from_utf8_lossy(&ran.stderr);
    assert!(!ran.status.success() && err.contains("warning[E390]") && err.contains("positive"), "{helped}\n{err}");
    // one that is shown says nothing
    let shown = p.dark(&source.replace("b := a\n", "b: i32 = 1\n"), &["main.dk", "-o", "out"]);
    assert!(shown.status.success() && !String::from_utf8_lossy(&shown.stderr).contains("E390"));
}
