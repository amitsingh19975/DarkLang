//! `.name(...)` where the expected type has no such variant is its static function; and an argument bounded to a few
//! types says which when it gets another.

use std::process::Command;

fn dark(name: &str, source: &str, args: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("dark-implicit-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib]).args(args).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const STATICS: &str = r#"use std.io.{ println }
use std.collections.{ Vec }

P :: struct { n: i64 }
extend P {
    new :: fn() -> Self = .{ n = 7 }
    at :: fn(n: i64) -> Self = .{ n }
}
E :: enum { a, b(i64) }
extend E { make :: fn(n: i64) -> Self = .b(n + 1) }

take :: fn(p: P) -> i64 = p.n

main :: fn() {
    a: String = .new()
    a.pushChar('h')
    p: P = .new()
    q: P = .at(3)
    v: Vec(i64) = .new()
    v.push(5)
    e: E = .make(1)
    f: E = .b(9)
    m := match e { .a => 0, .b(n) => n }
    k := match f { .a => 0, .b(n) => n }
    println(f"{a} {p.n} {q.n} {take(.new())} {take(.at(4))} {v.len()} {m} {k}")
}
"#;

#[test]
fn an_implicit_member_call_is_a_variant_or_a_static_function_of_the_expected_type() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark("statics", STATICS, &["--run", "main", mode]);
        assert!(said.starts_with("h 7 3 7 4 1 2 9\n"), "{mode}: {said}");
    }
}

#[test]
fn an_argument_bounded_to_a_few_types_says_which() {
    let source = "take :: fn(v: $T where T == str || T == char) {}\nmain :: fn() {\n    take(3)\n}\n";
    let said = dark("bounded", source, &["--check"]);
    assert!(said.contains("`v` of `take` takes `str` or `char`: write `\"3\"` or `'3'`"), "{said}");
}
