//! Every way of making a value, in every place a value is used, is freed once: no leak, no double free.

use std::process::Command;

const PRELUDE: &str = r#"use.syntax std.core.syntax
use std.core.syntax.{ Code }
use std.io.{ println }
make :: fn() -> String {
    s := String.new()
    s.pushStr("made")
    return s
}
maybe :: fn(yes: bool) -> Option(String) {
    if yes { return .some(make()) }
    return .none
}
B :: struct { s: String }
boxed :: fn() -> B = B.{ s = make() }
mId :: fn(a: Code) -> Code { return #code { #insert(a) } }
borrow :: fn(s: in String) {}
view :: fn(s: str) {}
take :: fn(s: move String) {}
pair :: fn(a: in String, b: in String) {}
"#;

const FORMS: &[&str] = &[
    "make()",
    "boxed().s",
    "(if yes { make() } else { make() })",
    "(if yes { make() } else { kept })",
    "(if yes { kept } else { make() })",
    "(if yes { if yes { make() } else { kept } } else { kept })",
    "(if !yes { kept } else if yes { { make() } } else { kept })",
    "(maybe(yes) ?? make())",
    "(maybe(!yes) ?? make())",
    "(match maybe(yes) { .some(v) => v, .none => make() })",
    "mId(make())",
    "make().clone()",
    "B.{ s = make() }.s",
];

const USES: &[&str] = &[
    "borrow(@)",
    "view(@)",
    "view(@.view())",
    "take(@)",
    "assert(@ == kept)",
    "assert(@ == @)",
    "n := @.len(); assert(n == 4)",
    "println(f\"{@}\")",
    "_ = @",
    "@",
    "x := @; borrow(x)",
    "pair(@, @)",
    "if @.len() == 4 { borrow(@) }",
    "b := on && @ == kept; assert(b)",
    "b := !on && @ == kept; assert(!b)",
    "b := !on || @ == kept; assert(b)",
    "if !on { borrow(@) } else { borrow(@) }",
    "for _ in 0..3 { borrow(@) }",
    "i := 0; while i < 3 && @.len() == 4 { i += 1 }",
    "for _ in 0..3 { if @.len() == 4 { break }; borrow(@) }",
    "assert(@.len() == 4, \"len\")",
];

fn run(name: &str, source: &str, jit: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-matrix-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--fail-on-leaks", jit])
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(out.status.success(), "{name} {jit}:\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn every_value_in_every_use_is_freed_once() {
    // one program per form: each use in a function of its own
    std::thread::scope(|scope| {
        for (at, form) in FORMS.iter().enumerate() {
            scope.spawn(move || {
                let mut source = PRELUDE.to_owned();
                let mut calls = String::new();
                for (n, used) in USES.iter().enumerate() {
                    let body = used.replace('@', form);
                    source += &format!("u{n} :: fn(yes: bool) {{\n    on := true\n    kept := make()\n    {body}\n    borrow(kept)\n}}\n");
                    calls += &format!("    u{n}(true)\n    u{n}(false)\n");
                }
                source += &format!("main :: fn() {{\n{calls}}}\n");
                for jit in ["--no-jit", "--jit-eager"] {
                    run(&format!("form{at}"), &source, jit);
                }
            });
        }
    });
}

#[test]
fn a_temporary_is_made_where_it_is_written() {
    let source = r#"use std.io.{ println }
first :: fn() -> i32 {
    println("first")
    return 1
}
second :: fn() -> String {
    println("second")
    s := String.new()
    s.pushStr("x")
    return s
}
third :: fn() -> i32 {
    println("third")
    return 3
}
all :: fn(a: i32, b: in String, c: i32) {}
main :: fn() {
    all(first(), second(), third())
    all(third(), second().clone(), first())
}
"#;
    let out = run("order", source, "--no-jit");
    let lines: Vec<&str> = out.lines().filter(|l| l.chars().all(|c| c.is_ascii_alphabetic())).collect();
    assert_eq!(lines, ["first", "second", "third", "third", "second", "first"]);
}
