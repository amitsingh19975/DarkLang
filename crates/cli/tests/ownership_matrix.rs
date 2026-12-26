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
    "(maybe(yes) ?? kept)",
    "(match maybe(yes) { .some(v) => v, .none => kept })",
    "(match maybe(yes) { .some(_) => kept, .none => make() })",
    "(if yes { maybe(yes) ?? kept } else { kept })",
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
                    // a use that keeps a value which may be `kept` moves it
                    let moves = form.contains("kept") && matches!(*used, "take(@)" | "x := @; borrow(x)" | "_ = @" | "@");
                    let after = if moves { "" } else { "borrow(kept)" };
                    source += &format!("u{n} :: fn(yes: bool) {{\n    on := true\n    kept := make()\n    {body}\n    {after}\n}}\n");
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

#[test]
fn a_function_value_takes_what_its_type_says() {
    let source = r#"use std.io.{ println }
make :: fn() -> String {
    s := String.new()
    s.pushStr("made")
    return s
}
take :: fn(s: move String) {}
read :: fn(s: String) {}
apply :: fn(f: fn(move String)) {
    f(make())
}
lend :: fn(f: fn(String)) {
    f(make())
    s := make()
    f(s)
    println(s.view())
}
main :: fn() {
    apply(take)
    lend(read)
    g: fn(move String) = take
    s := make()
    g(move s)
    h := fn(x: move String) {}
    h(make())
    apply(fn(x) {})
    lend({ |x| assert(x.len() == 4) })
}
"#;
    for jit in ["--no-jit", "--jit-eager"] {
        let said = run("function_values", source, jit);
        assert!(said.starts_with("made\nmade\n"), "{jit}: {said}");
    }
}

/// A pattern borrows what it matches until a binding is consumed, and only a value that owns it can be.
#[test]
fn a_pattern_borrows_what_it_matches() {
    let source = r#"use std.io.{ println }
make :: fn() -> String {
    s := String.new()
    s.pushStr("alive")
    return s
}
O :: fn() -> Option(String) = .some(make())
W :: struct { o: Option(String) }
look :: fn(o: Option(String)) {
    if o is .some(v) { println(v.view()) }
    match o { .some(v) => println(v.view()), .none => {} }
}

main :: fn() {
    o := O()
    match o { .some(v) => println(v.view()), .none => {} }
    match o { .some(v) => println(v.view()), .none => {} }
    if o is .some(v) { println(v.view()) }
    if o is .some(v) { println(v.view()) }
    w := W.{ o = O() }
    match w.o { .some(v) => println(v.view()), .none => {} }
    match w.o { .some(v) => println(v.view()), .none => {} }
    look(o)
    look(o)
    f := fn() { if o is .some(v) { println(v.view()) } }
    f()
    f()
}
"#;
    for jit in ["--no-jit", "--jit-eager"] {
        let out = run("pattern-borrows", source, jit);
        assert_eq!(out.lines().filter(|&l| l == "alive").count(), 12, "{jit}:\n{out}");
    }
}

/// A global is never moved from, whether named or bound by a pattern.
#[test]
fn a_global_is_not_moved_from() {
    let source = r#"use std.io.{ println }
G: Option(String) = .none
S: Option(String) = .none
eat :: fn(s: move String) {}
eatAll :: fn(s: move Option(String)) {}
main :: fn() {
    if G is .some(v) { eat(move v) }
    eatAll(move S)
}
"#;
    let dir = std::env::temp_dir().join(format!("dark-matrix-{}-global-move", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib, "--check"]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("cannot move out of global `S`"), "{said}");
    assert!(said.contains("cannot move out of what is part of a value that keeps it"), "{said}");
}

/// What a global owns is dropped when another value replaces it, and once `main` has returned.
#[test]
fn a_global_is_dropped_when_replaced_and_at_the_end() {
    let source = r#"use std.io.{ println }
G: Option(String) = .none
make :: fn() -> String {
    s := String.new()
    s.pushStr("alive")
    return s
}
main :: fn() {
    G = .some(make())
    for _ in 0..3 { G = .some(make()) }
    if G is .some(v) { println(v.view()) }
}
"#;
    for jit in ["--no-jit", "--jit-eager"] {
        let out = run("global-dropped", source, jit);
        assert_eq!(out.lines().filter(|&l| l == "alive").count(), 1, "{jit}:\n{out}");
    }
}

/// A closure that moves a capture has it once: it is not called again, nor given where it could be.
#[test]
fn a_closure_that_moves_a_capture_is_called_once() {
    let source = r#"use std.io.{ println }
eat :: fn(s: move String) {}
keep :: fn(f: move fn()) { f(); f() }
main :: fn() {
    o := String.new()
    f := fn() { eat(move o) }
    for _ in 0..2 { f() }
    p := String.new()
    keep(fn() { eat(move p) })
}
"#;
    let dir = std::env::temp_dir().join(format!("dark-matrix-{}-closure-once", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib, "--check"]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("moves a captured value and can only be called once"), "{said}");
    assert!(said.contains("requires a `fn.once`"), "{said}");
}
