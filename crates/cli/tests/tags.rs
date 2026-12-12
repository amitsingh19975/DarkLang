//! `#[...]` marks are checked against what the tag or meta function was declared with, and `..fieldsOf(X)` with no name
//! gives a function the fields as parameters.

use std::process::Command;

fn dark(name: &str, source: &str, args: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("dark-tags-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("tags.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--lib-dir", lib]).args(args).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const MARKS: &str = r#"use std.core.meta.{ tag, Header, Change }
use std.core.schema.{ fieldsOf }

A :: struct { name: str = "", short: char = '\0', count: u32 = 0, flag: bool = false, max: ?u32 = .none, list: []str = [] }
R :: struct { verb: str, path: str }
Act :: enum { one, two }
B :: struct { act: Act = .one }

arg :: tag(..fieldsOf(A))
whole :: tag(..A)
route :: tag(R)
rename :: tag(str)
mark :: tag()
act :: tag(B)
bad :: tag(..fieldsOf(Nope))

command :: fn(t: Header(.record), ..fieldsOf(A)) -> Change from(t) {
    return .add(#code {})
}

#[command(name = "forge", count = 3)]
App :: struct {
    #[arg(short = 'v', flag = true, max = 3, list = ["a"])]
    verbose: i64,
    #[whole(name = "o"), route("get", "/x"), rename("id"), mark, act(act = .two)]
    output: i64,
}

#[arg(name = 3)]
w1 :: fn() -> i64 = 1
#[arg(flag = "yes")]
w2 :: fn() -> i64 = 1
#[route("get")]
w3 :: fn() -> i64 = 1
#[rename]
w4 :: fn() -> i64 = 1
#[mark(1)]
w5 :: fn() -> i64 = 1
#[arg("a", name = "b")]
w6 :: fn() -> i64 = 1
#[command(nme = "x")]
w7 :: fn() -> i64 = 1
#[App]
w8 :: fn() -> i64 = 1
#[act(act = .three)]
w9 :: fn() -> i64 = 1

main :: fn() -> i64 = 1
"#;

#[test]
fn a_mark_takes_what_its_tag_was_declared_with() {
    let said = dark("marks", MARKS, &["--check"]);
    // (what each wrong mark is told, in the order they are written)
    for what in [
        "`arg` takes a `str` here",
        "`arg` takes a `bool` here",
        "`route` needs `path`",
        "`rename` needs a value",
        "`mark` takes 0 argument(s)",
        "this argument of `arg` is given twice",
        "`command` takes no `nme`",
        "`App` is no tag",
        "no .three here",
    ] {
        assert!(said.contains(what), "{what}: {said}");
    }
    // and nothing is said of the marks that are right
    assert_eq!(said.matches("error[E359]").count(), 8, "{said}");
    let said = dark("unknown", "#[nothing]\nf :: fn() -> i64 = 1\nmain :: fn() -> i64 = f()\n", &["--check"]);
    assert!(said.contains("no tag is named `nothing`"), "{said}");
    let bad = "use std.core.meta.{ tag }\nuse std.core.schema.{ fieldsOf }\nbad :: tag(..fieldsOf(Nope))\n#[bad]\nf :: fn() -> i64 = 1\nmain :: fn() -> i64 = f()\n";
    let said = dark("bad", bad, &["--check"]);
    assert!(said.contains("what `bad` takes can't be worked out"), "{said}");
}

#[test]
fn an_unnamed_schema_spread_gives_parameters_by_the_fields_names() {
    let source = "use std.core.schema.{ fieldsOf }\nA :: struct { n: i64 = 1, k: i64 = 20 }\nf :: fn(x: i64, ..fieldsOf(A)) -> i64 = x + n + k\nmain :: fn() -> i64 = f(100) + f(200, k = 5)\n";
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark("spread", source, &["--run", "main", mode]);
        assert!(said.trim() == "327" || said.contains("Int(327)"), "{mode}: {said}");
    }
}
