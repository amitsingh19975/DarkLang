//! A string made only to be printed or borrowed is freed once it has been read.

use std::process::Command;

const PROGRAM: &str = r#"use std.io.{ println }
json :: use std.json
use.syntax std.core.syntax
use std.core.syntax.{ Code }

P :: struct { x: i64 }

make :: fn() -> String {
    s := String.new()
    s.pushStr("made")
    return s
}

take :: fn(s: str) {}
check :: fn(a: Code) -> Code { return #code { take(#insert(a)) } }
double :: fn(a: Code) -> Code { return #code { take(#insert(a)); take(#insert(a)) } }
ignore :: fn(a: Code) -> Code { return #code {} }
outer :: fn(a: Code) -> Code { return #code { check(#insert(a)) } }
keep :: fn(s: str) -> str = s
N :: struct { name: str }
show :: fn(n: N) { println(n.name) }

main :: fn() {
    take(make())
    println(make())
    println(make().view())
    println(f"{make()}")
    println(f"{make()} {make():>6} {make()=}")
    println(f"{make().view()}")
    println(f"{make().len()}")
    p := P.{ x = 4 }
    println(json.stringify(p))
    println(f"{json.stringify(p)}")
    println(keep(make()))
    show(N.{ name = make() })
    one := make().view() == "made"
    two := "made" != make().view()
    same := make() == make()
    assert(one && !two && same)
    // a macro's arguments are spliced into its own code, and are still the caller's to free
    assert(make().view() == "made")
    assert(make() == make(), "both made")
    assert("made" != make().view() || true)
    assert(make().len() > 1usize)
    check(make())
    outer(make())
    // a macro that reads an argument twice makes it twice, and one that drops it makes nothing
    double(make())
    ignore(make())
}
"#;

#[test]
fn temporary_strings_are_freed_after_they_are_read() {
    let dir = std::env::temp_dir().join(format!("dark-temporaries-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("temporaries.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for jit in [&["--no-jit"][..], &[]] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", "--fail-on-leaks"])
            .args(jit)
            .current_dir(&dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        let printed = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{jit:?}: {said}");
        let lines = "made\nmade\nmade\nmade   made make() = \"made\"\nmade\n4\n{\"x\":4}\n{\"x\":4}\nmade\nmade\n";
        assert!(printed.starts_with(lines), "{jit:?}: {printed}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_view_of_a_temporary_cannot_be_kept() {
    let dir = std::env::temp_dir().join(format!("dark-kept-views-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("kept.dk");
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for body in [
        "x: str = make()",
        "x := keep(make())",
        "x := make().view()",
        "x: str = \"a\"; x = make()",
        "n := N.{ name = make() }",
    ] {
        let program = format!(
            "make :: fn() -> String = String.new()\nkeep :: fn(s: str) -> str = s\n\
             N :: struct {{ name: str }}\nmain :: fn() {{\n    {body}\n}}\n"
        );
        std::fs::write(&file, program).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .args(["check"])
            .arg(&file)
            .args(["--lib-dir", lib])
            .current_dir(&dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && said.contains("E324"), "{body}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
