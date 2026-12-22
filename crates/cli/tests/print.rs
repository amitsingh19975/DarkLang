//! What `{x:?}` writes for types, nested values and the compiler's own records.

use std::process::Command;

const PROGRAM: &str = r#"use std.io.{ println }
use std.core.compiler.{ info }

Color :: enum { red, black }
P :: struct { x: i32, c: Color }
Shape :: enum { empty, circle(f64), pair(i32, bool) }
Named :: enum { s(str), two(str, i32) }
Line :: struct { from: P, tags: FixedArray(Color, 2) }

main :: fn() {
    println(f"{Color} {Color=} {i32} {Option(i32)}")
    println(f"{Named.s("hi")} {Named.two("q", 4)}")
    n := 1u8
    println(f"{n.Type}")
    println(f"{P.{ x = 1, c = .red }}")
    println(f"{Shape.circle(2.0)} {Shape.empty} {Shape.pair(1, true)}")
    both: FixedArray(Color, 2) = [.red, .black]
    println(f"{both} {(1, both)}")
    println(f"{info().fastMath.noNans} {info()}")
    println(f"{Color.Info}")
    println(f"{Line.{ from = P.{ x = 1, c = .red }, tags = both }:#}")
}
"#;

#[test]
fn types_nested_values_and_compiler_records_print() {
    let dir = std::env::temp_dir().join(format!("dark-print-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("print.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    for line in [
        "Color :: enum { red, black } Color = Color :: enum { red, black } i32 Option(i32) :: enum { some(i32), none }",
        "u8",
        "s(\"hi\") two(\"q\", 4)",
        "P { x: 1, c: red }",
        "circle(2.0) empty pair(1, true)",
        "[red, black] (1, [red, black])",
        "false BuildInfo { fastMath: FastMath { flags: \"none\"",
        "TypeInfo { size: 1",
        // the record's pointers are followed
        "detail: .some(variants(VariantsInfo { variants: [Variant { name: \"red\"",
        // each level of `{x:#?}` sits under what holds it
        "Line {\n  from: P {\n    x: 1,\n    c: red\n  },\n  tags: [\n    red,\n    black\n  ]\n}",
    ] {
        assert!(said.contains(line), "no `{line}` in\n{said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

// plain strings and interpolated ones, to both streams, and a method that writes through a `.*`
const STREAMS: &str = r#"use std.io.{ print, println, eprint, eprintln }

Counter :: struct { n: i64 }
extend Counter {
    bump :: fn(inout self) { self.n += 1 }
}
Holder :: struct { target: Ptr(Counter) }
through :: fn(h: inout Holder) { unsafe { h.target.*.bump() } }

main :: fn() -> i64 {
    println("hi")
    print("a ")
    s := "stored {no}"
    println(s)
    n := 3
    println(f"n={n}")
    eprint("to ")
    eprintln("stderr")
    eprintln(f"err {n}")
    c := Counter.{ n = 0 }
    h := Holder.{ target = Ptr(Counter).of(&c) }
    through(&h)
    println(f"count {c.n}")
    return 0
}
"#;

#[test]
fn strings_and_interpolations_print_to_both_streams() {
    let dir = std::env::temp_dir().join(format!("dark-streams-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("streams.dk");
    std::fs::write(&file, STREAMS).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode])
            .output()
            .unwrap();
        let (said, errors) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{mode}: {errors}");
        assert!(said.starts_with("hi\na stored {no}\nn=3\ncount 1\n"), "{mode}: {said}");
        assert_eq!(errors, "to stderr\nerr 3\n", "{mode}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
