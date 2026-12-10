//! One program through the VM and every native path: they print the same and succeed.

use std::path::Path;
use std::process::Command;

const PROGRAM: &str = r#"use std.io.{ println }
use std.core.dyn.{ Dyn }

// a `Dyn` call goes through a method table the VM and the JIT share
Shape :: trait {
    area :: fn(self) -> i64
}
Sq :: struct { s: i64 }
extend Sq: Shape {
    area :: fn(self) -> i64 = self.s * self.s
}
Rect :: struct { w: i64, h: i64 }
extend Rect: Shape {
    area :: fn(self) -> i64 = self.w * self.h
}
@noinline
total :: fn(a: Dyn(Shape), b: Dyn(Shape)) -> i64 = a.area() + b.area()

Color :: enum { red, black, green }
E :: enum { s(str), n(i32), pair(str, str) }

// a value bound by `is` is made in a block listed after one that uses it
len :: fn(x: in E) -> usize {
    if x is .s(v) && v.len() > 1 { return v.len() }
    return 0
}

main :: fn() -> i64 {
    // interpolation: `str` views kept in memory
    println(f"n={1} s={"hi"} {Color.all():?}")
    sq := Sq.{ s = 3 }
    rect := Rect.{ w = 2, h = 5 }
    sum: i64 = 0
    for i in 0..50 { sum += total(sq, rect) }
    x: E = .s("abcd")
    seen: usize = 0
    while x is .s(v) {
        seen += v.len()
        x = .n(1)
    }
    println(f"{sum} {seen} {len(.s("abc"))}")
    // (a float's first digit, which a binary once lost)
    println(f"{1024.0} {2.5:.2}")
    return 0
}
"#;

const SAID: &str = "n=1 s=hi [red, black, green]\n950 4 3\n1024 2.50\n";

fn run(program: &Path, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{args:?}: {} {err}", out.status);
    assert!(!err.contains("JIT session error"), "{args:?}: {err}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn native_builds_print_what_the_vm_prints() {
    let dir = std::env::temp_dir().join(format!("dark-native-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("native.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let file = file.to_str().unwrap();
    let dark = Path::new(env!("CARGO_BIN_EXE_dark"));
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let said = run(dark, &[file, "--lib-dir", lib, "--run", "main", mode]);
        // (the runner writes the result after what the program writes)
        assert!(said.starts_with(SAID), "{mode}: {said}");
    }

    let binary = dir.join("native");
    run(dark, &[file, "--lib-dir", lib, "--release", "-o", binary.to_str().unwrap()]);
    assert_eq!(run(&binary, &[]), SAID, "the compiled binary");
    std::fs::remove_dir_all(&dir).ok();
}
