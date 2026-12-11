//! Which of two overloads that both fit is called: C++'s partial ordering of patterns, then subsumption of conditions.

use std::process::Command;

// each check returns the digit of the overload that should be called
const PROGRAM: &str = r#"Pair :: struct($A: type, $B: type) { a: A, b: B }
Wrap :: struct($T: type) { v: T }
Wide :: fn($T: type) -> bool = Integer(T) && T.Info.bits == 64

// patterns: the one another covers loses
shape :: fn(x: Wrap(Wrap($T))) -> i64 = 1
shape :: fn(x: Wrap($T)) -> i64 = 2
shape :: fn(x: $T) -> i64 = 3
same :: fn(x: Pair($T, T)) -> i64 = 1
same :: fn(x: Pair($A, $B)) -> i64 = 2
two :: fn(x: $T, y: T) -> i64 = 1
two :: fn(x: $A, y: $B) -> i64 = 2

// conditions: those that include another's, and more, win
number :: fn(x: some Unsigned) -> i64 = 1
number :: fn(x: some Integer) -> i64 = 2
number :: fn(x: $T) -> i64 = 3
wide :: fn(x: $A) -> i64 where Wide(A) = 1
wide :: fn(x: $B) -> i64 where Integer(B) = 2
mixed :: fn(x: some Integer) -> i64 where x.Type.Info.bits == 64 = 1
mixed :: fn(x: $T) -> i64 where Integer(T) = 2

// the same for what `extend` blocks give a type
Kind :: trait { kind :: fn(in self) -> i64 }
extend $T: Kind { kind :: fn(in self) -> i64 = 4 }
extend $T: Kind where Integer(T) { kind :: fn(in self) -> i64 = 3 }
extend $T: Kind where Integer(T) && T.Info.bits == 64 { kind :: fn(in self) -> i64 = 2 }
extend Pair($A, $B): Kind { kind :: fn(in self) -> i64 = 5 }
extend Pair($T, T): Kind { kind :: fn(in self) -> i64 = 6 }

// a generic caller picks by what it was made for
through :: fn(x: $U) -> i64 = shape(x)

main :: fn() -> i64 {
    w := Wrap(i64).{ v = 1 }
    ww := Wrap(Wrap(i64)).{ v = w }
    alike := Pair(i64, i64).{ a = 1, b = 2 }
    unlike := Pair(i64, bool).{ a = 1, b = true }
    flag := true
    return (shape(ww) - 1) + (shape(w) - 2) + (shape(flag) - 3) + (through(w) - 2)
        + (same(alike) - 1) + (same(unlike) - 2) + (two(1i64, 2i64) - 1) + (two(1i64, flag) - 2)
        + (number(1u64) - 1) + (number(1i64) - 2) + (number(flag) - 3)
        + (wide(1i64) - 1) + (wide(1i32) - 2) + (mixed(1i64) - 1) + (mixed(1i32) - 2)
        + (1i64.kind() - 2) + (1i32.kind() - 3) + (flag.kind() - 4) + (unlike.kind() - 5) + (alike.kind() - 6)
}
"#;

#[test]
fn the_more_precise_overload_is_called() {
    let dir = std::env::temp_dir().join(format!("dark-overloads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |name: &str, source: &str| {
        let file = dir.join(name);
        std::fs::write(&file, source).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
            .current_dir(&dir)
            .output()
            .unwrap();
        (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let (said, errors) = run("overloads.dk", PROGRAM);
    assert_eq!(said.trim(), "0", "{errors}");
    // conditions that say different things order nothing
    let (_, errors) = run(
        "ambiguous.dk",
        "f :: fn(x: $T) -> i64 where Integer(T) = 1\nf :: fn(x: $T) -> i64 where T.Info.bits == 64 = 2\nmain :: fn() -> i64 = f(1i64)\n",
    );
    assert!(errors.contains("E277"), "{errors}");
    std::fs::remove_dir_all(&dir).ok();
}
