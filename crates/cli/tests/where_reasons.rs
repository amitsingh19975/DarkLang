//! A `where` that refuses something says which part of it was false, and what that part's sides came to.

use std::process::Command;

fn check(name: &str, source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-where-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, format!("use std.core.mem.{{ sizeOf }}\n{source}")).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg("--check").arg(&file).args(["--lib-dir", lib]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    // without the frame around the help, so a line can be looked for whole
    said.lines().map(|l| l.trim_matches([' ', '│', '╭', '╰', '╮', '╯', '─', '┤'])).collect::<Vec<_>>().join("\n")
}

fn assert_says(said: &str, lines: &[&str]) {
    for line in lines {
        assert!(said.contains(line), "missing {line}:\n{said}");
    }
}

#[test]
fn a_function_names_the_part_that_failed() {
    let said = check("and", "f :: fn(x: $T, n: usize) where Copy(T) && sizeOf(T) == 4 {}\nmain :: fn() { f(1i64, 2) }\n");
    assert_says(&said, &["rejected: `sizeOf(T) == 4` is false: `sizeOf(T)` is 8"]);
    assert!(!said.contains("`Copy(T)` is false"), "{said}");

    let said = check("or", "f :: fn(x: $T) where T == u8 || sizeOf(T) > 16 {}\nmain :: fn() { f(1i64) }\n");
    assert_says(&said, &["rejected: `T == u8` is false: `T` is i64", "rejected: `sizeOf(T) > 16` is false: `sizeOf(T)` is 8"]);

    let said = check("trait", "Show :: trait { show :: fn(self) }\nf :: fn(x: $T) where Show(T) {}\nmain :: fn() { f(1i64) }\n");
    assert_says(&said, &["rejected: `Show(T)` is false: `T` is i64"]);
}

#[test]
fn a_struct_says_which_parameter_and_why() {
    let source = "S :: struct($T: type where sizeOf(T) == 1) { x: T }\nmain :: fn() { a: S(i64) = .{ x = 1 } }\n";
    assert_says(&check("struct", source), &["E360", "`sizeOf(T) == 1` is false: `sizeOf(T)` is 8"]);
}

#[test]
fn a_method_an_extension_refuses_says_so() {
    let source = "B :: struct($T: type) { x: T }\nextend B($T) where sizeOf(T) == 1 { g :: fn(self) {} }\nmain :: fn() {\n    b := B(i64).{ x = 1 }\n    b.g()\n}\n";
    let said = check("extension", source);
    assert_says(&said, &["is declared for this type, but its extension's `where` refuses", "`sizeOf(T) == 1` is false: `sizeOf(T)` is 8"]);
}

const CHOICES: &str = r#"
Dir :: enum { up, down, left }
WRITE :: 2
open :: fn($mode: str) -> i64 where mode == "read" | "write" = 1
vertical :: fn($d: Dir) -> i64 where d == Dir.up | .down = 2
low :: fn($n: i64) -> i64 where n == -1 | WRITE = 3
bits :: fn($n: i64) -> i64 where n == (1 | WRITE) = 4
letter :: fn($c: char) -> i64 where c != 'x' | 'y' = 5
kind :: fn(v: $T where T == str | char) -> i64 = 6
Buf :: struct($N: usize where N == 8 | 16) { len: usize }
"#;

#[test]
fn a_where_offers_a_choice_of_types_literals_variants_and_constants() {
    let main = "main :: fn() {\n    b: Buf(16) = .{ len = 0 }\n    _ = open(\"read\") + vertical(.down) + vertical(.up) + low(-1) + low(WRITE) + bits(3) + letter('a') + kind('c')\n}\n";
    let said = check("choice-ok", &format!("{CHOICES}{main}"));
    assert!(!said.contains("error"), "{said}");
}

#[test]
fn a_value_outside_the_choice_is_refused_with_the_value_it_had() {
    let main = "main :: fn() {\n    _ = open(\"append\")\n    _ = vertical(.left)\n    _ = low(7)\n    _ = bits(1)\n    _ = kind(1i64)\n}\n";
    let said = check("choice-no", &format!("{CHOICES}{main}"));
    assert_eq!(said.matches("E276").count(), 5, "{said}");
    assert_says(&said, &["`mode` is", "`d` is .left", "`n` is 7", "`n` is 1", "takes `str` or `char`"]);
}

#[test]
fn a_parameter_written_as_a_choice_of_types_takes_any_of_them() {
    let decls = "take :: fn(v: i64 | bool) {}\nshow :: fn(v: str | char) {}\n";
    let said = check("param-ok", &format!("{decls}main :: fn() {{\n    take(5)\n    take(true)\n    show(\"a\")\n    show('b')\n}}\n"));
    assert!(!said.contains("error"), "{said}");
    let said = check("param-no", &format!("{decls}main :: fn() {{\n    take(\"no\")\n    show(3)\n}}\n"));
    assert_says(&said, &["`v` of `take` takes `i64` or `bool`", "`v` of `show` takes `str` or `char`"]);
}
