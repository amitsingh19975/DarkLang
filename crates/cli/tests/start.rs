//! What a native program's `main` may be (`std.start`): its forms, what it is given, and how what it returns is the exit status.

use std::process::Command;

struct Built {
    dir: std::path::PathBuf,
}

impl Built {
    fn new(tag: &str) -> Built {
        let dir = std::env::temp_dir().join(format!("dark-start-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Built { dir }
    }

    /// Builds `source` to a native program; `Err` is what the compiler said.
    fn build(&self, name: &str, source: &str, entry: Option<&str>) -> Result<std::path::PathBuf, String> {
        let file = self.dir.join(format!("{name}.dk"));
        let binary = self.dir.join(format!("{name}.bin"));
        std::fs::write(&file, source).unwrap();
        let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
        let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
        command.arg(&file).args(["--lib-dir", lib, "--release", "-o"]).arg(&binary).current_dir(&self.dir);
        if let Some(entry) = entry {
            command.args(["--entry", entry]);
        }
        let out = command.output().unwrap();
        if out.status.success() { Ok(binary) } else { Err(String::from_utf8_lossy(&out.stderr).into_owned()) }
    }

    /// Runs a program with `args`: its exit status, what it printed and what it said on stderr.
    fn run(&self, binary: &std::path::Path, args: &[&str]) -> (i32, String, String) {
        let out = Command::new(binary).args(args).output().unwrap();
        (
            out.status.code().unwrap(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }
}

impl Drop for Built {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

#[test]
fn a_main_that_takes_nothing_gives_its_value_as_the_status() {
    let b = Built::new("plain");
    let status = |name: &str, source: &str| b.run(&b.build(name, source, None).unwrap(), &[]).0;
    assert_eq!(status("unit", "main :: fn() { }\n"), 0);
    assert_eq!(status("i32", "main :: fn() -> i32 = 5\n"), 5);
    assert_eq!(status("i64", "main :: fn() -> i64 = 300\n"), 300 % 256);
}

#[test]
fn a_main_may_be_given_the_arguments_and_the_environment() {
    let b = Built::new("init");
    let source = r#"use std.start.{ Init }
use std.io.{ println }
main :: fn(init: Init) -> i32 {
    first := init.args.get(1) ?? "-"
    missing := init.env.get("DARK_SURELY_NOT_SET_9271") ?? "unset"
    println(f"{init.args.len()} {first} {missing}")
    return init.args.len().to(i32, .wrap)
}
"#;
    let binary = b.build("init", source, None).unwrap();
    assert_eq!(b.run(&binary, &["one", "two"]), (3, "3 one unset\n".into(), String::new()));
    assert_eq!(b.run(&binary, &[]).1, "1 - unset\n");
    // as a slice of strings
    let source = "use std.io.{ println }\nmain :: fn(args: []str) -> i32 {\n    println(f\"{args.len()}\")\n    return 0\n}\n";
    let binary = b.build("slice", source, None).unwrap();
    assert_eq!(b.run(&binary, &["a", "b", "c"]).1, "4\n");
}

#[test]
fn a_returned_error_is_printed_and_ends_the_program() {
    let b = Built::new("errors");
    let shown = "use std.core.fmt.{ Display, Format, Writer }\nuse std.core.dyn.{ Dyn }\nOops :: struct { code: i64 }\nextend Oops: Display {\n    show :: fn(self, w: inout Dyn(Writer), f: Format) { _ = w.write(\"it went wrong\".asBytes()) }\n}\nmain :: fn() -> () ! Oops = .err(Oops.{ code = 4 })\n";
    assert_eq!(b.run(&b.build("shown", shown, None).unwrap(), &[]), (1, String::new(), "error: it went wrong\n".into()));
    // no `show`: `debug`
    let debugged = "Oops :: struct { code: i64 }\nmain :: fn() -> () ! Oops = .err(Oops.{ code = 4 })\n";
    assert_eq!(b.run(&b.build("debugged", debugged, None).unwrap(), &[]), (1, String::new(), "error: Oops { code: 4 }\n".into()));
    // an error that is `Termination` picks its status
    let coded = "use std.start.{ Termination }\nOops :: struct { code: i64 }\nextend Oops: Termination { code :: fn(in self) -> i32 = 42 }\nmain :: fn() -> () ! Oops = .err(Oops.{ code = 4 })\n";
    assert_eq!(b.run(&b.build("coded", coded, None).unwrap(), &[]).0, 42);
    // success takes the status of its value
    assert_eq!(b.run(&b.build("ok", "main :: fn() -> i32 ! str = .ok(9)\n", None).unwrap(), &[]).0, 9);
}

#[test]
fn another_entry_and_a_wrong_signature() {
    let b = Built::new("entry");
    let binary = b.build("go", "go :: fn() -> i32 = 6\n", Some("go")).unwrap();
    assert_eq!(b.run(&binary, &[]).0, 6);
    let said = b.build("bad", "main :: fn(a: i64, b: i64) -> i32 = 1\n", None).unwrap_err();
    assert!(said.contains("startProgram"), "{said}");
}

/// `--run main` on the VM goes through `std.start` for a `main` written in one of the new forms.
fn run_on_vm(b: &Built, name: &str, source: &str, args: &[&str], mode: &str) -> String {
    let file = b.dir.join(format!("{name}.dk"));
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    for a in args {
        command.args(["--arg", a]);
    }
    let out = command.current_dir(&b.dir).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

#[test]
fn run_gives_a_main_in_a_new_form_its_arguments() {
    let b = Built::new("run");
    let init = "use std.start.{ Init }\nuse std.io.{ println }\nmain :: fn(init: Init) -> i32 {\n    first := init.args.get(1) ?? \"-\"\n    println(f\"{init.args.len()} {first}\")\n    return 3\n}\n";
    for mode in ["--no-jit", "--jit-eager"] {
        let said = run_on_vm(&b, "init", init, &["x", "y"], mode);
        assert!(said.contains("3 x"), "{mode}: {said}");
        // an argument is text, not a number
        let said = run_on_vm(&b, "init", init, &["a \"q\""], mode);
        assert!(said.contains("2 a \"q\""), "{mode}: {said}");
    }
    let fails = "Oops :: struct { code: i64 }\nmain :: fn() -> () ! Oops = .err(Oops.{ code = 4 })\n";
    let said = run_on_vm(&b, "fails", fails, &[], "--no-jit");
    assert!(said.contains("error: Oops { code: 4 }"), "{said}");
    // a `main` that takes numbers is run as it was: its arguments are numbers
    let legacy = "main :: fn(n: i64) -> i64 = n * 2\n";
    let said = run_on_vm(&b, "legacy", legacy, &["21"], "--no-jit");
    assert!(said.trim() == "42", "{said}");
}

#[test]
fn the_start_example_adds_two_numbers_or_says_what_is_wrong() {
    let b = Built::new("example");
    let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/start/args_and_errors.dk")).unwrap();
    let binary = b.build("sum", &source, None).unwrap();
    // (the example may print what it was given first: the sum is its last line)
    let (status, said, errors) = b.run(&binary, &["12", "30"]);
    assert!(status == 0 && said.ends_with("sum: 12 + 30 = 42\n") && errors.is_empty(), "{status} {said} {errors}");
    assert_eq!(b.run(&binary, &["12"]).2, "error: give two whole numbers to add\n");
    assert_eq!(b.run(&binary, &["12", "x"]).2, "error: an argument is not a whole number\n");
}
