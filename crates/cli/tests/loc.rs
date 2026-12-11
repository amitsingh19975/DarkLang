//! `Loc` at run time: the same places in the VM and every native path, and as at compile time.

use std::path::Path;
use std::process::Command;

const PROGRAM: &str = r#"use std.io.{ println }
use std.core.loc.{ Loc }

here :: fn(at: Loc = #loc) {
    println(f"{at.file()}:{at.line()}:{at.col()}")
}
line :: fn(at: Loc = #loc) -> u32 = at.line().get()
generic :: fn(x: $T, at: Loc = #loc) -> u32 = at.line().get()

Note :: struct { at: Loc, n: i64 }

AT_COMPILE_TIME :: #run line()

main :: fn() -> i64 {
    here()
    here()
    at := #loc
    println(f"{at.line()} {at.col()} {AT_COMPILE_TIME} {generic(1)} {generic(true)}")
    notes: FixedArray(Note, 2) = [.{ at = #loc, n = 1 }, .{ at = #loc, n = 2 }]
    for note in notes {
        println(f"{note.n}@{note.at.line()}")
    }
    return 0
}
"#;

const SAID: &str = "loc.dk:15:5\nloc.dk:16:5\n17 11 12 18 18\n1@19\n2@19\n";

fn run(program: &Path, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {} {}", out.status, String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn loc_names_the_place_it_was_written() {
    let dir = std::env::temp_dir().join(format!("dark-loc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("loc.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let file = file.to_str().unwrap();
    let dark = Path::new(env!("CARGO_BIN_EXE_dark"));
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let said = run(dark, &[file, "--lib-dir", lib, "--run", "main", mode]);
        assert!(said.starts_with(SAID), "{mode}: {said}");
    }
    let binary = dir.join("program");
    run(dark, &[file, "--lib-dir", lib, "--release", "-o", binary.to_str().unwrap()]);
    assert_eq!(run(&binary, &[]), SAID, "the compiled binary");
    std::fs::remove_dir_all(&dir).ok();
}
