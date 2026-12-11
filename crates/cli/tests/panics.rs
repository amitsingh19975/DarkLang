//! What `dark FILE.dk --run` says when the program panics.

use std::process::Command;

#[test]
fn a_failed_assert_is_shown_where_it_is_written_in_every_way_of_running() {
    let dir = std::env::temp_dir().join(format!("dark-panics-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("claim.dk");
    std::fs::write(&file, "main :: fn() {\n    x := 1\n    y := 0\n    assert(x == y)\n}\n").unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    // tiered (the default), the VM alone, and compiled ahead of the call
    for flags in [&[][..], &["--no-jit"], &["--jit-eager"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main"])
            .args(flags)
            .current_dir(&dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{flags:?}: the assert fails\n{said}");
        for part in ["assertion failed (`x == y`)", "claim.dk:4:12", "assert(x == y)", "lhs = 1", "rhs = 0"] {
            assert!(said.contains(part), "{flags:?}: no `{part}` in\n{said}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_compiled_program_says_what_it_panicked_about() {
    let dir = std::env::temp_dir().join(format!("dark-aot-panic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("aot.dk");
    // values of several kinds, and text a C string has to keep as it is
    std::fs::write(
        &file,
        r#"@noinline
id :: fn(x: $T) -> T = x
main :: fn() -> i64 {
    n := id(-7i64)
    if n > 0 { assert(id(0.1) == 2.0, "float") }
    assert(n > 0, "said \"{n}\"? 100%")
    return 0
}
"#,
    )
    .unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let binary = dir.join("program");
    let built = std::process::Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "-o"])
        .arg(&binary)
        .output()
        .unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = std::process::Command::new(&binary).output().unwrap();
    assert_eq!(out.status.code(), Some(101));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "panic: assertion failed: said \"{n}\"? 100% (`n > 0`) [lhs = -7, rhs = 0]\n  at aot.dk:6:12\n"
    );
    std::fs::remove_dir_all(&dir).ok();
}
