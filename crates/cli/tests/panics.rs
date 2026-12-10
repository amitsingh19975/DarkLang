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
