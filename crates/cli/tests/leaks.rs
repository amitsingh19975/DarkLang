//! The memory flags say the same with and without the JIT.

use std::process::Command;

const PROGRAM: &str = r#"use std.box.{ Box }
use std.core.mem.{ forget }

main :: fn() -> i64 {
    b := Box.new(7)
    forget(b)
    return 0
}
"#;

#[test]
fn leaks_fail_and_stay_quiet_as_asked_with_and_without_the_jit() {
    let dir = std::env::temp_dir().join(format!("dark-leaks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("leaks.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main"])
            .args(flags)
            .current_dir(&dir)
            .output()
            .unwrap();
        (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    for jit in [&["--no-jit"][..], &[]] {
        let flags = |more: &[&'static str]| [jit, more].concat();
        let (code, said) = run(&flags(&[]));
        assert!(code == Some(0) && said.contains("never freed"), "{jit:?}: {code:?} {said}");
        let (code, said) = run(&flags(&["--fail-on-leaks"]));
        assert!(code == Some(1) && said.contains("never freed"), "{jit:?}: {code:?} {said}");
        for quiet in [&["--no-leak-report"][..], &["--accounting", "off"]] {
            let (code, said) = run(&flags(quiet));
            assert!(code == Some(0) && !said.contains("never freed"), "{jit:?} {quiet:?}: {code:?} {said}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
