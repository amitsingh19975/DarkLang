//! `use @c("...")`: the header is found and followed as it is now, and a misspelled option is said.

use std::path::Path;
use std::process::Command;

fn dark(dir: &Path, args: &[&str]) -> String {
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    // a bare file name, run from its folder
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(dir).args(["main.dk", "--lib-dir", lib]).args(args).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("dark-cimport-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn an_inline_function_is_found_by_a_bare_name_and_recompiled_when_its_header_changes() {
    let dir = scratch("inline");
    let main = "use std.core.base\nt :: use @c(\"h.h\", safe = true)\nmain :: fn() -> i32 = t.probe_fn(21)\n";
    std::fs::write(dir.join("main.dk"), main).unwrap();
    for (body, answer) in [("x * 2", "Int(42)"), ("x * 3", "Int(63)")] {
        std::fs::write(dir.join("h.h"), format!("static inline int probe_fn(int x) {{ return {body}; }}\n")).unwrap();
        let said = dark(&dir, &["--run", "main"]);
        assert!(said.contains(answer), "{body}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_option_that_is_misspelled_or_of_the_wrong_kind_is_an_error() {
    let dir = scratch("options");
    std::fs::write(dir.join("h.h"), "#define ONE 1\n").unwrap();
    let main = "t :: use @c(\"h.h\", namespaces = [\"a\"], safe_all = true, nullable = \"yes\")\nmain :: fn() {}\n";
    std::fs::write(dir.join("main.dk"), main).unwrap();
    let said = dark(&dir, &["--check"]);
    for line in ["E361", "`@c` has no option `namespaces`", "`@c` has no option `safe_all`", "`nullable` takes `true` or `false`"] {
        assert!(said.contains(line), "missing {line}:\n{said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
