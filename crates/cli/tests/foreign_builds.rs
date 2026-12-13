//! Checking a program only reads: compile-time code calls no C until the program is run.

use std::path::Path;
use std::process::Command;

fn dark(dir: &Path, args: &[&str]) -> String {
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).current_dir(dir).args(["main.dk", "--lib-dir", lib]).args(args).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

#[test]
fn compile_time_code_calls_c_only_when_the_program_is_run() {
    let dir = std::env::temp_dir().join(format!("dark-foreign-run-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let main = "use std.core.base\nc :: use @c(\"stdlib.h\")\n#run { _ = unsafe { c.system(c.cstr(\"touch ran\\0\")) } }\nmain :: fn() -> i32 = 0\n";
    std::fs::write(dir.join("main.dk"), main).unwrap();

    let said = dark(&dir, &["--check"]);
    assert!(said.contains("checking does not run"), "{said}");
    assert!(!dir.join("ran").exists(), "`#run` ran a command while checking");

    dark(&dir, &["--run", "main"]);
    assert!(dir.join("ran").exists());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn checking_still_runs_the_programs_own_compile_time_code() {
    let dir = std::env::temp_dir().join(format!("dark-foreign-own-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let main = "use std.core.base\nuse std.io.{ println }\nuse std.collections.{ Vec }\nsum :: fn() -> usize {\n    v := Vec(i64).new()\n    v.push(1)\n    v.push(2)\n    return v.len()\n}\nN :: #run sum()\n#run println(f\"counted {N}\")\nmain :: fn() {}\n";
    std::fs::write(dir.join("main.dk"), main).unwrap();
    let said = dark(&dir, &["--check"]);
    assert!(said.contains("counted 2") && !said.contains("error"), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}
