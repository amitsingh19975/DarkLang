//! `dark FILE.dk --run --release`: the optimized program is read back from its text.

use std::process::Command;

#[test]
fn a_function_with_loops_is_inlined_more_than_once() {
    // each copy's block parameters need names of their own, or the text doesn't read back
    let dir = std::env::temp_dir().join(format!("dark-release-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("arrays.dk");
    let compare = "    if e == f || !(e == e) { return 1 }\n";
    std::fs::write(
        &file,
        format!(
            "main :: fn() -> i64 {{\n    e: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 8]\n    \
             f: FixedArray(u64, 8) = [1, 2, 3, 4, 5, 6, 7, 9]\n{}    return 0\n}}\n",
            compare.repeat(3)
        ),
    )
    .unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--release"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    std::fs::remove_dir_all(&dir).ok();
}
