//! `--check-elim`: checks that cannot fail go, the rest still fail, and trap mode says which would have gone.

use std::path::PathBuf;
use std::process::{Command, Output};

const PROGRAM: &str = "use std.io.{ println }
use std.collections.{ Vec }
sum :: fn(xs: []u32) -> u32 {
    s: u32 = 0
    for i in 0..xs.len() { s = s +% xs[i] }
    return s
}
count :: fn(xs: []u32) -> u32 {
    i: usize = 0
    s: u32 = 0
    while i < xs.len() {
        s = s +% xs[i]
        i += 1
    }
    return s
}
pick :: fn(xs: []u32, i: usize) -> u32 = if i <= xs.len() { xs[i] } else { 0 }
main :: fn() {
    v: Vec(u32) = .{}
    v.push(1)
    v.push(2)
    v.push(3)
    v.push(4)
    println(f\"{v[0] + v[3]}\")
    a: [4]u32 = [1, 2, 3, 4]
    println(f\"{sum(a[..])} {count(a[..])}\")
    println(f\"{pick(a[..], 4)}\")
}
";

fn dark(dir: &PathBuf, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dark"))
        .current_dir(dir)
        .env("DARK_CACHE_DIR", dir.join(".cache"))
        .env_remove("DARK_CHECK_ELIM")
        .arg("main.dk")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn what_cannot_fail_goes_and_what_can_still_does() {
    let dir = std::env::temp_dir().join(format!("dark-check-elim-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("main.dk"), PROGRAM).unwrap();
    for mode in [&["--run", "main"][..], &["--check-elim", "--run", "main"], &["--check-elim=trap", "--run", "main"]] {
        let out = dark(&dir, mode);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(stdout.starts_with("5\n10 10\n"), "{mode:?}\n{stdout}{stderr}");
        // `i <= xs.len()` lets one past the end through: the check stays, and is not one the prover claimed
        assert!(stderr.contains("index out of bounds") && !stderr.contains("the prover was wrong"), "{mode:?}\n{stderr}");
    }
    // fewer places are left to panic from
    let panics = |mode: &[&str]| {
        let out = dark(&dir, &[mode, &["--emit-llvm", "out.ll"]].concat());
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let ir = std::fs::read_to_string(dir.join("out.ll")).unwrap();
        ir.lines().filter(|line| line.contains("call") && line.contains("panic")).count()
    };
    let (all, fewer) = (panics(&[]), panics(&["--check-elim"]));
    assert!(fewer < all, "{fewer} of {all} left");
    std::fs::remove_dir_all(&dir).ok();
}
