//! Real OS child-process integration tests for `std.process` under both VM (`--no-jit`) and JIT (`--jit-eager`).

use std::process::Command;

fn run_dark(name: &str, source: &str, mode: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}-{mode}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    let out = command.output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        out.status.success(),
        "{mode} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

const PROCESS_SRC: &str = r#"
use std.io.{ println }
proc :: use std.process

main :: fn() -> i64 {
    // 1. Current process IDs
    assert(proc.id() > 0u32)
    assert(proc.parentId() > 0u32)

    // 2. Echo with args + output()
    c1 := proc.Command.new("/bin/echo")
    c1.arg("hello")
    c1.arg("dark")
    o1 := match c1.output() {
        .ok(o) => o,
        .err(_) => return 10,
    }
    assert(o1.status.success())
    if o1.status.code() is .some(code) {
        assert(code == 0i32)
    } else {
        return 11
    }
    s1 := match o1.stdoutString() {
        .ok(s) => s,
        .err(_) => return 12,
    }
    assert(s1 == "hello dark\n")

    // 3. Concurrent stdout + stderr capture + non-zero exit code
    c2 := proc.Command.new("/bin/sh")
    c2.arg("-c")
    c2.arg("echo out_line; echo err_line >&2; exit 42")
    o2 := match c2.output() {
        .ok(o) => o,
        .err(_) => return 20,
    }
    assert(!o2.status.success())
    if o2.status.code() is .some(code) {
        assert(code == 42i32)
    } else {
        return 21
    }
    so2 := match o2.stdoutString() {
        .ok(s) => s,
        .err(_) => return 22,
    }
    se2 := match o2.stderrString() {
        .ok(s) => s,
        .err(_) => return 23,
    }
    assert(so2 == "out_line\n")
    assert(se2 == "err_line\n")

    // 4. Custom env + currentDir
    c3 := proc.Command.new("/bin/sh")
    c3.arg("-c")
    c3.arg("printf '%s|%s' \"$DARK_ENV_KEY\" \"$(pwd -P)\"")
    c3.env("DARK_ENV_KEY", "val99")
    c3.currentDir("/tmp")
    o3 := match c3.output() {
        .ok(o) => o,
        .err(_) => return 30,
    }
    assert(o3.status.success())
    s3 := match o3.stdoutString() {
        .ok(s) => s,
        .err(_) => return 31,
    }
    assert(s3.view().startsWith("val99|"))

    // 5. Piped stdin -> /bin/cat -> waitWithOutput()
    c4 := proc.Command.new("/bin/cat")
    c4.stdin(.piped)
    c4.stdout(.piped)
    c4.stderr(.piped)
    child := match c4.spawn() {
        .ok(ch) => ch,
        .err(_) => return 40,
    }
    assert(child.id() > 0u32)
    if child.takeStdin() is .some(sin) {
        defer sin.closeIgnore()
        assert(sin.writeAll("piped payload".asBytes()) is .ok(_))
        assert(sin.close() is .ok(_))
    } else {
        return 41
    }
    o4 := match child.waitWithOutput() {
        .ok(o) => o,
        .err(_) => return 42,
    }
    assert(o4.status.success())
    s4 := match o4.stdoutString() {
        .ok(s) => s,
        .err(_) => return 43,
    }
    assert(s4 == "piped payload")

    // 6. spawn + kill + wait -> SIGKILL (9)
    c5 := proc.Command.new("/bin/sleep")
    c5.arg("30")
    c5.stdin(.null)
    c5.stdout(.null)
    c5.stderr(.null)
    sleeper := match c5.spawn() {
        .ok(ch) => ch,
        .err(_) => return 50,
    }
    assert(sleeper.kill() is .ok(_))
    kst := match sleeper.wait() {
        .ok(st) => st,
        .err(_) => return 51,
    }
    assert(!kst.success())
    if kst.signal() is .some(sig) {
        assert(sig == 9i32)
    } else {
        return 52
    }

    println("process_ok")
    return 0
}
"#;

#[test]
fn process_spawn_output_pipes_and_kill_work() {
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("std-process", PROCESS_SRC, mode);
        assert_eq!(out.lines().next(), Some("process_ok"), "unexpected output in {mode}: {out}");
    }
}
