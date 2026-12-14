//! Real OS integration tests for `std.env` under both VM (`--no-jit`) and JIT (`--jit-eager`).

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

const ENV_SRC: &str = r#"
use std.io.{ println }
env :: use std.env

main :: fn() -> i64 {
    // 1. Target constants
    assert(env.OS.len() > 0usize)
    assert(env.ARCH.len() > 0usize)
    assert(env.FAMILY == "unix")
    assert(env.DLL_PREFIX == "lib")

    // 2. var / varOr / hasVar / setVar / removeVar / varBytes
    key := "DARK_STD_ENV_TEST_KEY"
    assert(!env.hasVar(key))
    assert(env.var(key) is .err(.notPresent))
    assert(env.varOr(key, "fallback") == "fallback")

    assert(unsafe { env.setVar(key, "hello_env") } is .ok(_))
    assert(env.hasVar(key))
    v := match env.var(key) {
        .ok(s) => s,
        .err(_) => return 10,
    }
    assert(v == "hello_env")
    assert(env.varOr(key, "fallback") == "hello_env")

    if env.varBytes(key) is .some(vb) {
        assert(vb.asSlice() == "hello_env".asBytes())
    } else {
        return 11
    }

    // 3. vars() iterator sees our newly set variable
    found := false
    for entry in env.vars() {
        if entry.key == key && entry.value == "hello_env" {
            found = true
        }
    }
    assert(found)

    assert(unsafe { env.removeVar(key) } is .ok(_))
    assert(!env.hasVar(key))

    // 4. currentDir, tempDir, currentExe
    cwd := match env.currentDir() {
        .ok(s) => s,
        .err(_) => return 20,
    }
    assert(cwd.len() > 0usize)

    tmp := env.tempDir()
    assert(tmp.len() > 0usize)

    exe := match env.currentExe() {
        .ok(s) => s,
        .err(_) => return 21,
    }
    assert(exe.len() > 0usize)

    println("env_ok")
    return 0
}
"#;

#[test]
fn env_vars_dirs_and_consts_work() {
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("std-env", ENV_SRC, mode);
        assert_eq!(out.lines().next(), Some("env_ok"), "unexpected output in {mode}: {out}");
    }
}

#[test]
fn cross_target_stdlib_check_passes_for_wasi_linux_and_windows() {
    let src = r#"
use std.io.{ println }
use std.time.{ Instant, SystemTime, sleep, Duration }
use std.sync.{ Mutex, Arc, bounded }
env :: use std.env
fs :: use std.fs
proc :: use std.process

@align(.page)
PageBuf :: struct {
    first: u8,
}

main :: fn() -> i64 {
    println(env.OS)
    println(env.ARCH)
    _ = env.varOr("HOME", "/tmp")
    _ = Instant.now()
    _ = SystemTime.now()
    sleep(Duration.fromMillis(1u64))
    m := Arc(Mutex(i64)).new(Mutex(i64).new(42))
    g := m.*.lock()
    v := g.*
    g.unlock()
    ch := bounded(i64, 4)
    _ = ch.tx.trySend(v)
    _ = proc.id()
    p := PageBuf.{ first = 1u8 }
    return p.first.to(i64)
}
"#;
    let dir = std::env::temp_dir().join(format!("dark-cross-target-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, src).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for triple in [
        "wasm32-unknown-wasi",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-apple-darwin",
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--check", "--target", triple])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "cross-target --check failed for {triple}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
