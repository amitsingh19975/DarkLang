//! End-to-end integration tests for `std.coro` (stackless generators, `yield`, `Iterator`
//! integration, and cross-target checking including `wasm32-unknown-wasi`).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark_{prefix}_{}_{}", std::process::id(), n));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_dark(src: &str) {
    let dir = make_temp_dir("coro");
    let main_dk = dir.join("main.dk");
    std::fs::write(&main_dk, src).expect("write main.dk");
    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager"] {
        let out = Command::new(dark)
            .args([
                main_dk.to_str().unwrap(),
                "--run",
                "main",
                "--lib-dir",
                lib_dir,
                mode,
            ])
            .output()
            .expect("spawn dark");
        assert!(
            out.status.success(),
            "{mode} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn coro_stackless_generators_and_iterators_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.coro.{ Generator, yield }

// 1. Multi-yield straight-line + branch generator
threeValues :: fn(frame: Ptr(u8), outVal: Ptr(i64)) -> bool {
    yield(10i64)
    yield(20i64)
    yield(30i64)
    return false
}

// 2. Loop generator with mutable local across `yield`
rangeFive :: fn(frame: Ptr(u8), outVal: Ptr(i64)) -> bool {
    i: i64 = 0i64
    while i < 5i64 {
        yield(i * i)
        i += 1i64
    }
    return false
}

// 3. Fibonacci generator (two mutable locals + early termination via `.take`)
fibStep :: fn(frame: Ptr(u8), outVal: Ptr(i64)) -> bool {
    a: i64 = 0i64
    b: i64 = 1i64
    while true {
        yield(a)
        nxt := a + b
        a = b
        b = nxt
    }
    return false
}

main :: fn() {
    // Straight-line 3 yields + exhaustion + reset
    g1 := Generator(i64).new(threeValues)
    assert((g1.next() ?? -1i64) == 10i64)
    assert((g1.next() ?? -1i64) == 20i64)
    assert((g1.next() ?? -1i64) == 30i64)
    assert(g1.next().isNone())
    assert(g1.isDone())
    assert(g1.next().isNone())

    g1.reset()
    assert(!g1.isDone())
    assert((g1.next() ?? -1i64) == 10i64)

    // Loop generator consumed with `for` loop (0 + 1 + 4 + 9 + 16 = 30)
    g2 := Generator(i64).new(rangeFive)
    sum: i64 = 0i64
    for x in g2 {
        sum += x
    }
    assert(sum == 30i64)

    // Infinite Fibonacci generator: 0, 1, 1, 2, 3, 5, 8 -> sum of first 7 = 20
    g3 := Generator(i64).new(fibStep)
    fibSum: i64 = 0i64
    count: i64 = 0i64
    for f in g3 {
        fibSum += f
        count += 1i64
        if count == 7i64 {
            break
        }
    }
    assert(fibSum == 20i64)
}
"#,
    );
}

#[test]
fn coro_cross_target_check_passes() {
    let dir = make_temp_dir("coro_target");
    let main_dk = dir.join("main.dk");
    std::fs::write(
        &main_dk,
        r#"
use std.coro.{ Generator, yield }

step :: fn(frame: Ptr(u8), outVal: Ptr(i64)) -> bool {
    yield(1i64)
    yield(2i64)
    return false
}

main :: fn() {
    g := Generator(i64).new(step)
    _ = g.next()
}
"#,
    )
    .expect("write main.dk");

    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for target in [
        "wasm32-unknown-wasi",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-apple-darwin",
    ] {
        let out = Command::new(dark)
            .args([
                main_dk.to_str().unwrap(),
                "--check",
                "--target",
                target,
                "--lib-dir",
                lib_dir,
            ])
            .output()
            .expect("spawn dark");
        assert!(
            out.status.success(),
            "target {target} check failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
