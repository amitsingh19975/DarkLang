//! End-to-end integration tests for first-class `-> Coroutine(Y)` + `yield` syntax
//! (captured parameters, `for` loops, early `return`, `reset`, delegation, VM & JIT,
//! and cross-target checking including `wasm32-unknown-wasi`).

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
use std.coro.Coroutine

// 1. Multi-yield straight-line coroutine (no trailing `return` required!)
threeValues :: fn() -> Coroutine(i64) {
    yield 10i64
    yield 20i64
    yield 30i64
}

// 2. Parameterized loop generator (captures `n: i64` in inline frame header!)
squares :: fn(n: i64) -> Coroutine(i64) {
    i: i64 = 0i64
    while i < n {
        yield i * i
        i += 1i64
    }
}

// 3. Coroutine with early `return`
upToLimit :: fn(limit: i64) -> Coroutine(i64) {
    i: i64 = 1i64
    while true {
        if i > limit {
            return
        }
        yield i
        i += 1i64
    }
}

// 4. Infinite Fibonacci generator
fibs :: fn() -> Coroutine(i64) {
    a: i64 = 0i64
    b: i64 = 1i64
    while true {
        yield a
        nxt := a + b
        a = b
        b = nxt
    }
}

main :: fn() {
    // Straight-line 3 yields + exhaustion + reset
    g1 := threeValues()
    assert((g1.next() ?? -1i64) == 10i64)
    assert((g1.next() ?? -1i64) == 20i64)
    assert((g1.next() ?? -1i64) == 30i64)
    assert(g1.next().isNone())
    assert(g1.isDone())
    assert(g1.next().isNone())

    g1.reset()
    assert(!g1.isDone())
    assert((g1.next() ?? -1i64) == 10i64)

    // Parameterized loop generator consumed with `for` (0 + 1 + 4 + 9 + 16 = 30)
    sum: i64 = 0i64
    for x in squares(5i64) {
        sum += x
    }
    assert(sum == 30i64)

    // Early `return` inside generator (1 + 2 + 3 + 4 = 10)
    limSum: i64 = 0i64
    for x in upToLimit(4i64) {
        limSum += x
    }
    assert(limSum == 10i64)

    // Infinite Fibonacci generator: 0, 1, 1, 2, 3, 5, 8 -> sum of first 7 = 20
    fibSum: i64 = 0i64
    count: i64 = 0i64
    for f in fibs() {
        fibSum += f
        count += 1i64
        if count == 7i64 {
            break
        }
    }
    assert(fibSum == 20i64)

    // 5. Iterator adapters & consumers directly on `~Move` Coroutine (both rvalues and lvalues)
    enumSum: i64 = 0i64
    for (idx, val) in squares(4i64).enumerate() {
        enumSum = enumSum + idx.to(i64, .wrap) * 10i64 + val
    }
    // (0*10+0) + (1*10+1) + (2*10+4) + (3*10+9) = 0 + 11 + 24 + 39 = 74
    assert(enumSum == 74i64)

    // Chained adapters: fibs().take(7).filter(even).map(*2).sum()
    // fibs(7) = 0, 1, 1, 2, 3, 5, 8 -> even: 0, 2, 8 -> *2: 0, 4, 16 -> sum = 20
    chainSum := fibs()
        .take(7usize)
        .filter({ |x: i64| x % 2i64 == 0i64 })
        .map({ |x: i64| x * 2i64 })
        .sum()
    assert(chainSum == 20i64)

    assert(squares(5i64).count() == 5usize)
    assert(squares(5i64).sum() == 30i64)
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
use std.coro.Coroutine

count :: fn(n: i64) -> Coroutine(i64) {
    i: i64 = 0i64
    while i < n {
        yield i
        i += 1i64
    }
}

main :: fn() {
    g := count(3i64)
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
