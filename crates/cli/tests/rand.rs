//! Integration and cross-target tests for `std.rand` under both VM (`--no-jit`) and JIT (`--jit-eager`).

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

const RAND_SRC: &str = r#"
use std.io.{ println }
rand :: use std.rand

main :: fn() -> i64 {
    // 1. Deterministic SplitMix64 & Xoshiro256PlusPlus
    a := rand.SplitMix64.fromSeed(12345u64)
    b := rand.SplitMix64.fromSeed(12345u64)
    assert(a.nextU64() == b.nextU64())
    assert(a.nextU32() == b.nextU32())

    r1 := rand.DefaultRng.fromSeed(42u64)
    r2 := rand.DefaultRng.fromSeed(42u64)
    assert(r1.nextU64() == r2.nextU64())
    assert(r1.nextU64() == r2.nextU64())

    // 2. jump() produces an independent non-identical stream
    r1.jump()
    assert(r1.nextU64() != r2.nextU64())

    // 3. Unbiased ranges, floats, bools, fillBytes
    i: i64 = 0
    while i < 200 {
        v := r1.range(-10, 10)
        assert(v >= -10 && v < 10)
        u := r1.rangeU64(5u64, 15u64)
        assert(u >= 5u64 && u < 15u64)
        f := r1.f64()
        assert(f >= 0.0 && f < 1.0)
        f32v := r1.f32()
        assert(f32v >= 0.0f32 && f32v < 1.0f32)
        rf := r1.rangeF64(-2.5, 3.5)
        assert(rf >= -2.5 && rf < 3.5)
        i += 1
    }
    assert(r1.chance(1.0))
    assert(!r1.chance(0.0))

    buf: [27]u8 = _
    filled := r1.fillBytes(out buf)
    nonZero := false
    bi: usize = 0usize
    while bi < filled.len() {
        if filled[bi] != 0u8 { nonZero = true }
        bi += 1usize
    }
    assert(nonZero)

    // 4. Fisher-Yates shuffle & choose
    arr: [8]i64 = [0, 1, 2, 3, 4, 5, 6, 7]
    sl: Slice(i64) = arr
    r1.shuffle(inout sl)
    sum: i64 = 0
    si: usize = 0usize
    while si < 8usize {
        sum += sl[si]
        si += 1usize
    }
    assert(sum == 28)
    assert(r1.choose(sl) is .some(_))

    // 5. OS CSPRNG (OsRng + DefaultRng.fromOs)
    osBuf: [32]u8 = _
    assert(rand.fillOsRandom(out osBuf) is .ok(_))
    osRng := rand.OsRng.new()
    x1 := osRng.nextU64()
    x2 := osRng.nextU64()
    assert(x1 != x2)

    osSeeded := match rand.DefaultRng.fromOs() {
        .ok(g) => g,
        .err(_) => return 10,
    }
    _ = osSeeded.nextU64()

    println("rand_ok")
    return 0
}
"#;

#[test]
fn rand_prngs_sampling_and_os_csprng_work() {
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("std-rand", RAND_SRC, mode);
        assert_eq!(out.lines().next(), Some("rand_ok"), "unexpected output in {mode}: {out}");
    }
}

#[test]
fn rand_cross_target_check_passes() {
    let check_src = r#"
rand :: use std.rand

main :: fn() -> i64 {
    r := rand.DefaultRng.fromSeed(42u64)
    r.jump()
    _ = r.nextU64()
    _ = r.nextU32()
    _ = r.bool()
    _ = r.f64()
    _ = r.f32()
    _ = r.range(-10, 10)
    _ = r.rangeU64(0u64, 100u64)
    _ = r.rangeF64(0.0, 1.0)
    buf: [16]u8 = _
    _ = r.fillBytes(out buf)
    osBuf: [16]u8 = _
    _ = rand.fillOsRandom(out osBuf)
    osRng := rand.OsRng.new()
    _ = osRng.nextU64()
    return 0
}
"#;
    let dir = std::env::temp_dir().join(format!("dark-rand-cross-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, check_src).unwrap();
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
            "std.rand --check failed for {triple}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
