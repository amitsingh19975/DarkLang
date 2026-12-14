//! End-to-end integration tests for `std.async` (zero-color Bubble-Up CPS coroutines,
//! cooperative interleaving, structured `async.scope`, cancellation, single-line combinators,
//! VM & JIT execution, and 5-target `--check` including `wasm32-unknown-wasi`).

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
    let dir = make_temp_dir("async_coro");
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
fn async_zero_color_coroutines_and_combinators_work() {
    run_dark(
        r#"
async :: use std.async
use std.core.assert.assert
use std.core.atomic.Atomic

// Plain colorless functions — NO `async fn`, NO `.await`!
leaf :: fn(x: i64) -> i64 {
    i: i64 = 0i64
    while i < 2i64 {
        async.yieldNow()
        i += 1i64
    }
    return x + 5i64
}

mid :: fn(x: i64) -> i64 {
    a := leaf(x)
    b := leaf(x + 10i64)
    return a + b
}

fastBranch :: fn() -> i64 {
    async.yieldNow()
    return 100i64
}

slowBranch :: fn() -> i64 {
    steps: i64 = 0i64
    while steps < 10i64 && !async.isCancelled() {
        async.yieldNow()
        steps += 1i64
    }
    return 999i64
}

runInterleaved :: fn() -> i64 {
    trace := Atomic(i64).new(0i64)
    async.scope { |s|
        s.launch {
            trace.store(trace.load() * 10i64 + 1i64)
            async.yieldNow()
            trace.store(trace.load() * 10i64 + 3i64)
        }
        s.launch {
            trace.store(trace.load() * 10i64 + 2i64)
            async.yieldNow()
            trace.store(trace.load() * 10i64 + 4i64)
        }
    }
    return trace.load()
}

main :: fn() {
    // 1. Works synchronously outside `async.run` (zero color!)
    syncRes := mid(10i64)
    assert(syncRes == 40i64)

    // 2. Works asynchronously inside `async.run` with multi-frame bubble-up suspend/resume!
    asyncRes := async.run { mid(10i64) }
    assert(asyncRes == 40i64)

    // 3. True cooperative interleaving of 2 concurrent tasks inside `async.scope`
    //    Task 1 appends 1, yields, appends 3; Task 2 appends 2, yields, appends 4.
    //    Exact round-robin trace: 1 -> 2 -> 3 -> 4 => 1234!
    traceVal := async.run { runInterleaved() }
    assert(traceVal == 1234i64)

    // 4. Single-line `async.all` combinator
    pair := async.run {
        async.all({ leaf(10i64) }, { leaf(20i64) })
    }
    assert(pair.0 == 15i64 && pair.1 == 25i64)

    // 5. `async.race` cancels the slower branch cooperatively
    winner := async.run {
        async.race({ fastBranch() }, { slowBranch() })
    }
    assert(winner == 100i64)
}
"#,
    );
}

#[test]
fn async_cross_target_check_passes() {
    let dir = make_temp_dir("async_target");
    let main_dk = dir.join("main.dk");
    std::fs::write(
        &main_dk,
        r#"
use std.time.ms
async :: use std.async

work :: fn(x: i64) -> i64 {
    async.yieldNow()
    async.sleep(1ms)
    return x * 2i64
}

main :: fn() {
    _ = async.run {
        _ = async.all({ work(21i64) }, { work(10i64) })
        async.timeout(10ms) { work(5i64) }
    }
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

#[test]
fn e176_loan_conflict_diagnostic_does_not_leak_ir() {
    let dir = std::env::temp_dir().join(format!(
        "dark_e176_diag_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("e176.dk");
    std::fs::write(
        &file,
        r#"
Queue :: struct {
    ready: Vec(Ptr(u8)),
    readyHead: usize,
}

extend Queue {
    dequeue :: fn(inout self) -> Option(Ptr(u8)) {
        if self.readyHead >= self.ready.len() {
            return .none
        }
        t := self.ready[self.readyHead]
        self.readyHead += 1usize
        return .some(t)
    }
}

main :: fn() -> i32 {
    q: Queue = .{ ready = Vec(Ptr(u8)).new(), readyHead = 0usize }
    _ := q.dequeue()
    return 0
}
"#,
    )
    .unwrap();

    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .args([
            "--lib-dir",
            lib_dir,
            "--run",
            "main",
            file.to_str().unwrap(),
        ])
        .output()
        .expect("spawn dark");
    let _ = std::fs::remove_dir_all(&dir);

    assert!(!out.status.success(), "expected E176 failure");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("E176"), "expected E176 in stderr:\n{stderr}");
    assert!(
        stderr.contains("`self.readyHead`"),
        "expected Dark source name `self.readyHead` in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("`self.ready[self.readyHead]`"),
        "expected Dark source name `self.ready[self.readyHead]` in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("{borrow}") && !stderr.contains("@__$") && !stderr.contains("%"),
        "IR leaked into E176 diagnostic:\n{stderr}"
    );
}

#[test]
fn async_timers_timeout_and_tcp_reactor_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.core.ptr.Ptr
use std.core.slice.Slice
use std.net.{ Ipv4Addr, SocketAddr, TcpListener, TcpStream }
use std.time.{ Duration, Instant, Stopwatch, ms }
async :: use std.async

runServer :: fn(in listener: TcpListener) -> bool {
    accepted := match listener.accept() {
        .ok(a) => a,
        .err(_) => return false,
    }
    buf: [32]u8 = _
    dst := unsafe { Slice(u8).fromRaw(Ptr.of(buf).cast(u8), 32usize) }
    got := match accepted.stream.read(out dst) {
        .ok(s) => s,
        .err(_) => return false,
    }
    if got.len() != 5usize {
        return false
    }
    match accepted.stream.writeAll(got) {
        .ok(_) => return true,
        .err(_) => return false,
    }
}

runClient :: fn(addr: SocketAddr) -> bool {
    // Yield once so the server parks on `accept()` in kqueue/epoll first!
    async.yieldNow()
    stream := match TcpStream.connect(addr) {
        .ok(s) => s,
        .err(_) => return false,
    }
    match stream.writeAll("hello".asBytes()) {
        .ok(_) => {}
        .err(_) => return false,
    }
    replyBuf: [32]u8 = _
    dst := unsafe { Slice(u8).fromRaw(Ptr.of(replyBuf).cast(u8), 32usize) }
    reply := match stream.read(out dst) {
        .ok(s) => s,
        .err(_) => return false,
    }
    return reply.len() == 5usize && reply[0usize] == 104u8 && reply[4usize] == 111u8
}

main :: fn() {
    // 1. Concurrent timers: 15ms finishes before 45ms on the binary min-heap timer wheel.
    sw := Stopwatch.start()
    pair := async.run {
        async.all(
            {
                async.sleep(45ms)
                Instant.now().rawNanos().to(u64, .wrap)
            },
            {
                async.sleep(15ms)
                Instant.now().rawNanos().to(u64, .wrap)
            },
        )
    }
    assert(pair.1 < pair.0)
    assert(sw.elapsed().asNanos() >= 40_000_000u128)

    // 2. async.timeout: fast task succeeds, slow task times out and is cancelled.
    gotFast := async.run {
        async.timeout(80ms) {
            async.sleep(5ms)
            42i64
        }
    }
    assert(gotFast is .some(v) && v == 42i64)

    gotSlow := async.run {
        async.timeout(15ms) {
            async.sleep(200ms)
            99i64
        }
    }
    assert(gotSlow.isNone())

    // 3. Single-threaded concurrent TCP server + client over OS-native kqueue/epoll reactor!
    // Zero threads, zero `async fn`, zero `.await`: regular `std.net` calls suspend on EAGAIN.
    listener := match TcpListener.bind(SocketAddr.v4(Ipv4Addr.localhost(), 0u16)) {
        .ok(l) => l,
        .err(_) => panic("bind failed"),
    }
    addr := match listener.localAddr() {
        .ok(a) => a,
        .err(_) => panic("localAddr failed"),
    }

    echoOk := async.run {
        res := async.all(
            { runServer(listener) },
            { runClient(addr) },
        )
        res.0 && res.1
    }
    assert(echoOk)

    // 4. async.timeout cancels a parked `listener.accept()` on kqueue/epoll!
    timedOutAccept := async.run {
        async.timeout(15ms) {
            match listener.accept() {
                .ok(_) => 1i64,
                .err(_) => 0i64,
            }
        }
    }
    assert(timedOutAccept.isNone())
}
"#,
    );
}
