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
use std.collections.Vec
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
        _ = async.spawnBlocking { 42i64 }
        async.consumeBudget()
        async.timeout(10ms) { work(5i64) }
    }
    _ = async.runMulti(2usize) { |pool|
        pool.submit { 7i64 }
    }
    _ = async.runShards(2usize) { |sid|
        async.yieldNow()
        sid.to(i64)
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
fn a_loan_conflict_is_reported_in_source_terms() {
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
        rest := self.ready.asSlice()
        self.ready.clear()
        if self.readyHead >= rest.len() {
            return .none
        }
        return .some(rest[self.readyHead])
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

    assert!(!out.status.success(), "expected the borrow to be refused");
    let stderr = String::from_utf8_lossy(&out.stderr);
    // (the front end says it first: the IR's `E176` check of the same borrow is not reached)
    assert!(stderr.contains("E324"), "expected E324 in stderr:\n{stderr}");
    assert!(
        stderr.contains("cannot use borrowed view `rest` after `self` was mutated") && stderr.contains("self.ready.clear()"),
        "expected the view, the owner and the call named in Dark source terms in stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("{borrow}") && !stderr.contains("@__$") && !stderr.contains("%"),
        "IR leaked into the diagnostic:\n{stderr}"
    );
}

#[test]
fn async_timers_timeout_and_tcp_reactor_work() {
    run_dark(
        r#"
use std.collections.Vec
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

#[test]
fn async_sync_primitives_work() {
    run_dark(
        r#"
use std.collections.Vec
use std.core.assert.assert
use std.core.ptr.Ptr
use std.sync.channel.{ bounded, Sender, Receiver }
use std.sync.latch.Latch
use std.sync.mutex.Mutex
use std.sync.semaphore.Semaphore
use std.time.ms
async :: use std.async

producer :: fn(in tx: Sender(i64), n: i64) -> i64 {
    i: i64 = 0i64
    while i < n {
        match tx.send(i) {
            .ok(_) => {}
            .err(_) => return -1i64,
        }
        i += 1i64
    }
    tx.close()
    return n
}

consumer :: fn(in rx: Receiver(i64)) -> i64 {
    sum: i64 = 0i64
    while rx.recv() is .ok(v) {
        sum = sum + v
    }
    return sum
}

mutexWorker :: fn(mPtr: Ptr(Mutex(i64)), iters: i64) -> i64 {
    i: i64 = 0i64
    while i < iters {
        g := unsafe { mPtr.*.lock() }
        cur := g.*
        async.yieldNow()
        g.* = cur + 1i64
        i += 1i64
    }
    return iters
}

semWorker :: fn(sPtr: Ptr(Semaphore), activePtr: Ptr(i64), maxPtr: Ptr(i64)) -> i64 {
    unsafe { sPtr.*.acquire() }
    cur := unsafe { activePtr.read() } + 1i64
    unsafe { activePtr.write(cur) }
    if cur > unsafe { maxPtr.read() } {
        unsafe { maxPtr.write(cur) }
    }
    async.sleep(10ms)
    unsafe { activePtr.write(unsafe { activePtr.read() } - 1i64) }
    unsafe { sPtr.*.release() }
    return 1i64
}

main :: fn() {
    // 1. Unified std.sync.Latch inside async.run (single thread, zero OS futex block!)
    latchOk := async.run {
        latch := Latch.new(2u32)
        lPtr := Ptr.of(latch)
        pair := async.all(
            {
                unsafe { lPtr.*.wait() }
                100i64
            },
            {
                async.yieldNow()
                unsafe { lPtr.*.countDown() }
                async.yieldNow()
                unsafe { lPtr.*.countDown() }
                200i64
            },
        )
        pair.0 == 100i64 && pair.1 == 200i64
    }
    assert(latchOk)

    // 2. Unified std.sync.Semaphore: caps concurrency at 2 across 4 tasks
    semOk := async.run {
        sem := Semaphore.new(2u32)
        active: i64 = 0i64
        maxActive: i64 = 0i64
        sPtr := Ptr.of(sem)
        aPtr := Ptr.of(active)
        mPtr := Ptr.of(maxActive)
        done := async.scope { |s|
            t1 := s.async { semWorker(sPtr, aPtr, mPtr) }
            t2 := s.async { semWorker(sPtr, aPtr, mPtr) }
            t3 := s.async { semWorker(sPtr, aPtr, mPtr) }
            t4 := s.async { semWorker(sPtr, aPtr, mPtr) }
            t1.await() + t2.await() + t3.await() + t4.await()
        }
        assert(done == 4i64)
        assert(maxActive == 2i64)
        assert(active == 0i64)
        assert(sem.availablePermits() == 2u32)
        true
    }
    assert(semOk)

    // 3. Unified std.sync.Mutex: RAII MutexGuard held across async.yieldNow()!
    mutexOk := async.run {
        m := Mutex(i64).new(0i64)
        mPtr := Ptr.of(m)
        pair := async.all(
            { mutexWorker(mPtr, 25i64) },
            { mutexWorker(mPtr, 25i64) },
        )
        assert(pair.0 == 25i64 && pair.1 == 25i64)
        g := m.lock()
        assert(g.* == 50i64)
        true
    }
    assert(mutexOk)

    // 4. Unified std.sync.channel.bounded: backpressure (cap = 2, 20 items) + close + recvTimeout!
    chanOk := async.run {
        ch := bounded(i64, 2usize)
        pair := async.all(
            { producer(ch.tx, 20i64) },
            { consumer(ch.rx) },
        )
        assert(pair.0 == 20i64)
        assert(pair.1 == 190i64)

        // recvTimeout on empty open bounded channel uses async timer wheel (zero OS thread block!)
        ch2 := bounded(i64, 2usize)
        timedOut := ch2.rx.recvTimeout(15ms)
        assert(timedOut is .err(.timeout))
        true
    }
    assert(chanOk)
}
"#,
    );
}

#[test]
fn async_spawn_blocking_and_run_multi_work() {
    run_dark(
        r#"
use std.collections.Vec
use std.core.assert.assert
use std.time.{ Stopwatch, ms }
async :: use std.async
thread :: use std.thread

main :: fn() {
    mainTid := thread.currentId()

    // 1. spawnBlocking runs on a separate OS thread without stalling sibling async timers!
    pair := async.run {
        async.all(
            {
                async.spawnBlocking {
                    thread.sleep(30ms)
                    wid := thread.currentId()
                    if wid != mainTid { 100i64 } else { 0i64 }
                }
            },
            {
                // Runs concurrently on the async reactor while spawnBlocking sleeps on its OS thread.
                async.sleep(5ms)
                async.sleep(5ms)
                23i64
            },
        )
    }
    assert(pair.0 == 100i64)
    assert(pair.1 == 23i64)

    // 2. runMulti + reusable Pool: 4 parallel blocking jobs across 2 OS worker threads.
    sw := Stopwatch.start()
    total := async.runMulti(2usize) { |pool|
        assert(pool.workerCount() == 2usize)
        async.scope { |s|
            t1 := s.async {
                pool.submit {
                    thread.sleep(20ms)
                    10i64
                }
            }
            t2 := s.async {
                pool.submit {
                    thread.sleep(20ms)
                    20i64
                }
            }
            t3 := s.async {
                pool.submit {
                    thread.sleep(20ms)
                    30i64
                }
            }
            t4 := s.async {
                pool.submit {
                    thread.sleep(20ms)
                    40i64
                }
            }
            t1.await() + t2.await() + t3.await() + t4.await()
        }
    }
    assert(total == 100i64)
    // 4 x 20ms jobs on 2 workers take ~40ms (strictly >= 35ms, far less than sequential 80ms).
    assert(sw.elapsed().asNanos() >= 35_000_000u128)
}
"#,
    );
}

#[test]
fn async_fair_scheduling_budget_and_shards_work() {
    run_dark(
        r#"
use std.collections.Vec
use std.core.assert.assert
use std.core.ptr.Ptr
use std.sync.channel.bounded
use std.time.{ Stopwatch, ms }
async :: use std.async
thread :: use std.thread

main :: fn() {
    // 1. Periodic non-blocking poll prevents timer starvation under continuous yieldNow() spin!
    timerFairOk := async.run {
        done: bool = false
        donePtr := Ptr.of(done)
        spins: i64 = 0i64
        spinsPtr := Ptr.of(spins)
        pair := async.all(
            {
                while !unsafe { donePtr.read() } {
                    unsafe { spinsPtr.write(spinsPtr.read() + 1i64) }
                    async.yieldNow()
                }
                1i64
            },
            {
                async.sleep(15ms)
                unsafe { donePtr.write(true) }
                2i64
            },
        )
        pair.0 == 1i64 && pair.1 == 2i64 && spins > 0i64
    }
    assert(timerFairOk)

    // 2. Periodic non-blocking poll prevents remote worker starvation under continuous yieldNow() spin!
    remoteFairOk := async.run {
        done: bool = false
        donePtr := Ptr.of(done)
        pair := async.all(
            {
                while !unsafe { donePtr.read() } {
                    async.yieldNow()
                }
                10i64
            },
            {
                v := async.spawnBlocking {
                    thread.sleep(10ms)
                    42i64
                }
                unsafe { donePtr.write(true) }
                v
            },
        )
        pair.0 == 10i64 && pair.1 == 42i64
    }
    assert(remoteFairOk)

    // 3. Cooperative budget (128 ops) forces a tight ready-only channel drain loop to yield to siblings!
    coopOk := async.run {
        ch := bounded(i64, 300usize)
        i: i64 = 0i64
        while i < 300i64 {
            _ = ch.tx.trySend(i)
            i += 1i64
        }
        peerRanAt: i64 = -1i64
        peerPtr := Ptr.of(peerRanAt)
        drained: i64 = 0i64
        drainedPtr := Ptr.of(drained)
        pair := async.all(
            {
                // Tight loop of 300 immediately-ready recvs (never blocks on futex!).
                // Cooperative budget must yield around recv #128 so sibling runs mid-loop.
                k: i64 = 0i64
                sum: i64 = 0i64
                while k < 300i64 {
                    match ch.rx.recv() {
                        .ok(v) => {
                            sum += v
                            k += 1i64
                            unsafe { drainedPtr.write(k) }
                        }
                        .err(_) => break,
                    }
                }
                sum
            },
            {
                // Observe how many items task 0 had drained before we got scheduled.
                unsafe { peerPtr.write(drainedPtr.read()) }
                1i64
            },
        )
        assert(pair.0 == 44850i64 && pair.1 == 1i64)
        // Sibling ran BEFORE task 0 finished all 300 ready recvs!
        peerRanAt >= 0i64 && peerRanAt < 300i64
    }
    assert(coopOk)

    // 4. Thread-per-core async.runShards: 4 independent lock-free async runtimes in parallel!
    sw := Stopwatch.start()
    results := async.runShards(4usize) { |sid|
        pair := async.all(
            {
                async.sleep(15ms)
                sid.to(i64) * 10i64
            },
            {
                async.yieldNow()
                sid.to(i64) + 1i64
            },
        )
        pair.0 + pair.1
    }
    assert(results.len() == 4usize)
    assert(results[0usize] == 1i64)
    assert(results[1usize] == 12i64)
    assert(results[2usize] == 23i64)
    assert(results[3usize] == 34i64)
    // 4 shards sleeping 15ms in parallel take ~15-30ms (not 60ms sequential).
    assert(sw.elapsed().asNanos() >= 12_000_000u128)
}
"#,
    );
}

#[test]
fn async_fs_and_process_pipes_work() {
    run_dark(
        r#"
use std.collections.Vec
use std.core.assert.assert
use std.core.ptr.Ptr
use std.string.String
use std.time.{ Stopwatch, ms }
async :: use std.async
fs :: use std.fs
process :: use std.process

main :: fn() {
    // 1. Command.output() runs concurrently on the OS reactor while a sibling async timer fires!
    procOk := async.run {
        siblingTicked: i64 = 0i64
        tickPtr := Ptr.of(siblingTicked)
        pair := async.all(
            {
                cmd := process.Command.new("/bin/sh")
                cmd.arg("-c")
                cmd.arg("sleep 0.04; printf hello; printf oops >&2")
                match cmd.output() {
                    .ok(o) => {
                        okOut := match String.fromUtf8(o.stdout.asSlice()) {
                            .ok(s) => s.view() == "hello",
                            .err(_) => false,
                        }
                        okErr := match String.fromUtf8(o.stderr.asSlice()) {
                            .ok(s) => s.view() == "oops",
                            .err(_) => false,
                        }
                        o.status.success() && okOut && okErr
                    }
                    .err(_) => false,
                }
            },
            {
                async.sleep(10ms)
                unsafe { tickPtr.write(1i64) }
                true
            },
        )
        pair.0 && pair.1 && siblingTicked == 1i64
    }
    assert(procOk)

    // 2. Interactive non-blocking pipes: Child.takeStdin() + Child.takeStdout() over `cat`!
    pipeOk := async.run {
        cmd := process.Command.new("/bin/cat")
        cmd.stdin(.piped)
        cmd.stdout(.piped)
        child := match cmd.spawn() {
            .ok(c) => c,
            .err(_) => panic("spawn cat failed"),
        }
        stdinFile := match child.takeStdin() {
            .some(f) => f,
            .none => panic("missing stdin"),
        }
        stdoutFile := match child.takeStdout() {
            .some(f) => f,
            .none => panic("missing stdout"),
        }
        inFd := stdinFile.asFd()
        outFd := stdoutFile.asFd()
        pair := async.all(
            {
                async.sleep(10ms)
                _ = inFd.writeAll("ping-pipe".asBytes())
                true
            },
            {
                buf := Vec(u8).withCapacity(64usize)
                spare := buf.spareCapacity()
                got := match outFd.read(out spare) {
                    .ok(sl) => sl.len(),
                    .err(_) => 0usize,
                }
                got == 9usize
            },
        )
        _ = stdinFile.close()
        _ = stdoutFile.close()
        stOk := match child.wait() {
            .ok(st) => st.success(),
            .err(_) => false,
        }
        pair.0 && pair.1 && stOk
    }
    assert(pipeOk)

    // 3. std.fs read/write/pread inside async.run (cooperative budget, zero errors)
    fsOk := async.run {
        path := "/tmp/dark_async_fs_test.txt"
        _ = fs.write(path, "hello-async-fs")
        got := match fs.readToString(path) {
            .ok(s) => s.view() == "hello-async-fs",
            .err(_) => false,
        }
        preadOk := match fs.File.open(path) {
            .ok(f) => {
                pbuf := Vec(u8).withCapacity(5usize)
                pspare := pbuf.spareCapacity()
                ok := match f.pread(out pspare, 6u64) {
                    .ok(sl) => match String.fromUtf8(sl) {
                        .ok(s) => s.view() == "async",
                        .err(_) => false,
                    },
                    .err(_) => false,
                }
                _ = f.close()
                ok
            }
            .err(_) => false,
        }
        _ = fs.removeFile(path)
        got && preadOk
    }
    assert(fsOk)
}
"#,
    );
}

#[test]
fn async_hybrid_pool_handle_and_work_stealing_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.core.atomic.{ Atomic }
use std.core.ptr.Ptr
async :: use std.async
thread :: use std.thread

main :: fn() {
    // 1. Nested `submit` inside a 1-worker pool via `currentPool()` — must push to local
    //    `WorkStealDeque` and help drain without deadlocking!
    p1 := async.Pool.new(1usize)
    nested1 := p1.submit {
        match async.currentPool() {
            .some(h) => {
                assert(h.workerCount() == 1usize)
                inner := h.submit { 21i64 }
                inner * 2i64
            }
            .none => -1i64,
        }
    }
    assert(nested1 == 42i64)
    assert(async.currentPool().isNone())

    // 2. External OS threads submitting concurrently via `Copy + Send + Sync` `PoolHandle`,
    //    plus nested submits inside workers exercising work-stealing across 3 workers.
    p3 := async.Pool.new(3usize)
    h3 := p3.handle()
    total := Atomic(i64).new(0i64)
    totalAddr := Ptr.of(total).addr()

    t1 := thread.spawn {
        i: i64 = 1i64
        while i <= 16i64 {
            v := i
            got := h3.submit {
                match async.currentPool() {
                    .some(h) => h.submit { v },
                    .none => -1000i64,
                }
            }
            _ = unsafe { Ptr(u8).fromAddr(totalAddr).cast(Atomic(i64)).*.fetchAdd(got, .relaxed) }
            i += 1i64
        }
    }
    t2 := thread.spawn {
        i: i64 = 17i64
        while i <= 32i64 {
            v := i
            got := h3.submit { v }
            _ = unsafe { Ptr(u8).fromAddr(totalAddr).cast(Atomic(i64)).*.fetchAdd(got, .relaxed) }
            i += 1i64
        }
    }
    t1.join()
    t2.join()
    // Sum of 1..=32 = 528.
    assert(total.load(.acquire) == 528i64)

    // 3. `runMulti` with concurrent async tasks + lock-free MPSC remote wakeup inbox.
    sum := async.runMulti(3usize) { |pool|
        ph := pool.handle()
        async.scope { |s|
            a := s.async { ph.submit { 100i64 } }
            b := s.async { ph.submit { 200i64 } }
            c := s.async { ph.submit { 300i64 } }
            d := s.async {
                ph.submit {
                    match async.currentPool() {
                        .some(h) => h.submit { 400i64 },
                        .none => -1i64,
                    }
                }
            }
            a.await() + b.await() + c.await() + d.await()
        }
    }
    assert(sum == 1000i64)
}
"#,
    );
}
