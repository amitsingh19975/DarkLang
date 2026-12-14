//! Real multi-threaded OS tests for `std.thread` and `std.sync` (`Mutex`, `Latch`, `Barrier`,
//! `Semaphore`, `Condvar`, `Once`) under both AOT (`--no-jit`) and JIT (`--jit-eager`).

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

const MULTITHREAD_SRC: &str = r#"
use std.collections.{ Dict }
use std.core.atomic.{ Atomic, Ordering }
use std.core.time.{ Duration }
use std.io.{ println }
use std.sync.{ Arc, Mutex, Latch, Barrier, Semaphore, Condvar, Once, bounded, unbounded }
thread :: use std.thread

Shared :: struct: Send, Sync {
    mtx: Mutex(i64),
    latch: Latch,
    barrier: Barrier,
    leaders: Atomic(i64),
    once: Once,
    onceCount: Atomic(i64),
    sem: Semaphore,
    cvMtx: Mutex(bool),
    cv: Condvar,
}

main :: fn() -> i32 {
    assert(thread.availableParallelism() >= 1usize)
    assert(thread.currentId() != 0usize)

    // 1. Unscoped zero-capture `thread.spawn { ... }`
    h0 := thread.spawn { 40i64 + 2i64 }
    assert(h0.join() == 42i64)

    // 2. Unscoped `thread.spawn(move { ... })` transferring owned Dict + Copy values + Arc(Mutex(i64))
    owned := Dict(i64, i64).new()
    owned.insert(1i64, 99i64)
    bias: i64 = 1
    h1 := thread.spawn(move { (owned.get(1i64) ?? 0i64) + bias })
    assert(h1.join() == 100i64)

    arcMtx := Arc(Mutex(i64)).new(Mutex(i64).new(10i64))
    arcClone := arcMtx.clone()
    h2 := thread.spawn(move {
        g := arcClone.lock()
        g.* += 32i64
        return g.*
    })
    assert(h2.join() == 42i64)
    assert(arcMtx.with(fn(v: inout i64) -> i64 = v) == 42i64)

    // 3. Scoped `thread.scope` borrowing stack `: ~Move` primitives directly (zero Ptr/unsafe!)
    shared := Shared.{
        mtx = Mutex(i64).new(0),
        latch = Latch.new(4u32),
        barrier = Barrier.new(4u32),
        leaders = Atomic(i64).new(0),
        once = Once.new(),
        onceCount = Atomic(i64).new(0),
        sem = Semaphore.new(2u32),
        cvMtx = Mutex(bool).new(false),
        cv = Condvar.new(),
    }

    thread.scope { |s|
        t: i64 = 0
        while t < 4 {
            s.spawn {
                // Contended Mutex: 10_000 increments per thread (4 threads -> 40_000)
                i: i64 = 0
                while i < 10_000 {
                    {
                        g := shared.mtx.lock()
                        g.* += 1
                    }
                    i += 1
                }

                // Once: called concurrently by all 4 threads, must execute body exactly once
                shared.once.call(fn() {
                    _ = shared.onceCount.fetchAdd(1, .seqCst)
                })

                // Reusable Barrier: 2 phases across 4 threads -> exactly 2 leaders total
                if shared.barrier.arriveAndWait() {
                    _ = shared.leaders.fetchAdd(1, .seqCst)
                }
                if shared.barrier.arriveAndWait() {
                    _ = shared.leaders.fetchAdd(1, .seqCst)
                }

                // Semaphore: acquire and release
                {
                    permit := shared.sem.acquirePermit()
                    thread.yieldNow()
                    _ = permit
                }

                // Latch: signal completion
                shared.latch.countDown()
            }
            t += 1
        }
        shared.latch.wait()
    }

    assert(shared.mtx.getMut() == 40_000)
    assert(shared.onceCount.load() == 1)
    assert(shared.leaders.load() == 2)
    assert(shared.barrier.generation() == 2u32)
    assert(shared.sem.availablePermits() == 2u32)

    // 4. Condvar.waitWhile handoff across scoped threads
    thread.scope { |s|
        s.spawn {
            thread.sleep(Duration.fromMillis(5u64))
            {
                g := shared.cvMtx.lock()
                g.* = true
            }
            shared.cv.notifyOne()
        }
        g := shared.cvMtx.lock()
        shared.cv.waitWhile(&g, fn(ready: in bool) -> bool = !ready)
        assert(g.*)
    }

    // 5. Bounded lock-free Vyukov MPMC channel: 4 producers x 2 consumers with heavy backpressure (cap = 8)
    bch := bounded(i64, 8)
    totalSum := Atomic(i64).new(0)
    prodDone := Latch.new(4u32)
    thread.scope { |s|
        // 2 consumers draining concurrently via `bch.rx.recv()`
        c: i64 = 0
        while c < 2 {
            s.spawn {
                localSum: i64 = 0
                running := true
                while running {
                    r := bch.rx.recv()
                    if r is .ok(v) {
                        localSum += v
                    } else {
                        running = false
                    }
                }
                _ = totalSum.fetchAdd(localSum, .seqCst)
            }
            c += 1
        }
        // 4 producers each sending 1..=1000 (sum = 500_500 each -> 2_002_000 total)
        p: i64 = 0
        while p < 4 {
            s.spawn {
                i: i64 = 1
                while i <= 1000 {
                    assert(bch.tx.send(i) is .ok(_))
                    i += 1
                }
                prodDone.countDown()
            }
            p += 1
        }
        prodDone.wait()
        bch.tx.close()
    }
    assert(totalSum.load() == 2_002_000)

    // 6. Unbounded MPMC channel: 4 producers x 1 consumer
    uch := unbounded(i64)
    uDone := Latch.new(4u32)
    uSum := Atomic(i64).new(0)
    thread.scope { |s|
        s.spawn {
            acc: i64 = 0
            running := true
            while running {
                r := uch.rx.recv()
                if r is .ok(v) {
                    acc += v
                } else {
                    running = false
                }
            }
            _ = uSum.fetchAdd(acc, .seqCst)
        }
        p: i64 = 0
        while p < 4 {
            s.spawn {
                i: i64 = 1
                while i <= 500 {
                    assert(uch.tx.send(i) is .ok(_))
                    i += 1
                }
                uDone.countDown()
            }
            p += 1
        }
        uDone.wait()
        uch.tx.close()
    }
    assert(uSum.load() == 501_000)

    println("sync_thread_ok")
    return 0
}
"#;

#[test]
fn multithreaded_sync_and_thread_work() {
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("sync-thread", MULTITHREAD_SRC, mode);
        assert!(out.contains("sync_thread_ok"), "{mode}: {out}");
    }
}
