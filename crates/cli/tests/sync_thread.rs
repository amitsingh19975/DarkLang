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
use std.sync.{
    Arc,
    Mutex,
    Latch,
    Barrier,
    Semaphore,
    Condvar,
    Once,
    SignalTree,
    SpscQueue,
    MpmcQueue,
    MpscQueue,
    WorkStealDeque,
    LockFreeStack,
    bounded,
    unbounded,
}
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

    // 7. SignalTree(64) multi-threaded producer/consumer using blocking signalNext() & acquire()
    st := SignalTree(64).new()
    stProduced := Atomic(i64).new(0)
    stConsumed := Atomic(i64).new(0)
    stTarget :: 400i64
    thread.scope { |s|
        // 2 producers calling blocking signalNext() (automatically parks when full)
        p: i64 = 0
        while p < 2 {
            s.spawn {
                n: i64 = 0
                while n < 200 {
                    _ = st.signalNext()
                    _ = stProduced.fetchAdd(1, .seqCst)
                    n += 1
                }
            }
            p += 1
        }
        // 2 consumers calling blocking acquire() (automatically parks when empty)
        c: i64 = 0
        while c < 2 {
            s.spawn {
                taken: i64 = 0
                while taken < 200 {
                    _ = st.acquire()
                    _ = stConsumed.fetchAdd(1, .seqCst)
                    taken += 1
                }
            }
            c += 1
        }
    }
    assert(stProduced.load() == stTarget)
    assert(stConsumed.load() == stTarget)
    assert(st.isEmpty())

    // 8. Lock-free containers under real multi-threaded contention
    // 8a. SpscQueue(i64, 64): 1 producer x 1 consumer (1000 items, exact FIFO order)
    spsc := SpscQueue(i64, 64).new()
    spscSum := Atomic(i64).new(0)
    thread.scope { |s|
        s.spawn {
            i: i64 = 1
            while i <= 1000 {
                while spsc.tryPush(i) is .err(_) {}
                i += 1
            }
        }
        s.spawn {
            expected: i64 = 1
            acc: i64 = 0
            while expected <= 1000 {
                if spsc.tryPop() is .some(v) {
                    assert(v == expected)
                    acc += v
                    expected += 1
                }
            }
            spscSum.store(acc, .seqCst)
        }
    }
    assert(spscSum.load() == 500_500 && spsc.isEmpty())

    // 8b. MpmcQueue(i64, 32): 2 producers x 2 consumers (2 * 500 = 1000 items)
    mpmc := MpmcQueue(i64, 32).new()
    mpmcSum := Atomic(i64).new(0)
    mpmcRemaining := Atomic(i64).new(1000)
    thread.scope { |s|
        p: i64 = 0
        while p < 2 {
            s.spawn {
                i: i64 = 1
                while i <= 500 {
                    while mpmc.tryPush(i) is .err(_) {}
                    i += 1
                }
            }
            p += 1
        }
        c: i64 = 0
        while c < 2 {
            s.spawn {
                acc: i64 = 0
                for {
                    if mpmc.tryPop() is .some(v) {
                        acc += v
                        _ = mpmcRemaining.fetchSub(1, .seqCst)
                    } else if mpmcRemaining.load(.seqCst) <= 0 {
                        break
                    }
                }
                _ = mpmcSum.fetchAdd(acc, .seqCst)
            }
            c += 1
        }
    }
    assert(mpmcSum.load() == 250_500 && mpmc.isEmpty())

    // 8c. MpscQueue(i64): 4 producers x 1 consumer (4 * 250 = 1000 items)
    mpsc := MpscQueue(i64).new()
    mpscSum := Atomic(i64).new(0)
    thread.scope { |s|
        p: i64 = 0
        while p < 4 {
            s.spawn {
                i: i64 = 1
                while i <= 250 {
                    mpsc.push(i)
                    i += 1
                }
            }
            p += 1
        }
        s.spawn {
            got: i64 = 0
            acc: i64 = 0
            while got < 1000 {
                if mpsc.tryPop() is .some(v) {
                    acc += v
                    got += 1
                }
            }
            mpscSum.store(acc, .seqCst)
        }
    }
    assert(mpscSum.load() == 125_500 && mpsc.isEmpty())

    // 8d. WorkStealDeque(i64, 256): 1 owner + 2 thieves stealing concurrently
    ws := WorkStealDeque(i64, 256).new()
    wsSum := Atomic(i64).new(0)
    wsDone := Atomic(bool).new(false)
    thread.scope { |s|
        // 2 thieves
        th: i64 = 0
        while th < 2 {
            s.spawn {
                acc: i64 = 0
                for {
                    if ws.steal() is .some(v) {
                        acc += v
                    } else if wsDone.load(.acquire) && ws.isEmpty() {
                        break
                    }
                }
                _ = wsSum.fetchAdd(acc, .seqCst)
            }
            th += 1
        }
        // Owner pushes 500 items and pops some locally
        ownerAcc: i64 = 0
        i: i64 = 1
        while i <= 500 {
            while ws.tryPush(i) is .err(_) {
                if ws.tryPop() is .some(v) {
                    ownerAcc += v
                }
            }
            if (i % 3) == 0 {
                if ws.tryPop() is .some(v) {
                    ownerAcc += v
                }
            }
            i += 1
        }
        while ws.tryPop() is .some(v) {
            ownerAcc += v
        }
        wsDone.store(true, .release)
        _ = wsSum.fetchAdd(ownerAcc, .seqCst)
    }
    assert(wsSum.load() == 125_250 && ws.isEmpty())

    // 8e. LockFreeStack(i64, 64): 2 producers x 2 consumers with ABA-free DWCAS
    lfStack := LockFreeStack(i64, 64).new()
    lfSum := Atomic(i64).new(0)
    lfRemaining := Atomic(i64).new(800)
    thread.scope { |s|
        p: i64 = 0
        while p < 2 {
            s.spawn {
                i: i64 = 1
                while i <= 400 {
                    while lfStack.tryPush(i) is .err(_) {}
                    i += 1
                }
            }
            p += 1
        }
        c: i64 = 0
        while c < 2 {
            s.spawn {
                acc: i64 = 0
                for {
                    if lfStack.tryPop() is .some(v) {
                        acc += v
                        _ = lfRemaining.fetchSub(1, .seqCst)
                    } else if lfRemaining.load(.seqCst) <= 0 {
                        break
                    }
                }
                _ = lfSum.fetchAdd(acc, .seqCst)
            }
            c += 1
        }
    }
    assert(lfSum.load() == 160_400 && lfStack.isEmpty())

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

const IDENTITY_SRC: &str = r#"
thread :: use std.thread

main :: fn() -> i32 {
    assert(thread.isMain())
    thread.setName("main loop")
    assert(thread.name().view() == "main loop")
    mine := thread.currentId()

    // another thread is not the main one, has its own id and name, and a long name is cut between characters
    h := thread.spawn {
        assert(!thread.isMain())
        thread.setName("ééééééééééééééééééééééééééééééééééééééééé")
        n := thread.name()
        assert(n.len() > 0usize && n.len() <= 63usize && n.len() % 2usize == 0usize)
        thread.currentId()
    }
    assert(h.join() != mine)
    assert(thread.name().view() == "main loop")
    return 0i32
}
"#;

#[test]
fn main_thread_and_thread_names() {
    for mode in ["--no-jit", "--jit-eager"] {
        run_dark("thread_identity", IDENTITY_SRC, mode);
    }
}

/// The platform branches are only checked in full when their bodies are built, so each is compiled to assembly.
#[test]
fn thread_identity_compiles_for_every_platform() {
    let dir = std::env::temp_dir().join(format!("dark-thread-targets-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, IDENTITY_SRC).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for target in [
        "aarch64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-linux-android",
        "x86_64-unknown-freebsd",
        "x86_64-unknown-netbsd",
        "x86_64-pc-windows-msvc",
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--target", target, "--emit-asm"])
            .arg(dir.join(format!("{target}.s")))
            .output()
            .unwrap();
        assert!(out.status.success(), "{target}:\n{}", String::from_utf8_lossy(&out.stderr));
    }
    std::fs::remove_dir_all(&dir).ok();
}
