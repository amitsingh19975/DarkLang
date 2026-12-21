//! Integration tests for `std.sync` (`Mutex`, `RwLock`, `Once`, `OnceLock`, `Rc`, `Arc`, `Condvar`)
//! and `std.thread`.

use std::path::Path;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    match fe.run(&[key]) {
        Outcome::Done => {}
        other => return Err(format!("frontend run did not finish: {other:?}; diags: {}", consumer.take())),
    }
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .ok_or_else(|| "no main".to_owned())?;
    let lowered = lower(&mut fe, &[main]).map_err(|e| format!("lower error: {e}; diags: {}", consumer.take()))?;
    let diags = consumer.take();
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_check_memory(true);
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[]).map_err(|e| format!("vm error: {e}"))
}

#[test]
fn sync_mutex_rwlock_once_rc_arc_work() {
    let src = r#"
use std.sync.{ Mutex, RwLock, Once, OnceLock, Semaphore, Latch, Barrier, Rc, Arc }

Counter :: struct {
    n: i64,
}

main :: fn() -> i64 {
    // 1. Mutex: guard + Deref + tryLock + with + getMut + intoInner
    m := Mutex(Counter).new(Counter.{ n = 10 })
    assert(!m.isLocked())
    {
        g := m.lock()
        assert(m.isLocked())
        assert(m.tryLock().isNone())
        g.n += 5
    }
    assert(!m.isLocked())
    r1 := m.with(fn(c: inout Counter) -> i64 {
        c.n += 7
        return c.n
    })
    assert(r1 == 22)
    m.getMut().n += 3
    prevCounter := m.replace(Counter.{ n = 0 })
    assert(prevCounter.n == 25)

    // 2. RwLock: concurrent reads, exclusive write, tryRead/tryWrite, readWith/writeWith
    rw := RwLock(i64).new(100)
    {
        rA := rw.read()
        rB := rw.read()
        assert(rw.tryWrite().isNone())
        assert(rA.* == 100 && rB.* == 100)
    }
    {
        w := rw.write()
        assert(rw.tryRead().isNone())
        assert(rw.tryWrite().isNone())
        w.* += 50
    }
    assert(rw.readWith(fn(v: in i64) -> i64 = v) == 150)
    _ = rw.writeWith(fn(v: inout i64) { v += 25 })
    assert(rw.replace(0) == 175)

    // 3. Once & OnceLock
    once := Once.new()
    assert(!once.isCompleted())
    calls: i64 = 0
    once.call(fn() { calls += 1 })
    once.call(fn() { calls += 1 })
    assert(once.isCompleted() && calls == 1)

    cell := OnceLock(i64).new()
    assert(!cell.isInitialized())
    assert(cell.get().isNone())
    assert(cell.set(42) is .ok(_))
    assert(cell.set(99) is .err(99))
    assert(cell.isInitialized())
    p := cell.get() ?? unreachable()
    assert(unsafe { p.read() } == 42)
    assert(cell.take() is .some(42))
    assert(!cell.isInitialized())

    cell2 := OnceLock(i64).new()
    inits: i64 = 0
    p2 := cell2.getOrInit(fn() -> i64 {
        inits += 1
        return 77
    })
    p3 := cell2.getOrInit(fn() -> i64 {
        inits += 1
        return 88
    })
    assert(inits == 1 && unsafe { p2.read() } == 77 && unsafe { p3.read() } == 77)

    // 4. Rc & RcWeak
    rc1 := Rc(Counter).new(Counter.{ n = 12 })
    assert(rc1.strongCount() == 1usize && rc1.weakCount() == 0usize)
    rc2 := rc1.clone()
    assert(rc1.ptrEq(rc2) && rc1.strongCount() == 2usize)
    assert(rc1.n == 12 && rc2.n == 12)
    wRc := rc1.downgrade()
    assert(rc1.weakCount() == 1usize)
    {
        up := wRc.upgrade()
        assert(up.isSome() && rc1.strongCount() == 3usize)
    }
    assert(rc1.strongCount() == 2usize)
    {
        errRc := rc1.tryUnwrap()
        assert(errRc is .err(_))
    }
    assert(rc2.strongCount() == 1usize)
    unwrappedRc := rc2.tryUnwrap()
    assert(unwrappedRc is .ok(_))
    assert(wRc.upgrade().isNone())

    // 5. Arc & Weak
    a1 := Arc(Counter).new(Counter.{ n = 33 })
    assert(a1.strongCount() == 1usize && a1.weakCount() == 0usize)
    a2 := a1.clone()
    assert(a1.ptrEq(a2) && a1.strongCount() == 2usize && a2.n == 33)
    wArc := a1.downgrade()
    assert(a1.weakCount() == 1usize)
    {
        up := wArc.upgrade()
        assert(up.isSome() && a1.strongCount() == 3usize)
    }
    assert(a1.strongCount() == 2usize)
    {
        errArc := a1.tryUnwrap()
        assert(errArc is .err(_))
    }
    assert(a2.strongCount() == 1usize)
    unwrappedArc := a2.tryUnwrap()
    assert(unwrappedArc is .ok(_))
    assert(wArc.upgrade().isNone())

    // 6. Semaphore (C++20 counting_semaphore)
    sem := Semaphore.new(2u32)
    assert(sem.availablePermits() == 2u32)
    assert(sem.tryAcquire())
    {
        permit := sem.acquirePermit()
        assert(sem.availablePermits() == 0u32)
        assert(!sem.tryAcquire())
        assert(sem.tryAcquirePermit().isNone())
        _ = permit
    }
    assert(sem.availablePermits() == 1u32)
    sem.releaseMany(2u32)
    assert(sem.availablePermits() == 3u32)

    // 7. Latch (C++20 latch)
    latch := Latch.new(3u32)
    assert(!latch.tryWait() && latch.remaining() == 3u32)
    latch.countDown()
    latch.countDown(2u32)
    assert(latch.tryWait() && latch.remaining() == 0u32)
    latch.wait()

    // 8. Barrier (C++20 barrier)
    bar := Barrier.new(1u32)
    assert(bar.generation() == 0u32)
    assert(bar.arriveAndWait())
    assert(bar.generation() == 1u32)
    assert(bar.arriveAndWait())
    assert(bar.generation() == 2u32)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

fn check_source(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    let _ = fe.run(&[key]);
    fe.check_type_decls(&[file]);
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        });
    if let Some(m) = main {
        let _ = lower(&mut fe, &[m]);
    }
    consumer.take()
}

#[test]
fn send_and_sync_positive_checks() {
    let src = r#"
use std.core.atomic.{ Atomic }
use std.core.ptr.{ Ptr }
use std.collections.{ Vec, Deque, Dict, Set }
use std.string.{ String }
use std.sync.{ Mutex, RwLock, Once, OnceLock, Semaphore, SemaphorePermit, Latch, Barrier, Condvar, Arc, Weak, Rc, RcWeak, MutexGuard, ReadGuard, WriteGuard }
thread :: use std.thread

requireSend :: fn($T: type) -> bool where Send(T) = true
requireSync :: fn($T: type) -> bool where Sync(T) = true

PlainMsg :: struct: Send, Sync {
    id: u64,
    values: Vec(i64),
    name: String,
    arc: Arc(Mutex(i64)),
}

NotSyncType :: struct: ~Sync {
    x: i64,
}

NotSendType :: struct: ~Send {
    x: i64,
}

main :: fn() -> i64 {
    // Primitives & core types (views `str` and `Slice` are Sync, not Send!)
    assert(requireSend(i64) && requireSync(i64))
    assert(!Send(str) && requireSync(str))
    assert(!Send(Slice(i64)) && requireSync(Slice(i64)))
    assert(requireSend(Atomic(i64)) && requireSync(Atomic(i64)))
    assert(requireSend(Atomic(Ptr(u8))) && requireSync(Atomic(Ptr(u8))))
    assert(requireSend(fn.thin(i64) -> i64) && requireSync(fn.thin(i64) -> i64))

    // Collections
    assert(requireSend(String) && requireSync(String))
    assert(requireSend(Vec(i64)) && requireSync(Vec(i64)))
    assert(requireSend(Deque(i64)) && requireSync(Deque(i64)))
    assert(requireSend(Dict(String, i64)) && requireSync(Dict(String, i64)))
    assert(!Send(Dict(str, i64)) && requireSync(Dict(str, i64)))
    assert(requireSend(Set(i64)) && requireSync(Set(i64)))

    // std.sync primitives
    assert(requireSend(Mutex(i64)) && requireSync(Mutex(i64)))
    assert(requireSend(RwLock(i64)) && requireSync(RwLock(i64)))
    assert(requireSend(Once) && requireSync(Once))
    assert(requireSend(OnceLock(i64)) && requireSync(OnceLock(i64)))
    assert(requireSend(Semaphore) && requireSync(Semaphore))
    assert(requireSend(SemaphorePermit) && requireSync(SemaphorePermit))
    assert(requireSend(Latch) && requireSync(Latch))
    assert(requireSend(Barrier) && requireSync(Barrier))
    assert(requireSend(Condvar) && requireSync(Condvar))
    assert(requireSend(Arc(i64)) && requireSync(Arc(i64)))
    assert(requireSend(Weak(i64)) && requireSync(Weak(i64)))
    assert(requireSend(thread.JoinHandle(i64)) && requireSync(thread.JoinHandle(i64)))

    // Mutex makes a `Send + ~Sync` type become `Sync`!
    assert(requireSend(NotSyncType))
    assert(requireSend(Mutex(NotSyncType)) && requireSync(Mutex(NotSyncType)))
    assert(requireSend(Arc(Mutex(NotSyncType))) && requireSync(Arc(Mutex(NotSyncType))))

    // Guards are `Sync` when `T: Sync` (even though they are `: ~Send`)
    assert(requireSync(MutexGuard(i64)))
    assert(requireSync(ReadGuard(i64)))
    assert(requireSync(WriteGuard(i64)))

    // Negative comptime predicate checks via `#if`
    assert(!Send(Ptr(u8)) && !Sync(Ptr(u8)))
    assert(!Send(Rc(i64)) && !Sync(Rc(i64)))
    assert(!Send(RcWeak(i64)) && !Sync(RcWeak(i64)))
    assert(!Send(MutexGuard(i64)))
    assert(!Send(ReadGuard(i64)))
    assert(!Send(WriteGuard(i64)))
    assert(!Send(NotSendType) && Sync(NotSendType))
    assert(Send(NotSyncType) && !Sync(NotSyncType))
    assert(!Send(Arc(Rc(i64))) && !Sync(Arc(Rc(i64))))
    assert(!Send(Arc(NotSyncType)) && !Sync(Arc(NotSyncType)))
    assert(!Send(OnceLock(Rc(i64))) && !Sync(OnceLock(Rc(i64))))
    assert(!Send(Mutex(Rc(i64))) && !Sync(Mutex(Rc(i64))))
    assert(!Send(Vec(Rc(i64))) && !Sync(Vec(Rc(i64))))

    assert(requireSend(PlainMsg) && requireSync(PlainMsg))
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn send_rejects_rc_in_thread_spawn() {
    let src = r#"
use std.sync.{ Rc }
thread :: use std.thread

main :: fn() -> i64 {
    r := Rc(i64).new(42)
    h := thread.spawnWith(move r, fn(x: move Rc(i64)) -> i64 = x.*)
    return h.join()
}
"#;
    let diags = check_source(src);
    assert!(
        !diags.is_empty(),
        "expected compile error when sending Rc across thread.spawnWith, got none"
    );
}

#[test]
fn send_rejects_raw_ptr_in_thread_spawn() {
    let src = r#"
use std.core.ptr.{ Ptr }
thread :: use std.thread

main :: fn() -> i64 {
    x: i64 = 10
    p := Ptr.of(x)
    h := thread.spawnWith(p, fn(q: move Ptr(i64)) -> i64 = unsafe { q.read() })
    return h.join()
}
"#;
    let diags = check_source(src);
    assert!(
        !diags.is_empty(),
        "expected compile error when sending raw Ptr across thread.spawnWith, got none"
    );
}

#[test]
fn send_rejects_struct_header_assertion_with_rc_field() {
    let src = r#"
use std.sync.{ Rc }

Bad :: struct: Send {
    r: Rc(i64),
}

main :: fn() -> i64 = 0
"#;
    let diags = check_source(src);
    assert!(
        diags.contains("Send"),
        "expected `: Send` marker error on struct with Rc field, got: {diags}"
    );
}

#[test]
fn arc_new_with_pinned_mutex_prvalue_works() {
    let src = r#"
use std.sync.{ Arc, Mutex }

main :: fn() -> i64 {
    a := Arc(Mutex(i64)).new(Mutex(i64).new(41))
    b := a.clone()
    {
        g := a.lock()
        g.* += 1
    }
    res := b.with(fn(v: inout i64) -> i64 = v)
    return res
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(42));
}

#[test]
fn arc_new_rejects_moving_existing_pinned_mutex() {
    let src = r#"
use std.sync.{ Arc, Mutex }

main :: fn() -> i64 {
    m := Mutex(i64).new(0)
    a := Arc(Mutex(i64)).new(move m)
    _ = a
    return 0
}
"#;
    let diags = check_source(src);
    assert!(
        !diags.is_empty(),
        "expected PinnedMove error when moving existing Mutex into Arc.new, got none"
    );
}

#[test]
fn send_closure_rejects_borrowing_and_non_send_captures() {
    // 1. Borrowing non-Copy Dict in `thread.spawn`
    let borrow_src = r#"
use std.collections.{ Dict }
thread :: use std.thread

main :: fn() -> usize {
    d := Dict(i64, i64).new()
    h := thread.spawn { d.len() }
    return h.join()
}
"#;
    let d1 = check_source(borrow_src);
    assert!(!d1.is_empty(), "expected error for borrowing non-Copy Dict in thread.spawn");

    // 2. Capturing `Rc` by `move` in `thread.spawn`
    let rc_src = r#"
use std.sync.{ Rc }
thread :: use std.thread

main :: fn() -> i64 {
    r := Rc(i64).new(10)
    h := thread.spawn(move { r.* })
    return h.join()
}
"#;
    let d2 = check_source(rc_src);
    assert!(!d2.is_empty(), "expected error for capturing Rc in thread.spawn(move {{ ... }})");

    // 3. Capturing `str` view (`~Send`) in `thread.spawn`
    let view_src = r#"
use std.string.{ String }
thread :: use std.thread

main :: fn() -> usize {
    s := String.from("hello")
    v := s.view()
    h := thread.spawn(move { v.len() })
    return h.join()
}
"#;
    let d3 = check_source(view_src);
    assert!(!d3.is_empty(), "expected error for capturing str view in thread.spawn(move {{ ... }})");
}

#[test]
fn sync_closure_rejects_non_sync_and_mut_borrows_in_scope() {
    // 1. Borrowing non-Sync `Rc` inside `Scope.spawn`
    let rc_src = r#"
use std.sync.{ Rc }
thread :: use std.thread

main :: fn() -> i64 {
    r := Rc(i64).new(10)
    thread.scope { |s|
        s.spawn { _ = r.* }
    }
    return 0
}
"#;
    let d1 = check_source(rc_src);
    assert!(!d1.is_empty(), "expected error for borrowing non-Sync Rc in Scope.spawn");

    // 2. Mutably borrowing plain `i64` inside `Scope.spawn`
    let mut_src = r#"
thread :: use std.thread

main :: fn() -> i64 {
    x: i64 = 0
    thread.scope { |s|
        s.spawn { x += 1 }
    }
    return x
}
"#;
    let d2 = check_source(mut_src);
    assert!(!d2.is_empty(), "expected error for mutably borrowing local in Scope.spawn");
}

#[test]
fn user_defined_send_closure_function_enforces_same_rules() {
    let bad = r#"
use std.sync.{ Rc }

submit :: fn(f: move some fn() -> i64) -> i64 where Send(f.Type) = f()

main :: fn() -> i64 {
    r := Rc(i64).new(7)
    return submit(move { r.* })
}
"#;
    let diags = check_source(bad);
    assert!(
        !diags.is_empty(),
        "expected user-defined `where Send(f.Type)` to reject Rc capture, got none"
    );
}

#[test]
fn view_borrow_exclusivity_enforced() {
    // 1. Valid NLL: view used BEFORE mutating container, then re-borrowed after mutation
    let ok = r#"
use std.string.{ String }
use std.collections.{ Vec }

main :: fn() -> usize {
    s := String.from("hi")
    v := s.view()
    n1 := v.len()
    s.push(" there")
    v2 := s.view()
    n2 := v2.len()

    xs := Vec(i64).new()
    xs.push(1)
    sl := xs.asSlice()
    n3 := sl.len()
    xs.push(2)
    return n1 + n2 + n3
}
"#;
    assert_eq!(run_main(ok).unwrap(), Value::Int(11));

    // 2. Rejected: reading `str` view after `String.push` mutated owner
    let bad_str = r#"
use std.string.{ String }

main :: fn() -> usize {
    s := String.from("hi")
    v := s.view()
    s.push("!")
    return v.len()
}
"#;
    let d1 = check_source(bad_str);
    assert!(
        d1.contains("mutated"),
        "expected view invalidation error after String.push, got: {d1}"
    );

    // 3. Rejected: reading `Slice` view after `Vec.push` mutated owner
    let bad_vec = r#"
use std.collections.{ Vec }

main :: fn() -> usize {
    xs := Vec(i64).new()
    xs.push(1)
    sl := xs.asSlice()
    xs.push(2)
    return sl.len()
}
"#;
    let d2 = check_source(bad_vec);
    assert!(
        d2.contains("mutated"),
        "expected view invalidation error after Vec.push, got: {d2}"
    );

    // 4. Rejected: reading `str` view after owner `String` was moved
    let bad_move = r#"
use std.string.{ String }

dropIt :: fn(s: move String) { _ = s }

main :: fn() -> usize {
    s := String.from("hi")
    v := s.view()
    dropIt(move s)
    return v.len()
}
"#;
    let d3 = check_source(bad_move);
    assert!(
        d3.contains("moved"),
        "expected view invalidation error after moving String, got: {d3}"
    );
}

#[test]
fn channel_bounded_and_unbounded_work() {
    let src = r#"
use std.string.{ String }
use std.sync.{ bounded, unbounded, Sender, Receiver, UnboundedSender, UnboundedReceiver, Rc }

main :: fn() -> i64 {
    // 1. Send / Sync checks on channel handles
    assert(Send(Sender(i64)) && Sync(Sender(i64)))
    assert(Send(Receiver(i64)) && Sync(Receiver(i64)))
    assert(Send(UnboundedSender(String)) && Sync(UnboundedSender(String)))
    assert(Send(UnboundedReceiver(String)) && Sync(UnboundedReceiver(String)))
    assert(!Send(Sender(Rc(i64))) && !Sync(Sender(Rc(i64))))
    assert(!Send(Receiver(Rc(i64))) && !Sync(Receiver(Rc(i64))))

    // 2. Bounded lock-free Vyukov ring buffer: capacity, full/empty, wraparound, iterator drain
    ch := bounded(i64, 4)
    assert(ch.tx.capacity() == 4usize)
    assert(ch.rx.tryRecv() is .err(.empty))
    assert(ch.tx.trySend(10) is .ok(_))
    assert(ch.tx.trySend(20) is .ok(_))
    assert(ch.tx.trySend(30) is .ok(_))
    assert(ch.tx.trySend(40) is .ok(_))
    assert(ch.tx.trySend(50) is .err(.full(50)))
    assert(ch.tx.len() == 4usize)

    assert(ch.rx.tryRecv() is .ok(10))
    assert(ch.rx.tryRecv() is .ok(20))
    assert(ch.tx.trySend(50) is .ok(_))
    assert(ch.tx.trySend(60) is .ok(_))
    ch.tx.close()
    assert(ch.tx.trySend(70) is .err(.closed(70)))

    sum: i64 = 0
    for v in ch.rx {
        sum += v
    }
    assert(sum == 30 + 40 + 50 + 60)
    assert(ch.rx.recv() is .err(.closed))

    // 3. Unbounded channel with owned String values + iterator drain
    uch := unbounded(String)
    assert(uch.rx.tryRecv() is .err(.empty))
    assert(uch.tx.send(String.from("ab")) is .ok(_))
    assert(uch.tx.send(String.from("cde")) is .ok(_))
    uch.tx.close()
    totalLen: usize = 0usize
    for s in uch.rx {
        totalLen += s.len()
    }
    assert(totalLen == 5usize)
    assert(uch.rx.recv() is .err(.closed))

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn align_attribute_structs_fields_and_presets_work() {
    let src = r#"
use std.core.compiler.{ target }
use std.core.mem.{ sizeOf, alignOf }

@align(64)
Fixed64 :: struct {
    x: u8,
}

@align(.cacheline)
CachePadded :: struct($T: type) {
    value: T,
}

@align(N)
Aligned :: struct($T: type, $N: usize) {
    value: T,
}

TwoLines :: struct {
    @align(.cacheline)
    a: u64,
    @align(.cacheline)
    b: u64,
    c: u32,
}

NestedPadded :: struct {
    first: CachePadded(u64),
    second: CachePadded(u64),
}

@align(.simd)
SimdBuf :: struct {
    data: [4]f32,
}

main :: fn() -> i64 {
    cl := target().cacheLineSize

    // Struct-level explicit @align(64)
    assert(alignOf(Fixed64) == 64usize)
    assert(sizeOf(Fixed64) == 64usize)

    // Struct-level @align(.cacheline)
    assert(alignOf(CachePadded(u64)) == cl)
    assert(sizeOf(CachePadded(u64)) == cl)

    // Generic const-param @align(N)
    assert(alignOf(Aligned(u32, 32usize)) == 32usize)
    assert(sizeOf(Aligned(u32, 32usize)) == 32usize)

    // Field-level @align(.cacheline): `a` at 0, `b` at `cl`, `c` at `cl + 8`, total `2 * cl`
    assert(alignOf(TwoLines) == cl)
    assert(\TwoLines.a.offset() == 0usize)
    assert(\TwoLines.b.offset() == cl)
    assert(\TwoLines.c.offset() == cl + 8usize)
    assert(sizeOf(TwoLines) == 2usize * cl)

    // Nested over-aligned struct inherits child alignment & size
    assert(alignOf(NestedPadded) == cl)
    assert(\NestedPadded.first.offset() == 0usize)
    assert(\NestedPadded.second.offset() == cl)
    assert(sizeOf(NestedPadded) == 2usize * cl)

    // Preset @align(.simd)
    assert(alignOf(SimdBuf) >= 16usize)
    assert(sizeOf(SimdBuf) >= 16usize)

    // Runtime construction & field access on padded structs
    t := TwoLines.{ a = 11u64, b = 22u64, c = 33u32 }
    assert(t.a == 11u64 && t.b == 22u64 && t.c == 33u32)

    p := CachePadded(i64).{ value = 99 }
    assert(p.value == 99)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn align_attribute_rejects_invalid_values() {
    let bad_pow2 = r#"
use std.core.mem.{ sizeOf }
@align(3)
Bad :: struct { x: u8 }
main :: fn() -> i64 = sizeOf(Bad).to(i64)
"#;
    let err = check_source(bad_pow2);
    assert!(err.contains("power of two"), "unexpected error:\n{err}");

    let bad_preset = r#"
use std.core.mem.{ sizeOf }
@align(.bogus)
Bad :: struct { x: u8 }
main :: fn() -> i64 = sizeOf(Bad).to(i64)
"#;
    let err = check_source(bad_preset);
    assert!(err.contains("unknown `@align(.bogus)`"), "unexpected error:\n{err}");
}

#[test]
fn cross_type_partial_eq_works() {
    let src = r#"
use std.collections.{ Vec, Deque }
use std.string.{ String }

main :: fn() -> i64 {
    // String <-> str
    s := String.fromStr("hello")
    assert(s == "hello")
    assert("hello" == s)
    assert(s != "world")
    assert("world" != s)

    // Vec <-> Slice & Vec <-> FixedArray & FixedArray <-> Slice
    v := Vec(i64).new()
    v.push(1)
    v.push(2)
    v.push(3)
    arr: [3]i64 = [1, 2, 3]
    other: [3]i64 = [1, 2, 4]
    sl: Slice(i64) = arr

    assert(v == sl)
    assert(sl == v)
    assert(v == arr)
    assert(arr == v)
    assert(arr == sl)
    assert(sl == arr)
    assert(v != other)
    assert(other != v)
    assert(sl != other)
    assert(other != sl)

    // Deque <-> Slice (including wrapped ring buffer)
    d := Deque(i64).new()
    d.pushBack(10)
    d.pushBack(1)
    d.pushBack(2)
    d.pushBack(3)
    _ = d.popFront()
    assert(d == sl)
    assert(sl == d)
    otherSl: Slice(i64) = other
    assert(d != otherSl)
    assert(otherSl != d)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn signal_tree_works() {
    let src = r#"
use std.core.atomic.{ hasAtomic128 }
use std.core.time.{ Duration }
use std.sync.{ SignalTree, SignalWord }

main :: fn() -> i64 {
    // 1. Default SignalTree(64): u128 (2 words) when hasAtomic128(), else u64 (5 words).
    #if hasAtomic128() {
        assert(SignalTree(64).IS_128_BIT)
        assert(SignalTree(64).WORD_COUNT == 2usize)
    } else {
        assert(!SignalTree(64).IS_128_BIT)
        assert(SignalTree(64).WORD_COUNT == 5usize)
    }

    t := SignalTree(64).new()
    assert(t.capacity() == 64usize)
    assert(t.isEmpty())
    assert(!t.isFull())
    assert(t.count() == 0usize)
    assert(t.tryAcquire().isNone())
    assert(t.tryAcquirePermit().isNone())
    assert(!t.get(0usize))
    assert(!t.get(64usize))
    assert(!t.set(64usize))
    assert(!t.reset(0usize))

    // Set/get/reset and hierarchical counts
    assert(t.set(0usize))
    assert(!t.set(0usize)) // duplicate set returns false
    assert(t.set(31usize))
    assert(t.set(32usize))
    assert(t.set(63usize))
    assert(t.count() == 4usize)
    assert(t.get(0usize) && t.get(31usize) && t.get(32usize) && t.get(63usize))
    assert(!t.get(1usize))
    assert(t.getCount(1usize, 0usize) == 2usize) // left half [0..32)
    assert(t.getCount(1usize, 1usize) == 2usize) // right half [32..64)

    // withSlot holds the slot for the full callback and auto-releases on return
    gotSlot := t.withSlot(fn(idx: usize) -> usize {
        assert(idx == 0usize)
        assert(t.count() == 3usize)
        return idx
    })
    assert(gotSlot == 0usize && t.count() == 4usize && t.get(0usize))

    // RAII SignalPermit auto-releases on last use (or explicit release), and forget() detaches
    {
        p := t.acquirePermit()
        assert(t.count() == 3usize)
        assert(p.index() == 0usize)
    }
    assert(t.count() == 4usize && t.get(0usize))
    detached := t.acquirePermit().forget()
    assert(detached == 0usize && t.count() == 3usize && !t.get(0usize))
    assert(t.release(detached))

    // tryAcquire claims lowest-index set leaves left-to-right
    assert(t.tryAcquire() is .some(a0) && a0 == 0usize)
    assert(t.tryAcquire() is .some(a1) && a1 == 31usize)
    assert(t.tryAcquire() is .some(a2) && a2 == 32usize)
    assert(t.tryAcquire() is .some(a3) && a3 == 63usize)
    assert(t.tryAcquire().isNone())
    assert(t.isEmpty())

    // trySignalNext fills all 64 leaves sequentially and then returns .none
    i: usize = 0usize
    while i < 64usize {
        assert(t.trySignalNext() is .some(slot) && slot == i)
        i += 1usize
    }
    assert(t.isFull())
    assert(t.count() == 64usize)
    assert(t.trySignalNext().isNone())

    // Timeout helpers on immediate non-empty / full states
    assert(t.waitUntilNotEmptyTimeout(Duration.fromMillis(0u64)))
    assert(!t.waitUntilNotFullTimeout(Duration.fromMillis(0u64)))
    assert(t.signalNextTimeout(Duration.fromMillis(0u64)).isNone())

    assert(t.reset(42usize))
    assert(!t.isFull())
    assert(t.count() == 63usize)
    assert(t.waitUntilNotFullTimeout(Duration.fromMillis(0u64)))
    assert(t.signalNext() == 42usize)
    assert(t.isFull())

    // 2. Explicit 64-bit lock-free fallback: SignalTree(64, u64) and SignalTree(256, u64)
    assert(!SignalTree(64, u64).IS_128_BIT)
    assert(SignalTree(64, u64).WORD_COUNT == 5usize)
    t64 := SignalTree(64, u64).new()
    t64.signalAll()
    assert(t64.isFull())
    assert(t64.count() == 64usize)
    claimed: usize = 0usize
    while t64.tryAcquire() is .some(_) {
        claimed += 1usize
    }
    assert(claimed == 64usize && t64.isEmpty())
    assert(t64.acquireTimeout(Duration.fromMillis(0u64)).isNone())
    assert(t64.release(17usize))
    assert(t64.acquire() == 17usize)

    // 256-leaf tree on u64 exercises multi-word non-divisor width (width=3, perWord=21)
    t256 := SignalTree(256, u64).new()
    j: usize = 0usize
    while j < 256usize {
        assert(t256.trySignalNext() is .some(s) && s == j)
        j += 1usize
    }
    assert(t256.isFull() && t256.count() == 256usize)
    assert(t256.getCount(1usize, 0usize) == 128usize)
    assert(t256.getCount(1usize, 1usize) == 128usize)
    j = 0usize
    while j < 256usize {
        assert(t256.tryAcquire() is .some(s) && s == j)
        j += 1usize
    }
    assert(t256.isEmpty())

    // 3. Edge case: single-leaf SignalTree(1) and Display formatting on SignalTree(4)
    t1 := SignalTree(1).new()
    assert(t1.isEmpty())
    assert(t1.trySignalNext() is .some(z0) && z0 == 0usize)
    assert(t1.isFull() && t1.trySignalNext().isNone())
    assert(t1.tryAcquire() is .some(z1) && z1 == 0usize)
    assert(t1.isEmpty())

    t4 := SignalTree(4).new()
    _ = t4.set(1usize)
    _ = t4.set(3usize)
    rendered := f"{t4}"
    rs := rendered.view()
    assert(rs.contains("SignalTree(4):"))
    assert(rs.contains("Level 0 [width: 3b, cap/node: 4]: [2]"))
    assert(rs.contains("Level 2 [width: 1b, cap/node: 1]: [0, 1, 0, 1]"))

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn lockfree_containers_work() {
    let src = r#"
use std.core.atomic.{ hasAtomic128 }
use std.core.mem.{ sizeOf }
use std.string.{ String }
use std.sync.{
    SpscQueue,
    MpmcQueue,
    MpscQueue,
    WorkStealDeque,
    Steal,
    LockFreeStack,
}

main :: fn() -> i64 {
    // 0. Padding vs compact layout size check
    assert(sizeOf(SpscQueue(i64, 8, false)) < sizeOf(SpscQueue(i64, 8, true)))
    assert(sizeOf(MpmcQueue(i64, 8, false)) < sizeOf(MpmcQueue(i64, 8, true)))
    assert(sizeOf(WorkStealDeque(i64, 8, false)) < sizeOf(WorkStealDeque(i64, 8, true)))
    assert(sizeOf(LockFreeStack(i64, 8, false)) < sizeOf(LockFreeStack(i64, 8, true)))

    // 1. SpscQueue: inline zero-alloc + batch + heap + owned String drop
    sq := SpscQueue(i64, 4).new()
    assert(sq.capacity() == 4usize && sq.isEmpty() && !sq.isFull())
    assert(sq.tryPush(10) is .ok(_))
    assert(sq.tryPush(20) is .ok(_))
    assert(sq.tryPush(30) is .ok(_))
    assert(sq.tryPush(40) is .ok(_))
    assert(sq.isFull() && sq.len() == 4usize)
    assert(sq.tryPush(50) is .err(50))
    assert(sq.tryPop() is .some(10))
    assert(sq.tryPop() is .some(20))
    assert(sq.tryPush(50) is .ok(_))
    assert(sq.tryPush(60) is .ok(_))
    outBuf: [4]i64 = [0, 0, 0, 0]
    outSl: Slice(i64) = outBuf
    assert(sq.popBatch(inout outSl) == 4usize)
    assert(outBuf[0] == 30 && outBuf[1] == 40 && outBuf[2] == 50 && outBuf[3] == 60)
    assert(sq.isEmpty())

    inBuf: [3]i64 = [7, 8, 9]
    inSl: Slice(i64) = inBuf
    assert(sq.pushBatch(inSl) == 3usize)
    assert(sq.len() == 3usize)
    sq.clear()
    assert(sq.isEmpty())

    sqHeap := SpscQueue(String).new(4usize)
    assert(sqHeap.tryPush(String.fromStr("alpha")) is .ok(_))
    assert(sqHeap.tryPush(String.fromStr("beta")) is .ok(_))
    assert(sqHeap.tryPop() is .some(s0) && s0 == "alpha")
    // Leave "beta" queued to verify @drop cleans up remaining owned values without leaking.

    // 2. MpmcQueue: inline zero-alloc + heap + wraparound + owned String drop
    mq := MpmcQueue(i64, 4).new()
    assert(mq.capacity() == 4usize && mq.isEmpty())
    assert(mq.tryPush(1) is .ok(_))
    assert(mq.tryPush(2) is .ok(_))
    assert(mq.tryPush(3) is .ok(_))
    assert(mq.tryPush(4) is .ok(_))
    assert(mq.isFull() && mq.tryPush(5) is .err(5))
    assert(mq.tryPop() is .some(1))
    assert(mq.tryPop() is .some(2))
    assert(mq.tryPush(5) is .ok(_))
    assert(mq.tryPush(6) is .ok(_))
    assert(mq.tryPop() is .some(3))
    assert(mq.tryPop() is .some(4))
    assert(mq.tryPop() is .some(5))
    assert(mq.tryPop() is .some(6))
    assert(mq.tryPop().isNone() && mq.isEmpty())

    mqHeap := MpmcQueue(String).new(3usize) // rounds up to 4
    assert(mqHeap.capacity() == 4usize)
    assert(mqHeap.tryPush(String.fromStr("mpmc-a")) is .ok(_))
    assert(mqHeap.tryPush(String.fromStr("mpmc-b")) is .ok(_))
    assert(mqHeap.tryPop() is .some(ms0) && ms0 == "mpmc-a")

    // 3. MpscQueue: unbounded + single-splice pushBatch + owned String drop
    mpsc := MpscQueue(i64).new()
    assert(mpsc.isEmpty() && mpsc.len() == 0usize)
    mpsc.push(100)
    mpsc.push(200)
    mpsc.pushBatch(inSl) // 7, 8, 9
    assert(mpsc.len() == 5usize && !mpsc.isEmpty())
    assert(mpsc.tryPop() is .some(100))
    assert(mpsc.tryPop() is .some(200))
    mOut: [4]i64 = [0, 0, 0, 0]
    mOutSl: Slice(i64) = mOut
    assert(mpsc.popBatch(inout mOutSl) == 3usize)
    assert(mOut[0] == 7 && mOut[1] == 8 && mOut[2] == 9)
    assert(mpsc.tryPop().isNone() && mpsc.isEmpty())

    mpscStr := MpscQueue(String).new()
    mpscStr.push(String.fromStr("mpsc-1"))
    mpscStr.push(String.fromStr("mpsc-2"))
    assert(mpscStr.tryPop() is .some(ps0) && ps0 == "mpsc-1")

    // 4. WorkStealDeque: owner LIFO + thief FIFO + inline & heap + owned String drop
    ws := WorkStealDeque(i64, 4).new()
    assert(ws.capacity() == 4usize && ws.isEmpty())
    assert(ws.tryPush(1) is .ok(_))
    assert(ws.tryPush(2) is .ok(_))
    assert(ws.tryPush(3) is .ok(_))
    assert(ws.tryPush(4) is .ok(_))
    assert(ws.isFull() && ws.tryPush(5) is .err(5))
    assert(ws.steal() is .some(1))   // FIFO from top
    assert(ws.tryPop() is .some(4))  // LIFO from bottom
    assert(ws.trySteal() is .success(2))
    assert(ws.tryPop() is .some(3))
    assert(ws.trySteal() is .empty)
    assert(ws.tryPop().isNone() && ws.isEmpty())

    wsHeap := WorkStealDeque(String).new(4usize)
    assert(wsHeap.tryPush(String.fromStr("ws-1")) is .ok(_))
    assert(wsHeap.tryPush(String.fromStr("ws-2")) is .ok(_))
    assert(wsHeap.steal() is .some(ws0) && ws0 == "ws-1")

    // 5. LockFreeStack: default 128-bit DWCAS + explicit 64-bit fallback + slot recycling
    #if hasAtomic128() {
        assert(LockFreeStack(i64, 4).IS_128_BIT)
    }
    assert(!LockFreeStack(i64, 4, true, u64).IS_128_BIT)

    st := LockFreeStack(i64, 4).new()
    assert(st.capacity() == 4usize && st.isEmpty())
    assert(st.tryPush(10) is .ok(_))
    assert(st.tryPush(20) is .ok(_))
    assert(st.tryPush(30) is .ok(_))
    assert(st.tryPush(40) is .ok(_))
    assert(st.isFull() && st.tryPush(50) is .err(50))
    assert(st.tryPop() is .some(40))
    assert(st.tryPop() is .some(30))
    // Re-push exercises recycled freelist slots
    assert(st.tryPush(300) is .ok(_))
    assert(st.tryPush(400) is .ok(_))
    assert(st.tryPop() is .some(400))
    assert(st.tryPop() is .some(300))
    assert(st.tryPop() is .some(20))
    assert(st.tryPop() is .some(10))
    assert(st.tryPop().isNone() && st.isEmpty())

    st64 := LockFreeStack(String, 0usize, true, u64).new(4usize)
    assert(st64.tryPush(String.fromStr("st-a")) is .ok(_))
    assert(st64.tryPush(String.fromStr("st-b")) is .ok(_))
    assert(st64.tryPop() is .some(ls0) && ls0 == "st-b")

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}
