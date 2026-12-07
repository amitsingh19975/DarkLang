//! End-to-end tests for parameter and result modes (`in`, `inout`, `out`, `move`, `-> in T`, `-> inout T`),
//! the unified `size > 16 B` / `@pinned` pointer-passing ABI, DIL `arg_attrs`, and linear move/out safety checks.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn check_only(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let fns: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && matches!(entity.kind, EntityKind::Function(_))
        })
        .map(|f| fe.key(UnitId::Entity(f), EntityStage::Body))
        .collect();
    let _ = fe.run(&fns);
    consumer.take()
}

fn run(src: &str, args: &[Value]) -> (Value, String) {
    let (built, report) = compile(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let ir_text = built.text();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).unwrap_or_else(|e| panic!("VM load failed: {e}\nIR:\n{ir_text}"));
    let val = vm.call(&main, args).unwrap_or_else(|e| panic!("VM call failed: {e}\nIR:\n{ir_text}"));
    (val, ir_text)
}

fn strip_built(src: &str) -> String {
    use dark_lang_diagnostics::consumer::Consumer;
    use dark_lang_dil::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    use std::sync::Arc;

    let (built, report) = compile(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (mut built, _) = built.expect("lowering succeeded");
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager.set_pipeline(
        Pipeline::parse("verify-ownership, strip-ownership, verify-structure", &registry).expect("pipeline"),
    );
    manager
        .run(&built.ctx, &mut built.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("verify/strip failed:\n{}\nIR:\n{}", capture.take(), built.text()));
    built.text()
}

#[test]
fn in_and_move_unified_pointer_abi_threshold_16_bytes() {
    let src = "\
use core.base
use core.ops

// 16 bytes (<= 16 B threshold): passed by SSA value in registers for `in` and `move`.
Small :: struct { a: i64, b: i64 }

// 32 bytes (> 16 B threshold): passed by `!llvm.ptr` with zero copy for `in` and `move`.
Big :: struct { a: i64, b: i64, c: i64, d: i64 }

readSmall :: fn(s: in Small) -> i64 = s.a + s.b
takeSmall :: fn(s: move Small) -> i64 = s.a * 10 + s.b

readBig :: fn(b: in Big) -> i64 = b.a + b.b + b.c + b.d
forwardBig :: fn(b: in Big) -> i64 = readBig(b)
takeBig :: fn(b: move Big) -> i64 = b.a + b.b * 2 + b.c * 3 + b.d * 4

// Generic function monomorphizes to SSA value for `Small` and `!llvm.ptr` for `Big`!
firstField :: fn(x: $T) -> i64 = x.a

main :: fn() -> i64 {
    s := Small.{ a = 3, b = 4 }
    b := Big.{ a = 1, b = 2, c = 3, d = 4 }

    r1 := readSmall(s)                              // 7
    r2 := readBig(b)                                // 10
    r3 := forwardBig(b)                             // 10
    r4 := readBig(Big.{ a = 10, b = 20, c = 30, d = 40 }) // 100 (temporary spilled once)
    r5 := firstField(s) + firstField(b)             // 3 + 1 = 4
    r6 := takeSmall(move s)                         // 34
    r7 := takeBig(move b)                           // 1 + 4 + 9 + 16 = 30

    return r1 + r2 + r3 + r4 + r5 + r6 + r7         // 7 + 10 + 10 + 100 + 4 + 34 + 30 = 195
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(195));

    // Verify exact ABI in lowered DIL IR:
    // 1. Small (16 B) passes by SSA struct value, NOT `!llvm.ptr`.
    let read_small_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("readSmall$"))
        .expect("readSmall in IR");
    assert!(
        read_small_line.contains("struct<") && !read_small_line.contains("!llvm.ptr"),
        "expected `readSmall` (16 B) to pass by SSA value, got:\n{read_small_line}"
    );
    let take_small_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("takeSmall$"))
        .expect("takeSmall in IR");
    assert!(
        take_small_line.contains("struct<") && !take_small_line.contains("!llvm.ptr"),
        "expected `takeSmall` (16 B) to pass by SSA value, got:\n{take_small_line}"
    );

    // 2. Big (32 B) passes by `!llvm.ptr` with DIL ownership modes `{borrow}` for `in` and `{mut}` for caller-stack `move`.
    let read_big_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("readBig$"))
        .expect("readBig in IR");
    assert!(
        read_big_line.contains("%b: !llvm.ptr {borrow, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}"),
        "expected `readBig` (32 B) to pass by `!llvm.ptr {{borrow, nonnull, noundef, dereferenceable = 32, align = 8}}`, got:\n{read_big_line}"
    );
    let take_big_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("takeBig$"))
        .expect("takeBig in IR");
    assert!(
        take_big_line.contains("%b: !llvm.ptr {mut, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}"),
        "expected `takeBig` (32 B) to pass by `!llvm.ptr {{mut, nonnull, noundef, dereferenceable = 32, align = 8}}`, got:\n{take_big_line}"
    );

    // 3. Monomorphized `firstField`: one instance takes SSA struct (Small), one takes `!llvm.ptr {borrow, nonnull, noundef, ...}` (Big).
    let ff_lines: Vec<&str> = ir.lines().filter(|l| l.starts_with("func.func") && l.contains("firstField$")).collect();
    assert_eq!(ff_lines.len(), 2, "expected 2 monomorphized instances of firstField, got:\n{ff_lines:?}");
    assert!(ff_lines.iter().any(|l| l.contains("struct<") && !l.contains("!llvm.ptr")));
    assert!(ff_lines.iter().any(|l| l.contains("!llvm.ptr {borrow, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}")));

    // 4. After `verify-ownership, strip-ownership`, modes lower to verified LLVM hints (`readonly, nocapture` and `noalias, nocapture`).
    let stripped = strip_built(src);
    let read_big_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("readBig$")).unwrap();
    assert!(read_big_s.contains("readonly") && read_big_s.contains("nocapture"), "{read_big_s}");
    let take_big_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("takeBig$")).unwrap();
    assert!(take_big_s.contains("noalias") && take_big_s.contains("nocapture"), "{take_big_s}");
}

#[test]
fn out_mode_small_large_uninit_locals_and_forwarding() {
    let src = "\
use core.base
use core.ops

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

initScalar :: fn(dst: out i64, v: i64) {
    dst = v * 2
    dst = dst + 1
}

initBig :: fn(dst: out Big, base: i64) {
    dst = Big.{ a = base, b = base + 1, c = base + 2, d = base + 3 }
}

// Relaxed forwarding: `out` parameter forwarded directly to `out` without repeating `&` / `out`.
initBigCond :: fn(dst: out Big, flag: bool) {
    if flag {
        initBig(dst, 10)
    } else {
        dst = Big.{ a = 1, b = 2, c = 3, d = 4 }
    }
    dst.d = dst.d + 100
}

main :: fn() -> i64 {
    x: i64
    initScalar(&x, 20)        // 41

    b1: Big
    initBig(out b1, 5)        // 5 + 6 + 7 + 8 = 26

    b2: Big
    initBigCond(&b2, true)    // 10 + 11 + 12 + 113 = 146

    b3: Big
    initBigCond(&b3, false)   // 1 + 2 + 3 + 104 = 110

    return x + (b1.a + b1.b + b1.c + b1.d) + (b2.a + b2.b + b2.c + b2.d) + (b3.a + b3.b + b3.c + b3.d)
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(41 + 26 + 146 + 110));

    let init_scalar_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("initScalar$"))
        .expect("initScalar in IR");
    assert!(
        init_scalar_line.contains("%dst: !llvm.ptr {out, nonnull, noundef, dereferenceable = 8 : i64, align = 8 : i64}"),
        "expected `out` param to lower to `!llvm.ptr {{out, nonnull, noundef, dereferenceable = 8, align = 8}}`, got:\n{init_scalar_line}"
    );
    let init_big_line = ir
        .lines()
        .find(|l| l.starts_with("func.func") && l.contains("initBig$"))
        .expect("initBig in IR");
    assert!(
        init_big_line.contains("%dst: !llvm.ptr {out, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}"),
        "expected large `out` param to lower to `!llvm.ptr {{out, nonnull, noundef, dereferenceable = 32, align = 8}}`, got:\n{init_big_line}"
    );

    // After `strip-ownership`: `initScalar` reads `dst` after writing it (`dst = dst + 1`), so it MUST
    // omit `writeonly` (preventing LLVM UB), while pure write-only `initBig` keeps `writeonly`!
    let stripped = strip_built(src);
    let init_scalar_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("initScalar$")).unwrap();
    assert!(
        init_scalar_s.contains("noalias") && init_scalar_s.contains("nocapture") && !init_scalar_s.contains("writeonly"),
        "write-then-read `out` param must NOT emit LLVM `writeonly`, got:\n{init_scalar_s}"
    );
    let init_big_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("initBig$")).unwrap();
    assert!(
        init_big_s.contains("noalias") && init_big_s.contains("writeonly") && init_big_s.contains("nocapture"),
        "write-only `out` param should keep `writeonly`, got:\n{init_big_s}"
    );
}

#[test]
fn inout_fields_and_generic_return_projections_end_to_end() {
    let src = "\
use core.base
use core.ops
use core.array.FixedArray
use core.slice.Slice
use core.index

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

swap :: fn(a: inout $T, b: inout T) {
    tmp := a
    a = b
    b = tmp
}

addTo :: fn(x: inout i64, delta: i64) {
    x += delta
}

// 1. Custom 2D matrix implementing unified mode-polymorphic `Index` (`$m self -> m i64`).
Matrix2x2 :: struct { data: FixedArray(i64, 4) }

extend Matrix2x2: Index {
    index :: fn($m self, r: usize, c: usize) -> m i64 where m != .move = self.data[r * 2 + c]
}

// 2. Container of large (> 16 B) structs projecting `-> in Big` and `-> inout Big` by `!llvm.ptr` with zero copy.
BigPair :: struct { first: Big, second: Big }

extend BigPair: Index {
    index :: fn($m self, i: usize) -> m Big where m != .move {
        if i == 0 { return self.first }
        return self.second
    }
}

sumBig :: fn(b: in Big) -> i64 = b.a + b.b + b.c + b.d

sumSliceBig :: fn(...xs: Big) -> i64 {
    return sumBig(xs[0]) + sumBig(xs[1])
}

main :: fn() -> i64 {
    // Direct field passed `inout` (zero copy via GEP).
    b := Big.{ a = 1, b = 2, c = 3, d = 4 }
    addTo(&b.c, 10) // b.c = 13
    if b.c != 13 { return 1 }

    // Direct `FixedArray` `Index(.inout)` assignment, compound assignment, and disjoint `swap`.
    arr := [10i64, 20, 30, 40]
    arr2 := [100i64, 200, 300, 400]
    arr[1] = 25
    arr[2] += 5
    swap(&arr[0], &arr2[3])
    if arr[0] != 400 || arr[1] != 25 || arr[2] != 35 || arr2[3] != 10 { return 2 }

    // Custom 2D `Matrix2x2` lvalue assignment, compound assignment, and disjoint `swap`.
    m := Matrix2x2.{ data = [1, 2, 3, 4] }
    m2 := Matrix2x2.{ data = [10, 20, 30, 40] }
    m[0, 1] = 20
    m[1, 0] += 30
    swap(&m[0, 1], &m2[1, 0])
    if m[0, 0] != 1 || m[0, 1] != 30 || m[1, 0] != 33 || m[1, 1] != 4 || m2[1, 0] != 20 { return 3 }

    // Container of large (> 16 B) structs: `-> in Big` and `-> inout Big` zero-copy projections!
    pair := BigPair.{
        first = Big.{ a = 1, b = 2, c = 3, d = 4 },
        second = Big.{ a = 10, b = 20, c = 30, d = 40 },
    }
    pair[1].d = 400
    addTo(&pair[0].a, 99)
    // Forward `-> in Big` directly into `in Big` parameter!
    total := sumBig(pair[0]) + sumBig(pair[1]) // (100+2+3+4) + (10+20+30+400) = 109 + 460 = 569
    if total != 569 { return 4 }

    // `Slice(Big)` variadic indexing (`self.ptr.add(i).*`) returning `-> in Big` by `!llvm.ptr`!
    s_total := sumSliceBig(pair[0], pair[1])
    if s_total != 569 { return 5 }

    return 0
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(0));

    // Verify `Matrix2x2.index` (`.inout` instance) returns `!llvm.ptr` with synthesized region `r0` + `holds = ["r0"]`!
    let mut_lines: Vec<&str> = ir
        .lines()
        .filter(|l| l.starts_with("func.func") && l.contains("index$") && l.contains("-> !llvm.ptr") && !l.contains("{borrow, region = \"r0\","))
        .collect();
    assert!(!mut_lines.is_empty(), "expected mutable index$ returning !llvm.ptr in IR");
    for line in &mut_lines {
        assert!(
            line.contains("-> !llvm.ptr")
                && line.contains("region = \"r0\"")
                && line.contains("holds = [\"r0\"]"),
            "expected `-> inout T` projection to lower with `region = \"r0\"` and `holds = [\"r0\"]`, got:\n{line}"
        );
    }

    // Verify `BigPair.index` (`-> in Big`, 32 B) lowers with `{borrow, region = "r0", ...}` and `res_attrs = [{borrow, holds = ["r0"], ...}]`.
    let big_idx = ir
        .lines()
        .find(|l| {
            l.starts_with("func.func")
                && l.contains("index$")
                && l.contains("-> !llvm.ptr")
                && l.contains("dereferenceable = 64")
                && l.contains("{borrow, region = \"r0\",")
        })
        .expect("expected large `-> in Big` projection returning `!llvm.ptr`");
    assert!(
        big_idx.contains("{borrow, region = \"r0\", nonnull, noundef, dereferenceable = 64 : i64, align = 8 : i64}")
            && big_idx.contains("borrow, holds = [\"r0\"]"),
        "expected `-> in Big` projection to emit DIL region/holds, got:\n{big_idx}"
    );

    // After `strip-ownership`, `%self` on `index` projections omits `nocapture`!
    let stripped = strip_built(src);
    for line in stripped.lines().filter(|l| l.starts_with("func.func") && l.contains("index$") && l.contains("-> !llvm.ptr")) {
        assert!(!line.contains("nocapture") && !line.contains("region ="), "{line}");
    }
    let big_idx_s = stripped
        .lines()
        .find(|l| {
            l.starts_with("func.func")
                && l.contains("index$")
                && l.contains("dereferenceable = 64")
                && l.contains("readonly")
        })
        .expect("stripped `-> in Big` projection must mark `%self` readonly");
    assert!(
        big_idx_s.contains("readonly") && !big_idx_s.contains("nocapture") && !big_idx_s.contains("holds"),
        "stripped `-> in Big` projection must mark `%self` readonly without `nocapture`, got:\n{big_idx_s}"
    );
}

#[test]
fn mode_safety_diagnostics_and_copy_frictionless_defaults() {
    // 1. Valid frictionless usage: `@copy` structs, primitives, reinitializing after move, and `in`/`inout` reuse.
    let ok_src = "\
use core.base
use core.ops

@copy
Point :: struct { x: i64, y: i64 }

Handle :: struct { fd: i64 }

consumePoint :: fn(p: move Point) -> i64 = p.x + p.y
consumeHandle :: fn(h: move Handle) -> i64 = h.fd
initHandle :: fn(dst: out Handle, id: i64) { dst = Handle.{ fd = id } }
peekHandle :: fn(h: in Handle) -> i64 = h.fd

// `@copy` and primitive `in` params can be passed to `move` frictionlessly.
okCopy :: fn(p: in Point, n: i64) -> i64 {
    a := consumePoint(move p)
    b := consumePoint(p)
    return a + b + n
}

// Non-`@copy` local: `in` borrows are frictionless; moving invalidates until reassigned or re-initialized via `out`.
okReinit :: fn() -> i64 {
    h := Handle.{ fd = 1 }
    s1 := peekHandle(h) + peekHandle(h)
    s2 := consumeHandle(move h)
    // Reassigning restores `h`:
    h = Handle.{ fd = 2 }
    s3 := consumeHandle(move h)
    // Re-initializing via `out` also restores `h`:
    initHandle(&h, 3)
    s4 := consumeHandle(move h)
    return s1 + s2 + s3 + s4
}
";
    let ok_report = check_only(ok_src);
    assert!(ok_report.is_empty(), "expected zero diagnostics for valid frictionless code, got:\n{ok_report}");

    // 2. Reject moving out of `in` or `inout` parameter for non-`@copy` type.
    let bad_borrow_move = "\
use core.base
Handle :: struct { fd: i64 }
consume :: fn(h: move Handle) -> i64 = h.fd
badIn :: fn(h: in Handle) -> i64 = consume(move h)
badInout :: fn(h: inout Handle) -> i64 = consume(move h)
";
    let rep = check_only(bad_borrow_move);
    assert!(
        rep.matches("cannot move out of borrowed parameter `h`").count() == 2,
        "expected 2 borrowed-move errors, got:\n{rep}"
    );

    // 3. Reject use-after-move on non-`@copy` local (and repeated move inside a loop).
    let bad_uam = "\
use core.base
use core.ops
Handle :: struct { fd: i64 }
consume :: fn(h: move Handle) -> i64 = h.fd
badLinear :: fn() -> i64 {
    h := Handle.{ fd = 7 }
    a := consume(move h)
    return a + h.fd
}
badLoop :: fn() {
    h := Handle.{ fd = 7 }
    i := 0
    while i < 3 {
        _ = consume(move h)
        i = i + 1
    }
}
";
    let rep = check_only(bad_uam);
    assert!(
        rep.matches("use of moved value `h`").count() >= 2,
        "expected use-after-move errors for both linear and loop cases, got:\n{rep}"
    );

    // 4. Reject reading uninitialized `out` param, uninitialized local, and returning without initializing `out`.
    let bad_out = "\
use core.base
badReadOut :: fn(dst: out i64) -> i64 {
    x := dst
    dst = 1
    return x
}
badReadLocal :: fn() -> i64 {
    x: i64
    return x
}
badUninitReturn :: fn(dst: out i64, flag: bool) {
    if flag {
        dst = 42
    }
}
";
    let rep = check_only(bad_out);
    assert!(rep.contains("cannot read uninitialized `dst`"), "expected uninit `dst` read error:\n{rep}");
    assert!(rep.contains("cannot read uninitialized `x`"), "expected uninit local `x` read error:\n{rep}");
    assert!(
        rep.contains("`out` parameter `dst` must be initialized before returning"),
        "expected missing `out` init error:\n{rep}"
    );

    // 5. Reject returning reference to local variable from `-> inout T`.
    let bad_escape = "\
use core.base
badDangling :: fn(x: inout i64) -> inout i64 {
    local := x
    return local
}
";
    let rep = check_only(bad_escape);
    assert!(
        rep.contains("cannot return reference to local variable `local`"),
        "expected dangling projection error:\n{rep}"
    );
}

#[test]
fn amp_temporary_bind_works_for_in_only() {
    let src = "\
use core.base
use core.ops

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

bindI32 :: fn(x: in i32) -> i32 = x
bindIn :: fn(x: in i64) -> i64 = x
bindDefault :: fn(x: i64) -> i64 = x
takeMove :: fn(x: move i64) -> i64 = x
readBig :: fn(b: in Big) -> i64 = b.a + b.b + b.c + b.d
takeBig :: fn(b: move Big) -> i64 = b.a * 2 + b.b * 3 + b.c * 4 + b.d * 5
bump :: fn(x: inout i64, d: in i64) { x = x + d }
initOut :: fn(dst: out i64, v: in i64) { dst = v }

main :: fn() -> i64 {
    if bindI32(&4) != 4 { return -1 }
    s := bindIn(&4) + bindDefault(&5) + takeMove(move 6) + bindIn(x = &7) // 4+5+6+7 = 22
    r5 := readBig(&Big.{ a = 1, b = 2, c = 3, d = 4 })                    // 10
    r6 := takeBig(move Big.{ a = 1, b = 2, c = 3, d = 4 })                // 2+6+12+20 = 40
    local: i64 = 10
    bump(&local, &5)                                                      // local = 15
    outVal: i64
    initOut(&outVal, &8)                                                  // outVal = 8
    return s + r5 + r6 + local + outVal                                   // 22+10+40+15+8 = 95
}
";
    let (val, _) = run(src, &[]);
    assert_eq!(val, Value::Int(95));

    // `&rvalue` must be rejected on `inout` and `out` (`E281`), and `&` must be rejected on `move` (`E324`).
    let bad = "\
use core.base
use core.ops

Handle :: struct { fd: i64 }
bump :: fn(x: inout i32) { x = x + 1 }
initOut :: fn(x: out i32) { x = 1 }
consume :: fn(h: move Handle) -> i64 = h.fd

badInoutLit :: fn() { bump(&4) }
badOutLit :: fn() { initOut(&4) }
badInoutReadOnlyParam :: fn(ro: in i32) { bump(&ro) }
badMoveAmp :: fn() -> i64 {
    h := Handle.{ fd = 9 }
    return consume(&h)
}
";
    let rep = check_only(bad);
    assert_eq!(
        rep.matches("error[E281]").count(),
        3,
        "expected 3 E281 errors (inout &4, out &4, inout &ro), got:\n{rep}"
    );
    assert!(
        rep.contains("error[E324]: `move` parameter does not accept `&` marker")
            && rep.contains("replace `&` with `move`"),
        "expected E324 with `replace `&` with `move`` fixit for `consume(&h)`, got:\n{rep}"
    );
    assert!(
        rep.contains("temporary binding (`&value`) is only allowed for `in` parameters")
            && rep.contains("bind `4` to a local variable first"),
        "expected note + help for `&4` on inout/out, got:\n{rep}"
    );
    assert!(
        rep.contains("`ro` is declared `in` (read-only) here")
            && rep.contains("change `ro` from `in` to `inout`"),
        "expected note + fixit for `&ro` read-only parameter, got:\n{rep}"
    );
}

#[test]
fn for_mut_borrow_amp_shorthand_and_inout_slice_params() {
    let ok = "\
use core.base
use core.ops

mapAmp :: fn(x: inout []i32, f: fn(i32) -> i32) {
    for &e in x {
        e = f(e)
    }
}

mapInout :: fn(x: inout []i32, f: fn(i32) -> i32) {
    for inout e in x {
        e = f(e)
    }
}

main :: fn() -> i64 {
    a := [1, 2, 3i32]
    mapAmp(&a) { $0 * 2 }       // [2, 4, 6]
    mapInout(&a) { $0 + 1 }     // [3, 5, 7]
    for &e in a {
        e = e * 10              // [30, 50, 70]
    }
    return (a[0] + a[1] + a[2]).to(i64)
}
";
    let (val, _ir) = run(ok, &[]);
    assert_eq!(val, Value::Int(150));

    // Reject `for &e in x` and `for inout e in x` on a read-only `in []i32` parameter.
    let bad = "\
use core.base
use core.ops

badAmp :: fn(x: in []i32) {
    for &e in x {
        e = e + 1
    }
}

badInout :: fn(x: in []i32) {
    for inout e in x {
        e = e + 1
    }
}
";
    let rep = check_only(bad);
    assert_eq!(
        rep.matches("error[E281]").count(),
        2,
        "expected 2 E281 errors for mutable for-loops over read-only `in []i32` params, got:\n{rep}"
    );
    assert!(
        rep.contains("mutable iteration requires a mutable iterable")
            && rep.contains("`x` is declared `in` (read-only) here")
            && rep.contains("change `x` from `in` to `inout`"),
        "expected rich context + fixit for `for &e in x` on read-only param, got:\n{rep}"
    );
}

#[test]
fn rich_e281_not_assignable_diagnostics() {
    let bad = "\
use core.base
use core.ops

LIMIT :: 100
Opt :: enum { some(i32), none }
getVal :: fn() -> i32 = 42

mapInout :: fn(x: inout []i32, f: fn(i32) -> i32) {
    for e in x {
        e = f(e)
    }
}

mapExplicitIn :: fn(x: inout []i32) {
    for in e in x {
        e = e + 1
    }
}

mapReadOnly :: fn(x: in []i32, f: fn(i32) -> i32) {
    for e in x {
        e = f(e)
    }
}

rangeMut :: fn() {
    for i in 0..10 {
        i = i + 1
    }
}

localConst :: fn() {
    X :: 10
    X = 20
}

moduleConst :: fn() {
    LIMIT = 200
}

matchAndIs :: fn(o: Opt) {
    match o {
        .some(v) => { v = 1 }
        .none => {}
    }
    if o is .some(w) {
        w = 2
    }
}

badTemps :: fn() {
    getVal() = 1
    (1 + 2) = 3
}

inlineParam :: fn() -> fn(i32) -> i32 {
    return fn(a: i32) -> i32 {
        a = a + 1
        return a
    }
}
";
    let rep = check_only(bad);
    assert_eq!(
        rep.matches("error[E281]").count(),
        11,
        "expected 11 E281 diagnostics, got:\n{rep}"
    );
    // Generic fallback help must be suppressed when specific help is provided.
    assert!(
        !rep.contains("a local, a global, an inout or out parameter, or a field of one of them can be"),
        "expected generic fallback help to be replaced by case-specific help, got:\n{rep}"
    );
    // 1. Read-only `for e in x` on `inout` slice: note at loop, line-numbered `&` and `inout` diff fixits, tailored help.
    assert!(
        rep.contains("e is bound read-only by this for loop")
            && rep.contains("borrow `e` mutably with `&`")
            && rep.contains("┃− for e in x {")
            && rep.contains("┃+ for &e in x {")
            && rep.contains("┃+ for inout e in x {")
            && !rep.contains("╰─+&")
            && rep.contains("borrow each element mutably with for &e in x (or for inout e in x)"),
        "missing rich diagnostic for `for e in x` on inout slice:\n{rep}"
    );
    // 2. Explicit `for in e in x`: line-numbered diff replaces `for in e in x` with `for &e in x` / `for inout e in x`.
    assert!(
        rep.contains("e is explicitly bound in (read-only) in this for loop")
            && rep.contains("┃− for in e in x {")
            && rep.contains("┃+ for &e in x {")
            && rep.contains("┃+ for inout e in x {"),
        "missing rich diagnostic for `for in e in x`:\n{rep}"
    );
    // 3. `for e in x` on read-only `in []i32` param: notes both param & loop and advises both changes.
    assert!(
        rep.contains("x is declared in (read-only) here")
            && rep.contains("make x an inout parameter and borrow elements mutably")
            && rep.contains("&e in x"),
        "missing rich diagnostic for `for e in x` on read-only param:\n{rep}"
    );
    // 4. Range loop variable: warns it's a range (no bogus `&` fixit).
    assert!(
        rep.contains("i iterates over a range and is bound read-only here")
            && rep.contains("range loop variables cannot be mutated in place"),
        "missing rich diagnostic for range loop variable:\n{rep}"
    );
    // 5. Local and module `::` constants: note at declaration + `:: → :=` fixit.
    assert!(
        rep.contains("X is declared as a constant (::) here")
            && rep.contains("declare `X` as a mutable variable with `:=`")
            && rep.contains("LIMIT is declared as a constant (::) here")
            && rep.contains("declare `LIMIT` as a mutable global with `:=`"),
        "missing rich diagnostic for local/module constants:\n{rep}"
    );
    // 6. `match` and `is` pattern bindings (also verifying fresh `tmp := v` placeholder when name is `v`).
    assert!(
        rep.contains("v is bound read-only by this match pattern")
            && rep.contains("tmp := v")
            && rep.contains("w is bound read-only by this is pattern"),
        "missing rich diagnostic for match/is pattern bindings:\n{rep}"
    );
    // 7. Non-inout call result and temporary expression.
    assert!(
        rep.contains("call returns a temporary value, not a mutable place")
            && rep.contains("only calls returning -> inout T can be assigned to")
            && rep.contains("temporary value cannot be assigned to"),
        "missing rich diagnostic for call result / temporary:\n{rep}"
    );
    // 8. Inline `fn(a: i32)` parameter.
    assert!(
        rep.contains("`a` is a parameter with no mode: the function reads it")
            && rep.contains("make `a` an `inout` parameter"),
        "missing rich diagnostic for inline fn parameter:\n{rep}"
    );
}

#[test]
fn automatic_regions_from_clauses_and_strip_ownership_end_to_end() {
    let src = "\
use core.base
use core.ops
use core.str.str

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

// 1. Automatic single-source region (no `from(...)` syntax needed): borrows from `x`.
firstOf :: fn(x: in Big, unused: i64) -> in Big {
    if unused == 0 { return x }
    return x
}

// 2. Explicit `from(a)`: only `a` is captured, so `b` keeps `nocapture` after `strip-ownership`!
pickFirst :: fn(a: in Big, b: in Big) -> in Big from(a) {
    _ = b.a
    return a
}

// 3. Explicit `from(a, b)`: both `a` and `b` carry regions and both omit `nocapture`.
pickEither :: fn(a: in Big, b: in Big, takeA: bool) -> in Big from(a, b) {
    if takeA { return a }
    return b
}

// 4. Explicit `from(.static)`: immortal string view borrows from no parameter.
greeting :: fn(ignored: in Big) -> str from(.static) {
    _ = ignored.a
    return \"ok\"
}

main :: fn() -> i64 {
    x := Big.{ a = 10, b = 20, c = 30, d = 40 }
    y := Big.{ a = 1, b = 2, c = 3, d = 4 }
    r1 := firstOf(x, 0)
    r2 := pickFirst(x, y)
    r3 := pickEither(x, y, false)
    g := greeting(x)
    bonus := if g.len() == 2 { 2i64 } else { 0i64 }
    return r1.a + r2.b + r3.c + bonus
}
";
    let (val, ir) = run(src, &[]);
    assert_eq!(val, Value::Int(10 + 20 + 3 + 2));

    // Check synthesized DIL regions before `strip-ownership`:
    let first_of = ir.lines().find(|l| l.starts_with("func.func") && l.contains("firstOf$")).unwrap();
    assert!(
        first_of.contains("%x: !llvm.ptr {borrow, region = \"r0\"")
            && first_of.contains("borrow, holds = [\"r0\"]"),
        "expected automatic region on `firstOf`, got:\n{first_of}"
    );
    let pick_first = ir.lines().find(|l| l.starts_with("func.func") && l.contains("pickFirst$")).unwrap();
    assert!(
        pick_first.contains("%a: !llvm.ptr {borrow, region = \"r0\"")
            && pick_first.contains("%b: !llvm.ptr {borrow, nonnull")
            && pick_first.contains("borrow, holds = [\"r0\"]"),
        "expected `region = \"r0\"` only on `%a` in `pickFirst`, got:\n{pick_first}"
    );
    let pick_either = ir.lines().find(|l| l.starts_with("func.func") && l.contains("pickEither$")).unwrap();
    assert!(
        pick_either.contains("%a: !llvm.ptr {borrow, region = \"r0\"")
            && pick_either.contains("%b: !llvm.ptr {borrow, region = \"r1\"")
            && pick_either.contains("holds = [\"r0\", \"r1\"]"),
        "expected both regions on `pickEither`, got:\n{pick_either}"
    );
    let greeting = ir.lines().find(|l| l.starts_with("func.func") && l.contains("greeting$")).unwrap();
    assert!(
        !greeting.contains("region =") && !greeting.contains("holds ="),
        "expected `from(.static)` to emit no region/holds, got:\n{greeting}"
    );

    // Check post-strip LLVM hints:
    let stripped = strip_built(src);
    let pf_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("pickFirst$")).unwrap();
    let (pf_a, pf_b) = pf_s.split_once("%b:").expect("%b in pickFirst");
    assert!(pf_a.contains("readonly") && !pf_a.contains("nocapture"), "captured `%a` must omit nocapture:\n{pf_s}");
    assert!(pf_b.contains("readonly") && pf_b.contains("nocapture"), "uncaptured `%b` must keep nocapture:\n{pf_s}");
    let pe_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("pickEither$")).unwrap();
    assert!(!pe_s.contains("nocapture"), "both params captured in pickEither:\n{pe_s}");
    let gr_s = stripped.lines().find(|l| l.starts_with("func.func") && l.contains("greeting$")).unwrap();
    assert!(gr_s.contains("readonly") && gr_s.contains("nocapture"), "static return leaves param nocapture:\n{gr_s}");

    // Check frontend diagnostics for ambiguous region, mismatched `from(...)`, and unknown param:
    let diag_ambig = check_only(
        "use core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\nambig :: fn(a: in Big, b: in Big) -> in Big { return a }\n",
    );
    assert!(
        diag_ambig.contains("ambiguous return region") && diag_ambig.contains("from(a)"),
        "expected ambiguity diagnostic:\n{diag_ambig}"
    );

    let diag_mismatch = check_only(
        "use core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\nbad :: fn(a: in Big, b: in Big) -> in Big from(a) { return b }\n",
    );
    assert!(
        diag_mismatch.contains("cannot return view borrowed from `b`"),
        "expected region mismatch diagnostic:\n{diag_mismatch}"
    );

    let diag_static = check_only(
        "use core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\nbadStatic :: fn(a: in Big) -> in Big from(.static) { return a }\n",
    );
    assert!(
        diag_static.contains("cannot return view borrowed from parameter `a`"),
        "expected static provenance diagnostic:\n{diag_static}"
    );

    let diag_unknown = check_only(
        "use core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\nbadName :: fn(a: in Big) -> in Big from(nope) { return a }\n",
    );
    assert!(
        diag_unknown.contains("unknown `nope`"),
        "expected unknown `from(...)` target diagnostic:\n{diag_unknown}"
    );
}
