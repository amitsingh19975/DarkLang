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
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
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
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    fe.check_type_decls(&[file]);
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
use std.core.base
use std.core.ops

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
        read_big_line.contains("%b: !llvm.ptr {borrow, copied, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}"),
        "expected `readBig` (32 B) to pass by `!llvm.ptr {{borrow, copied, nonnull, noundef, dereferenceable = 32, align = 8}}`, got:\n{read_big_line}"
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
    assert!(ff_lines.iter().any(|l| l.contains("!llvm.ptr {borrow, copied, nonnull, noundef, dereferenceable = 32 : i64, align = 8 : i64}")));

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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops
use std.core.array.FixedArray
use std.core.slice.Slice
use std.core.index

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
    // 1. Valid frictionless usage: plain `Copy` structs, primitives, reinitializing `~Copy` after move, and `in`/`inout` reuse.
    let ok_src = "\
use std.core.base
use std.core.ops

Point :: struct { x: i64, y: i64 }

Handle :: struct: ~Copy { fd: i64 }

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

    // 2. Reject moving out of `in` or `inout` parameter for non-`Copy` (`~Copy`) type.
    let bad_borrow_move = "\
use std.core.base
Handle :: struct: ~Copy { fd: i64 }
consume :: fn(h: move Handle) -> i64 = h.fd
badIn :: fn(h: in Handle) -> i64 = consume(move h)
badInout :: fn(h: inout Handle) -> i64 = consume(move h)
";
    let rep = check_only(bad_borrow_move);
    assert!(
        rep.matches("cannot move out of borrowed parameter `h`").count() == 2,
        "expected 2 borrowed-move errors, got:\n{rep}"
    );

    // 3. Reject use-after-move on non-`Copy` (`~Copy`) local (and repeated move inside a loop).
    let bad_uam = "\
use std.core.base
use std.core.ops
Handle :: struct: ~Copy { fd: i64 }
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
use std.core.base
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
use std.core.base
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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops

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
use std.core.base
use std.core.ops
use std.core.str.str

Big :: struct { a: i64, b: i64, c: i64, d: i64 }

// 1. Automatic single-source region (no `@borrows` needed): borrows from `x`.
firstOf :: fn(x: in Big, unused: i64) -> in Big {
    if unused == 0 { return x }
    return x
}

// 2. Explicit `@borrows(a)`: only `a` is captured, so `b` keeps `nocapture` after `strip-ownership`!
@borrows(a)
pickFirst :: fn(a: in Big, b: in Big) -> in Big {
    _ = b.a
    return a
}

// 3. Explicit `@borrows(a, b)`: both `a` and `b` carry regions and both omit `nocapture`.
@borrows(a, b)
pickEither :: fn(a: in Big, b: in Big, takeA: bool) -> in Big {
    if takeA { return a }
    return b
}

// 4. Explicit `@borrows(.static)`: immortal string view borrows from no parameter.
@borrows(.static)
greeting :: fn(ignored: in Big) -> str {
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
        "expected `@borrows(.static)` to emit no region/holds, got:\n{greeting}"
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

    // With no `self` and no `@borrows`, the result borrows from every borrowed parameter.
    let either = check_only(
        "use std.core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\neither :: fn(a: in Big, b: in Big, t: bool) -> in Big {\nif t { return a }\nreturn b\n}\n",
    );
    assert!(!either.contains("error["), "both parameters are sources:\n{either}");

    let diag_mismatch = check_only(
        "use std.core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\n@borrows(a)\nbad :: fn(a: in Big, b: in Big) -> in Big { return b }\n",
    );
    assert!(
        diag_mismatch.contains("cannot return view borrowed from `b`"),
        "expected region mismatch diagnostic:\n{diag_mismatch}"
    );

    let diag_static = check_only(
        "use std.core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\n@borrows(.static)\nbadStatic :: fn(a: in Big) -> in Big { return a }\n",
    );
    assert!(
        diag_static.contains("cannot return view borrowed from parameter `a`"),
        "expected static provenance diagnostic:\n{diag_static}"
    );

    let diag_unknown = check_only(
        "use std.core.base\nBig :: struct { a: i64, b: i64, c: i64, d: i64 }\n@borrows(nope)\nbadName :: fn(a: in Big) -> in Big { return a }\n",
    );
    assert!(
        diag_unknown.contains("unknown `nope`"),
        "expected unknown `@borrows` target diagnostic:\n{diag_unknown}"
    );
}

#[test]
fn explicit_drop_linear_types_end_to_end_and_diagnostics() {
    // 1. Valid linear type usage: method-level `@drop(.explicit, msg?)`, multiple droppers,
    //    returning, chaining `tx = tx.step()`, consuming across all branches of `if`/`match`,
    //    `std.core.mem.forget`, and wrapping inside an RAII guard with automatic `@drop` (including `if self.tx is .some(tx)`).
    let ok = r#"
use std.core.base
use std.core.ops
use std.core.option.{ Option }
use std.core.mem.{ forget }

Tx :: struct {
    id: i64,
}

extend Tx {
    begin :: fn(id: i64) -> Tx = .{ id = id }
    step :: fn(move self) -> Tx {
        v := self
        v.id = v.id + 1
        return v
    }
    @drop(.explicit, "commit pending changes")
    commit :: fn(move self) -> i64 = self.id * 10
    @drop(.explicit, "discard pending changes")
    rollback :: fn(move self) -> i64 = -self.id
}

Handle :: struct {
    fd: i64,
}

extend Handle {
    open :: fn(fd: i64) -> Handle = .{ fd = fd }
    @drop(.explicit, "closes the underlying fd")
    close :: fn(move self) -> i64 = self.fd + 100
}

TxGuard :: struct {
    tx: Tx,
}

extend TxGuard {
    @drop
    drop :: fn(move self) {
        _ = self.tx.rollback()
    }
}

OptTxGuard :: struct {
    tx: Option(Tx),
}

extend OptTxGuard {
    @drop
    drop :: fn(move self) {
        if self.tx is .some(tx) {
            _ = tx.rollback()
        }
    }
}

useBranches :: fn(cond: bool) -> i64 {
    tx := Tx.begin(3)
    tx = tx.step()
    if cond {
        return tx.commit()
    } else {
        return tx.rollback()
    }
}

useMatch :: fn(opt: move Option(Tx)) -> i64 {
    return match opt {
        .some(t) => t.commit(),
        .none => 0,
    }
}

main :: fn() -> i64 {
    a := useBranches(true)
    b := useBranches(false)
    c := useMatch(.some(Tx.begin(2)))
    d := useMatch(.none)
    h := Handle.open(5)
    e := h.close()
    tx_f := Tx.begin(9)
    forget(move tx_f)
    {
        g := TxGuard.{ tx = Tx.begin(7) }
        og := OptTxGuard.{ tx = .some(Tx.begin(8)) }
        og2 := OptTxGuard.{ tx = .none }
    }
    return a + b + c + d + e
}
"#;
    let (val, _ir) = run(ok, &[]);
    // a = 40, b = -4, c = 20, d = 0, e = 105 => 161
    assert_eq!(val, Value::Int(161));

    // 2. Aggregated multi-dropper diagnostics (with messages, without messages, and single dropper with extra args)
    let diag_multi = check_only(r#"
use std.core.base

Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "commit pending changes")
    commit :: fn(move self) {}
    @drop(.explicit, "discard pending changes")
    rollback :: fn(move self) {}
}

Gate :: struct { id: i64 }
extend Gate {
    @drop(.explicit)
    open :: fn(move self) {}
    @drop(.explicit)
    abort :: fn(move self) {}
}

RawBuf :: struct { ptr: i64 }
extend RawBuf {
    @drop(.explicit, "frees backing buffer")
    deinit :: fn(move self, inout alloc: i64) {}
}

bad :: fn() {
    tx := Tx.{ id = 1 }
    g := Gate.{ id = 2 }
    buf := RawBuf.{ ptr = 3 }
}
"#);
    assert!(
        diag_multi.contains("error[E338]: linear value tx of type Tx goes out of scope")
            && diag_multi.contains("tx goes out of scope unconsumed")
            && diag_multi.contains(".commit() — commit pending changes")
            && diag_multi.contains(".rollback() — discard pending changes"),
        "expected aggregated multi-dropper E338 messages:\n{diag_multi}"
    );
    assert!(
        diag_multi.contains("consume g with .open() or .abort()"),
        "expected concise multi-dropper call list:\n{diag_multi}"
    );
    assert!(
        diag_multi.contains("consume buf with .deinit(inout alloc) — frees backing buffer"),
        "expected single dropper signature + message:\n{diag_multi}"
    );

    // 3. Early return leak, overwrite leak, wildcard discard, unused temp, branch mismatch, match wildcard
    let diag_cases = check_only(r#"
use std.core.base
use std.core.option.{ Option }
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "must consume Tx")
    done :: fn(move self) {}
}
makeTx :: fn() -> Tx = .{ id = 1 }

earlyRet :: fn(c: bool) {
    tx := makeTx()
    if c { return }
    tx.done()
}

overwrite :: fn() {
    tx := makeTx()
    tx = makeTx()
    tx.done()
}

discardVar :: fn() {
    tx := makeTx()
    _ = tx
}

unusedTemp :: fn() {
    makeTx()
}

branchMismatch :: fn(c: bool) {
    tx := makeTx()
    if c {
        tx.done()
    }
}

matchWildcard :: fn(o: move Option(Tx)) {
    match o {
        .some(_) => {}
        .none => {}
    }
}
"#);
    assert!(diag_cases.contains("error[E338]") && diag_cases.contains("is not consumed before returning"), "expected early return leak:\n{diag_cases}");
    assert!(diag_cases.contains("is overwritten"), "expected overwrite leak:\n{diag_cases}");
    assert!(diag_cases.contains("cannot be discarded with `_ = ...`"), "expected discard leak:\n{diag_cases}");
    assert!(diag_cases.contains("is discarded"), "expected unused temp leak:\n{diag_cases}");
    assert!(diag_cases.contains("error[E339]") && diag_cases.contains("is consumed on one branch"), "expected E339 branch mismatch:\n{diag_cases}");
    assert!(diag_cases.contains("is ignored by `_`"), "expected match wildcard leak:\n{diag_cases}");

    // 4. Transitive linear wrapper (struct, tuple) reports specific linear field (`w.inner`, `t.0`)
    let diag_trans = check_only(r#"
use std.core.base
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "finish inner Tx")
    done :: fn(move self) {}
}
Wrap :: struct { inner: Tx }
bad :: fn() {
    w := Wrap.{ inner = Tx.{ id = 1 } }
    t := (Tx.{ id = 2 }, 10i64)
}
"#);
    assert!(
        diag_trans.contains("error[E338]: linear value w.inner of type Tx")
            && diag_trans.contains("linear value t.0 of type Tx")
            && diag_trans.contains("finish inner Tx"),
        "expected field-specific transitive linear diagnostics:\n{diag_trans}"
    );

    // 5. Strict declaration validation:
    //    - `@drop(.explicit)` on struct is rejected
    //    - `@copy` + `@drop(.explicit)` is rejected
    //    - `@drop` + `@drop(.explicit)` on same type is rejected
    //    - duplicate `@drop` is rejected
    //    - `@drop(.explicit)` on non-`move self` or free fn is rejected
    //    - `@drop` with extra params or non-unit return is rejected
    //    - non-`@drop(.explicit)` `move self` helper forgetting to consume `self` is rejected!
    let diag_decl = check_only(r#"
use std.core.base

@drop(.explicit, "nope")
OnStruct :: struct { x: i64 }
useOnStruct :: fn(s: OnStruct) {}

CopyBad :: struct: Copy { x: i64 }
extend CopyBad {
    @drop(.explicit)
    finish :: fn(move self) {}
}

BothBad :: struct { x: i64 }
extend BothBad {
    @drop
    drop :: fn(move self) {}
    @drop(.explicit)
    close :: fn(move self) {}
}

DupDrop :: struct { x: i64 }
extend DupDrop {
    @drop
    drop1 :: fn(move self) {}
    @drop
    drop2 :: fn(move self) {}
}

BadSig :: struct { x: i64 }
extend BadSig {
    @drop(.explicit)
    notMove :: fn(in self) {}
}

BadAutoSig :: struct { x: i64 }
extend BadAutoSig {
    @drop
    drop :: fn(move self, extra: i64) -> i64 = extra
}

@drop(.explicit)
freeDrop :: fn(x: i64) {}

StrictTx :: struct { id: i64 }
extend StrictTx {
    @drop(.explicit)
    commit :: fn(move self) {}
    // NOT marked `@drop(.explicit)`: forgetting to consume `self` MUST fail!
    leakyHelper :: fn(move self) -> i64 {
        return self.id
    }
}
"#);
    let norm_decl: String = diag_decl.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm_decl.contains("error[E337]: @drop must be placed on a move self method inside extend OnStruct"),
        "expected E337 struct-level @drop rejection:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: Copy type CopyBad cannot declare @drop(.explicit)"),
        "expected E337 Copy + @drop(.explicit) rejection:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: type BothBad cannot have both @drop and @drop(.explicit)"),
        "expected E337 @drop + @drop(.explicit) conflict:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: type DupDrop cannot have multiple automatic @drop destructors"),
        "expected E337 duplicate @drop rejection:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: @drop(.explicit) method must take move self as its first parameter")
            && norm_decl.contains("change receiver to `move self`"),
        "expected E337 non-move self rejection with auto-fix:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: automatic @drop destructor cannot take extra parameters"),
        "expected E337 @drop extra param rejection:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E337]: @drop(.explicit) can only be placed on a method inside extend T"),
        "expected E337 free fn @drop(.explicit) rejection:\n{diag_decl}"
    );
    assert!(
        norm_decl.contains("error[E338]: linear value self of type StrictTx is not consumed before returning"),
        "expected E338 non-dropper `move self` helper leak to be caught:\n{diag_decl}"
    );
}

#[test]
fn nested_linear_fields_and_wrapper_field_consumption() {
    // 1. Valid: consuming individual linear fields of wrapper structs & tuples, reassigning a moved linear field,
    //    and consuming nested linear fields inside `@drop(.explicit)` and `@drop` methods.
    let ok = r#"
use std.core.base
use std.core.ops

Tx :: struct { id: i64 }
extend Tx {
    begin :: fn(id: i64) -> Tx = .{ id = id }
    @drop(.explicit)
    commit :: fn(move self) -> i64 = self.id * 10
}

Pair :: struct {
    tx: Tx,
    n: i64,
}

Outer :: struct {
    tx: Tx,
    tag: i64,
}
extend Outer {
    @drop(.explicit)
    close :: fn(move self) -> i64 {
        return self.tx.commit() + self.tag
    }
}

useWrapper :: fn() -> i64 {
    p := Pair.{ tx = Tx.begin(3), n = 7 }
    a := p.tx.commit()
    // Reassign moved linear field and consume it again:
    p.tx = Tx.begin(4)
    b := p.tx.commit()
    return a + b + p.n
}

useTuple :: fn() -> i64 {
    t := (Tx.begin(2), 5i64)
    v := t.0.commit()
    return v + t.1
}

main :: fn() -> i64 {
    o := Outer.{ tx = Tx.begin(1), tag = 9 }
    return useWrapper() + useTuple() + o.close()
}
"#;
    let (val, _ir) = run(ok, &[]);
    // useWrapper = 30 + 40 + 7 = 77; useTuple = 20 + 5 = 25; o.close = 10 + 9 = 19 => 121
    assert_eq!(val, Value::Int(121));

    // 2. Diagnostics:
    //    - `@drop(.explicit)` method forgetting to consume a nested linear field `self.tx`
    //    - automatic `@drop` method forgetting to consume a nested linear field `self.tx`
    //    - reading moved field `p.tx` after `p.tx.commit()`
    //    - reading whole `p` after `p.tx.commit()` (partially moved value)
    let diag = check_only(r#"
use std.core.base
use std.core.option.{ Option }

Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "commit tx")
    commit :: fn(move self) {}
}

OuterExplicit :: struct { tx: Tx }
extend OuterExplicit {
    @drop(.explicit)
    close :: fn(move self) {}
}

OuterAuto :: struct { tx: Option(Tx) }
extend OuterAuto {
    @drop
    drop :: fn(move self) {
        if self.tx is .some(t) {
            _ = t.id
        }
    }
}

Pair :: struct { tx: Tx, n: i64 }
readWhole :: fn(p: in Pair) -> i64 = p.n

badPartial :: fn() {
    p := Pair.{ tx = Tx.{ id = 1 }, n = 2 }
    p.tx.commit()
    _ = p.tx.id
    _ = readWhole(p)
}
"#);
    assert!(
        diag.contains("error[E338]: linear value self.tx of type Tx goes out of scope"),
        "expected E338 nested linear field leak inside @drop(.explicit):\n{diag}"
    );
    assert!(
        diag.contains("error[E338]: linear value t of type Tx goes out of scope"),
        "expected E338 unconsumed `if self.tx is .some(t)` binding inside @drop:\n{diag}"
    );
    assert!(
        diag.contains("use of moved field p.tx") && diag.contains("moved field p.tx read here"),
        "expected styled use of moved field diagnostic:\n{diag}"
    );
    assert!(
        diag.contains("use of partially moved value p") && diag.contains("p read here after field move"),
        "expected styled use of partially moved value diagnostic:\n{diag}"
    );
}

#[test]
fn defer_control_flow_and_linear_types_diagnostics() {
    // 1. Valid: linear `@drop(.explicit)` consumed by `defer` on both early return and normal exit,
    //    `out` param initialized by `defer`, and local `break`/`return` inside loop/closure within `defer`.
    let ok = r#"
use std.core.base
use std.core.ops

Tx :: struct { id: i64 }

extend Tx {
    begin :: fn(id: i64) -> Tx = .{ id = id }
    @drop(.explicit, "closes tx")
    close :: fn(move self) {}
}

work :: fn(t: in Tx) -> i64 = t.id

runTx :: fn(early: bool) -> i64 {
    tx := Tx.begin(10)
    defer tx.close()
    if early {
        return work(tx)
    }
    return work(tx) + 5
}

initViaDefer :: fn(out r: i64) {
    defer { r = 30 }
}

localInsideDefer :: fn() -> i64 {
    acc := 0i64
    defer {
        i := 0i64
        while i < 5 {
            i = i + 1
            if i == 2 { break }
        }
        f := fn() -> i64 { return i }
        acc = f()
    }
    return 12
}

main :: fn() -> i64 {
    x: i64
    initViaDefer(out x)
    return runTx(true) + runTx(false) + x + localInsideDefer()
}
"#;
    let (val, _ir) = run(ok, &[]);
    // 10 + 15 + 30 + 12 = 67
    assert_eq!(val, Value::Int(67));

    // 2. Escaping `return`, `break`, `continue` out of `defer` are rejected (E336)
    let diag_escape = check_only(r#"
use std.core.base

badReturn :: fn() -> i64 {
    defer { return 1 }
    return 0
}

badBreak :: fn() {
    while true {
        defer { break }
    }
}

badContinue :: fn() {
    while true {
        defer { continue }
    }
}
"#);
    assert!(
        diag_escape.contains("error[E336]: cannot return out of a defer"),
        "expected E336 for return in defer:\n{diag_escape}"
    );
    assert!(
        diag_escape.contains("error[E336]: cannot break out of a defer"),
        "expected E336 for break in defer:\n{diag_escape}"
    );
    assert!(
        diag_escape.contains("error[E336]: cannot continue out of a defer"),
        "expected E336 for continue in defer:\n{diag_escape}"
    );

    // 3. Compound `defer { ... }` blocks stay STRICT (never silently skip side effects on move),
    //    duplicate deferred drops for the same variable in one scope are rejected,
    //    and discarded linear values inside `defer` are rejected!
    let diag_linear = check_only(r#"
use std.core.base

Tx :: struct { id: i64 }

extend Tx {
    begin :: fn(id: i64) -> Tx = .{ id = id }
    @drop(.explicit)
    close :: fn(move self) {}
    @drop(.explicit)
    rollback :: fn(move self) {}
}

movedBeforeCompoundDefer :: fn() {
    tx := Tx.begin(1)
    defer { tx.close() }
    tx.close()
}

movedBeforeEarlyReturnCompoundDefer :: fn(c: bool) {
    tx := Tx.begin(2)
    defer { tx.close() }
    if c {
        tx.close()
        return
    }
}

duplicateDeferredDrop :: fn() {
    tx := Tx.begin(3)
    defer tx.rollback()
    defer tx.close()
}

discardedLinearInDefer :: fn() {
    defer Tx.begin(4)
}
"#);
    assert_eq!(
        diag_linear.matches("use of moved value `tx`").count(),
        2,
        "expected 2 strict use-after-move diagnostics for compound defer blocks:\n{diag_linear}"
    );
    assert!(
        diag_linear.contains("error[E340]: duplicate deferred drop for tx in the same scope")
            && diag_linear.contains("second deferred drop for tx"),
        "expected E340 duplicate deferred drop diagnostic:\n{diag_linear}"
    );
    assert!(
        diag_linear.contains("error[E338]: linear value of type Tx is discarded"),
        "expected E338 discarded linear diagnostic inside defer:\n{diag_linear}"
    );
}

#[test]
fn move_aware_deferred_explicit_drop_end_to_end() {
    // Verifies auto-disarming `defer x.explicitDrop(...)` at runtime with an event log:
    // 1. Fallible multi-step init (`initPair` returning `Result(Pair, i64)`):
    //    - on error after `a` is created: `defer a.deinit(inout log)` RUNS!
    //    - on success returning `.ok(Pair.{ a, b })`: `defer a.deinit(...)` is SKIPPED (no double drop)!
    // 2. Transaction fallback (`defer tx.rollback()` + conditional `if doCommit { tx.commit() }`):
    //    - when `doCommit == true`: only `commit` runs (rollback disarmed via drop flag)
    //    - when `doCommit == false`: only `rollback` runs at scope exit
    let src = r#"
use std.core.base
use std.core.ops
use std.core.result.{ Result }
use std.core.ptr.{ Ptr }

Log :: struct {
    items: FixedArray(i64, 16),
    len: usize,
}
extend Log {
    new :: fn() -> Log = .{
        items = [0i64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        len = 0usize,
    }
    push :: fn(inout self, v: i64) {
        self.items[self.len] = v
        self.len = self.len + 1usize
    }
}

Buf :: struct {
    id: i64,
    log: Ptr(Log),
}
extend Buf {
    alloc :: fn(id: i64, log: Ptr(Log), fail: bool) -> Result(Buf, i64) {
        if fail {
            return .err(-id)
        }
        return .ok(Buf.{ id = id, log = log })
    }
    @drop(.explicit, "frees the buffer")
    deinit :: fn(move self) {
        unsafe { self.log.push(100 + self.id) }
    }
}

Pair :: struct {
    a: Buf,
    b: Buf,
}

initPair :: fn(log: Ptr(Log), failB: bool) -> Result(Pair, i64) {
    a := match Buf.alloc(1, log, false) {
        .ok(v) => v,
        .err(e) => return .err(e),
    }
    defer a.deinit()

    b := match Buf.alloc(2, log, failB) {
        .ok(v) => v,
        .err(e) => return .err(e),
    }
    return .ok(Pair.{ a = a, b = b })
}

Tx :: struct {
    id: i64,
    log: Ptr(Log),
}
extend Tx {
    begin :: fn(id: i64, log: Ptr(Log)) -> Tx = .{ id = id, log = log }
    @drop(.explicit, "commit transaction")
    commit :: fn(move self) {
        unsafe { self.log.push(200 + self.id) }
    }
    @drop(.explicit, "rollback transaction")
    rollback :: fn(move self) {
        unsafe { self.log.push(300 + self.id) }
    }
}

runTx :: fn(log: Ptr(Log), id: i64, doCommit: bool) {
    tx := Tx.begin(id, log)
    defer tx.rollback()
    if doCommit {
        tx.commit()
    }
    unsafe { log.push(50 + id) }
}

main :: fn() -> i64 {
    log := Log.new()
    lp := Ptr.of(&log)

    // 1a. failB = true -> `a` deinit runs (101)
    r1 := initPair(lp, true)
    match r1 {
        .ok(p) => { p.a.deinit(); p.b.deinit() }
        .err(e) => { unsafe { lp.push(e) } }
    }

    // 1b. failB = false -> `defer a.deinit()` skipped on `.ok`, then caller frees `p.a` (101) and `p.b` (102) once!
    r2 := initPair(lp, false)
    match r2 {
        .ok(p) => { p.a.deinit(); p.b.deinit() }
        .err(e) => { unsafe { lp.push(e) } }
    }

    // 2a. doCommit = true -> commit (205), body (55), rollback SKIPPED!
    runTx(lp, 5, true)

    // 2b. doCommit = false -> body (56), rollback (306) at scope exit!
    runTx(lp, 6, false)

    // Expected log (len == 8): [101, -2, 101, 102, 205, 55, 56, 306]
    if log.len != 8usize { return 900 }
    if log.items[0] != 101 { return 1 }
    if log.items[1] != -2  { return 2 }
    if log.items[2] != 101 { return 3 }
    if log.items[3] != 102 { return 4 }
    if log.items[4] != 205 { return 5 }
    if log.items[5] != 55  { return 6 }
    if log.items[6] != 56  { return 7 }
    if log.items[7] != 306 { return 8 }
    return 0
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(0));

    // Also verify using `tx` after conditional move `if c { tx.commit() }` is STILL caught as use-after-move!
    let diag = check_only(r#"
use std.core.base
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit) commit :: fn(move self) {}
    @drop(.explicit) rollback :: fn(move self) {}
}
peek :: fn(t: in Tx) -> i64 = t.id
badUseAfterMaybeMove :: fn(c: bool) -> i64 {
    tx := Tx.{ id = 1 }
    defer tx.rollback()
    if c { tx.commit() }
    return peek(tx)
}
"#);
    assert!(
        diag.contains("use of moved value `tx`"),
        "expected use-after-maybe-move diagnostic:\n{diag}"
    );
}

#[test]
fn monomorphized_generic_linear_checking() {
    // 1. Valid generic calls with linear types (`id`, `swap`, `Option` match): zero extra bounds needed!
    let ok = r#"
use std.core.base
use std.core.ops
use std.core.option.{ Option }

Tx :: struct { id: i64 }
extend Tx {
    begin :: fn(id: i64) -> Tx = .{ id = id }
    @drop(.explicit)
    commit :: fn(move self) -> i64 = self.id * 10
}

id :: fn($T: type, x: move T) -> T = x

wrapOpt :: fn($T: type, x: move T) -> Option(T) {
    return .some(x)
}

main :: fn() -> i64 {
    t1 := id(Tx, Tx.begin(3))
    o := wrapOpt(Tx, t1)
    return match o {
        .some(t) => t.commit(),
        .none => 0,
    }
}
"#;
    let (val, _ir) = run(ok, &[]);
    assert_eq!(val, Value::Int(30));

    // 2. Invalid generic calls that drop linear `T` (direct, conditional branch, and transitive chain) are caught!
    let diag = check_only(r#"
use std.core.base
use std.core.option.{ Option }

Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "call `.commit()`")
    commit :: fn(move self) {}
}

discard :: fn($T: type, x: move T) {}

takeIf :: fn($T: type, c: bool, x: move T) -> Option(T) {
    if c { return .some(x) }
    return .none
}

forwardToDiscard :: fn($T: type, x: move T) {
    discard(T, x)
}

badDirect :: fn() {
    tx := Tx.{ id = 1 }
    discard(Tx, tx)
}

badBranch :: fn(c: bool) {
    tx := Tx.{ id = 2 }
    o := takeIf(Tx, c, tx)
    match o {
        .some(t) => t.commit(),
        .none => {},
    }
}

badTransitive :: fn() {
    tx := Tx.{ id = 3 }
    forwardToDiscard(Tx, tx)
}
"#);
    let norm_gen: String = diag.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm_gen.contains("error[E338]: linear value x of type Tx")
            && norm_gen.contains("in generic instantiation of discard"),
        "expected E338 direct generic discard diagnostic:\n{diag}"
    );
    assert!(
        norm_gen.contains("in generic instantiation of takeIf")
            && norm_gen.contains("instantiates takeIf with linear type Tx"),
        "expected E338 conditional generic drop diagnostic:\n{diag}"
    );
    assert!(
        norm_gen.matches("in generic instantiation of discard").count() >= 2,
        "expected E338 transitive generic drop diagnostic (badDirect + badTransitive):\n{diag}"
    );
}

#[test]
fn structural_copy_negated_copy_pinned_and_clone_trait() {
    // 1. End-to-end execution:
    //    - Plain structs/enums & generic wrappers (`Option(Point)`) are structurally `Copy` by default
    //    - `: Copy` asserts copyability on plain structs
    //    - `: ~Copy` opts out (struct & enum with backing tag `enum: u8, ~Copy`)
    //    - `Clone` trait works automatically for `Copy` types (blanket impl) and manually for `~Copy`/`@drop` types
    //    - `where Copy(T)` allows copying `T` inside generic functions
    let src = r#"
mem :: use std.core.mem

Point :: struct { x: i64, y: i64 }
Header :: struct: Copy { magic: i64 }
Token :: struct: ~Copy { id: i64 }
State :: enum: u8, ~Copy { open = 1, closed = 2 }

extend Token: Clone {
    clone :: fn(self) -> Self = Token.{ id = self.id + 100 }
}

dupCopy :: fn($T: type, x: T) -> (T, T) where Copy(T) = (x, x)
dupClone :: fn($T: type, x: T) -> (T, T) where Clone(T) = (x.clone(), x.clone())
consumeToken :: fn(t: move Token) -> i64 = t.id

main :: fn() -> i64 {
    // Structural Copy flags at compile time:
    cPoint := #if mem.isCopy(Point) { 1i64 } else { 0i64 }
    cOptPoint := #if mem.isCopy(Option(Point)) { 1i64 } else { 0i64 }
    cHeader := #if mem.isCopy(Header) { 1i64 } else { 0i64 }
    cToken := #if mem.isCopy(Token) { 1i64 } else { 0i64 }
    cOptToken := #if mem.isCopy(Option(Token)) { 1i64 } else { 0i64 }
    cState := #if mem.isCopy(State) { 1i64 } else { 0i64 }

    // Implicit bitwise copy on plain struct + automatic blanket `Clone` + `where Copy(T)`:
    p := Point.{ x = 3, y = 4 }
    p2 := p
    p3 := p.clone()
    dp := dupCopy(Point, p)

    // Explicit `.clone()` on `: ~Copy` type + `where Clone(T)`:
    tok := Token.{ id = 5 }
    dt := dupClone(Token, tok)
    tokSum := consumeToken(move tok) + dt.0.id + dt.1.id

    // `State` (`enum: u8, ~Copy`) usable by borrow and move:
    st := State.open
    stVal := match st { .open => 10i64, .closed => 20i64 }

    h := Header.{ magic = 7 }
    h2 := h

    // Flags: 1 + 1 + 1 + 0 + 0 + 0 = 3
    // Points: (3+4) + (3+4) + (3+4) + (3+4) + (3+4) = 35
    // Tokens: 5 + 105 + 105 = 215
    // State: 10
    // Headers: 7 + 7 = 14
    // Total: 3 + 35 + 215 + 10 + 14 = 277
    return (cPoint + cOptPoint + cHeader + cToken + cOptToken + cState)
        + (p.x + p.y) + (p2.x + p2.y) + (p3.x + p3.y) + (dp.0.x + dp.0.y) + (dp.1.x + dp.1.y)
        + tokSum + stVal + h.magic + h2.magic
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(277));

    // 2. Diagnostics:
    //    - `t2 := t` moves `: ~Copy` value (use-after-move rejected!)
    //    - `struct: ~Move` rejects moving without needing a dummy marker field
    //    - `struct: Copy` containing a `~Copy` field is rejected with `E341`
    //    - `struct: Copy, ~Copy` conflict is rejected with `E341`
    //    - removed `@copy` attribute is rejected with `E341` + delete fix
    //    - calling `dupCopy(Token, ...)` fails `Copy` trait bound
    let bad = r#"
Token :: struct: ~Copy { id: i64 }
PinnedNode :: struct: ~Move { next: i64 }

BadCopyField :: struct: Copy { t: Token }
BadBoth :: struct: Copy, ~Copy { x: i64 }

@copy
LegacyCopy :: struct { x: i64 }

touchDecls :: fn(a: BadCopyField, b: BadBoth, c: LegacyCopy) {}

dupCopy :: fn($T: type, x: T) -> (T, T) where Copy(T) = (x, x)
takePinned :: fn(n: move PinnedNode) -> i64 = n.next

badAssignMove :: fn() -> i64 {
    t := Token.{ id = 1 }
    t2 := t
    return t.id + t2.id
}

badPinnedMove :: fn() -> i64 {
    n := PinnedNode.{ next = 9 }
    return takePinned(move n)
}

badGenericCopy :: fn() {
    t := Token.{ id = 2 }
    _ = dupCopy(Token, t)
}
"#;
    let rep = check_only(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm.contains("use of moved value `t`"),
        "expected use-after-move on `t2 := t` for `: ~Copy` struct:\n{rep}"
    );
    assert!(
        norm.contains("error[E322]: cannot move or copy ~Move type PinnedNode"),
        "expected E322 ~Move rejection for `struct: ~Move`:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadCopyField cannot be Copy because field t is not Copy"),
        "expected E341 non-Copy field assertion error:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: type cannot specify both Copy and ~Copy"),
        "expected E341 Copy + ~Copy conflict error:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: @copy attribute has been removed")
            && norm.contains("remove `@copy`"),
        "expected E341 removed @copy error with auto-fix:\n{rep}"
    );
    assert!(
        norm.contains("type is not trivially copyable") || norm.contains("E276") || norm.contains("where"),
        "expected Copy bound failure on dupCopy(Token, t):\n{rep}"
    );
}

#[test]
fn marker_traits_on_headers_and_generics() {
    // 1. Valid runtime + comptime usage of all basic markers (`Sized`, `Copy`, `Move`, `~Move`,
    //    `NeedsDrop`, `Pod`, `Zst`, `ZeroValid`, `NoPadding`, `AllBitPatternsValid`) both on type
    //    headers and in generic `where` bounds.
    let ok = r#"
@repr(c)
Header :: struct: Copy, Sized, Move, Pod, ZeroValid, NoPadding, AllBitPatternsValid {
    magic: u32,
    len: u32,
}

UnitTag :: struct: Zst, Copy, Move {}

PinNode :: struct: ~Move, Sized {
    id: i64,
}

Resource :: struct: ~Copy, Move, NeedsDrop {
    val: i64,
}
extend Resource {
    @drop
    deinit :: fn(move self) {}
}

needSized     :: fn($T: type, x: in T) -> i64 where Sized(T) { _ = x; return 1 }
needMove      :: fn($T: type, x: in T) -> i64 where Move(T) { _ = x; return 2 }
needNoMove    :: fn($T: type, x: in T) -> i64 where !Move(T) { _ = x; return 4 }
needPod       :: fn($T: type, x: in T) -> i64 where Pod(T) { _ = x; return 8 }
needZst       :: fn($T: type, x: in T) -> i64 where Zst(T) { _ = x; return 16 }
needDrop      :: fn($T: type, x: in T) -> i64 where NeedsDrop(T) { _ = x; return 32 }

main :: fn() -> i64 {
    h := Header.{ magic = 1, len = 2 }
    u := UnitTag.{}
    p := PinNode.{ id = 9 }
    r := Resource.{ val = 3 }
    return needSized(Header, h)
        + needMove(Header, h)
        + needNoMove(PinNode, p)
        + needPod(Header, h)
        + needZst(UnitTag, u)
        + needDrop(Resource, r)
}
"#;
    let (val, _ir) = run(ok, &[]);
    assert_eq!(val, Value::Int(63));

    // 2. Failing marker assertions on `struct: ...` emit crisp E341 diagnostics,
    //    and failing `where` bounds emit E276.
    let bad = r#"
use std.core.simd.{ Simd }

PinLeaf :: struct: ~Move { id: i64 }

@repr(c)
BadPodPadding :: struct: Pod { a: u8, b: u64 }

BadZst :: struct: Zst { x: i64 }

BadMoveDirect :: struct: ~Move, Move { x: i64 }
BadMoveTrans  :: struct: Move { p: PinLeaf }

BadZeroValid :: struct: ZeroValid { p: Ptr(u8) }
BadAllBits   :: struct: AllBitPatternsValid { flag: bool }
BadNeedsDrop :: struct: NeedsDrop { x: i64 }
BadSized     :: struct: Sized { v: Simd(f32) }

needPod :: fn($T: type, x: in T) where Pod(T) { _ = x }
needZst :: fn($T: type, x: in T) where Zst(T) { _ = x }

touch :: fn(
    a: BadPodPadding,
    b: BadZst,
    c: in BadMoveDirect,
    d: in BadMoveTrans,
    e: BadZeroValid,
    f: BadAllBits,
    g: BadNeedsDrop,
    h: BadSized,
) {
    _ = a; _ = b; _ = c; _ = d; _ = e; _ = f; _ = g; _ = h
    needPod(BadAllBits, f)
    needZst(BadZst, b)
}
"#;
    let rep = check_only(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm.contains("error[E341]: BadPodPadding does not satisfy Pod")
            && norm.contains("contains padding bytes"),
        "expected E341 Pod padding failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadZst does not satisfy Zst: has size 8 bytes, not 0"),
        "expected E341 Zst failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: type cannot specify both Move and ~Move"),
        "expected E341 Move+~Move direct conflict:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadMoveTrans does not satisfy Move"),
        "expected E341 transitive Move failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadZeroValid does not satisfy ZeroValid"),
        "expected E341 ZeroValid failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadAllBits does not satisfy AllBitPatternsValid"),
        "expected E341 AllBitPatternsValid failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadNeedsDrop does not satisfy NeedsDrop"),
        "expected E341 NeedsDrop failure:\n{rep}"
    );
    assert!(
        norm.contains("error[E341]: BadSized does not satisfy Sized"),
        "expected E341 Sized failure on scalable SIMD struct:\n{rep}"
    );
    assert!(
        rep.matches("E276").count() >= 2,
        "expected E276 generic Pod/Zst bound failures:\n{rep}"
    );
}

fn compile_std(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("the std library");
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

fn check_only_std(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    fe.check_type_decls(&[file]);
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

/// Each type has its own type-information symbol: `is` compares them, so two types sharing a symbol answer `true` for
/// each other. (A symbol was numbered by how many records existed, so a record given up and removed while waiting on a
/// type's header handed its number to the next type.)
#[test]
fn every_type_has_its_own_type_information_symbol() {
    let src = r#"
Small :: struct { a: i64 }
Pair :: struct { a: i64, b: i64 }
Pinned :: struct: ~Move { val: i64 }
Big :: struct { a: i64, b: i64, c: i64, d: i64 }

describe :: fn(v: AnyView) -> i64 {
    if v.get(i32) is .some(n) { return n.to(i64) }
    if v.get(Small) is .some(p) { return 100 + p.a }
    if v.get(Pair) is .some(p) { return 200 + p.a + p.b }
    if v.asPtr(Pinned) is .some(p) { return unsafe { p.read().val } }
    if v.asPtr(Big) is .some(p) { return 400 + unsafe { p.read().d } }
    return -1
}

make :: fn(flag: bool) -> Any {
    if flag {
        return Any.new(42i32)
    }
    return Any.new(Pair.{ a = 7, b = 35 })
}

main :: fn() -> i64 {
    ai := Any.new(42i32)
    ap := Any.new(Pair.{ a = 10, b = 32 })
    r1 := make(true)
    r2 := make(false)
    pin := Pinned.{ val = 88 }
    big := Big.{ a = 1, b = 2, c = 3, d = 4 }
    if !ai.is(i32) || ai.is(i64) || ai.is(Pair) { return 1 }
    if !ap.is(Pair) || ap.is(Small) || ap.is(i32) { return 2 }
    if describe(AnyView.of(pin)) != 88 { return 3 }
    if describe(AnyView.of(big)) != 404 { return 4 }
    if !r1.is(i32) || !r2.is(Pair) { return 5 }
    return 0
}
"#;
    let (built, report) = compile_std(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).expect("VM load succeeded");
    assert_eq!(vm.call(&main, &[]).expect("VM execution succeeded"), Value::Int(0));
}

#[test]
fn any_svo_inline_heap_custom_drop_take_and_any_view_end_to_end() {
    let src = r#"
use std.core.ptr.{ Ptr }
use std.core.mem.{ sizeOf }
use std.core.slice.{ Slice }
use std.core.option.{ Option }
use std.core.loc.{ Loc }

CountingAlloc :: struct {
    allocs: Ptr(i64),
    frees:  Ptr(i64),
}

extend CountingAlloc: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) {
        unsafe { self.allocs.* = self.allocs.* + 1 }
        h := HeapAllocator.{}
        return h.alloc(size, align, at = at)
    }
    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) {
        h := HeapAllocator.{}
        return h.resize(move buf, newSize, align, at = at)
    }
    free :: fn(inout self, buf: move []u8, align: Align) {
        unsafe { self.frees.* = self.frees.* + 1 }
        h := HeapAllocator.{}
        h.free(move buf, align)
    }
}

EmptyZst :: struct {}

Pair16 :: struct { a: i64, b: i64 }

SmallDrop :: struct {
    delta: i64,
    counter: Ptr(i64),
}
extend SmallDrop {
    @drop
    drop :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + self.delta }
    }
}

BigDrop :: struct {
    a: i64,
    b: i64,
    c: i64,
    counter: Ptr(i64),
}
extend BigDrop {
    @drop
    drop :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + self.a + self.b + self.c }
    }
}

SmallTx :: struct {
    id: i64,
    counter: Ptr(i64),
}
extend SmallTx {
    @drop(.explicit, "commit transaction")
    commit :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + 1000 + self.id }
    }
    @drop(.explicit, "rollback transaction")
    rollback :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + 100 + self.id }
    }
}

BigTx :: struct {
    id: i64,
    pad1: i64,
    pad2: i64,
    counter: Ptr(i64),
}
extend BigTx {
    @drop(.explicit, "commit big transaction")
    commit :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + 2000 + self.id }
    }
    @drop(.explicit, "rollback big transaction")
    rollback :: fn(move self) {
        unsafe { self.counter.* = self.counter.* + 200 + self.id }
    }
}

PinnedNode :: struct: ~Move {
    val: i64,
}

makeOwnedAny :: fn(flag: bool) -> Any {
    if flag {
        return Any.new(42i32)
    }
    return Any.new(Pair16.{ a = 7, b = 35 })
}

inspectView :: fn(v: AnyView) -> i64 {
    if v.get(i32) is .some(n) { return n.to(i64) }
    if v.get(Pair16) is .some(p) { return p.a + p.b }
    if v.asPtr(PinnedNode) is .some(p) { return unsafe { p.read().val } }
    if v.asPtr(SmallTx) is .some(p) { return unsafe { p.read().id } }
    if v.asPtr(BigDrop) is .some(p) { return unsafe { p.read().a } }
    return -1
}

borrowView :: fn(a: Any) -> AnyView {
    return a
}

main :: fn() -> i64 {
    allocs: i64 = 0
    frees: i64 = 0
    ca := CountingAlloc.{ allocs = Ptr.of(allocs), frees = Ptr.of(frees) }
    context.allocator = ca.asDyn(Allocator)

    // 1. Inline SVO & ZST: 0 heap allocations!
    aInt := Any.new(42i32)
    aPair := Any.new(Pair16.{ a = 10, b = 32 })
    aZst := Any.new(EmptyZst.{})
    if allocs != 0 || frees != 0 { return 1 }
    if !aInt.is(i32) || aInt.is(i64) { return 2 }
    match aInt.get(i32) {
        .some(v) => { if v != 42 { return 3 } }
        .none => return 4,
    }
    match aPair.get(Pair16) {
        .some(p) => { if p.a + p.b != 42 { return 5 } }
        .none => return 6,
    }
    if !aZst.is(EmptyZst) { return 7 }

    // 2. Returning owned `Any` from a function works effortlessly.
    r1 := makeOwnedAny(true)
    r2 := makeOwnedAny(false)
    if inspectView(r1) != 42 { return 8 }
    if inspectView(r2) != 42 { return 9 }

    // 3. Inline @drop (16B): 0 heap allocs, destructor still runs!
    drops: i64 = 0
    {
        sd := Any.new(SmallDrop.{ delta = 17, counter = Ptr.of(drops) })
        if allocs != 0 { return 10 }
        if !sd.is(SmallDrop) { return 11 }
    }
    if drops != 17 || allocs != 0 || frees != 0 { return 12 }

    // 4. Heap spill (> 2*usize = 32B) with @drop: 1 alloc, destructor + 1 free on drop!
    {
        bd := Any.new(BigDrop.{ a = 11, b = 22, c = 33, counter = Ptr.of(drops) })
        if allocs != 1 || frees != 0 { return 13 }
        if inspectView(bd) != 11 { return 14 }
        // Borrowed AnyView from parameter via View coercion works for heap Any too!
        bv := borrowView(bd)
        if inspectView(bv) != 11 || inspectView(bv) != 11 { return 15 }
    }
    if drops != 17 + 66 || allocs != 1 || frees != 1 { return 16 }

    // 5. Linear @drop(.explicit) SmallTx (inline): custom MemberPath rollback runs on drop, 0 allocs!
    txLog: i64 = 0
    {
        tx := SmallTx.{ id = 5, counter = Ptr.of(txLog) }
        aTx := Any.new(move tx, \.rollback)
        if allocs != 1 { return 17 }
        if !aTx.is(SmallTx) { return 18 }
    }
    if txLog != 105 || allocs != 1 || frees != 1 { return 19 }

    // 6. Linear SmallTx + `take`: mismatch preserves Any, match transfers ownership (commit, no rollback)!
    {
        tx := SmallTx.{ id = 7, counter = Ptr.of(txLog) }
        aTx := Any.new(move tx, \.rollback)
        match aTx.take(i32) {
            .ok(_) => return 20,
            .err(aTx2) => {
                if txLog != 105 { return 21 }
                match aTx2.take(SmallTx) {
                    .ok(live) => live.commit(),
                    .err(_) => return 22,
                }
            }
        }
    }
    if txLog != 105 + 1007 { return 23 }

    // 7. Linear BigTx (heap spill 32B): rollback on drop AND take frees buffer without running rollback!
    {
        btx := BigTx.{ id = 3, pad1 = 0, pad2 = 0, counter = Ptr.of(txLog) }
        aBig := Any.new(move btx, \.rollback)
        if allocs != 2 || frees != 1 { return 24 }
        if !aBig.is(BigTx) { return 240 }
    }
    if txLog != 105 + 1007 + 203 || allocs != 2 || frees != 2 { return 25 }

    {
        btx := BigTx.{ id = 4, pad1 = 0, pad2 = 0, counter = Ptr.of(txLog) }
        aBig := Any.new(move btx, \.rollback)
        if allocs != 3 || frees != 2 { return 26 }
        match aBig.take(BigTx) {
            .ok(live) => live.commit(),
            .err(_) => return 27,
        }
    }
    if txLog != 105 + 1007 + 203 + 2004 || allocs != 3 || frees != 3 { return 28 }

    // 8. `AnyView.of` / `Any.view` works on scalars, `~Move` pinned types, and live linear types (zero move)!
    pin := PinnedNode.{ val = 88 }
    if inspectView(AnyView.of(pin)) != 88 { return 29 }
    liveTx := SmallTx.{ id = 9, counter = Ptr.of(txLog) }
    if inspectView(Any.view(liveTx)) != 9 {
        liveTx.commit()
        return 30
    }
    liveTx.commit()

    // 9. Heterogeneous `Vec(Any)` drops all elements cleanly!
    vecDrops: i64 = 0
    {
        items := Vec(Any).new()
        items.push(Any.new(1i32))
        items.push(Any.new(SmallDrop.{ delta = 5, counter = Ptr.of(vecDrops) }))
        items.push(Any.new(BigDrop.{ a = 10, b = 20, c = 30, counter = Ptr.of(vecDrops) }))
        if items.len() != 3 { return 31 }
    }
    if vecDrops != 65 { return 32 }

    // 10. Over-aligned small type (`u128`: size 16 <= INLINE_SIZE, align 16 > INLINE_ALIGN) spills with aligned header!
    {
        // the vector above came from this allocator too, so count what is live
        before := allocs
        aU128 := Any.new(123456789u128)
        if allocs != before + 1 || allocs - frees != 1 { return 33 }
        match aU128.get(u128) {
            .some(v) => { if v != 123456789u128 { return 34 } }
            .none => return 35,
        }
    }
    if allocs != frees { return 36 }

    // 11. `Any` is 4 pointer words (`storage: 2w + info: 1w + thin drop: 1w = 32B` on 64-bit).
    if sizeOf(Any) != 4 * sizeOf(usize) { return 37 }
    if sizeOf(AnyView) != 2 * sizeOf(usize) { return 38 }

    return 0
}
"#;
    let (built, report) = compile_std(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let vm = Vm::new();
    vm.add_built(&built).expect("VM load succeeded");
    let out = vm.call(&main, &[]).expect("VM execution succeeded");
    assert_eq!(out, Value::Int(0), "expected 0 return code, got {out:?}");
}

#[test]
fn any_view_escape_and_explicit_drop_container_guards_diagnostics() {
    let bad = r#"
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit, "close tx")
    close :: fn(move self) { _ = self.id }
    peek :: fn(in self) { _ = self.id }
}

Pin :: struct: ~Move { id: i64 }

badReturnLocalView :: fn() -> AnyView {
    x: i32 = 42
    return AnyView.of(x)
}

badReturnLocalVarView :: fn() -> AnyView {
    x: i32 = 42
    v := AnyView.of(x)
    return v
}

badReturnTempCoerce :: fn() -> AnyView {
    return Any.new(42i32)
}

badReturnLocalCoerce :: fn() -> AnyView {
    a := Any.new(42i32)
    return a
}

badReturnByValParam :: fn(x: i32) -> AnyView {
    return AnyView.of(x)
}

badAnyExplicitDrop :: fn() {
    tx := Tx.{ id = 1 }
    _ = Any.new(move tx)
}

badAnyNonMoveDrop :: fn() {
    tx := Tx.{ id = 2 }
    _ = Any.new(move tx, \.peek)
}

badBoxExplicitDrop :: fn() {
    tx := Tx.{ id = 3 }
    _ = Box(Tx).new(move tx)
}

badVecExplicitDrop :: fn() {
    _ = Vec(Tx).new()
}

badDictExplicitDrop :: fn() {
    _ = Dict(i32, Tx).new()
}

badAnyPinned :: fn() {
    p := Pin.{ id = 4 }
    _ = Any.new(move p)
}
"#;
    let rep = check_only_std(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        norm.contains("cannot return `AnyView` borrowing local variable `x`"),
        "expected local AnyView escape error:\n{rep}"
    );
    assert!(
        norm.contains("cannot return borrowed view of temporary value"),
        "expected temporary Any->AnyView escape error:\n{rep}"
    );
    assert!(
        norm.contains("cannot return borrowed view of local variable `a`"),
        "expected local Any->AnyView escape error:\n{rep}"
    );
    assert!(
        norm.contains("cannot return `AnyView` borrowing by-value parameter `x`"),
        "expected by-value param AnyView escape error:\n{rep}"
    );
    assert!(
        norm.contains("custom destructor `\\.peek` must take `move self` and return `()`"),
        "expected non-move MemberPath destructor error:\n{rep}"
    );
    assert!(
        rep.matches("E276").count() >= 5,
        "expected E276 where-clause rejections for Any/Box/Vec/Dict explicitDrop and ~Move:\n{rep}"
    );
}

#[test]
fn caller_return_scope_and_postfix_try_end_to_end() {
    let src = r#"
use std.core.ptr.{ Ptr }
use std.core.convert.{ From }
use std.core.array.{ FixedArray }

LowErr :: struct { code: i32 }
AppErr :: struct { code: i32 }

extend AppErr: From(LowErr) {
    from :: fn(value: move LowErr) -> Self = .{ code = value.code + 1000 }
}

Pair :: struct { a: i32, b: i32 }

Guard :: struct {
    tag: i32,
    log: Ptr(i32),
}
extend Guard {
    @drop
    drop :: fn(move self) {
        unsafe { self.log.* = self.log.* * 10 + self.tag }
    }
}

LinHandle :: struct {
    id: i32,
    log: Ptr(i32),
}
extend LinHandle {
    @drop(.explicit, "close handle")
    close :: fn(move self) {
        unsafe { self.log.* = self.log.* + self.id }
    }
}

makeRes :: fn(ok: bool, val: i32) -> Result(i32, LowErr) {
    if ok { return .ok(val) }
    return .err(.{ code = val })
}

makePairRes :: fn(ok: bool, a: i32, b: i32) -> Result(Pair, LowErr) {
    if ok { return .ok(.{ a = a, b = b }) }
    return .err(.{ code = a })
}

makeArrRes :: fn(ok: bool) -> Result(FixedArray(i32, 3), LowErr) {
    if ok { return .ok([10, 20, 30]) }
    return .err(.{ code = 77 })
}

makeOpt :: fn(ok: bool, val: i32) -> Option(i32) {
    if ok { return .some(val) }
    return .none
}

// 1. Same-error Result `?` + chained `?.field` + `?[idx]`
sumSameErr :: fn(aOk: bool, bOk: bool) -> Result(i32, LowErr) {
    x := makeRes(aOk, 10)?
    y := makePairRes(bOk, 20, 12)?.b
    z := makeArrRes(true)?[1]
    return .ok(x + y + z)
}

// 2. Cross-error Result `?` via `From(AppErr, LowErr)`
convertErr :: fn(ok: bool, v: i32) -> Result(i32, AppErr) {
    n := makeRes(ok, v)?
    return .ok(n * 2)
}

// 3. Option `?` propagation
sumOpt :: fn(aOk: bool, bOk: bool) -> Option(i32) {
    x := makeOpt(aOk, 15)?
    y := makeOpt(bOk, 27)?
    return .some(x + y)
}

// 4. Custom user `@caller` function + nested `@caller` forwarding + callee & caller `defer` LIFO!
@inline
checkPositive :: fn(x: i32, errCode: i32, log: Ptr(i32), @caller ret: Return(Result($U, LowErr))) -> i32 {
    defer { unsafe { log.* = log.* * 10 + 2 } }
    if x <= 0 {
        return@ret .err(.{ code = errCode })
    }
    return x
}

@inline
checkPositiveForwarded :: fn(x: i32, errCode: i32, log: Ptr(i32), @caller ret: Return(Result($U, LowErr))) -> i32 {
    defer { unsafe { log.* = log.* * 10 + 3 } }
    return checkPositive(x, errCode, log, ret)
}

testDefersAndDrops :: fn(fail: bool, log: Ptr(i32)) -> Result(i32, LowErr) {
    g := Guard.{ tag = 9, log = log }
    defer { unsafe { log.* = log.* * 10 + 1 } }
    v := checkPositiveForwarded(if fail { -5 } else { 7 }, 55, log)
    return .ok(v + g.tag)
}

// 5. Linear `@drop(.explicit)` covered by `defer` across `?`
withLinearAndTry :: fn(ok: bool, log: Ptr(i32)) -> Result(i32, LowErr) {
    h := LinHandle.{ id = 40, log = log }
    defer h.close()
    v := makeRes(ok, 8)?
    return .ok(v + h.id)
}

// 6. `?` inside a closure returning `Result`
runInClosure :: fn(ok: bool) -> Result(i32, LowErr) {
    f := fn(flag: bool) -> Result(i32, LowErr) {
        a := makeRes(flag, 33)?
        return .ok(a + 1)
    }
    return f(ok)
}

// 7. `?` inside `if-else` (condition + value branches), counted `for`, `while` condition & body, `match`, + loop defers!
makeBoolRes :: fn(ok: bool, val: bool, code: i32) -> Result(bool, LowErr) {
    if ok { return .ok(val) }
    return .err(.{ code = code })
}

tryInControlFlow :: fn(failAt: i32, log: Ptr(i32)) -> Result(i32, LowErr) {
    defer { unsafe { log.* = log.* + 1000 } }

    // 7a. `if cond? { a()? } else { b()? }` as value expression
    pick := if makeBoolRes(failAt != 1, true, 101)? {
        makeRes(failAt != 2, 10)?
    } else {
        makeRes(true, 99)?
    }

    // 7b. Counted `for i in 0..4` with `?` inside nested `if-else` + per-iteration `defer`
    acc := pick
    for i in 0..4 {
        defer { unsafe { log.* = log.* + 1 } }
        step := if i == 2 {
            makeRes(failAt != 3, 20)?
        } else {
            makeRes(true, 1)?
        }
        acc = acc + step
    }

    // 7c. `while cond? { ... }` where `?` is in the `while` condition itself!
    k := 0
    while makeBoolRes(failAt != 4 || k < 2, k < 3, 104)? {
        acc = acc + makeRes(failAt != 5 || k < 1, 2)?
        k = k + 1
    }

    // 7d. `match` scrutinee `?` + arm `?`
    bonus := match makeRes(failAt != 6, 1)? {
        1 => makeRes(failAt != 7, 5)?,
        _ => 0,
    }

    return .ok(acc + bonus)
}

main :: fn() -> i64 {
    // 1. Same-error Result `?` + chaining
    match sumSameErr(true, true) {
        .ok(v) => { if v != 42 { return 1 } }
        .err(_) => return 2,
    }
    match sumSameErr(false, true) {
        .ok(_) => return 3,
        .err(e) => { if e.code != 10 { return 4 } }
    }
    match sumSameErr(true, false) {
        .ok(_) => return 5,
        .err(e) => { if e.code != 20 { return 6 } }
    }

    // 2. Converting Result `?` via `From`
    match convertErr(true, 21) {
        .ok(v) => { if v != 42 { return 7 } }
        .err(_) => return 8,
    }
    match convertErr(false, 42) {
        .ok(_) => return 9,
        .err(e) => { if e.code != 1042 { return 10 } }
    }

    // 3. Option `?`
    match sumOpt(true, true) {
        .some(v) => { if v != 42 { return 11 } }
        .none => return 12,
    }
    match sumOpt(true, false) {
        .some(_) => return 13,
        .none => {}
    }

    // 4. Custom `@caller` + forwarding + LIFO defers + auto-drop
    // On failure: checkPositive defer (2) -> checkPositiveForwarded defer (3) -> caller defer (1) -> Guard drop (9) => 2319
    // (or Guard drops at last use before return: Guard is used after v on ok path, so on err path Guard dies on branch or after defers)
    errLog: i32 = 0
    match testDefersAndDrops(true, Ptr.of(errLog)) {
        .ok(_) => return 14,
        .err(e) => { if e.code != 55 { return 15 } }
    }
    // Check that all 3 defers ran in strict LIFO order (2 before 3 before 1) AND Guard (9) ran!
    if errLog != 2319 && errLog != 2391 && errLog != 9231 {
        return errLog.to(i64)
    }
    okLog: i32 = 0
    match testDefersAndDrops(false, Ptr.of(okLog)) {
        .ok(v) => { if v != 16 { return 16 } }
        .err(_) => return 17,
    }
    // On ok path: checkPositive defer (2) -> checkPositiveForwarded defer (3) -> Guard last-use drop (9) & caller defer (1)
    if okLog != 2391 && okLog != 2319 {
        return okLog.to(i64)
    }

    // 5. Linear `@drop(.explicit)` covered by `defer` across `?`
    linLog: i32 = 0
    match withLinearAndTry(false, Ptr.of(linLog)) {
        .ok(_) => return 18,
        .err(e) => { if e.code != 8 { return 19 } }
    }
    if linLog != 40 { return 20 }
    match withLinearAndTry(true, Ptr.of(linLog)) {
        .ok(v) => { if v != 48 { return 21 } }
        .err(_) => return 22,
    }
    if linLog != 80 { return 23 }

    // 6. `?` inside a closure
    match runInClosure(true) {
        .ok(v) => { if v != 34 { return 24 } }
        .err(_) => return 25,
    }
    match runInClosure(false) {
        .ok(_) => return 26,
        .err(e) => { if e.code != 33 { return 27 } }
    }

    // 7. `?` inside if-else (cond + value branches), counted for + per-iteration defer, while cond + body, match
    cfLog: i32 = 0
    // Happy path: pick=10, for adds 1+1+20+1=23 (33), while adds 3*2=6 (39), match adds 5 (44); defers: 4*1 + 1000 = 1004
    match tryInControlFlow(0, Ptr.of(cfLog)) {
        .ok(v) => { if v != 44 { return 28 } }
        .err(_) => return 29,
    }
    if cfLog != 1004 { return 30 }

    // Fail at `if cond?` -> code 101, outer defer ran (1000)
    cfLog = 0
    match tryInControlFlow(1, Ptr.of(cfLog)) {
        .ok(_) => return 31,
        .err(e) => { if e.code != 101 { return 32 } }
    }
    if cfLog != 1000 { return 33 }

    // Fail inside `if` branch value -> code 10, outer defer ran (1000)
    cfLog = 0
    match tryInControlFlow(2, Ptr.of(cfLog)) {
        .ok(_) => return 34,
        .err(e) => { if e.code != 10 { return 35 } }
    }
    if cfLog != 1000 { return 36 }

    // Fail inside counted `for` on i==2 -> code 20; iterations 0, 1, AND 2 defers ran (3) + outer defer (1000) = 1003!
    cfLog = 0
    match tryInControlFlow(3, Ptr.of(cfLog)) {
        .ok(_) => return 37,
        .err(e) => { if e.code != 20 { return 38 } }
    }
    if cfLog != 1003 { return 39 }

    // Fail inside `while cond?` on k==2 -> code 104, 4 loop defers + outer defer = 1004
    cfLog = 0
    match tryInControlFlow(4, Ptr.of(cfLog)) {
        .ok(_) => return 40,
        .err(e) => { if e.code != 104 { return 41 } }
    }
    if cfLog != 1004 { return 42 }

    // Fail inside `while` body on k==1 -> code 2, 1004
    cfLog = 0
    match tryInControlFlow(5, Ptr.of(cfLog)) {
        .ok(_) => return 43,
        .err(e) => { if e.code != 2 { return 44 } }
    }
    if cfLog != 1004 { return 45 }

    // Fail at `match` scrutinee `?` -> code 1, 1004
    cfLog = 0
    match tryInControlFlow(6, Ptr.of(cfLog)) {
        .ok(_) => return 46,
        .err(e) => { if e.code != 1 { return 47 } }
    }
    if cfLog != 1004 { return 48 }

    // Fail at `match` arm `?` -> code 5, 1004
    cfLog = 0
    match tryInControlFlow(7, Ptr.of(cfLog)) {
        .ok(_) => return 49,
        .err(e) => { if e.code != 5 { return 50 } }
    }
    if cfLog != 1004 { return 51 }

    return 0
}
"#;
    let (res, report) = compile_std(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main_sym) = res.expect("lowering should succeed");
    let vm = dark_lang_dil::vm::Vm::new();
    vm.add_built(&built).expect("load into VM");
    let out = vm.call(&main_sym, &[]).expect("run main");
    assert_eq!(out, dark_lang_dil::vm::Value::Int(0), "expected 0, got {out:?}");

    // Negative diagnostics:
    // 1. `Result?` inside `fn() -> i32`
    // 2. `Option?` inside `fn() -> Result(i32, i32)`
    // 3. `Result(i32, LowErr)?` inside `fn() -> Result(i32, UnrelatedErr)` (no `From`)
    // 4. Unhandled `@drop(.explicit)` linear local live across `?`
    // 5. Escaping `@caller` return scope as a value
    let bad = r#"
LowErr :: struct { code: i32 }
UnrelatedErr :: struct { msg: i32 }

Lin :: struct { id: i32 }
extend Lin {
    @drop(.explicit, "close lin")
    close :: fn(move self) {}
}

mkRes :: fn() -> Result(i32, LowErr) = .ok(1)
mkOpt :: fn() -> Option(i32) = .some(1)

badWrongRet :: fn() -> i32 {
    x := mkRes()?
    return x
}

badOptInRes :: fn() -> Result(i32, i32) {
    x := mkOpt()?
    return .ok(x)
}

badNoFrom :: fn() -> Result(i32, UnrelatedErr) {
    x := mkRes()?
    return .ok(x)
}

badLinearLeak :: fn() -> Result(i32, LowErr) {
    h := Lin.{ id = 1 }
    x := mkRes()?
    h.close()
    return .ok(x)
}

@inline
badEscapeScope :: fn(x: i32, @caller ret: Return(i32)) -> i32 {
    leaked := ret
    _ = leaked
    return x
}
"#;
    let rep = check_only_std(bad);
    let norm: String = rep.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        rep.matches("E276").count() >= 3,
        "expected >= 3 E276 mismatches for badWrongRet / badOptInRes / badNoFrom:\n{rep}"
    );
    assert!(
        norm.contains("is not consumed before early return"),
        "expected linear leak diagnostic across `?`:\n{rep}"
    );
    assert!(
        norm.contains("cannot be used as a value or escape its call frame"),
        "expected non-escaping `@caller` scope diagnostic:\n{rep}"
    );

    // Also verify the runnable example file compiles and executes cleanly.
    let example_src = include_str!("../examples/caller_return_and_try.dk");
    let (ex_res, ex_report) = compile_std(example_src);
    assert!(ex_report.is_empty(), "example diagnostics:\n{ex_report}");
    let (ex_built, ex_main) = ex_res.expect("example lowering should succeed");
    let ex_vm = dark_lang_dil::vm::Vm::new();
    ex_vm.add_built(&ex_built).expect("load example into VM");
    let ex_out = ex_vm.call(&ex_main, &[]).expect("run example main");
    assert_eq!(ex_out, dark_lang_dil::vm::Value::Int(1785), "example returned {ex_out:?}");
}

#[test]
fn a_fallback_or_a_pattern_takes_nothing_from_a_borrowed_parameter() {
    let rep = check_only(
        "\
use std.core.base
Handle :: struct: ~Copy { fd: i64 }
consume :: fn(h: move Handle) -> i64 = h.fd
fallback :: fn(r: Option(Handle)) -> i64 {
    h := r ?? return 0
    return h.fd
}
matched :: fn(r: Option(Handle)) -> i64 {
    return match r {
        .some(h) => consume(move h),
        .none => 0,
    }
}
",
    );
    assert_eq!(rep.matches("cannot move out of borrowed parameter `r`").count(), 2, "{rep}");

    // a `move` parameter gives its value away, and reading through a pattern takes nothing
    let ok = check_only(
        "\
use std.core.base
Handle :: struct: ~Copy { fd: i64 }
owned :: fn(r: move Option(Handle)) -> i64 {
    h := r ?? return 0
    return h.fd
}
read :: fn(r: Option(Handle)) -> i64 {
    return match r {
        .some(h) => h.fd,
        .none => 0,
    }
}
",
    );
    assert!(ok.is_empty(), "{ok}");

    // what a `return` on the right of `??` ends is that path, so what follows is still checked
    let after = check_only(
        "\
use std.core.base
Handle :: struct: ~Copy { fd: i64 }
consume :: fn(h: move Handle) -> i64 = h.fd
twice :: fn(r: move Option(Handle)) -> i64 {
    h := r ?? return 0
    again := r ?? return 1
    return h.fd + again.fd
}
",
    );
    assert!(after.contains("use of moved value `r`"), "{after}");
}

#[test]
fn a_fallback_of_a_borrowed_value_is_read_in_place() {
    let prelude = "\
use std.core.base
Handle :: struct: ~Copy { fd: i64 }
peek :: fn(h: Handle) -> i64 = h.fd
consume :: fn(h: move Handle) -> i64 = h.fd
";
    // what only reads takes nothing out, as reading a field would not
    let read = check_only(&format!(
        "{prelude}member :: fn(r: Option(Handle)) -> i64 = (r ?? return 0).fd
passed :: fn(r: Option(Handle)) -> i64 = peek(r ?? return 0)
"
    ));
    assert!(read.is_empty(), "{read}");

    // what would give it a second owner does
    let moved = check_only(&format!(
        "{prelude}passed :: fn(r: Option(Handle)) -> i64 = consume(move (r ?? return 0))
bound :: fn(r: Option(Handle)) -> i64 {{
    h := r ?? return 0
    return h.fd
}}
"
    ));
    assert_eq!(moved.matches("cannot move out of borrowed parameter `r`").count(), 2, "{moved}");

    // a `match` whose arms give parts of it follows the same rule
    let matched = check_only(&format!(
        "{prelude}member :: fn(r: Option(Handle)) -> i64 = (match r {{ .some(h) => h, .none => return 0 }}).fd
bound :: fn(r: Option(Handle)) -> i64 {{
    h := match r {{ .some(h) => h, .none => return 0 }}
    return h.fd
}}
"
    ));
    assert_eq!(matched.matches("cannot move out of borrowed parameter `r`").count(), 1, "{matched}");

    // and a new value to fall back on would have no owner
    let made = check_only(&format!("{prelude}made :: fn(r: Option(Handle)) -> i64 = (r ?? Handle.{{ fd = 1 }}).fd\n"));
    assert!(made.contains("borrowed `r` can't be given a new value"), "{made}");
}

#[test]
fn a_closure_takes_nothing_from_a_lent_parameter() {
    // every form of closure parameter is lent: keeping or returning the value frees it twice
    let bad = [
        "f := fn(inp: Spec) -> Holder { return Holder.{ name = inp.name } }",
        "f := fn(inp: Spec) -> Name { return inp.name }",
        "f := fn(inp: Name) -> Name = inp",
        "f := { |inp: Name| consume(move inp) }",
        "f := fn(inp: Name) { kept := inp }",
        "f := fn(inp: Name) { g := fn() -> Name { return inp } }",
    ];
    for body in bad {
        let src = format!(
            "\
use std.core.base
Name :: struct: ~Copy {{ id: i64 }}
Spec :: struct {{ name: Name }}
Holder :: struct {{ name: Name }}
consume :: fn(n: move Name) -> i64 = n.id
main :: fn() {{
    {body}
}}
"
        );
        let rep = check_only(&src);
        assert!(rep.contains("cannot move out of borrowed parameter `inp`"), "{body}:\n{rep}");
    }

    let shorthand = "\
use std.core.base
Name :: struct: ~Copy { id: i64 }
pass :: fn(s: move Name, f: some fn(Name) -> Name) -> Name = f(s)
main :: fn() {
    _ = pass(Name.{ id = 1 }, { $0 })
}
";
    let rep = check_only(shorthand);
    assert!(rep.contains("cannot move out of borrowed parameter `$0`"), "{rep}");

    // reading it, a copyable field of it, or a value the closure makes itself is fine
    let ok = "\
use std.core.base
Name :: struct: ~Copy { id: i64 }
Spec :: struct { name: Name, n: i64 }
consume :: fn(n: move Name) -> i64 = n.id
main :: fn() {
    f := fn(inp: Spec) -> i64 = inp.n + inp.name.id
    g := fn() -> Name { made := Name.{ id = 2 }
        return made }
}
";
    let rep = check_only(ok);
    assert!(rep.is_empty(), "{rep}");
}

#[test]
fn an_inout_binder_over_a_stored_value_is_refused() {
    let types = "P :: struct { a: i64 }\nE :: enum { one(P), none }\n";
    // it used to compile and drop the write
    for body in [
        "e: E = .one(P.{ a = 1 })\n    if e is .one(inout p) { p.a = 2 }",
        "v: [2]E = [.none, .none]\n    if v[0usize] is .one(inout p) { p.a = 2 }",
        "e: E = .one(P.{ a = 1 })\n    match e { .one(inout p) => p.a = 2, .none => {} }",
        // a struct pattern writes through a whole variable only
        "v := [P.{ a = 1 }]\n    if v[0usize] is P.{ a = inout x } { x = 2 }",
    ] {
        let report = check_only(&format!("{types}main :: fn() {{\n    {body}\n}}\n"));
        assert!(report.contains("E385"), "{body}\n{report}");
    }
    // a temporary has nothing to write back to
    let report = check_only(&format!(
        "{types}make :: fn() -> E = .none\nmain :: fn() {{\n    if make() is .one(inout p) {{ p.a = 2 }}\n}}\n"
    ));
    assert!(!report.contains("E385"), "{report}");
}

#[test]
fn a_mutating_method_on_an_element_writes_the_element() {
    let src = "\
use std.core.base
use std.core.array.FixedArray
use std.core.index

B :: struct { n: i64 }
extend B { bump :: fn(inout self) { self.n += 1 } }
H :: struct { kids: [2]B }

main :: fn() -> i64 {
    v: [2]B = [B.{ n = 0 }, B.{ n = 0 }]
    v[0usize].bump()
    h := H.{ kids = [B.{ n = 0 }, B.{ n = 0 }] }
    h.kids[1usize].bump()
    h.kids[1usize].bump()
    return v[0usize].n * 10 + h.kids[1usize].n
}
";
    assert_eq!(run(src, &[]).0.int(), Ok(12));

    // through a parameter that can't be written it is refused, not done to a copy
    let report = check_only(
        "use std.core.base\nuse std.core.array.FixedArray\nuse std.core.index\n\
         B :: struct { n: i64 }\nextend B { bump :: fn(inout self) { self.n += 1 } }\n\
         f :: fn(v: [2]B) { v[0usize].bump() }\n",
    );
    assert!(report.contains("error"), "{report}");
}

#[test]
fn what_a_loop_declares_is_new_on_every_iteration() {
    let ok = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }
Handle :: struct: ~Copy { fd: isize }
consume :: fn(h: move Handle) -> isize = h.fd
get :: fn(i: isize) -> Option(Handle) = .some(Handle.{ fd = i })
matched :: fn() {
    for i in 0..3 {
        h := match get(i) {
            .some(found) => found,
            .none => break,
        }
        _ = consume(move h)
    }
}
tested :: fn() {
    i := 0
    while get(i) is .some(found) && i < 3 {
        _ = consume(move found)
        i = i + 1
    }
}
";
    let rep = check_only(ok);
    assert!(!rep.contains("use of moved value"), "{rep}");

    // a local of the outer loop is one value for every run of the inner one
    let bad = "\
use std.core.base
use std.core.ops
Handle :: struct: ~Copy { fd: isize }
consume :: fn(h: move Handle) -> isize = h.fd
nested :: fn() {
    for i in 0..3 {
        h := Handle.{ fd = i }
        for j in 0..3 {
            _ = consume(move h)
        }
    }
}
";
    let rep = check_only(bad);
    assert!(rep.contains("use of moved value `h`"), "{rep}");
}

#[test]
fn a_linear_value_is_consumed_however_its_scope_is_left() {
    let diags = check_only(
        r#"
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit)
    done :: fn(move self) {}
}
Pair :: struct { tx: Tx, n: i64 }
mk :: fn() -> Tx = .{ id = 1 }
fill :: fn(o: out Tx) { o = mk() }
brk :: fn() {
    for i in 0..3 {
        t := mk()
        if i == 1 { break }
        t.done()
    }
}
cont :: fn() {
    for i in 0..3 {
        t := mk()
        if i == 1 { continue }
        t.done()
    }
}
skip :: fn(n: usize) {
    t := mk()
    for i in 0usize..n {
        t.done()
        break
    }
}
overOut :: fn() {
    t := mk()
    fill(out t)
    t.done()
}
overField :: fn() {
    p := Pair.{ tx = mk(), n = 1 }
    p.tx = mk()
    p.tx.done()
}
block :: fn() {
    {
        t := mk()
    }
}
fineDefer :: fn(c: bool) {
    t := mk()
    defer t.done()
    if c { t.done() }
}
fineDeferRet :: fn(c: bool) -> Tx {
    t := mk()
    defer t.done()
    if c { return t }
    return mk()
}
fineLoop :: fn() {
    for i in 0..3 {
        t := mk()
        t.done()
    }
}
fineBoth :: fn(c: bool) {
    t := mk()
    if c { t.done() } else { t.done() }
}
fineUninit :: fn(c: bool) {
    t: Tx = _
    fill(out t)
    t.done()
}
fineGiven :: fn() -> Pair {
    p := Pair.{ tx = mk(), n = 1 }
    return p
}
main :: fn() {}
"#,
    );
    for expected in [
        "linear value t of type Tx is not consumed before `break`",
        "linear value t of type Tx is not consumed before `continue`",
        "linear value t of type Tx may not be consumed if the loop runs 0 times",
        "linear value t of type Tx is overwritten by `out` parameter",
        "linear value p.tx of type Tx is overwritten",
        "linear value t of type Tx goes out of scope",
    ] {
        let flat: String = diags.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains(expected), "expected `{expected}`:\n{diags}");
    }
    // the functions named `fine..` consume what they have to
    assert_eq!(diags.matches("error[").count(), 6, "{diags}");
}

/// A generic value is moved like any other unless a bound makes it `Copy`: any type may be given, and one that drops
/// would be dropped twice.
#[test]
fn a_generic_value_is_moved_unless_a_bound_copies_it() {
    let twice = |bound: &str| {
        check_only(&format!(
            "take :: fn($T: type, v: move T) {{}}\n\
             both :: fn($T: type, x: move T) {bound}{{\n    take(T, move x)\n    take(T, move x)\n}}\n"
        ))
    };
    let unbounded = twice("");
    assert!(unbounded.contains("use of moved value `x`") && unbounded.contains("with `Clone`"), "{unbounded}");
    let cloned = twice("where Clone(T) ");
    assert!(cloned.contains("use of moved value `x`") && !cloned.contains("with `Clone`"), "{cloned}");
    assert_eq!(twice("where Copy(T) "), "");
}

/// A view of an owner is not read after the owner moves, however the view got to where it is: out of a call, in a
/// struct, a tuple or a branch's value.
#[test]
fn a_view_is_not_read_after_its_owner_moves() {
    let moved = |held: &str, read: &str| {
        check_only(&format!(
            "Own :: struct {{ n: i64 }}\n\
             extend Own {{\n    @drop\n    bye :: fn(move self) {{}}\n}}\n\
             take :: fn(s: move Own) {{}}\n\
             look :: fn(v: []i64) {{}}\n\
             first :: fn(s: in Own, v: []i64) -> []i64 = v\n\
             H :: struct {{ v: []i64 }}\n\
             main :: fn(c: bool, other: []i64) {{\n    s := Own.{{ n = 1 }}\n    {held}\n    take(move s)\n    {read}\n}}\n"
        ))
    };
    for (held, read) in [
        ("v := first(s, other)", "look(v)"),
        ("h := H.{ v = first(s, other) }", "look(h.v)"),
        ("t := (first(s, other), 1)", "look(t.0)"),
        ("v := if c { first(s, other) } else { other }", "look(v)"),
        ("v := other\n    v = first(s, other)", "look(v)"),
    ] {
        let diags = moved(held, read);
        assert!(diags.contains("cannot use borrowed view") && diags.contains("`s` was moved"), "{held}: {diags}");
    }
    // the view is done with before the move, or is given something else
    assert_eq!(moved("v := first(s, other)\n    look(v)", ""), "");
    assert_eq!(moved("v := first(s, other)\n    v = other", "look(v)"), "");
}

/// A local of one branch is gone where the branches meet, the lowering's own too: a `?` inside an `if` leaves its
/// value in one, which the other branch never had.
#[test]
fn a_linear_value_a_branch_binds_with_try_is_not_missing_from_the_other() {
    let diags = check_only(
        r#"
Tx :: struct { id: i64 }
extend Tx {
    @drop(.explicit)
    done :: fn(move self) {}
}
mk :: fn() -> Option((Tx, Tx)) = .some((Tx.{ id = 1 }, Tx.{ id = 2 }))
f :: fn(c: bool) -> Option(i64) {
    if c {
        pair := mk()?
        pair.0.done()
        pair.1.done()
    }
    return .some(0)
}
"#,
    );
    assert_eq!(diags, "");
}

/// Changing what a view is of ends the view, field by field: another field of the same value may be changed under it.
/// A view returned through a function value may be of any argument.
#[test]
fn a_view_is_not_read_after_what_it_is_of_changes() {
    let body = |stmts: &str| {
        check_only(&format!(
            "Own :: struct {{ n: i64 }}\n\
             extend Own {{\n    @drop\n    bye :: fn(move self) {{}}\n    change :: fn(inout self) {{}}\n}}\n\
             take :: fn(s: move Own) {{}}\n\
             look :: fn(v: []i64) {{}}\n\
             first :: fn(s: in Own, v: []i64) -> []i64 = v\n\
             B :: struct {{ a: Own, b: Own }}\n\
             main :: fn(other: []i64) {{\n    {stmts}\n}}\n"
        ))
    };
    let own = "s := Own.{ n = 1 }\n    v := first(s, other)\n    ";
    for change in ["s.change()", "s = Own.{ n = 2 }"] {
        let diags = body(&format!("{own}{change}\n    look(v)"));
        assert!(diags.contains("cannot use borrowed view `v`") && diags.contains("`s` was mutated"), "{change}: {diags}");
    }
    let through = body("s := Own.{ n = 1 }\n    f := first\n    v := f(s, other)\n    take(move s)\n    look(v)");
    assert!(through.contains("`s` was moved"), "{through}");
    let fields = "x := B.{ a = Own.{ n = 1 }, b = Own.{ n = 2 } }\n    v := first(x.a, other)\n    ";
    let diags = body(&format!("{fields}x.a.change()\n    look(v)"));
    assert!(diags.contains("`x` was mutated"), "{diags}");
    assert_eq!(body(&format!("{fields}x.b.change()\n    look(v)")), "");
    assert_eq!(body(&format!("{own}look(v)\n    s.change()")), "");
}

#[test]
fn a_closure_and_a_pattern_name_borrow_what_they_read() {
    let run = |body: &str| {
        check_only(&format!(
            "Own :: struct {{ n: i64 }}\n\
             extend Own {{\n    @drop\n    bye :: fn(move self) {{}}\n    change :: fn(inout self) {{}}\n}}\n\
             take :: fn(s: move Own) {{}}\n\
             look :: fn(s: Own) {{}}\n\
             E :: enum {{ a(Own), b }}\n\
             eat :: fn(e: move E) {{}}\n\
             main :: fn(c: bool) {{\n{body}\n}}\n"
        ))
    };
    for (body, said) in [
        // a closure reads the variable it captured, directly or once stored elsewhere
        ("s := Own.{ n = 1 }\nf := fn() { look(s) }\ntake(move s)\nf()", "after `s` was moved"),
        ("s := Own.{ n = 1 }\nf := fn() { look(s) }\ng := f\ntake(move s)\ng()", "after `s` was moved"),
        // a pattern's name is a part of the value
        // however the test is written, the name is of what was tested
        ("e := E.a(Own.{ n = 1 })\nif e !is .a(x) { return }\neat(move e)\nlook(x)", "after `e` was moved"),
        ("e := E.a(Own.{ n = 1 });\n.a(x) := e else { return }\neat(move e)\nlook(x)", "after `e` was moved"),
        ("e := E.a(Own.{ n = 1 })\nif c && e is .a(x) && x.n > 0 {\n eat(move e)\n look(x)\n }", "after `e` was moved"),
        ("e := E.a(Own.{ n = 1 })\nif e !is .a(x) {} else {\n eat(move e)\n look(x)\n }", "after `e` was moved"),
        ("e := E.a(Own.{ n = 1 })\nif e is .a(x) {\n eat(move e)\n look(x)\n }", "after `e` was moved"),
        ("e := E.a(Own.{ n = 1 })\nif e is .a(x) {\n e = .b\n look(x)\n }", "after `e` was mutated"),
        ("e := E.a(Own.{ n = 1 })\nmatch e {\n .a(x) => {\n  e = .b\n  look(x)\n }\n .b => {}\n }", "after `e` was mutated"),
    ] {
        let found = run(body);
        assert!(found.contains("E324") && found.contains(said), "{body}:\n{found}");
    }
    for body in [
        // done with it before the owner goes
        "s := Own.{ n = 1 }\nf := fn() { look(s) }\nf()\ntake(move s)",
        // a closure sees what the variable is changed to
        "s := Own.{ n = 1 }\nf := fn() { look(s) }\ns.change()\nf()",
        "e := E.a(Own.{ n = 1 })\nif e is .a(x) {\n look(x)\n }\ne = .b",
    ] {
        let found = run(body);
        assert!(found.is_empty(), "{body}:\n{found}");
    }
}

#[test]
fn a_view_read_out_of_an_array_or_held_by_a_handle_borrows() {
    let run = |body: &str| {
        check_only(&format!(
            "Own :: struct {{ n: [2]i64 }}\n\
             extend Own {{\n    @drop\n    bye :: fn(move self) {{}}\n}}\n\
             eat :: fn(s: move Own) {{}}\n\
             look :: fn(v: []i64) {{}}\n\
             Named :: trait {{ name :: fn(in self) -> i64 }}\n\
             extend Own : Named {{ name :: fn(in self) -> i64 = self.n[0] }}\n\
             @borrows(s, v)\n\
             part :: fn(s: in Own, v: []i64) -> []i64 = v\n\
             main :: fn(other: []i64) {{\n    s := Own.{{ n = [1, 2] }}\n{body}\n}}\n"
        ))
    };
    for body in [
        "a: [1][]i64 = [part(s, other)]\nv := a[0]\neat(move s)\nlook(v)",
        "a: [1][]i64 = [part(s, other)]\neat(move s)\nlook(a[0])",
        "d := s.asDyn(Named)\neat(move s)\n_ = d.name()",
    ] {
        let found = run(body);
        assert!(found.contains("E324") && found.contains("after `s` was moved"), "{body}:\n{found}");
    }
    for body in ["a: [1][]i64 = [part(s, other)]\nlook(a[0])\neat(move s)", "d := s.asDyn(Named)\n_ = d.name()\neat(move s)"] {
        let found = run(body);
        assert!(found.is_empty(), "{body}:\n{found}");
    }
}
