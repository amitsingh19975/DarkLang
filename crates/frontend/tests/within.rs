//! Integration tests for 3.6 (`T within lo..=hi`, `NonZero(T)`, nested intersection,
//! comptime literal & `FixedArray` constant-index bounds checking, debug safety checks vs
//! release `arith.assume_range`, `arg_attrs`/`res_attrs`) and 3.5 (`core/build.dk` predicates).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

fn setup(src: &str, mode: BuildMode, safety_checks: bool) -> (Frontend, std::sync::Arc<StringConsumer>, dark_lang_frontend::ids::FileId) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = mode;
    cfg.safety_checks = safety_checks;
    fe.session.build = cfg;
    let core = fe.add_package("std");
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("core");
    fe.set_workspace(Workspace::core(core));
    let pkg = fe.add_package("app");
    let full = format!("use std.core.base\nuse.syntax std.core.syntax\nuse std.core.option.{{ Option }}\nuse std.core.array.{{ FixedArray }}\n{src}");
    let f = fe.add_file(pkg, "main.dk", full);
    let key = fe.key(UnitId::File(f), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    (fe, consumer, f)
}

fn check_src(src: &str) -> String {
    let (mut fe, consumer, f) = setup(src, BuildMode::Debug, true);
    let units: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == f)
        .flat_map(|e| {
            let kind = fe.session.entities.get(e).kind;
            match kind {
                EntityKind::Function(_) => vec![fe.key(UnitId::Entity(e), EntityStage::Body)],
                EntityKind::Constant | EntityKind::Struct => vec![fe.key(UnitId::Entity(e), EntityStage::Sized)],
                _ => vec![fe.key(UnitId::Entity(e), EntityStage::Header)],
            }
        })
        .collect();
    let _ = fe.run(&units);
    consumer.take()
}

fn lower_and_ir(src: &str, mode: BuildMode, safety_checks: bool) -> Result<(dark_lang_frontend::lower::Program, String), String> {
    let (mut fe, consumer, f) = setup(src, mode, safety_checks);
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == f
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let prog = lowered.map_err(|e| format!("{e}\n{report}"))?;
    if !report.is_empty() {
        return Err(report);
    }
    let ir = prog.built.text();
    Ok((prog, ir))
}

fn run_with(src: &str, mode: BuildMode, safety_checks: bool, args: &[Value]) -> Result<Value, String> {
    let (prog, _) = lower_and_ir(src, mode, safety_checks)?;
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&prog.roots[0].1, args)
}

#[test]
fn within_comptime_bounds_intersections_and_literal_checks() {
    // Valid nested intersection & exclusive ranges & literals
    let ok = check_src(
        "
        Pos :: u32 within 1..=100
        Mid :: Pos within 10..=200
        Excl :: u8 within 0..10
        main :: fn() -> u32 {
            a: NonZero(u32) = 42
            b: NonZero(i32) = -7
            c: Mid = 10
            d: Mid = 100
            e: Excl = 9
            return a.get() + c.get() + d.get() + e.get().to(u32) + b.get().to(u32)
        }
        ",
    );
    assert!(ok.is_empty(), "expected clean check:\n{ok}");

    // Literal 0 rejected for NonZero(u32)
    let err = check_src("main :: fn() { x: NonZero(u32) = 0 }");
    assert!(err.contains("E273"), "expected E273 for NonZero(u32) = 0:\n{err}");

    // Literal 0 rejected for NonZero(i32)
    let err = check_src("main :: fn() { x: NonZero(i32) = 0 }");
    assert!(err.contains("E273"), "expected E273 for NonZero(i32) = 0:\n{err}");

    // Literal outside exclusive range `0..10` (`10` is excluded!)
    let err = check_src("main :: fn() { x: u8 within 0..10 = 10 }");
    assert!(err.contains("E273"), "expected E273 for u8 within 0..10 = 10:\n{err}");

    // Literal outside nested intersection `(u32 within 1..=100) within 10..=200` -> 10..=100
    let err = check_src(
        "
        Pos :: u32 within 1..=100
        Mid :: Pos within 10..=200
        main :: fn() { x: Mid = 5 }
        ",
    );
    assert!(err.contains("E273"), "expected E273 for Mid = 5:\n{err}");

    // Comptime out-of-range constant passed to newUnchecked is rejected at comptime
    let err = check_src(
        "
        ZERO :: 0
        main :: fn() -> NonZero(u32) = unsafe { NonZero(u32).newUnchecked(ZERO) }
        ",
    );
    assert!(err.contains("E273"), "expected E273 for newUnchecked(ZERO):\n{err}");

    let err = check_src("main :: fn() -> u8 within 10..=20 = unsafe { (u8 within 10..=20).newUnchecked(99) }");
    assert!(err.contains("E273"), "expected E273 for newUnchecked(99):\n{err}");

    // Disjoint intersection rejected
    let err = check_src("Bad :: (u32 within 1..=10) within 20..=30\nmain :: fn() {}");
    assert!(!err.is_empty(), "expected error for disjoint intersection");

    // Splitting wrapping intersection rejected (250..=10 intersected with 5..=255 has 2 runs: 5..=10 and 250..=255)
    let err = check_src("Bad :: (u8 within 250..=10) within 5..=255\nmain :: fn() {}");
    assert!(err.contains("one run"), "expected splitting-intersection error:\n{err}");

    // Empty exclusive range rejected
    let err = check_src("Bad :: u8 within 5..5\nmain :: fn() {}");
    assert!(!err.is_empty(), "expected error for empty exclusive range");

    // Out-of-width bound rejected
    let err = check_src("Bad :: u8 within 0..=300\nmain :: fn() {}");
    assert!(!err.is_empty(), "expected error for out-of-width bound");
}

#[test]
fn fixed_array_comptime_constant_index_bounds_check() {
    // Valid constant indices compile cleanly
    let ok = check_src(
        "
        IDX :: 2
        main :: fn() -> isize {
            arr := [10, 20, 30]
            return arr[0] + arr[IDX] + arr[1 + 1]
        }
        ",
    );
    assert!(ok.is_empty(), "expected clean check:\n{ok}");

    // Literal out-of-bounds rejected with E334
    let err = check_src("main :: fn() -> i32 { arr := [10, 20, 30]; return arr[3] }");
    assert!(err.contains("E334"), "expected E334 for arr[3]:\n{err}");

    // Negative literal rejected with E334
    let err = check_src("main :: fn() -> i32 { arr := [10, 20, 30]; return arr[-1] }");
    assert!(err.contains("E334"), "expected E334 for arr[-1]:\n{err}");

    // Constant name out-of-bounds rejected with E334
    let err = check_src(
        "
        IDX :: 5
        main :: fn() -> i32 { arr := [10, 20, 30]; return arr[IDX] }
        ",
    );
    assert!(err.contains("E334"), "expected E334 for arr[IDX]:\n{err}");

    // Constant arithmetic expression out-of-bounds rejected with E334
    let err = check_src("main :: fn() -> i32 { arr := [10, 20, 30]; return arr[1 + 2] }");
    assert!(err.contains("E334"), "expected E334 for arr[1 + 2]:\n{err}");
}

#[test]
fn within_runtime_low_high_holds_new_and_fixed_array_index() {
    let src = "
        use std.core.assert.{ assert }

        getAt :: fn(arr: FixedArray(i32, 3), idx: usize within 0..3) -> i32 = arr[idx.get()]

        bump :: fn(x: NonZero(u32)) -> NonZero(u32) = x

        main :: fn() -> i32 {
            assert(lowOf(NonZero(u32)) == 1)
            assert(highOf(NonZero(u32)) == 4294967295)
            assert(lowOf(NonZero(i32)) == 1)
            assert(highOf(NonZero(i32)) == -1)
            assert(lowOf(i8 within -5..=5) == -5)
            assert(highOf(i8 within -5..=5) == 5)
            assert(lowOf(u8 within 0..10) == 0)
            assert(highOf(u8 within 0..10) == 9)

            assert(!NonZero(u32).holds(0))
            assert(NonZero(u32).holds(42))
            assert(!NonZero(i32).holds(0))
            assert(NonZero(i32).holds(-7))
            assert(!(u8 within 10..=20).holds(9))
            assert((u8 within 10..=20).holds(10))
            assert((u8 within 10..=20).holds(20))
            assert(!(u8 within 10..=20).holds(21))

            a := NonZero(u32).new(7)
            b := NonZero(u32).new(0)
            assert(a.isSome())
            assert(b.isNone())
            nz_val := match a { .some(v) => bump(v).get(), .none => 0 }
            assert(nz_val == 7)

            c := NonZero(i32).new(-5)
            d := NonZero(i32).new(0)
            assert(c.isSome())
            assert(d.isNone())
            sval := match c { .some(v) => v.get(), .none => 0 }
            assert(sval == -5)

            lit_u: NonZero(u32) = 12
            lit_i: NonZero(i32) = -3
            assert(lit_u.get() == 12)
            assert(lit_i.get() == -3)

            arr: [3]i32 = [100, 200, 300]
            idx: usize within 0..3 = 2
            return getAt(arr, idx)
        }
    ";
    let (prog, ir) = lower_and_ir(src, BuildMode::Debug, true).expect("lowers cleanly");
    // Verify parameter range metadata (`{lo = 0 : index, hi = 2 : index, noundef}`) and `res_attrs` on `Type::Within` functions
    assert!(
        ir.contains("{lo = 0 : index, hi = 2 : index, noundef}"),
        "expected inline parameter range metadata for `usize within 0..3`:\n{ir}"
    );
    assert!(
        ir.contains("res_attrs = [{lo = 1 : i32, hi = -1 : i32, noundef}]"),
        "expected res_attrs range metadata for `NonZero(u32)`:\n{ir}"
    );
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).expect("loads");
    assert_eq!(vm.call(&prog.roots[0].1, &[]), Ok(Value::Int(300)));
}

#[test]
fn within_new_unchecked_debug_safety_check_and_release_elision() {
    let src = "
        make :: fn(x: u32) -> NonZero(u32) = unsafe { NonZero(u32).newUnchecked(x) }
        main :: fn(x: u32) -> u32 = make(x).get()
    ";
    // Debug mode (`safety_checks = true`): emits BOTH `cf.assert` and `arith.assume_range`.
    let (_, debug_ir) = lower_and_ir(src, BuildMode::Debug, true).expect("debug lowers");
    assert!(debug_ir.contains("cf.assert"), "debug build must emit safety cf.assert:\n{debug_ir}");
    assert!(debug_ir.contains("arith.assume_range"), "debug build must emit arith.assume_range:\n{debug_ir}");

    // Valid runtime value passes; invalid runtime 0 traps with our range message.
    assert_eq!(run_with(src, BuildMode::Debug, true, &[Value::Int(9)]), Ok(Value::Int(9)));
    let err = run_with(src, BuildMode::Debug, true, &[Value::Int(0)])
        .expect_err("0 must trap in debug mode");
    assert!(err.contains("is outside"), "expected range trap message, got:\n{err}");

    // Release mode (`safety_checks = false`): strips `cf.assert` completely, keeping `arith.assume_range` for LLVM.
    let (_, release_ir) = lower_and_ir(src, BuildMode::Release, false).expect("release lowers");
    assert!(!release_ir.contains("cf.assert"), "release build must strip cf.assert:\n{release_ir}");
    assert!(release_ir.contains("arith.assume_range"), "release build must keep arith.assume_range:\n{release_ir}");
}

#[test]
fn core_build_simplified_predicates_work_at_comptime_and_runtime() {
    let src = "
        use std.core.assert.{ assert }
        use std.core.compiler.{ info, target }

        main :: fn() -> i32 {
            #if info().isDebug() {
                assert(!info().isRelease())
                assert(!info().isProfile())
                assert(!info().isTest())
            }
            t := target()
            assert(t.isLittleEndian() || !t.isLittleEndian())
            _ = t.requiresLibc()
            _ = t.isUnix()
            _ = t.isApple()
            _ = t.isBsd()
            _ = t.isWasm()
            return 1
        }
    ";
    assert_eq!(run_with(src, BuildMode::Debug, true, &[]), Ok(Value::Int(1)));
}
