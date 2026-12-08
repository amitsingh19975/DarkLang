//! End-to-end compile-time and runtime tests for `std.core.int` constants and helper methods.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::comptime::value::CtValue;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn setup(src: &str) -> (Frontend, std::sync::Arc<StringConsumer>, dark_lang_frontend::ids::FileId) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", format!("use std.core.base\n{src}"));
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    (fe, consumer, file)
}

fn find_entity(fe: &Frontend, file: dark_lang_frontend::ids::FileId, name: &str) -> EntityId {
    (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == name)
        })
        .unwrap_or_else(|| panic!("entity `{name}` not found"))
}

fn run(src: &str) -> Result<Value, String> {
    let (mut fe, consumer, file) = setup(src);
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let program = match lowered {
        Ok(p) => {
            assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
            p
        }
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&program.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&program.roots[0].1, &[])
}

#[test]
fn core_int_constants_and_helpers_fold_at_comptime() {
    let src = r#"
C_I8_MIN :: i8.MIN
C_I8_MAX :: i8.MAX
C_U8_MIN :: u8.MIN
C_U8_MAX :: u8.MAX
C_I32_BITS :: i32.BITS
C_U16_BYTES :: u16.BYTES
C_I32_SIGNED :: i32.IS_SIGNED
C_U32_SIGNED :: u32.IS_SIGNED
Small :: u8 within 1..=10
C_SMALL_MIN :: Small.MIN
C_SMALL_MAX :: Small.MAX
Buf :: [u32.BYTES]u8

C_MIN :: (-5i32).min(3)
C_MAX :: (-5i32).max(3)
C_ABS_DIFF :: (-128i8).absDiff(127)
C_UABS :: (-128i8).unsignedAbs()
C_SABS :: (-128i8).saturatingAbs()
C_MID_S :: (-1i32).midpoint(0)
C_MID_U :: 200u8.midpoint(250)
C_SIGN :: (-42i32).signum()
C_ZEROS :: 0b10110000u8.countZeros()
C_LONES :: 0b11100000u8.leadingOnes()
C_TONES :: 0b00000111u8.trailingOnes()
C_REV :: 0b10110000u8.reverseBits()
C_ROTL :: 0b10000001u8.rotateLeft(1)
C_ROTR :: 0b10000001u8.rotateRight(1)
C_ILOG2 :: 31u32.ilog2()
C_POW2 :: 16u32.isPowerOfTwo()
C_WRAP_ADD :: 255u8.wrappingAdd(1)
C_SAT_ADD :: 250u8.saturatingAdd(20)
"#;
    let (mut fe, consumer, file) = setup(src);
    let names = [
        "C_I8_MIN",
        "C_I8_MAX",
        "C_U8_MIN",
        "C_U8_MAX",
        "C_I32_BITS",
        "C_U16_BYTES",
        "C_I32_SIGNED",
        "C_U32_SIGNED",
        "C_SMALL_MIN",
        "C_SMALL_MAX",
        "Buf",
        "C_MIN",
        "C_MAX",
        "C_ABS_DIFF",
        "C_UABS",
        "C_SABS",
        "C_MID_S",
        "C_MID_U",
        "C_SIGN",
        "C_ZEROS",
        "C_LONES",
        "C_TONES",
        "C_REV",
        "C_ROTL",
        "C_ROTR",
        "C_ILOG2",
        "C_POW2",
        "C_WRAP_ADD",
        "C_SAT_ADD",
    ];
    let keys: Vec<_> = names
        .iter()
        .map(|n| fe.key(UnitId::Entity(find_entity(&fe, file, n)), EntityStage::Header))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "expected clean comptime fold, got:\n{report}");

    let val = |name: &str| match fe.session.entities.header(find_entity(&fe, file, name)) {
        Some(Header::Constant(v)) => v.clone(),
        other => panic!("expected constant for {name}, got {other:?}"),
    };
    assert_eq!(val("C_I8_MIN"), CtValue::Int(-128));
    assert_eq!(val("C_I8_MAX"), CtValue::Int(127));
    assert_eq!(val("C_U8_MIN"), CtValue::Int(0));
    assert_eq!(val("C_U8_MAX"), CtValue::Int(255));
    assert_eq!(val("C_I32_BITS"), CtValue::Int(32));
    assert_eq!(val("C_U16_BYTES"), CtValue::Int(2));
    assert_eq!(val("C_I32_SIGNED"), CtValue::Bool(true));
    assert_eq!(val("C_U32_SIGNED"), CtValue::Bool(false));
    assert_eq!(val("C_SMALL_MIN"), CtValue::Int(1));
    assert_eq!(val("C_SMALL_MAX"), CtValue::Int(10));
    assert_eq!(val("C_MIN"), CtValue::Int(-5));
    assert_eq!(val("C_MAX"), CtValue::Int(3));
    assert_eq!(val("C_ABS_DIFF"), CtValue::Int(255));
    assert_eq!(val("C_UABS"), CtValue::Int(128));
    assert_eq!(val("C_SABS"), CtValue::Int(127));
    assert_eq!(val("C_MID_S"), CtValue::Int(0));
    assert_eq!(val("C_MID_U"), CtValue::Int(225));
    assert_eq!(val("C_SIGN"), CtValue::Int(-1));
    assert_eq!(val("C_ZEROS"), CtValue::Int(5));
    assert_eq!(val("C_LONES"), CtValue::Int(3));
    assert_eq!(val("C_TONES"), CtValue::Int(3));
    assert_eq!(val("C_REV"), CtValue::Int(0b00001101));
    assert_eq!(val("C_ROTL"), CtValue::Int(0b00000011));
    assert_eq!(val("C_ROTR"), CtValue::Int(0b11000000));
    assert_eq!(val("C_ILOG2"), CtValue::Int(4));
    assert_eq!(val("C_POW2"), CtValue::Bool(true));
    assert_eq!(val("C_WRAP_ADD"), CtValue::Int(0));
    assert_eq!(val("C_SAT_ADD"), CtValue::Int(255));

    let CtValue::Type(buf_ty) = val("Buf") else { panic!("expected type for Buf") };
    assert!(
        matches!(fe.session.types.get(buf_ty), Type::Nominal { args, .. } if args.get(1) == Some(&CtValue::Int(4))),
        "expected [4]u8"
    );
}

#[test]
fn core_int_helpers_run_end_to_end() {
    let src = r#"
use std.core.assert.{ assert }

Small :: u8 within 1..=10

spanOf :: fn($T: Integer) -> usize = T.BITS

main :: fn() -> i64 {
    // 1. Associated constants at runtime (concrete, restricted, generic)
    assert(i8.MIN == -128 && i8.MAX == 127)
    assert(u8.MIN == 0 && u8.MAX == 255)
    assert(i32.BITS == 32usize && i32.BYTES == 4usize && i32.IS_SIGNED)
    assert(u16.BITS == 16usize && u16.BYTES == 2usize && !u16.IS_SIGNED)
    assert(Small.MIN == 1u8 && Small.MAX == 10u8)
    assert(spanOf(i64) == 64usize)

    // 2. Bit manipulation (scalar usize returns + rotate + reverseBits + endianness)
    assert(40u64.trailingZeros() == 3usize)
    assert(0u8.trailingZeros() == 8usize)
    assert(16u32.leadingZeros() == 27usize)
    assert(0b101101u64.countOnes() == 4usize)
    assert(0b10110000u8.countZeros() == 5usize)
    assert(0b11100000u8.leadingOnes() == 3usize)
    assert(0b00000111u8.trailingOnes() == 3usize)
    assert(0b10110000u8.reverseBits() == 0b00001101u8)
    assert(0x12345678u32.reverseBits() == 0x1E6A2C48u32)
    assert(0b101u3.reverseBits() == 0b101u3)
    assert(0b110u3.reverseBits() == 0b011u3)
    assert(1usize.reverseBits().trailingZeros() == usize.BITS - 1 && 1usize.reverseBits().leadingZeros() == 0)
    assert(0b10000001u8.rotateLeft(0) == 0b10000001u8)
    assert(0b10000001u8.rotateLeft(1) == 0b00000011u8)
    assert(0b10000001u8.rotateLeft(9) == 0b00000011u8)
    assert(0b10000001u8.rotateRight(1) == 0b11000000u8)
    assert(0b10000001u8.rotateRight(17) == 0b11000000u8)
    assert(u16.fromBe(0x1234u16.toBe()) == 0x1234u16)
    assert(u32.fromLe(0x12345678u32.toLe()) == 0x12345678u32)
    assert(0x42u8.toBe() == 0x42u8 && u8.fromBe(0x42u8) == 0x42u8)

    // 3. Comparison, range, midpoint, abs, sign
    assert((-5i32).min(3) == -5 && (-5i32).max(3) == 3)
    assert(10u32.min(3) == 3 && 10u32.max(3) == 10)
    assert((-10i32).clamp(-5, 5) == -5 && 20i32.clamp(-5, 5) == 5 && 0i32.clamp(-5, 5) == 0)
    assert(2u32.clamp(5, 10) == 5 && 20u32.clamp(5, 10) == 10 && 7u32.clamp(5, 10) == 7)
    assert((-128i8).absDiff(127) == 255u8)
    assert((-5isize).absDiff(10isize) == 15usize)
    assert(5u8.absDiff(200) == 195u8)
    assert(100i8.midpoint(120) == 110)
    assert((-1i32).midpoint(0) == 0)
    assert((-4i32).midpoint(1) == -1)
    assert((-128i8).midpoint(-127) == -127)
    assert(200u8.midpoint(250) == 225)
    assert((-42i32).abs() == 42)
    assert(i8.MIN.wrappingAbs() == i8.MIN)
    assert(i8.MIN.saturatingAbs() == i8.MAX)
    assert(i8.MIN.checkedAbs().isNone())
    assert(match (-42i8).checkedAbs() { .some(v) => v == 42, .none => false })
    assert(i8.MIN.unsignedAbs() == 128u8)
    assert((-5isize).unsignedAbs() == 5usize)
    assert((-42i32).signum() == -1 && 0i32.signum() == 0 && 42i32.signum() == 1)
    assert(5i32.isPositive() && !0i32.isPositive() && !(-5i32).isPositive())
    assert((-5i32).isNegative() && !0i32.isNegative() && !5i32.isNegative())

    // 4. Powers of two, alignment, division, logs, powers
    assert(1u32.isPowerOfTwo() && 16u32.isPowerOfTwo() && !0u32.isPowerOfTwo() && !6u32.isPowerOfTwo())
    assert(0u8.nextPowerOfTwo() == 1 && 1u8.nextPowerOfTwo() == 1 && 5u8.nextPowerOfTwo() == 8 && 128u8.nextPowerOfTwo() == 128)
    assert(129u8.checkedNextPowerOfTwo().isNone())
    assert(match 3u8.checkedNextPowerOfTwo() { .some(v) => v == 4, .none => false })
    assert(7u32.divCeil(3) == 3 && 6u32.divCeil(3) == 2 && 0u32.divCeil(3) == 0)
    assert(12u32.isMultipleOf(4) && !12u32.isMultipleOf(5) && !12u32.isMultipleOf(0) && 0u32.isMultipleOf(0))
    assert(17u32.nextMultipleOf(8) == 24 && 16u32.nextMultipleOf(8) == 16)
    assert(250u8.checkedNextMultipleOf(8).isNone() && 10u8.checkedNextMultipleOf(0).isNone())
    assert(match 17u8.checkedNextMultipleOf(8) { .some(v) => v == 24, .none => false })
    assert(1u32.ilog2() == 0usize && 16u32.ilog2() == 4usize && 31u32.ilog2() == 4usize)
    assert(0u32.checkedIlog2().isNone())
    assert(1i8.ilog2() == 0usize && 127i8.ilog2() == 6usize)
    assert(0i8.checkedIlog2().isNone() && (-4i8).checkedIlog2().isNone())
    assert((-7i32).divEuclid(4) == -2 && (-7i32).remEuclid(4) == 1)
    assert((-7i32).divEuclid(-4) == 2 && (-7i32).remEuclid(-4) == 1)
    assert(7i32.divEuclid(-4) == -1 && 7i32.remEuclid(-4) == 3)
    assert((-7i32).divFloor(4) == -2 && 7i32.divFloor(-4) == -2 && (-7i32).divFloor(-4) == 1)
    assert(7i32.divCeil(4) == 2 && (-7i32).divCeil(4) == -1 && (-7i32).divCeil(-4) == 2)
    assert(2i32.pow(10) == 1024 && 0i32.pow(0) == 1)
    assert(2u8.wrappingPow(8) == 0)
    assert(match 200u8.checkedPow(1) { .some(v) => v == 200, .none => false })
    assert(2u8.checkedPow(8).isNone())
    assert((-2i8).saturatingPow(7) == -128 && (-2i8).saturatingPow(8) == 127 && 20u8.saturatingPow(3) == 255)

    // 5. Checked, overflowing, wrapping, saturating arithmetic
    p1 := 250u8.overflowingAdd(10)
    assert(p1.0 == 4u8 && p1.1)
    p2 := 100u8.overflowingAdd(50)
    assert(p2.0 == 150u8 && !p2.1)
    p3 := 5u8.overflowingSub(10)
    assert(p3.0 == 251u8 && p3.1)
    p4 := 20u8.overflowingMul(20)
    assert(p4.0 == 144u8 && p4.1)
    p5 := 1u8.overflowingNeg()
    assert(p5.0 == 255u8 && p5.1)
    assert(!0u8.overflowingNeg().1)
    assert(250u8.checkedAdd(10).isNone() && 5u8.checkedSub(10).isNone() && 20u8.checkedMul(20).isNone())
    assert(10u8.checkedDiv(0).isNone() && 10u8.checkedRem(0).isNone() && 1u8.checkedNeg().isNone())
    assert(match 0u8.checkedNeg() { .some(v) => v == 0, .none => false })

    sp1 := 120i8.overflowingAdd(10)
    assert(sp1.0 == -126i8 && sp1.1)
    sp2 := (-120i8).overflowingSub(20)
    assert(sp2.0 == 116i8 && sp2.1)
    sp3 := 20i8.overflowingMul(10)
    assert(sp3.0 == -56i8 && sp3.1)
    sp4 := i8.MIN.overflowingNeg()
    assert(sp4.0 == i8.MIN && sp4.1)
    assert(i8.MIN.checkedNeg().isNone() && i8.MIN.checkedDiv(-1).isNone() && i8.MIN.checkedRem(-1).isNone())
    assert(i8.MIN.saturatingNeg() == i8.MAX && (-5i8).saturatingNeg() == 5)
    assert(i8.MIN.wrappingDiv(-1) == i8.MIN && i8.MIN.wrappingRem(-1) == 0)
    assert(1u8.checkedShl(8).isNone() && 1u8.checkedShr(8).isNone())
    assert(match 1u8.checkedShl(3) { .some(v) => v == 8, .none => false })
    assert(1u8.wrappingShl(9) == 2 && 8u8.wrappingShr(9) == 4)
    assert(250u8.wrappingAdd(10) == 4 && 5u8.wrappingSub(10) == 251 && 20u8.wrappingMul(20) == 144)
    assert(250u8.saturatingAdd(10) == 255 && 5u8.saturatingSub(10) == 0 && 20u8.saturatingMul(20) == 255)

    // 6. Safe conversions (`tryTo` / `clampTo` including `within` ranges)
    assert(match 200i32.tryTo(u8) { .some(v) => v == 200u8, .none => false })
    assert(300i32.tryTo(u8).isNone() && (-1i32).tryTo(u8).isNone())
    assert(match 127u8.tryTo(i8) { .some(v) => v == 127i8, .none => false })
    assert(128u8.tryTo(i8).isNone())
    assert(match 100i32.tryTo(i8) { .some(v) => v == 100i8, .none => false })
    assert((-200i32).tryTo(i8).isNone())
    assert(match 5i32.tryTo(Small) { .some(v) => v.get() == 5u8, .none => false })
    assert(0i32.tryTo(Small).isNone() && 11i32.tryTo(Small).isNone())
    assert(300i32.to(u8, .clamp) == 255u8 && (-10i32).to(u8, .clamp) == 0u8 && 42i32.to(u8, .clamp) == 42u8)
    assert(200u8.to(i8, .clamp) == 127i8 && 50u8.to(i8, .clamp) == 50i8)
    assert((-200i32).to(i8, .clamp) == -128i8 && 200i32.to(i8, .clamp) == 127i8)
    assert(0i32.to(Small, .clamp).get() == 1u8 && 99i32.to(Small, .clamp).get() == 10u8 && 7i32.to(Small, .clamp).get() == 7u8)

    // 7. Logical NOT `!` generalized to SIMD Mask(N) (while `~` remains bitwise NOT on integers)
    assert(!false && !(!true))
    v1: i32x4 = #ir() -> i32x4 {
        %c = arith.constant dense<[1, 5, 3, 9]> : vector<4xi32>
        scf.yield %c : vector<4xi32>
    }
    v2: i32x4 = #ir() -> i32x4 {
        %c = arith.constant dense<[2, 4, 3, 10]> : vector<4xi32>
        scf.yield %c : vector<4xi32>
    }
    lt := v1 .< v2      // [true, false, false, true]
    ge := !lt           // [false, true, true, false]
    l0: bool = #ir(%m = ge) -> bool { %s = vector.extract %m[0] : i1 from vector<4xi1>; scf.yield %s : i1 }
    l1: bool = #ir(%m = ge) -> bool { %s = vector.extract %m[1] : i1 from vector<4xi1>; scf.yield %s : i1 }
    l2: bool = #ir(%m = ge) -> bool { %s = vector.extract %m[2] : i1 from vector<4xi1>; scf.yield %s : i1 }
    l3: bool = #ir(%m = ge) -> bool { %s = vector.extract %m[3] : i1 from vector<4xi1>; scf.yield %s : i1 }
    assert(!l0 && l1 && l2 && !l3)

    return 42
}
"#;
    assert_eq!(run(src).expect("main runs cleanly"), Value::Int(42));
}

#[test]
fn core_int_helper_safety_checks_trap() {
    let cases = [
        ("main :: fn() -> i32 = 5i32.clamp(10, 2)", "clamp requires lo <= hi"),
        ("main :: fn() -> i8 = i8.MIN.abs()", "abs with overflow"),
        ("main :: fn() -> usize = 0u32.ilog2()", "ilog2 of zero"),
        ("main :: fn() -> usize = (-1i32).ilog2()", "ilog2 of non-positive"),
        ("main :: fn() -> u8 = 129u8.nextPowerOfTwo()", "nextPowerOfTwo overflow"),
    ];
    for (src, needle) in cases {
        let err = run(src).expect_err(&format!("expected trap for `{src}`"));
        assert!(err.contains(needle), "expected `{needle}` in trap for `{src}`, got:\n{err}");
    }
}
