//! Runtime tests for `std.core.unicode`, `char` Unicode/digit predicates, `str.splitWhitespace`,
//! and `std.core.atomic` (`Atomic(T)`, `Ordering`, `fence`, `compilerFence`).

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
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("lower error: {e}\n{diags}")),
    };
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_check_memory(true);
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn unicode_char_predicates_and_split_whitespace_work() {
    let src = r#"
main :: fn() -> i64 {
    // 1. ASCII & digit predicates.
    assert('!'.isAsciiPunctuation() && '~'.isAsciiPunctuation() && !'a'.isAsciiPunctuation())
    assert('7'.isDigit(10) && !'7'.isDigit(2) && 'f'.isDigit(16) && 'Z'.isDigit(36))
    assert('a'.toDigit(16) is .some(d1) && d1 == 10u32)
    assert('F'.toDigit(16) is .some(d2) && d2 == 15u32)
    assert('g'.toDigit(16) is .none)
    assert(char.fromDigit(15, 16) is .some(c1) && c1 == 'f')
    assert(char.fromDigit(16, 16) is .none)

    // 2. Unicode whitespace & control.
    assert(' '.isWhitespace() && '\t'.isWhitespace() && '\n'.isWhitespace())
    assert(char.fromU32(0x00A0) is .some(nbsp) && nbsp.isWhitespace()) // NBSP
    assert(char.fromU32(0x2003) is .some(emsp) && emsp.isWhitespace()) // EM SPACE
    assert(char.fromU32(0x3000) is .some(idsp) && idsp.isWhitespace()) // IDEOGRAPHIC SPACE
    assert(!'a'.isWhitespace())
    assert(char.fromU32(0x00) is .some(nul) && nul.isControl())
    assert(char.fromU32(0x85) is .some(nel) && nel.isControl())
    assert(!'A'.isControl())

    // 3. Unicode alphabetic, numeric, alphanumeric.
    assert('a'.isAlphabetic() && 'Z'.isAlphabetic() && !'5'.isAlphabetic())
    assert('é'.isAlphabetic() && 'Ω'.isAlphabetic() && 'Д'.isAlphabetic())
    assert('अ'.isAlphabetic() && '中'.isAlphabetic() && 'あ'.isAlphabetic() && '한'.isAlphabetic())
    assert('5'.isNumeric() && '²'.isNumeric() && '५'.isNumeric() && !'a'.isNumeric())
    assert('é'.isAlphanumeric() && '५'.isAlphanumeric() && !'!'.isAlphanumeric())

    // 4. Unicode case predicates & simple 1-to-1 case conversion.
    assert('A'.isUppercase() && 'É'.isUppercase() && 'Ω'.isUppercase() && 'Д'.isUppercase())
    assert('a'.isLowercase() && 'é'.isLowercase() && 'ω'.isLowercase() && 'д'.isLowercase())
    assert('É'.toLowercase() == 'é' && 'é'.toUppercase() == 'É')
    assert('Ω'.toLowercase() == 'ω' && 'ω'.toUppercase() == 'Ω')
    assert('Д'.toLowercase() == 'д' && 'д'.toUppercase() == 'Д')
    assert('5'.toLowercase() == '5' && '中'.toUppercase() == '中')

    // 5. str.splitWhitespace() across ASCII + Unicode whitespace (NBSP U+00A0 & ideographic space U+3000).
    s := "  hello\u{00A0}world\u{3000}\tdark  "
    it := s.splitWhitespace()
    assert(it.next() is .some(w1) && w1 == "hello")
    assert(it.next() is .some(w2) && w2 == "world")
    assert(it.next() is .some(w3) && w3 == "dark")
    assert(it.next() is .none)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn atomic_int_bool_usize_and_ptr_work() {
    let src = r#"
use std.core.atomic.{ Atomic, Ordering, fence, compilerFence, hasAtomic128, isLockFree }
use std.core.option.{ Option }
use std.core.ptr.{ Ptr }

main :: fn() -> i64 {
    // 0. Compile-time lock-free constants.
    assert(Atomic(i64).IS_LOCK_FREE)
    assert(Atomic(bool).IS_LOCK_FREE)
    assert(isLockFree(u32))

    // 1. Atomic(i64): load, store, swap, CAS, RMW arithmetic/bitwise/min/max, fetchUpdate.
    a := Atomic(i64).new(10)
    assert(a.load() == 10, "load1")
    assert(a.load(.relaxed) == 10, "load2")
    a.store(20, .release)
    assert(a.load(.acquire) == 20, "load3")
    assert(a.swap(30) == 20 && a.load() == 30)

    assert(a.fetchAdd(5) == 30 && a.load() == 35)
    assert(a.fetchSub(10, .acqRel) == 35 && a.load() == 25)
    assert(a.fetchMax(100) == 25 && a.load() == 100)
    assert(a.fetchMax(50) == 100 && a.load() == 100)
    assert(a.fetchMin(-5) == 100 && a.load() == -5)
    assert(a.fetchMin(10) == -5 && a.load() == -5)

    // Bitwise RMW on Atomic(u32).
    bits := Atomic(u32).new(0b1100u32)
    assert(bits.fetchOr(0b0011u32) == 0b1100u32 && bits.load() == 0b1111u32)
    assert(bits.fetchAnd(0b1010u32) == 0b1111u32 && bits.load() == 0b1010u32)
    assert(bits.fetchXor(0b1111u32) == 0b1010u32 && bits.load() == 0b0101u32)
    assert(bits.fetchNand(0b0011u32) == 0b0101u32 && bits.load() == ~0b0001u32)

    // Compare-exchange success & failure.
    assert(a.compareExchange(-5, 42) is .ok(old1) && old1 == -5 && a.load() == 42)
    assert(a.compareExchange(99, 100) is .err(actual) && actual == 42 && a.load() == 42)

    // fetchUpdate CAS loop.
    upd := a.fetchUpdate(fn(x: i64) -> Option(i64) = if x < 50 { .some(x * 2) } else { .none })
    assert(upd is .ok(uOld) && uOld == 42 && a.load() == 84)
    upd2 := a.fetchUpdate(fn(x: i64) -> Option(i64) = if x < 50 { .some(x * 2) } else { .none })
    assert(upd2 is .err(uCur) && uCur == 84)

    // Non-atomic exclusive accessors.
    a.setNonAtomic(7)
    assert(a.getNonAtomic() == 7)

    // 2. Atomic(usize).
    u := Atomic(usize).new(100)
    assert(u.fetchAdd(23) == 100 && u.load() == 123)

    // 3. Atomic(bool): load, store, swap, CAS, fetchAnd/Or/Xor/Nand.
    flag := Atomic(bool).new(false)
    assert(!flag.load())
    assert(!flag.swap(true) && flag.load())
    assert(flag.fetchAnd(false) && !flag.load())
    assert(!flag.fetchOr(true) && flag.load())
    assert(flag.fetchXor(true) && !flag.load())
    assert(!flag.fetchNand(true) && flag.load())
    assert(flag.fetchNand(true) && !flag.load())

    // 4. Atomic(Ptr(i64)).
    x: i64 = 111
    y: i64 = 222
    px := Ptr.of(x)
    py := Ptr.of(y)
    ap := Atomic(Ptr(i64)).new(px)
    assert(ap.load().addr() == px.addr())
    assert(ap.compareExchange(px, py) is .ok(oldP) && oldP.addr() == px.addr())
    assert(unsafe { ap.load().read() } == 222)

    // 5. 128-bit atomics when supported by target architecture (aarch64 / x86_64+cx16).
    #if hasAtomic128() {
        assert(Atomic(i128).IS_LOCK_FREE)
        assert(Atomic(u128).IS_LOCK_FREE)
        big := Atomic(u128).new(0x1122_3344_5566_7788_0000_0000_0000_0001u128)
        assert(big.load() == 0x1122_3344_5566_7788_0000_0000_0000_0001u128)
        assert(big.fetchAdd(0x0000_0000_0000_0001_0000_0000_0000_0002u128) == 0x1122_3344_5566_7788_0000_0000_0000_0001u128)
        assert(big.load() == 0x1122_3344_5566_7789_0000_0000_0000_0003u128)
        assert(big.compareExchange(
            0x1122_3344_5566_7789_0000_0000_0000_0003u128,
            0xAABB_CCDD_EEFF_0011_2233_4455_6677_8899u128,
        ) is .ok(oldBig) && oldBig == 0x1122_3344_5566_7789_0000_0000_0000_0003u128)
        assert(big.load() == 0xAABB_CCDD_EEFF_0011_2233_4455_6677_8899u128)

        sbig := Atomic(i128).new(-10i128)
        assert(sbig.fetchMin(-100i128) == -10i128 && sbig.load() == -100i128)
        assert(sbig.fetchMax(50i128) == -100i128 && sbig.load() == 50i128)
    }

    // 5.5. Nullable atomic pointer: Atomic(Option(Ptr(i64))) / Atomic(?*i64).
    assert(Atomic(Option(Ptr(i64))).IS_LOCK_FREE)
    v1: i64 = 101
    v2: i64 = 202
    optPtr := Atomic(Option(Ptr(i64))).new(.none)
    assert(optPtr.load(.acquire).isNone())
    assert(optPtr.compareExchange(.none, .some(Ptr.of(v1)), .acqRel, .acquire) is .ok(prev0) && prev0.isNone())
    assert(optPtr.load(.acquire) is .some(p1) && unsafe { p1.read() } == 101)
    assert(optPtr.swap(.some(Ptr.of(v2)), .acqRel) is .some(prev1) && prev1 == Ptr.of(v1))
    assert(optPtr.load(.acquire) is .some(p2) && unsafe { p2.read() } == 202)
    optPtr.store(.none, .release)
    assert(optPtr.load(.acquire).isNone())

    // 6. Hardware & compiler fences.
    fence()
    fence(.acqRel)
    compilerFence(.release)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}
