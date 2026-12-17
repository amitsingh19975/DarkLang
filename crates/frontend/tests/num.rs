//! Runtime tests for `std.core.ascii`, `std.core.num`, `str.parse`, and `toString`.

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
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn ascii_helpers_work() {
    let src = r#"
use std.core.ascii.{ digitValue, hexDigitLower, hexDigitUpper, hexDigitValue }

main :: fn() -> i64 {
    assert(b'0'.isAsciiDigit())
    assert(b'9'.isAsciiDigit())
    assert(!b'a'.isAsciiDigit())
    assert(b'f'.isAsciiHexDigit())
    assert(b'F'.isAsciiHexDigit())
    assert(!b'g'.isAsciiHexDigit())
    assert(b'A'.isAsciiUppercase())
    assert(b'z'.isAsciiLowercase())
    assert(b'A'.toAsciiLowercase() == b'a')
    assert(b'z'.toAsciiUppercase() == b'Z')
    assert(b'A'.eqIgnoreAsciiCase(b'a'))
    assert(b' '.isAsciiWhitespace())
    assert(b'\t'.isAsciiWhitespace())
    assert(b'\n'.isAsciiWhitespace())
    assert(!b'x'.isAsciiWhitespace())
    assert(hexDigitLower(15u8) == b'f')
    assert(hexDigitUpper(15u8) == b'F')
    assert(hexDigitValue(b'a') is .some(v1) && v1 == 10u8)
    assert(hexDigitValue(b'F') is .some(v2) && v2 == 15u8)
    assert(hexDigitValue(b'g') is .none)
    assert(digitValue(b'z', 36) is .some(v3) && v3 == 35u32)
    assert(digitValue(b'z', 16) is .none)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn int_parse_prefix_bytes_and_arbitrary_width() {
    let src = r#"
main :: fn() -> i64 {
    assert(i32.parse("42") is .ok(v1) && v1 == 42i32)
    assert(i32.parse("-42") is .ok(v2) && v2 == -42i32)
    assert(i32.parse("+42") is .ok(v3) && v3 == 42i32)
    assert(i8.parse("-128") is .ok(v4) && v4 == -128i8)
    assert(i8.parse("127") is .ok(v5) && v5 == 127i8)
    assert(i8.parse("128") is .err(e1) && e1.kind == .posOverflow && e1.offset == 2)
    assert(i8.parse("-129") is .err(e2) && e2.kind == .negOverflow && e2.offset == 3)
    assert(i32.parse("") is .err(e3) && e3.kind == .empty && e3.offset == 0)
    assert(i32.parse("42abc") is .err(e4) && e4.kind == .trailingChars && e4.offset == 2)
    assert(u32.parse("-1") is .err(e5) && e5.kind == .invalidDigit && e5.offset == 0)

    assert(u32.parse("ff", radix = 16) is .ok(h1) && h1 == 255u32)
    assert(u32.parse("0xff", allowPrefix = true) is .ok(h2) && h2 == 255u32)
    assert(u32.parse("0b1010", allowPrefix = true) is .ok(h3) && h3 == 10u32)
    assert(u32.parse("0o755", allowPrefix = true) is .ok(h4) && h4 == 493u32)
    assert(u64.parseBytes("987654".asBytes()) is .ok(b1) && b1 == 987654u64)

    assert("123".parse(i32) is .ok(s1) && s1 == 123i32)
    assert(i128.parse("-170141183460469231731687303715884105728") is .ok(_))
    assert(u128.parse("340282366920938463463374607431768211455") is .ok(_))

    // Arbitrary-width integers (> 128 bits): u256 and i256.
    big := match u256.parse("100000000000000000000000000000000000000000000000000") {
        .ok(v) => v,
        .err(_) => return 0,
    }
    buf: [128]u8 = _
    bigStr := match big.format(out buf) {
        .ok(s) => s,
        .err(_) => return 0,
    }
    assert(bigStr == "100000000000000000000000000000000000000000000000000")

    negBig := match i256.parse("-99999999999999999999999999999999999999999") {
        .ok(v) => v,
        .err(_) => return 0,
    }
    negBigStr := match negBig.format(out buf) {
        .ok(s) => s,
        .err(_) => return 0,
    }
    assert(negBigStr == "-99999999999999999999999999999999999999999")

    p := match u64.parsePrefix("12.34.56") {
        .ok(v) => v,
        .err(_) => return 0,
    }
    assert(p.value == 12u64)
    assert(p.rest == ".34.56")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

/// A whole-number literal fits a float type (exactly held values only): at run time, in typed constants, in constant
/// float arithmetic (`7 / 2` as an `f64` is `3.5`), and in a generic body instantiated with a float.
#[test]
fn whole_number_literals_fit_float_types() {
    let src = r#"
K: f32 : 3
X :: K / 2
Y: f64 : 7 / 2
A: f32 : (1 + 2) * 3 / 4
Q: f128 : -12
V2 :: struct($T: type = f32) { x: T, y: T }
extend V2($T) {
    one :: fn() -> Self = .{ x = 1, y = 1 }
}
main :: fn() -> i64 {
    a: f32 = 3
    b: f64 = -7
    w: f64 = 1 / 2
    h: f16 = 2048
    assert(a == 3.0f && b == -7.0 && w == 0.5 && h.to(f32) == 2048.0f)
    assert(K == 3.0f && X == 1.5f && Y == 3.5 && A == 2.25f && Q == -12.0.to(f128))
    o := V2.one()
    i := V2(i32).one()
    assert(o.x == 1.0f && i.y == 1)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn float_parse_and_prefix_work() {
    let src = r#"
main :: fn() -> i64 {
    a := match f64.parse("3.5") { .ok(v) => v, .err(_) => return 0 }
    assert(a == 3.5)
    b := match f64.parse("-1.25e2") { .ok(v) => v, .err(_) => return 0 }
    assert(b == -125.0)
    c := match f64.parse("2.5e-1") { .ok(v) => v, .err(_) => return 0 }
    assert(c == 0.25)
    h := match f64.parse("0x1.8p+1", notation = .hex) { .ok(v) => v, .err(_) => return 0 }
    assert(h == 3.0)
    h2 := match f64.parse("0x1.8p+1", notation = .any) { .ok(v) => v, .err(_) => return 0 }
    assert(h2 == 3.0)
    f := match f32.parse("2.5") { .ok(v) => v, .err(_) => return 0 }
    assert(f == 2.5f)
    h16 := match f16.parse("2.5") { .ok(v) => v, .err(_) => return 0 }
    assert(h16.to(f32) == 2.5f)
    bf := match bf16.parse("2.5") { .ok(v) => v, .err(_) => return 0 }
    assert(bf.to(f32) == 2.5f)
    q := match f128.parse("3.5") { .ok(v) => v, .err(_) => return 0 }
    assert(q == 3.5.to(f128))
    qExp := match f128.parse("1.5e2") { .ok(v) => v, .err(_) => return 0 }
    assert(qExp == 150.0.to(f128))
    inf := match f64.parse("inf") { .ok(v) => v, .err(_) => return 0 }
    assert(inf > 1.0e300)
    assert(f64.parse("") is .err(fe1) && fe1.kind == .empty && fe1.offset == 0)
    assert(f64.parse("1.5px") is .err(fe2) && fe2.kind == .trailingChars && fe2.offset == 3)

    p := match f64.parsePrefix("1.5px") { .ok(v) => v, .err(_) => return 0 }
    assert(p.value == 1.5)
    assert(p.rest == "px")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn int_format_intbuf_and_tostring_work() {
    let src = r#"
main :: fn() -> i64 {
    buf: [32]u8 = _
    s := match 42i32.format(out buf) { .ok(v) => v, .err(_) => return 0 }
    assert(s == "42")
    neg := match (-42i32).format(out buf) { .ok(v) => v, .err(_) => return 0 }
    assert(neg == "-42")
    hex := match 255u32.format(out buf, radix = 16, upper = true) { .ok(v) => v, .err(_) => return 0 }
    assert(hex == "FF")
    bin := match 10u8.format(out buf, radix = 2) { .ok(v) => v, .err(_) => return 0 }
    assert(bin == "1010")

    tiny: [1]u8 = _
    assert(42i32.format(out tiny) is .err(be) && be.needed == 2)

    ib := IntBuf.new()
    assert(ib.format(0u64) == "0")
    assert(ib.format(-128i8) == "-128")
    assert(ib.format(255u32, radix = 16) == "ff")
    assert(ib.format(35u32, radix = 36, upper = true) == "Z")

    owned := 42i32.toString()
    assert(owned.view() == "42")
    ownedHex := 255u32.toString(16, upper = true)
    assert(ownedHex.view() == "FF")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}
