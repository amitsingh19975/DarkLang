//! `std.core.math` on scalars and SIMD vectors, in the VM and every native path. Each program returns 0, or the
//! number of the check that failed (`assert` is not there in a release build).

use std::path::Path;
use std::process::Command;

const PROGRAM: &str = r#"near :: fn(a: f64, b: f64) -> bool = (a - b).abs() < 0.000001
near4 :: fn(a: f32x4, b: f32x4) -> bool = ((a - b).abs() .<= f32x4.splat(0.001)).all()

scalarsAndVectors :: fn() -> i64 {
    // scalars
    if !(near(2.0.pow(10.0), 1024.0)) { return 6 }
    if !(near(2.0.powi(-2), 0.25)) { return 7 }
    if !(near(27.0.cbrt(), 3.0)) { return 8 }
    if !(near(4.0.rsqrt(), 0.5)) { return 9 }
    if !(near(1.0.exp(), f64.E)) { return 10 }
    if !(near(3.0.exp2(), 8.0)) { return 11 }
    if !(near(2.0.exp10(), 100.0)) { return 12 }
    if !(near(0.5.expm1().log1p(), 0.5)) { return 13 }
    if !(near(f64.E.ln(), 1.0)) { return 14 }
    if !(near(8.0.log2(), 3.0)) { return 15 }
    if !(near(1000.0.log10(), 3.0)) { return 16 }
    if !(near(81.0.log(3.0), 4.0)) { return 17 }
    if !(near(f64.FRAC_PI_2.sin(), 1.0)) { return 18 }
    if !(near(f64.PI.cos(), -1.0)) { return 19 }
    if !(near(f64.FRAC_PI_4.tan(), 1.0)) { return 20 }
    if !(near(0.5.sin().asin(), 0.5)) { return 21 }
    if !(near(0.5.cos().acos(), 0.5)) { return 22 }
    if !(near(0.5.tan().atan(), 0.5)) { return 23 }
    if !(near(1.0.atan2(1.0), f64.FRAC_PI_4)) { return 24 }
    if !(near(0.5.sinh().asinh(), 0.5)) { return 25 }
    if !(near(1.5.cosh().acosh(), 1.5)) { return 26 }
    if !(near(0.5.tanh().atanh(), 0.5)) { return 27 }
    if !(near(0.5.erf() + 0.5.erfc(), 1.0)) { return 28 }
    if !(near(180.0.toRadians(), f64.PI)) { return 29 }
    if !(near(f64.TAU.toDegrees(), 360.0)) { return 30 }
    if !(2.5.roundEven() == 2.0) { return 31 }
    if !(4.0.recip() == 0.25) { return 32 }
    if !(2.0.lerp(4.0, 0.5) == 3.0) { return 33 }
    if !(3.0.hypot(4.0) == 5.0) { return 34 }
    if !(0.0.hypot(0.0) == 0.0) { return 35 }
    if !(near((3.0e300).hypot(4.0e300) / 1.0e300, 5.0)) { return 36 }
    if !(f64.INFINITY.hypot(f64.NAN) == f64.INFINITY) { return 37 }
    if !((-3.5).signum() == -1.0 && 3.5.signum() == 1.0) { return 38 }
    if !((-0.0).isSignNegative() && !0.0.isSignNegative()) { return 39 }
    if !(f64.NAN.isNan() && !1.0.isNan() && f64.NAN != f64.NAN) { return 40 }
    if !(f64.INFINITY.isInf() && (-f64.INFINITY).isInf() && !f64.MAX.isInf()) { return 41 }
    if !(f64.MAX.isFinite() && !f64.NAN.isFinite()) { return 42 }
    if !(f64.MIN_POSITIVE.isNormal() && !(f64.MIN_POSITIVE / 2.0).isNormal()) { return 43 }
    if !(f64.MIN == -f64.MAX && f64.MAX * 2.0 == f64.INFINITY) { return 44 }
    if !(1.0 + f64.EPSILON != 1.0 && 1.0 + f64.EPSILON / 2.0 == 1.0) { return 45 }
    if !(f64.NAN.minimum(1.0).isNan() && 1.0.maximum(f64.NAN).isNan()) { return 46 }
    if !(1.0.toBits() == 0x3ff0000000000000u64 && f64.fromBits(0x3ff0000000000000) == 1.0) { return 47 }
    if !(f64.MAX.toBits() == 0x7fefffffffffffffu64) { return 48 }
    if !(f32.MAX.toBits() == 0x7f7fffffu32 && f32.EPSILON.toBits() == 0x34000000u32) { return 49 }
    if !(f32.INFINITY.toBits() == 0x7f800000u32 && f32.NAN.toBits() == 0x7fc00000u32) { return 50 }
    if !(f32.PI.toBits() == 0x40490fdbu32) { return 51 }
    if !(f16.INFINITY.toBits() == 0x7c00u16 && f16.EPSILON.toBits() == 0x1400u16) { return 52 }

    // vectors
    a: f32x4 = f32x4.splat(2.0)
    if !(near4(a.pow(f32x4.splat(3.0)), f32x4.splat(8.0))) { return 56 }
    if !(near4(a.powi(2), f32x4.splat(4.0))) { return 57 }
    if !(near4(a.exp().ln(), a)) { return 58 }
    if !(near4(a.sin().asin(), f32x4.splat(1.1415927))) { return 59 }
    if !(near4(a.log2(), f32x4.splat(1.0))) { return 60 }
    if !(near4(a.exp10(), f32x4.splat(100.0))) { return 61 }
    if !(near4(f32x4.splat(3.0).hypot(f32x4.splat(4.0)), f32x4.splat(5.0))) { return 62 }
    if !(near4(f32x4.PI.toDegrees(), f32x4.splat(180.0))) { return 63 }
    if !(near4(a.lerp(f32x4.splat(4.0), f32x4.splat(0.5)), f32x4.splat(3.0))) { return 64 }
    if !(near4((-a).signum(), f32x4.splat(-1.0))) { return 65 }
    if !(near4(a.recip(), f32x4.splat(0.5))) { return 66 }
    if !(f32x4.NAN.isNan().all() && a.isNan().none()) { return 67 }
    if !(f32x4.INFINITY.isInf().all() && a.isFinite().all() && a.isNormal().all()) { return 68 }
    if !((-a).isSignNegative().all() && a.isSignNegative().none()) { return 69 }
    if !((a.toBits() .== u32x4.splat(0x40000000)).all()) { return 70 }
    if !((f32x4.fromBits(u32x4.splat(0x40000000)) .== a).all()) { return 71 }
    mixed := a.with(1, -9.0)
    if !(mixed.isSignNegative().any() && !mixed.isSignNegative().all()) { return 73 }

    // integers
    if !(12u32.gcd(18) == 6 && 0u32.gcd(0) == 0 && 7u32.gcd(0) == 7) { return 76 }
    if !((-12i32).gcd(18) == 6u32 && (-128i8).gcd(64) == 64u8) { return 77 }
    if !(4u32.lcm(6) == 12 && 0u32.lcm(5) == 0 && (-4i32).lcm(6) == 12u32) { return 78 }
    if !(0u32.isqrt() == 0 && 1u32.isqrt() == 1 && 17u32.isqrt() == 4 && 15u8.isqrt() == 3) { return 79 }
    if !(u64.MAX.isqrt() == 4294967295u64 && u8.MAX.isqrt() == 15u8 && i32.MAX.isqrt() == 46340i32) { return 80 }
    if !(80u32.ilog(3) == 3 && 81u32.ilog(3) == 4 && 1u32.ilog(2) == 0) { return 81 }
    if !(999u32.ilog10() == 2 && 1000i64.ilog10() == 3 && u8.MAX.ilog10() == 2) { return 82 }

    // integer vectors
    n := u32x4.splat(12).with(1, 17).with(2, 1000).with(3, 0)
    m := u32x4.splat(18)
    g := n.gcd(m)
    if !(g.get(0) == 6 && g.get(1) == 1 && g.get(2) == 2 && g.get(3) == 18) { return 88 }
    l := n.lcm(m)
    if !(l.get(0) == 36 && l.get(1) == 306 && l.get(2) == 9000 && l.get(3) == 0) { return 90 }
    r := n.isqrt()
    if !(r.get(0) == 3 && r.get(1) == 4 && r.get(2) == 31 && r.get(3) == 0) { return 92 }
    lg := n.with(3, 1).ilog10()
    if !(lg.get(0) == 1 && lg.get(1) == 1 && lg.get(2) == 3 && lg.get(3) == 0) { return 94 }
    s := i32x4.splat(-12).gcd(i32x4.splat(18))
    if !(s.get(0) == 6u32 && s.get(3) == 6u32) { return 96 }
    return 0
}

widths :: fn() -> i64 {
    h: f16 = 2.0
    if h.pow(3.0) != 8.0 || h.hypot(0.0) != 2.0 || h.log2() != 1.0 { return 1 }
    v := f16x8.splat(4.0)
    if !(v.log2() .== f16x8.splat(2.0)).all() || !(v.recip() .== f16x8.splat(0.25)).all() { return 2 }
    b: bf16 = 4.0
    if b.rsqrt() != 0.5 || !bf16.INFINITY.isInf() { return 3 }
    d := f64x2.splat(8.0)
    if !(d.cbrt() .== f64x2.splat(2.0)).all() || !(f64x2.MIN .< d).all() { return 4 }
    if 48usize.gcd(18) != 6 || (-48isize).gcd(18) != 6usize { return 5 }
    big: u128 = 340282366920938463463374607431768211455
    if big.isqrt() != 18446744073709551615u128 || big.ilog10() != 38 { return 6 }
    if big.gcd(5) != 5u128 || (-170141183460469231731687303715884105727i128).gcd(1) != 1u128 { return 7 }
    q := u8x16.splat(255)
    if !(q.isqrt() .== u8x16.splat(15)).all() || !(q.ilog(u8x16.splat(2)) .== u8x16.splat(7)).all() { return 8 }
    if !(q.lcm(u8x16.splat(5)) .== u8x16.splat(255)).all() { return 9 }
    return 0
}

// what a library function does with the awkward inputs, with values the compiler cannot see
@noinline
id :: fn(x: f64) -> f64 = x
@noinline
half :: fn(x: f16) -> f16 = x

edges :: fn() -> i64 {
    if id(2.0).pow(id(10.0)) != 1024.0 || id(-2.0).pow(id(2.0)) != 4.0 || id(0.0).pow(id(0.0)) != 1.0 { return 1 }
    if id(10.0).exp2() != 1024.0 || id(2.0).exp10() != 100.0 { return 2 }
    if id(0.00000000000000000001).asinh() == 0.0 { return 3 }
    if half(2.0).pow(half(3.0)) != 8.0 || half(3.0).exp2() != 8.0 { return 4 }
    if !id(-0.0).isSignNegative() || !(-0.0).isSignNegative() { return 5 }
    return 0
}

main :: fn() -> i64 {
    a := scalarsAndVectors()
    if a != 0 { return a }
    b := widths()
    if b != 0 { return 100 + b }
    c := edges()
    if c != 0 { return 200 + c }
    return 0
}
"#;

// (`f128` arithmetic doesn't link ahead of time yet, so this one runs in the VM and the JIT only)
const QUAD: &str = r#"quad :: fn() -> i64 {
    x: f128 = 0.1
    tenth: f64 = 0.1
    if x == tenth.to(f128) { return 1 }
    if f128.PI == f64.PI.to(f128) { return 2 }
    if f128.PI.toBits() != 0x4000921fb54442d18469898cc51701b8u128 { return 8 }
    if (f128.PI - f64.PI.to(f128)).abs() > 0.000000000000001 { return 3 }
    if f128.MAX.signum() != 1.0 || !f128.INFINITY.isInf() || !f128.NAN.isNan() { return 4 }
    one: f128 = 1.0
    if one + f128.EPSILON == one || one + f128.EPSILON / 2.0 != one { return 5 }
    if one.toBits() != 0x3fff0000000000000000000000000000u128 { return 6 }
    if (4.0 * one).sqrt() != 2.0 || (8.0 * one).log2() != 3.0 { return 7 }
    return 0
}

main :: fn() -> i64 = quad()
"#;

fn run(program: &Path, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{args:?}: {} {said}{}", out.status, String::from_utf8_lossy(&out.stderr));
    said
}

fn check(name: &str, source: &str, ahead_of_time: bool) {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(format!("{name}.dk"));
    std::fs::write(&file, source).unwrap();
    let file = file.to_str().unwrap();
    let dark = Path::new(env!("CARGO_BIN_EXE_dark"));
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager", "--release"] {
        let said = run(dark, &[file, "--lib-dir", lib, "--run", "main", mode]);
        let result = said.trim().rsplit(['(', ' ', '\n']).find(|s| !s.is_empty()).unwrap_or("");
        assert_eq!(result.trim_end_matches(')'), "0", "{name} {mode}: check {said}");
    }
    if ahead_of_time {
        let binary = dir.join(name);
        run(dark, &[file, "--lib-dir", lib, "--release", "-o", binary.to_str().unwrap()]);
        run(&binary, &[]);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn math_on_scalars_and_vectors() {
    check("math", PROGRAM, true);
}

#[test]
fn math_on_f128() {
    check("quad", QUAD, false);
}
