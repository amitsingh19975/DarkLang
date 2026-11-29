//! IEEE binary128 arithmetic for JIT code, for hosts whose compiler runtime lacks it.
//!
//! LLVM compiles `f128` arithmetic on most targets to calls of the compiler runtime (`__addtf3`, `__multf3`, `__lttf2`, ...). Apple's arm64 runtime has
//! none of them (its `long double` is a `double`), and an install may lack the runtime archive. These are the routines, so `f128` functions
//! run natively anywhere: a `f128` travels in a vector register on aarch64 and x86-64 (so the arguments here are `wide::u8x16`), and
//! each routine is MPFR at 113 bits of precision, which rounds to nearest-even like the hardware would; the result is packed back to binary128
//! (overflow to infinity and subnormals are handled when packing). `OrcJit::add_builtins` defines them when the archive does not have them.

// a vector type is how the C ABI of both targets passes a binary128, though rustc cannot tell that
#![allow(improper_ctypes_definitions)]

use dark_lang_dil::vm::boxed::{f128_from_bits, f128_to_bits};
use rug::{Float, Integer, float::Special};

/// A binary128 in the register the C ABI puts it in: `wide::u8x16` is a struct of one 128-bit vector (`uint8x16_t` on aarch64, `__m128i` on
/// x86-64), which both ABIs pass in a vector register, the same place `__float128` goes.
type Quad = wide::u8x16;

fn unpack(v: Quad) -> Float {
    f128_from_bits(u128::from_ne_bytes(v.to_array()))
}

fn pack(f: &Float) -> Quad {
    Quad::new(f128_to_bits(f).to_ne_bytes())
}

fn quad(f: Float) -> Quad {
    pack(&Float::with_val(113, f))
}

extern "C" fn add(a: Quad, b: Quad) -> Quad {
    quad(unpack(a) + unpack(b))
}
extern "C" fn sub(a: Quad, b: Quad) -> Quad {
    quad(unpack(a) - unpack(b))
}
extern "C" fn mul(a: Quad, b: Quad) -> Quad {
    quad(unpack(a) * unpack(b))
}
extern "C" fn div(a: Quad, b: Quad) -> Quad {
    quad(unpack(a) / unpack(b))
}

/// The comparison routines return an integer the caller tests against 0: for `lt`/`le` the answer is "true" when the result is below
/// (or at) 0, and an unordered pair must give the other side; so unordered is 1 for `eq`, `ne`, `lt`, `le` and -1 for `gt`, `ge`.
fn compare(a: Quad, b: Quad, unordered: i32) -> i32 {
    let (x, y) = (unpack(a), unpack(b));
    match x.partial_cmp(&y) {
        None => unordered,
        Some(std::cmp::Ordering::Less) => -1,
        Some(std::cmp::Ordering::Equal) => 0,
        Some(std::cmp::Ordering::Greater) => 1,
    }
}
extern "C" fn eq(a: Quad, b: Quad) -> i32 {
    compare(a, b, 1)
}
extern "C" fn lt(a: Quad, b: Quad) -> i32 {
    compare(a, b, 1)
}
extern "C" fn le(a: Quad, b: Quad) -> i32 {
    compare(a, b, 1)
}
extern "C" fn gt(a: Quad, b: Quad) -> i32 {
    compare(a, b, -1)
}
extern "C" fn ge(a: Quad, b: Quad) -> i32 {
    compare(a, b, -1)
}
extern "C" fn unord(a: Quad, b: Quad) -> i32 {
    (unpack(a).is_nan() || unpack(b).is_nan()) as i32
}

extern "C" fn extend_f32(x: f32) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn extend_f64(x: f64) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn trunc_f32(a: Quad) -> f32 {
    Float::with_val(24, unpack(a)).to_f32()
}
extern "C" fn trunc_f64(a: Quad) -> f64 {
    Float::with_val(53, unpack(a)).to_f64()
}
extern "C" fn from_i32(x: i32) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn from_i64(x: i64) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn from_u32(x: u32) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn from_u64(x: u64) -> Quad {
    quad(Float::with_val(113, x))
}
extern "C" fn from_i128(x: i128) -> Quad {
    quad(Float::with_val(113, Integer::from(x)))
}

/// A float as an integer, toward zero, clamped to `low..=high` (NaN is 0): what the compiler runtime does.
fn to_integer(a: Quad, low: Integer, high: Integer) -> Integer {
    to_integer_of(&unpack(a), low, high)
}

fn to_integer_of(x: &Float, low: Integer, high: Integer) -> Integer {
    if x.is_nan() {
        return Integer::new();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { low } else { high };
    }
    let n = x
        .to_integer_round(rug::float::Round::Zero)
        .map(|(i, _)| i)
        .unwrap_or_default();
    if n < low {
        low
    } else if n > high {
        high
    } else {
        n
    }
}
extern "C" fn to_i32(a: Quad) -> i32 {
    to_integer(a, Integer::from(i32::MIN), Integer::from(i32::MAX))
        .to_i32()
        .unwrap_or(0)
}
extern "C" fn to_i64(a: Quad) -> i64 {
    to_integer(a, Integer::from(i64::MIN), Integer::from(i64::MAX))
        .to_i64()
        .unwrap_or(0)
}
extern "C" fn to_u32(a: Quad) -> u32 {
    to_integer(a, Integer::new(), Integer::from(u32::MAX))
        .to_u32()
        .unwrap_or(0)
}
extern "C" fn to_u64(a: Quad) -> u64 {
    to_integer(a, Integer::new(), Integer::from(u64::MAX))
        .to_u64()
        .unwrap_or(0)
}
extern "C" fn to_u128(a: Quad) -> u128 {
    to_integer(a, Integer::new(), Integer::from(u128::MAX))
        .to_u128()
        .unwrap_or(0)
}
extern "C" fn to_i128(a: Quad) -> i128 {
    to_integer(a, Integer::from(i128::MIN), Integer::from(i128::MAX))
        .to_i128()
        .unwrap_or(0)
}

/// `-0` and NaN are not special here: the sign bit is flipped by the compiler itself (`fneg`), so there is no routine for it.
pub(crate) fn routines() -> Vec<(String, usize)> {
    let _ = (Special::Nan, Float::new(1));
    let mut all: Vec<(String, usize)> = [
        ("__addtf3", add as *const () as usize),
        ("__subtf3", sub as *const () as usize),
        ("__multf3", mul as *const () as usize),
        ("__divtf3", div as *const () as usize),
        ("__eqtf2", eq as *const () as usize),
        ("__netf2", eq as *const () as usize),
        ("__lttf2", lt as *const () as usize),
        ("__letf2", le as *const () as usize),
        ("__gttf2", gt as *const () as usize),
        ("__getf2", ge as *const () as usize),
        ("__unordtf2", unord as *const () as usize),
        ("__extendsftf2", extend_f32 as *const () as usize),
        ("__extenddftf2", extend_f64 as *const () as usize),
        ("__trunctfsf2", trunc_f32 as *const () as usize),
        ("__trunctfdf2", trunc_f64 as *const () as usize),
        ("__floatsitf", from_i32 as *const () as usize),
        ("__floatditf", from_i64 as *const () as usize),
        ("__floatunsitf", from_u32 as *const () as usize),
        ("__floatunditf", from_u64 as *const () as usize),
        ("__floattitf", from_i128 as *const () as usize),
        ("__fixtfsi", to_i32 as *const () as usize),
        ("__fixtfdi", to_i64 as *const () as usize),
        ("__fixunstfsi", to_u32 as *const () as usize),
        ("__fixunstfdi", to_u64 as *const () as usize),
        ("__fixtfti", to_i128 as *const () as usize),
        ("__fixunstfti", to_u128 as *const () as usize),
    ]
    .into_iter()
    .map(|(n, a)| (n.to_owned(), a))
    .collect();
    all.extend(helpers());
    all
}

// ── the helpers of `dark_lang_dil::vm::emu`: emulated floats as the `i128` of their bits ────────────────────────────────────────────────────────

use dark_lang_dil::vm::{
    boxed::{f80_from_bits, f80_to_bits},
    emu::{BINARY, PREDICATES, TAGS, UNARY},
    memory::{wide_from_bytes, wide_to_bytes},
};

const F80: u8 = 0;
const PPC: u8 = 1;
const F128: u8 = 2;

fn precision<const E: u8>() -> u32 {
    match E {
        F80 => 64,
        PPC => 106,
        _ => 113,
    }
}

fn decode<const E: u8>(bits: u128) -> Float {
    match E {
        F80 => f80_from_bits(bits as u64, (bits >> 64) as u64),
        // the high double in the low half, the low double above it
        PPC => {
            Float::with_val(106, f64::from_bits(bits as u64)) + f64::from_bits((bits >> 64) as u64)
        }
        _ => f128_from_bits(bits),
    }
}

fn encode<const E: u8>(f: &Float) -> u128 {
    match E {
        F80 => {
            let (lo, hi) = f80_to_bits(&Float::with_val(64, f));
            lo as u128 | ((hi as u128) << 64)
        }
        PPC => {
            let value = Float::with_val(106, f);
            let high = value.to_f64();
            let low = Float::with_val(106, &value - high).to_f64();
            high.to_bits() as u128 | ((low.to_bits() as u128) << 64)
        }
        _ => f128_to_bits(&Float::with_val(113, f)),
    }
}

fn unary_op(name: &str, x: Float) -> Float {
    match name {
        "absf" => x.abs(),
        "acos" => x.acos(),
        "acosh" => x.acosh(),
        "asin" => x.asin(),
        "asinh" => x.asinh(),
        "atan" => x.atan(),
        "atanh" => x.atanh(),
        "cbrt" => x.cbrt(),
        "ceil" => x.ceil(),
        "cos" => x.cos(),
        "cosh" => x.cosh(),
        "erf" => x.erf(),
        "erfc" => x.erfc(),
        "exp" => x.exp(),
        "exp2" => x.exp2(),
        "expm1" => x.exp_m1(),
        "floor" => x.floor(),
        "log" => x.ln(),
        "log10" => x.log10(),
        "log1p" => x.ln_1p(),
        "log2" => x.log2(),
        "round" => x.round(),
        "roundeven" => x.round_even(),
        "rsqrt" => x.recip_sqrt(),
        "sin" => x.sin(),
        "sinh" => x.sinh(),
        "sqrt" => x.sqrt(),
        "tan" => x.tan(),
        "tanh" => x.tanh(),
        "trunc" => x.trunc(),
        "neg" => -x,
        _ => unreachable!("a name from `UNARY`"),
    }
}

fn binary_op(name: &str, x: Float, y: Float, p: u32) -> Float {
    use rug::ops::Pow;
    match name {
        "atan2" => x.atan2(&y),
        "copysign" => x.copysign(&y),
        "powf" => x.pow(&y),
        "add" => Float::with_val(p, x + y),
        "sub" => Float::with_val(p, x - y),
        "mul" => Float::with_val(p, x * y),
        "div" => Float::with_val(p, x / y),
        // C's `fmod`: the sign of the dividend
        "rem" => Float::with_val(p, x % y),
        // the IEEE `maximum`/`minimum` propagate a NaN; `maxnum`/`minnum` return the number
        "maximumf" => {
            if x.is_nan() || y.is_nan() {
                Float::with_val(p, Special::Nan)
            } else {
                x.max(&y)
            }
        }
        "minimumf" => {
            if x.is_nan() || y.is_nan() {
                Float::with_val(p, Special::Nan)
            } else {
                x.min(&y)
            }
        }
        "maxnumf" => x.max(&y),
        "minnumf" => x.min(&y),
        _ => unreachable!("a name from `BINARY`"),
    }
}

extern "C" fn h_unary<const E: u8, const O: usize>(a: u128) -> u128 {
    encode::<E>(&Float::with_val(
        precision::<E>(),
        unary_op(UNARY[O], decode::<E>(a)),
    ))
}
extern "C" fn h_binary<const E: u8, const O: usize>(a: u128, b: u128) -> u128 {
    encode::<E>(&binary_op(
        BINARY[O],
        decode::<E>(a),
        decode::<E>(b),
        precision::<E>(),
    ))
}
extern "C" fn h_predicate<const E: u8, const O: usize>(a: u128) -> i32 {
    let x = decode::<E>(a);
    (match PREDICATES[O] {
        "isnan" => x.is_nan(),
        "isinf" => x.is_infinite(),
        "isfinite" => x.is_finite(),
        _ => {
            // normal: finite, not zero, at least the smallest normal number of the type
            let smallest: i32 = match E {
                F80 | F128 | PPC => -16382,
                _ => unreachable!(),
            };
            x.is_normal() && x.get_exp().is_some_and(|e| e - 1 >= smallest)
        }
    }) as i32
}
extern "C" fn h_fma<const E: u8>(a: u128, b: u128, c: u128) -> u128 {
    encode::<E>(&Float::with_val(
        precision::<E>(),
        decode::<E>(a).mul_add(&decode::<E>(b), &decode::<E>(c)),
    ))
}
extern "C" fn h_fpowi<const E: u8>(a: u128, n: i64) -> u128 {
    use rug::ops::Pow;
    encode::<E>(&Float::with_val(
        precision::<E>(),
        decode::<E>(a).pow(&Float::with_val(64, n)),
    ))
}
/// `arith.cmpf` by its predicate's index: `false oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno true`.
extern "C" fn h_cmp<const E: u8>(a: u128, b: u128, predicate: i64) -> i32 {
    use std::cmp::Ordering::*;
    let order = decode::<E>(a).partial_cmp(&decode::<E>(b));
    let unordered = order.is_none();
    let when = |f: fn(std::cmp::Ordering) -> bool| order.is_some_and(f);
    (match predicate {
        0 => false,
        1 => when(|o| o == Equal),
        2 => when(|o| o == Greater),
        3 => when(|o| o != Less),
        4 => when(|o| o == Less),
        5 => when(|o| o != Greater),
        6 => when(|o| o != Equal),
        7 => !unordered,
        8 => unordered || order == Some(Equal),
        9 => unordered || order == Some(Greater),
        10 => unordered || order != Some(Less),
        11 => unordered || order == Some(Less),
        12 => unordered || order != Some(Greater),
        13 => unordered || order != Some(Equal),
        14 => unordered,
        _ => true,
    }) as i32
}
extern "C" fn h_from_f64<const E: u8>(x: f64) -> u128 {
    encode::<E>(&Float::with_val(precision::<E>(), x))
}
extern "C" fn h_to_f64<const E: u8>(a: u128) -> f64 {
    Float::with_val(53, decode::<E>(a)).to_f64()
}
extern "C" fn h_from_i64<const E: u8>(x: i64) -> u128 {
    encode::<E>(&Float::with_val(precision::<E>(), x))
}
extern "C" fn h_from_u64<const E: u8>(x: i64) -> u128 {
    encode::<E>(&Float::with_val(precision::<E>(), x as u64))
}
extern "C" fn h_to_i64<const E: u8>(a: u128) -> i64 {
    to_integer_of(
        &decode::<E>(a),
        Integer::from(i64::MIN),
        Integer::from(i64::MAX),
    )
    .to_i64()
    .unwrap_or(0)
}
extern "C" fn h_to_u64<const E: u8>(a: u128) -> i64 {
    to_integer_of(&decode::<E>(a), Integer::new(), Integer::from(u64::MAX))
        .to_u64()
        .unwrap_or(0) as i64
}
extern "C" fn h_from_wide<const E: u8>(words: *const u64, bits: i64, signed: i64) -> u128 {
    let count = (bits as usize).div_ceil(64);
    // SAFETY: the generated code stored an integer of `bits` bits there, laid out as LLVM lays it out (in the machine's byte order)
    let bytes = unsafe { std::slice::from_raw_parts(words as *const u8, count * 8) };
    let n = wide_from_bytes(bytes, bits as u32);
    let n = if signed != 0 && bits > 0 && n.get_bit(bits as u32 - 1) {
        n - (Integer::from(1) << bits as u32)
    } else {
        n
    };
    encode::<E>(&Float::with_val(precision::<E>(), n))
}
extern "C" fn h_to_wide<const E: u8>(a: u128, words: *mut u64, bits: i64, signed: i64) -> i32 {
    let (low, high) = if signed != 0 {
        (
            -(Integer::from(1) << (bits as u32 - 1)),
            (Integer::from(1) << (bits as u32 - 1)) - 1,
        )
    } else {
        (Integer::new(), (Integer::from(1) << bits as u32) - 1)
    };
    let n = to_integer_of(&decode::<E>(a), low, high);
    let count = (bits as usize).div_ceil(64);
    // laid out as LLVM lays out an integer of `bits` bits, which the generated code loads
    let Ok(bytes) = wide_to_bytes(&n.keep_bits(bits as u32), bits as u32, count * 8) else {
        return 1;
    };
    // SAFETY: the generated code reserved `count` words there
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words as *mut u8, bytes.len()) };
    0
}
/// Between two emulated kinds: the value, rounded to the target's precision.
extern "C" fn h_convert<const E: u8, const S: u8>(a: u128) -> u128 {
    encode::<E>(&Float::with_val(precision::<E>(), decode::<S>(a)))
}

macro_rules! pointers {
    ($f:ident, $e:literal, $($o:literal)*) => { vec![$($f::<$e, $o> as *const () as usize),*] };
}

/// Every helper of one kind: `(name, address)`.
fn family<const E: u8>(
    unary_ptrs: Vec<usize>,
    binary_ptrs: Vec<usize>,
    predicate_ptrs: Vec<usize>,
) -> Vec<(String, usize)> {
    let tag = TAGS[E as usize];
    let mut out = Vec::new();
    for (name, address) in UNARY.iter().zip(unary_ptrs) {
        out.push((format!("__dark_{tag}_{name}"), address));
    }
    for (name, address) in BINARY.iter().zip(binary_ptrs) {
        out.push((format!("__dark_{tag}_{name}"), address));
    }
    for (name, address) in PREDICATES.iter().zip(predicate_ptrs) {
        out.push((format!("__dark_{tag}_{name}"), address));
    }
    let named: [(&str, usize); 12] = [
        ("print", h_print::<E> as *const () as usize),
        ("fma", h_fma::<E> as *const () as usize),
        ("fpowi", h_fpowi::<E> as *const () as usize),
        ("cmp", h_cmp::<E> as *const () as usize),
        ("from_f64", h_from_f64::<E> as *const () as usize),
        ("to_f64", h_to_f64::<E> as *const () as usize),
        ("from_i64", h_from_i64::<E> as *const () as usize),
        ("from_u64", h_from_u64::<E> as *const () as usize),
        ("to_i64", h_to_i64::<E> as *const () as usize),
        ("to_u64", h_to_u64::<E> as *const () as usize),
        ("from_wide", h_from_wide::<E> as *const () as usize),
        ("to_wide", h_to_wide::<E> as *const () as usize),
    ];
    for (name, address) in named {
        out.push((format!("__dark_{tag}_{name}"), address));
    }
    out
}

// ── what MLIR's lowering of `vector.print` calls (its runner utilities): the output is the VM's, `( 1, 2, 3 )` and a newline ──────────────────────

extern "C" fn print_i64(x: i64) {
    print!("{x}");
}
extern "C" fn print_u64(x: u64) {
    print!("{x}");
}
extern "C" fn print_f32(x: f32) {
    print!("{x}");
}
extern "C" fn print_f64(x: f64) {
    print!("{x}");
}
extern "C" fn print_open() {
    print!("( ");
}
extern "C" fn print_close() {
    print!(" )");
}
extern "C" fn print_comma() {
    print!(", ");
}
extern "C" fn print_newline() {
    println!();
}
extern "C" fn print_i128(x: i128) {
    print!("{x}");
}
extern "C" fn print_wide(words: *const u64, bits: i64) {
    let count = (bits as usize).div_ceil(64);
    // SAFETY: the generated code stored an integer of `bits` bits there, laid out as LLVM lays it out (in the machine's byte order)
    let bytes = unsafe { std::slice::from_raw_parts(words as *const u8, count * 8) };
    let n = wide_from_bytes(bytes, bits as u32);
    let n = if bits > 0 && n.get_bit(bits as u32 - 1) {
        n - (Integer::from(1) << bits as u32)
    } else {
        n
    };
    print!("{n}");
}
extern "C" fn h_print<const E: u8>(a: u128) {
    print!("{}", decode::<E>(a));
}

fn helpers() -> Vec<(String, usize)> {
    assert_eq!(
        (UNARY.len(), BINARY.len(), PREDICATES.len()),
        (31, 12, 4),
        "the instance lists below follow the tables of `emu`"
    );
    macro_rules! kind {
        ($e:literal) => {
            family::<$e>(
                pointers!(h_unary, $e, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30),
                pointers!(h_binary, $e, 0 1 2 3 4 5 6 7 8 9 10 11),
                pointers!(h_predicate, $e, 0 1 2 3),
            )
        };
    }
    let mut all = Vec::new();
    all.extend(kind!(0));
    all.extend(kind!(1));
    all.extend(kind!(2));
    // between kinds
    let cross: [(&str, usize); 6] = [
        (
            "__dark_f80_from_ppc",
            h_convert::<F80, PPC> as *const () as usize,
        ),
        (
            "__dark_f80_from_f128",
            h_convert::<F80, F128> as *const () as usize,
        ),
        (
            "__dark_ppc_from_f80",
            h_convert::<PPC, F80> as *const () as usize,
        ),
        (
            "__dark_ppc_from_f128",
            h_convert::<PPC, F128> as *const () as usize,
        ),
        (
            "__dark_f128_from_f80",
            h_convert::<F128, F80> as *const () as usize,
        ),
        (
            "__dark_f128_from_ppc",
            h_convert::<F128, PPC> as *const () as usize,
        ),
    ];
    all.extend(cross.into_iter().map(|(n, a)| (n.to_owned(), a)));
    let printers: [(&str, usize); 10] = [
        ("printWide", print_wide as *const () as usize),
        ("printI128", print_i128 as *const () as usize),
        ("printI64", print_i64 as *const () as usize),
        ("printU64", print_u64 as *const () as usize),
        ("printF32", print_f32 as *const () as usize),
        ("printF64", print_f64 as *const () as usize),
        ("printOpen", print_open as *const () as usize),
        ("printClose", print_close as *const () as usize),
        ("printComma", print_comma as *const () as usize),
        ("printNewline", print_newline as *const () as usize),
    ];
    all.extend(printers.into_iter().map(|(n, a)| (n.to_owned(), a)));
    all.push(("memrefCopy".to_owned(), memref_copy as *const () as usize));
    all
}

/// An unranked memref as MLIR passes it: the rank and the address of the ranked descriptor (`allocated`, `aligned`, `offset`, `sizes[rank]`,
/// `strides[rank]`, all words).
#[repr(C)]
struct Unranked {
    rank: i64,
    descriptor: *const i64,
}

/// MLIR's `memrefCopy`, which `memref.copy` calls when the two memrefs are not both contiguous (MLIR's runner library has it; the JIT does not
/// load that library): the elements of `src` to the same places of `dst`, `elem` bytes each.
extern "C" fn memref_copy(elem: i64, src: *const Unranked, dst: *const Unranked) {
    // SAFETY: MLIR passes two valid unranked memrefs of the same rank and shape
    let (src, dst) = unsafe { (&*src, &*dst) };
    let rank = src.rank.max(0) as usize;
    let parts = |d: *const i64| -> (*mut u8, i64, &[i64], &[i64]) {
        // SAFETY: a ranked descriptor has 3 + 2 * rank words
        unsafe {
            let words = std::slice::from_raw_parts(d, 3 + 2 * rank);
            (words[1] as usize as *mut u8, words[2], &words[3..3 + rank], &words[3 + rank..])
        }
    };
    let (from, from_offset, sizes, from_strides) = parts(src.descriptor);
    let (to, to_offset, _, to_strides) = parts(dst.descriptor);
    if sizes.iter().any(|&n| n <= 0) {
        return;
    }
    let mut index = vec![0i64; rank];
    loop {
        let at = |offset: i64, strides: &[i64]| (offset + index.iter().zip(strides).map(|(i, s)| i * s).sum::<i64>()) * elem;
        // SAFETY: the index is inside the shape, so both places are elements of their buffers
        unsafe { std::ptr::copy(from.offset(at(from_offset, from_strides) as isize), to.offset(at(to_offset, to_strides) as isize), elem as usize) };
        // the next index, the last dimension fastest
        let mut d = rank;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            index[d] += 1;
            if index[d] < sizes[d] {
                break;
            }
            index[d] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(x: f64) -> Quad {
        quad(Float::with_val(113, x))
    }

    #[test]
    fn the_routines_compute_in_binary128() {
        assert_eq!(
            f128_to_bits(&unpack(add(q(1.5), q(2.25)))),
            f128_to_bits(&Float::with_val(113, 3.75))
        );
        // 1 + 2^-100 survives (an f64 would lose it)
        let tiny = div(q(1.0), q(2f64.powi(100)));
        let sum = add(q(1.0), tiny);
        assert_ne!(
            f128_to_bits(&unpack(sum)),
            f128_to_bits(&Float::with_val(113, 1))
        );
        assert_eq!(
            f128_to_bits(&unpack(sub(sum, q(1.0)))),
            f128_to_bits(&unpack(tiny))
        );
        assert_eq!(unpack(mul(q(3.0), q(-4.0))), -12);
        assert_eq!(
            unpack(div(q(1.0), q(0.0))),
            Float::with_val(113, Special::Infinity)
        );
    }

    #[test]
    fn comparisons_follow_the_compiler_runtime() {
        let nan = quad(Float::with_val(113, Special::Nan));
        assert!(
            lt(q(1.0), q(2.0)) < 0
                && le(q(2.0), q(2.0)) <= 0
                && gt(q(3.0), q(2.0)) > 0
                && ge(q(2.0), q(2.0)) >= 0
                && eq(q(2.0), q(2.0)) == 0
        );
        // unordered: `lt`, `le`, `eq` must not be true, and `gt`, `ge` must not be true
        assert!(
            lt(nan, q(1.0)) >= 0
                && le(nan, q(1.0)) > 0
                && eq(nan, nan) != 0
                && gt(nan, q(1.0)) <= 0
                && ge(nan, q(1.0)) < 0
        );
        assert_eq!(unord(nan, q(1.0)), 1);
        assert_eq!(unord(q(1.0), q(2.0)), 0);
    }

    #[test]
    fn conversions_round_and_clamp() {
        assert_eq!(trunc_f64(extend_f64(0.1)), 0.1);
        assert_eq!(to_i32(q(-3.99)), -3);
        assert_eq!(to_i32(q(1e30)), i32::MAX);
        assert_eq!(to_u64(q(-5.0)), 0);
        assert_eq!(unpack(from_i64(i64::MIN)), Float::with_val(113, i64::MIN));
    }
}
