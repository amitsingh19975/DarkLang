use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn integer_and_float_arithmetic() {
    let r = run("func.func @run() -> i32 {
  %a = spirv.Constant 20 : i32
  %b = spirv.Constant 6 : i32
  %s = spirv.IAdd %a, %b : i32
  %m = spirv.IMul %s, %b : i32
  %d = spirv.SDiv %m, %a : i32
  %n = spirv.SNegate %d : i32
  %k = spirv.BitwiseAnd %a, %b : i32
  %r = spirv.ISub %k, %n : i32
  func.return %r : i32
}");
    // 26 * 6 / 20 = 7, so 4 - (-7)
    assert_eq!(r, Ok(Value::Int(11)));
    let r = run("func.func @run() -> f32 {
  %a = spirv.Constant 9.0 : f32
  %b = spirv.Constant 2.0 : f32
  %r = spirv.GL.Sqrt %a : f32
  %s = spirv.FMul %r, %b : f32
  func.return %s : f32
}");
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn compare_select_and_convert() {
    let r = run("func.func @run() -> f32 {
  %a = spirv.Constant 5 : i32
  %b = spirv.Constant 9 : i32
  %lt = spirv.SLessThan %a, %b : i32
  %x = spirv.ConvertSToF %a : i32 to f32
  %y = spirv.ConvertSToF %b : i32 to f32
  %r = spirv.Select %lt, %y, %x : i1, f32
  func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(9.0)));
    let r = run("func.func @run() -> f32 {
  %x = spirv.Constant 7.5 : f32
  %lo = spirv.Constant 0.0 : f32
  %hi = spirv.Constant 2.0 : f32
  %c = spirv.GL.FClamp %x, %lo, %hi : f32
  func.return %c : f32
}");
    assert_eq!(r, Ok(Value::Float(2.0)));
}

/// An `i32` result as the VM gives it back: the bits, not the sign.
fn i32v(x: i64) -> Result<Value, String> {
    Ok(Value::Int(x & 0xFFFF_FFFF))
}

fn int_of(body: &str) -> Result<Value, String> {
    run(&format!("func.func @run() -> i32 {{\n{body}\n}}"))
}

#[test]
fn smod_and_fmod_take_the_sign_of_the_divisor() {
    // -7 mod 3 is 2 (SRem would give -1); 7 mod -3 is -2; 6 mod 3 is 0
    for (a, b, want) in [(-7, 3, 2), (7, -3, -2), (6, 3, 0), (7, 3, 1), (-7, -3, -1)] {
        let r = int_of(&format!(" %a = spirv.Constant {a} : i32\n %b = spirv.Constant {b} : i32\n %r = spirv.SMod %a, %b : i32\n func.return %r : i32"));
        assert_eq!(r, i32v(want), "{a} mod {b}");
    }
    for (a, b, want) in [(-5.5, 2.0, 0.5), (5.5, -2.0, -0.5), (5.5, 2.0, 1.5)] {
        let r = run(&format!("func.func @run() -> f64 {{\n %a = spirv.Constant {a:?} : f64\n %b = spirv.Constant {b:?} : f64\n %r = spirv.FMod %a, %b : f64\n func.return %r : f64\n}}"));
        assert_eq!(r, Ok(Value::Float(want)), "{a} mod {b}");
    }
}

#[test]
fn float_classification() {
    let probe = |op: &str, x: &str| {
        int_of(&format!(" %z = spirv.Constant 0.0 : f32\n %o = spirv.Constant 1.0 : f32\n %x = {x}\n %t = spirv.{op} %x : f32\n %r = spirv.Select %t, %o, %z : i1, f32\n %i = spirv.ConvertFToS %r : f32 to i32\n func.return %i : i32"))
    };
    let nan = "spirv.FDiv %z, %z : f32";
    let inf = "spirv.FDiv %o, %z : f32";
    let one = "spirv.FAdd %o, %z : f32";
    let tiny = "spirv.Constant 0.0000000000000000000000000000000000000001 : f32";
    for (op, x, want) in [
        ("IsNan", nan, 1), ("IsNan", inf, 0), ("IsNan", one, 0),
        ("IsInf", inf, 1), ("IsInf", nan, 0), ("IsInf", one, 0),
        ("IsFinite", one, 1), ("IsFinite", inf, 0), ("IsFinite", nan, 0),
        ("IsNormal", one, 1), ("IsNormal", tiny, 0), ("IsNormal", inf, 0),
    ] {
        assert_eq!(probe(op, x), Ok(Value::Int(want)), "{op} {x}");
    }
    let r = int_of(" %z = spirv.Constant 0.0 : f32\n %n = spirv.FDiv %z, %z : f32\n %o = spirv.Constant 1.0 : f32\n %t = spirv.Unordered %n, %o : f32\n %u = spirv.Ordered %n, %o : f32\n %a = spirv.LogicalNot %u : i1\n %b = spirv.LogicalAnd %t, %a : i1\n %r = spirv.Select %b, %z, %o : i1, f32\n %i = spirv.ConvertFToS %r : f32 to i32\n func.return %i : i32");
    assert_eq!(r, Ok(Value::Int(0)));
}

#[test]
fn bit_counting_reversing_and_fields() {
    let one = |op: &str, x: i64| int_of(&format!(" %x = spirv.Constant {x} : i32\n %r = spirv.{op} %x : i32\n func.return %r : i32"));
    assert_eq!(one("BitCount", 0b1011_0110), Ok(Value::Int(5)));
    assert_eq!(one("BitReverse", 1), i32v(i64::from(i32::MIN)));
    assert_eq!(one("BitReverse", 0b110), i32v(0b011 << 29));
    // insert 0b101 at bit 4, three bits wide, into 0xFF
    let r = int_of(" %b = spirv.Constant 255 : i32\n %i = spirv.Constant 5 : i32\n %o = spirv.Constant 4 : i32\n %c = spirv.Constant 3 : i32\n %r = spirv.BitFieldInsert %b, %i, %o, %c : i32, i32, i32\n func.return %r : i32");
    assert_eq!(r, Ok(Value::Int(0b1101_1111)));
    // the field 0b110 at bit 1: unsigned 6, signed -2
    let field = |op: &str, count: i64| int_of(&format!(" %b = spirv.Constant 12 : i32\n %o = spirv.Constant 1 : i32\n %c = spirv.Constant {count} : i32\n %r = spirv.{op} %b, %o, %c : i32, i32, i32\n func.return %r : i32"));
    assert_eq!(field("BitFieldUExtract", 3), Ok(Value::Int(6)));
    assert_eq!(field("BitFieldSExtract", 3), i32v(-2));
    assert_eq!(field("BitFieldUExtract", 0), Ok(Value::Int(0)));
    // an offset and a count of another width
    let r = int_of(" %b = spirv.Constant 12 : i32\n %o = spirv.Constant 1 : i8\n %c = spirv.Constant 3 : i8\n %r = spirv.BitFieldUExtract %b, %o, %c : i32, i8, i8\n func.return %r : i32");
    assert_eq!(r, Ok(Value::Int(6)));
}

#[test]
fn carries_borrows_and_extended_products() {
    let pair = |op: &str, a: i64, b: i64, part: &str| {
        int_of(&format!(" %a = spirv.Constant {a} : i32\n %b = spirv.Constant {b} : i32\n %p = spirv.{op} %a, %b : !spirv.struct<(i32, i32)>\n %r = spirv.CompositeExtract %p[{part} : i32] : !spirv.struct<(i32, i32)>\n func.return %r : i32"))
    };
    // 0xFFFFFFFF + 2 wraps to 1 with a carry
    assert_eq!(pair("IAddCarry", -1, 2, "0"), Ok(Value::Int(1)));
    assert_eq!(pair("IAddCarry", -1, 2, "1"), Ok(Value::Int(1)));
    assert_eq!(pair("IAddCarry", 1, 2, "1"), Ok(Value::Int(0)));
    assert_eq!(pair("ISubBorrow", 1, 2, "0"), i32v(-1));
    assert_eq!(pair("ISubBorrow", 1, 2, "1"), Ok(Value::Int(1)));
    // 0x10000 * 0x10000 is 2^32: low 0, high 1; signed -2^16 * 2^16 is -2^32: high -1
    assert_eq!(pair("UMulExtended", 65536, 65536, "1"), Ok(Value::Int(1)));
    assert_eq!(pair("UMulExtended", 65536, 65536, "0"), Ok(Value::Int(0)));
    assert_eq!(pair("SMulExtended", -65536, 65536, "1"), i32v(-1));
}

fn float_of(body: &str) -> Result<Value, String> {
    run(&format!("func.func @run() -> f32 {{\n{body}\n}}"))
}

const V: &str = " %a = spirv.Constant 1.0 : f32\n %b = spirv.Constant 2.0 : f32\n %c = spirv.Constant 3.0 : f32\n %d = spirv.Constant 4.0 : f32\n";

#[test]
fn composites_are_built_taken_apart_and_changed() {
    let r = float_of(&format!("{V} %v = spirv.CompositeConstruct %a, %b, %c : (f32, f32, f32) -> vector<3xf32>\n %w = spirv.CompositeInsert %d, %v[1 : i32] : f32 into vector<3xf32>\n %x = spirv.CompositeExtract %w[1 : i32] : vector<3xf32>\n %y = spirv.CompositeExtract %w[2 : i32] : vector<3xf32>\n %r = spirv.FAdd %x, %y : f32\n func.return %r : f32"));
    assert_eq!(r, Ok(Value::Float(7.0)));
    // a nested struct and an array in it
    let r = float_of(&format!("{V} %arr = spirv.CompositeConstruct %a, %b : (f32, f32) -> !spirv.array<2 x f32>\n %s = spirv.CompositeConstruct %c, %arr : (f32, !spirv.array<2 x f32>) -> !spirv.struct<(f32, !spirv.array<2 x f32>)>\n %t = spirv.CompositeInsert %d, %s[1 : i32, 0 : i32] : f32 into !spirv.struct<(f32, !spirv.array<2 x f32>)>\n %x = spirv.CompositeExtract %t[1 : i32, 0 : i32] : !spirv.struct<(f32, !spirv.array<2 x f32>)>\n %y = spirv.CompositeExtract %t[1 : i32, 1 : i32] : !spirv.struct<(f32, !spirv.array<2 x f32>)>\n %z = spirv.CompositeExtract %t[0 : i32] : !spirv.struct<(f32, !spirv.array<2 x f32>)>\n %p = spirv.FMul %x, %y : f32\n %r = spirv.FAdd %p, %z : f32\n func.return %r : f32"));
    // 4 * 2 + 3
    assert_eq!(r, Ok(Value::Float(11.0)));
    // a vector built from a vector and a scalar
    let r = float_of(&format!("{V} %v = spirv.CompositeConstruct %a, %b : (f32, f32) -> vector<2xf32>\n %w = spirv.CompositeConstruct %v, %c, %d : (vector<2xf32>, f32, f32) -> vector<4xf32>\n %x = spirv.CompositeExtract %w[3 : i32] : vector<4xf32>\n func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(4.0)));
}

#[test]
fn vector_components_shuffles_and_products() {
    let make = format!("{V} %v = spirv.CompositeConstruct %a, %b, %c, %d : (f32, f32, f32, f32) -> vector<4xf32>\n");
    let i = " %i = spirv.Constant 2 : i32\n";
    let r = float_of(&format!("{make}{i} %x = spirv.VectorExtractDynamic %v[%i] : vector<4xf32>, i32\n func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(3.0)));
    let r = float_of(&format!("{make}{i} %w = spirv.VectorInsertDynamic %a, %v[%i] : vector<4xf32>, i32\n %x = spirv.CompositeExtract %w[2 : i32] : vector<4xf32>\n func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(1.0)));
    // (v[3], v[0]) from the two halves of the same vector
    let r = float_of(&format!("{make} %s = spirv.VectorShuffle [3 : i32, 4 : i32] %v, %v : vector<4xf32>, vector<4xf32> -> vector<2xf32>\n %x = spirv.CompositeExtract %s[0 : i32] : vector<2xf32>\n %y = spirv.CompositeExtract %s[1 : i32] : vector<2xf32>\n %r = spirv.FSub %x, %y : f32\n func.return %r : f32"));
    assert_eq!(r, Ok(Value::Float(3.0)));
    let r = float_of(&format!("{make} %p = spirv.Dot %v, %v : vector<4xf32> -> f32\n func.return %p : f32"));
    assert_eq!(r, Ok(Value::Float(30.0)));
    let r = float_of(&format!("{make} %w = spirv.VectorTimesScalar %v, %b : (vector<4xf32>, f32) -> vector<4xf32>\n %x = spirv.CompositeExtract %w[3 : i32] : vector<4xf32>\n func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(8.0)));
}

#[test]
fn matrices() {
    // m = columns (1, 2) and (3, 4):  | 1 3 |
    //                                 | 2 4 |
    let m = format!("{V} %c0 = spirv.CompositeConstruct %a, %b : (f32, f32) -> vector<2xf32>\n %c1 = spirv.CompositeConstruct %c, %d : (f32, f32) -> vector<2xf32>\n %m = spirv.CompositeConstruct %c0, %c1 : (vector<2xf32>, vector<2xf32>) -> !spirv.matrix<2 x vector<2xf32>>\n");
    let ty = "!spirv.matrix<2 x vector<2xf32>>";
    let at = |name: &str, col: i32, row: i32| format!(" %col = spirv.CompositeExtract %{name}[{col} : i32] : {ty}\n %e = spirv.CompositeExtract %col[{row} : i32] : vector<2xf32>\n func.return %e : f32");
    // m * (1, 1) = (4, 6)
    let r = float_of(&format!("{m} %v = spirv.CompositeConstruct %a, %a : (f32, f32) -> vector<2xf32>\n %r = spirv.MatrixTimesVector %m, %v : {ty}, vector<2xf32> -> vector<2xf32>\n %e = spirv.CompositeExtract %r[1 : i32] : vector<2xf32>\n func.return %e : f32"));
    assert_eq!(r, Ok(Value::Float(6.0)));
    // (1, 1) * m = (3, 7)
    let r = float_of(&format!("{m} %v = spirv.CompositeConstruct %a, %a : (f32, f32) -> vector<2xf32>\n %r = spirv.VectorTimesMatrix %v, %m : vector<2xf32>, {ty} -> vector<2xf32>\n %e = spirv.CompositeExtract %r[1 : i32] : vector<2xf32>\n func.return %e : f32"));
    assert_eq!(r, Ok(Value::Float(7.0)));
    // the transpose has the columns (1, 3) and (2, 4)
    let r = float_of(&format!("{m} %t = spirv.Transpose %m : {ty} -> {ty}\n{}", at("t", 0, 1)));
    assert_eq!(r, Ok(Value::Float(3.0)));
    // m * m: the first column is m * (1, 2) = (7, 10)
    let r = float_of(&format!("{m} %p = spirv.MatrixTimesMatrix %m, %m : {ty}, {ty} -> {ty}\n{}", at("p", 0, 1)));
    assert_eq!(r, Ok(Value::Float(10.0)));
    let r = float_of(&format!("{m} %p = spirv.MatrixTimesScalar %m, %b : {ty}, f32\n{}", at("p", 1, 1)));
    assert_eq!(r, Ok(Value::Float(8.0)));
    // the outer product of (1, 2) and (3, 4): column 1 is (1, 2) * 4
    let r = float_of(&format!("{m} %p = spirv.OuterProduct %c0, %c1 : vector<2xf32>, vector<2xf32> -> {ty}\n{}", at("p", 1, 1)));
    assert_eq!(r, Ok(Value::Float(8.0)));
}

#[test]
fn an_over_wide_shift_and_an_undefined_value_do_not_stop_the_program() {
    // the result is undefined by the specification; the program goes on
    let r = int_of(" %a = spirv.Constant 1 : i32\n %n = spirv.Constant 40 : i32\n %s = spirv.ShiftLeftLogical %a, %n : i32\n %u = spirv.Undef : i32\n %z = spirv.Constant 7 : i32\n func.return %z : i32");
    assert_eq!(r, i32v(7));
    // the result of the limit: zero, and the sign for the arithmetic right shift
    let shift = |op: &str, x: i64, n: i64| int_of(&format!(" %a = spirv.Constant {x} : i32\n %n = spirv.Constant {n} : i32\n %s = spirv.{op} %a, %n : i32\n func.return %s : i32"));
    assert_eq!(shift("ShiftLeftLogical", 1, 40), i32v(0));
    assert_eq!(shift("ShiftRightLogical", -1, 32), i32v(0));
    assert_eq!(shift("ShiftRightArithmetic", -8, 40), i32v(-1));
    assert_eq!(shift("ShiftRightArithmetic", 8, 40), i32v(0));
    assert_eq!(shift("ShiftLeftLogical", 3, 4), i32v(48));
    assert_eq!(shift("ShiftRightArithmetic", -8, 1), i32v(-4));
}
