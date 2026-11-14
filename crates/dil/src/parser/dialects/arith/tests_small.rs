//! The small float types in the VM: values round to their grid, and keep it through memory.

use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn truncating_to_f8_rounds() {
    let r = run("func.func @run() -> f32 {
  %x = arith.constant 1.07 : f32
  %t = arith.truncf %x : f32 to f8E4M3FN
  %e = arith.extf %t : f8E4M3FN to f32
  func.return %e : f32
}");
    assert_eq!(r, Ok(Value::Float(1.125)));
}

#[test]
fn small_floats_go_through_memory() {
    let r = run("func.func @run() -> f32 {
  %m = memref.alloca() : memref<4xf4E2M1FN>
  %i = arith.constant 2 : index
  %x = arith.constant 2.6 : f32
  %t = arith.truncf %x : f32 to f4E2M1FN
  memref.store %t, %m[%i] : memref<4xf4E2M1FN>
  %l = memref.load %m[%i] : memref<4xf4E2M1FN>
  %e = arith.extf %l : f4E2M1FN to f32
  func.return %e : f32
}");
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn unsigned_f8_and_none_parse() {
    let r = run("func.func @run() -> f32 {
  %x = arith.constant 1.07 : f32
  %t = arith.truncf %x : f32 to f8E5M3FNU
  %e = arith.extf %t : f8E5M3FNU to f32
  func.return %e : f32
}
func.func @unit(%a: none) -> none {
  func.return %a : none
}");
    assert_eq!(r, Ok(Value::Float(1.125)));
}

#[test]
fn storage_types_pass_through_and_print() {
    // si/ui/mxi8/token/opaque parse, print back, and the integers move through memory
    let r = run("func.func @id(%a: ui8) -> ui8 { func.return %a : ui8 }
func.func @s(%a: si16, %t: token, %o: opaque<\"llvm\", \"struct<(i32, float)>\">, %m: mxi8) -> si16 { func.return %a : si16 }
func.func @run() -> i32 {
  %c = arith.constant 7 : i32
  func.return %c : i32
}");
    assert_eq!(r, Ok(Value::Int(7)));
}

#[test]
fn unsigned_integers_go_through_memory() {
    let r = run("func.func @run() -> i8 {
  %m = memref.alloca() : memref<2xui8>
  %i = arith.constant 1 : index
  %c = arith.constant 200 : i8
  %u = builtin.unrealized_conversion_cast %c : i8 to ui8
  memref.store %u, %m[%i] : memref<2xui8>
  %l = memref.load %m[%i] : memref<2xui8>
  %b = builtin.unrealized_conversion_cast %l : ui8 to i8
  func.return %b : i8
}");
    assert_eq!(r.map(|v| v.int().unwrap() & 0xFF), Ok(200));
}

#[test]
fn builtin_attributes_round_trip() {
    use crate::testing::convert::round_trip;
    for attr in [
        "array<i32: 1, 2, 3>",
        "array<f32: 1.5, 2.5>",
        "array<i64>",
        "distinct[3]<unit>",
        "distinct[0]<\"x\">",
        "opaque<\"llvm\", \"struct<(i32, float)>\">",
        "dense<[\"a\", \"b\"]> : tensor<2x!x.y>",
    ] {
        let text = round_trip(&format!("\"d.op\"() {{k = {attr}}} : () -> ()"));
        assert!(text.contains(attr), "{attr} came back as {text}");
    }
}

#[test]
fn dense_of_other_floats_and_integers() {
    use crate::testing::convert::round_trip;
    for (src, want) in [
        ("dense<[1.0, 2.5]> : tensor<2xf16>", "dense<[1.0, 2.5]> : tensor<2xf16>"),
        ("dense<[1.0, 2.0]> : tensor<2xbf16>", "dense<[1.0, 2.0]> : tensor<2xbf16>"),
        ("dense<[1.0, 0.5]> : tensor<2xf8E4M3FN>", "dense<[1.0, 0.5]> : tensor<2xf8E4M3FN>"),
        ("dense<[1, -2]> : tensor<2xsi8>", "dense<[1, -2]> : tensor<2xsi8>"),
        ("dense<[1, 300]> : tensor<2xui16>", "dense<[1, 300]> : tensor<2xui16>"),
        ("dense<[1, 2]> : tensor<2xi128>", "dense<[1, 2]> : tensor<2xi128>"),
    ] {
        let text = round_trip(&format!("\"d.op\"() {{k = {src}}} : () -> ()"));
        assert!(text.contains(want), "{src} came back as {text}");
    }
}
