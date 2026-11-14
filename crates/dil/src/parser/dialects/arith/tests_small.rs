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
