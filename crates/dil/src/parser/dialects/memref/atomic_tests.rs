//! An atomic product (`memref.atomic_rmw muli` and `mulf`) has no `atomicrmw` in LLVM: it runs as a loop of `llvm.cmpxchg`.

use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn an_atomic_integer_product_returns_the_old_value_and_leaves_the_product() {
    let r = run("func.func @run() -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = memref.alloca() : memref<2xi64>
  %six = arith.constant 6 : i64
  %seven = arith.constant 7 : i64
  %zero = arith.constant 0 : i64
  memref.store %zero, %m[%c0] : memref<2xi64>
  memref.store %six, %m[%c1] : memref<2xi64>
  %old = memref.atomic_rmw muli %seven, %m[%c1] : (i64, memref<2xi64>) -> i64
  %now = memref.load %m[%c1] : memref<2xi64>
  %other = memref.load %m[%c0] : memref<2xi64>
  %s = arith.addi %old, %now : i64
  %t = arith.addi %s, %other : i64
  func.return %t : i64
}");
    // 6 (the old value) + 42 (the product); the element next to it is untouched
    assert_eq!(r, Ok(Value::Int(48)));
}

#[test]
fn an_atomic_float_product_goes_through_the_bits() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %m = memref.alloca() : memref<1xf32>
  %a = arith.constant 1.5 : f32
  %four = arith.constant 4.0 : f32
  memref.store %a, %m[%c0] : memref<1xf32>
  %old = memref.atomic_rmw mulf %four, %m[%c0] : (f32, memref<1xf32>) -> f32
  %now = memref.load %m[%c0] : memref<1xf32>
  %s = arith.addf %old, %now : f32
  func.return %s : f32
}");
    // 1.5 + 6.0
    assert_eq!(r, Ok(Value::Float(7.5)));
}

#[test]
fn a_product_of_32_bit_integers_wraps() {
    let r = run("func.func @run() -> i32 {
  %c0 = arith.constant 0 : index
  %m = memref.alloca() : memref<1xi32>
  %big = arith.constant 65536 : i32
  memref.store %big, %m[%c0] : memref<1xi32>
  %old = memref.atomic_rmw muli %big, %m[%c0] : (i32, memref<1xi32>) -> i32
  %now = memref.load %m[%c0] : memref<1xi32>
  %s = arith.addi %old, %now : i32
  func.return %s : i32
}");
    // 2^16 * 2^16 is 0 in 32 bits
    assert_eq!(r, Ok(Value::Int(65536)));
}
