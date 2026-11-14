use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn complex_arithmetic() {
    let r = run("func.func @run() -> f32 {
  %a = complex.constant [1.0 : f32, 2.0 : f32] : complex<f32>
  %b = complex.create %x, %y : complex<f32>
  func.return %x : f32
}");
    assert!(r.is_err());
    let r = run("func.func @run() -> f32 {
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %a = complex.create %one, %two : complex<f32>
  %b = complex.constant [3.0 : f32, 4.0 : f32] : complex<f32>
  %m = complex.mul %a, %b : complex<f32>
  %re = complex.re %m : complex<f32>
  func.return %re : f32
}");
    // (1+2i)(3+4i) = -5 + 10i
    assert_eq!(r, Ok(Value::Float(-5.0)));
}

#[test]
fn abs_and_eq() {
    let r = run("func.func @run() -> f64 {
  %a = complex.constant [3.0 : f64, 4.0 : f64] : complex<f64>
  %m = complex.abs %a : complex<f64>
  func.return %m : f64
}");
    assert_eq!(r, Ok(Value::Float(5.0)));
    let r = run("func.func @run() -> i1 {
  %a = complex.constant [3.0 : f64, 4.0 : f64] : complex<f64>
  %c = complex.conj %a : complex<f64>
  %e = complex.eq %a, %c : complex<f64>
  func.return %e : i1
}");
    assert_eq!(r, Ok(Value::Int(0)));
}

#[test]
fn complex_goes_through_memory() {
    let r = run("func.func @run() -> f32 {
  %m = memref.alloca() : memref<2xcomplex<f32>>
  %i = arith.constant 1 : index
  %a = complex.constant [1.5 : f32, 2.5 : f32] : complex<f32>
  memref.store %a, %m[%i] : memref<2xcomplex<f32>>
  %l = memref.load %m[%i] : memref<2xcomplex<f32>>
  %im = complex.im %l : complex<f32>
  func.return %im : f32
}");
    assert_eq!(r, Ok(Value::Float(2.5)));
}
