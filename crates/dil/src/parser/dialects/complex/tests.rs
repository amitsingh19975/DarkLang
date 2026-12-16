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

#[test]
fn complex_f128_and_poison_complex_and_multidim_vector() {
    let r = run("func.func @run() -> f64 {
  %a = complex.constant [3.0 : f128, 4.0 : f128] : complex<f128>
  %b = complex.constant [1.0 : f128, -2.0 : f128] : complex<f128>
  %s = complex.add %a, %b : complex<f128>
  %re = complex.re %s : complex<f128>
  %abs = complex.abs %a : complex<f128>
  %re64 = arith.truncf %re : f128 to f64
  %abs64 = arith.truncf %abs : f128 to f64
  %sum = arith.addf %re64, %abs64 : f64
  func.return %sum : f64
}");
    // re(4 + 2i) = 4.0, abs(3 + 4i) = 5.0 -> 9.0
    assert_eq!(r, Ok(Value::Float(9.0)));

    let p = run("func.func @run() -> f64 {
  %pc = ub.poison : complex<f64>
  %pv = ub.poison : vector<2x4xf64>
  %re = complex.re %pc : complex<f64>
  %e = vector.extract %pv[1, 3] : f64 from vector<2x4xf64>
  %s = arith.addf %re, %e : f64
  func.return %s : f64
}");
    assert_eq!(p, Ok(Value::Float(0.0)));
}
