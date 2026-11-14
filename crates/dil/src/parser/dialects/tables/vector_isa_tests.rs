use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn arm_dot_products() {
    let r = run("func.func @run() -> i32 {
  %c = arith.constant 2 : i8
  %d = arith.constant 3 : i8
  %z = arith.constant 1 : i32
  %acc = vector.splat %z : vector<4xi32>
  %a = vector.splat %c : vector<16xi8>
  %b = vector.splat %d : vector<16xi8>
  %r = arm_neon.intr.sdot %acc, %a, %b : vector<16xi8>, vector<16xi8> to vector<4xi32>
  %i = arith.constant 2 : index
  %x = vector.extractelement %r[%i] : vector<4xi32>
  func.return %x : i32
}");
    // 1 + 4 * (2 * 3)
    assert_eq!(r, Ok(Value::Int(25)));
}

#[test]
fn arm_matrix_multiply_and_widening_multiply() {
    let r = run("func.func @run() -> i32 {
  %c = arith.constant 2 : i8
  %d = arith.constant -3 : i8
  %z = arith.constant 0 : i32
  %acc = vector.splat %z : vector<4xi32>
  %a = vector.splat %c : vector<16xi8>
  %b = vector.splat %d : vector<16xi8>
  %r = arm_neon.intr.smmla %acc, %a, %b : vector<16xi8> to vector<4xi32>
  %i = arith.constant 3 : index
  %x = vector.extractelement %r[%i] : vector<4xi32>
  func.return %x : i32
}");
    // 8 products of 2 * -3
    assert_eq!(r.map(|v| v.int().unwrap() as i32), Ok(-48));
}

#[test]
fn x86_rsqrt_dot_and_compress() {
    let r = run("func.func @run() -> f32 {
  %four = arith.constant 4.0 : f32
  %v = vector.splat %four : vector<8xf32>
  %r = x86.avx.rsqrt %v : vector<8xf32>
  %i = arith.constant 1 : index
  %x = vector.extractelement %r[%i] : vector<8xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(0.5)));
    let r = run("func.func @run() -> f32 {
  %two = arith.constant 2.0 : f32
  %three = arith.constant 3.0 : f32
  %a = vector.splat %two : vector<8xf32>
  %b = vector.splat %three : vector<8xf32>
  %d = x86.avx.intr.dot %a, %b : vector<8xf32>
  %i = arith.constant 5 : index
  %x = vector.extractelement %d[%i] : vector<8xf32>
  func.return %x : f32
}");
    // four products of 6 in each lane
    assert_eq!(r, Ok(Value::Float(24.0)));
    let r = run("func.func @run() -> i32 {
  %e1 = arith.constant 1 : i32
  %e2 = arith.constant 2 : i32
  %e3 = arith.constant 3 : i32
  %e4 = arith.constant 4 : i32
  %z = arith.constant 0 : i32
  %t = arith.constant 1 : i1
  %f = arith.constant 0 : i1
  %a = vector.from_elements %e1, %e2, %e3, %e4 : vector<4xi32>
  %k = vector.from_elements %t, %f, %t, %t : vector<4xi1>
  %src = vector.splat %z : vector<4xi32>
  %c = x86.avx512.mask.compress %k, %a, %src : vector<4xi32>, vector<4xi32>
  %i = arith.constant 2 : index
  %x = vector.extractelement %c[%i] : vector<4xi32>
  func.return %x : i32
}");
    // [1, 3, 4, 0]
    assert_eq!(r, Ok(Value::Int(4)));
}
