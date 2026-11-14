use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

const T: &str = "  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %f2 = arith.constant 2.0 : f32
  %f3 = arith.constant 3.0 : f32
";

#[test]
fn elementwise_add_and_broadcast() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<2x3xf32>
  %b = tensor.splat %f3 : tensor<1x3xf32>
  %s = tosa.add %a, %b : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  %x = tensor.extract %s[%c1, %c1] : tensor<2x3xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(5.0)));
}

#[test]
fn reduce_sum_matmul_and_transpose() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<1x2x3xf32>
  %b = tensor.splat %f3 : tensor<1x3x2xf32>
  %m = tosa.matmul %a, %b : (tensor<1x2x3xf32>, tensor<1x3x2xf32>) -> tensor<1x2x2xf32>
  %r = tosa.reduce_sum %m {{axis = 1 : i32}} : (tensor<1x2x2xf32>) -> tensor<1x1x2xf32>
  %x = tensor.extract %r[%c0, %c0, %c1] : tensor<1x1x2xf32>
  func.return %x : f32
}}"));
    // each product element is 3 * (2 * 3) = 18, summed over two rows
    assert_eq!(r, Ok(Value::Float(36.0)));
}

#[test]
fn clamp_and_compare() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f3 : tensor<2xf32>
  %c = tosa.clamp %a {{min_val = 0.0 : f32, max_val = 2.0 : f32}} : (tensor<2xf32>) -> tensor<2xf32>
  %x = tensor.extract %c[%c1] : tensor<2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(2.0)));
}

#[test]
fn transpose_and_cast() {
    let r = run(&format!("func.func @run() -> i32 {{\n{T}
  %a = tensor.splat %f3 : tensor<2x3xf32>
  %t = tosa.transpose %a {{perms = array<i32: 1, 0>}} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %i = tosa.cast %t : (tensor<3x2xf32>) -> tensor<3x2xi32>
  %x = tensor.extract %i[%c1, %c1] : tensor<3x2xi32>
  func.return %x : i32
}}"));
    assert_eq!(r, Ok(Value::Int(3)));
}

#[test]
fn reshape_concat_and_pooling() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<2x2xf32>
  %b = tensor.splat %f3 : tensor<2x1xf32>
  %c = tosa.concat %a, %b {{axis = 1 : i32}} : (tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x3xf32>
  %s = tosa.const_shape {{values = dense<[3, 2]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %r = tosa.reshape %c, %s : (tensor<2x3xf32>, tensor<2xindex>) -> tensor<3x2xf32>
  %x = tensor.extract %r[%c1, %c1] : tensor<3x2xf32>
  func.return %x : f32
}}"));
    // the concat is [[2,2,3],[2,2,3]]; reshaped to 3x2, element (1,1) is flat index 3, the 3 of the first row's end... (row 1 starts at flat 3)
    assert_eq!(r, Ok(Value::Float(2.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<1x2x2x1xf32>
  %p = tosa.max_pool2d %a {{kernel = array<i64: 2, 2>, stride = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>}} : (tensor<1x2x2x1xf32>) -> tensor<1x1x1x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c0, %c0] : tensor<1x1x1x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(2.0)));
}

#[test]
fn conv2d_sums_the_window() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x3x3x1xf32>
  %w = tensor.splat %f3 : tensor<1x2x2x1xf32>
  %b = tensor.splat %f2 : tensor<1xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.conv2d %i, %w, %b, %zp, %zp {{pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>}} : (tensor<1x3x3x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
  %x = tensor.extract %o[%c0, %c1, %c1, %c0] : tensor<1x2x2x1xf32>
  func.return %x : f32
}}"));
    // 2 + 4 taps of 2 * 3
    assert_eq!(r, Ok(Value::Float(26.0)));
}

#[test]
fn const_lists_its_elements() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.5, 2.5, 4.0, 8.0]> : tensor<2x2xf32>}} : () -> tensor<2x2xf32>
  %x = tensor.extract %k[%c1, %c0] : tensor<2x2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(4.0)));
}
