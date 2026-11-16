use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

const PRELUDE: &str = "  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %f1 = arith.constant 1.0 : f32
  %f2 = arith.constant 2.0 : f32
  %f3 = arith.constant 3.0 : f32
";

#[test]
fn fill_and_copy() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x3xf32>
  %b = memref.alloca() : memref<2x3xf32>
  linalg.fill ins(%f3 : f32) outs(%a : memref<2x3xf32>)
  linalg.copy ins(%a : memref<2x3xf32>) outs(%b : memref<2x3xf32>)
  %x = memref.load %b[%c1, %c1] : memref<2x3xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn matmul_adds_into_the_output() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x2xf32>
  %b = memref.alloca() : memref<2x2xf32>
  %c = memref.alloca() : memref<2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x2xf32>)
  linalg.fill ins(%f3 : f32) outs(%b : memref<2x2xf32>)
  linalg.fill ins(%f1 : f32) outs(%c : memref<2x2xf32>)
  linalg.matmul ins(%a, %b : memref<2x2xf32>, memref<2x2xf32>) outs(%c : memref<2x2xf32>)
  %x = memref.load %c[%c0, %c1] : memref<2x2xf32>
  func.return %x : f32
}}"));
    // 1 + 2*3 + 2*3
    assert_eq!(r, Ok(Value::Float(13.0)));
}

#[test]
fn transpose_and_elementwise() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x3xf32>
  %t = memref.alloca() : memref<3x2xf32>
  %s = memref.alloca() : memref<3x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)
  memref.store %f3, %a[%c0, %c1] : memref<2x3xf32>
  linalg.transpose ins(%a : memref<2x3xf32>) outs(%t : memref<3x2xf32>) permutation = [1, 0]
  linalg.elementwise kind=#linalg.elementwise_kind<add> ins(%t, %t : memref<3x2xf32>, memref<3x2xf32>) outs(%s : memref<3x2xf32>)
  %x = memref.load %s[%c1, %c0] : memref<3x2xf32>
  func.return %x : f32
}}"));
    // t[1][0] = a[0][1] = 3, doubled
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn dot_reduces_to_a_scalar_buffer() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<4xf32>
  %b = memref.alloca() : memref<4xf32>
  %o = memref.alloca() : memref<f32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<4xf32>)
  linalg.fill ins(%f3 : f32) outs(%b : memref<4xf32>)
  memref.store %f1, %o[] : memref<f32>
  linalg.dot ins(%a, %b : memref<4xf32>, memref<4xf32>) outs(%o : memref<f32>)
  %x = memref.load %o[] : memref<f32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(25.0)));
}

#[test]
fn generic_elementwise_and_reduction() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<4xf32>
  %b = memref.alloca() : memref<4xf32>
  %s = memref.alloca() : memref<f32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<4xf32>)
  memref.store %f1, %a[%c1] : memref<4xf32>
  linalg.generic {{indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]}} ins(%a : memref<4xf32>) outs(%b : memref<4xf32>) {{
  ^bb0(%x: f32, %y: f32):
    %r = arith.addf %x, %x : f32
    linalg.yield %r : f32
  }}
  memref.store %f1, %s[] : memref<f32>
  linalg.generic {{indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> ()>], iterator_types = [\"reduction\"]}} ins(%b : memref<4xf32>) outs(%s : memref<f32>) {{
  ^bb0(%x: f32, %acc: f32):
    %r = arith.addf %x, %acc : f32
    linalg.yield %r : f32
  }}
  %v = memref.load %s[] : memref<f32>
  func.return %v : f32
}}"));
    // b = [4, 2, 4, 4], 1 + 14
    assert_eq!(r, Ok(Value::Float(15.0)));
}

#[test]
fn broadcast_repeats_along_the_added_dimension() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<3xf32>
  %b = memref.alloca() : memref<2x3xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<3xf32>)
  memref.store %f3, %a[%c1] : memref<3xf32>
  linalg.broadcast ins(%a : memref<3xf32>) outs(%b : memref<2x3xf32>) dimensions = [0]
  %x = memref.load %b[%c1, %c1] : memref<2x3xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn conv_and_pooling_with_strides() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x4x4x1xf32>
  %k = memref.alloca() : memref<2x2x1x1xf32>
  %o = memref.alloca() : memref<1x2x2x1xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x4x4x1xf32>)
  linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x1x1xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x1xf32>)
  linalg.conv_2d_nhwc_hwcf {{strides = dense<2> : tensor<2xi64>}} ins(%i, %k : memref<1x4x4x1xf32>, memref<2x2x1x1xf32>) outs(%o : memref<1x2x2x1xf32>)
  %x = memref.load %o[%c0, %c1, %c1, %c0] : memref<1x2x2x1xf32>
  func.return %x : f32
}}"));
    // 1 + 4 taps of 2 * 3
    assert_eq!(r, Ok(Value::Float(25.0)));
}

#[test]
fn max_pooling() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x2x2x1xf32>
  %w = memref.alloca() : memref<2x2xf32>
  %o = memref.alloca() : memref<1x1x1x1xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x2x2x1xf32>)
  memref.store %f3, %i[%c0, %c1, %c0, %c0] : memref<1x2x2x1xf32>
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x1x1xf32>)
  linalg.pooling_nhwc_max ins(%i, %w : memref<1x2x2x1xf32>, memref<2x2xf32>) outs(%o : memref<1x1x1x1xf32>)
  %x = memref.load %o[%c0, %c0, %c0, %c0] : memref<1x1x1x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn generic_with_a_strided_map() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<4xf32>
  %b = memref.alloca() : memref<2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<4xf32>)
  memref.store %f3, %a[%c1] : memref<4xf32>
  linalg.generic {{indexing_maps = [#affine.map<(d0) -> (d0 * 2 + 1)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]}} ins(%a : memref<4xf32>) outs(%b : memref<2xf32>) {{
  ^bb0(%x: f32, %y: f32):
    linalg.yield %x : f32
  }}
  %v = memref.load %b[%c0] : memref<2xf32>
  func.return %v : f32
}}"));
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn map_and_reduce() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x3xf32>
  %b = memref.alloca() : memref<2x3xf32>
  %s = memref.alloca() : memref<2xf32>
  %z = arith.constant 0.0 : f32
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)
  linalg.map ins(%a : memref<2x3xf32>) outs(%b : memref<2x3xf32>) (%x: f32) {{
    %y = arith.addf %x, %f1 : f32
    linalg.yield %y : f32
  }}
  linalg.fill ins(%z : f32) outs(%s : memref<2xf32>)
  linalg.reduce ins(%b : memref<2x3xf32>) outs(%s : memref<2xf32>) dimensions = [1] (%in: f32, %init: f32) {{
    %t = arith.addf %in, %init : f32
    linalg.yield %t : f32
  }}
  %v = memref.load %s[%c1] : memref<2xf32>
  func.return %v : f32
}}"));
    // each element is 3, summed over three
    assert_eq!(r, Ok(Value::Float(9.0)));
}

#[test]
fn conv_by_layout_and_depthwise() {
    // nchw / fchw, 1 channel in, 2 out; every tap 2 * 3
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x1x3x3xf32>
  %k = memref.alloca() : memref<2x1x2x2xf32>
  %o = memref.alloca() : memref<1x2x2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x1x3x3xf32>)
  linalg.fill ins(%f3 : f32) outs(%k : memref<2x1x2x2xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x2xf32>)
  linalg.conv_2d_nchw_fchw ins(%i, %k : memref<1x1x3x3xf32>, memref<2x1x2x2xf32>) outs(%o : memref<1x2x2x2xf32>)
  %x = memref.load %o[%c0, %c1, %c1, %c1] : memref<1x2x2x2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(25.0)));
    // depthwise with a multiplier: out[n, h, w, c, m]
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x3x3x2xf32>
  %k = memref.alloca() : memref<2x2x2x2xf32>
  %o = memref.alloca() : memref<1x2x2x2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x3x3x2xf32>)
  linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x2x2xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x2x2xf32>)
  linalg.depthwise_conv_2d_nhwc_hwcm ins(%i, %k : memref<1x3x3x2xf32>, memref<2x2x2x2xf32>) outs(%o : memref<1x2x2x2x2xf32>)
  %x = memref.load %o[%c0, %c1, %c0, %c1, %c1] : memref<1x2x2x2x2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(25.0)));
}

#[test]
fn conv_1d_and_3d_by_layout() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %c2 = arith.constant 2 : index
  %i = memref.alloca() : memref<1x4x1xf32>
  %k = memref.alloca() : memref<2x1x1xf32>
  %o = memref.alloca() : memref<1x3x1xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x4x1xf32>)
  linalg.fill ins(%f3 : f32) outs(%k : memref<2x1x1xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x3x1xf32>)
  linalg.conv_1d_nwc_wcf ins(%i, %k : memref<1x4x1xf32>, memref<2x1x1xf32>) outs(%o : memref<1x3x1xf32>)
  %x = memref.load %o[%c0, %c2, %c0] : memref<1x3x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(13.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x2x2x2x1xf32>
  %k = memref.alloca() : memref<2x2x2x1x1xf32>
  %o = memref.alloca() : memref<1x1x1x1x1xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x2x2x2x1xf32>)
  linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x2x1x1xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x1x1x1xf32>)
  linalg.conv_3d_ndhwc_dhwcf ins(%i, %k : memref<1x2x2x2x1xf32>, memref<2x2x2x1x1xf32>) outs(%o : memref<1x1x1x1x1xf32>)
  %x = memref.load %o[%c0, %c0, %c0, %c0, %c0] : memref<1x1x1x1x1xf32>
  func.return %x : f32
}}"));
    // 8 taps of 6, plus 1
    assert_eq!(r, Ok(Value::Float(49.0)));
}

#[test]
fn pooling_by_layout_and_unsigned() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %i = memref.alloca() : memref<1x1x4xf32>
  %w = memref.alloca() : memref<2xf32>
  %o = memref.alloca() : memref<1x1x2xf32>
  linalg.fill ins(%f2 : f32) outs(%i : memref<1x1x4xf32>)
  linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x2xf32>)
  linalg.pooling_ncw_sum {{strides = dense<2> : tensor<1xi64>}} ins(%i, %w : memref<1x1x4xf32>, memref<2xf32>) outs(%o : memref<1x1x2xf32>)
  %x = memref.load %o[%c0, %c0, %c1] : memref<1x1x2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(5.0)));
    let r = run("func.func @run() -> i32 {
  %c0 = arith.constant 0 : index
  %a = arith.constant 200 : i32
  %i = memref.alloca() : memref<1x2x1xi32>
  %w = memref.alloca() : memref<2xi32>
  %o = memref.alloca() : memref<1x1x1xi32>
  %z = arith.constant 0 : i32
  linalg.fill ins(%a : i32) outs(%i : memref<1x2x1xi32>)
  linalg.fill ins(%z : i32) outs(%o : memref<1x1x1xi32>)
  linalg.pooling_nwc_max_unsigned ins(%i, %w : memref<1x2x1xi32>, memref<2xi32>) outs(%o : memref<1x1x1xi32>)
  %x = memref.load %o[%c0, %c0, %c0] : memref<1x1x1xi32>
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(200)));
}

#[test]
fn batch_and_blocked_products() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x2x3xf32>
  %x = memref.alloca() : memref<2x3xf32>
  %y = memref.alloca() : memref<2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x2x3xf32>)
  linalg.fill ins(%f3 : f32) outs(%x : memref<2x3xf32>)
  linalg.fill ins(%f1 : f32) outs(%y : memref<2x2xf32>)
  linalg.batch_matvec ins(%a, %x : memref<2x2x3xf32>, memref<2x3xf32>) outs(%y : memref<2x2xf32>)
  %v = memref.load %y[%c1, %c1] : memref<2x2xf32>
  func.return %v : f32
}}"));
    assert_eq!(r, Ok(Value::Float(19.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x1x2x2xf32>
  %b = memref.alloca() : memref<2x1x2x2xf32>
  %c = memref.alloca() : memref<2x2x2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x1x2x2xf32>)
  linalg.fill ins(%f3 : f32) outs(%b : memref<2x1x2x2xf32>)
  linalg.fill ins(%f1 : f32) outs(%c : memref<2x2x2x2xf32>)
  linalg.mmt4d ins(%a, %b : memref<2x1x2x2xf32>, memref<2x1x2x2xf32>) outs(%c : memref<2x2x2x2xf32>)
  %v = memref.load %c[%c1, %c0, %c1, %c1] : memref<2x2x2x2xf32>
  func.return %v : f32
}}"));
    // 1 + 2 * (2 * 3)
    assert_eq!(r, Ok(Value::Float(13.0)));
}

#[test]
fn quantized_matmul_takes_the_zero_points_off() {
    let r = run("func.func @run() -> i32 {
  %c0 = arith.constant 0 : index
  %a8 = arith.constant 5 : i8
  %b8 = arith.constant 4 : i8
  %azp = arith.constant 3 : i32
  %bzp = arith.constant 1 : i32
  %z = arith.constant 0 : i32
  %a = memref.alloca() : memref<2x2xi8>
  %b = memref.alloca() : memref<2x2xi8>
  %c = memref.alloca() : memref<2x2xi32>
  linalg.fill ins(%a8 : i8) outs(%a : memref<2x2xi8>)
  linalg.fill ins(%b8 : i8) outs(%b : memref<2x2xi8>)
  linalg.fill ins(%z : i32) outs(%c : memref<2x2xi32>)
  linalg.quantized_matmul ins(%a, %b, %azp, %bzp : memref<2x2xi8>, memref<2x2xi8>, i32, i32) outs(%c : memref<2x2xi32>)
  %x = memref.load %c[%c0, %c0] : memref<2x2xi32>
  func.return %x : i32
}");
    // two terms of (5 - 3) * (4 - 1)
    assert_eq!(r, Ok(Value::Int(12)));
}

#[test]
fn contract_follows_its_maps() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x3xf32>
  %b = memref.alloca() : memref<3x2xf32>
  %c = memref.alloca() : memref<2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)
  linalg.fill ins(%f3 : f32) outs(%b : memref<3x2xf32>)
  linalg.fill ins(%f1 : f32) outs(%c : memref<2x2xf32>)
  linalg.contract indexing_maps = [#affine.map<(d0, d1, d2) -> (d0, d2)>, #affine.map<(d0, d1, d2) -> (d2, d1)>, #affine.map<(d0, d1, d2) -> (d0, d1)>] ins(%a, %b : memref<2x3xf32>, memref<3x2xf32>) outs(%c : memref<2x2xf32>)
  %x = memref.load %c[%c0, %c1] : memref<2x2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(19.0)));
}

#[test]
fn elementwise_kinds_with_one_two_and_three_inputs() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2xf32>
  %b = memref.alloca() : memref<2xf32>
  %c = memref.alloca() : memref<2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2xf32>)
  linalg.elementwise kind=#linalg.elementwise_kind<square> ins(%a : memref<2xf32>) outs(%b : memref<2xf32>)
  linalg.elementwise kind=#linalg.elementwise_kind<powf> ins(%b, %a : memref<2xf32>, memref<2xf32>) outs(%c : memref<2xf32>)
  %x = memref.load %c[%c1] : memref<2xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(16.0)));
}

#[test]
fn softmax_along_a_dimension() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = memref.alloca() : memref<2x2xf32>
  %b = memref.alloca() : memref<2x2xf32>
  linalg.fill ins(%f2 : f32) outs(%a : memref<2x2xf32>)
  memref.store %f3, %a[%c1, %c1] : memref<2x2xf32>
  linalg.softmax dimension(1) ins(%a : memref<2x2xf32>) outs(%b : memref<2x2xf32>)
  %x = memref.load %b[%c0, %c0] : memref<2x2xf32>
  %y = memref.load %b[%c1, %c1] : memref<2x2xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    // row 0 is uniform (0.5); row 1 is (e^-1, 1) / (1 + e^-1)
    let Ok(Value::Float(v)) = r else { panic!("{r:?}") };
    let e = (-1.0f64).exp();
    assert!((v - (0.5 + 1.0 / (1.0 + e))).abs() < 1e-5, "{v}");
}

#[test]
fn pack_and_unpack_on_tensors() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %src = tensor.splat %f2 : tensor<4x4xf32>
  %src2 = tensor.insert %f3 into %src[%c1, %c1] : tensor<4x4xf32>
  %d = tensor.empty() : tensor<2x2x2x2xf32>
  %p = linalg.pack %src2 inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %d : tensor<4x4xf32> -> tensor<2x2x2x2xf32>
  %u0 = tensor.empty() : tensor<4x4xf32>
  %u = linalg.unpack %p inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %u0 : tensor<2x2x2x2xf32> -> tensor<4x4xf32>
  %x = tensor.extract %p[%c0, %c0, %c1, %c1] : tensor<2x2x2x2xf32>
  %y = tensor.extract %u[%c1, %c1] : tensor<4x4xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn pack_and_unpack_on_buffers() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %src = memref.alloca() : memref<4x4xf32>
  linalg.fill ins(%f2 : f32) outs(%src : memref<4x4xf32>)
  memref.store %f3, %src[%c1, %c1] : memref<4x4xf32>
  %p = memref.alloca() : memref<2x2x2x2xf32>
  linalg.pack %src inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %p : memref<4x4xf32> -> memref<2x2x2x2xf32>
  %u = memref.alloca() : memref<4x4xf32>
  linalg.unpack %p inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %u : memref<2x2x2x2xf32> -> memref<4x4xf32>
  %x = memref.load %p[%c0, %c0, %c1, %c1] : memref<2x2x2x2xf32>
  %y = memref.load %u[%c1, %c1] : memref<4x4xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn ops_on_tensors_write_into_copies_of_their_outputs() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = tensor.splat %f2 : tensor<2x2xf32>
  %b = tensor.splat %f3 : tensor<2x2xf32>
  %e = tensor.empty() : tensor<2x2xf32>
  %z = linalg.fill ins(%f1 : f32) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
  %c = linalg.matmul ins(%a, %b : tensor<2x2xf32>, tensor<2x2xf32>) outs(%z : tensor<2x2xf32>) -> tensor<2x2xf32>
  %t0 = tensor.empty() : tensor<2x2xf32>
  %t = linalg.transpose ins(%c : tensor<2x2xf32>) outs(%t0 : tensor<2x2xf32>) permutation = [1, 0]
  %x = tensor.extract %c[%c0, %c1] : tensor<2x2xf32>
  %y = tensor.extract %t[%c1, %c0] : tensor<2x2xf32>
  %z0 = tensor.extract %z[%c0, %c0] : tensor<2x2xf32>
  %s = arith.addf %x, %y : f32
  %u = arith.addf %s, %z0 : f32
  func.return %u : f32
}}"));
    // 1 + 2*3 + 2*3 = 13 twice (the transpose reads it back), and the filled tensor is still all ones
    assert_eq!(r, Ok(Value::Float(27.0)));
}

#[test]
fn generic_map_and_reduce_on_tensors() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %a = tensor.splat %f2 : tensor<4xf32>
  %b = tensor.splat %f3 : tensor<4xf32>
  %e = tensor.empty() : tensor<4xf32>
  %m = linalg.map ins(%a, %b : tensor<4xf32>, tensor<4xf32>) outs(%e : tensor<4xf32>) (%p: f32, %q: f32) {{
    %y = arith.mulf %p, %q : f32
    linalg.yield %y : f32
  }}
  %x = tensor.extract %m[%c1] : tensor<4xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(6.0)));
}

/// MLIR's generator, written out the plain way: the `i32` arithmetic wraps.
fn rng(i: i32, j: i32, min: f64, max: f64, seed: i32) -> f64 {
    let rand1 = i.wrapping_add(seed).wrapping_mul(1_103_515_245).wrapping_add(12345);
    let rand2 = rand1.wrapping_add(j).wrapping_mul(1_103_515_245).wrapping_add(12345);
    min + f64::from(rand2) * ((max - min) * 2.3283064e-10)
}

#[test]
fn fill_rng_2d_is_a_linear_congruential_generator_per_element() {
    let r = run(&format!("func.func @run() -> f64 {{\n{PRELUDE}
  %min = arith.constant -1.0 : f64
  %max = arith.constant 3.0 : f64
  %seed = arith.constant 42 : i32
  %o = memref.alloca() : memref<3x4xf64>
  linalg.fill_rng_2d ins(%min, %max, %seed : f64, f64, i32) outs(%o : memref<3x4xf64>)
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %a = memref.load %o[%c0, %c0] : memref<3x4xf64>
  %b = memref.load %o[%c1, %c3] : memref<3x4xf64>
  %d = memref.load %o[%c2, %c1] : memref<3x4xf64>
  %s = arith.addf %a, %b : f64
  %t = arith.addf %s, %d : f64
  func.return %t : f64
}}"));
    let want = rng(0, 0, -1.0, 3.0, 42) + rng(1, 3, -1.0, 3.0, 42) + rng(2, 1, -1.0, 3.0, 42);
    let Ok(Value::Float(got)) = r else { panic!("{r:?}") };
    assert!((got - want).abs() < 1e-9, "{got} against {want}");
}

#[test]
fn fill_rng_2d_on_tensors_and_in_f32() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %min = arith.constant 0.0 : f64
  %max = arith.constant 1.0 : f64
  %seed = arith.constant 7 : i32
  %e = tensor.empty() : tensor<2x2xf32>
  %o = linalg.fill_rng_2d ins(%min, %max, %seed : f64, f64, i32) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
  %x = tensor.extract %o[%c1, %c0] : tensor<2x2xf32>
  func.return %x : f32
}}"));
    let want = rng(1, 0, 0.0, 1.0, 7) as f32;
    assert_eq!(r, Ok(Value::Float(f64::from(want))));
}

/// One Winograd tile of `fmr` (a 1 x 1 batch of one channel and one filter): the three transforms, the product of the transformed filter and input, and the
/// result against the plain correlation.
fn winograd(fmr: &str, m: usize, r: usize) {
    let alpha = m + r - 1;
    let g: Vec<f64> = (0..r * r).map(|k| (1 + k * 3 % 7) as f64).collect();
    let d: Vec<f64> = (0..alpha * alpha).map(|k| ((k * 7 + k / alpha * 3) % 11) as f64).collect();
    let mut store = String::new();
    for i in 0..r {
        for j in 0..r {
            store += &format!("  %gv{i}_{j} = arith.constant {:.1} : f64\n  %gi{i}_{j} = arith.constant {i} : index\n  %gj{i}_{j} = arith.constant {j} : index\n  memref.store %gv{i}_{j}, %g[%c0, %gi{i}_{j}, %gj{i}_{j}, %c0] : memref<1x{r}x{r}x1xf64>\n", g[i * r + j]);
        }
    }
    for i in 0..alpha {
        for j in 0..alpha {
            store += &format!("  %dv{i}_{j} = arith.constant {:.1} : f64\n  %di{i}_{j} = arith.constant {i} : index\n  %dj{i}_{j} = arith.constant {j} : index\n  memref.store %dv{i}_{j}, %d[%c0, %di{i}_{j}, %dj{i}_{j}, %c0] : memref<1x{alpha}x{alpha}x1xf64>\n", d[i * alpha + j]);
        }
    }
    let n = alpha as i64;
    let program = format!(
        "func.func @run() -> f64 {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cn = arith.constant {n} : index
  %cm = arith.constant {m} : index
  %zero = arith.constant 0.0 : f64
  %g = memref.alloca() : memref<1x{r}x{r}x1xf64>
  %d = memref.alloca() : memref<1x{alpha}x{alpha}x1xf64>
{store}  %u = memref.alloca() : memref<{alpha}x{alpha}x1x1xf64>
  %v = memref.alloca() : memref<{alpha}x{alpha}x1x1x1x1xf64>
  %p = memref.alloca() : memref<{alpha}x{alpha}x1x1x1x1xf64>
  %y = memref.alloca() : memref<1x{m}x{m}x1xf64>
  linalg.winograd_filter_transform fmr({fmr}) ins(%g : memref<1x{r}x{r}x1xf64>) outs(%u : memref<{alpha}x{alpha}x1x1xf64>)
  linalg.winograd_input_transform fmr({fmr}) ins(%d : memref<1x{alpha}x{alpha}x1xf64>) outs(%v : memref<{alpha}x{alpha}x1x1x1x1xf64>)
  scf.for %a = %c0 to %cn step %c1 {{
    scf.for %b = %c0 to %cn step %c1 {{
      %x = memref.load %u[%a, %b, %c0, %c0] : memref<{alpha}x{alpha}x1x1xf64>
      %w = memref.load %v[%a, %b, %c0, %c0, %c0, %c0] : memref<{alpha}x{alpha}x1x1x1x1xf64>
      %q = arith.mulf %x, %w : f64
      memref.store %q, %p[%a, %b, %c0, %c0, %c0, %c0] : memref<{alpha}x{alpha}x1x1x1x1xf64>
    }}
  }}
  linalg.fill ins(%zero : f64) outs(%y : memref<1x{m}x{m}x1xf64>)
  linalg.winograd_output_transform fmr({fmr}) ins(%p : memref<{alpha}x{alpha}x1x1x1x1xf64>) outs(%y : memref<1x{m}x{m}x1xf64>)
  %acc0 = arith.constant 0.0 : f64
  %total = scf.for %i = %c0 to %cm step %c1 iter_args(%t = %acc0) -> (f64) {{
    %row = scf.for %j = %c0 to %cm step %c1 iter_args(%s = %t) -> (f64) {{
      %e = memref.load %y[%c0, %i, %j, %c0] : memref<1x{m}x{m}x1xf64>
      %wi = arith.muli %i, %cm : index
      %wj = arith.addi %wi, %j : index
      %w1 = arith.addi %wj, %c1 : index
      %wf = arith.index_cast %w1 : index to i64
      %ff = arith.sitofp %wf : i64 to f64
      %pe = arith.mulf %e, %ff : f64
      %ns = arith.addf %s, %pe : f64
      scf.yield %ns : f64
    }}
    scf.yield %row : f64
  }}
  func.return %total : f64
}}"
    );
    let got = run(&program);
    let mut want = 0.0;
    for i in 0..m {
        for j in 0..m {
            let mut y = 0.0;
            for u in 0..r {
                for v in 0..r {
                    y += d[(i + u) * alpha + j + v] * g[u * r + v];
                }
            }
            want += y * (i * m + j + 1) as f64;
        }
    }
    let Ok(Value::Float(got)) = got else { panic!("{got:?}") };
    assert!((got - want).abs() < 1e-6 * want.abs().max(1.0), "{fmr}: {got} against {want}");
}

#[test]
fn winograd_f_2_3_is_the_convolution() {
    winograd("F_2_3", 2, 3);
}

#[test]
fn winograd_f_4_3_is_the_convolution() {
    winograd("F_4_3", 4, 3);
}

#[test]
fn winograd_f_2_5_is_the_convolution() {
    winograd("F_2_5", 2, 5);
}

#[test]
fn winograd_on_tensors() {
    let r = run(&format!("func.func @run() -> f32 {{\n{PRELUDE}
  %g = tensor.splat %f2 : tensor<1x3x3x1xf32>
  %e = tensor.empty() : tensor<4x4x1x1xf32>
  %u = linalg.winograd_filter_transform fmr(F_2_3) ins(%g : tensor<1x3x3x1xf32>) outs(%e : tensor<4x4x1x1xf32>) -> tensor<4x4x1x1xf32>
  %x = tensor.extract %u[%c0, %c0, %c0, %c0] : tensor<4x4x1x1xf32>
  %y = tensor.extract %u[%c1, %c1, %c0, %c0] : tensor<4x4x1x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    // G g G^T of a filter of twos: the corner is g00 (the sign of G cancels), the middle is the average of the signed sums
    // (row 1 of G is (1/2, -1/2, 1/2): 2 * (1/2 - 1/2 + 1/2) = 1 per column, then the same across: 1 * (1/2 - 1/2 + 1/2) * 3 ... computed below)
    let g = [[-1.0f64, 0., 0.], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [0., 0., 1.]];
    let u = |a: usize, b: usize| (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| g[a][i] * 2.0 * g[b][j]).sum::<f64>();
    assert_eq!(r, Ok(Value::Float(u(0, 0) + u(1, 1))));
}
