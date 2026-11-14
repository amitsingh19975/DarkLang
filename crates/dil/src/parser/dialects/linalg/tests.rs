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
