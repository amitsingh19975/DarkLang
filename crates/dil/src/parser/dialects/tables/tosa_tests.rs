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

#[test]
fn slice_pad_tile_reverse_gather_argmax() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>}} : () -> tensor<4xf32>
  %st = tosa.const_shape {{values = dense<[1]> : tensor<1xindex>}} : () -> tensor<1xindex>
  %sz = tosa.const_shape {{values = dense<[2]> : tensor<1xindex>}} : () -> tensor<1xindex>
  %s = tosa.slice %k, %st, %sz : (tensor<4xf32>, tensor<1xindex>, tensor<1xindex>) -> tensor<2xf32>
  %t = tosa.tile %s {{multiples = array<i64: 2>}} : (tensor<2xf32>) -> tensor<4xf32>
  %r = tosa.reverse %t {{axis = 0 : i32}} : (tensor<4xf32>) -> tensor<4xf32>
  %x = tensor.extract %r[%c0] : tensor<4xf32>
  func.return %x : f32
}}"));
    // slice [2,3], tiled [2,3,2,3], reversed [3,2,3,2]
    assert_eq!(r, Ok(Value::Float(3.0)));
    let r = run(&format!("func.func @run() -> index {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 9.0, 3.0, 4.0, 2.0, 0.0]> : tensor<2x3xf32>}} : () -> tensor<2x3xf32>
  %a = tosa.argmax %k {{axis = 1 : i32}} : (tensor<2x3xf32>) -> tensor<2xindex>
  %x = tensor.extract %a[%c0] : tensor<2xindex>
  func.return %x : index
}}"));
    assert_eq!(r, Ok(Value::Int(1)));
}

#[test]
fn pad_fills_with_the_constant() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[5.0, 6.0]> : tensor<2xf32>}} : () -> tensor<2xf32>
  %p = tosa.const_shape {{values = dense<[1, 1]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %v = tosa.const {{values = dense<[7.0]> : tensor<1xf32>}} : () -> tensor<1xf32>
  %o = tosa.pad %k, %p, %v : (tensor<2xf32>, tensor<2xindex>, tensor<1xf32>) -> tensor<4xf32>
  %a = tensor.extract %o[%c0] : tensor<4xf32>
  %b = tensor.extract %o[%c1] : tensor<4xf32>
  %s = arith.addf %a, %b : f32
  func.return %s : f32
}}"));
    // [7, 5, 6, 7]
    assert_eq!(r, Ok(Value::Float(12.0)));
}

#[test]
fn conv_with_padding_and_conv3d() {
    // 3x3 input of 2, 2x2 kernel of 3, padding 1 on every side: the corner sees one input element
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x3x3x1xf32>
  %w = tensor.splat %f3 : tensor<1x2x2x1xf32>
  %b = tensor.splat %f2 : tensor<1xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.conv2d %i, %w, %b, %zp, %zp {{pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>}} : (tensor<1x3x3x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4x1xf32>
  %x = tensor.extract %o[%c0, %c0, %c0, %c0] : tensor<1x4x4x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(8.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x2x2x2x1xf32>
  %w = tensor.splat %f3 : tensor<1x2x2x2x1xf32>
  %b = tensor.splat %f2 : tensor<1xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.conv3d %i, %w, %b, %zp, %zp {{pad = array<i64: 0, 0, 0, 0, 0, 0>, stride = array<i64: 1, 1, 1>, dilation = array<i64: 1, 1, 1>}} : (tensor<1x2x2x2x1xf32>, tensor<1x2x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x1x1x1xf32>
  %x = tensor.extract %o[%c0, %c0, %c0, %c0, %c0] : tensor<1x1x1x1x1xf32>
  func.return %x : f32
}}"));
    // 2 + 8 taps of 6
    assert_eq!(r, Ok(Value::Float(50.0)));
}

#[test]
fn depthwise_and_transpose_conv() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x3x3x2xf32>
  %w = tensor.splat %f3 : tensor<2x2x2x2xf32>
  %f1 = arith.constant 1.0 : f32
  %b = tensor.splat %f1 : tensor<4xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.depthwise_conv2d %i, %w, %b, %zp, %zp {{pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>}} : (tensor<1x3x3x2xf32>, tensor<2x2x2x2xf32>, tensor<4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x4xf32>
  %x = tensor.extract %o[%c0, %c1, %c0, %c1] : tensor<1x2x2x4xf32>
  func.return %x : f32
}}"));
    // the bias 1 plus 4 taps of 2 * 3
    assert_eq!(r, Ok(Value::Float(25.0)));
    // one input element of 2 spreads the 2x2 kernel of 3: the output is 2x2, each element 6, plus the bias
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x1x1x1xf32>
  %w = tensor.splat %f3 : tensor<1x2x2x1xf32>
  %f1 = arith.constant 1.0 : f32
  %b = tensor.splat %f1 : tensor<1xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.transpose_conv2d %i, %w, %b, %zp, %zp {{out_pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>}} : (tensor<1x1x1x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
  %x = tensor.extract %o[%c0, %c1, %c1, %c0] : tensor<1x2x2x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(7.0)));
}

#[test]
fn resize_nearest_and_bilinear() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 3.0]> : tensor<1x1x2x1xf32>}} : () -> tensor<1x1x2x1xf32>
  %s = tosa.const_shape {{values = dense<[2, 1, 2, 1]> : tensor<4xindex>}} : () -> tensor<4xindex>
  %o = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %b = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %r = tosa.resize %k, %s, %o, %b {{mode = \"BILINEAR\"}} : (tensor<1x1x2x1xf32>, tensor<4xindex>, tensor<2xindex>, tensor<2xindex>) -> tensor<1x2x4x1xf32>
  %x = tensor.extract %r[%c0, %c0, %c1, %c0] : tensor<1x2x4x1xf32>
  func.return %x : f32
}}"));
    // the sample at x = 1 / 2 between 1 and 3
    assert_eq!(r, Ok(Value::Float(2.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 3.0]> : tensor<1x1x2x1xf32>}} : () -> tensor<1x1x2x1xf32>
  %s = tosa.const_shape {{values = dense<[1, 1, 2, 1]> : tensor<4xindex>}} : () -> tensor<4xindex>
  %o = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %b = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> tensor<2xindex>
  %r = tosa.resize %k, %s, %o, %b {{mode = \"NEAREST_NEIGHBOR\"}} : (tensor<1x1x2x1xf32>, tensor<4xindex>, tensor<2xindex>, tensor<2xindex>) -> tensor<1x1x4x1xf32>
  %x = tensor.extract %r[%c0, %c0, %c1, %c0] : tensor<1x1x4x1xf32>
  func.return %x : f32
}}"));
    // output x = 1 samples input 1 / 2 and rounds up to the second element
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn rescale_table_scatter_clz() {
    let r = run("func.func @run() -> i32 {
  %c0 = arith.constant 0 : index
  %x = arith.constant 100 : i8
  %i = tensor.splat %x : tensor<2xi8>
  %m0 = arith.constant 1073741824 : i32
  %m = tensor.splat %m0 : tensor<1xi32>
  %s0 = arith.constant 31 : i8
  %s = tensor.splat %s0 : tensor<1xi8>
  %z0 = arith.constant 0 : i8
  %z = tensor.splat %z0 : tensor<i8>
  %o = tosa.rescale %i, %m, %s, %z, %z {scale32 = true, rounding_mode = \"SINGLE_ROUND\", per_channel = false, input_unsigned = false, output_unsigned = false} : (tensor<2xi8>, tensor<1xi32>, tensor<1xi8>, tensor<i8>, tensor<i8>) -> tensor<2xi8>
  %y = tensor.extract %o[%c0] : tensor<2xi8>
  %w = arith.extsi %y : i8 to i32
  func.return %w : i32
}");
    // 100 * 2^30 >> 31 = 50
    assert_eq!(r, Ok(Value::Int(50)));
    let r = run("func.func @run() -> i8 {
  %c1 = arith.constant 1 : index
  %t = tosa.const {values = dense<[10, 20, 30]> : tensor<3xi8>} : () -> tensor<3xi8>
  %z = arith.constant 7 : i8
  %big = tensor.splat %z : tensor<256xi8>
  %in = tosa.const {values = dense<[-128, -127, 0]> : tensor<3xi8>} : () -> tensor<3xi8>
  %o = tosa.table %in, %big : (tensor<3xi8>, tensor<256xi8>) -> tensor<3xi8>
  %x = tensor.extract %o[%c1] : tensor<3xi8>
  func.return %x : i8
}");
    assert_eq!(r, Ok(Value::Int(7)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %v = tensor.splat %f2 : tensor<1x3x1xf32>
  %idx = tosa.const {{values = dense<[2]> : tensor<1x1xi32>}} : () -> tensor<1x1xi32>
  %in = tensor.splat %f3 : tensor<1x1x1xf32>
  %o = tosa.scatter %v, %idx, %in : (tensor<1x3x1xf32>, tensor<1x1xi32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  %c2 = arith.constant 2 : index
  %a = tensor.extract %o[%c0, %c2, %c0] : tensor<1x3x1xf32>
  %b = tensor.extract %o[%c0, %c0, %c0] : tensor<1x3x1xf32>
  %s = arith.addf %a, %b : f32
  func.return %s : f32
}}"));
    // the scattered 3 at position 2, the 2 left at position 0
    assert_eq!(r, Ok(Value::Float(5.0)));
    let r = run("func.func @run() -> i32 {
  %c0 = arith.constant 0 : index
  %k = tosa.const {values = dense<[1, 256]> : tensor<2xi32>} : () -> tensor<2xi32>
  %o = tosa.clz %k : (tensor<2xi32>) -> tensor<2xi32>
  %x = tensor.extract %o[%c0] : tensor<2xi32>
  func.return %x : i32
}");
    assert_eq!(r, Ok(Value::Int(31)));
}

#[test]
fn fft_of_a_constant_is_its_sum_at_zero() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %re = tensor.splat %f2 : tensor<1x2x2xf32>
  %im = tensor.splat %f3 : tensor<1x2x2xf32>
  %or, %oi = tosa.fft2d %re, %im {{inverse = false}} : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> (tensor<1x2x2xf32>, tensor<1x2x2xf32>)
  %a = tensor.extract %or[%c0, %c0, %c0] : tensor<1x2x2xf32>
  %b = tensor.extract %oi[%c0, %c0, %c0] : tensor<1x2x2xf32>
  %s = arith.addf %a, %b : f32
  func.return %s : f32
}}"));
    // 4 * (2 + 3i)
    assert_eq!(r, Ok(Value::Float(20.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %re = tensor.splat %f2 : tensor<1x2x2xf32>
  %or, %oi = tosa.rfft2d %re : (tensor<1x2x2xf32>) -> (tensor<1x2x2xf32>, tensor<1x2x2xf32>)
  %a = tensor.extract %or[%c0, %c0, %c1] : tensor<1x2x2xf32>
  func.return %a : f32
}}"));
    // the sum with the signs of the second frequency: 2 - 2 + 2 - 2
    assert!(matches!(r, Ok(Value::Float(v)) if v.abs() < 1e-4), "{r:?}");
}

#[test]
fn shapes_and_dim() {
    let r = run("func.func @run() -> index {
  %c0 = arith.constant 0 : index
  %a = tosa.const_shape {values = dense<[3, 8]> : tensor<2xindex>} : () -> tensor<2xindex>
  %b = tosa.const_shape {values = dense<[2, 2]> : tensor<2xindex>} : () -> tensor<2xindex>
  %s = tosa.add_shape %a, %b : (tensor<2xindex>, tensor<2xindex>) -> tensor<2xindex>
  %l = tosa.log2_floor_shape %s : (tensor<2xindex>) -> tensor<2xindex>
  %t = tensor.splat %c0 : tensor<2x5xindex>
  %d = tosa.dim %t {axis = 1 : i32} : (tensor<2x5xindex>) -> tensor<1xindex>
  %x = tensor.extract %s[%c0] : tensor<2xindex>
  %y = tensor.extract %l[%c0] : tensor<2xindex>
  %z = tensor.extract %d[%c0] : tensor<1xindex>
  %w = arith.addi %x, %y : index
  %r = arith.addi %w, %z : index
  func.return %r : index
}");
    // 5 + floor(log2 5) = 2, plus the size 5
    assert_eq!(r, Ok(Value::Int(12)));
}

#[test]
fn variables_persist_between_reads_and_writes() {
    let r = run(&format!("tosa.variable @v = dense<[1.0, 2.0]> : tensor<2xf32>
func.func @run() -> f32 {{\n{T}
  %a = tosa.variable_read @v : tensor<2xf32>
  %n = tensor.splat %f3 : tensor<2xf32>
  tosa.variable_write @v, %n : tensor<2xf32>
  %b = tosa.variable_read @v : tensor<2xf32>
  %x = tensor.extract %a[%c1] : tensor<2xf32>
  %y = tensor.extract %b[%c1] : tensor<2xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    // the first read before the write (2), the second after (3)
    assert_eq!(r, Ok(Value::Float(5.0)));
}

#[test]
fn cond_if_and_while_loop() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %t = arith.constant true
  %c = tensor.splat %t : tensor<i1>
  %a = tensor.splat %f2 : tensor<1xf32>
  %b = tensor.splat %f3 : tensor<1xf32>
  %o = tosa.cond_if %c (%x = %a, %y = %b) : tensor<i1> (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32> {{
    %s = tosa.add %x, %y : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    tosa.yield %s : tensor<1xf32>
  }} else {{
    tosa.yield %x : tensor<1xf32>
  }}
  %r = tensor.extract %o[%c0] : tensor<1xf32>
  func.return %r : f32
}}"));
    assert_eq!(r, Ok(Value::Float(5.0)));
    // double until it passes 10: 2, 4, 8, 16
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %ten = arith.constant 10.0 : f32
  %lim = tensor.splat %ten : tensor<1xf32>
  %a = tensor.splat %f2 : tensor<1xf32>
  %o = tosa.while_loop (%x = %a) : (tensor<1xf32>) -> tensor<1xf32> {{
    %g = tosa.greater %lim, %x : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    tosa.yield %g : tensor<1xi1>
  }} do {{
    %d = tosa.add %x, %x : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    tosa.yield %d : tensor<1xf32>
  }}
  %r = tensor.extract %o[%c0] : tensor<1xf32>
  func.return %r : f32
}}"));
    assert_eq!(r, Ok(Value::Float(16.0)));
}

#[test]
fn keyword_attributes_and_rescale_words() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %i = tensor.splat %f2 : tensor<1x3x3x1xf32>
  %w = tensor.splat %f3 : tensor<1x2x2x1xf32>
  %f1 = arith.constant 1.0 : f32
  %b = tensor.splat %f1 : tensor<1xf32>
  %z = arith.constant 0.0 : f32
  %zp = tensor.splat %z : tensor<1xf32>
  %o = tosa.conv2d %i, %w, %b, %zp, %zp pad(array<i64: 0, 0, 0, 0>) stride(array<i64: 1, 1>) dilation(array<i64: 1, 1>) : (tensor<1x3x3x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
  %x = tensor.extract %o[%c0, %c1, %c1, %c0] : tensor<1x2x2x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(25.0)));
}

#[test]
fn shapes_as_tosa_shape_types_and_enums_as_bare_words() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 3.0]> : tensor<1x1x2x1xf32>}} : () -> tensor<1x1x2x1xf32>
  %s = tosa.const_shape {{values = dense<[2, 1, 2, 1]> : tensor<4xindex>}} : () -> !tosa.shape<4>
  %o = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> !tosa.shape<2>
  %b = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> !tosa.shape<2>
  %r = tosa.resize %k, %s, %o, %b {{mode = BILINEAR}} : (tensor<1x1x2x1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x2x4x1xf32>
  %x = tensor.extract %r[%c0, %c0, %c1, %c0] : tensor<1x2x4x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(2.0)));
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %k = tosa.const {{values = dense<[1.0, 3.0]> : tensor<1x1x2x1xf32>}} : () -> tensor<1x1x2x1xf32>
  %s = tosa.const_shape {{values = dense<[1, 1, 2, 1]> : tensor<4xindex>}} : () -> !tosa.shape<4>
  %o = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> !tosa.shape<2>
  %b = tosa.const_shape {{values = dense<[0, 0]> : tensor<2xindex>}} : () -> !tosa.shape<2>
  %r = tosa.resize %k, %s, %o, %b mode NEAREST_NEIGHBOR : (tensor<1x1x2x1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x1x4x1xf32>
  %x = tensor.extract %r[%c0, %c0, %c1, %c0] : tensor<1x1x4x1xf32>
  func.return %x : f32
}}"));
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn enum_words_in_every_place_an_attribute_goes() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<1x2x2x1xf32>
  %p = tosa.max_pool2d %a kernel(array<i64: 2, 2>) stride(array<i64: 1, 1>) pad(array<i64: 0, 0, 0, 0>) nan_mode PROPAGATE : (tensor<1x2x2x1xf32>) -> tensor<1x1x1x1xf32>
  %q = tosa.max_pool2d %a {{kernel = array<i64: 2, 2>, stride = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, nan_mode = IGNORE}} : (tensor<1x2x2x1xf32>) -> tensor<1x1x1x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c0, %c0] : tensor<1x1x1x1xf32>
  %y = tensor.extract %q[%c0, %c0, %c0, %c0] : tensor<1x1x1x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}"));
    assert_eq!(r, Ok(Value::Float(4.0)));
}

fn zero_f32() -> &'static str {
    "%z = tosa.const {values = dense<0.0> : tensor<1xf32>} : () -> tensor<1xf32>"
}

#[test]
fn matmul_t_multiplies_by_the_transpose_and_broadcasts_the_batch() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  {z}
  %a = tensor.from_elements %f2, %f3, %f2, %f3, %f2, %f3 : tensor<2x3xf32>
  %one = arith.constant 1.0 : f32
  %zero = arith.constant 0.0 : f32
  %b = tensor.from_elements %one, %zero, %one, %zero, %one, %zero : tensor<2x3xf32>
  %m = tosa.matmul_t %a, %b, %z, %z : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x2xf32>
  %x = tensor.extract %m[%c1, %c0] : tensor<2x2xf32>
  %y = tensor.extract %m[%c0, %c1] : tensor<2x2xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32
}}", z = zero_f32()));
    // row (2, 3, 2) . (1, 0, 1) = 4; row (3, 2, 3) . (1, 0, 1) = 6; and the second row of B is (0, 1, 0)... as written the rows of B are (1, 0, 1) and (0, 1, 0)
    // [1, 0] = a row 1 . b row 0 = (3, 2, 3) . (1, 0, 1) = 6; [0, 1] = a row 0 . b row 1 = (2, 3, 2) . (0, 1, 0) = 3
    assert_eq!(r, Ok(Value::Float(9.0)));
    // a batch of two on the left, none on the right
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  {z}
  %a = tensor.splat %f2 : tensor<2x1x3xf32>
  %b = tensor.splat %f3 : tensor<2x3xf32>
  %m = tosa.matmul_t %a, %b, %z, %z : (tensor<2x1x3xf32>, tensor<2x3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x1x2xf32>
  %x = tensor.extract %m[%c1, %c0, %c1] : tensor<2x1x2xf32>
  func.return %x : f32
}}", z = zero_f32()));
    assert_eq!(r, Ok(Value::Float(18.0)));
}

#[test]
fn row_gather_takes_consecutive_rows_for_each_index() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %v0 = arith.constant 0.0 : f32
  %v1 = arith.constant 1.0 : f32
  %v10 = arith.constant 10.0 : f32
  %v11 = arith.constant 11.0 : f32
  %v20 = arith.constant 20.0 : f32
  %v21 = arith.constant 21.0 : f32
  %v30 = arith.constant 30.0 : f32
  %v31 = arith.constant 31.0 : f32
  %values = tensor.from_elements %v0, %v1, %v10, %v11, %v20, %v21, %v30, %v31 : tensor<1x4x2xf32>
  %i0 = arith.constant 1 : i32
  %i1 = arith.constant 2 : i32
  %indices = tensor.from_elements %i0, %i1 : tensor<1x2xi32>
  %rc = tosa.const {{values = dense<2> : tensor<1xi32>}} : () -> tensor<1xi32>
  %g = tosa.row_gather %values, %indices, %rc : (tensor<1x4x2xf32>, tensor<1x2xi32>, tensor<1xi32>) -> tensor<1x4x2xf32>
  %a = tensor.extract %g[%c0, %c1, %c1] : tensor<1x4x2xf32>
  %b = tensor.extract %g[%c0, %c1, %c0] : tensor<1x4x2xf32>
  %s = arith.addf %a, %b : f32
  func.return %s : f32
}}"));
    // index 0 is row 1 and then row 2: output row 1 is input row 2 = (20, 21)
    assert_eq!(r, Ok(Value::Float(41.0)));
}

#[test]
fn block_scaled_matmul_and_cast() {
    let program = |body: &str| {
        format!(
            "func.func @run() -> f32 {{\n{T}
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %two = arith.constant 2.0 : f32
  %four = arith.constant 4.0 : f32
  %d1 = arith.truncf %one : f32 to f8E4M3FN
  %dh = arith.truncf %half : f32 to f8E4M3FN
  %s2 = arith.truncf %two : f32 to f8E8M0FNU
  %s4 = arith.truncf %four : f32 to f8E8M0FNU
  %ad = tensor.splat %d1 : tensor<1x1x32xf8E4M3FN>
  %as = tensor.splat %s2 : tensor<1x1x1xf8E8M0FNU>
  %bd = tensor.splat %dh : tensor<1x1x32xf8E4M3FN>
  %bs = tensor.splat %s4 : tensor<1x1x1xf8E8M0FNU>
{body}
}}"
        )
    };
    let r = run(&program("  %m = tosa.matmul_t_block_scaled %ad, %as, %bd, %bs {block_size = BLOCK_SIZE_32} : (tensor<1x1x32xf8E4M3FN>, tensor<1x1x1xf8E8M0FNU>, tensor<1x1x32xf8E4M3FN>, tensor<1x1x1xf8E8M0FNU>) -> tensor<1x1x1xf32>
  %x = tensor.extract %m[%c0, %c0, %c0] : tensor<1x1x1xf32>
  func.return %x : f32"));
    // 32 * (1 * 2) * (0.5 * 4)
    assert_eq!(r, Ok(Value::Float(128.0)));
    let r = run(&program("  %m = tosa.matmul_t_block_scaled %ad, %as, %bd, %bs block_size BLOCK_SIZE_32 : (tensor<1x1x32xf8E4M3FN>, tensor<1x1x1xf8E8M0FNU>, tensor<1x1x32xf8E4M3FN>, tensor<1x1x1xf8E8M0FNU>) -> tensor<1x1x1xf32>
  %x = tensor.extract %m[%c0, %c0, %c0] : tensor<1x1x1xf32>
  func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(128.0)));
    let r = run(&program("  %c = tosa.cast_from_block_scaled %bd, %bs {block_size = BLOCK_SIZE_32} : (tensor<1x1x32xf8E4M3FN>, tensor<1x1x1xf8E8M0FNU>) -> tensor<1x1x32xf32>
  %x = tensor.extract %c[%c0, %c0, %c1] : tensor<1x1x32xf32>
  func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(2.0)));
    // a 1x1 convolution over 32 channels, with a bias of one: 1 + 32 * (1 * 2) * (0.5 * 4)
    let r = run(&program("  %id = tensor.splat %d1 : tensor<1x1x1x32xf8E4M3FN>
  %is = tensor.splat %s2 : tensor<1x1x1x1xf8E8M0FNU>
  %wd = tensor.splat %dh : tensor<1x1x1x32xf8E4M3FN>
  %ws = tensor.splat %s4 : tensor<1x1x1x1xf8E8M0FNU>
  %bias = tensor.splat %one : tensor<1xf32>
  %pad = tosa.const_shape {values = dense<[0, 0, 0, 0]> : tensor<4xindex>} : () -> !tosa.shape<4>
  %stride = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %dil = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %o = tosa.conv2d_block_scaled %id, %is, %wd, %ws, %bias, %pad, %stride, %dil {block_size = BLOCK_SIZE_32} : (tensor<1x1x1x32xf8E4M3FN>, tensor<1x1x1x1xf8E8M0FNU>, tensor<1x1x1x32xf8E4M3FN>, tensor<1x1x1x1xf8E8M0FNU>, tensor<1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x1x1x1xf32>
  %x = tensor.extract %o[%c0, %c0, %c0, %c0] : tensor<1x1x1x1xf32>
  func.return %x : f32"));
    assert_eq!(r, Ok(Value::Float(129.0)));
}

#[test]
fn pools_with_padding_and_the_adaptive_ones() {
    let program = |body: &str| {
        format!(
            "func.func @run() -> f32 {{\n{T}
  %f1 = arith.constant 1.0 : f32
  %f4 = arith.constant 4.0 : f32
  %a = tensor.from_elements %f1, %f2, %f3, %f4 : tensor<1x2x2x1xf32>
{body}
}}"
        )
    };
    // padding of one all round: the corner window holds only the first element, the middle one all four
    let max = program("  %p = tosa.max_pool2d %a kernel(array<i64: 2, 2>) stride(array<i64: 1, 1>) pad(array<i64: 1, 1, 1, 1>) : (tensor<1x2x2x1xf32>) -> tensor<1x3x3x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c0, %c0] : tensor<1x3x3x1xf32>
  %y = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32");
    assert_eq!(run(&max), Ok(Value::Float(5.0)));
    let avg = program("  %p = tosa.avg_pool2d %a kernel(array<i64: 2, 2>) stride(array<i64: 1, 1>) pad(array<i64: 1, 1, 1, 1>) acc_type(f32) : (tensor<1x2x2x1xf32>) -> tensor<1x3x3x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c1, %c0] : tensor<1x3x3x1xf32>
  %y = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32");
    // the top middle window holds (1, 2): its mean is 1.5, not 0.75; the middle one is 2.5
    assert_eq!(run(&avg), Ok(Value::Float(4.0)));
    let adaptive_max = program("  %k = tosa.const_shape {values = dense<[2, 2]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %st = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %pd = tosa.const_shape {values = dense<[1, 1, 1, 1]> : tensor<4xindex>} : () -> !tosa.shape<4>
  %p = tosa.max_pool2d_adaptive %a, %k, %st, %pd nan_mode PROPAGATE : (tensor<1x2x2x1xf32>, !tosa.shape<2>, !tosa.shape<2>, !tosa.shape<4>) -> tensor<1x3x3x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c0, %c0] : tensor<1x3x3x1xf32>
  %y = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32");
    assert_eq!(run(&adaptive_max), Ok(Value::Float(5.0)));
    let adaptive_avg = program("  %zp = tosa.const {values = dense<0.0> : tensor<1xf32>} : () -> tensor<1xf32>
  %k = tosa.const_shape {values = dense<[2, 2]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %st = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %pd = tosa.const_shape {values = dense<[1, 1, 1, 1]> : tensor<4xindex>} : () -> !tosa.shape<4>
  %p = tosa.avg_pool2d_adaptive %a, %zp, %zp, %k, %st, %pd acc_type(f32) : (tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, !tosa.shape<2>, !tosa.shape<2>, !tosa.shape<4>) -> tensor<1x3x3x1xf32>
  %x = tensor.extract %p[%c0, %c0, %c1, %c0] : tensor<1x3x3x1xf32>
  %y = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>
  %s = arith.addf %x, %y : f32
  func.return %s : f32");
    assert_eq!(run(&adaptive_avg), Ok(Value::Float(4.0)));
}

#[test]
fn a_custom_operator_is_reported() {
    let r = run(&format!("func.func @run() -> f32 {{\n{T}
  %a = tensor.splat %f2 : tensor<2xf32>
  %o = tosa.custom %a operator_name(\"custom_test\") domain_name(\"tosa_mlir_test\") implementation_attrs(\"\") : (tensor<2xf32>) -> (tensor<2xf32>)
  %x = tensor.extract %o[%c0] : tensor<2xf32>
  func.return %x : f32
}}"));
    let Err(why) = r else { panic!("{r:?}") };
    assert!(why.contains("E240") && why.contains("custom_test") && why.contains("tosa_mlir_test"), "{why}");
}

#[test]
fn fft_sign_and_scale() {
    // a one at (0, 1) of a 4 x 4 image: the forward transform is exp(-2 pi i (ox / 4)): at ox = 1 that is -i; the inverse is +i; nothing is divided
    let program = |inverse: &str, body: &str| {
        format!(
            "func.func @run() -> f32 {{\n{T}
  %z = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %re0 = tensor.splat %z : tensor<1x4x4xf32>
  %re = tensor.insert %one into %re0[%c0, %c0, %c1] : tensor<1x4x4xf32>
  %im = tensor.splat %z : tensor<1x4x4xf32>
  %or, %oi = tosa.fft2d %re, %im inverse({inverse}) : (tensor<1x4x4xf32>, tensor<1x4x4xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xf32>)
{body}
}}"
        )
    };
    let read = "  %x = tensor.extract %oi[%c0, %c0, %c1] : tensor<1x4x4xf32>\n  func.return %x : f32";
    assert_eq!(run(&program("false", read)), Ok(Value::Float(-1.0)));
    assert_eq!(run(&program("true", read)), Ok(Value::Float(1.0)));
    // forward and then inverse is the image multiplied by H * W: 16
    let round_trip = "  %br, %bi = tosa.fft2d %or, %oi inverse(true) : (tensor<1x4x4xf32>, tensor<1x4x4xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xf32>)
  %x = tensor.extract %br[%c0, %c0, %c1] : tensor<1x4x4xf32>
  func.return %x : f32";
    let Ok(Value::Float(back)) = run(&program("false", round_trip)) else { panic!() };
    assert!((back - 16.0).abs() < 1e-4, "{back}");
}
