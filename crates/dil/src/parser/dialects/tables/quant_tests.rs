use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn quantize_and_dequantize() {
    let r = run("func.func @run() -> f32 {
  %x = arith.constant 2.6 : f32
  %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5:10>
  %y = quant.dcast %q : !quant.uniform<i8:f32, 0.5:10> to f32
  func.return %y : f32
}");
    // 2.6 / 0.5 = 5.2, rounds to 5, plus 10 is 15; back: (15 - 10) * 0.5
    assert_eq!(r, Ok(Value::Float(2.5)));
}

#[test]
fn the_stored_value_is_clamped_to_the_range() {
    let r = run("func.func @run() -> i8 {
  %x = arith.constant 1000.0 : f32
  %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5>
  %s = quant.scast %q : !quant.uniform<i8:f32, 0.5> to i8
  func.return %s : i8
}");
    assert_eq!(r.map(|v| v.int().unwrap()), Ok(127));
}

#[test]
fn per_axis_tensor_uses_the_scale_of_each_column() {
    // axis 1: column 0 has scale 0.5 and zero point 0, column 1 scale 0.25 and zero point 10
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %x = arith.constant 1.0 : f32
  %t = tensor.splat %x : tensor<2x2xf32>
  %q = quant.qcast %t : tensor<2x2xf32> to tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:10}>>
  %s = quant.scast %q : tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:10}>> to tensor<2x2xi8>
  %a = tensor.extract %s[%c0, %c0] : tensor<2x2xi8>
  %b = tensor.extract %s[%c1, %c1] : tensor<2x2xi8>
  %fa = arith.sitofp %a : i8 to f32
  %fb = arith.sitofp %b : i8 to f32
  %k = arith.constant 100.0 : f32
  %m = arith.mulf %fa, %k : f32
  %r = arith.addf %m, %fb : f32
  func.return %r : f32
}");
    // 1.0 / 0.5 = 2 -> 2; 1.0 / 0.25 = 4, + 10 = 14: 2 * 100 + 14
    assert_eq!(r, Ok(Value::Float(214.0)));
}

#[test]
fn per_axis_round_trip_and_sub_channel_blocks() {
    let r = run("func.func @run() -> f32 {
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %x = arith.constant 2.0 : f32
  %t = tensor.splat %x : tensor<2x4xf32>
  %q = quant.qcast %t : tensor<2x4xf32> to tensor<2x4x!quant.uniform<i8:f32:{1:2}, {0.5:0, 2.0:1}>>
  %d = quant.dcast %q : tensor<2x4x!quant.uniform<i8:f32:{1:2}, {0.5:0, 2.0:1}>> to tensor<2x4xf32>
  %a = tensor.extract %d[%c1, %c1] : tensor<2x4xf32>
  %b = tensor.extract %d[%c1, %c3] : tensor<2x4xf32>
  %k = arith.constant 10.0 : f32
  %m = arith.mulf %a, %k : f32
  %r = arith.addf %m, %b : f32
  func.return %r : f32
}");
    // columns 0..1 have scale 0.5: 2.0 -> 4 -> 2.0; columns 2..3 scale 2.0 and zero point 1: 2.0 / 2 + 1 = 2 -> (2 - 1) * 2 = 2.0
    assert_eq!(r, Ok(Value::Float(22.0)));
}

#[test]
fn any_and_calibrated_types_and_scast_between_quantized_types() {
    let r = run("func.func @run() -> i8 {
  %x = arith.constant 3.0 : f32
  %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5>
  %p = quant.scast %q : !quant.uniform<i8:f32, 0.5> to !quant.any<i8<-8:7>:f32>
  %s = quant.scast %p : !quant.any<i8<-8:7>:f32> to i8
  func.return %s : i8
}");
    assert_eq!(r.map(|v| v.int().unwrap()), Ok(6));
    let r = run("func.func @id(%x: !quant.calibrated<f32<-0.5:0.5>>) -> f32 {
  func.return %x : f32
}
func.func @run() -> f32 {
  %x = arith.constant 1.5 : f32
  %y = func.call @id(%x) : (f32) -> f32
  func.return %y : f32
}");
    assert_eq!(r, Ok(Value::Float(1.5)));
}
