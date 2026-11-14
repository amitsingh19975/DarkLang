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
