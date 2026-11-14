use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn integer_and_float_arithmetic() {
    let r = run("func.func @run() -> i32 {
  %a = spirv.Constant 20 : i32
  %b = spirv.Constant 6 : i32
  %s = spirv.IAdd %a, %b : i32
  %m = spirv.IMul %s, %b : i32
  %d = spirv.SDiv %m, %a : i32
  %n = spirv.SNegate %d : i32
  %k = spirv.BitwiseAnd %a, %b : i32
  %r = spirv.ISub %k, %n : i32
  func.return %r : i32
}");
    // 26 * 6 / 20 = 7, so 4 - (-7)
    assert_eq!(r, Ok(Value::Int(11)));
    let r = run("func.func @run() -> f32 {
  %a = spirv.Constant 9.0 : f32
  %b = spirv.Constant 2.0 : f32
  %r = spirv.GL.Sqrt %a : f32
  %s = spirv.FMul %r, %b : f32
  func.return %s : f32
}");
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn compare_select_and_convert() {
    let r = run("func.func @run() -> f32 {
  %a = spirv.Constant 5 : i32
  %b = spirv.Constant 9 : i32
  %lt = spirv.SLessThan %a, %b : i32
  %x = spirv.ConvertSToF %a : i32 to f32
  %y = spirv.ConvertSToF %b : i32 to f32
  %r = spirv.Select %lt, %y, %x : i1, f32
  func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(9.0)));
    let r = run("func.func @run() -> f32 {
  %x = spirv.Constant 7.5 : f32
  %lo = spirv.Constant 0.0 : f32
  %hi = spirv.Constant 2.0 : f32
  %c = spirv.GL.FClamp %x, %lo, %hi : f32
  func.return %c : f32
}");
    assert_eq!(r, Ok(Value::Float(2.0)));
}
