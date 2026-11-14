use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn numeric_instructions() {
    let r = run("func.func @run() -> i32 {
  %a = \"wasmssa.const\"() <{value = 7 : i32}> : () -> i32
  %b = \"wasmssa.const\"() <{value = 5 : i32}> : () -> i32
  %s = \"wasmssa.add\"(%a, %b) : (i32, i32) -> i32
  %lt = \"wasmssa.lt_si\"(%b, %a) : (i32, i32) -> i32
  %r = \"wasmssa.select\"(%s, %b, %lt) : (i32, i32, i32) -> i32
  func.return %r : i32
}");
    // 5 < 7 is 1, so the first value, 12
    assert_eq!(r, Ok(Value::Int(12)));
    let r = run("func.func @run() -> f64 {
  %a = \"wasmssa.const\"() <{value = 2.25 : f64}> : () -> f64
  %r = \"wasmssa.sqrt\"(%a) : (f64) -> f64
  func.return %r : f64
}");
    assert_eq!(r, Ok(Value::Float(1.5)));
}
