use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn c_arithmetic_and_a_variable() {
    let r = run("func.func @run() -> i32 {
  %a = \"emitc.constant\"() <{value = 7 : i32}> : () -> i32
  %b = \"emitc.constant\"() <{value = 5 : i32}> : () -> i32
  %s = \"emitc.add\"(%a, %b) : (i32, i32) -> i32
  %v = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  \"emitc.assign\"(%v, %s) : (!emitc.lvalue<i32>, i32) -> ()
  \"emitc.mul_assign\"(%v, %b) : (!emitc.lvalue<i32>, i32) -> ()
  %r = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32
  func.return %r : i32
}");
    assert_eq!(r, Ok(Value::Int(60)));
}

#[test]
fn comparison_and_conditional() {
    let r = run("func.func @run() -> f32 {
  %a = \"emitc.constant\"() <{value = 1.5 : f32}> : () -> f32
  %b = \"emitc.constant\"() <{value = 2.5 : f32}> : () -> f32
  %lt = \"emitc.cmp\"(%a, %b) <{predicate = 2 : i64}> : (f32, f32) -> i1
  %r = \"emitc.conditional\"(%lt, %b, %a) : (i1, f32, f32) -> f32
  func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(2.5)));
}
