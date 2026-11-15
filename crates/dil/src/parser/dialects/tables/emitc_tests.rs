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

#[test]
fn if_for_and_a_function() {
    let r = run("emitc.func @sum_to(%n: index) -> i32 {
  %zero = \"emitc.constant\"() <{value = 0 : i32}> : () -> i32
  %acc = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  %lb = arith.constant 0 : index
  %one = arith.constant 1 : index
  emitc.for %i = %lb to %n step %one : index {
    %k = arith.index_cast %i : index to i32
    %odd = \"emitc.constant\"() <{value = 1 : i32}> : () -> i32
    %m = \"emitc.rem\"(%k, %odd) : (i32, i32) -> i32
    %even = \"emitc.cmp\"(%m, %zero) <{predicate = 0 : i64}> : (i32, i32) -> i1
    emitc.if %even {
      \"emitc.add_assign\"(%acc, %k) : (!emitc.lvalue<i32>, i32) -> ()
    } else {
      \"emitc.add_assign\"(%acc, %odd) : (!emitc.lvalue<i32>, i32) -> ()
    }
  }
  %r = \"emitc.load\"(%acc) : (!emitc.lvalue<i32>) -> i32
  emitc.return %r : i32
}
func.func @run() -> i32 {
  %n = arith.constant 5 : index
  %r = emitc.call @sum_to(%n) : (index) -> i32
  func.return %r : i32
}");
    // 0 + 1 + 2 + 3 + 4, each `even` (the remainder by 1 is always 0)
    assert_eq!(r, Ok(Value::Int(10)));
}

#[test]
fn do_while_and_switch() {
    let r = run("func.func @run() -> i32 {
  %v = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  %one = \"emitc.constant\"() <{value = 1 : i32}> : () -> i32
  %three = \"emitc.constant\"() <{value = 3 : i32}> : () -> i32
  \"emitc.do\"() ({
    \"emitc.add_assign\"(%v, %one) : (!emitc.lvalue<i32>, i32) -> ()
    \"emitc.yield\"() : () -> ()
  }, {
    %c = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32
    %lt = \"emitc.cmp\"(%c, %three) <{predicate = 2 : i64}> : (i32, i32) -> i1
    \"emitc.yield\"(%lt) : (i1) -> ()
  }) : () -> ()
  %n = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32
  %out = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  %ten = \"emitc.constant\"() <{value = 10 : i32}> : () -> i32
  %twenty = \"emitc.constant\"() <{value = 20 : i32}> : () -> i32
  %thirty = \"emitc.constant\"() <{value = 30 : i32}> : () -> i32
  \"emitc.switch\"(%n) <{cases = array<i64: 1, 3>}> ({
    \"emitc.assign\"(%out, %thirty) : (!emitc.lvalue<i32>, i32) -> ()
    \"emitc.yield\"() : () -> ()
  }, {
    \"emitc.assign\"(%out, %ten) : (!emitc.lvalue<i32>, i32) -> ()
    \"emitc.yield\"() : () -> ()
  }, {
    \"emitc.assign\"(%out, %twenty) : (!emitc.lvalue<i32>, i32) -> ()
    \"emitc.yield\"() : () -> ()
  }) : (i32) -> ()
  %r = \"emitc.load\"(%out) : (!emitc.lvalue<i32>) -> i32
  func.return %r : i32
}");
    // the loop stops at 3, which is the second case
    assert_eq!(r, Ok(Value::Int(20)));
}

#[test]
fn arrays_literals_opaque_calls_expressions_and_files() {
    let r = run("emitc.file \"main\" {
  func.func @run() -> f32 {
    %a = \"emitc.variable\"() <{value = #emitc.opaque<\"\">}> : () -> !emitc.array<4xf32>
    %i = arith.constant 2 : index
    %e = emitc.subscript %a[%i] : (!emitc.array<4xf32>, index) -> !emitc.lvalue<f32>
    %x = emitc.literal \"4.0\" : f32
    \"emitc.assign\"(%e, %x) : (!emitc.lvalue<f32>, f32) -> ()
    \"emitc.add_assign\"(%e, %x) : (!emitc.lvalue<f32>, f32) -> ()
    %v = \"emitc.load\"(%e) : (!emitc.lvalue<f32>) -> f32
    %s = emitc.call_opaque \"sqrtf\"(%v) : (f32) -> f32
    %ex = \"emitc.expression\"(%s, %x) ({
    ^bb0(%p: f32, %q: f32):
      %t = \"emitc.mul\"(%p, %q) : (f32, f32) -> f32
      \"emitc.yield\"(%t) : (f32) -> ()
    }) : (f32, f32) -> f32
    emitc.verbatim \"// done\"
    func.return %ex : f32
  }
}");
    // sqrt(4 + 4) * 4
    assert_eq!(r, Ok(Value::Float(8.0_f32.sqrt() as f64 * 4.0)));
}
