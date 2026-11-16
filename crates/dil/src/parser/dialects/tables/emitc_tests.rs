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

#[test]
fn increments_and_decrements() {
    // x = 5; y = x++ (5, x = 6); z = ++x (7, x = 7); w = x-- (7, x = 6): 5 * 1000 + 7 * 100 + 7 * 10 + 6
    let r = run("func.func @run() -> i32 {
  %v = \"emitc.variable\"() <{value = 5 : i32}> : () -> !emitc.lvalue<i32>
  %y = \"emitc.post_increment\"(%v) : (!emitc.lvalue<i32>) -> i32
  %z = \"emitc.pre_increment\"(%v) : (!emitc.lvalue<i32>) -> i32
  %w = \"emitc.post_decrement\"(%v) : (!emitc.lvalue<i32>) -> i32
  %x = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32
  %k1 = \"emitc.constant\"() <{value = 1000 : i32}> : () -> i32
  %k2 = \"emitc.constant\"() <{value = 100 : i32}> : () -> i32
  %k3 = \"emitc.constant\"() <{value = 10 : i32}> : () -> i32
  %a = \"emitc.mul\"(%y, %k1) : (i32, i32) -> i32
  %b = \"emitc.mul\"(%z, %k2) : (i32, i32) -> i32
  %c = \"emitc.mul\"(%w, %k3) : (i32, i32) -> i32
  %s1 = \"emitc.add\"(%a, %b) : (i32, i32) -> i32
  %s2 = \"emitc.add\"(%s1, %c) : (i32, i32) -> i32
  %s3 = \"emitc.add\"(%s2, %x) : (i32, i32) -> i32
  func.return %s3 : i32
}");
    assert_eq!(r, Ok(Value::Int(5776)));
}

#[test]
fn a_float_is_stepped_too() {
    let r = run("func.func @run() -> f32 {
  %c1 = arith.constant 1 : index
  %f = \"emitc.variable\"() <{value = 1.5 : f32}> : () -> !emitc.lvalue<f32>
  %old = \"emitc.post_increment\"(%f) : (!emitc.lvalue<f32>) -> f32
  %new = \"emitc.load\"(%f) : (!emitc.lvalue<f32>) -> f32
  %s = \"emitc.add\"(%old, %new) : (f32, f32) -> f32
  func.return %s : f32
}");
    assert_eq!(r, Ok(Value::Float(4.0)));
}

#[test]
fn globals_and_pointers_to_variables() {
    let r = run("\"emitc.global\"() <{sym_name = \"counter\", type = i32, initial_value = 40 : i32}> : () -> ()
func.func @bump(%p: !emitc.ptr<i32>) {
  %v = \"emitc.dereference\"(%p) : (!emitc.ptr<i32>) -> !emitc.lvalue<i32>
  %one = \"emitc.post_increment\"(%v) : (!emitc.lvalue<i32>) -> i32
  func.return
}
func.func @run() -> i32 {
  %g = \"emitc.get_global\"() <{name = @counter}> : () -> !emitc.lvalue<i32>
  %p = \"emitc.address_of\"(%g) : (!emitc.lvalue<i32>) -> !emitc.ptr<i32>
  func.call @bump(%p) : (!emitc.ptr<i32>) -> ()
  func.call @bump(%p) : (!emitc.ptr<i32>) -> ()
  %r = \"emitc.load\"(%g) : (!emitc.lvalue<i32>) -> i32
  func.return %r : i32
}");
    assert_eq!(r, Ok(Value::Int(42)));
}
