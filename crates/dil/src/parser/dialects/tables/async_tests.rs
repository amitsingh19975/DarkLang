use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn execute_runs_where_it_stands_and_await_gives_the_value() {
    let r = run("func.func @run() -> f32 {
  %a = arith.constant 1.5 : f32
  %t, %v = async.execute -> !async.value<f32> {
    %b = arith.addf %a, %a : f32
    async.yield %b : f32
  }
  async.await %t : !async.token
  %r = async.await %v : !async.value<f32>
  func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn execute_with_the_unused_constants_around_it() {
    let r = run("func.func @run() -> f32 {
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %f1 = arith.constant 1.0 : f32
 %f2 = arith.constant 2.0 : f32
 %f3 = arith.constant 3.0 : f32
 %a = arith.constant 1.5 : f32
 %t, %v = async.execute -> !async.value<f32> {
 %b = arith.addf %a, %a : f32
 async.yield %b : f32
 }
 async.await %t : !async.token
 %r = async.await %v : !async.value<f32>
 func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(3.0)));
}

#[test]
fn execute_in_a_module_with_tensors() {
    let vm = Vm::new();
    vm.add_source("func.func @t_async() -> f32 {
 %a = arith.constant 1.5 : f32
 %t, %v = async.execute -> !async.value<f32> {
 %b = arith.addf %a, %a : f32
 async.yield %b : f32
 }
 async.await %t : !async.token
 %r = async.await %v : !async.value<f32>
 func.return %r : f32
}
func.func @t_other() -> index {
 %n = arith.constant 5 : index
 %c0 = arith.constant 0 : index
 %t = bufferization.alloc_tensor(%n) : tensor<?xf32>
 %d = tensor.dim %t, %c0 : tensor<?xf32>
 func.return %d : index
}").unwrap();
    assert_eq!(vm.call("t_async", &[]), Ok(Value::Float(3.0)));
}

#[test]
fn a_group_counts_its_tokens() {
    let r = run("func.func @run() -> index {
  %n = arith.constant 2 : index
  %g = async.create_group %n : !async.group
  %t1 = async.execute { async.yield }
  %t2 = async.execute { async.yield }
  %r1 = async.add_to_group %t1, %g : !async.token
  %r2 = async.add_to_group %t2, %g : !async.token
  async.await_all %g
  func.return %r2 : index
}");
    assert_eq!(r, Ok(Value::Int(1)));
}
