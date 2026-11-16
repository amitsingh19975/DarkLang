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

#[test]
fn an_async_function_returns_a_token_and_a_value() {
    let r = run("async.func @twice(%x: f32) -> !async.token, !async.value<f32> {
  %y = arith.addf %x, %x : f32
  async.return %y : f32
}
async.func @only_value() -> !async.value<i32> {
  %c = arith.constant 7 : i32
  async.return %c : i32
}
func.func @run() -> f32 {
  %a = arith.constant 2.25 : f32
  %t, %v = async.call @twice(%a) : (f32) -> (!async.token, !async.value<f32>)
  async.await %t : !async.token
  %r = async.await %v : !async.value<f32>
  %w = async.call @only_value() : () -> !async.value<i32>
  %n = async.await %w : !async.value<i32>
  %nf = arith.sitofp %n : i32 to f32
  %s = arith.addf %r, %nf : f32
  func.return %s : f32
}");
    assert_eq!(r, Ok(Value::Float(11.5)));
}

#[test]
fn execute_takes_in_operands_under_other_names() {
    let r = run("func.func @run() -> f32 {
  %a = arith.constant 1.5 : f32
  %b = arith.constant 4.0 : f32
  %t, %v = async.execute (%a as %x: f32, %b as %y: f32) -> !async.value<f32> {
    %z = arith.mulf %x, %y : f32
    async.yield %z : f32
  }
  %r = async.await %v : !async.value<f32>
  func.return %r : f32
}");
    assert_eq!(r, Ok(Value::Float(6.0)));
}

#[test]
fn the_runtime_ops_that_make_sense_in_one_thread() {
    let r = run("func.func @run() -> index {
  %n = arith.constant 1 : index
  %g = async.runtime.create_group %n : !async.group
  %t = async.execute { async.yield }
  %rank = async.runtime.add_to_group %t, %g : !async.token
  async.runtime.add_ref %t count = 1 : !async.token
  async.runtime.await %t : !async.token
  %bad = async.runtime.is_error %t : !async.token
  %w = async.runtime.num_worker_threads : index
  async.runtime.drop_ref %t count = 1 : !async.token
  %e = arith.extui %bad : i1 to index
  %s = arith.addi %w, %e : index
  func.return %s : index
}");
    assert_eq!(r, Ok(Value::Int(1)));
}

/// What `async-coroutine-lowering` makes of an `async.func` that returns a value (the VM returns one value, so the token it also makes stays inside), written out in the generic form.
const COROUTINE: &str = "
func.func @compute(%a: f32) -> !async.value<f32> {
  %token = \"async.runtime.create\"() : () -> !async.token
  %value = \"async.runtime.create\"() : () -> !async.value<f32>
  %id = \"async.coro.id\"() : () -> !async.coro.id
  %hdl = \"async.coro.begin\"(%id) : (!async.coro.id) -> !async.coro.handle
  %saved = \"async.coro.save\"(%hdl) : (!async.coro.handle) -> !async.coro.state
  \"async.runtime.resume\"(%hdl) : (!async.coro.handle) -> ()
  \"async.coro.suspend\"(%saved)[^suspend, ^resume, ^cleanup] : (!async.coro.state) -> ()
^resume:
  %r = arith.addf %a, %a : f32
  \"async.runtime.store\"(%r, %value) : (f32, !async.value<f32>) -> ()
  \"async.runtime.set_available\"(%value) : (!async.value<f32>) -> ()
  \"async.runtime.set_available\"(%token) : (!async.token) -> ()
  cf.br ^cleanup
^cleanup:
  \"async.coro.free\"(%id, %hdl) : (!async.coro.id, !async.coro.handle) -> ()
  cf.br ^suspend
^suspend:
  \"async.coro.end\"(%hdl) : (!async.coro.handle) -> ()
  func.return %value : !async.value<f32>
}
";

#[test]
fn a_coroutine_that_suspends_is_resumed_at_once() {
    let r = run(&format!(
        "{COROUTINE}
func.func @run() -> f32 {{
  %x = arith.constant 2.25 : f32
  %v = func.call @compute(%x) : (f32) -> !async.value<f32>
  %r = async.await %v : !async.value<f32>
  func.return %r : f32
}}"
    ));
    assert_eq!(r, Ok(Value::Float(4.5)));
}

#[test]
fn an_error_set_on_a_token_is_seen_after_it() {
    let source = |set: &str| {
        format!(
            "func.func @run() -> index {{
  %t = \"async.runtime.create\"() : () -> !async.token
  {set}
  %bad = async.runtime.is_error %t : !async.token
  %e = arith.extui %bad : i1 to index
  func.return %e : index
}}"
        )
    };
    assert_eq!(run(&source("\"async.runtime.set_error\"(%t) : (!async.token) -> ()")), Ok(Value::Int(1)));
    assert_eq!(run(&source("")), Ok(Value::Int(0)));
}
