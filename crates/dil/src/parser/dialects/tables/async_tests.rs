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
