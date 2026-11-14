use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn on_one_device_every_collective_is_the_identity() {
    let r = run("shard.grid @g(shape = 1)
func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 3.5 : f32
  %t = tensor.splat %f : tensor<4xf32>
  %s = \"shard.sharding\"() <{grid = @g, split_axes = []}> : () -> !shard.sharding
  %x = \"shard.shard\"(%t, %s) : (tensor<4xf32>, !shard.sharding) -> tensor<4xf32>
  %y = \"shard.all_reduce\"(%x) <{grid = @g, reduction = #shard<partial sum>}> : (tensor<4xf32>) -> tensor<4xf32>
  %p = \"shard.process_linear_index\"() <{grid = @g}> : () -> index
  %v = tensor.extract %y[%p] : tensor<4xf32>
  func.return %v : f32
}");
    assert_eq!(r, Ok(Value::Float(3.5)));
}
