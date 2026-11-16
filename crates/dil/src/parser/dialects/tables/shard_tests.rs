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

#[test]
fn a_single_process_has_no_neighbours_and_the_whole_shard() {
    // the neighbours are -1 and -1, and the shard of [8, ?, 3] with ? = 5 is [8, 5, 3]: 8 * 100 + 5 * 10 + 3 - 2
    let r = run("shard.grid @g(shape = 1)
func.func @run() -> index {
  %c0 = arith.constant 0 : index
  %five = arith.constant 5 : index
  %s = \"shard.sharding\"() <{grid = @g, split_axes = []}> : () -> !shard.sharding
  %lo, %hi = \"shard.neighbors_linear_indices\"(%c0) <{grid = @g, split_axes = [0]}> : (index) -> (index, index)
  %a, %b, %c = \"shard.shard_shape\"(%five, %s) <{dims = array<i64: 8, -9223372036854775808, 3>, device = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>}> : (index, !shard.sharding) -> (index, index, index)
  %k = arith.constant 100 : index
  %k2 = arith.constant 10 : index
  %x = arith.muli %a, %k : index
  %y = arith.muli %b, %k2 : index
  %z = arith.addi %x, %y : index
  %w = arith.addi %z, %c : index
  %n = arith.addi %lo, %hi : index
  %r = arith.addi %w, %n : index
  func.return %r : index
}");
    assert_eq!(r, Ok(Value::Int(851)));
}
