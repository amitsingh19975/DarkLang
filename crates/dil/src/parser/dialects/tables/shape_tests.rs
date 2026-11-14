use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn shape_of_and_extents() {
    let r = run("func.func @run() -> index {
  %c1 = arith.constant 1 : index
  %f = arith.constant 1.0 : f32
  %n = arith.constant 6 : index
  %t = tensor.empty(%n) : tensor<?x4xf32>
  %s = shape.shape_of %t : tensor<?x4xf32> -> tensor<2xindex>
  %e0 = shape.get_extent %s, %c1 : tensor<2xindex>, index -> index
  %k = shape.const_size 10
  %sum = shape.add %e0, %k : index, index -> index
  func.return %sum : index
}");
    assert_eq!(r, Ok(Value::Int(14)));
}

#[test]
fn num_elements_of_a_known_shape() {
    let r = run("func.func @run() -> index {
  %s = shape.const_shape [2, 3, 5] : tensor<3xindex>
  %n = shape.num_elements %s : tensor<3xindex> -> index
  func.return %n : index
}");
    assert_eq!(r, Ok(Value::Int(30)));
}
