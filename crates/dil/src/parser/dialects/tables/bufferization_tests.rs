use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

#[test]
fn clone_copies_and_materialize_writes() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 4.5 : f32
  %m = memref.alloca() : memref<2xf32>
  memref.store %f, %m[%c0] : memref<2xf32>
  %c = bufferization.clone %m : memref<2xf32> to memref<2xf32>
  %d = memref.alloca() : memref<2xf32>
  bufferization.materialize_in_destination %c in %d : (memref<2xf32>, memref<2xf32>) -> ()
  %x = memref.load %d[%c0] : memref<2xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(4.5)));
}

#[test]
fn alloc_tensor_is_an_empty_tensor() {
    let r = run("func.func @run() -> index {
  %n = arith.constant 5 : index
  %c0 = arith.constant 0 : index
  %t = bufferization.alloc_tensor(%n) : tensor<?xf32>
  %d = tensor.dim %t, %c0 : tensor<?xf32>
  bufferization.dealloc_tensor %t : tensor<?xf32>
  func.return %d : index
}");
    assert_eq!(r, Ok(Value::Int(5)));
}

#[test]
fn to_tensor_snapshots_and_to_buffer_gives_the_buffer_back() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 6.5 : f32
  %m = memref.alloca() : memref<3xf32>
  memref.store %f, %m[%c0] : memref<3xf32>
  %t = bufferization.to_tensor %m : memref<3xf32> to tensor<3xf32>
  memref.store %f, %m[%c0] : memref<3xf32>
  %x = tensor.extract %t[%c0] : tensor<3xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(6.5)));
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 2.5 : f32
  %t = tensor.splat %f : tensor<3xf32>
  %b = bufferization.to_buffer %t : tensor<3xf32> to memref<3xf32>
  %x = memref.load %b[%c0] : memref<3xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(2.5)));
}
