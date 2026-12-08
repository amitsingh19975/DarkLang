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
  memref.dealloc %c : memref<2xf32>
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
fn alloc_tensor_with_a_copy_is_the_tensor() {
    let r = run("func.func @run() -> f32 {
  %c0 = arith.constant 0 : index
  %f = arith.constant 8.5 : f32
  %t = tensor.splat %f : tensor<3xf32>
  %n = arith.constant 3 : index
  %u = bufferization.alloc_tensor() copy(%t) {memory_space = 0 : i64} : tensor<3xf32>
  %x = tensor.extract %u[%c0] : tensor<3xf32>
  func.return %x : f32
}");
    assert_eq!(r, Ok(Value::Float(8.5)));
}

#[test]
fn dealloc_frees_what_is_not_retained() {
    // freed: `%a` has its condition set and is not retained; `%b` is retained, so it is owned by whoever holds it (`%own`)
    let r = run("func.func @run() -> i32 {
  %t = arith.constant true
  %f = arith.constant false
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc() : memref<4xf32>
  %own = bufferization.dealloc (%a, %b : memref<4xf32>, memref<4xf32>) if (%t, %t) retain (%b : memref<4xf32>)
  memref.dealloc %b : memref<4xf32>
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %r = arith.select %own, %one, %zero : i32
  func.return %r : i32
}");
    assert_eq!(r, Ok(Value::Int(1)));
    // nothing retained, a false condition: nothing is freed and nothing is said
    let r = run("func.func @run() -> i32 {
  %f = arith.constant false
  %a = memref.alloc() : memref<4xf32>
  bufferization.dealloc (%a : memref<4xf32>) if (%f)
  memref.dealloc %a : memref<4xf32>
  %zero = arith.constant 0 : i32
  func.return %zero : i32
}");
    assert_eq!(r, Ok(Value::Int(0)));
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
