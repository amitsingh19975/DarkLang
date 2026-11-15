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

#[test]
fn shapes_are_extent_tensors_and_broadcast() {
    // [3, 1] and [4, 1, 5] broadcast to [4, 3, 5]
    let r = run("func.func @run() -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %a = shape.const_shape [3, 1] : !shape.shape
  %b = shape.const_shape [4, 1, 5] : !shape.shape
  %s = shape.broadcast %a, %b : !shape.shape, !shape.shape -> !shape.shape
  %e0 = shape.get_extent %s, %c0 : !shape.shape, index -> !shape.size
  %e1 = shape.get_extent %s, %c1 : !shape.shape, index -> !shape.size
  %e2 = shape.get_extent %s, %c2 : !shape.shape, index -> !shape.size
  %k = shape.const_size 100
  %m = shape.mul %e0, %k : !shape.size, !shape.size -> !shape.size
  %k2 = shape.const_size 10
  %m2 = shape.mul %e1, %k2 : !shape.size, !shape.size -> !shape.size
  %t = shape.add %m, %m2 : !shape.size, !shape.size -> !shape.size
  %r = shape.add %t, %e2 : !shape.size, !shape.size -> !shape.size
  func.return %r : index
}");
    assert_eq!(r, Ok(Value::Int(435)));
}

#[test]
fn witnesses_and_assuming() {
    let r = run("func.func @run() -> index {
  %a = shape.const_shape [3, 1] : tensor<2xindex>
  %b = shape.const_shape [4, 2] : tensor<2xindex>
  %w = shape.cstr_broadcastable %a, %b : tensor<2xindex>, tensor<2xindex>
  %w2 = shape.cstr_eq %a, %a : tensor<2xindex>, tensor<2xindex>
  %all = shape.assuming_all %w, %w2
  %r = shape.assuming %all -> (index) {
    %x = shape.rank %a : tensor<2xindex> -> index
    shape.assuming_yield %x : index
  }
  func.return %r : index
}");
    assert_eq!(r, Ok(Value::Int(2)));
    // [3] against [4]: not broadcastable, the witness is false
    let r = run("func.func @run() -> i1 {
  %a = shape.const_shape [3] : tensor<1xindex>
  %b = shape.const_shape [4] : tensor<1xindex>
  %w = shape.is_broadcastable %a, %b : tensor<1xindex>, tensor<1xindex>
  func.return %w : i1
}");
    assert_eq!(r, Ok(Value::Int(0)));
    let r = run("func.func @run() -> i1 {
  %t = shape.const_witness true
  %p = arith.constant true
  %w = shape.cstr_require %p, \"fine\"
  %all = shape.assuming_all %t, %w
  func.return %all : i1
}");
    assert_eq!(r, Ok(Value::Int(1)));
}

#[test]
fn concat_split_min_max_and_reduce() {
    let r = run("func.func @run() -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %a = shape.const_shape [2, 3] : tensor<2xindex>
  %b = shape.const_shape [4, 5] : tensor<2xindex>
  %c = shape.concat %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<4xindex>
  %h, %t = shape.split_at %c, %c1 : tensor<4xindex>, index -> tensor<1xindex>, tensor<3xindex>
  %mx = shape.max %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<2xindex>
  %e = shape.get_extent %mx, %c1 : tensor<2xindex>, index -> index
  %te = shape.get_extent %t, %c2 : tensor<3xindex>, index -> index
  %he = shape.get_extent %h, %c0 : tensor<1xindex>, index -> index
  %one = shape.const_size 1
  %prod = shape.reduce(%c, %one) : tensor<4xindex> -> index {
  ^bb0(%i: index, %extent: index, %acc: index):
    %p = shape.mul %acc, %extent : index, index -> index
    shape.yield %p : index
  }
  %s1 = shape.add %e, %te : index, index -> index
  %s2 = shape.add %s1, %he : index, index -> index
  %s3 = shape.add %s2, %prod : index, index -> index
  func.return %s3 : index
}");
    // max([2,3],[4,5])[1] = 5, tail[2] = 5, head[0] = 2, and 2 * 3 * 4 * 5 = 120
    assert_eq!(r, Ok(Value::Int(132)));
}
