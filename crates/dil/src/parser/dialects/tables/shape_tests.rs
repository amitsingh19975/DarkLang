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

/// Shapes whose length the lowering cannot see: they come out of calls, so each is a `tensor<?xindex>` of unknown length.
const MAKERS: &str = "
func.func @one(%x: index) -> tensor<?xindex> {
  %t = tensor.from_elements %x : tensor<1xindex>
  %c = tensor.cast %t : tensor<1xindex> to tensor<?xindex>
  func.return %c : tensor<?xindex>
}
func.func @two(%x: index, %y: index) -> tensor<?xindex> {
  %t = tensor.from_elements %x, %y : tensor<2xindex>
  %c = tensor.cast %t : tensor<2xindex> to tensor<?xindex>
  func.return %c : tensor<?xindex>
}
func.func @three(%x: index, %y: index, %z: index) -> tensor<?xindex> {
  %t = tensor.from_elements %x, %y, %z : tensor<3xindex>
  %c = tensor.cast %t : tensor<3xindex> to tensor<?xindex>
  func.return %c : tensor<?xindex>
}
";

fn run_dynamic(body: &str) -> Result<Value, String> {
    run(&format!("{MAKERS}\nfunc.func @run() -> index {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %c3 = arith.constant 3 : index\n %c4 = arith.constant 4 : index\n %c5 = arith.constant 5 : index\n{body}\n}}"))
}

#[test]
fn dynamic_concat_and_split() {
    // [2, 3] ++ [4, 5, 1] = [2, 3, 4, 5, 1]; splitting at -2 leaves [2, 3, 4] and [5, 1]
    let r = run_dynamic(
        " %a = func.call @two(%c2, %c3) : (index, index) -> tensor<?xindex>
 %b = func.call @three(%c4, %c5, %c1) : (index, index, index) -> tensor<?xindex>
 %s = shape.concat %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
 %n = shape.rank %s : tensor<?xindex> -> index
 %m1 = arith.constant -2 : index
 %h, %t = shape.split_at %s, %m1 : tensor<?xindex>, index -> tensor<?xindex>, tensor<?xindex>
 %hn = shape.rank %h : tensor<?xindex> -> index
 %tn = shape.rank %t : tensor<?xindex> -> index
 %t0 = shape.get_extent %t, %c0 : tensor<?xindex>, index -> index
 %h2 = shape.get_extent %h, %c2 : tensor<?xindex>, index -> index
 %k = arith.constant 10000 : index
 %k2 = arith.constant 1000 : index
 %k3 = arith.constant 100 : index
 %k4 = arith.constant 10 : index
 %x1 = arith.muli %n, %k : index
 %x2 = arith.muli %hn, %k2 : index
 %x3 = arith.muli %tn, %k3 : index
 %x4 = arith.muli %t0, %k4 : index
 %y1 = arith.addi %x1, %x2 : index
 %y2 = arith.addi %y1, %x3 : index
 %y3 = arith.addi %y2, %x4 : index
 %y4 = arith.addi %y3, %h2 : index
 func.return %y4 : index",
    );
    // 5 * 10000 + 3 * 1000 + 2 * 100 + 5 * 10 + 4
    assert_eq!(r, Ok(Value::Int(53254)));
}

#[test]
fn dynamic_broadcast_and_its_witnesses() {
    // [3, 1] and [4, 1, 5] broadcast to [4, 3, 5]
    let r = run_dynamic(
        " %a = func.call @two(%c3, %c1) : (index, index) -> tensor<?xindex>
 %b = func.call @three(%c4, %c1, %c5) : (index, index, index) -> tensor<?xindex>
 %s = shape.broadcast %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
 %e0 = shape.get_extent %s, %c0 : tensor<?xindex>, index -> index
 %e1 = shape.get_extent %s, %c1 : tensor<?xindex>, index -> index
 %e2 = shape.get_extent %s, %c2 : tensor<?xindex>, index -> index
 %k = arith.constant 100 : index
 %k2 = arith.constant 10 : index
 %m = arith.muli %e0, %k : index
 %m2 = arith.muli %e1, %k2 : index
 %t = arith.addi %m, %m2 : index
 %r = arith.addi %t, %e2 : index
 func.return %r : index",
    );
    assert_eq!(r, Ok(Value::Int(435)));
    let source = |a: &str, b: &str| {
        format!(
            "{MAKERS}\nfunc.func @run() -> i1 {{\n %c1 = arith.constant 1 : index\n %c3 = arith.constant 3 : index\n %c4 = arith.constant 4 : index\n %c5 = arith.constant 5 : index\n {a}\n {b}\n %w = shape.is_broadcastable %a, %b : tensor<?xindex>, tensor<?xindex>\n %v = shape.cstr_broadcastable %a, %b : tensor<?xindex>, tensor<?xindex>\n %both = arith.andi %w, %v : i1\n func.return %both : i1\n}}"
        )
    };
    let no = source(" %a = func.call @one(%c3) : (index) -> tensor<?xindex>", " %b = func.call @one(%c4) : (index) -> tensor<?xindex>");
    assert_eq!(run(&no), Ok(Value::Int(0)));
    let yes = source(
        " %a = func.call @two(%c3, %c1) : (index, index) -> tensor<?xindex>",
        " %b = func.call @three(%c4, %c1, %c5) : (index, index, index) -> tensor<?xindex>",
    );
    assert_eq!(run(&yes), Ok(Value::Int(1)));
}

#[test]
fn dynamic_equality_min_max_and_num_elements() {
    let source = |a: &str, b: &str| {
        format!(
            "{MAKERS}\nfunc.func @run() -> i1 {{\n %c1 = arith.constant 1 : index\n %c3 = arith.constant 3 : index\n %c4 = arith.constant 4 : index\n %c5 = arith.constant 5 : index\n {a}\n {b}\n %w = shape.cstr_eq %a, %b : tensor<?xindex>, tensor<?xindex>\n %e = shape.shape_eq %a, %b : tensor<?xindex>, tensor<?xindex>\n %both = arith.andi %w, %e : i1\n func.return %both : i1\n}}"
        )
    };
    let two = |x: &str, y: &str, name: &str| format!(" %{name} = func.call @two({x}, {y}) : (index, index) -> tensor<?xindex>");
    assert_eq!(run(&source(&two("%c3", "%c4", "a"), &two("%c3", "%c4", "b"))), Ok(Value::Int(1)));
    assert_eq!(run(&source(&two("%c3", "%c4", "a"), &two("%c3", "%c5", "b"))), Ok(Value::Int(0)));
    // different lengths are never equal, and no extent is read past the end
    let unequal = source(&two("%c3", "%c4", "a"), " %b = func.call @one(%c3) : (index) -> tensor<?xindex>");
    assert_eq!(run(&unequal), Ok(Value::Int(0)));
    // min and max of [3, 5] and [4, 1] are [3, 1] and [4, 5]; the product of [4, 5, 3] is 60
    let r = run_dynamic(
        " %a = func.call @two(%c3, %c5) : (index, index) -> tensor<?xindex>
 %b = func.call @two(%c4, %c1) : (index, index) -> tensor<?xindex>
 %lo = shape.min %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
 %hi = shape.max %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
 %l1 = shape.get_extent %lo, %c1 : tensor<?xindex>, index -> index
 %h1 = shape.get_extent %hi, %c1 : tensor<?xindex>, index -> index
 %p = func.call @three(%c4, %c5, %c3) : (index, index, index) -> tensor<?xindex>
 %n = shape.num_elements %p : tensor<?xindex> -> index
 %k = arith.constant 1000 : index
 %k2 = arith.constant 100 : index
 %x = arith.muli %n, %k : index
 %y = arith.muli %h1, %k2 : index
 %z = arith.addi %x, %y : index
 %w = arith.addi %z, %l1 : index
 func.return %w : index",
    );
    assert_eq!(r, Ok(Value::Int(60501)));
}
