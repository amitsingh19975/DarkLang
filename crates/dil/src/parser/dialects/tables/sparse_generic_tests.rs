//! `linalg.generic` on sparse tensors, with `unary`, `binary`, `reduce` and `select`.

use crate::vm::{Value, Vm};

fn run(src: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(src)?;
    vm.call("run", &[])
}

/// A sparse vector of 5 with 2.0 at 1 and 4.0 at 3 (`%a`), and 1.0 at 0 and 4.0 at 3 (`%b`).
const VECTORS: &str = "#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @sum(%t: tensor<5xf64, #SV>) -> f64 {
  %v = sparse_tensor.values %t : tensor<5xf64, #SV> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %v, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %v[%i] : memref<?xf64>
    %b = arith.addf %a, %x : f64
    scf.yield %b : f64
  }
  %e = sparse_tensor.number_of_entries %t : tensor<5xf64, #SV>
  %ei = arith.index_cast %e : index to i64
  %ef = arith.sitofp %ei : i64 to f64
  %h = arith.constant 100.0 : f64
  %eh = arith.mulf %ef, %h : f64
  %r = arith.addf %s, %eh : f64
  func.return %r : f64
}
func.func @run() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %ca = arith.constant dense<[1, 3]> : tensor<2xindex>
  %va = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %a = sparse_tensor.assemble (%pos, %ca), %va : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SV>
  %cb = arith.constant dense<[0, 3]> : tensor<2xindex>
  %vb = arith.constant dense<[1.0, 4.0]> : tensor<2xf64>
  %b = sparse_tensor.assemble (%pos, %cb), %vb : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SV>
";

const ONE: &str = "{indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]}";
const TWO: &str = "{indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]}";

fn vector_program(body: &str) -> String {
    format!("{VECTORS}  %c = tensor.empty() : tensor<5xf64, #SV>\n{body}\n  %r = func.call @sum(%o) : (tensor<5xf64, #SV>) -> f64\n  func.return %r : f64\n}}")
}

#[test]
fn unary_present_changes_the_stored_values_only() {
    let src = vector_program(&format!(
        "  %o = linalg.generic {ONE} ins(%a : tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64):
    %res = sparse_tensor.unary %x : f64 to f64
      present={{
      ^bb0(%arg: f64):
        %one = arith.constant 1.0 : f64
        %s = arith.addf %arg, %one : f64
        sparse_tensor.yield %s : f64
      }}
      absent={{}}
    linalg.yield %res : f64
  }}"
    ));
    // two entries, 3.0 and 5.0
    assert_eq!(run(&src), Ok(Value::Float(208.0)));
}

#[test]
fn unary_absent_fills_what_is_not_stored() {
    let src = vector_program(&format!(
        "  %o = linalg.generic {ONE} ins(%a : tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64):
    %res = sparse_tensor.unary %x : f64 to f64
      present={{
      ^bb0(%arg: f64):
        sparse_tensor.yield %arg : f64
      }}
      absent={{
        %m = arith.constant -1.0 : f64
        sparse_tensor.yield %m : f64
      }}
    linalg.yield %res : f64
  }}"
    ));
    // all five are stored: -1, 2, -1, 4, -1
    assert_eq!(run(&src), Ok(Value::Float(500.0 + 3.0)));
}

#[test]
fn binary_union_of_two_vectors() {
    let src = vector_program(&format!(
        "  %o = linalg.generic {TWO} ins(%a, %b : tensor<5xf64, #SV>, tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64, %z: f64):
    %res = sparse_tensor.binary %x, %y : f64, f64 to f64
      overlap={{
      ^bb0(%p: f64, %q: f64):
        %s = arith.addf %p, %q : f64
        sparse_tensor.yield %s : f64
      }}
      left=identity
      right={{
      ^bb0(%q: f64):
        %n = arith.negf %q : f64
        sparse_tensor.yield %n : f64
      }}
    linalg.yield %res : f64
  }}"
    ));
    // 0: only b: -1, 1: only a: 2, 3: both: 8, three entries
    assert_eq!(run(&src), Ok(Value::Float(300.0 + 9.0)));
}

#[test]
fn binary_with_empty_sides_is_the_intersection() {
    let src = vector_program(&format!(
        "  %o = linalg.generic {TWO} ins(%a, %b : tensor<5xf64, #SV>, tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64, %z: f64):
    %res = sparse_tensor.binary %x, %y : f64, f64 to f64
      overlap={{
      ^bb0(%p: f64, %q: f64):
        %s = arith.mulf %p, %q : f64
        sparse_tensor.yield %s : f64
      }}
      left={{}}
      right={{}}
    linalg.yield %res : f64
  }}"
    ));
    assert_eq!(run(&src), Ok(Value::Float(100.0 + 16.0)));
}

#[test]
fn select_keeps_what_the_region_accepts() {
    let src = vector_program(&format!(
        "  %o = linalg.generic {ONE} ins(%a : tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64):
    %res = sparse_tensor.select %x : f64 {{
      ^bb0(%arg: f64):
        %t = arith.constant 3.0 : f64
        %keep = arith.cmpf uge, %arg, %t : f64
        sparse_tensor.yield %keep : i1
    }}
    linalg.yield %res : f64
  }}"
    ));
    // only 4.0 stays
    assert_eq!(run(&src), Ok(Value::Float(104.0)));
}

#[test]
fn plain_arithmetic_stores_a_product_where_both_are_and_a_sum_where_either_is() {
    let product = vector_program(&format!(
        "  %o = linalg.generic {TWO} ins(%a, %b : tensor<5xf64, #SV>, tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64, %z: f64):
    %r = arith.mulf %x, %y : f64
    linalg.yield %r : f64
  }}"
    ));
    assert_eq!(run(&product), Ok(Value::Float(100.0 + 16.0)));
    let sum = vector_program(&format!(
        "  %o = linalg.generic {TWO} ins(%a, %b : tensor<5xf64, #SV>, tensor<5xf64, #SV>) outs(%c : tensor<5xf64, #SV>) -> tensor<5xf64, #SV> {{
  ^bb0(%x: f64, %y: f64, %z: f64):
    %r = arith.addf %x, %y : f64
    linalg.yield %r : f64
  }}"
    ));
    // 1.0, 2.0 and 8.0
    assert_eq!(run(&sum), Ok(Value::Float(300.0 + 11.0)));
}

#[test]
fn a_custom_reduction_folds_the_stored_values_of_each_row() {
    let src = "#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @run() -> f64 {
  %pos = arith.constant dense<[0, 2, 3]> : tensor<3xindex>
  %crd = arith.constant dense<[0, 1, 2]> : tensor<3xindex>
  %val = arith.constant dense<[2.0, 3.0, 4.0]> : tensor<3xf64>
  %a = sparse_tensor.assemble (%pos, %crd), %val : (tensor<3xindex>, tensor<3xindex>), tensor<3xf64> to tensor<2x3xf64, #CSR>
  %c = tensor.empty() : tensor<2xf64, #SV>
  %one = arith.constant 1.0 : f64
  %o = linalg.generic {indexing_maps = [#affine.map<(d0, d1) -> (d0, d1)>, #affine.map<(d0, d1) -> (d0)>], iterator_types = [\"parallel\", \"reduction\"]} ins(%a : tensor<2x3xf64, #CSR>) outs(%c : tensor<2xf64, #SV>) -> tensor<2xf64, #SV> {
  ^bb0(%x: f64, %acc: f64):
    %res = sparse_tensor.reduce %acc, %x, %one : f64 {
      ^bb0(%p: f64, %q: f64):
        %m = arith.mulf %p, %q : f64
        sparse_tensor.yield %m : f64
    }
    linalg.yield %res : f64
  }
  %n = sparse_tensor.number_of_entries %o : tensor<2xf64, #SV>
  %v = sparse_tensor.values %o : tensor<2xf64, #SV> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %x0 = memref.load %v[%c0] : memref<?xf64>
  %x1 = memref.load %v[%c1] : memref<?xf64>
  %ni = arith.index_cast %n : index to i64
  %nf = arith.sitofp %ni : i64 to f64
  %h = arith.constant 100.0 : f64
  %t = arith.mulf %nf, %h : f64
  %s = arith.addf %x0, %x1 : f64
  %r = arith.addf %s, %t : f64
  func.return %r : f64
}";
    // row 0: 2 * 3 = 6, row 1: 4; two entries
    assert_eq!(run(src), Ok(Value::Float(210.0)));
}

#[test]
fn a_sparse_input_is_summed_into_a_dense_scalar_with_the_index_of_each_point() {
    let src = format!(
        "{VECTORS}  %z = arith.constant dense<0.0> : tensor<f64>
  %o = linalg.generic {{indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> ()>], iterator_types = [\"reduction\"]}} ins(%a : tensor<5xf64, #SV>) outs(%z : tensor<f64>) -> tensor<f64> {{
  ^bb0(%x: f64, %acc: f64):
    %i = linalg.index 0 : index
    %ii = arith.index_cast %i : index to i64
    %f = arith.sitofp %ii : i64 to f64
    %w = arith.mulf %x, %f : f64
    %s = arith.addf %acc, %w : f64
    linalg.yield %s : f64
  }}
  %r = tensor.extract %o[] : tensor<f64>
  func.return %r : f64
}}"
    );
    // 2.0 * 1 + 4.0 * 3
    assert_eq!(run(&src), Ok(Value::Float(14.0)));
}
