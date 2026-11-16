//! `sparse_tensor` on tensors whose contents are not known where the op is: parameters, results, loop-carried values.

use crate::vm::{Value, Vm};

fn run(src: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(src)?;
    vm.call("run", &[])
}

const CSR: &str = "#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>\n";

#[test]
fn an_explicit_zero_stays_stored_through_calls_and_loops() {
    let src = format!(
        "{CSR}func.func @id(%a: tensor<3x4xf32, #CSR>) -> tensor<3x4xf32, #CSR> {{
  func.return %a : tensor<3x4xf32, #CSR>
}}
func.func @run() -> f32 {{
  %pos = arith.constant dense<[0, 1, 3, 4]> : tensor<4xindex>
  %crd = arith.constant dense<[1, 0, 3, 3]> : tensor<4xindex>
  %val = arith.constant dense<[0.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %s = sparse_tensor.assemble (%pos, %crd), %val : (tensor<4xindex>, tensor<4xindex>), tensor<4xf32> to tensor<3x4xf32, #CSR>
  %t = func.call @id(%s) : (tensor<3x4xf32, #CSR>) -> tensor<3x4xf32, #CSR>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %u = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %t) -> (tensor<3x4xf32, #CSR>) {{
    scf.yield %a : tensor<3x4xf32, #CSR>
  }}
  %n = sparse_tensor.number_of_entries %u : tensor<3x4xf32, #CSR>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  func.return %nf : f32
}}"
    );
    // four entries, one of them an explicit zero
    assert_eq!(run(&src), Ok(Value::Float(4.0)));
}

#[test]
fn a_dense_tensor_drops_its_zeros_when_it_becomes_sparse() {
    let src = format!(
        "{CSR}func.func @run() -> f32 {{
  %d = arith.constant dense<[[0.0, 1.0], [0.0, 0.0], [2.0, 0.0]]> : tensor<3x2xf32>
  %s = sparse_tensor.convert %d : tensor<3x2xf32> to tensor<3x2xf32, #CSR>
  %n = sparse_tensor.number_of_entries %s : tensor<3x2xf32, #CSR>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  func.return %nf : f32
}}"
    );
    assert_eq!(run(&src), Ok(Value::Float(2.0)));
}

#[test]
fn a_coo_region_assembles_and_disassembles_one_interleaved_coordinates_array() {
    let src = "#COO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
func.func @run() -> f64 {
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[0, 0], [1, 2], [1, 3]]> : tensor<3x2xindex>
  %values = arith.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #COO>
  %op = arith.constant dense<[0, 0]> : tensor<2xindex>
  %oi = arith.constant dense<[[0, 0], [0, 0], [0, 0]]> : tensor<3x2xindex>
  %od = arith.constant dense<[0.0, 0.0, 0.0]> : tensor<3xf64>
  %p, %c, %v, %pl, %cl, %vl = sparse_tensor.disassemble %s : tensor<3x4xf64, #COO> out_lvls(%op, %oi : tensor<2xindex>, tensor<3x2xindex>) out_vals(%od : tensor<3xf64>) -> (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64>, (index, index), index
  %i2 = arith.constant 2 : index
  %i1 = arith.constant 1 : index
  %k = tensor.extract %c[%i2, %i1] : tensor<3x2xindex>
  %n = arith.addi %cl, %k : index
  %ni = arith.index_cast %n : index to i64
  %nf = arith.sitofp %ni : i64 to f64
  %x = tensor.extract %v[%i2] : tensor<3xf64>
  %r = arith.addf %nf, %x : f64
  func.return %r : f64
}";
    // the coordinates array has 6 elements and its last is 3; the last value is 3.0
    assert_eq!(run(src), Ok(Value::Float(12.0)));
}

#[test]
fn a_tensor_of_dynamic_shape_has_storage_too() {
    let src = format!(
        "{CSR}func.func @mk(%d: tensor<?x?xf32>) -> tensor<?x?xf32, #CSR> {{
  %s = sparse_tensor.convert %d : tensor<?x?xf32> to tensor<?x?xf32, #CSR>
  func.return %s : tensor<?x?xf32, #CSR>
}}
func.func @run() -> f32 {{
  %k = arith.constant dense<[[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]]> : tensor<2x3xf32>
  %d = tensor.cast %k : tensor<2x3xf32> to tensor<?x?xf32>
  %s = func.call @mk(%d) : (tensor<?x?xf32>) -> tensor<?x?xf32, #CSR>
  %n = sparse_tensor.number_of_entries %s : tensor<?x?xf32, #CSR>
  %p = sparse_tensor.positions %s level = 1 : tensor<?x?xf32, #CSR> to memref<?xindex>
  %c2 = arith.constant 2 : index
  %e = memref.load %p[%c2] : memref<?xindex>
  %t = arith.addi %n, %e : index
  %ti = arith.index_cast %t : index to i32
  %tf = arith.sitofp %ti : i32 to f32
  func.return %tf : f32
}}"
    );
    // three entries, and the positions end at 3
    assert_eq!(run(&src), Ok(Value::Float(6.0)));
}

#[test]
fn a_tensor_of_more_than_256_elements_is_written_out() {
    let n = 300;
    let elems: Vec<String> = (0..n).map(|i| format!("%e{i}")).collect();
    let mut src = String::from("func.func @run() -> f32 {\n");
    for i in 0..n {
        src += &format!("  %e{i} = arith.constant {i}.0 : f32\n");
    }
    src += &format!("  %t = tensor.from_elements {} : tensor<{n}xf32>\n", elems.join(", "));
    src += "  %big = arith.constant 2.5 : f32\n  %s = tensor.splat %big : tensor<64x64xf32>\n  %i = arith.constant 299 : index\n  %j = arith.constant 63 : index\n";
    src += "  %a = tensor.extract %t[%i] : tensor<300xf32>\n  %b = tensor.extract %s[%j, %j] : tensor<64x64xf32>\n  %r = arith.addf %a, %b : f32\n  func.return %r : f32\n}";
    assert_eq!(run(&src), Ok(Value::Float(299.0 + 2.5)));
}
