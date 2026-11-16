//! The `sparse_tensor` ops that build, move and reshape storage.

use crate::vm::{Value, Vm};

fn run(src: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(src)?;
    vm.call("run", &[])
}

const COO: &str = "#COO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
";

#[test]
fn coordinates_buffer_is_the_interleaved_coordinates() {
    let src = format!(
        "{COO}func.func @run() -> index {{
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[0, 0], [1, 2], [1, 3]]> : tensor<3x2xindex>
  %values = arith.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #COO>
  %b = sparse_tensor.coordinates_buffer %s : tensor<3x4xf64, #COO> to memref<?xindex>
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c10 = arith.constant 10 : index
  %x = memref.load %b[%c3] : memref<?xindex>
  %y = memref.load %b[%c5] : memref<?xindex>
  %z = arith.muli %y, %c10 : index
  %r = arith.addi %x, %z : index
  func.return %r : index
}}"
    );
    // (1, 2) is the second entry: [0, 0, 1, 2, 1, 3]
    assert_eq!(run(&src), Ok(Value::Int(2 + 30)));
}

#[test]
fn crd_translate_goes_between_dimensions_and_levels() {
    let src = "#BSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 floordiv 2 : dense, d1 floordiv 2 : compressed, d0 mod 2 : dense, d1 mod 2 : dense) }>
func.func @run() -> index {
  %d0 = arith.constant 3 : index
  %d1 = arith.constant 5 : index
  %l0, %l1, %l2, %l3 = sparse_tensor.crd_translate dim_to_lvl [%d0, %d1] as #BSR : index, index, index, index
  %a, %b = sparse_tensor.crd_translate lvl_to_dim [%l0, %l1, %l2, %l3] as #BSR : index, index
  %c1000 = arith.constant 1000 : index
  %c100 = arith.constant 100 : index
  %c10 = arith.constant 10 : index
  %t0 = arith.muli %l0, %c1000 : index
  %t1 = arith.muli %l1, %c100 : index
  %t2 = arith.muli %l2, %c10 : index
  %s0 = arith.addi %t0, %t1 : index
  %s1 = arith.addi %s0, %t2 : index
  %s2 = arith.addi %s1, %l3 : index
  %e0 = arith.muli %a, %c10 : index
  %e1 = arith.addi %e0, %b : index
  %c10000 = arith.constant 10000 : index
  %big = arith.muli %e1, %c10000 : index
  %r = arith.addi %big, %s2 : index
  func.return %r : index
}";
    // levels (1, 2, 1, 1) and back to (3, 5)
    assert_eq!(run(src), Ok(Value::Int(35 * 10000 + 1211)));
}

#[test]
fn concatenate_puts_the_inputs_one_after_the_other() {
    let src = format!(
        "{COO}func.func @run() -> f32 {{
  %pa = arith.constant dense<[0, 1, 2]> : tensor<3xindex>
  %ca = arith.constant dense<[2, 0]> : tensor<2xindex>
  %va = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %a = sparse_tensor.assemble (%pa, %ca), %va : (tensor<3xindex>, tensor<2xindex>), tensor<2xf32> to tensor<2x3xf32, #CSR>
  %b = sparse_tensor.assemble (%pa, %ca), %va : (tensor<3xindex>, tensor<2xindex>), tensor<2xf32> to tensor<2x3xf32, #CSR>
  %c = sparse_tensor.concatenate %a, %b dimension = 0 : tensor<2x3xf32, #CSR>, tensor<2x3xf32, #CSR> to tensor<4x3xf32, #CSR>
  %n = sparse_tensor.number_of_entries %c : tensor<4x3xf32, #CSR>
  %i3 = arith.constant 3 : index
  %i0 = arith.constant 0 : index
  %x = tensor.extract %c[%i3, %i0] : tensor<4x3xf32, #CSR>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %r = arith.addf %nf, %x : f32
  func.return %r : f32
}}"
    );
    // four entries; the element (3, 0) is the second row of the second input: 2.0
    assert_eq!(run(&src), Ok(Value::Float(6.0)));
}

#[test]
fn push_back_grows_the_buffer() {
    let src = "func.func @run() -> index {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c7 = arith.constant 7 : index
  %buf = memref.alloc(%c2) : memref<?xindex>
  %z = arith.constant 0 : index
  memref.store %c3, %buf[%z] : memref<?xindex>
  %o = arith.constant 1 : index
  memref.store %c3, %buf[%o] : memref<?xindex>
  %out, %size = sparse_tensor.push_back %c2, %buf, %c7, %c3 : index, memref<?xindex>, index, index
  %c4 = arith.constant 4 : index
  %x = memref.load %out[%c4] : memref<?xindex>
  %cap = memref.dim %out, %z : memref<?xindex>
  %a = arith.addi %x, %size : index
  %big = arith.cmpi uge, %cap, %size : index
  %flag = arith.extui %big : i1 to i64
  %fi = arith.index_cast %flag : i64 to index
  %r = arith.addi %a, %fi : index
  memref.dealloc %out : memref<?xindex>
  func.return %r : index
}";
    // the fifth element is 7, the size is 5, and the capacity is enough
    assert_eq!(run(src), Ok(Value::Int(7 + 5 + 1)));
}

#[test]
fn sort_orders_the_entries_and_moves_the_ys_along() {
    let src = "func.func @run() -> f32 {
  %c3 = arith.constant 3 : index
  %c6 = arith.constant 6 : index
  %xy = memref.alloc(%c6) : memref<?xindex>
  %ys = memref.alloc(%c3) : memref<?xf32>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index
  %i3 = arith.constant 3 : index
  %i4 = arith.constant 4 : index
  %i5 = arith.constant 5 : index
  memref.store %c3, %xy[%i0] : memref<?xindex>
  memref.store %i1, %xy[%i1] : memref<?xindex>
  memref.store %i1, %xy[%i2] : memref<?xindex>
  memref.store %i2, %xy[%i3] : memref<?xindex>
  memref.store %i1, %xy[%i4] : memref<?xindex>
  memref.store %i1, %xy[%i5] : memref<?xindex>
  %f30 = arith.constant 30.0 : f32
  %f20 = arith.constant 20.0 : f32
  %f10 = arith.constant 10.0 : f32
  memref.store %f30, %ys[%i0] : memref<?xf32>
  memref.store %f20, %ys[%i1] : memref<?xf32>
  memref.store %f10, %ys[%i2] : memref<?xf32>
  sparse_tensor.sort insertion_sort_stable %c3, %xy jointly %ys perm_map = #affine.map<(d0, d1) -> (d0, d1)> : memref<?xindex> jointly memref<?xf32>
  %y0 = memref.load %ys[%i0] : memref<?xf32>
  %y2 = memref.load %ys[%i2] : memref<?xf32>
  %x0 = memref.load %xy[%i0] : memref<?xindex>
  %x5 = memref.load %xy[%i3] : memref<?xindex>
  %sum = arith.addi %x0, %x5 : index
  %si = arith.index_cast %sum : index to i32
  %sf = arith.sitofp %si : i32 to f32
  %a = arith.addf %y0, %y2 : f32
  %r = arith.addf %a, %sf : f32
  memref.dealloc %xy : memref<?xindex>
  memref.dealloc %ys : memref<?xf32>
  func.return %r : f32
}";
    // sorted (1, 1) (1, 2) (3, 1) with ys 10 20 30: 10 + 30, and xy[0] + xy[3] = 1 + 2
    assert_eq!(run(src), Ok(Value::Float(43.0)));
}

#[test]
fn sort_by_a_permuted_key_compares_the_second_element_first() {
    let src = "func.func @run() -> index {
  %c3 = arith.constant 3 : index
  %c6 = arith.constant 6 : index
  %xy = memref.alloc(%c6) : memref<?xindex>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index
  %i3 = arith.constant 3 : index
  %i4 = arith.constant 4 : index
  %i5 = arith.constant 5 : index
  memref.store %c3, %xy[%i0] : memref<?xindex>
  memref.store %i1, %xy[%i1] : memref<?xindex>
  memref.store %i1, %xy[%i2] : memref<?xindex>
  memref.store %i2, %xy[%i3] : memref<?xindex>
  memref.store %i2, %xy[%i4] : memref<?xindex>
  memref.store %i0, %xy[%i5] : memref<?xindex>
  sparse_tensor.sort quick_sort %c3, %xy perm_map = #affine.map<(d0, d1) -> (d1, d0)> : memref<?xindex>
  %a = memref.load %xy[%i0] : memref<?xindex>
  %b = memref.load %xy[%i1] : memref<?xindex>
  %c10 = arith.constant 10 : index
  %t = arith.muli %a, %c10 : index
  %r = arith.addi %t, %b : index
  memref.dealloc %xy : memref<?xindex>
  func.return %r : index
}";
    // keys are the second elements 1, 2, 0: the entry (2, 0) comes first
    assert_eq!(run(src), Ok(Value::Int(20)));
}

#[test]
fn expand_and_compress_insert_a_row_through_a_workspace() {
    let src = format!(
        "{COO}func.func @run() -> f32 {{
  %e = tensor.empty() : tensor<3x4xf32, #CSR>
  %values, %filled, %added, %count = sparse_tensor.expand %e : tensor<3x4xf32, #CSR> to memref<?xf32>, memref<?xi1>, memref<?xindex>
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %five = arith.constant 5.0 : f32
  %yes = arith.constant true
  memref.store %five, %values[%c2] : memref<?xf32>
  memref.store %yes, %filled[%c2] : memref<?xi1>
  memref.store %c2, %added[%c0] : memref<?xindex>
  %t = sparse_tensor.compress %values, %filled, %added, %c1 into %e[%c1] : memref<?xf32>, memref<?xi1>, memref<?xindex>, tensor<3x4xf32, #CSR>
  %n = sparse_tensor.number_of_entries %t : tensor<3x4xf32, #CSR>
  %x = tensor.extract %t[%c1, %c2] : tensor<3x4xf32, #CSR>
  %left = memref.load %values[%c2] : memref<?xf32>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %hundred = arith.constant 100.0 : f32
  %big = arith.mulf %nf, %hundred : f32
  %a = arith.addf %big, %x : f32
  %r = arith.addf %a, %left : f32
  func.return %r : f32
}}"
    );
    // one entry (100), its value 5, and the workspace reset to 0
    assert_eq!(run(&src), Ok(Value::Float(105.0)));
}

#[test]
fn slice_offsets_and_strides_are_what_the_encoding_says() {
    let src = "#S = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed), dimSlices = ((1, 4, 2), (0, 3, 1)) }>
func.func @f(%t: tensor<4x3xf32, #S>) -> index {
  %o0 = sparse_tensor.slice.offset %t at 0 : tensor<4x3xf32, #S>
  %s0 = sparse_tensor.slice.stride %t at 0 : tensor<4x3xf32, #S>
  %s1 = sparse_tensor.slice.stride %t at 1 : tensor<4x3xf32, #S>
  %c100 = arith.constant 100 : index
  %c10 = arith.constant 10 : index
  %a = arith.muli %o0, %c100 : index
  %b = arith.muli %s0, %c10 : index
  %c = arith.addi %a, %b : index
  %r = arith.addi %c, %s1 : index
  func.return %r : index
}
func.func @run() -> index {
  %d = arith.constant dense<0.0> : tensor<4x3xf32>
  %s = sparse_tensor.convert %d : tensor<4x3xf32> to tensor<4x3xf32, #S>
  %r = func.call @f(%s) : (tensor<4x3xf32, #S>) -> index
  func.return %r : index
}";
    assert_eq!(run(src), Ok(Value::Int(100 + 20 + 1)));
}

#[test]
fn reorder_coo_keeps_the_entries_in_the_encoding_of_the_result() {
    let src = format!(
        "{COO}#Sorted = #sparse_tensor.encoding<{{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton(nonordered)) }}>
func.func @run() -> index {{
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[1, 3], [0, 0], [1, 2]]> : tensor<3x2xindex>
  %values = arith.constant dense<[3.0, 1.0, 2.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #Sorted>
  %o = sparse_tensor.reorder_coo quick_sort %s : tensor<3x4xf64, #Sorted> to tensor<3x4xf64, #COO>
  %b = sparse_tensor.coordinates_buffer %o : tensor<3x4xf64, #COO> to memref<?xindex>
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %x = memref.load %b[%c1] : memref<?xindex>
  %y = memref.load %b[%c3] : memref<?xindex>
  %ten = arith.constant 10 : index
  %t = arith.muli %y, %ten : index
  %r = arith.addi %t, %x : index
  func.return %r : index
}}"
    );
    // storage order is sorted: (0, 0) (1, 2) (1, 3): the buffer is [0, 0, 1, 2, 1, 3]
    assert_eq!(run(&src), Ok(Value::Int(20)));
}

#[test]
fn print_writes_the_storage() {
    let src = format!(
        "{COO}func.func @run() -> index {{
  %d = arith.constant dense<[[0.0, 1.0], [2.0, 0.0]]> : tensor<2x2xf32>
  %s = sparse_tensor.convert %d : tensor<2x2xf32> to tensor<2x2xf32, #CSR>
  sparse_tensor.print %s : tensor<2x2xf32, #CSR>
  %r = arith.constant 7 : index
  func.return %r : index
}}"
    );
    assert_eq!(run(&src), Ok(Value::Int(7)));
}

#[test]
fn a_storage_specifier_holds_sizes_by_kind_and_level() {
    let src = format!(
        "{COO}func.func @run() -> index {{
  %s0 = sparse_tensor.storage_specifier.init : !sparse_tensor.storage_specifier<#CSR>
  %c7 = arith.constant 7 : index
  %c9 = arith.constant 9 : index
  %s1 = sparse_tensor.storage_specifier.set %s0 lvl_sz at 1 with %c7 : !sparse_tensor.storage_specifier<#CSR>
  %s2 = sparse_tensor.storage_specifier.set %s1 val_mem_sz with %c9 : !sparse_tensor.storage_specifier<#CSR>
  %a = sparse_tensor.storage_specifier.get %s2 lvl_sz at 1 : !sparse_tensor.storage_specifier<#CSR>
  %b = sparse_tensor.storage_specifier.get %s2 val_mem_sz : !sparse_tensor.storage_specifier<#CSR>
  %z = sparse_tensor.storage_specifier.get %s0 lvl_sz at 1 : !sparse_tensor.storage_specifier<#CSR>
  %c100 = arith.constant 100 : index
  %c10 = arith.constant 10 : index
  %x = arith.muli %a, %c100 : index
  %y = arith.muli %b, %c10 : index
  %t = arith.addi %x, %y : index
  %r = arith.addi %t, %z : index
  func.return %r : index
}}"
    );
    // the old specifier is unchanged
    assert_eq!(run(&src), Ok(Value::Int(700 + 90)));
}

#[test]
fn iterate_visits_the_nodes_of_a_level_with_their_coordinates_and_values() {
    let src = "#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
func.func @run() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %crd = arith.constant dense<[1, 3]> : tensor<2xindex>
  %val = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %t = sparse_tensor.assemble (%pos, %crd), %val : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SV>
  %space = sparse_tensor.extract_iteration_space %t lvls = 0 : tensor<5xf64, #SV> -> !sparse_tensor.iter_space<#SV, lvls = 0>
  %z = arith.constant 0.0 : f64
  %r = \"sparse_tensor.iterate\"(%space, %z) <{crdUsedLvls = 1 : i64}> ({
  ^bb0(%it: !sparse_tensor.iterator<#SV, lvls = 0>, %c: index, %acc: f64):
    %v = sparse_tensor.extract_value %t at %it : tensor<5xf64, #SV>, !sparse_tensor.iterator<#SV, lvls = 0>
    %ci = arith.index_cast %c : index to i64
    %cf = arith.sitofp %ci : i64 to f64
    %w = arith.mulf %v, %cf : f64
    %n = arith.addf %acc, %w : f64
    \"sparse_tensor.yield\"(%n) : (f64) -> ()
  }) : (!sparse_tensor.iter_space<#SV, lvls = 0>, f64) -> f64
  func.return %r : f64
}";
    // 2.0 * 1 + 4.0 * 3
    assert_eq!(run(src), Ok(Value::Float(14.0)));
}
