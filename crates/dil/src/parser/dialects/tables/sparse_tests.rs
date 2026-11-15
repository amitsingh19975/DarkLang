use crate::{
    testing::convert::dump,
    vm::{Value, Vm},
};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

const CSR: &str = "#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>\n";

#[test]
fn the_encoding_is_read_on_a_tensor_type() {
    let t = dump(&format!("{CSR}func.func @f(%a: tensor<4x4xf32, #CSR>) -> tensor<4x4xf32, #CSR> {{\n func.return %a : tensor<4x4xf32, #CSR>\n}}"));
    assert!(t.contains("sparse_tensor.encoding"), "{t}");
}

/// A 3x4 matrix in CSR: [[0 1 0 0] [2 0 0 3] [0 0 0 4]]
fn csr_matrix() -> String {
    format!(
        "{CSR}func.func @run() -> f32 {{
  %pos = arith.constant dense<[0, 1, 3, 4]> : tensor<4xindex>
  %crd = arith.constant dense<[1, 0, 3, 3]> : tensor<4xindex>
  %val = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %s = sparse_tensor.assemble (%pos, %crd), %val : (tensor<4xindex>, tensor<4xindex>), tensor<4xf32> to tensor<3x4xf32, #CSR>
"
    )
}

#[test]
fn values_positions_and_coordinates_of_a_csr_tensor() {
    let src = csr_matrix()
        + "  %v = sparse_tensor.values %s : tensor<3x4xf32, #CSR> to memref<?xf32>
  %p = sparse_tensor.positions %s level = 1 : tensor<3x4xf32, #CSR> to memref<?xindex>
  %c = sparse_tensor.coordinates %s level = 1 : tensor<3x4xf32, #CSR> to memref<?xindex>
  %i2 = arith.constant 2 : index
  %i3 = arith.constant 3 : index
  %x = memref.load %v[%i3] : memref<?xf32>
  %q = memref.load %p[%i2] : memref<?xindex>
  %k = memref.load %c[%i2] : memref<?xindex>
  %qf = arith.index_cast %q : index to i64
  %kf = arith.index_cast %k : index to i64
  %qq = arith.sitofp %qf : i64 to f32
  %kk = arith.sitofp %kf : i64 to f32
  %a = arith.addf %x, %qq : f32
  %b = arith.addf %a, %kk : f32
  func.return %b : f32
}";
    // values[3] = 4.0, positions[2] = 3, coordinates[2] = 3
    assert_eq!(run(&src), Ok(Value::Float(10.0)));
}

#[test]
fn the_number_of_entries_is_the_stored_ones() {
    let src = csr_matrix()
        + "  %n = sparse_tensor.number_of_entries %s : tensor<3x4xf32, #CSR>
  %r = sparse_tensor.lvl %s, %c1 : tensor<3x4xf32, #CSR>
  %t = arith.addi %n, %r : index
  %f = arith.index_cast %t : index to i32
  %g = arith.sitofp %f : i32 to f32
  func.return %g : f32
}"
            .replace("%c1", "%one")
            .replace("  %r = ", "  %one = arith.constant 1 : index\n  %r = ")
            .as_str();
    // 4 entries, and level 1 is 4 wide
    assert_eq!(run(&src), Ok(Value::Float(8.0)));
}

#[test]
fn foreach_visits_the_entries_in_storage_order_with_dimension_coordinates() {
    let src = csr_matrix()
        + "  %z = arith.constant 0.0 : f32
  %sum = sparse_tensor.foreach in %s init(%z) : tensor<3x4xf32, #CSR>, f32 -> f32 do {
  ^bb0(%i: index, %j: index, %x: f32, %acc: f32):
    %ii = arith.index_cast %i : index to i32
    %jj = arith.index_cast %j : index to i32
    %fi = arith.sitofp %ii : i32 to f32
    %fj = arith.sitofp %jj : i32 to f32
    %w = arith.mulf %x, %fi : f32
    %w2 = arith.addf %w, %fj : f32
    %n = arith.addf %acc, %w2 : f32
    sparse_tensor.yield %n : f32
  }
  func.return %sum : f32
}";
    // (0,1)=1: 0+1; (1,0)=2: 2+0; (1,3)=3: 3+3; (2,3)=4: 8+3
    assert_eq!(run(&src), Ok(Value::Float(1.0 + 2.0 + 6.0 + 11.0)));
}

#[test]
fn convert_between_formats_changes_the_storage_and_not_the_tensor() {
    let src = "#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
#CSC = #sparse_tensor.encoding<{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }>
func.func @run() -> f32 {
  %pos = arith.constant dense<[0, 1, 3, 4]> : tensor<4xindex>
  %crd = arith.constant dense<[1, 0, 3, 3]> : tensor<4xindex>
  %val = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %s = sparse_tensor.assemble (%pos, %crd), %val : (tensor<4xindex>, tensor<4xindex>), tensor<4xf32> to tensor<3x4xf32, #CSR>
  %t = sparse_tensor.convert %s : tensor<3x4xf32, #CSR> to tensor<3x4xf32, #CSC>
  %v = sparse_tensor.values %t : tensor<3x4xf32, #CSC> to memref<?xf32>
  %p = sparse_tensor.positions %t level = 1 : tensor<3x4xf32, #CSC> to memref<?xindex>
  %i0 = arith.constant 0 : index
  %i4 = arith.constant 4 : index
  %first = memref.load %v[%i0] : memref<?xf32>
  %last = memref.load %p[%i4] : memref<?xindex>
  %l = arith.index_cast %last : index to i32
  %lf = arith.sitofp %l : i32 to f32
  %r = arith.addf %first, %lf : f32
  func.return %r : f32
}";
    // by column the first stored value is the one at (1, 0) = 2.0, and the positions end at 4
    assert_eq!(run(src), Ok(Value::Float(6.0)));
}

#[test]
fn disassemble_gives_back_what_assemble_took() {
    let src = csr_matrix()
        + "  %op = arith.constant dense<[0, 0, 0, 0]> : tensor<4xindex>
  %oc = arith.constant dense<[0, 0, 0, 0]> : tensor<4xindex>
  %ov = arith.constant dense<[0.0, 0.0, 0.0, 0.0]> : tensor<4xf32>
  %p, %c, %v, %pl, %cl, %vl = sparse_tensor.disassemble %s : tensor<3x4xf32, #CSR> out_lvls(%op, %oc : tensor<4xindex>, tensor<4xindex>) out_vals(%ov : tensor<4xf32>) -> (tensor<4xindex>, tensor<4xindex>), tensor<4xf32>, (index, index), index
  %i3 = arith.constant 3 : index
  %x = tensor.extract %v[%i3] : tensor<4xf32>
  %n = arith.addi %pl, %vl : index
  %m = arith.index_cast %n : index to i32
  %mf = arith.sitofp %m : i32 to f32
  %r = arith.addf %x, %mf : f32
  func.return %r : f32
}";
    // the last value 4.0, and the lengths 4 and 4
    assert_eq!(run(&src), Ok(Value::Float(12.0)));
}

#[test]
fn a_sparse_tensor_of_unknown_contents_is_the_dense_tensor() {
    // the tensor comes in as a parameter: it is carried dense, and a convert between the same shape is the identity
    let src = "#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @pass(%a: tensor<2x2xf32, #CSR>) -> tensor<2x2xf32, #CSR> {
  func.return %a : tensor<2x2xf32, #CSR>
}
func.func @run() -> f32 {
  %d = arith.constant 1.5 : f32
  %t = tensor.splat %d : tensor<2x2xf32>
  %s = sparse_tensor.convert %t : tensor<2x2xf32> to tensor<2x2xf32, #CSR>
  %u = func.call @pass(%s) : (tensor<2x2xf32, #CSR>) -> tensor<2x2xf32, #CSR>
  %i = arith.constant 1 : index
  %x = tensor.extract %u[%i, %i] : tensor<2x2xf32, #CSR>
  func.return %x : f32
}";
    assert_eq!(run(src), Ok(Value::Float(1.5)));
}

#[test]
fn has_runtime_library_is_false() {
    let src = "func.func @run() -> i32 {
  %b = sparse_tensor.has_runtime_library
  %i = arith.extui %b : i1 to i32
  func.return %i : i32
}";
    assert_eq!(run(src), Ok(Value::Int(0)));
}
