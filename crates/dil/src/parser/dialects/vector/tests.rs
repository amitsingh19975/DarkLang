//! The `vector` ops of MLIR that were added to this dialect, written as MLIR writes them and run in the VM.

use crate::vm::{Value, Vm};

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call("run", &[])
}

/// A function `@run` whose body is `body`, returning `ret` of type `ty`.
fn function(body: &str, ret: &str, ty: &str) -> String {
    format!(
        "
func.func @run() -> {ty} {{
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  %f0 = arith.constant 0.0 : f32
  %f1 = arith.constant 1.0 : f32
  %f2 = arith.constant 2.0 : f32
  %f3 = arith.constant 3.0 : f32
  %f4 = arith.constant 4.0 : f32
  %f5 = arith.constant 5.0 : f32
  %f6 = arith.constant 6.0 : f32
{body}
  func.return {ret} : {ty}
}}"
    )
}

const V4: &str = "  %v = vector.from_elements %f1, %f2, %f3, %f4 : vector<4xf32>\n";
const M23: &str = "  %m = vector.from_elements %f1, %f2, %f3, %f4, %f5, %f6 : vector<2x3xf32>\n";

#[test]
fn strided_slices_are_taken_and_put_back() {
    let take = format!("{V4}  %s = vector.extract_strided_slice %v {{offsets = [1], sizes = [2], strides = [1]}} : vector<4xf32> to vector<2xf32>\n  %x = vector.extractelement %s[%one] : vector<2xf32>");
    assert_eq!(run(&function(&take, "%x", "f32")), Ok(Value::Float(3.0)));
    let put = "  %z = vector.splat %f0 : vector<4x4xf32>\n  %s = vector.from_elements %f5, %f6 : vector<2xf32>\n  %r = vector.insert_strided_slice %s, %z {offsets = [1, 2], strides = [1]} : vector<2xf32> into vector<4x4xf32>\n  %x = vector.extract %r[1, 3] : f32 from vector<4x4xf32>";
    assert_eq!(run(&function(put, "%x", "f32")), Ok(Value::Float(6.0)));
}

#[test]
fn elements_step_vscale_and_constant_masks() {
    let split = format!("{V4}  %a, %b, %c, %d = vector.to_elements %v : vector<4xf32>");
    assert_eq!(run(&function(&split, "%c", "f32")), Ok(Value::Float(3.0)));
    let step = "  %i = vector.step : vector<4xindex>\n  %x = vector.extractelement %i[%two] : vector<4xindex>";
    assert_eq!(run(&function(step, "%x", "index")), Ok(Value::Int(2)));
    let scale = "  %n = vector.vscale";
    assert!(matches!(run(&function(scale, "%n", "index")), Ok(Value::Int(n)) if n >= 1));
    let mask = "  %m = vector.constant_mask [2] : vector<4xi1>\n  %a = vector.extractelement %m[%one] : vector<4xi1>\n  %b = vector.extractelement %m[%two] : vector<4xi1>\n  %x = arith.extui %a : i1 to i32\n  %y = arith.extui %b : i1 to i32\n  %ten = arith.constant 10 : i32\n  %xs = arith.muli %x, %ten : i32\n  %r = arith.addi %xs, %y : i32";
    assert_eq!(run(&function(mask, "%r", "i32")), Ok(Value::Int(10)));
}

#[test]
fn lanes_are_interleaved_and_deinterleaved() {
    let body = "  %a = vector.from_elements %f1, %f2 : vector<2xf32>\n  %b = vector.from_elements %f3, %f4 : vector<2xf32>\n  %i = vector.interleave %a, %b : vector<2xf32> -> vector<4xf32>\n  %x = vector.extractelement %i[%one] : vector<4xf32>";
    assert_eq!(run(&function(body, "%x", "f32")), Ok(Value::Float(3.0)));
    let back = "  %a = vector.from_elements %f1, %f2 : vector<2xf32>\n  %b = vector.from_elements %f3, %f4 : vector<2xf32>\n  %i = vector.interleave %a, %b : vector<2xf32> -> vector<4xf32>\n  %e, %o = vector.deinterleave %i : vector<4xf32> -> vector<2xf32>\n  %x = vector.extractelement %o[%one] : vector<2xf32>";
    assert_eq!(run(&function(back, "%x", "f32")), Ok(Value::Float(4.0)));
}

#[test]
fn multi_reductions_and_scans_fold_along_dimensions() {
    let rows = format!("{M23}  %acc = vector.splat %f0 : vector<2xf32>\n  %r = vector.multi_reduction <add>, %m, %acc [1] : vector<2x3xf32> to vector<2xf32>\n  %x = vector.extractelement %r[%one] : vector<2xf32>");
    assert_eq!(run(&function(&rows, "%x", "f32")), Ok(Value::Float(15.0)));
    let all = format!("{M23}  %r = vector.multi_reduction <add>, %m, %f0 [0, 1] : vector<2x3xf32> to f32");
    assert_eq!(run(&function(&all, "%r", "f32")), Ok(Value::Float(21.0)));
    let columns = format!("{M23}  %acc = vector.splat %f0 : vector<3xf32>\n  %r = vector.multi_reduction <add>, %m, %acc [0] : vector<2x3xf32> to vector<3xf32>\n  %x = vector.extractelement %r[%two] : vector<3xf32>");
    assert_eq!(run(&function(&columns, "%x", "f32")), Ok(Value::Float(9.0)));
    let scan = format!("{M23}  %init = vector.splat %f0 : vector<2xf32>\n  %r, %t = vector.scan <add>, %m, %init {{inclusive = true, reduction_dim = 1}} : vector<2x3xf32>, vector<2xf32>\n  %x = vector.extract %r[1, 1] : f32 from vector<2x3xf32>\n  %y = vector.extractelement %t[%one] : vector<2xf32>\n  %s = arith.addf %x, %y : f32");
    // row 1: 4, 9, 15: the running sum at lane 1 is 9, the total 15
    assert_eq!(run(&function(&scan, "%s", "f32")), Ok(Value::Float(24.0)));
    let exclusive = format!("{M23}  %init = vector.splat %f0 : vector<2xf32>\n  %r, %t = vector.scan <add>, %m, %init {{inclusive = false, reduction_dim = 1}} : vector<2x3xf32>, vector<2xf32>\n  %x = vector.extract %r[1, 2] : f32 from vector<2x3xf32>");
    assert_eq!(run(&function(&exclusive, "%x", "f32")), Ok(Value::Float(9.0)));
}

/// A memref of 8 floats holding 1…8, a mask with two lanes on and a pass-through of zeros.
const MEMORY: &str = "  %buf = memref.alloca() : memref<8xf32>
  %i0 = arith.constant 0 : index
  %i1 = arith.constant 1 : index
  %i2 = arith.constant 2 : index
  %i3 = arith.constant 3 : index
  %i4 = arith.constant 4 : index
  %i5 = arith.constant 5 : index
  %i6 = arith.constant 6 : index
  %i7 = arith.constant 7 : index
  %f7 = arith.constant 7.0 : f32
  %f8 = arith.constant 8.0 : f32
  memref.store %f1, %buf[%i0] : memref<8xf32>
  memref.store %f2, %buf[%i1] : memref<8xf32>
  memref.store %f3, %buf[%i2] : memref<8xf32>
  memref.store %f4, %buf[%i3] : memref<8xf32>
  memref.store %f5, %buf[%i4] : memref<8xf32>
  memref.store %f6, %buf[%i5] : memref<8xf32>
  memref.store %f7, %buf[%i6] : memref<8xf32>
  memref.store %f8, %buf[%i7] : memref<8xf32>
  %mask = vector.constant_mask [2] : vector<4xi1>
  %pass = vector.splat %f0 : vector<4xf32>
";

#[test]
fn masked_loads_and_stores_touch_only_the_lanes_that_are_on() {
    let load = format!("{MEMORY}  %v = vector.maskedload %buf[%i2], %mask, %pass : memref<8xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n  %a = vector.extractelement %v[%one] : vector<4xf32>\n  %b = vector.extractelement %v[%two] : vector<4xf32>\n  %s = arith.addf %a, %b : f32");
    // lanes 0 and 1 read buf[2] and buf[3] (3, 4); lane 2 is the pass-through 0
    assert_eq!(run(&function(&load, "%s", "f32")), Ok(Value::Float(4.0)));
    let store = format!("{MEMORY}  vector.maskedstore %buf[%i4], %mask, %pass : memref<8xf32>, vector<4xi1>, vector<4xf32>\n  %x = memref.load %buf[%i5] : memref<8xf32>\n  %y = memref.load %buf[%i6] : memref<8xf32>\n  %s = arith.addf %x, %y : f32");
    // buf[4] and buf[5] became 0; buf[6] stays 7
    assert_eq!(run(&function(&store, "%s", "f32")), Ok(Value::Float(7.0)));
}

#[test]
fn expanding_loads_and_compressing_stores_pack_the_lanes() {
    let expand = format!("{MEMORY}  %v = vector.expandload %buf[%i0], %mask, %pass : memref<8xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n  %a = vector.extractelement %v[%one] : vector<4xf32>");
    // the two lanes that are on take the next two elements in order: 1, 2
    assert_eq!(run(&function(&expand, "%a", "f32")), Ok(Value::Float(2.0)));
    let data = format!("{MEMORY}  %v = vector.from_elements %f5, %f6, %f7, %f8 : vector<4xf32>\n  %odd = arith.constant dense<[false, true, false, true]> : vector<4xi1>\n  vector.compressstore %buf[%i0], %odd, %v : memref<8xf32>, vector<4xi1>, vector<4xf32>\n  %x = memref.load %buf[%i1] : memref<8xf32>");
    // the lanes that are on (6 and 8) go to buf[0], buf[1]: buf[1] = 8
    assert_eq!(run(&function(&data, "%x", "f32")), Ok(Value::Float(8.0)));
}

#[test]
fn gathers_and_scatters_go_by_an_index_vector() {
    let index = "  %idx = vector.from_elements %i7, %i0, %i3, %i1 : vector<4xindex>\n";
    let gather = format!("{MEMORY}{index}  %on = vector.constant_mask [3] : vector<4xi1>\n  %v = vector.gather %buf[%i0][%idx], %on, %pass : memref<8xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32> into vector<4xf32>\n  %a = vector.extractelement %v[%two] : vector<4xf32>\n  %b = vector.extractelement %v[%three] : vector<4xf32>\n  %s = arith.addf %a, %b : f32");
    // lane 2 reads buf[3] = 4, lane 3 is off: the pass-through 0
    assert_eq!(run(&function(&gather, "%s", "f32")), Ok(Value::Float(4.0)));
    let scatter = format!("{MEMORY}{index}  %on = vector.constant_mask [4] : vector<4xi1>\n  %v = vector.from_elements %f5, %f6, %f7, %f8 : vector<4xf32>\n  vector.scatter %buf[%i0][%idx], %on, %v : memref<8xf32>, vector<4xindex>, vector<4xi1>, vector<4xf32>\n  %x = memref.load %buf[%i7] : memref<8xf32>\n  %y = memref.load %buf[%i3] : memref<8xf32>\n  %s = arith.addf %x, %y : f32");
    // buf[7] = 5 and buf[3] = 7 (lanes 0 and 2)
    assert_eq!(run(&function(&scatter, "%s", "f32")), Ok(Value::Float(12.0)));
}

#[test]
fn matrices_are_flat_and_column_major() {
    let transpose = "  %m = vector.from_elements %f1, %f2, %f3, %f4, %f5, %f6 : vector<6xf32>\n  %t = vector.flat_transpose %m {columns = 3 : i32, rows = 2 : i32} : vector<6xf32> -> vector<6xf32>\n  %x = vector.extractelement %t[%one] : vector<6xf32>";
    assert_eq!(run(&function(transpose, "%x", "f32")), Ok(Value::Float(3.0)));
    let product = "  %a = vector.from_elements %f1, %f2, %f3, %f4 : vector<4xf32>\n  %b = vector.from_elements %f2, %f0, %f0, %f2 : vector<4xf32>\n  %p = vector.matrix_multiply %a, %b {lhs_columns = 2 : i32, lhs_rows = 2 : i32, rhs_columns = 2 : i32} : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>\n  %x = vector.extractelement %p[%three] : vector<4xf32>";
    // 2·[[1, 3], [2, 4]]: the last element is 2·4
    assert_eq!(run(&function(product, "%x", "f32")), Ok(Value::Float(8.0)));
}

#[test]
fn a_mask_leaves_out_the_lanes_that_are_off() {
    let body = format!("{V4}  %m = vector.constant_mask [2] : vector<4xi1>\n  %s = vector.mask %m {{ vector.reduction <add>, %v : vector<4xf32> into f32 }} : vector<4xi1> -> f32");
    assert_eq!(run(&function(&body, "%s", "f32")), Ok(Value::Float(3.0)));
    let none = format!("{V4}  %m = vector.constant_mask [0] : vector<4xi1>\n  %s = vector.mask %m {{ vector.reduction <add>, %v : vector<4xf32> into f32 }} : vector<4xi1> -> f32");
    assert_eq!(run(&function(&none, "%s", "f32")), Ok(Value::Float(0.0)));
}

#[test]
fn a_reshape_keeps_the_lanes() {
    let body = format!("{M23}  %r = vector.reshape %m, [%two, %three], [%three, %two], [] : vector<2x3xf32> to vector<3x2xf32>\n  %x = vector.extract %r[2, 1] : f32 from vector<3x2xf32>");
    assert_eq!(run(&function(&body, "%x", "f32")), Ok(Value::Float(6.0)));
}

#[test]
fn shapes_that_do_not_fit_are_reported() {
    let body = format!("{V4}  %s = vector.extract_strided_slice %v {{offsets = [3], sizes = [2], strides = [1]}} : vector<4xf32> to vector<2xf32>\n  %x = vector.extractelement %s[%zero] : vector<2xf32>");
    let error = run(&function(&body, "%x", "f32")).unwrap_err();
    assert!(error.contains("E202"), "{error}");
    let step = "  %i = vector.step : vector<4xf32>\n  %x = vector.extractelement %i[%zero] : vector<4xf32>";
    assert!(run(&function(step, "%x", "f32")).unwrap_err().contains("E202"));
}

#[test]
fn the_ops_print_as_they_are_written() {
    let source = function(&format!("{V4}  %s = vector.extract_strided_slice %v {{offsets = [1], sizes = [2], strides = [1]}} : vector<4xf32> to vector<2xf32>\n  %m = vector.constant_mask [2] : vector<4xi1>\n  %r = vector.mask %m {{ vector.reduction <add>, %v : vector<4xf32> into f32 }} : vector<4xi1> -> f32"), "%r", "f32");
    let mut c = crate::testing::convert::run(&source);
    assert!(!c.has_error, "{}", c.diagnostics);
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &mut c.module).unwrap();
    for wanted in ["vector.extract_strided_slice %v {offsets = [1], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>", "vector.constant_mask [2] : vector<4xi1>", "vector.mask %m {"] {
        assert!(text.contains(wanted), "{wanted}\n{text}");
    }
}

#[test]
fn masked_transfer_read_write_and_assume_range() {
    let body = format!(
        "{V4}\
  %buf = memref.alloca() : memref<4xf32>\n\
  %pad = arith.constant 99.0 : f32\n\
  %z = arith.constant 0.0 : f32\n\
  %zeros = vector.broadcast %z : f32 to vector<4xf32>\n\
  vector.transfer_write %zeros, %buf[%zero] : vector<4xf32>, memref<4xf32>\n\
  %m = vector.constant_mask [2] : vector<4xi1>\n\
  vector.mask %m {{ vector.transfer_write %v, %buf[%zero] : vector<4xf32>, memref<4xf32> }} : vector<4xi1>\n\
  %r = vector.mask %m {{ vector.transfer_read %buf[%zero], %pad : memref<4xf32>, vector<4xf32> }} : vector<4xi1> -> vector<4xf32>\n\
  %e1 = vector.extract %r[1] : f32 from vector<4xf32>\n\
  %e2 = vector.extract %r[2] : f32 from vector<4xf32>\n\
  %s = arith.addf %e1, %e2 : f32"
    );
    // lane 1 was written (2.0) and read; lane 2 was masked off -> padding (99.0) => 101.0
    assert_eq!(run(&function(&body, "%s", "f32")), Ok(Value::Float(101.0)));

    let ar = "func.func @run() -> i32 {\n  %x = arith.constant 42 : i32\n  %y = arith.assume_range %x {lo = 1 : i32, hi = 100 : i32} : i32\n  func.return %y : i32\n}";
    assert_eq!(run(ar), Ok(Value::Int(42)));
}
