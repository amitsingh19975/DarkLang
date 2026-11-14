//! The `tensor` ops, written as MLIR writes them and run in the VM (tensors become buffers first: `bufferize`).

use crate::vm::{Value, Vm};

fn run(source: &str, name: &str) -> Result<Value, String> {
    let vm = Vm::new();
    vm.add_source(source)?;
    vm.call(name, &[])
}

/// `src[i][j] = 10·i + j`, as an f32.
const GENERATE: &str = "%src = tensor.generate {
    ^bb0(%i: index, %j: index):
      %c10 = arith.constant 10 : index
      %a = arith.muli %i, %c10 : index
      %b = arith.addi %a, %j : index
      %x = arith.index_cast %b : index to i32
      %f = arith.sitofp %x : i32 to f32
      tensor.yield %f : f32
  } : tensor<3x5xf32>";

#[test]
fn a_splat_of_a_dynamic_shape_takes_its_sizes() {
    let source = "
func.func @run() -> f32 {
  %c = arith.constant 1.5 : f32
  %n = arith.constant 7 : index
  %m = arith.constant 3 : index
  %s = tensor.splat %c[%n, %m] : tensor<?x?xf32>
  %i = arith.constant 6 : index
  %j = arith.constant 2 : index
  %v = tensor.extract %s[%i, %j] : tensor<?x?xf32>
  func.return %v : f32
}";
    assert_eq!(run(source, "run"), Ok(Value::Float(1.5)));
    // a size for each `?` is needed
    let wrong = source.replace("[%n, %m]", "[%n]");
    assert!(run(&wrong, "run").is_err());
}

#[test]
fn a_pad_can_say_nofold_and_expand_shape_can_say_output_shape() {
    let source = "
func.func @run() -> f32 {
  %c = arith.constant 2.5 : f32
  %t = tensor.splat %c : tensor<4xf32>
  %p = tensor.pad %t nofold low[1] high[2] {
  ^bb0(%i: index):
    %z = arith.constant 0.0 : f32
    tensor.yield %z : f32
  } : tensor<4xf32> to tensor<7xf32>
  %e = tensor.expand_shape %p [[0, 1]] output_shape [7, 1] : tensor<7xf32> into tensor<7x1xf32>
  %i = arith.constant 2 : index
  %j = arith.constant 0 : index
  %v = tensor.extract %e[%i, %j] : tensor<7x1xf32>
  func.return %v : f32
}";
    assert_eq!(run(source, "run"), Ok(Value::Float(2.5)));
    // printed with the keywords
    let mut c = crate::testing::convert::run(source);
    assert!(!c.has_error, "{}", c.diagnostics);
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &mut c.module).unwrap();
    assert!(text.contains("tensor.pad %t nofold low") && text.contains("output_shape [7, 1]"), "{text}");
}

fn packing(extra: &str, packed: &str, positions_dest: &str, at: &str) -> String {
    format!(
        "
func.func @run() -> f32 {{
  {GENERATE}
  %pad = arith.constant -1.0 : f32
  %dest = tensor.empty() : tensor<{positions_dest}xf32>
  %p = tensor.pack %src padding_value(%pad : f32) {extra} inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %dest : tensor<3x5xf32> -> tensor<{positions_dest}xf32>
  {packed}
  func.return %v : f32
}}"
    )
    .replace("{AT}", at)
}

#[test]
fn a_pack_with_padding_fills_a_tile_that_sticks_out() {
    // 3×5 in tiles of 2×2: 2×3 tiles; the tile (1, 2) holds src[2][4] = 24 and then the padding
    let element = |at: &str| format!("%i0 = arith.constant {} : index\n  %i1 = arith.constant {} : index\n  %i2 = arith.constant {} : index\n  %i3 = arith.constant {} : index\n  %v = tensor.extract %p[%i0, %i1, %i2, %i3] : tensor<2x3x2x2xf32>", at.split(',').next().unwrap(), at.split(',').nth(1).unwrap(), at.split(',').nth(2).unwrap(), at.split(',').nth(3).unwrap());
    assert_eq!(run(&packing("", &element("1,2,0,0"), "2x3x2x2", ""), "run"), Ok(Value::Float(24.0)));
    assert_eq!(run(&packing("", &element("1,2,1,1"), "2x3x2x2", ""), "run"), Ok(Value::Float(-1.0)));
    assert_eq!(run(&packing("", &element("1,2,1,0"), "2x3x2x2", ""), "run"), Ok(Value::Float(-1.0)));
}

#[test]
fn a_pack_can_permute_its_outer_dimensions() {
    // outer_dims_perm = [1, 0]: the outer dimensions are the columns of tiles (3), then the rows (2)
    let element = "%i0 = arith.constant 2 : index\n  %i1 = arith.constant 1 : index\n  %i2 = arith.constant 0 : index\n  %v = tensor.extract %p[%i0, %i1, %i2, %i2] : tensor<3x2x2x2xf32>";
    let source = packing("outer_dims_perm = [1, 0]", element, "3x2x2x2", "");
    assert_eq!(run(&source, "run"), Ok(Value::Float(24.0)));
}

#[test]
fn an_unpack_drops_the_padding_and_undoes_a_pack() {
    let source = format!(
        "
func.func @run() -> f32 {{
  {GENERATE}
  %pad = arith.constant -1.0 : f32
  %dest = tensor.empty() : tensor<3x2x2x2xf32>
  %p = tensor.pack %src padding_value(%pad : f32) outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %dest : tensor<3x5xf32> -> tensor<3x2x2x2xf32>
  %back = tensor.empty() : tensor<3x5xf32>
  %u = tensor.unpack %p outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %back : tensor<3x2x2x2xf32> -> tensor<3x5xf32>
  %i = arith.constant 2 : index
  %j = arith.constant 4 : index
  %v = tensor.extract %u[%i, %j] : tensor<3x5xf32>
  func.return %v : f32
}}"
    );
    assert_eq!(run(&source, "run"), Ok(Value::Float(24.0)));
}
