//! The dialects added from MLIR's list (`index`, `linalg`, `bufferization`, `async`, `tosa`, `shape`, `mpi`, …) through the whole JIT path: each program is lowered
//! to the core dialects, to MLIR, to LLVM and to machine code (`lowers`), and then its native result is the VM's result (`agree`). The programs are the
//! ones the dialects' own tests run in the VM, as functions of no arguments.
//!
//! A dialect with no entry here has no JIT form: `complex` (the JIT has no complex type) and the table dialects whose ops only name an instruction.

mod omp;
mod omp_more;
use crate::{frontend, jit, orc::OrcJit};

fn lowers(source: &str) -> Result<(), String> {
    let compiled = frontend::compile(source)?;
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).map_err(|e| format!("building the MLIR module: {e}"))?;
    jit::lower(&context, &mut module).map_err(|e| format!("MLIR's lowering: {e}"))?;
    let orc = OrcJit::new()?;
    orc.add_module(&module, 0).map_err(|e| format!("compiling: {e}"))
}

const P: &str = " %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %f1 = arith.constant 1.0 : f32\n %f2 = arith.constant 2.0 : f32\n %f3 = arith.constant 3.0 : f32\n";

fn f32_fn(name: &str, body: &str) -> String {
    format!("func.func @{name}() -> f32 {{\n{P}{body}\n}}")
}

fn programs() -> Vec<(&'static str, String)> {
    vec![
        ("index", "func.func @t_index() -> index {\n %a = index.constant 20\n %b = index.constant 6\n %s = index.add %a, %b\n %m = index.mul %s, %b\n %d = index.floordivs %m, %a\n %w = index.sizeof\n %x = index.add %d, %w\n %lt = index.cmp slt(%a, %b)\n %t = index.bool.constant true\n %n = arith.andi %lt, %t : i1\n %z = index.constant 1\n %r = arith.select %n, %z, %x : index\n func.return %r : index\n}".to_owned()),
        ("linalg.fill_rng_2d", r##"func.func @t_fill_rng() -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %min = arith.constant -1.0 : f64
  %max = arith.constant 3.0 : f64
  %seed = arith.constant 42 : i32
  %o = memref.alloca() : memref<3x4xf64>
  linalg.fill_rng_2d ins(%min, %max, %seed : f64, f64, i32) outs(%o : memref<3x4xf64>)
  %a = memref.load %o[%c0, %c0] : memref<3x4xf64>
  %b = memref.load %o[%c1, %c3] : memref<3x4xf64>
  %d = memref.load %o[%c2, %c1] : memref<3x4xf64>
  %s = arith.addf %a, %b : f64
  %t = arith.addf %s, %d : f64
  func.return %t : f64
}"##.to_owned()),
        ("linalg.fill_rng_2d (tensor, f32)", r##"func.func @t_fill_rng_tensor() -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %min = arith.constant 0.0 : f64
  %max = arith.constant 1.0 : f64
  %seed = arith.constant 7 : i32
  %e = tensor.empty() : tensor<2x2xf32>
  %o = linalg.fill_rng_2d ins(%min, %max, %seed : f64, f64, i32) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
  %x = tensor.extract %o[%c1, %c0] : tensor<2x2xf32>
  func.return %x : f32
}"##.to_owned()),
        ("linalg.winograd (F_2_3)", r##"func.func @t_winograd_23() -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cn = arith.constant 4 : index
  %cm = arith.constant 2 : index
  %zero = arith.constant 0.0 : f64
  %g = memref.alloca() : memref<1x3x3x1xf64>
  %d = memref.alloca() : memref<1x4x4x1xf64>
  %gv0_0 = arith.constant 1.0 : f64
  %gi0_0 = arith.constant 0 : index
  %gj0_0 = arith.constant 0 : index
  memref.store %gv0_0, %g[%c0, %gi0_0, %gj0_0, %c0] : memref<1x3x3x1xf64>
  %gv0_1 = arith.constant 4.0 : f64
  %gi0_1 = arith.constant 0 : index
  %gj0_1 = arith.constant 1 : index
  memref.store %gv0_1, %g[%c0, %gi0_1, %gj0_1, %c0] : memref<1x3x3x1xf64>
  %gv0_2 = arith.constant 7.0 : f64
  %gi0_2 = arith.constant 0 : index
  %gj0_2 = arith.constant 2 : index
  memref.store %gv0_2, %g[%c0, %gi0_2, %gj0_2, %c0] : memref<1x3x3x1xf64>
  %gv1_0 = arith.constant 3.0 : f64
  %gi1_0 = arith.constant 1 : index
  %gj1_0 = arith.constant 0 : index
  memref.store %gv1_0, %g[%c0, %gi1_0, %gj1_0, %c0] : memref<1x3x3x1xf64>
  %gv1_1 = arith.constant 6.0 : f64
  %gi1_1 = arith.constant 1 : index
  %gj1_1 = arith.constant 1 : index
  memref.store %gv1_1, %g[%c0, %gi1_1, %gj1_1, %c0] : memref<1x3x3x1xf64>
  %gv1_2 = arith.constant 2.0 : f64
  %gi1_2 = arith.constant 1 : index
  %gj1_2 = arith.constant 2 : index
  memref.store %gv1_2, %g[%c0, %gi1_2, %gj1_2, %c0] : memref<1x3x3x1xf64>
  %gv2_0 = arith.constant 5.0 : f64
  %gi2_0 = arith.constant 2 : index
  %gj2_0 = arith.constant 0 : index
  memref.store %gv2_0, %g[%c0, %gi2_0, %gj2_0, %c0] : memref<1x3x3x1xf64>
  %gv2_1 = arith.constant 1.0 : f64
  %gi2_1 = arith.constant 2 : index
  %gj2_1 = arith.constant 1 : index
  memref.store %gv2_1, %g[%c0, %gi2_1, %gj2_1, %c0] : memref<1x3x3x1xf64>
  %gv2_2 = arith.constant 4.0 : f64
  %gi2_2 = arith.constant 2 : index
  %gj2_2 = arith.constant 2 : index
  memref.store %gv2_2, %g[%c0, %gi2_2, %gj2_2, %c0] : memref<1x3x3x1xf64>
  %dv0_0 = arith.constant 0.0 : f64
  %di0_0 = arith.constant 0 : index
  %dj0_0 = arith.constant 0 : index
  memref.store %dv0_0, %d[%c0, %di0_0, %dj0_0, %c0] : memref<1x4x4x1xf64>
  %dv0_1 = arith.constant 7.0 : f64
  %di0_1 = arith.constant 0 : index
  %dj0_1 = arith.constant 1 : index
  memref.store %dv0_1, %d[%c0, %di0_1, %dj0_1, %c0] : memref<1x4x4x1xf64>
  %dv0_2 = arith.constant 3.0 : f64
  %di0_2 = arith.constant 0 : index
  %dj0_2 = arith.constant 2 : index
  memref.store %dv0_2, %d[%c0, %di0_2, %dj0_2, %c0] : memref<1x4x4x1xf64>
  %dv0_3 = arith.constant 10.0 : f64
  %di0_3 = arith.constant 0 : index
  %dj0_3 = arith.constant 3 : index
  memref.store %dv0_3, %d[%c0, %di0_3, %dj0_3, %c0] : memref<1x4x4x1xf64>
  %dv1_0 = arith.constant 9.0 : f64
  %di1_0 = arith.constant 1 : index
  %dj1_0 = arith.constant 0 : index
  memref.store %dv1_0, %d[%c0, %di1_0, %dj1_0, %c0] : memref<1x4x4x1xf64>
  %dv1_1 = arith.constant 5.0 : f64
  %di1_1 = arith.constant 1 : index
  %dj1_1 = arith.constant 1 : index
  memref.store %dv1_1, %d[%c0, %di1_1, %dj1_1, %c0] : memref<1x4x4x1xf64>
  %dv1_2 = arith.constant 1.0 : f64
  %di1_2 = arith.constant 1 : index
  %dj1_2 = arith.constant 2 : index
  memref.store %dv1_2, %d[%c0, %di1_2, %dj1_2, %c0] : memref<1x4x4x1xf64>
  %dv1_3 = arith.constant 8.0 : f64
  %di1_3 = arith.constant 1 : index
  %dj1_3 = arith.constant 3 : index
  memref.store %dv1_3, %d[%c0, %di1_3, %dj1_3, %c0] : memref<1x4x4x1xf64>
  %dv2_0 = arith.constant 7.0 : f64
  %di2_0 = arith.constant 2 : index
  %dj2_0 = arith.constant 0 : index
  memref.store %dv2_0, %d[%c0, %di2_0, %dj2_0, %c0] : memref<1x4x4x1xf64>
  %dv2_1 = arith.constant 3.0 : f64
  %di2_1 = arith.constant 2 : index
  %dj2_1 = arith.constant 1 : index
  memref.store %dv2_1, %d[%c0, %di2_1, %dj2_1, %c0] : memref<1x4x4x1xf64>
  %dv2_2 = arith.constant 10.0 : f64
  %di2_2 = arith.constant 2 : index
  %dj2_2 = arith.constant 2 : index
  memref.store %dv2_2, %d[%c0, %di2_2, %dj2_2, %c0] : memref<1x4x4x1xf64>
  %dv2_3 = arith.constant 6.0 : f64
  %di2_3 = arith.constant 2 : index
  %dj2_3 = arith.constant 3 : index
  memref.store %dv2_3, %d[%c0, %di2_3, %dj2_3, %c0] : memref<1x4x4x1xf64>
  %dv3_0 = arith.constant 5.0 : f64
  %di3_0 = arith.constant 3 : index
  %dj3_0 = arith.constant 0 : index
  memref.store %dv3_0, %d[%c0, %di3_0, %dj3_0, %c0] : memref<1x4x4x1xf64>
  %dv3_1 = arith.constant 1.0 : f64
  %di3_1 = arith.constant 3 : index
  %dj3_1 = arith.constant 1 : index
  memref.store %dv3_1, %d[%c0, %di3_1, %dj3_1, %c0] : memref<1x4x4x1xf64>
  %dv3_2 = arith.constant 8.0 : f64
  %di3_2 = arith.constant 3 : index
  %dj3_2 = arith.constant 2 : index
  memref.store %dv3_2, %d[%c0, %di3_2, %dj3_2, %c0] : memref<1x4x4x1xf64>
  %dv3_3 = arith.constant 4.0 : f64
  %di3_3 = arith.constant 3 : index
  %dj3_3 = arith.constant 3 : index
  memref.store %dv3_3, %d[%c0, %di3_3, %dj3_3, %c0] : memref<1x4x4x1xf64>
  %u = memref.alloca() : memref<4x4x1x1xf64>
  %v = memref.alloca() : memref<4x4x1x1x1x1xf64>
  %p = memref.alloca() : memref<4x4x1x1x1x1xf64>
  %y = memref.alloca() : memref<1x2x2x1xf64>
  linalg.winograd_filter_transform fmr(F_2_3) ins(%g : memref<1x3x3x1xf64>) outs(%u : memref<4x4x1x1xf64>)
  linalg.winograd_input_transform fmr(F_2_3) ins(%d : memref<1x4x4x1xf64>) outs(%v : memref<4x4x1x1x1x1xf64>)
  scf.for %a = %c0 to %cn step %c1 {
    scf.for %b = %c0 to %cn step %c1 {
      %x = memref.load %u[%a, %b, %c0, %c0] : memref<4x4x1x1xf64>
      %w = memref.load %v[%a, %b, %c0, %c0, %c0, %c0] : memref<4x4x1x1x1x1xf64>
      %q = arith.mulf %x, %w : f64
      memref.store %q, %p[%a, %b, %c0, %c0, %c0, %c0] : memref<4x4x1x1x1x1xf64>
    }
  }
  linalg.fill ins(%zero : f64) outs(%y : memref<1x2x2x1xf64>)
  linalg.winograd_output_transform fmr(F_2_3) ins(%p : memref<4x4x1x1x1x1xf64>) outs(%y : memref<1x2x2x1xf64>)
  %acc0 = arith.constant 0.0 : f64
  %total = scf.for %i = %c0 to %cm step %c1 iter_args(%t = %acc0) -> (f64) {
    %row = scf.for %j = %c0 to %cm step %c1 iter_args(%s = %t) -> (f64) {
      %e = memref.load %y[%c0, %i, %j, %c0] : memref<1x2x2x1xf64>
      %wi = arith.muli %i, %cm : index
      %wj = arith.addi %wi, %j : index
      %w1 = arith.addi %wj, %c1 : index
      %wf = arith.index_cast %w1 : index to i64
      %ff = arith.sitofp %wf : i64 to f64
      %pe = arith.mulf %e, %ff : f64
      %ns = arith.addf %s, %pe : f64
      scf.yield %ns : f64
    }
    scf.yield %row : f64
  }
  func.return %total : f64
}"##.to_owned()),
        ("linalg.winograd (F_4_3)", r##"func.func @t_winograd_43() -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cn = arith.constant 6 : index
  %cm = arith.constant 4 : index
  %zero = arith.constant 0.0 : f64
  %g = memref.alloca() : memref<1x3x3x1xf64>
  %d = memref.alloca() : memref<1x6x6x1xf64>
  %gv0_0 = arith.constant 1.0 : f64
  %gi0_0 = arith.constant 0 : index
  %gj0_0 = arith.constant 0 : index
  memref.store %gv0_0, %g[%c0, %gi0_0, %gj0_0, %c0] : memref<1x3x3x1xf64>
  %gv0_1 = arith.constant 4.0 : f64
  %gi0_1 = arith.constant 0 : index
  %gj0_1 = arith.constant 1 : index
  memref.store %gv0_1, %g[%c0, %gi0_1, %gj0_1, %c0] : memref<1x3x3x1xf64>
  %gv0_2 = arith.constant 7.0 : f64
  %gi0_2 = arith.constant 0 : index
  %gj0_2 = arith.constant 2 : index
  memref.store %gv0_2, %g[%c0, %gi0_2, %gj0_2, %c0] : memref<1x3x3x1xf64>
  %gv1_0 = arith.constant 3.0 : f64
  %gi1_0 = arith.constant 1 : index
  %gj1_0 = arith.constant 0 : index
  memref.store %gv1_0, %g[%c0, %gi1_0, %gj1_0, %c0] : memref<1x3x3x1xf64>
  %gv1_1 = arith.constant 6.0 : f64
  %gi1_1 = arith.constant 1 : index
  %gj1_1 = arith.constant 1 : index
  memref.store %gv1_1, %g[%c0, %gi1_1, %gj1_1, %c0] : memref<1x3x3x1xf64>
  %gv1_2 = arith.constant 2.0 : f64
  %gi1_2 = arith.constant 1 : index
  %gj1_2 = arith.constant 2 : index
  memref.store %gv1_2, %g[%c0, %gi1_2, %gj1_2, %c0] : memref<1x3x3x1xf64>
  %gv2_0 = arith.constant 5.0 : f64
  %gi2_0 = arith.constant 2 : index
  %gj2_0 = arith.constant 0 : index
  memref.store %gv2_0, %g[%c0, %gi2_0, %gj2_0, %c0] : memref<1x3x3x1xf64>
  %gv2_1 = arith.constant 1.0 : f64
  %gi2_1 = arith.constant 2 : index
  %gj2_1 = arith.constant 1 : index
  memref.store %gv2_1, %g[%c0, %gi2_1, %gj2_1, %c0] : memref<1x3x3x1xf64>
  %gv2_2 = arith.constant 4.0 : f64
  %gi2_2 = arith.constant 2 : index
  %gj2_2 = arith.constant 2 : index
  memref.store %gv2_2, %g[%c0, %gi2_2, %gj2_2, %c0] : memref<1x3x3x1xf64>
  %dv0_0 = arith.constant 0.0 : f64
  %di0_0 = arith.constant 0 : index
  %dj0_0 = arith.constant 0 : index
  memref.store %dv0_0, %d[%c0, %di0_0, %dj0_0, %c0] : memref<1x6x6x1xf64>
  %dv0_1 = arith.constant 7.0 : f64
  %di0_1 = arith.constant 0 : index
  %dj0_1 = arith.constant 1 : index
  memref.store %dv0_1, %d[%c0, %di0_1, %dj0_1, %c0] : memref<1x6x6x1xf64>
  %dv0_2 = arith.constant 3.0 : f64
  %di0_2 = arith.constant 0 : index
  %dj0_2 = arith.constant 2 : index
  memref.store %dv0_2, %d[%c0, %di0_2, %dj0_2, %c0] : memref<1x6x6x1xf64>
  %dv0_3 = arith.constant 10.0 : f64
  %di0_3 = arith.constant 0 : index
  %dj0_3 = arith.constant 3 : index
  memref.store %dv0_3, %d[%c0, %di0_3, %dj0_3, %c0] : memref<1x6x6x1xf64>
  %dv0_4 = arith.constant 6.0 : f64
  %di0_4 = arith.constant 0 : index
  %dj0_4 = arith.constant 4 : index
  memref.store %dv0_4, %d[%c0, %di0_4, %dj0_4, %c0] : memref<1x6x6x1xf64>
  %dv0_5 = arith.constant 2.0 : f64
  %di0_5 = arith.constant 0 : index
  %dj0_5 = arith.constant 5 : index
  memref.store %dv0_5, %d[%c0, %di0_5, %dj0_5, %c0] : memref<1x6x6x1xf64>
  %dv1_0 = arith.constant 1.0 : f64
  %di1_0 = arith.constant 1 : index
  %dj1_0 = arith.constant 0 : index
  memref.store %dv1_0, %d[%c0, %di1_0, %dj1_0, %c0] : memref<1x6x6x1xf64>
  %dv1_1 = arith.constant 8.0 : f64
  %di1_1 = arith.constant 1 : index
  %dj1_1 = arith.constant 1 : index
  memref.store %dv1_1, %d[%c0, %di1_1, %dj1_1, %c0] : memref<1x6x6x1xf64>
  %dv1_2 = arith.constant 4.0 : f64
  %di1_2 = arith.constant 1 : index
  %dj1_2 = arith.constant 2 : index
  memref.store %dv1_2, %d[%c0, %di1_2, %dj1_2, %c0] : memref<1x6x6x1xf64>
  %dv1_3 = arith.constant 0.0 : f64
  %di1_3 = arith.constant 1 : index
  %dj1_3 = arith.constant 3 : index
  memref.store %dv1_3, %d[%c0, %di1_3, %dj1_3, %c0] : memref<1x6x6x1xf64>
  %dv1_4 = arith.constant 7.0 : f64
  %di1_4 = arith.constant 1 : index
  %dj1_4 = arith.constant 4 : index
  memref.store %dv1_4, %d[%c0, %di1_4, %dj1_4, %c0] : memref<1x6x6x1xf64>
  %dv1_5 = arith.constant 3.0 : f64
  %di1_5 = arith.constant 1 : index
  %dj1_5 = arith.constant 5 : index
  memref.store %dv1_5, %d[%c0, %di1_5, %dj1_5, %c0] : memref<1x6x6x1xf64>
  %dv2_0 = arith.constant 2.0 : f64
  %di2_0 = arith.constant 2 : index
  %dj2_0 = arith.constant 0 : index
  memref.store %dv2_0, %d[%c0, %di2_0, %dj2_0, %c0] : memref<1x6x6x1xf64>
  %dv2_1 = arith.constant 9.0 : f64
  %di2_1 = arith.constant 2 : index
  %dj2_1 = arith.constant 1 : index
  memref.store %dv2_1, %d[%c0, %di2_1, %dj2_1, %c0] : memref<1x6x6x1xf64>
  %dv2_2 = arith.constant 5.0 : f64
  %di2_2 = arith.constant 2 : index
  %dj2_2 = arith.constant 2 : index
  memref.store %dv2_2, %d[%c0, %di2_2, %dj2_2, %c0] : memref<1x6x6x1xf64>
  %dv2_3 = arith.constant 1.0 : f64
  %di2_3 = arith.constant 2 : index
  %dj2_3 = arith.constant 3 : index
  memref.store %dv2_3, %d[%c0, %di2_3, %dj2_3, %c0] : memref<1x6x6x1xf64>
  %dv2_4 = arith.constant 8.0 : f64
  %di2_4 = arith.constant 2 : index
  %dj2_4 = arith.constant 4 : index
  memref.store %dv2_4, %d[%c0, %di2_4, %dj2_4, %c0] : memref<1x6x6x1xf64>
  %dv2_5 = arith.constant 4.0 : f64
  %di2_5 = arith.constant 2 : index
  %dj2_5 = arith.constant 5 : index
  memref.store %dv2_5, %d[%c0, %di2_5, %dj2_5, %c0] : memref<1x6x6x1xf64>
  %dv3_0 = arith.constant 3.0 : f64
  %di3_0 = arith.constant 3 : index
  %dj3_0 = arith.constant 0 : index
  memref.store %dv3_0, %d[%c0, %di3_0, %dj3_0, %c0] : memref<1x6x6x1xf64>
  %dv3_1 = arith.constant 10.0 : f64
  %di3_1 = arith.constant 3 : index
  %dj3_1 = arith.constant 1 : index
  memref.store %dv3_1, %d[%c0, %di3_1, %dj3_1, %c0] : memref<1x6x6x1xf64>
  %dv3_2 = arith.constant 6.0 : f64
  %di3_2 = arith.constant 3 : index
  %dj3_2 = arith.constant 2 : index
  memref.store %dv3_2, %d[%c0, %di3_2, %dj3_2, %c0] : memref<1x6x6x1xf64>
  %dv3_3 = arith.constant 2.0 : f64
  %di3_3 = arith.constant 3 : index
  %dj3_3 = arith.constant 3 : index
  memref.store %dv3_3, %d[%c0, %di3_3, %dj3_3, %c0] : memref<1x6x6x1xf64>
  %dv3_4 = arith.constant 9.0 : f64
  %di3_4 = arith.constant 3 : index
  %dj3_4 = arith.constant 4 : index
  memref.store %dv3_4, %d[%c0, %di3_4, %dj3_4, %c0] : memref<1x6x6x1xf64>
  %dv3_5 = arith.constant 5.0 : f64
  %di3_5 = arith.constant 3 : index
  %dj3_5 = arith.constant 5 : index
  memref.store %dv3_5, %d[%c0, %di3_5, %dj3_5, %c0] : memref<1x6x6x1xf64>
  %dv4_0 = arith.constant 4.0 : f64
  %di4_0 = arith.constant 4 : index
  %dj4_0 = arith.constant 0 : index
  memref.store %dv4_0, %d[%c0, %di4_0, %dj4_0, %c0] : memref<1x6x6x1xf64>
  %dv4_1 = arith.constant 0.0 : f64
  %di4_1 = arith.constant 4 : index
  %dj4_1 = arith.constant 1 : index
  memref.store %dv4_1, %d[%c0, %di4_1, %dj4_1, %c0] : memref<1x6x6x1xf64>
  %dv4_2 = arith.constant 7.0 : f64
  %di4_2 = arith.constant 4 : index
  %dj4_2 = arith.constant 2 : index
  memref.store %dv4_2, %d[%c0, %di4_2, %dj4_2, %c0] : memref<1x6x6x1xf64>
  %dv4_3 = arith.constant 3.0 : f64
  %di4_3 = arith.constant 4 : index
  %dj4_3 = arith.constant 3 : index
  memref.store %dv4_3, %d[%c0, %di4_3, %dj4_3, %c0] : memref<1x6x6x1xf64>
  %dv4_4 = arith.constant 10.0 : f64
  %di4_4 = arith.constant 4 : index
  %dj4_4 = arith.constant 4 : index
  memref.store %dv4_4, %d[%c0, %di4_4, %dj4_4, %c0] : memref<1x6x6x1xf64>
  %dv4_5 = arith.constant 6.0 : f64
  %di4_5 = arith.constant 4 : index
  %dj4_5 = arith.constant 5 : index
  memref.store %dv4_5, %d[%c0, %di4_5, %dj4_5, %c0] : memref<1x6x6x1xf64>
  %dv5_0 = arith.constant 5.0 : f64
  %di5_0 = arith.constant 5 : index
  %dj5_0 = arith.constant 0 : index
  memref.store %dv5_0, %d[%c0, %di5_0, %dj5_0, %c0] : memref<1x6x6x1xf64>
  %dv5_1 = arith.constant 1.0 : f64
  %di5_1 = arith.constant 5 : index
  %dj5_1 = arith.constant 1 : index
  memref.store %dv5_1, %d[%c0, %di5_1, %dj5_1, %c0] : memref<1x6x6x1xf64>
  %dv5_2 = arith.constant 8.0 : f64
  %di5_2 = arith.constant 5 : index
  %dj5_2 = arith.constant 2 : index
  memref.store %dv5_2, %d[%c0, %di5_2, %dj5_2, %c0] : memref<1x6x6x1xf64>
  %dv5_3 = arith.constant 4.0 : f64
  %di5_3 = arith.constant 5 : index
  %dj5_3 = arith.constant 3 : index
  memref.store %dv5_3, %d[%c0, %di5_3, %dj5_3, %c0] : memref<1x6x6x1xf64>
  %dv5_4 = arith.constant 0.0 : f64
  %di5_4 = arith.constant 5 : index
  %dj5_4 = arith.constant 4 : index
  memref.store %dv5_4, %d[%c0, %di5_4, %dj5_4, %c0] : memref<1x6x6x1xf64>
  %dv5_5 = arith.constant 7.0 : f64
  %di5_5 = arith.constant 5 : index
  %dj5_5 = arith.constant 5 : index
  memref.store %dv5_5, %d[%c0, %di5_5, %dj5_5, %c0] : memref<1x6x6x1xf64>
  %u = memref.alloca() : memref<6x6x1x1xf64>
  %v = memref.alloca() : memref<6x6x1x1x1x1xf64>
  %p = memref.alloca() : memref<6x6x1x1x1x1xf64>
  %y = memref.alloca() : memref<1x4x4x1xf64>
  linalg.winograd_filter_transform fmr(F_4_3) ins(%g : memref<1x3x3x1xf64>) outs(%u : memref<6x6x1x1xf64>)
  linalg.winograd_input_transform fmr(F_4_3) ins(%d : memref<1x6x6x1xf64>) outs(%v : memref<6x6x1x1x1x1xf64>)
  scf.for %a = %c0 to %cn step %c1 {
    scf.for %b = %c0 to %cn step %c1 {
      %x = memref.load %u[%a, %b, %c0, %c0] : memref<6x6x1x1xf64>
      %w = memref.load %v[%a, %b, %c0, %c0, %c0, %c0] : memref<6x6x1x1x1x1xf64>
      %q = arith.mulf %x, %w : f64
      memref.store %q, %p[%a, %b, %c0, %c0, %c0, %c0] : memref<6x6x1x1x1x1xf64>
    }
  }
  linalg.fill ins(%zero : f64) outs(%y : memref<1x4x4x1xf64>)
  linalg.winograd_output_transform fmr(F_4_3) ins(%p : memref<6x6x1x1x1x1xf64>) outs(%y : memref<1x4x4x1xf64>)
  %acc0 = arith.constant 0.0 : f64
  %total = scf.for %i = %c0 to %cm step %c1 iter_args(%t = %acc0) -> (f64) {
    %row = scf.for %j = %c0 to %cm step %c1 iter_args(%s = %t) -> (f64) {
      %e = memref.load %y[%c0, %i, %j, %c0] : memref<1x4x4x1xf64>
      %wi = arith.muli %i, %cm : index
      %wj = arith.addi %wi, %j : index
      %w1 = arith.addi %wj, %c1 : index
      %wf = arith.index_cast %w1 : index to i64
      %ff = arith.sitofp %wf : i64 to f64
      %pe = arith.mulf %e, %ff : f64
      %ns = arith.addf %s, %pe : f64
      scf.yield %ns : f64
    }
    scf.yield %row : f64
  }
  func.return %total : f64
}"##.to_owned()),
        ("linalg.winograd (F_2_5)", r##"func.func @t_winograd_25() -> f64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cn = arith.constant 6 : index
  %cm = arith.constant 2 : index
  %zero = arith.constant 0.0 : f64
  %g = memref.alloca() : memref<1x5x5x1xf64>
  %d = memref.alloca() : memref<1x6x6x1xf64>
  %gv0_0 = arith.constant 1.0 : f64
  %gi0_0 = arith.constant 0 : index
  %gj0_0 = arith.constant 0 : index
  memref.store %gv0_0, %g[%c0, %gi0_0, %gj0_0, %c0] : memref<1x5x5x1xf64>
  %gv0_1 = arith.constant 4.0 : f64
  %gi0_1 = arith.constant 0 : index
  %gj0_1 = arith.constant 1 : index
  memref.store %gv0_1, %g[%c0, %gi0_1, %gj0_1, %c0] : memref<1x5x5x1xf64>
  %gv0_2 = arith.constant 7.0 : f64
  %gi0_2 = arith.constant 0 : index
  %gj0_2 = arith.constant 2 : index
  memref.store %gv0_2, %g[%c0, %gi0_2, %gj0_2, %c0] : memref<1x5x5x1xf64>
  %gv0_3 = arith.constant 3.0 : f64
  %gi0_3 = arith.constant 0 : index
  %gj0_3 = arith.constant 3 : index
  memref.store %gv0_3, %g[%c0, %gi0_3, %gj0_3, %c0] : memref<1x5x5x1xf64>
  %gv0_4 = arith.constant 6.0 : f64
  %gi0_4 = arith.constant 0 : index
  %gj0_4 = arith.constant 4 : index
  memref.store %gv0_4, %g[%c0, %gi0_4, %gj0_4, %c0] : memref<1x5x5x1xf64>
  %gv1_0 = arith.constant 2.0 : f64
  %gi1_0 = arith.constant 1 : index
  %gj1_0 = arith.constant 0 : index
  memref.store %gv1_0, %g[%c0, %gi1_0, %gj1_0, %c0] : memref<1x5x5x1xf64>
  %gv1_1 = arith.constant 5.0 : f64
  %gi1_1 = arith.constant 1 : index
  %gj1_1 = arith.constant 1 : index
  memref.store %gv1_1, %g[%c0, %gi1_1, %gj1_1, %c0] : memref<1x5x5x1xf64>
  %gv1_2 = arith.constant 1.0 : f64
  %gi1_2 = arith.constant 1 : index
  %gj1_2 = arith.constant 2 : index
  memref.store %gv1_2, %g[%c0, %gi1_2, %gj1_2, %c0] : memref<1x5x5x1xf64>
  %gv1_3 = arith.constant 4.0 : f64
  %gi1_3 = arith.constant 1 : index
  %gj1_3 = arith.constant 3 : index
  memref.store %gv1_3, %g[%c0, %gi1_3, %gj1_3, %c0] : memref<1x5x5x1xf64>
  %gv1_4 = arith.constant 7.0 : f64
  %gi1_4 = arith.constant 1 : index
  %gj1_4 = arith.constant 4 : index
  memref.store %gv1_4, %g[%c0, %gi1_4, %gj1_4, %c0] : memref<1x5x5x1xf64>
  %gv2_0 = arith.constant 3.0 : f64
  %gi2_0 = arith.constant 2 : index
  %gj2_0 = arith.constant 0 : index
  memref.store %gv2_0, %g[%c0, %gi2_0, %gj2_0, %c0] : memref<1x5x5x1xf64>
  %gv2_1 = arith.constant 6.0 : f64
  %gi2_1 = arith.constant 2 : index
  %gj2_1 = arith.constant 1 : index
  memref.store %gv2_1, %g[%c0, %gi2_1, %gj2_1, %c0] : memref<1x5x5x1xf64>
  %gv2_2 = arith.constant 2.0 : f64
  %gi2_2 = arith.constant 2 : index
  %gj2_2 = arith.constant 2 : index
  memref.store %gv2_2, %g[%c0, %gi2_2, %gj2_2, %c0] : memref<1x5x5x1xf64>
  %gv2_3 = arith.constant 5.0 : f64
  %gi2_3 = arith.constant 2 : index
  %gj2_3 = arith.constant 3 : index
  memref.store %gv2_3, %g[%c0, %gi2_3, %gj2_3, %c0] : memref<1x5x5x1xf64>
  %gv2_4 = arith.constant 1.0 : f64
  %gi2_4 = arith.constant 2 : index
  %gj2_4 = arith.constant 4 : index
  memref.store %gv2_4, %g[%c0, %gi2_4, %gj2_4, %c0] : memref<1x5x5x1xf64>
  %gv3_0 = arith.constant 4.0 : f64
  %gi3_0 = arith.constant 3 : index
  %gj3_0 = arith.constant 0 : index
  memref.store %gv3_0, %g[%c0, %gi3_0, %gj3_0, %c0] : memref<1x5x5x1xf64>
  %gv3_1 = arith.constant 7.0 : f64
  %gi3_1 = arith.constant 3 : index
  %gj3_1 = arith.constant 1 : index
  memref.store %gv3_1, %g[%c0, %gi3_1, %gj3_1, %c0] : memref<1x5x5x1xf64>
  %gv3_2 = arith.constant 3.0 : f64
  %gi3_2 = arith.constant 3 : index
  %gj3_2 = arith.constant 2 : index
  memref.store %gv3_2, %g[%c0, %gi3_2, %gj3_2, %c0] : memref<1x5x5x1xf64>
  %gv3_3 = arith.constant 6.0 : f64
  %gi3_3 = arith.constant 3 : index
  %gj3_3 = arith.constant 3 : index
  memref.store %gv3_3, %g[%c0, %gi3_3, %gj3_3, %c0] : memref<1x5x5x1xf64>
  %gv3_4 = arith.constant 2.0 : f64
  %gi3_4 = arith.constant 3 : index
  %gj3_4 = arith.constant 4 : index
  memref.store %gv3_4, %g[%c0, %gi3_4, %gj3_4, %c0] : memref<1x5x5x1xf64>
  %gv4_0 = arith.constant 5.0 : f64
  %gi4_0 = arith.constant 4 : index
  %gj4_0 = arith.constant 0 : index
  memref.store %gv4_0, %g[%c0, %gi4_0, %gj4_0, %c0] : memref<1x5x5x1xf64>
  %gv4_1 = arith.constant 1.0 : f64
  %gi4_1 = arith.constant 4 : index
  %gj4_1 = arith.constant 1 : index
  memref.store %gv4_1, %g[%c0, %gi4_1, %gj4_1, %c0] : memref<1x5x5x1xf64>
  %gv4_2 = arith.constant 4.0 : f64
  %gi4_2 = arith.constant 4 : index
  %gj4_2 = arith.constant 2 : index
  memref.store %gv4_2, %g[%c0, %gi4_2, %gj4_2, %c0] : memref<1x5x5x1xf64>
  %gv4_3 = arith.constant 7.0 : f64
  %gi4_3 = arith.constant 4 : index
  %gj4_3 = arith.constant 3 : index
  memref.store %gv4_3, %g[%c0, %gi4_3, %gj4_3, %c0] : memref<1x5x5x1xf64>
  %gv4_4 = arith.constant 3.0 : f64
  %gi4_4 = arith.constant 4 : index
  %gj4_4 = arith.constant 4 : index
  memref.store %gv4_4, %g[%c0, %gi4_4, %gj4_4, %c0] : memref<1x5x5x1xf64>
  %dv0_0 = arith.constant 0.0 : f64
  %di0_0 = arith.constant 0 : index
  %dj0_0 = arith.constant 0 : index
  memref.store %dv0_0, %d[%c0, %di0_0, %dj0_0, %c0] : memref<1x6x6x1xf64>
  %dv0_1 = arith.constant 7.0 : f64
  %di0_1 = arith.constant 0 : index
  %dj0_1 = arith.constant 1 : index
  memref.store %dv0_1, %d[%c0, %di0_1, %dj0_1, %c0] : memref<1x6x6x1xf64>
  %dv0_2 = arith.constant 3.0 : f64
  %di0_2 = arith.constant 0 : index
  %dj0_2 = arith.constant 2 : index
  memref.store %dv0_2, %d[%c0, %di0_2, %dj0_2, %c0] : memref<1x6x6x1xf64>
  %dv0_3 = arith.constant 10.0 : f64
  %di0_3 = arith.constant 0 : index
  %dj0_3 = arith.constant 3 : index
  memref.store %dv0_3, %d[%c0, %di0_3, %dj0_3, %c0] : memref<1x6x6x1xf64>
  %dv0_4 = arith.constant 6.0 : f64
  %di0_4 = arith.constant 0 : index
  %dj0_4 = arith.constant 4 : index
  memref.store %dv0_4, %d[%c0, %di0_4, %dj0_4, %c0] : memref<1x6x6x1xf64>
  %dv0_5 = arith.constant 2.0 : f64
  %di0_5 = arith.constant 0 : index
  %dj0_5 = arith.constant 5 : index
  memref.store %dv0_5, %d[%c0, %di0_5, %dj0_5, %c0] : memref<1x6x6x1xf64>
  %dv1_0 = arith.constant 1.0 : f64
  %di1_0 = arith.constant 1 : index
  %dj1_0 = arith.constant 0 : index
  memref.store %dv1_0, %d[%c0, %di1_0, %dj1_0, %c0] : memref<1x6x6x1xf64>
  %dv1_1 = arith.constant 8.0 : f64
  %di1_1 = arith.constant 1 : index
  %dj1_1 = arith.constant 1 : index
  memref.store %dv1_1, %d[%c0, %di1_1, %dj1_1, %c0] : memref<1x6x6x1xf64>
  %dv1_2 = arith.constant 4.0 : f64
  %di1_2 = arith.constant 1 : index
  %dj1_2 = arith.constant 2 : index
  memref.store %dv1_2, %d[%c0, %di1_2, %dj1_2, %c0] : memref<1x6x6x1xf64>
  %dv1_3 = arith.constant 0.0 : f64
  %di1_3 = arith.constant 1 : index
  %dj1_3 = arith.constant 3 : index
  memref.store %dv1_3, %d[%c0, %di1_3, %dj1_3, %c0] : memref<1x6x6x1xf64>
  %dv1_4 = arith.constant 7.0 : f64
  %di1_4 = arith.constant 1 : index
  %dj1_4 = arith.constant 4 : index
  memref.store %dv1_4, %d[%c0, %di1_4, %dj1_4, %c0] : memref<1x6x6x1xf64>
  %dv1_5 = arith.constant 3.0 : f64
  %di1_5 = arith.constant 1 : index
  %dj1_5 = arith.constant 5 : index
  memref.store %dv1_5, %d[%c0, %di1_5, %dj1_5, %c0] : memref<1x6x6x1xf64>
  %dv2_0 = arith.constant 2.0 : f64
  %di2_0 = arith.constant 2 : index
  %dj2_0 = arith.constant 0 : index
  memref.store %dv2_0, %d[%c0, %di2_0, %dj2_0, %c0] : memref<1x6x6x1xf64>
  %dv2_1 = arith.constant 9.0 : f64
  %di2_1 = arith.constant 2 : index
  %dj2_1 = arith.constant 1 : index
  memref.store %dv2_1, %d[%c0, %di2_1, %dj2_1, %c0] : memref<1x6x6x1xf64>
  %dv2_2 = arith.constant 5.0 : f64
  %di2_2 = arith.constant 2 : index
  %dj2_2 = arith.constant 2 : index
  memref.store %dv2_2, %d[%c0, %di2_2, %dj2_2, %c0] : memref<1x6x6x1xf64>
  %dv2_3 = arith.constant 1.0 : f64
  %di2_3 = arith.constant 2 : index
  %dj2_3 = arith.constant 3 : index
  memref.store %dv2_3, %d[%c0, %di2_3, %dj2_3, %c0] : memref<1x6x6x1xf64>
  %dv2_4 = arith.constant 8.0 : f64
  %di2_4 = arith.constant 2 : index
  %dj2_4 = arith.constant 4 : index
  memref.store %dv2_4, %d[%c0, %di2_4, %dj2_4, %c0] : memref<1x6x6x1xf64>
  %dv2_5 = arith.constant 4.0 : f64
  %di2_5 = arith.constant 2 : index
  %dj2_5 = arith.constant 5 : index
  memref.store %dv2_5, %d[%c0, %di2_5, %dj2_5, %c0] : memref<1x6x6x1xf64>
  %dv3_0 = arith.constant 3.0 : f64
  %di3_0 = arith.constant 3 : index
  %dj3_0 = arith.constant 0 : index
  memref.store %dv3_0, %d[%c0, %di3_0, %dj3_0, %c0] : memref<1x6x6x1xf64>
  %dv3_1 = arith.constant 10.0 : f64
  %di3_1 = arith.constant 3 : index
  %dj3_1 = arith.constant 1 : index
  memref.store %dv3_1, %d[%c0, %di3_1, %dj3_1, %c0] : memref<1x6x6x1xf64>
  %dv3_2 = arith.constant 6.0 : f64
  %di3_2 = arith.constant 3 : index
  %dj3_2 = arith.constant 2 : index
  memref.store %dv3_2, %d[%c0, %di3_2, %dj3_2, %c0] : memref<1x6x6x1xf64>
  %dv3_3 = arith.constant 2.0 : f64
  %di3_3 = arith.constant 3 : index
  %dj3_3 = arith.constant 3 : index
  memref.store %dv3_3, %d[%c0, %di3_3, %dj3_3, %c0] : memref<1x6x6x1xf64>
  %dv3_4 = arith.constant 9.0 : f64
  %di3_4 = arith.constant 3 : index
  %dj3_4 = arith.constant 4 : index
  memref.store %dv3_4, %d[%c0, %di3_4, %dj3_4, %c0] : memref<1x6x6x1xf64>
  %dv3_5 = arith.constant 5.0 : f64
  %di3_5 = arith.constant 3 : index
  %dj3_5 = arith.constant 5 : index
  memref.store %dv3_5, %d[%c0, %di3_5, %dj3_5, %c0] : memref<1x6x6x1xf64>
  %dv4_0 = arith.constant 4.0 : f64
  %di4_0 = arith.constant 4 : index
  %dj4_0 = arith.constant 0 : index
  memref.store %dv4_0, %d[%c0, %di4_0, %dj4_0, %c0] : memref<1x6x6x1xf64>
  %dv4_1 = arith.constant 0.0 : f64
  %di4_1 = arith.constant 4 : index
  %dj4_1 = arith.constant 1 : index
  memref.store %dv4_1, %d[%c0, %di4_1, %dj4_1, %c0] : memref<1x6x6x1xf64>
  %dv4_2 = arith.constant 7.0 : f64
  %di4_2 = arith.constant 4 : index
  %dj4_2 = arith.constant 2 : index
  memref.store %dv4_2, %d[%c0, %di4_2, %dj4_2, %c0] : memref<1x6x6x1xf64>
  %dv4_3 = arith.constant 3.0 : f64
  %di4_3 = arith.constant 4 : index
  %dj4_3 = arith.constant 3 : index
  memref.store %dv4_3, %d[%c0, %di4_3, %dj4_3, %c0] : memref<1x6x6x1xf64>
  %dv4_4 = arith.constant 10.0 : f64
  %di4_4 = arith.constant 4 : index
  %dj4_4 = arith.constant 4 : index
  memref.store %dv4_4, %d[%c0, %di4_4, %dj4_4, %c0] : memref<1x6x6x1xf64>
  %dv4_5 = arith.constant 6.0 : f64
  %di4_5 = arith.constant 4 : index
  %dj4_5 = arith.constant 5 : index
  memref.store %dv4_5, %d[%c0, %di4_5, %dj4_5, %c0] : memref<1x6x6x1xf64>
  %dv5_0 = arith.constant 5.0 : f64
  %di5_0 = arith.constant 5 : index
  %dj5_0 = arith.constant 0 : index
  memref.store %dv5_0, %d[%c0, %di5_0, %dj5_0, %c0] : memref<1x6x6x1xf64>
  %dv5_1 = arith.constant 1.0 : f64
  %di5_1 = arith.constant 5 : index
  %dj5_1 = arith.constant 1 : index
  memref.store %dv5_1, %d[%c0, %di5_1, %dj5_1, %c0] : memref<1x6x6x1xf64>
  %dv5_2 = arith.constant 8.0 : f64
  %di5_2 = arith.constant 5 : index
  %dj5_2 = arith.constant 2 : index
  memref.store %dv5_2, %d[%c0, %di5_2, %dj5_2, %c0] : memref<1x6x6x1xf64>
  %dv5_3 = arith.constant 4.0 : f64
  %di5_3 = arith.constant 5 : index
  %dj5_3 = arith.constant 3 : index
  memref.store %dv5_3, %d[%c0, %di5_3, %dj5_3, %c0] : memref<1x6x6x1xf64>
  %dv5_4 = arith.constant 0.0 : f64
  %di5_4 = arith.constant 5 : index
  %dj5_4 = arith.constant 4 : index
  memref.store %dv5_4, %d[%c0, %di5_4, %dj5_4, %c0] : memref<1x6x6x1xf64>
  %dv5_5 = arith.constant 7.0 : f64
  %di5_5 = arith.constant 5 : index
  %dj5_5 = arith.constant 5 : index
  memref.store %dv5_5, %d[%c0, %di5_5, %dj5_5, %c0] : memref<1x6x6x1xf64>
  %u = memref.alloca() : memref<6x6x1x1xf64>
  %v = memref.alloca() : memref<6x6x1x1x1x1xf64>
  %p = memref.alloca() : memref<6x6x1x1x1x1xf64>
  %y = memref.alloca() : memref<1x2x2x1xf64>
  linalg.winograd_filter_transform fmr(F_2_5) ins(%g : memref<1x5x5x1xf64>) outs(%u : memref<6x6x1x1xf64>)
  linalg.winograd_input_transform fmr(F_2_5) ins(%d : memref<1x6x6x1xf64>) outs(%v : memref<6x6x1x1x1x1xf64>)
  scf.for %a = %c0 to %cn step %c1 {
    scf.for %b = %c0 to %cn step %c1 {
      %x = memref.load %u[%a, %b, %c0, %c0] : memref<6x6x1x1xf64>
      %w = memref.load %v[%a, %b, %c0, %c0, %c0, %c0] : memref<6x6x1x1x1x1xf64>
      %q = arith.mulf %x, %w : f64
      memref.store %q, %p[%a, %b, %c0, %c0, %c0, %c0] : memref<6x6x1x1x1x1xf64>
    }
  }
  linalg.fill ins(%zero : f64) outs(%y : memref<1x2x2x1xf64>)
  linalg.winograd_output_transform fmr(F_2_5) ins(%p : memref<6x6x1x1x1x1xf64>) outs(%y : memref<1x2x2x1xf64>)
  %acc0 = arith.constant 0.0 : f64
  %total = scf.for %i = %c0 to %cm step %c1 iter_args(%t = %acc0) -> (f64) {
    %row = scf.for %j = %c0 to %cm step %c1 iter_args(%s = %t) -> (f64) {
      %e = memref.load %y[%c0, %i, %j, %c0] : memref<1x2x2x1xf64>
      %wi = arith.muli %i, %cm : index
      %wj = arith.addi %wi, %j : index
      %w1 = arith.addi %wj, %c1 : index
      %wf = arith.index_cast %w1 : index to i64
      %ff = arith.sitofp %wf : i64 to f64
      %pe = arith.mulf %e, %ff : f64
      %ns = arith.addf %s, %pe : f64
      scf.yield %ns : f64
    }
    scf.yield %row : f64
  }
  func.return %total : f64
}"##.to_owned()),
        ("linalg.pack/unpack (buffers)", f32_fn("t_pack_buffers", " %src = memref.alloca() : memref<4x4xf32>\n linalg.fill ins(%f2 : f32) outs(%src : memref<4x4xf32>)\n memref.store %f3, %src[%c1, %c1] : memref<4x4xf32>\n %p = memref.alloca() : memref<2x2x2x2xf32>\n linalg.pack %src inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %p : memref<4x4xf32> -> memref<2x2x2x2xf32>\n %u = memref.alloca() : memref<4x4xf32>\n linalg.unpack %p inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %u : memref<2x2x2x2xf32> -> memref<4x4xf32>\n %x = memref.load %p[%c0, %c0, %c1, %c1] : memref<2x2x2x2xf32>\n %y = memref.load %u[%c1, %c1] : memref<4x4xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32")),
        ("linalg on tensors (fill, matmul, transpose, map)", f32_fn("t_linalg_tensors", " %a = tensor.splat %f2 : tensor<2x2xf32>\n %b = tensor.splat %f3 : tensor<2x2xf32>\n %e = tensor.empty() : tensor<2x2xf32>\n %z = linalg.fill ins(%f1 : f32) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>\n %c = linalg.matmul ins(%a, %b : tensor<2x2xf32>, tensor<2x2xf32>) outs(%z : tensor<2x2xf32>) -> tensor<2x2xf32>\n %t0 = tensor.empty() : tensor<2x2xf32>\n %t = linalg.transpose ins(%c : tensor<2x2xf32>) outs(%t0 : tensor<2x2xf32>) permutation = [1, 0]\n %m0 = tensor.empty() : tensor<2x2xf32>\n %m = linalg.map ins(%t, %a : tensor<2x2xf32>, tensor<2x2xf32>) outs(%m0 : tensor<2x2xf32>) (%p: f32, %q: f32) {\n %y = arith.mulf %p, %q : f32\n linalg.yield %y : f32\n }\n %x = tensor.extract %m[%c1, %c0] : tensor<2x2xf32>\n %w = tensor.extract %z[%c0, %c0] : tensor<2x2xf32>\n %s = arith.addf %x, %w : f32\n func.return %s : f32")),
        ("tosa.matmul_t", f32_fn("t_matmul_t", "  %z = tosa.const {values = dense<0.0> : tensor<1xf32>} : () -> tensor<1xf32>\n  %a = tensor.from_elements %f2, %f3, %f2, %f3, %f2, %f3 : tensor<2x3xf32>\n  %one = arith.constant 1.0 : f32\n  %zero = arith.constant 0.0 : f32\n  %b = tensor.from_elements %one, %zero, %one, %zero, %one, %zero : tensor<2x3xf32>\n  %m = tosa.matmul_t %a, %b, %z, %z : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x2xf32>\n  %x = tensor.extract %m[%c1, %c0] : tensor<2x2xf32>\n  %y = tensor.extract %m[%c0, %c1] : tensor<2x2xf32>\n  %s = arith.addf %x, %y : f32\n  func.return %s : f32")),
        ("tosa.matmul_t (batched)", f32_fn("t_matmul_t_batch", "  %z = tosa.const {values = dense<0.0> : tensor<1xf32>} : () -> tensor<1xf32>\n  %a = tensor.splat %f2 : tensor<2x1x3xf32>\n  %b = tensor.splat %f3 : tensor<2x3xf32>\n  %m = tosa.matmul_t %a, %b, %z, %z : (tensor<2x1x3xf32>, tensor<2x3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x1x2xf32>\n  %x = tensor.extract %m[%c1, %c0, %c1] : tensor<2x1x2xf32>\n  func.return %x : f32")),
        ("tosa.row_gather", f32_fn("t_row_gather", "  %v0 = arith.constant 0.0 : f32\n  %v10 = arith.constant 10.0 : f32\n  %v11 = arith.constant 11.0 : f32\n  %v20 = arith.constant 20.0 : f32\n  %v21 = arith.constant 21.0 : f32\n  %v30 = arith.constant 30.0 : f32\n  %v31 = arith.constant 31.0 : f32\n  %values = tensor.from_elements %v0, %f1, %v10, %v11, %v20, %v21, %v30, %v31 : tensor<1x4x2xf32>\n  %i0 = arith.constant 1 : i32\n  %i1 = arith.constant 2 : i32\n  %indices = tensor.from_elements %i0, %i1 : tensor<1x2xi32>\n  %rc = tosa.const {values = dense<2> : tensor<1xi32>} : () -> tensor<1xi32>\n  %g = tosa.row_gather %values, %indices, %rc : (tensor<1x4x2xf32>, tensor<1x2xi32>, tensor<1xi32>) -> tensor<1x4x2xf32>\n  %a = tensor.extract %g[%c0, %c1, %c1] : tensor<1x4x2xf32>\n  %b = tensor.extract %g[%c0, %c1, %c0] : tensor<1x4x2xf32>\n  %s = arith.addf %a, %b : f32\n  func.return %s : f32")),
        ("tosa.matmul_t_block_scaled", f32_fn("t_matmul_t_block", "  %zero = arith.constant 0.0 : f32\n  %half = arith.constant 0.5 : f32\n  %four = arith.constant 4.0 : f32\n  %d1 = arith.addf %f1, %zero : f32\n  %dh = arith.addf %half, %zero : f32\n  %s2 = arith.addf %f2, %zero : f32\n  %s4 = arith.addf %four, %zero : f32\n  %ad = tensor.splat %d1 : tensor<1x1x32xf32>\n  %as = tensor.splat %s2 : tensor<1x1x1xf32>\n  %bd = tensor.splat %dh : tensor<1x1x32xf32>\n  %bs = tensor.splat %s4 : tensor<1x1x1xf32>\n\n  %m = tosa.matmul_t_block_scaled %ad, %as, %bd, %bs {block_size = BLOCK_SIZE_32} : (tensor<1x1x32xf32>, tensor<1x1x1xf32>, tensor<1x1x32xf32>, tensor<1x1x1xf32>) -> tensor<1x1x1xf32>\n  %x = tensor.extract %m[%c0, %c0, %c0] : tensor<1x1x1xf32>\n  func.return %x : f32")),
        ("tosa.cast_from_block_scaled", f32_fn("t_cast_from_block", "  %zero = arith.constant 0.0 : f32\n  %half = arith.constant 0.5 : f32\n  %four = arith.constant 4.0 : f32\n  %d1 = arith.addf %f1, %zero : f32\n  %dh = arith.addf %half, %zero : f32\n  %s2 = arith.addf %f2, %zero : f32\n  %s4 = arith.addf %four, %zero : f32\n  %ad = tensor.splat %d1 : tensor<1x1x32xf32>\n  %as = tensor.splat %s2 : tensor<1x1x1xf32>\n  %bd = tensor.splat %dh : tensor<1x1x32xf32>\n  %bs = tensor.splat %s4 : tensor<1x1x1xf32>\n\n  %c = tosa.cast_from_block_scaled %bd, %bs {block_size = BLOCK_SIZE_32} : (tensor<1x1x32xf32>, tensor<1x1x1xf32>) -> tensor<1x1x32xf32>\n  %x = tensor.extract %c[%c0, %c0, %c1] : tensor<1x1x32xf32>\n  func.return %x : f32")),
        ("tosa.conv2d_block_scaled", f32_fn("t_conv_block", "  %zero = arith.constant 0.0 : f32\n  %half = arith.constant 0.5 : f32\n  %four = arith.constant 4.0 : f32\n  %d1 = arith.addf %f1, %zero : f32\n  %dh = arith.addf %half, %zero : f32\n  %s2 = arith.addf %f2, %zero : f32\n  %s4 = arith.addf %four, %zero : f32\n  %ad = tensor.splat %d1 : tensor<1x1x32xf32>\n  %as = tensor.splat %s2 : tensor<1x1x1xf32>\n  %bd = tensor.splat %dh : tensor<1x1x32xf32>\n  %bs = tensor.splat %s4 : tensor<1x1x1xf32>\n\n  %id = tensor.splat %d1 : tensor<1x1x1x32xf32>\n  %is = tensor.splat %s2 : tensor<1x1x1x1xf32>\n  %wd = tensor.splat %dh : tensor<1x1x1x32xf32>\n  %ws = tensor.splat %s4 : tensor<1x1x1x1xf32>\n  %bias = tensor.splat %f1 : tensor<1xf32>\n  %pad = tosa.const_shape {values = dense<[0, 0, 0, 0]> : tensor<4xindex>} : () -> !tosa.shape<4>\n  %stride = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>\n  %dil = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>\n  %o = tosa.conv2d_block_scaled %id, %is, %wd, %ws, %bias, %pad, %stride, %dil {block_size = BLOCK_SIZE_32} : (tensor<1x1x1x32xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x32xf32>, tensor<1x1x1x1xf32>, tensor<1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x1x1x1xf32>\n  %x = tensor.extract %o[%c0, %c0, %c0, %c0] : tensor<1x1x1x1xf32>\n  func.return %x : f32")),
        ("tosa.max_pool2d / avg_pool2d (padded)", f32_fn("t_pools_padded", "  %f4 = arith.constant 4.0 : f32\n  %a = tensor.from_elements %f1, %f2, %f3, %f4 : tensor<1x2x2x1xf32>\n\n  %p = tosa.max_pool2d %a kernel(array<i64: 2, 2>) stride(array<i64: 1, 1>) pad(array<i64: 1, 1, 1, 1>) : (tensor<1x2x2x1xf32>) -> tensor<1x3x3x1xf32>\n  %q = tosa.avg_pool2d %a kernel(array<i64: 2, 2>) stride(array<i64: 1, 1>) pad(array<i64: 1, 1, 1, 1>) acc_type(f32) : (tensor<1x2x2x1xf32>) -> tensor<1x3x3x1xf32>\n  %x = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>\n  %y = tensor.extract %q[%c0, %c0, %c1, %c0] : tensor<1x3x3x1xf32>\n  %s = arith.addf %x, %y : f32\n  func.return %s : f32")),
        ("tosa.max_pool2d_adaptive / avg_pool2d_adaptive", f32_fn("t_pools_adaptive", "  %f4 = arith.constant 4.0 : f32\n  %a = tensor.from_elements %f1, %f2, %f3, %f4 : tensor<1x2x2x1xf32>\n\n  %zp = tosa.const {values = dense<0.0> : tensor<1xf32>} : () -> tensor<1xf32>\n  %k = tosa.const_shape {values = dense<[2, 2]> : tensor<2xindex>} : () -> !tosa.shape<2>\n  %st = tosa.const_shape {values = dense<[1, 1]> : tensor<2xindex>} : () -> !tosa.shape<2>\n  %pd = tosa.const_shape {values = dense<[1, 1, 1, 1]> : tensor<4xindex>} : () -> !tosa.shape<4>\n  %p = tosa.max_pool2d_adaptive %a, %k, %st, %pd nan_mode PROPAGATE : (tensor<1x2x2x1xf32>, !tosa.shape<2>, !tosa.shape<2>, !tosa.shape<4>) -> tensor<1x3x3x1xf32>\n  %q = tosa.avg_pool2d_adaptive %a, %zp, %zp, %k, %st, %pd acc_type(f32) : (tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, !tosa.shape<2>, !tosa.shape<2>, !tosa.shape<4>) -> tensor<1x3x3x1xf32>\n  %x = tensor.extract %p[%c0, %c1, %c1, %c0] : tensor<1x3x3x1xf32>\n  %y = tensor.extract %q[%c0, %c0, %c1, %c0] : tensor<1x3x3x1xf32>\n  %s = arith.addf %x, %y : f32\n  func.return %s : f32")),
        ("tosa.fft2d (forward, inverse)", f32_fn("t_fft_round_trip", "  %z = arith.constant 0.0 : f32\n  %re0 = tensor.splat %z : tensor<1x4x4xf32>\n  %re = tensor.insert %f1 into %re0[%c0, %c0, %c1] : tensor<1x4x4xf32>\n  %im = tensor.splat %z : tensor<1x4x4xf32>\n  %or, %oi = tosa.fft2d %re, %im inverse(false) : (tensor<1x4x4xf32>, tensor<1x4x4xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xf32>)\n  %ir, %ii = tosa.fft2d %or, %oi inverse(true) : (tensor<1x4x4xf32>, tensor<1x4x4xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xf32>)\n  %x = tensor.extract %oi[%c0, %c0, %c1] : tensor<1x4x4xf32>\n  %y = tensor.extract %ir[%c0, %c0, %c1] : tensor<1x4x4xf32>\n  %s = arith.addf %x, %y : f32\n  func.return %s : f32")),
        ("linalg.fill/copy", f32_fn("t_fillcopy", " %a = memref.alloca() : memref<2x3xf32>\n %b = memref.alloca() : memref<2x3xf32>\n linalg.fill ins(%f3 : f32) outs(%a : memref<2x3xf32>)\n linalg.copy ins(%a : memref<2x3xf32>) outs(%b : memref<2x3xf32>)\n %x = memref.load %b[%c1, %c1] : memref<2x3xf32>\n func.return %x : f32")),
        ("linalg.matmul", f32_fn("t_matmul2", " %a = memref.alloca() : memref<2x2xf32>\n %b = memref.alloca() : memref<2x2xf32>\n %c = memref.alloca() : memref<2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x2xf32>)\n linalg.fill ins(%f3 : f32) outs(%b : memref<2x2xf32>)\n linalg.fill ins(%f1 : f32) outs(%c : memref<2x2xf32>)\n linalg.matmul ins(%a, %b : memref<2x2xf32>, memref<2x2xf32>) outs(%c : memref<2x2xf32>)\n %x = memref.load %c[%c0, %c1] : memref<2x2xf32>\n func.return %x : f32")),
        ("linalg.transpose/elementwise", f32_fn("t_transpose2", " %a = memref.alloca() : memref<2x3xf32>\n %t = memref.alloca() : memref<3x2xf32>\n %s = memref.alloca() : memref<3x2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)\n memref.store %f3, %a[%c0, %c1] : memref<2x3xf32>\n linalg.transpose ins(%a : memref<2x3xf32>) outs(%t : memref<3x2xf32>) permutation = [1, 0]\n linalg.elementwise kind=#linalg.elementwise_kind<add> ins(%t, %t : memref<3x2xf32>, memref<3x2xf32>) outs(%s : memref<3x2xf32>)\n %x = memref.load %s[%c1, %c0] : memref<3x2xf32>\n func.return %x : f32")),
        ("linalg.dot", f32_fn("t_dot", " %a = memref.alloca() : memref<4xf32>\n %b = memref.alloca() : memref<4xf32>\n %o = memref.alloca() : memref<f32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<4xf32>)\n linalg.fill ins(%f3 : f32) outs(%b : memref<4xf32>)\n memref.store %f1, %o[] : memref<f32>\n linalg.dot ins(%a, %b : memref<4xf32>, memref<4xf32>) outs(%o : memref<f32>)\n %x = memref.load %o[] : memref<f32>\n func.return %x : f32")),
        ("linalg.conv_2d_nhwc_hwcf", f32_fn("t_conv", " %i = memref.alloca() : memref<1x4x4x1xf32>\n %k = memref.alloca() : memref<2x2x1x1xf32>\n %o = memref.alloca() : memref<1x2x2x1xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x4x4x1xf32>)\n linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x1x1xf32>)\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x1xf32>)\n linalg.conv_2d_nhwc_hwcf {strides = dense<2> : tensor<2xi64>} ins(%i, %k : memref<1x4x4x1xf32>, memref<2x2x1x1xf32>) outs(%o : memref<1x2x2x1xf32>)\n %x = memref.load %o[%c0, %c1, %c1, %c0] : memref<1x2x2x1xf32>\n func.return %x : f32")),
        ("linalg.pooling_nhwc_max", f32_fn("t_pool", " %i = memref.alloca() : memref<1x2x2x1xf32>\n %w = memref.alloca() : memref<2x2xf32>\n %o = memref.alloca() : memref<1x1x1x1xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x2x2x1xf32>)\n memref.store %f3, %i[%c0, %c1, %c0, %c0] : memref<1x2x2x1xf32>\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x1x1xf32>)\n linalg.pooling_nhwc_max ins(%i, %w : memref<1x2x2x1xf32>, memref<2x2xf32>) outs(%o : memref<1x1x1x1xf32>)\n %x = memref.load %o[%c0, %c0, %c0, %c0] : memref<1x1x1x1xf32>\n func.return %x : f32")),
        ("linalg.generic", f32_fn("t_generic", " %a = memref.alloca() : memref<4xf32>\n %b = memref.alloca() : memref<4xf32>\n %s = memref.alloca() : memref<f32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<4xf32>)\n memref.store %f1, %a[%c1] : memref<4xf32>\n linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]} ins(%a : memref<4xf32>) outs(%b : memref<4xf32>) {\n ^bb0(%x: f32, %y: f32):\n %r = arith.addf %x, %x : f32\n linalg.yield %r : f32\n }\n memref.store %f1, %s[] : memref<f32>\n linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> ()>], iterator_types = [\"reduction\"]} ins(%b : memref<4xf32>) outs(%s : memref<f32>) {\n ^bb0(%x: f32, %acc: f32):\n %r = arith.addf %x, %acc : f32\n linalg.yield %r : f32\n }\n %v = memref.load %s[] : memref<f32>\n func.return %v : f32")),
        ("linalg.map/reduce/broadcast", f32_fn("t_mapreduce", " %a = memref.alloca() : memref<2x3xf32>\n %b = memref.alloca() : memref<2x3xf32>\n %s = memref.alloca() : memref<2xf32>\n %z = arith.constant 0.0 : f32\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)\n linalg.map ins(%a : memref<2x3xf32>) outs(%b : memref<2x3xf32>) (%x: f32) {\n %y = arith.addf %x, %f1 : f32\n linalg.yield %y : f32\n }\n linalg.fill ins(%z : f32) outs(%s : memref<2xf32>)\n linalg.reduce ins(%b : memref<2x3xf32>) outs(%s : memref<2xf32>) dimensions = [1] (%in: f32, %init: f32) {\n %t = arith.addf %in, %init : f32\n linalg.yield %t : f32\n }\n %v = memref.load %s[%c1] : memref<2xf32>\n func.return %v : f32")),
        ("bufferization.clone/materialize", f32_fn("t_clone", " %f = arith.constant 4.5 : f32\n %m = memref.alloca() : memref<2xf32>\n memref.store %f, %m[%c0] : memref<2xf32>\n %c = bufferization.clone %m : memref<2xf32> to memref<2xf32>\n %d = memref.alloca() : memref<2xf32>\n bufferization.materialize_in_destination %c in %d : (memref<2xf32>, memref<2xf32>) -> ()\n %x = memref.load %d[%c0] : memref<2xf32>\n memref.dealloc %c : memref<2xf32>\n func.return %x : f32")),
        ("bufferization.alloc_tensor", "func.func @t_alloc() -> index {\n %n = arith.constant 5 : index\n %c0 = arith.constant 0 : index\n %t = bufferization.alloc_tensor(%n) : tensor<?xf32>\n %d = tensor.dim %t, %c0 : tensor<?xf32>\n bufferization.dealloc_tensor %t : tensor<?xf32>\n func.return %d : index\n}".to_owned()),
        ("async.execute/await", f32_fn("t_async", " %a = arith.constant 1.5 : f32\n %t, %v = async.execute -> !async.value<f32> {\n %b = arith.addf %a, %a : f32\n async.yield %b : f32\n }\n async.await %t : !async.token\n %r = async.await %v : !async.value<f32>\n func.return %r : f32")),
        ("tosa elementwise", f32_fn("t_tosa_add", " %a = tensor.splat %f2 : tensor<2x3xf32>\n %b = tensor.splat %f3 : tensor<1x3xf32>\n %s = tosa.add %a, %b : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>\n %x = tensor.extract %s[%c1, %c1] : tensor<2x3xf32>\n func.return %x : f32")),
        ("tosa.matmul/reduce", f32_fn("t_tosa_matmul", " %a = tensor.splat %f2 : tensor<1x2x3xf32>\n %b = tensor.splat %f3 : tensor<1x3x2xf32>\n %m = tosa.matmul %a, %b : (tensor<1x2x3xf32>, tensor<1x3x2xf32>) -> tensor<1x2x2xf32>\n %r = tosa.reduce_sum %m {axis = 1 : i32} : (tensor<1x2x2xf32>) -> tensor<1x1x2xf32>\n %x = tensor.extract %r[%c0, %c0, %c1] : tensor<1x1x2xf32>\n func.return %x : f32")),
        ("tosa.conv2d", f32_fn("t_tosa_conv", " %i = tensor.splat %f2 : tensor<1x3x3x1xf32>\n %w = tensor.splat %f3 : tensor<1x2x2x1xf32>\n %b = tensor.splat %f2 : tensor<1xf32>\n %z = arith.constant 0.0 : f32\n %zp = tensor.splat %z : tensor<1xf32>\n %o = tosa.conv2d %i, %w, %b, %zp, %zp {pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>} : (tensor<1x3x3x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>\n %x = tensor.extract %o[%c0, %c1, %c1, %c0] : tensor<1x2x2x1xf32>\n func.return %x : f32")),
        ("tosa.slice/tile/reverse", f32_fn("t_tosa_views", " %k = tosa.const {values = dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>} : () -> tensor<4xf32>\n %st = tosa.const_shape {values = dense<[1]> : tensor<1xindex>} : () -> tensor<1xindex>\n %sz = tosa.const_shape {values = dense<[2]> : tensor<1xindex>} : () -> tensor<1xindex>\n %s = tosa.slice %k, %st, %sz : (tensor<4xf32>, tensor<1xindex>, tensor<1xindex>) -> tensor<2xf32>\n %t = tosa.tile %s {multiples = array<i64: 2>} : (tensor<2xf32>) -> tensor<4xf32>\n %r = tosa.reverse %t {axis = 0 : i32} : (tensor<4xf32>) -> tensor<4xf32>\n %x = tensor.extract %r[%c0] : tensor<4xf32>\n func.return %x : f32")),
        ("shape", "func.func @t_shape() -> index {\n %c1 = arith.constant 1 : index\n %n = arith.constant 6 : index\n %t = tensor.empty(%n) : tensor<?x4xf32>\n %s = shape.shape_of %t : tensor<?x4xf32> -> tensor<2xindex>\n %e0 = shape.get_extent %s, %c1 : tensor<2xindex>, index -> index\n %k = shape.const_size 10\n %sum = shape.add %e0, %k : index, index -> index\n %sh = shape.const_shape [2, 3, 5] : tensor<3xindex>\n %ne = shape.num_elements %sh : tensor<3xindex> -> index\n %r = shape.add %sum, %ne : index, index -> index\n func.return %r : index\n}".to_owned()),
        ("omp", "func.func @t_omp() -> i32 {\n %m = memref.alloca() : memref<1xi32>\n %c0 = arith.constant 0 : index\n %z = arith.constant 0 : i32\n %lb = arith.constant 0 : i32\n %ub = arith.constant 5 : i32\n %st = arith.constant 1 : i32\n memref.store %z, %m[%c0] : memref<1xi32>\n omp.parallel {\n omp.wsloop {\n omp.loop_nest (%i) : i32 = (%lb) to (%ub) step (%st) {\n %old = memref.load %m[%c0] : memref<1xi32>\n %new = arith.addi %old, %i : i32\n memref.store %new, %m[%c0] : memref<1xi32>\n omp.yield\n }\n }\n omp.terminator\n }\n omp.barrier\n %r = memref.load %m[%c0] : memref<1xi32>\n func.return %r : i32\n}".to_owned()),
        ("acc", "func.func @t_acc() -> i32 {\n %m = memref.alloca() : memref<1xi32>\n %c0 = arith.constant 0 : index\n %one = arith.constant 1 : i32\n %z = arith.constant 0 : i32\n memref.store %z, %m[%c0] : memref<1xi32>\n acc.parallel {\n %a = memref.load %m[%c0] : memref<1xi32>\n %b = arith.addi %a, %one : i32\n memref.store %b, %m[%c0] : memref<1xi32>\n acc.yield\n }\n %r = memref.load %m[%c0] : memref<1xi32>\n func.return %r : i32\n}".to_owned()),
        ("emitc", "func.func @t_emitc() -> i32 {\n %a = \"emitc.constant\"() <{value = 7 : i32}> : () -> i32\n %b = \"emitc.constant\"() <{value = 5 : i32}> : () -> i32\n %s = \"emitc.add\"(%a, %b) : (i32, i32) -> i32\n %v = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>\n \"emitc.assign\"(%v, %s) : (!emitc.lvalue<i32>, i32) -> ()\n \"emitc.mul_assign\"(%v, %b) : (!emitc.lvalue<i32>, i32) -> ()\n %r = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32\n func.return %r : i32\n}".to_owned()),
        ("bufferization.to_tensor/to_buffer", f32_fn("t_totensor", " %f = arith.constant 6.5 : f32\n %m = memref.alloca() : memref<3xf32>\n memref.store %f, %m[%c0] : memref<3xf32>\n %t = bufferization.to_tensor %m : memref<3xf32> to tensor<3xf32>\n %b = bufferization.to_buffer %t : tensor<3xf32> to memref<3xf32>\n %x = memref.load %b[%c0] : memref<3xf32>\n func.return %x : f32")),
        ("async groups", "func.func @t_group() -> index {\n %n = arith.constant 2 : index\n %g = async.create_group %n : !async.group\n %t1 = async.execute { async.yield }\n %t2 = async.execute { async.yield }\n %r1 = async.add_to_group %t1, %g : !async.token\n %r2 = async.add_to_group %t2, %g : !async.token\n async.await_all %g\n func.return %r2 : index\n}".to_owned()),
        ("quant", f32_fn("t_quant", " %x = arith.constant 2.6 : f32\n %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5:10>\n %y = quant.dcast %q : !quant.uniform<i8:f32, 0.5:10> to f32\n func.return %y : f32")),
        ("spirv", "func.func @t_spirv() -> f32 {\n %a = spirv.Constant 20 : i32\n %b = spirv.Constant 6 : i32\n %s = spirv.IAdd %a, %b : i32\n %m = spirv.IMul %s, %b : i32\n %d = spirv.SDiv %m, %a : i32\n %lt = spirv.SLessThan %b, %a : i32\n %x = spirv.ConvertSToF %d : i32 to f32\n %y = spirv.ConvertSToF %b : i32 to f32\n %r = spirv.Select %lt, %x, %y : i1, f32\n %q = spirv.GL.Sqrt %r : f32\n %lo = spirv.Constant 0.0 : f32\n %hi = spirv.Constant 2.0 : f32\n %c = spirv.GL.FClamp %q, %lo, %hi : f32\n func.return %c : f32\n}".to_owned()),
        ("spirv integer extras", "func.func @t_spirv_bits() -> i32 {\n %a = spirv.Constant -7 : i32\n %b = spirv.Constant 3 : i32\n %m = spirv.SMod %a, %b : i32\n %r = spirv.BitReverse %b : i32\n %c = spirv.BitCount %r : i32\n %o = spirv.Constant 1 : i32\n %n = spirv.Constant 3 : i32\n %f = spirv.BitFieldUExtract %b, %o, %o : i32, i32, i32\n %i = spirv.BitFieldInsert %a, %b, %o, %n : i32, i32, i32\n %p = spirv.IAddCarry %a, %b : !spirv.struct<(i32, i32)>\n %pc = spirv.CompositeExtract %p[1 : i32] : !spirv.struct<(i32, i32)>\n %w = spirv.UMulExtended %a, %b : !spirv.struct<(i32, i32)>\n %wh = spirv.CompositeExtract %w[1 : i32] : !spirv.struct<(i32, i32)>\n %big = spirv.Constant 40 : i32\n %sh = spirv.ShiftLeftLogical %b, %big : i32\n %s1 = spirv.IAdd %m, %c : i32\n %s2 = spirv.IAdd %s1, %f : i32\n %s3 = spirv.IAdd %s2, %i : i32\n %s4 = spirv.IAdd %s3, %pc : i32\n %s5 = spirv.IAdd %s4, %wh : i32\n %s6 = spirv.IAdd %s5, %sh : i32\n func.return %s6 : i32\n}".to_owned()),
        ("spirv float tests", "func.func @t_spirv_float() -> f32 {\n %z = spirv.Constant 0.0 : f32\n %o = spirv.Constant 1.5 : f32\n %n = spirv.FDiv %z, %z : f32\n %i = spirv.FDiv %o, %z : f32\n %t1 = spirv.IsNan %n : f32\n %t2 = spirv.IsInf %i : f32\n %t3 = spirv.IsFinite %o : f32\n %t4 = spirv.IsNormal %o : f32\n %t5 = spirv.Unordered %n, %o : f32\n %a1 = spirv.LogicalAnd %t1, %t2 : i1\n %a2 = spirv.LogicalAnd %t3, %t4 : i1\n %a3 = spirv.LogicalAnd %a1, %a2 : i1\n %a4 = spirv.LogicalAnd %a3, %t5 : i1\n %fm = spirv.FMod %o, %n : f32\n %m = spirv.Constant -2.0 : f32\n %fm2 = spirv.FMod %o, %m : f32\n %r = spirv.Select %a4, %fm2, %o : i1, f32\n func.return %r : f32\n}".to_owned()),
        ("spirv composites and matrices", "func.func @t_spirv_matrix() -> f32 {\n %a = spirv.Constant 1.0 : f32\n %b = spirv.Constant 2.0 : f32\n %c = spirv.Constant 3.0 : f32\n %d = spirv.Constant 4.0 : f32\n %c0 = spirv.CompositeConstruct %a, %b : (f32, f32) -> vector<2xf32>\n %c1 = spirv.CompositeConstruct %c, %d : (f32, f32) -> vector<2xf32>\n %m = spirv.CompositeConstruct %c0, %c1 : (vector<2xf32>, vector<2xf32>) -> !spirv.matrix<2 x vector<2xf32>>\n %p = spirv.MatrixTimesMatrix %m, %m : !spirv.matrix<2 x vector<2xf32>>, !spirv.matrix<2 x vector<2xf32>> -> !spirv.matrix<2 x vector<2xf32>>\n %t = spirv.Transpose %p : !spirv.matrix<2 x vector<2xf32>> -> !spirv.matrix<2 x vector<2xf32>>\n %v = spirv.MatrixTimesVector %t, %c0 : !spirv.matrix<2 x vector<2xf32>>, vector<2xf32> -> vector<2xf32>\n %w = spirv.VectorTimesMatrix %v, %m : vector<2xf32>, !spirv.matrix<2 x vector<2xf32>> -> vector<2xf32>\n %q = spirv.VectorShuffle [1 : i32, 2 : i32] %w, %c1 : vector<2xf32>, vector<2xf32> -> vector<2xf32>\n %x = spirv.Dot %q, %w : vector<2xf32> -> f32\n %e = spirv.CompositeInsert %x, %q[0 : i32] : f32 into vector<2xf32>\n %y = spirv.CompositeExtract %e[0 : i32] : vector<2xf32>\n func.return %y : f32\n}".to_owned()),
        ("spirv module, memory and control flow", "func.func @t_spirv_flow() -> i32 {\n %zero = spirv.Constant 0 : i32\n %one = spirv.Constant 1 : i32\n %ten = spirv.Constant 10 : i32\n %i = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>\n %st = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>\n %f = spirv.AccessChain %st[%zero] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>\n spirv.Store \"Function\" %f, %zero : i32\n spirv.mlir.loop {\n spirv.Branch ^header\n ^header:\n %iv = spirv.Load \"Function\" %i : i32\n %lt = spirv.SLessThan %iv, %ten : i32\n spirv.BranchConditional %lt, ^body, ^merge\n ^body:\n %e = spirv.AccessChain %st[%one, %zero] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<4 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>\n %iv2 = spirv.Load \"Function\" %i : i32\n spirv.Store \"Function\" %e, %iv2 : i32\n %s = spirv.Load \"Function\" %f : i32\n %s2 = spirv.IAdd %s, %iv2 : i32\n spirv.Store \"Function\" %f, %s2 : i32\n spirv.Branch ^continue\n ^continue:\n %n = spirv.IAdd %iv2, %one : i32\n spirv.Store \"Function\" %i, %n : i32\n spirv.Branch ^header\n ^merge:\n spirv.mlir.merge\n }\n %c = spirv.SGreaterThan %ten, %zero : i32\n %y = spirv.mlir.selection -> i32 {\n spirv.BranchConditional %c, ^then, ^else\n ^then:\n %a = spirv.Load \"Function\" %f : i32\n spirv.Branch ^merge(%a : i32)\n ^else:\n spirv.Branch ^merge(%zero : i32)\n ^merge(%p: i32):\n spirv.mlir.merge %p : i32\n }\n %w = spirv.IAdd %y, %y : i32\n spirv.ReturnValue %w : i32\n}".to_owned()),
        ("wasmssa numeric", "func.func @t_wasm_numeric() -> i32 {\n %a = wasmssa.const 7 : i32\n %b = wasmssa.const 5 : i32\n %c = wasmssa.const 3 : i32\n %s = wasmssa.add %a %b : i32\n %lt = wasmssa.lt_si %b %a : i32 -> i32\n %r = wasmssa.select %lt, %s, %b : i32\n %n = wasmssa.clz %c : i32\n %p = wasmssa.popcnt %a : i32\n %rl = wasmssa.rotl %a by %c bits : i32\n %sh = wasmssa.shl %a by %n bits : i32\n %ex = wasmssa.extend 8 low bits from %rl : i32\n %f = wasmssa.const 3000000000.5 : f32\n %ts = wasmssa.trunc_sat_si %f : f32 to i32\n %tu = wasmssa.trunc_sat_ui %f : f32 to i32\n %x1 = wasmssa.add %r %n : i32\n %x2 = wasmssa.add %x1 %p : i32\n %x3 = wasmssa.add %x2 %rl : i32\n %x4 = wasmssa.add %x3 %sh : i32\n %x5 = wasmssa.add %x4 %ex : i32\n %x6 = wasmssa.add %x5 %ts : i32\n %x7 = wasmssa.add %x6 %tu : i32\n func.return %x7 : i32\n}".to_owned()),
        ("wasmssa locals", "func.func @t_wasm_locals() -> i32 {\n %x = wasmssa.local of type i32\n %c = wasmssa.const 2 : i32\n %t = wasmssa.local_tee %x : ref to i32 to %c : i32\n %y = wasmssa.local_get %x : ref to i32\n %s = wasmssa.add %y %t : i32\n func.return %s : i32\n}".to_owned()),
        ("wasmssa function with a loop", "wasmssa.func @t_wasm_flow() -> i32 {\n %zero = wasmssa.const 0 : i32\n %one = wasmssa.const 1 : i32\n %ten = wasmssa.const 10 : i32\n wasmssa.loop(%zero, %zero) : i32, i32 : {\n ^entry(%i: i32, %s: i32):\n %s2 = wasmssa.add %s %i : i32\n %i2 = wasmssa.add %i %one : i32\n %more = wasmssa.lt_si %i2 %ten : i32 -> i32\n wasmssa.branch_if %more to level 0 with args(%i2, %s2 : i32, i32) else ^done\n ^done:\n wasmssa.block_return %s2 : i32\n } > ^next\n^next(%r: i32):\n %c = wasmssa.const 1 : i32\n wasmssa.if %c : {\n %a = wasmssa.add %r %one : i32\n wasmssa.block_return %a : i32\n } else {\n wasmssa.block_return %r : i32\n } > ^out\n^out(%o: i32):\n wasmssa.return %o : i32\n}".to_owned()),
        ("spirv.func with variables", "spirv.func @t_spirv_func() -> i32 \"None\" {\n %c = spirv.Constant 21 : i32\n %x = spirv.Variable init(%c) : !spirv.ptr<i32, Function>\n %v = spirv.Load \"Function\" %x : i32\n %one = spirv.Constant 1 : i32\n %w = spirv.IAdd %v, %one : i32\n spirv.Store \"Function\" %x, %w : i32\n %r = spirv.Load \"Function\" %x : i32\n spirv.ReturnValue %r : i32\n}".to_owned()),
        ("shard", f32_fn("t_shard", " %t = tensor.splat %f3 : tensor<4xf32>\n %s = \"shard.sharding\"() <{grid = @g, split_axes = []}> : () -> !shard.sharding\n %x = \"shard.shard\"(%t, %s) : (tensor<4xf32>, !shard.sharding) -> tensor<4xf32>\n %y = \"shard.all_reduce\"(%x) <{grid = @g, reduction = #shard<partial sum>}> : (tensor<4xf32>) -> tensor<4xf32>\n %p = \"shard.process_linear_index\"() <{grid = @g}> : () -> index\n %v = tensor.extract %y[%p] : tensor<4xf32>\n func.return %v : f32").replacen("func.func @t_shard", "shard.grid @g(shape = 1)\nfunc.func @t_shard", 1)),
        ("llvm arithmetic", "func.func @t_llvm_arith() -> i32 {\n %a = \"llvm.mlir.constant\"() <{value = 20 : i32}> : () -> i32\n %b = \"llvm.mlir.constant\"() <{value = 6 : i32}> : () -> i32\n %s = \"llvm.add\"(%a, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %m = \"llvm.mul\"(%s, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %d = \"llvm.sdiv\"(%m, %a) : (i32, i32) -> i32\n %lt = \"llvm.icmp\"(%b, %a) <{predicate = 2 : i64}> : (i32, i32) -> i1\n %r = \"llvm.select\"(%lt, %d, %b) : (i1, i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("llvm memory", "func.func @t_llvm_memory() -> i32 {\n %n = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64\n %one = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64\n %v = \"llvm.mlir.constant\"() <{value = 42 : i32}> : () -> i32\n %p = \"llvm.alloca\"(%n) <{elem_type = i32, alignment = 4 : i64}> : (i64) -> !llvm.ptr\n %q = \"llvm.getelementptr\"(%p, %one) <{elem_type = i32, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr\n \"llvm.store\"(%v, %q) : (i32, !llvm.ptr) -> ()\n %x = \"llvm.load\"(%q) : (!llvm.ptr) -> i32\n func.return %x : i32\n}".to_owned()),
        ("llvm memory in mlir syntax", "func.func @t_llvm_memory_syntax() -> i32 {\n %n = arith.constant 4 : i64\n %one = arith.constant 1 : index\n %five = arith.constant 5 : i32\n %nine = arith.constant 9 : i32\n %p = llvm.alloca %n x i32 {alignment = 4 : i64} : (i64) -> !llvm.ptr\n %q = llvm.getelementptr %p[%one] : (!llvm.ptr, index) -> !llvm.ptr, i32\n llvm.store %five, %q {alignment = 4 : i64} : i32, !llvm.ptr\n %pair = llvm.cmpxchg %q, %five, %nine seq_cst seq_cst : !llvm.ptr, i32\n %old = \"llvm.extractvalue\"(%pair) <{position = array<i64: 0>}> : (!llvm.struct<(i32, i1)>) -> i32\n %added = llvm.atomicrmw add %q, %five seq_cst : !llvm.ptr, i32\n %now = llvm.load %q : !llvm.ptr -> i32\n %f = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i32>\n %w = llvm.load %f : !llvm.ptr -> i32\n %i = llvm.ptrtoint %q : !llvm.ptr to i64\n %back = llvm.inttoptr %i : i64 to !llvm.ptr\n %again = llvm.load %back : !llvm.ptr -> i32\n %s = arith.addi %old, %added : i32\n %s2 = arith.addi %s, %now : i32\n %s3 = arith.addi %s2, %again : i32\n %r = arith.addi %s3, %w : i32\n func.return %r : i32\n}".to_owned()),
        ("llvm branches", "func.func @t_llvm_branch() -> f32 {\n %a = \"llvm.mlir.constant\"() <{value = 9.0 : f32}> : () -> f32\n %t = \"llvm.mlir.constant\"() <{value = true}> : () -> i1\n \"llvm.cond_br\"(%t)[^yes, ^no] <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (i1) -> ()\n^yes:\n %r = \"llvm.intr.sqrt\"(%a) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32\n \"llvm.br\"()[^done(%r : f32)] : () -> ()\n^no:\n \"llvm.br\"()[^done(%a : f32)] : () -> ()\n^done(%x: f32):\n \"llvm.return\"(%x) : (f32) -> ()\n}".to_owned()),
        ("llvm intrinsics", "func.func @t_llvm_intr() -> i32 {\n %n = \"llvm.mlir.constant\"() <{value = 8 : i64}> : () -> i64\n %four = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64\n %v = \"llvm.mlir.constant\"() <{value = 7 : i8}> : () -> i8\n %a = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr\n %b = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr\n \"llvm.intr.memset\"(%a, %v, %four) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()\n \"llvm.intr.memcpy\"(%b, %a, %four) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()\n %x = \"llvm.load\"(%b) : (!llvm.ptr) -> i32\n %big = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32\n %small = \"llvm.mlir.constant\"() <{value = 9 : i32}> : () -> i32\n %m = \"llvm.intr.smax\"(%big, %small) : (i32, i32) -> i32\n %c = \"llvm.intr.ucmp\"(%big, %small) : (i32, i32) -> i32\n %s = \"llvm.add\"(%m, %c) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %r = \"llvm.add\"(%s, %x) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("llvm saturating, overflow and bit intrinsics", r#"func.func @t_llvm_sat() -> i32 {
 %max = "llvm.mlir.constant"() <{value = 2147483647 : i32}> : () -> i32
 %five = "llvm.mlir.constant"() <{value = 5 : i32}> : () -> i32
 %m1 = "llvm.mlir.constant"() <{value = -1 : i32}> : () -> i32
 %a = "llvm.intr.sadd.sat"(%max, %five) : (i32, i32) -> i32
 %b = "llvm.intr.uadd.sat"(%m1, %five) : (i32, i32) -> i32
 %c = "llvm.intr.usub.sat"(%five, %max) : (i32, i32) -> i32
 %d = "llvm.intr.ssub.sat"(%five, %max) : (i32, i32) -> i32
 %e = "llvm.intr.ushl.sat"(%five, %five) : (i32, i32) -> i32
 %p = "llvm.intr.sadd.with.overflow"(%max, %five) : (i32, i32) -> !llvm.struct<(i32, i1)>
 %pf = "llvm.extractvalue"(%p) <{position = array<i64: 1>}> : (!llvm.struct<(i32, i1)>) -> i1
 %f = "llvm.zext"(%pf) : (i1) -> i32
 %q = "llvm.intr.umul.with.overflow"(%m1, %five) : (i32, i32) -> !llvm.struct<(i32, i1)>
 %qv = "llvm.extractvalue"(%q) <{position = array<i64: 0>}> : (!llvm.struct<(i32, i1)>) -> i32
 %g = "llvm.intr.bitreverse"(%five) : (i32) -> i32
 %s1 = "llvm.add"(%a, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s2 = "llvm.add"(%s1, %c) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s3 = "llvm.add"(%s2, %d) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s4 = "llvm.add"(%s3, %e) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s5 = "llvm.add"(%s4, %f) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s6 = "llvm.add"(%s5, %qv) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %s7 = "llvm.add"(%s6, %g) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 func.return %s7 : i32
}"#.to_owned()),
        ("llvm masked memory, vector-predicated and vector intrinsics", r#"func.func @t_llvm_vec() -> i32 {
 %n = "llvm.mlir.constant"() <{value = 4 : i64}> : () -> i64
 %buf = "llvm.alloca"(%n) <{elem_type = i32}> : (i64) -> !llvm.ptr
 %v = "llvm.mlir.constant"() <{value = dense<[1, 2, 3, 4]> : vector<4xi32>}> : () -> vector<4xi32>
 %m = "llvm.mlir.constant"() <{value = dense<[true, false, true, true]> : vector<4xi1>}> : () -> vector<4xi1>
 %pass = "llvm.mlir.constant"() <{value = dense<100> : vector<4xi32>}> : () -> vector<4xi32>
 "llvm.intr.masked.store"(%v, %buf, %m) <{alignment = 4 : i32}> : (vector<4xi32>, !llvm.ptr, vector<4xi1>) -> ()
 %l = "llvm.intr.masked.load"(%buf, %m, %pass) <{alignment = 4 : i32}> : (!llvm.ptr, vector<4xi1>, vector<4xi32>) -> vector<4xi32>
 %evl = "llvm.mlir.constant"() <{value = 3 : i32}> : () -> i32
 %start = "llvm.mlir.constant"() <{value = 10 : i32}> : () -> i32
 %r = "llvm.intr.vp.reduce.add"(%start, %l, %m, %evl) : (i32, vector<4xi32>, vector<4xi1>, i32) -> i32
 %one = "llvm.mlir.constant"() <{value = dense<1> : vector<4xi32>}> : () -> vector<4xi32>
 %ss = "llvm.intr.vp.add"(%l, %one, %m, %evl) : (vector<4xi32>, vector<4xi32>, vector<4xi1>, i32) -> vector<4xi32>
 %i0 = "llvm.mlir.constant"() <{value = 0 : i32}> : () -> i32
 %x0 = "llvm.extractelement"(%ss, %i0) : (vector<4xi32>, i32) -> i32
 %u = "llvm.intr.vector.reduce.add"(%v) : (vector<4xi32>) -> i32
 %t = "llvm.add"(%r, %x0) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 %w = "llvm.add"(%t, %u) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32
 func.return %w : i32
}"#.to_owned()),
        ("llvm arithmetic and intrinsics in custom syntax", r#"func.func @t_llvm_syntax() -> i32 {
 %max = arith.constant 2147483647 : i32
 %five = arith.constant 5 : i32
 %two = arith.constant 2 : i32
 %a = llvm.add %five, %two : i32
 %b = llvm.mul %a, %two : i32
 %c = llvm.intr.sadd.sat %max, %five : i32
 %d = llvm.intr.usub.sat %two, %five : i32
 %e = llvm.intr.bitreverse %five : i32
 %p = llvm.intr.sadd.with.overflow %max, %five : i32
 %w = llvm.extractvalue %p[0] : !llvm.struct<(i32, i1)>
 %f = llvm.extractvalue %p[1] : !llvm.struct<(i32, i1)>
 %o = llvm.zext %f : i1 to i32
 %x = llvm.xor %a, %b : i32
 %s1 = llvm.sub %c, %w : i32
 %s2 = llvm.add %s1, %d : i32
 %s3 = llvm.add %s2, %o : i32
 %s4 = llvm.add %s3, %e : i32
 %s5 = llvm.add %s4, %x : i32
 func.return %s5 : i32
}"#.to_owned()),
        ("arith.assume_range", r#"func.func @t_assume_range() -> i32 {
 %x = arith.constant 40 : i32
 %n = arith.constant -7 : i32
 %a = arith.assume_range %x {lo = 1 : i32, hi = 100 : i32} : i32
 %b = arith.assume_range %n {lo = 1 : i32, hi = -1 : i32} : i32
 %c = arith.assume_range %x {lo = -5 : i32, hi = 50 : i32} : i32
 %s = arith.addi %a, %b : i32
 %r = arith.addi %s, %c : i32
 func.return %r : i32
}"#.to_owned()),
        ("function parameter and result ranges", r#"func.func @rf_inc(%x: i32 {lo = 1, hi = 100}) -> i32 attributes {res_attrs = [{lo = 0, hi = 120}]} {
 %k = arith.constant 40 : i32
 %y = arith.addi %x, %k : i32
 func.return %y : i32
}
func.func @t_range_function() -> i32 {
 %a = arith.constant 5 : i32
 %b = arith.constant 80 : i32
 %r1 = func.call @rf_inc(%a) : (i32) -> i32
 %r2 = func.call @rf_inc(%b) : (i32) -> i32
 %s = arith.addi %r1, %r2 : i32
 func.return %s : i32
}"#.to_owned()),
        ("the default and the C layout of a struct in memory", r#"func.func @t_default_layout() -> i64 {
 %one = arith.constant 1 : i64
 %p = llvm.alloca %one x struct<a: i8, b: i64, c: i8, d: i32> : (i64) -> !llvm.ptr
 %q = llvm.alloca %one x struct<a: i8, b: i64, c: i8, d: i32> : (i64) -> !llvm.ptr
 %a = arith.constant 3 : i8
 %b = arith.constant 4000000000 : i64
 %c = arith.constant 5 : i8
 %d = arith.constant 600 : i32
 %pa = llvm.getelementptr %p[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 %pb = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 %pc = llvm.getelementptr %p[0, 2] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 %pd = llvm.getelementptr %p[0, 3] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 llvm.store %a, %pa : i8, !llvm.ptr
 llvm.store %b, %pb : i64, !llvm.ptr
 llvm.store %c, %pc : i8, !llvm.ptr
 llvm.store %d, %pd : i32, !llvm.ptr
 %qa = llvm.getelementptr %q[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 %qb = llvm.getelementptr %q[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<a: i8, b: i64, c: i8, d: i32>
 llvm.store %a, %qa : i8, !llvm.ptr
 llvm.store %b, %qb : i64, !llvm.ptr
 %ra = llvm.load %pa : !llvm.ptr -> i8
 %rb = llvm.load %pb : !llvm.ptr -> i64
 %rc = llvm.load %pc : !llvm.ptr -> i8
 %rd = llvm.load %pd : !llvm.ptr -> i32
 %sa = arith.extui %ra : i8 to i64
 %sc = arith.extui %rc : i8 to i64
 %sd = arith.extui %rd : i32 to i64
 %qr = llvm.load %qb : !llvm.ptr -> i64
 %t1 = arith.addi %sa, %rb : i64
 %t2 = arith.addi %t1, %sc : i64
 %t3 = arith.addi %t2, %sd : i64
 %t4 = arith.addi %t3, %qr : i64
 func.return %t4 : i64
}"#.to_owned()),
        ("llvm aggregates", "func.func @t_llvm_agg() -> i32 {\n %zero = \"llvm.mlir.zero\"() : () -> !llvm.struct<(i32, f32)>\n %a = \"llvm.mlir.constant\"() <{value = 40 : i32}> : () -> i32\n %s = \"llvm.insertvalue\"(%zero, %a) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>, i32) -> !llvm.struct<(i32, f32)>\n %x = \"llvm.extractvalue\"(%s) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>) -> i32\n %arr = \"llvm.mlir.zero\"() : () -> !llvm.array<3 x i32>\n %two = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32\n %b = \"llvm.insertvalue\"(%arr, %two) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>, i32) -> !llvm.array<3 x i32>\n %y = \"llvm.extractvalue\"(%b) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>) -> i32\n %r = \"llvm.add\"(%x, %y) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("nested modules", "module @nlib {\n func.func @bump(%a: i32) -> i32 {\n %one = arith.constant 1 : i32\n %r = arith.addi %a, %one : i32\n func.return %r : i32\n }\n func.func @twice(%a: i32) -> i32 {\n %b = func.call @bump(%a) : (i32) -> i32\n %c = func.call @bump(%b) : (i32) -> i32\n func.return %c : i32\n }\n}\nfunc.func @t_nested() -> i32 {\n %a = arith.constant 40 : i32\n %r = func.call @nlib::@twice(%a) : (i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("smt", "func.func @t_smt() -> i32 {\n %r = smt.solver () : () -> i32 {\n %x = smt.declare_fun \"x\" : !smt.bv<8>\n %one = smt.bv.constant #smt.bv<1> : !smt.bv<8>\n %zero = smt.bv.constant #smt.bv<0> : !smt.bv<8>\n %s = smt.bv.add %x, %one : !smt.bv<8>\n %e = smt.eq %s, %zero : !smt.bv<8>\n smt.assert %e\n %a = smt.check sat {\n %c = arith.constant 10 : i32\n smt.yield %c : i32\n } unknown {\n %c = arith.constant 0 : i32\n smt.yield %c : i32\n } unsat {\n %c = arith.constant 20 : i32\n smt.yield %c : i32\n } -> i32\n %c254 = smt.bv.constant #smt.bv<254> : !smt.bv<8>\n %ne = smt.eq %x, %c254 : !smt.bv<8>\n smt.push 1\n smt.assert %ne\n %b = smt.check sat {\n %c = arith.constant 100 : i32\n smt.yield %c : i32\n } unknown {\n %c = arith.constant 0 : i32\n smt.yield %c : i32\n } unsat {\n %c = arith.constant 200 : i32\n smt.yield %c : i32\n } -> i32\n smt.pop 1\n %t = arith.addi %a, %b : i32\n smt.yield %t : i32\n }\n func.return %r : i32\n}".to_owned()),
        ("sparse_tensor", "#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>\nfunc.func @t_sparse() -> f32 {\n %pos = arith.constant dense<[0, 1, 3, 4]> : tensor<4xindex>\n %crd = arith.constant dense<[1, 0, 3, 3]> : tensor<4xindex>\n %val = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n %s = sparse_tensor.assemble (%pos, %crd), %val : (tensor<4xindex>, tensor<4xindex>), tensor<4xf32> to tensor<3x4xf32, #CSR>\n %v = sparse_tensor.values %s : tensor<3x4xf32, #CSR> to memref<?xf32>\n %i3 = arith.constant 3 : index\n %x = memref.load %v[%i3] : memref<?xf32>\n %z = arith.constant 0.0 : f32\n %sum = sparse_tensor.foreach in %s init(%z) : tensor<3x4xf32, #CSR>, f32 -> f32 do {\n ^bb0(%i: index, %j: index, %e: f32, %acc: f32):\n  %ii = arith.index_cast %i : index to i32\n  %fi = arith.sitofp %ii : i32 to f32\n  %w = arith.mulf %e, %fi : f32\n  %n = arith.addf %acc, %w : f32\n  sparse_tensor.yield %n : f32\n }\n %r = arith.addf %x, %sum : f32\n func.return %r : f32\n}".to_owned()),
        ("mpi", f32_fn("t_mpi", " %send = memref.alloca() : memref<2xf32>\n %recv = memref.alloca() : memref<2xf32>\n memref.store %f2, %send[%c0] : memref<2xf32>\n %rc0 = mpi.init : !mpi.retval\n %comm = mpi.comm_world : !mpi.comm\n %rc1, %size = mpi.comm_size(%comm) : !mpi.retval, i32\n %rc2 = mpi.allreduce(%send, %recv, MPI_SUM, %comm) : memref<2xf32>, memref<2xf32> -> !mpi.retval\n %x = memref.load %recv[%c0] : memref<2xf32>\n func.return %x : f32")),
        ("shape of unknown length", "func.func @sd_use(%a: tensor<?xindex>, %b: tensor<?xindex>) -> index {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %s = shape.broadcast %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>\n %cat = shape.concat %a, %b : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>\n %m1 = arith.constant -2 : index\n %h, %t = shape.split_at %cat, %m1 : tensor<?xindex>, index -> tensor<?xindex>, tensor<?xindex>\n %ok = shape.is_broadcastable %a, %b : tensor<?xindex>, tensor<?xindex>\n %eq = shape.shape_eq %a, %a : tensor<?xindex>, tensor<?xindex>\n %n = shape.num_elements %b : tensor<?xindex> -> index\n %e0 = shape.get_extent %s, %c0 : tensor<?xindex>, index -> index\n %e1 = shape.get_extent %s, %c1 : tensor<?xindex>, index -> index\n %e2 = shape.get_extent %s, %c2 : tensor<?xindex>, index -> index\n %hn = shape.rank %h : tensor<?xindex> -> index\n %tn = shape.rank %t : tensor<?xindex> -> index\n %k = arith.constant 100 : index\n %k2 = arith.constant 10 : index\n %x1 = arith.muli %e0, %k : index\n %x2 = arith.muli %e1, %k2 : index\n %x3 = arith.addi %x1, %x2 : index\n %x4 = arith.addi %x3, %e2 : index\n %x5 = arith.addi %x4, %n : index\n %x6 = arith.addi %x5, %hn : index\n %x7 = arith.addi %x6, %tn : index\n %o = arith.select %ok, %c1, %c0 : index\n %q = arith.select %eq, %c1, %c0 : index\n %x8 = arith.addi %x7, %o : index\n %x9 = arith.addi %x8, %q : index\n func.return %x9 : index\n}\nfunc.func @t_shape_dynamic() -> index {\n %c1 = arith.constant 1 : index\n %c3 = arith.constant 3 : index\n %c4 = arith.constant 4 : index\n %c5 = arith.constant 5 : index\n %ta = tensor.from_elements %c3, %c1 : tensor<2xindex>\n %a = tensor.cast %ta : tensor<2xindex> to tensor<?xindex>\n %tb = tensor.from_elements %c4, %c1, %c5 : tensor<3xindex>\n %b = tensor.cast %tb : tensor<3xindex> to tensor<?xindex>\n %r = func.call @sd_use(%a, %b) : (tensor<?xindex>, tensor<?xindex>) -> index\n func.return %r : index\n}".to_owned()),
        ("shard neighbours and shard shape", "shard.grid @gn(shape = 1)\nfunc.func @t_shard_shape() -> index {\n %c0 = arith.constant 0 : index\n %five = arith.constant 5 : index\n %s = \"shard.sharding\"() <{grid = @gn, split_axes = []}> : () -> !shard.sharding\n %lo, %hi = \"shard.neighbors_linear_indices\"(%c0) <{grid = @gn, split_axes = [0]}> : (index) -> (index, index)\n %a, %b, %c = \"shard.shard_shape\"(%five, %s) <{dims = array<i64: 8, -9223372036854775808, 3>, device = array<i64>, operandSegmentSizes = array<i32: 1, 1, 0>}> : (index, !shard.sharding) -> (index, index, index)\n %k = arith.constant 100 : index\n %k2 = arith.constant 10 : index\n %x = arith.muli %a, %k : index\n %y = arith.muli %b, %k2 : index\n %z = arith.addi %x, %y : index\n %w = arith.addi %z, %c : index\n %n = arith.addi %lo, %hi : index\n %r = arith.addi %w, %n : index\n func.return %r : index\n}".to_owned()),
        ("mpi irecv before isend", f32_fn("t_mpi_irecv", " %rank = arith.constant 0 : i32\n %tag = arith.constant 3 : i32\n %f = arith.constant 6.5 : f32\n %a = memref.alloca() : memref<1xf32>\n %b = memref.alloca() : memref<1xf32>\n memref.store %f, %a[%c0] : memref<1xf32>\n %comm = mpi.comm_world : !mpi.comm\n %r1, %req1 = mpi.irecv(%b, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request\n %r2, %req2 = mpi.isend(%a, %tag, %rank, %comm) : memref<1xf32>, i32, i32 -> !mpi.retval, !mpi.request\n %r3 = mpi.wait(%req1) : !mpi.request -> !mpi.retval\n %r4 = mpi.wait(%req2) : !mpi.request -> !mpi.retval\n %x = memref.load %b[%c0] : memref<1xf32>\n func.return %x : f32")),
        ("emitc increments", "func.func @t_emitc_step() -> i32 {\n %v = \"emitc.variable\"() <{value = 5 : i32}> : () -> !emitc.lvalue<i32>\n %y = \"emitc.post_increment\"(%v) : (!emitc.lvalue<i32>) -> i32\n %z = \"emitc.pre_increment\"(%v) : (!emitc.lvalue<i32>) -> i32\n %w = \"emitc.post_decrement\"(%v) : (!emitc.lvalue<i32>) -> i32\n %x = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32\n %k1 = \"emitc.constant\"() <{value = 1000 : i32}> : () -> i32\n %k2 = \"emitc.constant\"() <{value = 100 : i32}> : () -> i32\n %k3 = \"emitc.constant\"() <{value = 10 : i32}> : () -> i32\n %a = \"emitc.mul\"(%y, %k1) : (i32, i32) -> i32\n %b = \"emitc.mul\"(%z, %k2) : (i32, i32) -> i32\n %c = \"emitc.mul\"(%w, %k3) : (i32, i32) -> i32\n %s1 = \"emitc.add\"(%a, %b) : (i32, i32) -> i32\n %s2 = \"emitc.add\"(%s1, %c) : (i32, i32) -> i32\n %s3 = \"emitc.add\"(%s2, %x) : (i32, i32) -> i32\n func.return %s3 : i32\n}".to_owned()),
        ("emitc global and pointers", "\"emitc.global\"() <{sym_name = \"counter\", type = i32, initial_value = 40 : i32}> : () -> ()\nfunc.func @ep_bump(%p: !emitc.ptr<i32>) {\n %v = \"emitc.dereference\"(%p) : (!emitc.ptr<i32>) -> !emitc.lvalue<i32>\n %one = \"emitc.post_increment\"(%v) : (!emitc.lvalue<i32>) -> i32\n func.return\n}\nfunc.func @t_emitc_pointer() -> i32 {\n %g = \"emitc.get_global\"() <{name = @counter}> : () -> !emitc.lvalue<i32>\n %p = \"emitc.address_of\"(%g) : (!emitc.lvalue<i32>) -> !emitc.ptr<i32>\n func.call @ep_bump(%p) : (!emitc.ptr<i32>) -> ()\n func.call @ep_bump(%p) : (!emitc.ptr<i32>) -> ()\n %r = \"emitc.load\"(%g) : (!emitc.lvalue<i32>) -> i32\n func.return %r : i32\n}".to_owned()),
        ("async coroutine", "func.func @ac_compute(%a: f32) -> !async.value<f32> {\n %token = \"async.runtime.create\"() : () -> !async.token\n %value = \"async.runtime.create\"() : () -> !async.value<f32>\n %id = \"async.coro.id\"() : () -> !async.coro.id\n %hdl = \"async.coro.begin\"(%id) : (!async.coro.id) -> !async.coro.handle\n %saved = \"async.coro.save\"(%hdl) : (!async.coro.handle) -> !async.coro.state\n \"async.runtime.resume\"(%hdl) : (!async.coro.handle) -> ()\n \"async.coro.suspend\"(%saved)[^suspend, ^resume, ^cleanup] : (!async.coro.state) -> ()\n^resume:\n %r = arith.addf %a, %a : f32\n \"async.runtime.store\"(%r, %value) : (f32, !async.value<f32>) -> ()\n \"async.runtime.set_available\"(%value) : (!async.value<f32>) -> ()\n \"async.runtime.set_available\"(%token) : (!async.token) -> ()\n cf.br ^cleanup\n^cleanup:\n \"async.coro.free\"(%id, %hdl) : (!async.coro.id, !async.coro.handle) -> ()\n cf.br ^suspend\n^suspend:\n \"async.coro.end\"(%hdl) : (!async.coro.handle) -> ()\n func.return %value : !async.value<f32>\n}\nfunc.func @t_async_coroutine() -> f32 {\n %x = arith.constant 2.25 : f32\n %v = func.call @ac_compute(%x) : (f32) -> !async.value<f32>\n %r = async.await %v : !async.value<f32>\n func.return %r : f32\n}".to_owned()),
    ]
    .into_iter()
    .chain(completed())
    .chain(spirv_wasm())
    .chain(spirv_wasm_more())
    .chain(omp::programs())
    .chain(sparse_programs())
    .collect()
}

/// A function `@<name>` that has the counters of the loop tests of `spirv` (`%i` and `%sum`, both 0) and runs `body` before it returns `%sum`.
fn spirv_counters(name: &str, body: &str) -> String {
    format!(
        "spirv.func @{name}() -> i32 \"None\" {{\n %zero = spirv.Constant 0 : i32\n %one = spirv.Constant 1 : i32\n %two = spirv.Constant 2 : i32\n %ten = spirv.Constant 10 : i32\n %limit = spirv.Constant 20 : i32\n %i = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>\n %sum = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>\n{body}\n %r = spirv.Load \"Function\" %sum : i32\n spirv.ReturnValue %r : i32\n}}"
    )
}

/// What `spirv` and `wasmssa` got after their first tests: `Switch`, `Kill`, `CopyMemory`, the casts of storage classes, constants of arrays and structs, globals, specialization constants,
/// loops that break and continue, and the memories, tables, imports and globals of WebAssembly. A global is data of the runtime, so a function that changes one puts it back as it was.
fn spirv_wasm_more() -> Vec<(&'static str, String)> {
    vec![
        ("spirv.Switch", "spirv.func @t_spirv_switch() -> i32 \"None\" {\n %a = spirv.Constant 100 : i32\n %b = spirv.Constant 20 : i32\n %c = spirv.Constant 3 : i32\n %sel = spirv.Constant -2 : i32\n spirv.Switch %sel : i32, [\n default: ^dflt(%a : i32),\n 0: ^zero(%b : i32),\n 1: ^one,\n -2: ^neg(%c : i32)\n ]\n^dflt(%x: i32):\n spirv.ReturnValue %x : i32\n^zero(%y: i32):\n spirv.ReturnValue %y : i32\n^one:\n %k = spirv.Constant 7 : i32\n spirv.ReturnValue %k : i32\n^neg(%z: i32):\n %w = spirv.IAdd %z, %z : i32\n spirv.ReturnValue %w : i32\n}".to_owned()),
        ("spirv.Kill", "spirv.func @t_spirv_kill() -> i32 \"None\" {\n %c = spirv.Constant false\n spirv.BranchConditional %c, ^discard, ^keep\n^discard:\n spirv.Kill\n^keep:\n %k = spirv.Constant 9 : i32\n spirv.ReturnValue %k : i32\n}".to_owned()),
        ("spirv.CopyMemory and casts", "spirv.func @t_spirv_copy() -> i32 \"None\" {\n %i0 = spirv.Constant 0 : i32\n %i1 = spirv.Constant 1 : i32\n %a = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>\n %b = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>\n %x = spirv.Constant 30 : i32\n %y = spirv.Constant 12 : i32\n %f = spirv.AccessChain %a[%i0] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>\n spirv.Store \"Function\" %f, %x : i32\n %e = spirv.AccessChain %a[%i1, %i1] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>\n spirv.Store \"Function\" %e, %y : i32\n spirv.CopyMemory \"Function\" %b, \"Function\" %a [\"Aligned\", 4], [\"Aligned\", 4] : !spirv.struct<(i32, !spirv.array<2 x i32>)>\n %g = spirv.AccessChain %b[%i0] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32 -> !spirv.ptr<i32, Function>\n %h = spirv.AccessChain %b[%i1, %i1] : !spirv.ptr<!spirv.struct<(i32, !spirv.array<2 x i32>)>, Function>, i32, i32 -> !spirv.ptr<i32, Function>\n %gen = spirv.PtrCastToGeneric %h : !spirv.ptr<i32, Function> to !spirv.ptr<i32, Generic>\n %back = spirv.GenericCastToPtr %gen : !spirv.ptr<i32, Generic> to !spirv.ptr<i32, Function>\n %p = spirv.Load \"Function\" %g : i32\n %q = spirv.Load \"Function\" %back : i32\n %s = spirv.IAdd %p, %q : i32\n spirv.ReturnValue %s : i32\n}".to_owned()),
        ("spirv.Constant composites", "spirv.func @t_spirv_composites() -> i32 \"None\" {\n %a = spirv.Constant [1 : i32, 2 : i32, 3 : i32] : !spirv.array<3 x i32>\n %s = spirv.Constant [4 : i32, 2.5 : f32] : !spirv.struct<(i32, f32)>\n %n = spirv.Constant [[10 : i32, 20 : i32], [30 : i32, 40 : i32]] : !spirv.array<2 x !spirv.array<2 x i32>>\n %m = spirv.Constant [dense<[1.0, 2.0]> : vector<2xf32>, dense<[3.0, 4.0]> : vector<2xf32>] : !spirv.matrix<2 x vector<2xf32>>\n %a2 = spirv.CompositeExtract %a[2 : i32] : !spirv.array<3 x i32>\n %s0 = spirv.CompositeExtract %s[0 : i32] : !spirv.struct<(i32, f32)>\n %s1 = spirv.CompositeExtract %s[1 : i32] : !spirv.struct<(i32, f32)>\n %n10 = spirv.CompositeExtract %n[1 : i32, 0 : i32] : !spirv.array<2 x !spirv.array<2 x i32>>\n %m11 = spirv.CompositeExtract %m[1 : i32, 1 : i32] : !spirv.matrix<2 x vector<2xf32>>\n %t = spirv.IAdd %a2, %s0 : i32\n %u = spirv.IAdd %t, %n10 : i32\n %f = spirv.FMul %s1, %m11 : f32\n %fi = spirv.ConvertFToS %f : f32 to i32\n %r = spirv.IAdd %u, %fi : i32\n spirv.ReturnValue %r : i32\n}".to_owned()),
        ("spirv.GlobalVariable", "spirv.module @m_globals Logical GLSL450 {\n spirv.GlobalVariable @gcounter : !spirv.ptr<i32, Private>\n spirv.GlobalVariable @gtable initializer(@gpair) : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>\n spirv.SpecConstant @gbase spec_id(1) = 40 : i32\n spirv.SpecConstant @ghalf = 1.5 : f32\n spirv.SpecConstantComposite @gpair (@gbase, @ghalf) : !spirv.struct<(i32, f32)>\n spirv.func @gbump() -> () \"None\" {\n %p = spirv.mlir.addressof @gcounter : !spirv.ptr<i32, Private>\n %v = spirv.Load \"Private\" %p : i32\n %one = spirv.Constant 1 : i32\n %w = spirv.IAdd %v, %one : i32\n spirv.Store \"Private\" %p, %w : i32\n spirv.Return\n }\n spirv.func @t_spirv_global() -> i32 \"None\" {\n spirv.FunctionCall @gbump() : () -> ()\n spirv.FunctionCall @gbump() : () -> ()\n %p = spirv.mlir.addressof @gcounter : !spirv.ptr<i32, Private>\n %r = spirv.Load \"Private\" %p : i32\n %zero = spirv.Constant 0 : i32\n spirv.Store \"Private\" %p, %zero : i32\n %i0 = spirv.Constant 0 : i32\n %i1 = spirv.Constant 1 : i32\n %pt = spirv.mlir.addressof @gtable : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>\n %f0 = spirv.AccessChain %pt[%i0] : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>, i32 -> !spirv.ptr<i32, Private>\n %f1 = spirv.AccessChain %pt[%i1] : !spirv.ptr<!spirv.struct<(i32, f32)>, Private>, i32 -> !spirv.ptr<f32, Private>\n %x = spirv.Load \"Private\" %f0 : i32\n %y = spirv.Load \"Private\" %f1 : f32\n %two = spirv.Constant 2.0 : f32\n %z = spirv.FMul %y, %two : f32\n %zi = spirv.ConvertFToS %z : f32 to i32\n %s = spirv.IAdd %r, %x : i32\n %t = spirv.IAdd %s, %zi : i32\n spirv.ReturnValue %t : i32\n }\n}".to_owned()),
        ("spirv spec constants", "spirv.module @m_spec Logical GLSL450 {\n spirv.SpecConstant @sflag = true\n spirv.SpecConstant @sn spec_id(5) = 42 : i32\n spirv.SpecConstant @sw spec_id(6) = 2.5 : f64\n spirv.SpecConstantComposite @sv (@sw, @sw) : vector<2xf64>\n spirv.func @t_spirv_spec() -> i32 \"None\" {\n %f = spirv.mlir.referenceof @sflag : i1\n %n = spirv.mlir.referenceof @sn : i32\n %v = spirv.mlir.referenceof @sv : vector<2xf64>\n %e = spirv.CompositeExtract %v[1 : i32] : vector<2xf64>\n %ei = spirv.ConvertFToS %e : f64 to i32\n %z = spirv.Constant 0 : i32\n %pick = spirv.Select %f, %n, %z : i1, i32\n %two = spirv.Constant 2 : i32\n %c = spirv.SpecConstantOperation wraps \"spirv.IAdd\"(%pick, %two) : (i32, i32) -> i32\n %d = \"spirv.SpecConstantOperation\"() ({\n %m = \"spirv.IMul\"(%c, %two) : (i32, i32) -> i32\n spirv.mlir.yield %m : i32\n }) : () -> i32\n %r = spirv.IAdd %d, %ei : i32\n spirv.ReturnValue %r : i32\n }\n}".to_owned()),
        ("spirv.mlir.loop break", spirv_counters("t_spirv_break", " spirv.mlir.loop {\n spirv.Branch ^header\n ^header:\n spirv.Branch ^body\n ^body:\n %s = spirv.Load \"Function\" %sum : i32\n %done = spirv.SGreaterThan %s, %limit : i32\n spirv.BranchConditional %done, ^merge, ^work\n ^work:\n %iv = spirv.Load \"Function\" %i : i32\n %s2 = spirv.IAdd %s, %iv : i32\n spirv.Store \"Function\" %sum, %s2 : i32\n spirv.Branch ^continue\n ^continue:\n %iv2 = spirv.Load \"Function\" %i : i32\n %n = spirv.IAdd %iv2, %one : i32\n spirv.Store \"Function\" %i, %n : i32\n spirv.Branch ^header\n ^merge:\n spirv.mlir.merge\n }")),
        ("spirv.mlir.loop continue", spirv_counters("t_spirv_continue", " spirv.mlir.loop {\n spirv.Branch ^header\n ^header:\n %iv = spirv.Load \"Function\" %i : i32\n %lt = spirv.SLessThan %iv, %ten : i32\n spirv.BranchConditional %lt, ^body, ^merge\n ^body:\n %iv1 = spirv.Load \"Function\" %i : i32\n %bit = spirv.BitwiseAnd %iv1, %one : i32\n %odd = spirv.IEqual %bit, %one : i32\n spirv.BranchConditional %odd, ^continue, ^work\n ^work:\n %s = spirv.Load \"Function\" %sum : i32\n %s2 = spirv.IAdd %s, %iv1 : i32\n spirv.Store \"Function\" %sum, %s2 : i32\n spirv.Branch ^continue\n ^continue:\n %iv2 = spirv.Load \"Function\" %i : i32\n %n = spirv.IAdd %iv2, %one : i32\n spirv.Store \"Function\" %i, %n : i32\n spirv.Branch ^header\n ^merge:\n spirv.mlir.merge\n }")),
        ("spirv.mlir.loop results and nesting", spirv_counters("t_spirv_nested", " %j = spirv.Variable init(%zero) : !spirv.ptr<i32, Function>\n %three = spirv.Constant 3 : i32\n %four = spirv.Constant 4 : i32\n %res:2 = spirv.mlir.loop -> i32, i32 {\n spirv.Branch ^header\n ^header:\n %iv = spirv.Load \"Function\" %i : i32\n %a = spirv.Load \"Function\" %sum : i32\n %lt = spirv.SLessThan %iv, %four : i32\n spirv.BranchConditional %lt, ^body, ^merge(%iv, %a : i32, i32)\n ^body:\n spirv.Store \"Function\" %j, %zero : i32\n spirv.mlir.loop {\n spirv.Branch ^h2\n ^h2:\n spirv.Branch ^b2\n ^b2:\n %jv = spirv.Load \"Function\" %j : i32\n %stop = spirv.IEqual %jv, %three : i32\n spirv.BranchConditional %stop, ^m2, ^w2\n ^w2:\n %s = spirv.Load \"Function\" %sum : i32\n %s2 = spirv.IAdd %s, %one : i32\n spirv.Store \"Function\" %sum, %s2 : i32\n spirv.Branch ^c2\n ^c2:\n %jv2 = spirv.Load \"Function\" %j : i32\n %jn = spirv.IAdd %jv2, %one : i32\n spirv.Store \"Function\" %j, %jn : i32\n spirv.Branch ^h2\n ^m2:\n spirv.mlir.merge\n }\n spirv.Branch ^continue\n ^continue:\n %iv2 = spirv.Load \"Function\" %i : i32\n %n = spirv.IAdd %iv2, %one : i32\n spirv.Store \"Function\" %i, %n : i32\n spirv.Branch ^header\n ^merge(%x: i32, %y: i32):\n spirv.mlir.merge %x, %y : i32, i32\n }\n %fold = spirv.IAdd %res#0, %res#1 : i32\n spirv.Store \"Function\" %sum, %fold : i32")),
        ("wasmssa imports, memories and tables", "wasmssa.memory @wmem !wasmssa<limit[0:65536]>\nwasmssa.table exported @wtab !wasmssa<tabletype !wasmssa.funcref [2:]>\nwasmssa.import_mem \"mem\" from \"my_module\" as @wimem {limits = !wasmssa<limit[2:]>}\nwasmssa.import_table \"table\" from \"my_module\" as @witab {type = !wasmssa<tabletype !wasmssa.funcref [2:]>}\nwasmssa.import_global \"glob\" from \"my_module\" as @wiglob nested mutable : i32\nwasmssa.import_global \"ref\" from \"my_module\" as @wiref nested : !wasmssa.funcref\nwasmssa.global exported @wcopy i32 mutable : {\n %g = wasmssa.global_get @wiglob : i32\n wasmssa.return %g : i32\n}\nwasmssa.func nested @t_wasm_imports() -> i32 {\n %a = wasmssa.global_get @wiglob : i32\n %b = wasmssa.global_get @wcopy : i32\n %two = wasmssa.const 2 : i32\n %c = wasmssa.add %a %two : i32\n wasmssa.global_set @wiglob to %c : i32\n %d = wasmssa.global_get @wiglob : i32\n wasmssa.global_set @wiglob to %a : i32\n %e = wasmssa.add %d %b : i32\n wasmssa.return %e : i32\n}".to_owned()),
        ("wasmssa global types", "wasmssa.global @wga i64 mutable : {\n %k = wasmssa.const 5000000000 : i64\n wasmssa.return %k : i64\n}\nwasmssa.global @wgb f64 mutable : {\n %k = wasmssa.const 1.5 : f64\n wasmssa.return %k : f64\n}\nwasmssa.func @t_wasm_global_types() -> i32 {\n %a = wasmssa.global_get @wga : i64\n %one = wasmssa.const 1 : i64\n %a2 = wasmssa.add %a %one : i64\n wasmssa.global_set @wga to %a2 : i64\n %b = wasmssa.global_get @wgb : f64\n %b2 = wasmssa.add %b %b : f64\n wasmssa.global_set @wgb to %b2 : f64\n %x = wasmssa.global_get @wga : i64\n %y = wasmssa.global_get @wgb : f64\n wasmssa.global_set @wga to %a : i64\n wasmssa.global_set @wgb to %b : f64\n %yi = wasmssa.trunc_si %y : f64 to i64\n %s = wasmssa.add %x %yi : i64\n %r = wasmssa.wrap %s : i64 to i32\n wasmssa.return %r : i32\n}".to_owned()),
    ]
}

/// The `spirv` and `wasmssa` programs that need more than one function or module-level data: a `spirv.module` of functions that call each other, top-level `spirv.func`s with calls, a wasm global.
fn spirv_wasm() -> Vec<(&'static str, String)> {
    vec![
        ("spirv.module with calls", "spirv.module @m_calls Logical GLSL450 {\n spirv.func @m_twice(%a: i32) -> i32 \"None\" {\n %r = spirv.IAdd %a, %a : i32\n spirv.ReturnValue %r : i32\n }\n spirv.func @t_spirv_module() -> i32 \"None\" {\n %c = spirv.Constant 21 : i32\n %r = spirv.FunctionCall @m_twice(%c) : (i32) -> i32\n spirv.ReturnValue %r : i32\n }\n}".to_owned()),
        ("spirv.func calls", "spirv.func @t_spirv_call() -> i32 \"None\" {\n %c = spirv.Constant 21 : i32\n %r = spirv.FunctionCall @spirv_twice(%c) : (i32) -> i32\n spirv.ReturnValue %r : i32\n}\nspirv.func @spirv_twice(%a: i32) -> i32 \"None\" {\n %r = spirv.IAdd %a, %a : i32\n spirv.ReturnValue %r : i32\n}".to_owned()),
        ("wasmssa.global", "wasmssa.global @wg i32 mutable : {\n %k = wasmssa.const 40 : i32\n wasmssa.return %k : i32\n}\nwasmssa.func @t_wasm_global() -> i32 {\n %g = wasmssa.global_get @wg : i32\n %a = wasmssa.const 2 : i32\n %u = wasmssa.add %g %a : i32\n wasmssa.global_set @wg to %u : i32\n %v = wasmssa.global_get @wg : i32\n %r = wasmssa.call @wasm_other(%v) : (i32) -> i32\n wasmssa.global_set @wg to %g : i32\n wasmssa.return %r : i32\n}\nwasmssa.func @wasm_other(%a: !wasmssa<local ref to i32>) -> i32 {\n %x = wasmssa.local_get %a : ref to i32\n wasmssa.return %x : i32\n}".to_owned()),
    ]
}

/// The programs of the completed dialects (`mpi` messages, `quant`, `shape`, `emitc`, `omp`, `acc`, `tosa`, `linalg`, …).
fn completed() -> Vec<(&'static str, String)> {
    vec![
        ("mpi.send/recv", f32_fn("t_mpi_msg", " %rank = arith.constant 0 : i32\n %tag = arith.constant 7 : i32\n %a = memref.alloca() : memref<2xf32>\n %b = memref.alloca() : memref<2xf32>\n memref.store %f3, %a[%c0] : memref<2xf32>\n %comm = mpi.comm_world : !mpi.comm\n %rc = mpi.send(%a, %tag, %rank, %comm) : memref<2xf32>, i32, i32 -> !mpi.retval\n memref.store %f1, %a[%c0] : memref<2xf32>\n %rc2 = mpi.recv(%b, %tag, %rank, %comm) : memref<2xf32>, i32, i32 -> !mpi.retval\n %ok = mpi.retval_check %rc2 = MPI_SUCCESS : i1\n %x = memref.load %b[%c0] : memref<2xf32>\n %y = arith.select %ok, %x, %f1 : f32\n func.return %y : f32")),
        ("bufferization.dealloc", "func.func @t_dealloc() -> i32 {\n %t = arith.constant true\n %a = memref.alloc() : memref<4xf32>\n %b = memref.alloc() : memref<4xf32>\n %own = bufferization.dealloc (%a, %b : memref<4xf32>, memref<4xf32>) if (%t, %t) retain (%b : memref<4xf32>)\n memref.dealloc %b : memref<4xf32>\n %one = arith.constant 1 : i32\n %zero = arith.constant 0 : i32\n %r = arith.select %own, %one, %zero : i32\n func.return %r : i32\n}".to_owned()),
        ("bufferization.alloc_tensor copy", f32_fn("t_alloc_copy", " %t = tensor.splat %f3 : tensor<3xf32>\n %u = bufferization.alloc_tensor() copy(%t) : tensor<3xf32>\n %x = tensor.extract %u[%c0] : tensor<3xf32>\n func.return %x : f32")),
        ("quant.per_axis", f32_fn("t_quant_axis", " %t = tensor.splat %f1 : tensor<2x2xf32>\n %q = quant.qcast %t : tensor<2x2xf32> to tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:10}>>\n %d = quant.dcast %q : tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:10}>> to tensor<2x2xf32>\n %a = tensor.extract %d[%c0, %c0] : tensor<2x2xf32>\n %b = tensor.extract %d[%c1, %c1] : tensor<2x2xf32>\n %r = arith.addf %a, %b : f32\n func.return %r : f32")),
        ("quant.scalar", f32_fn("t_quant_scalar", " %x = arith.constant 2.6 : f32\n %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5:10>\n %p = quant.scast %q : !quant.uniform<i8:f32, 0.5:10> to !quant.any<i8<-8:7>:f32>\n %s = quant.scast %p : !quant.any<i8<-8:7>:f32> to i8\n %y = arith.sitofp %s : i8 to f32\n func.return %y : f32")),
        ("shape.broadcast/witness", "func.func @t_shape_bc() -> index {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n %a = shape.const_shape [3, 1] : !shape.shape\n %b = shape.const_shape [4, 1, 5] : !shape.shape\n %s = shape.broadcast %a, %b : !shape.shape, !shape.shape -> !shape.shape\n %w = shape.cstr_broadcastable %a, %b : !shape.shape, !shape.shape\n %r = shape.assuming %w -> (index) {\n %e0 = shape.get_extent %s, %c0 : !shape.shape, index -> !shape.size\n %e1 = shape.get_extent %s, %c1 : !shape.shape, index -> !shape.size\n %e2 = shape.get_extent %s, %c2 : !shape.shape, index -> !shape.size\n %k = shape.const_size 100\n %m = shape.mul %e0, %k : !shape.size, !shape.size -> !shape.size\n %k2 = shape.const_size 10\n %m2 = shape.mul %e1, %k2 : !shape.size, !shape.size -> !shape.size\n %t = shape.add %m, %m2 : !shape.size, !shape.size -> !shape.size\n %x = shape.add %t, %e2 : !shape.size, !shape.size -> !shape.size\n shape.assuming_yield %x : index\n }\n func.return %r : index\n}".to_owned()),
        ("shape.concat/split/reduce", "func.func @t_shape_cs() -> index {\n %c1 = arith.constant 1 : index\n %a = shape.const_shape [2, 3] : tensor<2xindex>\n %b = shape.const_shape [4, 5] : tensor<2xindex>\n %c = shape.concat %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<4xindex>\n %h, %t = shape.split_at %c, %c1 : tensor<4xindex>, index -> tensor<1xindex>, tensor<3xindex>\n %mx = shape.max %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<2xindex>\n %e = shape.get_extent %mx, %c1 : tensor<2xindex>, index -> index\n %one = shape.const_size 1\n %prod = shape.reduce(%c, %one) : tensor<4xindex> -> index {\n ^bb0(%i: index, %extent: index, %acc: index):\n %p = shape.mul %acc, %extent : index, index -> index\n shape.yield %p : index\n }\n %r = shape.add %e, %prod : index, index -> index\n func.return %r : index\n}".to_owned()),
        ("async.func/call", "async.func @af(%x: f32) -> !async.token, !async.value<f32> {\n %y = arith.addf %x, %x : f32\n async.return %y : f32\n}\nfunc.func @t_async_func() -> f32 {\n %a = arith.constant 2.25 : f32\n %t, %v = async.call @af(%a) : (f32) -> (!async.token, !async.value<f32>)\n async.await %t : !async.token\n %r = async.await %v : !async.value<f32>\n func.return %r : f32\n}".to_owned()),
        ("async.execute captured", f32_fn("t_async_cap", " %a = arith.constant 1.5 : f32\n %t, %v = async.execute (%a as %x: f32, %f3 as %y: f32) -> !async.value<f32> {\n %z = arith.mulf %x, %y : f32\n async.yield %z : f32\n }\n %r = async.await %v : !async.value<f32>\n func.return %r : f32")),
        ("emitc.if/for/func", "emitc.func @twice(%x: i32) -> i32 {\n %y = \"emitc.add\"(%x, %x) : (i32, i32) -> i32\n emitc.return %y : i32\n}\nfunc.func @t_emitc_loop() -> i32 {\n %zero = \"emitc.constant\"() <{value = 0 : i32}> : () -> i32\n %acc = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>\n %lb = arith.constant 0 : index\n %one = arith.constant 1 : index\n %n = arith.constant 7 : index\n emitc.for %i = %lb to %n step %one : index {\n %k = arith.index_cast %i : index to i32\n %two = \"emitc.constant\"() <{value = 2 : i32}> : () -> i32\n %m = \"emitc.rem\"(%k, %two) : (i32, i32) -> i32\n %even = \"emitc.cmp\"(%m, %zero) <{predicate = 0 : i64}> : (i32, i32) -> i1\n emitc.if %even {\n \"emitc.add_assign\"(%acc, %k) : (!emitc.lvalue<i32>, i32) -> ()\n } else {\n \"emitc.add_assign\"(%acc, %two) : (!emitc.lvalue<i32>, i32) -> ()\n }\n }\n %r = \"emitc.load\"(%acc) : (!emitc.lvalue<i32>) -> i32\n %d = emitc.call @twice(%r) : (i32) -> i32\n func.return %d : i32\n}".to_owned()),
        ("emitc.do/switch", "func.func @t_emitc_do() -> i32 {\n %v = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>\n %one = \"emitc.constant\"() <{value = 1 : i32}> : () -> i32\n %three = \"emitc.constant\"() <{value = 3 : i32}> : () -> i32\n \"emitc.do\"() ({\n \"emitc.add_assign\"(%v, %one) : (!emitc.lvalue<i32>, i32) -> ()\n \"emitc.yield\"() : () -> ()\n }, {\n %c = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32\n %lt = \"emitc.cmp\"(%c, %three) <{predicate = 2 : i64}> : (i32, i32) -> i1\n \"emitc.yield\"(%lt) : (i1) -> ()\n }) : () -> ()\n %n = \"emitc.load\"(%v) : (!emitc.lvalue<i32>) -> i32\n %out = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>\n %ten = \"emitc.constant\"() <{value = 10 : i32}> : () -> i32\n %thirty = \"emitc.constant\"() <{value = 30 : i32}> : () -> i32\n \"emitc.switch\"(%n) <{cases = array<i64: 1, 3>}> ({\n \"emitc.assign\"(%out, %thirty) : (!emitc.lvalue<i32>, i32) -> ()\n \"emitc.yield\"() : () -> ()\n }, {\n \"emitc.assign\"(%out, %ten) : (!emitc.lvalue<i32>, i32) -> ()\n \"emitc.yield\"() : () -> ()\n }, {\n \"emitc.assign\"(%out, %thirty) : (!emitc.lvalue<i32>, i32) -> ()\n \"emitc.yield\"() : () -> ()\n }) : (i32) -> ()\n %r = \"emitc.load\"(%out) : (!emitc.lvalue<i32>) -> i32\n func.return %r : i32\n}".to_owned()),
        ("emitc.array/literal/call_opaque", "func.func @t_emitc_array() -> f32 {\n %a = \"emitc.variable\"() <{value = #emitc.opaque<\"\">}> : () -> !emitc.array<4xf32>\n %i = arith.constant 2 : index\n %e = emitc.subscript %a[%i] : (!emitc.array<4xf32>, index) -> !emitc.lvalue<f32>\n %x = emitc.literal \"4.0\" : f32\n \"emitc.assign\"(%e, %x) : (!emitc.lvalue<f32>, f32) -> ()\n \"emitc.add_assign\"(%e, %x) : (!emitc.lvalue<f32>, f32) -> ()\n %v = \"emitc.load\"(%e) : (!emitc.lvalue<f32>) -> f32\n %s = emitc.call_opaque \"sqrtf\"(%v) : (f32) -> f32\n func.return %s : f32\n}".to_owned()),
        ("omp.loop_nest 2d reduction", String::from("func.func @t_omp2d() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n omp.parallel {\n omp.wsloop reduction(@add_i32 %m -> %acc : memref<i32>) {\n omp.loop_nest (%i, %j) : i32 = (%z, %z) to (%two, %three) step (%one, %one) {\n %p = arith.muli %i, %three : i32\n %q = arith.addi %p, %j : i32\n %old = memref.load %acc[] : memref<i32>\n %new = arith.addi %old, %q : i32\n memref.store %new, %acc[] : memref<i32>\n omp.yield\n }\n }\n omp.terminator\n }\n %r = memref.load %m[] : memref<i32>\n func.return %r : i32\n}")),
        ("omp.sections/critical/task/simd/taskloop", String::from("func.func @t_ompmix() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n omp.parallel {\n omp.sections {\n omp.section {\n %a = memref.load %m[] : memref<i32>\n %b = arith.addi %a, %one : i32\n memref.store %b, %m[] : memref<i32>\n omp.terminator\n }\n omp.terminator\n }\n omp.critical {\n %a = memref.load %m[] : memref<i32>\n %b = arith.addi %a, %one : i32\n memref.store %b, %m[] : memref<i32>\n omp.terminator\n }\n omp.task {\n %a = memref.load %m[] : memref<i32>\n %b = arith.addi %a, %one : i32\n memref.store %b, %m[] : memref<i32>\n omp.terminator\n }\n omp.simd {\n omp.loop_nest (%i) : i32 = (%z) to (%three) step (%one) {\n %a = memref.load %m[] : memref<i32>\n %b = arith.addi %a, %one : i32\n memref.store %b, %m[] : memref<i32>\n omp.yield\n }\n }\n omp.terminator\n }\n %r = memref.load %m[] : memref<i32>\n func.return %r : i32\n}")),
        ("omp.atomic", String::from("func.func @t_ompatomic() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n %v = memref.alloca() : memref<i32>\n omp.atomic.write %m = %three : memref<i32>, i32\n omp.atomic.update %m : memref<i32> {\n ^bb0(%x: i32):\n %y = arith.addi %x, %two : i32\n omp.yield(%y : i32)\n }\n omp.atomic.read %v = %m : memref<i32>, memref<i32>, i32\n %r = memref.load %v[] : memref<i32>\n func.return %r : i32\n}")),
        ("omp.target/map.info/declare_reduction", String::from("omp.declare_reduction @add_i32 : i32 init {\n^bb0(%arg: i32):\n  %c = arith.constant 0 : i32\n  omp.yield(%c : i32)\n} combiner {\n^bb0(%a: i32, %b: i32):\n  %s = arith.addi %a, %b : i32\n  omp.yield(%s : i32)\n}\nfunc.func @t_omptarget() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n %info = omp.map.info var_ptr(%m : memref<i32>, i32) map_clauses(tofrom) capture(ByRef) -> memref<i32> {name = \"m\"}\n omp.target map_entries(%info -> %arg : memref<i32>) {\n %k = arith.constant 3 : i32\n memref.store %k, %arg[] : memref<i32>\n omp.terminator\n }\n %r = memref.load %m[] : memref<i32>\n func.return %r : i32\n}")),
        ("acc.loop/copyin/copyout", String::from("func.func @t_accloop() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n %d = acc.copyin varPtr(%m : memref<i32>) -> memref<i32> {name = \"m\"}\n acc.enter_data dataOperands(%d : memref<i32>)\n acc.parallel dataOperands(%d : memref<i32>) {\n acc.loop control(%i : i32) = (%z : i32) to (%three : i32) step (%one : i32) {\n %a = memref.load %d[] : memref<i32>\n %b = arith.addi %a, %i : i32\n memref.store %b, %d[] : memref<i32>\n acc.yield\n }\n acc.yield\n }\n acc.wait\n acc.copyout accPtr(%d : memref<i32>) to varPtr(%m : memref<i32>) {name = \"m\"}\n acc.exit_data dataOperands(%d : memref<i32>)\n %r = memref.load %m[] : memref<i32>\n func.return %r : i32\n}")),
        ("acc.atomic", String::from("func.func @t_accatomic() -> i32 {\n %m = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %two = arith.constant 2 : i32\n %three = arith.constant 3 : i32\n memref.store %z, %m[] : memref<i32>\n %v = memref.alloca() : memref<i32>\n acc.loop {\n acc.atomic.write %m = %three : memref<i32>, i32\n acc.yield\n }\n acc.atomic.update %m : memref<i32> {\n ^bb0(%x: i32):\n %y = arith.addi %x, %two : i32\n acc.yield %y : i32\n }\n acc.atomic.read %v = %m : memref<i32>, memref<i32>, i32\n %r = memref.load %v[] : memref<i32>\n func.return %r : i32\n}")),
        ("tosa.conv2d pad", f32_fn("t_tconvpad", "  %i = tensor.splat %f2 : tensor<1x3x3x1xf32>\n %w = tensor.splat %f3 : tensor<1x2x2x1xf32>\n %b = tensor.splat %f2 : tensor<1xf32>\n %z = arith.constant 0.0 : f32\n %zp = tensor.splat %z : tensor<1xf32>\n %o = tosa.conv2d %i, %w, %b, %zp, %zp {pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>} : (tensor<1x3x3x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4x1xf32>\n %x = tensor.extract %o[%c0, %c0, %c0, %c0] : tensor<1x4x4x1xf32>\n func.return %x : f32")),
        ("tosa.conv3d", f32_fn("t_tconv3d", "  %i = tensor.splat %f2 : tensor<1x2x2x2x1xf32>\n %w = tensor.splat %f3 : tensor<1x2x2x2x1xf32>\n %b = tensor.splat %f2 : tensor<1xf32>\n %z = arith.constant 0.0 : f32\n %zp = tensor.splat %z : tensor<1xf32>\n %o = tosa.conv3d %i, %w, %b, %zp, %zp {pad = array<i64: 0, 0, 0, 0, 0, 0>, stride = array<i64: 1, 1, 1>, dilation = array<i64: 1, 1, 1>} : (tensor<1x2x2x2x1xf32>, tensor<1x2x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x1x1x1xf32>\n %x = tensor.extract %o[%c0, %c0, %c0, %c0, %c0] : tensor<1x1x1x1x1xf32>\n func.return %x : f32")),
        ("tosa.depthwise_conv2d/transpose_conv2d", f32_fn("t_tdepth", "  %i = tensor.splat %f2 : tensor<1x3x3x2xf32>\n %w = tensor.splat %f3 : tensor<2x2x2x2xf32>\n %b = tensor.splat %f1 : tensor<4xf32>\n %z = arith.constant 0.0 : f32\n %zp = tensor.splat %z : tensor<1xf32>\n %o = tosa.depthwise_conv2d %i, %w, %b, %zp, %zp {pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>, dilation = array<i64: 1, 1>} : (tensor<1x3x3x2xf32>, tensor<2x2x2x2xf32>, tensor<4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x4xf32>\n %x = tensor.extract %o[%c0, %c1, %c0, %c1] : tensor<1x2x2x4xf32>\n %i2 = tensor.splat %f2 : tensor<1x1x1x1xf32>\n %w2 = tensor.splat %f3 : tensor<1x2x2x1xf32>\n %b2 = tensor.splat %f1 : tensor<1xf32>\n %o2 = tosa.transpose_conv2d %i2, %w2, %b2, %zp, %zp {out_pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>} : (tensor<1x1x1x1xf32>, tensor<1x2x2x1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>\n %y = tensor.extract %o2[%c0, %c1, %c1, %c0] : tensor<1x2x2x1xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32")),
        ("tosa.resize", f32_fn("t_tresize", "  %k = tosa.const {values = dense<[1.0, 3.0]> : tensor<1x1x2x1xf32>} : () -> tensor<1x1x2x1xf32>\n %s = tosa.const_shape {values = dense<[2, 1, 2, 1]> : tensor<4xindex>} : () -> tensor<4xindex>\n %o = tosa.const_shape {values = dense<[0, 0]> : tensor<2xindex>} : () -> tensor<2xindex>\n %b = tosa.const_shape {values = dense<[0, 0]> : tensor<2xindex>} : () -> tensor<2xindex>\n %r = tosa.resize %k, %s, %o, %b {mode = \"BILINEAR\"} : (tensor<1x1x2x1xf32>, tensor<4xindex>, tensor<2xindex>, tensor<2xindex>) -> tensor<1x2x4x1xf32>\n %x = tensor.extract %r[%c0, %c0, %c1, %c0] : tensor<1x2x4x1xf32>\n func.return %x : f32")),
        ("tosa.rescale", "func.func @t_trescale() -> i32 {\n %c0 = arith.constant 0 : index\n %x = arith.constant 100 : i8\n %i = tensor.splat %x : tensor<2xi8>\n %m0 = arith.constant 1073741824 : i32\n %m = tensor.splat %m0 : tensor<1xi32>\n %s0 = arith.constant 31 : i8\n %s = tensor.splat %s0 : tensor<1xi8>\n %z0 = arith.constant 0 : i8\n %z = tensor.splat %z0 : tensor<i8>\n %o = tosa.rescale %i, %m, %s, %z, %z {scale32 = true, rounding_mode = \"SINGLE_ROUND\", per_channel = false, input_unsigned = false, output_unsigned = false} : (tensor<2xi8>, tensor<1xi32>, tensor<1xi8>, tensor<i8>, tensor<i8>) -> tensor<2xi8>\n %y = tensor.extract %o[%c0] : tensor<2xi8>\n %w = arith.extsi %y : i8 to i32\n func.return %w : i32\n}".to_owned()),
        ("tosa.table/scatter/clz", "func.func @t_ttable() -> i32 {\n %c1 = arith.constant 1 : index\n %z = arith.constant 7 : i8\n %big = tensor.splat %z : tensor<256xi8>\n %in = tosa.const {values = dense<[-128, -127, 0]> : tensor<3xi8>} : () -> tensor<3xi8>\n %o = tosa.table %in, %big : (tensor<3xi8>, tensor<256xi8>) -> tensor<3xi8>\n %x = tensor.extract %o[%c1] : tensor<3xi8>\n %k = tosa.const {values = dense<[1, 256]> : tensor<2xi32>} : () -> tensor<2xi32>\n %l = tosa.clz %k : (tensor<2xi32>) -> tensor<2xi32>\n %y = tensor.extract %l[%c1] : tensor<2xi32>\n %xe = arith.extsi %x : i8 to i32\n %r = arith.addi %xe, %y : i32\n func.return %r : i32\n}".to_owned()),
        ("tosa.scatter", f32_fn("t_tscatter", "  %v = tensor.splat %f2 : tensor<1x3x1xf32>\n %idx = tosa.const {values = dense<[2]> : tensor<1x1xi32>} : () -> tensor<1x1xi32>\n %in = tensor.splat %f3 : tensor<1x1x1xf32>\n %o = tosa.scatter %v, %idx, %in : (tensor<1x3x1xf32>, tensor<1x1xi32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>\n %c2 = arith.constant 2 : index\n %a = tensor.extract %o[%c0, %c2, %c0] : tensor<1x3x1xf32>\n func.return %a : f32")),
        ("tosa.fft2d", f32_fn("t_tfft", "  %re = tensor.splat %f2 : tensor<1x2x2xf32>\n %im = tensor.splat %f3 : tensor<1x2x2xf32>\n %or, %oi = tosa.fft2d %re, %im {inverse = false} : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> (tensor<1x2x2xf32>, tensor<1x2x2xf32>)\n %a = tensor.extract %or[%c0, %c0, %c0] : tensor<1x2x2xf32>\n %b = tensor.extract %oi[%c0, %c0, %c0] : tensor<1x2x2xf32>\n %s = arith.addf %a, %b : f32\n func.return %s : f32")),
        ("tosa.shapes", "func.func @t_tshape() -> index {\n %c0 = arith.constant 0 : index\n %a = tosa.const_shape {values = dense<[3, 8]> : tensor<2xindex>} : () -> tensor<2xindex>\n %b = tosa.const_shape {values = dense<[2, 2]> : tensor<2xindex>} : () -> tensor<2xindex>\n %s = tosa.add_shape %a, %b : (tensor<2xindex>, tensor<2xindex>) -> tensor<2xindex>\n %l = tosa.log2_floor_shape %s : (tensor<2xindex>) -> tensor<2xindex>\n %t = tensor.splat %c0 : tensor<2x5xindex>\n %d = tosa.dim %t {axis = 1 : i32} : (tensor<2x5xindex>) -> tensor<1xindex>\n %x = tensor.extract %s[%c0] : tensor<2xindex>\n %y = tensor.extract %l[%c0] : tensor<2xindex>\n %z = tensor.extract %d[%c0] : tensor<1xindex>\n %w = arith.addi %x, %y : index\n %r = arith.addi %w, %z : index\n func.return %r : index\n}".to_owned()),
        ("tosa.cond_if", f32_fn("t_tcond", "  %t = arith.constant true\n %c = tensor.splat %t : tensor<i1>\n %a = tensor.splat %f2 : tensor<1xf32>\n %b = tensor.splat %f3 : tensor<1xf32>\n %o = tosa.cond_if %c (%x = %a, %y = %b) : tensor<i1> (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32> {\n %s = tosa.add %x, %y : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>\n tosa.yield %s : tensor<1xf32>\n } else {\n tosa.yield %x : tensor<1xf32>\n }\n %r = tensor.extract %o[%c0] : tensor<1xf32>\n func.return %r : f32")),
        ("tosa.while_loop", f32_fn("t_twhile", "  %ten = arith.constant 10.0 : f32\n %lim = tensor.splat %ten : tensor<1xf32>\n %a = tensor.splat %f2 : tensor<1xf32>\n %o = tosa.while_loop (%x = %a) : (tensor<1xf32>) -> tensor<1xf32> {\n %g = tosa.greater %lim, %x : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>\n tosa.yield %g : tensor<1xi1>\n } do {\n %d = tosa.add %x, %x : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>\n tosa.yield %d : tensor<1xf32>\n }\n %r = tensor.extract %o[%c0] : tensor<1xf32>\n func.return %r : f32")),
        ("memref.atomic_rmw (muli)", "func.func @t_atomic_muli() -> i64 {\n %c0 = arith.constant 0 : index\n %m = memref.alloca() : memref<2xi64>\n %six = arith.constant 6 : i64\n %seven = arith.constant 7 : i64\n memref.store %six, %m[%c0] : memref<2xi64>\n %old = memref.atomic_rmw muli %seven, %m[%c0] : (i64, memref<2xi64>) -> i64\n %now = memref.load %m[%c0] : memref<2xi64>\n %s = arith.addi %old, %now : i64\n func.return %s : i64\n}".to_owned()),
        ("memref.atomic_rmw (mulf)", "func.func @t_atomic_mulf() -> f32 {\n %c0 = arith.constant 0 : index\n %m = memref.alloca() : memref<1xf32>\n %a = arith.constant 1.5 : f32\n %four = arith.constant 4.0 : f32\n memref.store %a, %m[%c0] : memref<1xf32>\n %old = memref.atomic_rmw mulf %four, %m[%c0] : (f32, memref<1xf32>) -> f32\n %now = memref.load %m[%c0] : memref<1xf32>\n %s = arith.addf %old, %now : f32\n func.return %s : f32\n}".to_owned()),
        ("tosa.variable", format!("tosa.variable @tvar = dense<[1.0, 2.0]> : tensor<2xf32>\n{}\n{}", f32_fn("t_tvar", "  %i = tensor.from_elements %f1, %f2 : tensor<2xf32>\n tosa.variable_write @tvar, %i : tensor<2xf32>\n %a = tosa.variable_read @tvar : tensor<2xf32>\n %n = tensor.splat %f3 : tensor<2xf32>\n tosa.variable_write @tvar, %n : tensor<2xf32>\n %b = tosa.variable_read @tvar : tensor<2xf32>\n %x = tensor.extract %a[%c1] : tensor<2xf32>\n %y = tensor.extract %b[%c1] : tensor<2xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32"), f32_fn("t_tvar_b", "  %a = tosa.variable_read @tvar : tensor<2xf32>\n %x = tensor.extract %a[%c1] : tensor<2xf32>\n func.return %x : f32"))),
        ("linalg.conv_2d_nchw_fchw", f32_fn("t_lconv_nchw", " %i = memref.alloca() : memref<1x1x3x3xf32>\n %k = memref.alloca() : memref<2x1x2x2xf32>\n %o = memref.alloca() : memref<1x2x2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x1x3x3xf32>)\n linalg.fill ins(%f3 : f32) outs(%k : memref<2x1x2x2xf32>)\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x2xf32>)\n linalg.conv_2d_nchw_fchw ins(%i, %k : memref<1x1x3x3xf32>, memref<2x1x2x2xf32>) outs(%o : memref<1x2x2x2xf32>)\n %x = memref.load %o[%c0, %c1, %c1, %c1] : memref<1x2x2x2xf32>\n func.return %x : f32")),
        ("linalg.depthwise_conv_2d_nhwc_hwcm", f32_fn("t_ldepth", " %i = memref.alloca() : memref<1x3x3x2xf32>\n %k = memref.alloca() : memref<2x2x2x2xf32>\n %o = memref.alloca() : memref<1x2x2x2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x3x3x2xf32>)\n linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x2x2xf32>)\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x2x2x2x2xf32>)\n linalg.depthwise_conv_2d_nhwc_hwcm ins(%i, %k : memref<1x3x3x2xf32>, memref<2x2x2x2xf32>) outs(%o : memref<1x2x2x2x2xf32>)\n %x = memref.load %o[%c0, %c1, %c0, %c1, %c1] : memref<1x2x2x2x2xf32>\n func.return %x : f32")),
        ("linalg.conv_3d_ndhwc_dhwcf", f32_fn("t_lconv3d", " %i = memref.alloca() : memref<1x2x2x2x1xf32>\n %k = memref.alloca() : memref<2x2x2x1x1xf32>\n %o = memref.alloca() : memref<1x1x1x1x1xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x2x2x2x1xf32>)\n linalg.fill ins(%f3 : f32) outs(%k : memref<2x2x2x1x1xf32>)\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x1x1x1xf32>)\n linalg.conv_3d_ndhwc_dhwcf ins(%i, %k : memref<1x2x2x2x1xf32>, memref<2x2x2x1x1xf32>) outs(%o : memref<1x1x1x1x1xf32>)\n %x = memref.load %o[%c0, %c0, %c0, %c0, %c0] : memref<1x1x1x1x1xf32>\n func.return %x : f32")),
        ("linalg.pooling_ncw_sum", f32_fn("t_lpoolw", " %i = memref.alloca() : memref<1x1x4xf32>\n %w = memref.alloca() : memref<2xf32>\n %o = memref.alloca() : memref<1x1x2xf32>\n linalg.fill ins(%f2 : f32) outs(%i : memref<1x1x4xf32>)\n linalg.fill ins(%f1 : f32) outs(%o : memref<1x1x2xf32>)\n linalg.pooling_ncw_sum {strides = dense<2> : tensor<1xi64>} ins(%i, %w : memref<1x1x4xf32>, memref<2xf32>) outs(%o : memref<1x1x2xf32>)\n %x = memref.load %o[%c0, %c0, %c1] : memref<1x1x2xf32>\n func.return %x : f32")),
        ("linalg.batch_matvec/mmt4d", f32_fn("t_lbatch", " %a = memref.alloca() : memref<2x2x3xf32>\n %x = memref.alloca() : memref<2x3xf32>\n %y = memref.alloca() : memref<2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x2x3xf32>)\n linalg.fill ins(%f3 : f32) outs(%x : memref<2x3xf32>)\n linalg.fill ins(%f1 : f32) outs(%y : memref<2x2xf32>)\n linalg.batch_matvec ins(%a, %x : memref<2x2x3xf32>, memref<2x3xf32>) outs(%y : memref<2x2xf32>)\n %v = memref.load %y[%c1, %c1] : memref<2x2xf32>\n func.return %v : f32")),
        ("linalg.quantized_matmul", "func.func @t_lquant() -> i32 {\n %c0 = arith.constant 0 : index\n %a8 = arith.constant 5 : i8\n %b8 = arith.constant 4 : i8\n %azp = arith.constant 3 : i32\n %bzp = arith.constant 1 : i32\n %z = arith.constant 0 : i32\n %a = memref.alloca() : memref<2x2xi8>\n %b = memref.alloca() : memref<2x2xi8>\n %c = memref.alloca() : memref<2x2xi32>\n linalg.fill ins(%a8 : i8) outs(%a : memref<2x2xi8>)\n linalg.fill ins(%b8 : i8) outs(%b : memref<2x2xi8>)\n linalg.fill ins(%z : i32) outs(%c : memref<2x2xi32>)\n linalg.quantized_matmul ins(%a, %b, %azp, %bzp : memref<2x2xi8>, memref<2x2xi8>, i32, i32) outs(%c : memref<2x2xi32>)\n %x = memref.load %c[%c0, %c0] : memref<2x2xi32>\n func.return %x : i32\n}".to_owned()),
        ("linalg.contract", f32_fn("t_lcontract", " %a = memref.alloca() : memref<2x3xf32>\n %b = memref.alloca() : memref<3x2xf32>\n %c = memref.alloca() : memref<2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x3xf32>)\n linalg.fill ins(%f3 : f32) outs(%b : memref<3x2xf32>)\n linalg.fill ins(%f1 : f32) outs(%c : memref<2x2xf32>)\n linalg.contract indexing_maps = [#affine.map<(d0, d1, d2) -> (d0, d2)>, #affine.map<(d0, d1, d2) -> (d2, d1)>, #affine.map<(d0, d1, d2) -> (d0, d1)>] ins(%a, %b : memref<2x3xf32>, memref<3x2xf32>) outs(%c : memref<2x2xf32>)\n %x = memref.load %c[%c0, %c1] : memref<2x2xf32>\n func.return %x : f32")),
        ("linalg.softmax", f32_fn("t_lsoftmax", " %a = memref.alloca() : memref<2x2xf32>\n %b = memref.alloca() : memref<2x2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2x2xf32>)\n memref.store %f3, %a[%c1, %c1] : memref<2x2xf32>\n linalg.softmax dimension(1) ins(%a : memref<2x2xf32>) outs(%b : memref<2x2xf32>)\n %x = memref.load %b[%c0, %c0] : memref<2x2xf32>\n %y = memref.load %b[%c1, %c1] : memref<2x2xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32")),
        ("linalg.elementwise kinds", f32_fn("t_lkinds", " %a = memref.alloca() : memref<2xf32>\n %b = memref.alloca() : memref<2xf32>\n %c = memref.alloca() : memref<2xf32>\n linalg.fill ins(%f2 : f32) outs(%a : memref<2xf32>)\n linalg.elementwise kind=#linalg.elementwise_kind<square> ins(%a : memref<2xf32>) outs(%b : memref<2xf32>)\n linalg.elementwise kind=#linalg.elementwise_kind<powf> ins(%b, %a : memref<2xf32>, memref<2xf32>) outs(%c : memref<2xf32>)\n %x = memref.load %c[%c1] : memref<2xf32>\n func.return %x : f32")),
        ("linalg.pack/unpack", f32_fn("t_lpack", " %src = tensor.splat %f2 : tensor<4x4xf32>\n %src2 = tensor.insert %f3 into %src[%c1, %c1] : tensor<4x4xf32>\n %d = tensor.empty() : tensor<2x2x2x2xf32>\n %p = linalg.pack %src2 inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %d : tensor<4x4xf32> -> tensor<2x2x2x2xf32>\n %u0 = tensor.empty() : tensor<4x4xf32>\n %u = linalg.unpack %p inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %u0 : tensor<2x2x2x2xf32> -> tensor<4x4xf32>\n %x = tensor.extract %p[%c0, %c0, %c1, %c1] : tensor<2x2x2x2xf32>\n %y = tensor.extract %u[%c1, %c1] : tensor<4x4xf32>\n %s = arith.addf %x, %y : f32\n func.return %s : f32")),
    ]
}

/// `sparse_tensor` on tensors whose contents are not known where the op is (parameters, loop-carried values, dynamic shapes), and the formats whose storage is not a
/// plain CSR: each is run in the VM by the tests of the dialect, and here natively.
fn sparse_programs() -> Vec<(&'static str, String)> {
    vec![
        ("sparse_tensor: explicit zeros through calls and loops", "#SPA = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @spa_id(%a: tensor<3x4xf32, #SPA>) -> tensor<3x4xf32, #SPA> {
  func.return %a : tensor<3x4xf32, #SPA>
}
func.func @t_sp_runtime() -> f32 {
  %pos = arith.constant dense<[0, 1, 3, 4]> : tensor<4xindex>
  %crd = arith.constant dense<[1, 0, 3, 3]> : tensor<4xindex>
  %val = arith.constant dense<[0.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %s = sparse_tensor.assemble (%pos, %crd), %val : (tensor<4xindex>, tensor<4xindex>), tensor<4xf32> to tensor<3x4xf32, #SPA>
  %t = func.call @spa_id(%s) : (tensor<3x4xf32, #SPA>) -> tensor<3x4xf32, #SPA>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %u = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %t) -> (tensor<3x4xf32, #SPA>) {
    scf.yield %a : tensor<3x4xf32, #SPA>
  }
  %n = sparse_tensor.number_of_entries %u : tensor<3x4xf32, #SPA>
  %v = sparse_tensor.values %u : tensor<3x4xf32, #SPA> to memref<?xf32>
  %x = memref.load %v[%c3] : memref<?xf32>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %r = arith.addf %nf, %x : f32
  func.return %r : f32
}".to_owned()),
        ("sparse_tensor: COO coordinates are one interleaved array", "#SPB = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
func.func @t_sp_coo() -> f64 {
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[0, 0], [1, 2], [1, 3]]> : tensor<3x2xindex>
  %values = arith.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #SPB>
  %op = arith.constant dense<[0, 0]> : tensor<2xindex>
  %oi = arith.constant dense<[[0, 0], [0, 0], [0, 0]]> : tensor<3x2xindex>
  %od = arith.constant dense<[0.0, 0.0, 0.0]> : tensor<3xf64>
  %p, %c, %v, %pl, %cl, %vl = sparse_tensor.disassemble %s : tensor<3x4xf64, #SPB> out_lvls(%op, %oi : tensor<2xindex>, tensor<3x2xindex>) out_vals(%od : tensor<3xf64>) -> (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64>, (index, index), index
  %i2 = arith.constant 2 : index
  %i1 = arith.constant 1 : index
  %k = tensor.extract %c[%i2, %i1] : tensor<3x2xindex>
  %n = arith.addi %cl, %k : index
  %ni = arith.index_cast %n : index to i64
  %nf = arith.sitofp %ni : i64 to f64
  %x = tensor.extract %v[%i2] : tensor<3xf64>
  %r = arith.addf %nf, %x : f64
  func.return %r : f64
}".to_owned()),
        ("sparse_tensor: dynamic shape and formats", "#SPC = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
#SPD = #sparse_tensor.encoding<{ map = (d0, d1) -> (d1 : compressed, d0 : compressed) }>
#SPE = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 floordiv 2 : dense, d1 floordiv 2 : compressed, d0 mod 2 : dense, d1 mod 2 : dense) }>
func.func @spc_mk(%d: tensor<?x?xf32>) -> tensor<?x?xf32, #SPC> {
  %s = sparse_tensor.convert %d : tensor<?x?xf32> to tensor<?x?xf32, #SPC>
  func.return %s : tensor<?x?xf32, #SPC>
}
func.func @t_sp_dynamic() -> f32 {
  %k = arith.constant dense<[[0.0, 1.0, 0.0, 0.0], [2.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0], [5.0, 0.0, 0.0, 0.0]]> : tensor<4x4xf32>
  %d = tensor.cast %k : tensor<4x4xf32> to tensor<?x?xf32>
  %s = func.call @spc_mk(%d) : (tensor<?x?xf32>) -> tensor<?x?xf32, #SPC>
  %t = sparse_tensor.convert %s : tensor<?x?xf32, #SPC> to tensor<4x4xf32, #SPD>
  %b = sparse_tensor.convert %t : tensor<4x4xf32, #SPD> to tensor<4x4xf32, #SPE>
  %n = sparse_tensor.number_of_entries %b : tensor<4x4xf32, #SPE>
  %p = sparse_tensor.positions %t level = 0 : tensor<4x4xf32, #SPD> to memref<?xindex>
  %c1 = arith.constant 1 : index
  %e = memref.load %p[%c1] : memref<?xindex>
  %z = arith.constant 0.0 : f32
  %sum = sparse_tensor.foreach in %b init(%z) : tensor<4x4xf32, #SPE>, f32 -> f32 do {
  ^bb0(%i: index, %j: index, %x: f32, %acc: f32):
    %c10 = arith.constant 10 : index
    %w0 = arith.muli %i, %c10 : index
    %w = arith.addi %w0, %j : index
    %wi = arith.index_cast %w : index to i32
    %wf = arith.sitofp %wi : i32 to f32
    %m = arith.mulf %x, %wf : f32
    %a = arith.addf %acc, %m : f32
    sparse_tensor.yield %a : f32
  }
  %nn = arith.addi %n, %e : index
  %ni = arith.index_cast %nn : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %r = arith.addf %nf, %sum : f32
  func.return %r : f32
}".to_owned()),
        ("sparse_tensor: coordinates buffer is the interleaved coordinates", "#SQACOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQACSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_sp_crdbuf() -> index {
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[0, 0], [1, 2], [1, 3]]> : tensor<3x2xindex>
  %values = arith.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #SQACOO>
  %b = sparse_tensor.coordinates_buffer %s : tensor<3x4xf64, #SQACOO> to memref<?xindex>
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c10 = arith.constant 10 : index
  %x = memref.load %b[%c3] : memref<?xindex>
  %y = memref.load %b[%c5] : memref<?xindex>
  %z = arith.muli %y, %c10 : index
  %r = arith.addi %x, %z : index
  func.return %r : index
}".to_owned()),
        ("sparse_tensor: crd translate goes between dimensions and levels", "#SQBBSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 floordiv 2 : dense, d1 floordiv 2 : compressed, d0 mod 2 : dense, d1 mod 2 : dense) }>
func.func @t_sp_crdtr() -> index {
  %d0 = arith.constant 3 : index
  %d1 = arith.constant 5 : index
  %l0, %l1, %l2, %l3 = sparse_tensor.crd_translate dim_to_lvl [%d0, %d1] as #SQBBSR : index, index, index, index
  %a, %b = sparse_tensor.crd_translate lvl_to_dim [%l0, %l1, %l2, %l3] as #SQBBSR : index, index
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
}".to_owned()),
        ("sparse_tensor: concatenate puts the inputs one after the other", "#SQCCOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQCCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_sp_concat() -> f32 {
  %pa = arith.constant dense<[0, 1, 2]> : tensor<3xindex>
  %ca = arith.constant dense<[2, 0]> : tensor<2xindex>
  %va = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %a = sparse_tensor.assemble (%pa, %ca), %va : (tensor<3xindex>, tensor<2xindex>), tensor<2xf32> to tensor<2x3xf32, #SQCCSR>
  %b = sparse_tensor.assemble (%pa, %ca), %va : (tensor<3xindex>, tensor<2xindex>), tensor<2xf32> to tensor<2x3xf32, #SQCCSR>
  %c = sparse_tensor.concatenate %a, %b dimension = 0 : tensor<2x3xf32, #SQCCSR>, tensor<2x3xf32, #SQCCSR> to tensor<4x3xf32, #SQCCSR>
  %n = sparse_tensor.number_of_entries %c : tensor<4x3xf32, #SQCCSR>
  %i3 = arith.constant 3 : index
  %i0 = arith.constant 0 : index
  %x = tensor.extract %c[%i3, %i0] : tensor<4x3xf32, #SQCCSR>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %r = arith.addf %nf, %x : f32
  func.return %r : f32
}".to_owned()),
        ("sparse_tensor: push back grows the buffer", "func.func @t_sp_pushback() -> index {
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
}".to_owned()),
        ("sparse_tensor: sort orders the entries and moves the ys along", "func.func @t_sp_sort() -> f32 {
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
}".to_owned()),
        ("sparse_tensor: sort by a permuted key compares the second element first", "func.func @t_sp_sort2() -> index {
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
}".to_owned()),
        ("sparse_tensor: expand and compress insert a row through a workspace", "#SQGCOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQGCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_sp_compress() -> f32 {
  %e = tensor.empty() : tensor<3x4xf32, #SQGCSR>
  %values, %filled, %added, %count = sparse_tensor.expand %e : tensor<3x4xf32, #SQGCSR> to memref<?xf32>, memref<?xi1>, memref<?xindex>
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %five = arith.constant 5.0 : f32
  %yes = arith.constant true
  memref.store %five, %values[%c2] : memref<?xf32>
  memref.store %yes, %filled[%c2] : memref<?xi1>
  memref.store %c2, %added[%c0] : memref<?xindex>
  %t = sparse_tensor.compress %values, %filled, %added, %c1 into %e[%c1] : memref<?xf32>, memref<?xi1>, memref<?xindex>, tensor<3x4xf32, #SQGCSR>
  %n = sparse_tensor.number_of_entries %t : tensor<3x4xf32, #SQGCSR>
  %x = tensor.extract %t[%c1, %c2] : tensor<3x4xf32, #SQGCSR>
  %left = memref.load %values[%c2] : memref<?xf32>
  %ni = arith.index_cast %n : index to i32
  %nf = arith.sitofp %ni : i32 to f32
  %hundred = arith.constant 100.0 : f32
  %big = arith.mulf %nf, %hundred : f32
  %a = arith.addf %big, %x : f32
  %r = arith.addf %a, %left : f32
  func.return %r : f32
}".to_owned()),
        ("sparse_tensor: slice offsets and strides are what the encoding says", "#SQHS = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed), dimSlices = ((1, 4, 2), (0, 3, 1)) }>
func.func @f(%t: tensor<4x3xf32, #SQHS>) -> index {
  %o0 = sparse_tensor.slice.offset %t at 0 : tensor<4x3xf32, #SQHS>
  %s0 = sparse_tensor.slice.stride %t at 0 : tensor<4x3xf32, #SQHS>
  %s1 = sparse_tensor.slice.stride %t at 1 : tensor<4x3xf32, #SQHS>
  %c100 = arith.constant 100 : index
  %c10 = arith.constant 10 : index
  %a = arith.muli %o0, %c100 : index
  %b = arith.muli %s0, %c10 : index
  %c = arith.addi %a, %b : index
  %r = arith.addi %c, %s1 : index
  func.return %r : index
}
func.func @t_sp_slice() -> index {
  %d = arith.constant dense<0.0> : tensor<4x3xf32>
  %s = sparse_tensor.convert %d : tensor<4x3xf32> to tensor<4x3xf32, #SQHS>
  %r = func.call @f(%s) : (tensor<4x3xf32, #SQHS>) -> index
  func.return %r : index
}".to_owned()),
        ("sparse_tensor: reorder coo keeps the entries in the encoding of the result", "#SQICOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQICSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
#SQISorted = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton(nonordered)) }>
func.func @t_sp_reorder() -> index {
  %pos = arith.constant dense<[0, 3]> : tensor<2xindex>
  %index = arith.constant dense<[[1, 3], [0, 0], [1, 2]]> : tensor<3x2xindex>
  %values = arith.constant dense<[3.0, 1.0, 2.0]> : tensor<3xf64>
  %s = sparse_tensor.assemble (%pos, %index), %values : (tensor<2xindex>, tensor<3x2xindex>), tensor<3xf64> to tensor<3x4xf64, #SQISorted>
  %o = sparse_tensor.reorder_coo quick_sort %s : tensor<3x4xf64, #SQISorted> to tensor<3x4xf64, #SQICOO>
  %b = sparse_tensor.coordinates_buffer %o : tensor<3x4xf64, #SQICOO> to memref<?xindex>
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %x = memref.load %b[%c1] : memref<?xindex>
  %y = memref.load %b[%c3] : memref<?xindex>
  %ten = arith.constant 10 : index
  %t = arith.muli %y, %ten : index
  %r = arith.addi %t, %x : index
  func.return %r : index
}".to_owned()),
        ("sparse_tensor: print writes the storage", "#SQJCOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQJCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_sp_print() -> index {
  %d = arith.constant dense<[[0.0, 1.0], [2.0, 0.0]]> : tensor<2x2xf32>
  %s = sparse_tensor.convert %d : tensor<2x2xf32> to tensor<2x2xf32, #SQJCSR>
  sparse_tensor.print %s : tensor<2x2xf32, #SQJCSR>
  %r = arith.constant 7 : index
  func.return %r : index
}".to_owned()),
        ("sparse_tensor: a storage specifier holds sizes by kind and level", "#SQKCOO = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>
#SQKCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_sp_specifier() -> index {
  %s0 = sparse_tensor.storage_specifier.init : !sparse_tensor.storage_specifier<#SQKCSR>
  %c7 = arith.constant 7 : index
  %c9 = arith.constant 9 : index
  %s1 = sparse_tensor.storage_specifier.set %s0 lvl_sz at 1 with %c7 : !sparse_tensor.storage_specifier<#SQKCSR>
  %s2 = sparse_tensor.storage_specifier.set %s1 val_mem_sz with %c9 : !sparse_tensor.storage_specifier<#SQKCSR>
  %a = sparse_tensor.storage_specifier.get %s2 lvl_sz at 1 : !sparse_tensor.storage_specifier<#SQKCSR>
  %b = sparse_tensor.storage_specifier.get %s2 val_mem_sz : !sparse_tensor.storage_specifier<#SQKCSR>
  %z = sparse_tensor.storage_specifier.get %s0 lvl_sz at 1 : !sparse_tensor.storage_specifier<#SQKCSR>
  %c100 = arith.constant 100 : index
  %c10 = arith.constant 10 : index
  %x = arith.muli %a, %c100 : index
  %y = arith.muli %b, %c10 : index
  %t = arith.addi %x, %y : index
  %r = arith.addi %t, %z : index
  func.return %r : index
}".to_owned()),
        ("sparse_tensor: linalg.generic unary absent and present", "#SPGSV_t_spg_unary = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#SPGCSR_t_spg_unary = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @spg_sum_t_spg_unary(%t: tensor<5xf64, #SPGSV_t_spg_unary>) -> f64 {
  %v = sparse_tensor.values %t : tensor<5xf64, #SPGSV_t_spg_unary> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %v, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %v[%i] : memref<?xf64>
    %b = arith.addf %a, %x : f64
    scf.yield %b : f64
  }
  %e = sparse_tensor.number_of_entries %t : tensor<5xf64, #SPGSV_t_spg_unary>
  %ei = arith.index_cast %e : index to i64
  %ef = arith.sitofp %ei : i64 to f64
  %h = arith.constant 100.0 : f64
  %eh = arith.mulf %ef, %h : f64
  %r = arith.addf %s, %eh : f64
  func.return %r : f64
}
func.func @t_spg_unary() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %ca = arith.constant dense<[1, 3]> : tensor<2xindex>
  %va = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %a = sparse_tensor.assemble (%pos, %ca), %va : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_unary>
  %cb = arith.constant dense<[0, 3]> : tensor<2xindex>
  %vb = arith.constant dense<[1.0, 4.0]> : tensor<2xf64>
  %b = sparse_tensor.assemble (%pos, %cb), %vb : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_unary>
  %c = tensor.empty() : tensor<5xf64, #SPGSV_t_spg_unary>
  %o = linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]} ins(%a : tensor<5xf64, #SPGSV_t_spg_unary>) outs(%c : tensor<5xf64, #SPGSV_t_spg_unary>) -> tensor<5xf64, #SPGSV_t_spg_unary> {
  ^bb0(%x: f64, %y: f64):
    %res = sparse_tensor.unary %x : f64 to f64
      present={
      ^bb0(%arg: f64):
        sparse_tensor.yield %arg : f64
      }
      absent={
        %m = arith.constant -1.0 : f64
        sparse_tensor.yield %m : f64
      }
    linalg.yield %res : f64
  }
  %r = func.call @spg_sum_t_spg_unary(%o) : (tensor<5xf64, #SPGSV_t_spg_unary>) -> f64
  func.return %r : f64
}".to_owned()),
        ("sparse_tensor: linalg.generic binary union", "#SPGSV_t_spg_binary = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#SPGCSR_t_spg_binary = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @spg_sum_t_spg_binary(%t: tensor<5xf64, #SPGSV_t_spg_binary>) -> f64 {
  %v = sparse_tensor.values %t : tensor<5xf64, #SPGSV_t_spg_binary> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %v, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %v[%i] : memref<?xf64>
    %b = arith.addf %a, %x : f64
    scf.yield %b : f64
  }
  %e = sparse_tensor.number_of_entries %t : tensor<5xf64, #SPGSV_t_spg_binary>
  %ei = arith.index_cast %e : index to i64
  %ef = arith.sitofp %ei : i64 to f64
  %h = arith.constant 100.0 : f64
  %eh = arith.mulf %ef, %h : f64
  %r = arith.addf %s, %eh : f64
  func.return %r : f64
}
func.func @t_spg_binary() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %ca = arith.constant dense<[1, 3]> : tensor<2xindex>
  %va = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %a = sparse_tensor.assemble (%pos, %ca), %va : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_binary>
  %cb = arith.constant dense<[0, 3]> : tensor<2xindex>
  %vb = arith.constant dense<[1.0, 4.0]> : tensor<2xf64>
  %b = sparse_tensor.assemble (%pos, %cb), %vb : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_binary>
  %c = tensor.empty() : tensor<5xf64, #SPGSV_t_spg_binary>
  %o = linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]} ins(%a, %b : tensor<5xf64, #SPGSV_t_spg_binary>, tensor<5xf64, #SPGSV_t_spg_binary>) outs(%c : tensor<5xf64, #SPGSV_t_spg_binary>) -> tensor<5xf64, #SPGSV_t_spg_binary> {
  ^bb0(%x: f64, %y: f64, %z: f64):
    %res = sparse_tensor.binary %x, %y : f64, f64 to f64
      overlap={
      ^bb0(%p: f64, %q: f64):
        %s = arith.addf %p, %q : f64
        sparse_tensor.yield %s : f64
      }
      left=identity
      right={
      ^bb0(%q: f64):
        %n = arith.negf %q : f64
        sparse_tensor.yield %n : f64
      }
    linalg.yield %res : f64
  }
  %r = func.call @spg_sum_t_spg_binary(%o) : (tensor<5xf64, #SPGSV_t_spg_binary>) -> f64
  func.return %r : f64
}".to_owned()),
        ("sparse_tensor: linalg.generic select", "#SPGSV_t_spg_select = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#SPGCSR_t_spg_select = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @spg_sum_t_spg_select(%t: tensor<5xf64, #SPGSV_t_spg_select>) -> f64 {
  %v = sparse_tensor.values %t : tensor<5xf64, #SPGSV_t_spg_select> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %v, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %v[%i] : memref<?xf64>
    %b = arith.addf %a, %x : f64
    scf.yield %b : f64
  }
  %e = sparse_tensor.number_of_entries %t : tensor<5xf64, #SPGSV_t_spg_select>
  %ei = arith.index_cast %e : index to i64
  %ef = arith.sitofp %ei : i64 to f64
  %h = arith.constant 100.0 : f64
  %eh = arith.mulf %ef, %h : f64
  %r = arith.addf %s, %eh : f64
  func.return %r : f64
}
func.func @t_spg_select() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %ca = arith.constant dense<[1, 3]> : tensor<2xindex>
  %va = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %a = sparse_tensor.assemble (%pos, %ca), %va : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_select>
  %cb = arith.constant dense<[0, 3]> : tensor<2xindex>
  %vb = arith.constant dense<[1.0, 4.0]> : tensor<2xf64>
  %b = sparse_tensor.assemble (%pos, %cb), %vb : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_select>
  %c = tensor.empty() : tensor<5xf64, #SPGSV_t_spg_select>
  %o = linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]} ins(%a : tensor<5xf64, #SPGSV_t_spg_select>) outs(%c : tensor<5xf64, #SPGSV_t_spg_select>) -> tensor<5xf64, #SPGSV_t_spg_select> {
  ^bb0(%x: f64, %y: f64):
    %res = sparse_tensor.select %x : f64 {
      ^bb0(%arg: f64):
        %t = arith.constant 3.0 : f64
        %keep = arith.cmpf uge, %arg, %t : f64
        sparse_tensor.yield %keep : i1
    }
    linalg.yield %res : f64
  }
  %r = func.call @spg_sum_t_spg_select(%o) : (tensor<5xf64, #SPGSV_t_spg_select>) -> f64
  func.return %r : f64
}".to_owned()),
        ("sparse_tensor: linalg.generic product", "#SPGSV_t_spg_product = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#SPGCSR_t_spg_product = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @spg_sum_t_spg_product(%t: tensor<5xf64, #SPGSV_t_spg_product>) -> f64 {
  %v = sparse_tensor.values %t : tensor<5xf64, #SPGSV_t_spg_product> to memref<?xf64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %v, %c0 : memref<?xf64>
  %z = arith.constant 0.0 : f64
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f64) {
    %x = memref.load %v[%i] : memref<?xf64>
    %b = arith.addf %a, %x : f64
    scf.yield %b : f64
  }
  %e = sparse_tensor.number_of_entries %t : tensor<5xf64, #SPGSV_t_spg_product>
  %ei = arith.index_cast %e : index to i64
  %ef = arith.sitofp %ei : i64 to f64
  %h = arith.constant 100.0 : f64
  %eh = arith.mulf %ef, %h : f64
  %r = arith.addf %s, %eh : f64
  func.return %r : f64
}
func.func @t_spg_product() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %ca = arith.constant dense<[1, 3]> : tensor<2xindex>
  %va = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %a = sparse_tensor.assemble (%pos, %ca), %va : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_product>
  %cb = arith.constant dense<[0, 3]> : tensor<2xindex>
  %vb = arith.constant dense<[1.0, 4.0]> : tensor<2xf64>
  %b = sparse_tensor.assemble (%pos, %cb), %vb : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SPGSV_t_spg_product>
  %c = tensor.empty() : tensor<5xf64, #SPGSV_t_spg_product>
  %o = linalg.generic {indexing_maps = [#affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>, #affine.map<(d0) -> (d0)>], iterator_types = [\"parallel\"]} ins(%a, %b : tensor<5xf64, #SPGSV_t_spg_product>, tensor<5xf64, #SPGSV_t_spg_product>) outs(%c : tensor<5xf64, #SPGSV_t_spg_product>) -> tensor<5xf64, #SPGSV_t_spg_product> {
  ^bb0(%x: f64, %y: f64, %z: f64):
    %r = arith.mulf %x, %y : f64
    linalg.yield %r : f64
  }
  %r = func.call @spg_sum_t_spg_product(%o) : (tensor<5xf64, #SPGSV_t_spg_product>) -> f64
  func.return %r : f64
}".to_owned()),
        ("sparse_tensor: linalg.generic reduce", "#SPGSV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
#SPGCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @t_spg_reduce() -> f64 {
  %pos = arith.constant dense<[0, 2, 3]> : tensor<3xindex>
  %crd = arith.constant dense<[0, 1, 2]> : tensor<3xindex>
  %val = arith.constant dense<[2.0, 3.0, 4.0]> : tensor<3xf64>
  %a = sparse_tensor.assemble (%pos, %crd), %val : (tensor<3xindex>, tensor<3xindex>), tensor<3xf64> to tensor<2x3xf64, #SPGCSR>
  %c = tensor.empty() : tensor<2xf64, #SPGSV>
  %one = arith.constant 1.0 : f64
  %o = linalg.generic {indexing_maps = [#affine.map<(d0, d1) -> (d0, d1)>, #affine.map<(d0, d1) -> (d0)>], iterator_types = [\"parallel\", \"reduction\"]} ins(%a : tensor<2x3xf64, #SPGCSR>) outs(%c : tensor<2xf64, #SPGSV>) -> tensor<2xf64, #SPGSV> {
  ^bb0(%x: f64, %acc: f64):
    %res = sparse_tensor.reduce %acc, %x, %one : f64 {
      ^bb0(%p: f64, %q: f64):
        %m = arith.mulf %p, %q : f64
        sparse_tensor.yield %m : f64
    }
    linalg.yield %res : f64
  }
  %n = sparse_tensor.number_of_entries %o : tensor<2xf64, #SPGSV>
  %v = sparse_tensor.values %o : tensor<2xf64, #SPGSV> to memref<?xf64>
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
}".to_owned()),
        ("tensor.from_elements and splat of more than 256 elements", "func.func @t_sp_big() -> f32 {\n  %e0 = arith.constant 0.0 : f32\n  %e1 = arith.constant 1.0 : f32\n  %e2 = arith.constant 2.0 : f32\n  %e3 = arith.constant 3.0 : f32\n  %e4 = arith.constant 4.0 : f32\n  %e5 = arith.constant 5.0 : f32\n  %e6 = arith.constant 6.0 : f32\n  %e7 = arith.constant 7.0 : f32\n  %e8 = arith.constant 8.0 : f32\n  %e9 = arith.constant 9.0 : f32\n  %e10 = arith.constant 10.0 : f32\n  %e11 = arith.constant 11.0 : f32\n  %e12 = arith.constant 12.0 : f32\n  %e13 = arith.constant 13.0 : f32\n  %e14 = arith.constant 14.0 : f32\n  %e15 = arith.constant 15.0 : f32\n  %e16 = arith.constant 16.0 : f32\n  %e17 = arith.constant 17.0 : f32\n  %e18 = arith.constant 18.0 : f32\n  %e19 = arith.constant 19.0 : f32\n  %e20 = arith.constant 20.0 : f32\n  %e21 = arith.constant 21.0 : f32\n  %e22 = arith.constant 22.0 : f32\n  %e23 = arith.constant 23.0 : f32\n  %e24 = arith.constant 24.0 : f32\n  %e25 = arith.constant 25.0 : f32\n  %e26 = arith.constant 26.0 : f32\n  %e27 = arith.constant 27.0 : f32\n  %e28 = arith.constant 28.0 : f32\n  %e29 = arith.constant 29.0 : f32\n  %e30 = arith.constant 30.0 : f32\n  %e31 = arith.constant 31.0 : f32\n  %e32 = arith.constant 32.0 : f32\n  %e33 = arith.constant 33.0 : f32\n  %e34 = arith.constant 34.0 : f32\n  %e35 = arith.constant 35.0 : f32\n  %e36 = arith.constant 36.0 : f32\n  %e37 = arith.constant 37.0 : f32\n  %e38 = arith.constant 38.0 : f32\n  %e39 = arith.constant 39.0 : f32\n  %e40 = arith.constant 40.0 : f32\n  %e41 = arith.constant 41.0 : f32\n  %e42 = arith.constant 42.0 : f32\n  %e43 = arith.constant 43.0 : f32\n  %e44 = arith.constant 44.0 : f32\n  %e45 = arith.constant 45.0 : f32\n  %e46 = arith.constant 46.0 : f32\n  %e47 = arith.constant 47.0 : f32\n  %e48 = arith.constant 48.0 : f32\n  %e49 = arith.constant 49.0 : f32\n  %e50 = arith.constant 50.0 : f32\n  %e51 = arith.constant 51.0 : f32\n  %e52 = arith.constant 52.0 : f32\n  %e53 = arith.constant 53.0 : f32\n  %e54 = arith.constant 54.0 : f32\n  %e55 = arith.constant 55.0 : f32\n  %e56 = arith.constant 56.0 : f32\n  %e57 = arith.constant 57.0 : f32\n  %e58 = arith.constant 58.0 : f32\n  %e59 = arith.constant 59.0 : f32\n  %e60 = arith.constant 60.0 : f32\n  %e61 = arith.constant 61.0 : f32\n  %e62 = arith.constant 62.0 : f32\n  %e63 = arith.constant 63.0 : f32\n  %e64 = arith.constant 64.0 : f32\n  %e65 = arith.constant 65.0 : f32\n  %e66 = arith.constant 66.0 : f32\n  %e67 = arith.constant 67.0 : f32\n  %e68 = arith.constant 68.0 : f32\n  %e69 = arith.constant 69.0 : f32\n  %e70 = arith.constant 70.0 : f32\n  %e71 = arith.constant 71.0 : f32\n  %e72 = arith.constant 72.0 : f32\n  %e73 = arith.constant 73.0 : f32\n  %e74 = arith.constant 74.0 : f32\n  %e75 = arith.constant 75.0 : f32\n  %e76 = arith.constant 76.0 : f32\n  %e77 = arith.constant 77.0 : f32\n  %e78 = arith.constant 78.0 : f32\n  %e79 = arith.constant 79.0 : f32\n  %e80 = arith.constant 80.0 : f32\n  %e81 = arith.constant 81.0 : f32\n  %e82 = arith.constant 82.0 : f32\n  %e83 = arith.constant 83.0 : f32\n  %e84 = arith.constant 84.0 : f32\n  %e85 = arith.constant 85.0 : f32\n  %e86 = arith.constant 86.0 : f32\n  %e87 = arith.constant 87.0 : f32\n  %e88 = arith.constant 88.0 : f32\n  %e89 = arith.constant 89.0 : f32\n  %e90 = arith.constant 90.0 : f32\n  %e91 = arith.constant 91.0 : f32\n  %e92 = arith.constant 92.0 : f32\n  %e93 = arith.constant 93.0 : f32\n  %e94 = arith.constant 94.0 : f32\n  %e95 = arith.constant 95.0 : f32\n  %e96 = arith.constant 96.0 : f32\n  %e97 = arith.constant 97.0 : f32\n  %e98 = arith.constant 98.0 : f32\n  %e99 = arith.constant 99.0 : f32\n  %e100 = arith.constant 100.0 : f32\n  %e101 = arith.constant 101.0 : f32\n  %e102 = arith.constant 102.0 : f32\n  %e103 = arith.constant 103.0 : f32\n  %e104 = arith.constant 104.0 : f32\n  %e105 = arith.constant 105.0 : f32\n  %e106 = arith.constant 106.0 : f32\n  %e107 = arith.constant 107.0 : f32\n  %e108 = arith.constant 108.0 : f32\n  %e109 = arith.constant 109.0 : f32\n  %e110 = arith.constant 110.0 : f32\n  %e111 = arith.constant 111.0 : f32\n  %e112 = arith.constant 112.0 : f32\n  %e113 = arith.constant 113.0 : f32\n  %e114 = arith.constant 114.0 : f32\n  %e115 = arith.constant 115.0 : f32\n  %e116 = arith.constant 116.0 : f32\n  %e117 = arith.constant 117.0 : f32\n  %e118 = arith.constant 118.0 : f32\n  %e119 = arith.constant 119.0 : f32\n  %e120 = arith.constant 120.0 : f32\n  %e121 = arith.constant 121.0 : f32\n  %e122 = arith.constant 122.0 : f32\n  %e123 = arith.constant 123.0 : f32\n  %e124 = arith.constant 124.0 : f32\n  %e125 = arith.constant 125.0 : f32\n  %e126 = arith.constant 126.0 : f32\n  %e127 = arith.constant 127.0 : f32\n  %e128 = arith.constant 128.0 : f32\n  %e129 = arith.constant 129.0 : f32\n  %e130 = arith.constant 130.0 : f32\n  %e131 = arith.constant 131.0 : f32\n  %e132 = arith.constant 132.0 : f32\n  %e133 = arith.constant 133.0 : f32\n  %e134 = arith.constant 134.0 : f32\n  %e135 = arith.constant 135.0 : f32\n  %e136 = arith.constant 136.0 : f32\n  %e137 = arith.constant 137.0 : f32\n  %e138 = arith.constant 138.0 : f32\n  %e139 = arith.constant 139.0 : f32\n  %e140 = arith.constant 140.0 : f32\n  %e141 = arith.constant 141.0 : f32\n  %e142 = arith.constant 142.0 : f32\n  %e143 = arith.constant 143.0 : f32\n  %e144 = arith.constant 144.0 : f32\n  %e145 = arith.constant 145.0 : f32\n  %e146 = arith.constant 146.0 : f32\n  %e147 = arith.constant 147.0 : f32\n  %e148 = arith.constant 148.0 : f32\n  %e149 = arith.constant 149.0 : f32\n  %e150 = arith.constant 150.0 : f32\n  %e151 = arith.constant 151.0 : f32\n  %e152 = arith.constant 152.0 : f32\n  %e153 = arith.constant 153.0 : f32\n  %e154 = arith.constant 154.0 : f32\n  %e155 = arith.constant 155.0 : f32\n  %e156 = arith.constant 156.0 : f32\n  %e157 = arith.constant 157.0 : f32\n  %e158 = arith.constant 158.0 : f32\n  %e159 = arith.constant 159.0 : f32\n  %e160 = arith.constant 160.0 : f32\n  %e161 = arith.constant 161.0 : f32\n  %e162 = arith.constant 162.0 : f32\n  %e163 = arith.constant 163.0 : f32\n  %e164 = arith.constant 164.0 : f32\n  %e165 = arith.constant 165.0 : f32\n  %e166 = arith.constant 166.0 : f32\n  %e167 = arith.constant 167.0 : f32\n  %e168 = arith.constant 168.0 : f32\n  %e169 = arith.constant 169.0 : f32\n  %e170 = arith.constant 170.0 : f32\n  %e171 = arith.constant 171.0 : f32\n  %e172 = arith.constant 172.0 : f32\n  %e173 = arith.constant 173.0 : f32\n  %e174 = arith.constant 174.0 : f32\n  %e175 = arith.constant 175.0 : f32\n  %e176 = arith.constant 176.0 : f32\n  %e177 = arith.constant 177.0 : f32\n  %e178 = arith.constant 178.0 : f32\n  %e179 = arith.constant 179.0 : f32\n  %e180 = arith.constant 180.0 : f32\n  %e181 = arith.constant 181.0 : f32\n  %e182 = arith.constant 182.0 : f32\n  %e183 = arith.constant 183.0 : f32\n  %e184 = arith.constant 184.0 : f32\n  %e185 = arith.constant 185.0 : f32\n  %e186 = arith.constant 186.0 : f32\n  %e187 = arith.constant 187.0 : f32\n  %e188 = arith.constant 188.0 : f32\n  %e189 = arith.constant 189.0 : f32\n  %e190 = arith.constant 190.0 : f32\n  %e191 = arith.constant 191.0 : f32\n  %e192 = arith.constant 192.0 : f32\n  %e193 = arith.constant 193.0 : f32\n  %e194 = arith.constant 194.0 : f32\n  %e195 = arith.constant 195.0 : f32\n  %e196 = arith.constant 196.0 : f32\n  %e197 = arith.constant 197.0 : f32\n  %e198 = arith.constant 198.0 : f32\n  %e199 = arith.constant 199.0 : f32\n  %e200 = arith.constant 200.0 : f32\n  %e201 = arith.constant 201.0 : f32\n  %e202 = arith.constant 202.0 : f32\n  %e203 = arith.constant 203.0 : f32\n  %e204 = arith.constant 204.0 : f32\n  %e205 = arith.constant 205.0 : f32\n  %e206 = arith.constant 206.0 : f32\n  %e207 = arith.constant 207.0 : f32\n  %e208 = arith.constant 208.0 : f32\n  %e209 = arith.constant 209.0 : f32\n  %e210 = arith.constant 210.0 : f32\n  %e211 = arith.constant 211.0 : f32\n  %e212 = arith.constant 212.0 : f32\n  %e213 = arith.constant 213.0 : f32\n  %e214 = arith.constant 214.0 : f32\n  %e215 = arith.constant 215.0 : f32\n  %e216 = arith.constant 216.0 : f32\n  %e217 = arith.constant 217.0 : f32\n  %e218 = arith.constant 218.0 : f32\n  %e219 = arith.constant 219.0 : f32\n  %e220 = arith.constant 220.0 : f32\n  %e221 = arith.constant 221.0 : f32\n  %e222 = arith.constant 222.0 : f32\n  %e223 = arith.constant 223.0 : f32\n  %e224 = arith.constant 224.0 : f32\n  %e225 = arith.constant 225.0 : f32\n  %e226 = arith.constant 226.0 : f32\n  %e227 = arith.constant 227.0 : f32\n  %e228 = arith.constant 228.0 : f32\n  %e229 = arith.constant 229.0 : f32\n  %e230 = arith.constant 230.0 : f32\n  %e231 = arith.constant 231.0 : f32\n  %e232 = arith.constant 232.0 : f32\n  %e233 = arith.constant 233.0 : f32\n  %e234 = arith.constant 234.0 : f32\n  %e235 = arith.constant 235.0 : f32\n  %e236 = arith.constant 236.0 : f32\n  %e237 = arith.constant 237.0 : f32\n  %e238 = arith.constant 238.0 : f32\n  %e239 = arith.constant 239.0 : f32\n  %e240 = arith.constant 240.0 : f32\n  %e241 = arith.constant 241.0 : f32\n  %e242 = arith.constant 242.0 : f32\n  %e243 = arith.constant 243.0 : f32\n  %e244 = arith.constant 244.0 : f32\n  %e245 = arith.constant 245.0 : f32\n  %e246 = arith.constant 246.0 : f32\n  %e247 = arith.constant 247.0 : f32\n  %e248 = arith.constant 248.0 : f32\n  %e249 = arith.constant 249.0 : f32\n  %e250 = arith.constant 250.0 : f32\n  %e251 = arith.constant 251.0 : f32\n  %e252 = arith.constant 252.0 : f32\n  %e253 = arith.constant 253.0 : f32\n  %e254 = arith.constant 254.0 : f32\n  %e255 = arith.constant 255.0 : f32\n  %e256 = arith.constant 256.0 : f32\n  %e257 = arith.constant 257.0 : f32\n  %e258 = arith.constant 258.0 : f32\n  %e259 = arith.constant 259.0 : f32\n  %e260 = arith.constant 260.0 : f32\n  %e261 = arith.constant 261.0 : f32\n  %e262 = arith.constant 262.0 : f32\n  %e263 = arith.constant 263.0 : f32\n  %e264 = arith.constant 264.0 : f32\n  %e265 = arith.constant 265.0 : f32\n  %e266 = arith.constant 266.0 : f32\n  %e267 = arith.constant 267.0 : f32\n  %e268 = arith.constant 268.0 : f32\n  %e269 = arith.constant 269.0 : f32\n  %e270 = arith.constant 270.0 : f32\n  %e271 = arith.constant 271.0 : f32\n  %e272 = arith.constant 272.0 : f32\n  %e273 = arith.constant 273.0 : f32\n  %e274 = arith.constant 274.0 : f32\n  %e275 = arith.constant 275.0 : f32\n  %e276 = arith.constant 276.0 : f32\n  %e277 = arith.constant 277.0 : f32\n  %e278 = arith.constant 278.0 : f32\n  %e279 = arith.constant 279.0 : f32\n  %e280 = arith.constant 280.0 : f32\n  %e281 = arith.constant 281.0 : f32\n  %e282 = arith.constant 282.0 : f32\n  %e283 = arith.constant 283.0 : f32\n  %e284 = arith.constant 284.0 : f32\n  %e285 = arith.constant 285.0 : f32\n  %e286 = arith.constant 286.0 : f32\n  %e287 = arith.constant 287.0 : f32\n  %e288 = arith.constant 288.0 : f32\n  %e289 = arith.constant 289.0 : f32\n  %e290 = arith.constant 290.0 : f32\n  %e291 = arith.constant 291.0 : f32\n  %e292 = arith.constant 292.0 : f32\n  %e293 = arith.constant 293.0 : f32\n  %e294 = arith.constant 294.0 : f32\n  %e295 = arith.constant 295.0 : f32\n  %e296 = arith.constant 296.0 : f32\n  %e297 = arith.constant 297.0 : f32\n  %e298 = arith.constant 298.0 : f32\n  %e299 = arith.constant 299.0 : f32\n  %t = tensor.from_elements %e0, %e1, %e2, %e3, %e4, %e5, %e6, %e7, %e8, %e9, %e10, %e11, %e12, %e13, %e14, %e15, %e16, %e17, %e18, %e19, %e20, %e21, %e22, %e23, %e24, %e25, %e26, %e27, %e28, %e29, %e30, %e31, %e32, %e33, %e34, %e35, %e36, %e37, %e38, %e39, %e40, %e41, %e42, %e43, %e44, %e45, %e46, %e47, %e48, %e49, %e50, %e51, %e52, %e53, %e54, %e55, %e56, %e57, %e58, %e59, %e60, %e61, %e62, %e63, %e64, %e65, %e66, %e67, %e68, %e69, %e70, %e71, %e72, %e73, %e74, %e75, %e76, %e77, %e78, %e79, %e80, %e81, %e82, %e83, %e84, %e85, %e86, %e87, %e88, %e89, %e90, %e91, %e92, %e93, %e94, %e95, %e96, %e97, %e98, %e99, %e100, %e101, %e102, %e103, %e104, %e105, %e106, %e107, %e108, %e109, %e110, %e111, %e112, %e113, %e114, %e115, %e116, %e117, %e118, %e119, %e120, %e121, %e122, %e123, %e124, %e125, %e126, %e127, %e128, %e129, %e130, %e131, %e132, %e133, %e134, %e135, %e136, %e137, %e138, %e139, %e140, %e141, %e142, %e143, %e144, %e145, %e146, %e147, %e148, %e149, %e150, %e151, %e152, %e153, %e154, %e155, %e156, %e157, %e158, %e159, %e160, %e161, %e162, %e163, %e164, %e165, %e166, %e167, %e168, %e169, %e170, %e171, %e172, %e173, %e174, %e175, %e176, %e177, %e178, %e179, %e180, %e181, %e182, %e183, %e184, %e185, %e186, %e187, %e188, %e189, %e190, %e191, %e192, %e193, %e194, %e195, %e196, %e197, %e198, %e199, %e200, %e201, %e202, %e203, %e204, %e205, %e206, %e207, %e208, %e209, %e210, %e211, %e212, %e213, %e214, %e215, %e216, %e217, %e218, %e219, %e220, %e221, %e222, %e223, %e224, %e225, %e226, %e227, %e228, %e229, %e230, %e231, %e232, %e233, %e234, %e235, %e236, %e237, %e238, %e239, %e240, %e241, %e242, %e243, %e244, %e245, %e246, %e247, %e248, %e249, %e250, %e251, %e252, %e253, %e254, %e255, %e256, %e257, %e258, %e259, %e260, %e261, %e262, %e263, %e264, %e265, %e266, %e267, %e268, %e269, %e270, %e271, %e272, %e273, %e274, %e275, %e276, %e277, %e278, %e279, %e280, %e281, %e282, %e283, %e284, %e285, %e286, %e287, %e288, %e289, %e290, %e291, %e292, %e293, %e294, %e295, %e296, %e297, %e298, %e299 : tensor<300xf32>\n  %big = arith.constant 2.5 : f32\n  %s = tensor.splat %big : tensor<64x64xf32>\n  %i = arith.constant 299 : index\n  %j = arith.constant 63 : index\n  %a = tensor.extract %t[%i] : tensor<300xf32>\n  %b = tensor.extract %s[%j, %j] : tensor<64x64xf32>\n  %r = arith.addf %a, %b : f32\n  func.return %r : f32\n}".to_owned()),
        ("sparse_tensor: iterate visits the nodes of a level with their coordinates and values", "#SQLSV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
func.func @t_sp_iterate() -> f64 {
  %pos = arith.constant dense<[0, 2]> : tensor<2xindex>
  %crd = arith.constant dense<[1, 3]> : tensor<2xindex>
  %val = arith.constant dense<[2.0, 4.0]> : tensor<2xf64>
  %t = sparse_tensor.assemble (%pos, %crd), %val : (tensor<2xindex>, tensor<2xindex>), tensor<2xf64> to tensor<5xf64, #SQLSV>
  %space = sparse_tensor.extract_iteration_space %t lvls = 0 : tensor<5xf64, #SQLSV> -> !sparse_tensor.iter_space<#SQLSV, lvls = 0>
  %z = arith.constant 0.0 : f64
  %r = \"sparse_tensor.iterate\"(%space, %z) <{crdUsedLvls = 1 : i64}> ({
  ^bb0(%it: !sparse_tensor.iterator<#SQLSV, lvls = 0>, %c: index, %acc: f64):
    %v = sparse_tensor.extract_value %t at %it : tensor<5xf64, #SQLSV>, !sparse_tensor.iterator<#SQLSV, lvls = 0>
    %ci = arith.index_cast %c : index to i64
    %cf = arith.sitofp %ci : i64 to f64
    %w = arith.mulf %v, %cf : f64
    %n = arith.addf %acc, %w : f64
    \"sparse_tensor.yield\"(%n) : (f64) -> ()
  }) : (!sparse_tensor.iter_space<#SQLSV, lvls = 0>, f64) -> f64
  func.return %r : f64
}".to_owned()),
    ]
}

fn name_of(source: &str) -> String {
    let start = source.find("@t_").map(|i| i + 1).unwrap_or(0);
    source[start..].split('(').next().unwrap_or("").to_owned()
}

/// Every program through MLIR's lowering and machine code; all the failures at once.
#[test]
fn the_new_dialects_lower_to_mlir_and_compile() {
    let failures: Vec<String> = programs()
        .iter()
        .filter_map(|(what, source)| {
            lowers(source).err().map(|why| {
                let why: String = why.lines().take(3).collect::<Vec<_>>().join(" | ");
                format!("{what}: {why}")
            })
        })
        .collect();
    assert!(failures.is_empty(), "{} of {} programs do not lower:\n{}", failures.len(), programs().len(), failures.join("\n"));
}

/// The programs MLIR 22's own lowering cannot make (see `omp_more::upstream_gaps`): this fails the day it can, and they are to go into the list above.
#[test]
#[ignore = "MLIR 22's omp.tile, omp.stripe and omp.interchange make an affine.apply of an i32 loop variable"]
fn the_omp_loop_transforms_that_mlir_cannot_lower_yet() {
    for (what, source) in omp_more::upstream_gaps() {
        assert!(lowers(&source).is_ok(), "{what} does not lower");
    }
}

/// The native result of each program is the VM's.
#[test]
fn the_new_dialects_run_natively_as_in_the_vm() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::Vm;
    use std::sync::Arc;
    let only = std::env::var("ONLY").ok();
    // (a program that changes a global leaves it changed for the second run, so the one with `emitc.global` is compiled in `the_new_dialects_lower_to_mlir_and_compile` only)
    let programs: Vec<_> = programs().into_iter().filter(|(_, s)| !s.contains("emitc.global")).filter(|(_, s)| only.as_deref().is_none_or(|o| o.split(',').any(|n| name_of(s) == n))).collect();
    let source = programs.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>().join("\n");
    let runtime = Arc::new(Runtime::new());
    let vm = Vm::with_runtime(runtime.clone());
    vm.add_source(&source).unwrap();
    let names: Vec<String> = programs.iter().map(|(_, s)| name_of(s)).collect();
    let want: Vec<_> = names.iter().map(|f| vm.call(f, &[])).collect();
    for (f, w) in names.iter().zip(&want) {
        assert!(w.is_ok(), "{f} runs in the VM: {w:?}");
    }
    let tiering = Arc::new(Tiering::start(runtime, &source, Policy { threshold: 1, level: 0, check: false }).unwrap());
    for (_, id) in tiering.functions().to_vec() {
        tiering.request(id);
    }
    // (it returns when the compiles are done: the limit is for a slow machine, such as one emulated by qemu)
    assert!(tiering.wait_idle(std::time::Duration::from_secs(900)), "the compiles did not finish");
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in &names {
        let id = vm.function_id(f).unwrap();
        assert!(crate::tier::is_native(vm.runtime(), id), "{f} runs natively: {:?}", tiering.outcome(tiering.id(f).unwrap_or(id)));
    }
    for (f, w) in names.iter().zip(&want) {
        let got = vm.call(f, &[]);
        match (&got, w) {
            (Ok(dark_lang_dil::vm::Value::Float(a)), Ok(dark_lang_dil::vm::Value::Float(b))) => assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{f}: {a} against {b}"),
            _ => assert_eq!(&got, w, "{f}"),
        }
    }
}

/// A wasm global is static data (`llvm.mlir.global`, in the runtime), and `spirv` functions call each other: both go through MLIR's lowering and to machine code (and, in the programs
/// above, run natively as they do in the VM).
#[test]
fn a_wasm_global_and_spirv_functions_with_calls_lower_to_mlir_and_compile() {
    lowers("wasmssa.global @wg i32 mutable : {\n %k = wasmssa.const 40 : i32\n wasmssa.return %k : i32\n}\nwasmssa.func @t_wasm_global(%p: !wasmssa<local ref to i32>) -> i32 {\n %g = wasmssa.global_get @wg : i32\n %a = wasmssa.local_get %p : ref to i32\n %u = wasmssa.add %g %a : i32\n wasmssa.global_set @wg to %u : i32\n %v = wasmssa.global_get @wg : i32\n wasmssa.local_set %p : ref to i32 to %v : i32\n %r = wasmssa.call @wasm_other(%v) : (i32) -> i32\n wasmssa.return %r : i32\n}\nwasmssa.func @wasm_other(%a: !wasmssa<local ref to i32>) -> i32 {\n %x = wasmssa.local_get %a : ref to i32\n wasmssa.return %x : i32\n}").unwrap();
    lowers("spirv.func @t_spirv_call() -> i32 \"None\" {\n %c = spirv.Constant 21 : i32\n %r = spirv.FunctionCall @spirv_twice(%c) : (i32) -> i32\n spirv.ReturnValue %r : i32\n}\nspirv.func @spirv_twice(%a: i32) -> i32 \"None\" {\n %r = spirv.IAdd %a, %a : i32\n spirv.ReturnValue %r : i32\n}").unwrap();
}

/// Native code does not make a C call with a struct by value: the C ABI for one is per target and LLVM does not do it (it returns `{i32, i32}` in two registers, where C packs a
/// `div_t` into one, so the remainder came back wrong). The JIT leaves the function in the VM (it says why when asked), and the VM, which has libffi, runs it.
#[test]
fn a_c_call_with_a_struct_by_value_is_not_made_by_native_code() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    use std::sync::Arc;
    let source = "func.func private @div(i32, i32) -> struct<quot: i32, rem: i32> attributes {lib = \"c\", cc = \"c\"}\n\
        func.func @remainder(%a: i32, %b: i32) -> i32 {\n %d = func.call @div(%a, %b) : (i32, i32) -> struct<quot: i32, rem: i32>\n \
        %r = struct.extract %d, rem : struct<quot: i32, rem: i32>\n func.return %r : i32\n}";
    let runtime = Arc::new(Runtime::new());
    let tiering = Tiering::start(runtime.clone(), source, Policy { threshold: 1, level: 0, check: false }).expect("the program starts");
    let vm = Vm::with_runtime(runtime);
    vm.add_source(source).unwrap();
    let id = vm.function_id("remainder").unwrap();
    tiering.request(id);
    assert!(tiering.wait_idle(std::time::Duration::from_secs(60)), "the compile did not finish");
    // native code did not take it: the VM does it, through libffi
    assert!(!crate::tier::is_native(vm.runtime(), id), "{:?}", tiering.outcome(id));
    let why = format!("{:?}", tiering.outcome(id));
    assert!(why.contains("struct by value"), "{why}");
    assert_eq!(vm.call("remainder", &[Value::Int(47), Value::Int(5)]), Ok(Value::Int(2)));
}
