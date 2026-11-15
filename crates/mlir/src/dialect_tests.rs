//! The dialects added from MLIR's list (`index`, `linalg`, `bufferization`, `async`, `tosa`, `shape`, `mpi`, …) through the whole JIT path: each program is lowered
//! to the core dialects, to MLIR, to LLVM and to machine code (`lowers`), and then its native result is the VM's result (`agree`). The programs are the
//! ones the dialects' own tests run in the VM, as functions of no arguments.
//!
//! A dialect with no entry here has no JIT form: `complex` (the JIT has no complex type) and the table dialects whose ops only name an instruction.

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
        ("shard", f32_fn("t_shard", " %t = tensor.splat %f3 : tensor<4xf32>\n %s = \"shard.sharding\"() <{grid = @g, split_axes = []}> : () -> !shard.sharding\n %x = \"shard.shard\"(%t, %s) : (tensor<4xf32>, !shard.sharding) -> tensor<4xf32>\n %y = \"shard.all_reduce\"(%x) <{grid = @g, reduction = #shard<partial sum>}> : (tensor<4xf32>) -> tensor<4xf32>\n %p = \"shard.process_linear_index\"() <{grid = @g}> : () -> index\n %v = tensor.extract %y[%p] : tensor<4xf32>\n func.return %v : f32").replacen("func.func @t_shard", "shard.grid @g(shape = 1)\nfunc.func @t_shard", 1)),
        ("llvm arithmetic", "func.func @t_llvm_arith() -> i32 {\n %a = \"llvm.mlir.constant\"() <{value = 20 : i32}> : () -> i32\n %b = \"llvm.mlir.constant\"() <{value = 6 : i32}> : () -> i32\n %s = \"llvm.add\"(%a, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %m = \"llvm.mul\"(%s, %b) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %d = \"llvm.sdiv\"(%m, %a) : (i32, i32) -> i32\n %lt = \"llvm.icmp\"(%b, %a) <{predicate = 2 : i64}> : (i32, i32) -> i1\n %r = \"llvm.select\"(%lt, %d, %b) : (i1, i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("llvm memory", "func.func @t_llvm_memory() -> i32 {\n %n = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64\n %one = \"llvm.mlir.constant\"() <{value = 1 : i64}> : () -> i64\n %v = \"llvm.mlir.constant\"() <{value = 42 : i32}> : () -> i32\n %p = \"llvm.alloca\"(%n) <{elem_type = i32, alignment = 4 : i64}> : (i64) -> !llvm.ptr\n %q = \"llvm.getelementptr\"(%p, %one) <{elem_type = i32, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr, i64) -> !llvm.ptr\n \"llvm.store\"(%v, %q) : (i32, !llvm.ptr) -> ()\n %x = \"llvm.load\"(%q) : (!llvm.ptr) -> i32\n func.return %x : i32\n}".to_owned()),
        ("llvm branches", "func.func @t_llvm_branch() -> f32 {\n %a = \"llvm.mlir.constant\"() <{value = 9.0 : f32}> : () -> f32\n %t = \"llvm.mlir.constant\"() <{value = true}> : () -> i1\n \"llvm.cond_br\"(%t)[^yes, ^no] <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (i1) -> ()\n^yes:\n %r = \"llvm.intr.sqrt\"(%a) <{fastmathFlags = #llvm.fastmath<none>}> : (f32) -> f32\n \"llvm.br\"()[^done(%r : f32)] : () -> ()\n^no:\n \"llvm.br\"()[^done(%a : f32)] : () -> ()\n^done(%x: f32):\n \"llvm.return\"(%x) : (f32) -> ()\n}".to_owned()),
        ("llvm intrinsics", "func.func @t_llvm_intr() -> i32 {\n %n = \"llvm.mlir.constant\"() <{value = 8 : i64}> : () -> i64\n %four = \"llvm.mlir.constant\"() <{value = 4 : i64}> : () -> i64\n %v = \"llvm.mlir.constant\"() <{value = 7 : i8}> : () -> i8\n %a = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr\n %b = \"llvm.alloca\"(%n) <{elem_type = i8}> : (i64) -> !llvm.ptr\n \"llvm.intr.memset\"(%a, %v, %four) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()\n \"llvm.intr.memcpy\"(%b, %a, %four) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()\n %x = \"llvm.load\"(%b) : (!llvm.ptr) -> i32\n %big = \"llvm.mlir.constant\"() <{value = 5 : i32}> : () -> i32\n %small = \"llvm.mlir.constant\"() <{value = 9 : i32}> : () -> i32\n %m = \"llvm.intr.smax\"(%big, %small) : (i32, i32) -> i32\n %c = \"llvm.intr.ucmp\"(%big, %small) : (i32, i32) -> i32\n %s = \"llvm.add\"(%m, %c) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n %r = \"llvm.add\"(%s, %x) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("llvm aggregates", "func.func @t_llvm_agg() -> i32 {\n %zero = \"llvm.mlir.zero\"() : () -> !llvm.struct<(i32, f32)>\n %a = \"llvm.mlir.constant\"() <{value = 40 : i32}> : () -> i32\n %s = \"llvm.insertvalue\"(%zero, %a) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>, i32) -> !llvm.struct<(i32, f32)>\n %x = \"llvm.extractvalue\"(%s) <{position = array<i64: 0>}> : (!llvm.struct<(i32, f32)>) -> i32\n %arr = \"llvm.mlir.zero\"() : () -> !llvm.array<3 x i32>\n %two = \"llvm.mlir.constant\"() <{value = 2 : i32}> : () -> i32\n %b = \"llvm.insertvalue\"(%arr, %two) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>, i32) -> !llvm.array<3 x i32>\n %y = \"llvm.extractvalue\"(%b) <{position = array<i64: 2>}> : (!llvm.array<3 x i32>) -> i32\n %r = \"llvm.add\"(%x, %y) <{overflowFlags = #llvm.overflow<none>}> : (i32, i32) -> i32\n func.return %r : i32\n}".to_owned()),
        ("mpi", f32_fn("t_mpi", " %send = memref.alloca() : memref<2xf32>\n %recv = memref.alloca() : memref<2xf32>\n memref.store %f2, %send[%c0] : memref<2xf32>\n %rc0 = mpi.init : !mpi.retval\n %comm = mpi.comm_world : !mpi.comm\n %rc1, %size = mpi.comm_size(%comm) : !mpi.retval, i32\n %rc2 = mpi.allreduce(%send, %recv, MPI_SUM, %comm) : memref<2xf32>, memref<2xf32> -> !mpi.retval\n %x = memref.load %recv[%c0] : memref<2xf32>\n func.return %x : f32")),
    ]
    .into_iter()
    .chain(completed())
    .collect()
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

/// The native result of each program is the VM's.
#[test]
fn the_new_dialects_run_natively_as_in_the_vm() {
    use crate::tier::{Policy, Tiering};
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::Vm;
    use std::sync::Arc;
    let only = std::env::var("ONLY").ok();
    let programs: Vec<_> = programs().into_iter().filter(|(_, s)| only.as_deref().is_none_or(|o| o.split(',').any(|n| name_of(s) == n))).collect();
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
    tiering.wait_idle(std::time::Duration::from_secs(120));
    let hook = tiering.clone();
    vm.set_call_hook(move |id| hook.called(id));
    for f in &names {
        assert!(crate::tier::is_native(vm.runtime(), vm.function_id(f).unwrap()), "{f} runs natively");
    }
    for (f, w) in names.iter().zip(&want) {
        let got = vm.call(f, &[]);
        match (&got, w) {
            (Ok(dark_lang_dil::vm::Value::Float(a)), Ok(dark_lang_dil::vm::Value::Float(b))) => assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{f}: {a} against {b}"),
            _ => assert_eq!(&got, w, "{f}"),
        }
    }
}
