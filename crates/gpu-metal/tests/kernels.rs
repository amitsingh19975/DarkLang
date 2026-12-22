//! Kernels through Metal itself. Only the Metal device is installed and each launch names its target, so a pass means this GPU ran the MSL.

#![cfg(target_os = "macos")]

use dark_lang_dil::vm::{Value, Vm, gpu::Device};
use dark_lang_gpu_metal::Metal;

fn available() -> bool {
    let there = Metal::default().target().is_some();
    if !there {
        eprintln!("no Metal GPU here: the kernel tests are skipped");
    }
    there
}

fn run(source: &str) -> Result<Value, String> {
    let vm = Vm::new();
    dark_lang_gpu_metal::install(&vm);
    vm.add_source(source)?;
    vm.call("run", &[])
}

/// A function that makes the buffer `%out` (`bytes` bytes), launches `blocks × threads` with `body`, and returns the i32 at word `at`.
fn kernel(blocks: u32, threads: u32, bytes: u32, body: &str, at: u32) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant {bytes} : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %blocks = arith.constant {blocks} : index
  %threads = arith.constant {threads} : index
  gpu.launch blocks(%blocks, %one, %one) threads(%threads, %one, %one) buffers(%out[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
    %t = gpu.thread_id {{dim = \"x\"}}
{body}
  }} attributes {{target = \"air64-apple-macosx\"}}
  %at = arith.constant {at} : index
  %p = llvm.getelementptr %out[%at] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    )
}

#[test]
fn a_kernel_runs_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %gi = arith.index_cast %g : index to i32
    %k = arith.constant 3 : i32
    %v = arith.muli %gi, %k : i32
    %at = llvm.getelementptr %out[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %v, %at : i32, !llvm.ptr";
    assert_eq!(run(&kernel(8, 8, 256, body, 63)), Ok(Value::Int(189)));
}

/// 64-bit integers, which WGSL has none of: each thread stores g·2^33 + 1 as an i64; the i32 at word 2·37 + 1 is the high half (37·2 = 74).
#[test]
fn sixty_four_bit_integers_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %big = arith.constant 8589934592 : index
    %m = arith.muli %g, %big : index
    %v0 = arith.index_cast %m : index to i64
    %one64 = arith.constant 1 : i64
    %v = arith.addi %v0, %one64 : i64
    %at = llvm.getelementptr %out[%g] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %v, %at : i64, !llvm.ptr";
    assert_eq!(run(&kernel(8, 8, 1024, body, 75)), Ok(Value::Int(74)));
}

/// A loop with a barrier inside it (WGSL's uniformity check refuses that): 8 rounds in which every thread adds its right neighbour's cell (in shared memory)
/// to its own, then they all wait. Thread 0 ends with 8 · 1 + … : the cell values double their neighbours each round.
#[test]
fn a_barrier_inside_a_loop_runs_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %shared = gpu.shared %bytes
    %eight = arith.constant 8 : index
    %mine = llvm.getelementptr %shared[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %t1 = arith.addi %t, %one : index
    %n = arith.remui %t1, %eight : index
    %theirs = llvm.getelementptr %shared[%n] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %one_i = arith.constant 1 : i32
    llvm.store %one_i, %mine : i32, !llvm.ptr
    gpu.barrier
    %rounds = arith.constant 3 : index
    scf.for %r = %zero to %rounds step %one {
      %a = llvm.load %mine : !llvm.ptr -> i32
      %b = llvm.load %theirs : !llvm.ptr -> i32
      gpu.barrier
      %s = arith.addi %a, %b : i32
      llvm.store %s, %mine : i32, !llvm.ptr
      gpu.barrier
    }
    %final = llvm.load %mine : !llvm.ptr -> i32
    %dest = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %final, %dest : i32, !llvm.ptr";
    // every cell starts at 1 and each round every cell becomes its own plus its neighbour's: 1, 2, 4, 8
    assert_eq!(run(&kernel(1, 8, 256, body, 0)), Ok(Value::Int(8)));
}

#[test]
fn atomics_and_a_wide_reduction_run_through_metal() {
    if !available() {
        return;
    }
    // 8 blocks of 128 threads: every thread adds 1 to cell 0; thread t of a block gives t+1 and every thread of the block gets the sum, 128·129/2 = 8256, into cell 1+block
    let body = "
    %one_i = arith.constant 1 : i32
    %old = llvm.atomicrmw add %out, %one_i seq_cst : !llvm.ptr, i32
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    %sum = gpu.all_reduce %v {op = \"add\"} : i32
    %b = gpu.block_id {dim = \"x\"}
    %slot0 = arith.addi %b, %one : index
    %slot = llvm.getelementptr %out[%slot0] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %sum, %slot : i32, !llvm.ptr";
    let source = kernel(8, 128, 256, body, 0);
    assert_eq!(run(&source), Ok(Value::Int(1024)));
    assert_eq!(run(&source.replace("%at = arith.constant 0 : index", "%at = arith.constant 5 : index")), Ok(Value::Int(8256)));
}

/// A shuffle over the real 32-lane simdgroup (WebGPU's adapters can promise only 4): xor 16 swaps the halves, and a subgroup reduce over 32 lanes sums 0..31.
#[test]
fn a_full_simdgroup_shuffles_and_reduces_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %ti = arith.index_cast %t : index to i32
    %thirty_two = arith.constant 32 : index
    %sixteen = arith.constant 16 : index
    %swap = gpu.shuffle %ti, %sixteen, %thirty_two {mode = \"xor\"} : i32
    %sum = gpu.subgroup_reduce %ti, %thirty_two {op = \"add\"} : i32
    %two = arith.constant 2 : index
    %base = arith.muli %t, %two : index
    %pa = llvm.getelementptr %out[%base] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %swap, %pa : i32, !llvm.ptr
    %b1 = arith.addi %base, %one : index
    %pb = llvm.getelementptr %out[%b1] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %sum, %pb : i32, !llvm.ptr";
    // thread 0's partner is 16; thread 0's group sum is 496
    assert_eq!(run(&kernel(1, 32, 256, body, 0)), Ok(Value::Int(16)));
    assert_eq!(run(&kernel(1, 32, 256, body, 1)), Ok(Value::Int(496)));
}

/// simdgroup matrices of any size: a 16×16×16 tile product by one simdgroup. A is all ones, B[t][j] = j+1; C[i][j] = 16·(j+1), so C[0][15] = 256.0.
#[test]
fn matrix_units_of_any_size_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    %sixteen = arith.constant 16 : index
    %n256 = arith.constant 256 : index
    %av = arith.constant 1.0 : f32
    %cell = arith.constant 0 : index
    scf.for %e = %t to %n256 step %threads {
      %col = arith.remui %e, %sixteen : index
      %col1 = arith.addi %col, %one : index
      %colf = arith.index_cast %col1 : index to i32
      %bv = arith.sitofp %colf : i32 to f32
      %pa = llvm.getelementptr %a[%e] : (!llvm.ptr, index) -> !llvm.ptr, f32
      %pb = llvm.getelementptr %b[%e] : (!llvm.ptr, index) -> !llvm.ptr, f32
      llvm.store %av, %pa : f32, !llvm.ptr
      llvm.store %bv, %pb : f32, !llvm.ptr
    }
    gpu.barrier
    gpu.mma %a, %b, %c {m = 16, n = 16, k = 16, units = \"tensor\"}
    scf.for %e2 = %t to %n256 step %threads {
      %pc = llvm.getelementptr %c[%e2] : (!llvm.ptr, index) -> !llvm.ptr, f32
      %cv = llvm.load %pc : !llvm.ptr -> f32
      %po = llvm.getelementptr %out[%e2] : (!llvm.ptr, index) -> !llvm.ptr, f32
      llvm.store %cv, %po : f32, !llvm.ptr
    }";
    assert_eq!(run(&kernel(1, 32, 1024, body, 15)), Ok(Value::Int(256.0f32.to_bits() as i64)));
}

#[test]
fn half_and_brain_floats_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %pi = arith.constant 3.14159265 : f32
    %h = arith.truncf %pi : f32 to bf16
    %d = arith.addf %h, %h : bf16
    %at = llvm.getelementptr %out[%g] : (!llvm.ptr, index) -> !llvm.ptr, bf16
    llvm.store %d, %at : bf16, !llvm.ptr
    %x = arith.constant 1.5 : f16
    %y = arith.addf %x, %x : f16
    %q0 = arith.constant 64 : index
    %q = arith.addi %g, %q0 : index
    %pq = llvm.getelementptr %out[%q] : (!llvm.ptr, index) -> !llvm.ptr, f16
    llvm.store %y, %pq : f16, !llvm.ptr";
    // 6.28125 = 0x40C9 for two threads in word 0; 3.0 = 0x4200 for the f16s from half-word 64 (word 32)
    assert_eq!(run(&kernel(1, 8, 256, body, 0)), Ok(Value::Int(0x40C9_40C9)));
    assert_eq!(run(&kernel(1, 8, 256, body, 32)), Ok(Value::Int(0x4200_4200)));
}

/// A kernel of one thread on `bytes` of buffer, returning word `at`.
fn solo(bytes: u32, body: &str, at: u32) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant {bytes} : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%out[%bytes]) {{
{body}
  }} attributes {{target = \"air64-apple-macosx\"}}
  %at = arith.constant {at} : index
  %p = llvm.getelementptr %out[%at] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    )
}

/// float4 arithmetic: [1,2,3,4] * [1,2,3,4] + 1 stored with one vector store: lane 3 is 17.0.
#[test]
fn vectors_of_four_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %a0 = arith.constant 1.0 : f32
    %v = vector.splat %a0 : vector<4xf32>
    %two = arith.constant 2.0 : f32
    %three = arith.constant 3.0 : f32
    %four = arith.constant 4.0 : f32
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %v1 = vector.insertelement %two, %v[%i1] : vector<4xf32>
    %v2 = vector.insertelement %three, %v1[%i2] : vector<4xf32>
    %v3 = vector.insertelement %four, %v2[%i3] : vector<4xf32>
    %sq = arith.mulf %v3, %v3 : vector<4xf32>
    %plus = arith.addf %sq, %v : vector<4xf32>
    llvm.store %plus, %out : vector<4xf32>, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 3)), Ok(Value::Int(17.0f32.to_bits() as i64)));
}

/// 8 lanes through the legalizer (two float4s): a load, a multiply, a store and a reduction. Every lane of the input is 2.0, so the sum of squares is 32.
#[test]
fn wide_vectors_are_cut_and_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %c = arith.constant 2.0 : f32
    %v0 = vector.splat %c : vector<8xf32>
    llvm.store %v0, %out : vector<8xf32>, !llvm.ptr
    %v = llvm.load %out : !llvm.ptr -> vector<8xf32>
    %w = arith.mulf %v, %v : vector<8xf32>
    %s = vector.reduction add, %w : vector<8xf32> into f32
    %eight = arith.constant 8 : index
    %dest = llvm.getelementptr %out[%eight] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %s, %dest : f32, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 8)), Ok(Value::Int(32.0f32.to_bits() as i64)));
}

/// Integer vectors with a compare and a select: lanes [5, 1, 7, 3] against 4: the larger of each lane and 4 is [5, 4, 7, 4], summed 20.
#[test]
fn integer_vectors_compare_and_select_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %five = arith.constant 5 : i32
    %base = vector.splat %five : vector<4xi32>
    %one = arith.constant 1 : i32
    %seven = arith.constant 7 : i32
    %three = arith.constant 3 : i32
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %a = vector.insertelement %one, %base[%i1] : vector<4xi32>
    %b = vector.insertelement %seven, %a[%i2] : vector<4xi32>
    %v = vector.insertelement %three, %b[%i3] : vector<4xi32>
    %four = arith.constant 4 : i32
    %fours = vector.splat %four : vector<4xi32>
    %bigger = arith.cmpi sgt, %v, %fours : vector<4xi32>
    %pick = arith.select %bigger, %v, %fours : vector<4xi32>
    %sum = vector.reduction add, %pick : vector<4xi32> into i32
    llvm.store %sum, %out : i32, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 0)), Ok(Value::Int(20)));
}

/// A 6-lane vector carried around a loop (pieces of 4 and 2): 0.5 doubled 3 times, six lanes: 24.0.
#[test]
fn a_wide_vector_carried_around_a_loop_runs_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %three = arith.constant 3 : index
    %half = arith.constant 0.5 : f32
    %start = vector.splat %half : vector<6xf32>
    cf.br ^head(%zero, %start : index, vector<6xf32>)
  ^head(%i: index, %acc: vector<6xf32>):
    %go = arith.cmpi ult, %i, %three : index
    cf.cond_br %go, ^body, ^done
  ^body:
    %next = arith.addf %acc, %acc : vector<6xf32>
    %i1 = arith.addi %i, %one : index
    cf.br ^head(%i1, %next : index, vector<6xf32>)
  ^done:
    %sum = vector.reduction add, %acc : vector<6xf32> into f32
    llvm.store %sum, %out : f32, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 0)), Ok(Value::Int(24.0f32.to_bits() as i64)));
}

/// Constants, shuffle, shape cast, bitcast and mask: [1,10,4,40] kept for the first two lanes: 1 + 10 = 11.0.
#[test]
fn vector_constants_shuffles_and_masks_run_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %k = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
    %k2 = arith.constant dense<[10.0, 20.0, 30.0, 40.0]> : vector<4xf32>
    %sh = vector.shuffle %k, %k2 [0, 4, 3, 7] : vector<4xf32>, vector<4xf32>
    %sc = vector.shape_cast %sh : vector<4xf32> to vector<4xf32>
    %bits = vector.bitcast %sc : vector<4xf32> to vector<4xi32>
    %back = vector.bitcast %bits : vector<4xi32> to vector<4xf32>
    %two = arith.constant 2 : index
    %mask = vector.create_mask %two : vector<4xi1>
    %z = arith.constant 0.0 : f32
    %zero = vector.splat %z : vector<4xf32>
    %sel = arith.select %mask, %back, %zero : vector<4xf32>
    %sum = vector.reduction add, %sel : vector<4xf32> into f32
    llvm.store %sum, %out : f32, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 0)), Ok(Value::Int(11.0f32.to_bits() as i64)));
}

/// `{align = 16}` says a vector is aligned: Metal then loads it as a `float4`, not a packed one.
#[test]
fn an_aligned_vector_is_loaded_whole_through_metal() {
    if !available() {
        return;
    }
    let body = "
    %k = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
    llvm.store %k, %out {alignment = 16 : i64} : vector<4xf32>, !llvm.ptr
    %v = llvm.load %out {alignment = 16 : i64} : !llvm.ptr -> vector<4xf32>
    %s = vector.reduction add, %v : vector<4xf32> into f32
    %four = arith.constant 4 : index
    %dest = llvm.getelementptr %out[%four] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %s, %dest : f32, !llvm.ptr";
    assert_eq!(run(&solo(64, body, 4)), Ok(Value::Int(10.0f32.to_bits() as i64)));
}

/// An array of structs read a whole element at a time, through stack slots: each field sits where the host put it (0, 16 and 24, 32 bytes each). Element 3 is
/// filled by the host, read as a struct, copied through `llvm.alloca` and summed: 1 + 2 + 3 + 4 (the vector) + 5 + 6 = 21.
#[test]
fn structs_and_stack_slots_run_through_metal() {
    if !available() {
        return;
    }
    let source = "
func.func @run() -> i32 {
  %bytes = arith.constant 160 : index
  %in = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %outBytes = arith.constant 4 : index
  %out = llvm.alloca %outBytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %three = arith.constant 3 : index
  %e = llvm.getelementptr %in[%three] : (!llvm.ptr, index) -> !llvm.ptr, !llvm.struct<(vector<4xf32>, i32, f32)>
  %v = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  llvm.store %v, %e : vector<4xf32>, !llvm.ptr
  %o16 = arith.constant 16 : index
  %p16 = llvm.getelementptr %e[%o16] : (!llvm.ptr, index) -> !llvm.ptr, i8
  %five = arith.constant 5 : i32
  llvm.store %five, %p16 : i32, !llvm.ptr
  %o20 = arith.constant 20 : index
  %p20 = llvm.getelementptr %e[%o20] : (!llvm.ptr, index) -> !llvm.ptr, i8
  %six = arith.constant 6.0 : f32
  llvm.store %six, %p20 : f32, !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%in[%bytes], %out[%outBytes]) {
    %src = llvm.getelementptr %in[%three] : (!llvm.ptr, index) -> !llvm.ptr, !llvm.struct<(vector<4xf32>, i32, f32)>
    %s = llvm.load %src : !llvm.ptr -> !llvm.struct<(vector<4xf32>, i32, f32)>
    %c = arith.constant 1 : i32
    %slot = llvm.alloca %c x !llvm.struct<(vector<4xf32>, i32, f32)> : (i32) -> !llvm.ptr
    llvm.store %s, %slot : !llvm.struct<(vector<4xf32>, i32, f32)>, !llvm.ptr
    %back = llvm.load %slot : !llvm.ptr -> !llvm.struct<(vector<4xf32>, i32, f32)>
    %a = llvm.extractvalue %back[0] : !llvm.struct<(vector<4xf32>, i32, f32)>
    %b = llvm.extractvalue %back[1] : !llvm.struct<(vector<4xf32>, i32, f32)>
    %f = llvm.extractvalue %back[2] : !llvm.struct<(vector<4xf32>, i32, f32)>
    %sum = vector.reduction <add>, %a : vector<4xf32> into f32
    %bf = arith.sitofp %b : i32 to f32
    %t0 = arith.addf %sum, %bf : f32
    %t1 = arith.addf %t0, %f : f32
    %r = arith.fptosi %t1 : f32 to i32
    llvm.store %r, %out : i32, !llvm.ptr
  } attributes {target = \"air64-apple-macosx\"}
  %res = llvm.load %out : !llvm.ptr -> i32
  func.return %res : i32
}";
    assert_eq!(run(source), Ok(Value::Int(21)));
}
