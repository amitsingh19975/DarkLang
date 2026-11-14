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
  %out = ptr.alloca %bytes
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
  %p = ptr.offset %out, %at : i32
  %r = ptr.load %p : i32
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
    %at = ptr.offset %out, %g : i32
    ptr.store %v, %at : i32";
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
    %at = ptr.offset %out, %g : i64
    ptr.store %v, %at : i64";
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
    %mine = ptr.offset %shared, %t : i32
    %t1 = arith.addi %t, %one : index
    %n = arith.remui %t1, %eight : index
    %theirs = ptr.offset %shared, %n : i32
    %one_i = arith.constant 1 : i32
    ptr.store %one_i, %mine : i32
    gpu.barrier
    %rounds = arith.constant 3 : index
    scf.for %r = %zero to %rounds step %one {
      %a = ptr.load %mine : i32
      %b = ptr.load %theirs : i32
      gpu.barrier
      %s = arith.addi %a, %b : i32
      ptr.store %s, %mine : i32
      gpu.barrier
    }
    %final = ptr.load %mine : i32
    %dest = ptr.offset %out, %t : i32
    ptr.store %final, %dest : i32";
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
    %old = ptr.atomic_rmw %one_i, %out {kind = \"addi\"} : i32
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    %sum = gpu.all_reduce %v {op = \"add\"} : i32
    %b = gpu.block_id {dim = \"x\"}
    %slot0 = arith.addi %b, %one : index
    %slot = ptr.offset %out, %slot0 : i32
    ptr.store %sum, %slot : i32";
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
    %pa = ptr.offset %out, %base : i32
    ptr.store %swap, %pa : i32
    %b1 = arith.addi %base, %one : index
    %pb = ptr.offset %out, %b1 : i32
    ptr.store %sum, %pb : i32";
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
      %pa = ptr.offset %a, %e : f32
      %pb = ptr.offset %b, %e : f32
      ptr.store %av, %pa : f32
      ptr.store %bv, %pb : f32
    }
    gpu.barrier
    gpu.mma %a, %b, %c {m = 16, n = 16, k = 16, units = \"tensor\"}
    scf.for %e2 = %t to %n256 step %threads {
      %pc = ptr.offset %c, %e2 : f32
      %cv = ptr.load %pc : f32
      %po = ptr.offset %out, %e2 : f32
      ptr.store %cv, %po : f32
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
    %at = ptr.offset %out, %g : bf16
    ptr.store %d, %at : bf16
    %x = arith.constant 1.5 : f16
    %y = arith.addf %x, %x : f16
    %q0 = arith.constant 64 : index
    %q = arith.addi %g, %q0 : index
    %pq = ptr.offset %out, %q : f16
    ptr.store %y, %pq : f16";
    // 6.28125 = 0x40C9 for two threads in word 0; 3.0 = 0x4200 for the f16s from half-word 64 (word 32)
    assert_eq!(run(&kernel(1, 8, 256, body, 0)), Ok(Value::Int(0x40C9_40C9)));
    assert_eq!(run(&kernel(1, 8, 256, body, 32)), Ok(Value::Int(0x4200_4200)));
}
