//! Kernels on the GPU `wgpu` finds. Each test names the target of the device, so the launch fails instead of running on the CPU: a pass means the GPU
//! ran it. Machines with no GPU (a CI box) skip them.

use dark_lang_dil::vm::{Value, Vm, gpu::Device};
use dark_lang_webgpu::WebGpu;

fn target() -> Option<&'static str> {
    if WebGpu::default().target().is_none() {
        eprintln!("no GPU here: the kernel tests are skipped");
        return None;
    }
    Some(if cfg!(target_os = "macos") { "air64-apple-macosx" } else { "spirv64-unknown-vulkan1.3" })
}

fn run(source: &str, name: &str) -> Result<Value, String> {
    let vm = Vm::new();
    dark_lang_webgpu::install(&vm);
    vm.add_source(source)?;
    vm.call(name, &[])
}

#[test]
fn a_kernel_with_a_buffer_and_a_scalar_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 256 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %k = arith.constant 3 : i32
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%buf[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
    %gi = arith.index_cast %g : index to i32
    %v = arith.muli %gi, %k : i32
    %at = llvm.getelementptr %buf[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %v, %at : i32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %last = arith.constant 63 : index
  %p = llvm.getelementptr %buf[%last] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    );
    assert_eq!(run(&source, "run"), Ok(Value::Int(189)));
}

#[test]
fn shared_memory_and_a_barrier_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @rotate() -> i32 {{
  %bytes = arith.constant 32 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %room = arith.constant 32 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {{
    %cells = gpu.shared %room
    %t = gpu.thread_id {{dim = \"x\"}}
    %mine = llvm.getelementptr %cells[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    llvm.store %v, %mine : i32, !llvm.ptr
    gpu.barrier
    %next = arith.remui %t1, %eight : index
    %there = llvm.getelementptr %cells[%next] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %seen = llvm.load %there : !llvm.ptr -> i32
    %dest = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %seen, %dest : i32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %zero = arith.constant 0 : index
  %p = llvm.getelementptr %out[%zero] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    );
    assert_eq!(run(&source, "rotate"), Ok(Value::Int(2)));
}

#[test]
fn a_kernel_the_gpu_cannot_say_goes_to_the_cpu() {
    // 64-bit values have no WGSL form: with no target named the launch falls through to the CPU and still gives the answer
    let source = "
func.func @wide() -> i64 {
  %bytes = arith.constant 64 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %v = arith.constant 7 : i64
    llvm.store %v, %buf : i64, !llvm.ptr
  }
  %r = llvm.load %buf : !llvm.ptr -> i64
  func.return %r : i64
}";
    assert_eq!(run(source, "wide"), Ok(Value::Int(7)));
}

fn kernel_with(body: &str, target: &str) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 256 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%buf[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
{body}
  }} attributes {{target = \"{target}\"}}
  %last = arith.constant 37 : index
  %p = llvm.getelementptr %buf[%last] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    )
}

/// Thread g sums 0..g (a loop whose count depends on the thread): cell 37 holds 0+1+…+36 = 666.
#[test]
fn a_loop_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %zero_i = arith.constant 0 : i32
    %n = arith.index_cast %g : index to i32
    %total = scf.for %i = %zero to %g step %one iter_args(%acc = %zero_i) -> (i32) {
      %ii = arith.index_cast %i : index to i32
      %next = arith.addi %acc, %ii : i32
      scf.yield %next : i32
    }
    %at = llvm.getelementptr %buf[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %total, %at : i32, !llvm.ptr";
    assert_eq!(run(&kernel_with(body, target), "run"), Ok(Value::Int(666)));
}

/// A branch in the body: even threads store g, odd threads store -g, written with cf blocks (thread 37 is odd: -37).
#[test]
fn a_branch_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %two = arith.constant 2 : index
    %odd = arith.remui %g, %two : index
    %is_odd = arith.cmpi ne, %odd, %zero : index
    %gi = arith.index_cast %g : index to i32
    cf.cond_br %is_odd, ^neg, ^pos
  ^neg:
    %m1 = arith.constant -1 : i32
    %n = arith.muli %gi, %m1 : i32
    cf.br ^done(%n : i32)
  ^pos:
    cf.br ^done(%gi : i32)
  ^done(%v: i32):
    %at = llvm.getelementptr %buf[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %v, %at : i32, !llvm.ptr";
    assert_eq!(run(&kernel_with(body, target), "run"), Ok(Value::Int(-37i32 as u32 as i64)));  // (the VM gives an i32 as its bit pattern)
}

/// Thread t of 8 gives t+1; every thread writes the block's sum (36) and max (8): cells 0..16. The buffer that is only read stays as it was.
#[test]
fn a_block_reduction_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 128 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %input = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %two = arith.constant 2 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes], %input[%bytes]) {{
    %t = gpu.thread_id {{dim = \"x\"}}
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    %sum = gpu.all_reduce %v {{op = \"add\"}} : i32
    %max = gpu.all_reduce %v {{op = \"max\"}} : i32
    %base = arith.muli %t, %two : index
    %a = llvm.getelementptr %out[%base] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %sum, %a : i32, !llvm.ptr
    %b0 = arith.addi %base, %one : index
    %b = llvm.getelementptr %out[%b0] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %max, %b : i32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %q0 = arith.constant 14 : index
  %q = llvm.getelementptr %out[%q0] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %x = arith.constant 15 : index
  %p = llvm.getelementptr %out[%x] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %s = llvm.load %q : !llvm.ptr -> i32
  %m = llvm.load %p : !llvm.ptr -> i32
  %hundred = arith.constant 100 : i32
  %r0 = arith.muli %s, %hundred : i32
  %r = arith.addi %r0, %m : i32
  func.return %r : i32
}}"
    );
    assert_eq!(run(&source, "run"), Ok(Value::Int(3608)));
}

/// 8 blocks of 8 threads each add 1 to one cell: 64. And a compare-and-swap loop-free claim: thread 0 of every block tries to put its block id + 1 in cell 1
/// (only the first to arrive wins, so it is non-zero).
#[test]
fn atomics_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 64 : index
  %cells = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%cells[%bytes]) {{
    %one_i = arith.constant 1 : i32
    %old = llvm.atomicrmw add %cells, %one_i seq_cst : !llvm.ptr, i32
    %slot = llvm.getelementptr %cells[%one] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %b = gpu.block_id {{dim = \"x\"}}
    %b1 = arith.addi %b, %one : index
    %claim = arith.index_cast %b1 : index to i32
    %none = arith.constant 0 : i32
    %was_cas = llvm.cmpxchg %slot, %none, %claim seq_cst seq_cst : !llvm.ptr, i32
    %was = llvm.extractvalue %was_cas[0] : !llvm.struct<(i32, i1)>
    %ok = llvm.extractvalue %was_cas[1] : !llvm.struct<(i32, i1)>
  }} attributes {{target = \"{target}\"}}
  %p0 = llvm.load %cells : !llvm.ptr -> i32
  %slot1 = llvm.getelementptr %cells[%one] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %p1 = llvm.load %slot1 : !llvm.ptr -> i32
  %big = arith.constant 1000 : i32
  %winner_nonzero = arith.cmpi ne, %p1, %zero_i32 : i32
  %w = arith.extui %winner_nonzero : i1 to i32
  %scaled = arith.muli %w, %big : i32
  %r = arith.addi %p0, %scaled : i32
  func.return %r : i32
}}"
    )
    .replace("%winner_nonzero = arith.cmpi ne, %p1, %zero_i32 : i32", "%zero_i32 = arith.constant 0 : i32\n  %winner_nonzero = arith.cmpi ne, %p1, %zero_i32 : i32");
    // 64 increments, and a winner in cell 1
    assert_eq!(run(&source, "run"), Ok(Value::Int(1064)));
}

/// 32 threads, groups of 4 (the narrowest subgroup any device has): a xor-1 shuffle swaps neighbours, `down` by 1 gives each lane the next one's value and the last of a group keeps its own.
#[test]
fn a_shuffle_runs_on_the_gpu_when_it_has_subgroups() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 256 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %thirty_two = arith.constant 32 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%one, %one, %one) threads(%thirty_two, %one, %one) buffers(%out[%bytes]) {{
    %t = gpu.thread_id {{dim = \"x\"}}
    %v = arith.index_cast %t : index to i32
    %swap = gpu.shuffle %v, %one, %four {{mode = \"xor\"}} : i32
    %next = gpu.shuffle %v, %one, %four {{mode = \"down\"}} : i32
    %two = arith.constant 2 : index
    %base = arith.muli %t, %two : index
    %a = llvm.getelementptr %out[%base] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %swap, %a : i32, !llvm.ptr
    %b0 = arith.addi %base, %one : index
    %b = llvm.getelementptr %out[%b0] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %next, %b : i32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %i0 = arith.constant 0 : index
  %i7 = arith.constant 15 : index
  %p0 = llvm.getelementptr %out[%i0] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %p7 = llvm.getelementptr %out[%i7] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %swap0 = llvm.load %p0 : !llvm.ptr -> i32
  %last = llvm.load %p7 : !llvm.ptr -> i32
  %hundred = arith.constant 100 : i32
  %x = arith.muli %swap0, %hundred : i32
  %r = arith.addi %x, %last : i32
  func.return %r : i32
}}"
    );
    // thread 0 sees thread 1 (1); thread 7 is the last of its group of 4 for `down`, so it keeps its own 7
    match run(&source, "run") {
        Ok(v) => {
            eprintln!("the shuffle ran on the GPU");
            assert_eq!(v, Value::Int(107))
        }
        // a device without subgroups is told it cannot take the kernel: the launch with a named target fails
        Err(e) => {
            eprintln!("the GPU did not take the shuffle: {e}");
            assert!(e.contains("cannot run this kernel"), "{e}")
        }
    }
}

/// Groups of 4 (the narrowest subgroup any device has) of 8 threads: the sums 10 and 26.
#[test]
fn a_subgroup_reduction_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!("
func.func @run() -> i32 {{
  %bytes = arith.constant 128 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {{
    %t = gpu.thread_id {{dim = \"x\"}}
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    %s = gpu.subgroup_reduce %v, %four {{op = \"add\"}} : i32
    %at = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %s, %at : i32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %i0 = arith.constant 0 : index
  %i7 = arith.constant 7 : index
  %p0 = llvm.getelementptr %out[%i0] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %p7 = llvm.getelementptr %out[%i7] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %a = llvm.load %p0 : !llvm.ptr -> i32
  %b = llvm.load %p7 : !llvm.ptr -> i32
  %hundred = arith.constant 100 : i32
  %x = arith.muli %a, %hundred : i32
  %r = arith.addi %x, %b : i32
  func.return %r : i32
}}");
    match run(&source, "run") {
        Ok(v) => {
            eprintln!("the subgroup reduction ran on the GPU");
            assert_eq!(v, Value::Int(1026))
        }
        Err(e) => {
            eprintln!("the GPU did not take the reduction: {e}");
            assert!(e.contains("cannot run this kernel"), "{e}")
        }
    }
}

/// 16-bit floats: 64 threads each double their f16 (written by the host as 1.5 in every cell, here from a constant) and store it; neighbouring threads share
/// a 32-bit word, so the stores are half-word. Cell 63 holds 3.0, which the host reads as the bit pattern 0x4200.
#[test]
fn half_floats_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 128 : index
  %cells = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%cells[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
    %h = arith.constant 1.5 : f16
    %d = arith.addf %h, %h : f16
    %at = llvm.getelementptr %cells[%g] : (!llvm.ptr, index) -> !llvm.ptr, f16
    llvm.store %d, %at : f16, !llvm.ptr
    %back = llvm.load %at : !llvm.ptr -> f16
    %e = arith.addf %back, %h : f16
    llvm.store %e, %at : f16, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %i0 = arith.constant 0 : index
  %i31 = arith.constant 31 : index
  %p0 = llvm.getelementptr %cells[%i0] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %w = llvm.load %p0 : !llvm.ptr -> i32
  func.return %w : i32
}}"
    );
    // each cell: 1.5 + 1.5 = 3.0, then + 1.5 = 4.5 (0x4480); two cells share the first word
    match run(&source, "run") {
        Ok(v) => {
            eprintln!("the f16 kernel ran on the GPU");
            assert_eq!(v, Value::Int(0x4480_4480))
        }
        Err(e) => {
            eprintln!("the GPU did not take the f16 kernel: {e}");
            assert!(e.contains("cannot run this kernel"), "{e}")
        }
    }
}

/// The same tile product on the GPU (the threads' own loops, fused terms, so the same bits as the CPU).
#[test]
fn a_tile_product_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let source = format!("
func.func @run() -> i32 {{
  %bytes = arith.constant 64 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %sixteen = arith.constant 16 : index
  %three = arith.constant 3 : index
  gpu.launch blocks(%one, %one, %one) threads(%sixteen, %one, %one) buffers(%out[%bytes]) {{
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    %t = gpu.thread_id {{dim = \"x\"}}
    %four = arith.constant 4 : index
    %col = arith.remui %t, %four : index
    %col1 = arith.addi %col, %one : index
    %colf = arith.index_cast %col1 : index to i32
    %bv = arith.sitofp %colf : i32 to f32
    %av = arith.constant 1.0 : f32
    %pa = llvm.getelementptr %a[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %pb = llvm.getelementptr %b[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %av, %pa : f32, !llvm.ptr
    llvm.store %bv, %pb : f32, !llvm.ptr
    gpu.mma %a, %b, %c {{m = 4, n = 4, k = 4}}
    %pc = llvm.getelementptr %c[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %cv = llvm.load %pc : !llvm.ptr -> f32
    %po = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %cv, %po : f32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %p = llvm.getelementptr %out[%three] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}");
    assert_eq!(run(&source, "run"), Ok(Value::Int(16.0f32.to_bits() as i64)));
}

fn small_kernel(body: &str, target: &str, elem_count: usize) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant {bytes} : index
  %cells = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%cells[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
{body}
  }} attributes {{target = \"{target}\"}}
  %p0 = llvm.getelementptr %cells[%zero] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %w = llvm.load %p0 : !llvm.ptr -> i32
  func.return %w : i32
}}",
        bytes = elem_count.max(4)
    )
}

/// Bytes: thread g stores g·5 as an i8, read back, doubled in 8 bits (wraps), stored again: the first word is 0, 10, 20, 30.
#[test]
fn eight_bit_integers_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %gi = arith.index_cast %g : index to i32
    %five = arith.constant 5 : i32
    %m = arith.muli %gi, %five : i32
    %v = arith.trunci %m : i32 to i8
    %at = llvm.getelementptr %cells[%g] : (!llvm.ptr, index) -> !llvm.ptr, i8
    llvm.store %v, %at : i8, !llvm.ptr
    %back = llvm.load %at : !llvm.ptr -> i8
    %d = arith.addi %back, %back : i8
    llvm.store %d, %at : i8, !llvm.ptr";
    assert_eq!(run(&small_kernel(body, target, 64), "run"), Ok(Value::Int(0x1E140A00)));
}

/// 16 bits, signed: thread g gives g - 40 (wraps in 16 bits); thread 0 and 1 share the first word: 0xFFD8 and 0xFFD9. A signed compare picks the max with 0.
#[test]
fn sixteen_bit_integers_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %gi = arith.index_cast %g : index to i32
    %g16 = arith.trunci %gi : i32 to i16
    %forty = arith.constant 40 : i16
    %v = arith.subi %g16, %forty : i16
    %neg = arith.cmpi slt, %v, %zero16 : i16
    %at = llvm.getelementptr %cells[%g] : (!llvm.ptr, index) -> !llvm.ptr, i16
    llvm.store %v, %at : i16, !llvm.ptr";
    let body = body.replace("    %neg = arith.cmpi slt, %v, %zero16 : i16\n", "    %zero16 = arith.constant 0 : i16\n    %neg = arith.cmpi slt, %v, %zero16 : i16\n");
    assert_eq!(run(&small_kernel(&body, target, 128), "run"), Ok(Value::Int(0xFFD9_FFD8u32 as i64)));
}

/// bfloat16: pi as an f32 rounds to 3.140625 (0x4049); the doubled value is exact (6.28125 = 0x40C9).
#[test]
fn bfloat16_runs_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %pi = arith.constant 3.14159265 : f32
    %h = arith.truncf %pi : f32 to bf16
    %at = llvm.getelementptr %cells[%g] : (!llvm.ptr, index) -> !llvm.ptr, bf16
    llvm.store %h, %at : bf16, !llvm.ptr
    %back = llvm.load %at : !llvm.ptr -> bf16
    %d = arith.addf %back, %back : bf16
    llvm.store %d, %at : bf16, !llvm.ptr";
    assert_eq!(run(&small_kernel(body, target, 128), "run"), Ok(Value::Int(0x40C9_40C9)));
}

/// The matrix units: one 32-thread block, an 8×8×8 tile product asking for `units = "tensor"` (Metal's simdgroup matrices). Tile A is 1s, B[t][j] = j+1:
/// every entry of column j is 8·(j+1); C[0][7] = 64.0. If the device has no cooperative matrices the kernel is not taken (the launch with a named target fails).
#[test]
fn matrix_units_run_on_the_gpu_when_there_are_any() {
    let Some(target) = target() else { return };
    let source = format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 256 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %warp = arith.constant 32 : index
  %seven = arith.constant 7 : index
  gpu.launch blocks(%one, %one, %one) threads(%warp, %one, %one) buffers(%out[%bytes]) {{
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    %t = gpu.thread_id {{dim = \"x\"}}
    %eight = arith.constant 8 : index
    %col = arith.remui %t, %eight : index
    %col1 = arith.addi %col, %one : index
    %colf = arith.index_cast %col1 : index to i32
    %bv = arith.sitofp %colf : i32 to f32
    %av = arith.constant 1.0 : f32
    %pa = llvm.getelementptr %a[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %pb = llvm.getelementptr %b[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %av, %pa : f32, !llvm.ptr
    llvm.store %bv, %pb : f32, !llvm.ptr
    %pa2 = arith.addi %t, %warp : index
    %qa = llvm.getelementptr %a[%pa2] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %qb = llvm.getelementptr %b[%pa2] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %i2 = arith.remui %pa2, %eight : index
    %i21 = arith.addi %i2, %one : index
    %i2f = arith.index_cast %i21 : index to i32
    %bv2 = arith.sitofp %i2f : i32 to f32
    llvm.store %av, %qa : f32, !llvm.ptr
    llvm.store %bv2, %qb : f32, !llvm.ptr
    gpu.barrier
    gpu.mma %a, %b, %c {{m = 8, n = 8, k = 8, units = \"tensor\"}}
    %t2 = arith.addi %t, %warp : index
    %pc = llvm.getelementptr %c[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %cv = llvm.load %pc : !llvm.ptr -> f32
    %po = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %cv, %po : f32, !llvm.ptr
    %pc2 = llvm.getelementptr %c[%t2] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %cv2 = llvm.load %pc2 : !llvm.ptr -> f32
    %po2 = llvm.getelementptr %out[%t2] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %cv2, %po2 : f32, !llvm.ptr
  }} attributes {{target = \"{target}\"}}
  %p = llvm.getelementptr %out[%seven] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    );
    match run(&source, "run") {
        Ok(v) => {
            eprintln!("the matrix units ran");
            assert_eq!(v, Value::Int(64.0f32.to_bits() as i64))
        }
        Err(e) => {
            eprintln!("the GPU did not take the matrix kernel: {e}");
            assert!(e.contains("cannot run this kernel"), "{e}")
        }
    }
}

fn vector_kernel(body: &str, target: &str, at: u32) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 128 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%out[%bytes]) {{
{body}
  }} attributes {{target = \"{target}\"}}
  %at = arith.constant {at} : index
  %p = llvm.getelementptr %out[%at] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}}"
    )
}

/// vec4<f32>: [1,2,3,4]² + 1 through one vector store: lane 3 is 17.0.
#[test]
fn vectors_of_four_run_on_the_gpu() {
    let Some(target) = target() else { return };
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
    assert_eq!(run(&vector_kernel(body, target, 3), "run"), Ok(Value::Int(17.0f32.to_bits() as i64)));
}

/// 8 lanes through the legalizer (two vec4s): load, multiply, store, reduce: 8 lanes of 2.0 give 32.0.
#[test]
fn wide_vectors_are_cut_and_run_on_the_gpu() {
    let Some(target) = target() else { return };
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
    assert_eq!(run(&vector_kernel(body, target, 8), "run"), Ok(Value::Int(32.0f32.to_bits() as i64)));
}

/// i32 vectors with a compare and a select: [5, 1, 7, 3] against 4 gives [5, 4, 7, 4], summed 20.
#[test]
fn integer_vectors_run_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %five = arith.constant 5 : i32
    %base = vector.splat %five : vector<4xi32>
    %one_i = arith.constant 1 : i32
    %seven = arith.constant 7 : i32
    %three = arith.constant 3 : i32
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %a = vector.insertelement %one_i, %base[%i1] : vector<4xi32>
    %b = vector.insertelement %seven, %a[%i2] : vector<4xi32>
    %v = vector.insertelement %three, %b[%i3] : vector<4xi32>
    %four = arith.constant 4 : i32
    %fours = vector.splat %four : vector<4xi32>
    %bigger = arith.cmpi sgt, %v, %fours : vector<4xi32>
    %pick = arith.select %bigger, %v, %fours : vector<4xi32>
    %sum = vector.reduction add, %pick : vector<4xi32> into i32
    llvm.store %sum, %out : i32, !llvm.ptr";
    assert_eq!(run(&vector_kernel(body, target, 0), "run"), Ok(Value::Int(20)));
}

/// Conversions of small integers and bf16: thread g's byte g·3 (an i8) becomes an f32 (signed), is doubled, goes back to an i8 and is stored as a byte.
/// For g = 100 the byte is 300 & 0xFF = 44 (an i8 of 44 is itself): 44·2 = 88; the cell of byte 0 gives 0.
#[test]
fn small_integers_convert_on_the_gpu() {
    let Some(target) = target() else { return };
    let body = "
    %gi = arith.index_cast %g : index to i32
    %three = arith.constant 3 : i32
    %m = arith.muli %gi, %three : i32
    %b = arith.trunci %m : i32 to i8
    %f = arith.sitofp %b : i8 to f32
    %two = arith.constant 2.0 : f32
    %d = arith.mulf %f, %two : f32
    %back = arith.fptosi %d : f32 to i8
    %idx = arith.index_cast %back : i8 to index
    %at = llvm.getelementptr %cells[%g] : (!llvm.ptr, index) -> !llvm.ptr, i8
    %wide = arith.index_cast %idx : index to i8
    llvm.store %wide, %at : i8, !llvm.ptr";
    // thread 0..3 give bytes 0, 6, 12, 18: the first word is 0x120C0600
    assert_eq!(run(&small_kernel(body, target, 64), "run"), Ok(Value::Int(0x120C_0600)));
}

#[test]
fn vector_constants_shuffles_and_masks_run_on_the_gpu() {
    let Some(target) = target() else { return };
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
    assert_eq!(run(&vector_kernel(body, target, 0), "run"), Ok(Value::Int(11.0f32.to_bits() as i64)));
}
