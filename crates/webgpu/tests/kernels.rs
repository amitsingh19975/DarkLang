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
  %buf = ptr.alloca %bytes
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %k = arith.constant 3 : i32
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%buf[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
    %gi = arith.index_cast %g : index to i32
    %v = arith.muli %gi, %k : i32
    %at = ptr.offset %buf, %g : i32
    ptr.store %v, %at : i32
  }} attributes {{target = \"{target}\"}}
  %last = arith.constant 63 : index
  %p = ptr.offset %buf, %last : i32
  %r = ptr.load %p : i32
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
  %out = ptr.alloca %bytes
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %room = arith.constant 32 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {{
    %cells = gpu.shared %room
    %t = gpu.thread_id {{dim = \"x\"}}
    %mine = ptr.offset %cells, %t : i32
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    ptr.store %v, %mine : i32
    gpu.barrier
    %next = arith.remui %t1, %eight : index
    %there = ptr.offset %cells, %next : i32
    %seen = ptr.load %there : i32
    %dest = ptr.offset %out, %t : i32
    ptr.store %seen, %dest : i32
  }} attributes {{target = \"{target}\"}}
  %zero = arith.constant 0 : index
  %p = ptr.offset %out, %zero : i32
  %r = ptr.load %p : i32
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
  %buf = ptr.alloca %bytes
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %v = arith.constant 7 : i64
    ptr.store %v, %buf : i64
  }
  %r = ptr.load %buf : i64
  func.return %r : i64
}";
    assert_eq!(run(source, "wide"), Ok(Value::Int(7)));
}

fn kernel_with(body: &str, target: &str) -> String {
    format!(
        "
func.func @run() -> i32 {{
  %bytes = arith.constant 256 : index
  %buf = ptr.alloca %bytes
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%buf[%bytes]) {{
    %g = gpu.global_id {{dim = \"x\"}}
{body}
  }} attributes {{target = \"{target}\"}}
  %last = arith.constant 37 : index
  %p = ptr.offset %buf, %last : i32
  %r = ptr.load %p : i32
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
    %at = ptr.offset %buf, %g : i32
    ptr.store %total, %at : i32";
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
    %at = ptr.offset %buf, %g : i32
    ptr.store %v, %at : i32";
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
  %out = ptr.alloca %bytes
  %input = ptr.alloca %bytes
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
    %a = ptr.offset %out, %base : i32
    ptr.store %sum, %a : i32
    %b0 = arith.addi %base, %one : index
    %b = ptr.offset %out, %b0 : i32
    ptr.store %max, %b : i32
  }} attributes {{target = \"{target}\"}}
  %q0 = arith.constant 14 : index
  %q = ptr.offset %out, %q0 : i32
  %x = arith.constant 15 : index
  %p = ptr.offset %out, %x : i32
  %s = ptr.load %q : i32
  %m = ptr.load %p : i32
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
  %cells = ptr.alloca %bytes
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%cells[%bytes]) {{
    %one_i = arith.constant 1 : i32
    %old = ptr.atomic_rmw %one_i, %cells {{kind = \"addi\"}} : i32
    %slot = ptr.offset %cells, %one : i32
    %b = gpu.block_id {{dim = \"x\"}}
    %b1 = arith.addi %b, %one : index
    %claim = arith.index_cast %b1 : index to i32
    %none = arith.constant 0 : i32
    %was, %ok = ptr.atomic_cas %slot, %none, %claim : i32
  }} attributes {{target = \"{target}\"}}
  %p0 = ptr.load %cells : i32
  %slot1 = ptr.offset %cells, %one : i32
  %p1 = ptr.load %slot1 : i32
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
  %out = ptr.alloca %bytes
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
    %a = ptr.offset %out, %base : i32
    ptr.store %swap, %a : i32
    %b0 = arith.addi %base, %one : index
    %b = ptr.offset %out, %b0 : i32
    ptr.store %next, %b : i32
  }} attributes {{target = \"{target}\"}}
  %i0 = arith.constant 0 : index
  %i7 = arith.constant 15 : index
  %p0 = ptr.offset %out, %i0 : i32
  %p7 = ptr.offset %out, %i7 : i32
  %swap0 = ptr.load %p0 : i32
  %last = ptr.load %p7 : i32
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
