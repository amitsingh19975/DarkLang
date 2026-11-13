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
