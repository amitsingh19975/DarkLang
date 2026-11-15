//! Kernels compiled for NVIDIA and AMD, checked as text (nothing is run: that needs the hardware). A recording device stands in for a GPU: the VM
//! launches the kernel on it, it compiles the kernel and keeps the result.

use std::sync::{Arc, Mutex};

use dark_lang_dil::vm::{
    Vm,
    gpu::{Device, Kernel},
};
use dark_lang_features::target::TargetSpec;
use dark_lang_gpu_native::Compiled;

struct Recorder {
    target: &'static str,
    out: Arc<Mutex<Vec<Result<Compiled, String>>>>,
}

impl Device for Recorder {
    fn target(&self) -> Option<TargetSpec> {
        self.target.parse().ok()
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        let target: TargetSpec = self.target.parse().unwrap();
        self.out.lock().unwrap().push(dark_lang_gpu_native::compile(kernel, &target));
        Ok(true)
    }
}

fn compile(target: &'static str, source: &str) -> Result<Compiled, String> {
    let vm = Vm::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    vm.add_gpu_device(Arc::new(Recorder { target, out: out.clone() }));
    vm.add_source(source)?;
    vm.call("run", &[])?;
    let mut results = out.lock().unwrap();
    results.pop().ok_or_else(|| "the kernel was not launched".to_owned())?
}

const SAXPY: &str = "
func.func @run() {
  %bytes = arith.constant 4096 : index
  %x = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %y = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %blocks = arith.constant 4 : index
  %threads = arith.constant 256 : index
  %a = arith.constant 2.5 : f32
  gpu.launch blocks(%blocks, %one, %one) threads(%threads, %one, %one) buffers(%x[%bytes], %y[%bytes]) {
    %i = gpu.global_id {dim = \"x\"}
    %px = llvm.getelementptr %x[%i] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %py = llvm.getelementptr %y[%i] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %vx = llvm.load %px : !llvm.ptr -> f32
    %vy = llvm.load %py : !llvm.ptr -> f32
    %ax = arith.mulf %a, %vx : f32
    %r = arith.addf %ax, %vy : f32
    llvm.store %r, %py : f32, !llvm.ptr
  }
  func.return
}";

#[test]
fn a_kernel_becomes_ptx() {
    let c = compile("nvptx64-nvidia-cuda:sm_90", SAXPY).unwrap();
    assert!(c.assembly.contains(".visible .entry kernel("), "{}", c.assembly);
    assert!(c.assembly.contains(".target sm_90"), "{}", c.assembly);
    assert!(c.assembly.contains("%tid.x") && c.assembly.contains("%ctaid.x"), "{}", c.assembly);
    assert!(c.assembly.contains("fma.rn.f32") || c.assembly.contains("mul.rn.f32"), "{}", c.assembly);
    assert!(c.assembly.contains("st.global.b32") || c.assembly.contains("st.global.f32"), "{}", c.assembly);
    // two buffers and the scalar `a` the body took from outside
    assert_eq!(c.args.len(), 3, "{:?}", c.args);
}

#[test]
fn the_same_kernel_becomes_amd_gcn() {
    let c = compile("amdgcn-amd-amdhsa:gfx942", SAXPY).unwrap();
    assert!(c.assembly.contains("kernel:"), "{}", c.assembly);
    assert!(c.assembly.contains("global_load_dword") || c.assembly.contains("flat_load_dword"), "{}", c.assembly);
    assert!(c.assembly.contains("v_fma_f32") || c.assembly.contains("v_mul_f32"), "{}", c.assembly);
}

#[test]
fn a_loop_and_a_barrier_with_shared_memory_compile() {
    let source = "
func.func @run() {
  %bytes = arith.constant 1024 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %room = arith.constant 64 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {
    %cells = gpu.shared %room
    %t = gpu.thread_id {dim = \"x\"}
    %zi = arith.constant 0 : i32
    %total = scf.for %i = %zero to %t step %one iter_args(%acc = %zi) -> (i32) {
      %ii = arith.index_cast %i : index to i32
      %n = arith.addi %acc, %ii : i32
      scf.yield %n : i32
    }
    %mine = llvm.getelementptr %cells[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %total, %mine : i32, !llvm.ptr
    gpu.barrier
    %dest = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    %v = llvm.load %mine : !llvm.ptr -> i32
    llvm.store %v, %dest : i32, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda", source).unwrap();
    assert!(ptx.assembly.contains("bar.sync"), "{}", ptx.assembly);
    assert!(ptx.assembly.contains(".shared"), "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa", source).unwrap();
    assert!(gcn.assembly.contains("s_barrier"), "{}", gcn.assembly);
}

#[test]
fn device_assembly_in_the_body_picks_the_device_and_is_inline() {
    let source = "
func.func @run() {
  %bytes = arith.constant 64 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %a = arith.constant 40 : i32
  %b = arith.constant 2 : i32
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%out[%bytes]) {
    %s = asm.block ptx ins(b32 $a = %a, b32 $b = %b) outs(b32 $r : i32) {
      add.s32 $r, $a, $b
    }
    llvm.store %s, %out : i32, !llvm.ptr
  }
  func.return
}";
    // the target says only that it is NVIDIA; the block says PTX
    let c = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(c.llvm.contains("asm sideeffect"), "{}", c.llvm);
    assert!(c.assembly.contains("add.s32"), "{}", c.assembly);
    // assembly for NVIDIA in a kernel aimed at AMD is refused
    let error = compile("amdgcn-amd-amdhsa", source).unwrap_err();
    assert!(error.contains("another device"), "{error}");
}

/// This machine has no NVIDIA or AMD driver: the devices say so, and a launch goes on to the next one (here the recorder's CPU, then the VM's).
#[test]
fn without_a_driver_there_is_no_device() {
    use dark_lang_gpu_native::driver::{Cuda, Hip};
    if std::path::Path::new("/usr/lib/x86_64-linux-gnu/libcuda.so.1").exists() {
        return;
    }
    if cfg!(not(target_os = "linux")) {
        assert!(Cuda::default().target().is_none());
        assert!(Hip::default().target().is_none());
    }
    // a kernel still runs, on the CPU, with both installed
    let vm = Vm::new();
    dark_lang_gpu_native::driver::install(&vm);
    vm.add_source(
        "func.func @run() -> i32 {
  %bytes = arith.constant 64 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %v = arith.constant 7 : i32
    llvm.store %v, %buf : i32, !llvm.ptr
  }
  %r = llvm.load %buf : !llvm.ptr -> i32
  func.return %r : i32
}",
    )
    .unwrap();
    if Cuda::default().target().is_none() && Hip::default().target().is_none() {
        assert_eq!(vm.call("run", &[]), Ok(dark_lang_dil::vm::Value::Int(7)));
    }
}

#[test]
fn only_the_buffers_a_kernel_writes_are_copied_back() {
    // saxpy reads x and reads and writes y
    let c = compile("nvptx64-nvidia-cuda", SAXPY).unwrap();
    assert_eq!(c.written, vec![false, true]);
}

#[test]
fn a_block_reduction_compiles() {
    let source = "
func.func @run() {
  %bytes = arith.constant 128 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {
    %t = gpu.thread_id {dim = \"x\"}
    %v = arith.index_cast %t : index to i32
    %sum = gpu.all_reduce %v {op = \"add\"} : i32
    %at = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %sum, %at : i32, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda", source).unwrap();
    assert!(ptx.assembly.contains("bar.sync"), "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa", source).unwrap();
    assert!(gcn.assembly.contains("s_barrier"), "{}", gcn.assembly);
}

#[test]
fn atomics_compile() {
    let source = "
func.func @run() {
  %bytes = arith.constant 64 : index
  %cells = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  gpu.launch blocks(%eight, %one, %one) threads(%eight, %one, %one) buffers(%cells[%bytes]) {
    %one_i = arith.constant 1 : i32
    %old = llvm.atomicrmw add %cells, %one_i seq_cst : !llvm.ptr, i32
    %fone = arith.constant 1.0 : f32
    %fo = llvm.atomicrmw fadd %cells, %fone seq_cst : !llvm.ptr, f32
    %none = arith.constant 0 : i32
    %was_cas = llvm.cmpxchg %cells, %none, %one_i seq_cst seq_cst : !llvm.ptr, i32
    %was = llvm.extractvalue %was_cas[0] : !llvm.struct<(i32, i1)>
    %ok = llvm.extractvalue %was_cas[1] : !llvm.struct<(i32, i1)>
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.assembly.contains("atom.") && ptx.assembly.contains("add"), "{}", ptx.assembly);
    assert!(ptx.assembly.contains("cas"), "{}", ptx.assembly);
    assert_eq!(ptx.written, vec![true]);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", source).unwrap();
    assert!(gcn.assembly.contains("atomic_add") || gcn.assembly.contains("atomic_cmpswap"), "{}", gcn.assembly);
}

#[test]
fn a_shuffle_compiles_for_both_vendors() {
    let source = "
func.func @run() {
  %bytes = arith.constant 256 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %warp = arith.constant 32 : index
  gpu.launch blocks(%one, %one, %one) threads(%warp, %one, %one) buffers(%out[%bytes]) {
    %t = gpu.thread_id {dim = \"x\"}
    %v = arith.index_cast %t : index to i32
    %w = gpu.shuffle %v, %one, %warp {mode = \"xor\"} : i32
    %at = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %w, %at : i32, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.assembly.contains("shfl.sync.bfly"), "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", source).unwrap();
    assert!(gcn.assembly.contains("ds_bpermute_b32"), "{}", gcn.assembly);
}

#[test]
fn a_subgroup_reduction_compiles_for_both_vendors() {
    let source = "
func.func @run() {
  %bytes = arith.constant 128 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) buffers(%out[%bytes]) {
    %t = gpu.thread_id {dim = \"x\"}
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i32
    %s = gpu.subgroup_reduce %v, %four {op = \"add\"} : i32
    %at = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %s, %at : i32, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.assembly.matches("shfl.sync.bfly").count() >= 2, "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", source).unwrap();
    assert!(gcn.assembly.matches("ds_bpermute_b32").count() >= 2, "{}", gcn.assembly);
}

#[test]
fn a_tile_product_compiles_for_both_vendors() {
    let source = "
func.func @run() {
  %bytes = arith.constant 64 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %sixteen = arith.constant 16 : index
  %three = arith.constant 3 : index
  gpu.launch blocks(%one, %one, %one) threads(%sixteen, %one, %one) buffers(%out[%bytes]) {
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    %t = gpu.thread_id {dim = \"x\"}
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
    gpu.mma %a, %b, %c {m = 4, n = 4, k = 4}
    %pc = llvm.getelementptr %c[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %cv = llvm.load %pc : !llvm.ptr -> f32
    %po = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %cv, %po : f32, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.assembly.contains("fma.rn.f32"), "{}", ptx.assembly);
    assert!(ptx.assembly.matches("bar.sync").count() == 2, "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", source).unwrap();
    assert!(gcn.assembly.contains("v_fma_f32") || gcn.assembly.contains("v_fmac_f32"), "{}", gcn.assembly);
}

#[test]
fn tensor_cores_are_used_when_asked_for_on_a_chip_that_has_them() {
    let kernel = |units: &str| {
        format!(
            "
func.func @run() {{
  %bytes = arith.constant 1024 : index
  %one = arith.constant 1 : index
  %warp = arith.constant 32 : index
  gpu.launch blocks(%one, %one, %one) threads(%warp, %one, %one) {{
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    gpu.mma %a, %b, %c {{m = 16, n = 8, k = 8{units}}}
  }}
  func.return
}}"
        )
    };
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", &kernel(", units = \"tensor\"")).unwrap();
    assert!(ptx.assembly.contains("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"), "{}", ptx.assembly);
    assert!(ptx.assembly.contains("cvt.rna.tf32.f32"), "{}", ptx.assembly);
    // without the request it is loops of fused adds, on any chip
    let loops = compile("nvptx64-nvidia-cuda:sm_80", &kernel("")).unwrap();
    assert!(!loops.assembly.contains("mma.sync"), "{}", loops.assembly);
    // asked for on a chip without them, or in a shape AMD's matrix cores do not take: not a kernel this device takes
    let old = compile("nvptx64-nvidia-cuda:sm_70", &kernel(", units = \"tensor\"")).unwrap_err();
    assert!(old.contains("sm_80"), "{old}");
    let amd = compile("amdgcn-amd-amdhsa:gfx942", &kernel(", units = \"tensor\"")).unwrap_err();
    // (AMD has its own tensor path now, with its own shape: a 16×8×8 tile by one warp is not one)
    assert!(amd.contains("on AMD"), "{amd}");
}

const VECTOR_KERNEL: &str = "
func.func @run() {
  %bytes = arith.constant 256 : index
  %x = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %y = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %i0 = arith.constant 0 : index
  %threads = arith.constant 32 : index
  %a = arith.constant 2.0 : f32
  gpu.launch blocks(%one, %one, %one) threads(%threads, %one, %one) buffers(%x[%bytes], %y[%bytes]) {
    %g = gpu.global_id {dim = \"x\"}
    %four = arith.constant 4 : index
    %at = arith.muli %g, %four : index
    %px = llvm.getelementptr %x[%at] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %py = llvm.getelementptr %y[%at] : (!llvm.ptr, index) -> !llvm.ptr, f32
    %vx = llvm.load %px : !llvm.ptr -> vector<4xf32>
    %vy = llvm.load %py : !llvm.ptr -> vector<4xf32>
    %va = vector.splat %a : vector<4xf32>
    %r = vector.fma %va, %vx, %vy : vector<4xf32>
    llvm.store %r, %py : vector<4xf32>, !llvm.ptr
    %s = vector.reduction add, %r : vector<4xf32> into f32
    %e = vector.extractelement %r[%i0] : vector<4xf32>
    %t = arith.addf %s, %e : f32
    llvm.store %t, %px : f32, !llvm.ptr
  }
  func.return
}";

#[test]
fn vectors_compile_to_lanes_and_fused_adds() {
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", VECTOR_KERNEL).unwrap();
    // the vectors are loaded as what they are in LLVM, aligned to a lane (a ptr is a byte address: nothing says more), so the backend loads lane by lane
    assert!(ptx.llvm.contains("load <4 x float>, ptr") && ptx.llvm.contains("align 4"), "{}", ptx.llvm);
    assert_eq!(ptx.assembly.matches("fma.rn.f32").count(), 4, "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", VECTOR_KERNEL).unwrap();
    // (gfx942 even packs two lanes in one `v_pk_fma_f32`)
    assert!(gcn.assembly.contains("v_pk_fma_f32") || gcn.assembly.contains("v_fma_f32") || gcn.assembly.contains("v_fmac_f32"), "{}", gcn.assembly);
    assert_eq!(ptx.written, vec![true, true]);
}

#[test]
fn vectors_wider_than_sixteen_lanes_are_cut_first() {
    let source = "
func.func @run() {
  %bytes = arith.constant 512 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %c = arith.constant 1.5 : f32
    %v = vector.splat %c : vector<32xf32>
    %w = arith.addf %v, %v : vector<32xf32>
    llvm.store %w, %buf : vector<32xf32>, !llvm.ptr
  }
  func.return
}";
    let c = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(c.llvm.contains("<16 x float>") && !c.llvm.contains("<32 x float>"), "{}", c.llvm);
}

#[test]
fn vector_constants_shuffles_and_masks_compile_and_aligned_vectors_load_whole() {
    let source = "
func.func @run() {
  %bytes = arith.constant 64 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%out[%bytes]) {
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
    llvm.store %sum, %out : f32, !llvm.ptr
    %v = llvm.load %out {alignment = 16 : i64} : !llvm.ptr -> vector<4xf32>
    llvm.store %v, %out {alignment = 16 : i64} : vector<4xf32>, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.llvm.contains("shufflevector") && ptx.llvm.contains("icmp ult <4 x i64>"), "{}", ptx.llvm);
    assert!(compile("amdgcn-amd-amdhsa:gfx942", source).is_ok());
}

#[test]
fn an_aligned_vector_is_loaded_and_stored_whole() {
    let source = "
func.func @run() {
  %bytes = arith.constant 256 : index
  %x = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %y = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%x[%bytes], %y[%bytes]) {
    %v = llvm.load %x {alignment = 16 : i64} : !llvm.ptr -> vector<4xf32>
    %w = arith.addf %v, %v : vector<4xf32>
    llvm.store %w, %y {alignment = 16 : i64} : vector<4xf32>, !llvm.ptr
  }
  func.return
}";
    let ptx = compile("nvptx64-nvidia-cuda:sm_80", source).unwrap();
    assert!(ptx.assembly.contains("ld.global.v4") && ptx.assembly.contains("st.global.v4"), "{}", ptx.assembly);
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", source).unwrap();
    assert!(gcn.assembly.contains("dwordx4"), "{}", gcn.assembly);
}

#[test]
fn matrix_cores_of_amd_are_used_when_asked_for_on_a_chip_that_has_them() {
    let kernel = |units: &str, threads: u32| {
        format!(
            "
func.func @run() {{
  %bytes = arith.constant 4096 : index
  %one = arith.constant 1 : index
  %wave = arith.constant {threads} : index
  gpu.launch blocks(%one, %one, %one) threads(%wave, %one, %one) {{
    %a = gpu.shared %bytes
    %b = gpu.shared %bytes
    %c = gpu.shared %bytes
    gpu.mma %a, %b, %c {{m = 32, n = 16, k = 8{units}}}
  }}
  func.return
}}"
        )
    };
    let gcn = compile("amdgcn-amd-amdhsa:gfx942", &kernel(", units = \"tensor\"", 64)).unwrap();
    // 2 tiles of 16×16, 2 steps of 4 along k each
    assert_eq!(gcn.assembly.matches("v_mfma_f32_16x16x4_f32").count(), 4, "{}", gcn.assembly);
    let old = compile("amdgcn-amd-amdhsa:gfx1100", &kernel(", units = \"tensor\"", 64)).unwrap_err();
    assert!(old.contains("CDNA"), "{old}");
    let narrow = compile("amdgcn-amd-amdhsa:gfx942", &kernel(", units = \"tensor\"", 32)).unwrap_err();
    assert!(narrow.contains("one wave"), "{narrow}");
    // without the request it is loops of fused adds
    let loops = compile("amdgcn-amd-amdhsa:gfx942", &kernel("", 64)).unwrap();
    assert!(!loops.assembly.contains("mfma"), "{}", loops.assembly);
}

/// What HIP loads is a code object: the backend's object file is an ELF for the chip, and `ld.lld` (when there is one) links it into a shared object.
#[test]
fn the_amd_object_is_an_elf_and_links_when_lld_is_there() {
    let c = compile("amdgcn-amd-amdhsa:gfx942", SAXPY).unwrap();
    let object = dark_lang_gpu_native::object(&c, &c.cpu).unwrap();
    assert_eq!(&object[..4], b"\x7fELF");
    let lld = ["/opt/homebrew/opt/llvm/bin/ld.lld", "/usr/bin/ld.lld", "/usr/local/bin/ld.lld"].into_iter().find(|p| std::path::Path::new(p).exists());
    let Some(lld) = lld else {
        eprintln!("no ld.lld here: the link is skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("dark-lld-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.o"), &object).unwrap();
    let status = std::process::Command::new(lld).args(["-shared", "-o"]).arg(dir.join("k.hsaco")).arg(dir.join("k.o")).status().unwrap();
    assert!(status.success());
    let linked = std::fs::read(dir.join("k.hsaco")).unwrap();
    assert_eq!(&linked[..4], b"\x7fELF");
    let _ = std::fs::remove_dir_all(&dir);
}
