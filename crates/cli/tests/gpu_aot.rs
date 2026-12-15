//! End-to-end AOT GPU compilation tests: verifies that GPU examples compile to standalone native
//! binaries with embedded MSL / PTX / AMDGCN shaders and execute cleanly (on hardware Metal GPU
//! when available, or via the outlined CPU fallback otherwise).

use std::path::{Path, PathBuf};
use std::process::Command;

fn dark_bin() -> &'static str {
    env!("CARGO_BIN_EXE_dark")
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn aot_compile_and_run(example_rel: &str, name: &str) -> String {
    let root = workspace_root();
    let src = root.join(example_rel);
    let out = std::env::temp_dir().join(format!("dark_gpu_aot_test_{name}_{}", std::process::id()));

    let build = Command::new(dark_bin())
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .output()
        .expect("failed to spawn dark");
    assert!(
        build.status.success(),
        "AOT compile of {example_rel} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr),
    );

    let run = Command::new(&out).output().expect("failed to run AOT binary");
    let _ = std::fs::remove_file(&out);
    assert!(
        run.status.success(),
        "AOT binary for {example_rel} exited with {:?}:\nstdout:\n{}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

#[test]
fn gpu_aot_examples_compile_and_run() {
    let dev_out = aot_compile_and_run("examples/gpu/device_info.dk", "device_info");
    assert!(dev_out.contains("GPU devices available:"), "unexpected device_info output:\n{dev_out}");
    let has_hw_gpu = dev_out.contains("GPU devices available: 1");

    let saxpy_out = aot_compile_and_run("examples/gpu/saxpy_and_shared.dk", "saxpy");
    assert!(saxpy_out.contains("SAXPY sum = 432 (expected 432)"), "unexpected saxpy output:\n{saxpy_out}");
    if has_hw_gpu {
        assert!(saxpy_out.contains("Reversed first=8, last=1 (expected 8, 1)"), "{saxpy_out}");
        assert!(saxpy_out.contains("allReduce=36, subgroupReduce=10, shuffle=2"), "{saxpy_out}");
    }

    let affine_out = aot_compile_and_run("examples/gpu/affine_and_3d_tensor.dk", "affine");
    assert!(affine_out.contains("CPU[3]=13, GPU[3]=13 (expected 13, 13)"), "{affine_out}");
    assert!(affine_out.contains("3D tensor sum = 348 (expected 348)"), "{affine_out}");
    assert!(affine_out.contains("Shaped Tensor3 [2,2,3]=48 (expected 48), [3,1,5]=90 (expected 90)"), "{affine_out}");

    let tensor_out = aot_compile_and_run("examples/gpu/tensor_nd.dk", "tensor_nd");
    assert!(tensor_out.contains("Static [2, 3]i32 sum = 44 (expected 44)"), "{tensor_out}");
    assert!(tensor_out.contains("Dynamic [?, 4]i32 (rows=2) sum = 40 (expected 40)"), "{tensor_out}");
    assert!(tensor_out.contains("TensorView -> owned doubled sum = 114 (expected 114), raw[3] = 4 (expected 4)"), "{tensor_out}");
    assert!(tensor_out.contains("GPU 3D static [2,2,3] + dynamic [3,1,5] sum = 126 (expected 126)"), "{tensor_out}");

    let async_out = aot_compile_and_run("examples/gpu/async_streams.dk", "async_streams");
    assert!(async_out.contains("Async multi-stream total = 124 (expected 124)"), "{async_out}");
}

#[test]
fn gpu_aot_embeds_msl_ptx_and_gcn() {
    let root = workspace_root();
    let src = root.join("examples/gpu/saxpy_and_shared.dk");
    let ll = std::env::temp_dir().join(format!("dark_gpu_aot_ir_{}.ll", std::process::id()));

    let build = Command::new(dark_bin())
        .env("DARK_GPU_AOT_TARGETS", "all")
        .arg(&src)
        .arg("--opt")
        .arg("0")
        .arg("--emit-llvm")
        .arg(&ll)
        .output()
        .expect("failed to spawn dark");
    assert!(
        build.status.success(),
        "LLVM IR emit failed:\n{}",
        String::from_utf8_lossy(&build.stderr),
    );
    let ir = std::fs::read_to_string(&ll).expect("read emitted LLVM IR");
    let _ = std::fs::remove_file(&ll);

    assert!(ir.contains("@__dark_gpu_msl_0"), "missing embedded Metal MSL global");
    assert!(ir.contains("kernel void kernel_main"), "missing MSL kernel_main body");
    assert!(ir.contains("@__dark_gpu_ptx_0"), "missing embedded NVIDIA PTX global");
    assert!(ir.contains("@__dark_gpu_gcn_0"), "missing embedded AMD GCN global");
    assert!(ir.contains("@__dark_gpu_wgsl_0"), "missing embedded WebGPU WGSL global");
}
