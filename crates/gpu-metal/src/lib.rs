//! Apple GPUs through Metal itself. LLVM has no backend for them (AIR, their IR, is undocumented), so the kernel becomes Metal Shading Language
//! ([`msl`]), which the Metal compiler turns into a library (what `xcrun metal` writes as a `.metallib`, here made in memory by
//! `newLibraryWithSource`) the first time the kernel is launched. Beside `dark-lang-webgpu` (which reaches the same GPU through `wgpu` and naga) it takes
//! what WGSL cannot say: 64-bit integers, `simdgroup_matrix` tiles of any size, barriers inside loops, a known simdgroup size.
//!
//! ```ignore
//! dark_lang_gpu_metal::install(&vm);   // before the WebGPU device: the same target, and the first to take a kernel runs it
//! ```

use dark_lang_dil::vm::Vm;

pub mod msl;

#[cfg(target_os = "macos")]
mod runtime;

/// Makes the VM run its kernels on the Mac's GPU through Metal (nothing on another system).
pub fn install(vm: &Vm) {
    #[cfg(target_os = "macos")]
    vm.add_gpu_device(std::sync::Arc::new(runtime::Metal::default()));
    #[cfg(not(target_os = "macos"))]
    let _ = vm;
}

/// The Metal device, for tests and tools that ask whether there is one.
#[cfg(target_os = "macos")]
pub use runtime::Metal;
