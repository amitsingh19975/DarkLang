//! The Metal API: a device, a queue, pipelines made from the MSL of each kernel, and one command buffer for each launch.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use dark_lang_dil::vm::gpu::{Device, DeviceBackend, DeviceInfo, DeviceKind, Kernel};
use dark_lang_features::target::TargetSpec;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::msl;

struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    target: TargetSpec,
    pipelines: Mutex<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

// SAFETY: Metal's device, queue and pipeline state objects are safe to use from any thread
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

#[derive(Default)]
pub struct Metal {
    gpu: OnceLock<Option<Gpu>>,
}

fn probe() -> Option<Gpu> {
    let device = MTLCreateSystemDefaultDevice()?;
    let queue = device.newCommandQueue()?;
    let target: TargetSpec = "air64-apple-macosx".parse().ok()?;
    Some(Gpu { device, queue, target, pipelines: Mutex::new(HashMap::new()) })
}

/// The device does not take the kernel (`DARK_GPU_DEBUG` says why).
fn skip(why: &str) -> Result<bool, String> {
    if std::env::var_os("DARK_GPU_DEBUG").is_some() {
        eprintln!("metal: {why}");
    }
    Ok(false)
}

impl Metal {
    fn gpu(&self) -> Option<&Gpu> {
        self.gpu.get_or_init(probe).as_ref()
    }
}

impl Device for Metal {
    fn target(&self) -> Option<TargetSpec> {
        self.gpu().map(|g| g.target.clone())
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        match self.gpu() {
            Some(gpu) => gpu.run(kernel),
            None => Ok(false),
        }
    }

    fn info(&self) -> DeviceInfo {
        let Some(gpu) = self.gpu() else {
            return DeviceInfo::default();
        };
        let d = &gpu.device;
        let unified = d.hasUnifiedMemory();
        let max_tg = d.maxThreadsPerThreadgroup();
        let max_x = (max_tg.width as u32).max(1);
        let max_y = (max_tg.height as u32).max(1);
        let max_z = (max_tg.depth as u32).max(1);
        DeviceInfo {
            name: d.name().to_string(),
            backend: DeviceBackend::Metal,
            kind: if unified { DeviceKind::Integrated } else { DeviceKind::Discrete },
            unified_memory: unified,
            total_memory: d.recommendedMaxWorkingSetSize(),
            max_threads_per_block: max_x,
            max_block_dim: [max_x, max_y, max_z],
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            shared_mem_per_block: d.maxThreadgroupMemoryLength() as u32,
            subgroup_size: 32,
            compute_units: 1,
            has_f16: true,
            has_f64: false,
            has_mma: true,
        }
    }
}

impl Gpu {
    fn pipeline(&self, source: &str) -> Result<Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>, String> {
        let mut cache = self.pipelines.lock().expect("not poisoned");
        if let Some(p) = cache.get(source) {
            return Ok(Some(p.clone()));
        }
        let text = NSString::from_str(source);
        let library = match self.device.newLibraryWithSource_options_error(&text, None) {
            Ok(l) => l,
            Err(e) => {
                let _ = skip(&format!("the Metal compiler refused the kernel: {}\n{source}", e.localizedDescription()));
                return Ok(None);
            }
        };
        let Some(function) = library.newFunctionWithName(&NSString::from_str("kernel_main")) else {
            return Ok(None);
        };
        let pipeline = match self.device.newComputePipelineStateWithFunction_error(&function) {
            Ok(p) => p,
            Err(e) => {
                let _ = skip(&format!("no pipeline for the kernel: {}", e.localizedDescription()));
                return Ok(None);
            }
        };
        cache.insert(source.to_owned(), pipeline.clone());
        Ok(Some(pipeline))
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        let shader = match msl::emit(kernel, &self.target) {
            Ok(s) => s,
            Err(why) => return skip(&format!("the kernel has no Metal form: {why}")),
        };
        let Some(pipeline) = self.pipeline(&shader.source)? else {
            return Ok(false);
        };
        let threads: i64 = kernel.block.iter().product();
        if threads as usize > pipeline.maxTotalThreadsPerThreadgroup() {
            return skip("a block with more threads than the pipeline allows");
        }
        let options = MTLResourceOptions::StorageModeShared;
        let mut buffers = Vec::new();
        for &i in &shader.buffers {
            let b = &kernel.buffers[i];
            if b.bytes == 0 {
                return skip("an empty buffer");
            }
            let host = NonNull::new(b.address as *mut c_void).ok_or("a null buffer")?;
            // SAFETY: the launch gave this address and size as memory the program owns
            let Some(buffer) = (unsafe { self.device.newBufferWithBytes_length_options(host, b.bytes, options) }) else {
                return skip("no memory for a buffer");
            };
            buffers.push(buffer);
        }
        let Some(command_buffer) = self.queue.commandBuffer() else {
            return Ok(false);
        };
        let Some(encoder) = command_buffer.computeCommandEncoder() else {
            return Ok(false);
        };
        encoder.setComputePipelineState(&pipeline);
        let mut params: Vec<u8> = shader.params.iter().flat_map(|p| p.to_le_bytes()).collect();
        if params.is_empty() {
            params = vec![0; 8];
        }
        // SAFETY: the bytes are copied by the call
        unsafe { encoder.setBytes_length_atIndex(NonNull::new(params.as_mut_ptr() as *mut c_void).expect("not null"), params.len(), 0) };
        for (slot, buffer) in buffers.iter().enumerate() {
            // SAFETY: a buffer of this device, bound at the index the kernel declares
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, slot + 1) };
        }
        let size = |v: [i64; 3]| MTLSize { width: v[0] as usize, height: v[1] as usize, depth: v[2] as usize };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(kernel.grid), size(kernel.block));
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        if let Some(error) = command_buffer.error() {
            return Err(format!("the GPU did not finish the kernel: {}", error.localizedDescription()));
        }
        for ((&i, buffer), &written) in shader.buffers.iter().zip(&buffers).zip(&shader.written) {
            if !written {
                continue;
            }
            let b = &kernel.buffers[i];
            // SAFETY: the buffer is `b.bytes` long and the kernel has finished; the host memory is the program's
            unsafe { std::ptr::copy_nonoverlapping(buffer.contents().as_ptr() as *const u8, b.address as *mut u8, b.bytes) };
        }
        Ok(true)
    }
}
