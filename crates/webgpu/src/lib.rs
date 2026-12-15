//! A GPU for `gpu.launch` through WebGPU (`wgpu`): Metal, Vulkan or DX12, whichever the machine has. The body of the kernel becomes a WGSL compute
//! shader ([`wgsl`]); a kernel the shader language cannot say is not taken, and the launch goes on to the CPU.
//!
//! ```ignore
//! dark_lang_webgpu::install(&vm);   // the device is looked for the first time a kernel is launched
//! ```

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use dark_lang_dil::vm::{
    Vm,
    gpu::{Device, DeviceBackend, DeviceInfo, DeviceKind, Kernel},
};
use dark_lang_features::target::TargetSpec;

pub mod wgsl;

/// Makes the VM run its kernels on the GPU `wgpu` finds, when there is one.
pub fn install(vm: &Vm) {
    vm.add_gpu_device(Arc::new(WebGpu::default()));
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    target: TargetSpec,
    limits: wgpu::Limits,
    /// The narrowest subgroup the device runs, when it has subgroups.
    subgroup_min: Option<u32>,
    /// The device runs 16-bit floats in shaders.
    has_f16: bool,
    /// The device has cooperative matrices (the matrix units: simdgroup matrices on Apple, cooperative matrices on Vulkan).
    has_coop: bool,
    device_info: DeviceInfo,
    pipelines: Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
}

#[derive(Default)]
pub struct WebGpu {
    gpu: OnceLock<Option<Gpu>>,
}

/// The target a `wgpu` backend is: Metal's GPUs are Apple's (`air`), Vulkan's are `spirv`.
fn target_of(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Metal => "air64-apple-macosx",
        _ => "spirv64-unknown-vulkan1.3",
    }
}

fn probe() -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    // (a software renderer is not a GPU: the CPU path is faster than it)
    if info.device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    let has_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
    let has_coop = adapter.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let limits = adapter.limits();
    let subgroup_min = adapter.features().contains(wgpu::Features::SUBGROUP).then_some(info.limit_bucket.as_ref().map_or(info.subgroup_min_size, |b| b.raw_subgroup_min_size.max(1)));
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("dark-lang"),
        required_features: adapter.features() & (wgpu::Features::SUBGROUP | wgpu::Features::SHADER_F16 | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        // SAFETY: an experimental feature (cooperative matrices) is only turned on where the adapter has it, and the shaders that use it are ours
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .ok()?;
    let target: TargetSpec = target_of(info.backend).parse().ok()?;
    let backend = match info.backend {
        wgpu::Backend::Metal => DeviceBackend::Metal,
        wgpu::Backend::Vulkan => DeviceBackend::Vulkan,
        _ => DeviceBackend::WebGpu,
    };
    let kind = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => DeviceKind::Discrete,
        wgpu::DeviceType::IntegratedGpu => DeviceKind::Integrated,
        wgpu::DeviceType::VirtualGpu => DeviceKind::Virtual,
        wgpu::DeviceType::Cpu => DeviceKind::Cpu,
        _ => DeviceKind::Unknown,
    };
    let device_info = DeviceInfo {
        name: info.name,
        backend,
        kind,
        unified_memory: kind == DeviceKind::Integrated,
        total_memory: limits.max_buffer_size,
        max_threads_per_block: limits.max_compute_invocations_per_workgroup,
        max_block_dim: [
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z,
        ],
        max_grid_dim: [
            limits.max_compute_workgroups_per_dimension,
            limits.max_compute_workgroups_per_dimension,
            limits.max_compute_workgroups_per_dimension,
        ],
        shared_mem_per_block: limits.max_compute_workgroup_storage_size,
        subgroup_size: subgroup_min.unwrap_or(32),
        compute_units: 1,
        has_f16,
        has_f64: false,
        has_mma: has_coop,
    };
    Some(Gpu { device, queue, target, limits, subgroup_min, has_f16, has_coop, device_info, pipelines: Mutex::new(HashMap::new()) })
}

impl WebGpu {
    fn gpu(&self) -> Option<&Gpu> {
        self.gpu.get_or_init(probe).as_ref()
    }
}

impl Device for WebGpu {
    fn target(&self) -> Option<TargetSpec> {
        self.gpu().map(|g| g.target.clone())
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        let Some(gpu) = self.gpu() else {
            return Ok(false);
        };
        gpu.run(kernel)
    }

    fn info(&self) -> DeviceInfo {
        self.gpu().map(|g| g.device_info.clone()).unwrap_or_default()
    }
}

/// The device does not take the kernel (`DARK_GPU_DEBUG` says why).
fn skip(why: &str) -> Result<bool, String> {
    if std::env::var_os("DARK_GPU_DEBUG").is_some() {
        eprintln!("webgpu: {why}");
    }
    Ok(false)
}

impl Gpu {
    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        use wgpu::util::DeviceExt;
        let threads: i64 = kernel.block.iter().product();
        if threads > i64::from(self.limits.max_compute_invocations_per_workgroup)
            || kernel.block[0] > i64::from(self.limits.max_compute_workgroup_size_x)
            || kernel.block[1] > i64::from(self.limits.max_compute_workgroup_size_y)
            || kernel.block[2] > i64::from(self.limits.max_compute_workgroup_size_z)
            || kernel.grid.iter().any(|&g| g > i64::from(self.limits.max_compute_workgroups_per_dimension))
        {
            return Ok(false);
        }
        let shader = match wgsl::emit(kernel, &self.target) {
            Ok(shader) => shader,
            Err(why) => return skip(&format!("the kernel has no WGSL form: {why}")),
        };
        if shader.uses_coop && !self.has_coop {
            return skip("the device has no cooperative matrices");
        }
        if shader.uses_f16 && !self.has_f16 {
            return skip("the device has no 16-bit floats in shaders");
        }
        // a shuffle needs subgroups, as wide as the group it shuffles in
        if let Some(width) = shader.shuffle_width {
            if !self.subgroup_min.is_some_and(|m| m >= width) {
                return skip(&format!("a shuffle of {width} lanes needs subgroups that wide (the device's narrowest: {:?})", self.subgroup_min));
            }
        }
        if shader.buffers.len() + usize::from(shader.params.is_some()) > self.limits.max_storage_buffers_per_shader_stage as usize {
            return Ok(false);
        }
        for &i in &shader.buffers {
            let b = &kernel.buffers[i];
            if b.bytes % 4 != 0 || b.bytes == 0 || b.bytes as u64 > u64::from(self.limits.max_storage_buffer_binding_size) {
                return Ok(false);
            }
        }
        let pipeline = {
            let mut cache = self.pipelines.lock().expect("not poisoned");
            match cache.get(&shader.source) {
                Some(p) => p.clone(),
                None => {
                    let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("kernel"),
                        source: wgpu::ShaderSource::Wgsl(shader.source.as_str().into()),
                    });
                    let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("kernel"),
                        layout: None,
                        module: &module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                    if let Some(error) = pollster::block_on(scope.pop()) {
                        // the shader did not validate: this device does not take the kernel
                        return skip(&format!("the shader did not validate: {error}\n{}", shader.source));
                    }
                    let pipeline = Arc::new(pipeline);
                    cache.insert(shader.source.clone(), pipeline.clone());
                    pipeline
                }
            }
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let params = shader.params.as_ref().map(|words| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>(),
                usage: wgpu::BufferUsages::STORAGE,
            })
        });
        let buffers: Vec<wgpu::Buffer> = shader
            .buffers
            .iter()
            .map(|&i| {
                let b = &kernel.buffers[i];
                // SAFETY: the launch gave this address and size as memory the program owns, and nothing else touches it while the kernel runs
                let host = unsafe { std::slice::from_raw_parts(b.address as *const u8, b.bytes) };
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("buffer"), contents: host, usage: storage })
            })
            .collect();
        let mut entries = Vec::new();
        if let Some(p) = &params {
            entries.push(wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() });
        }
        for (i, b) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kernel"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        // (only what the kernel stores to comes back)
        let staging: Vec<Option<wgpu::Buffer>> = buffers
            .iter()
            .zip(&shader.written)
            .map(|(b, &written)| {
                written.then(|| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("staging"),
                        size: b.size(),
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
            })
            .collect();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(kernel.grid[0] as u32, kernel.grid[1] as u32, kernel.grid[2] as u32);
        }
        for (b, s) in buffers.iter().zip(&staging) {
            if let Some(s) = s {
                encoder.copy_buffer_to_buffer(b, 0, s, 0, b.size());
            }
        }
        self.queue.submit([encoder.finish()]);
        for s in staging.iter().flatten() {
            s.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        }
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("the GPU did not finish the kernel: {e}"))?;
        for (&i, s) in shader.buffers.iter().zip(&staging) {
            let Some(s) = s else { continue };
            let b = &kernel.buffers[i];
            let data = s.slice(..).get_mapped_range().map_err(|e| format!("the result of the kernel could not be read: {e}"))?;
            // SAFETY: as above; the kernel has finished
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.address as *mut u8, b.bytes) };
            drop(data);
            s.unmap();
        }
        Ok(true)
    }
}
