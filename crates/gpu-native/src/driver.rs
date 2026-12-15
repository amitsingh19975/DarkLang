//! The NVIDIA and AMD drivers, loaded by name when a kernel is first launched (so nothing needs them installed): CUDA's driver API runs the PTX the backend
//! wrote (the driver assembles it for the chip), HIP runs a code object made from the AMD object file with `ld.lld`. A machine without the driver has no such
//! device, and the launch goes on to the next one. Buffers are copied to the device before the kernel and back after it, and the call returns when the kernel
//! has finished.
//!
//! **Not run here**: this Mac has neither GPU, so the code follows the documented driver APIs but has only been compiled, and checked to find no device.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::{Mutex, OnceLock};

use dark_lang_dil::vm::{
    Value,
    gpu::{Device, Kernel},
};
use dark_lang_features::target::TargetSpec;

use crate::{Arg, Compiled};

/// A dynamic library and the functions looked up in it.
struct Lib(libloading::Library);

impl Lib {
    fn open(names: &[&str]) -> Option<Lib> {
        for n in names {
            // SAFETY: loading the GPU driver library; kept alive for the lifetime of the static driver handle.
            if let Ok(lib) = unsafe { libloading::Library::new(n) } {
                return Some(Lib(lib));
            }
        }
        None
    }

    fn sym(&self, name: &str) -> Option<*mut c_void> {
        // SAFETY: `self.0` stays alive inside the static driver `OnceLock`.
        let sym: libloading::Symbol<'_, *mut c_void> = unsafe { self.0.get(name.as_bytes()).ok()? };
        let ptr = unsafe { sym.try_as_raw_ptr()? };
        (!ptr.is_null()).then_some(ptr)
    }
}

/// The bytes of a kernel argument: a device buffer's address or a scalar.
fn scalar_bytes(kernel: &Kernel<'_>, v: dark_lang_dil::parser::ir::ids::ValueId) -> Result<Vec<u8>, String> {
    use dark_lang_dil::parser::ir::types::{FloatKind, Type};
    let ty = kernel.module.value(v).ty;
    let value = (kernel.value)(v)?;
    Ok(match (kernel.ctx.get_type(ty.base()), value) {
        (Some(Type::Integer(8)), Value::Int(n)) => (n as i8).to_le_bytes().to_vec(),
        (Some(Type::Integer(16)), Value::Int(n)) => (n as i16).to_le_bytes().to_vec(),
        (Some(Type::Integer(32)), Value::Int(n)) => (n as i32).to_le_bytes().to_vec(),
        (Some(Type::Integer(64) | Type::Index), Value::Int(n)) => n.to_le_bytes().to_vec(),
        (Some(Type::Integer(1)), Value::Int(n)) => vec![(n & 1) as u8],
        (Some(Type::Float(FloatKind::F32)), Value::Float(x)) => (x as f32).to_le_bytes().to_vec(),
        (Some(Type::Float(FloatKind::F64)), Value::Float(x)) => x.to_le_bytes().to_vec(),
        _ => return Err("a kernel argument of a type the driver launch has no form for".into()),
    })
}

/// What the driver API of either vendor does, under the names each gives it.
struct Api {
    _lib: Option<Lib>,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
    free: unsafe extern "C" fn(u64) -> c_int,
    h2d: unsafe extern "C" fn(u64, *const c_void, usize) -> c_int,
    d2h: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
    load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    launch: unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> c_int,
    sync: unsafe extern "C" fn() -> c_int,
    /// Makes the device's context the current one of this thread.
    bind: Box<dyn Fn() -> c_int + Send + Sync>,
    modules: Mutex<HashMap<String, usize>>,
}

macro_rules! sym {
    ($lib:expr, $name:expr) => {
        // SAFETY: the symbol has the signature of the driver API it is named for
        unsafe { std::mem::transmute($lib.sym($name)?) }
    };
}

impl Api {
    fn run(&self, kernel: &Kernel<'_>, compiled: &Compiled, image: &[u8]) -> Result<bool, String> {
        let check = |code: c_int, what: &str| if code == 0 { Ok(()) } else { Err(format!("{what} failed with driver error {code}")) };
        check((self.bind)(), "making the device's context current")?;
        let function = {
            let mut modules = self.modules.lock().expect("not poisoned");
            let key = compiled.llvm.clone();
            let module = match modules.get(&key) {
                Some(&m) => m as *mut c_void,
                None => {
                    let mut m = std::ptr::null_mut();
                    // (PTX is text and must end in a NUL; a code object is read by its size)
                    // SAFETY: `image` is a module image the driver reads
                    check(unsafe { (self.load)(&mut m, image.as_ptr() as *const c_void) }, "loading the kernel")?;
                    modules.insert(key, m as usize);
                    m
                }
            };
            let mut f = std::ptr::null_mut();
            let name = CString::new(compiled.name.as_str()).expect("a name without NUL");
            // SAFETY: a loaded module and a NUL-terminated name
            check(unsafe { (self.function)(&mut f, module, name.as_ptr()) }, "finding the kernel")?;
            f
        };
        // device memory for each buffer, filled from the host
        let mut device: Vec<u64> = Vec::new();
        let result = (|| -> Result<(), String> {
            for b in &kernel.buffers {
                let mut p = 0u64;
                // SAFETY: an out pointer and a size
                check(unsafe { (self.alloc)(&mut p, b.bytes.max(1)) }, "allocating device memory")?;
                device.push(p);
                // SAFETY: the launch gave this address and size as memory the program owns
                check(unsafe { (self.h2d)(p, b.address as *const c_void, b.bytes) }, "copying a buffer to the device")?;
            }
            // the arguments, each as its bytes (the driver reads through a pointer to each)
            let mut storage: Vec<Vec<u8>> = Vec::new();
            for a in &compiled.args {
                storage.push(match a {
                    Arg::Buffer(i) => device[*i].to_le_bytes().to_vec(),
                    Arg::Scalar(v) => scalar_bytes(kernel, *v)?,
                });
            }
            let mut pointers: Vec<*mut c_void> = storage.iter_mut().map(|s| s.as_mut_ptr() as *mut c_void).collect();
            let (g, b) = (kernel.grid, kernel.block);
            // SAFETY: a function of this module, sizes the launch checked, and pointers to argument values that live until the call returns
            check(
                unsafe {
                    (self.launch)(function, g[0] as c_uint, g[1] as c_uint, g[2] as c_uint, b[0] as c_uint, b[1] as c_uint, b[2] as c_uint, 0, std::ptr::null_mut(), pointers.as_mut_ptr(), std::ptr::null_mut())
                },
                "launching the kernel",
            )?;
            // SAFETY: waits for the device
            check(unsafe { (self.sync)() }, "running the kernel")?;
            for ((b, &p), &written) in kernel.buffers.iter().zip(&device).zip(&compiled.written) {
                if !written {
                    continue;
                }
                // SAFETY: the host memory the launch gave
                check(unsafe { (self.d2h)(b.address as *mut c_void, p, b.bytes) }, "copying a buffer back")?;
            }
            Ok(())
        })();
        for p in device {
            // SAFETY: made above
            unsafe { (self.free)(p) };
        }
        result.map(|()| true)
    }
}

struct Probed {
    api: Api,
    target: TargetSpec,
}

fn args_scalar_ok(kernel: &Kernel<'_>, compiled: &Compiled) -> bool {
    compiled.args.iter().all(|a| match a {
        Arg::Buffer(_) => true,
        Arg::Scalar(v) => scalar_bytes(kernel, *v).is_ok(),
    })
}

// ── CUDA ─────────────────────────────────────────────────────────────────────

/// NVIDIA GPUs through the CUDA driver (`libcuda`).
#[derive(Default)]
pub struct Cuda {
    gpu: OnceLock<Option<Probed>>,
}

fn probe_cuda() -> Option<Probed> {
    let lib = Lib::open(&["libcuda.so.1", "libcuda.so", "libcuda.dylib", "nvcuda.dll"])?;
    let init: unsafe extern "C" fn(c_uint) -> c_int = sym!(lib, "cuInit");
    let count: unsafe extern "C" fn(*mut c_int) -> c_int = sym!(lib, "cuDeviceGetCount");
    let get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = sym!(lib, "cuDeviceGet");
    let attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int = sym!(lib, "cuDeviceGetAttribute");
    let create: unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int = sym!(lib, "cuCtxCreate_v2");
    let set_current: unsafe extern "C" fn(*mut c_void) -> c_int = sym!(lib, "cuCtxSetCurrent");
    let (target, context) = {
        // SAFETY: the driver API, in its documented order
        unsafe {
            if init(0) != 0 {
                return None;
            }
            let mut n = 0;
            if count(&mut n) != 0 || n < 1 {
                return None;
            }
            let mut dev = 0;
            if get(&mut dev, 0) != 0 {
                return None;
            }
            // 75 and 76: the compute capability
            let (mut major, mut minor) = (0, 0);
            attribute(&mut major, 75, dev);
            attribute(&mut minor, 76, dev);
            let mut context = std::ptr::null_mut();
            if create(&mut context, 0, dev) != 0 {
                return None;
            }
            let target: TargetSpec = format!("nvptx64-nvidia-cuda:sm_{major}{minor}").parse().ok()?;
            (target, context as usize)
        }
    };
    {
        let api = Api {
            alloc: sym!(lib, "cuMemAlloc_v2"),
            free: sym!(lib, "cuMemFree_v2"),
            h2d: sym!(lib, "cuMemcpyHtoD_v2"),
            d2h: sym!(lib, "cuMemcpyDtoH_v2"),
            load: sym!(lib, "cuModuleLoadData"),
            function: sym!(lib, "cuModuleGetFunction"),
            launch: sym!(lib, "cuLaunchKernel"),
            sync: sym!(lib, "cuCtxSynchronize"),
            // SAFETY: a context made above
            bind: Box::new(move || unsafe { set_current(context as *mut c_void) }),
            _lib: Some(lib),
            modules: Mutex::new(HashMap::new()),
        };
        Some(Probed { api, target })
    }
}

impl Cuda {
    fn gpu(&self) -> Option<&Probed> {
        self.gpu.get_or_init(probe_cuda).as_ref()
    }
}

impl Device for Cuda {
    fn target(&self) -> Option<TargetSpec> {
        self.gpu().map(|g| g.target.clone())
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        let Some(gpu) = self.gpu() else {
            return Ok(false);
        };
        let Ok(compiled) = crate::compile(kernel, &gpu.target) else {
            return Ok(false);
        };
        if compiled.arch != crate::Arch::Nvptx || !args_scalar_ok(kernel, &compiled) {
            return Ok(false);
        }
        // (the driver reads PTX as a C string)
        let mut ptx = compiled.assembly.clone().into_bytes();
        ptx.push(0);
        gpu.api.run(kernel, &compiled, &ptx)
    }

    fn info(&self) -> dark_lang_dil::vm::gpu::DeviceInfo {
        let name = self
            .gpu()
            .map(|g| format!("NVIDIA CUDA ({})", g.target.cpu))
            .unwrap_or_else(|| String::from("NVIDIA CUDA"));
        dark_lang_dil::vm::gpu::DeviceInfo {
            name,
            backend: dark_lang_dil::vm::gpu::DeviceBackend::Cuda,
            kind: dark_lang_dil::vm::gpu::DeviceKind::Discrete,
            unified_memory: false,
            total_memory: 0,
            max_threads_per_block: 1024,
            max_block_dim: [1024, 1024, 64],
            max_grid_dim: [u32::MAX, 65535, 65535],
            shared_mem_per_block: 49152,
            subgroup_size: 32,
            compute_units: 1,
            has_f16: true,
            has_f64: true,
            has_mma: true,
        }
    }
}

// ── HIP ──────────────────────────────────────────────────────────────────────

/// AMD GPUs through HIP (`libamdhip64`). The chip is `DARK_AMD_ARCH` (`gfx942`) when set, else `gfx90a`: HIP's way to ask is a struct that changes with
/// the version. The kernel's object file is linked into a code object with `ld.lld` (found on `PATH`, or `DARK_LLD`).
#[derive(Default)]
pub struct Hip {
    gpu: OnceLock<Option<Probed>>,
}

fn probe_hip() -> Option<Probed> {
    let lib = Lib::open(&["libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5", "amdhip64.dll"])?;
    let init: unsafe extern "C" fn(c_uint) -> c_int = sym!(lib, "hipInit");
    let count: unsafe extern "C" fn(*mut c_int) -> c_int = sym!(lib, "hipGetDeviceCount");
    let set_device: unsafe extern "C" fn(c_int) -> c_int = sym!(lib, "hipSetDevice");
    // SAFETY: the runtime API, in its documented order
    unsafe {
        if init(0) != 0 {
            return None;
        }
        let mut n = 0;
        if count(&mut n) != 0 || n < 1 {
            return None;
        }
    }
    let arch = std::env::var("DARK_AMD_ARCH").unwrap_or_else(|_| "gfx90a".to_owned());
    let target: TargetSpec = format!("amdgcn-amd-amdhsa:{arch}").parse().ok()?;
    let api = Api {
        alloc: sym!(lib, "hipMalloc"),
        free: sym!(lib, "hipFree"),
        h2d: sym!(lib, "hipMemcpyHtoD"),
        d2h: sym!(lib, "hipMemcpyDtoH"),
        load: sym!(lib, "hipModuleLoadData"),
        function: sym!(lib, "hipModuleGetFunction"),
        launch: sym!(lib, "hipModuleLaunchKernel"),
        sync: sym!(lib, "hipDeviceSynchronize"),
        // SAFETY: device 0 exists (counted above)
        bind: Box::new(move || unsafe { set_device(0) }),
        _lib: Some(lib),
        modules: Mutex::new(HashMap::new()),
    };
    Some(Probed { api, target })
}

impl Hip {
    fn gpu(&self) -> Option<&Probed> {
        self.gpu.get_or_init(probe_hip).as_ref()
    }
}

/// A code object from an object file: `ld.lld -shared`.
fn link(object: &[u8]) -> Result<Vec<u8>, String> {
    let dir = std::env::temp_dir().join(format!("dark-hip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (input, output) = (dir.join("kernel.o"), dir.join("kernel.hsaco"));
    std::fs::write(&input, object).map_err(|e| e.to_string())?;
    let lld = std::env::var("DARK_LLD").unwrap_or_else(|_| "ld.lld".to_owned());
    let status = std::process::Command::new(&lld)
        .args(["-shared", "-o"])
        .arg(&output)
        .arg(&input)
        .status()
        .map_err(|e| format!("`{lld}` is needed to make a code object for AMD: {e}"))?;
    if !status.success() {
        return Err("`ld.lld` could not link the kernel".into());
    }
    let image = std::fs::read(&output).map_err(|e| e.to_string());
    let _ = std::fs::remove_dir_all(&dir);
    image
}

impl Device for Hip {
    fn target(&self) -> Option<TargetSpec> {
        self.gpu().map(|g| g.target.clone())
    }

    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
        let Some(gpu) = self.gpu() else {
            return Ok(false);
        };
        let Ok(compiled) = crate::compile(kernel, &gpu.target) else {
            return Ok(false);
        };
        if compiled.arch != crate::Arch::Amdgcn || !args_scalar_ok(kernel, &compiled) {
            return Ok(false);
        }
        let image = link(&crate::object(&compiled, &compiled.cpu)?)?;
        gpu.api.run(kernel, &compiled, &image)
    }

    fn info(&self) -> dark_lang_dil::vm::gpu::DeviceInfo {
        let name = self
            .gpu()
            .map(|g| format!("AMD ROCm ({})", g.target.cpu))
            .unwrap_or_else(|| String::from("AMD ROCm"));
        dark_lang_dil::vm::gpu::DeviceInfo {
            name,
            backend: dark_lang_dil::vm::gpu::DeviceBackend::Rocm,
            kind: dark_lang_dil::vm::gpu::DeviceKind::Discrete,
            unified_memory: false,
            total_memory: 0,
            max_threads_per_block: 1024,
            max_block_dim: [1024, 1024, 64],
            max_grid_dim: [u32::MAX, 65535, 65535],
            shared_mem_per_block: 65536,
            subgroup_size: 64,
            compute_units: 1,
            has_f16: true,
            has_f64: true,
            has_mma: true,
        }
    }
}

/// Adds the NVIDIA and AMD drivers (each found when a kernel is first launched) to the VM, to be tried before the CPU.
pub fn install(vm: &dark_lang_dil::vm::Vm) {
    vm.add_gpu_device(std::sync::Arc::new(Cuda::default()));
    vm.add_gpu_device(std::sync::Arc::new(Hip::default()));
}

#[cfg(test)]
mod tests {
    //! The marshaling of a launch (device memory made and filled, arguments as pointers to their bytes, only what the kernel writes copied back) against a
    //! driver made of Rust functions: no GPU is needed to check what the code does around the calls.

    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use dark_lang_dil::vm::Vm;

    static SCALAR: AtomicU32 = AtomicU32::new(0);
    static MODULES: AtomicU32 = AtomicU32::new(0);

    unsafe extern "C" fn alloc(out: *mut u64, n: usize) -> c_int {
        let block = vec![0u8; n.max(8)].into_boxed_slice();
        // SAFETY: an out pointer the API gives
        unsafe { *out = Box::leak(block).as_mut_ptr() as u64 };
        0
    }
    unsafe extern "C" fn free(_: u64) -> c_int {
        0
    }
    unsafe extern "C" fn h2d(dst: u64, src: *const c_void, n: usize) -> c_int {
        // SAFETY: the sizes the launch gave
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        0
    }
    unsafe extern "C" fn d2h(dst: *mut c_void, src: u64, n: usize) -> c_int {
        // SAFETY: as above
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        0
    }
    unsafe extern "C" fn load(out: *mut *mut c_void, _image: *const c_void) -> c_int {
        MODULES.fetch_add(1, Ordering::SeqCst);
        // SAFETY: an out pointer
        unsafe { *out = 1 as *mut c_void };
        0
    }
    unsafe extern "C" fn function(out: *mut *mut c_void, _m: *mut c_void, _name: *const c_char) -> c_int {
        // SAFETY: an out pointer
        unsafe { *out = 2 as *mut c_void };
        0
    }
    /// A "kernel" that writes 0xFFFFFFFF into the first word of both buffers and notes the scalar it was given.
    unsafe extern "C" fn launch(_f: *mut c_void, _gx: c_uint, _gy: c_uint, _gz: c_uint, bx: c_uint, _by: c_uint, _bz: c_uint, _shared: c_uint, _s: *mut c_void, params: *mut *mut c_void, _extra: *mut *mut c_void) -> c_int {
        assert_eq!(bx, 4);
        // SAFETY: the pointers are those of the arguments: two device addresses and an f32
        unsafe {
            for i in 0..2 {
                let device = *(*params.add(i) as *const u64);
                *(device as *mut u32) = 0xFFFF_FFFF;
            }
            SCALAR.store(*(*params.add(2) as *const u32), Ordering::SeqCst);
        }
        0
    }
    unsafe extern "C" fn sync() -> c_int {
        0
    }

    struct Fake;

    impl Device for Fake {
        fn target(&self) -> Option<TargetSpec> {
            "nvptx64-nvidia-cuda:sm_80".parse().ok()
        }

        fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
            let api = Api {
                _lib: None,
                alloc,
                free,
                h2d,
                d2h,
                load,
                function,
                launch,
                sync,
                bind: Box::new(|| 0),
                modules: Mutex::new(HashMap::new()),
            };
            let compiled = crate::compile(kernel, &self.target().unwrap())?;
            let mut ptx = compiled.assembly.clone().into_bytes();
            ptx.push(0);
            api.run(kernel, &compiled, &ptx)?;
            // the same kernel again finds its module in the cache
            api.run(kernel, &compiled, &ptx)
        }
    }

    #[test]
    fn a_launch_copies_buffers_in_passes_arguments_and_copies_back_only_what_is_written() {
        let source = "
func.func @run() -> i32 {
  %bytes = arith.constant 64 : index
  %x = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %y = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  %a = arith.constant 2.5 : f32
  %f1 = arith.constant 1.0 : f32
  llvm.store %f1, %x : f32, !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%four, %one, %one) buffers(%x[%bytes], %y[%bytes]) {
    %v = llvm.load %x : !llvm.ptr -> f32
    %scaled = arith.mulf %a, %v : f32
    llvm.store %scaled, %y : f32, !llvm.ptr
  }
  %px = llvm.load %x : !llvm.ptr -> i32
  %py = llvm.load %y : !llvm.ptr -> i32
  %r = arith.xori %px, %py : i32
  func.return %r : i32
}";
        let vm = Vm::new();
        vm.add_gpu_device(std::sync::Arc::new(Fake));
        vm.add_source(source).unwrap();
        // x (only read) keeps 1.0 = 0x3F800000 although the "device" wrote its copy; y (written) is what the device left, 0xFFFFFFFF
        assert_eq!(vm.call("run", &[]), Ok(Value::Int(0xFFFF_FFFFu32 as i64 ^ 0x3F80_0000)));
        // the scalar went by its bytes
        assert_eq!(SCALAR.load(Ordering::SeqCst), 2.5f32.to_bits());
        // the PTX was loaded once for the two launches
        assert_eq!(MODULES.load(Ordering::SeqCst), 1);
    }
}
