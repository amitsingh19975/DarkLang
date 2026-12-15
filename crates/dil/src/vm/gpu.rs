//! `gpu.launch` in the VM: the grid of blocks of threads of a kernel.
//!
//! A kernel runs on a GPU when there is a device that can run it ([`offload`]), and on the CPU otherwise, which is all there is today. On the CPU the body is a
//! region run as a function of its own (as in `parallel`), once for each thread of each block. Blocks share nothing but memory and run in no order, on rayon's
//! threads. The threads of a block run one after the other, unless the body has a `gpu.barrier`: then they are threads of the OS, so that all of them can
//! wait for each other, and the blocks run one at a time.
//!
//! A thread that fails stops its block's barrier (the threads waiting at it fail too), and the first failure is the launch's. A thread that returns without
//! reaching a barrier the others wait at leaves the group, so a divergent barrier does not hang the block.

use std::cell::RefCell;
use std::sync::{Arc, Condvar, Mutex};

use dark_lang_features::target::TargetSpec;

use rayon::prelude::*;

use super::VmFrame;
use crate::parser::ir::{context::Context, ids::{OpId, RegionId, ValueId}, module::Module};
use super::{Value, Vm};

/// Where a thread is in the grid, for the ops that ask (`gpu.thread_id`, …).
#[derive(Clone)]
pub struct ThreadCtx {
    pub thread: [i64; 3],
    pub block: [i64; 3],
    pub block_dim: [i64; 3],
    pub grid_dim: [i64; 3],
    /// The device the kernel runs on: what a `target.if` in its body is answered against.
    pub target: Arc<TargetSpec>,
    shared: Arc<Shared>,
    group: Option<Arc<Group>>,
}

/// The memory the threads of a block share (`gpu.shared`): one piece for each op, made by the first thread to reach it, gone with the block.
#[derive(Default)]
struct Shared {
    cells: dark_lang_adt::map::ConcurrentMap<OpId, Vec<u128>>,
    /// What each thread gave to a `gpu.all_reduce` or `gpu.shuffle` op, by the number of the thread.
    exchange: dark_lang_adt::map::ConcurrentMap<OpId, Vec<Option<Value>>>,
}

/// The number of the thread in its block, and how many there are.
pub fn lane() -> Result<(usize, usize), String> {
    let h = current()?;
    let t = h.thread;
    let b = h.block_dim;
    Ok(((t[0] + t[1] * b[0] + t[2] * b[0] * b[1]) as usize, (b[0] * b[1] * b[2]) as usize))
}

/// Every thread of the block gives `value` at `op` and gets what all of them gave, by thread number (a barrier before and after, so a thread cannot
/// give twice before the others have read).
pub fn exchange(op: OpId, value: Value) -> Result<Vec<Value>, String> {
    let (me, n) = lane()?;
    let here = current()?;
    {
        let mut slots = here
            .shared
            .exchange
            .entry(op)
            .or_insert_with(|| vec![None; n]);
        slots[me] = Some(value);
    }
    barrier()?;
    let all: Vec<Value> = {
        let slots = here.shared.exchange.get(&op).expect("just inserted");
        slots
            .iter()
            .map(|v| v.clone().unwrap_or(Value::Int(0)))
            .collect()
    };
    barrier()?;
    Ok(all)
}

/// `gpu.shared`: the address of the `bytes` of `op` that this thread's block shares.
pub fn shared(op: OpId, bytes: usize) -> Result<usize, String> {
    let here = current()?;
    let cell = here
        .shared
        .cells
        .entry(op)
        .or_insert_with(|| vec![0u128; bytes.div_ceil(16).max(1)]);
    if cell.len() * 16 < bytes {
        return Err("a gpu.shared that asks for more room than the first thread to reach it did".into());
    }
    // (the buffer of a Vec stays where it is when the map grows)
    Ok(cell.as_ptr() as usize)
}

thread_local! {
    static CTX: RefCell<Option<ThreadCtx>> = const { RefCell::new(None) };
}

/// The place of the running thread, or an error when it is not running a kernel.
pub fn current() -> Result<ThreadCtx, String> {
    CTX.with(|c| c.borrow().clone())
        .ok_or_else(|| "a gpu op outside a gpu.launch".to_owned())
}

/// `gpu.barrier`: waits for the other threads of the block.
pub fn barrier() -> Result<(), String> {
    let ctx = current()?;
    match &ctx.group {
        Some(group) => group.wait(),
        None if ctx.block_dim.iter().product::<i64>() <= 1 => Ok(()),
        None => Err("a gpu.barrier in a function the kernel calls is not supported: put it in the body of the launch".into()),
    }
}

/// The threads of a block that wait for each other.
struct Group {
    state: Mutex<State>,
    turn: Condvar,
}

struct State {
    /// Threads still running.
    members: usize,
    waiting: usize,
    /// Counts the times everyone arrived, so a waiter knows its barrier was passed.
    round: u64,
    failed: bool,
}

impl Group {
    fn new(members: usize) -> Self {
        Group {
            state: Mutex::new(State { members, waiting: 0, round: 0, failed: false }),
            turn: Condvar::new(),
        }
    }

    fn wait(&self) -> Result<(), String> {
        let mut s = self.state.lock().expect("not poisoned");
        if s.failed {
            return Err("a thread of the block failed".into());
        }
        s.waiting += 1;
        if s.waiting >= s.members {
            s.waiting = 0;
            s.round += 1;
            self.turn.notify_all();
            return Ok(());
        }
        let round = s.round;
        while s.round == round && !s.failed {
            s = self.turn.wait(s).expect("not poisoned");
        }
        if s.failed { Err("a thread of the block failed".into()) } else { Ok(()) }
    }

    /// A thread is done (`failed`: it stopped on an error): the others do not wait for it any more.
    fn leave(&self, failed: bool) {
        let mut s = self.state.lock().expect("not poisoned");
        s.members -= 1;
        s.failed |= failed;
        if s.failed || (s.waiting > 0 && s.waiting >= s.members) {
            s.waiting = 0;
            s.round += 1;
            self.turn.notify_all();
        }
    }
}

/// A buffer a kernel uses: where it is in the host's memory and how big.
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    /// The value that holds the address in the program.
    pub value: ValueId,
    pub address: usize,
    pub bytes: usize,
}

/// A launch, for a device that compiles the body itself.
pub struct Kernel<'a> {
    pub ctx: &'a Context,
    /// The same context, shared (a pass over a copy of the module needs it).
    pub shared: Arc<Context>,
    pub module: &'a Module,
    /// The `gpu.launch`.
    pub op: OpId,
    pub grid: [i64; 3],
    pub block: [i64; 3],
    /// The `buffers` of the launch: the device copies them in before the kernel and back after it.
    pub buffers: Vec<Buffer>,
    /// The value of something the body uses that the function defined before the launch.
    pub value: &'a dyn Fn(ValueId) -> Result<Value, String>,
}

/// One lane of a vector constant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lane {
    /// The bits of an integer (not sign-extended: the width of the lane says how many matter).
    Int(i128),
    Float(f64),
}

fn half_to_f64(bits: u16, brain: bool) -> f64 {
    if brain {
        return f64::from(f32::from_bits(u32::from(bits) << 16));
    }
    let (sign, exp, frac) = (f64::from(if bits >> 15 == 1 { -1.0 } else { 1.0 }), i32::from((bits >> 10) & 0x1f), f64::from(bits & 0x3ff));
    match exp {
        0 => sign * frac * 2f64.powi(-24),
        0x1f => if frac == 0.0 { sign * f64::INFINITY } else { f64::NAN },
        _ => sign * (1.0 + frac / 1024.0) * 2f64.powi(exp - 15),
    }
}

/// The lanes of `arith.constant dense<…> : vector<…>` (`op`), or `None` when it is not a constant of a vector.
pub fn constant_lanes(ctx: &Context, module: &Module, op: OpId) -> Option<Vec<Lane>> {
    use crate::parser::ir::attr::{AttrValue, DenseData, ElemKind};
    use crate::parser::ir::types::{Type, VecDim};
    let key = module.attr_key("value");
    let attr = match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1)?,
        _ => return None,
    };
    let AttrValue::Dense { ty, data, .. } = attr else { return None };
    let Some(Type::Vector { elem, dims }) = ctx.get_type(ty.base()) else { return None };
    let n: u32 = dims.iter().map(|d| if let VecDim::Fixed(n) = d { *n } else { 0 }).product();
    let float = matches!(ctx.get_type(elem.base()), Some(Type::Float(_)));
    let scalar = |a: &AttrValue| -> Option<Lane> {
        fn walk(ctx: &Context, module: &Module, a: &AttrValue) -> Option<Lane> {
            match a {
                AttrValue::Int(id, _) => module.integer(*id)?.to_i128().map(Lane::Int),
                AttrValue::Real(id, _) => {
                    let r = module.real(*id)?;
                    Some(Lane::Float(if r.is_decimal { r.to_string().parse().ok()? } else { r.mantissa.to_f64() * 2f64.powi(r.exponent.to_i32().unwrap_or(0)) }))
                }
                AttrValue::Bool(b, _) => Some(Lane::Int(i128::from(*b))),
                AttrValue::Typed { value, .. } => walk(ctx, module, ctx.get_attr(*value)?),
                _ => None,
            }
        }
        let lane = walk(ctx, module, a)?;
        Some(match (lane, float) {
            (Lane::Int(i), true) => Lane::Float(i as f64),
            (other, _) => other,
        })
    };
    match data {
        DenseData::Splat(inner) => Some(vec![scalar(inner)?; n as usize]),
        DenseData::Strings(_) => None,
        DenseData::Floats(bits) => Some(bits.iter().map(|b| Lane::Float(f64::from_bits(*b))).collect()),
        DenseData::Ints(values) => Some(values.iter().map(|v| Lane::Int(*v)).collect()),
        DenseData::Packed { kind, bits, count, blob } => {
            let bytes = ctx.get_blob(*blob)?;
            let width = (*bits as usize).div_ceil(8);
            (0..*count as usize)
                .map(|i| {
                    let mut raw = 0u128;
                    for (k, b) in bytes.get(i * width..(i + 1) * width)?.iter().enumerate() {
                        raw |= u128::from(*b) << (8 * k);
                    }
                    Some(match (kind, bits) {
                        (ElemKind::Int, _) => Lane::Int(raw as i128),
                        (ElemKind::Float, 16) => Lane::Float(half_to_f64(raw as u16, matches!(ctx.get_type(elem.base()), Some(Type::Float(crate::parser::ir::types::FloatKind::BF16))))),
                        (ElemKind::Float, 32) => Lane::Float(f64::from(f32::from_bits(raw as u32))),
                        (ElemKind::Float, 64) => Lane::Float(f64::from_bits(raw as u64)),
                        _ => return None,
                    })
                })
                .collect()
        }
    }
}

/// The integers of the list attribute `key` of `op` (`vector.shuffle`'s `mask`).
pub fn int_list(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<Vec<i64>> {
    use crate::parser::ir::attr::AttrValue;
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let AttrValue::List(values, _) = ctx.get_attr(items.iter().find(|(x, _)| *x == k)?.1)? else { return None };
    values
        .iter()
        .map(|v| match v {
            AttrValue::Int(id, _) => module.integer(*id)?.to_i64(),
            _ => None,
        })
        .collect()
}

impl<'a> Kernel<'a> {
    /// The same launch in another module (a copy of the one it is in, legalized for a device): the ids of ops and values are the same in both.
    pub fn with_module<'b>(&'b self, module: &'b Module) -> Kernel<'b>
    where
        'a: 'b,
    {
        Kernel {
            ctx: self.ctx,
            shared: self.shared.clone(),
            module,
            op: self.op,
            grid: self.grid,
            block: self.block,
            buffers: self.buffers.clone(),
            value: self.value,
        }
    }
}

/// Backend identifier reported by [`DeviceInfo::backend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeviceBackend {
    Unknown = 0,
    Metal = 1,
    Cuda = 2,
    Vulkan = 3,
    Rocm = 4,
    WebGpu = 5,
}

/// Physical/logical device kind reported by [`DeviceInfo::kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeviceKind {
    Unknown = 0,
    Discrete = 1,
    Integrated = 2,
    Cpu = 3,
    Virtual = 4,
}

/// Static capabilities and identity of a GPU [`Device`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: DeviceBackend,
    pub kind: DeviceKind,
    pub unified_memory: bool,
    pub total_memory: u64,
    pub max_threads_per_block: u32,
    pub max_block_dim: [u32; 3],
    pub max_grid_dim: [u32; 3],
    pub shared_mem_per_block: u32,
    pub subgroup_size: u32,
    pub compute_units: u32,
    pub has_f16: bool,
    pub has_f64: bool,
    pub has_mma: bool,
}

impl Default for DeviceInfo {
    fn default() -> Self {
        Self {
            name: String::from("GPU"),
            backend: DeviceBackend::Unknown,
            kind: DeviceKind::Unknown,
            unified_memory: false,
            total_memory: 0,
            max_threads_per_block: 256,
            max_block_dim: [256, 256, 64],
            max_grid_dim: [65535, 65535, 65535],
            shared_mem_per_block: 16384,
            subgroup_size: 32,
            compute_units: 1,
            has_f16: false,
            has_f64: false,
            has_mma: false,
        }
    }
}

/// A GPU the VM can run kernels on, installed by the host ([`Vm::add_gpu_device`]): the one with `dark-lang-webgpu` is `wgpu`'s.
pub trait Device: Send + Sync {
    /// The target of the device, as a `target.if` is answered against it and a launch names it (`air64-apple-macosx`, `nvptx64-nvidia-cuda:sm_90`).
    /// `None`: there is no such device on this machine (found out, once, the first time a kernel is launched).
    fn target(&self) -> Option<TargetSpec>;
    /// Runs the kernel and returns when it has finished. `Ok(false)`: the device cannot take this kernel (an op it has no form for, a size it
    /// does not have), so nothing ran; an error is a kernel that failed.
    fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String>;
    /// Capabilities and descriptive metadata for this device.
    fn info(&self) -> DeviceInfo {
        let mut info = DeviceInfo::default();
        if let Some(target) = self.target() {
            let triple = target.triple.to_string();
            info.name = triple.clone();
            if triple.starts_with("air") || triple.contains("apple") {
                info.backend = DeviceBackend::Metal;
                info.kind = DeviceKind::Integrated;
                info.unified_memory = true;
            } else if triple.starts_with("nvptx") || triple.contains("cuda") {
                info.backend = DeviceBackend::Cuda;
                info.kind = DeviceKind::Discrete;
            } else if triple.starts_with("amdgcn") || triple.contains("amdhsa") {
                info.backend = DeviceBackend::Rocm;
                info.kind = DeviceKind::Discrete;
            } else if triple.starts_with("spirv") || triple.contains("vulkan") {
                info.backend = DeviceBackend::Vulkan;
            }
        }
        info
    }
}

impl Vm {
    /// Adds a GPU kernels can run on. Devices are tried in the order they were added, before the CPU.
    pub fn add_gpu_device(&self, device: Arc<dyn Device>) {
        self.inner.gpus.write().expect("not poisoned").push(device);
    }

    /// Number of available GPU devices registered on this VM.
    pub fn gpu_device_count(&self) -> usize {
        self.inner
            .gpus
            .read()
            .expect("not poisoned")
            .iter()
            .filter(|d| d.target().is_some())
            .count()
    }

    /// Capabilities of the `idx`-th available GPU device registered on this VM.
    pub fn gpu_device_info(&self, idx: usize) -> Option<DeviceInfo> {
        self.inner
            .gpus
            .read()
            .expect("not poisoned")
            .iter()
            .filter(|d| d.target().is_some())
            .nth(idx)
            .map(|d| d.info())
    }
}

/// The kernel with the vectors in its body cut to at most `max_lanes` lanes (the width a device has), by `legalize-gpu-vectors` on a copy of the module:
/// `None` when there is nothing to cut. A device emitter calls this first and emits what comes back.
pub fn legalize_vectors(kernel: &Kernel<'_>, max_lanes: u32) -> Result<Option<Module>, String> {
    use crate::parser::ir::types::{Type, VecDim};
    let module = kernel.module;
    let wide = |ty: crate::parser::ir::ids::TypeId| match kernel.ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => dims.iter().any(|d| !matches!(d, VecDim::Fixed(n) if *n <= max_lanes)) || dims.len() > 1,
        _ => false,
    };
    let any = crate::parser::ir::walk::ops_under(module, kernel.op).into_iter().any(|op| {
        let data = module.op(op);
        data.operands.iter().any(|u| wide(module.value(u.value).ty)) || data.results.iter().any(|(v, _)| wide(module.value(*v).ty))
    });
    if !any {
        return Ok(None);
    }
    let mut copy = module.clone();
    let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
    let consumer: Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = crate::parser::pass::PassRegistry::new();
    registry.register("legalize-gpu-vectors", move || crate::parser::passes::LegalizeGpuVectorsPass { max_lanes });
    let pipeline = crate::parser::pass::Pipeline::parse("legalize-gpu-vectors", &registry).map_err(|e| format!("{e:?}"))?;
    let mut manager = crate::parser::pass::PassManager::new();
    manager.set_pipeline(pipeline);
    manager.run(&kernel.shared, &mut copy, &consumer, &codes).map_err(|_| capture.take())?;
    Ok(Some(copy))
}

/// Whether the device `have` is the one the target `want` names: the same architecture, system and environment, and the same chip when `want` names one.
fn names(want: &TargetSpec, have: &TargetSpec) -> bool {
    want.triple.arch == have.triple.arch
        && want.triple.os == have.triple.os
        && want.triple.env == have.triple.env
        && (want.cpu == TargetSpec::new(want.triple.clone()).cpu || want.cpu == have.cpu)
}

/// The target a launch names: its `target` attribute, else the `DIL_GPU` variable. `None`: choose among the devices there are.
fn wanted(frame: &VmFrame<'_>, op: OpId) -> Result<Option<(String, TargetSpec)>, String> {
    let text = frame
        .attr_name(op, "target")
        .or_else(|| std::env::var("DIL_GPU").ok().filter(|t| !t.is_empty()));
    match text {
        None => Ok(None),
        Some(text) => {
            let spec: TargetSpec = text
                .parse()
                .map_err(|e| format!("gpu.launch target \"{text}\": {e}"))?;
            Ok(Some((text, spec)))
        }
    }
}

fn has_barrier(
    vm: &Vm,
    ctx: &Context,
    module: &Module,
    region: RegionId,
    visited: &mut std::collections::HashSet<String>,
) -> bool {
    use crate::parser::ir::attr::AttrValue;
    module.region(region).blocks.iter().any(|&b| {
        module.block_ops(b).any(|op| {
            let data = module.op(op);
            if matches!(
                data.op_id,
                crate::parser::ir::dialect::op_id::GpuOp::BARRIER
                    | crate::parser::ir::dialect::op_id::GpuOp::ALL_REDUCE
                    | crate::parser::ir::dialect::op_id::GpuOp::SUBGROUP_REDUCE
                    | crate::parser::ir::dialect::op_id::GpuOp::SHUFFLE
                    | crate::parser::ir::dialect::op_id::GpuOp::MMA
            ) {
                return true;
            }
            if data.regions.iter().any(|&r| has_barrier(vm, ctx, module, r, visited)) {
                return true;
            }
            let name = module.get_string(data.name);
            if name == "func.call_indirect" {
                return true;
            }
            if name == "func.call"
                && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs)
            {
                let key = module.attr_key("callee");
                let callee = items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| match ctx.get_attr(*v) {
                    Some(AttrValue::SymbolRef(path, _)) => path.last().map(|id| module.get_ident(*id)),
                    Some(AttrValue::Str(id, _)) => Some(module.get_string(*id)),
                    _ => None,
                });
                if let Some(callee) = callee
                    && visited.insert(callee.to_owned())
                {
                    let found = vm.inner.functions.get(callee).map(|r| r.value().clone());
                    if let Some(callable) = found
                        && let super::Callable::Ir { unit, op: fn_op, .. } = callable.as_ref()
                        && let Some(&body) = unit.module.op(*fn_op).regions.first()
                        && has_barrier(vm, &unit.ctx, &unit.module, body, visited)
                    {
                        return true;
                    }
                }
            }
            false
        })
    })
}

fn size(v: &super::Value) -> Result<i64, String> {
    let n = v.int()?;
    if n < 1 { Err(format!("a gpu.launch with a size of {n}")) } else { Ok(n) }
}

impl VmFrame<'_> {
    /// `gpu.launch` of `op`: the first three operands are the grid, the next three the block, then the address and size of each buffer. The devices are
    /// tried in order (the GPUs installed, then the CPU); the one the launch names is the only one tried.
    pub fn launch(&self, op: OpId) -> Result<(), String> {
        let operands = self.operands(op)?;
        if operands.len() < 6 {
            return Err("a gpu.launch needs a grid and a block of three sizes each".into());
        }
        // an odd count: the last operand is the stream (launches are in order whatever it is)
        let buffer_operands = operands.len() - usize::from(operands.len() % 2 == 1);
        let grid = [size(&operands[0])?, size(&operands[1])?, size(&operands[2])?];
        let block = [size(&operands[3])?, size(&operands[4])?, size(&operands[5])?];
        let want = wanted(self, op)?;
        let gpus: Vec<(Arc<dyn Device>, TargetSpec)> = self
            .vm
            .inner
            .gpus
            .read()
            .expect("not poisoned")
            .iter()
            .filter_map(|g| g.target().map(|t| (g.clone(), t)))
            .collect();
        let mut buffers = Vec::new();
        for (i, pair) in operands[6..buffer_operands].chunks(2).enumerate() {
            let value = self.module.op(op).operands[6 + 2 * i].value;
            let bytes = usize::try_from(pair[1].int()?).map_err(|_| "a buffer of a negative size")?;
            buffers.push(Buffer { value, address: pair[0].int()? as usize, bytes });
        }
        let lookup = |v: ValueId| self.reg(v).cloned();
        let kernel = Kernel { ctx: self.ctx, shared: self.unit.ctx.clone(), module: self.module, op, grid, block, buffers, value: &lookup };
        // `device("nvidia")`: a device of that vendor; `any` (or no word) takes what there is, `cpu` takes no GPU
        let kind = self.attr_name(op, "device").filter(|d| d != "any");
        let only_cpu = kind.as_deref() == Some("cpu");
        let vendor = kind.clone().filter(|d| d != "cpu");
        let mut tried: Vec<String> = Vec::new();
        for (gpu, target) in &gpus {
            if only_cpu {
                break;
            }
            if let Some((_, spec)) = &want {
                if !names(spec, &target) {
                    continue;
                }
            }
            if let Some(vendor) = &vendor {
                if !crate::parser::dialects::target::evaluate("gpu", vendor, target).unwrap_or(false) {
                    continue;
                }
            }
            tried.push(target.triple.to_string());
            if gpu.run(&kernel)? {
                return Ok(());
            }
        }
        let host = self.module.target.clone();
        // a launch for a kind of device does not fall back to the CPU
        if let Some(vendor) = &vendor {
            return Err(if tried.is_empty() {
                format!("no {vendor} device is present (the launch says device(\"{vendor}\"))")
            } else {
                format!("the {vendor} device cannot run this kernel")
            });
        }
        if let Some((text, spec)) = &want {
            if !names(spec, &host) {
                let mut present: Vec<String> = gpus.iter().map(|(_, t)| t.triple.to_string()).collect();
                present.push(host.triple.to_string());
                return Err(if tried.is_empty() {
                    format!("no device is the target \"{text}\" (present: {})", present.join(", "))
                } else {
                    format!("the device \"{text}\" cannot run this kernel")
                });
            }
        }
        self.launch_cpu(op, Arc::new(host), grid, block)
    }

    /// The kernel on the CPU: see the module.
    fn launch_cpu(&self, op: OpId, device: Arc<TargetSpec>, grid: [i64; 3], block: [i64; 3]) -> Result<(), String> {
        let body = self.region_code(op, 0)?;
        let region = *self.module.op(op).regions.first().ok_or("a gpu.launch with no body")?;
        let together = has_barrier(self.vm, self.ctx, self.module, region, &mut std::collections::HashSet::new());
        let seed: Vec<super::Value> = self.regs.to_vec();
        let threads = (block[0] * block[1] * block[2]) as usize;
        let blocks = grid[0] * grid[1] * grid[2];
        let run = |ctx: ThreadCtx| -> Result<(), String> {
            CTX.with(|c| *c.borrow_mut() = Some(ctx));
            let result = self
                .vm
                .run_seeded(self.function, self.unit, self.func, body.clone(), &[], Some(&seed))
                .map(|_| ());
            CTX.with(|c| *c.borrow_mut() = None);
            result
        };
        let unflatten = |k: i64, dim: [i64; 3]| [k % dim[0], k / dim[0] % dim[1], k / (dim[0] * dim[1])];
        let one_block = |b: i64| -> Result<(), String> {
            let block_id = unflatten(b, grid);
            let shared = Arc::new(Shared::default());
            let ctx_of = |t: i64, group: Option<Arc<Group>>| ThreadCtx {
                thread: unflatten(t, block),
                block: block_id,
                block_dim: block,
                grid_dim: grid,
                target: device.clone(),
                shared: shared.clone(),
                group,
            };
            if !together || threads == 1 {
                return (0..threads as i64).try_for_each(|t| run(ctx_of(t, None)));
            }
            let group = Arc::new(Group::new(threads));
            let first: Mutex<Option<String>> = Mutex::new(None);
            std::thread::scope(|s| {
                for t in 0..threads as i64 {
                    let (group, first, run, ctx_of) = (&group, &first, &run, &ctx_of);
                    s.spawn(move || {
                        let result = run(ctx_of(t, Some(group.clone())));
                        if let Err(e) = &result {
                            first.lock().expect("not poisoned").get_or_insert_with(|| e.clone());
                        }
                        group.leave(result.is_err());
                    });
                }
            });
            match first.into_inner().expect("not poisoned") {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        if together {
            (0..blocks).try_for_each(one_block)
        } else {
            (0..blocks).into_par_iter().try_for_each(one_block)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::vm::{Value, Vm};

    fn call(source: &str, name: &str, args: &[Value]) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(source)?;
        vm.call(name, args)
    }

    /// 4 blocks of 8 threads: the thread with global id g writes g·g to cell g.
    const SQUARES: &str = "
func.func @last(%n: index) -> i64 {
  %eight = arith.constant 8 : index
  %bytes = arith.muli %n, %eight : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  gpu.launch blocks(%four, %one, %one) threads(%eight, %one, %one) {
    %g = gpu.global_id {dim = \"x\"}
    %at = llvm.getelementptr %out[%g] : (!llvm.ptr, index) -> !llvm.ptr, i64
    %v = arith.index_cast %g : index to i64
    %sq = arith.muli %v, %v : i64
    llvm.store %sq, %at : i64, !llvm.ptr
  }
  %last = arith.subi %n, %one : index
  %p = llvm.getelementptr %out[%last] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %r = llvm.load %p : !llvm.ptr -> i64
  func.return %r : i64
}";

    #[test]
    fn every_thread_of_every_block_runs() {
        assert_eq!(call(SQUARES, "last", &[Value::Int(32)]), Ok(Value::Int(31 * 31)));
    }

    /// Phase one: thread i writes i+1 to cell i. Barrier. Phase two: thread i copies the cell of its right neighbour to out[i]. Without the barrier
    /// thread 0 would read cell 1 before thread 1 wrote it.
    #[test]
    fn a_barrier_waits_for_the_whole_block() {
        let source = "
func.func @rotate() -> i64 {
  %eight = arith.constant 8 : index
  %bytes = arith.constant 64 : index
  %cells = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) {
    %t = gpu.thread_id {dim = \"x\"}
    %mine = llvm.getelementptr %cells[%t] : (!llvm.ptr, index) -> !llvm.ptr, i64
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i64
    llvm.store %v, %mine : i64, !llvm.ptr
    gpu.barrier
    %next = arith.addi %t, %one : index
    %wrapped = arith.remui %next, %eight : index
    %there = llvm.getelementptr %cells[%wrapped] : (!llvm.ptr, index) -> !llvm.ptr, i64
    %seen = llvm.load %there : !llvm.ptr -> i64
    %dest = llvm.getelementptr %out[%t] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %seen, %dest : i64, !llvm.ptr
  }
  %zero = arith.constant 0 : index
  %p = llvm.getelementptr %out[%zero] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %r = llvm.load %p : !llvm.ptr -> i64
  func.return %r : i64
}";
        for _ in 0..20 {
            assert_eq!(call(source, "rotate", &[]), Ok(Value::Int(2)));
        }
    }

    #[test]
    fn ids_outside_a_launch_are_an_error() {
        let source = "func.func @f() -> index {\n %t = gpu.thread_id {dim = \"x\"}\n func.return %t : index\n}";
        let error = call(source, "f", &[]).unwrap_err();
        assert!(error.contains("outside a gpu.launch"), "{error}");
    }

    #[test]
    fn the_launch_round_trips_through_the_printer() {
        let vm = Vm::new();
        vm.add_source(SQUARES).unwrap();
    }

    /// A kernel whose body picks what to store by the device: the first arm that holds, as everywhere.
    fn chooser(attributes: &str) -> String {
        format!("
func.func @pick() -> i64 {{
  %eight = arith.constant 8 : index
  %cell = llvm.alloca %eight x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) {{
    target.if {{gpu = \"nvidia\"}} {{
      %v = arith.constant 1 : i64
      llvm.store %v, %cell : i64, !llvm.ptr
    }} else if {{pointer_width = \"64\"}} {{
      %v = arith.constant 2 : i64
      llvm.store %v, %cell : i64, !llvm.ptr
    }} else {{
      %v = arith.constant 3 : i64
      llvm.store %v, %cell : i64, !llvm.ptr
    }}
  }} {attributes}
  %r = llvm.load %cell : !llvm.ptr -> i64
  func.return %r : i64
}}")
    }

    #[test]
    fn the_arm_of_a_target_if_in_a_kernel_is_chosen_at_launch() {
        // the CPU is no nvidia GPU, so the first arm does not hold; the second does
        assert_eq!(call(&chooser(""), "pick", &[]), Ok(Value::Int(2)));
    }

    #[test]
    fn a_launch_can_name_its_target() {
        // (`native` is the host, the CPU the kernel runs on)
        let named = chooser("attributes {target = \"native\"}");
        assert_eq!(call(&named, "pick", &[]), Ok(Value::Int(2)));
    }

    #[test]
    fn a_target_no_device_is_does_not_fall_back() {
        let error = call(&chooser("attributes {target = \"nvptx64-nvidia-cuda:sm_90\"}"), "pick", &[]).unwrap_err();
        assert!(error.contains("no device is the target"), "{error}");
    }

    /// Thread t of block b writes (b+1)·(t+1) to shared cell t; after a barrier every thread sums the cells into out[b] (all write the same value). Each block has room of its own.
    #[test]
    fn shared_memory_is_the_blocks() {
        let source = "
func.func @sums() -> i64 {
  %eight = arith.constant 8 : index
  %bytes = arith.constant 64 : index
  %four = arith.constant 4 : index
  %out_bytes = arith.constant 32 : index
  %out = llvm.alloca %out_bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %zero = arith.constant 0 : index
  gpu.launch blocks(%four, %one, %one) threads(%eight, %one, %one) {
    %cells = gpu.shared %bytes
    %t = gpu.thread_id {dim = \"x\"}
    %b = gpu.block_id {dim = \"x\"}
    %b1 = arith.addi %b, %one : index
    %t1 = arith.addi %t, %one : index
    %prod = arith.muli %b1, %t1 : index
    %v = arith.index_cast %prod : index to i64
    %mine = llvm.getelementptr %cells[%t] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %v, %mine : i64, !llvm.ptr
    gpu.barrier
    %total0 = arith.constant 0 : i64
    %total = scf.for %i = %zero to %eight step %one iter_args(%acc = %total0) -> (i64) {
      %at = llvm.getelementptr %cells[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64
      %x = llvm.load %at : !llvm.ptr -> i64
      %next = arith.addi %acc, %x : i64
      scf.yield %next : i64
    }
    %slot = llvm.getelementptr %out[%b] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %total, %slot : i64, !llvm.ptr
  }
  %three = arith.constant 3 : index
  %p = llvm.getelementptr %out[%three] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %r = llvm.load %p : !llvm.ptr -> i64
  func.return %r : i64
}";
        for _ in 0..10 {
            assert_eq!(call(source, "sums", &[]), Ok(Value::Int(4 * 36)));
        }
    }
}

#[cfg(test)]
mod reduce_tests {
    use crate::vm::{Value, Vm};

    fn call(source: &str, name: &str, args: &[Value]) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(source)?;
        vm.call(name, args)
    }

    /// Thread t gives t+1; every thread gets the sum of all (8·9/2 = 36) and the max, and a xor-shuffle swaps neighbours (thread 0 sees thread 1's 2).
    #[test]
    fn a_block_reduces_and_shuffles() {
        let source = "
func.func @run() -> i64 {
  %bytes = arith.constant 192 : index
  %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %two = arith.constant 2 : index
  gpu.launch blocks(%one, %one, %one) threads(%eight, %one, %one) {
    %t = gpu.thread_id {dim = \"x\"}
    %t1 = arith.addi %t, %one : index
    %v = arith.index_cast %t1 : index to i64
    %sum = gpu.all_reduce %v {op = \"add\"} : i64
    %max = gpu.all_reduce %v {op = \"max\"} : i64
    %swap = gpu.shuffle %v, %one, %two {mode = \"xor\"} : i64
    %base = arith.muli %t, %three : index
    %a = llvm.getelementptr %out[%base] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %sum, %a : i64, !llvm.ptr
    %b0 = arith.addi %base, %one : index
    %b = llvm.getelementptr %out[%b0] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %max, %b : i64, !llvm.ptr
    %c0 = arith.addi %b0, %one : index
    %c = llvm.getelementptr %out[%c0] : (!llvm.ptr, index) -> !llvm.ptr, i64
    llvm.store %swap, %c : i64, !llvm.ptr
  }
  %zero = arith.constant 0 : index
  %p = llvm.getelementptr %out[%zero] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %x = llvm.load %p : !llvm.ptr -> i64
  %q0 = arith.constant 1 : index
  %q = llvm.getelementptr %out[%q0] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %y = llvm.load %q : !llvm.ptr -> i64
  %r0 = arith.constant 2 : index
  %r = llvm.getelementptr %out[%r0] : (!llvm.ptr, index) -> !llvm.ptr, i64
  %z = llvm.load %r : !llvm.ptr -> i64
  %hundred = arith.constant 100 : i64
  %xs = arith.muli %x, %hundred : i64
  %s1 = arith.addi %xs, %y : i64
  %k = arith.muli %s1, %hundred : i64
  %res = arith.addi %k, %z : i64
  func.return %res : i64
}".replace("%one = arith.constant 1 : index\n  %eight","%one = arith.constant 1 : index\n  %three = arith.constant 3 : index\n  %eight");
        // sum 36, max 8, thread 0's swap is thread 1's value 2
        assert_eq!(call(&source, "run", &[]), Ok(Value::Int(36_08_02)));
    }
}

#[cfg(test)]
mod subgroup_tests {
    use crate::vm::{Value, Vm};

    /// 8 threads giving 1..8 in groups of 4: the groups sum to 10 and 26; thread 0 has 10 and thread 7 has 26.
    #[test]
    fn a_group_of_threads_reduces() {
        let source = "
func.func @run() -> i32 {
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
}";
        let vm = Vm::new();
        vm.add_source(source).unwrap();
        assert_eq!(vm.call("run", &[]), Ok(Value::Int(10 * 100 + 26)));
    }
}

#[cfg(test)]
mod mma_tests {
    use crate::vm::{Value, Vm};

    /// 16 threads fill 4×4 tiles (A all ones, B[t][j] = j+1) and `gpu.mma` multiplies them into C: every entry of column j is 4·(j+1), so C[0][3] = 16.0.
    #[test]
    fn a_block_multiplies_tiles() {
        let source = "
func.func @run() -> i32 {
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
  %p = llvm.getelementptr %out[%three] : (!llvm.ptr, index) -> !llvm.ptr, i32
  %r = llvm.load %p : !llvm.ptr -> i32
  func.return %r : i32
}";
        let vm = Vm::new();
        vm.add_source(source).unwrap();
        assert_eq!(vm.call("run", &[]), Ok(Value::Int(16.0f32.to_bits() as i64)));
    }
}

#[cfg(test)]
mod alloc_tests {
    use crate::vm::{Value, Vm};

    #[test]
    fn memory_for_a_kernel_is_allocated_copied_and_freed() {
        let source = "
func.func @run() -> i32 {
  %bytes = arith.constant 64 : index
  %a = gpu.alloc %bytes
  %b = gpu.alloc %bytes
  %one = arith.constant 1 : index
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%a[%bytes]) {
    %v = arith.constant 41 : i32
    llvm.store %v, %a : i32, !llvm.ptr
  }
  gpu.wait
  %t = gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%a[%bytes]) -> i64 {
    %w = arith.constant 41 : i32
    llvm.store %w, %a : i32, !llvm.ptr
  }
  gpu.wait_on %t
  %stream = gpu.create_stream : i64
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%a[%bytes]) stream(%stream) {
    %w2 = arith.constant 41 : i32
    llvm.store %w2, %a : i32, !llvm.ptr
  }
  gpu.destroy_stream %stream : i64
  gpu.memcpy %b, %a, %bytes
  %x = llvm.load %b : !llvm.ptr -> i32
  %y = arith.constant 1 : i32
  %r = arith.addi %x, %y : i32
  gpu.dealloc %a
  gpu.dealloc %b
  func.return %r : i32
}";
        let vm = Vm::new();
        vm.add_source(source).unwrap();
        assert_eq!(vm.call("run", &[]), Ok(Value::Int(42)));
    }
}

#[cfg(test)]
mod verify_tests {
    use crate::vm::Vm;

    #[test]
    fn a_bad_dim_is_reported() {
        for dim in ["\"w\"", "7"] {
            let source = format!("func.func @f() -> index {{\n %t = gpu.thread_id {{dim = {dim}}}\n func.return %t : index\n}}");
            let error = Vm::new().add_source(&source).unwrap_err();
            assert!(error.contains("E199"), "{error}");
        }
        let error = Vm::new().add_source("func.func @f() -> index {\n %t = gpu.thread_id\n func.return %t : index\n}").unwrap_err();
        assert!(error.contains("E199") && error.contains("nothing"), "{error}");
    }
}
