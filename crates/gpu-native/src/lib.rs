//! A kernel (`gpu.launch`) compiled for an NVIDIA or AMD GPU: the body becomes LLVM IR, and LLVM's NVPTX or AMDGPU backend writes PTX or AMD GCN
//! assembly. This is the compile half; loading the result into a driver and launching it is the next step (it needs the hardware).
//!
//! The device is the one the body's assembly names (`asm.block ptx`, `asm.block amdgcn`), else the target the launch runs for. The body lowers like
//! the host's code does, to LLVM: integers of any width up to 64, `index` as `i64`, `f16`/`f32`/`f64`, `arith`, float `math`, `cf` blocks (block
//! arguments are phis), `llvm.getelementptr`/`load`/`store`, `gpu.*` and `target.if` (answered for the device); an `asm.block` is inline assembly with the
//! constraints the host path gives it. A `ptr` is a flat pointer, so a buffer is a kernel argument. Calls and anything else are errors.

use std::collections::HashMap;
use std::fmt::Write;

use dark_lang_dil::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::{BlockId, OpId, TypeId, ValueId},
    module::Module,
    types::{FloatKind, Type},
    value::ValueDef,
};
use dark_lang_adt::arena::ArenaKey;
use dark_lang_dil::vm::gpu::Kernel;
use dark_lang_features::target::TargetSpec;

/// Which GPU family a kernel is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arch {
    Nvptx,
    Amdgcn,
}

impl Arch {
    pub fn triple(self) -> &'static str {
        match self {
            Arch::Nvptx => "nvptx64-nvidia-cuda",
            Arch::Amdgcn => "amdgcn-amd-amdhsa",
        }
    }

    fn default_cpu(self) -> &'static str {
        match self {
            Arch::Nvptx => "sm_70",
            Arch::Amdgcn => "gfx90a",
        }
    }
}

/// What a kernel argument is, in the order of the kernel's parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    /// The `buffers` entry with this index.
    Buffer(usize),
    /// A value the function made before the launch.
    Scalar(ValueId),
}

#[derive(Debug)]
pub struct Compiled {
    pub arch: Arch,
    pub name: String,
    pub args: Vec<Arg>,
    /// For each `buffers` entry of the launch: whether the body may store to it (only those need copying back).
    pub written: Vec<bool>,
    /// The LLVM IR the backend was given.
    pub llvm: String,
    /// PTX or AMD GCN assembly.
    pub assembly: String,
    /// The chip it was made for.
    pub cpu: String,
}

/// Compiles the kernel for `target` (the chip is its cpu name: `sm_90`, `gfx942`).
pub fn compile(kernel: &Kernel<'_>, target: &TargetSpec) -> Result<Compiled, String> {
    // vectors wider than 16 lanes are cut first (`legalize-gpu-vectors`, on a copy): LLVM's backends take care of the rest
    let legal = dark_lang_dil::vm::gpu::legalize_vectors(kernel, 16)?;
    let owned;
    let kernel = match &legal {
        Some(copy) => {
            owned = kernel.with_module(copy);
            &owned
        }
        None => kernel,
    };
    let arch = arch_of(kernel, target)?;
    let (llvm, args, written) = emit(kernel, target, arch)?;
    let cpu = {
        let named = target.cpu.as_str();
        if named.is_empty() || named == "generic" { arch.default_cpu().to_owned() } else { named.to_owned() }
    };
    if std::env::var_os("DARK_GPU_DEBUG").is_some() {
        eprintln!("gpu-native: LLVM IR\n{llvm}");
    }
    let assembly = backend::assemble(&llvm, arch.triple(), &cpu)?;
    Ok(Compiled { arch, name: "kernel".into(), args, written, llvm, assembly, cpu })
}

/// AOT-compiles a `gpu.launch` op to NVIDIA PTX (`nvptx64-nvidia-cuda`) or AMD GCN
/// (`amdgcn-amd-amdhsa`) assembly without needing runtime VM values.
pub fn compile_aot(
    ctx: &Context,
    module: &Module,
    launch_op: OpId,
    target: &TargetSpec,
) -> Result<Compiled, String> {
    let d = module.op(launch_op);
    if d.operands.len() < 6 {
        return Err("a gpu.launch needs 6 grid/block operands".into());
    }
    let has_stream = d.operands.len() % 2 == 1;
    let buf_end = d.operands.len() - usize::from(has_stream);
    let mut buffers = Vec::new();
    for pair in d.operands[6..buf_end].chunks(2) {
        buffers.push(dark_lang_dil::vm::gpu::Buffer {
            value: pair[0].value,
            address: 0,
            bytes: 0,
        });
    }
    let dummy_lookup = |_: ValueId| -> Result<dark_lang_dil::vm::Value, String> {
        Ok(dark_lang_dil::vm::Value::Int(0))
    };
    let kernel = Kernel {
        ctx,
        shared: std::sync::Arc::new(Context::new()),
        module,
        op: launch_op,
        grid: [1, 1, 1],
        block: [1, 1, 1],
        buffers,
        value: &dummy_lookup,
    };
    let arch = arch_of(&kernel, target)?;
    let (llvm, args, written) = emit(&kernel, target, arch)?;
    let cpu = {
        let named = target.cpu.as_str();
        if named.is_empty() || named == "generic" {
            arch.default_cpu().to_owned()
        } else {
            named.to_owned()
        }
    };
    let assembly = backend::assemble(&llvm, arch.triple(), &cpu)?;
    Ok(Compiled { arch, name: "kernel".into(), args, written, llvm, assembly, cpu })
}

fn name_of(module: &Module, op: OpId) -> &'static str {
    module.get_string(module.op(op).name)
}

/// The operations in the body of the launch, nested ones too.
fn body_ops(module: &Module, launch: OpId) -> Vec<OpId> {
    dark_lang_dil::parser::ir::walk::ops_under(module, launch)
}

fn arch_of(kernel: &Kernel<'_>, target: &TargetSpec) -> Result<Arch, String> {
    let module = kernel.module;
    let mut found: Option<Arch> = None;
    for op in body_ops(module, kernel.op) {
        if name_of(module, op) != "asm.block" {
            continue;
        }
        let here = match attr_text(kernel.ctx, module, op, "arch").as_deref() {
            Some("ptx") => Arch::Nvptx,
            Some("amdgcn") => Arch::Amdgcn,
            Some(other) => return Err(format!("`asm.block {other}` in a kernel: only ptx and amdgcn are device assembly")),
            None => continue,
        };
        match found {
            Some(prev) if prev != here => return Err("a kernel with assembly for two device architectures".into()),
            _ => found = Some(here),
        }
    }
    let by_target = match target.triple.arch.llvm_name() {
        n if n.starts_with("nvptx") => Some(Arch::Nvptx),
        "amdgcn" => Some(Arch::Amdgcn),
        _ => None,
    };
    match (found, by_target) {
        (Some(a), Some(b)) if a != b => Err("the assembly in the kernel is for another device than the target".into()),
        (Some(a), _) | (None, Some(a)) => Ok(a),
        (None, None) => Err("the target is not a native GPU (nvptx64 or amdgcn)".into()),
    }
}

fn attr_of<'a>(ctx: &'a Context, module: &Module, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

fn attr_text(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<String> {
    match attr_of(ctx, module, op, key)? {
        AttrValue::Id(id, _) => Some(module.get_ident(*id).to_owned()),
        AttrValue::Str(id, _) => Some(module.get_string(*id).to_owned()),
        _ => None,
    }
}

fn int_of(ctx: &Context, module: &Module, a: &AttrValue) -> Option<i128> {
    match a {
        AttrValue::Int(id, _) => module.integer(*id)?.to_i128(),
        AttrValue::Bool(b, _) => Some(i128::from(*b)),
        AttrValue::Typed { value, .. } => int_of(ctx, module, ctx.get_attr(*value)?),
        _ => None,
    }
}

fn real_of(ctx: &Context, module: &Module, a: &AttrValue) -> Option<f64> {
    match a {
        AttrValue::Real(id, _) => {
            let r = module.real(*id)?;
            Some(if r.is_decimal {
                r.to_string().parse().ok()?
            } else {
                r.mantissa.to_f64() * 2f64.powi(r.exponent.to_i32().unwrap_or(0))
            })
        }
        AttrValue::Int(id, _) => Some(module.integer(*id)?.to_f64()),
        AttrValue::Typed { value, .. } => real_of(ctx, module, ctx.get_attr(*value)?),
        _ => None,
    }
}

/// The element of a vector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sc {
    Int(u32),
    Half,
    BFloat,
    Float,
    Double,
}

impl Sc {
    fn ty(self) -> Ty {
        match self {
            Sc::Int(b) => Ty::Int(b),
            Sc::Half => Ty::Half,
            Sc::BFloat => Ty::BFloat,
            Sc::Float => Ty::Float,
            Sc::Double => Ty::Double,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    Int(u32),
    Half,
    BFloat,
    Float,
    Double,
    Ptr,
    /// `<n x elem>`
    Vec(Sc, u32),
}

impl Ty {
    fn ll(self) -> String {
        match self {
            Ty::Int(b) => format!("i{b}"),
            Ty::Half => "half".into(),
            Ty::BFloat => "bfloat".into(),
            Ty::Float => "float".into(),
            Ty::Double => "double".into(),
            Ty::Ptr => "ptr".into(),
            Ty::Vec(sc, n) => format!("<{n} x {}>", sc.ty().ll()),
        }
    }

    fn is_float(self) -> bool {
        match self {
            Ty::Vec(sc, _) => sc.ty().is_float(),
            other => matches!(other, Ty::Half | Ty::BFloat | Ty::Float | Ty::Double),
        }
    }

    /// The name an intrinsic of this type has: `f32`, `v4f32`.
    fn suffix(self) -> String {
        match self {
            Ty::Half => "f16".into(),
            Ty::BFloat => "bf16".into(),
            Ty::Float => "f32".into(),
            Ty::Vec(sc, n) => format!("v{n}{}", sc.ty().suffix()),
            _ => "f64".into(),
        }
    }

    /// The type of one lane (the value's own when it is no vector).
    fn lane(self) -> Ty {
        match self {
            Ty::Vec(sc, _) => sc.ty(),
            other => other,
        }
    }

    fn lanes(self) -> u32 {
        match self {
            Ty::Vec(_, n) => n,
            _ => 1,
        }
    }

    /// The bytes one lane takes (what a vector may be aligned to in memory).
    fn lane_bytes(self) -> u32 {
        match self.lane() {
            Ty::Int(b) => b.div_ceil(8),
            Ty::Half | Ty::BFloat => 2,
            Ty::Float => 4,
            _ => 8,
        }
    }
}

struct Emitter<'a> {
    ctx: &'a Context,
    module: &'a Module,
    kernel: &'a Kernel<'a>,
    target: &'a TargetSpec,
    arch: Arch,
    /// Values from before the launch: their name as a kernel parameter.
    outside: HashMap<ValueId, (String, Ty)>,
    args: Vec<Arg>,
    params: Vec<String>,
    globals: String,
    body: String,
    shared: usize,
    /// Edges into blocks: (from block label, the values passed), for the phis.
    incoming: HashMap<BlockId, Vec<(String, Vec<ValueId>)>>,
    labels: HashMap<BlockId, String>,
    /// The label of the block being written: an op that makes blocks of its own (`gpu.mma`) moves it.
    cur: String,
    /// For each label of a block of the body, the label its code ends in (what a phi names for the edge out of it).
    finals: HashMap<String, String>,
    /// Declarations of intrinsics used.
    declared: Vec<String>,
    /// The buffer a pointer value is an address in, when it is known (`llvm.getelementptr` of one); a store through any other pointer may write any buffer.
    root: HashMap<ValueId, usize>,
    written: Vec<bool>,
    writes_any: bool,
    /// The type of what a `cmpxchg` gives, `{ old, swapped }`.
    pairs: HashMap<ValueId, String>,
}

fn emit(kernel: &Kernel<'_>, target: &TargetSpec, arch: Arch) -> Result<(String, Vec<Arg>, Vec<bool>), String> {
    let module = kernel.module;
    let region = *module.op(kernel.op).regions.first().ok_or("a launch with no body")?;
    let blocks: Vec<BlockId> = module.region(region).blocks.to_vec();
    if blocks.is_empty() {
        return Err("a kernel with no body".into());
    }
    let mut e = Emitter {
        ctx: kernel.ctx,
        module,
        kernel,
        target,
        arch,
        outside: HashMap::new(),
        args: Vec::new(),
        params: Vec::new(),
        globals: String::new(),
        body: String::new(),
        shared: 0,
        incoming: HashMap::new(),
        labels: blocks.iter().enumerate().map(|(i, &b)| (b, format!("bb{i}"))).collect(),
        declared: Vec::new(),
        cur: String::new(),
        finals: HashMap::new(),
        root: kernel.buffers.iter().enumerate().map(|(i, b)| (b.value, i)).collect(),
        written: vec![false; kernel.buffers.len()],
        writes_any: false,
        pairs: HashMap::new(),
    };
    // buffers first, in the order the launch lists them, then scalars as the body meets them
    for (i, b) in kernel.buffers.iter().enumerate() {
        let name = format!("%b{i}");
        e.params.push(format!("ptr {name}"));
        e.args.push(Arg::Buffer(i));
        e.outside.insert(b.value, (name, Ty::Ptr));
    }
    e.find_edges(&blocks)?;
    for (i, &b) in blocks.iter().enumerate() {
        let label = e.labels[&b].clone();
        let _ = writeln!(e.body, "{label}:");
        e.cur = label.clone();
        // the arguments of a block are phis over the edges into it
        let args: Vec<ValueId> = module.block(b).args.to_vec();
        for (k, a) in args.iter().enumerate() {
            let ty = e.ty(module.value(*a).ty)?;
            let mut arms = Vec::new();
            for (from, passed) in e.incoming.get(&b).cloned().unwrap_or_default() {
                let v = e.val(passed[k])?;
                arms.push(format!("[ {v}, %@@{from}@@ ]"));
            }
            if i == 0 || arms.is_empty() {
                return Err("a kernel whose first block takes arguments".into());
            }
            let _ = writeln!(e.body, "  {} = phi {} {}", e.name(*a), ty.ll(), arms.join(", "));
        }
        let ops: Vec<OpId> = module.block_ops(b).collect();
        for op in ops {
            e.op(op)?;
        }
        e.finals.insert(label, e.cur.clone());
    }
    for (from, last) in e.finals.clone() {
        e.body = e.body.replace(&format!("@@{from}@@"), &last);
    }
    let kind = match arch {
        Arch::Nvptx => "define void",
        Arch::Amdgcn => "define amdgpu_kernel void",
    };
    let mut out = String::new();
    out.push_str(&e.globals);
    for d in &e.declared {
        let _ = writeln!(out, "{d}");
    }
    let _ = writeln!(out, "{kind} @kernel({}) {{\n{}}}", e.params.join(", "), e.body);
    if arch == Arch::Nvptx {
        out.push_str("!nvvm.annotations = !{!0}\n!0 = !{ptr @kernel, !\"kernel\", i32 1}\n");
    }
    let written = if e.writes_any { vec![true; e.written.len()] } else { e.written.clone() };
    Ok((out, e.args, written))
}

impl Emitter<'_> {
    fn name(&self, v: ValueId) -> String {
        format!("%v{}", v.index())
    }

    fn ty(&self, ty: TypeId) -> Result<Ty, String> {
        Ok(match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(b)) if (1..=64).contains(b) => Ty::Int(*b),
            Some(Type::Index) => Ty::Int(64),
            Some(Type::Float(FloatKind::F16)) => Ty::Half,
            Some(Type::Float(FloatKind::BF16)) => Ty::BFloat,
            Some(Type::Float(FloatKind::F32)) => Ty::Float,
            Some(Type::Float(FloatKind::F64)) => Ty::Double,
            Some(Type::Ptr) => Ty::Ptr,
            Some(Type::Vector { elem, dims }) => {
                let n = match dims.as_slice() {
                    [dark_lang_dil::parser::ir::types::VecDim::Fixed(n)] if *n >= 1 => *n,
                    _ => return Err("a vector that is not of one fixed dimension".into()),
                };
                let sc = match self.ty(*elem)? {
                    Ty::Int(b) => Sc::Int(b),
                    Ty::Half => Sc::Half,
                    Ty::BFloat => Sc::BFloat,
                    Ty::Float => Sc::Float,
                    Ty::Double => Sc::Double,
                    _ => return Err("a vector of pointers".into()),
                };
                Ty::Vec(sc, n)
            }
            _ => return Err("a type a GPU kernel has no form for (integers up to 64 bits, index, f16, bf16, f32, f64, ptr)".into()),
        })
    }

    fn declare(&mut self, line: String) {
        if !self.declared.contains(&line) {
            self.declared.push(line);
        }
    }

    /// The value `v` as an operand of LLVM IR: made in the body (named), or from before the launch (a parameter).
    fn val(&mut self, v: ValueId) -> Result<String, String> {
        if let Some((name, _)) = self.outside.get(&v) {
            return Ok(name.clone());
        }
        if let ValueDef::OpResult { op } = self.module.value(v).def {
            if self.inside(op) {
                return Ok(self.name(v));
            }
        }
        if let ValueDef::BlockArg { block, .. } = self.module.value(v).def {
            if self.labels.contains_key(&block) {
                return Ok(self.name(v));
            }
        }
        // from outside, and not a buffer: a scalar the launch takes as an argument
        let ty = self.ty(self.module.value(v).ty)?;
        if ty == Ty::Ptr {
            return Err("a pointer the launch does not list in buffers(…)".into());
        }
        let n = self.args.iter().filter(|a| matches!(a, Arg::Scalar(_))).count();
        let name = format!("%s{n}");
        self.params.push(format!("{} {name}", ty.ll()));
        self.args.push(Arg::Scalar(v));
        self.outside.insert(v, (name.clone(), ty));
        Ok(name)
    }

    fn inside(&self, mut op: OpId) -> bool {
        loop {
            let block = self.module.op(op).parent;
            if !block.is_valid() {
                return false;
            }
            let owner = self.module.region(self.module.block(block).parent).parent;
            if !owner.is_valid() {
                return false;
            }
            if owner == self.kernel.op {
                return true;
            }
            op = owner;
        }
    }

    fn find_edges(&mut self, blocks: &[BlockId]) -> Result<(), String> {
        for &b in blocks {
            let tail = self.module.block_tail(b);
            if !tail.is_valid() {
                continue;
            }
            let from = self.labels[&b].clone();
            for s in self.module.op(tail).successors.iter() {
                let passed: Vec<ValueId> = s.args.iter().map(|u| u.value).collect();
                self.incoming.entry(s.block).or_default().push((from.clone(), passed));
            }
        }
        Ok(())
    }

    fn operand(&mut self, op: OpId, i: usize) -> Result<(String, Ty), String> {
        let v = self.module.op(op).operands.get(i).ok_or("a missing operand")?.value;
        let ty = self.ty(self.module.value(v).ty)?;
        Ok((self.val(v)?, ty))
    }

    fn result_ty(&self, op: OpId) -> Result<Ty, String> {
        self.ty(self.module.value(self.module.op(op).results.first().ok_or("no result")?.0).ty)
    }

    fn put(&mut self, op: OpId, rhs: String) {
        let v = self.module.op(op).results[0].0;
        let _ = writeln!(self.body, "  {} = {rhs}", self.name(v));
    }

    fn dim(&self, op: OpId) -> Result<usize, String> {
        match attr_text(self.ctx, self.module, op, "dim").as_deref() {
            Some("x") => Ok(0),
            Some("y") => Ok(1),
            Some("z") => Ok(2),
            _ => Err("a gpu op with no dim".into()),
        }
    }

    /// A special register or intrinsic that gives an `i32`, widened to the `index` of the program.
    fn sreg(&mut self, op: OpId, intrinsic: &str) {
        self.declare(format!("declare i32 @{intrinsic}()"));
        let v = self.module.op(op).results[0].0;
        let raw = format!("%r{}", v.index());
        let _ = writeln!(self.body, "  {raw} = call i32 @{intrinsic}()");
        self.put(op, format!("zext i32 {raw} to i64"));
    }

    fn op(&mut self, op: OpId) -> Result<(), String> {
        let name = name_of(self.module, op);
        let xyz = ["x", "y", "z"];
        match name {
            "gpu.terminator" | "cf.panic" => self.body.push_str("  ret void\n"),
            "cf.assert" | "contract.requires" | "contract.ensures" => {}
            "llvm.mlir.addressof" => {
                self.put(op, "inttoptr i64 0 to ptr".into());
            }
            "gpu.barrier" => {
                let intrinsic = match self.arch {
                    Arch::Nvptx => "llvm.nvvm.barrier0",
                    Arch::Amdgcn => "llvm.amdgcn.s.barrier",
                };
                self.declare(format!("declare void @{intrinsic}()"));
                let _ = writeln!(self.body, "  call void @{intrinsic}()");
            }
            "gpu.thread_id" => {
                let d = self.dim(op)?;
                let i = match self.arch {
                    Arch::Nvptx => format!("llvm.nvvm.read.ptx.sreg.tid.{}", xyz[d]),
                    Arch::Amdgcn => format!("llvm.amdgcn.workitem.id.{}", xyz[d]),
                };
                self.sreg(op, &i);
            }
            "gpu.block_id" => {
                let d = self.dim(op)?;
                let i = match self.arch {
                    Arch::Nvptx => format!("llvm.nvvm.read.ptx.sreg.ctaid.{}", xyz[d]),
                    Arch::Amdgcn => format!("llvm.amdgcn.workgroup.id.{}", xyz[d]),
                };
                self.sreg(op, &i);
            }
            "gpu.global_id" => {
                let d = self.dim(op)?;
                let (tid, bid) = match self.arch {
                    Arch::Nvptx => (format!("llvm.nvvm.read.ptx.sreg.tid.{}", xyz[d]), format!("llvm.nvvm.read.ptx.sreg.ctaid.{}", xyz[d])),
                    Arch::Amdgcn => (format!("llvm.amdgcn.workitem.id.{}", xyz[d]), format!("llvm.amdgcn.workgroup.id.{}", xyz[d])),
                };
                self.declare(format!("declare i32 @{tid}()"));
                self.declare(format!("declare i32 @{bid}()"));
                let v = self.module.op(op).results[0].0.index();
                let _ = writeln!(self.body, "  %t{v} = call i32 @{tid}()\n  %c{v} = call i32 @{bid}()");
                let _ = writeln!(self.body, "  %m{v} = mul i32 %c{v}, {}\n  %s{v} = add i32 %m{v}, %t{v}", self.kernel.block[d]);
                self.put(op, format!("zext i32 %s{v} to i64"));
            }
            "gpu.block_dim" => {
                let d = self.dim(op)?;
                self.put(op, format!("add i64 0, {}", self.kernel.block[d]));
            }
            "gpu.grid_dim" => {
                let d = self.dim(op)?;
                self.put(op, format!("add i64 0, {}", self.kernel.grid[d]));
            }
            "gpu.all_reduce" => self.all_reduce(op)?,
            "gpu.shuffle" => self.shuffle(op)?,
            "gpu.subgroup_reduce" => self.subgroup_reduce(op)?,
            "gpu.mma" => self.mma(op)?,
            "gpu.shared" => {
                let bytes = self.constant_of(self.module.op(op).operands[0].value).ok_or("a gpu.shared whose size is not a constant")?;
                let n = self.shared;
                self.shared += 1;
                let _ = writeln!(self.globals, "@shared{n} = internal addrspace(3) global [{} x i8] undef, align 16", bytes.max(1));
                self.put(op, format!("addrspacecast ptr addrspace(3) @shared{n} to ptr"));
            }
            "target.if" => {
                let arm = dark_lang_dil::parser::dialects::target::answer_if(self.module, self.ctx, op, self.target)
                    .map_err(|e| format!("a target.if that cannot be answered: {e:?}"))?;
                if let Some(&region) = self.module.op(op).regions.get(arm) {
                    let [block] = self.module.region(region).blocks.as_slice() else {
                        return Err("a target.if arm of more than one block".into());
                    };
                    let ops: Vec<OpId> = self.module.block_ops(*block).collect();
                    for inner in ops {
                        self.op(inner)?;
                    }
                }
            }
            "target.yield" => {}
            "cf.br" => {
                let s = &self.module.op(op).successors[0];
                let _ = writeln!(self.body, "  br label %{}", self.labels[&s.block]);
            }
            "cf.cond_br" => {
                let (c, _) = self.operand(op, 0)?;
                let (a, b) = {
                    let s = &self.module.op(op).successors;
                    (self.labels[&s[0].block].clone(), self.labels[&s[1].block].clone())
                };
                let _ = writeln!(self.body, "  br i1 {c}, label %{a}, label %{b}");
            }
            "arith.constant" => {
                let ty = self.result_ty(op)?;
                if let Ty::Vec(sc, _) = ty {
                    use dark_lang_dil::vm::gpu::{Lane, constant_lanes};
                    let lanes = constant_lanes(self.ctx, self.module, op).ok_or("a vector constant that is not dense")?;
                    let lane_ll = sc.ty().ll();
                    let parts = lanes
                        .into_iter()
                        .map(|l| {
                            Ok(match (sc.ty(), l) {
                                (Ty::Int(b), Lane::Int(i)) => {
                                    let up = 128 - b.min(128);
                                    format!("{lane_ll} {}", (i << up) >> up)
                                }
                                (t, Lane::Float(x)) if t.is_float() => format!("{lane_ll} 0x{:016X}", x.to_bits()),
                                _ => return Err("a vector constant of lanes that do not fit its type".to_owned()),
                            })
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    self.put(op, format!("bitcast {} <{}> to {}", ty.ll(), parts.join(", "), ty.ll()));
                    return Ok(());
                }
                let a = attr_of(self.ctx, self.module, op, "value").ok_or("a constant with no value")?;
                let rhs = if ty.is_float() {
                    let x = real_of(self.ctx, self.module, a).ok_or("a float constant that is not a number")?;
                    format!("fadd {} 0.0, 0x{:016X}", ty.ll(), x.to_bits())
                } else {
                    let n = int_of(self.ctx, self.module, a).ok_or("an integer constant")?;
                    format!("add {} 0, {n}", ty.ll())
                };
                self.put(op, rhs);
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori" | "arith.divsi" | "arith.divui" | "arith.remsi"
            | "arith.remui" | "arith.shli" | "arith.shrsi" | "arith.shrui" | "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf"
            | "arith.remf" => {
                let (a, ty) = self.operand(op, 0)?;
                let (b, _) = self.operand(op, 1)?;
                let ins = match name {
                    "arith.addi" => "add",
                    "arith.subi" => "sub",
                    "arith.muli" => "mul",
                    "arith.andi" => "and",
                    "arith.ori" => "or",
                    "arith.xori" => "xor",
                    "arith.divsi" => "sdiv",
                    "arith.divui" => "udiv",
                    "arith.remsi" => "srem",
                    "arith.remui" => "urem",
                    "arith.shli" => "shl",
                    "arith.shrsi" => "ashr",
                    "arith.shrui" => "lshr",
                    "arith.addf" => "fadd",
                    "arith.subf" => "fsub",
                    "arith.mulf" => "fmul",
                    "arith.divf" => "fdiv",
                    _ => "frem",
                };
                self.put(op, format!("{ins} {} {a}, {b}", ty.ll()));
            }
            "arith.negf" => {
                let (a, ty) = self.operand(op, 0)?;
                self.put(op, format!("fneg {} {a}", ty.ll()));
            }
            "arith.maximumf" | "arith.minimumf" => {
                let (a, ty) = self.operand(op, 0)?;
                let (b, _) = self.operand(op, 1)?;
                let f = if name == "arith.maximumf" { "maximum" } else { "minimum" };
                let intr = format!("llvm.{f}.{}", ty.suffix());
                self.declare(format!("declare {0} @{intr}({0}, {0})", ty.ll()));
                self.put(op, format!("call {} @{intr}({} {a}, {} {b})", ty.ll(), ty.ll(), ty.ll()));
            }
            "arith.cmpi" | "arith.cmpf" => {
                let (a, ty) = self.operand(op, 0)?;
                let (b, _) = self.operand(op, 1)?;
                let p = attr_text(self.ctx, self.module, op, "predicate").ok_or("a comparison with no predicate")?;
                if p == "true" || p == "false" {
                    return Err(format!("the predicate `{p}`"));
                }
                let ins = if name == "arith.cmpi" { "icmp" } else { "fcmp" };
                self.put(op, format!("{ins} {p} {} {a}, {b}", ty.ll()));
            }
            "arith.select" => {
                let (c, tc) = self.operand(op, 0)?;
                let (t, ty) = self.operand(op, 1)?;
                let (f, _) = self.operand(op, 2)?;
                self.put(op, format!("select {} {c}, {} {t}, {} {f}", tc.ll(), ty.ll(), ty.ll()));
            }
            "arith.index_cast" | "arith.index_castui" | "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.sitofp" | "arith.uitofp" | "arith.fptosi" | "arith.fptoui"
            | "arith.extf" | "arith.truncf" => {
                let (a, from) = self.operand(op, 0)?;
                let to = self.result_ty(op)?;
                let rhs = match (from.lane(), to.lane()) {
                    (Ty::Int(x), Ty::Int(y)) if x == y => format!("add {} {a}, 0", to.ll()),
                    (Ty::Int(x), Ty::Int(y)) if x < y => format!("{} {} {a} to {}", if matches!(name, "arith.extui" | "arith.index_castui") { "zext" } else { "sext" }, from.ll(), to.ll()),
                    (Ty::Int(_), Ty::Int(_)) => format!("trunc {} {a} to {}", from.ll(), to.ll()),
                    (Ty::Int(_), t) if t.is_float() => format!("{} {} {a} to {}", if name == "arith.uitofp" { "uitofp" } else { "sitofp" }, from.ll(), to.ll()),
                    (f, Ty::Int(_)) if f.is_float() => format!("{} {} {a} to {}", if name == "arith.fptoui" { "fptoui" } else { "fptosi" }, from.ll(), to.ll()),
                    (f, t) if f.is_float() && t.is_float() => {
                        format!("{} {} {a} to {}", if name == "arith.extf" { "fpext" } else { "fptrunc" }, from.ll(), to.ll())
                    }
                    _ => return Err(format!("{name} between these types")),
                };
                self.put(op, rhs);
            }
            "math.sqrt" | "math.sin" | "math.cos" | "math.exp" | "math.exp2" | "math.log" | "math.log2" | "math.log10" | "math.absf" | "math.floor"
            | "math.ceil" | "math.trunc" | "math.round" | "math.fma" | "math.powf" => {
                let base = match name {
                    "math.absf" => "fabs",
                    "math.powf" => "pow",
                    other => &other["math.".len()..],
                };
                let n = self.module.op(op).operands.len();
                let mut args = Vec::new();
                let mut ty = Ty::Float;
                for i in 0..n {
                    let (a, t) = self.operand(op, i)?;
                    if !t.is_float() {
                        return Err(format!("{name} on a type that is not a float"));
                    }
                    ty = t;
                    args.push(format!("{} {a}", t.ll()));
                }
                let intr = format!("llvm.{base}.{}", ty.suffix());
                let sig = vec![ty.ll(); n].join(", ");
                self.declare(format!("declare {} @{intr}({sig})", ty.ll()));
                self.put(op, format!("call {} @{intr}({})", ty.ll(), args.join(", ")));
            }
            "llvm.getelementptr" => {
                let Some(AttrValue::Type(elem, _)) = attr_of(self.ctx, self.module, op, "elem_type") else {
                    return Err("llvm.getelementptr has no element type".into());
                };
                let elem = self.ty(*elem)?;
                let (p, _) = self.operand(op, 0)?;
                let (n, nt) = self.operand(op, 1)?;
                if let Some(&r) = self.root.get(&self.module.op(op).operands[0].value) {
                    let result = self.module.op(op).results[0].0;
                    self.root.insert(result, r);
                }
                self.put(op, format!("getelementptr {}, ptr {p}, {} {n}", elem.ll(), nt.ll()));
            }
            "llvm.load" => {
                let (p, _) = self.operand(op, 0)?;
                let ty = self.result_ty(op)?;
                let align = self.align_of(op, ty);
                self.put(op, format!("load {}, ptr {p}{align}", ty.ll()));
            }
            "llvm.store" => {
                let (v, ty) = self.operand(op, 0)?;
                let (p, _) = self.operand(op, 1)?;
                self.note_store(op, 1, &p);
                let align = self.align_of(op, ty);
                let _ = writeln!(self.body, "  store {} {v}, ptr {p}{align}", ty.ll());
            }
            "llvm.atomicrmw" => {
                let (v, ty) = self.operand(op, 1)?;
                let (p, _) = self.operand(op, 0)?;
                self.note_store(op, 0, &p);
                let code = attr_of(self.ctx, self.module, op, "bin_op").and_then(|a| int_of(self.ctx, self.module, a)).ok_or("an atomic update with no bin_op")?;
                let ins = match (code, ty.is_float()) {
                    (1, false) => "add",
                    (3, false) => "and",
                    (5, false) => "or",
                    (6, false) => "xor",
                    (0, _) => "xchg",
                    (7, false) => "max",
                    (9, false) => "umax",
                    (8, false) => "min",
                    (10, false) => "umin",
                    (11, true) => "fadd",
                    (13 | 19, true) => "fmax",
                    (14 | 20, true) => "fmin",
                    (other, _) => return Err(format!("the atomic update {other} has no form on a GPU kernel")),
                };
                self.put(op, format!("atomicrmw {ins} ptr {p}, {} {v} seq_cst", ty.ll()));
            }
            "llvm.cmpxchg" => {
                let (p, _) = self.operand(op, 0)?;
                let (e, ty) = self.operand(op, 1)?;
                let (n, _) = self.operand(op, 2)?;
                self.note_store(op, 0, &p);
                let t = self.name(self.module.op(op).results[0].0);
                let _ = writeln!(self.body, "  {t} = cmpxchg ptr {p}, {} {e}, {} {n} seq_cst seq_cst", ty.ll(), ty.ll());
                // the result is `{old, swapped}`: what is taken out of it is `extractvalue`
                self.pairs.insert(self.module.op(op).results[0].0, format!("{{ {}, i1 }}", ty.ll()));
            }
            "struct.extract" => {
                let held = self.module.op(op).operands.first().ok_or("a missing operand")?.value;
                let pair = self.pairs.get(&held).cloned().ok_or("a struct value in a kernel")?;
                let field = attr_text(self.ctx, self.module, op, "field").unwrap_or_default();
                let (r, h) = (self.name(self.module.op(op).results[0].0), self.name(held));
                let _ = writeln!(self.body, "  {r} = extractvalue {pair} {h}, {field}");
            }
            "vector.splat" | "vector.broadcast" => {
                let (x, tx) = self.operand(op, 0)?;
                let to = self.result_ty(op)?;
                if tx.lanes() != 1 {
                    return Err("a broadcast of a vector".into());
                }
                let id = op.index();
                let (llt, lane) = (to.ll(), tx.ll());
                let _ = writeln!(self.body, "  %sp{id} = insertelement {llt} poison, {lane} {x}, i32 0");
                self.put(op, format!("shufflevector {llt} %sp{id}, {llt} poison, <{n} x i32> zeroinitializer", n = to.lanes()));
            }
            "vector.fma" => {
                let (a, ty) = self.operand(op, 0)?;
                let (b, _) = self.operand(op, 1)?;
                let (c, _) = self.operand(op, 2)?;
                let intr = format!("llvm.fma.{}", ty.suffix());
                self.declare(format!("declare {0} @{intr}({0}, {0}, {0})", ty.ll()));
                self.put(op, format!("call {0} @{intr}({0} {a}, {0} {b}, {0} {c})", ty.ll()));
            }
            "vector.extractelement" => {
                let (v, tv) = self.operand(op, 0)?;
                let (i, ti) = self.operand(op, 1)?;
                self.put(op, format!("extractelement {} {v}, {} {i}", tv.ll(), ti.ll()));
            }
            "vector.insertelement" => {
                let (x, tx) = self.operand(op, 0)?;
                let (v, tv) = self.operand(op, 1)?;
                let (i, ti) = self.operand(op, 2)?;
                self.put(op, format!("insertelement {} {v}, {} {x}, {} {i}", tv.ll(), tx.ll(), ti.ll()));
            }
            "vector.reduction" => self.reduction(op)?,
            "vector.shuffle" => {
                let (a, ta) = self.operand(op, 0)?;
                let (b, tb) = self.operand(op, 1)?;
                let mask = dark_lang_dil::vm::gpu::int_list(self.ctx, self.module, op, "mask").ok_or("a shuffle with no mask")?;
                if ta != tb {
                    return Err("a shuffle of vectors of different lengths".into());
                }
                let lanes: Vec<String> = mask.iter().map(|&m| if m < 0 { "i32 poison".to_owned() } else { format!("i32 {m}") }).collect();
                self.put(op, format!("shufflevector {0} {a}, {0} {b}, <{1} x i32> <{2}>", ta.ll(), mask.len(), lanes.join(", ")));
            }
            "vector.shape_cast" => {
                let (a, ta) = self.operand(op, 0)?;
                if ta != self.result_ty(op)? {
                    return Err("a shape cast that changes the vector".into());
                }
                self.put(op, format!("bitcast {0} {a} to {0}", ta.ll()));
            }
            "vector.bitcast" => {
                let (a, ta) = self.operand(op, 0)?;
                let to = self.result_ty(op)?;
                self.put(op, format!("bitcast {} {a} to {}", ta.ll(), to.ll()));
            }
            "vector.create_mask" => {
                let (n, tn) = self.operand(op, 0)?;
                let to = self.result_ty(op)?;
                let id = op.index();
                let k = to.lanes();
                let iota: Vec<String> = (0..k).map(|i| format!("{} {i}", tn.ll())).collect();
                let vt = format!("<{k} x {}>", tn.ll());
                let _ = writeln!(self.body, "  %cm{id}a = insertelement {vt} poison, {} {n}, i32 0\n  %cm{id}b = shufflevector {vt} %cm{id}a, {vt} poison, <{k} x i32> zeroinitializer", tn.ll());
                self.put(op, format!("icmp ult {vt} <{}>, %cm{id}b", iota.join(", ")));
            }
            "asm.block" => self.asm(op)?,
            other => return Err(format!("{other} has no form on a GPU kernel")),
        }
        Ok(())
    }

    /// `gpu.shuffle` on a warp or a wave: `shfl.sync` on NVIDIA, `ds.bpermute` on AMD. The width is a constant power of two that divides the warp
    /// (32), the value is 32 bits, and the block is a whole number of warps (or less than one: the mask names the threads there are). `idx` takes
    /// offsets below the width.
    fn shuffle(&mut self, op: OpId) -> Result<(), String> {
        let (v, ty) = self.operand(op, 0)?;
        let (off, offty) = self.operand(op, 1)?;
        let width = self
            .constant_of(self.module.op(op).operands[2].value)
            .filter(|w| w.is_power_of_two() && *w <= 32)
            .ok_or("a gpu.shuffle whose width is not a constant power of two up to 32")?;
        let mode = attr_text(self.ctx, self.module, op, "mode").ok_or("gpu.shuffle has no mode")?;
        if !matches!(ty, Ty::Int(32) | Ty::Float) {
            return Err("gpu.shuffle of a value that is not 32 bits (i32 or f32)".into());
        }
        let id = op.index();
        let off32 = if offty == Ty::Int(64) {
            let _ = writeln!(self.body, "  %sh{id}o = trunc i64 {off} to i32");
            format!("%sh{id}o")
        } else {
            off
        };
        let bits = if ty == Ty::Float {
            let _ = writeln!(self.body, "  %sh{id}v = bitcast float {v} to i32");
            format!("%sh{id}v")
        } else {
            v
        };
        let got = self.shuffle_i32(&format!("sh{id}"), &bits, &off32, &mode, width)?;
        if ty == Ty::Float {
            self.put(op, format!("bitcast i32 {got} to float"));
        } else {
            self.put(op, format!("add i32 {got}, 0"));
        }
        Ok(())
    }

    /// One shuffle of a 32-bit pattern `bits` by `off32` in `mode` among `width` lanes: the name of the result. `tag` makes the names of this one.
    fn shuffle_i32(&mut self, tag: &str, bits: &str, off32: &str, mode: &str, width: u64) -> Result<String, String> {
        let threads: i64 = self.kernel.block.iter().product();
        if threads >= 32 && threads % 32 != 0 {
            return Err("a gpu.shuffle in a block that is not a whole number of warps".into());
        }
        let got = match self.arch {
            Arch::Nvptx => {
                let kind = match mode {
                    "idx" => "idx",
                    "up" => "up",
                    "down" => "down",
                    "xor" => "bfly",
                    other => return Err(format!("the shuffle mode `{other}`")),
                };
                let intr = format!("llvm.nvvm.shfl.sync.{kind}.i32");
                self.declare(format!("declare i32 @{intr}(i32, i32, i32, i32)"));
                let mask: i64 = if threads >= 32 { -1 } else { (1i64 << threads) - 1 };
                let hi = ((32 - width) << 8) as i64;
                let clamp = if kind == "up" { hi } else { hi | 31 };
                let _ = writeln!(self.body, "  %{tag}r = call i32 @{intr}(i32 {mask}, i32 {bits}, i32 {off32}, i32 {clamp})");
                format!("%{tag}r")
            }
            Arch::Amdgcn => {
                self.declare("declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)".into());
                self.declare("declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32)".into());
                self.declare("declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)".into());
                let w = width as i64;
                let _ = writeln!(self.body, "  %{tag}lo = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)\n  %{tag}l = call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 %{tag}lo)\n  %{tag}g = and i32 %{tag}l, {}", -w);
                let want = match mode {
                    "idx" => format!("  %{tag}w = add i32 %{tag}g, {off32}"),
                    "up" => format!("  %{tag}w = sub i32 %{tag}l, {off32}"),
                    "down" => format!("  %{tag}w = add i32 %{tag}l, {off32}"),
                    "xor" => format!("  %{tag}w = xor i32 %{tag}l, {off32}"),
                    other => return Err(format!("the shuffle mode `{other}`")),
                };
                let _ = writeln!(
                    self.body,
                    "{want}\n  %{tag}d = sub i32 %{tag}w, %{tag}g\n  %{tag}ok = icmp ult i32 %{tag}d, {w}\n  %{tag}s = select i1 %{tag}ok, i32 %{tag}w, i32 %{tag}l\n  %{tag}a = shl i32 %{tag}s, 2\n  %{tag}r = call i32 @llvm.amdgcn.ds.bpermute(i32 %{tag}a, i32 {bits})"
                );
                format!("%{tag}r")
            }
        };
        Ok(got)
    }

    /// The `, align N` of a load or store: what `{align = N}` on the op promises, else a lane's for a vector (a `ptr` is a byte address), else none.
    fn align_of(&self, op: OpId, ty: Ty) -> String {
        let promised = attr_of(self.ctx, self.module, op, "alignment").and_then(|a| int_of(self.ctx, self.module, a)).filter(|n| *n > 0 && (*n as u128).is_power_of_two());
        match (promised, ty) {
            (Some(n), _) => format!(", align {n}"),
            (None, Ty::Vec(..)) => format!(", align {}", ty.lane_bytes()),
            _ => String::new(),
        }
    }

    /// `vector.reduction`: the lanes taken out and combined in order.
    fn reduction(&mut self, op: OpId) -> Result<(), String> {
        let (v, tv) = self.operand(op, 0)?;
        let kind = attr_text(self.ctx, self.module, op, "kind").ok_or("a reduction with no kind")?;
        let lane = tv.lane();
        let (llv, lll) = (tv.ll(), lane.ll());
        let id = op.index();
        let mut acc = String::new();
        for i in 0..tv.lanes() {
            let x = format!("%rd{id}x{i}");
            let _ = writeln!(self.body, "  {x} = extractelement {llv} {v}, i32 {i}");
            if i == 0 {
                acc = x;
                continue;
            }
            let next = format!("%rd{id}n{i}");
            let float = lane.is_float();
            match (kind.as_str(), float) {
                ("add" | "mul" | "and" | "or" | "xor", false) => {
                    let _ = writeln!(self.body, "  {next} = {kind} {lll} {acc}, {x}");
                }
                ("add", true) => {
                    let _ = writeln!(self.body, "  {next} = fadd {lll} {acc}, {x}");
                }
                ("mul", true) => {
                    let _ = writeln!(self.body, "  {next} = fmul {lll} {acc}, {x}");
                }
                ("minsi" | "maxsi" | "minui" | "maxui", false) => {
                    let cmp = match kind.as_str() {
                        "minsi" => "slt",
                        "maxsi" => "sgt",
                        "minui" => "ult",
                        _ => "ugt",
                    };
                    let _ = writeln!(self.body, "  {next}c = icmp {cmp} {lll} {acc}, {x}\n  {next} = select i1 {next}c, {lll} {acc}, {lll} {x}");
                }
                ("minnumf" | "maxnumf" | "minimumf" | "maximumf", true) => {
                    let f = kind.trim_end_matches('f');
                    let intr = format!("llvm.{f}.{}", lane.suffix());
                    self.declare(format!("declare {lll} @{intr}({lll}, {lll})"));
                    let _ = writeln!(self.body, "  {next} = call {lll} @{intr}({lll} {acc}, {lll} {x})");
                }
                (other, _) => return Err(format!("the reduction `{other}` on this type")),
            }
            acc = next;
        }
        if lane.is_float() {
            self.put(op, format!("fadd {lll} {acc}, -0.0"));
        } else {
            self.put(op, format!("add {lll} {acc}, 0"));
        }
        Ok(())
    }

    /// `gpu.mma`: each thread takes the output elements `lin`, `lin + threads`, … and sums their products with `fma`, in loops of blocks of their own
    /// (`self.cur` moves to the last of them), between two barriers.
    fn mma(&mut self, op: OpId) -> Result<(), String> {
        let dim = |k: &str| attr_of(self.ctx, self.module, op, k).and_then(|a| int_of(self.ctx, self.module, a)).filter(|n| *n > 0).ok_or_else(|| format!("gpu.mma needs a positive {k}"));
        let (m, n, k) = (dim("m")?, dim("n")?, dim("k")?);
        let (a, _) = self.operand(op, 0)?;
        let (b, _) = self.operand(op, 1)?;
        let (c, _) = self.operand(op, 2)?;
        self.note_store(op, 2, &c);
        if attr_text(self.ctx, self.module, op, "units").as_deref() == Some("tensor") {
            return self.mma_tensor(op, (m, n, k), (&a, &b, &c));
        }
        let threads: i64 = self.kernel.block.iter().product();
        let id = op.index();
        let (tid, barrier) = match self.arch {
            Arch::Nvptx => (["llvm.nvvm.read.ptx.sreg.tid.x", "llvm.nvvm.read.ptx.sreg.tid.y", "llvm.nvvm.read.ptx.sreg.tid.z"], "llvm.nvvm.barrier0"),
            Arch::Amdgcn => (["llvm.amdgcn.workitem.id.x", "llvm.amdgcn.workitem.id.y", "llvm.amdgcn.workitem.id.z"], "llvm.amdgcn.s.barrier"),
        };
        self.declare(format!("declare void @{barrier}()"));
        self.declare("declare float @llvm.fma.f32(float, float, float)".into());
        for t in tid {
            self.declare(format!("declare i32 @{t}()"));
        }
        let [bx, by, _] = self.kernel.block;
        let p = format!("mma{id}");
        let prev = self.cur.clone();
        let _ = writeln!(
            self.body,
            "  %{p}x = call i32 @{}()\n  %{p}y = call i32 @{}()\n  %{p}z = call i32 @{}()\n  %{p}a = mul i32 %{p}y, {bx}\n  %{p}b = mul i32 %{p}z, {}\n  %{p}c = add i32 %{p}x, %{p}a\n  %{p}lin = add i32 %{p}c, %{p}b\n  call void @{barrier}()\n  br label %{p}_e",
            tid[0], tid[1], tid[2], bx * by
        );
        let prev_ref = prev.clone();
        let _ = writeln!(
            self.body,
            "{p}_e:\n  %{p}e = phi i32 [ %{p}lin, %{prev_ref} ], [ %{p}en, %{p}_next ]\n  %{p}go = icmp ult i32 %{p}e, {mn}\n  br i1 %{p}go, label %{p}_body, label %{p}_done\n{p}_body:\n  %{p}i = udiv i32 %{p}e, {n}\n  %{p}j = urem i32 %{p}e, {n}\n  %{p}cp = getelementptr float, ptr {c}, i32 %{p}e\n  %{p}c0 = load float, ptr %{p}cp\n  %{p}ir = mul i32 %{p}i, {k}\n  br label %{p}_k\n{p}_k:\n  %{p}t = phi i32 [ 0, %{p}_body ], [ %{p}tn, %{p}_k ]\n  %{p}acc = phi float [ %{p}c0, %{p}_body ], [ %{p}an, %{p}_k ]\n  %{p}ai = add i32 %{p}ir, %{p}t\n  %{p}ap = getelementptr float, ptr {a}, i32 %{p}ai\n  %{p}av = load float, ptr %{p}ap\n  %{p}tm = mul i32 %{p}t, {n}\n  %{p}bi = add i32 %{p}tm, %{p}j\n  %{p}bp = getelementptr float, ptr {b}, i32 %{p}bi\n  %{p}bv = load float, ptr %{p}bp\n  %{p}an = call float @llvm.fma.f32(float %{p}av, float %{p}bv, float %{p}acc)\n  %{p}tn = add i32 %{p}t, 1\n  %{p}kd = icmp ult i32 %{p}tn, {k}\n  br i1 %{p}kd, label %{p}_k, label %{p}_next\n{p}_next:\n  store float %{p}an, ptr %{p}cp\n  %{p}en = add i32 %{p}e, {threads}\n  br label %{p}_e\n{p}_done:\n  call void @{barrier}()",
            mn = m * n
        );
        self.cur = format!("{p}_done");
        Ok(())
    }

    /// `gpu.mma {units = "tensor"}` on an NVIDIA chip with tensor cores (`sm_80` and later): one `mma.sync.m16n8k8` of tf32 inputs by the one warp of
    /// the block. Each lane loads its fragments of the tiles by the layout PTX gives (`gid = lane / 4`, `tig = lane % 4`), so the tiles stay row-major
    /// in memory. The inputs are rounded to tf32, so the product is not the fused-`f32` one of the loops. **Not run: the layout and the
    /// intrinsic follow PTX's documentation, and LLVM accepts the text, but no tensor core has been tried.**
    fn mma_tensor(&mut self, op: OpId, (m, n, k): (i128, i128, i128), (a, b, c): (&str, &str, &str)) -> Result<(), String> {
        if self.arch == Arch::Amdgcn {
            return self.mma_mfma(op, (m, n, k), (a, b, c));
        }
        let sm = self.target.cpu.as_str().strip_prefix("sm_").and_then(|n| n.parse::<u32>().ok()).unwrap_or(0);
        if sm < 80 {
            return Err("tensor units need an NVIDIA chip of sm_80 or later (name it in the target)".into());
        }
        if (m, n, k) != (16, 8, 8) || self.kernel.block != [32, 1, 1] {
            return Err("tensor units: a 16×8×8 tile, by a block of one warp (32 × 1 × 1 threads)".into());
        }
        let id = op.index();
        let p = format!("tc{id}");
        self.declare("declare void @llvm.nvvm.barrier0()".into());
        self.declare("declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()".into());
        self.declare("declare i32 @llvm.nvvm.f2tf32.rna(float)".into());
        self.declare("declare { float, float, float, float } @llvm.nvvm.mma.m16n8k8.row.col.tf32(i32, i32, i32, i32, i32, i32, float, float, float, float)".into());
        let _ = writeln!(
            self.body,
            "  %{p}lane = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n  %{p}g = lshr i32 %{p}lane, 2\n  %{p}t = and i32 %{p}lane, 3\n  %{p}g8 = add i32 %{p}g, 8\n  %{p}t4 = add i32 %{p}t, 4\n  %{p}t2 = shl i32 %{p}t, 1\n  %{p}t21 = add i32 %{p}t2, 1\n  call void @llvm.nvvm.barrier0()"
        );
        // element (row, col) of a tile with 8 columns
        let at = |body: &mut String, tag: &str, base: &str, row: &str, col: &str, tf32: bool| -> String {
            let _ = writeln!(
                body,
                "  %{p}{tag}r = shl i32 {row}, 3\n  %{p}{tag}i = add i32 %{p}{tag}r, {col}\n  %{p}{tag}p = getelementptr float, ptr {base}, i32 %{p}{tag}i\n  %{p}{tag}f = load float, ptr %{p}{tag}p"
            );
            if tf32 {
                let _ = writeln!(body, "  %{p}{tag}v = call i32 @llvm.nvvm.f2tf32.rna(float %{p}{tag}f)");
                format!("%{p}{tag}v")
            } else {
                format!("%{p}{tag}f")
            }
        };
        let (g, g8, t, t4, t2, t21) = (format!("%{p}g"), format!("%{p}g8"), format!("%{p}t"), format!("%{p}t4"), format!("%{p}t2"), format!("%{p}t21"));
        let a0 = at(&mut self.body, "a0", a, &g, &t, true);
        let a1 = at(&mut self.body, "a1", a, &g8, &t, true);
        let a2 = at(&mut self.body, "a2", a, &g, &t4, true);
        let a3 = at(&mut self.body, "a3", a, &g8, &t4, true);
        let b0 = at(&mut self.body, "b0", b, &t, &g, true);
        let b1 = at(&mut self.body, "b1", b, &t4, &g, true);
        let c0 = at(&mut self.body, "c0", c, &g, &t2, false);
        let c1 = at(&mut self.body, "c1", c, &g, &t21, false);
        let c2 = at(&mut self.body, "c2", c, &g8, &t2, false);
        let c3 = at(&mut self.body, "c3", c, &g8, &t21, false);
        let _ = writeln!(
            self.body,
            "  %{p}d = call {{ float, float, float, float }} @llvm.nvvm.mma.m16n8k8.row.col.tf32(i32 {a0}, i32 {a1}, i32 {a2}, i32 {a3}, i32 {b0}, i32 {b1}, float {c0}, float {c1}, float {c2}, float {c3})"
        );
        for (i, tag) in ["c0", "c1", "c2", "c3"].iter().enumerate() {
            let _ = writeln!(self.body, "  %{p}o{i} = extractvalue {{ float, float, float, float }} %{p}d, {i}\n  store float %{p}o{i}, ptr %{p}{tag}p");
        }
        let _ = writeln!(self.body, "  call void @llvm.nvvm.barrier0()");
        Ok(())
    }

    /// `gpu.mma {units = "tensor"}` on an AMD chip with MFMA (the CDNA ones: gfx908, gfx90a, gfx94x): `v_mfma_f32_16x16x4f32` on 16×16 output tiles and steps of 4 along
    /// `k`, one wave of 64 lanes (the block is 64 × 1 × 1). Lane `l` holds A[l % 16][l / 16] and B[l / 16][l % 16] for a step, and four rows of the
    /// accumulator: C[4·(l / 16) + r][l % 16]. The steps are unrolled (at most 64 of them). **Not run: the layout follows AMD's matrix instruction
    /// documentation, and LLVM accepts the text, but no MFMA has been tried.**
    fn mma_mfma(&mut self, op: OpId, (m, n, k): (i128, i128, i128), (a, b, c): (&str, &str, &str)) -> Result<(), String> {
        let chip = self.target.cpu.as_str();
        if !matches!(chip, "gfx908" | "gfx90a" | "gfx940" | "gfx941" | "gfx942" | "gfx950") {
            return Err("tensor units on AMD need a CDNA chip with MFMA (gfx908, gfx90a, gfx94x: name it in the target)".into());
        }
        if m % 16 != 0 || n % 16 != 0 || k % 4 != 0 || self.kernel.block != [64, 1, 1] || (m / 16) * (n / 16) * (k / 4) > 64 {
            return Err("tensor units on AMD: a tile of multiples of 16 × 16 × 4 (at most 64 steps), by a block of one wave (64 × 1 × 1 threads)".into());
        }
        self.declare("declare void @llvm.amdgcn.s.barrier()".into());
        self.declare("declare i32 @llvm.amdgcn.workitem.id.x()".into());
        self.declare("declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float, float, <4 x float>, i32 immarg, i32 immarg, i32 immarg)".into());
        let p = format!("mf{}", op.index());
        let _ = writeln!(
            self.body,
            "  %{p}lane = call i32 @llvm.amdgcn.workitem.id.x()\n  %{p}col = and i32 %{p}lane, 15\n  %{p}g = lshr i32 %{p}lane, 4\n  %{p}g4 = shl i32 %{p}g, 2\n  call void @llvm.amdgcn.s.barrier()"
        );
        let mut tile = 0;
        for ti in 0..(m / 16) {
            for tj in 0..(n / 16) {
                let t = format!("{p}t{tile}");
                tile += 1;
                // the accumulator: four rows of this lane's column
                let mut vec = String::from("zeroinitializer");
                for r in 0..4 {
                    let _ = writeln!(
                        self.body,
                        "  %{t}cr{r} = add i32 %{p}g4, {row}\n  %{t}cm{r} = mul i32 %{t}cr{r}, {n}\n  %{t}ci{r} = add i32 %{t}cm{r}, %{p}col\n  %{t}ca{r} = add i32 %{t}ci{r}, {off}\n  %{t}cp{r} = getelementptr float, ptr {c}, i32 %{t}ca{r}\n  %{t}cv{r} = load float, ptr %{t}cp{r}",
                        row = r + ti * 16,
                        off = tj * 16
                    );
                    let _ = writeln!(self.body, "  %{t}ins{r} = insertelement <4 x float> {}, float %{t}cv{r}, i32 {r}", if r == 0 { "zeroinitializer".to_owned() } else { format!("%{t}ins{}", r - 1) });
                    vec = format!("%{t}ins{r}");
                }
                let mut acc = vec;
                for ks in 0..(k / 4) {
                    let _ = writeln!(
                        self.body,
                        "  %{t}ar{ks} = add i32 %{p}col, {arow}\n  %{t}am{ks} = mul i32 %{t}ar{ks}, {k}\n  %{t}ak{ks} = add i32 %{p}g, {kc}\n  %{t}ai{ks} = add i32 %{t}am{ks}, %{t}ak{ks}\n  %{t}ap{ks} = getelementptr float, ptr {a}, i32 %{t}ai{ks}\n  %{t}av{ks} = load float, ptr %{t}ap{ks}\n  %{t}br{ks} = add i32 %{p}g, {kr}\n  %{t}bm{ks} = mul i32 %{t}br{ks}, {n}\n  %{t}bj{ks} = add i32 %{p}col, {bcol}\n  %{t}bi{ks} = add i32 %{t}bm{ks}, %{t}bj{ks}\n  %{t}bp{ks} = getelementptr float, ptr {b}, i32 %{t}bi{ks}\n  %{t}bv{ks} = load float, ptr %{t}bp{ks}\n  %{t}mf{ks} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %{t}av{ks}, float %{t}bv{ks}, <4 x float> {acc}, i32 0, i32 0, i32 0)",
                        arow = ti * 16,
                        kc = ks * 4,
                        kr = ks * 4,
                        bcol = tj * 16
                    );
                    acc = format!("%{t}mf{ks}");
                }
                for r in 0..4 {
                    let _ = writeln!(self.body, "  %{t}o{r} = extractelement <4 x float> {acc}, i32 {r}\n  store float %{t}o{r}, ptr %{t}cp{r}");
                }
            }
        }
        let _ = writeln!(self.body, "  call void @llvm.amdgcn.s.barrier()");
        Ok(())
    }

    /// `gpu.subgroup_reduce`: a tree of pairs with the lane xor 1, xor 2, … (the lower lane's value first), each step a butterfly shuffle.
    fn subgroup_reduce(&mut self, op: OpId) -> Result<(), String> {
        let (v, ty) = self.operand(op, 0)?;
        let width = self
            .constant_of(self.module.op(op).operands[1].value)
            .filter(|w| w.is_power_of_two() && *w <= 32)
            .ok_or("a gpu.subgroup_reduce whose width is not a constant power of two up to 32")?;
        let kind = attr_text(self.ctx, self.module, op, "op").ok_or("gpu.subgroup_reduce has no op")?;
        if !matches!(ty, Ty::Int(32) | Ty::Float) {
            return Err("gpu.subgroup_reduce of a value that is not 32 bits (i32 or f32)".into());
        }
        let threads: i64 = self.kernel.block.iter().product();
        if threads >= 32 && threads % 32 != 0 {
            return Err("a gpu.subgroup_reduce in a block that is not a whole number of warps".into());
        }
        let id = op.index();
        let (tid_intr, _) = match self.arch {
            Arch::Nvptx => ("llvm.nvvm.read.ptx.sreg.tid.x", ()),
            Arch::Amdgcn => ("llvm.amdgcn.workitem.id.x", ()),
        };
        self.declare(format!("declare i32 @{tid_intr}()"));
        // (the lane that breaks ties is the thread's number in the warp, from the x id: a block is one warp row)
        let _ = writeln!(self.body, "  %sr{id}t = call i32 @{tid_intr}()");
        let llty = ty.ll();
        let mut acc = v;
        let mut stride = 1u64;
        while stride < width {
            let tag = format!("sr{id}s{stride}");
            let bits = if ty == Ty::Float {
                let _ = writeln!(self.body, "  %{tag}b = bitcast float {acc} to i32");
                format!("%{tag}b")
            } else {
                acc.clone()
            };
            let got = self.shuffle_i32(&tag, &bits, &stride.to_string(), "xor", width)?;
            let other = if ty == Ty::Float {
                let _ = writeln!(self.body, "  %{tag}o = bitcast i32 {got} to float");
                format!("%{tag}o")
            } else {
                got
            };
            let _ = writeln!(
                self.body,
                "  %{tag}m = and i32 %sr{id}t, {stride}\n  %{tag}q = icmp eq i32 %{tag}m, 0\n  %{tag}xl = select i1 %{tag}q, {llty} {acc}, {llty} {other}\n  %{tag}xh = select i1 %{tag}q, {llty} {other}, {llty} {acc}"
            );
            let next = format!("%{tag}n");
            let (lo, hi) = (format!("%{tag}xl"), format!("%{tag}xh"));
            match (kind.as_str(), ty.is_float()) {
                ("add" | "mul" | "and" | "or" | "xor", false) => {
                    let _ = writeln!(self.body, "  {next} = {kind} {llty} {lo}, {hi}");
                }
                ("add", true) => {
                    let _ = writeln!(self.body, "  {next} = fadd {llty} {lo}, {hi}");
                }
                ("mul", true) => {
                    let _ = writeln!(self.body, "  {next} = fmul {llty} {lo}, {hi}");
                }
                ("min" | "max", false) => {
                    let cmp = if kind == "min" { "slt" } else { "sgt" };
                    let _ = writeln!(self.body, "  {next}c = icmp {cmp} {llty} {lo}, {hi}\n  {next} = select i1 {next}c, {llty} {lo}, {llty} {hi}");
                }
                ("min" | "max", true) => {
                    let f = if kind == "min" { "minnum" } else { "maxnum" };
                    let intr = format!("llvm.{f}.{}", ty.suffix());
                    self.declare(format!("declare {llty} @{intr}({llty}, {llty})"));
                    let _ = writeln!(self.body, "  {next} = call {llty} @{intr}({llty} {lo}, {llty} {hi})");
                }
                (other, _) => return Err(format!("gpu.subgroup_reduce `{other}` on this type")),
            }
            acc = next;
            stride *= 2;
        }
        if ty.is_float() {
            self.put(op, format!("fadd {llty} {acc}, -0.0"));
        } else {
            self.put(op, format!("add {llty} {acc}, 0"));
        }
        Ok(())
    }

    /// `gpu.all_reduce`: each thread stores its value in a shared array, all wait, each reads every slot in thread order and combines them, all wait.
    fn all_reduce(&mut self, op: OpId) -> Result<(), String> {
        let threads: i64 = self.kernel.block.iter().product();
        if threads > 64 {
            return Err("gpu.all_reduce over more than 64 threads".into());
        }
        let (v, ty) = self.operand(op, 0)?;
        let kind = attr_text(self.ctx, self.module, op, "op").ok_or("gpu.all_reduce has no op")?;
        let id = op.index();
        let llty = ty.ll();
        let n = self.shared;
        self.shared += 1;
        let _ = writeln!(self.globals, "@shared{n} = internal addrspace(3) global [{threads} x {llty}] undef, align 16");
        let (tid, barrier) = match self.arch {
            Arch::Nvptx => (["llvm.nvvm.read.ptx.sreg.tid.x", "llvm.nvvm.read.ptx.sreg.tid.y", "llvm.nvvm.read.ptx.sreg.tid.z"], "llvm.nvvm.barrier0"),
            Arch::Amdgcn => (["llvm.amdgcn.workitem.id.x", "llvm.amdgcn.workitem.id.y", "llvm.amdgcn.workitem.id.z"], "llvm.amdgcn.s.barrier"),
        };
        self.declare(format!("declare void @{barrier}()"));
        for t in tid {
            self.declare(format!("declare i32 @{t}()"));
        }
        let [bx, by, _] = self.kernel.block;
        let _ = writeln!(
            self.body,
            "  %rt{id}x = call i32 @{}()\n  %rt{id}y = call i32 @{}()\n  %rt{id}z = call i32 @{}()\n  %rt{id}a = mul i32 %rt{id}y, {bx}\n  %rt{id}b = mul i32 %rt{id}z, {}\n  %rt{id}c = add i32 %rt{id}x, %rt{id}a\n  %rt{id}lin = add i32 %rt{id}c, %rt{id}b\n  %rt{id}base = addrspacecast ptr addrspace(3) @shared{n} to ptr\n  %rt{id}mine = getelementptr {llty}, ptr %rt{id}base, i32 %rt{id}lin\n  store {llty} {v}, ptr %rt{id}mine\n  call void @{barrier}()",
            tid[0], tid[1], tid[2], bx * by
        );
        let mut acc = String::new();
        for i in 0..threads {
            let _ = writeln!(self.body, "  %rt{id}p{i} = getelementptr {llty}, ptr %rt{id}base, i32 {i}\n  %rt{id}l{i} = load {llty}, ptr %rt{id}p{i}");
            if i == 0 {
                acc = format!("%rt{id}l0");
                continue;
            }
            let next = format!("%rt{id}c{i}");
            let b = format!("%rt{id}l{i}");
            match (kind.as_str(), ty.is_float()) {
                ("add", false) | ("mul", false) | ("and", false) | ("or", false) | ("xor", false) => {
                    let _ = writeln!(self.body, "  {next} = {kind} {llty} {acc}, {b}");
                }
                ("add", true) => {
                    let _ = writeln!(self.body, "  {next} = fadd {llty} {acc}, {b}");
                }
                ("mul", true) => {
                    let _ = writeln!(self.body, "  {next} = fmul {llty} {acc}, {b}");
                }
                ("min" | "max", false) => {
                    let cmp = if kind == "min" { "slt" } else { "sgt" };
                    let _ = writeln!(self.body, "  {next}c = icmp {cmp} {llty} {acc}, {b}\n  {next} = select i1 {next}c, {llty} {acc}, {llty} {b}");
                }
                ("min" | "max", true) => {
                    let f = if kind == "min" { "minnum" } else { "maxnum" };
                    let intr = format!("llvm.{f}.{}", ty.suffix());
                    self.declare(format!("declare {llty} @{intr}({llty}, {llty})"));
                    let _ = writeln!(self.body, "  {next} = call {llty} @{intr}({llty} {acc}, {llty} {b})");
                }
                (other, _) => return Err(format!("gpu.all_reduce `{other}` on this type")),
            }
            acc = next;
        }
        let _ = writeln!(self.body, "  call void @{barrier}()");
        self.put(op, format!("add {llty} {acc}, 0").replace("add float", "fadd float").replace("add double", "fadd double").replace("add half", "fadd half").replace(", 0", if ty.is_float() { ", -0.0" } else { ", 0" }));
        Ok(())
    }

    /// Records that `op` writes through its operand `at` (`p` is it as LLVM text): the buffer it is an address in, or any of them when that is not known.
    fn note_store(&mut self, op: OpId, at: usize, p: &str) {
        match self.root.get(&self.module.op(op).operands[at].value) {
            Some(&r) => self.written[r] = true,
            // (shared memory is not a buffer; any other pointer might be one)
            None if !p.starts_with("%v") || !self.is_shared_at(op, at) => self.writes_any = true,
            None => {}
        }
    }

    /// Whether the pointer a `llvm.store` writes through is shared memory (`gpu.shared`, or an offset of it).
    fn is_shared_at(&self, store: OpId, at: usize) -> bool {
        let mut v = self.module.op(store).operands[at].value;
        loop {
            let ValueDef::OpResult { op } = self.module.value(v).def else {
                return false;
            };
            match name_of(self.module, op) {
                "gpu.shared" => return true,
                "llvm.getelementptr" => v = self.module.op(op).operands[0].value,
                _ => return false,
            }
        }
    }

    fn constant_of(&self, v: ValueId) -> Option<u64> {
        let ValueDef::OpResult { op } = self.module.value(v).def else {
            return None;
        };
        if name_of(self.module, op) != "arith.constant" {
            return None;
        }
        int_of(self.ctx, self.module, attr_of(self.ctx, self.module, op, "value")?)?.try_into().ok()
    }

    /// Inline assembly: the text and constraints the host path gives the block, called with the operands.
    fn asm(&mut self, op: OpId) -> Result<(), String> {
        let spec = dark_lang_dil::vm::asm::spec_of(self.ctx, self.module, op)?;
        let n = self.module.op(op).operands.len();
        let mut args = Vec::new();
        for i in 0..n {
            let (a, t) = self.operand(op, i)?;
            args.push(format!("{} {a}", t.ll()));
        }
        let rets: Vec<Ty> = self
            .module
            .op(op)
            .results
            .iter()
            .map(|(v, _)| self.ty(self.module.value(*v).ty))
            .collect::<Result<_, _>>()?;
        let ret = match rets.as_slice() {
            [] => "void".to_owned(),
            [one] => one.ll(),
            many => format!("{{ {} }}", many.iter().map(|t| t.ll()).collect::<Vec<_>>().join(", ")),
        };
        let side = if spec.side_effects { " sideeffect" } else { "" };
        let call = format!("call {ret} asm{side} \"{}\", \"{}\"({})", escape(&spec.text), escape(&spec.constraints), args.join(", "));
        match rets.as_slice() {
            [] => {
                let _ = writeln!(self.body, "  {call}");
            }
            [_] => self.put(op, call),
            many => {
                let packed = format!("%asm{}", op.index());
                let _ = writeln!(self.body, "  {packed} = {call}");
                for (i, (v, _)) in self.module.op(op).results.iter().enumerate() {
                    let _ = writeln!(self.body, "  {} = extractvalue {ret} {packed}, {i}", self.name(*v));
                    let _ = many;
                }
            }
        }
        Ok(())
    }
}

fn escape(text: &str) -> String {
    let mut out = String::new();
    for b in text.bytes() {
        match b {
            b'\\' => out.push_str("\\5C"),
            b'"' => out.push_str("\\22"),
            b'\n' => out.push_str("\\0A"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                let _ = write!(out, "\\{b:02X}");
            }
        }
    }
    out
}

mod backend;
pub mod driver;

/// The object file of a compiled kernel, for a linker (AMD).
pub fn object(c: &Compiled, cpu: &str) -> Result<Vec<u8>, String> {
    backend::object(&c.llvm, c.arch.triple(), cpu)
}
