//! The body of a `gpu.launch` as a Metal Shading Language kernel. LLVM has no backend for Apple's GPUs (AIR is undocumented), so the text is Metal's own: the
//! Metal compiler turns it into a library (a metallib in memory) when the kernel is first launched.
//!
//! What a kernel may hold: integers up to 64 bits (held as the unsigned type of their width, signed operations cast), `index` (`ulong`), `half`, `bfloat`,
//! `float` and `bool` (no `f64`: Metal has none); `arith`, float `math`, `cf` blocks (more than one block is a loop over a `switch`, as in WGSL, but a
//! barrier may be in it), `ptr` loads and stores of those, 32-bit atomics, `gpu.*` (ids, sizes, shared memory in `threadgroup` arrays, barrier, all-reduce,
//! subgroup reduce and shuffle on the simdgroup, `gpu.mma` as loops or as `simdgroup_matrix`), and `target.if` (answered for the device). No inline assembly.
//!
//! A `ptr` is a `device` or `threadgroup` pointer to bytes, with the space known where the pointer is made, so a pointer cannot be a block argument. Each
//! `buffers(…)` entry the body uses is a `device uchar*` argument, and the scalars the function made before the launch come in one `constant` buffer, 8 bytes
//! each.

use std::collections::HashMap;
use std::fmt::Write;

use dark_lang_dil::parser::ir::ids::TypeId;
use dark_lang_dil::parser::ir::layout::{field_offsets, layout_of};

use dark_lang_dil::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::{BlockId, OpId, ValueId},
    module::Module,
    types::{FloatKind, Type},
    value::ValueDef,
};
use dark_lang_dil::vm::{Value, gpu::Kernel};
use dark_lang_features::target::TargetSpec;

/// A kernel, and what to bind to it.
pub struct Shader {
    pub source: String,
    /// The 8-byte slots of the `constant` buffer (binding 0).
    pub params: Vec<u64>,
    /// The `buffers` of the launch the body uses, in binding order (binding 1, 2, …), as indices into `Kernel::buffers`.
    pub buffers: Vec<usize>,
    /// For each of `buffers`: whether the body stores to it (only those are copied back).
    pub written: Vec<bool>,
}

/// An AOT-compiled Metal kernel with dynamic grid/block sizes and symbolic captured-scalar slots.
pub struct AotShader {
    pub source: String,
    /// Captured scalar `ValueId`s in exact 8-byte slot order (`params + slot * 8`, binding 0).
    pub param_values: Vec<ValueId>,
    /// The `buffers` of the launch the body uses, in binding order (binding 1, 2, …), as indices into `launch`'s buffers.
    pub buffers: Vec<usize>,
    /// For each of `buffers`: whether the body stores to it.
    pub written: Vec<bool>,
}

/// The element of a vector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sc {
    Bool,
    Int(u32),
    Half,
    Float,
}

impl Sc {
    fn ty(self) -> Ty {
        match self {
            Sc::Bool => Ty::Bool,
            Sc::Int(b) => Ty::Int(b),
            Sc::Half => Ty::Half,
            Sc::Float => Ty::Float,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    Bool,
    Int(u32),
    Half,
    Brain,
    Float,
    /// A vector of 2 to 4 lanes (`float4`, `uint2`, …).
    Vec(Sc, u32),
}

impl Ty {
    fn msl(self) -> String {
        match self {
            Ty::Bool => "bool".into(),
            Ty::Int(8) => "uchar".into(),
            Ty::Int(16) => "ushort".into(),
            Ty::Int(32) => "uint".into(),
            Ty::Int(_) => "ulong".into(),
            Ty::Half => "half".into(),
            Ty::Brain => "bfloat".into(),
            Ty::Float => "float".into(),
            Ty::Vec(sc, n) => format!("{}{n}", sc.ty().msl()),
        }
    }

    /// The signed type of the same width (what signed operations cast to).
    fn signed(self) -> String {
        match self {
            Ty::Int(8) => "char".into(),
            Ty::Int(16) => "short".into(),
            Ty::Int(32) => "int".into(),
            Ty::Int(_) => "long".into(),
            Ty::Vec(Sc::Int(b), n) => format!("{}{n}", Ty::Int(b).signed()),
            other => other.msl(),
        }
    }

    fn is_float(self) -> bool {
        match self {
            Ty::Vec(sc, _) => sc.ty().is_float(),
            other => matches!(other, Ty::Half | Ty::Brain | Ty::Float),
        }
    }

    /// The bits of one lane (of the value itself when it is no vector).
    fn bits(self) -> u32 {
        match self {
            Ty::Bool => 8,
            Ty::Int(b) => b,
            Ty::Half | Ty::Brain => 16,
            Ty::Float => 32,
            Ty::Vec(sc, _) => sc.ty().bits(),
        }
    }

    fn lanes(self) -> u32 {
        match self {
            Ty::Vec(_, n) => n,
            _ => 1,
        }
    }

    /// The type of one lane.
    fn lane(self) -> Ty {
        match self {
            Ty::Vec(sc, _) => sc.ty(),
            other => other,
        }
    }

    /// The same shape with `bool` lanes (what a comparison gives).
    fn of_bool(self) -> Ty {
        match self {
            Ty::Vec(_, n) => Ty::Vec(Sc::Bool, n),
            _ => Ty::Bool,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Space {
    Device,
    Threadgroup,
    /// A slot of one thread's stack (`llvm.alloca`).
    Thread,
}

impl Space {
    fn word(self) -> &'static str {
        match self {
            Space::Device => "device",
            Space::Threadgroup => "threadgroup",
            Space::Thread => "thread",
        }
    }
}

#[derive(Clone)]
enum Val {
    Scalar(String, Ty),
    /// A pointer as an expression of type `<space> uchar*`.
    Ptr(String, Space, Option<usize>),
    /// A struct, held as its fields.
    Struct(Vec<Val>),
}

struct Emitter<'a> {
    ctx: &'a Context,
    module: &'a Module,
    kernel: &'a Kernel<'a>,
    target: &'a TargetSpec,
    values: HashMap<ValueId, Val>,
    /// The flag of a `cmpxchg` (its result is `{old, swapped}`: the value stands for `old`).
    swapped: HashMap<ValueId, Val>,
    used: Vec<usize>,
    written: Vec<bool>,
    params: Vec<u64>,
    param_values: Vec<ValueId>,
    aot: bool,
    prologue: String,
    decls: String,
    body: String,
    next: usize,
    multi: bool,
    uses_mpp: bool,
    index: HashMap<BlockId, usize>,
    pad: String,
}

pub fn emit(kernel: &Kernel<'_>, target: &TargetSpec) -> Result<Shader, String> {
    // vectors of more than 4 lanes are cut first (`legalize-gpu-vectors`, on a copy)
    let legal = dark_lang_dil::vm::gpu::legalize_vectors(kernel, 4)?;
    let owned;
    let kernel = match &legal {
        Some(copy) => {
            owned = kernel.with_module(copy);
            &owned
        }
        None => kernel,
    };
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
        values: HashMap::new(),
        swapped: HashMap::new(),
        used: Vec::new(),
        written: Vec::new(),
        params: Vec::new(),
        param_values: Vec::new(),
        aot: false,
        prologue: String::new(),
        decls: String::new(),
        body: String::new(),
        next: 0,
        multi: blocks.len() > 1,
        uses_mpp: false,
        index: blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect(),
        pad: "    ".into(),
    };
    if e.multi {
        if !e.try_structured(&blocks)? {
            e.machine(&blocks)?;
        }
    } else {
        e.block(blocks[0])?;
    }
    let mut args = String::from("constant uchar* params [[buffer(0)]]");
    for i in 0..e.used.len() {
        let _ = write!(args, ",\n    device uchar* b{i} [[buffer({})]]", i + 1);
    }
    args.push_str(",\n    uint3 tid3 [[thread_position_in_threadgroup]],\n    uint3 bid3 [[threadgroup_position_in_grid]],\n    uint lin [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]");
    let mut source = if e.uses_mpp {
        String::from("// metal4\n#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n\n")
    } else {
        String::from("#include <metal_stdlib>\nusing namespace metal;\n\n")
    };
    let _ = write!(source, "kernel void kernel_main(\n    {args}) {{\n{}{}{}}}\n", e.decls, e.prologue, e.body);
    let mut written = e.written;
    written.resize(e.used.len(), false);
    Ok(Shader { source, params: e.params, buffers: e.used, written })
}

/// Emits an AOT Metal Shading Language kernel directly from a `gpu.launch` op without needing
/// runtime VM values (uses `threads_per_threadgroup` / `threadgroups_per_grid` for dynamic
/// grid/block dimensions and records captured scalar `ValueId`s in 8-byte `params` slot order).
pub fn emit_aot(
    ctx: &Context,
    module: &Module,
    launch_op: OpId,
    target: &TargetSpec,
) -> Result<AotShader, String> {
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
    let dummy_lookup = |_: ValueId| -> Result<Value, String> { Ok(Value::Int(0)) };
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
    let kernel = &kernel;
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
        values: HashMap::new(),
        swapped: HashMap::new(),
        used: Vec::new(),
        written: Vec::new(),
        params: Vec::new(),
        param_values: Vec::new(),
        aot: true,
        prologue: String::new(),
        decls: String::new(),
        body: String::new(),
        next: 0,
        multi: blocks.len() > 1,
        uses_mpp: false,
        index: blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect(),
        pad: "    ".into(),
    };
    if e.multi {
        if !e.try_structured(&blocks)? {
            e.machine(&blocks)?;
        }
    } else {
        e.block(blocks[0])?;
    }
    let mut args = String::from("constant uchar* params [[buffer(0)]]");
    for i in 0..e.used.len() {
        let _ = write!(args, ",\n    device uchar* b{i} [[buffer({})]]", i + 1);
    }
    args.push_str(",\n    uint3 tid3 [[thread_position_in_threadgroup]],\n    uint3 bid3 [[threadgroup_position_in_grid]],\n    uint3 tpg3 [[threads_per_threadgroup]],\n    uint3 gpg3 [[threadgroups_per_grid]],\n    uint lin [[thread_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]");
    let mut source = if e.uses_mpp {
        String::from("// metal4\n#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n\n")
    } else {
        String::from("#include <metal_stdlib>\nusing namespace metal;\n\n")
    };
    let _ = write!(source, "kernel void kernel_main(\n    {args}) {{\n{}{}{}}}\n", e.decls, e.prologue, e.body);
    let mut written = e.written;
    written.resize(e.used.len(), false);
    Ok(AotShader {
        source,
        param_values: e.param_values,
        buffers: e.used,
        written,
    })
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

const BARRIER: &str = "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);";
const TG_BARRIER: &str = "threadgroup_barrier(mem_flags::mem_threadgroup);";

impl Emitter<'_> {
    fn name_of(&self, op: OpId) -> &'static str {
        self.module.get_string(self.module.op(op).name)
    }

    fn ty(&self, ty: dark_lang_dil::parser::ir::ids::TypeId) -> Result<Ty, String> {
        Ok(match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(1)) => Ty::Bool,
            Some(Type::Integer(b)) if matches!(*b, 8 | 16 | 32 | 64) => Ty::Int(*b),
            Some(Type::Index) => Ty::Int(64),
            Some(Type::Float(FloatKind::F16)) => Ty::Half,
            Some(Type::Float(FloatKind::BF16)) => Ty::Brain,
            Some(Type::Float(FloatKind::F32)) => Ty::Float,
            Some(Type::Vector { elem, dims }) => {
                let n = match dims.as_slice() {
                    [dark_lang_dil::parser::ir::types::VecDim::Fixed(n)] if (2..=4).contains(n) => *n,
                    _ => return Err("a vector Metal has no form for (2 to 4 lanes: `legalize-gpu-vectors` cuts wider ones)".into()),
                };
                let sc = match self.ty(*elem)? {
                    Ty::Bool => Sc::Bool,
                    Ty::Int(b) if b < 64 => Sc::Int(b),
                    Ty::Half => Sc::Half,
                    Ty::Float => Sc::Float,
                    _ => return Err("a vector of a type Metal has no vector form for (not i64, bf16)".into()),
                };
                Ty::Vec(sc, n)
            }
            _ => {
                let mut name = String::new();
                let _ = dark_lang_dil::parser::ir::dumper::Writer::new(&mut name).write_type(self.ctx, self.module, ty);
                return Err(format!("a type Metal has no form for: {name} (it has i8 to i64, index, f16, bf16, f32, i1 and structs of them, no f64)"));
            }
        })
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("v{}", self.next)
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

    fn line(&mut self, text: String) {
        let pad = self.pad.clone();
        let _ = writeln!(self.body, "{pad}{text}");
    }

    /// The value `v`: made in the body, or from before the launch (a buffer, or a scalar of the `constant` buffer).
    fn val(&mut self, v: ValueId) -> Result<Val, String> {
        if let Some(found) = self.values.get(&v) {
            return Ok(found.clone());
        }
        if let ValueDef::OpResult { op } = self.module.value(v).def {
            if self.inside(op) {
                return Err(format!("{} is used before it is made", self.name_of(op)));
            }
        }
        if let Some(at) = self
            .kernel
            .buffers
            .iter()
            .position(|b| b.value == v || (self.aot && same_host_ptr(self.ctx, self.module, b.value, v, 0)))
        {
            let slot = match self.used.iter().position(|&u| u == at) {
                Some(slot) => slot,
                None => {
                    self.used.push(at);
                    self.used.len() - 1
                }
            };
            let val = Val::Ptr(format!("b{slot}"), Space::Device, Some(slot));
            self.values.insert(v, val.clone());
            return Ok(val);
        }
        let ty = self.module.value(v).ty;
        if matches!(self.ctx.get_type(ty.base()), Some(Type::Ptr)) {
            return Err("a pointer the launch does not list in buffers(…)".into());
        }
        let ty = self.ty(ty)?;
        let bits: u64 = if self.aot {
            0
        } else {
            match ((self.kernel.value)(v)?, ty) {
                (Value::Int(n), Ty::Int(b)) if b < 64 => (n as u64) & ((1u64 << b) - 1),
                (Value::Int(n), Ty::Int(_)) => n as u64,
                (Value::Int(n), Ty::Bool) => (n & 1) as u64,
                (Value::Float(x), Ty::Float) => u64::from((x as f32).to_bits()),
                (Value::Float(x), Ty::Half) => u64::from(half::f16::from_f64(x).to_bits()),
                (Value::Float(x), Ty::Brain) => u64::from(half::bf16::from_f64(x).to_bits()),
                _ => return Err("a captured value of a kind Metal has no form for".into()),
            }
        };
        let slot = self.params.len();
        self.params.push(bits);
        if self.aot {
            self.param_values.push(v);
        }
        let name = self.fresh();
        let read = match ty {
            Ty::Half | Ty::Brain | Ty::Float => format!("as_type<{}>(*((constant {}*)(params + {})))", ty.msl(), unsigned_of(ty), slot * 8),
            _ => format!("*((constant {}*)(params + {}))", ty.msl(), slot * 8),
        };
        let _ = writeln!(self.prologue, "    const {} {name} = {read};", ty.msl());
        let val = Val::Scalar(name, ty);
        self.values.insert(v, val.clone());
        Ok(val)
    }

    fn scalar(&mut self, op: OpId, i: usize) -> Result<(String, Ty), String> {
        let v = self.module.op(op).operands.get(i).ok_or("a missing operand")?.value;
        match self.val(v)? {
            Val::Scalar(s, t) => Ok((s, t)),
            Val::Ptr(..) => Err("a pointer where a number is expected".into()),
            Val::Struct(_) => Err("a struct where a number is expected".into()),
        }
    }

    fn ptr(&mut self, op: OpId, i: usize) -> Result<(String, Space, Option<usize>), String> {
        let v = self.module.op(op).operands.get(i).ok_or("a missing operand")?.value;
        match self.val(v)? {
            Val::Ptr(p, s, b) => Ok((p, s, b)),
            Val::Scalar(..) => Err("a number where a pointer is expected".into()),
            Val::Struct(_) => Err("a struct where a pointer is expected".into()),
        }
    }

    /// Makes result `i` of `op` a variable holding `expr`.
    fn result_at(&mut self, op: OpId, i: usize, expr: String, ty: Ty) {
        let name = self.fresh();
        let _ = writeln!(self.decls, "    {} {name};", ty.msl());
        self.line(format!("{name} = {expr};"));
        let v = self.module.op(op).results[i].0;
        self.values.insert(v, Val::Scalar(name, ty));
    }

    fn result(&mut self, op: OpId, expr: String, ty: Ty) {
        self.result_at(op, 0, expr, ty);
    }

    fn block(&mut self, block: BlockId) -> Result<(), String> {
        let ops: Vec<OpId> = self.module.block_ops(block).collect();
        for op in ops {
            self.op(op)?;
        }
        Ok(())
    }

    /// Attempts to emit a reducible CFG directly as structured `if`/`else`/`while (true)` loops
    /// without a `pc` state-machine `switch`, enabling Metal's compiler to unroll and pipeline
    /// inner loops. Returns `Ok(false)` (leaving emitter state clean) if the CFG is irreducible
    /// or has multi-exit loops, so the caller falls back to `self.machine(blocks)`.
    fn try_structured(&mut self, blocks: &[BlockId]) -> Result<bool, String> {
        let n = blocks.len();
        if n > 64 {
            return Ok(false);
        }
        // 1. Build successor / predecessor lists.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, &b) in blocks.iter().enumerate() {
            if let Some(term) = self.module.block_ops(b).last() {
                for s in &self.module.op(term).successors {
                    let Some(&ti) = self.index.get(&s.block) else {
                        return Ok(false);
                    };
                    if !succs[i].contains(&ti) {
                        succs[i].push(ti);
                        preds[ti].push(i);
                    }
                }
            }
        }
        // 2. Reachability from entry (0).
        let mut reach = 1u64;
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            for &v in &succs[u] {
                if (reach & (1u64 << v)) == 0 {
                    reach |= 1u64 << v;
                    stack.push(v);
                }
            }
        }
        // 3. Dominator bitsets (forward dataflow).
        let all = reach;
        let mut dom = vec![all; n];
        dom[0] = 1u64;
        let mut changed = true;
        while changed {
            changed = false;
            for i in 1..n {
                if (reach & (1u64 << i)) == 0 {
                    continue;
                }
                let mut d = all;
                for &p in &preds[i] {
                    if (reach & (1u64 << p)) != 0 {
                        d &= dom[p];
                    }
                }
                d |= 1u64 << i;
                if d != dom[i] {
                    dom[i] = d;
                    changed = true;
                }
            }
        }
        // 4. Identify loop headers (backedges u -> h where h dominates u) and verify reducibility.
        let mut loop_body: Vec<u64> = vec![0u64; n];
        let mut is_header = vec![false; n];
        for u in 0..n {
            if (reach & (1u64 << u)) == 0 {
                continue;
            }
            for &v in &succs[u] {
                if (dom[u] & (1u64 << v)) != 0 {
                    // Natural backedge u -> v.
                    is_header[v] = true;
                    let mut body = (1u64 << v) | (1u64 << u);
                    let mut work = vec![u];
                    while let Some(w) = work.pop() {
                        if w == v {
                            continue;
                        }
                        for &p in &preds[w] {
                            if (reach & (1u64 << p)) != 0 && (body & (1u64 << p)) == 0 {
                                body |= 1u64 << p;
                                work.push(p);
                            }
                        }
                    }
                    loop_body[v] |= body;
                }
            }
        }
        // Verify every edge entering a loop body targets the header (reducible).
        for h in 0..n {
            if !is_header[h] {
                continue;
            }
            let body = loop_body[h];
            for b in 0..n {
                if b == h || (body & (1u64 << b)) == 0 {
                    continue;
                }
                for &p in &preds[b] {
                    if (reach & (1u64 << p)) != 0 && (body & (1u64 << p)) == 0 {
                        return Ok(false);
                    }
                }
            }
        }
        // Find unique exit for each loop header (at most one exit target outside the loop body).
        let mut loop_exit: Vec<Option<usize>> = vec![None; n];
        for h in 0..n {
            if !is_header[h] {
                continue;
            }
            let body = loop_body[h];
            let mut exits = Vec::new();
            for b in 0..n {
                if (body & (1u64 << b)) == 0 {
                    continue;
                }
                for &s in &succs[b] {
                    if (body & (1u64 << s)) == 0 && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            if exits.len() > 1 {
                return Ok(false);
            }
            loop_exit[h] = exits.first().copied();
            // Require header itself to be the conditional exit (standard `for`/`while` shape).
            if let Some(ex) = loop_exit[h] {
                if !succs[h].contains(&ex) {
                    return Ok(false);
                }
            }
        }
        // 5. Post-dominators (on DAG with backedges removed) to find immediate merge blocks for `if`.
        let mut pdom = vec![all; n];
        let mut dag_exits = Vec::new();
        for i in 0..n {
            if (reach & (1u64 << i)) == 0 {
                continue;
            }
            if succs[i].is_empty() {
                pdom[i] = 1u64 << i;
                dag_exits.push(i);
            }
        }
        let mut pchanged = true;
        while pchanged {
            pchanged = false;
            for i in 0..n {
                if (reach & (1u64 << i)) == 0 || dag_exits.contains(&i) {
                    continue;
                }
                let mut pd = all;
                let mut any = false;
                for &s in &succs[i] {
                    if (dom[i] & (1u64 << s)) != 0 {
                        continue; // skip backedge
                    }
                    pd &= pdom[s];
                    any = true;
                }
                if !any {
                    continue;
                }
                pd |= 1u64 << i;
                if pd != pdom[i] {
                    pdom[i] = pd;
                    pchanged = true;
                }
            }
        }
        // Immediate post-dominator ipdom[i]: the strict post-dominator of i that is post-dominated by all others.
        let mut ipdom: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            let strict = pdom[i] & !(1u64 << i);
            for cand in 0..n {
                if (strict & (1u64 << cand)) != 0 && (pdom[cand] & strict) == strict {
                    ipdom[i] = Some(cand);
                    break;
                }
            }
        }

        // Snapshot emitter state so we can cleanly roll back on any unsupported edge.
        let snap_values = self.values.clone();
        let snap_swapped = self.swapped.clone();
        let snap_used = self.used.clone();
        let snap_written = self.written.clone();
        let snap_params = self.params.clone();
        let snap_param_values = self.param_values.clone();
        let snap_prologue = self.prologue.clone();
        let snap_decls = self.decls.clone();
        let snap_body = self.body.clone();
        let snap_next = self.next;
        let snap_pad = self.pad.clone();

        // Declare block arguments up front.
        for &b in blocks {
            let args: Vec<ValueId> = self.module.block(b).args.to_vec();
            for a in args {
                let ty = self.ty(self.module.value(a).ty)?;
                let name = self.fresh();
                let _ = writeln!(self.decls, "    {} {name};", ty.msl());
                self.values.insert(a, Val::Scalar(name, ty));
            }
        }

        let mut emitted = 0u64;
        let ok = self.emit_structured_region(
            blocks,
            0,
            None,
            None,
            &is_header,
            &loop_exit,
            &ipdom,
            &mut emitted,
            0,
        )?;
        if !ok {
            self.values = snap_values;
            self.swapped = snap_swapped;
            self.used = snap_used;
            self.written = snap_written;
            self.params = snap_params;
            self.param_values = snap_param_values;
            self.prologue = snap_prologue;
            self.decls = snap_decls;
            self.body = snap_body;
            self.next = snap_next;
            self.pad = snap_pad;
            return Ok(false);
        }
        Ok(true)
    }

    fn emit_edge_assigns(&mut self, op: OpId, succ_idx: usize) -> Result<(), String> {
        let target = self.module.op(op).successors.get(succ_idx).ok_or("a branch with no target")?.clone();
        let params: Vec<ValueId> = self.module.block(target.block).args.to_vec();
        if params.len() != target.args.len() {
            return Err("a branch with the wrong number of arguments".into());
        }
        if params.is_empty() {
            return Ok(());
        }
        let mut temps = Vec::new();
        for (u, p) in target.args.iter().zip(&params) {
            let Val::Scalar(from, ty) = self.val(u.value)? else {
                return Err("a pointer passed to a block".into());
            };
            let Some(Val::Scalar(to, _)) = self.values.get(p).cloned() else {
                return Err("a block argument that is not a number".into());
            };
            let t = self.fresh();
            self.line(format!("{} {t} = {from};", ty.msl()));
            temps.push((to, t));
        }
        for (to, t) in temps {
            self.line(format!("{to} = {t};"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_structured_region(
        &mut self,
        blocks: &[BlockId],
        mut cur: usize,
        stop: Option<usize>,
        loop_hdr: Option<usize>,
        is_header: &[bool],
        loop_exit: &[Option<usize>],
        ipdom: &[Option<usize>],
        emitted: &mut u64,
        depth: usize,
    ) -> Result<bool, String> {
        if depth > 32 {
            return Ok(false);
        }
        while Some(cur) != stop {
            if (*emitted & (1u64 << cur)) != 0 {
                return Ok(false);
            }
            *emitted |= 1u64 << cur;

            // Natural loop header (when not already inside this header's body).
            if is_header[cur] && loop_hdr != Some(cur) {
                let exit = loop_exit[cur];
                let hdr = cur;
                self.line("while (true) {".into());
                let saved_pad = self.pad.clone();
                self.pad.push_str("    ");

                let ops: Vec<OpId> = self.module.block_ops(blocks[hdr]).collect();
                let Some((&term, body_ops)) = ops.split_last() else {
                    return Ok(false);
                };
                for &op in body_ops {
                    self.op(op)?;
                }
                match self.name_of(term) {
                    "cf.cond_br" => {
                        let (c, tc) = self.scalar(term, 0)?;
                        if tc != Ty::Bool {
                            return Err("cf.cond_br on something that is not a bool".into());
                        }
                        let t_blk = *self.index.get(&self.module.op(term).successors[0].block).ok_or("bad succ")?;
                        let f_blk = *self.index.get(&self.module.op(term).successors[1].block).ok_or("bad succ")?;
                        if Some(f_blk) == exit {
                            self.line(format!("if (!({c})) {{"));
                            self.pad.push_str("    ");
                            self.emit_edge_assigns(term, 1)?;
                            self.line("break;".into());
                            self.pad.truncate(self.pad.len() - 4);
                            self.line("}".into());
                            self.emit_edge_assigns(term, 0)?;
                            if t_blk != hdr
                                && !self.emit_structured_region(blocks, t_blk, Some(hdr), Some(hdr), is_header, loop_exit, ipdom, emitted, depth + 1)?
                            {
                                return Ok(false);
                            }
                        } else if Some(t_blk) == exit {
                            self.line(format!("if ({c}) {{"));
                            self.pad.push_str("    ");
                            self.emit_edge_assigns(term, 0)?;
                            self.line("break;".into());
                            self.pad.truncate(self.pad.len() - 4);
                            self.line("}".into());
                            self.emit_edge_assigns(term, 1)?;
                            if f_blk != hdr
                                && !self.emit_structured_region(blocks, f_blk, Some(hdr), Some(hdr), is_header, loop_exit, ipdom, emitted, depth + 1)?
                            {
                                return Ok(false);
                            }
                        } else {
                            return Ok(false);
                        }
                    }
                    "cf.br" => {
                        let next = *self.index.get(&self.module.op(term).successors[0].block).ok_or("bad succ")?;
                        self.emit_edge_assigns(term, 0)?;
                        if next != hdr
                            && !self.emit_structured_region(blocks, next, Some(hdr), Some(hdr), is_header, loop_exit, ipdom, emitted, depth + 1)?
                        {
                            return Ok(false);
                        }
                    }
                    _ => return Ok(false),
                }

                self.pad = saved_pad;
                self.line("}".into());
                match exit {
                    Some(ex) => {
                        cur = ex;
                        continue;
                    }
                    None => break,
                }
            }

            // Straight-line block or branch.
            let ops: Vec<OpId> = self.module.block_ops(blocks[cur]).collect();
            let Some((&term, body_ops)) = ops.split_last() else {
                return Ok(false);
            };
            for &op in body_ops {
                self.op(op)?;
            }
            match self.name_of(term) {
                "gpu.terminator" | "cf.panic" => {
                    self.line("return;".into());
                    break;
                }
                "cf.br" => {
                    let next = *self.index.get(&self.module.op(term).successors[0].block).ok_or("bad succ")?;
                    self.emit_edge_assigns(term, 0)?;
                    if Some(next) == loop_hdr {
                        // Backedge to enclosing loop header: natural end of loop body.
                        break;
                    }
                    if Some(next) == stop {
                        break;
                    }
                    cur = next;
                }
                "cf.cond_br" => {
                    let (c, tc) = self.scalar(term, 0)?;
                    if tc != Ty::Bool {
                        return Err("cf.cond_br on something that is not a bool".into());
                    }
                    let t_blk = *self.index.get(&self.module.op(term).successors[0].block).ok_or("bad succ")?;
                    let f_blk = *self.index.get(&self.module.op(term).successors[1].block).ok_or("bad succ")?;
                    let merge = ipdom[cur].or(stop);

                    let t_has_body = Some(t_blk) != merge && Some(t_blk) != loop_hdr;
                    let f_has_body = Some(f_blk) != merge && Some(f_blk) != loop_hdr;
                    let t_has_args = !self.module.op(term).successors[0].args.is_empty();
                    let f_has_args = !self.module.op(term).successors[1].args.is_empty();

                    self.line(format!("if ({c}) {{"));
                    self.pad.push_str("    ");
                    self.emit_edge_assigns(term, 0)?;
                    if t_has_body
                        && !self.emit_structured_region(blocks, t_blk, merge, loop_hdr, is_header, loop_exit, ipdom, emitted, depth + 1)?
                    {
                        return Ok(false);
                    }
                    self.pad.truncate(self.pad.len() - 4);
                    if f_has_body || f_has_args {
                        self.line("} else {".into());
                        self.pad.push_str("    ");
                        self.emit_edge_assigns(term, 1)?;
                        if f_has_body
                            && !self.emit_structured_region(blocks, f_blk, merge, loop_hdr, is_header, loop_exit, ipdom, emitted, depth + 1)?
                        {
                            return Ok(false);
                        }
                        self.pad.truncate(self.pad.len() - 4);
                    }
                    self.line("}".into());
                    let _ = t_has_args;
                    match merge {
                        Some(m) if Some(m) != stop && Some(m) != loop_hdr => cur = m,
                        _ => break,
                    }
                }
                _ => {
                    self.op(term)?;
                    break;
                }
            }
        }
        Ok(true)
    }

    /// The blocks as a loop over a `switch` on the one to run.
    fn machine(&mut self, blocks: &[BlockId]) -> Result<(), String> {
        for &b in blocks {
            let args: Vec<ValueId> = self.module.block(b).args.to_vec();
            for a in args {
                let ty = self.ty(self.module.value(a).ty)?;
                let name = self.fresh();
                let _ = writeln!(self.decls, "    {} {name};", ty.msl());
                self.values.insert(a, Val::Scalar(name, ty));
            }
        }
        self.decls.push_str("    uint pc = 0;\n");
        let mut cases = String::new();
        self.pad = "            ".into();
        for (i, &b) in blocks.iter().enumerate() {
            self.body.clear();
            let ops: Vec<OpId> = self.module.block_ops(b).collect();
            for op in ops {
                self.terminator_or_op(op)?;
            }
            let _ = write!(cases, "        case {i}: {{\n{}        }}\n", self.body);
        }
        self.pad = "    ".into();
        self.body = format!("    while (true) {{\n        switch (pc) {{\n{cases}        default: return;\n        }}\n    }}\n");
        Ok(())
    }

    fn jump(&mut self, op: OpId, i: usize) -> Result<String, String> {
        let target = self.module.op(op).successors.get(i).ok_or("a branch with no target")?.clone();
        let params: Vec<ValueId> = self.module.block(target.block).args.to_vec();
        if params.len() != target.args.len() {
            return Err("a branch with the wrong number of arguments".into());
        }
        let at = *self.index.get(&target.block).ok_or("a branch out of the kernel")?;
        let mut out = String::new();
        let mut temps = Vec::new();
        for (u, p) in target.args.iter().zip(&params) {
            let Val::Scalar(from, ty) = self.val(u.value)? else {
                return Err("a pointer passed to a block".into());
            };
            let Some(Val::Scalar(to, _)) = self.values.get(p).cloned() else {
                return Err("a block argument that is not a number".into());
            };
            let t = self.fresh();
            let _ = writeln!(out, "                {} {t} = {from};", ty.msl());
            temps.push((to, t));
        }
        for (to, t) in temps {
            let _ = writeln!(out, "                {to} = {t};");
        }
        let _ = writeln!(out, "                pc = {at};");
        Ok(out)
    }

    fn terminator_or_op(&mut self, op: OpId) -> Result<(), String> {
        match self.name_of(op) {
            "cf.br" => {
                let j = self.jump(op, 0)?;
                self.body.push_str("            {\n");
                self.body.push_str(&j);
                self.body.push_str("            }\n            continue;\n");
            }
            "cf.cond_br" => {
                let (c, tc) = self.scalar(op, 0)?;
                if tc != Ty::Bool {
                    return Err("cf.cond_br on something that is not a bool".into());
                }
                let a = self.jump(op, 0)?;
                let b = self.jump(op, 1)?;
                let _ = write!(self.body, "            if ({c}) {{\n{a}            }} else {{\n{b}            }}\n            continue;\n");
            }
            "gpu.terminator" | "cf.panic" => self.body.push_str("            return;\n"),
            _ => self.op(op)?,
        }
        Ok(())
    }

    fn dim(&self, op: OpId) -> Result<usize, String> {
        match attr_text(self.ctx, self.module, op, "dim").as_deref() {
            Some("x") => Ok(0),
            Some("y") => Ok(1),
            Some("z") => Ok(2),
            _ => Err("a gpu op with no dim".into()),
        }
    }

    fn constant(&self, v: ValueId) -> Option<u64> {
        self.constant_depth(v, 0)
    }

    fn constant_depth(&self, v: ValueId, depth: u32) -> Option<u64> {
        if depth > 8 {
            return None;
        }
        let ValueDef::OpResult { op } = self.module.value(v).def else {
            return None;
        };
        let d = self.module.op(op);
        match self.name_of(op) {
            "arith.constant" => int_of(self.ctx, self.module, attr_of(self.ctx, self.module, op, "value")?)?.try_into().ok(),
            "arith.index_cast" | "arith.index_castui" | "arith.extui" | "arith.extsi" | "arith.trunci" => {
                self.constant_depth(d.operands.first()?.value, depth + 1)
            }
            "arith.muli" => {
                let a = self.constant_depth(d.operands.first()?.value, depth + 1)?;
                let b = self.constant_depth(d.operands.get(1)?.value, depth + 1)?;
                a.checked_mul(b)
            }
            "arith.addi" => {
                let a = self.constant_depth(d.operands.first()?.value, depth + 1)?;
                let b = self.constant_depth(d.operands.get(1)?.value, depth + 1)?;
                a.checked_add(b)
            }
            "arith.shli" => {
                let a = self.constant_depth(d.operands.first()?.value, depth + 1)?;
                let b = self.constant_depth(d.operands.get(1)?.value, depth + 1)?;
                a.checked_shl(b.try_into().ok()?)
            }
            _ => None,
        }
    }

    fn mark_written(&mut self, slot: Option<usize>) {
        if let Some(slot) = slot {
            if self.written.len() <= slot {
                self.written.resize(slot + 1, false);
            }
            self.written[slot] = true;
        }
    }

    /// Whether `{align = N}` on the load or store promises the vector's own alignment (its size rounded up to a power of two).
    fn vector_aligned(&self, op: OpId, ty: Ty) -> bool {
        let Ty::Vec(..) = ty else { return false };
        let need = (u64::from(ty.bits() / 8) * u64::from(ty.lanes())).next_power_of_two();
        attr_of(self.ctx, self.module, op, "alignment").and_then(|a| int_of(self.ctx, self.module, a)).is_some_and(|n| n as u64 >= need)
    }

    fn elem_bytes(&self, op: OpId) -> Result<u64, String> {
        let Some(AttrValue::Type(elem, _)) = attr_of(self.ctx, self.module, op, "elem_type") else {
            return Err("llvm.getelementptr has no element type".into());
        };
        // the host's layout: the bytes of a buffer were written by it
        Ok(layout_of(self.module, self.ctx, *elem).ok_or("llvm.getelementptr over a type with no size")?.size)
    }

    /// The struct at `p`, each field read where the host put it.
    fn load_struct(&mut self, p: &str, space: Space, ty: TypeId) -> Result<Val, String> {
        let mut parts = Vec::new();
        for (field, offset) in self.struct_fields(ty)? {
            let at = format!("({p} + {offset}ul)");
            if matches!(self.ctx.get_type(field.base()), Some(Type::Struct { .. })) {
                parts.push(self.load_struct(&at, space, field)?);
                continue;
            }
            // read now: the memory may be written before the field is used
            let ty = self.ty(field)?;
            let name = self.fresh();
            let _ = writeln!(self.decls, "    {} {name};", ty.msl());
            self.line(format!("{name} = {};", load_expr(&at, space, ty, false)));
            parts.push(Val::Scalar(name, ty));
        }
        Ok(Val::Struct(parts))
    }

    fn store_struct(&mut self, p: &str, space: Space, ty: TypeId, value: &Val) -> Result<(), String> {
        let Val::Struct(parts) = value else {
            return Err("a struct value of another shape".into());
        };
        for ((field, offset), part) in self.struct_fields(ty)?.into_iter().zip(parts) {
            let at = format!("({p} + {offset}ul)");
            match part {
                Val::Struct(_) => self.store_struct(&at, space, field, part)?,
                Val::Scalar(v, ty) => self.line(store_line(&at, space, *ty, false, v)),
                Val::Ptr(..) => return Err("a pointer stored in memory".into()),
            }
        }
        Ok(())
    }

    /// The type and byte offset of each field of the struct `ty`.
    fn struct_fields(&self, ty: TypeId) -> Result<Vec<(TypeId, u64)>, String> {
        let Some(Type::Struct { fields, .. }) = self.ctx.get_type(ty.base()) else {
            return Err("not a struct".into());
        };
        let offsets = field_offsets(self.module, self.ctx, ty).ok_or("a struct whose fields have no byte offsets (packed)")?;
        Ok(fields.iter().map(|f| f.ty).zip(offsets).collect())
    }

    /// Whether `op` takes apart a struct that is held as its fields (not the pair `cmpxchg` gives).
    fn holds_struct(&self, op: OpId) -> bool {
        self.module.op(op).operands.first().is_some_and(|o| matches!(self.values.get(&o.value), Some(Val::Struct(_))))
    }

    /// Single-instruction Metal SIMD reduction across a 32-lane simdgroup when supported.
    fn simd_reduce(kind: &str, ty: Ty, v: &str) -> Option<String> {
        let is_float = matches!(ty, Ty::Float | Ty::Half);
        let is_int = matches!(ty, Ty::Int(8) | Ty::Int(16) | Ty::Int(32));
        if !is_float && !is_int {
            return None;
        }
        let t = ty.msl();
        match kind {
            "add" => Some(format!("simd_sum({v})")),
            "mul" => Some(format!("simd_product({v})")),
            "min" if is_float => Some(format!("simd_min({v})")),
            "max" if is_float => Some(format!("simd_max({v})")),
            "min" => Some(format!("({t})simd_min(({s})({v}))", s = ty.signed())),
            "max" => Some(format!("({t})simd_max(({s})({v}))", s = ty.signed())),
            "and" if is_int => Some(format!("simd_and({v})")),
            "or" if is_int => Some(format!("simd_or({v})")),
            "xor" if is_int => Some(format!("simd_xor({v})")),
            _ => None,
        }
    }

    /// The expression that combines `a` and `b` with `kind`.
    fn combine(kind: &str, ty: Ty, a: &str, b: &str) -> Result<String, String> {
        let t = ty.msl();
        Ok(match kind {
            "add" => format!("({t})({a} + {b})"),
            "mul" => format!("({t})({a} * {b})"),
            "min" if ty.is_float() => format!("metal::min({a}, {b})"),
            "max" if ty.is_float() => format!("metal::max({a}, {b})"),
            "min" => format!("(({s})({a}) < ({s})({b}) ? {a} : {b})", s = ty.signed()),
            "max" => format!("(({s})({a}) > ({s})({b}) ? {a} : {b})", s = ty.signed()),
            "and" | "or" | "xor" if ty.is_float() => return Err("a bit operation on floats".into()),
            "and" => format!("({t})({a} & {b})"),
            "or" => format!("({t})({a} | {b})"),
            "xor" => format!("({t})({a} ^ {b})"),
            other => return Err(format!("the reduction `{other}`")),
        })
    }

    fn op(&mut self, op: OpId) -> Result<(), String> {
        let name = self.name_of(op);
        let xyz = ["x", "y", "z"];
        match name {
            "gpu.terminator" => {}
            "gpu.barrier" => self.line(BARRIER.into()),
            "gpu.thread_id" => {
                let d = self.dim(op)?;
                self.result(op, format!("(ulong)tid3.{}", xyz[d]), Ty::Int(64));
            }
            "gpu.block_id" => {
                let d = self.dim(op)?;
                self.result(op, format!("(ulong)bid3.{}", xyz[d]), Ty::Int(64));
            }
            "gpu.global_id" => {
                let d = self.dim(op)?;
                if self.aot {
                    self.result(op, format!("(ulong)bid3.{0} * (ulong)tpg3.{0} + (ulong)tid3.{0}", xyz[d]), Ty::Int(64));
                } else {
                    self.result(op, format!("(ulong)bid3.{0} * {1}ul + (ulong)tid3.{0}", xyz[d], self.kernel.block[d]), Ty::Int(64));
                }
            }
            "gpu.block_dim" => {
                let d = self.dim(op)?;
                if self.aot {
                    self.result(op, format!("(ulong)tpg3.{}", xyz[d]), Ty::Int(64));
                } else {
                    self.result(op, format!("{}ul", self.kernel.block[d]), Ty::Int(64));
                }
            }
            "gpu.grid_dim" => {
                let d = self.dim(op)?;
                if self.aot {
                    self.result(op, format!("(ulong)gpg3.{}", xyz[d]), Ty::Int(64));
                } else {
                    self.result(op, format!("{}ul", self.kernel.grid[d]), Ty::Int(64));
                }
            }
            "gpu.shared" => {
                let bytes = self
                    .constant(self.module.op(op).operands[0].value)
                    .or_else(|| self.aot.then_some(4096))
                    .ok_or("a gpu.shared whose size is not a constant")?;
                let n = self.next;
                self.next += 1;
                let _ = writeln!(self.decls, "    threadgroup uchar shared{n}[{}] __attribute__((aligned(16)));", bytes.max(1));
                let v = self.module.op(op).results[0].0;
                self.values.insert(v, Val::Ptr(format!("(&shared{n}[0])"), Space::Threadgroup, None));
            }
            "target.if" => {
                let arm = dark_lang_dil::parser::dialects::target::answer_if(self.module, self.ctx, op, self.target)
                    .map_err(|e| format!("a target.if that cannot be answered: {e:?}"))?;
                if let Some(&region) = self.module.op(op).regions.get(arm) {
                    let [block] = self.module.region(region).blocks.as_slice() else {
                        return Err("a target.if arm of more than one block".into());
                    };
                    self.block(*block)?;
                }
            }
            "target.yield" => {}
            "arith.constant" => {
                let ty = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if let Ty::Vec(sc, n) = ty {
                    use dark_lang_dil::vm::gpu::{Lane, constant_lanes};
                    let lanes = constant_lanes(self.ctx, self.module, op).ok_or("a vector constant that is not dense")?;
                    if lanes.len() != n as usize {
                        return Err("a vector constant of the wrong number of lanes".into());
                    }
                    let lit = |l: Lane| -> Result<String, String> {
                        Ok(match (sc, l) {
                            (Sc::Bool, Lane::Int(i)) => format!("{}", i != 0),
                            (Sc::Int(b), Lane::Int(i)) => format!("({}){}ul", sc.ty().msl(), (i as u64) & if b < 64 { (1u64 << b) - 1 } else { u64::MAX }),
                            (Sc::Float, Lane::Float(x)) => format!("as_type<float>({}u)", (x as f32).to_bits()),
                            (Sc::Half, Lane::Float(x)) => format!("as_type<half>((ushort){})", half::f16::from_f64(x).to_bits()),
                            _ => return Err("a vector constant of lanes that do not fit its type".into()),
                        })
                    };
                    let parts = lanes.into_iter().map(lit).collect::<Result<Vec<_>, _>>()?;
                    self.result(op, format!("{}({})", ty.msl(), parts.join(", ")), ty);
                    return Ok(());
                }
                let a = attr_of(self.ctx, self.module, op, "value").ok_or("a constant with no value")?;
                let expr = match ty {
                    Ty::Bool => format!("{}", int_of(self.ctx, self.module, a).ok_or("a bool constant")? != 0),
                    Ty::Int(b) => {
                        let n = int_of(self.ctx, self.module, a).ok_or("an integer constant")? as u64;
                        let n = if b < 64 { n & ((1u64 << b) - 1) } else { n };
                        format!("({}){n}ul", ty.msl())
                    }
                    Ty::Float => format!("as_type<float>({}u)", (real_of(self.ctx, self.module, a).ok_or("a float constant")? as f32).to_bits()),
                    Ty::Half => format!("as_type<half>((ushort){})", half::f16::from_f64(real_of(self.ctx, self.module, a).ok_or("a float constant")?).to_bits()),
                    Ty::Brain => format!("as_type<bfloat>((ushort){})", half::bf16::from_f64(real_of(self.ctx, self.module, a).ok_or("a float constant")?).to_bits()),
                    Ty::Vec(..) => return Err("a vector constant (make one with vector.splat)".into()),
                };
                self.result(op, expr, ty);
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori" | "arith.divsi" | "arith.divui" | "arith.remsi"
            | "arith.remui" | "arith.shli" | "arith.shrsi" | "arith.shrui" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, tb) = self.scalar(op, 1)?;
                if ta == Ty::Bool && tb == Ty::Bool && matches!(name, "arith.andi" | "arith.ori" | "arith.xori") {
                    let expr = match name {
                        "arith.andi" => format!("({a} && {b})"),
                        "arith.ori" => format!("({a} || {b})"),
                        _ => format!("({a} != {b})"),
                    };
                    self.result(op, expr, Ty::Bool);
                    return Ok(());
                }
                let (Ty::Int(_), true) = (ta.lane(), ta == tb) else {
                    return Err(format!("{name} on a type Metal has no form for"));
                };
                let bits = ta.bits();
                let (t, s) = (ta.msl(), ta.signed());
                let expr = match name {
                    "arith.addi" => format!("({t})({a} + {b})"),
                    "arith.subi" => format!("({t})({a} - {b})"),
                    "arith.muli" => format!("({t})({a} * {b})"),
                    "arith.andi" => format!("({t})({a} & {b})"),
                    "arith.ori" => format!("({t})({a} | {b})"),
                    "arith.xori" => format!("({t})({a} ^ {b})"),
                    "arith.divui" => format!("({t})({a} / {b})"),
                    "arith.remui" => format!("({t})({a} % {b})"),
                    "arith.divsi" => format!("({t})({s}({a}) / {s}({b}))"),
                    "arith.remsi" => format!("({t})({s}({a}) % {s}({b}))"),
                    "arith.shli" => format!("({t})({a} << ({b} & {}))", bits - 1),
                    "arith.shrui" => format!("({t})({a} >> ({b} & {}))", bits - 1),
                    _ => format!("({t})({s}({a}) >> ({b} & {}))", bits - 1),
                };
                self.result(op, expr, ta);
            }
            "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.remf" | "arith.maximumf" | "arith.minimumf" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                if !ta.is_float() {
                    return Err(format!("{name} on a type that is not a float"));
                }
                let t = ta.msl();
                let expr = match name {
                    "arith.addf" => format!("({t})({a} + {b})"),
                    "arith.subf" => format!("({t})({a} - {b})"),
                    "arith.mulf" => format!("({t})({a} * {b})"),
                    "arith.divf" => format!("({t})({a} / {b})"),
                    "arith.remf" => format!("({t})metal::fmod({a}, {b})"),
                    "arith.maximumf" => format!("metal::max({a}, {b})"),
                    _ => format!("metal::min({a}, {b})"),
                };
                self.result(op, expr, ta);
            }
            "arith.negf" => {
                let (a, ta) = self.scalar(op, 0)?;
                self.result(op, format!("({})(-{a})", ta.msl()), ta);
            }
            "arith.cmpi" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let p = attr_text(self.ctx, self.module, op, "predicate").ok_or("a comparison with no predicate")?;
                let s = ta.signed();
                let expr = match p.as_str() {
                    "eq" => format!("({a} == {b})"),
                    "ne" => format!("({a} != {b})"),
                    "slt" => format!("({s}({a}) < {s}({b}))"),
                    "sle" => format!("({s}({a}) <= {s}({b}))"),
                    "sgt" => format!("({s}({a}) > {s}({b}))"),
                    "sge" => format!("({s}({a}) >= {s}({b}))"),
                    "ult" => format!("({a} < {b})"),
                    "ule" => format!("({a} <= {b})"),
                    "ugt" => format!("({a} > {b})"),
                    "uge" => format!("({a} >= {b})"),
                    other => return Err(format!("the predicate `{other}`")),
                };
                self.result(op, expr, ta.of_bool());
            }
            "arith.cmpf" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let p = attr_text(self.ctx, self.module, op, "predicate").ok_or("a comparison with no predicate")?;
                let expr = match p.as_str() {
                    "oeq" => format!("({a} == {b})"),
                    "olt" => format!("({a} < {b})"),
                    "ole" => format!("({a} <= {b})"),
                    "ogt" => format!("({a} > {b})"),
                    "oge" => format!("({a} >= {b})"),
                    "one" => format!("(({a} < {b}) || ({a} > {b}))"),
                    "ord" => format!("(({a} == {a}) && ({b} == {b}))"),
                    "uno" => format!("!(({a} == {a}) && ({b} == {b}))"),
                    "ueq" => format!("!(({a} < {b}) || ({a} > {b}))"),
                    "ult" => format!("!({a} >= {b})"),
                    "ule" => format!("!({a} > {b})"),
                    "ugt" => format!("!({a} <= {b})"),
                    "uge" => format!("!({a} < {b})"),
                    "une" => format!("({a} != {b})"),
                    other => return Err(format!("the predicate `{other}`")),
                };
                self.result(op, expr, ta.of_bool());
            }
            "arith.select" => {
                let (c, tc) = self.scalar(op, 0)?;
                let (t, tt) = self.scalar(op, 1)?;
                let (f, _) = self.scalar(op, 2)?;
                // (a vector of conditions picks lane by lane: `select`; one condition picks a whole value)
                let expr = if tc.lanes() > 1 { format!("metal::select({f}, {t}, {c})") } else { format!("({c} ? {t} : {f})") };
                self.result(op, expr, tt);
            }
            "arith.index_cast" | "arith.index_castui" | "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.sitofp" | "arith.uitofp" | "arith.fptosi" | "arith.fptoui"
            | "arith.extf" | "arith.truncf" => {
                let (a, from) = self.scalar(op, 0)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if from.lanes() != to.lanes() {
                    return Err(format!("{name} between vectors of different lanes"));
                }
                let (fl, tl) = (from.lane(), to.lane());
                let (tm, ts, fs) = (to.msl(), to.signed(), from.signed());
                let expr = match (name, fl, tl) {
                    ("arith.index_cast" | "arith.extsi", Ty::Int(_), Ty::Int(_)) => format!("{tm}({ts}({fs}({a})))"),
                    ("arith.index_castui" | "arith.extui" | "arith.trunci", Ty::Int(_), Ty::Int(_)) => format!("{tm}({a})"),
                    ("arith.extui", Ty::Bool, Ty::Int(_)) => format!("{tm}({a} ? 1 : 0)"),
                    ("arith.trunci", Ty::Int(_), Ty::Bool) => format!("(({a} & 1) != 0)"),
                    ("arith.sitofp", Ty::Int(_), t) if t.is_float() => format!("{tm}({fs}({a}))"),
                    ("arith.uitofp", Ty::Int(_), t) if t.is_float() => format!("{tm}({a})"),
                    ("arith.fptosi", f, Ty::Int(_)) if f.is_float() => format!("{tm}({ts}({a}))"),
                    ("arith.fptoui", f, Ty::Int(_)) if f.is_float() => format!("{tm}({a})"),
                    ("arith.extf" | "arith.truncf", f, t) if f.is_float() && t.is_float() => format!("{tm}({a})"),
                    _ => return Err(format!("{name} between these types")),
                };
                self.result(op, expr, to);
            }
            "math.sqrt" | "math.rsqrt" | "math.sin" | "math.cos" | "math.tan" | "math.exp" | "math.exp2" | "math.log" | "math.log2" | "math.log10"
            | "math.absf" | "math.floor" | "math.ceil" | "math.trunc" | "math.round" | "math.fma" | "math.powf" | "math.tanh" => {
                let f = match name {
                    "math.absf" => "fabs",
                    "math.powf" => "pow",
                    other => &other["math.".len()..],
                };
                let n = self.module.op(op).operands.len();
                let mut args = Vec::new();
                let mut ty = Ty::Float;
                for i in 0..n {
                    let (a, t) = self.scalar(op, i)?;
                    if !t.is_float() {
                        return Err(format!("{name} on a type that is not a float"));
                    }
                    ty = t;
                    args.push(a);
                }
                self.result(op, format!("({})metal::{f}({})", ty.msl(), args.join(", ")), ty);
            }
            "llvm.getelementptr" => {
                let size = self.elem_bytes(op)?;
                let (p, space, slot) = self.ptr(op, 0)?;
                let (n, tn) = self.scalar(op, 1)?;
                let n = format!("((ulong){n})");
                let _ = tn;
                let v = self.module.op(op).results[0].0;
                self.values.insert(v, Val::Ptr(format!("({p} + {n} * {size}ul)"), space, slot));
            }
            "llvm.alloca" => {
                let count = self.constant(self.module.op(op).operands.first().ok_or("a missing operand")?.value).ok_or("an llvm.alloca whose size is not a constant")?;
                let Some(AttrValue::Type(elem, _)) = attr_of(self.ctx, self.module, op, "elem_type") else {
                    return Err("llvm.alloca has no element type".into());
                };
                let each = layout_of(self.module, self.ctx, *elem).ok_or("an llvm.alloca of a type with no size")?.size;
                let bytes = count.checked_mul(each).ok_or("an llvm.alloca too large")?.max(1);
                let n = self.next;
                self.next += 1;
                let _ = writeln!(self.decls, "    thread uchar slot{n}[{bytes}] __attribute__((aligned(16)));");
                let v = self.module.op(op).results[0].0;
                self.values.insert(v, Val::Ptr(format!("(&slot{n}[0])"), Space::Thread, None));
            }
            "llvm.load" => {
                let (p, space, _) = self.ptr(op, 0)?;
                let result = self.module.op(op).results[0].0;
                let ty = self.module.value(result).ty;
                if matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { .. })) {
                    let value = self.load_struct(&p, space, ty)?;
                    self.values.insert(result, value);
                } else {
                    let ty = self.ty(ty)?;
                    let aligned = self.vector_aligned(op, ty);
                    self.result(op, load_expr(&p, space, ty, aligned), ty);
                }
            }
            "llvm.store" => {
                let v = self.module.op(op).operands.first().ok_or("a missing operand")?.value;
                let (p, space, slot) = self.ptr(op, 1)?;
                self.mark_written(slot);
                match self.val(v)? {
                    value @ Val::Struct(_) => {
                        let ty = self.module.value(v).ty;
                        self.store_struct(&p, space, ty, &value)?;
                    }
                    Val::Scalar(v, ty) => {
                        let aligned = self.vector_aligned(op, ty);
                        self.line(store_line(&p, space, ty, aligned, &v));
                    }
                    Val::Ptr(..) => return Err("a pointer stored in memory".into()),
                }
            }
            "llvm.atomicrmw" => {
                let (v, ty) = self.scalar(op, 1)?;
                let (p, space, slot) = self.ptr(op, 0)?;
                self.mark_written(slot);
                let Ty::Int(32) = ty else {
                    return Err("an atomic update on a type Metal has no form for (32-bit integers)".into());
                };
                let code = attr_of(self.ctx, self.module, op, "bin_op").and_then(|a| int_of(self.ctx, self.module, a)).ok_or("an atomic update with no bin_op")?;
                let (f, signed) = match code {
                    1 => ("add", false),
                    3 => ("and", false),
                    5 => ("or", false),
                    0 => ("exchange", false),
                    9 => ("max", false),
                    10 => ("min", false),
                    7 => ("max", true),
                    8 => ("min", true),
                    other => return Err(format!("the atomic update {other} has no Metal form")),
                };
                let at = if signed { "atomic_int" } else { "atomic_uint" };
                let cast = if signed { "int" } else { "uint" };
                let func = if f == "exchange" { "atomic_exchange_explicit".to_owned() } else { format!("atomic_fetch_{f}_explicit") };
                self.result(op, format!("(uint){func}(({} {at}*){p}, ({cast}){v}, memory_order_relaxed)", space.word()), ty);
            }
            "llvm.cmpxchg" => {
                let (p, space, slot) = self.ptr(op, 0)?;
                let (e, ty) = self.scalar(op, 1)?;
                let (n, _) = self.scalar(op, 2)?;
                self.mark_written(slot);
                let Ty::Int(32) = ty else {
                    return Err("an atomic swap on a type Metal has no form for (32-bit integers)".into());
                };
                let t = self.fresh();
                self.line(format!("uint {t} = {e};"));
                let ok = format!("atomic_compare_exchange_weak_explicit(({} atomic_uint*){p}, &{t}, {n}, memory_order_relaxed, memory_order_relaxed)", space.word());
                let flag = self.fresh();
                let _ = writeln!(self.decls, "    bool {flag};");
                self.line(format!("{flag} = {ok};"));
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Scalar(t, ty));
                self.swapped.insert(r, Val::Scalar(flag, Ty::Bool));
            }
            "struct.extract" if self.holds_struct(op) => {
                let held = self.module.op(op).operands[0].value;
                let field = attr_text(self.ctx, self.module, op, "field").unwrap_or_default();
                let at = match self.ctx.get_type(self.module.value(held).ty.base()) {
                    Some(Type::Struct { fields, .. }) => fields.iter().enumerate().position(|(i, f)| self.module.get_string(f.name) == field || i.to_string() == field),
                    _ => None,
                };
                let Val::Struct(parts) = self.val(held)? else {
                    return Err("a struct value in a kernel".into());
                };
                let part = at.and_then(|i| parts.get(i).cloned()).ok_or("a struct.extract of no such field")?;
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, part);
            }
            "struct.extract" => {
                // a part of what `cmpxchg` gives
                let held = self.module.op(op).operands.first().ok_or("a missing operand")?.value;
                let field = attr_text(self.ctx, self.module, op, "field").unwrap_or_default();
                let r = self.module.op(op).results[0].0;
                match (field.as_str(), self.swapped.get(&held).cloned()) {
                    ("1", Some(flag)) => {
                        self.values.insert(r, flag);
                    }
                    ("0", Some(_)) => {
                        let old = self.val(held)?;
                        self.values.insert(r, old);
                    }
                    _ => return Err("a struct value in a kernel".into()),
                }
            }
            "gpu.all_reduce" => {
                let (v, ty) = self.scalar(op, 0)?;
                let kind = attr_text(self.ctx, self.module, op, "op").ok_or("gpu.all_reduce has no op")?;
                let acc = self.fresh();
                let _ = writeln!(self.decls, "    {} {acc};", ty.msl());
                if let Some(sg_expr) = Self::simd_reduce(&kind, ty, &v) {
                    if !self.aot && self.kernel.block.iter().product::<i64>() <= 32 {
                        // Single simdgroup: one hardware instruction, zero threadgroup memory.
                        self.line(format!("{acc} = {sg_expr};"));
                    } else {
                        // Two-step reduction: hardware simd_* per 32-lane simdgroup -> partials[32] (128B) -> combine <= 32 partials.
                        let n = self.next;
                        self.next += 1;
                        let nsg_expr = if self.aot {
                            "(((tpg3.x * tpg3.y * tpg3.z) + 31u) >> 5)".to_owned()
                        } else {
                            let threads: i64 = self.kernel.block.iter().product();
                            format!("{}u", (threads + 31) / 32)
                        };
                        let _ = writeln!(self.decls, "    threadgroup {} reduce{n}[32];", ty.msl());
                        let i = self.fresh();
                        let comb = Self::combine(&kind, ty, &acc, &format!("reduce{n}[{i}]"))?;
                        self.line(format!(
                            "{acc} = {sg_expr};\n\
                             {p}if (lane == 0u) {{ reduce{n}[lin >> 5] = {acc}; }}\n\
                             {p}{TG_BARRIER}\n\
                             {p}{acc} = reduce{n}[0];\n\
                             {p}for (uint {i} = 1u; {i} < {nsg_expr}; {i}++) {{ {acc} = {comb}; }}\n\
                             {p}{TG_BARRIER}",
                            p = self.pad
                        ));
                    }
                } else {
                    let (buf_cap, count_expr) = if self.aot {
                        (1024i64, "(tpg3.x * tpg3.y * tpg3.z)".to_owned())
                    } else {
                        let threads: i64 = self.kernel.block.iter().product();
                        (threads, format!("{threads}"))
                    };
                    let n = self.next;
                    self.next += 1;
                    let _ = writeln!(self.decls, "    threadgroup {} reduce{n}[{buf_cap}];", ty.msl());
                    let i = self.fresh();
                    self.line(format!("reduce{n}[lin] = {v};\n{p}{TG_BARRIER}\n{p}{acc} = reduce{n}[0];\n{p}for (uint {i} = 1; {i} < {count_expr}; {i}++) {{ {acc} = {}; }}\n{p}{TG_BARRIER}", Self::combine(&kind, ty, &acc, &format!("reduce{n}[{i}]"))?, p = self.pad));
                }
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Scalar(acc, ty));
            }
            "gpu.subgroup_reduce" => {
                let (v, ty) = self.scalar(op, 0)?;
                let width = self.constant(self.module.op(op).operands[1].value).filter(|w| w.is_power_of_two() && *w <= 32).ok_or("a gpu.subgroup_reduce whose width is not a constant power of two up to 32")?;
                let kind = attr_text(self.ctx, self.module, op, "op").ok_or("gpu.subgroup_reduce has no op")?;
                let acc = self.fresh();
                let _ = writeln!(self.decls, "    {} {acc};", ty.msl());
                if width == 32 && let Some(sg_expr) = Self::simd_reduce(&kind, ty, &v) {
                    self.line(format!("{acc} = {sg_expr};"));
                } else {
                    self.line(format!("{acc} = {v};"));
                    let mut stride = 1u64;
                    while stride < width {
                        let (other, lo, hi) = (self.fresh(), self.fresh(), self.fresh());
                        let _ = writeln!(self.decls, "    {t} {other}; {t} {lo}; {t} {hi};", t = ty.msl());
                        let ord = format!("((lane & {stride}) == 0)");
                        let combined = Self::combine(&kind, ty, &lo, &hi)?;
                        self.line(format!("{other} = simd_shuffle_xor({acc}, (ushort){stride});\n{p}{lo} = {ord} ? {acc} : {other};\n{p}{hi} = {ord} ? {other} : {acc};\n{p}{acc} = {combined};", p = self.pad));
                        stride *= 2;
                    }
                }
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Scalar(acc, ty));
            }
            "gpu.shuffle" => {
                let (v, ty) = self.scalar(op, 0)?;
                let (off, _) = self.scalar(op, 1)?;
                let width = self.constant(self.module.op(op).operands[2].value).filter(|w| w.is_power_of_two() && *w <= 32).ok_or("a gpu.shuffle whose width is not a constant power of two up to 32")?;
                let mode = attr_text(self.ctx, self.module, op, "mode").ok_or("gpu.shuffle has no mode")?;
                let g = format!("(lane & ~{}u)", width - 1);
                let want = match mode.as_str() {
                    "idx" => format!("({g} + (uint){off})"),
                    "up" => format!("(lane - (uint){off})"),
                    "down" => format!("(lane + (uint){off})"),
                    "xor" => format!("(lane ^ (uint){off})"),
                    other => return Err(format!("the shuffle mode `{other}`")),
                };
                let src = self.fresh();
                let _ = writeln!(self.decls, "    uint {src};");
                self.line(format!("{src} = ({want} - {g}) < {width}u ? {want} : lane;"));
                self.result(op, format!("simd_shuffle({v}, (ushort){src})"), ty);
            }
            "vector.splat" | "vector.broadcast" => {
                let (x, tx) = self.scalar(op, 0)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if tx.lanes() != 1 {
                    return Err("a broadcast of a vector".into());
                }
                self.result(op, format!("{}({x})", to.msl()), to);
            }
            "vector.fma" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let (c, _) = self.scalar(op, 2)?;
                self.result(op, format!("metal::fma({a}, {b}, {c})"), ta);
            }
            "vector.extractelement" => {
                let (v, tv) = self.scalar(op, 0)?;
                let (i, _) = self.scalar(op, 1)?;
                self.result(op, format!("{v}[(uint){i}]"), tv.lane());
            }
            "vector.insertelement" => {
                let (x, _) = self.scalar(op, 0)?;
                let (v, tv) = self.scalar(op, 1)?;
                let (i, _) = self.scalar(op, 2)?;
                let r = self.fresh();
                let _ = writeln!(self.decls, "    {} {r};", tv.msl());
                self.line(format!("{r} = {v};"));
                self.line(format!("{r}[(uint){i}] = {x};"));
                let result = self.module.op(op).results[0].0;
                self.values.insert(result, Val::Scalar(r, tv));
            }
            "vector.reduction" => {
                let (v, tv) = self.scalar(op, 0)?;
                let kind = attr_text(self.ctx, self.module, op, "kind").ok_or("a reduction with no kind")?;
                let lane = tv.lane();
                let mut acc = format!("{v}[0]");
                for i in 1..tv.lanes() {
                    let b = format!("{v}[{i}]");
                    acc = match kind.as_str() {
                        "add" | "mul" | "and" | "or" | "xor" | "minsi" | "maxsi" => Self::combine(kind.trim_end_matches("si").trim_end_matches("ui"), lane, &acc, &b)?,
                        "minui" => format!("({acc} < {b} ? {acc} : {b})"),
                        "maxui" => format!("({acc} > {b} ? {acc} : {b})"),
                        "minnumf" | "minimumf" => Self::combine("min", lane, &acc, &b)?,
                        "maxnumf" | "maximumf" => Self::combine("max", lane, &acc, &b)?,
                        other => return Err(format!("the reduction `{other}`")),
                    };
                }
                self.result(op, acc, lane);
            }
            "vector.shuffle" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, tb) = self.scalar(op, 1)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let mask = dark_lang_dil::vm::gpu::int_list(self.ctx, self.module, op, "mask").ok_or("a shuffle with no mask")?;
                if ta.lane() != tb.lane() {
                    return Err("a shuffle of vectors of different elements".into());
                }
                let na = i64::from(ta.lanes());
                let pick: Vec<String> = mask
                    .iter()
                    .map(|&m| if m < 0 { format!("{}(0)", ta.lane().msl()) } else if m < na { format!("{a}[{m}]") } else { format!("{b}[{}]", m - na) })
                    .collect();
                self.result(op, format!("{}({})", to.msl(), pick.join(", ")), to);
            }
            "vector.shape_cast" => {
                let (a, ta) = self.scalar(op, 0)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if ta != to {
                    return Err("a shape cast that changes the vector".into());
                }
                self.result(op, a, to);
            }
            "vector.bitcast" => {
                let (a, _) = self.scalar(op, 0)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                self.result(op, format!("as_type<{}>({a})", to.msl()), to);
            }
            "vector.create_mask" => {
                let (n, _) = self.scalar(op, 0)?;
                let to = self.ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let lanes: Vec<String> = (0..to.lanes()).map(|i| format!("((ulong){i}ul < (ulong){n})")).collect();
                self.result(op, format!("{}({})", to.msl(), lanes.join(", ")), to);
            }
            "arith.addui_extended" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let t = ta.msl();
                let sum = self.fresh();
                let ov = self.fresh();
                let _ = writeln!(self.decls, "    {t} {sum}; bool {ov};");
                self.line(format!("{sum} = ({t})({a} + {b}); {ov} = ({sum} < {a});"));
                let res = &self.module.op(op).results;
                self.values.insert(res[0].0, Val::Scalar(sum, ta));
                self.values.insert(res[1].0, Val::Scalar(ov, Ty::Bool));
            }
            "arith.mului_extended" | "arith.mulsi_extended" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let t = ta.msl();
                let s = ta.signed();
                let lo = self.fresh();
                let hi = self.fresh();
                let _ = writeln!(self.decls, "    {t} {lo}; {t} {hi};");
                if name == "arith.mului_extended" {
                    self.line(format!("{lo} = ({t})({a} * {b}); {hi} = ({t})metal::mulhi({a}, {b});"));
                } else {
                    self.line(format!("{lo} = ({t})({s}({a}) * {s}({b})); {hi} = ({t})metal::mulhi({s}({a}), {s}({b}));"));
                }
                let res = &self.module.op(op).results;
                self.values.insert(res[0].0, Val::Scalar(lo, ta));
                self.values.insert(res[1].0, Val::Scalar(hi, ta));
            }
            "cf.assert" | "contract.requires" | "contract.ensures" => {}
            "llvm.mlir.addressof" => {
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Ptr("((device uchar*)0)".into(), Space::Device, None));
            }
            "scf.execute_region" => self.scf_execute_region(op)?,
            "scf.if" => self.scf_if(op)?,
            "scf.for" => self.scf_for(op)?,
            "gpu.mma" => self.mma(op)?,
            "gpu.alloc" | "gpu.dealloc" | "gpu.memcpy" | "gpu.wait" | "gpu.wait_on" | "gpu.launch" => return Err(format!("{name} is not for inside a kernel")),
            other => return Err(format!("{other} has no Metal form")),
        }
        Ok(())
    }

    fn emit_scf_block(&mut self, block: BlockId, yield_targets: &[(String, Ty)]) -> Result<(), String> {
        for inner in self.module.block_ops(block) {
            match self.name_of(inner) {
                "scf.yield" => {
                    let ops = &self.module.op(inner).operands;
                    for (i, (target, _)) in yield_targets.iter().enumerate() {
                        if let Some(u) = ops.get(i) {
                            let (v, _) = self.scalar_val(u.value)?;
                            self.line(format!("{target} = {v};"));
                        }
                    }
                }
                _ => self.op(inner)?,
            }
        }
        Ok(())
    }

    fn scalar_val(&mut self, v: ValueId) -> Result<(String, Ty), String> {
        match self.val(v)? {
            Val::Scalar(s, t) => Ok((s, t)),
            Val::Ptr(..) => Err("a pointer where a scalar is expected".into()),
            Val::Struct(_) => Err("a struct where a scalar is expected".into()),
        }
    }

    fn declare_op_results(&mut self, op: OpId) -> Result<Vec<(String, Ty)>, String> {
        let mut res = Vec::new();
        for &(v, _) in &self.module.op(op).results {
            let ty = self.ty(self.module.value(v).ty)?;
            let name = self.fresh();
            let _ = writeln!(self.decls, "    {} {name};", ty.msl());
            self.values.insert(v, Val::Scalar(name.clone(), ty));
            res.push((name, ty));
        }
        Ok(res)
    }

    fn scf_execute_region(&mut self, op: OpId) -> Result<(), String> {
        let res = self.declare_op_results(op)?;
        let Some(&region) = self.module.op(op).regions.first() else {
            return Ok(());
        };
        let blocks = self.module.region(region).blocks.to_vec();
        if blocks.len() == 1 {
            self.emit_scf_block(blocks[0], &res)?;
            return Ok(());
        }
        // Multi-block execute_region: use a local pc switch loop.
        let mut local_index = HashMap::new();
        let mut local_args: HashMap<BlockId, Vec<(String, Ty)>> = HashMap::new();
        for (i, &b) in blocks.iter().enumerate() {
            local_index.insert(b, i);
            let mut vars = Vec::new();
            for &a in &self.module.block(b).args {
                let ty = self.ty(self.module.value(a).ty)?;
                let name = self.fresh();
                let _ = writeln!(self.decls, "    {} {name};", ty.msl());
                self.values.insert(a, Val::Scalar(name.clone(), ty));
                vars.push((name, ty));
            }
            local_args.insert(b, vars);
        }
        let pc = self.fresh();
        let done = self.fresh();
        let _ = writeln!(self.decls, "    uint {pc}; bool {done};");
        self.line(format!("{pc} = 0; {done} = false;"));
        self.line(format!("while (!{done}) {{ switch ({pc}) {{"));
        let saved_pad = self.pad.clone();
        self.pad = format!("{saved_pad}        ");
        for (i, &b) in blocks.iter().enumerate() {
            let _ = writeln!(self.body, "{saved_pad}    case {i}: {{");
            for inner in self.module.block_ops(b) {
                match self.name_of(inner) {
                    "scf.yield" => {
                        let ops = &self.module.op(inner).operands;
                        for (j, (target, _)) in res.iter().enumerate() {
                            if let Some(u) = ops.get(j) {
                                let (v, _) = self.scalar_val(u.value)?;
                                self.line(format!("{target} = {v};"));
                            }
                        }
                        self.line(format!("{done} = true; break;"));
                    }
                    "cf.br" => {
                        let s = &self.module.op(inner).successors[0];
                        let target_pc = *local_index.get(&s.block).ok_or("cf.br outside execute_region")?;
                        let mut temps = Vec::new();
                        for (arg_u, (to, ty)) in s.args.iter().zip(&local_args[&s.block]) {
                            let (v, _) = self.scalar_val(arg_u.value)?;
                            let t = self.fresh();
                            self.line(format!("{} {t} = {v};", ty.msl()));
                            temps.push((to.clone(), t));
                        }
                        for (to, t) in temps {
                            self.line(format!("{to} = {t};"));
                        }
                        self.line(format!("{pc} = {target_pc}; break;"));
                    }
                    "cf.cond_br" => {
                        let (c, tc) = self.scalar(inner, 0)?;
                        if tc != Ty::Bool {
                            return Err("cf.cond_br on something that is not a bool".into());
                        }
                        let succs = self.module.op(inner).successors.clone();
                        self.line(format!("if ({c}) {{"));
                        for (branch_idx, s) in succs.iter().enumerate().take(2) {
                            if branch_idx == 1 {
                                self.line("} else {".into());
                            }
                            let target_pc = *local_index.get(&s.block).ok_or("cf.cond_br outside execute_region")?;
                            let mut temps = Vec::new();
                            for (arg_u, (to, ty)) in s.args.iter().zip(&local_args[&s.block]) {
                                let (v, _) = self.scalar_val(arg_u.value)?;
                                let t = self.fresh();
                                self.line(format!("{} {t} = {v};", ty.msl()));
                                temps.push((to.clone(), t));
                            }
                            for (to, t) in temps {
                                self.line(format!("{to} = {t};"));
                            }
                            self.line(format!("{pc} = {target_pc};"));
                        }
                        self.line("} break;".into());
                    }
                    _ => self.op(inner)?,
                }
            }
            let _ = writeln!(self.body, "{saved_pad}    }}");
        }
        self.pad = saved_pad;
        self.line("} }".into());
        Ok(())
    }

    fn scf_if(&mut self, op: OpId) -> Result<(), String> {
        let (cond, tc) = self.scalar(op, 0)?;
        if tc != Ty::Bool {
            return Err("scf.if on something that is not a bool".into());
        }
        let res = self.declare_op_results(op)?;
        let regions = self.module.op(op).regions.clone();
        self.line(format!("if ({cond}) {{"));
        let saved_pad = self.pad.clone();
        self.pad = format!("{saved_pad}    ");
        if let Some(&then_r) = regions.first() {
            if let Some(&blk) = self.module.region(then_r).blocks.first() {
                self.emit_scf_block(blk, &res)?;
            }
        }
        if let Some(&else_r) = regions.get(1) {
            if let Some(&blk) = self.module.region(else_r).blocks.first() {
                self.pad = saved_pad.clone();
                self.line("} else {".into());
                self.pad = format!("{saved_pad}    ");
                self.emit_scf_block(blk, &res)?;
            }
        }
        self.pad = saved_pad;
        self.line("}".into());
        Ok(())
    }

    fn scf_for(&mut self, op: OpId) -> Result<(), String> {
        let (lb, ty) = self.scalar(op, 0)?;
        let (ub, _) = self.scalar(op, 1)?;
        let (step, _) = self.scalar(op, 2)?;
        let res = self.declare_op_results(op)?;
        let d_ops = self.module.op(op).operands.clone();
        for (i, (target, _)) in res.iter().enumerate() {
            if let Some(u) = d_ops.get(3 + i) {
                let (init, _) = self.scalar_val(u.value)?;
                self.line(format!("{target} = {init};"));
            }
        }
        let Some(&region) = self.module.op(op).regions.first() else {
            return Ok(());
        };
        let Some(&blk) = self.module.region(region).blocks.first() else {
            return Ok(());
        };
        let blk_args = self.module.block(blk).args.clone();
        let iv_name = self.fresh();
        let _ = writeln!(self.decls, "    {} {iv_name};", ty.msl());
        if let Some(&iv_val) = blk_args.first() {
            self.values.insert(iv_val, Val::Scalar(iv_name.clone(), ty));
        }
        for (i, &arg_val) in blk_args.iter().skip(1).enumerate() {
            if let Some((target, rty)) = res.get(i) {
                self.values.insert(arg_val, Val::Scalar(target.clone(), *rty));
            }
        }
        let s = ty.signed();
        self.line(format!("for ({iv_name} = {lb}; {s}({iv_name}) < {s}({ub}); {iv_name} = ({})({iv_name} + {step})) {{", ty.msl()));
        let saved_pad = self.pad.clone();
        self.pad = format!("{saved_pad}    ");
        self.emit_scf_block(blk, &res)?;
        self.pad = saved_pad;
        self.line("}".into());
        Ok(())
    }

    /// `gpu.mma`: loops of the threads' own, `units = "tensor"` (`simdgroup_float8x8`), or
    /// `units = "mpp"` (Apple Metal 4 `MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`,
    /// supporting static or dynamic `(M, N, K)`, `f32`/`f16`/`bf16`, `multiply`/`accumulate`,
    /// 3D batched grids, and an optional fused `cooperative_tensor` epilogue region).
    fn mma(&mut self, op: OpId) -> Result<(), String> {
        let (ap, asp, _) = self.ptr(op, 0)?;
        let (bp, bsp, _) = self.ptr(op, 1)?;
        let (cp, csp, cslot) = self.ptr(op, 2)?;
        self.mark_written(cslot);
        let p = self.pad.clone();
        let units = attr_text(self.ctx, self.module, op, "units");
        let msl_elem = |key: &str| match attr_text(self.ctx, self.module, op, key).as_deref() {
            Some("f16") => "half",
            Some("bf16") => "bfloat",
            Some("i8") => "int8_t",
            Some("u8") => "uint8_t",
            Some("i16") => "int16_t",
            Some("u16") => "uint16_t",
            Some("i32") => "int32_t",
            Some("u32") => "uint32_t",
            Some("i64") => "int64_t",
            Some("u64") => "uint64_t",
            _ => "float",
        };
        // Tiled 16x16 shared-memory GEMM (`units = "tiled"`) supporting all integer and float dtypes
        // (including i32/i16/i64/i8 homogeneous & mixed-precision matmuls not covered by MPP).
        if units.as_deref() == Some("tiled") {
            let n_ops = self.module.op(op).operands.len();
            let (m_expr, n_expr, k_expr) = if n_ops >= 6 {
                let (ms, _) = self.scalar(op, 3)?;
                let (ns, _) = self.scalar(op, 4)?;
                let (ks, _) = self.scalar(op, 5)?;
                (format!("(uint)({ms})"), format!("(uint)({ns})"), format!("(uint)({ks})"))
            } else {
                let dim = |k: &str| {
                    attr_of(self.ctx, self.module, op, k)
                        .and_then(|a| int_of(self.ctx, self.module, a))
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("gpu.mma tiled needs a positive {k}"))
                };
                (format!("{}u", dim("m")?), format!("{}u", dim("n")?), format!("{}u", dim("k")?))
            };
            let ta_ty = msl_elem("dtype_a");
            let tb_ty = msl_elem("dtype_b");
            let tc_ty = msl_elem("dtype_c");
            let accum = attr_text(self.ctx, self.module, op, "mode").as_deref() == Some("accumulate");
            let batched = attr_of(self.ctx, self.module, op, "batched")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .is_some_and(|v| v != 0);
            let n = self.next;
            self.next += 1;
            let _ = writeln!(self.decls, "    threadgroup {tc_ty} mma_ta{n}[16][16];");
            let _ = writeln!(self.decls, "    threadgroup {tc_ty} mma_tb{n}[16][16];");
            let (row, col, acc, t, kk, am, bn, ck) = (
                self.fresh(), self.fresh(), self.fresh(), self.fresh(),
                self.fresh(), self.fresh(), self.fresh(), self.fresh(),
            );
            let (a_base, b_base, c_base) = if batched {
                (
                    format!("((device {ta_ty}*){ap}) + (ulong)bid3.z * (ulong){am} * (ulong){ck}"),
                    format!("((device {tb_ty}*){bp}) + (ulong)bid3.z * (ulong){ck} * (ulong){bn}"),
                    format!("((device {tc_ty}*){cp}) + (ulong)bid3.z * (ulong){am} * (ulong){bn}"),
                )
            } else {
                (
                    format!("(device {ta_ty}*){ap}"),
                    format!("(device {tb_ty}*){bp}"),
                    format!("(device {tc_ty}*){cp}"),
                )
            };
            let store = if accum {
                format!("if ({row} < {am} && {col} < {bn}) {{ ({c_base})[(ulong){row} * {bn} + {col}] += {acc}; }}")
            } else {
                format!("if ({row} < {am} && {col} < {bn}) {{ ({c_base})[(ulong){row} * {bn} + {col}] = {acc}; }}")
            };
            self.line(format!(
                "uint {am} = {m_expr}; uint {bn} = {n_expr}; uint {ck} = {k_expr};\n\
                 {p}uint {row} = bid3.y * 16u + tid3.y;\n\
                 {p}uint {col} = bid3.x * 16u + tid3.x;\n\
                 {p}{tc_ty} {acc} = ({tc_ty})0;\n\
                 {p}for (uint {t} = 0u; {t} < {ck}; {t} += 16u) {{\n\
                 {p}    mma_ta{n}[tid3.y][tid3.x] = ({row} < {am} && ({t} + tid3.x) < {ck}) ? ({tc_ty})(({a_base})[(ulong){row} * {ck} + ({t} + tid3.x)]) : ({tc_ty})0;\n\
                 {p}    mma_tb{n}[tid3.y][tid3.x] = (({t} + tid3.y) < {ck} && {col} < {bn}) ? ({tc_ty})(({b_base})[(ulong)({t} + tid3.y) * {bn} + {col}]) : ({tc_ty})0;\n\
                 {p}    {TG_BARRIER}\n\
                 {p}    for (uint {kk} = 0u; {kk} < 16u; {kk}++) {{ {acc} += mma_ta{n}[tid3.y][{kk}] * mma_tb{n}[{kk}][tid3.x]; }}\n\
                 {p}    {TG_BARRIER}\n\
                 {p}}}\n\
                 {p}{store}"
            ));
            return Ok(());
        }
        if units.as_deref() == Some("mpp") {
            let n_ops = self.module.op(op).operands.len();
            let (m_expr, n_expr, k_expr) = if n_ops >= 6 {
                let (ms, _) = self.scalar(op, 3)?;
                let (ns, _) = self.scalar(op, 4)?;
                let (ks, _) = self.scalar(op, 5)?;
                (format!("(int)({ms})"), format!("(int)({ns})"), format!("(int)({ks})"))
            } else {
                let dim = |k: &str| {
                    attr_of(self.ctx, self.module, op, k)
                        .and_then(|a| int_of(self.ctx, self.module, a))
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("gpu.mma needs a positive {k}"))
                };
                (dim("m")?.to_string(), dim("n")?.to_string(), dim("k")?.to_string())
            };
            let ta_ty = msl_elem("dtype_a");
            let tb_ty = msl_elem("dtype_b");
            let tc_ty = msl_elem("dtype_c");
            let tm = attr_of(self.ctx, self.module, op, "tile_m")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .filter(|v| *v > 0)
                .unwrap_or(64);
            let tn = attr_of(self.ctx, self.module, op, "tile_n")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .filter(|v| *v > 0)
                .unwrap_or(32);
            let sg = attr_of(self.ctx, self.module, op, "simd_groups")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .filter(|v| *v > 0)
                .unwrap_or(4);
            let trans_a = attr_of(self.ctx, self.module, op, "trans_a")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .is_some_and(|v| v != 0);
            let trans_b = attr_of(self.ctx, self.module, op, "trans_b")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .is_some_and(|v| v != 0);
            let accum = attr_text(self.ctx, self.module, op, "mode").as_deref() == Some("accumulate");
            let batched = attr_of(self.ctx, self.module, op, "batched")
                .and_then(|a| int_of(self.ctx, self.module, a))
                .is_some_and(|v| v != 0);
            let mode_str = if accum {
                "matmul2d_descriptor::mode::multiply_accumulate"
            } else {
                "matmul2d_descriptor::mode::multiply"
            };
            self.uses_mpp = true;
            let (ta, tb, tc, ma, mb, mc, mop) = (
                self.fresh(),
                self.fresh(),
                self.fresh(),
                self.fresh(),
                self.fresh(),
                self.fresh(),
                self.fresh(),
            );
            let (a_ptr, b_ptr, c_ptr) = if batched {
                (
                    format!("((device {ta_ty}*){ap}) + (ulong)bid3.z * (ulong)({m_expr}) * (ulong)({k_expr})"),
                    format!("((device {tb_ty}*){bp}) + (ulong)bid3.z * (ulong)({k_expr}) * (ulong)({n_expr})"),
                    format!("((device {tc_ty}*){cp}) + (ulong)bid3.z * (ulong)({m_expr}) * (ulong)({n_expr})"),
                )
            } else {
                (
                    format!("(device {ta_ty}*){ap}"),
                    format!("(device {tb_ty}*){bp}"),
                    format!("(device {tc_ty}*){cp}"),
                )
            };
            self.line(format!(
                "tensor<device {ta_ty}, dextents<int32_t, 2>, tensor_inline> {ta}({a_ptr}, dextents<int32_t, 2>({k_expr}, {m_expr}));\n\
                 {p}tensor<device {tb_ty}, dextents<int32_t, 2>, tensor_inline> {tb}({b_ptr}, dextents<int32_t, 2>({n_expr}, {k_expr}));\n\
                 {p}tensor<device {tc_ty}, dextents<int32_t, 2>, tensor_inline> {tc}({c_ptr}, dextents<int32_t, 2>({n_expr}, {m_expr}));\n\
                 {p}constexpr auto {mop}_desc = matmul2d_descriptor({tm}, {tn}, static_cast<int>(dynamic_extent), {trans_a}, {trans_b}, false, {mode_str});\n\
                 {p}matmul2d<{mop}_desc, execution_simdgroups<{sg}>> {mop};"
            ));
            // Optional fused epilogue region -> in-register `cooperative_tensor` loop!
            if let Some(&epi_reg) = self.module.op(op).regions.first()
                && let Some(&epi_blk) = self.module.region(epi_reg).blocks.first()
                && let Some(&arg_v) = self.module.block(epi_blk).args.first()
            {
                let ct = self.fresh();
                let ci = self.fresh();
                let elem = self.fresh();
                let elem_ty = self.ty(self.module.value(arg_v).ty)?;
                self.line(format!(
                    "auto {ma} = {ta}.slice(0, bid3.y * {tm});\n\
                     {p}auto {mb} = {tb}.slice(bid3.x * {tn}, 0);\n\
                     {p}auto {mc} = {tc}.slice(bid3.x * {tn}, bid3.y * {tm});\n\
                     {p}auto {ct} = {mop}.get_destination_cooperative_tensor<decltype({ma}), decltype({mb}), {tc_ty}>();\n\
                     {p}{mop}.run({ma}, {mb}, {ct});\n\
                     {p}#pragma clang loop unroll(full)\n\
                     {p}for (unsigned short {ci} = 0; {ci} < {ct}.get_capacity(); ++{ci}) {{\n\
                     {p}    if ({ct}.is_valid_element({ci})) {{"
                ));
                let saved_pad = self.pad.clone();
                self.pad.push_str("        ");
                let _ = writeln!(self.decls, "    {} {elem};", elem_ty.msl());
                self.line(format!("{elem} = {ct}[{ci}];"));
                self.values.insert(arg_v, Val::Scalar(elem, elem_ty));
                let ops: Vec<OpId> = self.module.block_ops(epi_blk).collect();
                for eop in ops {
                    match self.name_of(eop) {
                        "scf.yield" | "gpu.terminator" | "linalg.yield" => {
                            if let Some(u) = self.module.op(eop).operands.first() {
                                if let Val::Scalar(out_s, _) = self.val(u.value)? {
                                    self.line(format!("{ct}[{ci}] = {out_s};"));
                                }
                            }
                        }
                        _ => self.op(eop)?,
                    }
                }
                self.pad = saved_pad;
                self.line(format!("    }}\n{p}}}\n{p}{ct}.store({mc});"));
            } else if !trans_a && !trans_b {
                // Interior-tile fast path via static-extent `slice<E0, E1>` skips per-tile bounds checking.
                self.line(format!(
                    "if ((uint)(bid3.y * {tm} + ({tm} - 1)) < (uint)({m_expr}) && (uint)(bid3.x * {tn} + ({tn} - 1)) < (uint)({n_expr})) {{\n\
                     {p}    auto {ma} = {ta}.slice<dynamic_extent, {tm}>(0, bid3.y * {tm});\n\
                     {p}    auto {mb} = {tb}.slice<{tn}, dynamic_extent>(bid3.x * {tn}, 0);\n\
                     {p}    auto {mc} = {tc}.slice<{tn}, {tm}>(bid3.x * {tn}, bid3.y * {tm});\n\
                     {p}    {mop}.run({ma}, {mb}, {mc});\n\
                     {p}}} else {{\n\
                     {p}    auto {ma} = {ta}.slice(0, bid3.y * {tm});\n\
                     {p}    auto {mb} = {tb}.slice(bid3.x * {tn}, 0);\n\
                     {p}    auto {mc} = {tc}.slice(bid3.x * {tn}, bid3.y * {tm});\n\
                     {p}    {mop}.run({ma}, {mb}, {mc});\n\
                     {p}}}"
                ));
            } else {
                self.line(format!(
                    "auto {ma} = {ta}.slice(0, bid3.y * {tm});\n\
                     {p}auto {mb} = {tb}.slice(bid3.x * {tn}, 0);\n\
                     {p}auto {mc} = {tc}.slice(bid3.x * {tn}, bid3.y * {tm});\n\
                     {p}{mop}.run({ma}, {mb}, {mc});"
                ));
            }
            return Ok(());
        }
        let dim = |k: &str| attr_of(self.ctx, self.module, op, k).and_then(|a| int_of(self.ctx, self.module, a)).filter(|n| *n > 0).ok_or_else(|| format!("gpu.mma needs a positive {k}"));
        let (m, n, k) = (dim("m")?, dim("n")?, dim("k")?);
        let (a, b, c) = (format!("(({} float*){ap})", asp.word()), format!("(({} float*){bp})", bsp.word()), format!("(({} float*){cp})", csp.word()));
        let (i, j, t) = (self.fresh(), self.fresh(), self.fresh());
        if attr_text(self.ctx, self.module, op, "units").as_deref() == Some("tensor") {
            if m % 8 != 0 || n % 8 != 0 || k % 8 != 0 || self.kernel.block != [32, 1, 1] {
                return Err("tensor units on Metal: a tile of multiples of 8, by a block of one simdgroup (32 × 1 × 1 threads)".into());
            }
            let (acc, x, y) = (self.fresh(), self.fresh(), self.fresh());
            self.line(format!(
                "{BARRIER}\n{p}for (uint {i} = 0; {i} < {m}; {i} += 8) {{ for (uint {j} = 0; {j} < {n}; {j} += 8) {{\n{p}    simdgroup_float8x8 {acc}; simdgroup_float8x8 {x}; simdgroup_float8x8 {y};\n{p}    simdgroup_load({acc}, {c} + {i} * {n} + {j}, {n});\n{p}    for (uint {t} = 0; {t} < {k}; {t} += 8) {{\n{p}        simdgroup_load({x}, {a} + {i} * {k} + {t}, {k});\n{p}        simdgroup_load({y}, {b} + {t} * {n} + {j}, {n});\n{p}        simdgroup_multiply_accumulate({acc}, {x}, {y}, {acc});\n{p}    }}\n{p}    simdgroup_store({acc}, {c} + {i} * {n} + {j}, {n});\n{p}}} }}\n{p}{BARRIER}"
            ));
            return Ok(());
        }
        let threads: i64 = self.kernel.block.iter().product();
        let acc = self.fresh();
        self.line(format!(
            "{BARRIER}\n{p}for (uint {i} = lin; {i} < {mn}u; {i} += {threads}u) {{\n{p}    float {acc} = {c}[{i}];\n{p}    for (uint {t} = 0; {t} < {k}u; {t}++) {{ {acc} = fma({a}[({i} / {n}u) * {k}u + {t}], {b}[{t} * {n}u + ({i} % {n}u)], {acc}); }}\n{p}    {c}[{i}] = {acc};\n{p}}}\n{p}{BARRIER}",
            mn = m * n
        ));
        Ok(())
    }
}

fn same_host_ptr(ctx: &Context, module: &Module, a: ValueId, b: ValueId, depth: u32) -> bool {
    if a == b {
        return true;
    }
    if depth >= 6 {
        return false;
    }
    let (ValueDef::OpResult { op: oa }, ValueDef::OpResult { op: ob }) = (module.value(a).def, module.value(b).def) else {
        return false;
    };
    let (da, db) = (module.op(oa), module.op(ob));
    let na = module.get_string(da.name);
    if na != module.get_string(db.name) || da.operands.len() != db.operands.len() {
        return false;
    }
    match na {
        "llvm.load" => {
            da.operands.first().zip(db.operands.first()).is_some_and(|(xa, xb)| same_host_ptr(ctx, module, xa.value, xb.value, depth + 1))
        }
        "struct.extract" => {
            attr_text(ctx, module, oa, "field") == attr_text(ctx, module, ob, "field")
                && da.operands.first().zip(db.operands.first()).is_some_and(|(xa, xb)| same_host_ptr(ctx, module, xa.value, xb.value, depth + 1))
        }
        "llvm.getelementptr" => {
            da.attrs == db.attrs
                && da.operands.iter().zip(&db.operands).all(|(xa, xb)| same_host_ptr(ctx, module, xa.value, xb.value, depth + 1))
        }
        _ => false,
    }
}

/// The value of type `ty` (not a struct) at `p`.
fn load_expr(p: &str, space: Space, ty: Ty, aligned: bool) -> String {
    let space = space.word();
    match ty {
        // (packed vectors have no alignment beyond their lanes', so they may be anywhere in a buffer)
        Ty::Vec(..) if !aligned => format!("{t}(*(({space} packed_{t}*){p}))", t = ty.msl()),
        Ty::Bool => format!("(*(({space} uchar*){p}) != 0)"),
        _ => format!("*(({space} {}*){p})", ty.msl()),
    }
}

fn store_line(p: &str, space: Space, ty: Ty, aligned: bool, v: &str) -> String {
    let space = space.word();
    match ty {
        Ty::Vec(..) if !aligned => format!("*(({space} packed_{t}*){p}) = packed_{t}({v});", t = ty.msl()),
        Ty::Bool => format!("*(({space} uchar*){p}) = (uchar)({v});"),
        _ => format!("*(({space} {}*){p}) = {v};", ty.msl()),
    }
}

fn unsigned_of(ty: Ty) -> &'static str {
    match ty {
        Ty::Float => "uint",
        _ => "ushort",
    }
}
