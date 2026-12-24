//! The body of a `gpu.launch` as a WGSL compute shader.
//!
//! What a kernel may hold (anything else is a kernel this device does not take, and the launch goes on to the next one):
//!
//! * `i32`, `index` (as `u32`), `f32` and `i1` values; no 64-bit, 8-bit or 16-bit ones (WGSL has none);
//! * `arith` on them, `math` on floats, `gpu.*`, `llvm.getelementptr`, `llvm.load` and `llvm.store` of 4-byte values, `target.if`;
//! * `cf.br` and `cf.cond_br` (so loops and branches, which `scf` lowers to): a body of more than one block is a loop over a `switch` on the
//!   block to run, with every value a `var` and the block arguments assigned before each jump. A `gpu.barrier` there does not pass WGSL's
//!   uniformity check, so such a kernel is not taken (the launch goes on to the CPU).
//!
//! Memory: each `buffers(…)` entry the body uses is a storage buffer of `u32` words (floats are `bitcast`), so a `ptr` is a buffer and a word
//! offset. A value the function made before the launch and the body uses (`%n`) comes in a `params` buffer. `gpu.shared` is a `var<workgroup>`
//! array, so its size has to be a constant.

use std::collections::HashMap;
use std::fmt::Write;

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

/// A shader, and what to bind to it.
pub struct Shader {
    pub source: String,
    /// The words of the `params` buffer (binding 0), absent when the body uses no scalar from outside.
    pub params: Option<Vec<u32>>,
    /// The `buffers` of the launch the body uses, in binding order (binding 1, 2, …), as indices into `Kernel::buffers`.
    pub buffers: Vec<usize>,
    /// For each of `buffers`: whether the body stores to it (only those are copied back).
    pub written: Vec<bool>,
    /// The widest group a `gpu.shuffle` takes (the device's subgroups must be at least this wide), when the body shuffles.
    pub shuffle_width: Option<u32>,
    /// The body has 16-bit floats (`enable f16`: the device needs `SHADER_F16`).
    pub uses_f16: bool,
    /// The body uses cooperative matrices (`enable wgpu_cooperative_matrix`: the device needs the experimental feature).
    pub uses_coop: bool,
}

/// The element of a vector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sc {
    I32,
    U32,
    F32,
    Bool,
}

impl Sc {
    fn ty(self) -> Ty {
        match self {
            Sc::I32 => Ty::I32,
            Sc::U32 => Ty::U32,
            Sc::F32 => Ty::F32,
            Sc::Bool => Ty::Bool,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    I32,
    U32,
    F32,
    F16,
    /// A bfloat16, held as the `f32` of the same value (rounded to bf16 after each operation).
    Brain,
    /// An 8- or 16-bit integer, held as the `u32` of its bits (what is above the width is zero).
    Small(u32),
    Bool,
    /// `vec2`, `vec3` or `vec4` of 32-bit numbers or bools.
    Vec(Sc, u32),
}

impl Ty {
    fn wgsl(self) -> String {
        match self {
            Ty::I32 => "i32".into(),
            Ty::U32 => "u32".into(),
            Ty::F32 => "f32".into(),
            Ty::F16 => "f16".into(),
            Ty::Brain => "f32".into(),
            Ty::Small(_) => "u32".into(),
            Ty::Bool => "bool".into(),
            Ty::Vec(sc, n) => format!("vec{n}<{}>", sc.ty().wgsl()),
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

    /// The same shape with `lane` lanes (`vec4<f32>` as `vec4<i32>`).
    fn with_lane(self, lane: &str) -> String {
        match self {
            Ty::Vec(_, n) => format!("vec{n}<{lane}>"),
            _ => lane.to_owned(),
        }
    }

    /// The same shape of `bool` (what a comparison gives).
    fn of_bool(self) -> Ty {
        match self {
            Ty::Vec(_, n) => Ty::Vec(Sc::Bool, n),
            _ => Ty::Bool,
        }
    }
}

#[derive(Clone)]
enum Val {
    Scalar(String, Ty),
    /// An array (`buf0`, `shared0`) and the offset in words, a `u32` expression.
    Ptr(String, String),
}

struct Emitter<'a> {
    ctx: &'a Context,
    module: &'a Module,
    kernel: &'a Kernel<'a>,
    target: &'a TargetSpec,
    aot: bool,
    values: HashMap<ValueId, Val>,
    /// The flag of a `cmpxchg` (its result is `{old, swapped}`: the value stands for `old`).
    swapped: HashMap<ValueId, Val>,
    /// The `buffers` entries used, in the order first met.
    used: Vec<usize>,
    /// The `buffers` entries something updates atomically: WGSL types them `atomic<u32>`, and every access to them is atomic.
    atomic: std::collections::HashSet<usize>,
    written: Vec<bool>,
    shuffle_width: Option<u32>,
    uses_f16: bool,
    uses_coop: bool,
    params: Vec<u32>,
    prologue: String,
    body: String,
    globals: String,
    next: usize,
    /// More than one block: every value is a `var`, declared in `decls`.
    multi: bool,
    index: HashMap<BlockId, usize>,
    decls: String,
}

/// AOT-emits a WebGPU WGSL compute shader directly from a `gpu.launch` op without runtime VM values.
pub fn emit_aot(
    ctx: &Context,
    module: &Module,
    launch_op: OpId,
    target: &TargetSpec,
) -> Result<Shader, String> {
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
    emit_impl(&kernel, target, true)
}

pub fn emit(kernel: &Kernel<'_>, target: &TargetSpec) -> Result<Shader, String> {
    emit_impl(kernel, target, false)
}

fn emit_impl(kernel: &Kernel<'_>, target: &TargetSpec, aot: bool) -> Result<Shader, String> {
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
    let atomic = atomic_buffers(kernel)?;
    let mut e = Emitter {
        ctx: kernel.ctx,
        module,
        kernel,
        target,
        aot,
        values: HashMap::new(),
        swapped: HashMap::new(),
        used: Vec::new(),
        atomic,
        written: Vec::new(),
        shuffle_width: None,
        uses_f16: false,
        uses_coop: false,
        params: Vec::new(),
        prologue: String::new(),
        body: String::new(),
        globals: String::new(),
        next: 0,
        multi: blocks.len() > 1,
        index: blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect(),
        decls: String::new(),
    };
    if e.multi {
        if !e.try_structured_cfg(&blocks)? {
            e.machine(&blocks)?;
        }
    } else {
        e.block(blocks[0])?;
    }
    let mut src = String::new();
    // (any 16-bit float in the text: a constant, a parameter, arithmetic, a load)
    e.uses_f16 |= e.body.contains("f16") || e.prologue.contains("f16") || e.decls.contains("f16");
    if e.uses_f16 {
        src.push_str("enable f16;\n");
    }
    if e.uses_coop {
        src.push_str("enable wgpu_cooperative_matrix;\n");
    }
    // (naga takes the subgroup builtins without an `enable` when the device has the feature: it does not know `enable subgroups` yet)
    if !e.params.is_empty() {
        src.push_str("@group(0) @binding(0) var<storage, read> params: array<u32>;\n");
    }
    for (i, kernel_index) in e.used.iter().enumerate() {
        let element = if e.atomic.contains(kernel_index) { "atomic<u32>" } else { "u32" };
        let _ = writeln!(src, "@group(0) @binding({}) var<storage, read_write> buf{i}: array<{element}>;", i + 1);
    }
    src.push_str(&e.globals);
    if e.body.contains("brain_") || e.prologue.contains("brain_") {
        src.push_str(
            "fn brain_bits(x: f32) -> u32 {\n    let b = bitcast<u32>(x);\n    if ((b & 0x7FFFFFFFu) > 0x7F800000u) { return 0x7FC0u; }\n    return (b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u;\n}\nfn brain_round(x: f32) -> f32 { return bitcast<f32>(brain_bits(x) << 16u); }\n",
        );
    }
    let [bx, by, bz] = kernel.block;
    let _ = write!(
        src,
        "@compute @workgroup_size({bx}, {by}, {bz})\nfn main({subgroup}@builtin(local_invocation_id) local_invocation_id: vec3<u32>, @builtin(local_invocation_index) local_invocation_index: u32, @builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) global_invocation_id: vec3<u32>) {{\n{}{}}}\n",
        format!("{}{}", e.prologue, e.decls), e.body,
        subgroup = if e.shuffle_width.is_some() { "@builtin(subgroup_invocation_id) subgroup_invocation_id: u32, " } else { "" }
    );
    Ok(Shader { source: src, params: (!e.params.is_empty()).then_some(e.params), shuffle_width: e.shuffle_width, uses_f16: e.uses_f16, uses_coop: e.uses_coop, written: { let mut w = e.written; w.resize(e.used.len(), false); w }, buffers: e.used })
}

/// The `buffers` entries (by index) that an atomic op of the body reaches: the pointer traced back through `llvm.getelementptr` to the buffer.
fn atomic_buffers(kernel: &Kernel<'_>) -> Result<std::collections::HashSet<usize>, String> {
    let module = kernel.module;
    let mut found = std::collections::HashSet::new();
    for op in dark_lang_dil::parser::ir::walk::ops_under(module, kernel.op) {
        let name = module.get_string(module.op(op).name);
        let at = match name {
            "llvm.atomicrmw" => 0,
            "llvm.cmpxchg" => 0,
            // (half a word is written with atomics: see `llvm.store`)
            "llvm.store" if matches!(kernel.ctx.get_type(module.value(module.op(op).operands[0].value).ty.base()), Some(Type::Float(FloatKind::F16 | FloatKind::BF16) | Type::Integer(8 | 16))) => 1,
            _ => continue,
        };
        let mut v = module.op(op).operands[at].value;
        loop {
            if let Some(i) = kernel.buffers.iter().position(|b| b.value == v) {
                found.insert(i);
                break;
            }
            match module.value(v).def {
                ValueDef::OpResult { op: def } if module.get_string(module.op(def).name) == "llvm.getelementptr" => v = module.op(def).operands[0].value,
                _ => return Err("an atomic update of memory that is not a listed buffer".into()),
            }
        }
    }
    Ok(found)
}

impl Emitter<'_> {
    fn name(&self, op: OpId) -> &'static str {
        self.module.get_string(self.module.op(op).name)
    }

    fn attr(&self, op: OpId, key: &str) -> Option<&AttrValue> {
        let key = self.module.attr_key(key);
        match self.ctx.get_attr(self.module.op(op).attrs)? {
            AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| self.ctx.get_attr(*v)),
            _ => None,
        }
    }

    fn attr_text(&self, op: OpId, key: &str) -> Option<String> {
        match self.attr(op, key)? {
            AttrValue::Id(id, _) => Some(self.module.get_ident(*id).to_owned()),
            AttrValue::Str(id, _) => Some(self.module.get_string(*id).to_owned()),
            _ => None,
        }
    }

    fn scalar_ty(&self, ty: dark_lang_dil::parser::ir::ids::TypeId) -> Result<Ty, String> {
        // (the result is noted by `note`, which has the `&mut`)
        match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(32)) => Ok(Ty::I32),
            Some(Type::Integer(1)) => Ok(Ty::Bool),
            Some(Type::Index) => Ok(Ty::U32),
            Some(Type::Float(FloatKind::F32)) => Ok(Ty::F32),
            Some(Type::Float(FloatKind::F16)) => Ok(Ty::F16),
            Some(Type::Float(FloatKind::BF16)) => Ok(Ty::Brain),
            Some(Type::Integer(b @ (8 | 16))) => Ok(Ty::Small(*b)),
            Some(Type::Vector { elem, dims }) => {
                let n = match dims.as_slice() {
                    [dark_lang_dil::parser::ir::types::VecDim::Fixed(n)] if (2..=4).contains(n) => *n,
                    _ => return Err("a vector WGSL has no form for (2 to 4 lanes: `legalize-gpu-vectors` cuts wider ones)".into()),
                };
                match self.scalar_ty(*elem)? {
                    Ty::I32 => Ok(Ty::Vec(Sc::I32, n)),
                    Ty::U32 => Ok(Ty::Vec(Sc::U32, n)),
                    Ty::F32 => Ok(Ty::Vec(Sc::F32, n)),
                    Ty::Bool => Ok(Ty::Vec(Sc::Bool, n)),
                    _ => Err("a vector of a type WGSL has no vector form for (i32, index, f32, i1)".into()),
                }
            }
            Some(Type::Integer(64)) if self.aot => Ok(Ty::U32),
            _ => Err("a type WGSL has no form for (only i32, index, f16, f32 and i1 do)".into()),
        }
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("v{}", self.next)
    }

    /// Whether `op` is inside the kernel's body.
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

    /// The value `v` as WGSL: something the body made, or something from before the launch (a buffer, or a scalar that goes in `params`).
    fn val(&mut self, v: ValueId) -> Result<Val, String> {
        if let Some(found) = self.values.get(&v) {
            return Ok(found.clone());
        }
        if let ValueDef::OpResult { op } = self.module.value(v).def {
            if self.inside(op) {
                return Err(format!("{} is used before it is made", self.name(op)));
            }
        }
        // from outside: a buffer of the launch, or a scalar
        if let Some(at) = self.kernel.buffers.iter().position(|b| b.value == v) {
            let slot = match self.used.iter().position(|&u| u == at) {
                Some(slot) => slot,
                None => {
                    self.used.push(at);
                    self.used.len() - 1
                }
            };
            let val = Val::Ptr(format!("buf{slot}"), "0u".into()); // (offsets are in bytes)
            self.values.insert(v, val.clone());
            return Ok(val);
        }
        let ty = self.module.value(v).ty;
        if matches!(self.ctx.get_type(ty.base()), Some(Type::Ptr)) {
            return Err("a pointer the launch does not list in buffers(…)".into());
        }
        let ty = self.scalar_ty(ty)?;
        let word = match ((self.kernel.value)(v)?, ty) {
            (Value::Int(n), Ty::I32) => n as i32 as u32,
            (Value::Int(n), Ty::U32) => u32::try_from(n).map_err(|_| "an index that does not fit 32 bits")?,
            (Value::Int(n), Ty::Bool) => (n & 1) as u32,
            (Value::Float(x), Ty::F32) => (x as f32).to_bits(),
            (Value::Float(x), Ty::F16) => u32::from(half::f16::from_f64(x).to_bits()),
            (Value::Float(x), Ty::Brain) => u32::from(half::bf16::from_f64(x).to_bits()),
            (Value::Int(n), Ty::Small(b)) => (n as u32) & ((1u32 << b) - 1),
            _ => return Err("a captured value of a kind WGSL has no form for".into()),
        };
        let slot = self.params.len();
        self.params.push(word);
        let name = self.fresh();
        let _ = match ty {
            Ty::U32 => writeln!(self.prologue, "    let {name} = params[{slot}];"),
            Ty::Bool => writeln!(self.prologue, "    let {name} = params[{slot}] != 0u;"),
            Ty::F16 => writeln!(self.prologue, "    let {name} = f16(unpack2x16float(params[{slot}]).x);"),
            Ty::Brain => writeln!(self.prologue, "    let {name} = bitcast<f32>(params[{slot}] << 16u);"),
            Ty::Small(_) => writeln!(self.prologue, "    let {name} = params[{slot}];"),
            _ => writeln!(self.prologue, "    let {name} = bitcast<{}>(params[{slot}]);", ty.wgsl()),
        };
        let val = Val::Scalar(name, ty);
        self.values.insert(v, val.clone());
        Ok(val)
    }

    fn scalar(&mut self, op: OpId, i: usize) -> Result<(String, Ty), String> {
        let v = self.module.op(op).operands.get(i).ok_or("a missing operand")?.value;
        match self.val(v)? {
            Val::Scalar(s, t) => Ok((s, t)),
            Val::Ptr(..) => Err("a pointer where a number is expected".into()),
        }
    }

    fn ptr(&mut self, op: OpId, i: usize) -> Result<(String, String), String> {
        let v = self.module.op(op).operands.get(i).ok_or("a missing operand")?.value;
        match self.val(v)? {
            Val::Ptr(b, o) => Ok((b, o)),
            Val::Scalar(..) => Err("a number where a pointer is expected".into()),
        }
    }

    fn result(&mut self, op: OpId, expr: String, ty: Ty) {
        let name = self.fresh();
        if self.multi {
            let _ = writeln!(self.decls, "    var {name}: {};", ty.wgsl());
            let _ = writeln!(self.body, "            {name} = {expr};");
        } else {
            let _ = writeln!(self.body, "    let {name}: {} = {expr};", ty.wgsl());
        }
        let v = self.module.op(op).results[0].0;
        self.values.insert(v, Val::Scalar(name, ty));
    }

    fn block(&mut self, block: BlockId) -> Result<(), String> {
        let ops: Vec<OpId> = self.module.block_ops(block).collect();
        for op in ops {
            self.op(op)?;
        }
        Ok(())
    }

    /// Assigns the block arguments for successor `i` of `op` without touching `pc`.
    fn assign_args(&mut self, op: OpId, i: usize, pad: &str) -> Result<String, String> {
        let target = self
            .module
            .op(op)
            .successors
            .get(i)
            .ok_or("a branch with no target")?
            .clone();
        let params: Vec<ValueId> = self.module.block(target.block).args.to_vec();
        if params.len() != target.args.len() {
            return Err("a branch with the wrong number of arguments".into());
        }
        let mut out = String::new();
        let mut temps = Vec::new();
        for (u, p) in target.args.iter().zip(&params) {
            let Val::Scalar(from, _) = self.val(u.value)? else {
                return Err("a pointer passed to a block".into());
            };
            let Some(Val::Scalar(to, _)) = self.values.get(p).cloned() else {
                return Err("a block argument that is not a number".into());
            };
            let t = self.fresh();
            let _ = writeln!(out, "{pad}let {t} = {from};");
            temps.push((to, t));
        }
        for (to, t) in temps {
            let _ = writeln!(out, "{pad}{to} = {t};");
        }
        Ok(out)
    }

    /// Emits all non-terminator ops of `b` into `self.body` and returns the terminator op.
    fn emit_block_body(&mut self, b: BlockId) -> Result<OpId, String> {
        let ops: Vec<OpId> = self.module.block_ops(b).collect();
        let term = *ops.last().ok_or("empty block")?;
        for &op in &ops[..ops.len() - 1] {
            self.op(op)?;
        }
        Ok(term)
    }

    /// Emits native structured WGSL `loop { ... if (...) { break; } ... }` for canonical 4-block
    /// natural loops and native `if (...) { ... } else { ... }` for 3-/4-block diamonds instead of
    /// the `switch pc` state machine (avoiding branch overhead and unlocking WGSL uniformity).
    fn try_structured_cfg(&mut self, blocks: &[BlockId]) -> Result<bool, String> {
        let term_of = |b: BlockId| -> Option<(OpId, &str)> {
            let t = self.module.block_ops(b).last()?;
            Some((t, self.module.get_string(self.module.op(t).name)))
        };
        let entry = blocks[0];
        let Some((entry_t, entry_tn)) = term_of(entry) else {
            return Ok(false);
        };

        // Case 1a: Canonical 3-block do-while loop (`entry -> loop_b; loop_b -> cond_br(loop_b, exit); exit -> terminator`).
        if blocks.len() == 3 && entry_tn == "cf.br" {
            let loop_b = self.module.op(entry_t).successors[0].block;
            if loop_b != entry
                && let Some((loop_t, "cf.cond_br")) = term_of(loop_b)
                && self.module.op(loop_t).successors.len() == 2
            {
                let s0 = self.module.op(loop_t).successors[0].block;
                let s1 = self.module.op(loop_t).successors[1].block;
                let matched = if s0 == loop_b && s1 != entry && s1 != loop_b && matches!(term_of(s1), Some((_, "gpu.terminator"))) {
                    Some((s1, true))
                } else if s1 == loop_b && s0 != entry && s0 != loop_b && matches!(term_of(s0), Some((_, "gpu.terminator"))) {
                    Some((s0, false))
                } else {
                    None
                };
                if let Some((exit_b, true_continues)) = matched {
                    for &b in blocks {
                        for a in self.module.block(b).args.to_vec() {
                            let ty = self.scalar_ty(self.module.value(a).ty)?;
                            let name = self.fresh();
                            let _ = writeln!(self.decls, "    var {name}: {};", ty.wgsl());
                            self.values.insert(a, Val::Scalar(name, ty));
                        }
                    }
                    let mut out = String::new();
                    self.body.clear();
                    let et = self.emit_block_body(entry)?;
                    out.push_str(&self.body);
                    out.push_str(&self.assign_args(et, 0, "    ")?);
                    out.push_str("    loop {\n");
                    self.body.clear();
                    let lt = self.emit_block_body(loop_b)?;
                    out.push_str(&self.body);
                    let (cond, cty) = self.scalar(lt, 0)?;
                    if cty != Ty::Bool {
                        return Err("cf.cond_br on something that is not a bool".into());
                    }
                    if true_continues {
                        let exit_assign = self.assign_args(lt, 1, "            ")?;
                        let cont_assign = self.assign_args(lt, 0, "        ")?;
                        let _ = write!(out, "        if (!({cond})) {{\n{exit_assign}            break;\n        }}\n{cont_assign}");
                    } else {
                        let exit_assign = self.assign_args(lt, 0, "            ")?;
                        let cont_assign = self.assign_args(lt, 1, "        ")?;
                        let _ = write!(out, "        if ({cond}) {{\n{exit_assign}            break;\n        }}\n{cont_assign}");
                    }
                    out.push_str("    }\n");
                    self.body.clear();
                    let _ = self.emit_block_body(exit_b)?;
                    out.push_str(&self.body);
                    out.push_str("    return;\n");
                    self.body = out;
                    return Ok(true);
                }
            }
        }

        // Case 1b: Canonical 4-block natural loop (`entry -> header -> (body | exit); body -> header; exit -> terminator`).
        if blocks.len() == 4 && entry_tn == "cf.br" {
            let header = self.module.op(entry_t).successors[0].block;
            if header != entry
                && let Some((hdr_t, "cf.cond_br")) = term_of(header)
                && self.module.op(hdr_t).successors.len() == 2
            {
                let s0 = self.module.op(hdr_t).successors[0].block;
                let s1 = self.module.op(hdr_t).successors[1].block;
                let check = |cand_body: BlockId, cand_exit: BlockId| -> bool {
                    cand_body != entry
                        && cand_body != header
                        && cand_exit != entry
                        && cand_exit != header
                        && cand_body != cand_exit
                        && blocks.contains(&header)
                        && blocks.contains(&cand_body)
                        && blocks.contains(&cand_exit)
                        && matches!(term_of(cand_body), Some((bt, "cf.br")) if self.module.op(bt).successors.first().is_some_and(|s| s.block == header))
                        && matches!(term_of(cand_exit), Some((_, "gpu.terminator")))
                };
                let matched = if check(s0, s1) {
                    Some((s0, s1, true))
                } else if check(s1, s0) {
                    Some((s1, s0, false))
                } else {
                    None
                };
                if let Some((body_b, exit_b, true_is_body)) = matched {
                    for &b in blocks {
                        for a in self.module.block(b).args.to_vec() {
                            let ty = self.scalar_ty(self.module.value(a).ty)?;
                            let name = self.fresh();
                            let _ = writeln!(self.decls, "    var {name}: {};", ty.wgsl());
                            self.values.insert(a, Val::Scalar(name, ty));
                        }
                    }
                    let mut out = String::new();
                    self.body.clear();
                    let et = self.emit_block_body(entry)?;
                    out.push_str(&self.body);
                    out.push_str(&self.assign_args(et, 0, "    ")?);
                    out.push_str("    loop {\n");
                    self.body.clear();
                    let ht = self.emit_block_body(header)?;
                    out.push_str(&self.body);
                    let (cond, cty) = self.scalar(ht, 0)?;
                    if cty != Ty::Bool {
                        return Err("cf.cond_br on something that is not a bool".into());
                    }
                    if true_is_body {
                        let exit_assign = self.assign_args(ht, 1, "            ")?;
                        let body_assign = self.assign_args(ht, 0, "        ")?;
                        let _ = write!(out, "        if (!({cond})) {{\n{exit_assign}            break;\n        }}\n{body_assign}");
                    } else {
                        let exit_assign = self.assign_args(ht, 0, "            ")?;
                        let body_assign = self.assign_args(ht, 1, "        ")?;
                        let _ = write!(out, "        if ({cond}) {{\n{exit_assign}            break;\n        }}\n{body_assign}");
                    }
                    self.body.clear();
                    let bt = self.emit_block_body(body_b)?;
                    out.push_str(&self.body);
                    out.push_str(&self.assign_args(bt, 0, "        ")?);
                    out.push_str("    }\n");
                    self.body.clear();
                    let _ = self.emit_block_body(exit_b)?;
                    out.push_str(&self.body);
                    out.push_str("    return;\n");
                    self.body = out;
                    return Ok(true);
                }
            }
        }

        // Case 2: Canonical 3- or 4-block `if / else` diamond (`entry -> (then | else) [-> merge]`).
        if (blocks.len() == 3 || blocks.len() == 4)
            && entry_tn == "cf.cond_br"
            && self.module.op(entry_t).successors.len() == 2
        {
            let then_b = self.module.op(entry_t).successors[0].block;
            let else_b = self.module.op(entry_t).successors[1].block;
            if then_b != entry && else_b != entry && then_b != else_b {
                let merge_opt = if blocks.len() == 3
                    && matches!(term_of(then_b), Some((_, "gpu.terminator")))
                    && matches!(term_of(else_b), Some((_, "gpu.terminator")))
                {
                    Some(None)
                } else if blocks.len() == 4
                    && let Some((tt, "cf.br")) = term_of(then_b)
                    && let Some((et, "cf.br")) = term_of(else_b)
                    && let Some(m0) = self.module.op(tt).successors.first().map(|s| s.block)
                    && let Some(m1) = self.module.op(et).successors.first().map(|s| s.block)
                    && m0 == m1
                    && m0 != entry
                    && m0 != then_b
                    && m0 != else_b
                    && matches!(term_of(m0), Some((_, "gpu.terminator")))
                {
                    Some(Some(m0))
                } else {
                    None
                };
                if let Some(merge_b) = merge_opt {
                    for &b in blocks {
                        for a in self.module.block(b).args.to_vec() {
                            let ty = self.scalar_ty(self.module.value(a).ty)?;
                            let name = self.fresh();
                            let _ = writeln!(self.decls, "    var {name}: {};", ty.wgsl());
                            self.values.insert(a, Val::Scalar(name, ty));
                        }
                    }
                    let mut out = String::new();
                    self.body.clear();
                    let et = self.emit_block_body(entry)?;
                    out.push_str(&self.body);
                    let (cond, cty) = self.scalar(et, 0)?;
                    if cty != Ty::Bool {
                        return Err("cf.cond_br on something that is not a bool".into());
                    }
                    let then_assign = self.assign_args(et, 0, "        ")?;
                    let else_assign = self.assign_args(et, 1, "        ")?;
                    let _ = write!(out, "    if ({cond}) {{\n{then_assign}");
                    self.body.clear();
                    let tt = self.emit_block_body(then_b)?;
                    out.push_str(&self.body);
                    if merge_b.is_some() {
                        out.push_str(&self.assign_args(tt, 0, "        ")?);
                    } else {
                        out.push_str("        return;\n");
                    }
                    let _ = write!(out, "    }} else {{\n{else_assign}");
                    self.body.clear();
                    let ft = self.emit_block_body(else_b)?;
                    out.push_str(&self.body);
                    if merge_b.is_some() {
                        out.push_str(&self.assign_args(ft, 0, "        ")?);
                    } else {
                        out.push_str("        return;\n");
                    }
                    out.push_str("    }\n");
                    if let Some(mb) = merge_b {
                        self.body.clear();
                        let _ = self.emit_block_body(mb)?;
                        out.push_str(&self.body);
                        out.push_str("    return;\n");
                    }
                    self.body = out;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The blocks as a loop over a `switch` on the one to run: `pc` names it, a jump sets it and goes round.
    fn machine(&mut self, blocks: &[BlockId]) -> Result<(), String> {
        // the arguments of each block are variables the jumps assign
        for &b in blocks {
            let args: Vec<ValueId> = self.module.block(b).args.to_vec();
            for a in args {
                let ty = self.scalar_ty(self.module.value(a).ty)?;
                let name = self.fresh();
                let _ = writeln!(self.decls, "    var {name}: {};", ty.wgsl());
                self.values.insert(a, Val::Scalar(name, ty));
            }
        }
        self.decls.push_str("    var pc = 0u;\n");
        let mut cases = String::new();
        for (i, &b) in blocks.iter().enumerate() {
            self.body.clear();
            let ops: Vec<OpId> = self.module.block_ops(b).collect();
            for op in ops {
                self.terminator_or_op(op)?;
            }
            let _ = write!(cases, "            case {i}u: {{\n{}            }}\n", self.body);
        }
        self.body = format!(
            "    loop {{\n        switch pc {{\n{cases}            default: {{ return; }}\n        }}\n    }}\n"
        );
        Ok(())
    }

    /// Assigns the arguments of successor `i` of `op` and jumps there.
    fn jump(&mut self, op: OpId, i: usize, pad: &str) -> Result<String, String> {
        let target = self.module.op(op).successors.get(i).ok_or("a branch with no target")?.clone();
        let params: Vec<ValueId> = self.module.block(target.block).args.to_vec();
        if params.len() != target.args.len() {
            return Err("a branch with the wrong number of arguments".into());
        }
        let at = *self.index.get(&target.block).ok_or("a branch out of the kernel")?;
        let mut out = String::new();
        // (every argument is read before any is written: `br ^loop(%b, %a)` swaps)
        let mut temps = Vec::new();
        for (u, p) in target.args.iter().zip(&params) {
            let Val::Scalar(from, _) = self.val(u.value)? else {
                return Err("a pointer passed to a block".into());
            };
            let Some(Val::Scalar(to, _)) = self.values.get(p).cloned() else {
                return Err("a block argument that is not a number".into());
            };
            let t = self.fresh();
            let _ = writeln!(out, "{pad}let {t} = {from};");
            temps.push((to, t));
        }
        for (to, t) in temps {
            let _ = writeln!(out, "{pad}{to} = {t};");
        }
        let _ = writeln!(out, "{pad}pc = {at}u;");
        Ok(out)
    }

    fn terminator_or_op(&mut self, op: OpId) -> Result<(), String> {
        match self.name(op) {
            "cf.br" => {
                let j = self.jump(op, 0, "            ")?;
                self.body.push_str(&j);
                self.body.push_str("            continue;\n");
            }
            "cf.cond_br" => {
                let (c, tc) = self.scalar(op, 0)?;
                if tc != Ty::Bool {
                    return Err("cf.cond_br on something that is not a bool".into());
                }
                let a = self.jump(op, 0, "                ")?;
                let b = self.jump(op, 1, "                ")?;
                let _ = write!(self.body, "            if {c} {{\n{a}            }} else {{\n{b}            }}\n            continue;\n");
            }
            "gpu.terminator" | "cf.panic" => self.body.push_str("            return;\n"),
            _ => self.op(op)?,
        }
        Ok(())
    }

    fn is_atomic(&self, buf: &str) -> bool {
        buf.strip_prefix("buf")
            .and_then(|n| n.parse::<usize>().ok())
            .and_then(|slot| self.used.get(slot))
            .is_some_and(|i| self.atomic.contains(i))
    }

    fn mark_written(&mut self, buf: &str) {
        if let Some(slot) = buf.strip_prefix("buf").and_then(|n| n.parse::<usize>().ok()) {
            if self.written.len() <= slot {
                self.written.resize(slot + 1, false);
            }
            self.written[slot] = true;
        }
    }

    fn dim(&self, op: OpId) -> Result<usize, String> {
        match self.attr_text(op, "dim").as_deref() {
            Some("x") => Ok(0),
            Some("y") => Ok(1),
            Some("z") => Ok(2),
            _ => Err("a gpu op with no dim".into()),
        }
    }

    fn constant(&self, v: ValueId) -> Option<u64> {
        let ValueDef::OpResult { op } = self.module.value(v).def else {
            return None;
        };
        if self.name(op) != "arith.constant" {
            return None;
        }
        match self.attr(op, "value")? {
            AttrValue::Int(id, _) => self.module.integer(*id)?.to_u64(),
            AttrValue::Typed { value, .. } => match self.ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => self.module.integer(*id)?.to_u64(),
                _ => None,
            },
            _ => None,
        }
    }

    fn op(&mut self, op: OpId) -> Result<(), String> {
        let name = self.name(op);
        let xyz = ["x", "y", "z"];
        match name {
            "gpu.terminator" | "cf.panic" | "cf.assert" | "contract.requires" | "contract.ensures" => {}
            "llvm.mlir.addressof" => {
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Scalar("0u".into(), Ty::U32));
            }
            "gpu.barrier" => self.body.push_str("    workgroupBarrier();\n"),
            "gpu.thread_id" => {
                let d = self.dim(op)?;
                self.result(op, format!("local_invocation_id.{}", xyz[d]), Ty::U32);
            }
            "gpu.block_id" => {
                let d = self.dim(op)?;
                self.result(op, format!("workgroup_id.{}", xyz[d]), Ty::U32);
            }
            "gpu.global_id" => {
                let d = self.dim(op)?;
                self.result(op, format!("global_invocation_id.{}", xyz[d]), Ty::U32);
            }
            "gpu.block_dim" => {
                let d = self.dim(op)?;
                self.result(op, format!("{}u", self.kernel.block[d]), Ty::U32);
            }
            "gpu.grid_dim" => {
                let d = self.dim(op)?;
                self.result(op, format!("{}u", self.kernel.grid[d]), Ty::U32);
            }
            "vector.splat" | "vector.broadcast" => {
                let (x, tx) = self.scalar(op, 0)?;
                let to = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if tx.lanes() != 1 {
                    return Err("a broadcast of a vector".into());
                }
                self.result(op, format!("{}({x})", to.wgsl()), to);
            }
            "vector.fma" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let (c, _) = self.scalar(op, 2)?;
                self.result(op, format!("fma({a}, {b}, {c})"), ta);
            }
            "vector.extractelement" => {
                let (v, tv) = self.scalar(op, 0)?;
                let (i, _) = self.scalar(op, 1)?;
                self.result(op, format!("{v}[{i}]"), tv.lane());
            }
            "vector.insertelement" => {
                let (x, _) = self.scalar(op, 0)?;
                let (v, tv) = self.scalar(op, 1)?;
                let (i, _) = self.scalar(op, 2)?;
                let r = self.fresh();
                let pad = if self.multi { "            " } else { "    " };
                if self.multi {
                    let _ = writeln!(self.decls, "    var {r}: {};", tv.wgsl());
                    let _ = writeln!(self.body, "{pad}{r} = {v};\n{pad}{r}[{i}] = {x};");
                } else {
                    let _ = writeln!(self.body, "{pad}var {r}: {} = {v};\n{pad}{r}[{i}] = {x};", tv.wgsl());
                }
                let result = self.module.op(op).results[0].0;
                self.values.insert(result, Val::Scalar(r, tv));
            }
            "vector.reduction" => {
                let (v, tv) = self.scalar(op, 0)?;
                let kind = self.attr_text(op, "kind").ok_or("a reduction with no kind")?;
                let lane = tv.lane();
                let mut acc = format!("{v}[0]");
                for k in 1..tv.lanes() {
                    let b = format!("{v}[{k}]");
                    acc = match (kind.as_str(), lane) {
                        ("add", _) => format!("({acc} + {b})"),
                        ("mul", _) => format!("({acc} * {b})"),
                        ("and", Ty::I32 | Ty::U32) => format!("({acc} & {b})"),
                        ("or", Ty::I32 | Ty::U32) => format!("({acc} | {b})"),
                        ("xor", Ty::I32 | Ty::U32) => format!("({acc} ^ {b})"),
                        ("minsi", Ty::I32) | ("minui", Ty::U32) | ("minnumf" | "minimumf", Ty::F32) => format!("min({acc}, {b})"),
                        ("maxsi", Ty::I32) | ("maxui", Ty::U32) | ("maxnumf" | "maximumf", Ty::F32) => format!("max({acc}, {b})"),
                        (other, _) => return Err(format!("the reduction `{other}` on this type")),
                    };
                }
                self.result(op, acc, lane);
            }
            "gpu.mma" => {
                let dim = |k: &str| self.attr(op, k).and_then(|a| self.int_of(a)).filter(|n| *n > 0).map(|n| n as u32).ok_or_else(|| format!("gpu.mma needs a positive {k}"));
                let (m, n, k) = (dim("m")?, dim("n")?, dim("k")?);
                let (ab, ao) = self.ptr(op, 0)?;
                let (bb, bo) = self.ptr(op, 1)?;
                let (cb, co) = self.ptr(op, 2)?;
                if [&ab, &bb, &cb].iter().any(|b| self.is_atomic(b)) {
                    return Err("gpu.mma on memory that is atomic".into());
                }
                self.mark_written(&cb);
                if self.attr_text(op, "units").as_deref() == Some("tensor") {
                    if (m, n, k) != (8, 8, 8) || self.kernel.block != [32, 1, 1] {
                        return Err("tensor units on WebGPU: an 8×8×8 tile, by a block of one subgroup (32 × 1 × 1 threads)".into());
                    }
                    self.uses_coop = true;
                    let id = self.next;
                    self.next += 1;
                    let _ = writeln!(self.globals, "var<workgroup> coop_a{id}: array<f32, 64>;\nvar<workgroup> coop_b{id}: array<f32, 64>;\nvar<workgroup> coop_c{id}: array<f32, 64>;");
                    let (e, pad) = (self.fresh(), if self.multi { "            " } else { "    " });
                    let (ma, mb, mc, md) = (self.fresh(), self.fresh(), self.fresh(), self.fresh());
                    let _ = writeln!(
                        self.body,
                        "{pad}workgroupBarrier();\n{pad}for (var {e} = local_invocation_index; {e} < 64u; {e} += 32u) {{\n{pad}    coop_a{id}[{e}] = bitcast<f32>({ab}[({ao} >> 2u) + {e}]);\n{pad}    coop_b{id}[{e}] = bitcast<f32>({bb}[({bo} >> 2u) + {e}]);\n{pad}    coop_c{id}[{e}] = bitcast<f32>({cb}[({co} >> 2u) + {e}]);\n{pad}}}\n{pad}workgroupBarrier();\n{pad}let {ma} = coopLoadT<coop_mat8x8<f32, A>>(&coop_a{id}[0], 8u);\n{pad}let {mb} = coopLoadT<coop_mat8x8<f32, B>>(&coop_b{id}[0], 8u);\n{pad}let {mc} = coopLoadT<coop_mat8x8<f32, C>>(&coop_c{id}[0], 8u);\n{pad}let {md} = coopMultiplyAdd({ma}, {mb}, {mc});\n{pad}coopStoreT({md}, &coop_c{id}[0], 8u);\n{pad}workgroupBarrier();\n{pad}for (var {e}2 = local_invocation_index; {e}2 < 64u; {e}2 += 32u) {{\n{pad}    {cb}[({co} >> 2u) + {e}2] = bitcast<u32>(coop_c{id}[{e}2]);\n{pad}}}\n{pad}workgroupBarrier();"
                    );
                    return Ok(());
                }
                let threads: u32 = self.kernel.block.iter().product::<i64>() as u32;
                let (e, i, j, acc, t) = (self.fresh(), self.fresh(), self.fresh(), self.fresh(), self.fresh());
                let pad = if self.multi { "            " } else { "    " };
                let _ = writeln!(
                    self.body,
                    "{pad}workgroupBarrier();\n{pad}for (var {e} = local_invocation_index; {e} < {mn}u; {e} += {threads}u) {{\n{pad}    let {i} = {e} / {n}u;\n{pad}    let {j} = {e} % {n}u;\n{pad}    var {acc} = bitcast<f32>({cb}[({co} >> 2u) + {e}]);\n{pad}    for (var {t} = 0u; {t} < {k}u; {t} += 1u) {{\n{pad}        {acc} = fma(bitcast<f32>({ab}[({ao} >> 2u) + {i} * {k}u + {t}]), bitcast<f32>({bb}[({bo} >> 2u) + {t} * {n}u + {j}]), {acc});\n{pad}    }}\n{pad}    {cb}[({co} >> 2u) + {e}] = bitcast<u32>({acc});\n{pad}}}\n{pad}workgroupBarrier();",
                    mn = m * n
                );
            }
            "gpu.subgroup_reduce" => {
                let (v, ty) = self.scalar(op, 0)?;
                if !matches!(ty, Ty::I32 | Ty::U32 | Ty::F32) {
                    return Err("gpu.subgroup_reduce on a type WGSL has no form for".into());
                }
                let width = self
                    .constant(self.module.op(op).operands[1].value)
                    .filter(|w| w.is_power_of_two() && *w <= 128)
                    .ok_or("a gpu.subgroup_reduce whose width is not a constant power of two")? as u32;
                self.shuffle_width = Some(self.shuffle_width.unwrap_or(0).max(width));
                let kind = self.attr_text(op, "op").ok_or("gpu.subgroup_reduce has no op")?;
                let pad = if self.multi { "            " } else { "    " };
                // a tree of pairs: with the lane xor 1, then xor 2, ... (the lower lane's value first, so both lanes of a pair compute the same thing)
                let lane = self.fresh();
                let _ = writeln!(self.body, "{pad}let {lane} = subgroup_invocation_id;");
                let mut acc = v;
                let mut stride = 1u32;
                while stride < width {
                    let other = self.fresh();
                    let next = self.fresh();
                    let (lo, hi) = (self.fresh(), self.fresh());
                    let ordered = format!("(({lane} & {stride}u) == 0u)");
                    let combine = |a: &str, b: &str| -> Result<String, String> {
                        Ok(match (kind.as_str(), ty) {
                            ("add", _) => format!("({a} + {b})"),
                            ("mul", _) => format!("({a} * {b})"),
                            ("min", _) => format!("min({a}, {b})"),
                            ("max", _) => format!("max({a}, {b})"),
                            ("and" | "or" | "xor", Ty::F32) => return Err("a bit operation on floats".into()),
                            ("and", _) => format!("({a} & {b})"),
                            ("or", _) => format!("({a} | {b})"),
                            ("xor", _) => format!("({a} ^ {b})"),
                            (other, _) => return Err(format!("gpu.subgroup_reduce `{other}`")),
                        })
                    };
                    let expr = combine(&lo, &hi)?;
                    let _ = writeln!(
                        self.body,
                        "{pad}let {other} = subgroupShuffleXor({acc}, {stride}u);\n{pad}let {lo} = select({other}, {acc}, {ordered});\n{pad}let {hi} = select({acc}, {other}, {ordered});\n{pad}let {next} = {expr};"
                    );
                    acc = next;
                    stride *= 2;
                }
                self.result(op, acc, ty);
            }
            "gpu.shuffle" => {
                let (v, ty) = self.scalar(op, 0)?;
                let (off, _) = self.scalar(op, 1)?;
                if !matches!(ty, Ty::I32 | Ty::U32 | Ty::F32) {
                    return Err("gpu.shuffle on a type WGSL has no form for".into());
                }
                let width = self
                    .constant(self.module.op(op).operands[2].value)
                    .filter(|w| w.is_power_of_two() && *w <= 128)
                    .ok_or("a gpu.shuffle whose width is not a constant power of two")? as u32;
                self.shuffle_width = Some(self.shuffle_width.unwrap_or(0).max(width));
                let mode = self.attr_text(op, "mode").ok_or("gpu.shuffle has no mode")?;
                let (l, g, src) = (self.fresh(), self.fresh(), self.fresh());
                let pad = if self.multi { "            " } else { "    " };
                let want = match mode.as_str() {
                    "idx" => format!("({g} + {off})"),
                    "up" => format!("({l} - {off})"),
                    "down" => format!("({l} + {off})"),
                    "xor" => format!("({l} ^ {off})"),
                    other => return Err(format!("the shuffle mode `{other}`")),
                };
                let _ = writeln!(
                    self.body,
                    "{pad}let {l} = subgroup_invocation_id;\n{pad}let {g} = {l} & ~({width}u - 1u);\n{pad}let {src} = select({l}, {want}, ({want} - {g}) < {width}u);"
                );
                let shuffled = match ty {
                    Ty::F32 | Ty::I32 | Ty::U32 => format!("subgroupShuffle({v}, {src})"),
                    _ => unreachable!(),
                };
                self.result(op, shuffled, ty);
            }
            "gpu.all_reduce" => {
                let threads: i64 = self.kernel.block.iter().product();
                if threads > 64 {
                    return Err("gpu.all_reduce over more than 64 threads".into());
                }
                let (v, ty) = self.scalar(op, 0)?;
                if !matches!(ty, Ty::I32 | Ty::U32 | Ty::F32) {
                    return Err("gpu.all_reduce on a type WGSL has no form for".into());
                }
                let kind = self.attr_text(op, "op").ok_or("gpu.all_reduce has no op")?;
                let array = format!("reduce{}", self.next);
                self.next += 1;
                let _ = writeln!(self.globals, "var<workgroup> {array}: array<{}, {threads}>;", ty.wgsl());
                let combine = |a: &str, b: &str| -> Result<String, String> {
                    Ok(match (kind.as_str(), ty) {
                        ("add", _) => format!("({a} + {b})"),
                        ("mul", _) => format!("({a} * {b})"),
                        ("min", _) => format!("min({a}, {b})"),
                        ("max", _) => format!("max({a}, {b})"),
                        ("and", Ty::F32) | ("or", Ty::F32) | ("xor", Ty::F32) => return Err("a bit operation on floats".into()),
                        ("and", _) => format!("({a} & {b})"),
                        ("or", _) => format!("({a} | {b})"),
                        ("xor", _) => format!("({a} ^ {b})"),
                        (other, _) => return Err(format!("gpu.all_reduce `{other}`")),
                    })
                };
                let pad = if self.multi { "            " } else { "    " };
                let acc = self.fresh();
                let _ = writeln!(self.body, "{pad}{array}[local_invocation_index] = {v};\n{pad}workgroupBarrier();");
                let mut expr = format!("{array}[0]");
                for i in 1..threads {
                    expr = combine(&expr, &format!("{array}[{i}]"))?;
                }
                if self.multi {
                    let _ = writeln!(self.decls, "    var {acc}: {};", ty.wgsl());
                    let _ = writeln!(self.body, "{pad}{acc} = {expr};\n{pad}workgroupBarrier();");
                } else {
                    let _ = writeln!(self.body, "{pad}let {acc}: {} = {expr};\n{pad}workgroupBarrier();", ty.wgsl());
                }
                let r = self.module.op(op).results[0].0;
                self.values.insert(r, Val::Scalar(acc, ty));
            }
            "gpu.shared" => {
                let bytes = self
                    .constant(self.module.op(op).operands[0].value)
                    .ok_or("a gpu.shared whose size is not a constant")?;
                let words = bytes.div_ceil(4).max(1);
                let array = format!("shared{}", self.next);
                self.next += 1;
                let _ = writeln!(self.globals, "var<workgroup> {array}: array<u32, {words}>;");
                let v = self.module.op(op).results[0].0;
                self.values.insert(v, Val::Ptr(array, "0u".into()));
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
            "arith.constant" if matches!(self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty), Ok(Ty::Vec(..))) => {
                use dark_lang_dil::vm::gpu::{Lane, constant_lanes};
                let ty = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let Ty::Vec(sc, n) = ty else { unreachable!() };
                let lanes = constant_lanes(self.ctx, self.module, op).ok_or("a vector constant that is not dense")?;
                if lanes.len() != n as usize {
                    return Err("a vector constant of the wrong number of lanes".into());
                }
                let parts = lanes
                    .into_iter()
                    .map(|l| {
                        Ok(match (sc, l) {
                            (Sc::Bool, Lane::Int(i)) => format!("{}", i != 0),
                            (Sc::I32, Lane::Int(i)) => format!("i32({})", i as i32),
                            (Sc::U32, Lane::Int(i)) => format!("{}u", i as u32),
                            (Sc::F32, Lane::Float(x)) => format!("f32({:e})", x as f32),
                            _ => return Err("a vector constant of lanes that do not fit its type".to_owned()),
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                self.result(op, format!("{}({})", ty.wgsl(), parts.join(", ")), ty);
            }
            "vector.shuffle" => {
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
                let to = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let mask = dark_lang_dil::vm::gpu::int_list(self.ctx, self.module, op, "mask").ok_or("a shuffle with no mask")?;
                if ta.lane() != tb.lane() {
                    return Err("a shuffle of vectors of different elements".into());
                }
                let na = i64::from(ta.lanes());
                let pick: Vec<String> = mask
                    .iter()
                    .map(|&m| if m < 0 { format!("{}(0)", ta.lane().wgsl()) } else if m < na { format!("{a}[{m}]") } else { format!("{b}[{}]", m - na) })
                    .collect();
                self.result(op, format!("{}({})", to.wgsl(), pick.join(", ")), to);
            }
            "vector.shape_cast" => {
                let (a, ta) = self.scalar(op, 0)?;
                let to = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if ta != to {
                    return Err("a shape cast that changes the vector".into());
                }
                self.result(op, a, to);
            }
            "vector.bitcast" => {
                let (a, _) = self.scalar(op, 0)?;
                let to = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                self.result(op, format!("bitcast<{}>({a})", to.wgsl()), to);
            }
            "vector.create_mask" => {
                let (n, _) = self.scalar(op, 0)?;
                let to = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let lanes: Vec<String> = (0..to.lanes()).map(|i| format!("({i}u < {n})")).collect();
                self.result(op, format!("{}({})", to.wgsl(), lanes.join(", ")), to);
            }
            "arith.constant" => {
                let ty = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                let expr = match (self.attr(op, "value"), ty) {
                    (Some(a), Ty::F32) => {
                        let x = self.real_of(a).ok_or("a float constant that is not a number")?;
                        format!("f32({x:e})")
                    }
                    (Some(a), Ty::F16) => {
                        let x = self.real_of(a).ok_or("a float constant that is not a number")?;
                        format!("f16({x:e})")
                    }
                    (Some(a), Ty::Brain) => {
                        let x = self.real_of(a).ok_or("a float constant that is not a number")?;
                        format!("{:e}", half::bf16::from_f64(x).to_f32())
                    }
                    (Some(a), Ty::Small(b)) => format!("{}u", (self.int_of(a).ok_or("an integer constant")? as u32) & ((1u32 << b) - 1)),
                    (Some(a), Ty::Bool) => format!("{}", self.int_of(a).ok_or("a bool constant")? != 0),
                    (Some(a), Ty::I32) => format!("i32({})", self.int_of(a).ok_or("an integer constant")? as i32),
                    (Some(a), Ty::U32) => format!("{}u", self.int_of(a).ok_or("an integer constant")? as u32),
                    _ => return Err("a constant with no value".into()),
                };
                self.result(op, expr, ty);
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori" | "arith.divsi" | "arith.divui"
            | "arith.remsi" | "arith.remui" | "arith.shli" | "arith.shrsi" | "arith.shrui" => {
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
                if let Ty::Small(n) = ta {
                    if ta != tb {
                        return Err(format!("{name} on a type WGSL has no form for"));
                    }
                    let mask = (1u32 << n) - 1;
                    let up = 32 - n;
                    let sx = |x: &str| format!("(bitcast<i32>({x} << {up}u) >> {up}u)");
                    let expr = match name {
                        "arith.addi" => format!("(({a} + {b}) & {mask}u)"),
                        "arith.subi" => format!("(({a} - {b}) & {mask}u)"),
                        "arith.muli" => format!("(({a} * {b}) & {mask}u)"),
                        "arith.andi" => format!("({a} & {b})"),
                        "arith.ori" => format!("({a} | {b})"),
                        "arith.xori" => format!("({a} ^ {b})"),
                        "arith.divui" => format!("({a} / {b})"),
                        "arith.remui" => format!("({a} % {b})"),
                        "arith.divsi" => format!("(bitcast<u32>({} / {}) & {mask}u)", sx(&a), sx(&b)),
                        "arith.remsi" => format!("(bitcast<u32>({} % {}) & {mask}u)", sx(&a), sx(&b)),
                        "arith.shli" => format!("(({a} << ({b} & 31u)) & {mask}u)"),
                        "arith.shrui" => format!("({a} >> ({b} & 31u))"),
                        _ => format!("(bitcast<u32>({} >> ({b} & 31u)) & {mask}u)", sx(&a)),
                    };
                    self.result(op, expr, ta);
                    return Ok(());
                }
                if ta != tb || !matches!(ta.lane(), Ty::I32 | Ty::U32) {
                    return Err(format!("{name} on a type WGSL has no form for"));
                }
                let signed_only = matches!(name, "arith.divsi" | "arith.remsi" | "arith.shrsi");
                let unsigned_only = matches!(name, "arith.divui" | "arith.remui" | "arith.shrui");
                if (signed_only && ta.lane() != Ty::I32) || (unsigned_only && ta.lane() != Ty::U32) {
                    return Err(format!("{name} on the other signedness"));
                }
                // (the shift is taken modulo the width: `31` as a number or as a vector of them, in the lanes' unsigned type)
                let uv = ta.with_lane("u32");
                let shift = |a: &str, op: &str, b: &str| {
                    if ta.lane() == Ty::U32 { format!("({a} {op} ({b} & {uv}(31u)))") } else { format!("({a} {op} ({uv}({b}) & {uv}(31u)))") }
                };
                let expr = match name {
                    "arith.addi" => format!("({a} + {b})"),
                    "arith.subi" => format!("({a} - {b})"),
                    "arith.muli" => format!("({a} * {b})"),
                    "arith.andi" => format!("({a} & {b})"),
                    "arith.ori" => format!("({a} | {b})"),
                    "arith.xori" => format!("({a} ^ {b})"),
                    "arith.divsi" | "arith.divui" => format!("({a} / {b})"),
                    "arith.remsi" | "arith.remui" => format!("({a} % {b})"),
                    "arith.shli" => shift(&a, "<<", &b),
                    _ => shift(&a, ">>", &b),
                };
                self.result(op, expr, ta);
            }
            "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.maximumf" | "arith.minimumf" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                if !matches!(ta.lane(), Ty::F32 | Ty::F16 | Ty::Brain) {
                    return Err(format!("{name} on a type WGSL has no form for"));
                }
                let expr = match name {
                    "arith.addf" => format!("({a} + {b})"),
                    "arith.subf" => format!("({a} - {b})"),
                    "arith.mulf" => format!("({a} * {b})"),
                    "arith.divf" => format!("({a} / {b})"),
                    "arith.maximumf" => format!("max({a}, {b})"),
                    _ => format!("min({a}, {b})"),
                };
                // (a bfloat16 is an f32 rounded after each operation)
                let expr = if ta == Ty::Brain && !matches!(name, "arith.maximumf" | "arith.minimumf") { format!("brain_round({expr})") } else { expr };
                self.result(op, expr, ta);
            }
            "arith.negf" => {
                let (a, ta) = self.scalar(op, 0)?;
                if !matches!(ta.lane(), Ty::F32 | Ty::F16 | Ty::Brain) {
                    return Err("arith.negf on a type WGSL has no form for".into());
                }
                self.result(op, format!("(-{a})"), ta);
            }
            "arith.cmpi" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let p = self.attr_text(op, "predicate").ok_or("a comparison with no predicate")?;
                let (sym, signed) = match p.as_str() {
                    "eq" => ("==", None),
                    "ne" => ("!=", None),
                    "slt" => ("<", Some(true)),
                    "sle" => ("<=", Some(true)),
                    "sgt" => (">", Some(true)),
                    "sge" => (">=", Some(true)),
                    "ult" => ("<", Some(false)),
                    "ule" => ("<=", Some(false)),
                    "ugt" => (">", Some(false)),
                    "uge" => (">=", Some(false)),
                    other => return Err(format!("the predicate `{other}`")),
                };
                let (iv, uv) = (ta.with_lane("i32"), ta.with_lane("u32"));
                let expr = match (signed, ta.lane()) {
                    (Some(true), Ty::Small(n)) => {
                        let up = 32 - n;
                        format!("((bitcast<i32>({a} << {up}u) >> {up}u) {sym} (bitcast<i32>({b} << {up}u) >> {up}u))")
                    }
                    (_, Ty::Small(_)) => format!("({a} {sym} {b})"),
                    (Some(true), Ty::U32) => format!("(bitcast<{iv}>({a}) {sym} bitcast<{iv}>({b}))"),
                    (Some(false), Ty::I32) => format!("(bitcast<{uv}>({a}) {sym} bitcast<{uv}>({b}))"),
                    (_, Ty::I32 | Ty::U32 | Ty::Bool) => format!("({a} {sym} {b})"),
                    _ => return Err("arith.cmpi on a type WGSL has no form for".into()),
                };
                self.result(op, expr, ta.of_bool());
            }
            "arith.cmpf" => {
                let (a, ta) = self.scalar(op, 0)?;
                let (b, _) = self.scalar(op, 1)?;
                let p = self.attr_text(op, "predicate").ok_or("a comparison with no predicate")?;
                let expr = match p.as_str() {
                    "oeq" => format!("({a} == {b})"),
                    "olt" => format!("({a} < {b})"),
                    "ole" => format!("({a} <= {b})"),
                    "ogt" => format!("({a} > {b})"),
                    "oge" => format!("({a} >= {b})"),
                    "ord" if ta.lanes() == 1 => format!("(({a} == {a}) && ({b} == {b}))"),
                    other => return Err(format!("the predicate `{other}` (only the ordered ones have a form, `ord` on scalars)")),
                };
                self.result(op, expr, ta.of_bool());
            }
            "arith.select" => {
                let (c, _) = self.scalar(op, 0)?;
                let (t, tt) = self.scalar(op, 1)?;
                let (f, _) = self.scalar(op, 2)?;
                self.result(op, format!("select({f}, {t}, {c})"), tt);
            }
            "arith.index_cast" | "arith.index_castui" | "arith.sitofp" | "arith.uitofp" | "arith.fptosi" | "arith.fptoui" | "arith.extf" | "arith.truncf" | "arith.extsi" | "arith.extui" | "arith.trunci" => {
                let (a, ta) = self.scalar(op, 0)?;
                let out = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                // sub-word integers and bfloat16 have their own conversions
                match (name, ta, out) {
                    ("arith.extsi", Ty::Small(n), Ty::I32 | Ty::U32) => {
                        let up = 32 - n;
                        let signed = format!("(bitcast<i32>({a} << {up}u) >> {up}u)");
                        let expr = if out == Ty::I32 { signed } else { format!("bitcast<u32>({signed})") };
                        self.result(op, expr, out);
                        return Ok(());
                    }
                    ("arith.extui", Ty::Small(_), Ty::I32) => {
                        self.result(op, format!("bitcast<i32>({a})"), out);
                        return Ok(());
                    }
                    ("arith.extui", Ty::Small(_), Ty::U32) => {
                        self.result(op, a, out);
                        return Ok(());
                    }
                    ("arith.trunci", Ty::I32 | Ty::U32, Ty::Small(n)) => {
                        let word = if ta == Ty::I32 { format!("bitcast<u32>({a})") } else { a };
                        self.result(op, format!("({word} & {}u)", (1u32 << n) - 1), out);
                        return Ok(());
                    }
                    ("arith.extf", Ty::Brain, Ty::F32) => {
                        self.result(op, a, out);
                        return Ok(());
                    }
                    ("arith.truncf", Ty::F32, Ty::Brain) => {
                        self.result(op, format!("brain_round({a})"), out);
                        return Ok(());
                    }
                    ("arith.index_cast", Ty::Small(n), Ty::I32 | Ty::U32) => {
                        let up = 32 - n;
                        let signed = format!("(bitcast<i32>({a} << {up}u) >> {up}u)");
                        let expr = if out == Ty::I32 { signed } else { format!("bitcast<u32>({signed})") };
                        self.result(op, expr, out);
                        return Ok(());
                    }
                    ("arith.index_cast", Ty::I32 | Ty::U32, Ty::Small(n)) => {
                        let word = if ta == Ty::I32 { format!("bitcast<u32>({a})") } else { a };
                        self.result(op, format!("({word} & {}u)", (1u32 << n) - 1), out);
                        return Ok(());
                    }
                    ("arith.sitofp", Ty::Small(n), Ty::F32 | Ty::Brain) => {
                        let up = 32 - n;
                        let expr = format!("f32(bitcast<i32>({a} << {up}u) >> {up}u)");
                        self.result(op, if out == Ty::Brain { format!("brain_round({expr})") } else { expr }, out);
                        return Ok(());
                    }
                    ("arith.uitofp", Ty::Small(_), Ty::F32 | Ty::Brain) | ("arith.sitofp" | "arith.uitofp", Ty::I32 | Ty::U32, Ty::Brain) => {
                        let expr = format!("f32({a})");
                        self.result(op, if out == Ty::Brain { format!("brain_round({expr})") } else { expr }, out);
                        return Ok(());
                    }
                    ("arith.fptosi", Ty::F32 | Ty::Brain, Ty::Small(n)) => {
                        self.result(op, format!("(bitcast<u32>(i32({a})) & {}u)", (1u32 << n) - 1), out);
                        return Ok(());
                    }
                    ("arith.fptoui", Ty::F32 | Ty::Brain, Ty::Small(n)) => {
                        self.result(op, format!("(u32({a}) & {}u)", (1u32 << n) - 1), out);
                        return Ok(());
                    }
                    ("arith.fptosi" | "arith.fptoui", Ty::Brain, Ty::I32 | Ty::U32) => {
                        self.result(op, format!("{}({a})", out.wgsl()), out);
                        return Ok(());
                    }
                    (_, Ty::Small(_) | Ty::Brain, _) | (_, _, Ty::Small(_) | Ty::Brain) => {
                        return Err(format!("{name} between these types has no WGSL form"));
                    }
                    _ => {}
                }
                if ta == Ty::Bool || out == Ty::Bool {
                    return Err(format!("{name} of a bool"));
                }
                self.result(op, format!("{}({a})", out.wgsl()), out);
            }
            "math.sqrt" | "math.rsqrt" | "math.sin" | "math.cos" | "math.tan" | "math.exp" | "math.exp2" | "math.log" | "math.log2" | "math.absf"
            | "math.floor" | "math.ceil" | "math.tanh" | "math.trunc" | "math.round" | "math.fma" | "math.powf" => {
                let wgsl = match name {
                    "math.sqrt" => "sqrt",
                    "math.rsqrt" => "inverseSqrt",
                    "math.sin" => "sin",
                    "math.cos" => "cos",
                    "math.tan" => "tan",
                    "math.exp" => "exp",
                    "math.exp2" => "exp2",
                    "math.log" => "log",
                    "math.log2" => "log2",
                    "math.absf" => "abs",
                    "math.floor" => "floor",
                    "math.ceil" => "ceil",
                    "math.tanh" => "tanh",
                    "math.trunc" => "trunc",
                    "math.round" => "round",
                    "math.fma" => "fma",
                    _ => "pow",
                };
                let n = self.module.op(op).operands.len();
                let mut args = Vec::new();
                let mut ty = Ty::F32;
                for i in 0..n {
                    let (a, t) = self.scalar(op, i)?;
                    if !matches!(t, Ty::F32 | Ty::F16) {
                        return Err(format!("{name} on a type WGSL has no form for"));
                    }
                    ty = t;
                    args.push(a);
                }
                self.result(op, format!("{wgsl}({})", args.join(", ")), ty);
            }
            "llvm.atomicrmw" => {
                let (v, ty) = self.scalar(op, 1)?;
                let (buf, off) = self.ptr(op, 0)?;
                if !matches!(ty, Ty::I32 | Ty::U32) || !self.is_atomic(&buf) {
                    return Err("an atomic update WGSL has no form for (32-bit integers in a buffer)".into());
                }
                self.mark_written(&buf);
                let code = match self.attr(op, "bin_op") {
                    Some(AttrValue::Int(id, _)) => self.module.get_int(*id),
                    Some(AttrValue::Typed { value, .. }) => match self.kernel.ctx.get_attr(*value) {
                        Some(AttrValue::Int(id, _)) => self.module.get_int(*id),
                        _ => None,
                    },
                    _ => None,
                }
                .ok_or("an atomic update with no bin_op")?;
                let f = match code {
                    1 => "atomicAdd",
                    3 => "atomicAnd",
                    5 => "atomicOr",
                    0 => "atomicExchange",
                    9 => "atomicMax",
                    10 => "atomicMin",
                    other => return Err(format!("the atomic update {other} has no WGSL form")),
                };
                let word = format!("{f}(&{buf}[({off} >> 2u)], bitcast<u32>({v}))");
                self.result(op, format!("bitcast<{}>({word})", ty.wgsl()), ty);
            }
            "llvm.cmpxchg" => {
                let (buf, off) = self.ptr(op, 0)?;
                let (e, ty) = self.scalar(op, 1)?;
                let (n, _) = self.scalar(op, 2)?;
                if !matches!(ty, Ty::I32 | Ty::U32) || !self.is_atomic(&buf) {
                    return Err("an atomic swap WGSL has no form for (32-bit integers in a buffer)".into());
                }
                self.mark_written(&buf);
                let t = self.fresh();
                let pad = if self.multi { "            " } else { "    " };
                let _ = writeln!(self.body, "{pad}let {t} = atomicCompareExchangeWeak(&{buf}[({off} >> 2u)], bitcast<u32>({e}), bitcast<u32>({n}));");
                self.result(op, format!("bitcast<{}>({t}.old_value)", ty.wgsl()), ty);
                let ok = self.fresh();
                if self.multi {
                    let _ = writeln!(self.decls, "    var {ok}: bool;");
                    let _ = writeln!(self.body, "            {ok} = {t}.exchanged;");
                } else {
                    let _ = writeln!(self.body, "    let {ok}: bool = {t}.exchanged;");
                }
                let r = self.module.op(op).results[0].0;
                self.swapped.insert(r, Val::Scalar(ok, Ty::Bool));
            }
            "struct.extract" => {
                // a part of what `cmpxchg` gives
                let held = self.module.op(op).operands.first().ok_or("a missing operand")?.value;
                let field = self.attr_text(op, "field").unwrap_or_default();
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
            "llvm.getelementptr" => {
                let size = self.elem_bytes(op, "elem_type")?;
                let (buf, off) = self.ptr(op, 0)?;
                let (n, tn) = self.scalar(op, 1)?;
                let n = if tn == Ty::I32 { format!("u32({n})") } else { n };
                let v = self.module.op(op).results[0].0;
                self.values.insert(v, Val::Ptr(buf, format!("({off} + {n} * {size}u)")));
            }
            "llvm.load" => {
                let (buf, off) = self.ptr(op, 0)?;
                let ty = self.scalar_ty(self.module.value(self.module.op(op).results[0].0).ty)?;
                if let Ty::Vec(sc, n) = ty {
                    if sc == Sc::Bool {
                        return Err("llvm.load of a vector of bools".into());
                    }
                    let lane = sc.ty().wgsl();
                    let lanes: Vec<String> = (0..n)
                        .map(|k| {
                            let at = format!("(({off} >> 2u) + {k}u)");
                            let word = if self.is_atomic(&buf) { format!("atomicLoad(&{buf}[{at}])") } else { format!("{buf}[{at}]") };
                            format!("bitcast<{lane}>({word})")
                        })
                        .collect();
                    self.result(op, format!("{}({})", ty.wgsl(), lanes.join(", ")), ty);
                    return Ok(());
                }
                if !matches!(ty, Ty::I32 | Ty::F32 | Ty::F16 | Ty::Brain | Ty::Small(_)) {
                    return Err("llvm.load of a value WGSL has no form for".into());
                }
                let at = format!("({off} >> 2u)");
                let word = if self.is_atomic(&buf) { format!("atomicLoad(&{buf}[{at}])") } else { format!("{buf}[{at}]") };
                if let Ty::Small(n) = ty {
                    self.result(op, format!("extractBits({word}, ({off} & 3u) * 8u, {n}u)"), ty);
                } else if ty == Ty::Brain {
                    self.result(op, format!("bitcast<f32>(extractBits({word}, ({off} & 3u) * 8u, 16u) << 16u)"), ty);
                } else if ty == Ty::F16 {
                    self.uses_f16 = true;
                    self.result(op, format!("f16(unpack2x16float({word})[({off} >> 1u) & 1u])"), ty);
                } else {
                    self.result(op, format!("bitcast<{}>({word})", ty.wgsl()), ty);
                }
            }
            "llvm.store" => {
                let (v, ty) = self.scalar(op, 0)?;
                let (buf, off) = self.ptr(op, 1)?;
                self.mark_written(&buf);
                if let Ty::Vec(sc, n) = ty {
                    if sc == Sc::Bool {
                        return Err("llvm.store of a vector of bools".into());
                    }
                    for k in 0..n {
                        let at = format!("(({off} >> 2u) + {k}u)");
                        if self.is_atomic(&buf) {
                            let _ = writeln!(self.body, "    atomicStore(&{buf}[{at}], bitcast<u32>({v}[{k}]));");
                        } else {
                            let _ = writeln!(self.body, "    {buf}[{at}] = bitcast<u32>({v}[{k}]);");
                        }
                    }
                    return Ok(());
                }
                if !matches!(ty, Ty::I32 | Ty::F32 | Ty::F16 | Ty::Brain | Ty::Small(_)) {
                    return Err("llvm.store of a value WGSL has no form for".into());
                }
                let at = format!("({off} >> 2u)");
                if matches!(ty, Ty::Brain | Ty::Small(_)) {
                    if !self.is_atomic(&buf) {
                        return Err("a store of less than a word to memory that is not atomic".into());
                    }
                    let (mask, bits) = match (ty, v.as_str()) {
                        (Ty::Small(n), v) => ((1u32 << n) - 1, v.to_owned()),
                        _ => (0xFFFF, format!("brain_bits({v})")),
                    };
                    let sh = self.fresh();
                    let _ = writeln!(
                        self.body,
                        "    let {sh} = ({off} & 3u) * 8u;\n    atomicAnd(&{buf}[{at}], ~({mask}u << {sh}));\n    atomicOr(&{buf}[{at}], ({bits} & {mask}u) << {sh});"
                    );
                } else if ty == Ty::F16 {
                    // half a word: the other half belongs to another thread, so the half is cleared and set with atomics (the buffer is atomic)
                    if !self.is_atomic(&buf) {
                        return Err("a store of an f16 to memory that is not atomic".into());
                    }
                    self.uses_f16 = true;
                    let sh = self.fresh();
                    let _ = writeln!(
                        self.body,
                        "    let {sh} = ({off} & 2u) * 8u;\n    atomicAnd(&{buf}[{at}], ~(0xFFFFu << {sh}));\n    atomicOr(&{buf}[{at}], (pack2x16float(vec2<f32>(f32({v}), 0.0)) & 0xFFFFu) << {sh});"
                    );
                } else if self.is_atomic(&buf) {
                    let _ = writeln!(self.body, "    atomicStore(&{buf}[{at}], bitcast<u32>({v}));");
                } else {
                    let _ = writeln!(self.body, "    {buf}[{at}] = bitcast<u32>({v});");
                }
            }
            other => return Err(format!("{other} has no WebGPU form")),
        }
        Ok(())
    }

    /// The size in bytes of the element type of `llvm.getelementptr`: 4 (`i32`, `f32`) or 2 (`f16`).
    fn elem_bytes(&self, op: OpId, key: &str) -> Result<u32, String> {
        let Some(AttrValue::Type(elem, _)) = self.attr(op, key) else {
            return Err("an op with no element type".into());
        };
        match self.ctx.get_type(elem.base()) {
            Some(Type::Vector { elem: lane, dims }) => match (dims.as_slice(), self.ctx.get_type(lane.base())) {
                ([dark_lang_dil::parser::ir::types::VecDim::Fixed(n)], Some(Type::Integer(32) | Type::Float(FloatKind::F32))) => Ok(4 * n),
                _ => Err("llvm.getelementptr over vectors that are not of 32-bit numbers".into()),
            },
            Some(Type::Integer(32) | Type::Float(FloatKind::F32)) => Ok(4),
            Some(Type::Float(FloatKind::F16 | FloatKind::BF16)) => Ok(2),
            Some(Type::Integer(16)) => Ok(2),
            Some(Type::Integer(8)) => Ok(1),
            _ => Err("llvm.getelementptr over elements that are not 8, 16 or 32 bits".into()),
        }
    }

    fn int_of(&self, a: &AttrValue) -> Option<i64> {
        match a {
            AttrValue::Int(id, _) => self.module.integer(*id)?.to_i64(),
            AttrValue::Bool(b, _) => Some(i64::from(*b)),
            AttrValue::Typed { value, .. } => self.int_of(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    fn real_of(&self, a: &AttrValue) -> Option<f64> {
        match a {
            AttrValue::Real(id, _) => {
                let r = self.module.real(*id)?;
                Some(if r.is_decimal {
                    r.to_string().parse().ok()?
                } else {
                    r.mantissa.to_f64() * 2f64.powi(r.exponent.to_i32().unwrap_or(0))
                })
            }
            // `1 : f32` written as an integer
            AttrValue::Int(id, _) => Some(self.module.integer(*id)?.to_f64()),
            AttrValue::Typed { value, .. } => self.real_of(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use dark_lang_dil::vm::{Vm, gpu::Device};

    struct Recorder {
        out: Arc<Mutex<Vec<Result<String, String>>>>,
    }

    impl Device for Recorder {
        fn target(&self) -> Option<TargetSpec> {
            "air64-apple-macosx".parse().ok()
        }

        fn run(&self, kernel: &Kernel<'_>) -> Result<bool, String> {
            let target: TargetSpec = "air64-apple-macosx".parse().unwrap();
            self.out.lock().unwrap().push(emit(kernel, &target).map(|s| s.source));
            Ok(true)
        }
    }

    fn emit_from_src(src: &str) -> String {
        let vm = Vm::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        vm.add_gpu_device(Arc::new(Recorder { out: out.clone() }));
        vm.add_source(src).expect("add_source");
        vm.call("run", &[]).expect("vm call");
        out.lock().unwrap().pop().expect("emitted").expect("wgsl emit")
    }

    #[test]
    fn structured_loop_and_diamond_emit_native_wgsl_without_switch_pc() {
        let loop_src = r#"
func.func @run() -> i32 {
  %bytes = arith.constant 32 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  gpu.launch blocks(%c1, %c1, %c1) threads(%c8, %c1, %c1) buffers(%buf[%bytes]) {
    %g = gpu.global_id {dim = "x"}
    %z = arith.constant 0 : i32
    %n = arith.constant 4 : i32
    %one = arith.constant 1 : i32
    cf.br ^hdr(%z, %z : i32, i32)
  ^hdr(%i: i32, %acc: i32):
    %lt = arith.cmpi slt, %i, %n : i32
    cf.cond_br %lt, ^body(%i, %acc : i32, i32), ^exit(%acc : i32)
  ^body(%bi: i32, %bacc: i32):
    %nacc = arith.addi %bacc, %bi : i32
    %ni = arith.addi %bi, %one : i32
    cf.br ^hdr(%ni, %nacc : i32, i32)
  ^exit(%res: i32):
    %at = llvm.getelementptr %buf[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %res, %at : i32, !llvm.ptr
    gpu.terminator
  } attributes {target = "air64-apple-macosx"}
  %r = arith.constant 0 : i32
  func.return %r : i32
}
"#;
        let loop_wgsl = emit_from_src(loop_src);
        assert!(loop_wgsl.contains("loop {"), "expected native WGSL loop:\n{loop_wgsl}");
        assert!(loop_wgsl.contains("break;"), "expected native WGSL break:\n{loop_wgsl}");
        assert!(!loop_wgsl.contains("switch pc"), "must not emit switch pc state machine:\n{loop_wgsl}");

        let if_src = r#"
func.func @run() -> i32 {
  %bytes = arith.constant 32 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  gpu.launch blocks(%c1, %c1, %c1) threads(%c8, %c1, %c1) buffers(%buf[%bytes]) {
    %g = gpu.global_id {dim = "x"}
    %gi = arith.index_cast %g : index to i32
    %c4 = arith.constant 4 : i32
    %lt = arith.cmpi slt, %gi, %c4 : i32
    cf.cond_br %lt, ^then, ^else
  ^then:
    %a = arith.constant 10 : i32
    cf.br ^merge(%a : i32)
  ^else:
    %b = arith.constant 20 : i32
    cf.br ^merge(%b : i32)
  ^merge(%v: i32):
    %at = llvm.getelementptr %buf[%g] : (!llvm.ptr, index) -> !llvm.ptr, i32
    llvm.store %v, %at : i32, !llvm.ptr
    gpu.terminator
  } attributes {target = "air64-apple-macosx"}
  %r = arith.constant 0 : i32
  func.return %r : i32
}
"#;
        let if_wgsl = emit_from_src(if_src);
        assert!(if_wgsl.contains("if (") && if_wgsl.contains("} else {"), "expected native WGSL if/else:\n{if_wgsl}");
        assert!(!if_wgsl.contains("switch pc"), "must not emit switch pc state machine:\n{if_wgsl}");
    }
}
