//! `legalize-gpu-vectors`: a vector of more lanes than a device has becomes several vectors of the lanes it has, inside the body of a `gpu.launch`.
//!
//! ```text
//! %v = llvm.load %p : !llvm.ptr -> vector<8xf32>                       %v0 = llvm.load %p : vector<4xf32>
//! %w = arith.mulf %v, %v : vector<8xf32>          =>     %q = llvm.getelementptr %p, 4 : f32   %v1 = llvm.load %q : !llvm.ptr -> vector<4xf32>
//! llvm.store %w, %p : vector<8xf32>                       %w0 = arith.mulf %v0, %v0 …   %w1 = arith.mulf %v1, %v1 …   (two stores), !llvm.ptr
//! %s = vector.reduction add, %w : vector<8xf32> into f32     %s0, %s1 = the reductions of the pieces, then `arith.addf %s0, %s1`
//! ```
//!
//! Each value of a vector too wide (`max_lanes`, 4 by default: WGSL's `vec4`) is *expanded*: it stands for a list of narrower values, one for each piece
//! (`max_lanes` lanes each, the last with what is left). The ops that read or make one are rewritten piece by piece:
//!
//! * lane-wise ops (`arith.*`, `math.*`, `vector.fma`, `vector.splat`, `vector.broadcast` of a scalar): the same op on each piece (a scalar operand is shared);
//! * `vector.extractelement` and `vector.insertelement` at a constant position: the piece the lane is in, at its place there;
//! * `vector.reduction`: the reductions of the pieces, combined in order of the pieces with the `arith` op of the kind (a float sum is therefore summed
//!   piece by piece, not lane by lane);
//! * `llvm.load` and `llvm.store`: a load or store of each piece, the address moved on by the lanes before it;
//! * a block argument (a vector carried around a loop): one argument for each piece, and each branch passes the pieces.
//!
//! Any other op on a wide vector (or a wide vector from outside the launch) is an error (`E201`), found before anything is changed. A vector of no more
//! than `max_lanes` is left alone, and so is everything outside a `gpu.launch`: the CPU runs vectors of any width.

use std::collections::HashMap;

use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, VecDim},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassFailure, PassResult},
};
use dark_lang_diagnostics::errors::diganostic_error::NoVectorSplit;

/// The op kinds that act on each lane alone, by name prefix.
const LANE_WISE_PREFIXES: &[&str] = &["arith.", "math."];

#[derive(Clone, Copy, Debug)]
pub struct LegalizeGpuVectorsPass {
    /// The most lanes a vector in a kernel may have.
    pub max_lanes: u32,
}

impl Default for LegalizeGpuVectorsPass {
    fn default() -> Self {
        LegalizeGpuVectorsPass { max_lanes: 4 }
    }
}

/// The element type and the lanes of `ty` when it is a vector of one fixed dimension.
fn vector_of(ctx: &Context, ty: TypeId) -> Option<(TypeId, u32)> {
    match ctx.get_type(ty.base())? {
        Type::Vector { elem, dims } => match dims.as_slice() {
            [VecDim::Fixed(n)] => Some((*elem, *n)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `ty` is a vector the device cannot take whole: more lanes than `max`, or a shape that is not one fixed dimension (which cannot be split).
fn too_wide(ctx: &Context, ty: TypeId, max: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => match dims.as_slice() {
            [VecDim::Fixed(n)] => *n > max,
            [VecDim::Scalable(_)] | [VecDim::Param(_)] => true,
            more => more.iter().any(|d| !matches!(d, VecDim::Fixed(_))) || more.len() > 1,
        },
        _ => false,
    }
}

/// The pieces of `n` lanes: `(first lane, lanes)` each.
fn pieces(n: u32, max: u32) -> Vec<(u32, u32)> {
    (0..n).step_by(max as usize).map(|first| (first, (n - first).min(max))).collect()
}

fn narrow(ctx: &Context, elem: TypeId, lanes: u32) -> TypeId {
    ctx.intern_type(Type::Vector { elem, dims: smallvec![VecDim::Fixed(lanes)] })
}

/// The operations of `region` and everything nested in it, in program order.
fn ordered(module: &Module, region: RegionId, out: &mut Vec<OpId>) {
    for &block in &module.region(region).blocks {
        for op in module.block_ops(block) {
            out.push(op);
            for &inner in &module.op(op).regions {
                ordered(module, inner, out);
            }
        }
    }
}

fn name_of(module: &Module, op: OpId) -> &'static str {
    module.get_string(module.op(op).name)
}

/// The attributes of `op` as `(key, value)` to give to an op made in its place.
fn attrs_of(module: &Module, ctx: &Context, op: OpId) -> Vec<(String, AttrId)> {
    match ctx.get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().map(|(k, v)| (module.get_string(*k).to_owned(), *v)).collect(),
        _ => Vec::new(),
    }
}

/// The integer a constant value is (`arith.constant 3 : index`).
fn constant(module: &Module, ctx: &Context, v: ValueId) -> Option<i128> {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if name_of(module, op) != "arith.constant" {
        return None;
    }
    let key = module.attr_key("value");
    let mut attr = match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1)?,
        _ => return None,
    };
    loop {
        match attr {
            AttrValue::Typed { value, .. } => attr = ctx.get_attr(*value)?,
            AttrValue::Int(id, _) => return module.integer(*id)?.to_i128(),
            _ => return None,
        }
    }
}

/// What is wrong with the use of wide vectors by `op`, if anything.
fn unsupported(module: &Module, ctx: &Context, op: OpId, max: u32) -> Option<(u64, String)> {
    let name = name_of(module, op);
    let data = module.op(op);
    let wide_operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).filter(|&v| too_wide(ctx, module.value(v).ty, max)).collect();
    let wide_results: Vec<ValueId> = data.results.iter().map(|(v, _)| *v).filter(|&v| too_wide(ctx, module.value(v).ty, max)).collect();
    if wide_operands.is_empty() && wide_results.is_empty() {
        return None;
    }
    let lanes = |v: ValueId| u64::from(vector_of(ctx, module.value(v).ty).map_or(0, |(_, n)| n));
    let first = wide_operands.first().or(wide_results.first()).copied()?;
    let n = lanes(first);
    // a shape that cannot be cut: scalable, or of several dimensions
    if wide_operands.iter().chain(&wide_results).any(|&v| vector_of(ctx, module.value(v).ty).is_none()) {
        return Some((n, "the vector is scalable or has more than one dimension".into()));
    }
    // every wide vector of an op is as long as the others
    if wide_operands.iter().chain(&wide_results).any(|&v| lanes(v) != n) {
        return Some((n, "the vectors of the op are not all as long".into()));
    }
    let lane_wise = LANE_WISE_PREFIXES.iter().any(|p| name.starts_with(p)) || matches!(name, "vector.fma" | "vector.splat" | "vector.broadcast");
    match name {
        // a branch hands a wide vector to a block, whose argument is split
        "cf.br" | "cf.cond_br" => None,
        "vector.extractelement" | "vector.insertelement" => {
            let at = data.operands.last()?.value;
            constant(module, ctx, at).is_none().then(|| (n, "the position is not a constant".to_owned()))
        }
        "vector.reduction" => (data.operands.len() != 1).then(|| (n, "a reduction with a starting value".to_owned())),
        "llvm.load" | "llvm.store" => None,
        "vector.broadcast" if !wide_operands.is_empty() => Some((n, "a broadcast of a vector".into())),
        _ if lane_wise => None,
        _ => Some((n, format!("{name} has no split"))),
    }
}

struct Split<'a> {
    ctx: &'a Context,
    max: u32,
    /// The pieces each wide value stands for.
    parts: HashMap<ValueId, Vec<ValueId>>,
}

impl Split<'_> {
    fn parts_of(&self, v: ValueId) -> Result<&Vec<ValueId>, String> {
        self.parts.get(&v).ok_or_else(|| "a vector made outside the kernel".to_owned())
    }

    fn index_constant(&self, editor: &mut Editor<'_>, before: OpId, n: i128) -> ValueId {
        let index = self.ctx.intern_type(Type::Index);
        let inner = self.ctx.intern_attr(AttrValue::Int(editor.module().intern_int(n), TokenSpanIndex::INVALID));
        let typed = self.ctx.intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let made = editor.create_op_before(self.ctx, before, "arith.constant", &[], &[index], &[("value", typed)]);
        editor.module().op(made).results[0].0
    }

    /// The same op as `op` on pieces: operand `i` is piece `c` of it when it is wide, else itself.
    fn lane_wise(&mut self, editor: &mut Editor<'_>, op: OpId, name: &str) -> Result<(), String> {
        let module_attrs: Vec<(String, AttrId)>;
        let (operands, result_tys, n) = {
            let m = editor.module();
            module_attrs = attrs_of(m, self.ctx, op);
            let operands: Vec<ValueId> = m.op(op).operands.iter().map(|u| u.value).collect();
            let results: Vec<(ValueId, TypeId)> = m.op(op).results.iter().map(|(v, _)| (*v, m.value(*v).ty)).collect();
            let n = operands
                .iter()
                .map(|v| m.value(*v).ty)
                .chain(results.iter().map(|(_, t)| *t))
                .find_map(|t| vector_of(self.ctx, t).filter(|(_, n)| *n > self.max).map(|(_, n)| n))
                .ok_or("no wide vector")?;
            (operands, results, n)
        };
        let chunks = pieces(n, self.max);
        let attrs: Vec<(&str, AttrId)> = module_attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let mut made_results: Vec<Vec<ValueId>> = vec![Vec::new(); result_tys.len()];
        for (c, &(_, lanes)) in chunks.iter().enumerate() {
            let mut ops = Vec::new();
            for &o in &operands {
                let ty = editor.module().value(o).ty;
                ops.push(if too_wide(self.ctx, ty, self.max) { self.parts_of(o)?[c] } else { o });
            }
            let tys: Vec<TypeId> = result_tys
                .iter()
                .map(|&(_, t)| match vector_of(self.ctx, t) {
                    Some((elem, len)) if len > self.max => narrow(self.ctx, elem, lanes),
                    _ => t,
                })
                .collect();
            let made = editor.create_op_before(self.ctx, op, name, &ops, &tys, &attrs);
            for (k, r) in editor.module().op(made).results.iter().enumerate() {
                made_results[k].push(r.0);
            }
        }
        for (k, &(old, t)) in result_tys.iter().enumerate() {
            if too_wide(self.ctx, t, self.max) {
                self.parts.insert(old, std::mem::take(&mut made_results[k]));
            } else {
                // (a result that is no vector can only be a scalar the pieces agree on: not a lane-wise op)
                return Err("a lane-wise op with a result that is not a wide vector".into());
            }
        }
        Ok(())
    }

    fn rewrite(&mut self, editor: &mut Editor<'_>, op: OpId) -> Result<bool, String> {
        let (name, operands, results): (&'static str, Vec<ValueId>, Vec<ValueId>) = {
            let m = editor.module();
            (name_of(m, op), m.op(op).operands.iter().map(|u| u.value).collect(), m.op(op).results.iter().map(|(v, _)| *v).collect())
        };
        let ty_of = |editor: &Editor<'_>, v: ValueId| editor.module().value(v).ty;
        let any_wide = operands.iter().chain(&results).any(|&v| too_wide(self.ctx, ty_of(editor, v), self.max));
        if !any_wide {
            return Ok(false);
        }
        match name {
            "cf.br" | "cf.cond_br" => return Ok(false),
            "vector.extractelement" => {
                let v = operands[0];
                let at = constant(editor.module(), self.ctx, operands[1]).ok_or("a position that is not a constant")? as u32;
                let piece = (at / self.max) as usize;
                let local = self.index_constant(editor, op, i128::from(at % self.max));
                let part = self.parts_of(v)?[piece];
                let elem_ty = editor.module().value(results[0]).ty;
                let made = editor.create_op_before(self.ctx, op, "vector.extractelement", &[part, local], &[elem_ty], &[]);
                let value = editor.module().op(made).results[0].0;
                editor.replace_all_uses(results[0], value);
                return Ok(true);
            }
            "vector.insertelement" => {
                let (source, dest) = (operands[0], operands[1]);
                let at = constant(editor.module(), self.ctx, operands[2]).ok_or("a position that is not a constant")? as u32;
                let piece = (at / self.max) as usize;
                let local = self.index_constant(editor, op, i128::from(at % self.max));
                let mut new = self.parts_of(dest)?.clone();
                let part_ty = editor.module().value(new[piece]).ty;
                let made = editor.create_op_before(self.ctx, op, "vector.insertelement", &[source, new[piece], local], &[part_ty], &[]);
                new[piece] = editor.module().op(made).results[0].0;
                self.parts.insert(results[0], new);
                return Ok(true);
            }
            "vector.reduction" => {
                let kind = attrs_of(editor.module(), self.ctx, op);
                let kind_attr = kind.iter().find(|(k, _)| k == "kind").map(|(_, a)| *a).ok_or("a reduction with no kind")?;
                let kind_name = match self.ctx.get_attr(kind_attr) {
                    Some(AttrValue::Str(id, _)) => editor.module().get_string(*id).to_owned(),
                    Some(AttrValue::Id(id, _)) => editor.module().get_ident(*id).to_owned(),
                    _ => return Err("a reduction whose kind is not a word".into()),
                };
                let scalar = editor.module().value(results[0]).ty;
                let float = matches!(self.ctx.get_type(scalar.base()), Some(Type::Float(_)));
                let combine = match (kind_name.as_str(), float) {
                    ("add", true) => "arith.addf",
                    ("add", false) => "arith.addi",
                    ("mul", true) => "arith.mulf",
                    ("mul", false) => "arith.muli",
                    ("and", _) => "arith.andi",
                    ("or", _) => "arith.ori",
                    ("xor", _) => "arith.xori",
                    ("minui", _) => "arith.minui",
                    ("minsi", _) => "arith.minsi",
                    ("maxui", _) => "arith.maxui",
                    ("maxsi", _) => "arith.maxsi",
                    ("minnumf", _) => "arith.minnumf",
                    ("maxnumf", _) => "arith.maxnumf",
                    ("minimumf", _) => "arith.minimumf",
                    ("maximumf", _) => "arith.maximumf",
                    (other, _) => return Err(format!("the reduction kind `{other}`")),
                };
                let attrs: Vec<(&str, AttrId)> = kind.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let mut total: Option<ValueId> = None;
                for part in self.parts_of(operands[0])?.clone() {
                    let r = editor.create_op_before(self.ctx, op, "vector.reduction", &[part], &[scalar], &attrs);
                    let value = editor.module().op(r).results[0].0;
                    total = Some(match total {
                        None => value,
                        Some(acc) => {
                            let c = editor.create_op_before(self.ctx, op, combine, &[acc, value], &[scalar], &[]);
                            editor.module().op(c).results[0].0
                        }
                    });
                }
                editor.replace_all_uses(results[0], total.ok_or("a vector with no piece")?);
                return Ok(true);
            }
            "llvm.load" => {
                let ptr = operands[0];
                let (elem, n) = vector_of(self.ctx, ty_of(editor, results[0])).ok_or("a load that is not of a vector")?;
                let attrs = attrs_of(editor.module(), self.ctx, op);
                let attrs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let mut made = Vec::new();
                for (first, lanes) in pieces(n, self.max) {
                    let at = self.moved(editor, op, ptr, elem, first);
                    let l = editor.create_op_before(self.ctx, op, "llvm.load", &[at], &[narrow(self.ctx, elem, lanes)], &attrs);
                    made.push(editor.module().op(l).results[0].0);
                }
                self.parts.insert(results[0], made);
                return Ok(true);
            }
            "llvm.store" => {
                let (value, ptr) = (operands[0], operands[1]);
                let (elem, n) = vector_of(self.ctx, ty_of(editor, value)).ok_or("a store that is not of a vector")?;
                let attrs = attrs_of(editor.module(), self.ctx, op);
                let attrs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let parts = self.parts_of(value)?.clone();
                for ((first, _), part) in pieces(n, self.max).into_iter().zip(parts) {
                    let at = self.moved(editor, op, ptr, elem, first);
                    editor.create_op_before(self.ctx, op, "llvm.store", &[part, at], &[], &attrs);
                }
                return Ok(true);
            }
            "arith.constant" => {
                use crate::parser::ir::attr::DenseData;
                let (elem, n) = vector_of(self.ctx, ty_of(editor, results[0])).ok_or("a constant that is not of a vector")?;
                let key = editor.module().attr_key("value");
                let dense = match self.ctx.get_attr(editor.module().op(op).attrs) {
                    Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| self.ctx.get_attr(*v)).cloned(),
                    _ => None,
                };
                let Some(AttrValue::Dense { data, span, .. }) = dense else { return Err("a vector constant that is not dense".into()) };
                let mut made = Vec::new();
                for (first, lanes) in pieces(n, self.max) {
                    let ty = narrow(self.ctx, elem, lanes);
                    let data = match &data {
                        DenseData::Splat(inner) => DenseData::Splat(inner.clone()),
                        DenseData::Strings(_) => return Err("a vector constant of strings".into()),
                        DenseData::Floats(v) => DenseData::Floats(v.get(first as usize..(first + lanes) as usize).ok_or("a constant with too little data")?.to_vec()),
                        DenseData::Ints(v) => DenseData::Ints(v.get(first as usize..(first + lanes) as usize).ok_or("a constant with too little data")?.to_vec()),
                        DenseData::Packed { kind, bits, blob, .. } => {
                            let width = (*bits as usize).div_ceil(8);
                            let bytes = self.ctx.get_blob(*blob).ok_or("a constant whose data is missing")?;
                            let part = bytes.get(first as usize * width..(first + lanes) as usize * width).ok_or("a constant with too little data")?.to_vec();
                            DenseData::Packed { kind: *kind, bits: *bits, count: u64::from(lanes), blob: self.ctx.intern_blob(part) }
                        }
                    };
                    let attr = self.ctx.intern_attr(AttrValue::Dense { ty, data, span });
                    let c = editor.create_op_before(self.ctx, op, "arith.constant", &[], &[ty], &[("value", attr)]);
                    made.push(editor.module().op(c).results[0].0);
                }
                self.parts.insert(results[0], made);
                return Ok(true);
            }
            "vector.splat" | "vector.broadcast" => {
                let (elem, n) = vector_of(self.ctx, ty_of(editor, results[0])).ok_or("a splat that is not of a vector")?;
                let attrs = attrs_of(editor.module(), self.ctx, op);
                let attrs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let mut made = Vec::new();
                for (_, lanes) in pieces(n, self.max) {
                    let s = editor.create_op_before(self.ctx, op, name, &[operands[0]], &[narrow(self.ctx, elem, lanes)], &attrs);
                    made.push(editor.module().op(s).results[0].0);
                }
                self.parts.insert(results[0], made);
                return Ok(true);
            }
            _ => {}
        }
        self.lane_wise(editor, op, name)?;
        Ok(true)
    }

    /// `ptr` moved on by `first` elements of `elem` (itself when 0).
    fn moved(&self, editor: &mut Editor<'_>, before: OpId, ptr: ValueId, elem: TypeId, first: u32) -> ValueId {
        if first == 0 {
            return ptr;
        }
        let count = self.index_constant(editor, before, i128::from(first));
        let ptr_ty = editor.module().value(ptr).ty;
        let made = editor.create_op_before(self.ctx, before, "llvm.getelementptr", &[ptr, count], &[ptr_ty], &crate::parser::dialects::llvm::build::gep_attrs(self.ctx, editor.module(), elem));
        editor.module().op(made).results[0].0
    }
}

impl Pass for LegalizeGpuVectorsPass {
    fn name(&self) -> &'static str {
        "legalize-gpu-vectors"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let max = self.max_lanes.max(1);
        let (module, ctx) = (cx.module(), cx.ctx_shared());
        let launches: Vec<OpId> = ops_under(module, target).into_iter().filter(|&op| name_of(module, op) == "gpu.launch").collect();
        // everything is looked at before anything is changed: a kernel that cannot be split is left as it is
        let mut failed = false;
        let mut work: Vec<(OpId, Vec<OpId>)> = Vec::new();
        for &launch in &launches {
            let Some(&region) = module.op(launch).regions.first() else { continue };
            let mut ops = Vec::new();
            ordered(module, region, &mut ops);
            for &op in &ops {
                if let Some((lanes, why)) = unsupported(module, ctx, op, max) {
                    cx.diagnostics().error_at(op, NoVectorSplit::diag(name_of(module, op), lanes, &why));
                    failed = true;
                }
            }
            // a wide vector made outside the kernel and read in it
            for &op in &ops {
                for u in &module.op(op).operands {
                    if too_wide(ctx, module.value(u.value).ty, max) && !defined_in(module, u.value, launch) {
                        cx.diagnostics().error_at(op, NoVectorSplit::diag(name_of(module, op), 0, "the vector is made outside the kernel"));
                        failed = true;
                    }
                }
            }
            work.push((launch, ops));
        }
        if failed {
            return Err(PassFailure);
        }
        let mut editor = cx.edit()?;
        let mut split = Split { ctx, max, parts: HashMap::new() };
        let mut count = 0u64;
        for (launch, ops) in work {
            let Some(&region) = editor.module().op(launch).regions.first() else { continue };
            // the arguments of the blocks of the kernel: the wide ones get a block argument for each piece
            let mut wide_args: Vec<(BlockId, Vec<usize>, Vec<(OpId, usize)>)> = Vec::new();
            let blocks: Vec<BlockId> = editor.module().region(region).blocks.to_vec();
            for &block in &blocks {
                let block_args: Vec<ValueId> = editor.module().block(block).args.to_vec();
                let mut indices = Vec::new();
                for (i, arg) in block_args.into_iter().enumerate() {
                    let ty = editor.module().value(arg).ty;
                    let Some((elem, n)) = vector_of(ctx, ty).filter(|(_, n)| *n > max) else { continue };
                    let new: Vec<ValueId> = pieces(n, max).into_iter().map(|(_, lanes)| editor.add_block_arg(block, narrow(ctx, elem, lanes))).collect();
                    split.parts.insert(arg, new);
                    indices.push(i);
                }
                if indices.is_empty() {
                    continue;
                }
                let mut branches = Vec::new();
                for &b in &blocks {
                    let tail = editor.module().block_tail(b);
                    if !tail.is_valid() {
                        continue;
                    }
                    for (k, succ) in editor.module().op(tail).successors.iter().enumerate() {
                        if succ.block == block {
                            branches.push((tail, k));
                        }
                    }
                }
                wide_args.push((block, indices, branches));
            }
            let mut erase: Vec<OpId> = Vec::new();
            for op in ops {
                if split.rewrite(&mut editor, op).map_err(|_| PassFailure)? {
                    erase.push(op);
                    count += 1;
                }
            }
            // each branch into such a block passes what it passed for the arguments that stay, then the pieces of the wide ones: the block's arguments
            // are the ones that stay, then the pieces, in that order
            for (block, indices, branches) in &wide_args {
                let args: Vec<ValueId> = editor.module().block(*block).args.to_vec();
                for &(branch, succ) in branches {
                    let old: Vec<ValueId> = editor.module().op(branch).successors[succ].args.iter().map(|u| u.value).collect();
                    let mut new: Vec<ValueId> = old.iter().enumerate().filter(|(i, _)| !indices.contains(i)).map(|(_, v)| *v).collect();
                    for &i in indices {
                        let incoming = old[i];
                        let from = if incoming == args[i] { split.parts[&args[i]].clone() } else { split.parts.get(&incoming).cloned().ok_or(PassFailure)? };
                        new.extend(from);
                    }
                    editor.retarget_successor(branch, succ, *block, &new);
                }
            }
            // the ops that were wide go, those that read them first, and then the arguments (nothing passes them any more)
            for op in erase.into_iter().rev() {
                editor.erase_op(op);
            }
            for (block, indices, _) in wide_args {
                for &i in indices.iter().rev() {
                    editor.remove_block_arg(block, i, &[]);
                }
            }
        }
        cx.stat("split", count);
        Ok(())
    }
}

/// Whether `v` is made inside the launch `launch`: by an op in its body, or as a block argument of it.
fn defined_in(module: &Module, v: ValueId, launch: OpId) -> bool {
    let mut op = match module.value(v).def {
        ValueDef::OpResult { op } => op,
        ValueDef::BlockArg { block, .. } => {
            let owner = module.region(module.block(block).parent).parent;
            if owner == launch {
                return true;
            }
            owner
        }
        _ => return false,
    };
    loop {
        let block = module.op(op).parent;
        if !block.is_valid() {
            return false;
        }
        let owner = module.region(module.block(block).parent).parent;
        if !owner.is_valid() {
            return false;
        }
        if owner == launch {
            return true;
        }
        op = owner;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::pass::{PassManager, PassRegistry, Pipeline},
        parser::passes::register_standard,
        testing::convert::run,
        vm::{Value, Vm},
    };

    /// The text of `src` after `passes`, or the diagnostics when a pass fails.
    fn after(src: &str, passes: &str) -> Result<String, String> {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        if !ok {
            return Err(capture.take());
        }
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        Ok(text)
    }

    /// 8 lanes through a load, a multiply, a store and a sum: thread 0 of one block, 8 floats in `%buf`.
    const KERNEL: &str = "
func.func @run() -> f32 {
  %bytes = arith.constant 128 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  %one = arith.constant 1 : index
  %zero = arith.constant 0 : index
  %c = arith.constant 2.0 : f32
  %v0 = vector.splat %c : vector<8xf32>
  llvm.store %v0, %buf : vector<8xf32>, !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %v = llvm.load %buf : !llvm.ptr -> vector<8xf32>
    %w = arith.mulf %v, %v : vector<8xf32>
    %s = vector.reduction add, %w : vector<8xf32> into f32
    %e = vector.extractelement %w[%three] : vector<8xf32>
    %t = arith.addf %s, %e : f32
    llvm.store %w, %buf : vector<8xf32>, !llvm.ptr
    %out = llvm.getelementptr %buf[%eight] : (!llvm.ptr, index) -> !llvm.ptr, f32
    llvm.store %t, %out : f32, !llvm.ptr
  }
  %at = arith.constant 8 : index
  %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, index) -> !llvm.ptr, f32
  %r = llvm.load %p : !llvm.ptr -> f32
  func.return %r : f32
}";

    fn kernel() -> String {
        KERNEL.replace("  %v0 = vector.splat", "  %three = arith.constant 3 : index\n  %eight = arith.constant 8 : index\n  %v0 = vector.splat")
    }

    #[test]
    fn a_wide_vector_in_a_kernel_becomes_pieces() {
        let text = after(&kernel(), "legalize-gpu-vectors").unwrap();
        let launch = &text[text.find("gpu.launch").unwrap()..];
        let body = &launch[..launch.find("\n  }").unwrap()];
        assert!(!body.contains("vector<8xf32>"), "{text}");
        assert_eq!(body.matches("llvm.load").count(), 2, "{text}");
        assert_eq!(body.matches("arith.mulf").count(), 2, "{text}");
        assert_eq!(body.matches("vector.reduction").count(), 2, "{text}");
        // outside the kernel the vector stays whole
        assert!(text.contains("vector.splat"), "{text}");
    }

    #[test]
    fn the_pieces_compute_what_the_vector_did() {
        let whole = Vm::new();
        whole.add_source(&kernel()).unwrap();
        let expected = whole.call("run", &[]).unwrap();
        // 8 lanes of 4.0: the sum is 32, lane 3 is 4: 36
        assert_eq!(expected, Value::Float(36.0));
        let legal = after(&kernel(), "legalize-gpu-vectors").unwrap();
        let split = Vm::new();
        split.add_source(&legal).unwrap();
        assert_eq!(split.call("run", &[]).unwrap(), expected);
    }

    #[test]
    fn a_vector_carried_around_a_loop_is_carried_in_pieces() {
        let src = "
func.func @run() -> f32 {
  %one = arith.constant 1 : index
  %three = arith.constant 3 : index
  %zero = arith.constant 0 : index
  %bytes = arith.constant 64 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %half = arith.constant 0.5 : f32
    %start = vector.splat %half : vector<6xf32>
    cf.br ^head(%zero, %start : index, vector<6xf32>)
  ^head(%i: index, %acc: vector<6xf32>):
    %go = arith.cmpi ult, %i, %three : index
    cf.cond_br %go, ^body, ^done
  ^body:
    %next = arith.addf %acc, %acc : vector<6xf32>
    %i1 = arith.addi %i, %one : index
    cf.br ^head(%i1, %next : index, vector<6xf32>)
  ^done:
    %sum = vector.reduction add, %acc : vector<6xf32> into f32
    llvm.store %sum, %buf : f32, !llvm.ptr
  }
  %r = llvm.load %buf : !llvm.ptr -> f32
  func.return %r : f32
}";
        let whole = Vm::new();
        whole.add_source(src).unwrap();
        // 0.5 doubled 3 times is 4, six lanes: 24
        assert_eq!(whole.call("run", &[]).unwrap(), Value::Float(24.0));
        let legal = after(src, "legalize-gpu-vectors").unwrap();
        assert!(!legal.contains("vector<6xf32>"), "{legal}");
        // 6 lanes are pieces of 4 and 2
        assert!(legal.contains("vector<4xf32>") && legal.contains("vector<2xf32>"), "{legal}");
        let split = Vm::new();
        split.add_source(&legal).unwrap();
        assert_eq!(split.call("run", &[]).unwrap(), Value::Float(24.0));
    }

    #[test]
    fn what_cannot_be_split_is_an_error_and_nothing_changes() {
        let src = "
func.func @run() {
  %one = arith.constant 1 : index
  %bytes = arith.constant 64 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %x = arith.constant 1.0 : f32
    %v = vector.splat %x : vector<8xf32>
    %w = vector.transpose %v, [0] : vector<8xf32> to vector<8xf32>
    llvm.store %w, %buf : vector<8xf32>, !llvm.ptr
  }
  func.return
}";
        let error = after(src, "legalize-gpu-vectors").unwrap_err();
        assert!(error.contains("E201"), "{error}");
    }

    #[test]
    fn vectors_that_are_narrow_enough_are_left_alone() {
        let src = KERNEL.replace("8xf32", "4xf32").replace("%v0 = vector.splat", "%three = arith.constant 3 : index\n  %eight = arith.constant 4 : index\n  %v0 = vector.splat");
        let before = {
            let c = run(&src);
            let mut t = String::new();
            crate::parser::ir::dumper::Writer::new(&mut t).write_module(&c.ctx, &c.module).unwrap();
            t
        };
        assert_eq!(after(&src, "legalize-gpu-vectors").unwrap(), before);
    }

    #[test]
    fn a_wide_constant_is_cut_with_its_data() {
        let src = "
func.func @run() -> f32 {
  %one = arith.constant 1 : index
  %bytes = arith.constant 64 : index
  %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr
  gpu.launch blocks(%one, %one, %one) threads(%one, %one, %one) buffers(%buf[%bytes]) {
    %k = arith.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : vector<6xf32>
    %s = vector.reduction add, %k : vector<6xf32> into f32
    llvm.store %s, %buf : f32, !llvm.ptr
  }
  %r = llvm.load %buf : !llvm.ptr -> f32
  func.return %r : f32
}";
        let whole = Vm::new();
        whole.add_source(src).unwrap();
        assert_eq!(whole.call("run", &[]).unwrap(), Value::Float(21.0));
        let legal = after(src, "legalize-gpu-vectors").unwrap();
        assert!(!legal.contains("vector<6xf32>") && legal.contains("vector<4xf32>") && legal.contains("vector<2xf32>"), "{legal}");
        let split = Vm::new();
        split.add_source(&legal).unwrap();
        assert_eq!(split.call("run", &[]).unwrap(), Value::Float(21.0));
    }
}
