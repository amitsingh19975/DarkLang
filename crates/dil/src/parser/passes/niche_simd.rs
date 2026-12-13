//! Niche-Aware SIMD Vectorization (`niche-simd`): branchless sentinel-masked SIMD vectorization
//! for loops over niche-encoded optional/enum arrays and slices (`Option(NonZero(u32/i32/i64))`,
//! `Option(bool)`, `Option(u32 within 1..=N)`, `Option(Ptr(T))`, etc.).
//!
//! Neither LLVM nor MLIR understands Dark's type niches during auto-vectorization; scalar
//! `match xs[i] { .some(v) => ..., .none => ... }` loops contain per-iteration branches against
//! the niche sentinel (`0` for `NonZero`/`Ptr`, `2` for `Option(bool)`, etc.).
//!
//! This pass recognizes unit-step `scf.for` loops over contiguous `memref` or `!llvm.ptr` buffers
//! that load an element `%v`, compare `%v` against a loop-invariant niche sentinel (`ne` / `eq`),
//! and execute either:
//! 1. **Masked Reduction** (sum/count/product/min/max/or/xor over `.some` lanes, optionally with
//!    elementwise arithmetic & integer widening on `%v`), or
//! 2. **Masked Elementwise Map / In-Place Transform** (storing `f(%v)` on `.some` and preserving
//!    the sentinel on `.none`).
//!
//! It lowers the loop into a branchless SIMD main loop (`vector.load`/`llvm.load` ->
//! `arith.cmpi ne %vec, %sentinel_vec` -> vectorized ops -> `arith.select %mask, ...` ->
//! `vector.reduction` / `vector.store`) plus a scalar tail loop for the remaining `len % W` items.

use ahash::{AHashMap, AHashSet};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        layout::{Rules, layout_for},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::{FloatKind, Type, VecDim},
        value::ValueDef,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
};

#[derive(Clone, Copy, Default)]
pub struct NicheSimdPass;

impl Pass for NicheSimdPass {
    fn name(&self) -> &'static str {
        "niche-simd"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let funcs: Vec<OpId> = {
            let m = cx.module();
            let Some(&reg) = m.op(target).regions.first() else {
                return Ok(());
            };
            let Some(&blk) = m.region(reg).blocks.first() else {
                return Ok(());
            };
            m.block_ops(blk)
                .filter(|&o| m.get_string(m.op(o).name) == "func.func" && !m.op(o).regions.is_empty())
                .collect()
        };

        let mut ed = cx.edit()?;
        let mut vectorized = 0u64;
        for func in funcs {
            vectorized += vectorize_niche_loops_in_func(&mut ed, ctx, func);
        }
        drop(ed);
        cx.stat("niche_simd_loops", vectorized);
        Ok(())
    }
}

// ============================================================================
// Pattern Classification
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadSource {
    Memref { buf: ValueId },
    LlvmPtr { base: ValueId, elem_ty: TypeId, iv_is_i64: bool },
}

impl LoadSource {
    fn root_val(self) -> ValueId {
        match self {
            Self::Memref { buf } => buf,
            Self::LlvmPtr { base, .. } => base,
        }
    }
}

/// Walks transparent casts/views to find the underlying allocation or function parameter.
fn underlying_object(module: &Module, mut v: ValueId) -> ValueId {
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else {
            return v;
        };
        let d = module.op(op);
        match (module.get_string(d.name), d.operands.first()) {
            ("memref.cast" | "memref.subview" | "memref.as_ptr" | "memref.from_ptr" | "llvm.getelementptr", Some(u)) => {
                v = u.value;
            }
            _ => return v,
        }
    }
}

fn is_fresh_alloc(module: &Module, v: ValueId) -> bool {
    use crate::parser::ir::dialect::op_id::{LlvmOp, MemrefOp};
    let ValueDef::OpResult { op } = module.value(v).def else {
        return false;
    };
    matches!(
        module.op(op).op_id,
        MemrefOp::ALLOC | MemrefOp::ALLOCA | LlvmOp::ALLOCA
    )
}

fn param_has_noalias_attr(ctx: &Context, module: &Module, v: ValueId) -> bool {
    let ValueDef::BlockArg { block, index } = module.value(v).def else {
        return false;
    };
    let reg = module.block(block).parent;
    if !reg.is_valid() {
        return false;
    }
    let func = module.region(reg).parent;
    if !func.is_valid() || module.op(func).op_id != crate::parser::ir::dialect::op_id::FuncOp::FUNC {
        return false;
    }
    let key = module.attr_key("arg_attrs");
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
        return false;
    };
    let Some((_, aid)) = items.iter().find(|(k, _)| *k == key) else {
        return false;
    };
    let Some(AttrValue::List(list, _)) = ctx.get_attr(*aid) else {
        return false;
    };
    let Some(AttrValue::Dict(param_attrs, _)) = list.get(index as usize) else {
        return false;
    };
    param_attrs.iter().any(|&(k, _)| {
        matches!(
            module.get_string(k),
            "noalias" | "own" | "mut" | "out"
        )
    })
}

/// True when `source` and `dest` are provably non-overlapping buffers (so out-of-place SIMD
/// vectorization cannot violate a loop-carried RAW dependence like `dst == src + 1`).
fn buffers_provably_disjoint(
    ctx: &Context,
    module: &Module,
    source: LoadSource,
    dest: LoadSource,
) -> bool {
    let a = underlying_object(module, source.root_val());
    let b = underlying_object(module, dest.root_val());
    if a == b {
        return false;
    }
    if is_fresh_alloc(module, a) || is_fresh_alloc(module, b) {
        return true;
    }
    param_has_noalias_attr(ctx, module, a) || param_has_noalias_attr(ctx, module, b)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReduceKind {
    AddI,
    MulI,
    OrI,
    XorI,
    MinSI,
    MaxSI,
    MinUI,
    MaxUI,
    AddF,
    MulF,
}

impl ReduceKind {
    fn from_op(name: &str) -> Option<Self> {
        match name {
            "arith.addi" => Some(Self::AddI),
            "arith.muli" => Some(Self::MulI),
            "arith.ori" => Some(Self::OrI),
            "arith.xori" => Some(Self::XorI),
            "arith.minsi" => Some(Self::MinSI),
            "arith.maxsi" => Some(Self::MaxSI),
            "arith.minui" => Some(Self::MinUI),
            "arith.maxui" => Some(Self::MaxUI),
            "arith.addf" => Some(Self::AddF),
            "arith.mulf" => Some(Self::MulF),
            _ => None,
        }
    }

    fn op_name(self) -> &'static str {
        match self {
            Self::AddI => "arith.addi",
            Self::MulI => "arith.muli",
            Self::OrI => "arith.ori",
            Self::XorI => "arith.xori",
            Self::MinSI => "arith.minsi",
            Self::MaxSI => "arith.maxsi",
            Self::MinUI => "arith.minui",
            Self::MaxUI => "arith.maxui",
            Self::AddF => "arith.addf",
            Self::MulF => "arith.mulf",
        }
    }

    fn vec_kind(self) -> &'static str {
        match self {
            Self::AddI | Self::AddF => "add",
            Self::MulI | Self::MulF => "mul",
            Self::OrI => "or",
            Self::XorI => "xor",
            Self::MinSI => "minsi",
            Self::MaxSI => "maxsi",
            Self::MinUI => "minui",
            Self::MaxUI => "maxui",
        }
    }

    fn neutral_int(self, bits: u32) -> Option<i128> {
        let bits = bits.min(64);
        match self {
            Self::AddI | Self::OrI | Self::XorI => Some(0),
            Self::MulI => Some(1),
            Self::MinSI => Some((1i128 << (bits - 1)) - 1),
            Self::MaxSI => Some(-(1i128 << (bits - 1))),
            Self::MinUI => Some((1i128 << bits) - 1),
            Self::MaxUI => Some(0),
            Self::AddF | Self::MulF => None,
        }
    }

    fn neutral_float(self) -> Option<f64> {
        match self {
            Self::AddF => Some(0.0),
            Self::MulF => Some(1.0),
            _ => None,
        }
    }
}

struct AccSpec {
    init: ValueId,
    acc_ty: TypeId,
    reduce: ReduceKind,
    contrib_val: ValueId,
}

enum NicheLoopPlan {
    Reduction {
        for_op: OpId,
        lb: ValueId,
        ub: ValueId,
        accs: Vec<AccSpec>,
        elem_ty: TypeId,
        width: u32,
        source: LoadSource,
        loaded_val: ValueId,
        sentinel: Option<ValueId>,
        is_float_cmp: bool,
        /// `arith.cmpi` / `arith.cmpf` predicate selecting `.some` lanes
        /// (supports integer `ne`/`eq`/range niches AND float `oeq`/`ord`/`uno`/`une`/ordered niches).
        active_pred: &'static str,
        /// Pure elementwise ops computing `contrib_val`s from `loaded_val` and loop-invariant values.
        pure_ops: Vec<OpId>,
    },
    Map {
        for_op: OpId,
        lb: ValueId,
        ub: ValueId,
        elem_ty: TypeId,
        width: u32,
        source: LoadSource,
        dest: LoadSource,
        loaded_val: ValueId,
        sentinel: Option<ValueId>,
        is_float_cmp: bool,
        active_pred: &'static str,
        /// Value written on `.none`: `Some(v)` if explicit store (e.g. sentinel), `None` if in-place keep `%v`.
        none_val: Option<ValueId>,
        pure_ops: Vec<OpId>,
        mapped_val: ValueId,
    },
}

fn canonical_cmp_pred(pred: &str) -> Option<&'static str> {
    match pred {
        "ne" => Some("ne"),
        "eq" => Some("eq"),
        "ult" => Some("ult"),
        "ule" => Some("ule"),
        "ugt" => Some("ugt"),
        "uge" => Some("uge"),
        "slt" => Some("slt"),
        "sle" => Some("sle"),
        "sgt" => Some("sgt"),
        "sge" => Some("sge"),
        _ => None,
    }
}

fn canonical_cmpf_pred(pred: &str) -> Option<&'static str> {
    match pred {
        "oeq" => Some("oeq"),
        "une" => Some("une"),
        "ord" => Some("ord"),
        "uno" => Some("uno"),
        "olt" => Some("olt"),
        "ole" => Some("ole"),
        "ogt" => Some("ogt"),
        "oge" => Some("oge"),
        "ueq" => Some("ueq"),
        "one" => Some("one"),
        "ult" => Some("ult"),
        "ule" => Some("ule"),
        "ugt" => Some("ugt"),
        "uge" => Some("uge"),
        _ => None,
    }
}

fn swap_cmp_pred(pred: &'static str) -> &'static str {
    match pred {
        "ne" => "ne",
        "eq" => "eq",
        "ult" => "ugt",
        "ule" => "uge",
        "ugt" => "ult",
        "uge" => "ule",
        "slt" => "sgt",
        "sle" => "sge",
        "sgt" => "slt",
        "sge" => "sle",
        "olt" => "ogt",
        "ole" => "oge",
        "ogt" => "olt",
        "oge" => "ole",
        other => other,
    }
}

fn invert_cmp_pred(pred: &'static str) -> &'static str {
    match pred {
        "ne" => "eq",
        "eq" => "ne",
        "ult" => "uge",
        "ule" => "ugt",
        "ugt" => "ule",
        "uge" => "ult",
        "slt" => "sge",
        "sle" => "sgt",
        "sgt" => "sle",
        "sge" => "slt",
        "oeq" => "une",
        "une" => "oeq",
        "ord" => "uno",
        "uno" => "ord",
        "olt" => "uge",
        "ole" => "ugt",
        "ogt" => "ule",
        "oge" => "ult",
        "ueq" => "one",
        "one" => "ueq",
        other => other,
    }
}

// ============================================================================
// IR Queries
// ============================================================================

fn dict_str<'m>(ctx: &Context, module: &'m Module, op: OpId, key: &str) -> Option<&'m str> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    match ctx.get_attr(*v)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        AttrValue::Id(id, _) => Some(module.get_ident(*id)),
        _ => None,
    }
}

fn const_i64(ctx: &Context, module: &Module, v: ValueId) -> Option<i64> {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "arith.constant" {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let vk = module.attr_key("value");
    let (_, av) = items.iter().find(|(k, _)| *k == vk)?;
    match ctx.get_attr(*av)? {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        },
        _ => None,
    }
}

fn is_defined_inside(module: &Module, v: ValueId, ancestor: OpId) -> bool {
    let mut blk = match module.value(v).def {
        ValueDef::OpResult { op } => module.op(op).parent,
        ValueDef::BlockArg { block, .. } => block,
        _ => return false,
    };
    while blk.is_valid() {
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            break;
        }
        let owner = module.region(reg).parent;
        if owner == ancestor {
            return true;
        }
        if !owner.is_valid() {
            break;
        }
        blk = module.op(owner).parent;
    }
    false
}

fn preferred_width(ctx: &Context, module: &Module, ty: TypeId) -> Option<u32> {
    use dark_lang_features::simd::VecExt;
    let target_bits = match module.target.vec_ext {
        VecExt::Avx512F | VecExt::Avx512Bw => 512,
        VecExt::Simd128 | VecExt::None => 128,
        _ => 256,
    };
    let elem_bits = match ctx.get_type(ty.base())? {
        Type::Integer(bits @ (8 | 16 | 32 | 64)) => *bits,
        Type::Float(FloatKind::F32) => 32,
        Type::Float(FloatKind::F64) => 64,
        _ => return None,
    };
    let mut w = (target_bits / elem_bits).max(2);
    if elem_bits <= 16 && target_bits <= 256 {
        w = w.min(128 / elem_bits);
    }
    Some(w)
}

fn is_vectorizable_elem_op(name: &str) -> bool {
    matches!(
        name,
        "arith.addi"
            | "arith.subi"
            | "arith.muli"
            | "arith.andi"
            | "arith.ori"
            | "arith.xori"
            | "arith.shli"
            | "arith.shrui"
            | "arith.shrsi"
            | "arith.minsi"
            | "arith.maxsi"
            | "arith.minui"
            | "arith.maxui"
            | "arith.addf"
            | "arith.subf"
            | "arith.mulf"
            | "arith.divf"
            | "arith.extui"
            | "arith.extsi"
            | "arith.trunci"
            | "arith.select"
            | "arith.cmpi"
            | "arith.constant"
    )
}

/// Checks if `op` loads `elem_ty` at `[iv]` from a 1D memref or a linear `!llvm.ptr` GEP.
fn match_unit_stride_load(
    ctx: &Context,
    module: &Module,
    op: OpId,
    for_op: OpId,
    iv: ValueId,
    iv_i64: Option<ValueId>,
) -> Option<(LoadSource, ValueId, TypeId)> {
    let d = module.op(op);
    let name = module.get_string(d.name);
    if name == "memref.load" && d.operands.len() == 2 && d.results.len() == 1 {
        let buf = d.operands[0].value;
        let idx = d.operands[1].value;
        if idx != iv || is_defined_inside(module, buf, for_op) {
            return None;
        }
        let Type::Memref { elem, dims, .. } = ctx.get_type(module.value(buf).ty.base())? else {
            return None;
        };
        if dims.len() != 1 {
            return None;
        }
        return Some((LoadSource::Memref { buf }, d.results[0].0, *elem));
    }
    if name == "llvm.load" && d.operands.len() == 1 && d.results.len() == 1 {
        let ptr = d.operands[0].value;
        let res = d.results[0].0;
        let res_ty = module.value(res).ty;
        let ValueDef::OpResult { op: gep_op } = module.value(ptr).def else {
            return None;
        };
        let gd = module.op(gep_op);
        if module.get_string(gd.name) != "llvm.getelementptr" || gd.operands.len() != 2 {
            return None;
        }
        let base = gd.operands[0].value;
        let idx = gd.operands[1].value;
        if is_defined_inside(module, base, for_op) {
            return None;
        }
        let iv_is_i64 = if idx == iv {
            false
        } else if Some(idx) == iv_i64 {
            true
        } else {
            return None;
        };
        // Check `elem_type` matches `res_ty` and single dynamic index `[?]`!
        let AttrValue::Dict(items, _) = ctx.get_attr(gd.attrs)? else {
            return None;
        };
        let ek = module.attr_key("elem_type");
        let (_, eattr) = items.iter().find(|(k, _)| *k == ek)?;
        let AttrValue::Type(gep_elem, _) = ctx.get_attr(*eattr)? else {
            return None;
        };
        if *gep_elem != res_ty {
            return None;
        }
        return Some((
            LoadSource::LlvmPtr { base, elem_ty: res_ty, iv_is_i64 },
            res,
            res_ty,
        ));
    }
    None
}

/// Checks if `op` stores `val` at `[iv]` to a 1D memref or a linear `!llvm.ptr` GEP.
fn match_unit_stride_store(
    ctx: &Context,
    module: &Module,
    op: OpId,
    for_op: OpId,
    iv: ValueId,
    iv_i64: Option<ValueId>,
    elem_ty: TypeId,
) -> Option<(LoadSource, ValueId)> {
    let d = module.op(op);
    let name = module.get_string(d.name);
    if name == "memref.store" && d.operands.len() == 3 {
        let val = d.operands[0].value;
        let buf = d.operands[1].value;
        let idx = d.operands[2].value;
        if idx != iv || is_defined_inside(module, buf, for_op) || module.value(val).ty != elem_ty {
            return None;
        }
        let Type::Memref { dims, .. } = ctx.get_type(module.value(buf).ty.base())? else {
            return None;
        };
        if dims.len() != 1 {
            return None;
        }
        return Some((LoadSource::Memref { buf }, val));
    }
    if name == "llvm.store" && d.operands.len() == 2 {
        let val = d.operands[0].value;
        let ptr = d.operands[1].value;
        if module.value(val).ty != elem_ty {
            return None;
        }
        let ValueDef::OpResult { op: gep_op } = module.value(ptr).def else {
            return None;
        };
        let gd = module.op(gep_op);
        if module.get_string(gd.name) != "llvm.getelementptr" || gd.operands.len() != 2 {
            return None;
        }
        let base = gd.operands[0].value;
        let idx = gd.operands[1].value;
        if is_defined_inside(module, base, for_op) {
            return None;
        }
        let iv_is_i64 = if idx == iv {
            false
        } else if Some(idx) == iv_i64 {
            true
        } else {
            return None;
        };
        let AttrValue::Dict(items, _) = ctx.get_attr(gd.attrs)? else {
            return None;
        };
        let ek = module.attr_key("elem_type");
        let (_, eattr) = items.iter().find(|(k, _)| *k == ek)?;
        let AttrValue::Type(gep_elem, _) = ctx.get_attr(*eattr)? else {
            return None;
        };
        if *gep_elem != elem_ty {
            return None;
        }
        return Some((LoadSource::LlvmPtr { base, elem_ty, iv_is_i64 }, val));
    }
    None
}

/// Checks that every op in `ops` is pure and vectorizable, and only depends on `loaded_val`,
/// previously computed values in `ops`, or loop-invariant values (never any `acc_arg` or `iv`).
fn validate_pure_lane_ops(
    ctx: &Context,
    module: &Module,
    ops: &[OpId],
    for_op: OpId,
    loaded_val: ValueId,
    forbidden: &[ValueId],
) -> bool {
    let mut allowed: AHashSet<ValueId> = AHashSet::new();
    allowed.insert(loaded_val);
    for &op in ops {
        let d = module.op(op);
        if !d.regions.is_empty() || d.results.len() != 1 {
            return false;
        }
        let name = module.get_string(d.name);
        if !is_vectorizable_elem_op(name) {
            return false;
        }
        let res_ty = module.value(d.results[0].0).ty;
        if !matches!(
            ctx.get_type(res_ty.base()),
            Some(Type::Integer(_) | Type::Float(FloatKind::F32 | FloatKind::F64))
        ) {
            return false;
        }
        for u in &d.operands {
            if forbidden.contains(&u.value) {
                return false;
            }
            if !allowed.contains(&u.value) && is_defined_inside(module, u.value, for_op) {
                return false;
            }
        }
        allowed.insert(d.results[0].0);
    }
    true
}

/// Extracts the true-branch and false-branch op lists and yielded values from either:
/// - an `scf.execute_region` whose entry block ends in `cf.cond_br %cond, ^b0, ^b1` where
///   `^b0` and `^b1` each end in `scf.yield`, OR
/// - a multi-block `scf.for` body whose entry block ends in `cf.cond_br %cond, ^b0, ^b1` where
///   `^b0` and `^b1` each end in `scf.yield` or `cf.br ^merge(...)` -> `scf.yield`.
fn extract_cond_branches(
    module: &Module,
    cond_br_op: OpId,
    cond: ValueId,
) -> Option<(Vec<OpId>, Vec<ValueId>, Vec<OpId>, Vec<ValueId>)> {
    let cd = module.op(cond_br_op);
    if module.get_string(cd.name) != "cf.cond_br"
        || cd.operands.first().map(|u| u.value) != Some(cond)
        || cd.successors.len() != 2
    {
        return None;
    }
    let b0 = cd.successors[0].block;
    let b1 = cd.successors[1].block;
    if b0 == b1 {
        return None;
    }
    let extract_arm = |blk: BlockId| -> Option<(Vec<OpId>, Vec<ValueId>)> {
        let mut ops: Vec<OpId> = module.block_ops(blk).collect();
        let term = ops.pop()?;
        let td = module.op(term);
        use crate::parser::ir::dialect::op_id::{CfOp, ScfOp};
        if td.op_id == ScfOp::YIELD {
            Some((ops, td.operands.iter().map(|u| u.value).collect()))
        } else if td.op_id == CfOp::BR && td.successors.len() == 1 {
            let merge = td.successors[0].block;
            let mops: Vec<OpId> = module.block_ops(merge).collect();
            if mops.len() == 1 && module.op(mops[0]).op_id == ScfOp::YIELD {
                let vals = td.successors[0].args.iter().map(|u| u.value).collect();
                Some((ops, vals))
            } else {
                None
            }
        } else {
            None
        }
    };
    let (a0, y0) = extract_arm(b0)?;
    let (a1, y1) = extract_arm(b1)?;
    Some((a0, y0, a1, y1))
}

/// Attempts to recognize an `scf.for` loop as a niche-sentinel masked reduction or map.
/// Supports both:
/// - `scf.for` containing a `scf.execute_region` with `cf.cond_br %is_some, ^some, ^none`, AND
/// - `scf.for` whose own body region branches via `cf.cond_br %is_some, ^some, ^none`.
fn analyze_niche_loop(ctx: &Context, module: &Module, for_op: OpId) -> Option<NicheLoopPlan> {
    let d = module.op(for_op);
    if d.op_id != crate::parser::ir::dialect::op_id::ScfOp::FOR
        || d.regions.len() != 1
        || d.operands.len() < 3
    {
        return None;
    }
    let lb = d.operands[0].value;
    let ub = d.operands[1].value;
    let step = d.operands[2].value;
    if const_i64(ctx, module, step) != Some(1) {
        return None;
    }
    let reg = d.regions[0];
    let blocks = &module.region(reg).blocks;
    if blocks.is_empty() {
        return None;
    }
    let body = blocks[0];
    let body_args = &module.block(body).args;
    let iv = *body_args.first()?;

    let bops: Vec<OpId> = module.block_ops(body).collect();
    if bops.len() < 3 {
        return None;
    }
    let last_op = *bops.last()?;
    let last_name = module.get_string(module.op(last_op).name);

    // Track optional `arith.index_cast %iv : index to i64` for `!llvm.ptr` GEP indexing.
    let mut iv_i64: Option<ValueId> = None;
    let mut load_info: Option<(OpId, LoadSource, ValueId, TypeId)> = None;
    let mut cmp_info: Option<(OpId, ValueId, Option<ValueId>, bool, &'static str)> = None; // (op, cond, sentinel, is_float, pred)
    let mut exec_reg_op: Option<OpId> = None;

    for &op in &bops[..bops.len() - 1] {
        let od = module.op(op);
        let name = module.get_string(od.name);
        if matches!(name, "arith.index_cast" | "arith.index_castui")
            && od.operands.len() == 1
            && od.operands[0].value == iv
            && od.results.len() == 1
        {
            iv_i64 = Some(od.results[0].0);
            continue;
        }
        if name == "llvm.getelementptr" || name == "arith.constant" {
            continue;
        }
        if load_info.is_none()
            && let Some((src, lv, ety)) = match_unit_stride_load(ctx, module, op, for_op, iv, iv_i64)
        {
            load_info = Some((op, src, lv, ety));
            continue;
        }
        if let Some((_, _, lv, _)) = load_info
            && cmp_info.is_none()
            && name == "arith.cmpi"
            && od.operands.len() == 2
            && od.results.len() == 1
        {
            let pred = dict_str(ctx, module, op, "predicate").and_then(canonical_cmp_pred);
            if let Some(pred) = pred {
                let a = od.operands[0].value;
                let b = od.operands[1].value;
                let matched = if a == lv && (!is_defined_inside(module, b, for_op) || const_i64(ctx, module, b).is_some()) {
                    Some((b, pred))
                } else if b == lv && (!is_defined_inside(module, a, for_op) || const_i64(ctx, module, a).is_some()) {
                    Some((a, swap_cmp_pred(pred)))
                } else {
                    None
                };
                if let Some((sent, norm_pred)) = matched {
                    cmp_info = Some((op, od.results[0].0, Some(sent), false, norm_pred));
                    continue;
                }
            }
        }
        if let Some((_, _, lv, _)) = load_info
            && cmp_info.is_none()
            && name == "arith.cmpf"
            && od.operands.len() == 2
            && od.results.len() == 1
        {
            let pred = dict_str(ctx, module, op, "predicate").and_then(canonical_cmpf_pred);
            if let Some(pred) = pred {
                let a = od.operands[0].value;
                let b = od.operands[1].value;
                if a == lv && b == lv && matches!(pred, "oeq" | "ord" | "uno" | "une") {
                    // Self-compare NaN niche (`v == v` / `ord(v, v)` / `uno(v, v)` / `v != v`).
                    cmp_info = Some((op, od.results[0].0, None, true, pred));
                    continue;
                }
                let matched = if a == lv && !is_defined_inside(module, b, for_op) {
                    Some((b, pred))
                } else if b == lv && !is_defined_inside(module, a, for_op) {
                    Some((a, swap_cmp_pred(pred)))
                } else {
                    None
                };
                if let Some((sent, norm_pred)) = matched {
                    cmp_info = Some((op, od.results[0].0, Some(sent), true, norm_pred));
                    continue;
                }
            }
        }
        if name == "scf.execute_region" && exec_reg_op.is_none() {
            exec_reg_op = Some(op);
            continue;
        }
        return None;
    }

    let (_, source, loaded_val, elem_ty) = load_info?;
    let (_, cmp_cond, sentinel, is_float_cmp, cmp_pred) = cmp_info?;
    let width = preferred_width(ctx, module, elem_ty)?;
    if let (Some(lbc), Some(ubc)) = (const_i64(ctx, module, lb), const_i64(ctx, module, ub))
        && ubc - lbc < i64::from(width)
    {
        return None;
    }

    // Extract `(arm0_ops, arm0_yields, arm1_ops, arm1_yields)` from either `scf.execute_region`
    // or a direct `cf.cond_br` terminating `scf.for`'s entry block!
    let (arm0_ops, arm0_yields, arm1_ops, arm1_yields) = if let Some(er) = exec_reg_op {
        if last_name != "scf.yield" {
            return None;
        }
        let y_ops = &module.op(last_op).operands;
        let er_res = &module.op(er).results;
        if y_ops.len() != er_res.len()
            || !y_ops.iter().zip(er_res.iter()).all(|(u, &(v, _))| u.value == v)
        {
            return None;
        }
        let ereg = *module.op(er).regions.first()?;
        let eentry = *module.region(ereg).blocks.first()?;
        let eops: Vec<OpId> = module.block_ops(eentry).collect();
        if eops.len() != 1 {
            return None;
        }
        extract_cond_branches(module, eops[0], cmp_cond)?
    } else if last_name == "cf.cond_br" {
        extract_cond_branches(module, last_op, cmp_cond)?
    } else {
        return None;
    };

    // ---- Pattern 1: Masked Reduction (`1..=4 iter_args`, e.g., sum or `(sum, count)`) ----
    let num_accs = d.results.len();
    if (1..=4).contains(&num_accs)
        && d.operands.len() == 3 + num_accs
        && body_args.len() == 1 + num_accs
    {
        let acc_args: Vec<ValueId> = body_args[1..].to_vec();
        let is_passthrough = |ops: &[OpId], yv: &[ValueId]| -> bool {
            ops.is_empty() && yv == acc_args.as_slice()
        };
        let (some_ops, some_yields, active_pred) = if is_passthrough(&arm1_ops, &arm1_yields) {
            (&arm0_ops, &arm0_yields, cmp_pred)
        } else if is_passthrough(&arm0_ops, &arm0_yields) {
            (&arm1_ops, &arm1_yields, invert_cmp_pred(cmp_pred))
        } else {
            return None;
        };
        if some_yields.len() != num_accs {
            return None;
        }

        // Identify the reduction op for each accumulator (each must be in `some_ops`).
        let mut red_op_set: AHashSet<OpId> = AHashSet::new();
        let mut accs: Vec<AccSpec> = Vec::with_capacity(num_accs);
        for k in 0..num_accs {
            let init = d.operands[3 + k].value;
            let acc_arg = acc_args[k];
            let acc_ty = module.value(acc_arg).ty;
            let yv = some_yields[k];
            let red_op = *some_ops.iter().find(|&&op| {
                module.op(op).results.first().map(|&(v, _)| v) == Some(yv)
            })?;
            if !red_op_set.insert(red_op) {
                return None;
            }
            let red_d = module.op(red_op);
            if red_d.operands.len() != 2 {
                return None;
            }
            let reduce = ReduceKind::from_op(module.get_string(red_d.name))?;
            let contrib_val = if red_d.operands[0].value == acc_arg {
                red_d.operands[1].value
            } else if red_d.operands[1].value == acc_arg {
                red_d.operands[0].value
            } else {
                return None;
            };
            if module.value(contrib_val).ty != acc_ty {
                return None;
            }
            match ctx.get_type(acc_ty.base())? {
                Type::Integer(bits) => {
                    reduce.neutral_int(*bits)?;
                }
                Type::Float(FloatKind::F32 | FloatKind::F64) => {
                    reduce.neutral_float()?;
                }
                _ => return None,
            }
            accs.push(AccSpec { init, acc_ty, reduce, contrib_val });
        }

        let pure_ops: Vec<OpId> = some_ops
            .iter()
            .copied()
            .filter(|op| !red_op_set.contains(op))
            .collect();
        if !validate_pure_lane_ops(ctx, module, &pure_ops, for_op, loaded_val, &acc_args) {
            return None;
        }
        return Some(NicheLoopPlan::Reduction {
            for_op,
            lb,
            ub,
            accs,
            elem_ty,
            width,
            source,
            loaded_val,
            sentinel,
            is_float_cmp,
            active_pred,
            pure_ops,
        });
    }

    // ---- Pattern 2: Masked Elementwise Map / In-Place Transform (`0 results`) ----
    if d.results.is_empty() && d.operands.len() == 3 && body_args.len() == 1 {
        let (some_ops, none_ops, active_pred) = if !arm0_ops.is_empty() {
            (&arm0_ops, &arm1_ops, cmp_pred)
        } else if !arm1_ops.is_empty() {
            (&arm1_ops, &arm0_ops, invert_cmp_pred(cmp_pred))
        } else {
            return None;
        };

        let store_op = *some_ops.last()?;
        let (dest, mapped_val) =
            match_unit_stride_store(ctx, module, store_op, for_op, iv, iv_i64, elem_ty)?;
        let pure_ops: Vec<OpId> = some_ops[..some_ops.len() - 1]
            .iter()
            .copied()
            .filter(|&o| module.get_string(module.op(o).name) != "llvm.getelementptr")
            .collect();
        if !validate_pure_lane_ops(ctx, module, &pure_ops, for_op, loaded_val, &[]) {
            return None;
        }

        let none_val = if none_ops.is_empty() {
            if dest != source {
                return None;
            }
            None
        } else {
            let n_store = *none_ops.last()?;
            let (n_dest, n_val) =
                match_unit_stride_store(ctx, module, n_store, for_op, iv, iv_i64, elem_ty)?;
            if n_dest != dest || is_defined_inside(module, n_val, for_op) {
                return None;
            }
            if dest != source && !buffers_provably_disjoint(ctx, module, source, dest) {
                return None;
            }
            Some(n_val)
        };

        return Some(NicheLoopPlan::Map {
            for_op,
            lb,
            ub,
            elem_ty,
            width,
            source,
            dest,
            loaded_val,
            sentinel,
            is_float_cmp,
            active_pred,
            none_val,
            pure_ops,
            mapped_val,
        });
    }

    None
}

// ============================================================================
// SIMD Emission
// ============================================================================

fn emit_int_const_before(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    ty: TypeId,
    val: i128,
) -> ValueId {
    let int_id = ed.module().intern_int(val);
    let raw = ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID });
    let op = ed.create_op_before(ctx, before, "arith.constant", &[], &[ty], &[("value", typed)]);
    ed.module().op(op).results[0].0
}

fn emit_float_const_before(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    ty: TypeId,
    val: f64,
) -> ValueId {
    let real = dark_lang_common::value_store::Real::new(
        rug::Integer::from(val as i64),
        rug::Integer::from(0),
        true,
    );
    let real_id = ed.module().buf.value_store.intern_real(real);
    let raw = ctx.intern_attr(AttrValue::Real(real_id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID });
    let op = ed.create_op_before(ctx, before, "arith.constant", &[], &[ty], &[("value", typed)]);
    ed.module().op(op).results[0].0
}

fn emit_vector_load(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: BlockId,
    source: LoadSource,
    iv: ValueId,
    vec_ty: TypeId,
) -> ValueId {
    match source {
        LoadSource::Memref { buf } => {
            let op = ed.create_op_at(ctx, Place::End(blk), "vector.load", &[buf, iv], &[vec_ty], &[], &[]);
            ed.module().op(op).results[0].0
        }
        LoadSource::LlvmPtr { base, elem_ty, iv_is_i64 } => {
            let idx_val = if iv_is_i64 {
                let i64_ty = ctx.intern_type(Type::Integer(64));
                let cast = ed.create_op_at(ctx, Place::End(blk), "arith.index_cast", &[iv], &[i64_ty], &[], &[]);
                ed.module().op(cast).results[0].0
            } else {
                iv
            };
            let ptr_ty = ed.module().value(base).ty;
            let dyn_sent = ed.module().intern_int(i128::from(i32::MIN));
            let i32_ty = ctx.intern_type(Type::Integer(32));
            let raw_idx = ctx.intern_attr(AttrValue::DenseArray {
                elem: i32_ty,
                values: vec![AttrValue::Int(dyn_sent, TokenSpanIndex::INVALID)],
                span: TokenSpanIndex::INVALID,
            });
            let elem_attr = ctx.intern_attr(AttrValue::Type(elem_ty, TokenSpanIndex::INVALID));
            let gep = ed.create_op_at(
                ctx,
                Place::End(blk),
                "llvm.getelementptr",
                &[base, idx_val],
                &[ptr_ty],
                &[("elem_type", elem_attr), ("rawConstantIndices", raw_idx)],
                &[],
            );
            let gep_ptr = ed.module().op(gep).results[0].0;
            let rules = Rules::of(&ed.module().target);
            let align = layout_for(rules, ctx, elem_ty).map(|l| l.align).unwrap_or(4) as i128;
            let i64_ty = ctx.intern_type(Type::Integer(64));
            let a_id = ed.module().intern_int(align);
            let a_raw = ctx.intern_attr(AttrValue::Int(a_id, TokenSpanIndex::INVALID));
            let a_typed = ctx.intern_attr(AttrValue::Typed { value: a_raw, ty: i64_ty, span: TokenSpanIndex::INVALID });
            let ld = ed.create_op_at(
                ctx,
                Place::End(blk),
                "llvm.load",
                &[gep_ptr],
                &[vec_ty],
                &[("alignment", a_typed)],
                &[],
            );
            ed.module().op(ld).results[0].0
        }
    }
}

fn emit_vector_store(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: BlockId,
    dest: LoadSource,
    iv: ValueId,
    vec_val: ValueId,
) {
    match dest {
        LoadSource::Memref { buf } => {
            ed.create_op_at(ctx, Place::End(blk), "vector.store", &[vec_val, buf, iv], &[], &[], &[]);
        }
        LoadSource::LlvmPtr { base, elem_ty, iv_is_i64 } => {
            let idx_val = if iv_is_i64 {
                let i64_ty = ctx.intern_type(Type::Integer(64));
                let cast = ed.create_op_at(ctx, Place::End(blk), "arith.index_cast", &[iv], &[i64_ty], &[], &[]);
                ed.module().op(cast).results[0].0
            } else {
                iv
            };
            let ptr_ty = ed.module().value(base).ty;
            let dyn_sent = ed.module().intern_int(i128::from(i32::MIN));
            let i32_ty = ctx.intern_type(Type::Integer(32));
            let raw_idx = ctx.intern_attr(AttrValue::DenseArray {
                elem: i32_ty,
                values: vec![AttrValue::Int(dyn_sent, TokenSpanIndex::INVALID)],
                span: TokenSpanIndex::INVALID,
            });
            let elem_attr = ctx.intern_attr(AttrValue::Type(elem_ty, TokenSpanIndex::INVALID));
            let gep = ed.create_op_at(
                ctx,
                Place::End(blk),
                "llvm.getelementptr",
                &[base, idx_val],
                &[ptr_ty],
                &[("elem_type", elem_attr), ("rawConstantIndices", raw_idx)],
                &[],
            );
            let gep_ptr = ed.module().op(gep).results[0].0;
            let rules = Rules::of(&ed.module().target);
            let align = layout_for(rules, ctx, elem_ty).map(|l| l.align).unwrap_or(4) as i128;
            let i64_ty = ctx.intern_type(Type::Integer(64));
            let a_id = ed.module().intern_int(align);
            let a_raw = ctx.intern_attr(AttrValue::Int(a_id, TokenSpanIndex::INVALID));
            let a_typed = ctx.intern_attr(AttrValue::Typed { value: a_raw, ty: i64_ty, span: TokenSpanIndex::INVALID });
            ed.create_op_at(
                ctx,
                Place::End(blk),
                "llvm.store",
                &[vec_val, gep_ptr],
                &[],
                &[("alignment", a_typed)],
                &[],
            );
        }
    }
}

/// Replays pure scalar elementwise ops in `pure_ops` as vector ops of width `width` inside `blk`.
fn emit_vectorized_pure_ops(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: BlockId,
    width: u32,
    pure_ops: &[OpId],
    vmap: &mut AHashMap<ValueId, ValueId>,
) {
    let vec_of = |ty: TypeId| -> TypeId {
        ctx.intern_type(Type::Vector {
            elem: ty,
            dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
        })
    };

    for &sop in pure_ops {
        let (name, operands, orig_res, res_ty, attrs) = {
            let m = ed.module();
            let d = m.op(sop);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
            let orig_res = d.results[0].0;
            let res_ty = m.value(orig_res).ty;
            let mut attrs = Vec::new();
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                for &(k, v) in items {
                    attrs.push((m.get_string(k).to_owned(), v));
                }
            }
            (name, operands, orig_res, res_ty, attrs)
        };

        let vres_ty = vec_of(res_ty);
        if name == "arith.constant" {
            // Re-emit scalar constant and splat into vector<W x T>.
            let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let c_op = ed.create_op_at(ctx, Place::End(blk), "arith.constant", &[], &[res_ty], &attr_refs, &[]);
            let c_val = ed.module().op(c_op).results[0].0;
            let sp = ed.create_op_at(ctx, Place::End(blk), "vector.splat", &[c_val], &[vres_ty], &[], &[]);
            vmap.insert(orig_res, ed.module().op(sp).results[0].0);
            continue;
        }

        let mut voperands = Vec::with_capacity(operands.len());
        for opv in operands {
            if let Some(&mapped) = vmap.get(&opv) {
                voperands.push(mapped);
            } else {
                let st = ed.module().value(opv).ty;
                let vt = vec_of(st);
                let sp = ed.create_op_at(ctx, Place::End(blk), "vector.splat", &[opv], &[vt], &[], &[]);
                let sv = ed.module().op(sp).results[0].0;
                vmap.insert(opv, sv);
                voperands.push(sv);
            }
        }
        let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
            attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let new_op = ed.create_op_at(ctx, Place::End(blk), &name, &voperands, &[vres_ty], &attr_refs, &[]);
        vmap.insert(orig_res, ed.module().op(new_op).results[0].0);
    }
}

/// Emits safe `vec_end = lb + ((max(ub - lb, 0)) / W) * W` before `anchor`.
fn emit_vec_end(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    lb: ValueId,
    ub: ValueId,
    width: u32,
) -> (ValueId, ValueId) {
    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let c0 = emit_int_const_before(ed, ctx, anchor, idx_ty, 0);
    let cw = emit_int_const_before(ed, ctx, anchor, idx_ty, i128::from(width));
    let sgt = ed.module().intern_string("sgt");
    let pattr = ctx.intern_attr(AttrValue::Str(sgt, TokenSpanIndex::INVALID));
    let cmp = ed.create_op_before(ctx, anchor, "arith.cmpi", &[ub, lb], &[i1_ty], &[("predicate", pattr)]);
    let has_trips = ed.module().op(cmp).results[0].0;
    let diff_op = ed.create_op_before(ctx, anchor, "arith.subi", &[ub, lb], &[idx_ty], &[]);
    let diff = ed.module().op(diff_op).results[0].0;
    let len_op = ed.create_op_before(ctx, anchor, "arith.select", &[has_trips, diff, c0], &[idx_ty], &[]);
    let len = ed.module().op(len_op).results[0].0;
    let rem_op = ed.create_op_before(ctx, anchor, "arith.remui", &[len, cw], &[idx_ty], &[]);
    let rem = ed.module().op(rem_op).results[0].0;
    let vlen_op = ed.create_op_before(ctx, anchor, "arith.subi", &[len, rem], &[idx_ty], &[]);
    let vlen = ed.module().op(vlen_op).results[0].0;
    let ve_op = ed.create_op_before(ctx, anchor, "arith.addi", &[lb, vlen], &[idx_ty], &[]);
    let vec_end = ed.module().op(ve_op).results[0].0;
    (vec_end, cw)
}

fn vectorize_niche_loops_in_func(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> u64 {
    let plans: Vec<NicheLoopPlan> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        if m.get_string(m.op(op).name) == "scf.for"
                            && let Some(plan) = analyze_niche_loop(ctx, m, op)
                        {
                            out.push(plan);
                            continue;
                        }
                        if !m.op(op).regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
        out
    };

    let mut count = 0u64;
    for plan in plans {
        match plan {
            NicheLoopPlan::Reduction {
                for_op,
                lb,
                ub,
                accs,
                elem_ty,
                width,
                source,
                loaded_val,
                sentinel,
                is_float_cmp,
                active_pred,
                pure_ops,
            } => {
                if !ed.module().ops.contains(for_op) {
                    continue;
                }
                let loc = ed.module().op(for_op).loc;
                ed.set_loc(loc);

                let idx_ty = ctx.intern_type(Type::Index);
                let vec_elem_ty = ctx.intern_type(Type::Vector {
                    elem: elem_ty,
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });
                let vec_i1_ty = ctx.intern_type(Type::Vector {
                    elem: ctx.intern_type(Type::Integer(1)),
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });

                let (vec_end, cw) = emit_vec_end(ed, ctx, for_op, lb, ub, width);

                // Materialize sentinel scalar (hoist if defined inside loop as constant), if not self-compare.
                let sent_vec_opt = sentinel.map(|sent| {
                    let sentinel_hoisted = if is_defined_inside(ed.module(), sent, for_op) {
                        let c = const_i64(ctx, ed.module(), sent).unwrap_or(0);
                        emit_int_const_before(ed, ctx, for_op, elem_ty, i128::from(c))
                    } else {
                        sent
                    };
                    let sv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[sentinel_hoisted], &[vec_elem_ty], &[]);
                    ed.module().op(sv_op).results[0].0
                });

                // Neutral element vectors for each accumulator.
                let mut vec_acc_tys: Vec<TypeId> = Vec::with_capacity(accs.len());
                let mut neutral_vecs: Vec<ValueId> = Vec::with_capacity(accs.len());
                let mut ok = true;
                for acc in &accs {
                    let vec_acc_ty = ctx.intern_type(Type::Vector {
                        elem: acc.acc_ty,
                        dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                    });
                    let neutral_scalar = match ctx.get_type(acc.acc_ty.base()) {
                        Some(Type::Integer(bits)) => {
                            let nv = acc.reduce.neutral_int(*bits).unwrap_or(0);
                            emit_int_const_before(ed, ctx, for_op, acc.acc_ty, nv)
                        }
                        Some(Type::Float(_)) => {
                            let nv = acc.reduce.neutral_float().unwrap_or(0.0);
                            emit_float_const_before(ed, ctx, for_op, acc.acc_ty, nv)
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    };
                    let nv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[neutral_scalar], &[vec_acc_ty], &[]);
                    vec_acc_tys.push(vec_acc_ty);
                    neutral_vecs.push(ed.module().op(nv_op).results[0].0);
                }
                if !ok {
                    continue;
                }

                // Vector main loop: `scf.for %iv = %lb to %vec_end step %cw iter_args(%vacc0 = ..., ...) -> (...)`
                let mut vfor_operands = Vec::with_capacity(3 + accs.len());
                vfor_operands.extend_from_slice(&[lb, vec_end, cw]);
                vfor_operands.extend_from_slice(&neutral_vecs);
                let vfor = ed.create_op_before(ctx, for_op, "scf.for", &vfor_operands, &vec_acc_tys, &[]);
                let vfor_results: Vec<ValueId> = ed.module().op(vfor).results.iter().map(|&(v, _)| v).collect();
                let mut reg_arg_tys = Vec::with_capacity(1 + accs.len());
                reg_arg_tys.push(idx_ty);
                reg_arg_tys.extend_from_slice(&vec_acc_tys);
                let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &reg_arg_tys);
                let viv = ed.module().block(vblk).args[0];
                let vaccs: Vec<ValueId> = ed.module().block(vblk).args[1..].to_vec();

                // 1. Load `vector<W x elem_T>`.
                let vloaded = emit_vector_load(ed, ctx, vblk, source, viv, vec_elem_ty);

                // 2. Branchless niche sentinel / range / NaN mask.
                let p_id = ed.module().intern_string(active_pred);
                let pattr = ctx.intern_attr(AttrValue::Str(p_id, TokenSpanIndex::INVALID));
                let cmp_op_name = if is_float_cmp { "arith.cmpf" } else { "arith.cmpi" };
                let cmp_rhs = sent_vec_opt.unwrap_or(vloaded);
                let mask_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    cmp_op_name,
                    &[vloaded, cmp_rhs],
                    &[vec_i1_ty],
                    &[("predicate", pattr)],
                    &[],
                );
                let mask = ed.module().op(mask_op).results[0].0;

                // 3. Vectorize pure lane computation of all `contrib`s.
                let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
                vmap.insert(loaded_val, vloaded);
                emit_vectorized_pure_ops(ed, ctx, vblk, width, &pure_ops, &mut vmap);

                // 4. Branchless masked select + vector accumulate for each accumulator.
                let mut vnexts: Vec<ValueId> = Vec::with_capacity(accs.len());
                for (k, acc) in accs.iter().enumerate() {
                    let vec_acc_ty = vec_acc_tys[k];
                    let vcontrib = if let Some(&vc) = vmap.get(&acc.contrib_val) {
                        vc
                    } else {
                        let scalar_c = if is_defined_inside(ed.module(), acc.contrib_val, for_op) {
                            let c = const_i64(ctx, ed.module(), acc.contrib_val).unwrap_or(1);
                            emit_int_const_before(ed, ctx, vfor, acc.acc_ty, i128::from(c))
                        } else {
                            acc.contrib_val
                        };
                        let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[scalar_c], &[vec_acc_ty], &[]);
                        ed.module().op(sp).results[0].0
                    };
                    let masked_op = ed.create_op_at(
                        ctx,
                        Place::End(vblk),
                        "arith.select",
                        &[mask, vcontrib, neutral_vecs[k]],
                        &[vec_acc_ty],
                        &[],
                        &[],
                    );
                    let masked = ed.module().op(masked_op).results[0].0;
                    let vnext_op = ed.create_op_at(
                        ctx,
                        Place::End(vblk),
                        acc.reduce.op_name(),
                        &[vaccs[k], masked],
                        &[vec_acc_ty],
                        &[],
                        &[],
                    );
                    vnexts.push(ed.module().op(vnext_op).results[0].0);
                }
                ed.create_op_at(ctx, Place::End(vblk), "scf.yield", &vnexts, &[], &[], &[]);

                // 5. Horizontal reduction + combine with each original `%init`, feeding the scalar tail!
                ed.set_loc(loc);
                ed.set_operand(for_op, 0, vec_end);
                for (k, acc) in accs.iter().enumerate() {
                    let rk = ed.module().intern_string(acc.reduce.vec_kind());
                    let kattr = ctx.intern_attr(AttrValue::Str(rk, TokenSpanIndex::INVALID));
                    let vred_op = ed.create_op_before(
                        ctx,
                        for_op,
                        "vector.reduction",
                        &[vfor_results[k]],
                        &[acc.acc_ty],
                        &[("kind", kattr)],
                    );
                    let vred = ed.module().op(vred_op).results[0].0;
                    let comb_op = ed.create_op_before(
                        ctx,
                        for_op,
                        acc.reduce.op_name(),
                        &[acc.init, vred],
                        &[acc.acc_ty],
                        &[],
                    );
                    let combined = ed.module().op(comb_op).results[0].0;
                    ed.set_operand(for_op, 3 + k, combined);
                }
                count += 1;
            }
            NicheLoopPlan::Map {
                for_op,
                lb,
                ub,
                elem_ty,
                width,
                source,
                dest,
                loaded_val,
                sentinel,
                is_float_cmp,
                active_pred,
                none_val,
                pure_ops,
                mapped_val,
            } => {
                if !ed.module().ops.contains(for_op) {
                    continue;
                }
                let loc = ed.module().op(for_op).loc;
                ed.set_loc(loc);

                let idx_ty = ctx.intern_type(Type::Index);
                let vec_elem_ty = ctx.intern_type(Type::Vector {
                    elem: elem_ty,
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });
                let vec_i1_ty = ctx.intern_type(Type::Vector {
                    elem: ctx.intern_type(Type::Integer(1)),
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });

                let (vec_end, cw) = emit_vec_end(ed, ctx, for_op, lb, ub, width);

                let sent_vec_opt = sentinel.map(|sent| {
                    let sentinel_hoisted = if is_defined_inside(ed.module(), sent, for_op) {
                        let c = const_i64(ctx, ed.module(), sent).unwrap_or(0);
                        emit_int_const_before(ed, ctx, for_op, elem_ty, i128::from(c))
                    } else {
                        sent
                    };
                    let sv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[sentinel_hoisted], &[vec_elem_ty], &[]);
                    ed.module().op(sv_op).results[0].0
                });

                let none_vec_opt = none_val.map(|nv| {
                    let op = ed.create_op_before(ctx, for_op, "vector.splat", &[nv], &[vec_elem_ty], &[]);
                    ed.module().op(op).results[0].0
                });

                // Vector main loop: `scf.for %iv = %lb to %vec_end step %cw`
                let vfor = ed.create_op_before(ctx, for_op, "scf.for", &[lb, vec_end, cw], &[], &[]);
                let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &[idx_ty]);
                let viv = ed.module().block(vblk).args[0];

                let vloaded = emit_vector_load(ed, ctx, vblk, source, viv, vec_elem_ty);
                let p_id = ed.module().intern_string(active_pred);
                let pattr = ctx.intern_attr(AttrValue::Str(p_id, TokenSpanIndex::INVALID));
                let cmp_op_name = if is_float_cmp { "arith.cmpf" } else { "arith.cmpi" };
                let cmp_rhs = sent_vec_opt.unwrap_or(vloaded);
                let mask_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    cmp_op_name,
                    &[vloaded, cmp_rhs],
                    &[vec_i1_ty],
                    &[("predicate", pattr)],
                    &[],
                );
                let mask = ed.module().op(mask_op).results[0].0;

                let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
                vmap.insert(loaded_val, vloaded);
                emit_vectorized_pure_ops(ed, ctx, vblk, width, &pure_ops, &mut vmap);
                let vmapped = vmap.get(&mapped_val).copied().unwrap_or(vloaded);
                let vfallback = none_vec_opt.unwrap_or(vloaded);
                let vout_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    "arith.select",
                    &[mask, vmapped, vfallback],
                    &[vec_elem_ty],
                    &[],
                    &[],
                );
                let vout = ed.module().op(vout_op).results[0].0;
                emit_vector_store(ed, ctx, vblk, dest, viv, vout);
                ed.create_op_at(ctx, Place::End(vblk), "scf.yield", &[], &[], &[], &[]);

                // Original `for_op` becomes the scalar tail loop from `%vec_end` to `%ub`!
                ed.set_operand(for_op, 0, vec_end);
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn run_pipeline(src: &str, spec: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse/convert error: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(spec, &reg).expect("parse pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let res = pm.run(&c.ctx, &mut c.module, &consumer, &codes);
        assert!(res.is_ok(), "pipeline `{spec}` failed: {}", capture.take());
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).unwrap();
        out
    }

    #[test]
    fn niche_option_nonzero_sum_vectorizes_to_branchless_sentinel_simd() {
        // Option(NonZero(u32)) stored as memref<?xi32> with niche sentinel 0 = .none
        let src = r#"
func.func @sum_opt_nz(%xs: memref<?xi32>, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i32
  %k = arith.constant 3 : i32
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i32) {
    %v = memref.load %xs[%i] : memref<?xi32>
    %is_some = arith.cmpi ne, %v, %z : i32
    cf.cond_br %is_some, ^some, ^none
  ^some:
    %scaled = arith.muli %v, %k : i32
    %s = arith.addi %acc, %scaled : i32
    scf.yield %s : i32
  ^none:
    scf.yield %acc : i32
  }
  func.return %sum : i32
}
"#;
        let out = run_pipeline(src, "niche-simd, verify-structure, verify-types");
        assert!(out.contains("vector.load"), "expected SIMD vector.load:\n{out}");
        assert!(out.contains("vector<8xi32>"), "expected 8-wide i32 SIMD:\n{out}");
        assert!(out.contains("arith.cmpi ne"), "expected vector sentinel compare:\n{out}");
        assert!(out.contains("arith.select"), "expected branchless vector select:\n{out}");
        assert!(out.contains("vector.reduction <add>"), "expected horizontal SIMD reduction:\n{out}");
    }

    #[test]
    fn niche_option_bool_inplace_map_vectorizes_to_16_wide_simd() {
        // Option(bool) stored as memref<?xi8>: 0 = .some(false), 1 = .some(true), 2 = .none
        // In-place logical NOT on `.some` lanes, leaving `.none` (2) untouched!
        let src = r#"
func.func @flip_opt_bool(%xs: memref<?xi8> {mut}, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %none = arith.constant 2 : i8
  %one = arith.constant 1 : i8
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %xs[%i] : memref<?xi8>
    %is_some = arith.cmpi ne, %v, %none : i8
    cf.cond_br %is_some, ^some, ^none
  ^some:
    %flipped = arith.xori %v, %one : i8
    memref.store %flipped, %xs[%i] : memref<?xi8>
    scf.yield
  ^none:
    scf.yield
  }
  func.return
}
"#;
        let out = run_pipeline(src, "niche-simd, verify-structure, verify-types");
        assert!(out.contains("vector<16xi8>"), "expected 16-wide i8 SIMD:\n{out}");
        assert!(out.contains("vector.load"), "expected vector.load:\n{out}");
        assert!(out.contains("vector.store"), "expected vector.store:\n{out}");
        assert!(out.contains("arith.select"), "expected branchless vector select:\n{out}");
    }

    #[test]
    fn niche_range_predicate_and_multi_acc_sum_count_vectorize() {
        // Option(u32 within 0..=100) where `.some` is `v <= 100` (`ule`), accumulating BOTH sum and count!
        let src = r#"
func.func @sum_and_count_range(%xs: memref<?xi32>, %n: index) -> (i32, i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %hi = arith.constant 100 : i32
  %sum, %cnt = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z, %c = %z) -> (i32, i32) {
    %v = memref.load %xs[%i] : memref<?xi32>
    %is_some = arith.cmpi ule, %v, %hi : i32
    cf.cond_br %is_some, ^some, ^none
  ^some:
    %s2 = arith.addi %acc, %v : i32
    %c2 = arith.addi %c, %one : i32
    scf.yield %s2, %c2 : i32, i32
  ^none:
    scf.yield %acc, %c : i32, i32
  }
  func.return %sum, %cnt : i32, i32
}
"#;
        let out = run_pipeline(src, "niche-simd, verify-structure, verify-types");
        assert!(out.contains("vector.load"), "{out}");
        assert!(out.contains("arith.cmpi ule"), "{out}");
        assert_eq!(out.matches("vector.reduction <add>").count(), 2, "expected 2 horizontal reductions:\n{out}");
    }

    #[test]
    fn niche_nan_float_reduction_vectorizes_branchlessly() {
        // Option(NonNaN(f32)): `.some` is `v == v` (`arith.cmpf oeq, %v, %v`) -> SIMD `arith.cmpf oeq` + `vector.reduction <add>`!
        let src = r#"
func.func @sum_non_nan(%xs: memref<?xf32>, %n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : f32
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
    %v = memref.load %xs[%i] : memref<?xf32>
    %is_some = arith.cmpf oeq, %v, %v : f32
    cf.cond_br %is_some, ^some, ^none
  ^some:
    %s2 = arith.addf %acc, %v : f32
    scf.yield %s2 : f32
  ^none:
    scf.yield %acc : f32
  }
  func.return %sum : f32
}
"#;
        let out = run_pipeline(src, "niche-simd, verify-structure, verify-types");
        assert!(out.contains("vector<8xf32>"), "expected 8-wide f32 SIMD:\n{out}");
        assert!(out.contains("arith.cmpf oeq"), "expected vector cmpf oeq NaN mask:\n{out}");
        assert!(out.contains("vector.reduction <add>"), "expected horizontal f32 add reduction:\n{out}");
    }
}
