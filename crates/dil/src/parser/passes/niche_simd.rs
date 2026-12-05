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

enum NicheLoopPlan {
    Reduction {
        for_op: OpId,
        lb: ValueId,
        ub: ValueId,
        init: ValueId,
        acc_ty: TypeId,
        elem_ty: TypeId,
        width: u32,
        source: LoadSource,
        loaded_val: ValueId,
        sentinel: ValueId,
        /// `true` if `arith.cmpi ne` selects `.some`; `false` if `eq` selects `.some` (inverted).
        active_when_ne: bool,
        reduce: ReduceKind,
        /// Pure elementwise ops computing `contrib` from `loaded_val` and loop-invariant values.
        pure_ops: Vec<OpId>,
        contrib_val: ValueId,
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
        sentinel: ValueId,
        active_when_ne: bool,
        /// Value written on `.none`: `Some(v)` if explicit store (e.g. sentinel), `None` if in-place keep `%v`.
        none_val: Option<ValueId>,
        pure_ops: Vec<OpId>,
        mapped_val: ValueId,
    },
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

fn preferred_width(ctx: &Context, ty: TypeId) -> Option<u32> {
    match ctx.get_type(ty.base())? {
        Type::Integer(bits) => match *bits {
            8 => Some(16),
            16 => Some(8),
            32 => Some(8),
            64 => Some(4),
            _ => None,
        },
        Type::Float(FloatKind::F32) => Some(8),
        Type::Float(FloatKind::F64) => Some(4),
        _ => None,
    }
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
/// previously computed values in `ops`, or loop-invariant values (never `acc_arg` or `iv`).
fn validate_pure_lane_ops(
    ctx: &Context,
    module: &Module,
    ops: &[OpId],
    for_op: OpId,
    loaded_val: ValueId,
    forbidden: Option<ValueId>,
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
            if Some(u.value) == forbidden {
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

/// Extracts the true-branch and false-branch op lists from either:
/// - an `scf.execute_region` whose entry block ends in `cf.cond_br %cond, ^b0, ^b1` where
///   `^b0` and `^b1` each end in `scf.yield`, OR
/// - a multi-block `scf.for` body whose entry block ends in `cf.cond_br %cond, ^b0, ^b1` where
///   `^b0` and `^b1` each end in `scf.yield` or `cf.br ^merge(...)` -> `scf.yield`.
fn extract_cond_branches(
    module: &Module,
    cond_br_op: OpId,
    cond: ValueId,
) -> Option<(Vec<OpId>, Option<ValueId>, Vec<OpId>, Option<ValueId>)> {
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
    let extract_arm = |blk: BlockId| -> Option<(Vec<OpId>, Option<ValueId>)> {
        let mut ops: Vec<OpId> = module.block_ops(blk).collect();
        let term = ops.pop()?;
        let td = module.op(term);
        let tname = module.get_string(td.name);
        if tname == "scf.yield" {
            Some((ops, td.operands.first().map(|u| u.value)))
        } else if tname == "cf.br" && td.successors.len() == 1 {
            let merge = td.successors[0].block;
            let mops: Vec<OpId> = module.block_ops(merge).collect();
            if mops.len() == 1 && module.get_string(module.op(mops[0]).name) == "scf.yield" {
                let val = td.successors[0].args.first().map(|u| u.value);
                Some((ops, val))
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
    if module.get_string(d.name) != "scf.for" || d.regions.len() != 1 || d.operands.len() < 3 {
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
    let mut cmp_info: Option<(OpId, ValueId, ValueId, bool)> = None; // (op, cond, sentinel, is_ne)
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
            let pred = dict_str(ctx, module, op, "predicate").unwrap_or("");
            if pred == "ne" || pred == "eq" {
                let a = od.operands[0].value;
                let b = od.operands[1].value;
                let sentinel = if a == lv && !is_defined_inside(module, b, for_op) {
                    Some(b)
                } else if b == lv && !is_defined_inside(module, a, for_op) {
                    Some(a)
                } else if a == lv && const_i64(ctx, module, b).is_some() {
                    Some(b)
                } else if b == lv && const_i64(ctx, module, a).is_some() {
                    Some(a)
                } else {
                    None
                };
                if let Some(sent) = sentinel {
                    cmp_info = Some((op, od.results[0].0, sent, pred == "ne"));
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
    let (_, cmp_cond, sentinel, cmp_is_ne) = cmp_info?;
    let width = preferred_width(ctx, elem_ty)?;
    if let (Some(lbc), Some(ubc)) = (const_i64(ctx, module, lb), const_i64(ctx, module, ub))
        && ubc - lbc < i64::from(width)
    {
        return None;
    }

    // Extract `(arm0_ops, arm0_yield, arm1_ops, arm1_yield)` from either `scf.execute_region`
    // or a direct `cf.cond_br` terminating `scf.for`'s entry block!
    let (arm0_ops, arm0_yield, arm1_ops, arm1_yield) = if let Some(er) = exec_reg_op {
        if last_name != "scf.yield" {
            return None;
        }
        if d.results.len() == 1
            && module.op(last_op).operands.first().map(|u| u.value)
                != module.op(er).results.first().map(|&(v, _)| v)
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

    // ---- Pattern 1: Masked Reduction (`1 iter_arg`, `1 result`) ----
    if d.results.len() == 1 && d.operands.len() == 4 && body_args.len() == 2 {
        let init = d.operands[3].value;
        let acc_arg = body_args[1];
        let acc_ty = module.value(acc_arg).ty;

        let is_passthrough = |ops: &[OpId], yv: Option<ValueId>| -> bool {
            ops.is_empty() && yv == Some(acc_arg)
        };
        let (some_ops, some_yield, active_when_ne) = if is_passthrough(&arm1_ops, arm1_yield) {
            (&arm0_ops, arm0_yield?, cmp_is_ne)
        } else if is_passthrough(&arm0_ops, arm0_yield) {
            (&arm1_ops, arm1_yield?, !cmp_is_ne)
        } else {
            return None;
        };
        let red_op = *some_ops.last()?;
        let red_d = module.op(red_op);
        if red_d.results.first().map(|&(v, _)| v) != Some(some_yield) || red_d.operands.len() != 2 {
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
        let pure_ops = some_ops[..some_ops.len() - 1].to_vec();
        if !validate_pure_lane_ops(ctx, module, &pure_ops, for_op, loaded_val, Some(acc_arg)) {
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
        return Some(NicheLoopPlan::Reduction {
            for_op,
            lb,
            ub,
            init,
            acc_ty,
            elem_ty,
            width,
            source,
            loaded_val,
            sentinel,
            active_when_ne,
            reduce,
            pure_ops,
            contrib_val,
        });
    }

    // ---- Pattern 2: Masked Elementwise Map / In-Place Transform (`0 results`) ----
    if d.results.is_empty() && d.operands.len() == 3 && body_args.len() == 1 {
        let (some_ops, none_ops, active_when_ne) = if !arm0_ops.is_empty() {
            (&arm0_ops, &arm1_ops, cmp_is_ne)
        } else if !arm1_ops.is_empty() {
            (&arm1_ops, &arm0_ops, !cmp_is_ne)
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
        if !validate_pure_lane_ops(ctx, module, &pure_ops, for_op, loaded_val, None) {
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
            active_when_ne,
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

fn emit_int_const_at(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: BlockId,
    ty: TypeId,
    val: i128,
) -> ValueId {
    let int_id = ed.module().intern_int(val);
    let raw = ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID });
    let op = ed.create_op_at(ctx, Place::End(blk), "arith.constant", &[], &[ty], &[("value", typed)], &[]);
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
                init,
                acc_ty,
                elem_ty,
                width,
                source,
                loaded_val,
                sentinel,
                active_when_ne,
                reduce,
                pure_ops,
                contrib_val,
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
                let vec_acc_ty = ctx.intern_type(Type::Vector {
                    elem: acc_ty,
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });
                let vec_i1_ty = ctx.intern_type(Type::Vector {
                    elem: ctx.intern_type(Type::Integer(1)),
                    dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
                });

                let (vec_end, cw) = emit_vec_end(ed, ctx, for_op, lb, ub, width);

                // Materialize sentinel scalar (hoist if defined inside loop as constant).
                let sentinel_hoisted = if is_defined_inside(ed.module(), sentinel, for_op) {
                    let c = const_i64(ctx, ed.module(), sentinel).unwrap_or(0);
                    emit_int_const_before(ed, ctx, for_op, elem_ty, i128::from(c))
                } else {
                    sentinel
                };
                let sv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[sentinel_hoisted], &[vec_elem_ty], &[]);
                let sent_vec = ed.module().op(sv_op).results[0].0;

                // Neutral element vector for masked-off `.none` lanes and vector accumulator init.
                let neutral_scalar = match ctx.get_type(acc_ty.base()) {
                    Some(Type::Integer(bits)) => {
                        let nv = reduce.neutral_int(*bits).unwrap_or(0);
                        emit_int_const_before(ed, ctx, for_op, acc_ty, nv)
                    }
                    Some(Type::Float(_)) => {
                        let nv = reduce.neutral_float().unwrap_or(0.0);
                        emit_float_const_before(ed, ctx, for_op, acc_ty, nv)
                    }
                    _ => continue,
                };
                let nv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[neutral_scalar], &[vec_acc_ty], &[]);
                let neutral_vec = ed.module().op(nv_op).results[0].0;

                // Vector main loop: `scf.for %iv = %lb to %vec_end step %cw iter_args(%vacc = %neutral_vec) -> (vector<W x acc_T>)`
                let vfor = ed.create_op_before(
                    ctx,
                    for_op,
                    "scf.for",
                    &[lb, vec_end, cw, neutral_vec],
                    &[vec_acc_ty],
                    &[],
                );
                let vfor_res = ed.module().op(vfor).results[0].0;
                let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &[idx_ty, vec_acc_ty]);
                let viv = ed.module().block(vblk).args[0];
                let vacc = ed.module().block(vblk).args[1];

                // 1. Load `vector<W x elem_T>`.
                let vloaded = emit_vector_load(ed, ctx, vblk, source, viv, vec_elem_ty);

                // 2. Branchless niche sentinel mask: `%mask = arith.cmpi ne/eq, %v, %sent_vec : vector<W x elem_T>`.
                let pred_str = if active_when_ne { "ne" } else { "eq" };
                let p_id = ed.module().intern_string(pred_str);
                let pattr = ctx.intern_attr(AttrValue::Str(p_id, TokenSpanIndex::INVALID));
                let mask_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    "arith.cmpi",
                    &[vloaded, sent_vec],
                    &[vec_i1_ty],
                    &[("predicate", pattr)],
                    &[],
                );
                let mask = ed.module().op(mask_op).results[0].0;

                // 3. Vectorize pure lane computation of `contrib`.
                let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
                vmap.insert(loaded_val, vloaded);
                emit_vectorized_pure_ops(ed, ctx, vblk, width, &pure_ops, &mut vmap);
                let vcontrib = if let Some(&vc) = vmap.get(&contrib_val) {
                    vc
                } else {
                    // Loop-invariant scalar (e.g. `1` for counting `.some` lanes) -> splat!
                    let scalar_c = if is_defined_inside(ed.module(), contrib_val, for_op) {
                        let k = const_i64(ctx, ed.module(), contrib_val).unwrap_or(1);
                        emit_int_const_at(ed, ctx, vblk, acc_ty, i128::from(k))
                    } else {
                        contrib_val
                    };
                    let sp = ed.create_op_at(ctx, Place::End(vblk), "vector.splat", &[scalar_c], &[vec_acc_ty], &[], &[]);
                    ed.module().op(sp).results[0].0
                };

                // 4. Branchless masked select + vector accumulate.
                let masked_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    "arith.select",
                    &[mask, vcontrib, neutral_vec],
                    &[vec_acc_ty],
                    &[],
                    &[],
                );
                let masked = ed.module().op(masked_op).results[0].0;
                let vnext_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    reduce.op_name(),
                    &[vacc, masked],
                    &[vec_acc_ty],
                    &[],
                    &[],
                );
                let vnext = ed.module().op(vnext_op).results[0].0;
                ed.create_op_at(ctx, Place::End(vblk), "scf.yield", &[vnext], &[], &[], &[]);

                // 5. Horizontal reduction + combine with original `%init`.
                ed.set_loc(loc);
                let rk = ed.module().intern_string(reduce.vec_kind());
                let kattr = ctx.intern_attr(AttrValue::Str(rk, TokenSpanIndex::INVALID));
                let vred_op = ed.create_op_before(
                    ctx,
                    for_op,
                    "vector.reduction",
                    &[vfor_res],
                    &[acc_ty],
                    &[("kind", kattr)],
                );
                let vred = ed.module().op(vred_op).results[0].0;
                let comb_op = ed.create_op_before(
                    ctx,
                    for_op,
                    reduce.op_name(),
                    &[init, vred],
                    &[acc_ty],
                    &[],
                );
                let combined = ed.module().op(comb_op).results[0].0;

                // 6. Repurpose original `for_op` as the scalar tail loop (`%vec_end` to `%ub`, init = `%combined`)!
                ed.set_operand(for_op, 0, vec_end);
                ed.set_operand(for_op, 3, combined);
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
                active_when_ne,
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

                let sentinel_hoisted = if is_defined_inside(ed.module(), sentinel, for_op) {
                    let c = const_i64(ctx, ed.module(), sentinel).unwrap_or(0);
                    emit_int_const_before(ed, ctx, for_op, elem_ty, i128::from(c))
                } else {
                    sentinel
                };
                let sv_op = ed.create_op_before(ctx, for_op, "vector.splat", &[sentinel_hoisted], &[vec_elem_ty], &[]);
                let sent_vec = ed.module().op(sv_op).results[0].0;

                let none_vec_opt = none_val.map(|nv| {
                    let op = ed.create_op_before(ctx, for_op, "vector.splat", &[nv], &[vec_elem_ty], &[]);
                    ed.module().op(op).results[0].0
                });

                // Vector main loop: `scf.for %iv = %lb to %vec_end step %cw`
                let vfor = ed.create_op_before(ctx, for_op, "scf.for", &[lb, vec_end, cw], &[], &[]);
                let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &[idx_ty]);
                let viv = ed.module().block(vblk).args[0];

                let vloaded = emit_vector_load(ed, ctx, vblk, source, viv, vec_elem_ty);
                let pred_str = if active_when_ne { "ne" } else { "eq" };
                let p_id = ed.module().intern_string(pred_str);
                let pattr = ctx.intern_attr(AttrValue::Str(p_id, TokenSpanIndex::INVALID));
                let mask_op = ed.create_op_at(
                    ctx,
                    Place::End(vblk),
                    "arith.cmpi",
                    &[vloaded, sent_vec],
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
}
