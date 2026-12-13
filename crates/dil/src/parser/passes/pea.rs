//! `pea`: Flow-Sensitive Partial Escape Analysis (GraalVM / HotSpot).
//!
//! Keeps a freshly allocated object virtualized (scalar-replaced in SSA registers, including
//! across multi-block diamonds with virtual-field block args/phis, loops whose hot iteration
//! does not escape, and `scf.if` branches) along non-escaping hot paths, and sinks/materializes
//! the real heap allocation + field stores **only** onto the cold escaping branch(es):
//!
//! ```text
//! // BEFORE (allocates on every call even though only ^cold escapes!):
//! %box = memref.alloc() : memref<2xi64>
//! memref.store %x, %box[%c0]
//! memref.store %y, %box[%c1]
//! cf.cond_br %err, ^cold, ^hot
//! ^cold:
//!   %e = func.call @report_err(%box)
//!   func.return %e
//! ^hot:
//!   %v = memref.load %box[%c0]
//!   memref.dealloc %box
//!   func.return %v
//!
//! // AFTER `pea` (0 heap allocs, 0 loads/stores, 0 frees on ^hot!):
//! cf.cond_br %err, ^cold, ^hot
//! ^cold:
//!   %box = memref.alloc() : memref<2xi64>
//!   memref.store %x, %box[%c0]
//!   memref.store %y, %box[%c1]
//!   %e = func.call @report_err(%box)
//!   func.return %e
//! ^hot:
//!   func.return %x
//! ```
//!
//! Supports:
//! - Fixed-size 1D `memref.alloc()` (`<= 16` elements)
//! - Constant-size pointer allocations (`func.call @malloc` / `@dark_alloc` / `@alloc` / `@allocBytes`)
//!   with `i8` byte-offset GEPs (operand or `rawConstantIndices`) AND typed `struct<...>` GEPs
//! - Multi-block diamonds with virtual-field block args (phis)
//! - Loop-body allocations that only escape on cold exit paths
//! - Structured `scf.if` partial escape

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        layout::field_offsets,
        loc::TokenSpanIndex,
        module::Module,
        types::{Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSite, UseSlot},
    passes::purity::callee_name,
};

const MAX_PEA_ELEMS: u64 = 16;
const MAX_PEA_PTR_BYTES: i128 = 128;

#[derive(Clone, Copy, Default)]
pub struct PeaPass;

impl Pass for PeaPass {
    fn name(&self) -> &'static str {
        "pea"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let has_work = {
            let m = cx.module();
            let alloc = m.intern_string("memref.alloc");
            let call = m.intern_string("func.call");
            m.ops.iter().any(|(_, op)| op.name == alloc || op.name == call)
        };
        if !has_work {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;

        let func_name = ed.module().intern_string("func.func");
        let funcs: Vec<OpId> = ops_under(ed.module(), target)
            .into_iter()
            .filter(|&o| ed.module().op(o).name == func_name)
            .collect();

        let mut virtualized = 0u64;
        for fop in funcs {
            if !ed.module().ops.contains(fop) {
                continue;
            }
            virtualized += run_pea_on_func(&mut ed, ctx, fop);
        }
        cx.stat("pea_virtualized", virtualized);
        Ok(())
    }
}

fn const_int(ctx: &Context, module: &Module, v: ValueId) -> Option<i128> {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if module.op(op).op_id != crate::parser::ir::dialect::op_id::ArithOp::CONSTANT {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let vk = module.attr_key("value");
    let (_, av) = items.iter().find(|(k, _)| *k == vk)?;
    match ctx.get_attr(*av)? {
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            _ => None,
        },
        _ => None,
    }
}

fn base_sym(sym: &str) -> &str {
    sym.split('$').next().unwrap_or(sym)
}

fn is_alloc_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "malloc" | "dark_alloc" | "alloc" | "allocBytes" | "alloc_bytes")
}

fn is_free_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "free" | "dark_free" | "dealloc" | "freeBytes" | "free_bytes")
}

/// Computes the constant byte offset of `ptr` relative to `root` through `llvm.getelementptr`
/// chains (supporting dynamic `i8` operand offsets, constant `i8` `rawConstantIndices`, and
/// typed `struct<...>` `rawConstantIndices = [0, field_idx]`).
fn ptr_offset_from(ctx: &Context, module: &Module, ptr: ValueId, root: ValueId) -> Option<i128> {
    if ptr == root {
        return Some(0);
    }
    let ValueDef::OpResult { op } = module.value(ptr).def else {
        return None;
    };
    if module.op(op).op_id != crate::parser::ir::dialect::op_id::LlvmOp::GEP {
        return None;
    }
    let d = module.op(op);
    if d.operands.is_empty() {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(d.attrs)? else {
        return None;
    };
    let ek = module.attr_key("elem_type");
    let elem_ty = items.iter().find(|(k, _)| *k == ek).and_then(|(_, v)| match ctx.get_attr(*v)? {
        AttrValue::Type(t, _) => Some(*t),
        _ => None,
    })?;

    let step_off = if d.operands.len() == 2 {
        if !matches!(ctx.get_type(elem_ty.base()), Some(Type::Integer(8))) {
            return None;
        }
        const_int(ctx, module, d.operands[1].value)?
    } else if d.operands.len() == 1 {
        let rk = module.attr_key("rawConstantIndices");
        let (_, rav) = items.iter().find(|(k, _)| *k == rk)?;
        let indices: Vec<i128> = match ctx.get_attr(*rav)? {
            AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
                .iter()
                .map(|v| match v {
                    AttrValue::Int(id, _) => module.get_int(*id),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        if matches!(ctx.get_type(elem_ty.base()), Some(Type::Integer(8))) && indices.len() == 1 {
            indices[0]
        } else if indices.len() == 2 && indices[0] == 0 {
            let fidx = usize::try_from(indices[1]).ok()?;
            let offsets = field_offsets(module, ctx, elem_ty)?;
            *offsets.get(fidx)? as i128
        } else {
            return None;
        }
    } else {
        return None;
    };

    let base_off = ptr_offset_from(ctx, module, d.operands[0].value, root)?;
    Some(base_off + step_off)
}

#[derive(Clone)]
enum AllocKind {
    Memref { ty: TypeId },
    PtrCall { size_val: ValueId, attrs: Vec<(String, AttrId)> },
}

fn classify_alloc(ctx: &Context, m: &Module, alloc_op: OpId) -> Option<AllocKind> {
    let oname = m.get_string(m.op(alloc_op).name);
    if oname == "memref.alloc"
        && m.op(alloc_op).operands.is_empty()
        && m.op(alloc_op).results.len() == 1
    {
        let ty = m.value(m.op(alloc_op).results[0].0).ty;
        match ctx.get_type(ty.base()) {
            Some(Type::Memref { dims, attrs, .. })
                if !Index::is_valid(attrs)
                    && dims.len() == 1
                    && matches!(dims[0], Dim::Fixed(n) if n > 0 && n <= MAX_PEA_ELEMS) =>
            {
                Some(AllocKind::Memref { ty })
            }
            _ => None,
        }
    } else if oname == "func.call"
        && m.op(alloc_op).results.len() == 1
        && let Some(cal) = callee_name(m, ctx, alloc_op)
        && is_alloc_callee(m.get_ident(cal))
        && let Some(sz_u) = m.op(alloc_op).operands.first()
        && let Some(sz) = const_int(ctx, m, sz_u.value)
        && sz > 0
        && sz <= MAX_PEA_PTR_BYTES
        && matches!(ctx.get_type(m.value(m.op(alloc_op).results[0].0).ty.base()), Some(Type::Ptr))
    {
        let attrs = match ctx.get_attr(m.op(alloc_op).attrs) {
            Some(AttrValue::Dict(items, _)) => {
                items.iter().map(|&(k, v)| (m.get_string(k).to_owned(), v)).collect()
            }
            _ => Vec::new(),
        };
        Some(AllocKind::PtrCall { size_val: sz_u.value, attrs })
    } else {
        None
    }
}

fn run_pea_on_func(ed: &mut Editor<'_>, ctx: &Context, fop: OpId) -> u64 {
    let Some(&reg) = ed.module().op(fop).regions.first() else {
        return 0;
    };
    let blocks: Vec<BlockId> = ed.module().region(reg).blocks.to_vec();
    if blocks.is_empty() {
        return 0;
    }

    let mut count = 0u64;
    for blk in blocks {
        if !ed.module().regions.contains(reg) {
            break;
        }
        let ops_in_blk: Vec<OpId> = ed.module().block_ops(blk).collect();
        for alloc_op in ops_in_blk {
            if !ed.module().ops.contains(alloc_op) {
                continue;
            }
            let Some(kind) = classify_alloc(ctx, ed.module(), alloc_op) else {
                continue;
            };
            // Try structured `affine.if` / `scf.if` PEA first (works even in single-block functions),
            // then flow-sensitive CFG PEA (multi-block diamonds, loops, and branches).
            let did = try_pea_structured_if(ed, ctx, alloc_op, blk, &kind)
                || try_pea_cfg(ed, ctx, reg, alloc_op, blk, &kind);
            if did {
                count += 1;
            }
        }
    }
    count
}

// ============================================================================
// Virtual-object representation shared by CFG and `scf.if` PEA
// ============================================================================

/// A field key inside a virtualized allocation:
/// - For `Memref`: `(elem_index, elem_ty)`
/// - For `PtrCall`: `(byte_offset, val_ty)`
type FieldKey = (i128, TypeId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VirtualVal {
    Existing(ValueId),
    Phi(usize),
}

struct PendingPhi {
    block: BlockId,
    ty: TypeId,
    /// `(pred_block, incoming_virtual_val)` for every CFG predecessor of `block`.
    incoming: Vec<(BlockId, VirtualVal)>,
}

/// Computes `(preds, succs)` for all blocks in `reg`.
fn cfg_maps(
    module: &Module,
    reg: RegionId,
) -> (AHashMap<BlockId, Vec<BlockId>>, AHashMap<BlockId, Vec<BlockId>>) {
    let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    let mut succs: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    for &blk in &module.region(reg).blocks {
        preds.entry(blk).or_default();
        succs.entry(blk).or_default();
    }
    for &blk in &module.region(reg).blocks {
        if let Some(term) = module.block_ops(blk).last() {
            for s in &module.op(term).successors {
                succs.entry(blk).or_default().push(s.block);
                preds.entry(s.block).or_default().push(blk);
            }
        }
    }
    (preds, succs)
}

/// Collects `alloc_val` and all derived GEP values (for `PtrCall`), or just `[alloc_val]` (for `Memref`).
fn collect_tracked_values(
    ed: &Editor<'_>,
    alloc_val: ValueId,
    is_ptr: bool,
) -> (Vec<ValueId>, AHashSet<ValueId>) {
    let mut vals = vec![alloc_val];
    let mut set = AHashSet::new();
    set.insert(alloc_val);
    if !is_ptr {
        return (vals, set);
    }
    let mut i = 0;
    while i < vals.len() {
        let v = vals[i];
        i += 1;
        for u in ed.uses().uses_of(v) {
            let m = ed.module();
            let d = m.op(u.op);
            if m.get_string(d.name) == "llvm.getelementptr"
                && u.slot == UseSlot::Operand(0)
                && let Some(&(res, _)) = d.results.first()
                && set.insert(res)
            {
                vals.push(res);
            }
        }
    }
    (vals, set)
}

/// Checks if any use of `tracked` inside `blk` escapes (cannot be virtualized).
fn block_escapes(
    ctx: &Context,
    m: &Module,
    alloc_val: ValueId,
    tracked: &[ValueId],
    is_ptr: bool,
    blk: BlockId,
    ed: &Editor<'_>,
) -> bool {
    for &v in tracked {
        for u in ed.uses().uses_of(v) {
            if m.op(u.op).parent != blk {
                continue;
            }
            if !is_virtual_use(ctx, m, alloc_val, v, *u, is_ptr) {
                return true;
            }
        }
    }
    false
}

fn is_virtual_use(
    ctx: &Context,
    m: &Module,
    alloc_val: ValueId,
    used_val: ValueId,
    u: UseSite,
    is_ptr: bool,
) -> bool {
    let d = m.op(u.op);
    let oname = m.get_string(d.name);
    if !is_ptr {
        match oname {
            "memref.load" if u.slot == UseSlot::Operand(0) && d.operands.len() == 2 => {
                const_int(ctx, m, d.operands[1].value).is_some()
            }
            "memref.store" if u.slot == UseSlot::Operand(1) && d.operands.len() == 3 => {
                const_int(ctx, m, d.operands[2].value).is_some()
            }
            "memref.dealloc" if u.slot == UseSlot::Operand(0) => true,
            _ => false,
        }
    } else {
        match oname {
            "llvm.getelementptr" if u.slot == UseSlot::Operand(0) => {
                d.results.first().is_some_and(|&(r, _)| ptr_offset_from(ctx, m, r, alloc_val).is_some())
            }
            "llvm.load" if u.slot == UseSlot::Operand(0) && d.operands.len() == 1 => {
                ptr_offset_from(ctx, m, used_val, alloc_val).is_some()
            }
            "llvm.store" if u.slot == UseSlot::Operand(1) && d.operands.len() == 2 => {
                ptr_offset_from(ctx, m, used_val, alloc_val).is_some()
            }
            "func.call"
                if u.slot == UseSlot::Operand(0)
                    && used_val == alloc_val
                    && callee_name(m, ctx, u.op).is_some_and(|c| is_free_callee(m.get_ident(c))) =>
            {
                true
            }
            _ => false,
        }
    }
}

/// Checks whether `blk` has a terminator that accepts `append_successor_arg` cleanly.
fn terminator_supports_block_args(m: &Module, blk: BlockId) -> bool {
    let Some(term) = m.block_ops(blk).last() else {
        return false;
    };
    matches!(m.get_string(m.op(term).name), "cf.br" | "cf.cond_br" | "cf.switch")
}

/// Dry-runs all ops (or ops after `start_after_op`) in `blk` on `state`.
/// Returns `false` if a load reads an uninitialized/untracked field.
#[allow(clippy::too_many_arguments)]
fn dry_run_block(
    ctx: &Context,
    m: &Module,
    blk: BlockId,
    start_after_op: Option<OpId>,
    alloc_val: ValueId,
    tracked_set: &AHashSet<ValueId>,
    is_ptr: bool,
    state: &mut AHashMap<FieldKey, VirtualVal>,
    load_remap: &mut AHashMap<ValueId, VirtualVal>,
    virtual_loads: &mut Vec<(OpId, VirtualVal)>,
    virtual_erases: &mut Vec<OpId>,
    saw_free: &mut bool,
) -> bool {
    let mut started = start_after_op.is_none();
    for op in m.block_ops(blk) {
        if !started {
            if Some(op) == start_after_op {
                started = true;
            }
            continue;
        }
        let d = m.op(op);
        let oname = m.get_string(d.name);
        if !is_ptr {
            if oname == "memref.store" && d.operands.len() == 3 && d.operands[1].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[2].value) else { return false };
                let sv = d.operands[0].value;
                let sv_ty = m.value(sv).ty;
                let vval = load_remap.get(&sv).copied().unwrap_or(VirtualVal::Existing(sv));
                state.retain(|&(k, _), _| k != idx);
                state.insert((idx, sv_ty), vval);
                virtual_erases.push(op);
            } else if oname == "memref.load" && d.operands.len() == 2 && d.operands[0].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[1].value) else { return false };
                let rval = d.results[0].0;
                let rty = m.value(rval).ty;
                let Some(&vval) = state.get(&(idx, rty)) else { return false };
                load_remap.insert(rval, vval);
                virtual_loads.push((op, vval));
            } else if oname == "memref.dealloc" && d.operands.len() == 1 && d.operands[0].value == alloc_val {
                *saw_free = true;
                virtual_erases.push(op);
            }
        } else if oname == "llvm.store" && d.operands.len() == 2 && tracked_set.contains(&d.operands[1].value) {
            let Some(off) = ptr_offset_from(ctx, m, d.operands[1].value, alloc_val) else { return false };
            let sv = d.operands[0].value;
            let sv_ty = m.value(sv).ty;
            let vval = load_remap.get(&sv).copied().unwrap_or(VirtualVal::Existing(sv));
            state.retain(|&(o, _), _| o != off);
            state.insert((off, sv_ty), vval);
            virtual_erases.push(op);
        } else if oname == "llvm.load" && d.operands.len() == 1 && tracked_set.contains(&d.operands[0].value) {
            let Some(off) = ptr_offset_from(ctx, m, d.operands[0].value, alloc_val) else { return false };
            let rval = d.results[0].0;
            let rty = m.value(rval).ty;
            let Some(&vval) = state.get(&(off, rty)) else { return false };
            load_remap.insert(rval, vval);
            virtual_loads.push((op, vval));
        } else if oname == "func.call"
            && d.operands.first().is_some_and(|u| u.value == alloc_val)
            && callee_name(m, ctx, op).is_some_and(|c| is_free_callee(m.get_ident(c)))
        {
            *saw_free = true;
            virtual_erases.push(op);
        }
    }
    true
}

/// Materializes an allocation + sorted field stores right before `anchor`.
fn materialize_before(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    kind: &AllocKind,
    ptr_ty: TypeId,
    fields: &[(FieldKey, ValueId)],
) -> ValueId {
    match kind {
        AllocKind::Memref { ty } => {
            let mat_alloc = ed.create_op_before(ctx, anchor, "memref.alloc", &[], &[*ty], &[]);
            let mat_val = ed.module().op(mat_alloc).results[0].0;
            let index_ty = ctx.intern_type(Type::Index);
            for &((idx, _), sv) in fields {
                let iid = ed.module().intern_int(idx);
                let inner = ctx.intern_attr(AttrValue::Int(iid, TokenSpanIndex::INVALID));
                let typed = ctx.intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: index_ty,
                    span: TokenSpanIndex::INVALID,
                });
                let c_op = ed.create_op_before(
                    ctx,
                    anchor,
                    "arith.constant",
                    &[],
                    &[index_ty],
                    &[("value", typed)],
                );
                let idx_val = ed.module().op(c_op).results[0].0;
                ed.create_op_before(ctx, anchor, "memref.store", &[sv, mat_val, idx_val], &[], &[]);
            }
            mat_val
        }
        AllocKind::PtrCall { size_val, attrs } => {
            let attr_refs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let mat_call = ed.create_op_before(
                ctx,
                anchor,
                "func.call",
                &[*size_val],
                &[ptr_ty],
                &attr_refs,
            );
            let mat_ptr = ed.module().op(mat_call).results[0].0;
            let i8_ty = ctx.intern_type(Type::Integer(8));
            let i64_ty = ctx.intern_type(Type::Integer(64));
            let i8_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));
            for &((off, _), sv) in fields {
                let dst_p = if off == 0 {
                    mat_ptr
                } else {
                    let oid = ed.module().intern_int(off);
                    let inner = ctx.intern_attr(AttrValue::Int(oid, TokenSpanIndex::INVALID));
                    let typed = ctx.intern_attr(AttrValue::Typed {
                        value: inner,
                        ty: i64_ty,
                        span: TokenSpanIndex::INVALID,
                    });
                    let c_op = ed.create_op_before(
                        ctx,
                        anchor,
                        "arith.constant",
                        &[],
                        &[i64_ty],
                        &[("value", typed)],
                    );
                    let off_val = ed.module().op(c_op).results[0].0;
                    let gep = ed.create_op_before(
                        ctx,
                        anchor,
                        "llvm.getelementptr",
                        &[mat_ptr, off_val],
                        &[ptr_ty],
                        &[("elem_type", i8_attr)],
                    );
                    ed.module().op(gep).results[0].0
                };
                ed.create_op_before(ctx, anchor, "llvm.store", &[sv, dst_p], &[], &[]);
            }
            mat_ptr
        }
    }
}

/// Rewrites every use of `alloc_val` whose op lives in `target_blocks` to `mat_val`.
fn rewrite_uses_in_blocks(
    ed: &mut Editor<'_>,
    alloc_val: ValueId,
    mat_val: ValueId,
    target_blocks: &AHashSet<BlockId>,
) {
    let uses: Vec<_> = ed.uses().uses_of(alloc_val).to_vec();
    for u in uses {
        if !target_blocks.contains(&ed.module().op(u.op).parent) {
            continue;
        }
        match u.slot {
            UseSlot::Operand(idx) => {
                ed.set_operand(u.op, idx as usize, mat_val);
            }
            UseSlot::Successor { succ, arg } => {
                let (tgt_blk, mut args) = {
                    let s = &ed.module().op(u.op).successors[succ as usize];
                    (s.block, s.args.iter().map(|a| a.value).collect::<Vec<_>>())
                };
                args[arg as usize] = mat_val;
                ed.retarget_successor(u.op, succ as usize, tgt_blk, &args);
            }
        }
    }
}

// ============================================================================
// 1. Flow-Sensitive CFG PEA (multi-block diamonds, loops, virtual-field phis)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockState {
    Virtual,
    Materialized(BlockId), // dominated by this materialization-point block
    Dead,                  // no use of the allocation here or in any reachable block
}

fn try_pea_cfg(
    ed: &mut Editor<'_>,
    ctx: &Context,
    reg: RegionId,
    alloc_op: OpId,
    alloc_blk: BlockId,
    kind: &AllocKind,
) -> bool {
    let is_ptr = matches!(kind, AllocKind::PtrCall { .. });
    let alloc_val = ed.module().op(alloc_op).results[0].0;
    let ptr_ty = ed.module().value(alloc_val).ty;
    let (tracked, tracked_set) = collect_tracked_values(ed, alloc_val, is_ptr);

    let block_ord: AHashMap<BlockId, usize> = ed
        .module()
        .region(reg)
        .blocks
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, i))
        .collect();
    let (preds, succs) = cfg_maps(ed.module(), reg);

    // 1. Find blocks reachable from `alloc_blk` within `reg`.
    let mut reach: AHashSet<BlockId> = AHashSet::new();
    let mut stack = vec![alloc_blk];
    while let Some(b) = stack.pop() {
        if !reach.insert(b) {
            continue;
        }
        if let Some(ss) = succs.get(&b) {
            for &s in ss {
                if !reach.contains(&s) {
                    stack.push(s);
                }
            }
        }
    }

    // All uses of tracked values must live inside `reach` (top-level CFG blocks of `reg`).
    let mut use_blocks: AHashSet<BlockId> = AHashSet::new();
    for &v in &tracked {
        for u in ed.uses().uses_of(v) {
            let p = ed.module().op(u.op).parent;
            if !reach.contains(&p) {
                return false;
            }
            use_blocks.insert(p);
        }
    }
    if use_blocks.is_empty() {
        return false;
    }

    // `alloc_blk` itself must not escape or free the object.
    if block_escapes(ctx, ed.module(), alloc_val, &tracked, is_ptr, alloc_blk, ed) {
        return false;
    }
    if ed.uses().uses_of(alloc_val).iter().any(|u| {
        let m = ed.module();
        if m.op(u.op).parent != alloc_blk {
            return false;
        }
        let oname = m.get_string(m.op(u.op).name);
        oname == "memref.dealloc"
            || (is_ptr
                && oname == "func.call"
                && callee_name(m, ctx, u.op).is_some_and(|c| is_free_callee(m.get_ident(c))))
    }) {
        return false;
    }

    // 2. Compute `live_blocks`: blocks in `reach` that can reach at least one use in `reach`
    //    without crossing back through `alloc_blk`.
    let mut live_blocks: AHashSet<BlockId> = AHashSet::new();
    let mut rev_stack: Vec<BlockId> = use_blocks.iter().copied().collect();
    while let Some(b) = rev_stack.pop() {
        if !live_blocks.insert(b) || b == alloc_blk {
            continue;
        }
        if let Some(ps) = preds.get(&b) {
            for &p in ps {
                if reach.contains(&p) && !live_blocks.contains(&p) {
                    rev_stack.push(p);
                }
            }
        }
    }

    // 3. Topological sort of `live_blocks` ignoring back-edges targeting `alloc_blk`.
    //    (A loop whose header IS `alloc_blk` has a fresh allocation per iteration, so edges back
    //     to `alloc_blk` are NOT a cycle in the allocation's lifetime!)
    let mut in_deg: AHashMap<BlockId, usize> = AHashMap::new();
    for &b in &live_blocks {
        if b == alloc_blk {
            in_deg.insert(b, 0);
            continue;
        }
        let Some(ps) = preds.get(&b) else { return false };
        // Every predecessor of a live block (other than `alloc_blk`) must also be in `reach`,
        // otherwise `alloc_val` wouldn't dominate `b`.
        if ps.iter().any(|p| !reach.contains(p)) {
            return false;
        }
        let mut uniq_preds: Vec<BlockId> = ps.clone();
        uniq_preds.sort_unstable_by_key(|b| block_ord.get(b).copied().unwrap_or(usize::MAX));
        uniq_preds.dedup();
        in_deg.insert(b, uniq_preds.len());
    }
    let mut topo: Vec<BlockId> = Vec::with_capacity(live_blocks.len());
    let mut ready = vec![alloc_blk];
    while let Some(b) = ready.pop() {
        topo.push(b);
        if let Some(ss) = succs.get(&b) {
            let mut uniq_succs: Vec<BlockId> = ss.clone();
            uniq_succs.sort_unstable_by_key(|b| block_ord.get(b).copied().unwrap_or(usize::MAX));
            uniq_succs.dedup();
            for s in uniq_succs {
                if s == alloc_blk || !live_blocks.contains(&s) {
                    continue;
                }
                if let Some(d) = in_deg.get_mut(&s) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(s);
                    }
                }
            }
        }
    }
    // If a cycle exists inside `live_blocks \ {alloc_blk}`, bail out conservatively.
    if topo.len() != live_blocks.len() {
        return false;
    }

    // 4. Flow-sensitive propagation along `topo`.
    let mut block_state: AHashMap<BlockId, BlockState> = AHashMap::new();
    let mut exit_fields: AHashMap<BlockId, AHashMap<FieldKey, VirtualVal>> = AHashMap::new();
    let mut mat_points: AHashMap<BlockId, AHashMap<FieldKey, VirtualVal>> = AHashMap::new();
    let mut pending_phis: Vec<PendingPhi> = Vec::new();
    let mut load_remap: AHashMap<ValueId, VirtualVal> = AHashMap::new();
    let mut virtual_loads: Vec<(OpId, VirtualVal)> = Vec::new();
    let mut virtual_erases: Vec<OpId> = Vec::new();
    let mut saw_free = false;

    // Entry block (`alloc_blk`)
    let mut entry_state = AHashMap::new();
    if !dry_run_block(
        ctx,
        ed.module(),
        alloc_blk,
        Some(alloc_op),
        alloc_val,
        &tracked_set,
        is_ptr,
        &mut entry_state,
        &mut load_remap,
        &mut virtual_loads,
        &mut virtual_erases,
        &mut saw_free,
    ) {
        return false;
    }
    block_state.insert(alloc_blk, BlockState::Virtual);
    exit_fields.insert(alloc_blk, entry_state);

    for &blk in &topo[1..] {
        let Some(ps_raw) = preds.get(&blk) else { return false };
        let mut ps: Vec<BlockId> = ps_raw.clone();
        ps.sort_unstable_by_key(|b| block_ord.get(b).copied().unwrap_or(usize::MAX));
        ps.dedup();
        if ps.is_empty() {
            return false;
        }

        let all_virtual = ps.iter().all(|p| block_state.get(p) == Some(&BlockState::Virtual));
        let all_mat_same = {
            let first = ps.first().and_then(|p| block_state.get(p)).copied();
            matches!(first, Some(BlockState::Materialized(_)))
                && ps.iter().all(|p| block_state.get(p).copied() == first)
        };
        let esc_here = block_escapes(ctx, ed.module(), alloc_val, &tracked, is_ptr, blk, ed);

        if all_virtual {
            // Merge virtual field states across all predecessors.
            let mut merged: AHashMap<FieldKey, VirtualVal> = AHashMap::new();
            let first_map = &exit_fields[&ps[0]];
            if esc_here && ps.len() > 1 {
                // If materializing at a merge of multiple virtual preds, require identical key sets
                // so we never leave a field half-initialized.
                for &p in &ps[1..] {
                    let pm = &exit_fields[&p];
                    if pm.len() != first_map.len() || !first_map.keys().all(|k| pm.contains_key(k)) {
                        return false;
                    }
                }
            }
            let mut common_keys: Vec<FieldKey> = first_map
                .keys()
                .copied()
                .filter(|k| ps[1..].iter().all(|p| exit_fields[p].contains_key(k)))
                .collect();
            common_keys.sort_unstable();

            for key in common_keys {
                let first_v = exit_fields[&ps[0]][&key];
                let all_same = ps[1..].iter().all(|p| exit_fields[p][&key] == first_v);
                if all_same {
                    merged.insert(key, first_v);
                } else {
                    if !ps.iter().all(|&p| terminator_supports_block_args(ed.module(), p)) {
                        return false;
                    }
                    let phi_id = pending_phis.len();
                    let incoming = ps.iter().map(|&p| (p, exit_fields[&p][&key])).collect();
                    pending_phis.push(PendingPhi { block: blk, ty: key.1, incoming });
                    merged.insert(key, VirtualVal::Phi(phi_id));
                }
            }

            if esc_here {
                // Materialization point!
                if ed.module().block_ops(blk).next().is_none() {
                    return false;
                }
                mat_points.insert(blk, merged);
                block_state.insert(blk, BlockState::Materialized(blk));
            } else {
                // Stays virtual through `blk`!
                if !dry_run_block(
                    ctx,
                    ed.module(),
                    blk,
                    None,
                    alloc_val,
                    &tracked_set,
                    is_ptr,
                    &mut merged,
                    &mut load_remap,
                    &mut virtual_loads,
                    &mut virtual_erases,
                    &mut saw_free,
                ) {
                    return false;
                }
                block_state.insert(blk, BlockState::Virtual);
                exit_fields.insert(blk, merged);
            }
        } else if all_mat_same {
            let Some(&BlockState::Materialized(dom_mat)) = block_state.get(&ps[0]) else {
                unreachable!()
            };
            block_state.insert(blk, BlockState::Materialized(dom_mat));
        } else {
            // Mixed virtual/materialized predecessors on a live block: bail out safely.
            return false;
        }
    }

    // 5. Profitability & soundness check:
    //    - Never erase an allocation that is NOT freed on any virtual path (preserves intentional
    //      leak/allocation-tracking semantics like `leak_loop`).
    //    - Must eliminate allocation on at least one path (either 0 materialization points when
    //      freed on all paths, or at least one virtual path that exits/loops without materializing).
    if !saw_free {
        return false;
    }
    let has_virtual_exit = if mat_points.is_empty() {
        true
    } else {
        topo.iter().any(|&b| {
            if block_state.get(&b) != Some(&BlockState::Virtual) {
                return false;
            }
            let ss = succs.get(&b).map(Vec::as_slice).unwrap_or(&[]);
            ss.is_empty()
                || ss.iter().any(|&s| {
                    s == alloc_blk
                        || !live_blocks.contains(&s)
                        || block_state.get(&s) == Some(&BlockState::Dead)
                })
        })
    };
    if !has_virtual_exit {
        return false;
    }

    // 6. For `PtrCall`: ensure no GEP defined in a `Virtual` block is used directly in a `Materialized` block.
    if is_ptr {
        for &dv in &tracked {
            if dv == alloc_val {
                continue;
            }
            if let ValueDef::OpResult { op } = ed.module().value(dv).def {
                let def_blk = ed.module().op(op).parent;
                if block_state.get(&def_blk) == Some(&BlockState::Virtual)
                    && ed.uses().uses_of(dv).iter().any(|u| {
                        matches!(
                            block_state.get(&ed.module().op(u.op).parent),
                            Some(BlockState::Materialized(_))
                        )
                    })
                {
                    return false;
                }
            }
        }
    }

    // ========================================================================
    // Commit phase!
    // ========================================================================

    // A. Create all virtual-field phi block args (in topological order, so `phi_vals` resolves cleanly).
    let mut phi_vals: Vec<ValueId> = Vec::with_capacity(pending_phis.len());
    for phi in &pending_phis {
        let arg_val = ed.add_block_arg(phi.block, phi.ty);
        phi_vals.push(arg_val);
    }
    let resolve = |vv: VirtualVal, phi_vals: &[ValueId]| -> ValueId {
        match vv {
            VirtualVal::Existing(v) => v,
            VirtualVal::Phi(id) => phi_vals[id],
        }
    };
    for phi in &pending_phis {
        for &(pred_blk, vv) in &phi.incoming {
            let val = resolve(vv, &phi_vals);
            let Some(term) = ed.module().block_ops(pred_blk).last() else { continue };
            let matching_succs: Vec<usize> = ed
                .module()
                .op(term)
                .successors
                .iter()
                .enumerate()
                .filter_map(|(i, s)| (s.block == phi.block).then_some(i))
                .collect();
            for succ_idx in matching_succs {
                ed.append_successor_arg(term, succ_idx, val);
            }
        }
    }

    // B. Replace all virtual loads with resolved SSA values and erase the loads.
    for (lop, vv) in virtual_loads {
        let resolved = resolve(vv, &phi_vals);
        let res = ed.module().op(lop).results[0].0;
        ed.replace_all_uses(res, resolved);
        ed.erase_op(lop);
    }

    // C. Erase all virtual stores and virtual frees/deallocs.
    for op in virtual_erases {
        if ed.module().ops.contains(op) {
            ed.erase_op(op);
        }
    }

    // D. Erase now-dead GEPs in `Virtual` blocks in reverse order.
    if is_ptr {
        for &dv in tracked.iter().rev() {
            if dv == alloc_val {
                continue;
            }
            if let ValueDef::OpResult { op } = ed.module().value(dv).def
                && ed.module().ops.contains(op)
                && block_state.get(&ed.module().op(op).parent) == Some(&BlockState::Virtual)
                && ed.uses().uses_of(dv).is_empty()
            {
                ed.erase_op(op);
            }
        }
    }

    // E. Materialize at each materialization point and rewrite uses in its dominated `Materialized` blocks.
    let mut mat_entries: Vec<(BlockId, AHashMap<FieldKey, VirtualVal>)> = mat_points.into_iter().collect();
    mat_entries.sort_by_key(|&(b, _)| block_ord.get(&b).copied().unwrap_or(usize::MAX));
    for (mat_blk, state) in mat_entries {
        let Some(first_op) = ed.module().block_ops(mat_blk).next() else { continue };
        let mut fields: Vec<(FieldKey, ValueId)> = state
            .into_iter()
            .map(|(k, vv)| (k, resolve(vv, &phi_vals)))
            .collect();
        fields.sort_by_key(|&((off, _), _)| off);
        let mat_val = materialize_before(ed, ctx, first_op, kind, ptr_ty, &fields);

        let target_blocks: AHashSet<BlockId> = block_state
            .iter()
            .filter_map(|(&b, &st)| (st == BlockState::Materialized(mat_blk)).then_some(b))
            .collect();
        rewrite_uses_in_blocks(ed, alloc_val, mat_val, &target_blocks);
    }

    // F. Erase original allocation if all uses are gone!
    if ed.uses().uses_of(alloc_val).is_empty() {
        ed.erase_op(alloc_op);
    }
    true
}

// ============================================================================
// 2. Structured `scf.if` PEA (single-block function with escaping/hot branches)
// ============================================================================

fn try_pea_structured_if(
    ed: &mut Editor<'_>,
    ctx: &Context,
    alloc_op: OpId,
    alloc_blk: BlockId,
    kind: &AllocKind,
) -> bool {
    let is_ptr = matches!(kind, AllocKind::PtrCall { .. });
    let alloc_val = ed.module().op(alloc_op).results[0].0;
    let ptr_ty = ed.module().value(alloc_val).ty;
    let (tracked, tracked_set) = collect_tracked_values(ed, alloc_val, is_ptr);

    // Find a unique `affine.if` / `scf.if` inside `alloc_blk` (after `alloc_op`) whose 2 single-block
    // regions hold all non-`alloc_blk` uses of `tracked`.
    let mut if_op_opt: Option<OpId> = None;
    let mut then_blk = BlockId::INVALID;
    let mut else_blk = BlockId::INVALID;
    {
        let m = ed.module();
        let mut seen_alloc = false;
        for op in m.block_ops(alloc_blk) {
            if op == alloc_op {
                seen_alloc = true;
                continue;
            }
            if !seen_alloc {
                continue;
            }
            let oname = m.get_string(m.op(op).name);
            if matches!(oname, "affine.if" | "scf.if") && m.op(op).regions.len() == 2 {
                let r0 = m.op(op).regions[0];
                let r1 = m.op(op).regions[1];
                if m.region(r0).blocks.len() == 1 && m.region(r1).blocks.len() == 1 {
                    let b0 = m.region(r0).blocks[0];
                    let b1 = m.region(r1).blocks[0];
                    let used_inside = tracked.iter().any(|&v| {
                        ed.uses().uses_of(v).iter().any(|u| {
                            let p = m.op(u.op).parent;
                            p == b0 || p == b1
                        })
                    });
                    if used_inside {
                        if if_op_opt.is_some() {
                            return false;
                        }
                        if_op_opt = Some(op);
                        then_blk = b0;
                        else_blk = b1;
                    }
                }
            }
        }
    }
    let Some(if_op) = if_op_opt else { return false };

    // Every use of `tracked` must lie in `alloc_blk` BEFORE `if_op`, or inside `then_blk` / `else_blk`.
    {
        let m = ed.module();
        let mut before_if: AHashSet<OpId> = AHashSet::new();
        for op in m.block_ops(alloc_blk) {
            if op == if_op {
                break;
            }
            before_if.insert(op);
        }
        for &v in &tracked {
            for u in ed.uses().uses_of(v) {
                let p = m.op(u.op).parent;
                if p == alloc_blk {
                    if !before_if.contains(&u.op) {
                        return false;
                    }
                } else if p != then_blk && p != else_blk {
                    return false;
                }
            }
        }
    }

    if block_escapes(ctx, ed.module(), alloc_val, &tracked, is_ptr, alloc_blk, ed) {
        return false;
    }

    let esc_then = block_escapes(ctx, ed.module(), alloc_val, &tracked, is_ptr, then_blk, ed);
    let esc_else = block_escapes(ctx, ed.module(), alloc_val, &tracked, is_ptr, else_blk, ed);
    if esc_then == esc_else {
        return false;
    }
    let (esc_blk, hot_blk) = if esc_then { (then_blk, else_blk) } else { (else_blk, then_blk) };

    if is_ptr {
        for &dv in &tracked {
            if dv == alloc_val {
                continue;
            }
            if let ValueDef::OpResult { op } = ed.module().value(dv).def
                && ed.module().op(op).parent == alloc_blk
                && ed.uses().uses_of(dv).iter().any(|u| ed.module().op(u.op).parent == esc_blk)
            {
                return false;
            }
        }
    }

    let mut init_state: AHashMap<FieldKey, VirtualVal> = AHashMap::new();
    let mut load_remap: AHashMap<ValueId, VirtualVal> = AHashMap::new();
    let mut virtual_loads: Vec<(OpId, VirtualVal)> = Vec::new();
    let mut virtual_erases: Vec<OpId> = Vec::new();
    let mut saw_free = false;
    if !dry_run_block(
        ctx,
        ed.module(),
        alloc_blk,
        Some(alloc_op),
        alloc_val,
        &tracked_set,
        is_ptr,
        &mut init_state,
        &mut load_remap,
        &mut virtual_loads,
        &mut virtual_erases,
        &mut saw_free,
    ) {
        return false;
    }
    let mut hot_state = init_state.clone();
    if !dry_run_block(
        ctx,
        ed.module(),
        hot_blk,
        None,
        alloc_val,
        &tracked_set,
        is_ptr,
        &mut hot_state,
        &mut load_remap,
        &mut virtual_loads,
        &mut virtual_erases,
        &mut saw_free,
    ) {
        return false;
    }
    if !saw_free {
        return false;
    }

    let Some(first_esc_op) = ed.module().block_ops(esc_blk).next() else {
        return false;
    };

    for (lop, vv) in virtual_loads {
        let VirtualVal::Existing(v) = vv else { unreachable!() };
        let res = ed.module().op(lop).results[0].0;
        ed.replace_all_uses(res, v);
        ed.erase_op(lop);
    }
    for op in virtual_erases {
        if ed.module().ops.contains(op) {
            ed.erase_op(op);
        }
    }
    if is_ptr {
        for &dv in tracked.iter().rev() {
            if dv == alloc_val {
                continue;
            }
            if let ValueDef::OpResult { op } = ed.module().value(dv).def
                && ed.module().ops.contains(op)
                && (ed.module().op(op).parent == alloc_blk || ed.module().op(op).parent == hot_blk)
                && ed.uses().uses_of(dv).is_empty()
            {
                ed.erase_op(op);
            }
        }
    }

    let mut fields: Vec<(FieldKey, ValueId)> = init_state
        .into_iter()
        .map(|(k, vv)| match vv {
            VirtualVal::Existing(v) => (k, v),
            VirtualVal::Phi(_) => unreachable!(),
        })
        .collect();
    fields.sort_by_key(|&((off, _), _)| off);
    let mat_val = materialize_before(ed, ctx, first_esc_op, kind, ptr_ty, &fields);

    let mut esc_set = AHashSet::new();
    esc_set.insert(esc_blk);
    rewrite_uses_in_blocks(ed, alloc_val, mat_val, &esc_set);

    if ed.uses().uses_of(alloc_val).is_empty() {
        ed.erase_op(alloc_op);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::pass::{PassManager, PassTarget, Pipeline};
    use crate::vm::{Value, Vm};

    fn run_pea(src: &str) -> String {
        let mut out = crate::testing::convert::run(src);
        assert!(out.diagnostics.is_empty(), "convert failed:\n{}", out.diagnostics);
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(PeaPass);
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
        let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&out.ctx, &mut out.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("pea failed:\n{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&out.ctx, &out.module)
            .unwrap();
        text
    }

    #[test]
    fn pea_virtualizes_hot_path_and_sinks_memref_alloc_to_cold_escape_branch() {
        let src = r#"
func.func @report_err(%box: memref<2xi64> {own}) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.load %box[%c0] : memref<2xi64>
  %b = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @check(%x: i64, %y: i64, %err: i1) -> i64 {
  %box = memref.alloc() : memref<2xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  memref.store %x, %box[%c0] : memref<2xi64>
  memref.store %y, %box[%c1] : memref<2xi64>
  cf.cond_br %err, ^cold, ^hot
^cold:
  %e = func.call @report_err(%box) : (memref<2xi64>) -> i64
  func.return %e : i64
^hot:
  %v0 = memref.load %box[%c0] : memref<2xi64>
  %v1 = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %diff = arith.subi %v0, %v1 : i64
  func.return %diff : i64
}
"#;
        let out = run_pea(src);
        let check = &out[out.find("func.func @check").unwrap()..];
        let cold_s = check.find("^cold:").unwrap();
        let hot_s = check.find("^hot:").unwrap();
        let entry_part = &check[..cold_s];
        let cold_part = &check[cold_s..hot_s];
        let hot_part = &check[hot_s..];

        assert!(!entry_part.contains("memref.alloc"), "entry block must not allocate:\n{check}");
        assert!(!entry_part.contains("memref.store"), "entry block must not store:\n{check}");
        assert!(cold_part.contains("memref.alloc"), "cold escape block must materialize alloc:\n{check}");
        assert_eq!(cold_part.matches("memref.store").count(), 2, "cold block must replay both field stores:\n{check}");
        assert!(!hot_part.contains("memref.load"), "hot path must be scalar-replaced:\n{check}");
        assert!(!hot_part.contains("memref.dealloc"), "hot path must not dealloc:\n{check}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("check", &[Value::Int(30), Value::Int(12), Value::Int(0)]).unwrap(), Value::Int(18));
        assert_eq!(vm.call("check", &[Value::Int(30), Value::Int(12), Value::Int(1)]).unwrap(), Value::Int(42));
    }

    #[test]
    fn pea_virtualizes_hot_path_and_sinks_dark_alloc_ptr_to_cold_escape_branch() {
        let src = r#"
func.func private @dark_alloc(i64) -> !llvm.ptr
func.func private @dark_free(!llvm.ptr, i64)
func.func private @log_box(!llvm.ptr) -> i64

func.func @maybe_log(%x: i64, %y: i64, %cold_flag: i1) -> i64 {
  %c16 = arith.constant 16 : i64
  %c8 = arith.constant 8 : i64
  %box = func.call @dark_alloc(%c16) : (i64) -> !llvm.ptr
  %p1 = llvm.getelementptr %box[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  llvm.store %x, %box : i64, !llvm.ptr
  llvm.store %y, %p1 : i64, !llvm.ptr
  cf.cond_br %cold_flag, ^cold, ^hot
^cold:
  %e = func.call @log_box(%box) : (!llvm.ptr) -> i64
  func.return %e : i64
^hot:
  %v0 = llvm.load %box : !llvm.ptr -> i64
  %v1 = llvm.load %p1 : !llvm.ptr -> i64
  func.call @dark_free(%box, %c16) : (!llvm.ptr, i64) -> ()
  %sum = arith.addi %v0, %v1 : i64
  func.return %sum : i64
}
"#;
        let out = run_pea(src);
        let f = &out[out.find("func.func @maybe_log").unwrap()..];
        let cold_s = f.find("^cold:").unwrap();
        let hot_s = f.find("^hot:").unwrap();
        let entry_part = &f[..cold_s];
        let cold_part = &f[cold_s..hot_s];
        let hot_part = &f[hot_s..];

        assert!(!entry_part.contains("func.call @dark_alloc"), "entry must not allocate:\n{f}");
        assert!(cold_part.contains("func.call @dark_alloc"), "cold must materialize alloc:\n{f}");
        assert_eq!(cold_part.matches("llvm.store").count(), 2, "cold must replay both stores:\n{f}");
        assert!(!hot_part.contains("llvm.load") && !hot_part.contains("dark_free"), "hot must be pure registers:\n{f}");
    }

    #[test]
    fn pea_diamond_with_virtual_field_phi_and_cold_escape() {
        let src = r#"
func.func @report_err(%box: memref<2xi64> {own}) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.load %box[%c0] : memref<2xi64>
  %b = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @diamond(%x: i64, %y: i64, %z: i64, %take_left: i1, %err: i1) -> i64 {
  %box = memref.alloc() : memref<2xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  memref.store %x, %box[%c0] : memref<2xi64>
  memref.store %y, %box[%c1] : memref<2xi64>
  cf.cond_br %take_left, ^left, ^right
^left:
  memref.store %z, %box[%c0] : memref<2xi64>
  cf.br ^merge
^right:
  cf.cond_br %err, ^cold, ^right_ok
^cold:
  %e = func.call @report_err(%box) : (memref<2xi64>) -> i64
  func.return %e : i64
^right_ok:
  cf.br ^merge
^merge:
  %v0 = memref.load %box[%c0] : memref<2xi64>
  %v1 = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %diff = arith.subi %v0, %v1 : i64
  func.return %diff : i64
}
"#;
        let out = run_pea(src);
        let f = &out[out.find("func.func @diamond").unwrap()..];
        let cold_s = f.find("^cold:").unwrap();
        let right_ok_s = f.find("^right_ok:").unwrap();
        let entry_part = &f[..cold_s];
        let cold_part = &f[cold_s..right_ok_s];
        let merge_part = &f[right_ok_s..];

        assert!(!entry_part.contains("memref.alloc"), "entry must not allocate:\n{f}");
        assert!(cold_part.contains("memref.alloc"), "cold must materialize alloc:\n{f}");
        assert!(!merge_part.contains("memref.load") && !merge_part.contains("memref.dealloc"), "merge must use virtual phi:\n{f}");
        assert!(merge_part.contains("^merge("), "merge should receive virtual-field block arg:\n{f}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        // take_left=1: z - y = 100 - 12 = 88
        assert_eq!(vm.call("diamond", &[Value::Int(30), Value::Int(12), Value::Int(100), Value::Int(1), Value::Int(0)]).unwrap(), Value::Int(88));
        // take_left=0, err=0: x - y = 30 - 12 = 18
        assert_eq!(vm.call("diamond", &[Value::Int(30), Value::Int(12), Value::Int(100), Value::Int(0), Value::Int(0)]).unwrap(), Value::Int(18));
        // take_left=0, err=1: report_err(x, y) = 30 + 12 = 42
        assert_eq!(vm.call("diamond", &[Value::Int(30), Value::Int(12), Value::Int(100), Value::Int(0), Value::Int(1)]).unwrap(), Value::Int(42));
    }

    #[test]
    fn pea_typed_struct_gep_partial_escape() {
        let src = r#"
func.func private @dark_alloc(i64) -> !llvm.ptr
func.func private @dark_free(!llvm.ptr, i64)
func.func private @log_box(!llvm.ptr) -> i64

func.func @typed_box(%x: i64, %y: i64, %cold_flag: i1) -> i64 {
  %c16 = arith.constant 16 : i64
  %box = func.call @dark_alloc(%c16) : (i64) -> !llvm.ptr
  %px = llvm.getelementptr %box[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<x: i64, y: i64>
  %py = llvm.getelementptr %box[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<x: i64, y: i64>
  llvm.store %x, %px : i64, !llvm.ptr
  llvm.store %y, %py : i64, !llvm.ptr
  cf.cond_br %cold_flag, ^cold, ^hot
^cold:
  %e = func.call @log_box(%box) : (!llvm.ptr) -> i64
  func.return %e : i64
^hot:
  %v0 = llvm.load %px : !llvm.ptr -> i64
  %v1 = llvm.load %py : !llvm.ptr -> i64
  func.call @dark_free(%box, %c16) : (!llvm.ptr, i64) -> ()
  %sum = arith.addi %v0, %v1 : i64
  func.return %sum : i64
}
"#;
        let out = run_pea(src);
        let f = &out[out.find("func.func @typed_box").unwrap()..];
        let cold_s = f.find("^cold:").unwrap();
        let hot_s = f.find("^hot:").unwrap();
        assert!(!f[..cold_s].contains("func.call @dark_alloc"), "entry must not allocate:\n{f}");
        assert!(f[cold_s..hot_s].contains("func.call @dark_alloc"), "cold must materialize alloc:\n{f}");
        assert!(!f[hot_s..].contains("llvm.load") && !f[hot_s..].contains("dark_free"), "hot must be pure registers:\n{f}");
    }

    #[test]
    fn pea_inside_loop_eliminates_hot_iteration_alloc() {
        let src = r#"
func.func @report_err(%box: memref<2xi64> {own}) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.load %box[%c0] : memref<2xi64>
  %b = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @scan(%n: i64, %bad: i64) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %ci0 = arith.constant 0 : index
  %ci1 = arith.constant 1 : index
  cf.br ^loop(%c0, %c0 : i64, i64)
^loop(%i: i64, %acc: i64):
  %box = memref.alloc() : memref<2xi64>
  memref.store %i, %box[%ci0] : memref<2xi64>
  memref.store %acc, %box[%ci1] : memref<2xi64>
  %is_bad = arith.cmpi eq, %i, %bad : i64
  cf.cond_br %is_bad, ^cold_err, ^hot_step
^cold_err:
  %e = func.call @report_err(%box) : (memref<2xi64>) -> i64
  func.return %e : i64
^hot_step:
  %vi = memref.load %box[%ci0] : memref<2xi64>
  %va = memref.load %box[%ci1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %next_acc = arith.addi %va, %vi : i64
  %next_i = arith.addi %i, %c1 : i64
  %more = arith.cmpi slt, %next_i, %n : i64
  cf.cond_br %more, ^loop(%next_i, %next_acc : i64, i64), ^done
^done:
  func.return %next_acc : i64
}
"#;
        let out = run_pea(src);
        let f = &out[out.find("func.func @scan").unwrap()..];
        let cold_s = f.find("^cold_err:").unwrap();
        let hot_s = f.find("^hot_step:").unwrap();
        assert!(!f[..cold_s].contains("memref.alloc"), "loop header must not allocate:\n{f}");
        assert!(f[cold_s..hot_s].contains("memref.alloc"), "cold_err must materialize alloc:\n{f}");
        assert!(!f[hot_s..].contains("memref.load") && !f[hot_s..].contains("memref.dealloc"), "hot_step must be allocation-free:\n{f}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        // No error hit: 0+1+2+3+4 = 10
        assert_eq!(vm.call("scan", &[Value::Int(5), Value::Int(99)]).unwrap(), Value::Int(10));
        // Error hit at i=3 (acc=0+1+2=3): report_err(3, 3) = 6
        assert_eq!(vm.call("scan", &[Value::Int(5), Value::Int(3)]).unwrap(), Value::Int(6));
    }

    #[test]
    fn pea_affine_if_sinks_alloc_to_escaping_branch() {
        let src = r#"
func.func @report_err(%box: memref<2xi64> {own}) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = memref.load %box[%c0] : memref<2xi64>
  %b = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}

func.func @check_if(%x: i64, %y: i64, %k: index) -> i64 {
  %box = memref.alloc() : memref<2xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  memref.store %x, %box[%c0] : memref<2xi64>
  memref.store %y, %box[%c1] : memref<2xi64>
  %res = affine.if #affine.set<(d0) : (d0 == 0)>(%k) -> (i64) {
    %e = func.call @report_err(%box) : (memref<2xi64>) -> i64
    affine.yield %e : i64
  } else {
    %v0 = memref.load %box[%c0] : memref<2xi64>
    %v1 = memref.load %box[%c1] : memref<2xi64>
    memref.dealloc %box : memref<2xi64>
    %diff = arith.subi %v0, %v1 : i64
    affine.yield %diff : i64
  }
  func.return %res : i64
}
"#;
        let out = run_pea(src);
        let f = &out[out.find("func.func @check_if").unwrap()..];
        let if_s = f.find("affine.if").unwrap();
        let else_s = f.find("else").unwrap();
        assert!(!f[..if_s].contains("memref.alloc"), "must not allocate before affine.if:\n{f}");
        assert!(f[if_s..else_s].contains("memref.alloc"), "then branch must materialize alloc:\n{f}");
        assert!(!f[else_s..].contains("memref.load") && !f[else_s..].contains("memref.dealloc"), "else branch must be pure registers:\n{f}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("check_if", &[Value::Int(30), Value::Int(12), Value::Int(1)]).unwrap(), Value::Int(18));
        assert_eq!(vm.call("check_if", &[Value::Int(30), Value::Int(12), Value::Int(0)]).unwrap(), Value::Int(42));
    }

    #[test]
    fn pea_full_diamond_no_escape_eliminates_alloc_completely() {
        let src = r#"
func.func @no_escape_diamond(%x: i64, %y: i64, %z: i64, %c: i1) -> i64 {
  %box = memref.alloc() : memref<2xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  memref.store %x, %box[%c0] : memref<2xi64>
  memref.store %y, %box[%c1] : memref<2xi64>
  cf.cond_br %c, ^a, ^b
^a:
  memref.store %z, %box[%c0] : memref<2xi64>
  cf.br ^m
^b:
  memref.store %z, %box[%c1] : memref<2xi64>
  cf.br ^m
^m:
  %v0 = memref.load %box[%c0] : memref<2xi64>
  %v1 = memref.load %box[%c1] : memref<2xi64>
  memref.dealloc %box : memref<2xi64>
  %r = arith.addi %v0, %v1 : i64
  func.return %r : i64
}
"#;
        let out = run_pea(src);
        assert!(!out.contains("memref.alloc"), "non-escaping diamond must remove alloc completely:\n{out}");
        assert!(!out.contains("memref.dealloc"), "non-escaping diamond must remove dealloc completely:\n{out}");
        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("no_escape_diamond", &[Value::Int(10), Value::Int(20), Value::Int(100), Value::Int(1)]).unwrap(), Value::Int(120));
        assert_eq!(vm.call("no_escape_diamond", &[Value::Int(10), Value::Int(20), Value::Int(100), Value::Int(0)]).unwrap(), Value::Int(110));
    }
}
