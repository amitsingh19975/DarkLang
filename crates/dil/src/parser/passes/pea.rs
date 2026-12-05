//! `pea`: Partial Escape Analysis (GraalVM / HotSpot).
//!
//! Keeps a freshly allocated object virtualized (scalar-replaced in SSA registers) along
//! non-escaping hot paths and sinks/materializes the real heap allocation + field stores
//! **only** onto the cold escaping branch(es):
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
//! Supports both fixed-size `memref.alloc()` and constant-size pointer allocations
//! (`func.call @malloc` / `@dark_alloc` / `@alloc` with `llvm.getelementptr` + `llvm.load`/`store`).

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSlot},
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
    if module.get_string(module.op(op).name) != "arith.constant" {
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

fn ptr_offset_from(ctx: &Context, module: &Module, ptr: ValueId, root: ValueId) -> Option<i128> {
    if ptr == root {
        return Some(0);
    }
    let ValueDef::OpResult { op } = module.value(ptr).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "llvm.getelementptr" {
        return None;
    }
    let d = module.op(op);
    if d.operands.len() != 2 {
        return None;
    }
    let elem_is_i8 = match ctx.get_attr(d.attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let ek = module.attr_key("elem_type");
            items.iter().find(|(k, _)| *k == ek).is_some_and(|(_, v)| {
                matches!(
                    ctx.get_attr(*v),
                    Some(AttrValue::Type(t, _)) if matches!(ctx.get_type(t.base()), Some(Type::Integer(8)))
                )
            })
        }
        _ => false,
    };
    if !elem_is_i8 {
        return None;
    }
    let off = const_int(ctx, module, d.operands[1].value)?;
    let base_off = ptr_offset_from(ctx, module, d.operands[0].value, root)?;
    Some(base_off + off)
}

/// Computes predecessors for each block in `reg`.
fn block_preds(module: &Module, reg: crate::parser::ir::ids::RegionId) -> AHashMap<BlockId, Vec<BlockId>> {
    let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    for &blk in &module.region(reg).blocks {
        preds.entry(blk).or_default();
    }
    for &blk in &module.region(reg).blocks {
        for op in module.block_ops(blk) {
            for succ in &module.op(op).successors {
                preds.entry(succ.block).or_default().push(blk);
            }
        }
    }
    preds
}

/// Collects all blocks reachable from `start` ONLY through blocks whose predecessors all lie inside the set
/// (i.e. blocks strictly dominated by `start` in this single-predecessor branch region).
fn exclusive_subregion(
    module: &Module,
    start: BlockId,
    preds: &AHashMap<BlockId, Vec<BlockId>>,
) -> AHashSet<BlockId> {
    let mut owned = AHashSet::new();
    owned.insert(start);
    let mut changed = true;
    while changed {
        changed = false;
        let current: Vec<BlockId> = owned.iter().copied().collect();
        for blk in current {
            for op in module.block_ops(blk) {
                for succ in &module.op(op).successors {
                    let s = succ.block;
                    if !owned.contains(&s)
                        && let Some(ps) = preds.get(&s)
                        && !ps.is_empty()
                        && ps.iter().all(|p| owned.contains(p))
                    {
                        owned.insert(s);
                        changed = true;
                    }
                }
            }
        }
    }
    owned
}

#[derive(Clone)]
enum AllocKind {
    Memref { ty: TypeId },
    PtrCall { size_val: ValueId, attrs: Vec<(String, crate::parser::ir::ids::AttrId)> },
}

fn run_pea_on_func(ed: &mut Editor<'_>, ctx: &Context, fop: OpId) -> u64 {
    let Some(&reg) = ed.module().op(fop).regions.first() else {
        return 0;
    };
    let blocks: Vec<BlockId> = ed.module().region(reg).blocks.to_vec();
    if blocks.len() < 3 {
        return 0;
    }

    let mut count = 0u64;
    for blk in blocks {
        if !ed.module().regions.contains(reg) {
            break;
        }
        // Check if `blk` ends in `cf.cond_br` with 2 distinct successors whose sole predecessor is `blk`.
        let branch_succs = {
            let m = ed.module();
            let preds = block_preds(m, reg);
            let Some(term) = m.block_ops(blk).last() else { continue };
            if m.get_string(m.op(term).name) != "cf.cond_br" || m.op(term).successors.len() != 2 {
                continue;
            }
            let s0 = m.op(term).successors[0].block;
            let s1 = m.op(term).successors[1].block;
            if s0 == s1 || s0 == blk || s1 == blk {
                continue;
            }
            let p0_ok = preds.get(&s0).is_some_and(|p| p.len() == 1 && p[0] == blk);
            let p1_ok = preds.get(&s1).is_some_and(|p| p.len() == 1 && p[0] == blk);
            if !p0_ok || !p1_ok {
                continue;
            }
            let r0 = exclusive_subregion(m, s0, &preds);
            let r1 = exclusive_subregion(m, s1, &preds);
            // Require disjoint subregions (no shared merge block reading the virtual object).
            if r0.iter().any(|b| r1.contains(b)) {
                continue;
            }
            (s0, r0, s1, r1)
        };

        let ops_in_blk: Vec<OpId> = ed.module().block_ops(blk).collect();
        for alloc_op in ops_in_blk {
            if !ed.module().ops.contains(alloc_op) {
                continue;
            }
            let kind_opt = {
                let m = ed.module();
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
                        Some(AttrValue::Dict(items, _)) => items
                            .iter()
                            .map(|&(k, v)| (m.get_string(k).to_owned(), v))
                            .collect(),
                        _ => Vec::new(),
                    };
                    Some(AllocKind::PtrCall { size_val: sz_u.value, attrs })
                } else {
                    None
                }
            };
            let Some(kind) = kind_opt else { continue };
            let (s0, ref r0, s1, ref r1) = branch_succs;
            let did = match kind {
                AllocKind::Memref { ty } => try_pea_memref(ed, ctx, alloc_op, blk, ty, s0, r0, s1, r1),
                AllocKind::PtrCall { size_val, attrs } => {
                    try_pea_ptr(ed, ctx, alloc_op, blk, size_val, &attrs, s0, r0, s1, r1)
                }
            };
            if did {
                count += 1;
            }
        }
    }
    count
}

/// Classifies all uses of a `memref.alloc` `%m` inside a block set as either:
/// - `VirtualOnly` (only constant-index `memref.load`, `memref.store`, `memref.dealloc`), or
/// - `Escapes` (at least one other use: call, return, dynamic index, store-of-memref, etc.).
fn memref_branch_escapes(
    ctx: &Context,
    module: &Module,
    _val: ValueId,
    region_blocks: &AHashSet<BlockId>,
    uses: &[crate::parser::pass::UseSite],
) -> bool {
    for u in uses {
        let op = u.op;
        if !region_blocks.contains(&module.op(op).parent) {
            continue;
        }
        let oname = module.get_string(module.op(op).name);
        match oname {
            "memref.load" if u.slot == UseSlot::Operand(0) && module.op(op).operands.len() == 2 => {
                if const_int(ctx, module, module.op(op).operands[1].value).is_none() {
                    return true;
                }
            }
            "memref.store" if u.slot == UseSlot::Operand(1) && module.op(op).operands.len() == 3 => {
                if const_int(ctx, module, module.op(op).operands[2].value).is_none() {
                    return true;
                }
            }
            "memref.dealloc" if u.slot == UseSlot::Operand(0) => {}
            _ => return true,
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_pea_memref(
    ed: &mut Editor<'_>,
    ctx: &Context,
    alloc_op: OpId,
    alloc_blk: BlockId,
    mem_ty: TypeId,
    s0: BlockId,
    r0: &AHashSet<BlockId>,
    s1: BlockId,
    r1: &AHashSet<BlockId>,
) -> bool {
    let alloc_val = ed.module().op(alloc_op).results[0].0;
    let all_uses: Vec<_> = ed.uses().uses_of(alloc_val).to_vec();
    if all_uses.is_empty() {
        return false;
    }

    // Every use of `alloc_val` MUST lie in `alloc_blk`, `r0`, or `r1` (no outside uses!).
    for u in &all_uses {
        let p = ed.module().op(u.op).parent;
        if p != alloc_blk && !r0.contains(&p) && !r1.contains(&p) {
            return false;
        }
    }
    // Uses in `alloc_blk` must be purely virtualizable (constant-index load/store only, no dealloc/escape).
    let mut alloc_blk_set = AHashSet::new();
    alloc_blk_set.insert(alloc_blk);
    if memref_branch_escapes(ctx, ed.module(), alloc_val, &alloc_blk_set, &all_uses) {
        return false;
    }
    if all_uses
        .iter()
        .any(|u| ed.module().op(u.op).parent == alloc_blk && ed.module().get_string(ed.module().op(u.op).name) == "memref.dealloc")
    {
        return false;
    }

    let esc0 = memref_branch_escapes(ctx, ed.module(), alloc_val, r0, &all_uses);
    let esc1 = memref_branch_escapes(ctx, ed.module(), alloc_val, r1, &all_uses);
    // PEA applies ONLY when one branch escapes and the other does NOT!
    if esc0 == esc1 {
        return false;
    }
    // On the non-escaping branch, only scalar-replace single-block hot paths for simplicity & soundness.
    let (esc_head, esc_set, hot_head, hot_set) = if esc0 { (s0, r0, s1, r1) } else { (s1, r1, s0, r0) };
    if hot_set.len() != 1 {
        return false;
    }

    // Dry-run virtual state through `alloc_blk` and `hot_head`: every load must find a tracked value!
    let mut init_state: AHashMap<i128, (ValueId, ValueId)> = AHashMap::new(); // idx -> (idx_val, stored_val)
    let mut blk_loads: Vec<(OpId, ValueId)> = Vec::new();
    let mut blk_stores: Vec<OpId> = Vec::new();
    {
        let m = ed.module();
        let mut after_alloc = false;
        for op in m.block_ops(alloc_blk) {
            if op == alloc_op {
                after_alloc = true;
                continue;
            }
            if !after_alloc {
                continue;
            }
            let d = m.op(op);
            let oname = m.get_string(d.name);
            if oname == "memref.store" && d.operands.len() == 3 && d.operands[1].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[2].value) else { return false };
                init_state.insert(idx, (d.operands[2].value, d.operands[0].value));
                blk_stores.push(op);
            } else if oname == "memref.load" && d.operands.len() == 2 && d.operands[0].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[1].value) else { return false };
                let Some(&(_, v)) = init_state.get(&idx) else { return false };
                blk_loads.push((op, v));
            }
        }
    }

    let mut hot_state = init_state.clone();
    let mut hot_loads: Vec<(OpId, ValueId)> = Vec::new();
    let mut hot_erase: Vec<OpId> = Vec::new();
    {
        let m = ed.module();
        for op in m.block_ops(hot_head) {
            let d = m.op(op);
            let oname = m.get_string(d.name);
            if oname == "memref.store" && d.operands.len() == 3 && d.operands[1].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[2].value) else { return false };
                hot_state.insert(idx, (d.operands[2].value, d.operands[0].value));
                hot_erase.push(op);
            } else if oname == "memref.load" && d.operands.len() == 2 && d.operands[0].value == alloc_val {
                let Some(idx) = const_int(ctx, m, d.operands[1].value) else { return false };
                let Some(&(_, v)) = hot_state.get(&idx) else { return false };
                hot_loads.push((op, v));
            } else if oname == "memref.dealloc" && d.operands.len() == 1 && d.operands[0].value == alloc_val {
                hot_erase.push(op);
            }
        }
    }

    // Apply PEA transform!
    // 1. Replace loads in `alloc_blk` and `hot_head` with virtualized SSA values.
    for (lop, v) in blk_loads.into_iter().chain(hot_loads.into_iter()) {
        let res = ed.module().op(lop).results[0].0;
        ed.replace_all_uses(res, v);
        ed.erase_op(lop);
    }
    // 2. Erase stores in `alloc_blk` and stores/deallocs in `hot_head`.
    for op in blk_stores.into_iter().chain(hot_erase.into_iter()) {
        ed.erase_op(op);
    }
    // 3. Sink materialization (`memref.alloc` + replayed field stores) to the entry of `esc_head`!
    let Some(first_esc_op) = ed.module().block_ops(esc_head).next() else {
        return false;
    };
    let mat_alloc = ed.create_op_before(ctx, first_esc_op, "memref.alloc", &[], &[mem_ty], &[]);
    let mat_val = ed.module().op(mat_alloc).results[0].0;
    let mut replay: Vec<(i128, ValueId, ValueId)> = init_state
        .into_iter()
        .map(|(k, (iv, sv))| (k, iv, sv))
        .collect();
    replay.sort_by_key(|&(k, _, _)| k);
    for (_, idx_val, stored_val) in replay {
        ed.create_op_before(ctx, first_esc_op, "memref.store", &[stored_val, mat_val, idx_val], &[], &[]);
    }
    // 4. Rewrite all remaining uses of `alloc_val` in `esc_set` to `mat_val`.
    let rem_uses: Vec<_> = ed.uses().uses_of(alloc_val).to_vec();
    for u in rem_uses {
        if esc_set.contains(&ed.module().op(u.op).parent)
            && let UseSlot::Operand(idx) = u.slot
        {
            ed.set_operand(u.op, idx as usize, mat_val);
        }
    }
    // 5. Erase original `memref.alloc` in `alloc_blk`!
    if ed.uses().uses_of(alloc_val).is_empty() {
        ed.erase_op(alloc_op);
    }
    true
}

/// Checks whether a pointer allocation `%p` (and its derived byte-offset GEPs) stays purely virtual in `region_blocks`.
fn ptr_branch_escapes(
    ctx: &Context,
    module: &Module,
    root: ValueId,
    region_blocks: &AHashSet<BlockId>,
    ed: &Editor<'_>,
) -> bool {
    let check_val = |v: ValueId, queue: &mut Vec<ValueId>| -> bool {
        for u in ed.uses().uses_of(v) {
            let op = u.op;
            if !region_blocks.contains(&module.op(op).parent) {
                continue;
            }
            let d = module.op(op);
            let oname = module.get_string(d.name);
            match oname {
                "llvm.getelementptr" if u.slot == UseSlot::Operand(0) => {
                    let Some(&(res, _)) = d.results.first() else { return true };
                    if ptr_offset_from(ctx, module, res, root).is_none() {
                        return true;
                    }
                    queue.push(res);
                }
                "llvm.load" if u.slot == UseSlot::Operand(0) && d.operands.len() == 1 => {}
                "llvm.store" if u.slot == UseSlot::Operand(1) && d.operands.len() == 2 => {}
                "func.call"
                    if u.slot == UseSlot::Operand(0)
                        && v == root
                        && callee_name(module, ctx, op).is_some_and(|c| is_free_callee(module.get_ident(c))) => {}
                _ => return true,
            }
        }
        false
    };
    let mut queue = vec![root];
    let mut seen = AHashSet::new();
    while let Some(v) = queue.pop() {
        if !seen.insert(v) {
            continue;
        }
        if check_val(v, &mut queue) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_pea_ptr(
    ed: &mut Editor<'_>,
    ctx: &Context,
    alloc_op: OpId,
    alloc_blk: BlockId,
    size_val: ValueId,
    alloc_attrs: &[(String, crate::parser::ir::ids::AttrId)],
    s0: BlockId,
    r0: &AHashSet<BlockId>,
    s1: BlockId,
    r1: &AHashSet<BlockId>,
) -> bool {
    let alloc_val = ed.module().op(alloc_op).results[0].0;
    let ptr_ty = ed.module().value(alloc_val).ty;
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i64_ty = ctx.intern_type(Type::Integer(64));

    // Collect `alloc_val` and all derived GEP values across the function.
    let mut derived: Vec<ValueId> = vec![alloc_val];
    let mut derived_set: AHashSet<ValueId> = AHashSet::new();
    derived_set.insert(alloc_val);
    let mut idx = 0;
    while idx < derived.len() {
        let v = derived[idx];
        idx += 1;
        for u in ed.uses().uses_of(v) {
            let m = ed.module();
            let p = m.op(u.op).parent;
            if p != alloc_blk && !r0.contains(&p) && !r1.contains(&p) {
                return false;
            }
            if m.get_string(m.op(u.op).name) == "llvm.getelementptr"
                && u.slot == UseSlot::Operand(0)
                && let Some(&(res, _)) = m.op(u.op).results.first()
            {
                if derived_set.insert(res) {
                    derived.push(res);
                }
            }
        }
    }

    let mut alloc_blk_set = AHashSet::new();
    alloc_blk_set.insert(alloc_blk);
    if ptr_branch_escapes(ctx, ed.module(), alloc_val, &alloc_blk_set, ed) {
        return false;
    }
    // Don't virtualize if freed already inside `alloc_blk`.
    if ed.uses().uses_of(alloc_val).iter().any(|u| {
        ed.module().op(u.op).parent == alloc_blk
            && ed.module().get_string(ed.module().op(u.op).name) == "func.call"
    }) {
        return false;
    }

    let esc0 = ptr_branch_escapes(ctx, ed.module(), alloc_val, r0, ed);
    let esc1 = ptr_branch_escapes(ctx, ed.module(), alloc_val, r1, ed);
    if esc0 == esc1 {
        return false;
    }
    let (esc_head, esc_set, hot_head, hot_set) = if esc0 { (s0, r0, s1, r1) } else { (s1, r1, s0, r0) };
    if hot_set.len() != 1 {
        return false;
    }

    // Ensure no GEP defined in `alloc_blk` is used directly in `esc_set` (only `alloc_val` itself or GEPs inside `esc_set`).
    for &dv in &derived {
        if dv == alloc_val {
            continue;
        }
        if let ValueDef::OpResult { op } = ed.module().value(dv).def
            && ed.module().op(op).parent == alloc_blk
            && ed.uses().uses_of(dv).iter().any(|u| esc_set.contains(&ed.module().op(u.op).parent))
        {
            return false;
        }
    }

    // Dry-run virtual field state `(byte_off, val_ty) -> stored_val` in `alloc_blk` and `hot_head`.
    let mut init_state: AHashMap<(i128, TypeId), ValueId> = AHashMap::new();
    let mut blk_loads: Vec<(OpId, ValueId)> = Vec::new();
    let mut blk_erase: Vec<OpId> = Vec::new();
    {
        let m = ed.module();
        let mut after_alloc = false;
        for op in m.block_ops(alloc_blk) {
            if op == alloc_op {
                after_alloc = true;
                continue;
            }
            if !after_alloc {
                continue;
            }
            let d = m.op(op);
            let oname = m.get_string(d.name);
            if oname == "llvm.store" && d.operands.len() == 2 && derived_set.contains(&d.operands[1].value) {
                let Some(off) = ptr_offset_from(ctx, m, d.operands[1].value, alloc_val) else { return false };
                let sv = d.operands[0].value;
                let sv_ty = m.value(sv).ty;
                init_state.retain(|&(o, _), _| o != off);
                init_state.insert((off, sv_ty), sv);
                blk_erase.push(op);
            } else if oname == "llvm.load" && d.operands.len() == 1 && derived_set.contains(&d.operands[0].value) {
                let Some(off) = ptr_offset_from(ctx, m, d.operands[0].value, alloc_val) else { return false };
                let rty = m.value(d.results[0].0).ty;
                let Some(&v) = init_state.get(&(off, rty)) else { return false };
                blk_loads.push((op, v));
            }
        }
    }

    let mut hot_state = init_state.clone();
    let mut hot_loads: Vec<(OpId, ValueId)> = Vec::new();
    let mut hot_erase: Vec<OpId> = Vec::new();
    {
        let m = ed.module();
        for op in m.block_ops(hot_head) {
            let d = m.op(op);
            let oname = m.get_string(d.name);
            if oname == "llvm.store" && d.operands.len() == 2 && derived_set.contains(&d.operands[1].value) {
                let Some(off) = ptr_offset_from(ctx, m, d.operands[1].value, alloc_val) else { return false };
                let sv = d.operands[0].value;
                let sv_ty = m.value(sv).ty;
                hot_state.retain(|&(o, _), _| o != off);
                hot_state.insert((off, sv_ty), sv);
                hot_erase.push(op);
            } else if oname == "llvm.load" && d.operands.len() == 1 && derived_set.contains(&d.operands[0].value) {
                let Some(off) = ptr_offset_from(ctx, m, d.operands[0].value, alloc_val) else { return false };
                let rty = m.value(d.results[0].0).ty;
                let Some(&v) = hot_state.get(&(off, rty)) else { return false };
                hot_loads.push((op, v));
            } else if oname == "func.call"
                && d.operands.first().is_some_and(|u| u.value == alloc_val)
                && callee_name(m, ctx, op).is_some_and(|c| is_free_callee(m.get_ident(c)))
            {
                hot_erase.push(op);
            }
        }
    }

    // Apply PEA transform!
    for (lop, v) in blk_loads.into_iter().chain(hot_loads.into_iter()) {
        let res = ed.module().op(lop).results[0].0;
        ed.replace_all_uses(res, v);
        ed.erase_op(lop);
    }
    for op in blk_erase.into_iter().chain(hot_erase.into_iter()) {
        ed.erase_op(op);
    }
    // Erase now-dead GEPs in `alloc_blk` and `hot_head`.
    for &dv in derived.iter().rev() {
        if dv == alloc_val {
            continue;
        }
        if let ValueDef::OpResult { op } = ed.module().value(dv).def
            && ed.module().ops.contains(op)
            && (ed.module().op(op).parent == alloc_blk || ed.module().op(op).parent == hot_head)
            && ed.uses().uses_of(dv).is_empty()
        {
            ed.erase_op(op);
        }
    }

    // Sink allocation + field stores to `esc_head`!
    let Some(first_esc_op) = ed.module().block_ops(esc_head).next() else {
        return false;
    };
    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
        alloc_attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mat_call = ed.create_op_before(
        ctx,
        first_esc_op,
        "func.call",
        &[size_val],
        &[ptr_ty],
        &attr_refs,
    );
    let mat_ptr = ed.module().op(mat_call).results[0].0;

    let mut replay: Vec<(i128, ValueId)> = init_state.into_iter().map(|((o, _), v)| (o, v)).collect();
    replay.sort_by_key(|&(o, _)| o);
    let i8_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));
    for (off, sv) in replay {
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
                first_esc_op,
                "arith.constant",
                &[],
                &[i64_ty],
                &[("value", typed)],
            );
            let off_val = ed.module().op(c_op).results[0].0;
            let gep = ed.create_op_before(
                ctx,
                first_esc_op,
                "llvm.getelementptr",
                &[mat_ptr, off_val],
                &[ptr_ty],
                &[("elem_type", i8_attr)],
            );
            ed.module().op(gep).results[0].0
        };
        ed.create_op_before(ctx, first_esc_op, "llvm.store", &[sv, dst_p], &[], &[]);
    }

    let rem_uses: Vec<_> = ed.uses().uses_of(alloc_val).to_vec();
    for u in rem_uses {
        if esc_set.contains(&ed.module().op(u.op).parent)
            && let UseSlot::Operand(idx) = u.slot
        {
            ed.set_operand(u.op, idx as usize, mat_ptr);
        }
    }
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

        // Verify both hot (err=false) and cold (err=true) execute identically on VM!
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
}
