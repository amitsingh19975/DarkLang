//! `cell-reuse`: Low-level Perceus / heap cell reuse (Koka, Lean 4).
//!
//! When a heap cell is freed on a path and a same-size cell is allocated shortly after:
//! 1. **Cell reuse**: replaces `free(%old); %new = alloc(N)` (and `memref.dealloc %old; %new = memref.alloc()`)
//!    with direct in-place reuse of `%old` — eliminating both the deallocation and the allocation.
//! 2. **Unchanged-field store elision**: if a field was loaded from `%old` before the `free` and the
//!    exact same SSA value is written back to the exact same byte offset / index on the reused cell
//!    (with no intervening aliasing mutation), both the redundant store and any now-dead load are erased.

use ahash::AHashMap;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::{Dim, Type},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSlot},
    passes::{ownership::parameter_modes, purity::callee_name},
};

#[derive(Clone, Copy, Default)]
pub struct CellReusePass;

impl Pass for CellReusePass {
    fn name(&self) -> &'static str {
        "cell-reuse"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let has_work = {
            let m = cx.module();
            let dealloc = m.intern_string("memref.dealloc");
            let call = m.intern_string("func.call");
            m.ops.iter().any(|(_, op)| op.name == dealloc || op.name == call)
        };
        if !has_work {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;

        let mut blocks = Vec::new();
        collect_blocks(ed.module(), target, &mut blocks);

        let mut cells_reused = 0u64;
        let mut stores_elided = 0u64;
        for blk in blocks {
            let (r, s) = reuse_in_block(&mut ed, ctx, blk);
            cells_reused += r;
            stores_elided += s;
        }
        let funcs: Vec<OpId> = {
            let m = ed.module();
            let func_sym = m.intern_string("func.func");
            ops_under(m, target)
                .into_iter()
                .filter(|&o| m.op(o).name == func_sym && !m.op(o).regions.is_empty())
                .collect()
        };
        let mut inplace_recycled = 0u64;
        for func in funcs {
            inplace_recycled += recycle_owned_buffers_inplace(&mut ed, ctx, func);
        }
        cx.stat("cells_reused", cells_reused + inplace_recycled);
        cx.stat("unchanged_stores_elided", stores_elided);
        Ok(())
    }
}

fn collect_blocks(module: &Module, op: OpId, out: &mut Vec<BlockId>) {
    for &reg in &module.op(op).regions {
        for &blk in &module.region(reg).blocks {
            out.push(blk);
            for child in module.block_ops(blk) {
                if !module.op(child).regions.is_empty() {
                    collect_blocks(module, child, out);
                }
            }
        }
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

/// Resolves a pointer value into `(base_ptr, byte_offset)` across `llvm.getelementptr %base[%const_off], i8`.
fn ptr_base_and_offset(ctx: &Context, module: &Module, ptr: ValueId) -> (ValueId, Option<i128>) {
    let ValueDef::OpResult { op } = module.value(ptr).def else {
        return (ptr, Some(0));
    };
    if module.get_string(module.op(op).name) != "llvm.getelementptr" {
        return (ptr, Some(0));
    }
    let d = module.op(op);
    if d.operands.len() != 2 {
        return (ptr, None);
    }
    // Only handle i8 byte-offset GEPs (Dark's standard field GEP lowering).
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
        return (ptr, None);
    }
    let base = d.operands[0].value;
    let Some(off) = const_int(ctx, module, d.operands[1].value) else {
        return (base, None);
    };
    let (root, base_off) = ptr_base_and_offset(ctx, module, base);
    (root, base_off.map(|bo| bo + off))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum MemrefKey {
    Static(TypeId),
    /// Dynamic 1D memref of `elem_ty` with known SSA length `len` (from `memref.alloc(%len)` or `memref.dim %m, 0`).
    Dynamic1D { ty: TypeId, len: ValueId },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PtrSize {
    Const(i128),
    Dynamic(ValueId),
}

fn memref_key_for_alloc(ctx: &Context, ty: TypeId, operands: &[crate::parser::ir::op::Use]) -> Option<MemrefKey> {
    match ctx.get_type(ty.base())? {
        Type::Memref { dims, attrs, .. } => {
            if dark_lang_common::index::Index::is_valid(attrs) {
                return None;
            }
            if operands.is_empty() && dims.iter().all(|d| matches!(d, Dim::Fixed(_))) {
                Some(MemrefKey::Static(ty))
            } else if operands.len() == 1 && dims.len() == 1 && matches!(dims[0], Dim::Dynamic) {
                Some(MemrefKey::Dynamic1D { ty, len: operands[0].value })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_dynamic_1d_memref(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Memref { dims, attrs, .. }) => {
            !dark_lang_common::index::Index::is_valid(attrs)
                && dims.len() == 1
                && matches!(dims[0], Dim::Dynamic)
        }
        _ => false,
    }
}

fn is_fixed_memref(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Memref { dims, attrs, .. }) => {
            !dark_lang_common::index::Index::is_valid(attrs)
                && dims.iter().all(|d| matches!(d, Dim::Fixed(_)))
        }
        _ => false,
    }
}

fn base_sym(sym: &str) -> &str {
    sym.split('$').next().unwrap_or(sym)
}

fn is_free_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "free" | "dark_free" | "dealloc" | "freeBytes" | "free_bytes")
}

fn is_alloc_callee(sym: &str) -> bool {
    matches!(base_sym(sym), "malloc" | "dark_alloc" | "alloc" | "allocBytes" | "alloc_bytes")
}

/// Checks if a `func.call` is a known free returning `(freed_ptr, optional_size)`.
fn match_free_call(ctx: &Context, module: &Module, op: OpId) -> Option<(ValueId, Option<PtrSize>)> {
    if module.get_string(module.op(op).name) != "func.call" {
        return None;
    }
    let cal = callee_name(module, ctx, op)?;
    if !is_free_callee(module.get_ident(cal)) {
        return None;
    }
    let ops = &module.op(op).operands;
    let ptr = ops.first()?.value;
    if !matches!(ctx.get_type(module.value(ptr).ty.base()), Some(Type::Ptr)) {
        return None;
    }
    let sz = ops.get(1).map(|u| match const_int(ctx, module, u.value) {
        Some(c) if c > 0 => PtrSize::Const(c),
        _ => PtrSize::Dynamic(u.value),
    });
    Some((ptr, sz))
}

/// Checks if a `func.call` is a known alloc returning `(result_ptr, size)`.
fn match_alloc_call(ctx: &Context, module: &Module, op: OpId) -> Option<(ValueId, PtrSize)> {
    if module.get_string(module.op(op).name) != "func.call" {
        return None;
    }
    let cal = callee_name(module, ctx, op)?;
    if !is_alloc_callee(module.get_ident(cal)) {
        return None;
    }
    let d = module.op(op);
    if d.results.len() != 1 {
        return None;
    }
    let res = d.results[0].0;
    if !matches!(ctx.get_type(module.value(res).ty.base()), Some(Type::Ptr)) {
        return None;
    }
    let sz_val = d.operands.first()?.value;
    let sz = match const_int(ctx, module, sz_val) {
        Some(c) if c > 0 => PtrSize::Const(c),
        Some(_) => return None,
        None => PtrSize::Dynamic(sz_val),
    };
    Some((res, sz))
}

/// Returns constant index tuple for a `memref.load`/`memref.store` if all indices are constant ints.
fn const_memref_indices(ctx: &Context, module: &Module, idx_operands: &[crate::parser::ir::op::Use]) -> Option<Vec<i128>> {
    let mut out = Vec::with_capacity(idx_operands.len());
    for u in idx_operands {
        out.push(const_int(ctx, module, u.value)?);
    }
    Some(out)
}

#[derive(Clone)]
struct FreedMemref {
    dealloc_op: OpId,
    val: ValueId,
    key: MemrefKey,
    /// Snapshot of constant-index loads from `val` valid right before `dealloc_op`.
    snapshot: AHashMap<Vec<i128>, (OpId, ValueId)>,
}

#[derive(Clone)]
struct FreedPtr {
    free_op: OpId,
    ptr: ValueId,
    size: PtrSize,
    /// Snapshot of `(byte_offset, load_ty) -> (load_op, loaded_val)` valid right before `free_op`.
    snapshot: AHashMap<(i128, TypeId), (OpId, ValueId)>,
}

fn known_memref_dynamic_len(
    ctx: &Context,
    module: &Module,
    mem: ValueId,
    dim_lens: &AHashMap<ValueId, ValueId>,
) -> Option<ValueId> {
    if let Some(&len) = dim_lens.get(&mem) {
        return Some(len);
    }
    if let ValueDef::OpResult { op } = module.value(mem).def {
        let d = module.op(op);
        if module.get_string(d.name) == "memref.alloc" && d.operands.len() == 1 {
            return Some(d.operands[0].value);
        }
    }
    let _ = ctx;
    None
}

fn reuse_in_block(ed: &mut Editor<'_>, ctx: &Context, blk: BlockId) -> (u64, u64) {
    let ops: Vec<OpId> = ed.module().block_ops(blk).collect();
    if ops.len() < 2 {
        return (0, 0);
    }

    // Track known allocation sizes for pointers & dynamic 1D memrefs in this block.
    let mut known_ptr_sizes: AHashMap<ValueId, PtrSize> = AHashMap::new();
    let mut known_memref_lens: AHashMap<ValueId, ValueId> = AHashMap::new();
    // Track live loads from memrefs & ptrs before free.
    let mut memref_loads: AHashMap<ValueId, AHashMap<Vec<i128>, (OpId, ValueId)>> = AHashMap::new();
    let mut ptr_loads: AHashMap<ValueId, AHashMap<(i128, TypeId), (OpId, ValueId)>> = AHashMap::new();

    // Available freed cells ready for reuse.
    let mut freed_memrefs: Vec<FreedMemref> = Vec::new();
    let mut freed_ptrs: Vec<FreedPtr> = Vec::new();

    // Active reused cells whose unchanged fields can be elided if written back identically.
    let mut reused_memrefs: AHashMap<ValueId, AHashMap<Vec<i128>, (OpId, ValueId)>> = AHashMap::new();
    let mut reused_ptrs: AHashMap<ValueId, AHashMap<(i128, TypeId), (OpId, ValueId)>> = AHashMap::new();

    let mut cells_reused = 0u64;
    let mut stores_elided = 0u64;
    let mut maybe_dead_loads: Vec<OpId> = Vec::new();

    for &op in &ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        let oname = ed.module().get_string(ed.module().op(op).name).to_owned();
        match oname.as_str() {
            "memref.load" => {
                let d = ed.module().op(op);
                if d.results.len() == 1 && !d.operands.is_empty() {
                    let mem = d.operands[0].value;
                    if let Some(idx) = const_memref_indices(ctx, ed.module(), &d.operands[1..]) {
                        memref_loads
                            .entry(mem)
                            .or_default()
                            .insert(idx, (op, d.results[0].0));
                    }
                }
            }
            "memref.store" => {
                let d = ed.module().op(op);
                if d.operands.len() >= 2 {
                    let val = d.operands[0].value;
                    let mem = d.operands[1].value;
                    let idx_opt = const_memref_indices(ctx, ed.module(), &d.operands[2..]);
                    // Check unchanged-field elision on a reused memref!
                    if let Some(idx) = &idx_opt
                        && let Some(snap) = reused_memrefs.get_mut(&mem)
                    {
                        if let Some(&(load_op, orig_val)) = snap.get(idx)
                            && orig_val == val
                        {
                            ed.erase_op(op);
                            maybe_dead_loads.push(load_op);
                            stores_elided += 1;
                            continue;
                        }
                        // Field overwritten with a new value: invalidate snapshot for this index.
                        snap.remove(idx);
                    } else if reused_memrefs.contains_key(&mem) {
                        // Dynamic store to reused memref invalidates its whole snapshot.
                        reused_memrefs.remove(&mem);
                    }
                    // Invalidate pre-free load tracking on mutation.
                    if let Some(idx) = idx_opt {
                        if let Some(m) = memref_loads.get_mut(&mem) {
                            m.remove(&idx);
                        }
                    } else {
                        memref_loads.remove(&mem);
                    }
                }
            }
            "memref.dim" => {
                let d = ed.module().op(op);
                if d.operands.len() == 2
                    && d.results.len() == 1
                    && const_int(ctx, ed.module(), d.operands[1].value) == Some(0)
                {
                    known_memref_lens.insert(d.operands[0].value, d.results[0].0);
                }
            }
            "memref.dealloc" => {
                let d = ed.module().op(op);
                if d.operands.len() == 1 {
                    let mem = d.operands[0].value;
                    let ty = ed.module().value(mem).ty;
                    let key_opt = if is_fixed_memref(ctx, ty) {
                        Some(MemrefKey::Static(ty))
                    } else if is_dynamic_1d_memref(ctx, ty) {
                        known_memref_dynamic_len(ctx, ed.module(), mem, &known_memref_lens)
                            .map(|len| MemrefKey::Dynamic1D { ty, len })
                    } else {
                        None
                    };
                    if let Some(key) = key_opt {
                        let snap = memref_loads.remove(&mem).unwrap_or_default();
                        freed_memrefs.push(FreedMemref { dealloc_op: op, val: mem, key, snapshot: snap });
                    }
                }
            }
            "memref.alloc" => {
                let d = ed.module().op(op);
                if d.results.len() == 1 {
                    let res = d.results[0].0;
                    let ty = ed.module().value(res).ty;
                    if let Some(key) = memref_key_for_alloc(ctx, ty, &d.operands) {
                        if let Some(pos) = freed_memrefs.iter().rposition(|f| f.key == key) {
                            let freed = freed_memrefs.remove(pos);
                            ed.replace_all_uses(res, freed.val);
                            ed.erase_op(freed.dealloc_op);
                            ed.erase_op(op);
                            if !freed.snapshot.is_empty() {
                                reused_memrefs.insert(freed.val, freed.snapshot);
                            }
                            cells_reused += 1;
                        } else if let MemrefKey::Dynamic1D { len, .. } = key {
                            known_memref_lens.insert(res, len);
                        }
                    }
                }
            }
            "llvm.load" => {
                let d = ed.module().op(op);
                if d.results.len() == 1 && d.operands.len() == 1 {
                    let res = d.results[0].0;
                    let res_ty = ed.module().value(res).ty;
                    let (base, off_opt) = ptr_base_and_offset(ctx, ed.module(), d.operands[0].value);
                    if let Some(off) = off_opt {
                        ptr_loads
                            .entry(base)
                            .or_default()
                            .insert((off, res_ty), (op, res));
                    }
                }
            }
            "llvm.store" => {
                let d = ed.module().op(op);
                if d.operands.len() == 2 {
                    let val = d.operands[0].value;
                    let val_ty = ed.module().value(val).ty;
                    let (base, off_opt) = ptr_base_and_offset(ctx, ed.module(), d.operands[1].value);
                    if let Some(off) = off_opt
                        && let Some(snap) = reused_ptrs.get_mut(&base)
                    {
                        if let Some(&(load_op, orig_val)) = snap.get(&(off, val_ty))
                            && orig_val == val
                        {
                            ed.erase_op(op);
                            maybe_dead_loads.push(load_op);
                            stores_elided += 1;
                            continue;
                        }
                        // Overwrote this offset: remove any cached field at `off`.
                        snap.retain(|&(o, _), _| o != off);
                    } else if reused_ptrs.contains_key(&base) {
                        reused_ptrs.remove(&base);
                    }
                    // Conservative aliasing: an unknown-offset pointer write could alias other tracked ptrs.
                    if let Some(off) = off_opt {
                        if let Some(m) = ptr_loads.get_mut(&base) {
                            m.retain(|&(o, _), _| o != off);
                        }
                    } else {
                        ptr_loads.clear();
                        reused_ptrs.clear();
                    }
                }
            }
            "func.call" => {
                if let Some((ptr, sz_opt)) = match_free_call(ctx, ed.module(), op) {
                    if let Some(sz) = sz_opt.or_else(|| known_ptr_sizes.get(&ptr).copied()) {
                        let snap = ptr_loads.remove(&ptr).unwrap_or_default();
                        freed_ptrs.push(FreedPtr { free_op: op, ptr, size: sz, snapshot: snap });
                    } else {
                        ptr_loads.clear();
                        reused_ptrs.clear();
                    }
                } else if let Some((res, sz)) = match_alloc_call(ctx, ed.module(), op) {
                    if let Some(pos) = freed_ptrs.iter().rposition(|f| f.size == sz) {
                        let freed = freed_ptrs.remove(pos);
                        ed.replace_all_uses(res, freed.ptr);
                        ed.erase_op(freed.free_op);
                        ed.erase_op(op);
                        known_ptr_sizes.insert(freed.ptr, sz);
                        if !freed.snapshot.is_empty() {
                            reused_ptrs.insert(freed.ptr, freed.snapshot);
                        }
                        cells_reused += 1;
                    } else {
                        known_ptr_sizes.insert(res, sz);
                    }
                } else {
                    // Arbitrary call may mutate heap memory: clear snapshots (keep freed cells only if
                    // we know the call didn't touch them; conservatively clear pending snapshots).
                    memref_loads.clear();
                    ptr_loads.clear();
                    reused_memrefs.clear();
                    reused_ptrs.clear();
                }
            }
            _ => {
                // Any side-effecting op or region op invalidates pending unchanged-field snapshots.
                if !ed.module().op(op).regions.is_empty()
                    || matches!(oname.as_str(), "func.call_indirect" | "dyn.call" | "llvm.intr.memcpy" | "llvm.intr.memset")
                {
                    memref_loads.clear();
                    ptr_loads.clear();
                    reused_memrefs.clear();
                    reused_ptrs.clear();
                }
            }
        }
    }

    // Clean up any loads (and single-use GEPs) made dead by eliding unchanged-field stores.
    for load_op in maybe_dead_loads {
        if !ed.module().ops.contains(load_op) {
            continue;
        }
        let res = ed.module().op(load_op).results[0].0;
        if ed.uses().uses_of(res).is_empty() {
            let maybe_gep = ed
                .module()
                .op(load_op)
                .operands
                .first()
                .and_then(|u| match ed.module().value(u.value).def {
                    ValueDef::OpResult { op } if ed.module().get_string(ed.module().op(op).name) == "llvm.getelementptr" => {
                        Some((op, u.value))
                    }
                    _ => None,
                });
            ed.erase_op(load_op);
            if let Some((gep_op, gep_val)) = maybe_gep
                && ed.module().ops.contains(gep_op)
                && ed.uses().uses_of(gep_val).is_empty()
            {
                ed.erase_op(gep_op);
            }
        }
    }

    // Also clean up any dead GEPs whose stores were elided (scan only `blk`, not the whole module).
    let blk_ops: Vec<OpId> = ed.module().block_ops(blk).collect();
    for op in blk_ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        if ed.module().get_string(ed.module().op(op).name) == "llvm.getelementptr"
            && let Some(&(res, _)) = ed.module().op(op).results.first()
            && ed.uses().uses_of(res).is_empty()
        {
            ed.erase_op(op);
        }
    }

    (cells_reused, stores_elided)
}

/// Ownership-guided zero-RC Perceus in-place loop buffer recycling:
/// When an `{own}` memref parameter `%src` is read elementwise at `[%iv]` inside a 1D
/// `scf.for`/`affine.for` loop and freed by `memref.dealloc %src` right after the loop, while
/// a fresh same-type/same-length `%dst = memref.alloc(...)` is allocated before the loop and
/// written at `[%iv]` strictly after all loads of `%src[%iv]` in the loop body, recycle `%src`
/// directly in place (eliminating both `memref.alloc` and `memref.dealloc` with zero RC checks!).
fn recycle_owned_buffers_inplace(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> u64 {
    let plans: Vec<(ValueId, ValueId, OpId, OpId)> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else {
            return 0;
        };
        let Some(&entry) = m.region(reg).blocks.first() else {
            return 0;
        };
        let modes = parameter_modes(m, ctx, func).unwrap_or_default();
        let mut out = Vec::new();
        for (idx, &src) in m.block(entry).args.iter().enumerate() {
            if modes.get(idx).copied().flatten() != Some("own") {
                continue;
            }
            let src_ty = m.value(src).ty;
            let is_fixed = is_fixed_memref(ctx, src_ty);
            let is_dyn_1d = is_dynamic_1d_memref(ctx, src_ty);
            if !is_fixed && !is_dyn_1d {
                continue;
            }

            // Inspect every use of `%src`: must be only `memref.dim 0`, `load` at `[%iv]` in ONE loop,
            // and ONE `memref.dealloc %src`.
            let mut src_dims: Vec<ValueId> = Vec::new();
            let mut src_loads: Vec<OpId> = Vec::new();
            let mut src_dealloc: Option<OpId> = None;
            let mut ok = true;
            for site in ed.uses().uses_of(src) {
                let UseSlot::Operand(slot) = site.slot else {
                    ok = false;
                    break;
                };
                let d = m.op(site.op);
                match (m.get_string(d.name), slot) {
                    ("memref.dim", 0)
                        if d.operands.len() == 2
                            && d.results.len() == 1
                            && const_int(ctx, m, d.operands[1].value) == Some(0) =>
                    {
                        src_dims.push(d.results[0].0);
                    }
                    ("memref.load" | "affine.load", 0) if d.operands.len() == 2 => {
                        src_loads.push(site.op);
                    }
                    ("memref.dealloc", 0) => {
                        if src_dealloc.is_some() {
                            ok = false;
                            break;
                        }
                        src_dealloc = Some(site.op);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let Some(dealloc_op) = src_dealloc else { continue };
            if !ok || src_loads.is_empty() {
                continue;
            }

            // Every load must live directly in the single body block of one `scf.for`/`affine.for`,
            // indexed strictly by that loop's induction variable `%iv`.
            let body_blk = m.op(src_loads[0]).parent;
            if !src_loads.iter().all(|&lo| m.op(lo).parent == body_blk) {
                continue;
            }
            let body_reg = m.block(body_blk).parent;
            if !body_reg.is_valid() || m.region(body_reg).blocks.len() != 1 {
                continue;
            }
            let loop_op = m.region(body_reg).parent;
            if !loop_op.is_valid()
                || !matches!(m.get_string(m.op(loop_op).name), "scf.for" | "affine.for")
            {
                continue;
            }
            let Some(&iv) = m.block(body_blk).args.first() else { continue };
            if !src_loads.iter().all(|&lo| m.op(lo).operands[1].value == iv) {
                continue;
            }

            // `dealloc_op` must follow `loop_op` in the same enclosing block.
            let loop_blk = m.op(loop_op).parent;
            if m.op(dealloc_op).parent != loop_blk {
                continue;
            }
            let outer_ops: Vec<OpId> = m.block_ops(loop_blk).collect();
            let Some(loop_pos) = outer_ops.iter().position(|&o| o == loop_op) else {
                continue;
            };
            let Some(dealloc_pos) = outer_ops.iter().position(|&o| o == dealloc_op) else {
                continue;
            };
            if dealloc_pos <= loop_pos {
                continue;
            }

            // Position of each op inside the loop body (to verify all `%src` loads precede all `%dst` stores).
            let body_pos: AHashMap<OpId, usize> = m
                .block_ops(body_blk)
                .enumerate()
                .map(|(i, o)| (o, i))
                .collect();
            let max_src_load_pos = src_loads
                .iter()
                .filter_map(|o| body_pos.get(o).copied())
                .max()
                .unwrap_or(0);

            // Search for a matching `memref.alloc` before `loop_op` in `loop_blk`.
            let mut matched_alloc = None;
            for &cand in &outer_ops[..loop_pos] {
                let cd = m.op(cand);
                if m.get_string(cd.name) != "memref.alloc" || cd.results.len() != 1 {
                    continue;
                }
                let dst = cd.results[0].0;
                if m.value(dst).ty != src_ty {
                    continue;
                }
                if is_dyn_1d {
                    let Some(sz) = cd.operands.first().map(|u| u.value) else {
                        continue;
                    };
                    if !src_dims.contains(&sz) {
                        continue;
                    }
                } else if !cd.operands.is_empty() {
                    continue;
                }

                // Inside `loop_op`, `%dst` may only be stored at `[%iv]` AFTER `max_src_load_pos`
                // (never loaded inside the loop, so in-place update cannot clobber unread `%src` elements).
                let mut dst_ok = true;
                let mut has_dst_store = false;
                for dsite in ed.uses().uses_of(dst) {
                    let uop = dsite.op;
                    if m.op(uop).parent == body_blk {
                        let ud = m.op(uop);
                        let uname = m.get_string(ud.name);
                        if matches!(uname, "memref.store" | "affine.store")
                            && dsite.slot == UseSlot::Operand(1)
                            && ud.operands.len() == 3
                            && ud.operands[2].value == iv
                            && body_pos.get(&uop).copied().unwrap_or(0) > max_src_load_pos
                        {
                            has_dst_store = true;
                        } else {
                            dst_ok = false;
                            break;
                        }
                    } else if m.op(uop).parent == loop_blk {
                        // Outside the loop in the same block: must not be used BEFORE `loop_op`
                        // (except `memref.dim`) so `%src` isn't observed prematurely.
                        let upos = outer_ops.iter().position(|&o| o == uop);
                        if upos.is_some_and(|p| p < loop_pos)
                            && m.get_string(m.op(uop).name) != "memref.dim"
                        {
                            dst_ok = false;
                            break;
                        }
                    }
                }
                if dst_ok && has_dst_store {
                    matched_alloc = Some((dst, cand));
                    break;
                }
            }
            if let Some((dst, alloc_op)) = matched_alloc {
                out.push((src, dst, alloc_op, dealloc_op));
            }
        }
        out
    };

    let mut count = 0u64;
    for (src, dst, alloc_op, dealloc_op) in plans {
        if !ed.module().ops.contains(alloc_op) || !ed.module().ops.contains(dealloc_op) {
            continue;
        }
        ed.replace_all_uses(dst, src);
        ed.erase_op(alloc_op);
        ed.erase_op(dealloc_op);
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::pass::{PassManager, PassTarget, Pipeline};
    use crate::vm::{Value, Vm};

    fn run_reuse(src: &str) -> String {
        let mut out = crate::testing::convert::run(src);
        assert!(out.diagnostics.is_empty(), "convert failed:\n{}", out.diagnostics);
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(CellReusePass);
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
        let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&out.ctx, &mut out.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("cell-reuse failed:\n{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&out.ctx, &out.module)
            .unwrap();
        text
    }

    #[test]
    fn cell_reuse_reuses_freed_memref_and_elides_unchanged_field_stores() {
        let src = r#"
func.func @inc_first(%old: memref<3xi64> {own}) -> memref<3xi64> attributes {res_attrs = [{own}]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %one = arith.constant 1 : i64
  %f0 = memref.load %old[%c0] : memref<3xi64>
  %f1 = memref.load %old[%c1] : memref<3xi64>
  %f2 = memref.load %old[%c2] : memref<3xi64>
  memref.dealloc %old : memref<3xi64>
  %new = memref.alloc() : memref<3xi64>
  %f0_inc = arith.addi %f0, %one : i64
  memref.store %f0_inc, %new[%c0] : memref<3xi64>
  memref.store %f1, %new[%c1] : memref<3xi64>
  memref.store %f2, %new[%c2] : memref<3xi64>
  func.return %new : memref<3xi64>
}
func.func @main() -> i64 {
  %m = memref.alloc() : memref<3xi64>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %v10 = arith.constant 10 : i64
  %v20 = arith.constant 20 : i64
  %v30 = arith.constant 30 : i64
  memref.store %v10, %m[%c0] : memref<3xi64>
  memref.store %v20, %m[%c1] : memref<3xi64>
  memref.store %v30, %m[%c2] : memref<3xi64>
  %m2 = func.call @inc_first(%m) : (memref<3xi64>) -> memref<3xi64>
  %a = memref.load %m2[%c0] : memref<3xi64>
  %b = memref.load %m2[%c1] : memref<3xi64>
  %c = memref.load %m2[%c2] : memref<3xi64>
  memref.dealloc %m2 : memref<3xi64>
  %s1 = arith.addi %a, %b : i64
  %s2 = arith.addi %s1, %c : i64
  func.return %s2 : i64
}
"#;
        let out = run_reuse(src);
        let inc = &out[out.find("func.func @inc_first").unwrap()..out.find("func.func @main").unwrap()];
        assert!(!inc.contains("memref.dealloc"), "dealloc must be eliminated:\n{inc}");
        assert!(!inc.contains("memref.alloc"), "alloc must be eliminated:\n{inc}");
        // Only field 0 changed: 1 load + 1 store remain (fields 1 and 2 elided!).
        assert_eq!(inc.matches("memref.store").count(), 1, "unchanged field stores must be elided:\n{inc}");
        assert_eq!(inc.matches("memref.load").count(), 1, "dead unchanged loads must be elided:\n{inc}");

        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(61));
    }

    #[test]
    fn cell_reuse_reuses_dark_free_and_dark_alloc_pointer_cells_in_place() {
        let src = r#"
func.func private @dark_alloc(i64) -> !llvm.ptr
func.func private @dark_free(!llvm.ptr, i64)

func.func @bump_node(%old: !llvm.ptr) -> !llvm.ptr {
  %c24 = arith.constant 24 : i64
  %c8 = arith.constant 8 : i64
  %c16 = arith.constant 16 : i64
  %one = arith.constant 1 : i64
  %p1 = llvm.getelementptr %old[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %p2 = llvm.getelementptr %old[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %val = llvm.load %old : !llvm.ptr -> i64
  %left = llvm.load %p1 : !llvm.ptr -> i64
  %right = llvm.load %p2 : !llvm.ptr -> i64
  func.call @dark_free(%old, %c24) : (!llvm.ptr, i64) -> ()
  %new = func.call @dark_alloc(%c24) : (i64) -> !llvm.ptr
  %np1 = llvm.getelementptr %new[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %np2 = llvm.getelementptr %new[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %val2 = arith.addi %val, %one : i64
  llvm.store %val2, %new : i64, !llvm.ptr
  llvm.store %left, %np1 : i64, !llvm.ptr
  llvm.store %right, %np2 : i64, !llvm.ptr
  func.return %new : !llvm.ptr
}
"#;
        let out = run_reuse(src);
        let bump = &out[out.find("func.func @bump_node").unwrap()..];
        assert!(!bump.contains("func.call @dark_free"), "dark_free must be eliminated:\n{bump}");
        assert!(!bump.contains("func.call @dark_alloc"), "dark_alloc must be eliminated:\n{bump}");
        assert_eq!(bump.matches("llvm.store").count(), 1, "only changed field 0 should be stored:\n{bump}");
        assert_eq!(bump.matches("llvm.load").count(), 1, "unchanged field loads must be elided:\n{bump}");
    }

    #[test]
    fn cell_reuse_reuses_dynamic_sized_memref_alloc_matching_dim() {
        let src = r#"
func.func @recycle_dyn(%old: memref<?xi64> {own}) -> memref<?xi64> {
  %c0 = arith.constant 0 : index
  %n = memref.dim %old, %c0 : memref<?xi64>
  memref.dealloc %old : memref<?xi64>
  %fresh = memref.alloc(%n) : memref<?xi64>
  func.return %fresh : memref<?xi64>
}
"#;
        let out = run_reuse(src);
        assert!(!out.contains("memref.dealloc"), "dynamic dealloc must be eliminated:\n{out}");
        assert!(!out.contains("memref.alloc"), "dynamic alloc of same dim must reuse %old:\n{out}");
        assert!(out.contains("func.return %old"), "{out}");
    }

    #[test]
    fn perceus_recycles_owned_memref_inplace_across_elementwise_loop() {
        let src = r#"
func.func @double_map(%xs: memref<?xi64> {own}) -> memref<?xi64> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %xs, %c0 : memref<?xi64>
  %out = memref.alloc(%n) : memref<?xi64>
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %xs[%i] : memref<?xi64>
    %d = arith.addi %v, %v : i64
    memref.store %d, %out[%i] : memref<?xi64>
  }
  memref.dealloc %xs : memref<?xi64>
  func.return %out : memref<?xi64>
}
"#;
        let out = run_reuse(src);
        assert!(!out.contains("memref.alloc("), "expected Perceus in-place recycling to remove alloc:\n{out}");
        assert!(!out.contains("memref.dealloc"), "expected Perceus in-place recycling to remove dealloc:\n{out}");
        assert!(out.contains("func.return %xs"), "expected %xs recycled and returned directly:\n{out}");
    }
}
