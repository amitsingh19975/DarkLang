//! `rls`: Result Location Semantics — guaranteed copy elision, NRVO, and interprocedural SRET.
//!
//! Eliminates redundant stack-to-stack copies of large aggregates (`> 16` bytes) across nested
//! calls, control-flow arms, and local initializations where LLVM's `memcpyopt` gives up:
//!
//! 1. **Intra-function copy elision**: replaces a local temporary `llvm.alloca` `%tmp` whose
//!    fields are populated and then copied once (`%v = llvm.load %tmp; llvm.store %v, %dst`) into
//!    an uninitialized destination `%dst` (`out`/SRET pointer or fresh `alloca`) with direct
//!    writes into `%dst`, erasing `%tmp`, `%v`, and the whole-aggregate store.
//! 2. **Interprocedural SRET + NRVO + multi-hop forwarding**: rewrites non-exported, non-extern,
//!    non-address-taken internal helper functions returning large aggregates (`> 16` bytes) to
//!    take a trailing destination `!llvm.ptr` (`%out`). Call sites that store the return directly
//!    into `%dst` (including nested `return makeBig(...)` wrappers!) forward `%dst` directly into
//!    the callee with zero intermediate stack slots or copies.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        layout::{Rules, layout_for},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, TypeSig},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSlot},
    passes::purity::callee_name,
};

/// Minimum aggregate return size in bytes to convert to hidden trailing SRET pointer.
const SRET_THRESHOLD_BYTES: u64 = 16;

#[derive(Clone, Copy, Default)]
pub struct RlsPass;

/// `rls` plus the lowering of large aggregates to field stores and `llvm.intr.memcpy` copies. That is for the end of the
/// pipeline: a struct kept in memory that way hides what it holds (a closure pointer) from SROA, devirtualization and
/// inlining.
#[derive(Clone, Copy, Default)]
pub struct RlsFinalPass;

impl Pass for RlsPass {
    fn name(&self) -> &'static str {
        "rls"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        run_rls(cx, target, false)
    }
}

impl Pass for RlsFinalPass {
    fn name(&self) -> &'static str {
        "rls-final"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        run_rls(cx, target, true)
    }
}

fn run_rls(cx: &mut PassCx<'_>, target: OpId, decompose: bool) -> PassResult {
    {
        let has_work = {
            let m = cx.module();
            let alloca = m.intern_string("llvm.alloca");
            let call = m.intern_string("func.call");
            m.ops.iter().any(|(_, op)| op.name == alloca || op.name == call)
        };
        if !has_work {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;

        let mut copies_elided = elide_local_copies(&mut ed, ctx, target);
        let (sret_converted, sret_out_ptrs) = convert_large_returns_to_sret(&mut ed, ctx, target);
        if sret_converted > 0 {
            copies_elided += elide_local_copies(&mut ed, ctx, target);
        }
        if decompose {
            copies_elided += decompose_large_struct_stores(&mut ed, ctx, target, &sret_out_ptrs);
        }

        cx.stat("rls_copies_elided", copies_elided);
        cx.stat("rls_sret_functions", sret_converted);
        Ok(())
    }
}

fn attr_of<'a>(ctx: &'a Context, module: &Module, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    ctx.get_attr(*v)
}

fn alloca_elem_type(ctx: &Context, module: &Module, op: OpId) -> Option<TypeId> {
    if module.get_string(module.op(op).name) != "llvm.alloca" {
        return None;
    }
    match attr_of(ctx, module, op, "elem_type")? {
        AttrValue::Type(ty, _) => Some(*ty),
        _ => None,
    }
}

fn is_large_aggregate(ctx: &Context, rules: Rules, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Struct { .. } | Type::Array { .. }) => {
            layout_for(rules, ctx, ty.base()).is_some_and(|l| l.size > SRET_THRESHOLD_BYTES)
        }
        _ => false,
    }
}

/// Checks if `val` is a single-element `llvm.alloca` of `elem_ty` whose uses are all
/// pointer-safe (no `llvm.ptrtoint` or escaping store-of-pointer) and returns its defining `OpId`.
fn local_alloca_of(ctx: &Context, module: &Module, val: ValueId, expected_ty: TypeId) -> Option<OpId> {
    let ValueDef::OpResult { op } = module.value(val).def else {
        return None;
    };
    if alloca_elem_type(ctx, module, op)? != expected_ty {
        return None;
    }
    Some(op)
}

/// Returns `true` if `ptr` is derived from `root` via 0+ `llvm.getelementptr` ops.
fn is_derived_from(module: &Module, mut ptr: ValueId, root: ValueId) -> bool {
    for _ in 0..16 {
        if ptr == root {
            return true;
        }
        let ValueDef::OpResult { op } = module.value(ptr).def else {
            return false;
        };
        if module.get_string(module.op(op).name) != "llvm.getelementptr" {
            return false;
        }
        let Some(base) = module.op(op).operands.first().map(|u| u.value) else {
            return false;
        };
        ptr = base;
    }
    false
}

/// Checks that `load_op` and `end_op` are in the same block and no op strictly between them
/// can write memory (or contain nested regions that might write `slot`).
fn no_intervening_writes(module: &Module, load_op: OpId, end_op: OpId) -> bool {
    let blk = module.op(load_op).parent;
    if blk != module.op(end_op).parent {
        return false;
    }
    let mut cur = module.op(load_op).next;
    while cur.is_valid() {
        if cur == end_op {
            return true;
        }
        let od = module.op(cur);
        if !od.regions.is_empty() {
            return false;
        }
        let name = module.get_string(od.name);
        if matches!(
            name,
            "llvm.store"
                | "memref.store"
                | "affine.store"
                | "func.call"
                | "func.call_indirect"
                | "dyn.call"
                | "llvm.intr.memcpy"
                | "llvm.intr.memmove"
                | "llvm.intr.memset"
                | "asm.block"
        ) {
            return false;
        }
        cur = od.next;
    }
    false
}

/// Walks up from `op` until we reach a top-level op inside `func`'s body region, returning
/// `(top_level_op, top_level_block)`.
fn enclosing_top_op(module: &Module, func_region: crate::parser::ir::ids::RegionId, mut op: OpId) -> Option<(OpId, BlockId)> {
    for _ in 0..64 {
        let blk = module.op(op).parent;
        if !blk.is_valid() {
            return None;
        }
        let reg = module.block(blk).parent;
        if reg == func_region {
            return Some((op, blk));
        }
        let parent_op = module.region(reg).parent;
        if !parent_op.is_valid() {
            return None;
        }
        op = parent_op;
    }
    None
}

/// Computes blocks reachable from `start` via CFG successors (optionally blocking `skip`).
fn reachable_blocks(module: &Module, start: BlockId, skip: Option<BlockId>) -> AHashSet<BlockId> {
    let mut visited = AHashSet::new();
    if Some(start) == skip {
        return visited;
    }
    let mut work = vec![start];
    visited.insert(start);
    while let Some(b) = work.pop() {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        for succ in &module.op(tail).successors {
            let sb = succ.block;
            if Some(sb) != skip && visited.insert(sb) {
                work.push(sb);
            }
        }
    }
    visited
}

/// Returns whether `start` can reach `start` via a non-empty CFG path (i.e. lies in a CFG cycle).
fn block_in_cfg_cycle(module: &Module, start: BlockId) -> bool {
    let tail = module.block_tail(start);
    if !tail.is_valid() {
        return false;
    }
    let mut visited = AHashSet::new();
    let mut work: Vec<BlockId> = module.op(tail).successors.iter().map(|s| s.block).collect();
    while let Some(b) = work.pop() {
        if b == start {
            return true;
        }
        if !visited.insert(b) {
            continue;
        }
        let t = module.block_tail(b);
        if !t.is_valid() {
            continue;
        }
        for succ in &module.op(t).successors {
            work.push(succ.block);
        }
    }
    false
}

/// Collects all transitive uses of `root` (following pointer-deriving ops like `llvm.getelementptr`)
/// using the editor's use-list in `O(uses)` time.
fn collect_ptr_uses(ed: &Editor<'_>, root: ValueId) -> Vec<(OpId, crate::parser::pass::UseSlot)> {
    let m = ed.module();
    let mut out = Vec::new();
    let mut seen_vals = AHashSet::new();
    let mut work = vec![root];
    seen_vals.insert(root);
    while let Some(v) = work.pop() {
        for u in ed.uses().uses_of(v) {
            out.push((u.op, u.slot));
            let od = m.op(u.op);
            let oname = m.get_string(od.name);
            if matches!(oname, "llvm.getelementptr" | "llvm.bitcast" | "memref.cast")
                && u.slot == crate::parser::pass::UseSlot::Operand(0)
                && let Some(&(res, _)) = od.results.first()
                && seen_vals.insert(res)
            {
                work.push(res);
            }
        }
    }
    out
}

/// Checks via CFG dominance/reachability that `dst` is never used before `store_op` (or on any path
/// bypassing `store_op`).
fn dst_unused_before(
    ed: &Editor<'_>,
    func: OpId,
    dst: ValueId,
    store_op: OpId,
    blk_pos: &AHashMap<OpId, usize>,
) -> bool {
    let m = ed.module();
    let Some(&func_region) = m.op(func).regions.first() else {
        return false;
    };
    let Some(&entry_blk) = m.region(func_region).blocks.first() else {
        return false;
    };
    let store_blk = m.op(store_op).parent;
    if m.block(store_blk).parent != func_region || block_in_cfg_cycle(m, store_blk) {
        return false;
    }
    let Some(&store_pos) = blk_pos.get(&store_op) else {
        return false;
    };
    let reachable_without_store = reachable_blocks(m, entry_blk, Some(store_blk));
    let reachable_from_store = reachable_blocks(m, store_blk, None);
    for (uop, _) in collect_ptr_uses(ed, dst) {
        if uop == store_op {
            continue;
        }
        let Some((top_op, top_blk)) = enclosing_top_op(m, func_region, uop) else {
            return false;
        };
        if top_blk == store_blk {
            // Must appear strictly AFTER `store_op` in `store_blk`.
            if blk_pos.get(&top_op).copied().unwrap_or(0) <= store_pos {
                return false;
            }
        } else {
            // Must be strictly dominated by `store_blk` (only reachable through `store_blk`).
            if !reachable_from_store.contains(&top_blk) || reachable_without_store.contains(&top_blk) {
                return false;
            }
        }
    }
    true
}

/// Checks via CFG reachability that `tmp` (and any GEPs derived from it) does not escape and has NO
/// uses after `end_op` in `func`.
fn tmp_dead_after(
    ed: &Editor<'_>,
    func: OpId,
    tmp: ValueId,
    load_op: OpId,
    end_op: OpId,
    blk_pos: &AHashMap<OpId, usize>,
) -> bool {
    let m = ed.module();
    let Some(&func_region) = m.op(func).regions.first() else {
        return false;
    };
    let end_blk = m.op(end_op).parent;
    if m.block(end_blk).parent != func_region || block_in_cfg_cycle(m, end_blk) {
        return false;
    }
    let Some(&end_pos) = blk_pos.get(&end_op) else {
        return false;
    };
    let mut after_end_blks = AHashSet::new();
    let tail = m.block_tail(end_blk);
    if tail.is_valid() {
        for succ in &m.op(tail).successors {
            for b in reachable_blocks(m, succ.block, None) {
                after_end_blks.insert(b);
            }
        }
    }
    for (uop, slot) in collect_ptr_uses(ed, tmp) {
        if uop == load_op || uop == end_op {
            continue;
        }
        let oname = m.get_string(m.op(uop).name);
        if oname == "llvm.ptrtoint" {
            return false;
        }
        if oname == "llvm.store" && slot == crate::parser::pass::UseSlot::Operand(0) {
            return false;
        }
        let Some((top_op, top_blk)) = enclosing_top_op(m, func_region, uop) else {
            return false;
        };
        if top_blk == end_blk {
            if blk_pos.get(&top_op).copied().unwrap_or(usize::MAX) >= end_pos {
                return false;
            }
        } else if after_end_blks.contains(&top_blk) {
            return false;
        }
    }
    true
}

/// Whether a callee may write its result straight into `dst` in place of the `store_op` that follows the call. It then
/// writes while it still runs, so nothing it can reach may hold `dst`'s address: `dst` is the caller's own result slot, or
/// lives in a local `alloca` whose address is only used to load, store and offset until after the store. No argument of the
/// call may share its base.
fn private_destination(
    ed: &Editor<'_>,
    dst: ValueId,
    args: &[ValueId],
    store_op: OpId,
    sret_out_ptrs: &AHashSet<ValueId>,
) -> bool {
    let m = ed.module();
    let base = ptr_base(m, dst);
    if args.iter().any(|&a| ptr_base(m, a) == base) {
        return false;
    }
    if sret_out_ptrs.contains(&base) {
        return true;
    }
    if !matches!(m.value(base).def, ValueDef::OpResult { op } if m.get_string(m.op(op).name) == "llvm.alloca") {
        return false;
    }
    let block = m.op(store_op).parent;
    let in_cycle = block_in_cfg_cycle(m, block);
    let after_store: AHashSet<OpId> = m.block_ops(block).skip_while(|&o| o != store_op).skip(1).collect();
    collect_ptr_uses(ed, base).into_iter().all(|(user, slot)| match m.get_string(m.op(user).name) {
        "llvm.load" => true,
        "llvm.getelementptr" => slot == UseSlot::Operand(0),
        "llvm.store" if slot == UseSlot::Operand(1) => true,
        // anything else may keep the address: only after the store, and never again before it
        _ => !in_cycle && after_store.contains(&user),
    })
}

/// Intra-function copy elision: folds `%tmp = alloca; ...; %v = load %tmp; store %v, %dst`
/// directly into `%dst` whenever `%dst` is unused before the store and `%tmp` is dead after.
fn elide_local_copies(ed: &mut Editor<'_>, ctx: &Context, target: OpId) -> u64 {
    let mut total = 0u64;
    let func_name = ed.module().intern_string("func.func");
    let funcs: Vec<OpId> = ops_under(ed.module(), target)
        .into_iter()
        .filter(|&o| ed.module().op(o).name == func_name)
        .collect();

    for func in funcs {
        if !ed.module().ops.contains(func) {
            continue;
        }
        for _ in 0..16 {
            let candidate = {
                let m = ed.module();
                let mut found = None;
                for op in ops_under(m, func) {
                    let oname = m.get_string(m.op(op).name);
                    if oname == "llvm.intr.memcpy" && m.op(op).operands.len() == 3 {
                        let dst = m.op(op).operands[0].value;
                        let tmp = m.op(op).operands[1].value;
                        let len_val = m.op(op).operands[2].value;
                        if tmp == dst {
                            continue;
                        }
                        let ValueDef::OpResult { op: tmp_alloca } = m.value(tmp).def else {
                            continue;
                        };
                        let Some(val_ty) = alloca_elem_type(ctx, m, tmp_alloca) else {
                            continue;
                        };
                        if local_alloca_of(ctx, m, tmp, val_ty) != Some(tmp_alloca) {
                            continue;
                        }
                        let Some(layout) = layout_for(Rules::of(&m.target), ctx, val_ty) else {
                            continue;
                        };
                        // Verify memcpy byte length matches the exact alloca element size.
                        let len_ok = matches!(
                            m.value(len_val).def,
                            ValueDef::OpResult { op: lop }
                                if m.get_string(m.op(lop).name) == "arith.constant"
                                    && matches!(
                                        attr_of(ctx, m, lop, "value"),
                                        Some(AttrValue::Typed { value, .. })
                                            if matches!(ctx.get_attr(*value), Some(AttrValue::Int(id, _)) if m.get_int(*id) == Some(i128::from(layout.size)))
                                    )
                        );
                        if !len_ok {
                            continue;
                        }
                        let dst_ok = match m.value(dst).def {
                            ValueDef::OpResult { op: dst_op } => {
                                alloca_elem_type(ctx, m, dst_op) == Some(val_ty)
                                    && m.op(dst_op).parent == m.op(tmp_alloca).parent
                            }
                            ValueDef::BlockArg { block, .. } => {
                                m.op(func)
                                    .regions
                                    .first()
                                    .and_then(|&r| m.region(r).blocks.first())
                                    .copied()
                                    == Some(block)
                            }
                            _ => false,
                        };
                        if !dst_ok {
                            continue;
                        }
                        if let ValueDef::OpResult { op: dst_op } = m.value(dst).def {
                            let blk = m.op(tmp_alloca).parent;
                            let mut seen_dst = false;
                            for bo in m.block_ops(blk) {
                                if bo == dst_op {
                                    seen_dst = true;
                                    break;
                                }
                                if bo == tmp_alloca {
                                    break;
                                }
                            }
                            if !seen_dst {
                                continue;
                            }
                        }
                        let blk_pos: AHashMap<OpId, usize> = m
                            .block_ops(m.op(op).parent)
                            .enumerate()
                            .map(|(i, bo)| (bo, i))
                            .collect();
                        if !dst_unused_before(ed, func, dst, op, &blk_pos) {
                            continue;
                        }
                        if !tmp_dead_after(ed, func, tmp, op, op, &blk_pos) {
                            continue;
                        }
                        found = Some((tmp_alloca, tmp, None, op, dst));
                        break;
                    }
                    if oname != "llvm.store" || m.op(op).operands.len() != 2 {
                        continue;
                    }
                    let val = m.op(op).operands[0].value;
                    let dst = m.op(op).operands[1].value;
                    let val_ty = m.value(val).ty;
                    // Only elide aggregate copies (or any matching-type copy from a temp alloca).
                    if !matches!(ctx.get_type(val_ty.base()), Some(Type::Struct { .. } | Type::Array { .. })) {
                        continue;
                    }
                    let ValueDef::OpResult { op: load_op } = m.value(val).def else {
                        continue;
                    };
                    if m.get_string(m.op(load_op).name) != "llvm.load"
                        || m.op(load_op).operands.len() != 1
                    {
                        continue;
                    }
                    // `val` must only be used by this store.
                    if ed.uses().uses_of(val).len() != 1 {
                        continue;
                    }
                    let tmp = m.op(load_op).operands[0].value;
                    if tmp == dst {
                        continue;
                    }
                    let Some(tmp_alloca) = local_alloca_of(ctx, m, tmp, val_ty) else {
                        continue;
                    };
                    // `dst` must be either a local `llvm.alloca` of the same type OR a `!llvm.ptr` function arg.
                    let dst_ok = match m.value(dst).def {
                        ValueDef::OpResult { op: dst_op } => {
                            alloca_elem_type(ctx, m, dst_op) == Some(val_ty)
                                && m.op(dst_op).parent == m.op(tmp_alloca).parent
                        }
                        ValueDef::BlockArg { block, .. } => {
                            m.op(func)
                                .regions
                                .first()
                                .and_then(|&r| m.region(r).blocks.first())
                                .copied()
                                == Some(block)
                        }
                        _ => false,
                    };
                    if !dst_ok {
                        continue;
                    }
                    // Ensure `dst` dominates `tmp_alloca` (if both are ops in entry block, `dst` precedes `tmp_alloca`).
                    if let ValueDef::OpResult { op: dst_op } = m.value(dst).def {
                        let blk = m.op(tmp_alloca).parent;
                        let mut seen_dst = false;
                        for bo in m.block_ops(blk) {
                            if bo == dst_op {
                                seen_dst = true;
                                break;
                            }
                            if bo == tmp_alloca {
                                break;
                            }
                        }
                        if !seen_dst {
                            continue;
                        }
                    }
                    if !no_intervening_writes(m, load_op, op) {
                        continue;
                    }
                    let blk_pos: AHashMap<OpId, usize> = m
                        .block_ops(m.op(op).parent)
                        .enumerate()
                        .map(|(i, bo)| (bo, i))
                        .collect();
                    if !dst_unused_before(ed, func, dst, op, &blk_pos) {
                        continue;
                    }
                    if !tmp_dead_after(ed, func, tmp, load_op, op, &blk_pos) {
                        continue;
                    }
                    found = Some((tmp_alloca, tmp, Some(load_op), op, dst));
                    break;
                }
                found
            };

            let Some((tmp_alloca, tmp, load_op, store_op, dst)) = candidate else {
                break;
            };
            ed.erase_op(store_op);
            if let Some(lop) = load_op {
                ed.erase_op(lop);
            }
            ed.replace_all_uses(tmp, dst);
            if ed.module().ops.contains(tmp_alloca) && ed.uses().uses_of(tmp).is_empty() {
                ed.erase_op(tmp_alloca);
            }
            total += 1;
        }
    }
    total
}

/// Checks if a `func.func` has any forbidden attributes (`symbol`, `cc`, `lib`, `generics`, `runtime`).
fn is_abi_pinned_func(ctx: &Context, module: &Module, fop: OpId) -> bool {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(fop).attrs) else {
        return false;
    };
    for &(k, _) in items {
        let name = module.get_string(k);
        if matches!(name, "symbol" | "cc" | "lib" | "generics" | "runtime") {
            return true;
        }
    }
    false
}

/// Collects symbols whose addresses are taken (via `func.constant`, `llvm.mlir.addressof`, or global `relocs`).
fn address_taken_symbols(ctx: &Context, module: &Module, root: OpId) -> AHashSet<IdentifierId> {
    let mut out = AHashSet::new();
    for op in ops_under(module, root) {
        let oname = module.get_string(module.op(op).name);
        match oname {
            "func.constant" => {
                if let Some(AttrValue::SymbolRef(parts, _)) = attr_of(ctx, module, op, "value")
                    && let Some(&sym) = parts.last()
                {
                    out.insert(sym);
                }
            }
            "llvm.mlir.addressof" => {
                if let Some(AttrValue::SymbolRef(parts, _)) = attr_of(ctx, module, op, "global_name")
                    && let Some(&sym) = parts.last()
                {
                    out.insert(sym);
                }
            }
            "llvm.mlir.global" => {
                if let Some(AttrValue::List(relocs, _)) = attr_of(ctx, module, op, "relocs") {
                    for r in relocs {
                        if let AttrValue::Dict(items, _) = r {
                            let sk = module.attr_key("symbol");
                            if let Some((_, sv)) = items.iter().find(|(k, _)| *k == sk)
                                && let Some(AttrValue::SymbolRef(parts, _)) = ctx.get_attr(*sv)
                                && let Some(&sym) = parts.last()
                            {
                                out.insert(sym);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Interprocedural SRET + NRVO + multi-hop destination forwarding for internal large-return helpers.
fn convert_large_returns_to_sret(ed: &mut Editor<'_>, ctx: &Context, target: OpId) -> (u64, AHashSet<ValueId>) {
    let root = ed.module().root;
    let rules = Rules::of(&ed.module().target);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i64_ty = ctx.intern_type(Type::Integer(64));

    // 1. Scan module for functions, direct calls, and address-taken symbols.
    let (candidates, calls_by_sym): (Vec<(OpId, IdentifierId, TypeSig, TypeId)>, AHashMap<IdentifierId, Vec<OpId>>) = {
        let m = ed.module();
        let addr_taken = address_taken_symbols(ctx, m, root);
        let mut calls_by_sym: AHashMap<IdentifierId, Vec<OpId>> = AHashMap::new();
        for op in ops_under(m, root) {
            if m.get_string(m.op(op).name) == "func.call"
                && let Some(sym) = callee_name(m, ctx, op)
            {
                calls_by_sym.entry(sym).or_default().push(op);
            }
        }
        let mut candidates = Vec::new();
        let func_name = m.intern_string("func.func");
        for fop in ops_under(m, target) {
            if m.op(fop).name != func_name {
                continue;
            }
            let sym = m.op(fop).sym_name;
            if !sym.is_valid() || addr_taken.contains(&sym) || is_abi_pinned_func(ctx, m, fop) {
                continue;
            }
            // Must have a non-empty body and at least one direct call in this module
            // (so top-level entrypoints like `main` keep their original return value).
            let Some(&reg) = m.op(fop).regions.first() else { continue };
            if m.region(reg).blocks.is_empty() {
                continue;
            }
            if !calls_by_sym.get(&sym).is_some_and(|v| !v.is_empty()) {
                continue;
            }
            let Some(AttrValue::Type(fn_ty, _)) = attr_of(ctx, m, fop, "function_type") else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(fn_ty.base()) else {
                continue;
            };
            if sig.outputs.len() != 1 {
                continue;
            }
            let ret_ty = sig.outputs[0];
            if !is_large_aggregate(ctx, rules, ret_ty) {
                continue;
            }
            // All calls to `sym` must have matching single result of `ret_ty`.
            let all_match = calls_by_sym[&sym].iter().all(|&c| {
                let d = m.op(c);
                d.results.len() == 1 && m.value(d.results[0].0).ty == ret_ty
            });
            if !all_match {
                continue;
            }
            candidates.push((fop, sym, sig.clone(), ret_ty));
        }
        // by name, not by where they are in the module (which the order of lowering decides): the slots made for the calls
        // then come in the same order in every build, and a cached object of the caller stays good
        candidates.sort_by(|a, b| m.get_ident(a.1).cmp(m.get_ident(b.1)));
        (candidates, calls_by_sym)
    };

    if candidates.is_empty() {
        return (0, AHashSet::new());
    }

    // Order callers before callees? Actually: if we rewrite ALL function bodies FIRST (turning
    // `func.return %v` into `llvm.store %v, %__rls_out; func.return`) AND THEN rewrite ALL call
    // sites, then when `wrapBig`'s body already has `%r = func.call @makeBig; llvm.store %r, %__rls_out`,
    // rewriting `@makeBig`'s call site automatically forwards `%__rls_out` straight into `@makeBig`!
    let mut converted = 0u64;
    let mut sret_out_ptrs = AHashSet::new();

    // Phase A: Rewrite every candidate function's signature & `func.return`s (with NRVO!).
    for &(fop, _, ref sig, ret_ty) in &candidates {
        if !ed.module().ops.contains(fop) {
            continue;
        }
        let entry = ed.module().region(ed.module().op(fop).regions[0]).blocks[0];
        let out_ptr = ed.add_block_arg(entry, ptr_ty);
        sret_out_ptrs.insert(out_ptr);

        // Update `function_type` attribute: append `!llvm.ptr` input, clear outputs.
        let mut new_inputs = sig.inputs.clone();
        new_inputs.push(ptr_ty);
        let new_fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: new_inputs,
            outputs: SmallVec::new(),
        }));
        let fn_ty_attr = ctx.intern_attr(AttrValue::Type(new_fn_ty, TokenSpanIndex::INVALID));
        ed.set_attr(ctx, fop, "function_type", fn_ty_attr);

        // Keep `arg_attrs` aligned (or synthesize it) with `{noalias, writeonly, nocapture, nonnull, noundef}`
        // on the new trailing SRET out-pointer, drop `res_attrs`, and strip `pure`/`memory` since
        // the converted function now writes through `%out`.
        {
            let mut new_list = match attr_of(ctx, ed.module(), fop, "arg_attrs") {
                Some(AttrValue::List(list, _)) => list.clone(),
                _ => vec![AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID); sig.inputs.len()],
            };
            let noalias_k = ed.module().attr_key("noalias");
            let writeonly_k = ed.module().attr_key("writeonly");
            let nocapture_k = ed.module().attr_key("nocapture");
            let nonnull_k = ed.module().attr_key("nonnull");
            let noundef_k = ed.module().attr_key("noundef");
            let slot_k = ed.module().attr_key("result_slot");
            let unit_v = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
            new_list.push(AttrValue::Dict(
                vec![
                    (noalias_k, unit_v),
                    (writeonly_k, unit_v),
                    (nocapture_k, unit_v),
                    (nonnull_k, unit_v),
                    (noundef_k, unit_v),
                    // the ownership pass reads this parameter as one written by the callee (`out`)
                    (slot_k, unit_v),
                ],
                TokenSpanIndex::INVALID,
            ));
            let list_attr = ctx.intern_attr(AttrValue::List(new_list, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, fop, "arg_attrs", list_attr);
        }
        ed.remove_attr(ctx, fop, "res_attrs");
        ed.remove_attr(ctx, fop, "pure");
        ed.remove_attr(ctx, fop, "memory");
        ed.remove_attr(ctx, fop, "readonly");
        ed.remove_attr(ctx, fop, "argmem_effect");

        // Rewrite every `func.return %v` in `fop`.
        let returns: Vec<OpId> = ops_under(ed.module(), fop)
            .into_iter()
            .filter(|&o| ed.module().get_string(ed.module().op(o).name) == "func.return")
            .collect();
        let single_ret = returns.len() == 1;
        for ret_op in returns {
            if ed.module().op(ret_op).operands.len() != 1 {
                continue;
            }
            let val = ed.module().op(ret_op).operands[0].value;
            // NRVO fast path: `func.return (llvm.load %slot)` where `%slot` is a local `alloca`
            // of `ret_ty` that is dead after this return (on single-return functions, or when
            // `%slot` is used exclusively within this return's block).
            let nrvo_slot = {
                let m = ed.module();
                if let ValueDef::OpResult { op: load_op } = m.value(val).def
                    && m.get_string(m.op(load_op).name) == "llvm.load"
                    && m.op(load_op).operands.len() == 1
                    && ed.uses().uses_of(val).len() == 1
                {
                    let slot = m.op(load_op).operands[0].value;
                    let blk_pos: AHashMap<OpId, usize> = m
                        .block_ops(m.op(ret_op).parent)
                        .enumerate()
                        .map(|(i, bo)| (bo, i))
                        .collect();
                    if let Some(alloca_op) = local_alloca_of(ctx, m, slot, ret_ty)
                        && no_intervening_writes(m, load_op, ret_op)
                        && tmp_dead_after(ed, fop, slot, load_op, ret_op, &blk_pos)
                    {
                        let same_blk_only = single_ret || {
                            let rb = m.op(ret_op).parent;
                            ed.uses().uses_of(slot).iter().all(|u| m.op(u.op).parent == rb)
                        };
                        same_blk_only.then_some((alloca_op, slot, load_op))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((alloca_op, slot, load_op)) = nrvo_slot {
                ed.set_operands(ret_op, &[]);
                ed.erase_op(load_op);
                ed.replace_all_uses(slot, out_ptr);
                if ed.module().ops.contains(alloca_op) && ed.uses().uses_of(slot).is_empty() {
                    ed.erase_op(alloca_op);
                }
            } else {
                ed.create_op_before(ctx, ret_op, "llvm.store", &[val, out_ptr], &[], &[]);
                ed.set_operands(ret_op, &[]);
            }
        }
        converted += 1;
    }

    // Phase B: Rewrite every `func.call @sym(...)` site to pass the destination pointer directly!
    for &(_, sym, _, ret_ty) in &candidates {
        let Some(calls) = calls_by_sym.get(&sym) else { continue };
        for &call_op in calls {
            if !ed.module().ops.contains(call_op) {
                continue;
            }
            let old_res = ed.module().op(call_op).results[0].0;
            let orig_args: SmallVec<[ValueId; 8]> = ed
                .module()
                .op(call_op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let call_attrs: Vec<(String, crate::parser::ir::ids::AttrId)> =
                match ctx.get_attr(ed.module().op(call_op).attrs) {
                    Some(AttrValue::Dict(items, _)) => items
                        .iter()
                        .map(|&(k, v)| (ed.module().get_string(k).to_owned(), v))
                        .collect(),
                    _ => Vec::new(),
                };
            let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                call_attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();

            // Direct-destination fast path: `llvm.store %old_res, %dst` follows the call with only pure ops between
            // (and `%old_res` has no other uses). This also handles multi-hop SRET forwarding (`wrapBig` -> `makeBig` ->
            // `%__rls_out`) with no stack slot. Anything else between, a drop of `%dst`'s old value above all, may reach
            // `dst` through another SSA value holding the same address, so the callee must not write there yet.
            let direct_store = {
                let uses = ed.uses().uses_of(old_res);
                if uses.len() == 1 && uses[0].slot == UseSlot::Operand(0) {
                    let store_op = uses[0].op;
                    let m = ed.module();
                    if m.get_string(m.op(store_op).name) == "llvm.store"
                        && m.op(store_op).operands.len() == 2
                        && m.op(store_op).parent == m.op(call_op).parent
                    {
                        let dst = m.op(store_op).operands[1].value;
                        let between: Vec<OpId> = m
                            .block_ops(m.op(call_op).parent)
                            .skip_while(|&o| o != call_op)
                            .skip(1)
                            .take_while(|&o| o != store_op)
                            .collect();
                        let pure = between.iter().all(|&o| {
                            matches!(
                                m.get_string(m.op(o).name),
                                "arith.constant"
                                    | "llvm.alloca"
                                    | "llvm.getelementptr"
                                    | "llvm.mlir.zero"
                                    | "llvm.mlir.undef"
                                    | "struct.make"
                                    | "array.make"
                            )
                        });
                        // when `dst`, or what it is computed from, comes after the call, the new call goes to the store
                        let dst_after_call = between
                            .iter()
                            .any(|&o| m.op(o).results.iter().any(|(v, _)| is_derived_from(m, dst, *v)));
                        (pure && private_destination(ed, dst, &orig_args, store_op, &sret_out_ptrs))
                            .then_some((store_op, dst, dst_after_call))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some((store_op, dst, insert_at_store)) = direct_store {
                let mut new_args = orig_args;
                new_args.push(dst);
                let anchor = if insert_at_store { store_op } else { call_op };
                ed.create_op_before(ctx, anchor, "func.call", &new_args, &[], &attr_refs);
                ed.erase_op(store_op);
                ed.erase_op(call_op);
            } else {
                // Allocate a temporary slot in the caller's entry block, call into it, and load.
                let caller_entry = find_enclosing_func_entry(ed.module(), call_op)
                    .unwrap_or_else(|| ed.module().op(call_op).parent);
                let first_op = ed.module().block_ops(caller_entry).next().unwrap_or(call_op);
                let c1_id = ed.module().intern_int(1);
                let c1_inner = ctx.intern_attr(AttrValue::Int(c1_id, TokenSpanIndex::INVALID));
                let c1_typed = ctx.intern_attr(AttrValue::Typed {
                    value: c1_inner,
                    ty: i64_ty,
                    span: TokenSpanIndex::INVALID,
                });
                let c1_op = ed.create_op_before(
                    ctx,
                    first_op,
                    "arith.constant",
                    &[],
                    &[i64_ty],
                    &[("value", c1_typed)],
                );
                let c1_val = ed.module().op(c1_op).results[0].0;
                let ety_attr = ctx.intern_attr(AttrValue::Type(ret_ty, TokenSpanIndex::INVALID));
                let slot_op = ed.create_op_before(
                    ctx,
                    first_op,
                    "llvm.alloca",
                    &[c1_val],
                    &[ptr_ty],
                    &[("elem_type", ety_attr)],
                );
                let slot_val = ed.module().op(slot_op).results[0].0;
                let mut new_args = orig_args;
                new_args.push(slot_val);
                ed.create_op_before(ctx, call_op, "func.call", &new_args, &[], &attr_refs);
                let load_op = ed.create_op_before(ctx, call_op, "llvm.load", &[slot_val], &[ret_ty], &[]);
                let loaded_val = ed.module().op(load_op).results[0].0;
                ed.replace_all_uses(old_res, loaded_val);
                ed.erase_op(call_op);
            }
        }
    }

    (converted, sret_out_ptrs)
}

/// Decomposes stores of large `struct.make` aggregates (`size > 32`) into field-by-field GEP + stores,
/// and lowers large single-use `llvm.load` → `llvm.store` copies (`size > 32`) into `llvm.intr.memcpy`.
fn decompose_large_struct_stores(
    ed: &mut Editor<'_>,
    ctx: &Context,
    target: OpId,
    sret_out_ptrs: &AHashSet<ValueId>,
) -> u64 {
    let rules = Rules::of(&ed.module().target);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i64_ty = ctx.intern_type(Type::Integer(64));
    let mut total = 0u64;

    for _round in 0..8 {
        let mut changed = 0u64;

        // 1. Decompose `llvm.store %s, %dst` where `%s = struct.make %f0, ...` (single use, non-packed, size > 32)
        //    and `dst` is not read before `store_op` in this block (e.g. SRET out-ptr or fresh alloca).
        let store_plans: Vec<(OpId, OpId, ValueId, Vec<(ValueId, u64)>)> = {
            let m = ed.module();
            let store_name = m.intern_string("llvm.store");
            let make_name = m.intern_string("struct.make");
            let mut plans = Vec::new();
            for op in ops_under(m, target) {
                if m.op(op).name != store_name || m.op(op).operands.len() != 2 {
                    continue;
                }
                let val = m.op(op).operands[0].value;
                let dst = m.op(op).operands[1].value;
                let crate::parser::ir::value::ValueDef::OpResult { op: make_op, .. } = m.value(val).def else {
                    continue;
                };
                if m.op(make_op).name != make_name || ed.uses().uses_of(val).len() != 1 {
                    continue;
                }
                let sty = m.value(val).ty;
                let Some(Type::Struct { fields, layout }) = ctx.get_type(sty.base()) else { continue };
                if layout.contains(crate::parser::ir::types::StructLayout::PACKED)
                    || fields.len() != m.op(make_op).operands.len()
                {
                    continue;
                }
                let Some(tl) = layout_for(rules, ctx, sty) else { continue };
                if tl.size <= 32 {
                    continue;
                }
                // Ensure `dst` is not read before `op` (so writing fields directly into `dst` cannot clobber a source).
                let blk = m.op(op).parent;
                let mut seen_store = false;
                let mut dst_used_before = false;
                for bo in m.block_ops(blk) {
                    if bo == op {
                        seen_store = true;
                        break;
                    }
                    if m.op(bo).operands.iter().any(|u| u.value == dst) {
                        dst_used_before = true;
                        break;
                    }
                }
                if !seen_store || dst_used_before {
                    continue;
                }
                let Some(offsets) = crate::parser::ir::layout::field_offsets_cached(m, ctx, sty) else {
                    continue;
                };
                let field_ops: Vec<(ValueId, u64)> = m
                    .op(make_op)
                    .operands
                    .iter()
                    .zip(offsets.iter().copied())
                    .map(|(u, off)| (u.value, off))
                    .collect();
                plans.push((op, make_op, dst, field_ops));
            }
            plans
        };

        for (store_op, make_op, dst, field_ops) in store_plans {
            if !ed.module().ops.contains(store_op) || !ed.module().ops.contains(make_op) {
                continue;
            }
            for (fval, off) in field_ops {
                let fptr = if off == 0 {
                    dst
                } else {
                    let sp = crate::parser::ir::loc::TokenSpanIndex::INVALID;
                    let elem_attr = ctx.intern_attr(AttrValue::Type(i8_ty, sp));
                    let idx_int = ed.module().intern_int(i128::from(off));
                    let idx_attr = ctx.intern_attr(AttrValue::List(vec![AttrValue::Int(idx_int, sp)], sp));
                    let inbounds_attr = ctx.intern_attr(AttrValue::Unit(sp));
                    let gep = ed.create_op_before(
                        ctx,
                        store_op,
                        "llvm.getelementptr",
                        &[dst],
                        &[ptr_ty],
                        &[
                            ("elem_type", elem_attr),
                            ("inbounds", inbounds_attr),
                            ("rawConstantIndices", idx_attr),
                        ],
                    );
                    ed.module().op(gep).results[0].0
                };
                ed.create_op_before(ctx, store_op, "llvm.store", &[fval, fptr], &[], &[]);
            }
            ed.erase_op(store_op);
            if ed.module().ops.contains(make_op) {
                ed.erase_op(make_op);
            }
            changed += 1;
        }

        // 2. Replace `llvm.store (llvm.load %src), %dst` of large type (`size > 32`) with `llvm.intr.memcpy`.
        let copy_plans: Vec<(OpId, OpId, ValueId, ValueId, u64)> = {
            let m = ed.module();
            let store_name = m.intern_string("llvm.store");
            let load_name = m.intern_string("llvm.load");
            let mut plans = Vec::new();
            for op in ops_under(m, target) {
                if m.op(op).name != store_name || m.op(op).operands.len() != 2 {
                    continue;
                }
                let val = m.op(op).operands[0].value;
                let dst = m.op(op).operands[1].value;
                let crate::parser::ir::value::ValueDef::OpResult { op: load_op, .. } = m.value(val).def else {
                    continue;
                };
                if m.op(load_op).name != load_name
                    || m.op(load_op).operands.len() != 1
                    || m.op(load_op).parent != m.op(op).parent
                    || ed.uses().uses_of(val).len() != 1
                {
                    continue;
                }
                let ty = m.value(val).ty;
                let Some(tl) = layout_for(rules, ctx, ty) else { continue };
                let src = m.op(load_op).operands[0].value;
                if tl.size <= 32 || !no_intervening_writes_may_alias(m, sret_out_ptrs, load_op, op, src, dst) {
                    continue;
                }
                plans.push((op, load_op, dst, src, tl.size));
            }
            plans
        };

        for (store_op, load_op, dst, src, size) in copy_plans {
            if !ed.module().ops.contains(store_op) || !ed.module().ops.contains(load_op) {
                continue;
            }
            if dst != src {
                let sp = crate::parser::ir::loc::TokenSpanIndex::INVALID;
                let sz_int = ed.module().intern_int(i128::from(size));
                let sz_raw = ctx.intern_attr(AttrValue::Int(sz_int, sp));
                let sz_attr = ctx.intern_attr(AttrValue::Typed { value: sz_raw, ty: i64_ty, span: sp });
                let c_op = ed.create_op_before(ctx, store_op, "arith.constant", &[], &[i64_ty], &[("value", sz_attr)]);
                let len_val = ed.module().op(c_op).results[0].0;
                let vol_attr = ctx.intern_attr(AttrValue::Bool(false, sp));
                ed.create_op_before(
                    ctx,
                    store_op,
                    "llvm.intr.memcpy",
                    &[dst, src, len_val],
                    &[],
                    &[("isVolatile", vol_attr)],
                );
            }
            ed.erase_op(store_op);
            if ed.module().ops.contains(load_op) {
                ed.erase_op(load_op);
            }
            changed += 1;
        }

        total += changed;
        if changed == 0 {
            break;
        }
    }
    total
}

/// Strips `llvm.getelementptr` chains back to the root base pointer value.
fn ptr_base(m: &Module, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        if let crate::parser::ir::value::ValueDef::OpResult { op, .. } = m.value(v).def
            && m.get_string(m.op(op).name) == "llvm.getelementptr"
            && let Some(u) = m.op(op).operands.first()
        {
            v = u.value;
            continue;
        }
        break;
    }
    v
}

/// True when `a` and `b` have provably disjoint root base pointers:
/// two distinct `llvm.alloca`s, an `llvm.alloca` vs a block argument, or two distinct block arguments
/// where one is a fresh `noalias writeonly` SRET out-pointer created by RLS.
fn disjoint_bases(m: &Module, sret_out_ptrs: &AHashSet<ValueId>, a: ValueId, b: ValueId) -> bool {
    let ba = ptr_base(m, a);
    let bb = ptr_base(m, b);
    if ba == bb {
        return false;
    }
    let is_alloca = |v: ValueId| {
        matches!(m.value(v).def, crate::parser::ir::value::ValueDef::OpResult { op, .. } if m.get_string(m.op(op).name) == "llvm.alloca")
    };
    let is_arg = |v: ValueId| matches!(m.value(v).def, crate::parser::ir::value::ValueDef::BlockArg { .. });
    if (is_alloca(ba) && (is_alloca(bb) || is_arg(bb))) || (is_alloca(bb) && is_arg(ba)) {
        return true;
    }
    if is_arg(ba) && is_arg(bb) && (sret_out_ptrs.contains(&ba) || sret_out_ptrs.contains(&bb)) {
        return true;
    }
    false
}

/// Like `no_intervening_writes`, but ignores stores/memcpys whose destination base pointer is provably
/// disjoint from `src` (e.g. sibling field stores into an SRET `noalias` out-pointer or fresh alloca).
fn no_intervening_writes_may_alias(
    m: &Module,
    sret_out_ptrs: &AHashSet<ValueId>,
    from: OpId,
    to: OpId,
    src: ValueId,
    _dst: ValueId,
) -> bool {
    let blk = m.op(from).parent;
    if m.op(to).parent != blk {
        return false;
    }
    let mut active = false;
    for op in m.block_ops(blk) {
        if op == from {
            active = true;
            continue;
        }
        if op == to {
            return true;
        }
        if !active {
            continue;
        }
        let name = m.get_string(m.op(op).name);
        match name {
            "llvm.store" if m.op(op).operands.len() == 2 => {
                let wdst = m.op(op).operands[1].value;
                if !disjoint_bases(m, sret_out_ptrs, wdst, src) {
                    return false;
                }
            }
            "llvm.intr.memcpy" | "llvm.intr.memcpy.inline" if m.op(op).operands.len() >= 2 => {
                let wdst = m.op(op).operands[0].value;
                if !disjoint_bases(m, sret_out_ptrs, wdst, src) {
                    return false;
                }
            }
            "llvm.load"
            | "llvm.getelementptr"
            | "llvm.alloca"
            | "arith.constant"
            | "struct.make"
            | "struct.extract"
            | "memref.from_ptr"
            | "memref.as_ptr"
            | "memref.dim"
            | "ub.poison" => {}
            _ => return false,
        }
    }
    false
}

fn find_enclosing_func_entry(module: &Module, mut op: OpId) -> Option<BlockId> {
    let func = module.intern_string("func.func");
    loop {
        if module.op(op).name == func {
            let reg = *module.op(op).regions.first()?;
            return module.region(reg).blocks.first().copied();
        }
        let blk = module.op(op).parent;
        if !blk.is_valid() {
            return None;
        }
        op = module.region(module.block(blk).parent).parent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::pass::{PassManager, PassTarget, Pipeline};
    use crate::vm::{Value, Vm};

    fn run_rls(src: &str) -> String {
        let mut out = crate::testing::convert::run(src);
        assert!(out.diagnostics.is_empty(), "convert failed:\n{}", out.diagnostics);
        let mut pipeline = Pipeline::new(PassTarget::Module);
        pipeline.add(RlsPass);
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = dark_lang_diagnostics::consumer::StringConsumer::new();
        let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&out.ctx, &mut out.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("rls failed:\n{}", capture.take()));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&out.ctx, &out.module)
            .unwrap();
        text
    }

    #[test]
    fn a_callers_slots_do_not_depend_on_the_order_of_its_callees() {
        let big = |name: &str, ty: &str| {
            format!("func.func @{name}(%p: !llvm.ptr) -> {ty} {{\n  %v = llvm.load %p : !llvm.ptr -> {ty}\n  func.return %v : {ty}\n}}\n")
        };
        let four = "struct<a: i64, b: i64, c: i64, d: i64>";
        let five = "struct<a: i64, b: i64, c: i64, d: i64, e: i64>";
        let main = format!(
            "func.func @main(%p: !llvm.ptr) -> i64 {{\n  %a = func.call @first(%p) : (!llvm.ptr) -> {four}\n  %b = func.call @second(%p) : (!llvm.ptr) -> {five}\n  %x = llvm.extractvalue %a[0] : {four}\n  %y = llvm.extractvalue %b[0] : {five}\n  %sum = arith.addi %x, %y : i64\n  func.return %sum : i64\n}}\n"
        );
        let caller = |src: String| {
            let out = run_rls(&src);
            out[out.find("func.func @main").unwrap()..].to_owned()
        };
        let one = caller(format!("{}{}{main}", big("first", four), big("second", five)));
        let other = caller(format!("{}{}{main}", big("second", five), big("first", four)));
        assert!(one.contains("llvm.alloca"), "the results must go through slots:\n{one}");
        assert_eq!(one, other);
    }

    #[test]
    fn rls_multi_hop_sret_and_nrvo_eliminates_all_copies_and_executes_on_vm() {
        let src = r#"
func.func @make_big(%n: i64) -> struct<a: i64, b: i64, c: i64, d: i64> {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %off8 = arith.constant 8 : i64
  %off24 = arith.constant 24 : i64
  %n1 = arith.addi %n, %c1 : i64
  %p1 = llvm.getelementptr %tmp[%off8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %p3 = llvm.getelementptr %tmp[%off24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  llvm.store %n, %tmp : i64, !llvm.ptr
  llvm.store %n1, %p1 : i64, !llvm.ptr
  llvm.store %n1, %p3 : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %v : struct<a: i64, b: i64, c: i64, d: i64>
}

func.func @wrap_big(%n: i64) -> struct<a: i64, b: i64, c: i64, d: i64> {
  %r = func.call @make_big(%n) : (i64) -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %r : struct<a: i64, b: i64, c: i64, d: i64>
}

func.func @main(%n: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %dst = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %r = func.call @wrap_big(%n) : (i64) -> struct<a: i64, b: i64, c: i64, d: i64>
  llvm.store %r, %dst : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  %a = llvm.load %dst : !llvm.ptr -> i64
  %off24 = arith.constant 24 : i64
  %p3 = llvm.getelementptr %dst[%off24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %d = llvm.load %p3 : !llvm.ptr -> i64
  %sum = arith.addi %a, %d : i64
  func.return %sum : i64
}
"#;
        let out = run_rls(src);
        let make_s = out.find("func.func @make_big").unwrap();
        let wrap_s = out.find("func.func @wrap_big").unwrap();
        let main_s = out.find("func.func @main").unwrap();
        let make_fn = &out[make_s..wrap_s];
        let wrap_fn = &out[wrap_s..main_s];
        let main_fn = &out[main_s..];

        // NRVO: `make_big` has 0 `llvm.alloca` and 0 whole-struct `llvm.load`!
        assert!(!make_fn.contains("llvm.alloca"), "NRVO must eliminate temp alloca:\n{make_fn}");
        assert!(!make_fn.contains("llvm.load"), "NRVO must eliminate whole-struct load:\n{make_fn}");
        // Multi-hop forwarding: `wrap_big` has 0 `llvm.alloca` and 0 `llvm.store` — forwards `%out` straight to `@make_big`!
        assert!(!wrap_fn.contains("llvm.alloca"), "wrap_big must forward destination without alloca:\n{wrap_fn}");
        assert!(!wrap_fn.contains("llvm.store"), "wrap_big must forward destination without copy:\n{wrap_fn}");
        // `main` passes `%dst` directly to `@wrap_big` — 0 whole-struct `llvm.store`!
        assert!(!main_fn.contains("llvm.store"), "main must pass %dst directly to wrap_big:\n{main_fn}");

        // Verify VM execution matches `n + (n + 1) = 21` for `n = 10`!
        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[Value::Int(10)]).unwrap(), Value::Int(21));
    }

    #[test]
    fn rls_intra_function_copy_elision_folds_temp_alloca_into_out_param() {
        let src = r#"
func.func @init_out(%n: i64, %out: !llvm.ptr) {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %off24 = arith.constant 24 : i64
  %p3 = llvm.getelementptr %tmp[%off24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  llvm.store %n, %tmp : i64, !llvm.ptr
  %n2 = arith.addi %n, %c1 : i64
  llvm.store %n2, %p3 : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  llvm.store %v, %out : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  func.return
}
"#;
        let out = run_rls(src);
        assert!(!out.contains("llvm.alloca"), "temp alloca must be eliminated:\n{out}");
        assert!(!out.contains("llvm.load"), "whole-struct load must be eliminated:\n{out}");
        assert!(!out.contains("llvm.store %v"), "whole-struct store must be eliminated:\n{out}");
    }

    #[test]
    fn rls_direct_store_preserves_ssa_order_when_dst_alloca_follows_call() {
        // Regression test: `%dst = llvm.alloca` sits between `func.call @make_big` and `llvm.store %r, %dst`.
        // RLS must place the rewritten SRET call *after* `%dst = llvm.alloca`, never before it.
        let src = r#"
func.func @make_big(%n: i64) -> struct<a: i64, b: i64, c: i64, d: i64> {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %n, %tmp : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %v : struct<a: i64, b: i64, c: i64, d: i64>
}

func.func @main(%n: i64) -> i64 {
  %r = func.call @make_big(%n) : (i64) -> struct<a: i64, b: i64, c: i64, d: i64>
  %c1 = arith.constant 1 : i64
  %dst = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %r, %dst : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  %a = llvm.load %dst : !llvm.ptr -> i64
  func.return %a : i64
}
"#;
        let out = run_rls(src);
        let main_s = out.find("func.func @main").unwrap();
        let main_fn = &out[main_s..];
        let alloca_pos = main_fn.find("llvm.alloca").expect("dst alloca must remain");
        let call_pos = main_fn.find("func.call @make_big").expect("sret call must remain");
        assert!(
            alloca_pos < call_pos,
            "SRET call must come after %dst alloca (no SSA use-before-def):\n{main_fn}"
        );
        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[Value::Int(42)]).unwrap(), Value::Int(42));
    }

    #[test]
    fn rls_strips_readonly_and_argmem_effect_on_sret_conversion() {
        let src = r#"
func.func @make_big(%n: i64) -> struct<a: i64, b: i64, c: i64, d: i64> attributes {readonly, argmem_effect = "read"} {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %n, %tmp : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %v : struct<a: i64, b: i64, c: i64, d: i64>
}
func.func @caller(%n: i64) -> i64 {
  %r = func.call @make_big(%n) : (i64) -> struct<a: i64, b: i64, c: i64, d: i64>
  %c1 = arith.constant 1 : i64
  %dst = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %r, %dst : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  %a = llvm.load %dst : !llvm.ptr -> i64
  func.return %a : i64
}
"#;
        let out = run_rls(src);
        assert!(!out.contains("readonly"), "SRET conversion must strip readonly:\n{out}");
        assert!(!out.contains("argmem_effect"), "SRET conversion must strip argmem_effect:\n{out}");
    }

    /// The old value is read through one `getelementptr` and the new one stored through another that names the same
    /// address: the callee must not write there before the read.
    #[test]
    fn rls_keeps_the_old_value_until_it_is_read_through_an_equal_address() {
        let src = r#"
func.func @make_big(%n: i64) -> struct<a: i64, b: i64, c: i64, d: i64> {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %n, %tmp : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %v : struct<a: i64, b: i64, c: i64, d: i64>
}

func.func @read(%p: !llvm.ptr) -> i64 {
  %v = llvm.load %p : !llvm.ptr -> i64
  func.return %v : i64
}

func.func @replace(%frame: !llvm.ptr) -> i64 {
  %off = arith.constant 8 : i64
  %first = llvm.getelementptr %frame[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %second = llvm.getelementptr %frame[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %n = arith.constant 7 : i64
  %r = func.call @make_big(%n) : (i64) -> struct<a: i64, b: i64, c: i64, d: i64>
  %old = func.call @read(%first) : (!llvm.ptr) -> i64
  llvm.store %r, %second : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  func.return %old : i64
}

func.func @main() -> i64 {
  %c1 = arith.constant 1 : i64
  %frame = llvm.alloca %c1 x struct<pad: i64, a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %off = arith.constant 8 : i64
  %slot = llvm.getelementptr %frame[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %before = arith.constant 3 : i64
  llvm.store %before, %slot : i64, !llvm.ptr
  %old = func.call @replace(%frame) : (!llvm.ptr) -> i64
  func.return %old : i64
}
"#;
        let out = run_rls(src);
        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(3), "{out}");
    }

    /// The callee reads the destination through its argument while it builds the result.
    #[test]
    fn rls_does_not_write_into_a_destination_the_callee_reads() {
        let src = r#"
func.func @swapped(%p: !llvm.ptr) -> struct<a: i64, b: i64, c: i64, d: i64> {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %off = arith.constant 8 : i64
  %pb = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %tb = llvm.getelementptr %tmp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %b = llvm.load %pb : !llvm.ptr -> i64
  llvm.store %b, %tmp : i64, !llvm.ptr
  %a = llvm.load %p : !llvm.ptr -> i64
  llvm.store %a, %tb : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  func.return %v : struct<a: i64, b: i64, c: i64, d: i64>
}

func.func @main() -> i64 {
  %c1 = arith.constant 1 : i64
  %x = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  %off = arith.constant 8 : i64
  %xb = llvm.getelementptr %x[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %one = arith.constant 1 : i64
  %two = arith.constant 2 : i64
  llvm.store %one, %x : i64, !llvm.ptr
  llvm.store %two, %xb : i64, !llvm.ptr
  %r = func.call @swapped(%x) : (!llvm.ptr) -> struct<a: i64, b: i64, c: i64, d: i64>
  llvm.store %r, %x : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  %a = llvm.load %x : !llvm.ptr -> i64
  %b = llvm.load %xb : !llvm.ptr -> i64
  %ten = arith.constant 10 : i64
  %hi = arith.muli %a, %ten : i64
  %sum = arith.addi %hi, %b : i64
  func.return %sum : i64
}
"#;
        let out = run_rls(src);
        let vm = Vm::new();
        vm.add_source(&out).unwrap_or_else(|e| panic!("VM load failed:\n{e}\n{out}"));
        assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(21), "{out}");
    }

    #[test]
    fn rls_does_not_elide_copy_when_tmp_is_mutated_between_load_and_store() {
        let src = r#"
func.func @intervening_write(%n: i64, %m: i64, %out: !llvm.ptr) -> i64 {
  %c1 = arith.constant 1 : i64
  %tmp = llvm.alloca %c1 x struct<a: i64, b: i64, c: i64, d: i64> : (i64) -> !llvm.ptr
  llvm.store %n, %tmp : i64, !llvm.ptr
  %v = llvm.load %tmp : !llvm.ptr -> struct<a: i64, b: i64, c: i64, d: i64>
  llvm.store %m, %tmp : i64, !llvm.ptr
  llvm.store %v, %out : struct<a: i64, b: i64, c: i64, d: i64>, !llvm.ptr
  %a = llvm.load %out : !llvm.ptr -> i64
  func.return %a : i64
}
"#;
        let out = run_rls(src);
        // Must preserve `%tmp` because `%tmp` is overwritten with `%m` after `%v = llvm.load %tmp`.
        assert!(out.contains("llvm.alloca"), "must not elide copy across intervening write:\n{out}");
    }
}
