//! Speculative preheader guards (`speculate-guards`): emits a single cheap runtime guard for
//! dynamic invariants (`stride == 1`, pointer/memref `noalias`, and loop-invariant hot enum
//! variants / branch conditions) with a specialized fast path and a generic fallback.
//!
//! **Synergy with Stage 1 `rewrite` (`hl-egraph`):**
//! Every guard is lowered as a standard `scf.if %cond { /* fast */ } else { /* generic */ }`
//! whose condition directly proves the invariant (`arith.cmpi eq, %stride, 1`, non-overlapping
//! base-pointer range check `(end_a <= base_b) || (end_b <= base_a)`, or `tag == K`). When
//! `hl-egraph` runs right after `speculate-guards`, it extracts those proven facts (`Contiguous`,
//! `NoAlias`, `HotVariant`, `ExactLen`) inside the then-region and fires gated `rewrite` rules
//! exclusively on the fast path while preserving exact semantics on the fallback path.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use super::purity::callee_name;
use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        layout::{Rules, layout_for},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::{Dim, Type},
        value::ValueDef,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
};

#[derive(Clone, Copy, Default)]
pub struct SpeculateGuardsPass;

impl Pass for SpeculateGuardsPass {
    fn name(&self) -> &'static str {
        "speculate-guards"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (guarded_callees, funcs) = {
            let m = cx.module();
            let guarded = collect_guarded_rewrite_callees(ctx, m, target);
            let Some(&reg) = m.op(target).regions.first() else {
                return Ok(());
            };
            let Some(&blk) = m.region(reg).blocks.first() else {
                return Ok(());
            };
            let funcs: Vec<OpId> = m
                .block_ops(blk)
                .filter(|&o| m.get_string(m.op(o).name) == "func.func" && !m.op(o).regions.is_empty())
                .collect();
            (guarded, funcs)
        };

        let mut ed = cx.edit()?;
        let mut stride_guards = 0u64;
        let mut hot_variant_guards = 0u64;
        let mut rewrite_guards = 0u64;

        for func in funcs {
            stride_guards += guard_strided_loops(&mut ed, ctx, func);
            hot_variant_guards += hoist_loop_invariant_if(&mut ed, ctx, func);
            if !guarded_callees.is_empty() {
                rewrite_guards += guard_rewrite_calls(&mut ed, ctx, func, &guarded_callees);
            }
        }

        drop(ed);
        cx.stat("stride_guards", stride_guards);
        cx.stat("hot_variant_guards", hot_variant_guards);
        cx.stat("rewrite_guards", rewrite_guards);
        Ok(())
    }
}

// ============================================================================
// Helpers: IR queries, constants, cloning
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

fn dict_str_list<'m>(ctx: &Context, module: &'m Module, op: OpId, key: &str) -> Option<Vec<&'m str>> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, v) = items.iter().find(|(ik, _)| *ik == k)?;
    let AttrValue::List(list, _) = ctx.get_attr(*v)? else {
        return None;
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        match item {
            AttrValue::Str(s, _) => out.push(module.get_string(*s)),
            AttrValue::Id(id, _) => out.push(module.get_ident(*id)),
            _ => return None,
        }
    }
    Some(out)
}

fn is_const_int(ctx: &Context, module: &Module, v: ValueId, target: i64) -> bool {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return false;
    };
    if module.get_string(module.op(op).name) != "arith.constant" {
        return false;
    }
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else {
        return false;
    };
    let vk = module.attr_key("value");
    let Some((_, vattr)) = items.iter().find(|(k, _)| *k == vk) else {
        return false;
    };
    match ctx.get_attr(*vattr) {
        Some(AttrValue::Int(id, _)) => module.get_int(*id) == Some(i128::from(target)),
        Some(AttrValue::Typed { value, .. }) => match ctx.get_attr(*value) {
            Some(AttrValue::Int(id, _)) => module.get_int(*id) == Some(i128::from(target)),
            _ => false,
        },
        _ => false,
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

/// Checks whether `op` is already enclosed by a speculative `scf.execute_region` guard
/// (prevents infinite re-guarding when the pass runs multiple times in an optimization pipeline).
fn inside_guard_region(module: &Module, op: OpId) -> bool {
    let mut cur = module.op(op).parent;
    while cur.is_valid() {
        let reg = module.block(cur).parent;
        if !reg.is_valid() {
            break;
        }
        let owner = module.region(reg).parent;
        if !owner.is_valid() {
            break;
        }
        if module.get_string(module.op(owner).name) == "scf.execute_region" {
            return true;
        }
        cur = module.op(owner).parent;
    }
    false
}

/// Creates `scf.execute_region -> res_tys { cf.cond_br %cond, ^fast, ^slow; ^fast: ...; ^slow: ... }`
/// before `anchor`, returning `(exec_op, fast_blk, slow_blk, results)`.
fn create_guarded_region(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    cond: ValueId,
    res_tys: &[TypeId],
) -> (OpId, BlockId, BlockId, Vec<ValueId>) {
    let exec_op = ed.create_op_before(ctx, anchor, "scf.execute_region", &[], res_tys, &[]);
    let results: Vec<ValueId> = ed.module().op(exec_op).results.iter().map(|&(v, _)| v).collect();
    let (reg, entry_blk) = ed.create_region(exec_op, RegionKind::SsaCfg, &[]);
    let fast_blk = ed.create_block(reg, Some(entry_blk), &[]);
    let slow_blk = ed.create_block(reg, Some(fast_blk), &[]);
    ed.create_op_at(
        ctx,
        Place::End(entry_blk),
        "cf.cond_br",
        &[cond],
        &[],
        &[],
        &[(fast_blk, &[]), (slow_blk, &[])],
    );
    (exec_op, fast_blk, slow_blk, results)
}

fn emit_int_const(ed: &mut Editor<'_>, ctx: &Context, before: OpId, ty: TypeId, val: i64) -> ValueId {
    let int_id = ed.module().intern_int(i128::from(val));
    let raw = ctx.intern_attr(AttrValue::Int(int_id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID });
    let op = ed.create_op_before(ctx, before, "arith.constant", &[], &[ty], &[("value", typed)]);
    ed.module().op(op).results[0].0
}

fn emit_cmpi(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    pred: &str,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let s = ed.module().intern_string(pred);
    let pattr = ctx.intern_attr(AttrValue::Str(s, TokenSpanIndex::INVALID));
    let op = ed.create_op_before(
        ctx,
        before,
        "arith.cmpi",
        &[lhs, rhs],
        &[i1_ty],
        &[("predicate", pattr)],
    );
    ed.module().op(op).results[0].0
}

/// Clones `src_op` (including nested regions and CFG successors) into `dst_block`, mapping
/// operands through `remap` and optionally folding either:
/// - one inner guarded `scf.execute_region` (`fold_region = Some((exec_op, take_then))`), OR
/// - one inner `cf.cond_br` (`fold_region = Some((cond_br_op, take_then))` -> unconditional `cf.br`).
fn clone_op_into(
    ed: &mut Editor<'_>,
    ctx: &Context,
    src_op: OpId,
    dst_block: BlockId,
    remap: &mut AHashMap<ValueId, ValueId>,
    block_remap: &AHashMap<BlockId, BlockId>,
    fold_region: Option<(OpId, bool)>,
) -> Option<OpId> {
    if let Some((target_op, take_then)) = fold_region
        && src_op == target_op
    {
        if ed.module().get_string(ed.module().op(src_op).name) == "cf.cond_br" {
            let (loc, chosen_blk, chosen_args) = {
                let m = ed.module();
                let d = m.op(src_op);
                let succ = d.successors.get(if take_then { 0 } else { 1 })?;
                let nb = block_remap.get(&succ.block).copied().unwrap_or(succ.block);
                let nargs: Vec<ValueId> = succ
                    .args
                    .iter()
                    .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
                    .collect();
                (d.loc, nb, nargs)
            };
            ed.set_loc(loc);
            let br = ed.create_op_at(
                ctx,
                Place::End(dst_block),
                "cf.br",
                &[],
                &[],
                &[],
                &[(chosen_blk, chosen_args.as_slice())],
            );
            return Some(br);
        }
        let (branch_ops, yield_op, orig_results) = {
            let m = ed.module();
            let reg = *m.op(src_op).regions.first()?;
            let entry = *m.region(reg).blocks.first()?;
            let term = m.block_ops(entry).last()?;
            let succ_idx = if take_then { 0 } else { 1 };
            let blk = m.op(term).successors.get(succ_idx)?.block;
            let mut bops: Vec<OpId> = m.block_ops(blk).collect();
            let yop = bops
                .last()
                .copied()
                .filter(|&o| m.get_string(m.op(o).name) == "scf.yield");
            if yop.is_some() {
                bops.pop();
            }
            let res: Vec<ValueId> = m.op(src_op).results.iter().map(|&(v, _)| v).collect();
            (bops, yop, res)
        };
        for bop in branch_ops {
            clone_op_into(ed, ctx, bop, dst_block, remap, block_remap, None);
        }
        if let Some(yop) = yield_op {
            let yvals: Vec<ValueId> = ed
                .module()
                .op(yop)
                .operands
                .iter()
                .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
                .collect();
            for (orig_r, new_r) in orig_results.into_iter().zip(yvals.into_iter()) {
                remap.insert(orig_r, new_r);
            }
        }
        return None;
    }

    let (name, operands, res_types, attrs_list, succs, regions, loc, orig_results) = {
        let m = ed.module();
        let d = m.op(src_op);
        let name = m.get_string(d.name).to_owned();
        let operands: Vec<ValueId> = d
            .operands
            .iter()
            .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
            .collect();
        let res_types: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
        let orig_results: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
        let mut attrs_list: Vec<(String, crate::parser::ir::ids::AttrId)> = Vec::new();
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
            for &(k, v) in items {
                attrs_list.push((m.get_string(k).to_owned(), v));
            }
        }
        let succs: Vec<(BlockId, Vec<ValueId>)> = d
            .successors
            .iter()
            .map(|s| {
                let nb = block_remap.get(&s.block).copied().unwrap_or(s.block);
                let nargs = s
                    .args
                    .iter()
                    .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
                    .collect();
                (nb, nargs)
            })
            .collect();
        let regions: Vec<crate::parser::ir::ids::RegionId> = d.regions.to_vec();
        (name, operands, res_types, attrs_list, succs, regions, d.loc, orig_results)
    };

    ed.set_loc(loc);
    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
        attrs_list.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let succ_refs: Vec<(BlockId, &[ValueId])> =
        succs.iter().map(|(b, a)| (*b, a.as_slice())).collect();
    let new_op = ed.create_op_at(
        ctx,
        Place::End(dst_block),
        &name,
        &operands,
        &res_types,
        &attr_refs,
        &succ_refs,
    );
    let new_results: Vec<ValueId> = ed.module().op(new_op).results.iter().map(|&(v, _)| v).collect();
    for (orig_r, new_r) in orig_results.into_iter().zip(new_results.into_iter()) {
        remap.insert(orig_r, new_r);
    }

    for src_reg in regions {
        let src_blocks: Vec<BlockId> = ed.module().region(src_reg).blocks.to_vec();
        let mut new_reg_opt = None;
        let mut prev_blk_opt = None;
        let mut local_bmap = block_remap.clone();
        let mut block_pairs: Vec<(BlockId, BlockId)> = Vec::with_capacity(src_blocks.len());
        // Pre-create all blocks in the region so forward CFG edges resolve cleanly.
        for (bi, src_blk) in src_blocks.iter().copied().enumerate() {
            let arg_info: Vec<(ValueId, TypeId)> = {
                let m = ed.module();
                m.block(src_blk).args.iter().map(|&v| (v, m.value(v).ty)).collect()
            };
            let arg_tys: Vec<TypeId> = arg_info.iter().map(|&(_, t)| t).collect();
            let new_blk = if bi == 0 {
                let (nr, nb) = ed.create_region(new_op, RegionKind::SsaCfg, &arg_tys);
                new_reg_opt = Some(nr);
                nb
            } else {
                ed.create_block(new_reg_opt.expect("region"), prev_blk_opt, &arg_tys)
            };
            prev_blk_opt = Some(new_blk);
            local_bmap.insert(src_blk, new_blk);
            let new_args: Vec<ValueId> = ed.module().block(new_blk).args.to_vec();
            for ((orig_a, _), new_a) in arg_info.into_iter().zip(new_args.into_iter()) {
                remap.insert(orig_a, new_a);
            }
            block_pairs.push((src_blk, new_blk));
        }
        for (src_blk, new_blk) in block_pairs {
            let src_bops: Vec<OpId> = ed.module().block_ops(src_blk).collect();
            for bop in src_bops {
                clone_op_into(ed, ctx, bop, new_blk, remap, &local_bmap, fold_region);
            }
        }
    }
    Some(new_op)
}

/// Simplifies `arith.muli %x, %c1` / `arith.muli %c1, %x` inside a specialized unit-stride loop
/// body directly to `%x` and erases the dead multiply.
fn simplify_unit_stride_muls(ed: &mut Editor<'_>, ctx: &Context, loop_op: OpId, c1: ValueId) {
    let mut muls: Vec<(OpId, ValueId, ValueId)> = Vec::new();
    let mut stack = vec![loop_op];
    {
        let m = ed.module();
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        let d = m.op(op);
                        if m.get_string(d.name) == "arith.muli"
                            && d.operands.len() == 2
                            && d.results.len() == 1
                        {
                            let a = d.operands[0].value;
                            let b = d.operands[1].value;
                            if a == c1 || is_const_int(ctx, m, a, 1) {
                                muls.push((op, d.results[0].0, b));
                            } else if b == c1 || is_const_int(ctx, m, b, 1) {
                                muls.push((op, d.results[0].0, a));
                            }
                        }
                        if !d.regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
    }
    for (op, res, replacement) in muls {
        if ed.module().ops.contains(op) {
            ed.replace_all_uses(res, replacement);
            ed.erase_op(op);
        }
    }
}

// ============================================================================
// 1. Strided Loop Specialization (`stride == 1` preheader guard)
// ============================================================================

/// Returns true if `v` is any compile-time integer constant (`arith.constant`).
fn is_any_const_int(module: &Module, v: ValueId) -> bool {
    let ValueDef::OpResult { op } = module.value(v).def else {
        return false;
    };
    module.get_string(module.op(op).name) == "arith.constant"
}

/// Returns true if `root` (transitively through index arithmetic/casts in `body`) feeds
/// a memory access index/pointer (`memref.load`/`store`, `affine.load`/`store`, `llvm.getelementptr`,
/// `vector.load`/`store`).
fn feeds_memory_access(module: &Module, body: BlockId, root: ValueId) -> bool {
    let mut tracked: AHashSet<ValueId> = AHashSet::new();
    tracked.insert(root);
    let mut changed = true;
    while changed {
        changed = false;
        for op in module.block_ops(body) {
            let d = module.op(op);
            if !d.operands.iter().any(|u| tracked.contains(&u.value)) {
                continue;
            }
            let name = module.get_string(d.name);
            if matches!(
                name,
                "memref.load"
                    | "memref.store"
                    | "affine.load"
                    | "affine.store"
                    | "vector.load"
                    | "vector.store"
                    | "llvm.getelementptr"
            ) {
                return true;
            }
            if matches!(
                name,
                "arith.addi"
                    | "arith.subi"
                    | "arith.muli"
                    | "arith.index_cast"
                    | "arith.index_castui"
                    | "arith.extsi"
                    | "arith.extui"
                    | "arith.trunci"
                    | "affine.apply"
            ) {
                for &(r, _) in &d.results {
                    if tracked.insert(r) {
                        changed = true;
                    }
                }
            }
        }
    }
    false
}

fn find_loop_stride(ctx: &Context, module: &Module, for_op: OpId) -> Option<ValueId> {
    if inside_guard_region(module, for_op) {
        return None;
    }
    let reg = *module.op(for_op).regions.first()?;
    if module.region(reg).blocks.len() != 1 {
        return None;
    }
    let body = module.region(reg).blocks[0];
    let iv = *module.block(body).args.first()?;
    for op in module.block_ops(body) {
        let d = module.op(op);
        if module.get_string(d.name) != "arith.muli" || d.operands.len() != 2 || d.results.len() != 1 {
            continue;
        }
        let a = d.operands[0].value;
        let b = d.operands[1].value;
        let stride = if a == iv && !is_defined_inside(module, b, for_op) {
            b
        } else if b == iv && !is_defined_inside(module, a, for_op) {
            a
        } else {
            continue;
        };
        // Never speculate `stride == 1` on any compile-time constant (`1`, `2`, `4`, ...).
        if is_any_const_int(module, stride) {
            continue;
        }
        // Only speculate on index/int strides that actually feed a memory access.
        let ty = module.value(stride).ty;
        if !matches!(ctx.get_type(ty.base()), Some(Type::Index | Type::Integer(_))) {
            continue;
        }
        if !feeds_memory_access(module, body, d.results[0].0) {
            continue;
        }
        return Some(stride);
    }
    None
}

fn guard_strided_loops(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> u64 {
    let candidates: Vec<(OpId, ValueId)> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        if m.get_string(m.op(op).name) == "scf.for"
                            && let Some(stride) = find_loop_stride(ctx, m, op)
                        {
                            out.push((op, stride));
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
    for (for_op, stride) in candidates {
        if !ed.module().ops.contains(for_op) {
            continue;
        }
        let (loc, stride_ty, res_tys, orig_results) = {
            let m = ed.module();
            let d = m.op(for_op);
            (
                d.loc,
                m.value(stride).ty,
                d.results.iter().map(|&(v, _)| m.value(v).ty).collect::<Vec<_>>(),
                d.results.iter().map(|&(v, _)| v).collect::<Vec<_>>(),
            )
        };
        ed.set_loc(loc);
        let c1 = emit_int_const(ed, ctx, for_op, stride_ty, 1);
        let is_unit = emit_cmpi(ed, ctx, for_op, "eq", stride, c1);
        let (_, then_blk, else_blk, if_results) =
            create_guarded_region(ed, ctx, for_op, is_unit, &res_tys);
        let empty_bmap = AHashMap::new();

        // Fast path: cloned loop with `%stride -> %c1` and `%iv * 1 -> %iv`.
        let mut fast_remap = AHashMap::new();
        fast_remap.insert(stride, c1);
        let fast_loop = clone_op_into(ed, ctx, for_op, then_blk, &mut fast_remap, &empty_bmap, None)
            .expect("cloned scf.for");
        simplify_unit_stride_muls(ed, ctx, fast_loop, c1);
        let fast_res: Vec<ValueId> =
            ed.module().op(fast_loop).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(then_blk), "scf.yield", &fast_res, &[], &[], &[]);

        // Generic fallback: original strided loop cloned into else block.
        let mut slow_remap = AHashMap::new();
        let slow_loop = clone_op_into(ed, ctx, for_op, else_blk, &mut slow_remap, &empty_bmap, None)
            .expect("cloned fallback scf.for");
        let slow_res: Vec<ValueId> =
            ed.module().op(slow_loop).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(else_blk), "scf.yield", &slow_res, &[], &[], &[]);

        for (orig_r, if_r) in orig_results.into_iter().zip(if_results.into_iter()) {
            ed.replace_all_uses(orig_r, if_r);
        }
        ed.erase_op(for_op);
        count += 1;
    }
    count
}

// ============================================================================
// 2. Loop-Invariant Hot-Variant Branch Hoisting (Loop Unswitching)
// ============================================================================

fn find_hoistable_invariant_if(module: &Module, for_op: OpId) -> Option<(OpId, ValueId)> {
    if inside_guard_region(module, for_op) {
        return None;
    }
    let reg = *module.op(for_op).regions.first()?;
    let blocks = &module.region(reg).blocks;
    if blocks.is_empty() {
        return None;
    }
    // Keep code-size growth bounded: only unswitch compact hot loops.
    let total_ops: usize = blocks.iter().map(|&b| module.block_ops(b).count()).sum();
    if total_ops > 48 {
        return None;
    }
    // Case A: single-block loop containing an `scf.execute_region` with invariant `cf.cond_br`.
    if blocks.len() == 1 {
        let body = blocks[0];
        for op in module.block_ops(body) {
            let d = module.op(op);
            if module.get_string(d.name) != "scf.execute_region" || d.regions.len() != 1 {
                continue;
            }
            let ereg = d.regions[0];
            let eblks = &module.region(ereg).blocks;
            if eblks.len() != 3 {
                continue;
            }
            let entry_ops: Vec<OpId> = module.block_ops(eblks[0]).collect();
            if entry_ops.len() != 1 {
                continue;
            }
            let term = entry_ops[0];
            if module.get_string(module.op(term).name) != "cf.cond_br"
                || module.op(term).successors.len() != 2
            {
                continue;
            }
            let cond = module.op(term).operands.first()?.value;
            if is_defined_inside(module, cond, for_op) || is_any_const_int(module, cond) {
                continue;
            }
            let b_then = module.op(term).successors[0].block;
            let b_else = module.op(term).successors[1].block;
            if b_then != b_else
                && module.block_ops(b_then).last().is_some_and(|o| module.get_string(module.op(o).name) == "scf.yield")
                && module.block_ops(b_else).last().is_some_and(|o| module.get_string(module.op(o).name) == "scf.yield")
            {
                return Some((op, cond));
            }
        }
        return None;
    }
    // Case B: multi-block `scf.for` / `affine.for` with a direct loop-invariant `cf.cond_br`.
    for &b in blocks {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            continue;
        }
        let d = module.op(tail);
        if module.get_string(d.name) != "cf.cond_br" || d.successors.len() != 2 {
            continue;
        }
        let cond = d.operands.first()?.value;
        if is_defined_inside(module, cond, for_op) || is_any_const_int(module, cond) {
            continue;
        }
        if d.successors[0].block != d.successors[1].block {
            return Some((tail, cond));
        }
    }
    None
}

fn hoist_loop_invariant_if(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> u64 {
    let candidates: Vec<(OpId, OpId, ValueId)> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        if matches!(m.get_string(m.op(op).name), "scf.for" | "affine.for")
                            && let Some((inner_if, cond)) = find_hoistable_invariant_if(m, op)
                        {
                            out.push((op, inner_if, cond));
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
    for (for_op, inner_if, cond) in candidates {
        if !ed.module().ops.contains(for_op) || !ed.module().ops.contains(inner_if) {
            continue;
        }
        let (loc, res_tys, orig_results) = {
            let m = ed.module();
            let d = m.op(for_op);
            (
                d.loc,
                d.results.iter().map(|&(v, _)| m.value(v).ty).collect::<Vec<_>>(),
                d.results.iter().map(|&(v, _)| v).collect::<Vec<_>>(),
            )
        };
        ed.set_loc(loc);
        let (_, then_blk, else_blk, outer_results) =
            create_guarded_region(ed, ctx, for_op, cond, &res_tys);
        let empty_bmap = AHashMap::new();

        // Hot-variant branch: inner `scf.execute_region` folded unconditionally to its true branch!
        let mut then_remap = AHashMap::new();
        let then_loop = clone_op_into(
            ed,
            ctx,
            for_op,
            then_blk,
            &mut then_remap,
            &empty_bmap,
            Some((inner_if, true)),
        )
        .expect("cloned then loop");
        let then_res: Vec<ValueId> =
            ed.module().op(then_loop).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(then_blk), "scf.yield", &then_res, &[], &[], &[]);

        // Cold/fallback branch: inner `scf.execute_region` folded unconditionally to its false branch!
        let mut else_remap = AHashMap::new();
        let else_loop = clone_op_into(
            ed,
            ctx,
            for_op,
            else_blk,
            &mut else_remap,
            &empty_bmap,
            Some((inner_if, false)),
        )
        .expect("cloned else loop");
        let else_res: Vec<ValueId> =
            ed.module().op(else_loop).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(else_blk), "scf.yield", &else_res, &[], &[], &[]);

        for (orig_r, new_r) in orig_results.into_iter().zip(outer_results.into_iter()) {
            ed.replace_all_uses(orig_r, new_r);
        }
        ed.erase_op(for_op);
        count += 1;
    }
    count
}

// ============================================================================
// 3. Guarded `rewrite.rule` Speculation (`Contiguous` / `NoAlias`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NeededFact {
    Contiguous,
    NoAlias,
}

/// Scans `rewrite.rule` ops for rules whose LHS head is a `func.call` (`(@callee ...)`) and whose
/// guard mentions `Contiguous(...)` or `NoAlias(...)`.
fn collect_guarded_rewrite_callees(
    ctx: &Context,
    module: &Module,
    target: OpId,
) -> AHashMap<String, SmallVec<[NeededFact; 2]>> {
    let mut out: AHashMap<String, SmallVec<[NeededFact; 2]>> = AHashMap::new();
    let Some(&reg) = module.op(target).regions.first() else {
        return out;
    };
    let Some(&blk) = module.region(reg).blocks.first() else {
        return out;
    };
    for op in module.block_ops(blk) {
        if module.get_string(module.op(op).name) != "rewrite.rule" {
            continue;
        }
        let Some(guard) = dict_str(ctx, module, op, "guard") else {
            continue;
        };
        let mut needed: SmallVec<[NeededFact; 2]> = SmallVec::new();
        if guard.contains("Contiguous") {
            needed.push(NeededFact::Contiguous);
        }
        if guard.contains("NoAlias") {
            needed.push(NeededFact::NoAlias);
        }
        if needed.is_empty() {
            continue;
        }
        let lhs_strs: Vec<&str> = if let Some(list) = dict_str_list(ctx, module, op, "lhs") {
            list
        } else if let Some(single) = dict_str(ctx, module, op, "lhs") {
            vec![single]
        } else {
            continue;
        };
        for lhs in lhs_strs {
            // S-expr format: `(@callee ?arg1 ...)` (or `(call callee ?arg1 ...)`)
            let trimmed = lhs.trim();
            let callee_opt = if let Some(rest) = trimmed.strip_prefix("(@") {
                rest.split_whitespace()
                    .next()
                    .map(|s| s.trim_end_matches(')').trim_matches('"'))
            } else if let Some(rest) = trimmed.strip_prefix("(call ") {
                rest.split_whitespace()
                    .next()
                    .map(|s| s.trim_end_matches(')').trim_matches('"'))
            } else {
                None
            };
            if let Some(callee) = callee_opt {
                let entry = out.entry(callee.to_owned()).or_default();
                for &nf in &needed {
                    if !entry.contains(&nf) {
                        entry.push(nf);
                    }
                }
            }
        }
    }
    out
}

fn find_stride_field(ctx: &Context, module: &Module, ty: TypeId) -> Option<TypeId> {
    let Type::Struct { fields, .. } = ctx.get_type(ty.base())? else {
        return None;
    };
    for f in fields {
        if f.name.is_valid()
            && module.get_string(f.name) == "stride"
            && matches!(ctx.get_type(f.ty.base()), Some(Type::Integer(_) | Type::Index))
        {
            return Some(f.ty);
        }
    }
    None
}

/// If `v` is an `!llvm.ptr` produced by `llvm.alloca ... x struct<..., stride: T>`, returns
/// `(struct_ty, byte_offset_of_stride, stride_field_ty)`.
fn find_alloca_ptr_stride_field(
    ctx: &Context,
    module: &Module,
    v: ValueId,
) -> Option<(TypeId, u64, TypeId)> {
    if !matches!(ctx.get_type(module.value(v).ty.base()), Some(Type::Ptr)) {
        return None;
    }
    let ValueDef::OpResult { op } = module.value(v).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "llvm.alloca" {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let ek = module.attr_key("elem_type");
    let (_, av) = items.iter().find(|(k, _)| *k == ek)?;
    let AttrValue::Type(struct_ty, _) = ctx.get_attr(*av)? else {
        return None;
    };
    let Type::Struct { fields, .. } = ctx.get_type(struct_ty.base())? else {
        return None;
    };
    let fidx = fields.iter().position(|f| {
        f.name.is_valid()
            && module.get_string(f.name) == "stride"
            && matches!(ctx.get_type(f.ty.base()), Some(Type::Integer(_) | Type::Index))
    })?;
    let offsets = crate::parser::ir::layout::field_offsets(module, ctx, *struct_ty)?;
    let off = *offsets.get(fidx)?;
    Some((*struct_ty, off, fields[fidx].ty))
}

fn memref_elem_byte_size(ctx: &Context, module: &Module, ty: TypeId) -> Option<(u64, Option<u64>)> {
    let Type::Memref { elem, dims, .. } = ctx.get_type(ty.base())? else {
        return None;
    };
    if dims.len() != 1 {
        return None;
    }
    let rules = Rules::of(&module.target);
    let elem_sz = layout_for(rules, ctx, *elem)?.size;
    let static_len = match dims[0] {
        Dim::Fixed(n) => Some(n),
        Dim::Dynamic | Dim::Param(_) => None,
    };
    Some((elem_sz.max(1), static_len))
}

/// True when `v` is provably non-aliasing with any other buffer (fresh local allocation or
/// parameter carrying ownership/noalias mode `{own}`, `{mut}`, `{out}`, `{noalias}`).
fn is_provably_noalias(ctx: &Context, m: &Module, v: ValueId) -> bool {
    match m.value(v).def {
        ValueDef::OpResult { op } => matches!(
            m.get_string(m.op(op).name),
            "memref.alloc" | "memref.alloca" | "llvm.alloca"
        ),
        ValueDef::BlockArg { block, index } => {
            let reg = m.block(block).parent;
            if !reg.is_valid() {
                return false;
            }
            let func = m.region(reg).parent;
            if !func.is_valid() || m.get_string(m.op(func).name) != "func.func" {
                return false;
            }
            let key = m.attr_key("arg_attrs");
            let Some(AttrValue::Dict(items, _)) = ctx.get_attr(m.op(func).attrs) else {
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
                matches!(m.get_string(k), "noalias" | "own" | "mut" | "out")
            })
        }
        _ => false,
    }
}

fn guard_rewrite_calls(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    guarded: &AHashMap<String, SmallVec<[NeededFact; 2]>>,
) -> u64 {
    // Collect calls in this function that match a `Contiguous`/`NoAlias`-guarded rewrite rule
    // and are not already inside an `scf.if`.
    let calls: Vec<(OpId, NeededFact, Vec<ValueId>)> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut seen_ops: AHashSet<OpId> = AHashSet::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        let d = m.op(op);
                        if m.get_string(d.name) == "func.call" && !inside_guard_region(m, op) {
                            if let Some(cal_id) = callee_name(m, ctx, op)
                                && let Some(needs) = guarded.get(m.get_ident(cal_id))
                                && seen_ops.insert(op)
                            {
                                for &need in needs {
                                    match need {
                                        NeededFact::Contiguous => {
                                            if let Some(u) = d.operands.iter().find(|u| {
                                                find_stride_field(ctx, m, m.value(u.value).ty)
                                                    .is_some()
                                                    || find_alloca_ptr_stride_field(ctx, m, u.value)
                                                        .is_some()
                                            }) {
                                                out.push((op, NeededFact::Contiguous, vec![u.value]));
                                                break;
                                            }
                                        }
                                        NeededFact::NoAlias => {
                                            let mems: Vec<ValueId> = d
                                                .operands
                                                .iter()
                                                .map(|u| u.value)
                                                .filter(|&v| {
                                                    memref_elem_byte_size(ctx, m, m.value(v).ty)
                                                        .is_some()
                                                })
                                                .collect();
                                            if mems.len() >= 2
                                                && mems[0] != mems[1]
                                                && !is_provably_noalias(ctx, m, mems[0])
                                                && !is_provably_noalias(ctx, m, mems[1])
                                            {
                                                out.push((
                                                    op,
                                                    NeededFact::NoAlias,
                                                    vec![mems[0], mems[1]],
                                                ));
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !d.regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
        out
    };

    let mut count = 0u64;
    for (call_op, need, args) in calls {
        if !ed.module().ops.contains(call_op) {
            continue;
        }
        let (loc, res_tys, orig_results) = {
            let m = ed.module();
            let d = m.op(call_op);
            (
                d.loc,
                d.results.iter().map(|&(v, _)| m.value(v).ty).collect::<Vec<_>>(),
                d.results.iter().map(|&(v, _)| v).collect::<Vec<_>>(),
            )
        };
        ed.set_loc(loc);
        let cond = match need {
            NeededFact::Contiguous => {
                let src = args[0];
                let (stride_val, stride_ty) = if let Some(stride_ty) =
                    find_stride_field(ctx, ed.module(), ed.module().value(src).ty)
                {
                    let fk = ed.module().intern_string("stride");
                    let fattr = ctx.intern_attr(AttrValue::Str(fk, TokenSpanIndex::INVALID));
                    let ext = ed.create_op_before(
                        ctx,
                        call_op,
                        "struct.extract",
                        &[src],
                        &[stride_ty],
                        &[("field", fattr)],
                    );
                    (ed.module().op(ext).results[0].0, stride_ty)
                } else if let Some((_, off, stride_ty)) =
                    find_alloca_ptr_stride_field(ctx, ed.module(), src)
                {
                    let ptr_ty = ed.module().value(src).ty;
                    let load_ptr = if off == 0 {
                        src
                    } else {
                        let i8_ty = ctx.intern_type(Type::Integer(8));
                        let i32_ty = ctx.intern_type(Type::Integer(32));
                        let off_id = ed.module().intern_int(i128::from(off));
                        let raw_attr = ctx.intern_attr(AttrValue::DenseArray {
                            elem: i32_ty,
                            values: vec![AttrValue::Int(off_id, TokenSpanIndex::INVALID)],
                            span: TokenSpanIndex::INVALID,
                        });
                        let elem_attr = ctx.intern_attr(AttrValue::Type(i8_ty, TokenSpanIndex::INVALID));
                        let gep = ed.create_op_before(
                            ctx,
                            call_op,
                            "llvm.getelementptr",
                            &[src],
                            &[ptr_ty],
                            &[("elem_type", elem_attr), ("rawConstantIndices", raw_attr)],
                        );
                        ed.module().op(gep).results[0].0
                    };
                    let ld = ed.create_op_before(ctx, call_op, "llvm.load", &[load_ptr], &[stride_ty], &[]);
                    (ed.module().op(ld).results[0].0, stride_ty)
                } else {
                    continue;
                };
                let c1 = emit_int_const(ed, ctx, call_op, stride_ty, 1);
                emit_cmpi(ed, ctx, call_op, "eq", stride_val, c1)
            }
            NeededFact::NoAlias => {
                let (a, b) = (args[0], args[1]);
                let Some((elem_a, len_a_static)) =
                    memref_elem_byte_size(ctx, ed.module(), ed.module().value(a).ty)
                else {
                    continue;
                };
                let Some((elem_b, len_b_static)) =
                    memref_elem_byte_size(ctx, ed.module(), ed.module().value(b).ty)
                else {
                    continue;
                };
                let idx_ty = ctx.intern_type(Type::Index);
                let i1_ty = ctx.intern_type(Type::Integer(1));
                let c0 = emit_int_const(ed, ctx, call_op, idx_ty, 0);

                let pa_op = ed.create_op_before(
                    ctx,
                    call_op,
                    "memref.extract_aligned_pointer_as_index",
                    &[a],
                    &[idx_ty],
                    &[],
                );
                let pa = ed.module().op(pa_op).results[0].0;
                let pb_op = ed.create_op_before(
                    ctx,
                    call_op,
                    "memref.extract_aligned_pointer_as_index",
                    &[b],
                    &[idx_ty],
                    &[],
                );
                let pb = ed.module().op(pb_op).results[0].0;

                let la = match len_a_static {
                    Some(n) => emit_int_const(ed, ctx, call_op, idx_ty, n as i64),
                    None => {
                        let d = ed.create_op_before(
                            ctx,
                            call_op,
                            "memref.dim",
                            &[a, c0],
                            &[idx_ty],
                            &[],
                        );
                        ed.module().op(d).results[0].0
                    }
                };
                let lb = match len_b_static {
                    Some(n) => emit_int_const(ed, ctx, call_op, idx_ty, n as i64),
                    None => {
                        let d = ed.create_op_before(
                            ctx,
                            call_op,
                            "memref.dim",
                            &[b, c0],
                            &[idx_ty],
                            &[],
                        );
                        ed.module().op(d).results[0].0
                    }
                };
                let ea_c = emit_int_const(ed, ctx, call_op, idx_ty, elem_a as i64);
                let eb_c = emit_int_const(ed, ctx, call_op, idx_ty, elem_b as i64);
                let ba_op = ed.create_op_before(ctx, call_op, "arith.muli", &[la, ea_c], &[idx_ty], &[]);
                let bytes_a = ed.module().op(ba_op).results[0].0;
                let bb_op = ed.create_op_before(ctx, call_op, "arith.muli", &[lb, eb_c], &[idx_ty], &[]);
                let bytes_b = ed.module().op(bb_op).results[0].0;
                let ea_op = ed.create_op_before(ctx, call_op, "arith.addi", &[pa, bytes_a], &[idx_ty], &[]);
                let end_a = ed.module().op(ea_op).results[0].0;
                let eb_op = ed.create_op_before(ctx, call_op, "arith.addi", &[pb, bytes_b], &[idx_ty], &[]);
                let end_b = ed.module().op(eb_op).results[0].0;
                let a_before_b = emit_cmpi(ed, ctx, call_op, "ule", end_a, pb);
                let b_before_a = emit_cmpi(ed, ctx, call_op, "ule", end_b, pa);
                let or_op = ed.create_op_before(
                    ctx,
                    call_op,
                    "arith.ori",
                    &[a_before_b, b_before_a],
                    &[i1_ty],
                    &[],
                );
                ed.module().op(or_op).results[0].0
            }
        };

        let (_, then_blk, else_blk, if_results) =
            create_guarded_region(ed, ctx, call_op, cond, &res_tys);
        let empty_bmap = AHashMap::new();

        // Fast path: cloned call inside `^fast` branch (`hl-egraph` seeds proven fact here!).
        let mut r1 = AHashMap::new();
        let fast_call = clone_op_into(ed, ctx, call_op, then_blk, &mut r1, &empty_bmap, None)
            .expect("cloned call");
        let fast_res: Vec<ValueId> =
            ed.module().op(fast_call).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(then_blk), "scf.yield", &fast_res, &[], &[], &[]);

        // Slow path: original generic call inside `^slow` branch.
        let mut r2 = AHashMap::new();
        let slow_call = clone_op_into(ed, ctx, call_op, else_blk, &mut r2, &empty_bmap, None)
            .expect("cloned call");
        let slow_res: Vec<ValueId> =
            ed.module().op(slow_call).results.iter().map(|&(v, _)| v).collect();
        ed.set_loc(loc);
        ed.create_op_at(ctx, Place::End(else_blk), "scf.yield", &slow_res, &[], &[], &[]);

        for (orig_r, if_r) in orig_results.into_iter().zip(if_results.into_iter()) {
            ed.replace_all_uses(orig_r, if_r);
        }
        ed.erase_op(call_op);
        count += 1;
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
    fn stride_one_guard_specializes_strided_loop_into_unit_stride_fast_path() {
        let src = r#"
func.func @sum_strided(%m: memref<?xi64>, %n: index, %stride: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %idx = arith.muli %i, %stride : index
    %v = memref.load %m[%idx] : memref<?xi64>
    %next = arith.addi %acc, %v : i64
    scf.yield %next : i64
  }
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "speculate-guards, verify-structure, verify-types");
        assert!(out.contains("scf.execute_region"), "expected preheader guarded region:\n{out}");
        assert!(out.contains("arith.cmpi eq"), "expected stride == 1 guard:\n{out}");
        // Fast path eliminates the `arith.muli` and loads directly at `%i`; fallback keeps 1 `arith.muli`.
        assert_eq!(out.matches("arith.muli").count(), 1, "expected unit-stride fast path without muli:\n{out}");
    }

    #[test]
    fn guarded_contiguous_and_noalias_facts_fire_hl_egraph_rewrite_only_on_fast_path() {
        let src = r#"
"rewrite.fact"() {name = "Contiguous", join = "or"} : () -> ()
"rewrite.rule"() {
  name = "sum_contig",
  lhs = "(@sum_strided_view ?v)",
  rhs = "(@sum_contig_view ?v)",
  guard = "(Contiguous ?v)"
} : () -> ()

!View = struct<ptr: !llvm.ptr, len: i64, stride: i64>
func.func private @sum_strided_view(!View) -> i64
    attributes {cost = {alloc = 0 : i64, work = "linear", cycles = 40 : i64}}
func.func private @sum_contig_view(!View) -> i64
    attributes {cost = {alloc = 0 : i64, work = "linear", cycles = 5 : i64}}

func.func @caller(%v: !View) -> i64 {
  %r = func.call @sum_strided_view(%v) : (!View) -> i64
  func.return %r : i64
}
"#;
        let out = run_pipeline(src, "speculate-guards, hl-egraph, verify-structure, verify-types");
        assert!(out.contains("scf.execute_region"), "expected speculative contiguous guard:\n{out}");
        assert!(
            out.contains("func.call @sum_contig_view"),
            "expected hl-egraph to rewrite fast path using proven Contiguous fact:\n{out}"
        );
        assert!(
            out.contains("func.call @sum_strided_view"),
            "expected fallback branch to preserve generic call:\n{out}"
        );
    }

    #[test]
    fn loop_invariant_hot_variant_branch_is_hoisted_out_of_loop() {
        let src = r#"
func.func @scaled(%m: memref<?xi64>, %n: index, %is_hot: i1) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %c2 = arith.constant 2 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %v = memref.load %m[%i] : memref<?xi64>
    %delta = scf.execute_region -> i64 {
      cf.cond_br %is_hot, ^hot, ^cold
    ^hot:
      %d = arith.addi %v, %v : i64
      scf.yield %d : i64
    ^cold:
      %d2 = arith.muli %v, %c2 : i64
      scf.yield %d2 : i64
    }
    %next = arith.addi %acc, %delta : i64
    scf.yield %next : i64
  }
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "speculate-guards, verify-structure, verify-types");
        assert_eq!(out.matches("scf.execute_region").count(), 1, "expected single hoisted guard:\n{out}");
        assert_eq!(out.matches("scf.for").count(), 2, "expected two branchless specialized loops:\n{out}");
    }

    #[test]
    fn loop_unswitches_direct_invariant_cond_br_inside_scf_for() {
        let src = r#"
func.func @sum_mode(%m: memref<?xi64>, %n: index, %double: i1) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %v = memref.load %m[%i] : memref<?xi64>
    cf.cond_br %double, ^yes, ^no
  ^yes:
    %d = arith.addi %v, %v : i64
    %n1 = arith.addi %acc, %d : i64
    scf.yield %n1 : i64
  ^no:
    %n2 = arith.addi %acc, %v : i64
    scf.yield %n2 : i64
  }
  func.return %res : i64
}
"#;
        let out = run_pipeline(src, "speculate-guards, simplify-cfg, verify-structure, verify-types");
        assert_eq!(out.matches("scf.execute_region").count(), 1, "expected outer unswitched guard:\n{out}");
        assert_eq!(out.matches("scf.for").count(), 2, "expected two specialized loops:\n{out}");
        // Only the outer guard has `cf.cond_br`; both inner loops are now branchless!
        assert_eq!(out.matches("cf.cond_br").count(), 1, "expected inner loops branchless:\n{out}");
    }

    #[test]
    fn noalias_guard_is_skipped_when_ownership_mode_already_proves_disjointness() {
        let src = r#"
"rewrite.fact"() {name = "NoAlias", join = "or"} : () -> ()
"rewrite.rule"() {name = "fast_copy", lhs = "(@copy_buf ?a ?b)", rhs = "(@fast_copy_buf ?a ?b)", guard = "(NoAlias ?a)"} : () -> ()
func.func @copy_buf(%a: memref<?xi64>, %b: memref<?xi64>) attributes {cost = {cycles = 20}} { func.return }
func.func @fast_copy_buf(%a: memref<?xi64>, %b: memref<?xi64>) attributes {cost = {cycles = 4}} { func.return }
func.func @owned_caller(%a: memref<?xi64> {own}, %b: memref<?xi64>) {
  func.call @copy_buf(%a, %b) : (memref<?xi64>, memref<?xi64>) -> ()
  func.return
}
"#;
        let out = run_pipeline(src, "speculate-guards, verify-structure, verify-types");
        let caller = &out[out.find("func.func @owned_caller").unwrap()..];
        assert!(
            !caller.contains("scf.execute_region"),
            "ownership-proven {{own}} parameter must NOT emit redundant runtime NoAlias guard:\n{caller}"
        );
    }
}
