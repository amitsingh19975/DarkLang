//! `mem2reg`: a stack slot that is only loaded from and stored to becomes SSA values.
//!
//! ```text
//! %m = memref.alloca() : memref<1xi32>             cf.cond_br %c, ^a, ^b
//! ^a:  memref.store %x, %m[%z]   cf.br ^j          ^a:  cf.br ^j(%x)
//! ^b:  memref.store %y, %m[%z]   cf.br ^j     =>   ^b:  cf.br ^j(%y)
//! ^j:  %v = memref.load %m[%z]                     ^j(%v: i32): …
//! ```
//!
//! A slot is promotable when it is a `memref.alloca` of exactly one element (`memref<i32>` or
//! `memref<1xi32>`), and every use is a load or store of it with constant-zero indices (or the
//! final `dealloc`), in the region the `alloca` is in, with the element type. Anything else that
//! touches it (a call, a store of the address, a branch argument) lets it escape, and it stays in
//! memory.
//!
//! The values come from Braun et al., "Simple and Efficient Construction of SSA Form": the value
//! at the start of a block is that of the end of its only predecessor, or a new block argument
//! (a phi) taking the value from each predecessor. The blocks are all known, so the phis are made
//! up front (not as the CFG is built), without recursion, and the ones that take one value however
//! they are entered, alone or in a cycle of phis, are removed before anything is edited. Where no
//! store reaches a load, the load reads a `ub.poison` made where the slot was.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        op::RegionKind,
        types::{Dim, Type},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

#[derive(Default)]
pub struct Mem2RegPass;

impl Pass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<crate::parser::pass::ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(Mem2RegPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        // First promote single-slot scalar accumulators carried through `scf.for` bodies into
        // SSA `iter_args` (unlocking `niche-simd` and letting standard CFG `mem2reg` erase the slot).
        let loop_promoted = {
            let candidates = find_scf_for_accumulators(cx.module(), cx.ctx(), target);
            if candidates.is_empty() {
                0u64
            } else {
                let mut editor = cx.edit()?;
                let mut count = 0u64;
                for cand in candidates {
                    if promote_scf_for_accumulator(&mut editor, ctx, cand) {
                        count += 1;
                    }
                }
                count
            }
        };
        let plans = find_plans(cx.module(), cx.ctx(), target);
        if plans.is_empty() {
            cx.stat("promoted", loop_promoted);
            return Ok(());
        }
        let promoted = plans.len() as u64 + loop_promoted;
        let mut editor = cx.edit()?;
        let mut replaced: AHashMap<ValueId, ValueId> = AHashMap::new();
        for plan in plans {
            apply(&mut editor, ctx, plan, &mut replaced);
        }
        cx.stat("promoted", promoted);
        Ok(())
    }
}

struct ScfForAcc {
    slot_val: ValueId,
    elem_ty: TypeId,
    for_op: OpId,
}

fn enclosing_region_of_op(module: &Module, op: OpId) -> Option<RegionId> {
    let blk = module.op(op).parent;
    blk.is_valid().then(|| module.block(blk).parent).filter(|r| r.is_valid())
}

fn is_op_inside(module: &Module, op: OpId, ancestor: OpId) -> bool {
    let mut blk = module.op(op).parent;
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

/// Validates that an `scf.execute_region` inside an `scf.for` body is a simple 2-arm
/// `cf.cond_br %c, ^b0, ^b1` diamond where both arms end in 0-operand `scf.yield` and no
/// deeper nested regions touch `slot_val`.
fn valid_exec_region_for_slot(module: &Module, exec_op: OpId, slot_val: ValueId) -> bool {
    let ed = module.op(exec_op);
    if !ed.results.is_empty() || ed.regions.len() != 1 {
        return false;
    }
    let reg = ed.regions[0];
    let blocks = &module.region(reg).blocks;
    if blocks.len() != 3 {
        return false;
    }
    let entry = blocks[0];
    let term = module.block(entry).tail;
    if !term.is_valid() || module.get_string(module.op(term).name) != "cf.cond_br" {
        return false;
    }
    let td = module.op(term);
    if td.successors.len() != 2 {
        return false;
    }
    let (b0, b1) = (td.successors[0].block, td.successors[1].block);
    if b0 == b1 || b0 == entry || b1 == entry {
        return false;
    }
    for arm in [b0, b1] {
        let tail = module.block(arm).tail;
        if !tail.is_valid()
            || module.get_string(module.op(tail).name) != "scf.yield"
            || !module.op(tail).operands.is_empty()
        {
            return false;
        }
    }
    // Every op touching `slot_val` inside `exec_op` must sit directly in entry/b0/b1 (no deeper region).
    for op in ops_under(module, exec_op) {
        let d = module.op(op);
        if d.operands.iter().any(|u| u.value == slot_val) {
            if !matches!(d.parent, p if p == entry || p == b0 || p == b1) {
                return false;
            }
            let name = module.get_string(d.name);
            let ok = match name {
                "memref.load" => d.operands.len() == 1 && d.operands[0].value == slot_val && d.results.len() == 1,
                "memref.store" => d.operands.len() == 2 && d.operands[1].value == slot_val && d.operands[0].value != slot_val,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// Finds rank-0 `memref.alloca() : memref<T>` slots whose loop-carried updates inside a single
/// 0-result `scf.for` can be promoted to SSA `iter_args` before standard CFG `mem2reg`.
fn find_scf_for_accumulators(module: &Module, ctx: &Context, target: OpId) -> Vec<ScfForAcc> {
    let alloca_name = module.intern_string("memref.alloca");
    let scf_for_name = module.intern_string("scf.for");
    if !module.ops.iter().any(|(_, op)| op.name == alloca_name)
        || !module.ops.iter().any(|(_, op)| op.name == scf_for_name)
    {
        return Vec::new();
    }
    let ops = ops_under(module, target);
    let mut slot_defs: AHashMap<ValueId, (TypeId, RegionId)> = AHashMap::new();
    // (the order they are declared in: only the first of a loop's slots is carried, so a hash order would change the program)
    let mut declared: Vec<ValueId> = Vec::new();
    for &op in &ops {
        let d = module.op(op);
        if d.name != alloca_name || d.results.len() != 1 || !d.operands.is_empty() || !d.parent.is_valid() {
            continue;
        }
        let res = d.results[0].0;
        let Some(Type::Memref { elem, dims, attrs }) = ctx.get_type(module.value(res).ty).cloned() else {
            continue;
        };
        if !dims.is_empty() || attrs.is_valid() {
            continue;
        }
        let reg = module.block(d.parent).parent;
        if matches!(module.region(reg).kind, RegionKind::SsaCfg | RegionKind::Callable) {
            slot_defs.insert(res, (elem, reg));
            declared.push(res);
        }
    }
    if slot_defs.is_empty() {
        return Vec::new();
    }

    // Group every use of each candidate slot by whether it sits in `alloca_region` or inside an `scf.for`.
    let mut slot_fors: AHashMap<ValueId, Option<OpId>> = AHashMap::new();
    let mut slot_has_store_in_for: AHashSet<ValueId> = AHashSet::new();
    let mut disqualified: AHashSet<ValueId> = AHashSet::new();

    for &op in &ops {
        let d = module.op(op);
        let name = module.get_string(d.name);
        for (idx, u) in d.operands.iter().enumerate() {
            let Some(&(elem, alloca_reg)) = slot_defs.get(&u.value) else {
                continue;
            };
            if disqualified.contains(&u.value) {
                continue;
            }
            let valid_access = match name {
                "memref.load" => {
                    idx == 0
                        && d.operands.len() == 1
                        && d.results.len() == 1
                        && module.value(d.results[0].0).ty == elem
                }
                "memref.store" => {
                    idx == 1
                        && d.operands.len() == 2
                        && d.operands[0].value != u.value
                        && module.value(d.operands[0].value).ty == elem
                }
                "memref.dealloc" => idx == 0 && d.operands.len() == 1,
                _ => false,
            };
            if !valid_access {
                disqualified.insert(u.value);
                continue;
            }
            let Some(op_reg) = enclosing_region_of_op(module, op) else {
                disqualified.insert(u.value);
                continue;
            };
            if op_reg == alloca_reg {
                continue;
            }
            // Find the enclosing `scf.for` directly inside `alloca_reg`.
            let mut cur_blk = d.parent;
            let mut found_for = None;
            while cur_blk.is_valid() {
                let r = module.block(cur_blk).parent;
                if !r.is_valid() {
                    break;
                }
                let owner = module.region(r).parent;
                if !owner.is_valid() {
                    break;
                }
                if enclosing_region_of_op(module, owner) == Some(alloca_reg)
                    && module.op(owner).name == scf_for_name
                {
                    found_for = Some(owner);
                    break;
                }
                cur_blk = module.op(owner).parent;
            }
            let Some(for_op) = found_for else {
                disqualified.insert(u.value);
                continue;
            };
            if name == "memref.dealloc" {
                disqualified.insert(u.value);
                continue;
            }
            if name == "memref.store" {
                slot_has_store_in_for.insert(u.value);
            }
            match slot_fors.get(&u.value) {
                None => {
                    slot_fors.insert(u.value, Some(for_op));
                }
                Some(&Some(prev)) if prev == for_op => {}
                _ => {
                    disqualified.insert(u.value);
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut used_fors: AHashSet<OpId> = AHashSet::new();
    for slot_val in declared {
        let elem_ty = slot_defs[&slot_val].0;
        if disqualified.contains(&slot_val) || !slot_has_store_in_for.contains(&slot_val) {
            continue;
        }
        let Some(Some(for_op)) = slot_fors.get(&slot_val).copied() else {
            continue;
        };
        if !used_fors.insert(for_op) {
            continue;
        }
        let fd = module.op(for_op);
        if fd.operands.len() != 3 || !fd.results.is_empty() || fd.regions.len() != 1 {
            continue;
        }
        let body_blocks = &module.region(fd.regions[0]).blocks;
        if body_blocks.len() != 1 {
            continue;
        }
        let body_blk = body_blocks[0];
        let yield_op = module.block(body_blk).tail;
        if !yield_op.is_valid()
            || module.get_string(module.op(yield_op).name) != "scf.yield"
            || !module.op(yield_op).operands.is_empty()
        {
            continue;
        }
        // Verify every nested op inside `body_blk` touching `slot_val` is either directly in `body_blk`
        // or a valid 2-arm `scf.execute_region`.
        let mut body_ok = true;
        for op in module.block_ops(body_blk) {
            if op == yield_op {
                continue;
            }
            let d = module.op(op);
            if d.regions.is_empty() {
                continue;
            }
            let touches = ops_under(module, op)
                .into_iter()
                .any(|sub| module.op(sub).operands.iter().any(|u| u.value == slot_val));
            if !touches {
                continue;
            }
            if module.get_string(d.name) != "scf.execute_region"
                || !valid_exec_region_for_slot(module, op, slot_val)
            {
                body_ok = false;
                break;
            }
        }
        if body_ok && ops_under(module, for_op).into_iter().any(|o| is_op_inside(module, o, for_op)) {
            out.push(ScfForAcc {
                slot_val,
                elem_ty,
                for_op,
            });
        }
    }
    out
}

fn rewrite_slot_ops_in_block(
    ed: &mut Editor<'_>,
    blk: BlockId,
    slot_val: ValueId,
    mut cur: ValueId,
) -> ValueId {
    let ops: Vec<OpId> = ed.module().block_ops(blk).collect();
    for op in ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        let name = ed.module().get_string(ed.module().op(op).name);
        match name {
            "memref.load"
                if ed.module().op(op).operands.len() == 1
                    && ed.module().op(op).operands[0].value == slot_val =>
            {
                let res = ed.module().op(op).results[0].0;
                ed.replace_all_uses(res, cur);
                ed.erase_op(op);
            }
            "memref.store"
                if ed.module().op(op).operands.len() == 2
                    && ed.module().op(op).operands[1].value == slot_val =>
            {
                cur = ed.module().op(op).operands[0].value;
                ed.erase_op(op);
            }
            _ => {}
        }
    }
    cur
}

fn promote_scf_for_accumulator(ed: &mut Editor<'_>, ctx: &Context, cand: ScfForAcc) -> bool {
    if !ed.module().ops.contains(cand.for_op) {
        return false;
    }
    let (lb, ub, step) = {
        let fd = ed.module().op(cand.for_op);
        if fd.operands.len() != 3 || !fd.results.is_empty() || fd.regions.len() != 1 {
            return false;
        }
        (fd.operands[0].value, fd.operands[1].value, fd.operands[2].value)
    };
    let init_load = ed.create_op_before(
        ctx,
        cand.for_op,
        "memref.load",
        &[cand.slot_val],
        &[cand.elem_ty],
        &[],
    );
    let init_val = ed.module().op(init_load).results[0].0;
    let new_for = ed.create_op_before(
        ctx,
        cand.for_op,
        "scf.for",
        &[lb, ub, step, init_val],
        &[cand.elem_ty],
        &[],
    );
    ed.copy_loc(new_for, cand.for_op);
    let final_val = ed.module().op(new_for).results[0].0;
    let Some(body_reg) = ed.adopt_region(new_for, cand.for_op, 0) else {
        return false;
    };
    // Emit `memref.store %final_val, %slot[]` immediately after `new_for` (before `cand.for_op` is erased).
    let _final_store = ed.create_op_before(
        ctx,
        cand.for_op,
        "memref.store",
        &[final_val, cand.slot_val],
        &[],
        &[],
    );
    ed.erase_op(cand.for_op);

    let body_blk = ed.module().region(body_reg).blocks[0];
    let acc_arg = ed.add_block_arg(body_blk, cand.elem_ty);

    let mut cur = acc_arg;
    let body_ops: Vec<OpId> = ed.module().block_ops(body_blk).collect();
    for op in body_ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        let name = ed.module().get_string(ed.module().op(op).name);
        match name {
            "memref.load"
                if ed.module().op(op).operands.len() == 1
                    && ed.module().op(op).operands[0].value == cand.slot_val =>
            {
                let res = ed.module().op(op).results[0].0;
                ed.replace_all_uses(res, cur);
                ed.erase_op(op);
            }
            "memref.store"
                if ed.module().op(op).operands.len() == 2
                    && ed.module().op(op).operands[1].value == cand.slot_val =>
            {
                cur = ed.module().op(op).operands[0].value;
                ed.erase_op(op);
            }
            "scf.execute_region" => {
                let touches = ops_under(ed.module(), op)
                    .into_iter()
                    .any(|sub| ed.module().op(sub).operands.iter().any(|u| u.value == cand.slot_val));
                if !touches {
                    continue;
                }
                let new_exec = ed.create_op_before(
                    ctx,
                    op,
                    "scf.execute_region",
                    &[],
                    &[cand.elem_ty],
                    &[],
                );
                ed.copy_loc(new_exec, op);
                let exec_res = ed.module().op(new_exec).results[0].0;
                let Some(exec_reg) = ed.adopt_region(new_exec, op, 0) else {
                    continue;
                };
                ed.erase_op(op);
                let entry = ed.module().region(exec_reg).blocks[0];
                let entry_cur = rewrite_slot_ops_in_block(ed, entry, cand.slot_val, cur);
                let term = ed.module().block(entry).tail;
                let (b0, b1) = {
                    let td = ed.module().op(term);
                    (td.successors[0].block, td.successors[1].block)
                };
                for arm in [b0, b1] {
                    let arm_cur = rewrite_slot_ops_in_block(ed, arm, cand.slot_val, entry_cur);
                    let arm_yield = ed.module().block(arm).tail;
                    ed.set_operands(arm_yield, &[arm_cur]);
                }
                cur = exec_res;
            }
            "scf.yield" => {
                ed.set_operands(op, &[cur]);
            }
            _ => {}
        }
    }
    true
}

// MARK: Finding the slots

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Val {
    Real(ValueId),
    Phi(usize),
    /// No store reaches here.
    Undef,
}

/// An edge of the CFG into a block: from which block, by which terminator, at which successor.
type Edge = (BlockId, OpId, usize);

struct Phi {
    block: BlockId,
    edges: Vec<Edge>,
    /// One value per edge.
    ops: Vec<Val>,
    replaced: Option<Val>,
}

/// What to do for one slot.
struct Plan {
    alloca: OpId,
    elem: TypeId,
    stores: Vec<OpId>,
    deallocs: Vec<OpId>,
    /// Each load, the value it reads, and where it reads.
    loads: Vec<(OpId, ValueId, Val)>,
    phis: Vec<Phi>,
    /// Loads whose result is stored again: the value they stand for.
    load_value: AHashMap<ValueId, Val>,
}

enum Kind {
    Load(ValueId),
    Store(ValueId),
}

struct Slot {
    alloca: OpId,
    elem: TypeId,
    region: RegionId,
    is_llvm: bool,
    accesses: Vec<(OpId, Kind)>,
    deallocs: Vec<OpId>,
    escaped: bool,
}

fn find_plans(module: &Module, ctx: &Context, target: OpId) -> Vec<Plan> {
    // most modules have no stack slot: look for one in the arena before walking the tree
    let alloca_name = module.intern_string("memref.alloca");
    let llvm_alloca_name = module.intern_string("llvm.alloca");
    if !module
        .ops
        .iter()
        .any(|(_, op)| op.name == alloca_name || op.name == llvm_alloca_name)
    {
        return Vec::new();
    }
    let ops = ops_under(module, target);
    let m = Matchers::new(module, ctx);
    let mut slots: Vec<Slot> = Vec::new();
    let mut by_value: AHashMap<ValueId, usize> = AHashMap::new();
    for &op in &ops {
        let data = module.op(op);
        if data.results.len() != 1 || !data.parent.is_valid() {
            continue;
        }
        let region = module.block(data.parent).parent;
        if !matches!(
            module.region(region).kind,
            RegionKind::SsaCfg | RegionKind::Callable
        ) {
            continue;
        }
        let result = data.results[0].0;
        if data.name == alloca_name && data.operands.is_empty() {
            let Some(Type::Memref { elem, dims, attrs }) =
                ctx.get_type(module.value(result).ty).cloned()
            else {
                continue;
            };
            let one_element = dims.iter().all(|d| matches!(d, Dim::Fixed(1)));
            if !one_element || attrs.is_valid() {
                continue;
            }
            by_value.insert(result, slots.len());
            slots.push(Slot {
                alloca: op,
                elem,
                region,
                is_llvm: false,
                accesses: Vec::new(),
                deallocs: Vec::new(),
                escaped: false,
            });
        } else if data.name == llvm_alloca_name
            && data.operands.len() == 1
            && m.const_int(data.operands[0].value) == Some(1)
        {
            let Some(crate::parser::ir::attr::AttrValue::Type(elem, _)) = m.attr(op, "elem_type")
            else {
                continue;
            };
            let elem = *elem;
            by_value.insert(result, slots.len());
            slots.push(Slot {
                alloca: op,
                elem,
                region,
                is_llvm: true,
                accesses: Vec::new(),
                deallocs: Vec::new(),
                escaped: false,
            });
        }
    }
    if slots.is_empty() {
        return Vec::new();
    }

    // every use of every slot
    let zero_indices = |op: OpId, from: usize| {
        module.op(op).operands[from..]
            .iter()
            .all(|u| m.const_int(u.value) == Some(0))
    };
    for &op in &ops {
        let data = module.op(op);
        for succ in &data.successors {
            for arg in &succ.args {
                if let Some(&s) = by_value.get(&arg.value) {
                    slots[s].escaped = true;
                }
            }
        }
        for (i, used) in data.operands.iter().enumerate() {
            let Some(&s) = by_value.get(&used.value) else {
                continue;
            };
            let slot = &mut slots[s];
            let in_region =
                data.parent.is_valid() && module.block(data.parent).parent == slot.region;
            if slot.is_llvm {
                match (module.get_string(data.name), i) {
                    ("llvm.load", 0)
                        if in_region
                            && data.results.len() == 1
                            && m.attr(op, "volatile").is_none() =>
                    {
                        let r = data.results[0].0;
                        if module.value(r).ty == slot.elem {
                            slot.accesses.push((op, Kind::Load(r)));
                        } else {
                            slot.escaped = true;
                        }
                    }
                    ("llvm.store", 1)
                        if in_region
                            && data.operands.len() == 2
                            && m.attr(op, "volatile").is_none() =>
                    {
                        let v = data.operands[0].value;
                        if module.value(v).ty == slot.elem && !by_value.contains_key(&v) {
                            slot.accesses.push((op, Kind::Store(v)));
                        } else {
                            slot.escaped = true;
                        }
                    }
                    _ => slot.escaped = true,
                }
                continue;
            }
            match (module.get_string(data.name), i) {
                ("memref.load", 0)
                    if in_region && data.results.len() == 1 && zero_indices(op, 1) =>
                {
                    let r = data.results[0].0;
                    if module.value(r).ty == slot.elem {
                        slot.accesses.push((op, Kind::Load(r)));
                    } else {
                        slot.escaped = true;
                    }
                }
                ("memref.store", 1)
                    if in_region && data.operands.len() >= 2 && zero_indices(op, 2) =>
                {
                    let v = data.operands[0].value;
                    if module.value(v).ty == slot.elem && !by_value.contains_key(&v) {
                        slot.accesses.push((op, Kind::Store(v)));
                    } else {
                        slot.escaped = true;
                    }
                }
                ("memref.dealloc", 0) if in_region => slot.deallocs.push(op),
                _ => slot.escaped = true,
            }
        }
    }

    let mut regions: AHashMap<RegionId, AHashMap<BlockId, Vec<Edge>>> = AHashMap::new();
    let mut plans = Vec::new();
    for slot in slots.into_iter().filter(|s| !s.escaped) {
        let edges = regions
            .entry(slot.region)
            .or_insert_with(|| edges_of(module, slot.region));
        plans.push(plan_slot(module, edges, slot));
    }
    plans
}

/// The edges into each block of `region`.
fn edges_of(module: &Module, region: RegionId) -> AHashMap<BlockId, Vec<Edge>> {
    let mut into: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
    for &block in &module.region(region).blocks {
        let tail = module.block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        for (i, succ) in module.op(tail).successors.iter().enumerate() {
            into.entry(succ.block).or_default().push((block, tail, i));
        }
    }
    into
}

struct Walk<'a> {
    edges: &'a AHashMap<BlockId, Vec<Edge>>,
    /// The value of the last store of a block.
    last_store: AHashMap<BlockId, Val>,
    start: AHashMap<BlockId, Val>,
    phis: Vec<Phi>,
    /// Phis made and not yet given their values.
    todo: Vec<usize>,
}

impl Walk<'_> {
    fn end(&mut self, block: BlockId) -> Val {
        match self.last_store.get(&block) {
            Some(&v) => v,
            None => self.start(block),
        }
    }

    /// The value of the slot where `block` begins. A block with several predecessors gets a phi,
    /// whose values are found later (`fill`), so this does not recurse.
    fn start(&mut self, block: BlockId) -> Val {
        if let Some(&v) = self.start.get(&block) {
            return v;
        }
        // up the chain of blocks with one predecessor and no store, to what gives the value
        let mut chain = vec![block];
        let mut seen: AHashSet<BlockId> = AHashSet::from([block]);
        let base = loop {
            let cur = *chain.last().expect("the chain is not empty");
            let edges = self.edges.get(&cur).map_or(&[][..], |e| e.as_slice());
            match edges {
                // the entry, or a block nothing reaches
                [] => break Val::Undef,
                [(from, ..)] => {
                    let from = *from;
                    if let Some(&v) = self.last_store.get(&from).or_else(|| self.start.get(&from)) {
                        break v;
                    }
                    if !seen.insert(from) {
                        break Val::Undef; // a loop nothing enters
                    }
                    chain.push(from);
                }
                _ => {
                    let id = self.phis.len();
                    self.phis.push(Phi {
                        block: cur,
                        edges: edges.to_vec(),
                        ops: Vec::new(),
                        replaced: None,
                    });
                    self.todo.push(id);
                    break Val::Phi(id);
                }
            }
        };
        for b in chain {
            self.start.insert(b, base);
        }
        base
    }

    /// Gives every phi made so far, and every one that takes, the value at the end of each
    /// predecessor.
    fn fill(&mut self) {
        while let Some(id) = self.todo.pop() {
            let from: Vec<BlockId> = self.phis[id].edges.iter().map(|e| e.0).collect();
            let ops: Vec<Val> = from.into_iter().map(|b| self.end(b)).collect();
            self.phis[id].ops = ops;
        }
    }
}

fn plan_slot(module: &Module, edges: &AHashMap<BlockId, Vec<Edge>>, slot: Slot) -> Plan {
    // the accesses block by block, in program order
    // (in the order they are first accessed: it is the order values and block arguments are made in)
    let mut seen = AHashSet::new();
    let blocks: Vec<BlockId> = slot
        .accesses
        .iter()
        .map(|(op, _)| module.op(*op).parent)
        .filter(|&block| seen.insert(block))
        .collect();
    let kinds: AHashMap<OpId, &Kind> = slot.accesses.iter().map(|(op, k)| (*op, k)).collect();
    let mut walk = Walk {
        edges,
        last_store: AHashMap::new(),
        start: AHashMap::new(),
        phis: Vec::new(),
        todo: Vec::new(),
    };
    let mut order: Vec<Vec<OpId>> = Vec::new();
    for &block in &blocks {
        let ops: Vec<OpId> = module
            .block_ops(block)
            .filter(|op| kinds.contains_key(op))
            .collect();
        for op in &ops {
            if let Kind::Store(v) = kinds[op] {
                walk.last_store.insert(block, Val::Real(*v));
            }
        }
        order.push(ops);
    }

    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut load_value: AHashMap<ValueId, Val> = AHashMap::new();
    for (&block, ops) in blocks.iter().zip(order) {
        let mut current: Option<Val> = None;
        for op in ops {
            match kinds[&op] {
                Kind::Store(v) => {
                    current = Some(Val::Real(*v));
                    stores.push(op);
                }
                Kind::Load(result) => {
                    let value = *current.get_or_insert_with(|| walk.start(block));
                    load_value.insert(*result, value);
                    loads.push((op, *result, value));
                }
            }
        }
    }
    walk.fill();

    let mut plan = Plan {
        alloca: slot.alloca,
        elem: slot.elem,
        stores,
        deallocs: slot.deallocs,
        loads,
        phis: walk.phis,
        load_value,
    };
    remove_redundant_phis(&mut plan);
    plan
}

impl Plan {
    /// What `v` stands for once the loads and the redundant phis are gone.
    fn resolve(&self, mut v: Val) -> Val {
        loop {
            v = match v {
                Val::Phi(i) => match self.phis[i].replaced {
                    Some(w) => w,
                    None => return v,
                },
                Val::Real(x) => match self.load_value.get(&x) {
                    Some(&w) => w,
                    None => return v,
                },
                Val::Undef => return v,
            };
        }
    }
}

/// A group of phis that take one value from outside the group, however it is entered, is that
/// value: each is replaced by it. A group of one is the usual trivial phi (`x = phi(a, x)`); a
/// bigger one is phis that only pass each other's values around (`x = phi(a, y)`, `y = phi(a, x)`).
/// The groups are the strongly connected components of "takes the value of", found with Tarjan's
/// algorithm, sinks first, so what a group takes from is already settled when it is looked at.
fn remove_redundant_phis(plan: &mut Plan) {
    loop {
        let mut changed = false;
        for group in components(plan) {
            let members: AHashSet<usize> = group.iter().copied().collect();
            let mut outside: Vec<Val> = Vec::new();
            for &i in &group {
                for k in 0..plan.phis[i].ops.len() {
                    let v = plan.resolve(plan.phis[i].ops[k]);
                    let inside = matches!(v, Val::Phi(j) if members.contains(&j));
                    if !inside && !outside.contains(&v) {
                        outside.push(v);
                    }
                }
            }
            let replacement = match outside.as_slice() {
                [] => Val::Undef,
                [only] => *only,
                _ => continue,
            };
            for &i in &group {
                plan.phis[i].replaced = Some(replacement);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

/// The strongly connected components of the phis not yet replaced, sinks first.
fn components(plan: &Plan) -> Vec<Vec<usize>> {
    let n = plan.phis.len();
    let edges_of = |i: usize| -> Vec<usize> {
        plan.phis[i]
            .ops
            .iter()
            .filter_map(|&v| match plan.resolve(v) {
                Val::Phi(j) => Some(j),
                _ => None,
            })
            .collect()
    };
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut next = 0usize;
    for root in 0..n {
        if plan.phis[root].replaced.is_some() || index[root] != usize::MAX {
            continue;
        }
        // (node, its successors, how many were visited)
        let mut call: Vec<(usize, Vec<usize>, usize)> = vec![(root, edges_of(root), 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some((node, succ, at)) = call.last_mut() {
            let node = *node;
            if *at < succ.len() {
                let to = succ[*at];
                *at += 1;
                if index[to] == usize::MAX {
                    index[to] = next;
                    low[to] = next;
                    next += 1;
                    stack.push(to);
                    on_stack[to] = true;
                    call.push((to, edges_of(to), 0));
                } else if on_stack[to] {
                    low[node] = low[node].min(index[to]);
                }
            } else {
                call.pop();
                if let Some((parent, ..)) = call.last() {
                    low[*parent] = low[*parent].min(low[node]);
                }
                if low[node] == index[node] {
                    let mut group = Vec::new();
                    loop {
                        let top = stack.pop().expect("the component is on the stack");
                        on_stack[top] = false;
                        group.push(top);
                        if top == node {
                            break;
                        }
                    }
                    out.push(group);
                }
            }
        }
    }
    out
}

// MARK: Editing

fn apply(
    editor: &mut Editor<'_>,
    ctx: &Context,
    mut plan: Plan,
    replaced: &mut AHashMap<ValueId, ValueId>,
) {
    // the phis a load reaches, directly or through another phi, get a block argument
    let mut used: AHashSet<usize> = AHashSet::new();
    let mut pending: Vec<usize> = plan
        .loads
        .iter()
        .filter_map(|&(.., v)| match plan.resolve(v) {
            Val::Phi(i) => Some(i),
            _ => None,
        })
        .collect();
    while let Some(i) = pending.pop() {
        if !used.insert(i) {
            continue;
        }
        for k in 0..plan.phis[i].ops.len() {
            if let Val::Phi(j) = plan.resolve(plan.phis[i].ops[k]) {
                pending.push(j);
            }
        }
    }
    let mut order: Vec<usize> = used.iter().copied().collect();
    order.sort_unstable();

    let mut argument: AHashMap<usize, ValueId> = AHashMap::new();
    for &i in &order {
        argument.insert(i, editor.add_block_arg(plan.phis[i].block, plan.elem));
    }
    // a read no store reaches reads a poison value, made where the slot was (which comes before
    // every use of it)
    let mut poison: Option<ValueId> = None;
    let canon = |mut x: ValueId, replaced: &AHashMap<ValueId, ValueId>| -> ValueId {
        while let Some(&next) = replaced.get(&x) {
            if next == x {
                break;
            }
            x = next;
        }
        x
    };
    let mut value_of = |editor: &mut Editor<'_>, plan: &Plan, v: Val, replaced: &AHashMap<ValueId, ValueId>| match plan.resolve(v) {
        Val::Real(x) => canon(x, replaced),
        Val::Phi(i) => argument[&i],
        Val::Undef => *poison.get_or_insert_with(|| {
            let op = editor.create_op_before(ctx, plan.alloca, "ub.poison", &[], &[plan.elem], &[]);
            editor.module().op(op).results[0].0
        }),
    };
    for &i in &order {
        for k in 0..plan.phis[i].edges.len() {
            let (_, term, succ) = plan.phis[i].edges[k];
            let value = value_of(editor, &plan, plan.phis[i].ops[k], replaced);
            editor.append_successor_arg(term, succ, value);
        }
    }

    for &store in &plan.stores {
        editor.erase_op(store);
    }
    let loads = std::mem::take(&mut plan.loads);
    for (load, result, v) in loads {
        let value = value_of(editor, &plan, v, replaced);
        editor.replace_all_uses(result, value);
        replaced.insert(result, value);
        editor.erase_op(load);
    }
    for &dealloc in &plan.deallocs {
        editor.erase_op(dealloc);
    }
    editor.erase_op(plan.alloca);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        parser::{
            ir::{context::Context, module::Module},
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    fn promoted(src: &str) -> (String, String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(
            "verify-structure, mem2reg, verify-structure, verify-types",
            &registry,
        )
        .expect("known passes");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (
            text(&c.ctx, &c.module),
            capture
                .take()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            ok,
        )
    }

    fn text(ctx: &Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(ctx, module)
            .expect("prints");
        out
    }

    const SLOT: &str = " %m = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n";

    #[test]
    fn a_store_and_a_load_in_one_block_become_the_stored_value() {
        let src = format!(
            "func.func @f(%x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("func.return %x : i32"), "{text}");
    }

    #[test]
    fn two_stores_that_meet_become_a_block_argument() {
        let src = format!(
            "func.func @f(%c: i1, %x: i32, %y: i32) -> i32 {{\n{SLOT} cf.cond_br %c, ^a, ^b\n\
             ^a:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^b:\n memref.store %y, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^j:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(
            text.contains("cf.br ^bb") || text.contains("cf.br ^j"),
            "{text}"
        );
        assert!(
            text.contains("(%x : i32)") && text.contains("(%y : i32)"),
            "{text}"
        );
    }

    #[test]
    fn a_counter_in_a_loop_becomes_a_loop_carried_argument() {
        let src = format!(
            "func.func @f(%n: i32) -> i32 {{\n{SLOT} %zero = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
             memref.store %zero, %m[%z] : memref<1xi32>\n cf.br ^head\n\
             ^head:\n %i = memref.load %m[%z] : memref<1xi32>\n %go = arith.cmpi slt, %i, %n : i32\n cf.cond_br %go, ^body, ^done\n\
             ^body:\n %next = arith.addi %i, %one : i32\n memref.store %next, %m[%z] : memref<1xi32>\n cf.br ^head\n\
             ^done:\n %r = memref.load %m[%z] : memref<1xi32>\n func.return %r : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // the header takes the counter from the entry and from the back edge
        assert!(
            text.contains("%zero : i32") && text.contains("%next : i32"),
            "{text}"
        );
    }

    #[test]
    fn a_slot_that_is_only_stored_to_disappears() {
        let src = format!(
            "func.func @f(%x: i32) {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n func.return\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
    }

    #[test]
    fn a_slot_that_escapes_stays_in_memory() {
        let src = format!(
            "func.func private @g(memref<1xi32>)\nfunc.func @f(%x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n \
             func.call @g(%m) : (memref<1xi32>) -> ()\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, _, _) = promoted(&src);
        assert!(
            text.contains("memref.alloca") && text.contains("memref.load"),
            "{text}"
        );
    }

    #[test]
    fn a_read_before_any_store_reads_a_poison_value() {
        let src = format!(
            "func.func @f() -> i32 {{\n{SLOT} %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("ub.poison : i32"), "{text}");
    }

    #[test]
    fn a_store_on_one_path_only_meets_poison_on_the_other() {
        let src = format!(
            "func.func @f(%c: i1, %x: i32) -> i32 {{\n{SLOT} cf.cond_br %c, ^a, ^j\n\
             ^a:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^j:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(
            text.contains("ub.poison : i32") && text.contains("(%x : i32)"),
            "{text}"
        );
    }

    #[test]
    fn phis_that_only_pass_each_others_values_around_are_the_stored_value() {
        // two loop headers that enter each other: h1 = phi(x, h2), h2 = phi(x, h1)
        let src = format!(
            "func.func @f(%c: i1, %x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n cf.cond_br %c, ^h1, ^h2\n\
             ^h1:\n cf.cond_br %c, ^h2, ^out\n\
             ^h2:\n cf.cond_br %c, ^h1, ^out\n\
             ^out:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // no block takes an argument: the value is %x everywhere
        assert!(
            text.contains("func.return %x : i32") && !text.contains("(%a"),
            "{text}"
        );
    }

    #[test]
    fn a_slot_many_merges_away_from_its_store_is_still_promoted() {
        // 6000 if-then merges in a row between the store and the load
        let mut body = format!(
            "{SLOT} %zero = arith.constant 0 : i32\n memref.store %zero, %m[%z] : memref<1xi32>\n cf.br ^m0\n"
        );
        let n = 6000;
        for k in 0..n {
            body += &format!(
                " ^m{k}:\n cf.cond_br %c, ^a{k}, ^m{next}\n ^a{k}:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^m{next}\n",
                next = k + 1
            );
        }
        body +=
            &format!(" ^m{n}:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n");
        let src = format!("func.func @f(%c: i1, %x: i32) -> i32 {{\n{body}}}");
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}");
        assert!(!text.contains("memref."), "still in memory");
    }

    #[test]
    fn a_rank_zero_slot_is_promoted_too() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = memref.alloca() : memref<i32>\n memref.store %x, %m[] : memref<i32>\n \
                   %v = memref.load %m[] : memref<i32>\n func.return %v : i32\n}";
        let (text, report, ok) = promoted(src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("func.return %x : i32"), "{text}");
    }

    #[test]
    fn a_buffer_of_several_elements_is_not_a_slot() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = memref.alloca() : memref<4xi32>\n %z = arith.constant 0 : index\n \
                   memref.store %x, %m[%z] : memref<4xi32>\n %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}";
        let (text, _, _) = promoted(src);
        assert!(text.contains("memref.alloca"), "{text}");
    }

    #[test]
    fn scf_for_accumulator_slot_promotes_to_iter_args_and_unlocks_niche_simd() {
        let src = "\
func.func @sum_opt(%xs: memref<?xi32>, %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z0 = arith.constant 0 : i32
  %init = arith.constant 0 : i64
  %acc = memref.alloca() : memref<i64>
  memref.store %init, %acc[] : memref<i64>
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %xs[%i] : memref<?xi32>
    %ok = arith.cmpi ne, %v, %z0 : i32
    scf.execute_region {
      cf.cond_br %ok, ^some, ^none
    ^some:
      %cur = memref.load %acc[] : memref<i64>
      %ext = arith.extui %v : i32 to i64
      %next = arith.addi %cur, %ext : i64
      memref.store %next, %acc[] : memref<i64>
      scf.yield
    ^none:
      scf.yield
    }
    scf.yield
  }
  %res = memref.load %acc[] : memref<i64>
  func.return %res : i64
}";
        let (text, report, ok) = promoted(src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref.alloca"), "accumulator slot must be fully promoted:\n{text}");
        assert!(text.contains("iter_args("), "must promote into scf.for iter_args:\n{text}");
        assert!(text.contains("scf.execute_region -> (i64)"), "must yield updated accumulator from execute_region:\n{text}");
    }

    #[test]
    fn scalar_llvm_alloca_promotes_across_cfg_diamond() {
        let src = r#"
func.func @diamond(%c: i1, %a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    cf.cond_br %c, ^t, ^f
^t:
    llvm.store %a, %slot : i64, !llvm.ptr
    cf.br ^j
^f:
    llvm.store %b, %slot : i64, !llvm.ptr
    cf.br ^j
^j:
    %v = llvm.load %slot : !llvm.ptr -> i64
    func.return %v : i64
}
"#;
        let (text, report, ok) = promoted(src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("llvm.alloca"), "scalar llvm.alloca must be promoted:\n{text}");
        assert!(!text.contains("llvm.load"), "scalar llvm.load must be promoted:\n{text}");
        assert!(!text.contains("llvm.store"), "scalar llvm.store must be promoted:\n{text}");
    }

    // a loop carries only one slot: which one is the program's order of declaration, not a hash's
    #[test]
    fn the_same_slot_is_carried_every_time() {
        let mut src = String::from("func.func @f(%n: index) {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 1 : i32\n");
        for name in ["a", "b", "c", "d", "e", "f"] {
            src.push_str(&format!(" %{name} = memref.alloca() : memref<i32>\n memref.store %v, %{name}[] : memref<i32>\n"));
        }
        src.push_str(" scf.for %i = %zero to %n step %one {\n");
        for name in ["a", "b", "c", "d", "e", "f"] {
            src.push_str(&format!("  %l{name} = memref.load %{name}[] : memref<i32>\n  %s{name} = arith.addi %l{name}, %v : i32\n  memref.store %s{name}, %{name}[] : memref<i32>\n"));
        }
        src.push_str(" }\n func.return\n}");
        let (first, said, ok) = promoted(&src);
        assert!(ok, "{said}");
        for _ in 0..8 {
            assert_eq!(promoted(&src).0, first);
        }
    }
}
