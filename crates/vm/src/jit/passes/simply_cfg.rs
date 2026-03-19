use ahash::AHashSet;

use crate::jit::{
    func_analysis::FuncAnalysis,
    func_id::FuncId,
    hir::{BlockId, HirFunc, HirId, HirOp},
};

use super::pass::{FuncPass, PassContext, PassResult};

pub struct SimplifyCfgPass;

impl FuncPass for SimplifyCfgPass {
    fn name(&self) -> &'static str {
        "simplifycfg"
    }

    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult {
        let mut m = ctx.module.borrow_mut();
        let func = m.func_info_mut(fid);
        let mut changed = false;

        loop {
            let mut pass_changed = false;

            pass_changed |= remove_unreachable_blocks(func);
            pass_changed |= merge_single_pred_blocks(func);
            pass_changed |= thread_empty_blocks(func);
            pass_changed |= fold_redundant_branches(func);
            pass_changed |= simplify_trivial_phis(func);

            if !pass_changed {
                break;
            }
            changed = true;
        }

        if changed {
            analysis.invalidate_all();
        }

        PassResult {
            changed,
            errors: vec![],
        }
    }
}

fn remove_unreachable_blocks(func: &mut HirFunc) -> bool {
    let mut changed = false;
    let entry = BlockId::BB_ENTRY;

    // Collect the reachable set via BFS from the entry block.
    let mut reachable: AHashSet<BlockId> = AHashSet::new();
    let mut queue = vec![entry];

    while let Some(bid) = queue.pop() {
        if !reachable.insert(bid) {
            continue;
        }

        for &s in &func.block(bid).succs {
            queue.push(s);
        }
    }

    let all_blocks: Vec<BlockId> = func.blocks().map(|(id, _)| id).collect();

    for bid in all_blocks {
        if bid == entry || reachable.contains(&bid) {
            continue;
        }

        // block is not reachable so we remove it.
        let succs = func.block(bid).succs.clone();

        for s in succs {
            func.block_mut(s).preds.retain(|&b| b != bid);
            // also remove phi inputs coming from this dead predecessor.
            remove_phi_inputs_from(func, s, bid);
        }

        // Drop all instructions in the block from the arena perspective by
        // clearing the instruction list (nodes remain in the arena but become
        // orphaned — DCE will collect them on the next run).
        func.remove_block(bid);
        changed = true;
    }

    changed
}

// =============================================================================
// MARK: 2. Merge blocks with a single predecessor (block merging)
//
// If B ends with `Jump → S` and S has exactly one predecessor:
//   - Append all of S's non-phi instructions to B.
//   - Replace B's terminator (the Jump) with S's terminator.
//   - Update successor/predecessor edges.
//   - Remove S.
//   - Redirect any phi uses of S's block-id to B (not needed since phis are
//     keyed by value, not block — but phi predecessor entries must be updated).
// =============================================================================

fn merge_single_pred_blocks(func: &mut HirFunc) -> bool {
    let mut changed = false;

    'outer: loop {
        let blocks: Vec<BlockId> = func.blocks().map(|(id, _)| id).collect();

        for bid in blocks {
            // B must end with an unconditional Jump.
            let Some(target) = terminator_jump_target(func, bid) else {
                continue;
            };

            // Target must not be the entry block (merging into entry is unsafe
            // since entry has an implicit external predecessor).
            if target == BlockId::BB_ENTRY {
                continue;
            }

            // S must have exactly one predecessor.
            if func.block(target).preds.len() != 1 {
                continue;
            }

            // S must not be the same block (self-loop would be a Branch, not Jump).
            if target == bid {
                continue;
            }

            merge_blocks(func, bid, target);
            changed = true;
            continue 'outer; // restart — block list changed
        }

        break;
    }

    changed
}

fn merge_blocks(func: &mut HirFunc, pred: BlockId, succ: BlockId) {
    // Remove the Jump from pred's instruction list.
    let jumps: AHashSet<_> = func
        .block(pred)
        .insts
        .iter()
        .filter(|id| !matches!(func.node(**id).op, HirOp::Jump { .. }))
        .map(|id| *id)
        .collect();

    func.block_mut(pred).insts.retain(|&id| jumps.contains(&id));

    // Collect succ's instructions (skip phis — they become the pred's defs).
    // Since succ has exactly one predecessor (pred), every phi in succ has
    // exactly one input, which is that predecessor's value.  We replace the
    // phi with its sole input.
    let succ_insts: Vec<HirId> = func.block(succ).insts.clone();

    for &nid in &succ_insts {
        if let HirOp::Phi = func.node(nid).op {
            // The single phi input is the value from pred.
            let replacement = func.node(nid).inputs[0];
            func.replace_uses(nid, replacement);
            // Neuter the phi — DCE will remove it.
            func.neuter(nid);
        } else {
            func.block_mut(pred).insts.push(nid);
        }
    }

    // Inherit succ's successors.
    let succ_succs: Vec<BlockId> = func.block(succ).succs.clone();
    func.block_mut(pred).succs = succ_succs.clone();

    // Update all of succ's successors: replace succ in their pred lists with pred,
    // and fix phi predecessor entries.
    for &ss in &succ_succs {
        func.block_mut(ss).preds.retain(|&p| p != succ);
        func.block_mut(ss).preds.push(pred);
        redirect_phi_preds(func, ss, succ, pred);
    }

    func.remove_block(succ);
}

// =============================================================================
// MARK: 3. Thread empty blocks (jump forwarding)
//
// If block B contains only a single Jump → S, redirect all predecessors of B
// directly to S, then remove B.
//
// This is the main cleanup for dead branches:
//   branch true → then, else
//   InstCombine → jump then
//   then becomes an "empty" pass-through if it itself only jumps somewhere.
// =============================================================================

fn thread_empty_blocks(func: &mut HirFunc) -> bool {
    let mut changed = false;

    'outer: loop {
        let blocks: Vec<BlockId> = func.blocks().map(|(id, _)| id).collect();

        for bid in &blocks {
            let bid = *bid;
            if bid == BlockId::BB_ENTRY {
                continue;
            }

            // B must consist of exactly one instruction: an unconditional Jump.
            let insts = &func.block(bid).insts;
            if insts.len() != 1 {
                continue;
            }
            let target = match func.node(insts[0]).op {
                HirOp::Jump { target } => target,
                _ => continue,
            };

            if target == bid {
                continue;
            } // self-loop

            // S must accept the threading: it must not have phi nodes that
            // depend on which predecessor is jumping (since we're replacing
            // bid with all of bid's predecessors).  Simple conservative check:
            // if S has any phis, skip (a more precise check could verify all
            // phi inputs from bid's preds would be valid).
            let target_has_phi = func
                .block(target)
                .insts
                .iter()
                .any(|&id| matches!(func.node(id).op, HirOp::Phi));
            if target_has_phi {
                continue;
            }

            // Redirect all predecessors.
            let preds: Vec<BlockId> = func.block(bid).preds.clone();
            for p in &preds {
                redirect_terminator(func, *p, bid, target);
                func.block_mut(*p).succs.retain(|&s| s != bid);
                if !func.block(*p).succs.contains(&target) {
                    func.block_mut(*p).succs.push(target);
                }
                func.block_mut(target).preds.retain(|&pr| pr != bid);
                if !func.block(target).preds.contains(p) {
                    func.block_mut(target).preds.push(*p);
                }
            }

            func.block_mut(target).preds.retain(|&p| p != bid);
            func.remove_block(bid);
            changed = true;
            continue 'outer;
        }

        break;
    }

    changed
}

// =============================================================================
// MARK: 4. Fold redundant branches
//
// `Branch cond → B, B` → `Jump B`
// =============================================================================

fn fold_redundant_branches(func: &mut HirFunc) -> bool {
    let mut changed = false;

    for bid in func.blocks().map(|(id, _)| id).collect::<Vec<_>>() {
        let insts = func.block(bid).insts.clone();
        for nid in insts {
            if let HirOp::Branch { t, f } = func.node(nid).op {
                if t == f {
                    func.node_mut(nid).op = HirOp::Jump { target: t };
                    func.node_mut(nid).inputs.clear();
                    // Update succ list — remove duplicate.
                    func.block_mut(bid).succs.dedup();

                    // Remove duplicate from t's pred list.
                    let preds = &mut func.block_mut(t).preds;
                    let first = preds.iter().position(|&p| p == bid);

                    if let Some(idx) = first {
                        // Leave one entry, remove the second occurrence if any.
                        let second = preds[idx + 1..]
                            .iter()
                            .position(|&p| p == bid)
                            .map(|i| i + idx + 1);
                        if let Some(second_idx) = second {
                            preds.remove(second_idx);
                        }
                    }
                    changed = true;
                }
            }
        }
    }
    changed
}

// =============================================================================
// MARK: 5. Simplify trivial phis
//
// Two cases:
//   a. All inputs are the same value → replace phi with that value.
//   b. Single predecessor → phi has one input → replace phi with that input.
// =============================================================================

fn simplify_trivial_phis(func: &mut HirFunc) -> bool {
    let mut changed = false;

    for bid in func.blocks().map(|(id, _)| id).collect::<Vec<_>>() {
        let insts: Vec<HirId> = func.block(bid).insts.clone();

        for nid in insts {
            if !matches!(func.node(nid).op, HirOp::Phi) {
                continue;
            }
            let inputs = func.node(nid).inputs.clone();
            if inputs.is_empty() {
                continue;
            }

            // Case a: all inputs identical.
            let first = inputs[0];
            if inputs.iter().all(|&inp| inp == first) && first != nid {
                func.replace_uses(nid, first);
                func.neuter(nid);
                changed = true;
                continue;
            }

            // Case b: single non-self input (ignore self-referential phis).
            let non_self: Vec<HirId> = inputs.iter().copied().filter(|&i| i != nid).collect();
            if non_self.len() == 1 {
                func.replace_uses(nid, non_self[0]);
                func.neuter(nid);
                changed = true;
            }
        }
    }

    changed
}

// =============================================================================
// MARK: Helpers
// =============================================================================

/// If `block` ends with an unconditional Jump, return the target; else None.
fn terminator_jump_target(func: &HirFunc, block: BlockId) -> Option<BlockId> {
    let last = *func.block(block).insts.last()?;

    match func.node(last).op {
        HirOp::Jump { target } => Some(target),
        _ => None,
    }
}

/// In block `block`, rewrite every terminator that jumps to `from` to jump to `to`.
fn redirect_terminator(func: &mut HirFunc, block: BlockId, from: BlockId, to: BlockId) {
    let insts: Vec<HirId> = func.block(block).insts.clone();
    for nid in insts {
        let node = func.node_mut(nid);

        match &mut node.op {
            HirOp::Jump { target } if *target == from => {
                *target = to;
            }
            HirOp::Branch { t, f } => {
                if *t == from {
                    *t = to;
                }

                if *f == from {
                    *f = to;
                }
            }

            HirOp::Switch { default, arms } => {
                if *default == from {
                    *default = to;
                }
                for (_, b) in arms.iter_mut() {
                    if *b == from {
                        *b = to;
                    }
                }
            }
            _ => {}
        }
    }
}

/// In `block`'s phi nodes, replace predecessor block `from` with `to`.
fn redirect_phi_preds(func: &mut HirFunc, block: BlockId, from: BlockId, to: BlockId) {
    let insts: Vec<HirId> = func.block(block).insts.clone();

    for nid in insts {
        if let HirOp::Phi = func.node(nid).op {
            if let Some(preds) = func.phi_preds_mut(nid) {
                for p in preds.iter_mut() {
                    if *p == from {
                        *p = to;
                    }
                }
            }
        }
    }
}

/// Remove all phi inputs in `block` that came from predecessor `dead_pred`.
fn remove_phi_inputs_from(func: &mut HirFunc, block: BlockId, dead_pred: BlockId) {
    let insts: Vec<HirId> = func.block(block).insts.clone();
    for nid in insts {
        if let HirOp::Phi = func.node(nid).op {
            if let Some(preds) = func.phi_preds_of(nid) {
                let keep: Vec<usize> = preds
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p != dead_pred)
                    .map(|(i, _)| i)
                    .collect();
                let new_inputs: Vec<HirId> =
                    keep.iter().map(|&i| func.node(nid).inputs[i]).collect();
                let new_preds: Vec<BlockId> = keep
                    .iter()
                    .map(|&i| func.phi_preds_of(nid).unwrap()[i])
                    .collect();
                func.node_mut(nid).inputs = new_inputs.into();
                if let Some(p) = func.phi_preds_mut(nid) {
                    *p = new_preds.into();
                }
            }
        }
    }
}
