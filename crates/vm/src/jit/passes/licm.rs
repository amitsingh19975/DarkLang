// =============================================================================
// MARK: LICMPass — Loop Invariant Code Motion
//
// Hoists instructions out of loops when their result is the same on every
// iteration.  Hoisted instructions move into the loop's *preheader* — a
// dedicated block inserted between the loop's outside predecessor and the
// loop header.
//
// Algorithm
// ─────────
//   For each loop L in the function (innermost-first order from LoopInfo):
//     1. Ensure L has a preheader (insert one if needed).
//     2. Mark every instruction in L's blocks as loop-invariant or not.
//     3. Topologically sort the invariant instructions (respecting deps).
//     4. Move each invariant instruction to the tail of the preheader
//        (immediately before the preheader's terminator).
//
// An instruction is loop-invariant when ALL of the following hold:
//   a. It is safe to hoist (see is_hoist_safe).
//   b. Every operand is either:
//        • Defined outside the loop body, OR
//        • Already proven loop-invariant in this pass (InstrAttrs::LOOP_INV).
//
// Hoist safety (is_hoist_safe)
// ────────────────────────────
//   Safe:
//     BinOp, UnaryOp, Cmp, Cast, GEP, Const, Param — always.
//     Load — only when InstrAttrs::NO_TRAP is set (no fault on any path)
//             AND no Store to an aliasing pointer exists in the loop.
//     Call { Direct(fid) } — only when fid has FuncAttrs::PURE.
//
//   Not safe (side effects / not speculatable):
//     Store, Atomic*, Fence, Alloc{Heap}, HeapFree, FFI, Phi,
//     Branch, Jump, Ret, Trap, ThreadSpawn, CoroYield, …
//
// Preheader
// ─────────
//   The preheader is the unique block that:
//     • Has the loop header as its only successor.
//     • Is the only predecessor of the header that is NOT in the loop.
//   If no such block exists (multiple outside predecessors or none), one is
//   inserted: a new block B is created, all outside edges to the header are
//   redirected to B, B ends with Jump → header, and header phis are updated.
// =============================================================================

use ahash::AHashSet;

use crate::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BlockId, FuncAttrs, HirAliasInfo, HirFunc, HirId, HirNode, HirOp, InstrAttrs},
    },
};

use super::pass::{FuncPass, PassContext, PassResult};

pub struct LicmPass;

impl FuncPass for LicmPass {
    fn name(&self) -> &'static str {
        "licm"
    }

    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult {
        let mut func = {
            let mut m = ctx.module.borrow_mut();
            let mut placeholder = HirFunc::new();
            placeholder.attrs = m.func_info(fid).attrs;
            std::mem::replace(m.func_info_mut(fid), placeholder)
        };

        let _ = analysis.loop_info(&func);
        let _ = analysis.alias(&func);

        let loop_info = analysis.loop_info_ref();
        let alias = analysis.alias_ref();

        let mut changed = false;

        // Process loops innermost-first so hoisting from an inner loop into an
        // outer loop's preheader can be picked up when we process the outer loop.
        for (_, lp) in loop_info.loops_innermost_first() {
            let header = lp.header;
            let loop_blocks: AHashSet<BlockId> = lp.body.iter().cloned().collect();

            // Step 1: ensure a preheader exists.
            let preheader = ensure_preheader(&mut func, header, &loop_blocks);

            // Step 2: collect loop-invariant instructions.
            let invariants = collect_invariants(&mut func, &loop_blocks, &alias, ctx);

            if invariants.is_empty() {
                continue;
            }

            // Step 3: topological sort so deps hoist before dependents.
            let sorted = topo_sort(&func, &invariants, &loop_blocks);

            // Step 4: move each invariant to the preheader.
            for nid in sorted {
                hoist(&mut func, nid, preheader);
                changed = true;
            }
        }

        // Clear LOOP_INV flags — they are only meaningful within this pass run.
        func.nodes_mut()
            .for_each(|(_, n)| n.attrs.remove(InstrAttrs::LOOP_INV));

        // Put the function back.
        *ctx.module.borrow_mut().func_info_mut(fid) = func;

        if changed {
            analysis.on_node_changed();
        }

        PassResult {
            changed,
            errors: vec![],
        }
    }
}

// =============================================================================
// MARK: Preheader
// =============================================================================

/// Return the preheader block for `header` in `loop_blocks`, creating one if
/// necessary.
fn ensure_preheader(
    func: &mut HirFunc,
    header: BlockId,
    loop_blocks: &AHashSet<BlockId>,
) -> BlockId {
    // Collect outside predecessors — preds of header that are NOT in the loop.
    let outside_preds: Vec<BlockId> = func
        .block(header)
        .preds
        .iter()
        .filter(|p| !loop_blocks.contains(p))
        .copied()
        .collect();

    // If there is exactly one outside predecessor and it jumps only to header,
    // it already is the preheader.
    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        let succs = &func.block(p).succs;
        if succs.len() == 1 && succs[0] == header {
            return p;
        }
    }

    // Insert a new preheader block.
    let preheader = func.push_block();

    // Redirect all outside edges: replace `header` with `preheader` in each
    // outside predecessor's terminator and successor list.
    for p in &outside_preds {
        redirect_terminator(func, *p, header, preheader);
        for s in &mut func.block_mut(*p).succs {
            if *s == header {
                *s = preheader
            }
        }
    }

    // Update header's predecessor list.
    func.block_mut(header)
        .preds
        .retain(|p| !outside_preds.contains(p));
    func.block_mut(header).preds.push(preheader);

    // Set preheader's preds/succs.
    func.block_mut(preheader).preds = outside_preds.clone();
    func.block_mut(preheader).succs = vec![header];

    // Emit Jump -> header as the preheader's terminator.
    func.emit(
        preheader,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    // Fix header phis: inputs from outside preds now come from preheader.
    let header_insts: Vec<HirId> = func.block(header).insts.clone();

    for nid in header_insts {
        if let HirOp::Phi = func.node(nid).op {
            if let Some(preds) = func.phi_preds_mut(nid) {
                for p in preds.iter_mut() {
                    if outside_preds.contains(p) {
                        *p = preheader;
                    }
                }

                // Merge multiple outside inputs into one (they all come via
                // preheader now). Keep only the first; duplicates are removed.
                dedup_phi_preds(func, nid, preheader);
            }
        }
    }

    preheader
}

/// Remove duplicate phi entries for `pred` in `phi`, keeping only the first.
fn dedup_phi_preds(func: &mut HirFunc, phi: HirId, pred: BlockId) {
    let Some(preds) = func.phi_preds_of(phi) else {
        return;
    };
    let mut seen = false;

    let keep: Vec<usize> = preds
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            if **p == pred {
                if seen {
                    return false;
                }
                seen = true;
            }
            true
        })
        .map(|(i, _)| i)
        .collect();

    let new_inputs: Vec<HirId> = keep.iter().map(|&i| func.node(phi).inputs[i]).collect();
    let new_preds: Vec<BlockId> = keep
        .iter()
        .map(|&i| func.phi_preds_of(phi).unwrap()[i])
        .collect();
    func.node_mut(phi).inputs = new_inputs.into();
    if let Some(p) = func.phi_preds_mut(phi) {
        *p = new_preds.into();
    }
}

// =============================================================================
// MARK: Invariant collection
// =============================================================================

/// Walk every block in the loop, marking instructions as LOOP_INV when they
/// qualify.  Returns the set of invariant HirIds.
///
/// Multiple passes until stable — a newly-invariant instruction may unlock
/// further invariant instructions that depend on it.
fn collect_invariants(
    func: &mut HirFunc,
    loop_blocks: &AHashSet<BlockId>,
    alias: &HirAliasInfo,
    ctx: &PassContext,
) -> AHashSet<HirId> {
    // Collect all stores in the loop for alias checking.
    let loop_stores: Vec<HirId> = loop_blocks
        .iter()
        .flat_map(|&bid| func.block(bid).insts.iter().copied())
        .filter(|&nid| matches!(func.node(nid).op, HirOp::Store))
        .collect();

    let mut invariants: AHashSet<HirId> = AHashSet::new();
    let mut changed = true;

    while changed {
        changed = false;

        for &bid in loop_blocks {
            let insts: Vec<HirId> = func.block(bid).insts.clone();

            for nid in insts {
                if invariants.contains(&nid) {
                    continue;
                }

                if !is_hoist_safe(func, nid, &loop_stores, alias, ctx) {
                    continue;
                }

                if operands_invariant(func, nid, loop_blocks, &invariants) {
                    func.node_mut(nid).attrs.insert(InstrAttrs::LOOP_INV);
                    invariants.insert(nid);
                    changed = true;
                }
            }
        }
    }
    invariants
}

/// True if `nid` is safe to hoist (no side effects, speculatable).
fn is_hoist_safe(
    func: &HirFunc,
    nid: HirId,
    loop_stores: &[HirId],
    alias: &HirAliasInfo,
    ctx: &PassContext,
) -> bool {
    match &func.node(nid).op {
        // Always safe — pure, no memory, no traps under normal semantics.
        HirOp::BinOp(_)
        | HirOp::UnaryOp(_)
        | HirOp::Cmp(_)
        | HirOp::Cast(_)
        | HirOp::GetElemPtr
        | HirOp::Const(_)
        | HirOp::FuncAddr(_)
        | HirOp::DataAddr(_)
        | HirOp::StaticAddr(_) => true,

        // Load: safe only when NO_TRAP is set (cannot fault) AND no aliasing
        // store exists in the loop body.
        HirOp::Load => {
            let attrs = func.node(nid).attrs;
            if !attrs.contains(InstrAttrs::NO_TRAP) {
                return false;
            }
            let ptr = func.node(nid).inputs[0];
            loop_stores.iter().all(|&st| {
                let st_ptr = func.node(st).inputs[0];
                alias.store_does_not_affect_load(st_ptr, ptr)
            })
        }

        // Pure call: safe to hoist — result depends only on args.
        HirOp::Call {
            target: crate::jit::hir::CallTarget::Direct(callee),
            ..
        } => ctx
            .module
            .borrow()
            .func_info(*callee)
            .attrs
            .contains(FuncAttrs::PURE),
        _ => false,
    }
}

/// True if every input of `nid` is either:
///   • Defined outside the loop (its defining block is not in loop_blocks), OR
///   • Already marked LOOP_INV.
fn operands_invariant(
    func: &HirFunc,
    nid: HirId,
    loop_blocks: &AHashSet<BlockId>,
    invariants: &AHashSet<HirId>,
) -> bool {
    func.node(nid).inputs.iter().all(|&inp| {
        // Defined outside the loop?
        let def_block = func.block_of(inp);
        let outside = def_block.map_or(true, |b| !loop_blocks.contains(&b));
        outside || invariants.contains(&inp)
    })
}

// =============================================================================
// MARK: Topological sort of invariants
// =============================================================================

/// Return `invariants` in topological order (operands before users) so that
/// hoisting preserves def-before-use within the preheader.
fn topo_sort(
    func: &HirFunc,
    invariants: &AHashSet<HirId>,
    _loop_blocks: &AHashSet<BlockId>,
) -> Vec<HirId> {
    let mut visited: AHashSet<HirId> = AHashSet::new();
    let mut result: Vec<HirId> = Vec::with_capacity(invariants.len());

    for &nid in invariants {
        topo_visit(func, nid, invariants, &mut visited, &mut result);
    }

    result
}

fn topo_visit(
    func: &HirFunc,
    nid: HirId,
    invariants: &AHashSet<HirId>,
    visited: &mut AHashSet<HirId>,
    result: &mut Vec<HirId>,
) {
    if !visited.insert(nid) {
        return;
    }

    // Visit invariant operands first.
    for &inp in &func.node(nid).inputs.clone() {
        if invariants.contains(&inp) {
            topo_visit(func, inp, invariants, visited, result);
        }
    }

    result.push(nid);
}

// =============================================================================
// MARK: Hoisting
// =============================================================================

/// Move `nid` from its current block into `preheader`, placing it immediately
/// before the preheader's terminator.
fn hoist(func: &mut HirFunc, nid: HirId, preheader: BlockId) {
    let Some(src) = func.block_of(nid) else {
        return;
    };

    func.block_mut(src).insts.retain(|&id| id != nid);
    func.insert_before_terminator(preheader, nid);
}

// =============================================================================
// MARK: Redirect terminator
// =============================================================================

fn redirect_terminator(func: &mut HirFunc, block: BlockId, from: BlockId, to: BlockId) {
    let insts: Vec<HirId> = func.block(block).insts.clone();
    for nid in insts {
        match &mut func.node_mut(nid).op {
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
            HirOp::Switch { default, arms, .. } => {
                if *default == from {
                    *default = to;
                }
                for (_, t) in arms.iter_mut() {
                    if *t == from {
                        *t = to;
                    }
                }
            }
            _ => {}
        }
    }
}
