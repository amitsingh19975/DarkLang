// =============================================================================
// MARK: PurityAnalysisPass — identify pure and readonly functions
//
// A ModulePass that runs bottom-up on the call graph, setting FuncAttrs::PURE
// and FuncAttrs::READONLY on every function that qualifies.
//
// Definitions
// ───────────
//   PURE     — result depends only on argument *values* (not on memory they
//               point to).  No reads or writes to external state.
//               Two calls with identical arguments always return identical results.
//               Safe for: GVN CSE, LICM hoisting, constant folding at call sites.
//
//   READONLY — may read through pointer arguments or globals but never writes.
//               Safe for: LICM hoisting when the loop body has no aliasing stores.
//               Not safe for: GVN CSE across stores to aliasing memory.
//
//   PURE implies READONLY.
//
// Side-effecting operations that make a function NOT pure/readonly
// ───────────────────────────────────────────────────────────────
//   Writes (disqualifies both PURE and READONLY):
//     Store, AtomicStore, AtomicRMW, AtomicCmpXchg, Fence
//     MemZero, MemCopy, MemSet, MemMove
//     Alloc { Heap | HeapZeroed | Realloc }, HeapFree
//     ThreadSpawn, ThreadDetach, TlsSet
//     CoroYield, CoroCreate, CoroResume, CoroDestroy
//     CallFfi, CallIndirect, MakeCallback (unknown callee)
//     Direct call to a function that is not at least READONLY
//
//   External reads (disqualifies PURE but not READONLY):
//     Load through a Param pointer, StaticAddr, DataAddr, or unknown origin
//     Direct call to a READONLY (not PURE) function
//     AtomicLoad (reads shared memory — could observe another thread's write)
//
//   AllocStack is allowed (frame-local, invisible to callers).
//   Load from a locally-allocated pointer is allowed for PURE
//     (the allocation is not observable externally).
//
// Algorithm
// ─────────
//   1. Build the call graph.
//   2. Topological sort bottom-up (leaves first, i.e. functions that call
//      nothing are processed before their callers).
//      Cycles are broken conservatively — cyclic SCCs are marked impure.
//   3. For each function in order: scan all instructions, apply the rules above.
//      Callee attrs are already known because we process bottom-up.
// =============================================================================

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::jit::{
    func_id::FuncId,
    hir::{AllocHint, AtomicOp, CallTarget, FuncAttrs, HirFunc, HirId, HirModule, HirOp},
};

use super::pass::{ModulePass, PassContext, PassResult};

pub struct PurityAnalysisPass;

impl ModulePass for PurityAnalysisPass {
    fn name(&self) -> &'static str {
        "purity-analysis"
    }

    fn run(&mut self, hir: &mut HirModule, _ctx: &PassContext) -> PassResult {
        let order = bottom_up_order(hir);
        let mut changed = false;

        for fid in order.into_iter().rev() {
            let new_attrs = analyse(hir, fid);
            let info = hir.func_info_mut(fid);
            let old = info.attrs & (FuncAttrs::PURE | FuncAttrs::READONLY);

            if old != new_attrs {
                info.attrs.remove(FuncAttrs::PURE | FuncAttrs::READONLY);
                info.attrs.insert(new_attrs);
                changed = true;
            }
        }
        PassResult {
            changed,
            errors: vec![],
        }
    }
}

// =============================================================================
// MARK: Per-function analysis
// =============================================================================

fn analyse(hir: &HirModule, fid: FuncId) -> FuncAttrs {
    let func = hir.func_info(fid);
    let mut writes = false;
    let mut reads_extern = false;

    for (_, node) in func.all_used_nodes() {
        match &node.op {
            // ── Unconditional writes ──────────────────────────────────────────
            HirOp::Store | HirOp::MemZero | HirOp::MemCopy | HirOp::MemSet | HirOp::MemMove => {
                writes = true;
            }

            HirOp::Atomic(op) => match op {
                AtomicOp::Load { .. } => reads_extern = true,
                AtomicOp::Store { .. }
                | AtomicOp::Add { .. }
                | AtomicOp::Sub { .. }
                | AtomicOp::And { .. }
                | AtomicOp::Or { .. }
                | AtomicOp::Xor { .. }
                | AtomicOp::Swap { .. }
                | AtomicOp::Cas { .. } => writes = true,
            },
            // Heap alloc/free have observable effects (malloc bookkeeping).
            HirOp::Alloc { hint } => match hint {
                AllocHint::Heap | AllocHint::HeapZeroed | AllocHint::Realloc => writes = true,
                // AllocStack is fine — frame-local.
                AllocHint::Stack | AllocHint::Unknown => {}
            },
            HirOp::Free => {
                writes = true;
            }
            HirOp::Fence(_) => {
                writes = true;
            }
            // Matrix tile ops that mutate tile or memory.
            HirOp::MatTileAlloc { .. }  // observable allocation
            | HirOp::MatTileFree        // observable free
            | HirOp::MatTileZero        // zeroes tile contents
            | HirOp::MatTileStore       // writes tile → memory
            | HirOp::MatSetSlice        // writes into tile
            | HirOp::ZaOuterProduct { .. } // accumulates into tile
            | HirOp::StreamingFence { .. } // mode change — conservative
            => { writes = true; }

            // ── External reads ────────────────────────────────────────────────

            // MatTileLoad reads from a pointer — external read.
            // MatGetSlice reads from a tile (which may have been loaded from
            // external memory) — conservative: external read.
            HirOp::MatTileLoad
            | HirOp::MatGetSlice => { reads_extern = true; }

            // Load through a pointer — pure only if ptr is local.
            HirOp::Load => {
                let ptr = node.inputs[0];
                if is_external_ptr(&func, ptr) {
                    reads_extern = true;
                }
            }

            HirOp::Call { target, .. } => match target {
                CallTarget::Indirect(_) | CallTarget::Ffi { .. } => {
                    writes = true;
                    reads_extern = true;
                }
                CallTarget::Direct(callee) => {
                    if *callee != fid { // skip self-recursion
                        if let Some(f) = hir.funcs.get(callee.value() as usize) {
                            let callee_attrs = f.attrs;
                            if !callee_attrs.contains(FuncAttrs::READONLY) {
                                writes = true;
                            }
                            if !callee_attrs.contains(FuncAttrs::PURE) {
                                reads_extern = true;
                            }
                        } else {
                            writes = true;
                            reads_extern = true;
                        }
                    }
                }
            },
            // ── Pure: no action needed ────────────────────────────────────────
            // Param, Const, FuncAddr, ExternAddr, DataAddr, StaticAddr,
            // BinOp, UnaryOp, Fma, OverflowOp, UAddCarry, USubBorrow,
            // Cmp, Cast, IsNull, Phi, AllocStack, GetElemPtr,
            // BoundsCheck, Guard, GuardNonNull,
            // ExtractLane, InsertLane, Splat, Shuffle, Select,
            // ReduceAdd/Mul/And/Or/Xor/Min/Max, AllTrue, AnyTrue,
            // Jump, Branch, Switch, Ret, Trap — no side effects.
            _ => {}
        }
        if writes {
            break;
        }
    }

    let mut attrs = FuncAttrs::empty();
    if !writes && !reads_extern {
        attrs.insert(FuncAttrs::PURE);
    }
    if !writes {
        attrs.insert(FuncAttrs::READONLY);
    }
    attrs
}

// =============================================================================
// MARK: External pointer detection
//
// A pointer is "external" (visible outside the current activation) when it
// ultimately derives from a Param, StaticAddr, DataAddr, or a Load result
// (memory content from outside).  A locally allocated pointer (AllocStack /
// fresh Alloc { Stack }) is NOT external.
// =============================================================================

fn is_external_ptr(func: &HirFunc, ptr: HirId) -> bool {
    is_external_ptr_inner(func, ptr, &mut AHashSet::new())
}

fn is_external_ptr_inner(func: &HirFunc, ptr: HirId, visited: &mut AHashSet<HirId>) -> bool {
    if !visited.insert(ptr) {
        return true;
    } // cycle → conservative

    match &func.node(ptr).op {
        HirOp::Param(_) | HirOp::StaticAddr(_) => true,

        HirOp::ExternAddr(_) | HirOp::FuncAddr(_) => false,
        HirOp::DataAddr(_) => false,

        // Load result — value came from memory, treat as external.
        HirOp::Load => true,

        // GEP / casts: follow the base pointer.
        HirOp::GetElemPtr => func
            .node(ptr)
            .inputs
            .first()
            .map_or(true, |&base| is_external_ptr_inner(func, base, visited)),
        HirOp::Cast(_) => {
            // inputs[1] is the value (inputs[0] is the src TypeId node).
            func.node(ptr)
                .inputs
                .get(1)
                .or_else(|| func.node(ptr).inputs.first())
                .map_or(true, |&base| is_external_ptr_inner(func, base, visited))
        }

        // Phi — external if any input is external.
        HirOp::Phi => func
            .node(ptr)
            .inputs
            .iter()
            .any(|&inp| is_external_ptr_inner(func, inp, visited)),

        // Select — external if either branch is external.
        HirOp::Select => {
            // inputs = [cond, a, b]
            func.node(ptr)
                .inputs
                .iter()
                .skip(1)
                .any(|&inp| is_external_ptr_inner(func, inp, visited))
        }

        // Local allocation — not external.
        HirOp::Alloc {
            hint: AllocHint::Stack,
        } => false,

        // Call result — treat as external (unknown origin).
        HirOp::Call { .. } => true,

        // Conservative default.
        _ => true,
    }
}

// =============================================================================
// MARK: Bottom-up call graph order (Kahn's algorithm)
// =============================================================================

fn bottom_up_order(hir: &HirModule) -> Vec<FuncId> {
    // Build: for each function, the set of functions it directly calls.
    let mut callees: AHashMap<FuncId, AHashSet<FuncId>> = AHashMap::new();

    for i in 0..hir.funcs.len() {
        let fid = FuncId::new(i as i32);

        let entry = callees.entry(fid).or_default();

        for (_, node) in hir.funcs[i].all_used_nodes() {
            if let HirOp::Call {
                target: CallTarget::Direct(callee),
                ..
            } = &node.op
            {
                if *callee != fid {
                    // skip self-recursion
                    entry.insert(*callee);
                }
            }
        }
    }

    // For bottom-up order we want to process callees before callers.
    // Build caller_count[f] = number of distinct callers of f.
    let mut caller_count: AHashMap<FuncId, usize> = AHashMap::new();
    for i in 0..hir.funcs.len() {
        let fid = FuncId::new(i as i32);
        caller_count.entry(fid).or_insert(0);
    }

    for (_, callees_set) in &callees {
        for &callee in callees_set {
            *caller_count.entry(callee).or_insert(0) += 1;
        }
    }

    // Kahn's: start with functions that have no callers (leaf functions).
    let mut queue: std::collections::VecDeque<FuncId> = caller_count
        .iter()
        .filter(|(_, c)| **c == 0)
        .map(|(&f, _)| f)
        .collect();

    let mut order = Vec::with_capacity(hir.funcs.len());
    let mut processed: AHashSet<FuncId> = AHashSet::new();

    while let Some(fid) = queue.pop_front() {
        if processed.contains(&fid) {
            continue;
        }
        processed.insert(fid);
        order.push(fid);

        // Decrement caller count of everything this function calls.
        for &callee in callees.get(&fid).into_iter().flatten() {
            let cnt = caller_count.get_mut(&callee).unwrap();
            if *cnt > 0 {
                *cnt -= 1;
            }
            if *cnt == 0 && !processed.contains(&callee) {
                queue.push_back(callee);
            }
        }
    }

    // Any remaining functions are in cycles — append them last.
    // They will be conservatively marked impure (no pure cycle can exist
    // since a recursive call to an unanalysed function is treated as impure).
    for i in 0..hir.funcs.len() {
        let fid = FuncId::new(i as i32);
        if !processed.contains(&fid) {
            order.push(fid);
        }
    }

    order
}
