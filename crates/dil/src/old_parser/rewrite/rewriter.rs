//! The `Rewriter` — the one handle through which patterns and drivers mutate the
//! IR. It wraps `&mut IrModule` and keeps the side structures coherent as the IR
//! changes:
//!
//!   * the use-def map (`UseDefInfo`) is patched in place on every operand edit;
//!   * a worklist records ops whose neighbourhood changed, for the driver to
//!     re-examine (fixpoint);
//!   * CFG-structural edits mark their region dirty, so dominance can be dropped.
//!
//! Patterns get an `OpId`, never a borrowed `&Op` held across a mutation — that
//! discipline falls out of `&mut self` and is the id-based answer to MLIR's raw
//! `Operation*` freedom. Read what you need into locals first, then mutate.

use ahash::AHashSet;
use std::collections::VecDeque;

use crate::old_parser::ir::{
    block::Op,
    ids::{BlockId, OpId, RegionId, ValueId},
    module::IrModule,
    operand::IrOperand,
    value::ValueDef,
};
use crate::old_parser::op::OpFlags;
use crate::old_parser::pass::use_def::{UseDefInfo, for_each_ssa_use, for_each_ssa_use_mut};

/// Gather every op / region / block / value id under `op` (inclusive).
fn collect_subtree(
    module: &IrModule,
    op: OpId,
    ops: &mut Vec<OpId>,
    regions: &mut Vec<RegionId>,
    blocks: &mut Vec<BlockId>,
    values: &mut Vec<ValueId>,
) {
    ops.push(op);
    for &r in &module.op(op).results {
        values.push(r);
    }
    let region_ids: Vec<RegionId> = module.op(op).regions.clone();
    for r in region_ids {
        regions.push(r);
        let block_ids: Vec<BlockId> = module.region(r).blocks.clone();
        for b in block_ids {
            blocks.push(b);
            for &a in &module.block(b).args {
                values.push(a);
            }
            let child_ops: Vec<OpId> = module.block_ops(b).collect();
            for child in child_ops {
                collect_subtree(module, child, ops, regions, blocks, values);
            }
        }
    }
}

/// Dedup worklist of ops awaiting (re)examination. Generational `OpId`s make
/// stale entries safe — pop, then skip if the op was erased.
#[derive(Default)]
struct Worklist {
    queue: VecDeque<OpId>,
    queued: AHashSet<OpId>,
}

impl Worklist {
    fn push(&mut self, op: OpId) {
        if self.queued.insert(op) {
            self.queue.push_back(op);
        }
    }

    fn pop(&mut self) -> Option<OpId> {
        let op = self.queue.pop_front()?;
        self.queued.remove(&op);
        Some(op)
    }
}

pub struct Rewriter<'m> {
    module: &'m mut IrModule,
    /// Live use-def map, patched as operands change.
    uses: UseDefInfo,
    worklist: Worklist,
    /// Regions whose CFG changed — dominance must be invalidated for these.
    dirty_regions: AHashSet<RegionId>,
    /// Count of ops erased this session (diagnostics / driver bookkeeping).
    erased: usize,
}

impl<'m> Rewriter<'m> {
    /// Build a rewriter over `module`, computing a fresh use-def map.
    pub fn new(module: &'m mut IrModule) -> Self {
        let uses = UseDefInfo::build(module);
        Self {
            module,
            uses,
            worklist: Worklist::default(),
            dirty_regions: AHashSet::new(),
            erased: 0,
        }
    }

    // ── Reads ───────────────────────────────────────────────────────────────

    pub fn module(&self) -> &IrModule {
        self.module
    }

    pub fn op(&self, id: OpId) -> &Op {
        self.module.op(id)
    }

    pub fn uses(&self) -> &UseDefInfo {
        &self.uses
    }

    /// Is `id` still live (not erased)?
    pub fn is_live(&self, id: OpId) -> bool {
        self.module.ops.contains(id)
    }

    /// DCE predicate — no side effects and no live results.
    pub fn is_trivially_dead(&self, id: OpId) -> bool {
        self.uses.is_trivially_dead(self.module, id)
    }

    pub fn erased_count(&self) -> usize {
        self.erased
    }

    /// Regions whose dominance the caller should invalidate after the session.
    pub fn dirty_regions(&self) -> impl Iterator<Item = RegionId> + '_ {
        self.dirty_regions.iter().copied()
    }

    // ── Worklist ──────────────────────────────────────────────────────────────

    /// Enqueue every op in the module (driver seeding).
    pub fn enqueue_all(&mut self) {
        for id in self.module.ops.iter().map(|(id, _)| id) {
            self.worklist.push(id);
        }
    }

    /// Re-examine `op` later.
    pub fn enqueue(&mut self, op: OpId) {
        self.worklist.push(op);
    }

    /// Pop the next op to examine (already-erased ids are skipped by the caller
    /// via `is_live`).
    pub fn next(&mut self) -> Option<OpId> {
        self.worklist.pop()
    }

    // ── Mutations ─────────────────────────────────────────────────────────────

    /// Point every use of `old` at `new`. Rewrites each user op's operand tree
    /// and moves the use entries; users are re-enqueued.
    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) {
        if old == new {
            return;
        }
        for &op in self.uses.users(old) {
            for operand in &mut self.module.op_mut(op).operands {
                for_each_ssa_use_mut(operand, &mut |v| {
                    if *v == old {
                        *v = new;
                    }
                });
            }
            self.worklist.push(op);
        }
        self.uses.merge_uses(old, new);
    }

    /// Replace `old`'s results with `new_results` (RAUW each), then erase `old`.
    /// `new_results` must match `old`'s result arity.
    pub fn replace_op(&mut self, old: OpId, new_results: &[ValueId]) {
        let results: Vec<ValueId> = self.module.op(old).results.clone();
        assert_eq!(
            results.len(),
            new_results.len(),
            "replace_op: result arity mismatch"
        );
        for (&o, &n) in results.iter().zip(new_results) {
            self.replace_all_uses(o, n);
        }
        self.erase_op(old);
    }

    /// Erase `op`: unlink from its block, drop its operand uses (re-enqueuing the
    /// defs that lost a user — they may now be dead), and free the arena slot.
    /// Stale `OpId`s left elsewhere resolve to `None` via the generation check.
    pub fn erase_op(&mut self, op: OpId) {
        if !self.module.ops.contains(op) {
            return;
        }
        // Mark the enclosing region dirty for dominance invalidation.
        let block = self.module.op(op).parent;
        if block.is_valid() {
            let region = self.module.block(block).parent;
            self.dirty_regions.insert(region);
        }

        // Gather the SSA values this op referenced, then drop those uses and
        // revisit each value's defining op (its user count just dropped).
        let mut used: Vec<ValueId> = Vec::new();
        for operand in &self.module.op(op).operands {
            for_each_ssa_use(operand, &mut |v| used.push(v));
        }
        for v in used {
            self.uses.remove_use(v, op);
            // `v` may already be gone (a sibling op in the same erase batch freed
            // it) — look up defensively rather than deref a stale slot.
            if let Some(val) = self.module.values.get(v) {
                if let ValueDef::OpResult { op: def, .. } = val.def {
                    self.worklist.push(def);
                }
            }
        }

        // Free the op's result values too — the op is gone, so its results are
        // unreachable (DCE: unused; replace_op: already RAUW'd). Leaving them
        // would dangle `ValueDef::OpResult` at the freed op, which anything
        // walking values would deref into the stale slot.
        let results: Vec<ValueId> = self.module.op(op).results.clone();
        for r in results {
            self.module.values.remove(r);
        }

        self.module.unlink_op(op);
        self.module.ops.remove(op);
        self.erased += 1;
    }

    /// Erase `root` and its entire region subtree (regions → blocks → ops →
    /// values). Each op goes through `erase_op` so the use-map stays coherent
    /// (external values lose their dead-branch users, their defs re-enqueued);
    /// then the orphaned blocks/regions/result+arg values are freed. Use to
    /// remove a structured op (e.g. a folded `scf.if`) along with its branches.
    pub fn erase_op_recursive(&mut self, root: OpId) {
        if !self.module.ops.contains(root) {
            return;
        }
        let mut ops = Vec::new();
        let mut regions = Vec::new();
        let mut blocks = Vec::new();
        let mut values = Vec::new();
        collect_subtree(
            self.module,
            root,
            &mut ops,
            &mut regions,
            &mut blocks,
            &mut values,
        );

        for op in ops {
            if self.module.ops.contains(op) {
                self.erase_op(op);
            }
        }
        for v in values {
            self.module.values.remove(v);
        }
        for b in blocks {
            self.module.blocks.remove(b);
        }
        for r in regions {
            self.module.regions.remove(r);
        }
    }

    /// Inline a single-entry-block region's body immediately before `anchor`
    /// (which must live in the parent block). Moves the region's non-terminator
    /// ops, in order, to just before `anchor`; erases the terminator and returns
    /// its SSA operands — the region's yielded values — for the caller to RAUW
    /// onto the structured op's results.
    ///
    /// `None` if the region isn't a single block (multi-block inlining — needed
    /// by scf→cf — splits `anchor`'s block and threads blocks; not yet built).
    /// Moving an op preserves its operands/results, so the use-map stays valid;
    /// only the erased terminator is patched.
    pub fn inline_region_before(&mut self, region: RegionId, anchor: OpId) -> Option<Vec<ValueId>> {
        let blocks = &self.module.region(region).blocks;
        if blocks.len() != 1 {
            return None;
        }
        let block = blocks[0];
        let ops: Vec<OpId> = self.module.block_ops(block).collect();

        let mut yielded = Vec::new();
        for op in ops {
            if self.module.op(op).flags.contains(OpFlags::IS_TERMINATOR) {
                // Capture the yielded values, then drop the terminator.
                {
                    let term = self.module.op(op);
                    for operand in &term.operands {
                        for_each_ssa_use(operand, &mut |v| yielded.push(v));
                    }
                }
                self.erase_op(op);
            } else {
                self.module.unlink_op(op);
                self.module.insert_op_before(anchor, op);
                self.worklist.push(op);
            }
        }
        Some(yielded)
    }
}
