use std::sync::Arc;

use ahash::AHashSet;
use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, RegionId},
        module::Module,
    },
    op_flags::OpFlags,
    pass::{
        analysis::{Analysis, AnalysisManager},
        diagnostic::PassDiagnostics,
        pass::PassResult,
    },
    rewrite::{ChangeSet, Rewriter},
};

/// Services and mutable state available during one pass invocation.
///
/// Analysis synchronization lives here rather than in individual passes. Any
/// analysis requested after an editor mutation sees the updated IR, and an
/// incrementally maintained result must be installed explicitly.
///
/// Services are borrowed, not owned: a pass that never emits a diagnostic never
/// touches the `Arc` refcounts. Invalidation bookkeeping is likewise pay-per-use
/// — the target's `affected` scope is only walked once an analysis is actually
/// in play, so pure transforms and verifiers skip it entirely.
pub struct PassSession<'module> {
    context: &'module Context,
    rewriter: Rewriter<'module>,
    analyses: &'module mut AnalysisManager,
    consumer: &'module Arc<dyn Consumer>,
    diagnostic_codes: &'module Arc<DiagnosticCodeRegistry>,
    target: OpId,
    affected: Option<AHashSet<OpId>>,
    synced_events: usize,
}

impl<'module> PassSession<'module> {
    pub(crate) fn new(
        context: &'module Context,
        module: &'module mut Module,
        analyses: &'module mut AnalysisManager,
        consumer: &'module Arc<dyn Consumer>,
        diagnostic_codes: &'module Arc<DiagnosticCodeRegistry>,
        target: OpId,
    ) -> Self {
        // Analyses left over from a previous pass must be invalidated by this
        // pass's edits even if it never queries an analysis itself, so capture
        // the erase safety-net scope up front while the target is still live.
        let affected = (!analyses.is_empty()).then(|| capture_affected(module, target));
        Self {
            context,
            rewriter: Rewriter::new(module),
            analyses,
            consumer,
            diagnostic_codes,
            target,
            affected,
            synced_events: 0,
        }
    }

    pub fn module(&self) -> &Module {
        self.rewriter.module()
    }

    pub fn ctx(&self) -> &Context {
        self.context
    }

    pub fn diagnostic(&self) -> PassDiagnostics<'_> {
        PassDiagnostics::new(
            self.ctx(),
            self.module(),
            self.consumer.clone(),
            self.diagnostic_codes.clone(),
        )
    }

    pub fn rewriter(&mut self) -> &mut Rewriter<'module> {
        &mut self.rewriter
    }

    pub fn analysis<A: Analysis>(&mut self, target: OpId) -> PassResult<Arc<A>> {
        self.ensure_affected();
        self.synchronize_analyses();
        self.analyses.get::<A>(self.rewriter.module(), target)
    }

    pub fn replace_analysis<A: Analysis>(&mut self, target: OpId, value: A) -> Arc<A> {
        self.ensure_affected();
        self.synchronize_analyses();
        self.analyses.replace(target, value)
    }

    pub(crate) fn finish(&mut self) {
        self.synchronize_analyses();
    }

    pub(crate) fn changes(&self) -> ChangeSet {
        self.rewriter.mutation_summary().changes()
    }

    /// Capture the target's invalidation scope while its ops are still live.
    ///
    /// Idempotent: only the first call does the walk. Deferring to the first
    /// analysis interaction keeps passes that never touch analyses free of this
    /// cost, while still capturing before any later erase makes the target
    /// subtree unwalkable.
    fn ensure_affected(&mut self) {
        if self.affected.is_none() {
            self.affected = Some(capture_affected(self.rewriter.module(), self.target));
        }
    }

    /// Replay the edits recorded since the last sync and drop the analyses they
    /// invalidated. Only the delta of changes is applied, so an incrementally
    /// maintained result installed between two unrelated edits survives.
    fn synchronize_analyses(&mut self) {
        // No cached analyses means nothing can be stale: skip the scope walk
        // entirely and only advance the cursor. This is the hot path for pure
        // transform and verification passes.
        if self.analyses.is_empty() {
            self.synced_events = self.rewriter.mutation_summary().event_count();
            return;
        }

        let (events, global, cursor) = {
            let summary = self.rewriter.mutation_summary();
            let cursor = summary.event_count();
            if cursor == self.synced_events {
                return;
            }
            (
                summary.events_from(self.synced_events).to_vec(),
                summary.is_global(),
                cursor,
            )
        };

        let delta = events
            .iter()
            .fold(ChangeSet::empty(), |acc, event| acc | event.changes);
        if delta.is_empty() {
            self.synced_events = cursor;
            return;
        }

        if global {
            self.analyses.invalidate(delta, None);
            self.synced_events = cursor;
            return;
        }

        // The pre-pass `affected` scope is the safety-net for erased ops, whose
        // scope can no longer be walked from the (now dead) event target.
        self.ensure_affected();
        let base = self.affected.clone().unwrap_or_default();
        let mut affected = base.clone();
        let module = self.rewriter.module();

        // A pass is expected to edit only within its target's subtree (or reach
        // for `module_mut` and take the global hit). A live op outside the
        // subtree is still handled precisely by walking it, but an op *erased*
        // outside the captured scope can no longer be walked — its stale
        // ancestor analyses would survive. Fall back to global invalidation for
        // this delta so correctness never depends on pass discipline.
        let mut escaped = false;
        for event in &events {
            if let Some(op) = event.op {
                if module.ops.contains(op) {
                    add_invalidation_scope(module, op, event.changes, &mut affected);
                } else if !base.contains(&op) {
                    escaped = true;
                }
            }
            if let Some(region) = event.region
                && module.regions.contains(region)
            {
                add_region_scope(module, region, &mut affected);
            }
        }

        debug_assert!(
            !escaped,
            "pass erased an op outside its target scope; use rewriter.module_mut() \
             for whole-module edits so analyses invalidate correctly"
        );

        if escaped {
            self.analyses.invalidate(delta, None);
        } else {
            self.analyses.invalidate(delta, Some(&affected));
        }
        self.synced_events = cursor;
    }
}

/// The subtree below `target` plus its ancestor chain. Analyses attached below
/// the target may depend on its structure; analyses on ancestors may summarize
/// it. Sibling subtrees are deliberately excluded.
fn capture_affected(module: &Module, target: OpId) -> AHashSet<OpId> {
    let mut affected = AHashSet::new();
    if module.ops.contains(target) {
        add_subtree(module, target, &mut affected);
        add_ancestors(module, target, &mut affected);
    }
    affected
}

fn add_invalidation_scope(
    module: &Module,
    op: OpId,
    changes: ChangeSet,
    affected: &mut AHashSet<OpId>,
) {
    let region_wide = ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA;
    if changes.intersects(region_wide) {
        if let Some(region) = parent_region(module, op) {
            add_region_scope(module, region, affected);
        } else {
            add_subtree(module, op, affected);
            add_ancestors(module, op, affected);
        }
    } else {
        add_subtree(module, op, affected);
        add_ancestors(module, op, affected);
    }

    if changes.contains(ChangeSet::SYMBOLS) {
        if let Some(symbol_table) = nearest_symbol_table(module, op) {
            add_subtree(module, symbol_table, affected);
            add_ancestors(module, symbol_table, affected);
        }
    }
}

fn add_region_scope(module: &Module, region: RegionId, affected: &mut AHashSet<OpId>) {
    let region = module.region(region);
    for &block in &region.blocks {
        for op in module.block_ops(block) {
            add_subtree(module, op, affected);
        }
    }
    affected.insert(region.parent);
    add_ancestors(module, region.parent, affected);
}

fn add_subtree(module: &Module, op: OpId, affected: &mut AHashSet<OpId>) {
    if !affected.insert(op) {
        return;
    }
    for &region in &module.op(op).regions {
        for &block in &module.region(region).blocks {
            for child in module.block_ops(block) {
                add_subtree(module, child, affected);
            }
        }
    }
}

fn add_ancestors(module: &Module, root: OpId, affected: &mut AHashSet<OpId>) {
    let mut current = root;
    loop {
        let block = module.op(current).parent;
        let Some(block) = module.blocks.get(block) else {
            break;
        };
        let region = module.region(block.parent);
        current = region.parent;
        affected.insert(current);
    }
}

fn parent_region(module: &Module, op: OpId) -> Option<RegionId> {
    let block = module.blocks.get(module.op(op).parent)?;
    Some(block.parent)
}

fn nearest_symbol_table(module: &Module, root: OpId) -> Option<OpId> {
    let mut current = root;
    loop {
        if module.op(current).flags.contains(OpFlags::SYMBOL_TABLE) {
            return Some(current);
        }
        let region = parent_region(module, current)?;
        current = module.region(region).parent;
    }
}
