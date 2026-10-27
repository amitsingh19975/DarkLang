//! `PassCx`: everything one pass invocation can touch.

use std::sync::Arc;

use dark_lang_adt::sync_bump::SyncBump;

use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use crate::{
    instrument::InstrumentManager,
    parser::{
        analysis::{Analysis, AnalysisManager},
        ir::{context::Context, ids::OpId, module::Module},
        pass::{
            changes::{Editor, MutationLog},
            diagnostics::{DiagCounts, PassDiagnostics},
            pass::{Effect, PassFailure, PassResult},
            use_index::UseIndex,
        },
    },
};

/// Services and mutable state for one pass on one target.
///
/// What a pass does not use costs nothing: the use index is built the first time a pass edits, the
/// analyses the first time one is asked for, the diagnostics handle (a few references) when
/// `diagnostics()` is called, and the instrumentation hooks are skipped when there are none.
pub struct PassCx<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) module: ModuleAccess<'a>,
    pub(crate) analyses: &'a mut AnalysisManager,
    pub(crate) log: &'a mut MutationLog,
    /// Built by the first edit of the run and kept current by every editor after it.
    pub(crate) uses: &'a mut Option<UseIndex>,
    pub(crate) instrument: &'a InstrumentManager,
    pub(crate) consumer: &'a Arc<dyn Consumer>,
    pub(crate) codes: &'a Arc<DiagnosticCodeRegistry>,
    pub(crate) counts: &'a DiagCounts,
    /// Memory for this run's temporaries, all given back when the pass has run.
    pub(crate) scratch: &'a SyncBump,
    /// The pass running, for statistics.
    pub(crate) pass: &'static str,
    pub(crate) effect: Effect,
    /// The op this invocation is anchored at.
    pub(crate) target: OpId,
    /// How much of the log the analysis manager has already seen.
    pub(crate) synced: usize,
}

/// Shared for read-only passes (several at once), exclusive for the others.
pub(crate) enum ModuleAccess<'a> {
    Shared(&'a Module),
    Exclusive(&'a mut Module),
}

impl ModuleAccess<'_> {
    pub(crate) fn get(&self) -> &Module {
        match self {
            ModuleAccess::Shared(m) => m,
            ModuleAccess::Exclusive(m) => m,
        }
    }
}

impl<'a> PassCx<'a> {
    /// A bump arena for what the pass needs only while it runs: lists of ids, small tables, anything
    /// `Copy` (`ArenaVec` is a growable array in it). Nothing is freed one by one: the manager takes
    /// the whole arena back, for the next pass to reuse, when this one has run, so a temporary list
    /// costs a pointer bump instead of an allocation and a free.
    pub fn scratch(&self) -> &'a SyncBump {
        self.scratch
    }

    pub fn module(&self) -> &Module {
        self.module.get()
    }

    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    /// The context with the lifetime of the run, for a pass that holds it while it edits.
    pub fn ctx_shared(&self) -> &'a Context {
        self.ctx
    }

    /// The op this pass was started on.
    pub fn target(&self) -> OpId {
        self.target
    }

    /// A handle to report through. Cheap to make; the counts of everything reported in the run are
    /// kept by the manager.
    pub fn diagnostics(&self) -> PassDiagnostics<'_> {
        PassDiagnostics::new(
            self.module.get(),
            self.ctx,
            self.consumer,
            self.codes,
            self.counts,
        )
    }

    /// The editor. A pass that declared itself `ReadOnly` gets an error (reported once, at the
    /// target) instead: that is a bug in the pass, and the pipeline stops.
    ///
    /// The analysis cache is brought up to date first, so analyses asked for after an edit describe
    /// the edited IR.
    pub fn edit(&mut self) -> Result<Editor<'_>, PassFailure> {
        if self.effect != Effect::Mutates {
            self.diagnostics().error_at(
                self.target,
                format!(
                    "pass `{}` is declared read-only but tried to edit the IR",
                    self.pass
                ),
            );
            return Err(PassFailure);
        }
        self.sync();
        let ModuleAccess::Exclusive(module) = &mut self.module else {
            unreachable!("a mutating pass is given exclusive access");
        };
        let root = module.root;
        let uses = self
            .uses
            .get_or_insert_with(|| UseIndex::build(module, root));
        Ok(Editor::new(module, self.log, uses))
    }

    /// A cached analysis of `op` (the target for most), computed on first use. Brings the cache up
    /// to date with every edit made so far in this pass before answering, so an analysis never
    /// describes IR the pass has already changed.
    pub fn analysis<A: Analysis>(&mut self, op: OpId) -> PassResult<Arc<A>> {
        self.sync();
        self.analyses
            .get::<A>(self.module.get(), self.ctx, self.instrument, op)
    }

    /// Installs an incrementally updated analysis in place of the cached one (a pass that keeps the
    /// dominator tree current while it splits blocks). The edits so far are accounted for first, so
    /// the new value is not dropped by them.
    pub fn replace_analysis<A: Analysis>(&mut self, op: OpId, value: A) -> Arc<A> {
        self.sync();
        self.analyses.replace(op, value)
    }

    /// Adds `delta` to the pass statistic `name` (shown by `StatisticsHook`). Safe from parallel
    /// targets.
    pub fn stat(&self, name: &'static str, delta: u64) {
        if !self.instrument.is_empty() {
            self.instrument.statistic(self.pass, name, delta);
        }
    }

    /// Whether the pass has logged an edit since `since` (a log length taken before it ran).
    pub(crate) fn changed_since(&self, since: usize) -> bool {
        self.log.len() > since
    }

    /// Brings the analysis cache up to date with the log: every edit since the last sync drops the
    /// results it can have changed. Idempotent.
    pub(crate) fn sync(&mut self) {
        if self.synced >= self.log.len() {
            return;
        }
        let module = self.module.get();
        for event in self.log.since(self.synced) {
            self.analyses.invalidate(module, event);
        }
        self.synced = self.log.len();
    }

    /// The same, for a pass that said what it preserved: its events are applied except to the
    /// analyses it kept, or not at all when it preserved everything.
    pub(crate) fn sync_preserving(&mut self, preserved: &crate::parser::pass::Preserved) {
        use crate::parser::pass::Preserved;
        match preserved {
            Preserved::FromLog => self.sync(),
            Preserved::All => self.synced = self.log.len(),
            Preserved::Only(keep) => {
                let module = self.module.get();
                for event in self.log.since(self.synced) {
                    self.analyses.invalidate_keeping(module, event, keep);
                }
                self.synced = self.log.len();
            }
        }
    }
}
