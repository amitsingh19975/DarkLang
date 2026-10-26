//! `PassCx`: everything one pass invocation can touch.

use std::sync::Arc;

use crate::{
    instrument::InstrumentManager,
    parser::{
        analysis::{Analysis, AnalysisManager},
        ir::{context::Context, ids::OpId, module::Module},
        pass::{
            changes::{Editor, MutationLog},
            diagnostics::PassDiagnostics,
            pass::{Effect, PassFailure, PassResult},
        },
    },
};

/// Services and mutable state for one pass on one target.
///
/// Two costs are paid only when used, because most passes use neither:
/// - the *affected scope* (the target's subtree and ancestors, for invalidation) is computed the
///   first time an analysis is requested or an edit is logged, not when the cx is made;
/// - the instrumentation hooks are skipped entirely when the manager has none.
pub struct PassCx<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) module: ModuleAccess<'a>,
    pub(crate) analyses: &'a mut AnalysisManager,
    pub(crate) log: &'a mut MutationLog,
    pub(crate) instrument: &'a InstrumentManager,
    pub(crate) diagnostics: PassDiagnostics<'a>,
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

impl<'a> PassCx<'a> {
    pub fn module(&self) -> &Module {
        match &self.module {
            ModuleAccess::Shared(m) => m,
            ModuleAccess::Exclusive(m) => m,
        }
    }

    pub fn ctx(&self) -> &Context {
        self.ctx
    }

    /// The op this pass was started on.
    pub fn target(&self) -> OpId {
        self.target
    }

    pub fn diagnostics(&self) -> &PassDiagnostics<'a> {
        &self.diagnostics
    }

    /// The editor, or `Err` if the pass declared itself `ReadOnly` (a bug in the pass; reported
    /// once and the pipeline stops).
    pub fn edit(&mut self) -> Result<Editor<'_>, PassFailure> {
        todo!("check self.effect == Mutates; before returning, make sure the analysis manager is brought up to date first (`sync`)")
    }

    /// A cached analysis of `op` (the target for most), computed on first use. Brings the cache
    /// up to date with every edit made so far in this pass before answering, so an analysis never
    /// describes IR the pass has already changed.
    pub fn analysis<A: Analysis>(&mut self, _op: OpId) -> PassResult<Arc<A>> {
        todo!("sync(); self.analyses.get::<A>(module, op, instrument)")
    }

    /// Installs an incrementally updated analysis in place of the cached one (a pass that keeps
    /// the dominator tree current while it splits blocks).
    pub fn replace_analysis<A: Analysis>(&mut self, _op: OpId, _value: A) -> Arc<A> {
        todo!("sync() first, then analyses.replace; the log cursor moves past the edits it accounts for")
    }

    /// Adds `delta` to the pass statistic `name` (shown by `StatisticsHook`).
    pub fn stat(&self, _name: &'static str, _delta: u64) {
        todo!("forward to instrument.statistic(pass_name, name, delta); atomic, safe from parallel targets")
    }

    /// Brings the analysis cache up to date with the log. Idempotent.
    fn sync(&mut self) {
        todo!("for each event since `synced`: analyses.invalidate(event.changes, event.op's subtree and ancestors); advance `synced`")
    }
}
