//! The `Pass` trait.

use crate::parser::{
    analysis::AnalysisSet,
    ir::ids::OpId,
    pass::session::PassCx,
};

/// A pass stopped the pipeline. It has already reported why through the diagnostics; this only
/// says "do not run the rest".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassFailure;

pub type PassResult<T = ()> = Result<T, PassFailure>;

/// What a pass may do to the module. Decides how the manager schedules it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// Reads only. Sibling targets (the functions of a module) run on rayon threads at once,
    /// each with its own diagnostics buffer, merged in target order so output is deterministic.
    /// Verifiers and analyses-as-passes are this.
    ReadOnly,
    /// May edit through [`PassCx::edit`]. Runs one target at a time.
    Mutates,
}

/// What a pass leaves valid. Overrides the change log when a pass knows better (it edited
/// through a path the log does not see, or it restored what it touched).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Preserved {
    /// Trust the change log (the default).
    FromLog,
    /// Nothing changed that any analysis could see.
    All,
    /// Keep these analyses whatever the log says; the rest follow the log.
    Only(AnalysisSet),
}

/// One transformation or check.
///
/// A pass does not choose its targets: the [`Pipeline`](super::Pipeline) it sits in does. The same
/// pass can run over functions in one pipeline and over the whole module in another.
pub trait Pass: Send + 'static {
    /// The name used by instrumentation, `--print-ir-after=<name>` and diagnostics.
    fn name(&self) -> &'static str;

    /// See [`Effect`].
    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    /// Once per target op, before any run in this pipeline invocation (build tables, reset
    /// counters). Optional.
    fn initialize(&mut self, _cx: &mut PassCx<'_>) -> PassResult {
        Ok(())
    }

    /// Runs over `target`. Report mistakes with `cx.diagnostics()` and return `Err(PassFailure)`
    /// only if the rest of the pipeline cannot make sense of the result.
    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult;

    /// What stays valid afterwards. Called once, after `run`.
    fn preserved(&self) -> Preserved {
        Preserved::FromLog
    }

    /// A copy for another thread. A `ReadOnly` pass returns `Some` to be run in parallel; the
    /// default `None` runs it sequentially. Per-run state (counters) belongs in the copy.
    fn fork(&self) -> Option<Box<dyn Pass>> {
        None
    }
}
