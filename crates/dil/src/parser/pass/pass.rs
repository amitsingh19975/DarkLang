use crate::parser::{
    analysis::AnalysisSet,
    ir::{ids::OpId, module::Module},
    pass::session::PassCx,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassFailure;

pub type PassResult<T = ()> = Result<T, PassFailure>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    ReadOnly,
    /// May edit through [`PassCx::edit`]. Runs one target at a time.
    Mutates,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Preserved {
    /// Trust the change log (the default).
    FromLog,
    /// Nothing changed that any analysis could see.
    All,
    /// Keep these analyses whatever the log says; the rest follow the log.
    Only(AnalysisSet),
}

/// Makes a copy of a pass for each shard of a module (see [`Pass::shard_factory`]).
pub type ShardFactory = std::sync::Arc<dyn Fn() -> Box<dyn Pass> + Send + Sync>;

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

    /// For a pass that looks at one function at a time (it reads and edits only what is inside the
    /// functions under its target, and reads the module's shape, not its symbols): a way to make
    /// a copy of it for each shard of the module, so that it runs on several threads. `module` is
    /// the whole module, for a pass that needs it to get ready. The default `None` runs the pass
    /// on the whole module.
    fn shard_factory(&mut self, _module: &Module) -> Option<ShardFactory> {
        None
    }
}
