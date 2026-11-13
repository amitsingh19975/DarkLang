mod changes;
mod use_index;

mod diagnostics;
mod manager;
#[allow(clippy::module_inception)]
mod pass;
mod pipeline;
mod session;
mod snippet;
mod target;
//
pub use changes::{ChangeSet, Editor, MutationEvent, MutationLog, Place};
pub use diagnostics::{DiagCounts, PassDiagnostics, PassLoc, PassLocConverter};
pub(crate) use diagnostics::callee_tokens;
pub use manager::{PassManager, RunSummary};
pub use pass::{Effect, Pass, PassFailure, PassResult, Preserved, ShardFactory};
pub use pipeline::{PassRegistry, Pipeline, PipelineParseError, Step};
pub use session::PassCx;
pub use target::PassTarget;
pub use use_index::{UseIndex, UseSite, UseSlot};
