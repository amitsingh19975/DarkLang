pub mod analysis;
pub mod diagnostic;
pub mod dominance;
pub mod instrumentation;
pub mod manager;
pub mod pass;
pub mod pipeline;
pub mod session;
pub mod target;
pub mod use_def;

pub use crate::parser::rewrite::ChangeSet;
pub use crate::parser::rewrite::UseDefInfo;
pub use analysis::{Analysis, AnalysisManager};
pub use diagnostic::{
    IrDiagnosticConverter, IrDiagnosticLoc, PassDiagnostics, TokenDiagnosticConverter,
    TokenSpanDiagnosticConverter, intern_token_loc, token_source_span,
};
pub use dominance::{CfgNode, DominanceInfo, RegionCfg};
pub use instrumentation::{PassEvent, PassInstrumentation, PassStatus};
pub use manager::PassManager;
pub use pass::{Pass, PassFailure, PassResult};
pub use pipeline::{Pipeline, PipelineStep};
pub use session::PassSession;
pub use target::PassTarget;
