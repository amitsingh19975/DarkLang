pub mod analysis;
pub mod anchor;
pub mod context;
pub mod instrumentation;
pub mod manager;
pub mod op_ref;
pub mod pass;
pub mod pipeline;
pub mod preservation;
pub mod result;

pub use anchor::OpAnchor;
pub use context::PassContext;
pub use manager::{OpPassManager, PassManager};
pub use op_ref::{OpRef, OpRefMut};
pub use pass::Pass;
pub use pipeline::{PipelineError, PipelineParser, PassRegistry};
pub use preservation::AnalysisPreservation;
pub use result::PassResult;
