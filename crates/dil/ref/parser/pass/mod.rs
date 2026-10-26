//! The pass framework: what runs over a [`Module`](crate::parser::ir::module::Module), in what
//! order, on which ops, and how it finds out what changed.
//!
//! Target path: `crates/dil/src/parser/pass/` (add `pub mod pass;` to `parser/mod.rs`).
//! See `ref/DESIGN.md` for the reasons behind each choice.
//!
//! ```text
//! PassManager ──owns──> Pipeline (anchored at an op kind) ──steps──> Pass | nested Pipeline
//!      │                                                               │
//!      │ runs each step on every matching op, building a PassCx        │ run(cx, op)
//!      ▼                                                               ▼
//! AnalysisManager (lazy cache)  <── queried through ──  PassCx  ──edits──> Editor (logs changes)
//!      ▲                                                  │
//!      └──────── invalidated by the change log ───────────┘
//! InstrumentManager sees every pass / analysis / pipeline boundary.
//! ```

mod changes;
mod diagnostics;
mod manager;
#[allow(clippy::module_inception)]
mod pass;
mod pipeline;
mod session;
mod target;

pub use changes::{ChangeSet, Editor, MutationEvent, MutationLog};
pub use diagnostics::PassDiagnostics;
pub use manager::{PassManager, RunSummary};
pub use pass::{Effect, Pass, PassFailure, PassResult, Preserved};
pub use pipeline::{Pipeline, Step};
pub use session::PassCx;
pub use target::PassTarget;
