//! Analyses: facts about the IR, computed on first use, cached, dropped when an edit can change
//! them.
//!
//! Target path: `crates/dil/src/parser/analysis/` (add `pub mod analysis;` to `parser/mod.rs`).
//!
//! An analysis is a type with a `compute` function. Passes ask for it through
//! `PassCx::analysis::<A>(op)`; the [`AnalysisManager`] computes it once per `(op, A)` and hands
//! out `Arc<A>`. Which edits invalidate it is part of the type (`INVALIDATED_BY`).

mod analysis;
mod dominance;
mod manager;
mod symbols;
mod use_def;

pub use analysis::{Analysis, AnalysisCx, AnalysisSet};
pub use dominance::DominanceInfo;
pub use manager::AnalysisManager;
pub use symbols::SymbolTableInfo;
pub use use_def::UseDefInfo;
