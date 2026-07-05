//! The rewrite framework (Layer 2): a policed `Rewriter` handle over the IR,
//! plus the `RewritePattern`/`PatternSet` surface dialects register into and the
//! drivers that apply them. Built on the Layer-1 primitives (generational arena
//! erase, intrusive op-list splice) and the cached analyses (`UseDefInfo`,
//! `DominanceInfo`).

pub mod callgraph;
pub mod comptime_mark;
pub mod dce;
pub mod dead_function;
pub mod driver;
pub mod pattern;
pub mod rewriter;
pub mod vm_clone;

pub use comptime_mark::{
    ComptimeBlock, ComptimeBlocker, emit_comptime_blockers, find_comptime_blockers,
    mark_comptime_functions,
};
pub use dce::{DeadCodeEliminationPass, eliminate_dead_code};
pub use dead_function::eliminate_dead_functions;
pub use driver::{GreedyConfig, GreedyStats, apply_patterns_greedily};
pub use pattern::{PatternResult, PatternRoot, PatternSet, RewritePattern};
pub use rewriter::Rewriter;
pub use vm_clone::clone_comptime_functions;
