//! The greedy driver: apply patterns until nothing applies.

use crate::parser::{
    ir::ids::OpId,
    pass::{PassCx, PassResult},
    rewrite::{fold::Folder, set::FrozenPatternSet},
};

#[derive(Debug, Clone)]
pub struct GreedyConfig {
    /// Rounds over the worklist before giving up; a round ends when the list is empty. Most
    /// inputs converge in two.
    pub max_iterations: u32,
    /// Hard cap on pattern applications, so a pair of patterns that undo each other ends.
    pub max_applications: usize,
    /// Fold before matching (needs `folder`).
    pub fold: bool,
    /// Erase ops that are pure and unused as they are found.
    pub erase_trivially_dead: bool,
    /// Only seed the worklist with ops some pattern's `filter` accepts, found in parallel.
    pub prefilter: bool,
    /// Report (as a warning) when the limits are hit instead of converging.
    pub warn_on_nonconvergence: bool,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        GreedyConfig {
            max_iterations: 10,
            max_applications: usize::MAX,
            fold: true,
            erase_trivially_dead: true,
            prefilter: true,
            warn_on_nonconvergence: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GreedyResult {
    pub changed: bool,
    pub converged: bool,
    pub applications: usize,
    pub folds: usize,
    pub erased_dead: usize,
}

/// Applies `patterns` to the ops under `target` until none applies.
///
/// The loop, and where the time goes:
/// 1. **Seed** the worklist with the ops under `target` in reverse program order (so popping goes
///    top to bottom). With `prefilter`, ops no pattern's `filter` accepts are not seeded: one
///    parallel pass over the arena, rayon above ~16k ops (the rule `convert::typedef` uses).
/// 2. **Pop** an op (erased ids are skipped). If it is pure and unused, erase it.
/// 3. **Fold** it, if a `Folder` is given: replace by existing values or materialized constants.
/// 4. **Try its bucket** (`patterns.for_op`) best benefit first. The first `Done` ends the attempt;
///    `rw.finish_pattern()` logs one event and queues the touched ops.
/// 5. Round over when the list is empty; stop when a round changed nothing, or at the limits.
///
/// Scratch (worklist, `touched`, the use index) is created once per call and reused in every
/// round. A call allocates O(1) times in the number of ops it visits, not O(ops).
pub fn apply_patterns_greedily(
    _cx: &mut PassCx<'_>,
    _target: OpId,
    _patterns: &FrozenPatternSet,
    _folder: Option<&dyn Folder>,
    _config: &GreedyConfig,
) -> PassResult<GreedyResult> {
    todo!(
        "build UseIndex once; let rw = Rewriter::new(cx.edit()?, &mut uses, &mut worklist, &mut touched); \
         debug_assert!(log len unchanged on NoMatch); count into cx.stat(pattern.name(), 1)"
    )
}
