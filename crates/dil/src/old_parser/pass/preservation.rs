use std::any::TypeId;

use ahash::AHashSet;

use super::analysis::Analysis;

pub struct AnalysisPreservation {
    preserved: AHashSet<TypeId>,
    /// True = preserve everything (analysis-only pass, nothing mutated).
    all: bool,
}

impl AnalysisPreservation {
    /// Invalidate all cached analyses after this pass runs.
    pub fn none() -> Self {
        Self {
            preserved: Default::default(),
            all: false,
        }
    }

    /// Preserve all analyses — use for read-only / analysis-only passes.
    pub fn all() -> Self {
        Self {
            preserved: Default::default(),
            all: true,
        }
    }

    /// Mark a specific analysis as preserved (not invalidated) by this pass.
    pub fn preserve<A: Analysis>(&mut self) {
        self.preserved.insert(TypeId::of::<A>());
    }

    /// Returns true if `A` survives this pass without recomputation.
    pub fn is_preserved<A: Analysis>(&self) -> bool {
        self.all || self.preserved.contains(&TypeId::of::<A>())
    }

    /// Used by `AnalysisManager::invalidate` — checks by raw TypeId.
    pub fn is_preserved_by_id(&self, id: TypeId) -> bool {
        self.all || self.preserved.contains(&id)
    }
}
