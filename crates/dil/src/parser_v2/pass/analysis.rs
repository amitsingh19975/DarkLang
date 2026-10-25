use std::{
    any::{Any, TypeId},
    sync::Arc,
};

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{ids::OpId, module::Module},
    pass::pass::PassResult,
    rewrite::ChangeSet,
};

/// Lazily computed information associated with one operation.
///
/// `compute` receives the manager so analyses may depend on other analyses.
pub trait Analysis: Any + Send + Sync + Sized {
    const INVALIDATED_BY: ChangeSet;

    fn name() -> &'static str;

    fn compute(module: &Module, target: OpId, analyses: &mut AnalysisManager) -> PassResult<Self>;
}

type AnalysisKey = (OpId, TypeId);

struct CachedAnalysis {
    value: Arc<dyn Any + Send + Sync>,
    invalidated_by: ChangeSet,
}

#[derive(Default)]
pub struct AnalysisManager {
    cache: AHashMap<AnalysisKey, CachedAnalysis>,
    computing: AHashSet<AnalysisKey>,
}

impl AnalysisManager {
    pub fn get<A: Analysis>(&mut self, module: &Module, target: OpId) -> PassResult<Arc<A>> {
        let key = (target, TypeId::of::<A>());

        if let Some(cached) = self.cache.get(&key) {
            return Ok(Arc::clone(&cached.value)
                .downcast::<A>()
                .expect("analysis cache key and stored type must agree"));
        }

        if !self.computing.insert(key) {
            // This is a bug in the analysis dependency graph, not invalid user
            // IR. Failing loudly gives the developer the actual cycle instead
            // of turning it into a vague pass failure.
            panic!("cyclic analysis dependency involving {}", A::name());
        }

        let computed = A::compute(module, target, self);
        self.computing.remove(&key);
        let result = Arc::new(computed?);
        self.cache.insert(
            key,
            CachedAnalysis {
                value: result.clone(),
                invalidated_by: A::INVALIDATED_BY,
            },
        );
        Ok(result)
    }

    /// Replace a cached result after a pass updates it incrementally.
    pub fn replace<A: Analysis>(&mut self, target: OpId, value: A) -> Arc<A> {
        let value = Arc::new(value);
        self.cache.insert(
            (target, TypeId::of::<A>()),
            CachedAnalysis {
                value: value.clone(),
                invalidated_by: A::INVALIDATED_BY,
            },
        );
        value
    }

    /// Drop affected cached results whose dependencies overlap `changes`.
    /// `None` means unrestricted module access made every target suspect.
    pub fn invalidate(&mut self, changes: ChangeSet, affected: Option<&AHashSet<OpId>>) {
        if changes.is_empty() {
            return;
        }
        self.cache.retain(|(target, _), cached| {
            affected.is_some_and(|affected| !affected.contains(target))
                || !cached.invalidated_by.intersects(changes)
        });
    }

    pub fn invalidate_target(&mut self, target: OpId) {
        self.cache.retain(|(op, _), _| *op != target);
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.computing.clear();
    }

    /// Whether any analysis result is currently cached. The pass session uses
    /// this to skip invalidation bookkeeping when nothing could be stale.
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
}
