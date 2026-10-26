//! The analysis cache.

use std::{
    any::{Any, TypeId},
    sync::Arc,
};

use ahash::{AHashMap, AHashSet};

use crate::{
    instrument::InstrumentManager,
    parser::{
        analysis::analysis::{Analysis, AnalysisSet},
        ir::{context::Context, ids::OpId, module::Module},
        pass::{ChangeSet, MutationEvent, PassResult},
    },
};

type Key = (OpId, TypeId);

struct Cached {
    value: Arc<dyn Any + Send + Sync>,
    invalidated_by: ChangeSet,
    name: &'static str,
}

/// Results keyed by `(op, analysis type)`.
///
/// Keys hold arena ids, which are unique only inside one module: make a new manager per module
/// per run. Entries are computed lazily, so a pipeline that asks for nothing pays nothing.
#[derive(Default)]
pub struct AnalysisManager {
    cache: AHashMap<Key, Cached>,
    /// Being computed now; finding the key again means the analyses depend on each other.
    computing: AHashSet<Key>,
}

impl AnalysisManager {
    pub fn get<A: Analysis>(
        &mut self,
        _module: &Module,
        _ctx: &Context,
        _instrument: &InstrumentManager,
        _op: OpId,
    ) -> PassResult<Arc<A>> {
        todo!(
            "cache hit -> downcast; else insert into `computing` (panic naming A::name() on a repeat), \
             instrument.analysis_started/finished around A::compute, cache the Arc"
        )
    }

    /// Replaces a result a pass kept up to date itself.
    pub fn replace<A: Analysis>(&mut self, _op: OpId, _value: A) -> Arc<A> {
        todo!()
    }

    /// Drops the results `event` can change: entries whose op is in the event's subtree *or an
    /// ancestor of it* and whose `invalidated_by` intersects `event.changes`. `subtree` and
    /// `ancestors` come from the pass context, which computes them once per pass.
    pub fn invalidate(&mut self, _event: &MutationEvent, _affected: &AHashSet<OpId>) {
        todo!("retain entries not (affected.contains(op) && invalidated_by.intersects(changes))")
    }

    /// Drops everything except `keep` (for `Preserved::Only`) when the log is not trusted.
    pub fn invalidate_all_but(&mut self, _keep: &AnalysisSet) {
        todo!()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.computing.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Cached entries by analysis name, for `--print-analyses` and tests.
    pub fn entries(&self) -> impl Iterator<Item = (OpId, &'static str)> + '_ {
        self.cache.iter().map(|((op, _), c)| (*op, c.name))
    }
}
