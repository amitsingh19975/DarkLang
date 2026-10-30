//! The analysis cache.

use std::{
    any::{Any, TypeId},
    sync::Arc,
    time::Instant,
};

use ahash::{AHashMap, AHashSet};

use crate::{
    instrument::{AnalysisEvent, InstrumentManager},
    parser::{
        analysis::{
            Analysis,
            analysis::{AnalysisCx, AnalysisSet},
        },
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
/// Keys hold arena ids, which mean something only inside one module: make a new manager per module
/// per run. Entries are computed lazily, so a pipeline that asks for nothing pays nothing.
#[derive(Default)]
pub struct AnalysisManager {
    cache: AHashMap<Key, Cached>,
    /// Being computed now; finding a key again means the analyses depend on each other.
    computing: AHashSet<Key>,
    /// The same, in order, for the panic message.
    stack: Vec<&'static str>,
}

impl AnalysisManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// The analysis `A` of `op`: from the cache, or computed now and cached.
    ///
    /// A failed computation is not cached. A cycle (an analysis that, directly or through others,
    /// asks for itself) panics naming the chain.
    pub fn get<A: Analysis>(
        &mut self,
        module: &Module,
        ctx: &Context,
        instrument: &InstrumentManager,
        op: OpId,
    ) -> PassResult<Arc<A>> {
        let key = (op, TypeId::of::<A>());
        if let Some(hit) = self.cache.get(&key) {
            return Ok(downcast(&hit.value));
        }

        if !self.computing.insert(key) {
            let chain = self
                .stack
                .iter()
                .chain([&A::name()])
                .copied()
                .collect::<Vec<_>>();
            panic!("cyclic analysis dependency: {}", chain.join(" -> "));
        }
        self.stack.push(A::name());

        let watched = !instrument.is_empty();
        let (thread, start) = if watched {
            let thread = rayon::current_thread_index().map_or(0, |i| i + 1);
            instrument.analysis_started(&AnalysisEvent {
                analysis: A::name(),
                target: op,
                duration: None,
                thread,
            });
            (thread, Some(Instant::now()))
        } else {
            (0, None)
        };

        let computed = A::compute(
            &mut AnalysisCx {
                module,
                ctx,
                manager: &mut *self,
                instrument,
            },
            op,
        );

        self.stack.pop();
        self.computing.remove(&key);
        if let Some(start) = start {
            instrument.analysis_finished(&AnalysisEvent {
                analysis: A::name(),
                target: op,
                duration: Some(start.elapsed()),
                thread,
            });
        }

        let value = Arc::new(computed?);
        self.cache.insert(
            key,
            Cached {
                value: value.clone(),
                invalidated_by: A::INVALIDATED_BY,
                name: A::name(),
            },
        );
        Ok(value)
    }

    /// The cached result, without computing anything.
    pub fn cached<A: Analysis>(&self, op: OpId) -> Option<Arc<A>> {
        self.cache
            .get(&(op, TypeId::of::<A>()))
            .map(|c| downcast(&c.value))
    }

    /// Replaces a result a pass kept up to date itself.
    pub fn replace<A: Analysis>(&mut self, op: OpId, value: A) -> Arc<A> {
        let value = Arc::new(value);
        self.cache.insert(
            (op, TypeId::of::<A>()),
            Cached {
                value: value.clone(),
                invalidated_by: A::INVALIDATED_BY,
                name: A::name(),
            },
        );
        value
    }

    /// Drops what `event` can have changed: the results of the op the edit was under and of every
    /// op above it, if their `invalidated_by` meets the event's changes. Results of unrelated ops
    /// (another function) are kept. Results of ops that no longer exist are dropped too.
    ///
    /// An edit under op `Y` can change what is known about `Y` and about whatever contains `Y`,
    /// and nothing about its siblings: that is what keeps a pass over one function from throwing
    /// away the analyses of the others.
    pub fn invalidate(&mut self, module: &Module, event: &MutationEvent) {
        if self.cache.is_empty() {
            return;
        }
        let mut affected: AHashSet<OpId> = AHashSet::new();
        let mut at = event.op;
        while module.ops.contains(at) && affected.insert(at) {
            let block = module.op(at).parent;
            if !block.is_valid() {
                break;
            }
            at = module.region(module.block(block).parent).parent;
        }
        self.cache.retain(|(op, _), cached| {
            module.ops.contains(*op)
                && !(affected.contains(op) && cached.invalidated_by.intersects(event.changes))
        });
    }

    /// Like [`invalidate`](Self::invalidate), but results of the analyses in `keep` stay: for a
    /// pass that said what it preserved.
    pub fn invalidate_keeping(
        &mut self,
        module: &Module,
        event: &MutationEvent,
        keep: &AnalysisSet,
    ) {
        if self.cache.is_empty() {
            return;
        }
        let kept: Vec<(Key, Cached)> = {
            let keys: Vec<Key> = self
                .cache
                .keys()
                .filter(|(_, ty)| keep.contains(*ty))
                .copied()
                .collect();
            keys.into_iter()
                .filter_map(|k| self.cache.remove(&k).map(|c| (k, c)))
                .collect()
        };
        self.invalidate(module, event);
        for (k, c) in kept {
            if module.ops.contains(k.0) {
                self.cache.insert(k, c);
            }
        }
    }

    /// Takes over the results of `other` (a manager a parallel task used on its own). A result
    /// already here is kept: both were computed from the same IR, so they are the same.
    pub fn absorb(&mut self, other: AnalysisManager) {
        for (key, cached) in other.cache {
            self.cache.entry(key).or_insert(cached);
        }
    }

    /// Drops everything but the analyses in `keep`, for a pass that says what it preserved and
    /// cannot be trusted to have logged what it changed.
    pub fn invalidate_all_but(&mut self, keep: &AnalysisSet) {
        self.cache.retain(|(_, ty), _| keep.contains(*ty));
    }

    /// Drops every result of `op` (it was erased, or rebuilt wholesale).
    pub fn invalidate_op(&mut self, op: OpId) {
        self.cache.retain(|(o, _), _| *o != op);
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.computing.clear();
        self.stack.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Cached entries as `(op, analysis name)`, sorted by name then op, for `--print-analyses` and
    /// tests.
    pub fn entries(&self) -> Vec<(OpId, &'static str)> {
        let mut all: Vec<_> = self
            .cache
            .iter()
            .map(|((op, _), c)| (*op, c.name))
            .collect();
        all.sort_unstable_by_key(|&(op, name)| (name, dark_lang_adt::arena::ArenaKey::index(op)));
        all
    }
}

fn downcast<A: Analysis>(value: &Arc<dyn Any + Send + Sync>) -> Arc<A> {
    Arc::clone(value)
        .downcast::<A>()
        .expect("the cache key says this entry is an `A`")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::{builder::prelude::*, parser::pass::PassFailure};

    /// Ops in the subtree of the op: counts its computations.
    struct OpCount(usize);
    // per test thread: the tests run in parallel and all compute `OpCount`
    thread_local! {
        static COUNT_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    impl Analysis for OpCount {
        const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE;

        fn name() -> &'static str {
            "op-count"
        }

        fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
            COUNT_RUNS.with(|c| c.set(c.get() + 1));
            let m = cx.module();
            let mut n = 0;
            let mut regions: Vec<_> = m.op(op).regions.to_vec();
            while let Some(r) = regions.pop() {
                for &b in &m.region(r).blocks {
                    for o in m.block_ops(b) {
                        n += 1;
                        regions.extend_from_slice(&m.op(o).regions);
                    }
                }
            }
            Ok(OpCount(n))
        }
    }

    /// Depends on `OpCount` of the same op.
    struct Doubled(usize);

    impl Analysis for Doubled {
        const INVALIDATED_BY: ChangeSet = ChangeSet::STRUCTURE;

        fn name() -> &'static str {
            "doubled"
        }

        fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
            Ok(Doubled(cx.get::<OpCount>(op)?.0 * 2))
        }
    }

    /// Only the SSA graph matters to it.
    struct SsaOnly;
    impl Analysis for SsaOnly {
        const INVALIDATED_BY: ChangeSet = ChangeSet::SSA;
        fn name() -> &'static str {
            "ssa-only"
        }
        fn compute(_: &mut AnalysisCx<'_>, _: OpId) -> PassResult<Self> {
            Ok(SsaOnly)
        }
    }

    struct Fails;
    static FAIL_RUNS: AtomicUsize = AtomicUsize::new(0);
    impl Analysis for Fails {
        const INVALIDATED_BY: ChangeSet = ChangeSet::empty();
        fn name() -> &'static str {
            "fails"
        }
        fn compute(_: &mut AnalysisCx<'_>, _: OpId) -> PassResult<Self> {
            FAIL_RUNS.fetch_add(1, Ordering::Relaxed);
            Err(PassFailure)
        }
    }

    struct Ping;
    struct Pong;
    impl Analysis for Ping {
        const INVALIDATED_BY: ChangeSet = ChangeSet::empty();
        fn name() -> &'static str {
            "ping"
        }
        fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
            cx.get::<Pong>(op)?;
            Ok(Ping)
        }
    }
    impl Analysis for Pong {
        const INVALIDATED_BY: ChangeSet = ChangeSet::empty();
        fn name() -> &'static str {
            "pong"
        }
        fn compute(cx: &mut AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
            cx.get::<Ping>(op)?;
            Ok(Pong)
        }
    }

    /// `f` and `g`, each with one op in its body; returns the module and the two function ops.
    fn two_functions() -> (crate::builder::Built, OpId, OpId) {
        let mut b = Builder::new();
        let i32 = b.i32();
        for name in ["f", "g"] {
            b.func(name).arg("a", i32).define(|b, a| {
                b.addi(a[0], a[0]);
            });
        }
        let built = b.finish().expect("builds");
        let mut funcs = built.module.body_ops(built.module.root);
        let (f, g) = (funcs.next().unwrap(), funcs.next().unwrap());
        (built, f, g)
    }

    fn event(op: OpId, changes: ChangeSet) -> MutationEvent {
        MutationEvent { changes, op }
    }

    #[test]
    fn computed_once_then_served_from_the_cache() {
        let (built, f, _) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        let before = COUNT_RUNS.with(|c| c.get());
        let a = m
            .get::<OpCount>(&built.module, &built.ctx, &none, f)
            .unwrap();
        let b = m
            .get::<OpCount>(&built.module, &built.ctx, &none, f)
            .unwrap();
        assert_eq!(a.0, 2); // addi + return
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(COUNT_RUNS.with(|c| c.get()) - before, 1);
        assert!(m.cached::<OpCount>(f).is_some() && m.cached::<Doubled>(f).is_none());
    }

    #[test]
    fn an_analysis_can_ask_for_another() {
        let (built, f, _) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        let d = m
            .get::<Doubled>(&built.module, &built.ctx, &none, f)
            .unwrap();
        assert_eq!(d.0, 4);
        // the dependency was cached on the way
        assert!(m.cached::<OpCount>(f).is_some());
        assert_eq!(m.len(), 2);
    }

    #[test]
    #[should_panic(expected = "ping -> pong -> ping")]
    fn a_cycle_panics_naming_the_chain() {
        let (built, f, _) = two_functions();
        let mut m = AnalysisManager::new();
        let _ = m.get::<Ping>(&built.module, &built.ctx, &InstrumentManager::new(), f);
    }

    #[test]
    fn a_failure_is_not_cached() {
        let (built, f, _) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        let before = FAIL_RUNS.load(Ordering::Relaxed);
        assert!(m.get::<Fails>(&built.module, &built.ctx, &none, f).is_err());
        assert!(m.get::<Fails>(&built.module, &built.ctx, &none, f).is_err());
        assert_eq!(FAIL_RUNS.load(Ordering::Relaxed) - before, 2);
        assert!(m.is_empty());
    }

    #[test]
    fn an_edit_drops_the_op_and_its_ancestors_but_not_its_siblings() {
        let (built, f, g) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        let root = built.module.root;
        for op in [f, g, root] {
            m.get::<OpCount>(&built.module, &built.ctx, &none, op)
                .unwrap();
        }
        // an edit inside `f`
        m.invalidate(&built.module, &event(f, ChangeSet::STRUCTURE));
        assert!(m.cached::<OpCount>(f).is_none(), "the edited function");
        assert!(m.cached::<OpCount>(root).is_none(), "the module above it");
        assert!(
            m.cached::<OpCount>(g).is_some(),
            "the other function is untouched"
        );
    }

    #[test]
    fn only_analyses_that_depend_on_the_change_are_dropped() {
        let (built, f, _) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        m.get::<OpCount>(&built.module, &built.ctx, &none, f)
            .unwrap();
        m.get::<SsaOnly>(&built.module, &built.ctx, &none, f)
            .unwrap();
        m.invalidate(&built.module, &event(f, ChangeSet::SSA));
        assert!(m.cached::<SsaOnly>(f).is_none());
        assert!(m.cached::<OpCount>(f).is_some(), "structure did not change");
        // an event with no changes drops nothing
        m.invalidate(&built.module, &event(f, ChangeSet::empty()));
        assert!(m.cached::<OpCount>(f).is_some());
    }

    #[test]
    fn replace_survives_an_unrelated_edit() {
        let (built, f, g) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        m.get::<OpCount>(&built.module, &built.ctx, &none, f)
            .unwrap();
        m.invalidate(&built.module, &event(f, ChangeSet::STRUCTURE));
        let kept = m.replace(f, OpCount(99));
        // a later edit elsewhere does not undo it
        m.invalidate(&built.module, &event(g, ChangeSet::STRUCTURE));
        assert!(Arc::ptr_eq(&kept, &m.cached::<OpCount>(f).unwrap()));
        assert_eq!(m.cached::<OpCount>(f).unwrap().0, 99);
    }

    #[test]
    fn keep_lists_and_erased_ops() {
        let (built, f, g) = two_functions();
        let none = InstrumentManager::new();
        let mut m = AnalysisManager::new();
        m.get::<OpCount>(&built.module, &built.ctx, &none, f)
            .unwrap();
        m.get::<SsaOnly>(&built.module, &built.ctx, &none, f)
            .unwrap();
        m.get::<SsaOnly>(&built.module, &built.ctx, &none, g)
            .unwrap();
        m.invalidate_all_but(&AnalysisSet::new().with::<SsaOnly>());
        assert_eq!(m.entries().len(), 2);
        assert!(m.cached::<OpCount>(f).is_none());
        m.invalidate_op(f);
        assert_eq!(m.entries(), vec![(g, "ssa-only")]);
        m.clear();
        assert!(m.is_empty());
    }
}
