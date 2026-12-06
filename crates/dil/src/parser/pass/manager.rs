//! `PassManager`: owns the root pipeline and the instrumentation, runs them over a module.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use dark_lang_adt::sync_bump::SyncBump;
use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};
use rayon::prelude::*;

use crate::{
    instrument::{
        InstrumentManager, Instrumentation, PassEvent, PassStatus, PipelineEvent, Verdict,
    },
    parser::{
        analysis::AnalysisManager,
        ir::{context::Context, ids::OpId, module::Module},
        pass::{
            DiagCounts, Effect, Pass, PassFailure, PassResult, PassTarget, Pipeline, Step,
            changes::MutationLog,
            session::{ModuleAccess, PassCx},
            use_index::UseIndex,
        },
    },
};

#[derive(Debug, Default)]
pub struct RunSummary {
    pub passes_run: usize,
    pub passes_changed: usize,
    pub errors: usize,
}

pub struct PassManager {
    root: Pipeline,
    instrument: InstrumentManager,
    /// Run on this many threads for `ReadOnly` passes over isolated targets (`None`: rayon's default).
    threads: Option<usize>,
    /// Stop at the first failed pass (default) or run the rest to collect more diagnostics.
    keep_going: bool,
    /// Modules with fewer ops than this are not split into shards (see `try_sharded`).
    shard_min_ops: usize,
}

/// A module has to be this big for splitting it to pay.
pub const SHARD_MIN_OPS: usize = 50_000;

impl PassManager {
    pub fn new() -> Self {
        PassManager {
            root: Pipeline::new(PassTarget::Module),
            instrument: InstrumentManager::new(),
            threads: None,
            keep_going: false,
            shard_min_ops: SHARD_MIN_OPS,
        }
    }

    pub fn add(&mut self, pass: impl Pass) -> &mut Self {
        self.root.add(pass);
        self
    }

    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.root.nest(target)
    }

    /// Replaces the root pipeline (one parsed from text, say).
    pub fn set_pipeline(&mut self, pipeline: Pipeline) -> &mut Self {
        self.root = pipeline;
        self
    }

    pub fn pipeline(&self) -> &Pipeline {
        &self.root
    }

    pub fn instrument(&mut self, hook: impl Instrumentation) -> &mut Self {
        self.instrument.add(hook);
        self
    }

    pub fn threads(&mut self, n: usize) -> &mut Self {
        self.threads = Some(n);
        self
    }

    /// The size (in ops) from which a run of passes that look at one function at a time is run
    /// on shards of the module, on several threads. `0` shards every module that can be split.
    pub fn shard_min_ops(&mut self, n: usize) -> &mut Self {
        self.shard_min_ops = n;
        self
    }

    pub fn keep_going(&mut self, on: bool) -> &mut Self {
        self.keep_going = on;
        self
    }

    /// Runs the pipeline over `module`. `Ok` if every pass finished and nothing was reported as
    /// an error, `Err` with the same summary otherwise.
    ///
    /// The analysis cache, the mutation log and the use index live for this one run: their keys are
    /// arena ids, which mean something only in one module.
    pub fn run(
        &mut self,
        ctx: &Arc<Context>,
        module: &mut Module,
        consumer: &Arc<dyn Consumer>,
        codes: &Arc<DiagnosticCodeRegistry>,
    ) -> Result<RunSummary, RunSummary> {
        let counts = DiagCounts::default();
        let (run, changed) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let shared = Shared {
            ctx,
            consumer,
            codes,
            instrument: &self.instrument,
            counts: &counts,
            scratch: SyncBump::new(),
            passes_run: &run,
            passes_changed: &changed,
            keep_going: self.keep_going,
            stop: AtomicBool::new(false),
            shard_threads: dark_lang_common::par::threads(self.threads.unwrap_or(0)),
            shard_min_ops: self.shard_min_ops,
        };
        let mut local = Local {
            analyses: AnalysisManager::new(),
            log: MutationLog::default(),
            uses: None,
            no_shards: false,
        };
        let root = module.root;
        let threads = self.threads.unwrap_or(0);

        let result = dark_lang_common::par::install(threads, || {
            run_pipeline(&mut self.root, module, &shared, &mut local, root, 0)
        });
        // also after a failure: a hook has a report to print
        self.instrument.finish();

        let summary = RunSummary {
            passes_run: run.load(Ordering::Relaxed),
            passes_changed: changed.load(Ordering::Relaxed),
            errors: counts.errors(),
        };
        if result.is_ok() && summary.errors == 0 {
            Ok(summary)
        } else {
            Err(summary)
        }
    }
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

/// What every pass of a run, on any thread, shares.
struct Shared<'a> {
    ctx: &'a Arc<Context>,
    consumer: &'a Arc<dyn Consumer>,
    codes: &'a Arc<DiagnosticCodeRegistry>,
    instrument: &'a InstrumentManager,
    counts: &'a DiagCounts,
    /// The memory passes take their temporaries from; each invocation works in a scratch arena
    /// of this one and gives it back, so threads never share a cursor and memory is reused.
    scratch: SyncBump,
    passes_run: &'a AtomicUsize,
    passes_changed: &'a AtomicUsize,
    keep_going: bool,
    /// Set by a failure when not `keep_going`, so tasks that have not started can skip.
    stop: AtomicBool,
    /// How many shards to cut a module into, and the size it has to be for that.
    shard_threads: usize,
    shard_min_ops: usize,
}

/// What only the sequential part of a run touches.
struct Local {
    analyses: AnalysisManager,
    log: MutationLog,
    uses: Option<UseIndex>,
    /// The module was found not to split: do not look again.
    no_shards: bool,
}

/// Runs `pipeline` over every op under `search_root` that matches its target.
///
/// Scheduling:
/// 1. Targets are collected first, in program order, so the order of work (and of the diagnostics
///    of sequential passes) is fixed.
/// 2. A target erased by an earlier step is skipped.
/// 3. For targets that cannot see each other (functions: `PassTarget::is_isolated`) the steps run
///    one after another, each over all targets, and a run of consecutive read-only passes that can
///    be forked runs on rayon, one task per target, each task running the run's passes in order on
///    its own copies. Other targets run op by op: every step on the first target, then every step on
///    the next.
/// 4. A pass that fails stops the pipeline unless `keep_going`.
fn run_pipeline(
    pipeline: &mut Pipeline,
    module: &mut Module,
    shared: &Shared<'_>,
    local: &mut Local,
    search_root: OpId,
    depth: u32,
) -> PassResult {
    let targets = collect_targets(module, search_root, &pipeline.target, depth == 0);
    let description = (!shared.instrument.is_empty()).then(|| pipeline.describe());
    if let Some(description) = &description {
        for &target in &targets {
            shared.instrument.pipeline_started(&PipelineEvent {
                description,
                target,
                depth,
            });
        }
    }

    let mut failed = false;
    let result = if pipeline.target.is_isolated() {
        run_steps_step_major(
            pipeline,
            module,
            shared,
            local,
            &targets,
            depth,
            &mut failed,
        )
    } else {
        run_steps_target_major(
            pipeline,
            module,
            shared,
            local,
            &targets,
            depth,
            &mut failed,
        )
    };

    if let Some(description) = &description {
        for &target in &targets {
            shared.instrument.pipeline_finished(&PipelineEvent {
                description,
                target,
                depth,
            });
        }
    }
    result?;
    if failed { Err(PassFailure) } else { Ok(()) }
}

/// Each target gets all the steps before the next target starts.
fn run_steps_target_major(
    pipeline: &mut Pipeline,
    module: &mut Module,
    shared: &Shared<'_>,
    local: &mut Local,
    targets: &[OpId],
    depth: u32,
    failed: &mut bool,
) -> PassResult {
    for &target in targets {
        let mut index = 0;
        while index < pipeline.steps.len() {
            if !module.ops.contains(target) {
                break;
            }
            // a run of passes that look at one function at a time goes to shards of the module
            if depth == 0 && target == module.root {
                if let Some(ran) =
                    try_sharded(&mut pipeline.steps[index..], module, shared, local, failed)?
                {
                    index += ran;
                    continue;
                }
            }
            let outcome = match &mut pipeline.steps[index] {
                Step::Pass(pass) => run_one(pass.as_mut(), module, shared, local, target),
                Step::Nested(inner) => {
                    run_pipeline(inner, module, shared, local, target, depth + 1)
                }
            };
            if outcome.is_err() {
                *failed = true;
                if !shared.keep_going {
                    return Err(PassFailure);
                }
            }
            index += 1;
        }
    }
    Ok(())
}

/// The passes at the start of `steps` that look at one function at a time (`Pass::shard_factory`),
/// run on shards of the module on several threads: the module is split (`Module::split_shards`),
/// every shard gets a copy of each pass and runs them in order, and the shards are joined again.
/// Returns how many steps ran, or `None` when none did: the module is small, a hook needs to see all
/// of it, or it does not split (only a module converted in parallel does). Then nothing changed
/// and the steps run as usual.
fn try_sharded(
    steps: &mut [Step],
    module: &mut Module,
    shared: &Shared<'_>,
    local: &mut Local,
    failed: &mut bool,
) -> Result<Option<usize>, PassFailure> {
    if local.no_shards
        || shared.shard_threads < 2
        || module.ops.len() < shared.shard_min_ops
        || shared.instrument.needs_whole_module()
    {
        return Ok(None);
    }
    let mut factories = Vec::new();
    for step in steps.iter_mut() {
        let Step::Pass(pass) = step else { break };
        if pass.effect() != Effect::Mutates {
            break;
        }
        match pass.shard_factory(module) {
            Some(factory) => factories.push(factory),
            None => break,
        }
    }
    if factories.is_empty() {
        return Ok(None);
    }
    let Some(mut set) = module.split_shards(shared.shard_threads) else {
        local.no_shards = true;
        return Ok(None);
    };
    let results: Vec<PassResult> = set
        .shards
        .par_iter_mut()
        .map(|shard| {
            let (mut analyses, mut log, mut uses) =
                (AnalysisManager::new(), MutationLog::default(), None);
            let target = shard.root;
            for factory in &factories {
                if shared.stop.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let mut pass = factory();
                let outcome = invoke(
                    pass.as_mut(),
                    ModuleAccess::Exclusive(shard),
                    shared,
                    &mut analyses,
                    &mut log,
                    &mut uses,
                    target,
                );
                if outcome.is_err() {
                    if !shared.keep_going {
                        shared.stop.store(true, Ordering::Relaxed);
                    }
                    return outcome;
                }
            }
            Ok(())
        })
        .collect();
    set.join();
    // the module changed under what was cached about it
    local.analyses = AnalysisManager::new();
    local.uses = None;
    if results.iter().any(|r| r.is_err()) {
        *failed = true;
        if !shared.keep_going {
            return Err(PassFailure);
        }
    }
    Ok(Some(factories.len()))
}

/// Each step goes over every target before the next step starts; runs of read-only passes that can
/// be forked are spread over threads.
fn run_steps_step_major(
    pipeline: &mut Pipeline,
    module: &mut Module,
    shared: &Shared<'_>,
    local: &mut Local,
    targets: &[OpId],
    depth: u32,
    failed: &mut bool,
) -> PassResult {
    let mut index = 0;
    while index < pipeline.steps.len() {
        // how many steps from here on can run in parallel
        let parallel = if targets.len() > 1 {
            pipeline.steps[index..]
                .iter()
                .take_while(|step| {
                    matches!(step, Step::Pass(p) if p.effect() == Effect::ReadOnly && p.fork().is_some())
                })
                .count()
        } else {
            0
        };
        if parallel > 0 {
            let passes: Vec<&Box<dyn Pass>> = pipeline.steps[index..index + parallel]
                .iter()
                .filter_map(|s| match s {
                    Step::Pass(p) => Some(p),
                    Step::Nested(_) => None,
                })
                .collect();
            let outcome = run_parallel(&passes, module, shared, local, targets);
            index += parallel;
            if outcome.is_err() {
                *failed = true;
                if !shared.keep_going {
                    return Err(PassFailure);
                }
            }
            continue;
        }

        for &target in targets {
            if !module.ops.contains(target) {
                continue;
            }
            let outcome = match &mut pipeline.steps[index] {
                Step::Pass(pass) => run_one(pass.as_mut(), module, shared, local, target),
                Step::Nested(inner) => {
                    run_pipeline(inner, module, shared, local, target, depth + 1)
                }
            };
            if outcome.is_err() {
                *failed = true;
                if !shared.keep_going {
                    return Err(PassFailure);
                }
            }
        }
        index += 1;
    }
    Ok(())
}

/// `passes` over every target at once, one task per target. Each task forks the passes (per-run
/// state belongs to the copy), gives them a manager of its own for analyses, and the managers are
/// merged back afterwards.
fn run_parallel(
    passes: &[&Box<dyn Pass>],
    module: &Module,
    shared: &Shared<'_>,
    local: &mut Local,
    targets: &[OpId],
) -> PassResult {
    // a pass is `Send` but not `Sync`, so every task gets copies made here, before the threads start
    let jobs: Vec<(OpId, Vec<Box<dyn Pass>>)> = targets
        .iter()
        .map(|&target| {
            let forks = passes
                .iter()
                .map(|p| p.fork().expect("only forkable passes are run in parallel"))
                .collect();
            (target, forks)
        })
        .collect();

    let results: Vec<(PassResult, AnalysisManager)> = jobs
        .into_par_iter()
        .map(|(target, mut forks)| {
            let mut analyses = AnalysisManager::new();
            if shared.stop.load(Ordering::Relaxed) || !module.ops.contains(target) {
                return (Ok(()), analyses);
            }
            let (mut log, mut uses) = (MutationLog::default(), None);
            for fork in &mut forks {
                let outcome = invoke(
                    fork.as_mut(),
                    ModuleAccess::Shared(module),
                    shared,
                    &mut analyses,
                    &mut log,
                    &mut uses,
                    target,
                );
                if outcome.is_err() {
                    if !shared.keep_going {
                        shared.stop.store(true, Ordering::Relaxed);
                    }
                    return (outcome, analyses);
                }
            }
            (Ok(()), analyses)
        })
        .collect();

    let mut outcome = Ok(());
    for (result, analyses) in results {
        local.analyses.absorb(analyses);
        if result.is_err() {
            outcome = Err(PassFailure);
        }
    }
    outcome
}

/// One pass on one target, sequentially.
fn run_one(
    pass: &mut dyn Pass,
    module: &mut Module,
    shared: &Shared<'_>,
    local: &mut Local,
    target: OpId,
) -> PassResult {
    let access = match pass.effect() {
        Effect::Mutates => ModuleAccess::Exclusive(module),
        Effect::ReadOnly => ModuleAccess::Shared(module),
    };
    invoke(
        pass,
        access,
        shared,
        &mut local.analyses,
        &mut local.log,
        &mut local.uses,
        target,
    )
}

/// Runs `pass` on `target` and tells the instrumentation.
///
/// Afterwards the edits it logged are applied to the analysis cache (all of them, or all but what
/// the pass said it preserved). The pass is `Changed` if it logged anything and `Failed` if it
/// returned an error; a hook may stop the pipeline after it.
fn invoke(
    pass: &mut dyn Pass,
    access: ModuleAccess<'_>,
    shared: &Shared<'_>,
    analyses: &mut AnalysisManager,
    log: &mut MutationLog,
    uses: &mut Option<UseIndex>,
    target: OpId,
) -> PassResult {
    let name = pass.name();
    let watched = !shared.instrument.is_empty();
    let thread = rayon::current_thread_index().map_or(0, |i| i + 1);
    let effect = pass.effect();

    if watched {
        shared.instrument.before_pass(&PassEvent {
            pass: name,
            target,
            module: access.get(),
            ctx: shared.ctx,
            status: PassStatus::Unchanged,
            duration: std::time::Duration::ZERO,
            thread,
        });
    }

    let started = Instant::now();
    let before = log.len();
    // taken for this invocation and given back when `invoke` returns, whatever the pass did with it
    let scratch = shared.scratch.scratch();
    let mut cx = PassCx {
        ctx: shared.ctx,
        module: access,
        analyses,
        log,
        uses,
        instrument: shared.instrument,
        consumer: shared.consumer,
        codes: shared.codes,
        counts: shared.counts,
        scratch: &scratch,
        pass: name,
        effect,
        target,
        synced: before,
    };
    let outcome = pass.run(&mut cx, target);
    cx.sync_preserving(&pass.preserved());
    let duration = started.elapsed();

    let status = match (&outcome, cx.changed_since(before)) {
        (Err(_), _) => PassStatus::Failed,
        (Ok(()), true) => PassStatus::Changed,
        (Ok(()), false) => PassStatus::Unchanged,
    };
    shared.passes_run.fetch_add(1, Ordering::Relaxed);
    if status == PassStatus::Changed {
        shared.passes_changed.fetch_add(1, Ordering::Relaxed);
    }

    if watched {
        let verdict = shared.instrument.after_pass(&PassEvent {
            pass: name,
            target,
            module: cx.module.get(),
            ctx: shared.ctx,
            status,
            duration,
            thread,
        });
        if verdict == Verdict::Stop {
            return Err(PassFailure);
        }
    }
    outcome
}

/// The ops to run a pipeline on: those under `root` that match `target`, in program order. `root`
/// itself is a candidate only for the outermost pipeline (a nested pipeline runs on what is
/// *inside* its parent's target).
fn collect_targets(
    module: &Module,
    root: OpId,
    target: &PassTarget,
    include_root: bool,
) -> Vec<OpId> {
    if matches!(target, PassTarget::Module) {
        return if include_root && root == module.root {
            vec![root]
        } else {
            Vec::new()
        };
    }
    let mut found = Vec::new();
    if include_root && target.matches(module, root) {
        found.push(root);
    }
    let mut pending: Vec<OpId> = Vec::new();
    push_children(module, root, &mut pending);
    while let Some(op) = pending.pop() {
        if target.matches(module, op) {
            found.push(op);
        }
        push_children(module, op, &mut pending);
    }
    found
}

/// The ops inside `op`'s regions, pushed so that popping gives program order.
fn push_children(module: &Module, op: OpId, stack: &mut Vec<OpId>) {
    let start = stack.len();
    for &region in &module.op(op).regions {
        for &block in &module.region(region).blocks {
            stack.extend(module.block_ops(block));
        }
    }
    stack[start..].reverse();
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::{builder::prelude::*, parser::pass::Preserved};

    fn run(
        manager: &mut PassManager,
        built: &mut crate::builder::Built,
    ) -> Result<RunSummary, RunSummary> {
        let consumer: Arc<dyn Consumer> = dark_lang_diagnostics::consumer::StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        manager.run(&built.ctx, &mut built.module, &consumer, &codes)
    }

    fn functions(n: usize) -> crate::builder::Built {
        let mut b = Builder::new();
        let i32 = b.i32();
        for i in 0..n {
            b.func(&format!("f{i}")).arg("a", i32).define(|b, a| {
                b.addi(a[0], a[0]);
            });
        }
        b.finish().expect("builds")
    }

    /// Records which passes ran on which target, in order.
    #[derive(Clone, Default)]
    struct Trace(Arc<Mutex<Vec<(&'static str, usize)>>>);

    struct Recorder {
        name: &'static str,
        effect: Effect,
        trace: Trace,
        fail_on: Option<usize>,
    }

    impl Recorder {
        fn new(name: &'static str, trace: &Trace) -> Self {
            Recorder {
                name,
                effect: Effect::ReadOnly,
                trace: trace.clone(),
                fail_on: None,
            }
        }
    }

    impl Pass for Recorder {
        fn name(&self) -> &'static str {
            self.name
        }
        fn effect(&self) -> Effect {
            self.effect
        }
        fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
            let n = dark_lang_adt::arena::ArenaKey::index(target) as usize;
            self.trace.0.lock().unwrap().push((self.name, n));
            if self.fail_on == Some(n) {
                Err(PassFailure)
            } else {
                let _ = cx;
                Ok(())
            }
        }
        fn fork(&self) -> Option<Box<dyn Pass>> {
            Some(Box::new(Recorder {
                name: self.name,
                effect: self.effect,
                trace: self.trace.clone(),
                fail_on: self.fail_on,
            }))
        }
    }

    #[test]
    fn passes_run_in_order_over_the_matching_ops() {
        let mut built = functions(3);
        let trace = Trace::default();
        let mut m = PassManager::new();
        m.add(Recorder::new("first", &trace));
        // a mutating pass runs one target after another; a read-only one that can be forked runs
        // them on threads, in no order (the test after this one)
        m.nest(PassTarget::Function).add(Recorder {
            effect: Effect::Mutates,
            ..Recorder::new("per-function", &trace)
        });
        m.add(Recorder::new("last", &trace));
        let summary = run(&mut m, &mut built).expect("runs");

        let ran = trace.0.lock().unwrap().clone();
        let names: Vec<_> = ran.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            [
                "first",
                "per-function",
                "per-function",
                "per-function",
                "last"
            ]
        );
        // the functions in program order
        let funcs: Vec<usize> = ran
            .iter()
            .filter(|(n, _)| *n == "per-function")
            .map(|&(_, t)| t)
            .collect();
        let mut sorted = funcs.clone();
        sorted.sort_unstable();
        assert_eq!(funcs.len(), 3);
        assert_eq!(funcs, sorted, "targets in program order");
        assert_eq!(
            (summary.passes_run, summary.passes_changed, summary.errors),
            (5, 0, 0)
        );
    }

    #[test]
    fn read_only_passes_over_functions_run_on_threads_with_every_pass_per_target() {
        let mut built = functions(16);
        let trace = Trace::default();
        let mut m = PassManager::new();
        m.threads(4);
        m.nest(PassTarget::Function)
            .add(Recorder::new("a", &trace))
            .add(Recorder::new("b", &trace));
        run(&mut m, &mut built).expect("runs");
        let ran = trace.0.lock().unwrap().clone();
        assert_eq!(ran.len(), 32);
        // on each function `a` ran before `b`, whatever the interleaving between functions
        for target in ran
            .iter()
            .map(|&(_, t)| t)
            .collect::<std::collections::BTreeSet<_>>()
        {
            let order: Vec<_> = ran
                .iter()
                .filter(|&&(_, t)| t == target)
                .map(|&(n, _)| n)
                .collect();
            assert_eq!(order, ["a", "b"]);
        }
    }

    #[test]
    fn a_failing_pass_stops_the_rest_unless_asked_to_keep_going() {
        let trace = Trace::default();
        let failing = |trace: &Trace| Recorder {
            fail_on: Some(0),
            ..Recorder::new("bad", trace)
        };

        let mut built = functions(2);
        let mut m = PassManager::new();
        m.add(failing(&trace));
        m.add(Recorder::new("after", &trace));
        let summary = run(&mut m, &mut built).expect_err("a pass failed");
        assert!(
            trace.0.lock().unwrap().iter().all(|(n, _)| *n == "bad"),
            "stopped: {:?}",
            trace.0.lock().unwrap()
        );
        assert_eq!(summary.passes_run, 1);

        let trace = Trace::default();
        let mut m = PassManager::new();
        m.keep_going(true);
        m.add(failing(&trace));
        m.add(Recorder::new("after", &trace));
        let mut built = functions(2);
        assert!(
            run(&mut m, &mut built).is_err(),
            "still reported as a failure"
        );
        assert_eq!(trace.0.lock().unwrap().len(), 2, "the next pass ran anyway");
    }

    /// Erases every function but the first; reports the change.
    struct EraseAllButFirst;
    impl Pass for EraseAllButFirst {
        fn name(&self) -> &'static str {
            "erase"
        }
        fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
            let funcs: Vec<OpId> = cx.module().body_ops(target).collect();
            let mut editor = cx.edit()?;
            for f in funcs.into_iter().skip(1) {
                // the body of a function has no users outside it
                editor.erase_op(f);
            }
            Ok(())
        }
    }

    #[test]
    fn a_mutating_pass_is_changed_and_a_target_it_erased_is_skipped() {
        let mut built = functions(3);
        let trace = Trace::default();
        let mut m = PassManager::new();
        m.add(EraseAllButFirst);
        m.nest(PassTarget::Function)
            .add(Recorder::new("after", &trace));
        let summary = run(&mut m, &mut built).expect("runs");
        assert_eq!(
            trace.0.lock().unwrap().len(),
            1,
            "only the surviving function"
        );
        assert_eq!(summary.passes_changed, 1);
        assert_eq!(built.module.body_ops(built.module.root).count(), 1);
    }

    #[test]
    fn a_read_only_pass_that_edits_is_stopped() {
        struct Sneaky;
        impl Pass for Sneaky {
            fn name(&self) -> &'static str {
                "sneaky"
            }
            fn effect(&self) -> Effect {
                Effect::ReadOnly
            }
            fn run(&mut self, cx: &mut PassCx<'_>, _: OpId) -> PassResult {
                cx.edit().map(|_| ())
            }
        }
        let mut built = functions(1);
        let mut m = PassManager::new();
        m.add(Sneaky);
        let summary = run(&mut m, &mut built).expect_err("rejected");
        assert_eq!(summary.errors, 1);
    }

    /// Asks for an analysis, then erases a function, then asks again.
    struct Cached {
        runs: Arc<AtomicUsize>,
        preserved: Preserved,
    }
    struct CountOps(usize);
    impl crate::parser::analysis::Analysis for CountOps {
        const INVALIDATED_BY: crate::parser::pass::ChangeSet =
            crate::parser::pass::ChangeSet::STRUCTURE;
        fn name() -> &'static str {
            "count-ops"
        }
        fn compute(cx: &mut crate::parser::analysis::AnalysisCx<'_>, op: OpId) -> PassResult<Self> {
            Ok(CountOps(cx.module().body_ops(op).count()))
        }
    }
    impl Pass for Cached {
        fn name(&self) -> &'static str {
            "cached"
        }
        fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
            let before = cx.analysis::<CountOps>(target)?.0;
            self.runs.fetch_add(1, Ordering::Relaxed);
            let last = cx.module().body_ops(target).last().unwrap();
            cx.edit()?.erase_op(last);
            // the cache sees the edit: the analysis is computed again, and is right
            let after = cx.analysis::<CountOps>(target)?.0;
            assert_eq!((before, after), (3, 2));
            Ok(())
        }
        fn preserved(&self) -> Preserved {
            self.preserved.clone()
        }
    }

    #[test]
    fn analyses_follow_the_edits_of_a_pass() {
        let mut built = functions(3);
        let mut m = PassManager::new();
        m.add(Cached {
            runs: Arc::new(AtomicUsize::new(0)),
            preserved: Preserved::FromLog,
        });
        run(&mut m, &mut built).expect("the assertions inside the pass held");
    }

    #[test]
    fn the_manager_reports_to_instrumentation() {
        use crate::instrument::StatisticsHook;
        struct Counting(Arc<AtomicUsize>);
        impl Instrumentation for Counting {
            fn after_pass(&self, e: &PassEvent<'_>) -> Verdict {
                self.0.fetch_add(1, Ordering::Relaxed);
                assert!(e.module.ops.contains(e.target));
                Verdict::Continue
            }
        }
        let seen = Arc::new(AtomicUsize::new(0));
        let mut built = functions(2);
        let mut m = PassManager::new();
        m.instrument(Counting(seen.clone()));
        m.instrument(StatisticsHook::with_output(std::io::sink()));
        m.nest(PassTarget::Function)
            .add(Recorder::new("x", &Trace::default()));
        run(&mut m, &mut built).unwrap();
        assert_eq!(seen.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_pipeline_from_text_runs() {
        use crate::parser::pass::PassRegistry;
        let trace = Trace::default();
        let mut registry = PassRegistry::new();
        let t = trace.clone();
        registry.register("probe", move || Recorder::new("probe", &t));
        let mut m = PassManager::new();
        m.set_pipeline(Pipeline::parse("probe, func(probe)", &registry).unwrap());
        let mut built = functions(2);
        run(&mut m, &mut built).unwrap();
        assert_eq!(trace.0.lock().unwrap().len(), 3);
    }
}
