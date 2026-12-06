use std::sync::atomic::{AtomicU64, Ordering};

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::{Index, checked_index};
use smallvec::SmallVec;

use super::report::{self, Report};
use super::worklist::{Where, Worklist};
use crate::ids::TaskId;
use crate::units::{EntityStage, FileStage, Key, PackageStage, Stage, Stages, UnitId, UnitKind, stages::Advanced};

#[derive(Debug)]
pub enum Step {
    /// Finished. It should have advanced its unit to the key it was made for; if not, that key is reported.
    Done,
    /// Park until every one of these is reached or failed; the task is stepped again then.
    Wait(SmallVec<[Key; 4]>),
    /// Its time slice is used: back to the end of the ready queue.
    Yield,
    /// It failed (the diagnostics are already recorded). Its unit fails past the stage it reached, so the tasks waiting
    /// on it wake and see `Need::Failed`.
    Fail,
}

impl Step {
    #[inline]
    pub fn wait(key: Key) -> Self {
        Step::Wait(smallvec::smallvec![key])
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Need {
    Ready,
    /// Not yet: return `Step::Wait` with it.
    Wait,
    /// It will never be reached: poison what needed it.
    Failed,
}

pub trait Driver {
    type Task;

    /// The key of the task that brings `key` about, or none if nothing can.
    /// Several keys share one task: a file's stages up to `Parsed` are its parse's, `Declared` and
    /// `Imported` (and its entities' `Declared`) its declare task's. The returned
    /// key names the task, so asking for it twice makes one task.
    fn producer(&self, stages: &Stages, key: Key) -> Option<Key>;

    /// Makes the task named by `producer` (a key `producer` returned).
    fn make(&mut self, stages: &Stages, producer: Key) -> Self::Task;

    /// Runs the task until it is done, fails, yields, or needs a key that is not reached.
    fn step(&mut self, task: &mut Self::Task, cx: &mut Cx<'_>) -> Step;

    /// Nothing can run, and tasks wait on `waited`; `cycles` are the waits that go round (each member with the key it
    /// waits on inside the cycle). Settle what has a default (a literal's type, an `All` barrier, arch 8) by advancing
    /// it through `cx`, or break a cycle by failing a key of it (after reporting it), and return true to go on; false
    /// ends the run with the stuck report.
    fn quiesce(&mut self, _cx: &mut Cx<'_>, _waited: &[Key], _cycles: &[Vec<(TaskId, Key)>]) -> bool {
        false
    }
}

/// Extension of [`Driver`] enabling deterministic parallel work-stealing wave execution via `rayon`
/// (frontend-arch.md section 11).
///
/// Parallel-eligible ready tasks execute concurrently with read-only `&self` and per-worker [`Scratch`] using
/// lock-free work-stealing deques, returning outputs collected in exact input (`TaskId`) order and committed
/// sequentially via [`commit`](Self::commit).
pub trait ParallelDriver: Driver + Sync
where
    Self::Task: Send,
{
    type Scratch: Send;
    type Output: Send;

    /// Whether `task` is safe to execute concurrently with other parallel tasks in the same wave.
    fn can_parallel(&self, task: &Self::Task) -> bool;

    /// Minimum number of tasks per parallel chunk for waves starting with `task`. Coarse tasks (`Lex`, `Parse`)
    /// return `1`; fine-grained tasks (`Header`, `Check`, `Desugar`) return larger chunks so parallel dispatch
    /// overhead is amortized.
    fn min_chunk(&self, _task: &Self::Task) -> usize {
        1
    }

    /// Number of adjacent tasks a worker pops per local deque claim (micro-batch size for cache locality).
    fn work_grain(&self, _task: &Self::Task) -> usize {
        1
    }

    /// Whether `task` uses per-worker [`Scratch`] during `step_parallel`/`commit`. Tasks returning `false`
    /// (e.g. `Lex`, `Parse`, `Size`, `Desugar`) skip scratch allocation and cache syncing completely.
    fn uses_scratch(&self, _task: &Self::Task) -> bool {
        true
    }

    /// Whether a wave starting with `task` should scout its front task sequentially to warm shared dependencies
    /// and caches before parallel fan-out.
    fn should_scout(&self, _stages: &Stages, _task: &Self::Task) -> bool {
        false
    }

    /// Optional dependency tier (`0` runs before `1` when a wave mixes tiers) to avoid intra-wave parks
    /// (e.g. building type/const/trait headers before function/extension headers). Applied identically for
    /// `1T` and `NT` so execution order stays deterministic.
    fn wave_tier(&self, _task: &Self::Task) -> u8 {
        0
    }

    /// Called once sequentially right before dispatching a parallel wave (e.g., to pre-allocate per-file
    /// side tables in parallel, populate shared read-only state, or pre-size commit tables).
    fn prepare_wave(&mut self, _stages: &Stages, _batch: &[(TaskId, Key, Self::Task)]) {}

    /// Called once sequentially right after parallel workers join and before sequential `commit` runs
    /// (e.g., to release temporary disjoint-write handles before `&mut self` commits).
    fn finish_wave(&mut self) {}

    /// Borrows out persistent per-worker scratches cached across `run_parallel` calls.
    fn take_scratches(&mut self) -> Vec<Self::Scratch> {
        Vec::new()
    }

    /// Returns persistent per-worker scratches after `run_parallel` finishes.
    fn put_scratches(&mut self, _scratches: Vec<Self::Scratch>) {}

    /// Initializes thread-local scratch once per worker thread, reused across waves and `run_parallel` calls.
    fn make_scratch(&self) -> Self::Scratch;

    /// Synchronizes newly warmed shared caches into a persistent worker scratch right before a wave.
    fn sync_scratch(&self, _scratch: &mut Self::Scratch) {}

    /// Runs `task` concurrently against read-only `&self` and `&Stages`.
    fn step_parallel(
        &self,
        stages: &Stages,
        task: &mut Self::Task,
        made_for: Key,
        scratch: Option<&mut Self::Scratch>,
    ) -> Self::Output;

    /// Commits `output` sequentially in exact `TaskId` order (given a reference to the executing worker's `Scratch`
    /// so slab-backed outputs can be read without per-task heap allocations).
    fn commit(
        &mut self,
        task: &mut Self::Task,
        out: Self::Output,
        scratch: Option<&mut Self::Scratch>,
        cx: &mut Cx<'_>,
    ) -> Step;

    /// Called after a wave's outputs have all been committed, to clear per-wave slab buffers while retaining
    /// warm caches and capacities for subsequent waves.
    fn clear_wave_scratch(&self, _scratch: &mut Self::Scratch) {}
}

pub struct Cx<'a> {
    stages: &'a Stages,
    work: &'a mut Worklist,
    task: TaskId,
    made_for: Option<Key>,
}

impl Cx<'_> {
    #[inline]
    pub fn stages(&self) -> &Stages {
        self.stages
    }

    /// The running task (`INVALID` in `quiesce`).
    pub fn task(&self) -> TaskId {
        self.task
    }

    /// The key the running task was made for.
    pub fn made_for(&self) -> Option<Key> {
        self.made_for
    }

    #[inline]
    pub fn need(&self, key: Key) -> Need {
        match self.stages.status(key) {
            (true, _) => Need::Ready,
            (false, true) => Need::Failed,
            (false, false) => Need::Wait,
        }
    }

    /// Fails `key` (from `quiesce`): its waiters wake and see `Need::Failed`. False if it already had.
    pub fn fail(&mut self, key: Key) -> bool {
        fail(self.stages, self.work, key)
    }

    #[inline]
    pub fn advance(&mut self, key: Key) -> bool {
        match self.stages.advance(key) {
            Advanced::Moved { from } => {
                for s in from + 1..=key.stage() {
                    self.work.resolve(key.with_stage(s));
                }
                true
            }
            Advanced::Already | Advanced::Stale => false,
        }
    }
}

#[derive(Debug)]
pub enum Outcome {
    /// Nothing is parked, and every root was reached or failed.
    Done,
    /// Nothing can run, and something is left: why.
    Stuck(Report),
}

const FILE_STRIDE: usize = FileStage::LAST as usize + 1;
const ENTITY_STRIDE: usize = EntityStage::LAST as usize + 1;
const PKG_STRIDE: usize = PackageStage::LAST as usize + 1;
const UNSEEN: i32 = -2;
const NO_PRODUCER: i32 = -1;

/// Dense producer table for `gen == 0` keys, with `FastMap` fallback for `gen > 0`.
#[derive(Default)]
struct ProducerMap {
    file: Vec<i32>,
    entity: Vec<i32>,
    pkg: Vec<i32>,
    gen_map: FastMap<Key, i32>,
}

impl ProducerMap {
    #[inline]
    fn dense_slot(key: Key) -> Option<(UnitKind, usize)> {
        if key.generation().0 != 0 {
            return None;
        }
        let stage = key.stage() as usize;
        Some(match key.unit() {
            UnitId::File(f) => (UnitKind::File, f.index() * FILE_STRIDE + stage),
            UnitId::Entity(e) => (UnitKind::Entity, e.index() * ENTITY_STRIDE + stage),
            UnitId::Package(p) => (UnitKind::Package, p.index() * PKG_STRIDE + stage),
        })
    }

    #[inline]
    fn get_raw(&self, key: Key) -> i32 {
        if let Some((kind, slot)) = Self::dense_slot(key) {
            let table = match kind {
                UnitKind::File => &self.file,
                UnitKind::Entity => &self.entity,
                UnitKind::Package => &self.pkg,
            };
            table.get(slot).copied().unwrap_or(UNSEEN)
        } else {
            self.gen_map.get(&key).copied().unwrap_or(UNSEEN)
        }
    }

    #[inline]
    fn set_raw(&mut self, key: Key, val: i32) {
        if let Some((kind, slot)) = Self::dense_slot(key) {
            let table = match kind {
                UnitKind::File => &mut self.file,
                UnitKind::Entity => &mut self.entity,
                UnitKind::Package => &mut self.pkg,
            };
            if slot >= table.len() {
                table.resize(slot + 1, UNSEEN);
            }
            table[slot] = val;
        } else {
            self.gen_map.insert(key, val);
        }
    }

    #[inline]
    fn get_task(&self, key: Key) -> Option<TaskId> {
        let raw = self.get_raw(key);
        (raw >= 0).then(|| TaskId::new(raw))
    }
}

pub struct Scheduler<T> {
    stages: Stages,
    work: Worklist,
    /// The slab: a task's state while it is not running; `None` while running and once finished.
    tasks: Vec<Option<T>>,
    /// Per task, the key it was made for.
    made_for: Vec<Key>,
    /// Key -> producing task (dense O(1) array for `gen == 0`, `FastMap` for `gen > 0`).
    producers: ProducerMap,
    steps: u64,
}

impl<T> Default for Scheduler<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepMode {
    Normal,
    /// Push newly spawned dependencies to the front of `dep_ready` (DFS order during single-task scout).
    DepFront,
    /// Push newly spawned dependencies to the back of `dep_ready` (preserving FIFO `TaskId` order during a probe wave).
    DepBack,
}

impl<T> Scheduler<T> {
    pub fn new() -> Self {
        Scheduler {
            stages: Stages::new(),
            work: Worklist::new(),
            tasks: Vec::new(),
            made_for: Vec::new(),
            producers: ProducerMap::default(),
            steps: 0,
        }
    }

    pub fn stages(&self) -> &Stages {
        &self.stages
    }

    /// Tasks made so far.
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// Steps run so far (a task stepped twice counts twice).
    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn place(&self, t: TaskId) -> Where {
        self.work.place(t)
    }

    pub fn made_for(&self, t: TaskId) -> Key {
        self.made_for[t.index()]
    }

    #[inline]
    fn settled(&self, key: Key) -> bool {
        self.stages.settled(key)
    }

    #[inline]
    fn spawn<D: Driver<Task = T>>(&mut self, d: &mut D, producer: Key, dep_mode: DepMode) -> TaskId {
        let t = TaskId::new(checked_index(self.tasks.len()));
        let task = d.make(&self.stages, producer);
        self.tasks.push(Some(task));
        self.made_for.push(producer);
        match dep_mode {
            DepMode::Normal => self.work.add(t),
            DepMode::DepFront => self.work.add_dep(t),
            DepMode::DepBack => self.work.add_dep_back(t),
        }
        t
    }

    #[inline]
    fn ensure<D: Driver<Task = T>>(&mut self, d: &mut D, key: Key) {
        self.ensure_inner(d, key, DepMode::Normal);
    }

    #[inline]
    fn ensure_inner<D: Driver<Task = T>>(&mut self, d: &mut D, key: Key, dep_mode: DepMode) {
        if self.settled(key) || self.producers.get_raw(key) != UNSEEN {
            return;
        }

        let Some(producer) = d.producer(&self.stages, key) else {
            self.producers.set_raw(key, NO_PRODUCER);
            return;
        };

        if producer == key {
            let t = self.spawn(d, producer, dep_mode);
            self.producers.set_raw(key, t.value());
            return;
        }

        let t = match self.producers.get_task(producer) {
            Some(t) => t,
            None => {
                let t = self.spawn(d, producer, dep_mode);
                self.producers.set_raw(producer, t.value());
                t
            }
        };
        self.producers.set_raw(key, t.value());
    }

    pub fn run<D: Driver<Task = T>>(&mut self, d: &mut D, roots: &[Key]) -> Outcome {
        for &k in roots {
            self.ensure(d, k);
        }

        loop {
            while let Some(t) = self.work.pop_ready() {
                let mut task = self.tasks[t.index()]
                    .take()
                    .expect("a ready task has its state");

                let made_for = self.made_for[t.index()];
                let step = {
                    let mut cx = Cx {
                        stages: &self.stages,
                        work: &mut self.work,
                        task: t,
                        made_for: Some(made_for),
                    };
                    d.step(&mut task, &mut cx)
                };

                self.steps += 1;

                match step {
                    Step::Done => self.work.finish(t, false),
                    Step::Fail => {
                        self.work.finish(t, true);
                        fail(&self.stages, &mut self.work, made_for);
                    }
                    Step::Yield => {
                        self.tasks[t.index()] = Some(task);
                        self.work.requeue(t);
                    }
                    Step::Wait(keys) => {
                        self.tasks[t.index()] = Some(task);
                        for &k in &keys {
                            self.ensure(d, k);
                        }
                        let stages = &self.stages;
                        self.work.park(t, &keys, |k| stages.settled(k));
                    }
                }
            }

            if self.work.has_parked() {
                let waited = self.work.waited_keys();
                let cycles = self.report(&[]).cycles;
                let mut cx = Cx {
                    stages: &self.stages,
                    work: &mut self.work,
                    task: TaskId::INVALID,
                    made_for: None,
                };
                if d.quiesce(&mut cx, &waited, &cycles) && self.work.has_ready() {
                    continue;
                }
            }

            let unreached: Vec<Key> = roots
                .iter()
                .copied()
                .filter(|&k| !self.settled(k))
                .collect();
            if !self.work.has_parked() && unreached.is_empty() {
                return Outcome::Done;
            }
            return Outcome::Stuck(self.report(&unreached));
        }
    }

    /// Runs `roots` using deterministic work-stealing waves of ready tasks on `threads` worker threads
    /// (`0` = rayon global pool, `1` = single-threaded with identical wave scouting). Results are collected and
    /// committed in exact `TaskId` order so observable output is byte-identical across all thread counts.
    pub fn run_parallel<D>(&mut self, d: &mut D, roots: &[Key], threads: usize) -> Outcome
    where
        D: ParallelDriver<Task = T> + Send,
        T: Send,
    {
        if threads == 1 {
            return self.run_waves(d, roots, false);
        }
        dark_lang_common::par::install(threads, || self.run_waves(d, roots, true))
    }

    fn run_waves<D>(&mut self, d: &mut D, roots: &[Key], parallel: bool) -> Outcome
    where
        D: ParallelDriver<Task = T>,
        T: Send,
    {
        for &k in roots {
            self.ensure(d, k);
        }

        let mut batch: Vec<(TaskId, Key, T)> = Vec::new();
        let mut keep: Vec<(TaskId, Key, T)> = Vec::new();
        // Higher-tier tasks held aside until all lower-tier tasks (and anything they wake) finish.
        // Indexed by tier (`1..`); drained lowest-tier-first whenever `work.ready` empties.
        let mut tier_deferred: [Vec<(TaskId, Key, T)>; 4] = Default::default();
        let mut outputs: Vec<Option<D::Output>> = Vec::new();
        let mut owners: Vec<u16> = Vec::new();
        let mut deques: Vec<WorkDeque> = Vec::new();
        // Persistent per-worker scratches borrowed from the driver so worker caches, `Walk` pools, and
        // `SideSlab`s stay warm across waves and across separate `run_parallel` calls.
        let mut scratches: Vec<D::Scratch> = if parallel { d.take_scratches() } else { Vec::new() };
        // Adaptive wave ramp-up for scoutable waves: `1` (single-task scout) -> up to `5` sequential 16-task
        // probe waves (catching secondary shared `core`/`std` dependencies and warming `Session::check_caches`
        // without paying rayon wakeup overhead or getting trapped on per-file dependencies) -> `usize::MAX`.
        const MAX_PROBES: usize = 8;
        let mut wave_limit: usize = 1;
        let mut probes_left: usize = MAX_PROBES;
        let mut scout_failures = 0usize;

        let outcome = loop {
            while let Some(front) = self.work.peek_ready() {
                let front_eligible = self.work.ready_len() >= 2
                    && self.tasks[front.index()]
                        .as_ref()
                        .is_some_and(|t| d.can_parallel(t));

                if !front_eligible {
                    let t = self.work.pop_ready().expect("ready front");
                    let mut task = self.tasks[t.index()]
                        .take()
                        .expect("a ready task has its state");
                    let made_for = self.made_for[t.index()];
                    let drain_new_deps = !d.should_scout(&self.stages, &task) && self.work.has_ready();
                    let step = {
                        let mut cx = Cx {
                            stages: &self.stages,
                            work: &mut self.work,
                            task: t,
                            made_for: Some(made_for),
                        };
                        d.step(&mut task, &mut cx)
                    };
                    self.steps += 1;
                    let dep_watermark = self.tasks.len();
                    let mode = if drain_new_deps { DepMode::DepFront } else { DepMode::Normal };
                    self.finish_step(d, t, made_for, task, step, mode);
                    if drain_new_deps && self.work.has_dep() {
                        self.drain_deps(d, t, dep_watermark);
                    }
                    wave_limit = 1;
                    probes_left = MAX_PROBES;
                    scout_failures = 0;
                    continue;
                }

                let want_scout = self.tasks[front.index()]
                    .as_ref()
                    .is_some_and(|t| d.should_scout(&self.stages, t));

                // Stage 1 (limit == 1): Scout the front task sequentially with dep-priority so primary shared
                // dependencies (e.g. `core` types/operators) and `Session::check_caches` settle once.
                if want_scout && wave_limit == 1 && scout_failures < 2 {
                    let t0 = self.work.pop_ready().expect("ready front");
                    let place = self.run_scout(d, t0);
                    match place {
                        Where::Done => {
                            wave_limit = 16;
                            probes_left = MAX_PROBES;
                            scout_failures = 0;
                        }
                        Where::Failed => {
                            scout_failures += 1;
                        }
                        _ => {
                            wave_limit = 16;
                            probes_left = MAX_PROBES;
                        }
                    }
                    continue;
                }

                // Drain consecutive parallel-eligible tasks in FIFO `TaskId` order, capped at `wave_limit`
                // while probing a scoutable wave (only when more tasks remain behind the probe window).
                let cap = if want_scout { wave_limit } else { usize::MAX };
                let probing = cap < usize::MAX && self.work.ready_len() > cap;
                let dep_mode = if probing { DepMode::DepBack } else { DepMode::Normal };
                batch.clear();
                while batch.len() < cap
                    && let Some(next) = self.work.peek_ready()
                {
                    let ok = self.tasks[next.index()]
                        .as_ref()
                        .is_some_and(|t| d.can_parallel(t));
                    if !ok {
                        break;
                    }
                    let t = self.work.pop_ready().expect("ready");
                    let task = self.tasks[t.index()]
                        .take()
                        .expect("a ready task has its state");
                    batch.push((t, self.made_for[t.index()], task));
                }

                // On initial large mixed waves, if `batch` mixes dependency tiers (e.g. type headers, extensions,
                // and function headers), stable-partition so only the lowest tier runs now and higher tiers wait in
                // `tier_deferred` until `work.ready` completely drains. Skip splitting while `tier_deferred` is
                // already populated so newly-spawned cross-tier dependencies (e.g. a `core` type-constructor `fn`
                // needed by a tier-0 struct) run immediately instead of getting deferred behind their waiters.
                // Applied identically for `1T` and `NT`.
                let mut split_tiers = false;
                if !probing && batch.len() >= 64 && tier_deferred.iter().all(Vec::is_empty) {
                    let mut min_tier = u8::MAX;
                    let mut max_tier = 0u8;
                    for (_, _, task) in &batch {
                        let tier = d.wave_tier(task);
                        min_tier = min_tier.min(tier);
                        max_tier = max_tier.max(tier);
                    }
                    if min_tier < max_tier {
                        split_tiers = true;
                        keep.clear();
                        for item in batch.drain(..) {
                            let tier = d.wave_tier(&item.2);
                            if tier == min_tier {
                                keep.push(item);
                            } else {
                                let bucket = (tier as usize).min(tier_deferred.len() - 1);
                                tier_deferred[bucket].push(item);
                            }
                        }
                        std::mem::swap(&mut batch, &mut keep);
                    }
                }

                let min_chunk = d.min_chunk(&batch[0].2).max(1);
                let dep_watermark = self.tasks.len();
                let mut any_parked = false;
                // Run sequentially when disabled, probing (tiny window that warms `Session::check_caches`),
                // or too small to amortize parallel dispatch.
                if !parallel || probing || batch.len() < min_chunk * 2 {
                    for (t, made_for, mut task) in batch.drain(..) {
                        let step = {
                            let mut cx = Cx {
                                stages: &self.stages,
                                work: &mut self.work,
                                task: t,
                                made_for: Some(made_for),
                            };
                            d.step(&mut task, &mut cx)
                        };
                        self.steps += 1;
                        any_parked |= matches!(step, Step::Wait(_));
                        self.finish_step(d, t, made_for, task, step, dep_mode);
                    }
                } else {
                    let batch_len = batch.len();
                    d.prepare_wave(&self.stages, &batch);

                    let uses_scratch = batch.iter().any(|(_, _, t)| d.uses_scratch(t));
                    let workers = rayon::current_num_threads().max(1);
                    let w_count = workers.min(batch_len / min_chunk).max(1);
                    let grain = d.work_grain(&batch[0].2).max(1) as u32;

                    if uses_scratch {
                        while scratches.len() < w_count {
                            scratches.push(d.make_scratch());
                        }
                    }

                    // Partition `[0, batch_len)` contiguously across `w_count` per-worker work-stealing deques
                    // (preserving per-file cache locality on local pops while letting fast cores steal halves from
                    // slower cores).
                    deques.clear();
                    let base = batch_len / w_count;
                    let rem = batch_len % w_count;
                    let mut cursor = 0u32;
                    for w in 0..w_count {
                        let len = (base + usize::from(w < rem)) as u32;
                        deques.push(WorkDeque::new(cursor, cursor + len));
                        cursor += len;
                    }
                    debug_assert_eq!(cursor as usize, batch_len);

                    outputs.clear();
                    outputs.resize_with(batch_len, || None);
                    owners.clear();
                    owners.resize(batch_len, 0);

                    let stages = &self.stages;
                    let driver: &D = d;
                    let deques_ref: &[WorkDeque] = &deques;
                    let slices = WaveSlices::new(&mut batch, &mut outputs, &mut owners);
                    let slices_ref = &slices;

                    rayon::scope(|scope| {
                        if uses_scratch {
                            let mut scratch_iter = scratches[..w_count].iter_mut();
                            let first_scratch = scratch_iter.next().expect("w_count >= 1");
                            for (w, scratch) in (1..w_count).zip(scratch_iter) {
                                scope.spawn(move |_| {
                                    run_worker(w, grain, deques_ref, slices_ref, driver, stages, Some(scratch));
                                });
                            }
                            run_worker(0, grain, deques_ref, slices_ref, driver, stages, Some(first_scratch));
                        } else {
                            for w in 1..w_count {
                                scope.spawn(move |_| {
                                    run_worker(w, grain, deques_ref, slices_ref, driver, stages, None);
                                });
                            }
                            run_worker(0, grain, deques_ref, slices_ref, driver, stages, None);
                        }
                    });
                    slices.assert_all_visited();
                    d.finish_wave();

                    for ((t, made_for, mut task), (out, owner)) in
                        batch.drain(..).zip(outputs.drain(..).zip(owners.iter().copied()))
                    {
                        let out = out.expect("parallel output");
                        let scratch = uses_scratch.then(|| &mut scratches[owner as usize]);
                        let step = {
                            let mut cx = Cx {
                                stages: &self.stages,
                                work: &mut self.work,
                                task: t,
                                made_for: Some(made_for),
                            };
                            d.commit(&mut task, out, scratch, &mut cx)
                        };
                        self.steps += 1;
                        any_parked |= matches!(step, Step::Wait(_));
                        self.finish_step(d, t, made_for, task, step, dep_mode);
                    }
                    if uses_scratch {
                        for s in &mut scratches[..w_count] {
                            d.clear_wave_scratch(s);
                        }
                    }
                }

                // If a probe wave spawned dependencies, resolve their transitive chain immediately before
                // unleashing the remaining wave; cap consecutive probe waves so intra-file dependencies can
                // never trap the scheduler in repeated tiny waves.
                if probing {
                    if self.work.has_dep() {
                        self.drain_deps(d, TaskId::INVALID, dep_watermark);
                    }
                    probes_left = probes_left.saturating_sub(1);
                    if !any_parked {
                        if wave_limit == 16 && self.work.ready_len() >= 256 {
                            wave_limit = 32;
                        } else {
                            wave_limit = usize::MAX;
                        }
                    } else if probes_left == 0 {
                        wave_limit = usize::MAX;
                    }
                } else if any_parked || split_tiers {
                    wave_limit = 1;
                    probes_left = MAX_PROBES;
                    scout_failures = 0;
                }
            }

            // Re-inject the next lowest deferred tier once `ready` has completely drained.
            if let Some(bucket) = tier_deferred.iter_mut().find(|b| !b.is_empty()) {
                for (t, _, task) in bucket.drain(..) {
                    self.tasks[t.index()] = Some(task);
                    self.work.put_back_ready(t);
                }
                wave_limit = 1;
                probes_left = MAX_PROBES;
                scout_failures = 0;
                continue;
            }

            if self.work.has_parked() {
                let waited = self.work.waited_keys();
                let cycles = self.report(&[]).cycles;
                let mut cx = Cx {
                    stages: &self.stages,
                    work: &mut self.work,
                    task: TaskId::INVALID,
                    made_for: None,
                };
                if d.quiesce(&mut cx, &waited, &cycles) && self.work.has_ready() {
                    wave_limit = 1;
                    probes_left = MAX_PROBES;
                    scout_failures = 0;
                    continue;
                }
            }

            let unreached: Vec<Key> = roots
                .iter()
                .copied()
                .filter(|&k| !self.settled(k))
                .collect();
            if !self.work.has_parked() && unreached.is_empty() {
                break Outcome::Done;
            }
            break Outcome::Stuck(self.report(&unreached));
        };

        if parallel {
            d.put_scratches(scratches);
        }
        outcome
    }

    /// Drains all tasks currently in `dep_ready` (and any transitive dependencies they spawn) sequentially
    /// before resuming the main `ready` queue. `watermark` is `self.tasks.len()` captured before the tasks
    /// in `dep_ready` were created so waking any of them re-enters `dep_ready` instead of `ready`.
    fn drain_deps<D: Driver<Task = T>>(&mut self, d: &mut D, owner: TaskId, watermark: usize) {
        self.work.set_scout(Some((owner, watermark)));
        while let Some(t) = self.work.pop_dep() {
            let mut task = self.tasks[t.index()]
                .take()
                .expect("a ready task has its state");
            let made_for = self.made_for[t.index()];
            let step = {
                let mut cx = Cx {
                    stages: &self.stages,
                    work: &mut self.work,
                    task: t,
                    made_for: Some(made_for),
                };
                d.step(&mut task, &mut cx)
            };
            self.steps += 1;
            self.finish_step(d, t, made_for, task, step, DepMode::DepFront);
        }
        self.work.set_scout(None);
    }

    /// Runs `scout` and its newly spawned transitive dependency chain to completion (or until it waits on
    /// something already outside the scout chain), leaving all other tasks in `ready` untouched.
    fn run_scout<D: Driver<Task = T>>(&mut self, d: &mut D, scout: TaskId) -> Where {
        let watermark = self.tasks.len();
        self.work.set_scout(Some((scout, watermark)));

        let mut cur = Some(scout);
        while let Some(t) = cur {
            let mut task = self.tasks[t.index()]
                .take()
                .expect("a ready task has its state");
            let made_for = self.made_for[t.index()];
            let step = {
                let mut cx = Cx {
                    stages: &self.stages,
                    work: &mut self.work,
                    task: t,
                    made_for: Some(made_for),
                };
                d.step(&mut task, &mut cx)
            };
            self.steps += 1;
            self.finish_step(d, t, made_for, task, step, DepMode::DepFront);
            cur = self.work.pop_dep();
        }

        self.work.set_scout(None);
        self.work.place(scout)
    }

    #[inline]
    fn finish_step<D: Driver<Task = T>>(
        &mut self,
        d: &mut D,
        t: TaskId,
        made_for: Key,
        task: T,
        step: Step,
        dep_mode: DepMode,
    ) {
        match step {
            Step::Done => self.work.finish(t, false),
            Step::Fail => {
                self.work.finish(t, true);
                fail(&self.stages, &mut self.work, made_for);
            }
            Step::Yield => {
                self.tasks[t.index()] = Some(task);
                self.work.requeue(t);
            }
            Step::Wait(keys) => {
                self.tasks[t.index()] = Some(task);
                match dep_mode {
                    DepMode::DepFront => {
                        for &k in keys.iter().rev() {
                            self.ensure_inner(d, k, DepMode::DepFront);
                        }
                    }
                    DepMode::DepBack => {
                        for &k in &keys {
                            self.ensure_inner(d, k, DepMode::DepBack);
                        }
                    }
                    DepMode::Normal => {
                        for &k in &keys {
                            self.ensure_inner(d, k, DepMode::Normal);
                        }
                    }
                }
                let stages = &self.stages;
                self.work.park(t, &keys, |k| stages.settled(k));
            }
        }
    }

    fn report(&self, roots: &[Key]) -> Report {
        let parked = self.work.parked(|k| !self.settled(k));
        report::build(
            &parked,
            roots,
            |k| self.producers.get_task(k),
            |t| self.work.place(t),
        )
    }
}

/// `key` can't be reached: its stage and every later one of its unit resolve as failed, waking their waiters.
fn fail(stages: &Stages, work: &mut Worklist, key: Key) -> bool {
    if !stages.fail(key) {
        return false;
    }
    let unit = key.unit();
    let reached = stages.stage(unit);
    for s in reached + 1..=unit.kind().last_stage() {
        work.resolve(key.with_stage(s));
    }
    true
}

#[inline(always)]
fn pack_range(head: u32, tail: u32) -> u64 {
    (head as u64) | ((tail as u64) << 32)
}

#[inline(always)]
fn unpack_range(v: u64) -> (u32, u32) {
    (v as u32, (v >> 32) as u32)
}

/// Cache-line-padded lock-free work-stealing deque over a contiguous index range `[head, tail)` in a wave.
///
/// Every index `i in 0..batch_len` belongs to at most one worker's `[head, tail)` at any instant. The owning
/// worker pops from `head` in cache-friendly micro-batches; idle thieves find the victim with the largest
/// remaining range and steal half from `tail` via a single 64-bit CAS. Because popped/stolen ranges are
/// strictly disjoint and never returned within a wave, no non-empty `(head, tail)` state can repeat (ABA-free).
#[repr(align(64))]
struct WorkDeque {
    state: AtomicU64,
}

impl WorkDeque {
    #[inline]
    fn new(head: u32, tail: u32) -> Self {
        WorkDeque { state: AtomicU64::new(pack_range(head, tail)) }
    }

    #[inline]
    fn pop_local(&self, grain: u32) -> Option<(u32, u32)> {
        let mut cur = self.state.load(Ordering::Relaxed);
        loop {
            let (h, t) = unpack_range(cur);
            if h >= t {
                return None;
            }
            let take = grain.min(t - h);
            let next = pack_range(h + take, t);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::Acquire, Ordering::Relaxed)
            {
                Ok(_) => return Some((h, h + take)),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Publishes a freshly stolen sub-range into this worker's own (currently empty) deque so other idle
    /// workers can also steal from it in `O(log W)` rounds.
    #[inline]
    fn publish_stolen(&self, head: u32, tail: u32) {
        self.state.store(pack_range(head, tail), Ordering::Release);
    }

    #[inline]
    fn steal_half(&self) -> Option<(u32, u32)> {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let (h, t) = unpack_range(cur);
            let rem = t.saturating_sub(h);
            if rem == 0 {
                return None;
            }
            let steal_n = (rem / 2).max(1);
            let new_t = t - steal_n;
            let next = pack_range(h, new_t);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Some((new_t, t)),
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Scans all other workers' deques and steals half of the largest remaining range.
fn try_steal(deques: &[WorkDeque], me: usize) -> Option<(u32, u32)> {
    let n = deques.len();
    loop {
        let mut best_idx = usize::MAX;
        let mut best_rem = 0u32;
        for offset in 1..n {
            let v = (me + offset) % n;
            let (h, t) = unpack_range(deques[v].state.load(Ordering::Relaxed));
            let rem = t.saturating_sub(h);
            if rem > best_rem {
                best_rem = rem;
                best_idx = v;
            }
        }
        if best_idx == usize::MAX {
            return None;
        }
        if let Some(range) = deques[best_idx].steal_half() {
            return Some(range);
        }
        std::hint::spin_loop();
    }
}

/// Disjoint-index parallel access to the wave's `batch`, `outputs`, and `owners` slices.
///
/// Safety invariant: every index `idx in 0..len` is claimed by exactly one worker via [`WorkDeque`] before
/// [`exec`](Self::exec) touches `idx`, so no two threads ever alias the same element.
struct WaveSlices<'a, T, O> {
    batch: *mut (TaskId, Key, T),
    outputs: *mut Option<O>,
    owners: *mut u16,
    len: usize,
    #[cfg(debug_assertions)]
    visited: Vec<std::sync::atomic::AtomicU8>,
    _marker: std::marker::PhantomData<&'a mut [(TaskId, Key, T)]>,
}

// SAFETY: `WaveSlices` is only accessed at disjoint indices uniquely owned by each worker via `WorkDeque`,
// and `T: Send`, `O: Send`.
unsafe impl<T: Send, O: Send> Sync for WaveSlices<'_, T, O> {}

impl<'a, T: Send, O: Send> WaveSlices<'a, T, O> {
    fn new(batch: &'a mut [(TaskId, Key, T)], outputs: &'a mut [Option<O>], owners: &'a mut [u16]) -> Self {
        let len = batch.len();
        debug_assert_eq!(outputs.len(), len);
        debug_assert_eq!(owners.len(), len);
        WaveSlices {
            batch: batch.as_mut_ptr(),
            outputs: outputs.as_mut_ptr(),
            owners: owners.as_mut_ptr(),
            len,
            #[cfg(debug_assertions)]
            visited: (0..len).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Executes `batch[idx]` on worker `worker_id` and records its output and owner.
    ///
    /// # Safety
    /// Caller must have uniquely claimed `idx < self.len` from [`WorkDeque`] so no other thread accesses `idx`.
    #[inline]
    unsafe fn exec<D>(&self, idx: usize, worker_id: usize, driver: &D, stages: &Stages, scratch: Option<&mut D::Scratch>)
    where
        D: ParallelDriver<Task = T, Output = O>,
    {
        debug_assert!(idx < self.len);
        #[cfg(debug_assertions)]
        assert_eq!(
            self.visited[idx].fetch_add(1, Ordering::Relaxed),
            0,
            "work-stealing deque double-executed index {idx}"
        );
        // SAFETY: `idx < self.len` and no other thread accesses `idx`.
        let (_, made_for, task) = unsafe { &mut *self.batch.add(idx) };
        let out = driver.step_parallel(stages, task, *made_for, scratch);
        // SAFETY: `idx < self.len` and no other thread accesses `idx`.
        unsafe {
            *self.outputs.add(idx) = Some(out);
            *self.owners.add(idx) = worker_id as u16;
        }
    }

    #[inline]
    fn assert_all_visited(&self) {
        #[cfg(debug_assertions)]
        for (idx, v) in self.visited.iter().enumerate() {
            assert_eq!(v.load(Ordering::Relaxed), 1, "work-stealing deque missed index {idx}");
        }
    }
}

fn run_worker<D>(
    w: usize,
    grain: u32,
    deques: &[WorkDeque],
    slices: &WaveSlices<'_, D::Task, D::Output>,
    driver: &D,
    stages: &Stages,
    mut scratch: Option<&mut D::Scratch>,
) where
    D: ParallelDriver,
    D::Task: Send,
{
    if let Some(s) = scratch.as_deref_mut() {
        driver.sync_scratch(s);
    }
    while let Some((lo, hi)) = deques[w].pop_local(grain).or_else(|| {
        let (slo, shi) = try_steal(deques, w)?;
        let take = grain.min(shi - slo);
        if slo + take < shi {
            deques[w].publish_stolen(slo + take, shi);
        }
        Some((slo, slo + take))
    }) {
        for idx in lo as usize..hi as usize {
            // SAFETY: `[lo, hi)` was uniquely claimed from `deques` by worker `w`.
            unsafe {
                slices.exec(idx, w, driver, stages, scratch.as_deref_mut());
            }
        }
    }
}
