use dark_lang_adt::map::FastMap;
use dark_lang_common::index::{Index, checked_index};
use rayon::prelude::*;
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

/// Extension of [`Driver`] enabling deterministic parallel wave execution via `rayon` (frontend-arch.md section 11).
///
/// Parallel-eligible ready tasks execute concurrently with read-only `&self` and per-worker [`Scratch`], returning
/// outputs collected in exact input (`TaskId`) order and committed sequentially via [`commit`](Self::commit).
pub trait ParallelDriver: Driver + Sync
where
    Self::Task: Send,
{
    type Scratch: Send;
    type Output: Send;

    /// Whether `task` is safe to execute concurrently with other parallel tasks in the same wave.
    fn can_parallel(&self, task: &Self::Task) -> bool;

    /// Minimum number of tasks per parallel chunk for waves starting with `task`. Coarse tasks (`Lex`, `Parse`)
    /// return `1`; fine-grained tasks (`Header`, `Check`, `Desugar`) return larger chunks so each worker thread
    /// amortizes `Scratch` setup and keeps its local caches hot.
    fn min_chunk(&self, _task: &Self::Task) -> usize {
        1
    }

    /// Called once sequentially right before dispatching a parallel wave (e.g., to populate shared read-only state).
    fn prepare_wave(&mut self, _stages: &Stages) {}

    /// Initializes thread-local scratch once per chunk slot, reused across waves within a `run_parallel` call.
    fn make_scratch(&self) -> Self::Scratch;

    /// Runs `task` concurrently against read-only `&self` and `&Stages`.
    fn step_parallel(
        &self,
        stages: &Stages,
        task: &mut Self::Task,
        made_for: Key,
        scratch: &mut Self::Scratch,
    ) -> Self::Output;

    /// Commits `output` sequentially in exact `TaskId` order (given a reference to the chunk's `Scratch` so
    /// slab-backed outputs can be read without per-task heap allocations).
    fn commit(
        &mut self,
        task: &mut Self::Task,
        out: Self::Output,
        scratch: &mut Self::Scratch,
        cx: &mut Cx<'_>,
    ) -> Step;

    /// Called after a chunk's outputs have all been committed, to clear per-wave slab buffers while retaining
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
    fn spawn<D: Driver<Task = T>>(&mut self, d: &mut D, producer: Key) -> TaskId {
        let t = TaskId::new(checked_index(self.tasks.len()));
        let task = d.make(&self.stages, producer);
        self.tasks.push(Some(task));
        self.made_for.push(producer);
        self.work.add(t);
        t
    }

    #[inline]
    fn ensure<D: Driver<Task = T>>(&mut self, d: &mut D, key: Key) {
        if self.settled(key) || self.producers.get_raw(key) != UNSEEN {
            return;
        }

        let Some(producer) = d.producer(&self.stages, key) else {
            self.producers.set_raw(key, NO_PRODUCER);
            return;
        };

        if producer == key {
            let t = self.spawn(d, producer);
            self.producers.set_raw(key, t.value());
            return;
        }

        let t = match self.producers.get_task(producer) {
            Some(t) => t,
            None => {
                let t = self.spawn(d, producer);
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

    /// Runs `roots` using parallel waves of ready tasks on `threads` worker threads (`0` = rayon global pool,
    /// `1` = strict single-threaded [`run`](Self::run)). Results are collected and committed in exact `TaskId`
    /// order so observable output is byte-identical to single-threaded execution.
    pub fn run_parallel<D>(&mut self, d: &mut D, roots: &[Key], threads: usize) -> Outcome
    where
        D: ParallelDriver<Task = T> + Send,
        T: Send,
    {
        if threads == 1 {
            return self.run(d, roots);
        }
        dark_lang_common::par::install(threads, || self.run_parallel_in_pool(d, roots))
    }

    fn run_parallel_in_pool<D>(&mut self, d: &mut D, roots: &[Key]) -> Outcome
    where
        D: ParallelDriver<Task = T>,
        T: Send,
    {
        for &k in roots {
            self.ensure(d, k);
        }

        let mut batch: Vec<(TaskId, Key, T)> = Vec::new();
        let mut outputs: Vec<Option<D::Output>> = Vec::new();
        // Persistent per-chunk scratches reused across all waves so worker caches, `Walk` pools, and `SideSlab`s
        // stay warm across park/resume waves.
        let mut scratches: Vec<D::Scratch> = Vec::new();

        loop {
            while let Some(front) = self.work.peek_ready() {
                let front_parallel = self.work.ready_len() >= 2
                    && self.tasks[front.index()].as_ref().is_some_and(|t| d.can_parallel(t));

                if !front_parallel {
                    let t = self.work.pop_ready().expect("ready front");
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
                    self.finish_step(d, t, made_for, task, step);
                    continue;
                }

                // Drain consecutive parallel-eligible tasks in FIFO `TaskId` order.
                batch.clear();
                while let Some(next) = self.work.peek_ready() {
                    if !self.tasks[next.index()].as_ref().is_some_and(|t| d.can_parallel(t)) {
                        break;
                    }
                    let t = self.work.pop_ready().expect("ready");
                    let task = self.tasks[t.index()]
                        .take()
                        .expect("a ready task has its state");
                    batch.push((t, self.made_for[t.index()], task));
                }

                let min_chunk = d.min_chunk(&batch[0].2).max(1);
                let workers = rayon::current_num_threads().max(1);
                // Only pay parallel dispatch overhead when there is enough work for >=2 chunks.
                if batch.len() < min_chunk * 2 {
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
                        self.finish_step(d, t, made_for, task, step);
                    }
                    continue;
                }

                d.prepare_wave(&self.stages);

                // Split into coarse chunks (at most `workers * 2` chunks, each >= `min_chunk`) so every rayon job
                // reuses a persistent `Scratch` with warm local caches & pooled buffers across waves.
                let chunk_size = batch.len().div_ceil(workers * 2).max(min_chunk);
                let num_chunks = batch.len().div_ceil(chunk_size);
                while scratches.len() < num_chunks {
                    scratches.push(d.make_scratch());
                }
                outputs.clear();
                outputs.resize_with(batch.len(), || None);

                let stages = &self.stages;
                let driver: &D = d;
                batch
                    .par_chunks_mut(chunk_size)
                    .zip(outputs.par_chunks_mut(chunk_size))
                    .zip(scratches[..num_chunks].par_iter_mut())
                    .for_each(|((task_chunk, out_chunk), scratch)| {
                        for ((_, made_for, task), slot) in task_chunk.iter_mut().zip(out_chunk.iter_mut()) {
                            *slot = Some(driver.step_parallel(stages, task, *made_for, scratch));
                        }
                    });

                let mut chunk_idx = 0usize;
                let mut in_chunk = 0usize;
                for ((t, made_for, mut task), out) in batch.drain(..).zip(outputs.drain(..)) {
                    let out = out.expect("parallel output");
                    let step = {
                        let mut cx = Cx {
                            stages: &self.stages,
                            work: &mut self.work,
                            task: t,
                            made_for: Some(made_for),
                        };
                        d.commit(&mut task, out, &mut scratches[chunk_idx], &mut cx)
                    };
                    self.steps += 1;
                    self.finish_step(d, t, made_for, task, step);
                    in_chunk += 1;
                    if in_chunk == chunk_size {
                        d.clear_wave_scratch(&mut scratches[chunk_idx]);
                        chunk_idx += 1;
                        in_chunk = 0;
                    }
                }
                if in_chunk > 0 {
                    d.clear_wave_scratch(&mut scratches[chunk_idx]);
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

    #[inline]
    fn finish_step<D: Driver<Task = T>>(&mut self, d: &mut D, t: TaskId, made_for: Key, task: T, step: Step) {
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
