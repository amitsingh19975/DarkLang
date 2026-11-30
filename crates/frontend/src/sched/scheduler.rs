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
