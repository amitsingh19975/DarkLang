use std::collections::VecDeque;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use smallvec::SmallVec;

use crate::ids::TaskId;
use crate::units::Key;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Where {
    Ready,
    Running,
    Parked,
    Done,
    Failed,
}

#[derive(Debug)]
pub struct Parked {
    /// Keys not yet reached.
    pub missing: u16,
    /// Every key it parked on, kept for the stuck report.
    pub keys: SmallVec<[Key; 2]>,
}

#[derive(Default)]
pub struct Worklist {
    ready: VecDeque<TaskId>,
    waiting: FastMap<Key, SmallVec<[TaskId; 2]>>,
    parked: FastMap<TaskId, Parked>,
    place: Vec<Where>,
}

impl Worklist {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, t: TaskId) {
        debug_assert_eq!(t.index(), self.place.len(), "tasks are added in id order");
        self.place.push(Where::Ready);
        self.ready.push_back(t);
    }

    pub fn place(&self, t: TaskId) -> Where {
        self.place[t.index()]
    }

    pub fn pop_ready(&mut self) -> Option<TaskId> {
        let t = self.ready.pop_front()?;
        self.place[t.index()] = Where::Running;
        Some(t)
    }

    pub fn requeue(&mut self, t: TaskId) {
        self.push_ready(t)
    }

    pub fn finish(&mut self, t: TaskId, failed: bool) {
        self.place[t.index()] = if failed { Where::Failed } else { Where::Done };
    }

    fn push_ready(&mut self, t: TaskId) {
        self.place[t.index()] = Where::Ready;
        self.ready.push_back(t);
    }

    pub fn park(&mut self, t: TaskId, keys: &[Key], settled: impl Fn(Key) -> bool) {
        let mut p = Parked {
            missing: 0,
            keys: SmallVec::new(),
        };

        for &k in keys {
            if settled(k) || p.keys.contains(&k) {
                continue;
            }

            self.waiting.entry(k).or_default().push(t);
            p.keys.push(k);
            p.missing += 1;
        }

        if p.missing == 0 {
            self.push_ready(t);
        } else {
            self.place[t.index()] = Where::Parked;
            self.parked.insert(t, p);
        }
    }

    pub fn resolve(&mut self, key: Key) {
        let Some(waiters) = self.waiting.remove(&key) else {
            return;
        };

        for t in waiters {
            let Some(p) = self.parked.get_mut(&t) else {
                continue;
            };

            p.missing -= 1;

            if p.missing == 0 {
                self.parked.remove(&t);
                self.push_ready(t);
            }
        }
    }

    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }

    pub fn has_parked(&self) -> bool {
        !self.parked.is_empty()
    }

    pub fn parked(&self, missing: impl Fn(Key) -> bool) -> Vec<(TaskId, SmallVec<[Key; 2]>)> {
        let mut out: Vec<_> = self
            .parked
            .iter()
            .map(|(&t, p)| (t, p.keys.iter().copied().filter(|&k| missing(k)).collect()))
            .collect();
        out.sort_by_key(|(t, _)| *t);
        out
    }

    pub fn waited_keys(&self) -> Vec<Key> {
        let mut keys: Vec<Key> = self.waiting.keys().copied().collect();
        keys.sort_by_key(|k| (k.unit(), k.stage(), k.generation()));
        keys
    }
}
