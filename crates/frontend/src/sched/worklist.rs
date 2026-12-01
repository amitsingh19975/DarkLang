use std::collections::VecDeque;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use smallvec::SmallVec;

use crate::ids::TaskId;
use crate::units::{EntityStage, FileStage, Key, PackageStage, Stage, UnitId, UnitKind};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Where {
    Ready,
    Running,
    Parked,
    Done,
    Failed,
}

#[derive(Debug, Default)]
pub struct Parked {
    /// Keys not yet reached.
    pub missing: u16,
    /// Every key it parked on, kept for the stuck report.
    pub keys: SmallVec<[Key; 2]>,
}

const NONE: u32 = u32::MAX;
const FILE_STRIDE: usize = FileStage::LAST as usize + 1;
const ENTITY_STRIDE: usize = EntityStage::LAST as usize + 1;
const PKG_STRIDE: usize = PackageStage::LAST as usize + 1;

/// Intrusive waiter-list node (8 bytes, zero per-key heap allocation).
#[derive(Clone, Copy)]
struct WaitNode {
    task: TaskId,
    next: u32,
}

#[derive(Default)]
pub struct Worklist {
    ready: VecDeque<TaskId>,
    /// High-priority queue used while scouting a wave's first task so its transitive dependencies settle
    /// before fanning out the remaining wave (eliminates thundering-herd parks on shared `core` dependencies).
    dep_ready: VecDeque<TaskId>,
    /// Active scout routing: `(scout_task, dep_watermark)`. While `Some`, waking `scout_task` or any task with
    /// `id >= dep_watermark` routes to `dep_ready` instead of `ready`.
    scout: Option<(TaskId, usize)>,
    /// Flat intrusive linked-list pool of `(task, next)` wait edges.
    wait_nodes: Vec<WaitNode>,
    /// Dense waiter list heads for `gen == 0` keys (indexed by `unit_id * STRIDE + stage`), avoiding hashing.
    file_heads: Vec<u32>,
    entity_heads: Vec<u32>,
    pkg_heads: Vec<u32>,
    /// Fallback waiter heads for `gen > 0` keys.
    gen_heads: FastMap<Key, u32>,
    /// Per-task parked state, indexed densely by `TaskId` (no hash map on park/resolve).
    parked: Vec<Parked>,
    parked_count: usize,
    place: Vec<Where>,
}

impl Worklist {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn set_scout(&mut self, scout: Option<(TaskId, usize)>) {
        self.scout = scout;
    }

    #[inline]
    pub fn add(&mut self, t: TaskId) {
        debug_assert_eq!(t.index(), self.place.len(), "tasks are added in id order");
        self.place.push(Where::Ready);
        self.parked.push(Parked::default());
        self.ready.push_back(t);
    }

    #[inline]
    pub fn add_dep(&mut self, t: TaskId) {
        debug_assert_eq!(t.index(), self.place.len(), "tasks are added in id order");
        self.place.push(Where::Ready);
        self.parked.push(Parked::default());
        self.dep_ready.push_front(t);
    }

    #[inline]
    pub fn add_dep_back(&mut self, t: TaskId) {
        debug_assert_eq!(t.index(), self.place.len(), "tasks are added in id order");
        self.place.push(Where::Ready);
        self.parked.push(Parked::default());
        self.dep_ready.push_back(t);
    }

    #[inline]
    pub fn pop_dep(&mut self) -> Option<TaskId> {
        let t = self.dep_ready.pop_front()?;
        self.place[t.index()] = Where::Running;
        Some(t)
    }

    #[inline]
    pub fn has_dep(&self) -> bool {
        !self.dep_ready.is_empty()
    }

    #[inline]
    pub fn place(&self, t: TaskId) -> Where {
        self.place[t.index()]
    }

    #[inline]
    pub fn peek_ready(&self) -> Option<TaskId> {
        self.ready.front().copied()
    }

    #[inline]
    pub fn ready_len(&self) -> usize {
        self.ready.len()
    }

    #[inline]
    pub fn pop_ready(&mut self) -> Option<TaskId> {
        let t = self.ready.pop_front()?;
        self.place[t.index()] = Where::Running;
        Some(t)
    }

    #[inline]
    pub fn requeue(&mut self, t: TaskId) {
        self.push_ready(t)
    }

    /// Returns a not-yet-run task to the front of `ready` (used when deferring a higher-tier wave slice).
    #[inline]
    pub fn put_front_ready(&mut self, t: TaskId) {
        self.place[t.index()] = Where::Ready;
        self.ready.push_front(t);
    }

    /// Returns a not-yet-run task to the back of `ready` (used after a lower-tier wave commits so tasks woken
    /// by the lower tier run before the deferred higher tier).
    #[inline]
    pub fn put_back_ready(&mut self, t: TaskId) {
        self.place[t.index()] = Where::Ready;
        self.ready.push_back(t);
    }

    #[inline]
    pub fn finish(&mut self, t: TaskId, failed: bool) {
        self.place[t.index()] = if failed { Where::Failed } else { Where::Done };
    }

    #[inline]
    fn push_ready(&mut self, t: TaskId) {
        self.place[t.index()] = Where::Ready;
        if let Some((scout, watermark)) = self.scout
            && (t == scout || t.index() >= watermark)
        {
            self.dep_ready.push_front(t);
        } else {
            self.ready.push_back(t);
        }
    }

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
    fn push_waiter(&mut self, key: Key, task: TaskId) {
        let node_idx = self.wait_nodes.len() as u32;
        if let Some((kind, slot)) = Self::dense_slot(key) {
            let table = match kind {
                UnitKind::File => &mut self.file_heads,
                UnitKind::Entity => &mut self.entity_heads,
                UnitKind::Package => &mut self.pkg_heads,
            };
            if slot >= table.len() {
                table.resize(slot + 1, NONE);
            }
            let prev = table[slot];
            table[slot] = node_idx;
            self.wait_nodes.push(WaitNode { task, next: prev });
        } else {
            let entry = self.gen_heads.entry(key).or_insert(NONE);
            let prev = *entry;
            *entry = node_idx;
            self.wait_nodes.push(WaitNode { task, next: prev });
        }
    }

    #[inline]
    fn take_waiters(&mut self, key: Key) -> u32 {
        if let Some((kind, slot)) = Self::dense_slot(key) {
            let table = match kind {
                UnitKind::File => &mut self.file_heads,
                UnitKind::Entity => &mut self.entity_heads,
                UnitKind::Package => &mut self.pkg_heads,
            };
            match table.get_mut(slot) {
                Some(head) => std::mem::replace(head, NONE),
                None => NONE,
            }
        } else {
            self.gen_heads.remove(&key).unwrap_or(NONE)
        }
    }

    #[inline]
    fn has_waiters(&self, key: Key) -> bool {
        if let Some((kind, slot)) = Self::dense_slot(key) {
            let table = match kind {
                UnitKind::File => &self.file_heads,
                UnitKind::Entity => &self.entity_heads,
                UnitKind::Package => &self.pkg_heads,
            };
            table.get(slot).is_some_and(|&h| h != NONE)
        } else {
            self.gen_heads.contains_key(&key)
        }
    }

    pub fn park(&mut self, t: TaskId, keys: &[Key], settled: impl Fn(Key) -> bool) {
        let idx = t.index();
        // Fast path for the common single-key wait.
        if let &[k] = keys {
            if settled(k) {
                self.push_ready(t);
                return;
            }
            let p = &mut self.parked[idx];
            p.keys.clear();
            p.keys.push(k);
            p.missing = 1;
            self.push_waiter(k, t);
            self.place[idx] = Where::Parked;
            self.parked_count += 1;
            return;
        }

        let mut added: SmallVec<[Key; 4]> = SmallVec::new();
        for &k in keys {
            if settled(k) || added.contains(&k) {
                continue;
            }
            added.push(k);
        }

        if added.is_empty() {
            self.push_ready(t);
            return;
        }

        for &k in &added {
            self.push_waiter(k, t);
        }
        let p = &mut self.parked[idx];
        p.keys.clear();
        p.keys.extend_from_slice(&added);
        p.missing = added.len() as u16;
        self.place[idx] = Where::Parked;
        self.parked_count += 1;
    }

    #[inline]
    pub fn resolve(&mut self, key: Key) {
        let head = self.take_waiters(key);
        if head == NONE {
            return;
        }
        let first = self.wait_nodes[head as usize];
        // Fast path: single waiter (the common case) wakes directly with zero temporary buffer.
        if first.next == NONE {
            self.wake_one(first.task);
            return;
        }
        // Multiple waiters: reverse LIFO chain back to FIFO park order for deterministic execution.
        let mut tasks: SmallVec<[TaskId; 4]> = SmallVec::new();
        let mut cur = head;
        while cur != NONE {
            let n = self.wait_nodes[cur as usize];
            tasks.push(n.task);
            cur = n.next;
        }
        for t in tasks.into_iter().rev() {
            self.wake_one(t);
        }
    }

    #[inline]
    fn wake_one(&mut self, t: TaskId) {
        let idx = t.index();
        if self.place[idx] != Where::Parked {
            return;
        }
        let p = &mut self.parked[idx];
        p.missing -= 1;
        if p.missing == 0 {
            p.keys.clear();
            self.parked_count -= 1;
            self.push_ready(t);
        }
    }

    #[inline]
    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty() || !self.dep_ready.is_empty()
    }

    #[inline]
    pub fn has_parked(&self) -> bool {
        self.parked_count > 0
    }

    pub fn parked(&self, missing: impl Fn(Key) -> bool) -> Vec<(TaskId, SmallVec<[Key; 2]>)> {
        let mut out = Vec::with_capacity(self.parked_count);
        for (i, &w) in self.place.iter().enumerate() {
            if w != Where::Parked {
                continue;
            }
            let p = &self.parked[i];
            out.push((
                TaskId::new(i as i32),
                p.keys.iter().copied().filter(|&k| missing(k)).collect(),
            ));
        }
        out
    }

    pub fn waited_keys(&self) -> Vec<Key> {
        let mut keys = Vec::new();
        for (i, &w) in self.place.iter().enumerate() {
            if w != Where::Parked {
                continue;
            }
            for &k in &self.parked[i].keys {
                if self.has_waiters(k) {
                    keys.push(k);
                }
            }
        }
        keys.sort_by_key(|k| (k.unit(), k.stage(), k.generation()));
        keys.dedup();
        keys
    }
}
