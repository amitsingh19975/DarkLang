//! The scheduling core with fake tasks: each entity's task walks its entity through the stages, and before each stage
//! it needs the stages of other entities listed for it.

use dark_lang_common::index::Index;
use dark_lang_frontend::ids::{EntityId, TaskId};
use dark_lang_frontend::sched::{Cx, Driver, Need, Outcome, Report, Scheduler, Step};
use dark_lang_frontend::units::{EntityStage, Gen, Key, Stage, Stages, UnitId};
use smallvec::SmallVec;

const LAST: u8 = EntityStage::LAST as u8;

fn key(e: usize, stage: u8) -> Key {
    Key::entity(EntityId::new(e as i32), EntityStage::Parsed, Gen(0)).with_stage(stage)
}

fn header(e: usize) -> Key {
    key(e, EntityStage::Header.into())
}

fn entity(k: Key) -> usize {
    match k.unit() {
        UnitId::Entity(e) => e.index(),
        _ => unreachable!(),
    }
}

/// What a fake entity does.
#[derive(Clone, Default)]
struct Plan {
    /// Before reaching stage `s` it needs these keys.
    needs: Vec<(u8, Key)>,
    /// The highest stage it reaches.
    last: u8,
    fail: bool,
    /// It ends without reaching `last`.
    stop_early: bool,
    /// Nothing produces it.
    orphan: bool,
}

struct Fake {
    plans: Vec<Plan>,
    /// Keys settled by `quiesce` (a default).
    defaults: Vec<Key>,
    /// What each task saw failed.
    saw_failed: Vec<Key>,
}

struct Task {
    e: usize,
}

impl Fake {
    fn new(plans: Vec<Plan>) -> Self {
        Fake {
            plans,
            defaults: Vec::new(),
            saw_failed: Vec::new(),
        }
    }
}

impl Driver for Fake {
    type Task = Task;

    fn producer(&self, _: &Stages, k: Key) -> Option<Key> {
        let e = entity(k);
        (!self.plans[e].orphan).then(|| key(e, self.plans[e].last))
    }

    fn make(&mut self, _: &Stages, producer: Key) -> Task {
        Task { e: entity(producer) }
    }

    fn step(&mut self, t: &mut Task, cx: &mut Cx<'_>) -> Step {
        let plan = &self.plans[t.e];
        if plan.fail {
            return Step::Fail;
        }
        let mut stage = cx.stages().stage(UnitId::Entity(EntityId::new(t.e as i32)));
        while stage < plan.last {
            let next = stage + 1;
            let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
            for &(s, k) in &plan.needs {
                if s != next {
                    continue;
                }
                match cx.need(k) {
                    Need::Ready => {}
                    Need::Wait => wait.push(k),
                    Need::Failed => {
                        if !self.saw_failed.contains(&k) {
                            self.saw_failed.push(k)
                        }
                    }
                }
            }
            if !wait.is_empty() {
                return Step::Wait(wait);
            }
            if plan.stop_early && next == plan.last {
                return Step::Done;
            }
            for &(s, k) in &plan.needs {
                if s == next {
                    assert!(
                        cx.stages().reached(k) || cx.stages().failed(k),
                        "{} reached {next} before {k}",
                        t.e
                    );
                }
            }
            cx.advance(key(t.e, next));
            stage = next;
        }
        Step::Done
    }

    fn quiesce(&mut self, cx: &mut Cx<'_>, waited: &[Key], _: &[Vec<(TaskId, Key)>]) -> bool {
        let mut moved = false;
        for &k in waited {
            if self.defaults.contains(&k) {
                moved |= cx.advance(k);
            }
        }
        moved
    }
}

fn scheduler(n: usize) -> Scheduler<Task> {
    let s = Scheduler::new();
    for _ in 0..n {
        s.stages().add_entity();
    }
    s
}

fn plan(last: EntityStage, needs: &[(EntityStage, Key)]) -> Plan {
    Plan {
        needs: needs.iter().map(|&(s, k)| (s.into(), k)).collect(),
        last: last.into(),
        ..Plan::default()
    }
}

fn stuck(o: Outcome) -> Report {
    match o {
        Outcome::Stuck(r) => r,
        Outcome::Done => panic!("expected the run to be stuck"),
    }
}

fn t(i: i32) -> TaskId {
    TaskId::new(i)
}

#[test]
fn reverse_chain_steps_each_task_at_most_twice() {
    let n = 2000;
    let plans = (0..n)
        .map(|i| {
            let needs: &[_] = if i + 1 < n {
                &[(EntityStage::Header, header(i + 1))]
            } else {
                &[]
            };
            plan(EntityStage::Header, needs)
        })
        .collect();
    let mut s = scheduler(n);
    let mut d = Fake::new(plans);
    let o = s.run(&mut d, &[header(0)]);
    assert!(matches!(o, Outcome::Done), "{o:?}");
    assert_eq!(s.task_count(), n);
    assert!(s.steps() <= 2 * n as u64, "{} steps", s.steps());
    for i in 0..n {
        assert!(s.stages().reached(header(i)));
    }
}

/// A small xorshift, so the test needs no crate and every run is the same.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn chaos_random_waits_finish_and_respect_every_need() {
    for seed in 1..=20u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = 300;
        // An entity needs only higher-numbered entities, so there is no cycle; roots are asked for in reverse, so most
        // needs are met late.
        let plans: Vec<Plan> = (0..n)
            .map(|i| {
                let mut needs = Vec::new();
                if i + 1 < n {
                    for _ in 0..rng.below(4) {
                        let other = i + 1 + rng.below((n - i - 1) as u64) as usize;
                        let at = 1 + rng.below(LAST as u64) as u8;
                        let of = 1 + rng.below(LAST as u64) as u8;
                        needs.push((at, key(other, of)));
                    }
                }
                Plan {
                    needs,
                    last: LAST,
                    ..Plan::default()
                }
            })
            .collect();
        let mut s = scheduler(n);
        let mut d = Fake::new(plans);
        let roots: Vec<Key> = (0..n).rev().step_by(7).map(|i| key(i, LAST)).collect();
        let o = s.run(&mut d, &roots);
        assert!(matches!(o, Outcome::Done), "seed {seed}: {o:?}");
        for &r in &roots {
            assert!(s.stages().reached(r), "seed {seed}: {r} not reached");
        }
        // every task is stepped once, plus once per time it was woken: never more than its waits allow
        let bound: usize = s.task_count() + d.plans.iter().map(|p| p.needs.len()).sum::<usize>();
        assert!(s.steps() as usize <= bound, "seed {seed}: {} steps", s.steps());
    }
}

#[test]
fn two_task_cycle_is_reported_once_with_its_waiter_blocked() {
    // 0 -> 1 -> 2 -> 1
    let plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, header(1))]),
        plan(EntityStage::Header, &[(EntityStage::Header, header(2))]),
        plan(EntityStage::Header, &[(EntityStage::Header, header(1))]),
    ];
    let mut s = scheduler(3);
    let r = stuck(s.run(&mut Fake::new(plans), &[header(0)]));
    assert_eq!(r.cycles, vec![vec![(t(1), header(2)), (t(2), header(1))]]);
    assert_eq!(r.blocked.len(), 1);
    assert_eq!(r.blocked[0].waiter, t(0));
    assert_eq!(r.blocked[0].on, t(1));
    assert!(r.no_producer.is_empty() && r.unproduced.is_empty());
}

#[test]
fn three_task_cycle_and_a_self_wait() {
    // 0 -> 1 -> 2 -> 0, and 3 waits on itself
    let plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, header(1))]),
        plan(EntityStage::Header, &[(EntityStage::Header, header(2))]),
        plan(EntityStage::Header, &[(EntityStage::Header, header(0))]),
        plan(EntityStage::Body, &[(EntityStage::Header, key(3, EntityStage::Body.into()))]),
    ];
    let mut s = scheduler(4);
    let r = stuck(s.run(&mut Fake::new(plans), &[header(0), key(3, EntityStage::Body.into())]));
    assert_eq!(r.cycles.len(), 2);
    assert_eq!(r.cycles[0].len(), 3);
    // the roots make tasks in order, so entity 3 is task 1
    assert_eq!(r.cycles[1], vec![(t(1), key(3, EntityStage::Body.into()))]);
    assert!(r.blocked.is_empty());
}

#[test]
fn key_without_a_producer_is_reported_with_its_waiter() {
    let mut plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, header(1))]),
        Plan::default(),
    ];
    plans[1].orphan = true;
    let mut s = scheduler(2);
    let r = stuck(s.run(&mut Fake::new(plans), &[header(0)]));
    assert_eq!(r.no_producer.len(), 1);
    assert_eq!(r.no_producer[0].waiter, Some(t(0)));
    assert_eq!(r.no_producer[0].key, header(1));
    assert!(r.cycles.is_empty());
}

#[test]
fn unproduced_root_is_reported() {
    let mut plans = vec![Plan::default()];
    plans[0].orphan = true;
    let mut s = scheduler(1);
    let r = stuck(s.run(&mut Fake::new(plans), &[header(0)]));
    assert_eq!(r.no_producer.len(), 1);
    assert_eq!(r.no_producer[0].waiter, None);
}

#[test]
fn failed_producer_wakes_its_waiters_with_failed() {
    let mut plans = vec![
        plan(EntityStage::Body, &[(EntityStage::Header, header(1))]),
        plan(EntityStage::Body, &[]),
        plan(EntityStage::Header, &[(EntityStage::Header, key(1, EntityStage::Body.into()))]),
    ];
    plans[1].fail = true;
    let mut s = scheduler(3);
    let mut d = Fake::new(plans);
    let o = s.run(&mut d, &[key(0, EntityStage::Body.into()), header(2)]);
    assert!(matches!(o, Outcome::Done), "{o:?}");
    assert!(s.stages().failed(header(1)));
    assert!(s.stages().reached(key(0, EntityStage::Body.into())));
    assert_eq!(d.saw_failed, vec![header(1), key(1, EntityStage::Body.into())]);
}

#[test]
fn producer_that_ends_early_is_reported_as_unproduced() {
    let mut plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, key(1, EntityStage::Body.into()))]),
        plan(EntityStage::Body, &[]),
    ];
    plans[1].stop_early = true;
    let mut s = scheduler(2);
    let r = stuck(s.run(&mut Fake::new(plans), &[header(0)]));
    assert_eq!(r.unproduced.len(), 1);
    assert_eq!(r.unproduced[0].waiter, Some(t(0)));
    assert_eq!(r.unproduced[0].producer, t(1));
    assert!(!r.unproduced[0].producer_failed);
    assert!(s.stages().reached(header(1)), "it reached the stages before the last");
}

#[test]
fn quiesce_default_lets_the_run_finish() {
    let mut plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, header(1))]),
        Plan::default(),
    ];
    plans[1].orphan = true;
    let mut s = scheduler(2);
    let mut d = Fake::new(plans);
    d.defaults.push(header(1));
    let o = s.run(&mut d, &[header(0)]);
    assert!(matches!(o, Outcome::Done), "{o:?}");
    assert!(s.stages().reached(header(0)));
}

#[test]
fn advancing_past_several_stages_wakes_every_waiter_once() {
    // 0 needs 2@Declared, 1 needs 2@Body; 2 goes straight to Body in one step
    let plans = vec![
        plan(EntityStage::Header, &[(EntityStage::Header, key(2, EntityStage::Declared.into()))]),
        plan(EntityStage::Header, &[(EntityStage::Header, key(2, EntityStage::Body.into()))]),
        plan(EntityStage::Body, &[]),
    ];
    let mut s = scheduler(3);
    let o = s.run(&mut Fake::new(plans), &[header(0), header(1)]);
    assert!(matches!(o, Outcome::Done), "{o:?}");
    assert_eq!(s.steps(), 5, "0 and 1 park once each, 2 runs once");
}

#[test]
fn key_is_twelve_bytes_and_prints_its_stage() {
    assert_eq!(std::mem::size_of::<Key>(), 12);
    assert_eq!(header(3).to_string(), "entity(3)@Header");
    assert_eq!(header(3).with_stage(EntityStage::Body.into()).stage(), u8::from(EntityStage::Body));
}
