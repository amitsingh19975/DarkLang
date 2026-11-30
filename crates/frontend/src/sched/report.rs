use dark_lang_adt::map::FastMap;
use smallvec::SmallVec;

use super::worklist::Where;
use crate::ids::TaskId;
use crate::units::Key;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Each cycle's members in id order, with the key each waits on inside the cycle.
    pub cycles: Vec<Vec<(TaskId, Key)>>,
    pub no_producer: Vec<Missing>,
    pub unproduced: Vec<Unproduced>,
    /// Parked tasks with no cause of their own: each waits on `on`, which is parked for one of the causes above.
    pub blocked: Vec<Blocked>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Missing {
    /// None for a root of the run.
    pub waiter: Option<TaskId>,
    pub key: Key,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Unproduced {
    pub waiter: Option<TaskId>,
    pub key: Key,
    pub producer: TaskId,
    pub producer_failed: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Blocked {
    pub waiter: TaskId,
    pub key: Key,
    pub on: TaskId,
}

impl Report {
    pub fn is_empty(&self) -> bool {
        self.cycles.is_empty()
            && self.no_producer.is_empty()
            && self.unproduced.is_empty()
            && self.blocked.is_empty()
    }
}

pub fn build(
    parked: &[(TaskId, SmallVec<[Key; 2]>)],
    roots: &[Key],
    producer_of: impl Fn(Key) -> Option<TaskId>,
    place: impl Fn(TaskId) -> Where,
) -> Report {
    let mut r = Report::default();
    let node_of = parked
        .iter()
        .enumerate()
        .map(|(i, (t, _))| (*t, i))
        .collect::<FastMap<TaskId, usize>>();

    let mut edges: Vec<SmallVec<[(usize, Key); 2]>> = vec![SmallVec::new(); parked.len()];

    let classify = |waiter: Option<TaskId>, key: Key, r: &mut Report| -> Option<usize> {
        let Some(p) = producer_of(key) else {
            r.no_producer.push(Missing { waiter, key });
            return None;
        };
        match place(p) {
            Where::Parked => node_of.get(&p).copied(),
            // nothing is ready or running when the report is made
            Where::Ready | Where::Running => None,
            Where::Done | Where::Failed => {
                r.unproduced.push(Unproduced {
                    waiter,
                    key,
                    producer: p,
                    producer_failed: place(p) == Where::Failed,
                });
                None
            }
        }
    };

    for (i, (t, keys)) in parked.iter().enumerate() {
        for &k in keys {
            if let Some(j) = classify(Some(*t), k, &mut r) {
                edges[i].push((j, k));
            }
        }
    }

    for &k in roots {
        classify(None, k, &mut r);
    }

    let sccs = strongly_connected(&edges);

    let mut in_cycle = vec![false; parked.len()];
    let mut scc_mark = vec![0u32; parked.len()];

    for (scc_idx, scc) in sccs.iter().enumerate() {
        let cycle = scc.len() > 1 || edges[scc[0]].iter().any(|&(j, _)| j == scc[0]);
        if !cycle {
            continue;
        }
        let mark = (scc_idx + 1) as u32;
        for &i in scc {
            scc_mark[i] = mark;
            in_cycle[i] = true;
        }

        let mut members: Vec<(TaskId, Key)> = scc
            .iter()
            .map(|&i| {
                let (_, k) = edges[i]
                    .iter()
                    .find(|&&(j, _)| scc_mark[j] == mark)
                    .expect("a cycle member points inside it");
                (parked[i].0, *k)
            })
            .collect();
        members.sort_by_key(|(t, _)| *t);
        r.cycles.push(members);
    }

    r.cycles.sort_by_key(|c| c[0].0);

    for (i, (t, _)) in parked.iter().enumerate() {
        if in_cycle[i] {
            continue;
        }
        if let Some(&(j, key)) = edges[i].first() {
            r.blocked.push(Blocked {
                waiter: *t,
                key,
                on: parked[j].0,
            });
        }
    }

    r
}

fn strongly_connected(edges: &[SmallVec<[(usize, Key); 2]>]) -> Vec<Vec<usize>> {
    const NONE: u32 = u32::MAX;

    let n = edges.len();
    let mut index = vec![NONE; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut next = 0u32;

    let mut call: Vec<(usize, usize)> = Vec::new();

    for root in 0..n {
        if index[root] != NONE {
            continue;
        }

        call.push((root, 0));
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;

        while let Some(&mut (v, ref mut e)) = call.last_mut() {
            if let Some(&(w, _)) = edges[v].get(*e) {
                *e += 1;
                if index[w] == NONE {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }

            call.pop();
            if let Some(&(parent, _)) = call.last() {
                low[parent] = low[parent].min(low[v]);
            }

            if low[v] == index[v] {
                let mut scc = Vec::new();
                loop {
                    let w = stack.pop().expect("the root of an SCC is on the stack");
                    on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                scc.sort_unstable();
                out.push(scc);
            }
        }
    }

    out
}
