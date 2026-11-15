//! A small CDCL SAT solver (two watched literals, first-UIP learning, activity-ordered decisions, phase saving, Luby restarts) for the bit-blasted problems of
//! `smt`. Literals are DIMACS style: variable `v >= 1` is `v`, its negation `-v`. A budget of conflicts makes the answer `None` (unknown) instead of running on.

use std::collections::BinaryHeap;

const NONE: u32 = u32::MAX;

pub struct Sat {
    vars: usize,
    clauses: Vec<Vec<i32>>,
    watches: Vec<Vec<u32>>,
    assign: Vec<i8>,
    level: Vec<u32>,
    reason: Vec<u32>,
    trail: Vec<i32>,
    lim: Vec<usize>,
    qhead: usize,
    act: Vec<f64>,
    inc: f64,
    phase: Vec<bool>,
    seen: Vec<bool>,
    heap: BinaryHeap<(u64, u32)>,
    ok: bool,
}

fn idx(l: i32) -> usize {
    if l > 0 { 2 * l as usize } else { 2 * (-l) as usize + 1 }
}

fn key(a: f64) -> u64 {
    // activities are non-negative: their bits order like the numbers
    a.to_bits()
}

impl Default for Sat {
    fn default() -> Self {
        Self::new()
    }
}

impl Sat {
    pub fn new() -> Self {
        let mut s = Sat {
            vars: 0,
            clauses: Vec::new(),
            watches: vec![Vec::new(), Vec::new()],
            assign: vec![0],
            level: vec![0],
            reason: vec![NONE],
            trail: Vec::new(),
            lim: Vec::new(),
            qhead: 0,
            act: vec![0.0],
            inc: 1.0,
            phase: vec![false],
            seen: vec![false],
            heap: BinaryHeap::new(),
            ok: true,
        };
        // variable 1 is the constant true
        let t = s.new_var();
        s.add_clause(&[t]);
        s
    }

    pub fn new_var(&mut self) -> i32 {
        self.vars += 1;
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        self.assign.push(0);
        self.level.push(0);
        self.reason.push(NONE);
        self.act.push(0.0);
        self.phase.push(false);
        self.seen.push(false);
        self.heap.push((0, self.vars as u32));
        self.vars as i32
    }

    fn value(&self, l: i32) -> i8 {
        let a = self.assign[l.unsigned_abs() as usize];
        if l > 0 { a } else { -a }
    }

    fn enqueue(&mut self, l: i32, reason: u32) {
        let v = l.unsigned_abs() as usize;
        self.assign[v] = if l > 0 { 1 } else { -1 };
        self.level[v] = self.lim.len() as u32;
        self.reason[v] = reason;
        self.trail.push(l);
    }

    pub fn add_clause(&mut self, lits: &[i32]) {
        if !self.ok {
            return;
        }
        let mut c: Vec<i32> = Vec::with_capacity(lits.len());
        for &l in lits {
            if self.value(l) == 1 && self.level[l.unsigned_abs() as usize] == 0 {
                return;
            }
            if self.value(l) == -1 && self.level[l.unsigned_abs() as usize] == 0 {
                continue;
            }
            if c.contains(&-l) {
                return;
            }
            if !c.contains(&l) {
                c.push(l);
            }
        }
        match c.len() {
            0 => self.ok = false,
            1 => {
                self.enqueue(c[0], NONE);
                if self.propagate().is_some() {
                    self.ok = false;
                }
            }
            _ => {
                let id = self.clauses.len() as u32;
                self.watches[idx(c[0])].push(id);
                self.watches[idx(c[1])].push(id);
                self.clauses.push(c);
            }
        }
    }

    fn propagate(&mut self) -> Option<u32> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let falsified = -p;
            let mut ws = std::mem::take(&mut self.watches[idx(falsified)]);
            let mut keep = 0;
            let mut conflict = None;
            let mut i = 0;
            while i < ws.len() {
                let cid = ws[i];
                i += 1;
                if conflict.is_some() {
                    ws[keep] = cid;
                    keep += 1;
                    continue;
                }
                let c = &mut self.clauses[cid as usize];
                if c[0] == falsified {
                    c.swap(0, 1);
                }
                let first = c[0];
                let first_val = {
                    let a = self.assign[first.unsigned_abs() as usize];
                    if first > 0 { a } else { -a }
                };
                if first_val == 1 {
                    ws[keep] = cid;
                    keep += 1;
                    continue;
                }
                let mut moved = false;
                for k in 2..c.len() {
                    let l = c[k];
                    let a = self.assign[l.unsigned_abs() as usize];
                    let v = if l > 0 { a } else { -a };
                    if v != -1 {
                        c.swap(1, k);
                        let new = c[1];
                        self.watches[idx(new)].push(cid);
                        moved = true;
                        break;
                    }
                }
                if moved {
                    continue;
                }
                ws[keep] = cid;
                keep += 1;
                if first_val == -1 {
                    conflict = Some(cid);
                } else {
                    self.enqueue(first, cid);
                }
            }
            ws.truncate(keep);
            // clauses added to this list while it was taken (none: only other literals' lists grow) are kept
            let added = std::mem::take(&mut self.watches[idx(falsified)]);
            ws.extend(added);
            self.watches[idx(falsified)] = ws;
            if conflict.is_some() {
                self.qhead = self.trail.len();
                return conflict;
            }
        }
        None
    }

    fn bump(&mut self, v: usize) {
        self.act[v] += self.inc;
        if self.act[v] > 1e100 {
            for a in &mut self.act {
                *a *= 1e-100;
            }
            self.inc *= 1e-100;
        }
        self.heap.push((key(self.act[v]), v as u32));
    }

    fn analyze(&mut self, mut confl: u32) -> (Vec<i32>, u32) {
        let mut learnt: Vec<i32> = vec![0];
        let mut counter = 0;
        let mut p = 0i32;
        let mut at = self.trail.len();
        let current = self.lim.len() as u32;
        loop {
            let clause = self.clauses[confl as usize].clone();
            for &q in &clause {
                if p != 0 && q == p {
                    continue;
                }
                let v = q.unsigned_abs() as usize;
                if !self.seen[v] && self.level[v] > 0 {
                    self.seen[v] = true;
                    self.bump(v);
                    if self.level[v] >= current {
                        counter += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            loop {
                at -= 1;
                if self.seen[self.trail[at].unsigned_abs() as usize] {
                    break;
                }
            }
            p = self.trail[at];
            let v = p.unsigned_abs() as usize;
            self.seen[v] = false;
            counter -= 1;
            if counter == 0 {
                break;
            }
            confl = self.reason[v];
        }
        learnt[0] = -p;
        let mut back = 0;
        let mut best = 1;
        for (i, &l) in learnt.iter().enumerate().skip(1) {
            let lv = self.level[l.unsigned_abs() as usize];
            if lv > back {
                back = lv;
                best = i;
            }
        }
        if learnt.len() > 1 {
            learnt.swap(1, best);
        }
        for &l in &learnt {
            self.seen[l.unsigned_abs() as usize] = false;
        }
        self.inc *= 1.0 / 0.95;
        (learnt, back)
    }

    fn backtrack(&mut self, to: u32) {
        if self.lim.len() as u32 <= to {
            return;
        }
        let start = self.lim[to as usize];
        for i in (start..self.trail.len()).rev() {
            let l = self.trail[i];
            let v = l.unsigned_abs() as usize;
            self.phase[v] = l > 0;
            self.assign[v] = 0;
            self.reason[v] = NONE;
            self.heap.push((key(self.act[v]), v as u32));
        }
        self.trail.truncate(start);
        self.lim.truncate(to as usize);
        self.qhead = start;
    }

    fn decide(&mut self) -> Option<i32> {
        while let Some((_, v)) = self.heap.pop() {
            if self.assign[v as usize] == 0 {
                let v = v as i32;
                return Some(if self.phase[v as usize] { v } else { -v });
            }
        }
        None
    }

    fn luby(mut i: u64) -> u64 {
        // the Luby sequence 1 1 2 1 1 2 4 ... (1-based)
        loop {
            let mut k = 1;
            while (1u64 << k) - 1 < i {
                k += 1;
            }
            if (1u64 << k) - 1 == i {
                return 1 << (k - 1);
            }
            i -= (1u64 << (k - 1)) - 1;
        }
    }

    /// `Some(true)` satisfiable, `Some(false)` unsatisfiable, `None` when the conflict budget ran out.
    pub fn solve(&mut self, budget: u64) -> Option<bool> {
        if !self.ok {
            return Some(false);
        }
        if self.propagate().is_some() {
            self.ok = false;
            return Some(false);
        }
        let mut conflicts = 0u64;
        let mut restart = 1u64;
        let mut until = 64 * Self::luby(restart);
        loop {
            match self.propagate() {
                Some(confl) => {
                    conflicts += 1;
                    if self.lim.is_empty() {
                        self.ok = false;
                        return Some(false);
                    }
                    if conflicts > budget {
                        self.backtrack(0);
                        return None;
                    }
                    let (learnt, back) = self.analyze(confl);
                    self.backtrack(back);
                    if learnt.len() == 1 {
                        self.enqueue(learnt[0], NONE);
                    } else {
                        let id = self.clauses.len() as u32;
                        self.watches[idx(learnt[0])].push(id);
                        self.watches[idx(learnt[1])].push(id);
                        let first = learnt[0];
                        self.clauses.push(learnt);
                        self.enqueue(first, id);
                    }
                    until = until.saturating_sub(1);
                }
                None => {
                    if until == 0 {
                        restart += 1;
                        until = 64 * Self::luby(restart);
                        self.backtrack(0);
                        continue;
                    }
                    match self.decide() {
                        None => return Some(true),
                        Some(l) => {
                            self.lim.push(self.trail.len());
                            self.enqueue(l, NONE);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pigeonhole_three_into_two_is_unsat() {
        let mut s = Sat::new();
        // p[i][j]: pigeon i in hole j
        let p: Vec<Vec<i32>> = (0..3).map(|_| (0..2).map(|_| s.new_var()).collect()).collect();
        for row in &p {
            s.add_clause(row);
        }
        for j in 0..2 {
            for a in 0..3 {
                for b in a + 1..3 {
                    s.add_clause(&[-p[a][j], -p[b][j]]);
                }
            }
        }
        assert_eq!(s.solve(10_000), Some(false));
    }

    #[test]
    fn a_satisfiable_chain() {
        let mut s = Sat::new();
        let v: Vec<i32> = (0..20).map(|_| s.new_var()).collect();
        for w in v.windows(2) {
            s.add_clause(&[-w[0], w[1]]);
        }
        s.add_clause(&[v[0]]);
        assert_eq!(s.solve(100), Some(true));
    }
}
