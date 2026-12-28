//! A small CDCL SAT solver (two watched literals, first-UIP learning, activity-ordered decisions, phase saving, Luby restarts) for the bit-blasted problems of
//! `smt`. Literals are DIMACS style: variable `v >= 1` is `v`, its negation `-v`. A budget of conflicts and of clauses looked at makes the answer `None`
//! (unknown) instead of running on: counts, never time, so that every machine answers the same.

const NONE: u32 = u32::MAX;

/// The clauses a search may look at before it gives up.
const WORK: u64 = 100_000_000;

/// The variables waiting to be decided, the most active first (and of equals the later): a binary heap that knows where each one is,
/// so a variable is in it once, and moves up in it as it becomes more active.
#[derive(Default)]
struct Order {
    heap: Vec<u32>,
    /// For each variable, its place in `heap` and one more; 0 while it is not in it.
    at: Vec<u32>,
}

impl Order {
    /// Whether `a` is decided before `b`.
    fn before(act: &[f64], a: u32, b: u32) -> bool {
        (act[a as usize], a) > (act[b as usize], b)
    }

    fn put(&mut self, i: usize, v: u32) {
        self.heap[i] = v;
        self.at[v as usize] = i as u32 + 1;
    }

    fn up(&mut self, act: &[f64], mut i: usize) {
        let v = self.heap[i];
        while i > 0 && Self::before(act, v, self.heap[(i - 1) / 2]) {
            self.put(i, self.heap[(i - 1) / 2]);
            i = (i - 1) / 2;
        }
        self.put(i, v);
    }

    /// `v` waits to be decided (again), or has become more active while waiting.
    fn insert(&mut self, act: &[f64], v: u32) {
        if self.at.len() <= v as usize {
            self.at.resize(v as usize + 1, 0);
        }
        if self.at[v as usize] == 0 {
            self.heap.push(v);
            self.at[v as usize] = self.heap.len() as u32;
        }
        self.up(act, self.at[v as usize] as usize - 1);
    }

    /// `v` has become more active: nothing to do where it is not waiting.
    fn raise(&mut self, act: &[f64], v: u32) {
        if let Some(&at) = self.at.get(v as usize)
            && at != 0
        {
            self.up(act, at as usize - 1);
        }
    }

    fn pop(&mut self, act: &[f64]) -> Option<u32> {
        let first = *self.heap.first()?;
        self.at[first as usize] = 0;
        let last = self.heap.pop()?;
        if !self.heap.is_empty() {
            let mut i = 0;
            loop {
                let mut child = 2 * i + 1;
                if child >= self.heap.len() {
                    break;
                }
                if child + 1 < self.heap.len() && Self::before(act, self.heap[child + 1], self.heap[child]) {
                    child += 1;
                }
                if !Self::before(act, self.heap[child], last) {
                    break;
                }
                self.put(i, self.heap[child]);
                i = child;
            }
            self.put(i, last);
        }
        Some(first)
    }
}

pub struct Sat {
    vars: usize,
    clauses: Vec<Vec<i32>>,
    /// For a learnt clause, how many decision levels it spans (the fewer, the more it is worth); 0 for a given one.
    spans: Vec<u32>,
    learnt: usize,
    /// Clauses looked at while propagating.
    work: u64,
    /// How much of it a search may do.
    pub limit: u64,
    #[cfg(test)]
    reductions: u32,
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
    order: Order,
    ok: bool,
}

fn idx(l: i32) -> usize {
    if l > 0 { 2 * l as usize } else { 2 * (-l) as usize + 1 }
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
            spans: Vec::new(),
            learnt: 0,
            work: 0,
            limit: WORK,
            #[cfg(test)]
            reductions: 0,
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
            order: Order::default(),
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
        self.order.insert(&self.act, self.vars as u32);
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
                self.spans.push(0);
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
                self.work += 1;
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
        self.order.raise(&self.act, v as u32);
    }

    fn analyze(&mut self, mut confl: u32) -> (Vec<i32>, u32) {
        let mut learnt: Vec<i32> = vec![0];
        let mut counter = 0;
        let mut p = 0i32;
        let mut at = self.trail.len();
        let current = self.lim.len() as u32;
        loop {
            for k in 0..self.clauses[confl as usize].len() {
                let q = self.clauses[confl as usize][k];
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

    fn span(&self, clause: &[i32]) -> u32 {
        let mut levels: Vec<u32> = clause.iter().map(|&l| self.level[l.unsigned_abs() as usize]).collect();
        levels.sort_unstable();
        levels.dedup();
        levels.len() as u32
    }

    /// Whether the literal holds in the assignment (after `solve` said satisfiable).
    pub fn is_true(&self, l: i32) -> bool {
        self.value(l) == 1
    }

    /// Forgets the less useful half of what was learnt, and what the facts at level 0 have settled. Only at level 0, with
    /// nothing left to propagate: every clause that stays then has two literals not yet false to watch.
    fn reduce(&mut self) {
        #[cfg(test)]
        {
            self.reductions += 1;
        }
        let mut spans: Vec<u32> = self.spans.iter().copied().filter(|&s| s > 2).collect();
        spans.sort_unstable();
        let keep = spans.get(spans.len() / 2).copied().unwrap_or(u32::MAX);
        let clauses = std::mem::take(&mut self.clauses);
        let old = std::mem::take(&mut self.spans);
        for list in &mut self.watches {
            list.clear();
        }
        self.learnt = 0;
        for (mut c, span) in clauses.into_iter().zip(old) {
            if (span > 2 && span >= keep) || c.iter().any(|&l| self.value(l) == 1) {
                continue;
            }
            c.retain(|&l| self.value(l) == 0);
            let id = self.clauses.len() as u32;
            self.watches[idx(c[0])].push(id);
            self.watches[idx(c[1])].push(id);
            self.learnt += usize::from(span > 0);
            self.clauses.push(c);
            self.spans.push(span);
        }
        // (what holds at level 0 is never explained, and its clauses have moved)
        for &l in &self.trail {
            self.reason[l.unsigned_abs() as usize] = NONE;
        }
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
            self.order.insert(&self.act, v as u32);
        }
        self.trail.truncate(start);
        self.lim.truncate(to as usize);
        self.qhead = start;
    }

    fn decide(&mut self) -> Option<i32> {
        while let Some(v) = self.order.pop(&self.act) {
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

    /// `Some(true)` satisfiable, `Some(false)` unsatisfiable, `None` when the budget of conflicts, or of work, ran out.
    pub fn solve(&mut self, budget: u64) -> Option<bool> {
        self.search(&[], budget)
    }

    /// [`Sat::solve`] with `assumed` literals true for this search alone: the answer is about them, the clauses stay as they
    /// were but for what was learnt from them, and more may be added. Each call has the whole of its budgets. (No model is
    /// left to read.)
    pub fn solve_assuming(&mut self, assumed: &[i32], budget: u64) -> Option<bool> {
        self.work = 0;
        let answer = self.search(assumed, budget);
        self.backtrack(0);
        answer
    }

    fn search(&mut self, assumed: &[i32], budget: u64) -> Option<bool> {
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
        let mut limit = 4_000;
        loop {
            match self.propagate() {
                Some(confl) => {
                    conflicts += 1;
                    if self.lim.is_empty() {
                        self.ok = false;
                        return Some(false);
                    }
                    if conflicts > budget || self.work > self.limit {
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
                        // (the levels its literals were at before going back)
                        let span = self.span(&learnt);
                        self.clauses.push(learnt);
                        self.spans.push(span);
                        self.learnt += 1;
                        self.enqueue(first, id);
                    }
                    until = until.saturating_sub(1);
                }
                None => {
                    if until == 0 {
                        restart += 1;
                        until = 64 * Self::luby(restart);
                        self.backtrack(0);
                        if self.learnt > limit {
                            if self.propagate().is_some() {
                                self.ok = false;
                                return Some(false);
                            }
                            self.reduce();
                            limit += 1_000;
                        }
                        continue;
                    }
                    // the assumptions first, a level each
                    if let Some(&l) = assumed.get(self.lim.len()) {
                        match self.value(l) {
                            -1 => return Some(false),
                            now => {
                                self.lim.push(self.trail.len());
                                if now == 0 {
                                    self.enqueue(l, NONE);
                                }
                            }
                        }
                        continue;
                    }
                    // over the work a search may do, an answer about what was assumed can only be "unknown": the next clash gives
                    // up, so what is left to decide is not worth deciding
                    if !assumed.is_empty() && self.work > self.limit {
                        self.backtrack(0);
                        return None;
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
    fn the_order_holds_a_variable_once_and_gives_the_most_active_first() {
        let mut act = vec![0.0; 9];
        let mut order = Order::default();
        for v in (1..=8).chain(1..=8) {
            order.insert(&act, v);
        }
        act[3] = 2.0;
        order.raise(&act, 3);
        act[5] = 1.0;
        order.raise(&act, 5);
        let taken: Vec<u32> = std::iter::from_fn(|| order.pop(&act)).collect();
        assert_eq!(taken, [3, 5, 8, 7, 6, 4, 2, 1]);
    }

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

    #[test]
    fn what_is_assumed_holds_for_one_search() {
        let mut s = Sat::new();
        let (a, b, c) = (s.new_var(), s.new_var(), s.new_var());
        s.add_clause(&[-a, b]);
        assert_eq!(s.solve_assuming(&[a, -b], 100), Some(false));
        assert_eq!(s.solve_assuming(&[a], 100), Some(true));
        // and clauses may follow
        s.add_clause(&[-b, c]);
        assert_eq!(s.solve_assuming(&[a, -c], 100), Some(false));
        assert_eq!(s.solve_assuming(&[-c], 100), Some(true));
        assert_eq!(s.solve(100), Some(true));
    }

    #[test]
    fn a_search_with_assumptions_stops_once_over_its_work() {
        let mut s = Sat::new();
        let (a, b) = (s.new_var(), s.new_var());
        s.add_clause(&[-a, b]);
        s.limit = 0;
        // (there are values, and finding that out is more than the work allowed)
        assert_eq!(s.solve_assuming(&[a], 100), None);
        // what the assumptions alone rule out is still found
        assert_eq!(s.solve_assuming(&[a, -b], 100), Some(false));
    }

    /// `holes + 1` pigeons do not fit in `holes` holes: a search long enough that learnt clauses are dropped on the way.
    #[test]
    fn a_long_search_that_forgets_still_refutes() {
        let holes = 7;
        let mut s = Sat::new();
        let in_hole: Vec<Vec<i32>> = (0..=holes).map(|_| (0..holes).map(|_| s.new_var()).collect()).collect();
        for pigeon in &in_hole {
            s.add_clause(pigeon);
        }
        for (i, a) in in_hole.iter().enumerate() {
            for b in &in_hole[i + 1..] {
                for hole in 0..holes {
                    s.add_clause(&[-a[hole], -b[hole]]);
                }
            }
        }
        assert_eq!(s.solve(300_000), Some(false));
        assert!(s.reductions > 0, "too short a search to show anything");
    }
}
