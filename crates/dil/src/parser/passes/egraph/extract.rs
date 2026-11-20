//! Choosing one expression out of each class: the cheapest, and the plan that computes it.
//!
//! The cost of a node is the cost of its op plus the cost of what it reads, so a class costs what
//! its cheapest node does. A plan lists the ops to emit, each reading earlier ones, with a class that
//! is read twice made once. It does not know the IR: the pass writes it as ops, and a test evaluates
//! it to check it still computes what the input did.

use ahash::AHashMap;
use dark_lang_adt::sync_bump::{ArenaVec, SyncBump};
use smallvec::SmallVec;

use super::{
    cost::CostModel,
    graph::{Ac, EGraph, Id, Node, Shift, eval_ac, eval_shift, mask},
};

/// An op of a plan: the ops of `arith` the graph knows, and the subtraction a sum of a negation is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Ac(Ac),
    Sub,
    Shift(Shift),
}

impl Op {
    pub fn name(self) -> &'static str {
        match self {
            Op::Ac(op) => op.name(),
            Op::Sub => "arith.subi",
            Op::Shift(s) => s.name(),
        }
    }

    /// What one of the op costs in the generic row.
    pub fn cost(self) -> u32 {
        self.cost_in(&CostModel::GENERIC)
    }

    /// What one of the op costs, in cycles of a model.
    pub fn cost_in(self, model: &CostModel) -> u32 {
        match self {
            Op::Ac(Ac::Mul) => model.multiply,
            Op::Ac(Ac::MaxS | Ac::MaxU | Ac::MinS | Ac::MinU) => model.min_max,
            Op::Shift(Shift::DivU | Shift::RemU | Shift::DivS | Shift::RemS) => model.divide,
            Op::Shift(_) => model.shift,
            Op::Ac(_) | Op::Sub => model.simple,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    Const(u128),
    /// A value of the input, by the number the caller gave it.
    Leaf(u32),
    Bin(Op, usize, usize),
}

#[derive(Debug, Clone, Default)]
pub struct Plan {
    pub steps: Vec<Step>,
    /// What the ops of the plan cost (the model of the graph it was made from).
    pub model: CostModel,
    /// The step of each root asked for, in order.
    pub roots: Vec<usize>,
}

impl Plan {
    /// The cost of every op in the plan.
    pub fn cost(&self) -> u32 {
        self.steps
            .iter()
            .map(|s| match s {
                Step::Bin(op, ..) => op.cost_in(&self.model),
                _ => 0,
            })
            .sum()
    }

    pub fn ops(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Step::Bin(..)))
            .count()
    }

    /// The value of every root for the leaf values `leaf`, at `bits` bits. `None` where a shift is out of range.
    pub fn eval(&self, bits: u32, leaf: &dyn Fn(u32) -> u128) -> Vec<Option<u128>> {
        let m = mask(bits);
        let mut values: Vec<Option<u128>> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            values.push(match step {
                Step::Const(c) => Some(c & m),
                Step::Leaf(l) => Some(leaf(*l) & m),
                Step::Bin(op, a, b) => match (values[*a], values[*b]) {
                    (Some(a), Some(b)) => match op {
                        Op::Ac(op) => Some(eval_ac(*op, a, b, bits)),
                        Op::Sub => Some(a.wrapping_sub(b) & m),
                        Op::Shift(s) => eval_shift(*s, a, b, bits),
                    },
                    _ => None,
                },
            });
        }
        self.roots.iter().map(|&r| values[r]).collect()
    }
}

/// What the cheapest way to compute a class costs, and which of its nodes it is. `node` is `PLANNED` for a class an earlier root already made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Best {
    /// `(cost, number of ops)`: the cost first, the number of ops to break a tie.
    cost: (u32, u32),
    node: u32,
}

const PLANNED: u32 = u32::MAX;
const NONE: u32 = u32::MAX;

/// A slot for each class (class ids are dense), in an arena: no hashing, and nothing from the heap.
type Table<'b, T> = ArenaVec<'b, T>;

fn table<'b, T: Copy>(bump: &'b SyncBump, n: usize, fill: T) -> Table<'b, T> {
    let mut t = ArenaVec::with_capacity_in(n, bump);
    for _ in 0..n {
        t.push(fill);
    }
    t
}

/// Plans the computation of `roots` (classes), one after another. `leaf_ok(l, i)` says whether leaf `l` may be
/// read by root number `i` (a value defined after the root is not there to read). A class a root needed is
/// computed once, and costs nothing to the roots after it.
///
/// The cheapest form of a class is chosen by a cost that counts what a form reads once for each form that reads it, so a form that reads what is made
/// anyway looks dearer than it is. The plan is made again with the classes it makes taken as free to read, and the cheaper of the two is kept.
pub fn extract(g: &EGraph<'_>, roots: &[Id], leaf_ok: &dyn Fn(u32, usize) -> bool) -> Option<Plan> {
    extract_with(g, roots, leaf_ok, REFINEMENTS)
}

/// How many times the plan is made again with what it shares taken as free (each time from the plan before).
pub const REFINEMENTS: usize = 1;

/// [`extract`] with a number of refinements (none is the plan from the tree cost alone).
pub fn extract_with(g: &EGraph<'_>, roots: &[Id], leaf_ok: &dyn Fn(u32, usize) -> bool, refinements: usize) -> Option<Plan> {
    let scratch = g.bump().scratch();
    let n = g.id_bound();
    let mut shared = table(&scratch, n, false);
    let (mut plan, mut planned) = plan_roots(g, &scratch, roots, leaf_ok, &shared)?;
    for _ in 0..refinements {
        // the classes the plan makes: they are made whatever else is chosen, so another form that reads one gets it for nothing. (Making a class free can
        // make two classes read each other: the plan then has no order, `plan_roots` says so, and the plan before is kept.)
        let mut any = false;
        for class in 0..n {
            let step = planned[class];
            let made = step != NONE && matches!(plan.steps[step as usize], Step::Bin(..));
            any |= made && !shared[class];
            shared[class] = made;
        }
        if !any {
            break;
        }
        let Some((better, again)) = plan_roots(g, &scratch, roots, leaf_ok, &shared) else { break };
        if better.cost() >= plan.cost() {
            break;
        }
        (plan, planned) = (better, again);
    }
    Some(plan)
}

/// One plan, with the classes `shared` (a table over the classes) free to read.
fn plan_roots<'b>(
    g: &EGraph<'_>,
    bump: &'b SyncBump,
    roots: &[Id],
    leaf_ok: &dyn Fn(u32, usize) -> bool,
    shared: &[bool],
) -> Option<(Plan, Table<'b, u32>)> {
    let mut plan = Plan { model: g.model(), ..Plan::default() };
    let mut planned = table(bump, g.id_bound(), NONE);
    let mut constants: AHashMap<u128, usize> = AHashMap::new();
    for (i, &root) in roots.iter().enumerate() {
        let best = costs(g, bump, &planned, shared, &|l| leaf_ok(l, i));
        let step = build(g, bump, g.find(root), &best, &mut plan, &mut planned, &mut constants)?;
        plan.roots.push(step);
    }
    Some((plan, planned))
}

/// What the cheapest forms of `roots` cost together, each counted on its own (what two of them share is counted twice): a measure to
/// watch while the graph grows, not the cost of the plan.
pub fn cost(g: &EGraph<'_>, roots: &[Id], leaf_ok: &dyn Fn(u32, usize) -> bool) -> u32 {
    let scratch = g.bump().scratch();
    let planned = table(&scratch, g.id_bound(), NONE);
    let shared = table(&scratch, g.id_bound(), false);
    roots
        .iter()
        .enumerate()
        .map(|(i, &root)| {
            let best = costs(g, &scratch, &planned, &shared, &|l| leaf_ok(l, i));
            best[g.find(root) as usize].map_or(u32::MAX / 4, |b| b.cost.0)
        })
        .sum()
}

/// The cost of the cheapest node of each class that can be computed.
///
/// Cheapest first, as Dijkstra's algorithm takes a vertex (Knuth's form of it, for a cost that is a sum over what a node reads): a node costs its op and
/// what it reads, so a node is costed once, when the last class it reads has a cost, and the cost of a class is nearly always final the first time it is taken.
/// Rescanning every class until nothing changes takes as many scans as the expression is deep; a worklist that costs a reader whenever one of its operands
/// improves costs a node of `k` operands `k` times over. All the tables are arrays over the class ids, in the arena.
fn costs<'b>(
    g: &EGraph<'_>,
    bump: &'b SyncBump,
    planned: &[u32],
    shared: &[bool],
    leaf_ok: &dyn Fn(u32) -> bool,
) -> Table<'b, Option<Best>> {
    type Heap = std::collections::BinaryHeap<std::cmp::Reverse<((u32, u32), Id)>>;
    let n = g.id_bound();
    let mut best: Table<'b, Option<Best>> = table(bump, n, None);
    for (id, &step) in planned.iter().enumerate() {
        if step != NONE {
            best[id] = Some(Best { cost: (0, 0), node: PLANNED });
        }
    }
    // the nodes of the graph, numbered class by class: `first[c]` is the number of the first of class `c`
    let mut first: Table<'b, u32> = table(bump, n + 1, 0);
    let mut total = 0u32;
    for c in 0..n {
        first[c] = total;
        if g.find(c as Id) == c as Id && planned[c] == NONE {
            total += g.nodes(c as Id).len() as u32;
        }
    }
    first[n] = total;
    // for each node how many of its operand slots are of a class that has no cost yet; and for each class the nodes that read it, as (class, index, slots),
    // in an array that is cut by the class read (counting sort)
    let mut pending: Table<'b, u32> = table(bump, total as usize, 0);
    let mut entries: Table<'b, (Id, Id, u32, u32)> = ArenaVec::new_in(bump);
    let mut ready: Table<'b, (Id, u32)> = ArenaVec::new_in(bump);
    for c in 0..n as Id {
        if g.find(c) != c || planned[c as usize] != NONE {
            continue;
        }
        for (i, node) in g.nodes(c).iter().enumerate() {
            let mut slots: SmallVec<[Id; 16]> = SmallVec::new();
            node.each_operand(|k| slots.push(g.find(k)));
            if slots.is_empty() {
                ready.push((c, i as u32));
                continue;
            }
            pending[(first[c as usize] + i as u32) as usize] = slots.len() as u32;
            slots.sort_unstable();
            let mut at = 0;
            while at < slots.len() {
                let mut end = at;
                while end < slots.len() && slots[end] == slots[at] {
                    end += 1;
                }
                entries.push((slots[at], c, i as u32, (end - at) as u32));
                at = end;
            }
        }
    }
    let mut cut: Table<'b, u32> = table(bump, n + 1, 0);
    for &(child, ..) in entries.iter() {
        cut[child as usize + 1] += 1;
    }
    for c in 0..n {
        cut[c + 1] += cut[c];
    }
    let mut fill: Table<'b, u32> = table(bump, n, 0);
    let mut readers: Table<'b, (Id, u32, u32)> = table(bump, entries.len(), (0, 0, 0));
    for &(child, c, i, slots) in entries.iter() {
        readers[(cut[child as usize] + fill[child as usize]) as usize] = (c, i, slots);
        fill[child as usize] += 1;
    }

    let mut heap = Heap::new();
    let offer = |best: &mut Table<'b, Option<Best>>, heap: &mut Heap, c: Id, i: u32| {
        let Some(cost) = node_cost(g, &g.nodes(c)[i as usize], best, shared, leaf_ok) else {
            return;
        };
        if best[c as usize].is_none_or(|b| cost < b.cost) {
            best[c as usize] = Some(Best { cost, node: i });
            heap.push(std::cmp::Reverse((cost, c)));
        }
    };
    for &(c, i) in ready.iter() {
        offer(&mut best, &mut heap, c, i);
    }
    for (id, &step) in planned.iter().enumerate() {
        if step != NONE {
            heap.push(std::cmp::Reverse(((0, 0), id as Id)));
        }
    }
    let mut costed: Table<'b, bool> = table(bump, n, false);
    while let Some(std::cmp::Reverse((cost, id))) = heap.pop() {
        // a cheaper way was found after this entry was made
        if best[id as usize].is_none_or(|b| b.cost != cost) {
            continue;
        }
        let first_time = !costed[id as usize];
        costed[id as usize] = true;
        for &(c, i, slots) in &readers[cut[id as usize] as usize..cut[id as usize + 1] as usize] {
            let left = &mut pending[(first[c as usize] + i) as usize];
            if first_time {
                *left -= slots;
            }
            if *left == 0 {
                offer(&mut best, &mut heap, c, i);
            }
        }
    }
    best
}

/// What reading class `id` costs: what it costs to make it, or nothing when it is shared (it is made anyway).
fn class_cost(best: &[Option<Best>], shared: &[bool], id: Id) -> Option<(u32, u32)> {
    let b = best[id as usize]?;
    Some(if shared[id as usize] { (0, 0) } else { b.cost })
}

fn add(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    (a.0 + b.0, a.1 + b.1)
}

/// What the node costs with the best of everything it reads; `None` when one of them cannot be computed yet.
fn node_cost(
    g: &EGraph<'_>,
    node: &Node<'_>,
    best: &[Option<Best>],
    shared: &[bool],
    leaf_ok: &dyn Fn(u32) -> bool,
) -> Option<(u32, u32)> {
    match node {
        Node::Leaf(l) => leaf_ok(*l).then_some((0, 0)),
        Node::Const(_) => Some((0, 0)),
        Node::Neg(x) => Some(add(class_cost(best, shared, g.find(*x))?, (Op::Sub.cost_in(&g.model()), 1))),
        Node::Shift(op, a, b) => {
            let kids = add(class_cost(best, shared, g.find(*a))?, class_cost(best, shared, g.find(*b))?);
            Some(add(kids, (Op::Shift(*op).cost_in(&g.model()), 1)))
        }
        Node::Ac(op, kids) => {
            let mut total = (0, 0);
            let mut negated = 0;
            for &k in kids.iter() {
                let k = g.find(k);
                let b = best[k as usize]?;
                total = add(total, class_cost(best, shared, k)?);
                // a negated operand of a sum is a subtraction: its negation costs nothing more (unless it is shared: it is made as the negation then)
                if *op == Ac::Add && b.node != PLANNED && !shared[k as usize] {
                    if let Node::Neg(_) = g.nodes(k)[b.node as usize] {
                        negated += 1;
                        total = (total.0 - Op::Sub.cost_in(&g.model()), total.1 - 1);
                    }
                }
            }
            let ops = kids.len() as u32 - 1;
            // a sum of nothing but negations starts with one more
            let extra = u32::from(*op == Ac::Add && negated == kids.len());
            Some(add(total, (ops * Op::Ac(*op).cost_in(&g.model()) + extra, ops + extra)))
        }
    }
}

fn constant(plan: &mut Plan, constants: &mut AHashMap<u128, usize>, c: u128) -> usize {
    *constants.entry(c).or_insert_with(|| {
        plan.steps.push(Step::Const(c));
        plan.steps.len() - 1
    })
}

/// The classes the chosen node of `id` reads to be computed: what a sum subtracts is read as the operand of its negation.
fn needs(g: &EGraph<'_>, id: Id, best: &[Option<Best>], planned: &[u32], out: &mut Vec<Id>) -> Option<()> {
    let chosen = best[id as usize]?;
    match *g.nodes(id).get(chosen.node as usize)? {
        Node::Leaf(_) | Node::Const(_) => {}
        Node::Neg(x) => out.push(x),
        Node::Shift(_, a, b) => out.extend([a, b]),
        Node::Ac(op, kids) => {
            for &k in kids {
                let k = g.find(k);
                match negated(g, op, k, best, planned) {
                    Some(inner) => out.push(inner),
                    None => out.push(k),
                }
            }
        }
    }
    Some(())
}

/// What `k` negates, when it is chosen as a negation in a sum (it is then subtracted, not added).
fn negated(g: &EGraph<'_>, op: Ac, k: Id, best: &[Option<Best>], planned: &[u32]) -> Option<Id> {
    if op != Ac::Add || planned[k as usize] != NONE {
        return None;
    }
    let chosen = best[k as usize]?;
    if chosen.node == PLANNED {
        return None;
    }
    match g.nodes(k)[chosen.node as usize] {
        Node::Neg(inner) => Some(inner),
        _ => None,
    }
}

/// Makes the steps that compute class `root`: first the classes it needs, each after what it needs (a walk with a stack of its own, so a long chain
/// is no deeper than the heap), then one step for each in that order.
fn build<'b>(
    g: &EGraph<'_>,
    bump: &'b SyncBump,
    root: Id,
    best: &[Option<Best>],
    plan: &mut Plan,
    planned: &mut [u32],
    constants: &mut AHashMap<u128, usize>,
) -> Option<usize> {
    let root = g.find(root);
    if planned[root as usize] != NONE {
        return Some(planned[root as usize] as usize);
    }
    // for each class: not met (0), on the way (1), or done (2)
    let mut seen: Table<'b, u8> = table(bump, g.id_bound(), 0);
    let mut order: Vec<Id> = Vec::new();
    let mut stack: Vec<(Id, bool)> = vec![(root, false)];
    let mut deps: Vec<Id> = Vec::new();
    while let Some((id, expanded)) = stack.pop() {
        let id = g.find(id);
        if planned[id as usize] != NONE || seen[id as usize] == 2 {
            continue;
        }
        if expanded {
            seen[id as usize] = 2;
            order.push(id);
            continue;
        }
        if seen[id as usize] == 1 {
            // on the way already: it cannot need itself
            continue;
        }
        seen[id as usize] = 1;
        stack.push((id, true));
        deps.clear();
        needs(g, id, best, planned, &mut deps)?;
        stack.extend(deps.iter().map(|&d| (d, false)));
    }
    for id in order {
        let step = emit(g, id, best, plan, planned, constants)?;
        planned[id as usize] = step as u32;
    }
    Some(planned[root as usize] as usize)
}

/// The step of one class, whose operands have their steps.
fn emit(
    g: &EGraph<'_>,
    id: Id,
    best: &[Option<Best>],
    plan: &mut Plan,
    planned: &[u32],
    constants: &mut AHashMap<u128, usize>,
) -> Option<usize> {
    let chosen = best[id as usize]?;
    let step_of = |c: Id| match planned[g.find(c) as usize] {
        NONE => None,
        step => Some(step as usize),
    };
    Some(match *g.nodes(id).get(chosen.node as usize)? {
        Node::Leaf(l) => {
            plan.steps.push(Step::Leaf(l));
            plan.steps.len() - 1
        }
        Node::Const(c) => constant(plan, constants, c),
        Node::Neg(x) => {
            let zero = constant(plan, constants, 0);
            plan.steps.push(Step::Bin(Op::Sub, zero, step_of(x)?));
            plan.steps.len() - 1
        }
        Node::Shift(op, a, b) => {
            plan.steps.push(Step::Bin(Op::Shift(op), step_of(a)?, step_of(b)?));
            plan.steps.len() - 1
        }
        Node::Ac(op, kids) => {
            // constants go last, and in a sum the negated operands are subtracted
            let mut positive: SmallVec<[Id; 16]> = SmallVec::new();
            let mut negative: SmallVec<[Id; 16]> = SmallVec::new();
            for &k in kids {
                let k = g.find(k);
                match negated(g, op, k, best, planned) {
                    Some(inner) => negative.push(inner),
                    None => positive.push(k),
                }
            }
            positive.sort_by_key(|&k| g.const_of(k).is_some());
            let mut acc = match positive.split_first() {
                Some((&first, _)) => step_of(first)?,
                None => {
                    let zero = constant(plan, constants, 0);
                    let first = negative.remove(0);
                    plan.steps.push(Step::Bin(Op::Sub, zero, step_of(first)?));
                    plan.steps.len() - 1
                }
            };
            for &k in positive.iter().skip(1) {
                plan.steps.push(Step::Bin(Op::Ac(op), acc, step_of(k)?));
                acc = plan.steps.len() - 1;
            }
            for &k in &negative {
                plan.steps.push(Step::Bin(Op::Sub, acc, step_of(k)?));
                acc = plan.steps.len() - 1;
            }
            acc
        }
    })
}
