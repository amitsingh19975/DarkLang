//! `float-egraph`: equality saturation on the float arithmetic of a block that says `reassoc`.
//!
//! The ops `addf`, `subf`, `negf` and `mulf` of one float type (`f32` or `f64`) that carry `reassoc` are the nodes of a graph: a sum or a product of any number of values (a sorted
//! list, since the order is free), a constant, or a leaf (everything else a value comes from). A difference and a negation are a sum with a product by `-1`. The rules keep every form they find:
//! a sum inside a sum is one sum, constants fold (rounded in the type), a value repeated in a sum is a product (`x + x` is `2x`), a factor two terms share comes out of both
//! (`a*b + a*c` is `a*(b + c)`, `x + 3x` is `4x`), and a product of a constant and a sum goes into it. The cheapest form of each root is taken, with the ops that several roots share written once.
//!
//! A result that is zero (`x - x`, `x * 0`) is made only when every op says `nnan`, `ninf` and `nsz`, and a `+ 0.0` is dropped only under `nsz`: otherwise the sign of a zero or a NaN is
//! not the same. The graph replaces the ops only when it makes fewer.

use ahash::{AHashMap, AHashSet};

use super::cost::CostModel;
use crate::parser::{
    dialects::arith::fastmath::FastMath,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        op::RegionKind,
        types::{FloatKind, Type},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::Matchers,
};

type Id = u32;

#[derive(Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
enum N {
    Leaf(u32),
    /// The bits of the `f64` (an `f32` is held as the `f64` that equals it).
    Const(u64),
    Add(Vec<Id>),
    Mul(Vec<Id>),
    /// `a * b + c`, rounded once (`contract`).
    Fma(Id, Id, Id),
}

/// The limits of one graph.
const ITERATIONS: usize = 8;
/// Nodes for each op of the block (the graph stops growing there: the rules that distribute and factor can make a graph without end).
const NODES_PER_OP: usize = 40;
const NODES_MIN: usize = 200;
const PAIRS: usize = 10;

struct G {
    parent: Vec<Id>,
    classes: Vec<Vec<N>>,
    memo: AHashMap<N, Id>,
    single: bool,
    limit: usize,
    /// A product and a sum may be one fused op (`contract` on every op).
    contract: bool,
    /// A zero may be made (`nnan`, `ninf`, `nsz` on every op).
    may_zero: bool,
    /// The sign of a zero does not matter (`nsz` on every op).
    nsz: bool,
}

impl G {
    fn new(single: bool, may_zero: bool, nsz: bool, contract: bool, limit: usize) -> G {
        G { limit, contract, parent: Vec::new(), classes: Vec::new(), memo: AHashMap::new(), single, may_zero, nsz }
    }

    fn find(&self, mut x: Id) -> Id {
        while self.parent[x as usize] != x {
            x = self.parent[x as usize];
        }
        x
    }

    fn round(&self, x: f64) -> f64 {
        if self.single { f64::from(x as f32) } else { x }
    }

    fn canon(&self, n: &N) -> N {
        match n {
            N::Add(k) | N::Mul(k) => {
                let mut k: Vec<Id> = k.iter().map(|&c| self.find(c)).collect();
                k.sort_unstable();
                if matches!(n, N::Add(_)) { N::Add(k) } else { N::Mul(k) }
            }
            N::Fma(a, b, c) => {
                let (a, b) = (self.find(*a), self.find(*b));
                N::Fma(a.min(b), a.max(b), self.find(*c))
            }
            other => other.clone(),
        }
    }

    fn add(&mut self, n: N) -> Id {
        let n = self.canon(&n);
        match &n {
            N::Add(k) | N::Mul(k) if k.len() == 1 => return k[0],
            N::Add(k) if k.is_empty() => return self.add(N::Const(0f64.to_bits())),
            N::Mul(k) if k.is_empty() => return self.add(N::Const(1f64.to_bits())),
            _ => {}
        }
        if let Some(&c) = self.memo.get(&n) {
            return self.find(c);
        }
        let id = self.parent.len() as Id;
        self.parent.push(id);
        self.classes.push(vec![n.clone()]);
        self.memo.insert(n, id);
        id
    }

    fn konst(&mut self, x: f64) -> Id {
        let x = self.round(x);
        self.add(N::Const(x.to_bits()))
    }

    fn union(&mut self, a: Id, b: Id) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        self.parent[b as usize] = a;
        let moved = std::mem::take(&mut self.classes[b as usize]);
        self.classes[a as usize].extend(moved);
        true
    }

    /// Nodes in their canonical form, a class with each node once; two nodes that became the same join their classes.
    fn rebuild(&mut self) {
        loop {
            self.memo.clear();
            let mut joined = false;
            for c in 0..self.classes.len() as Id {
                if self.find(c) != c {
                    continue;
                }
                let mut nodes: Vec<N> = std::mem::take(&mut self.classes[c as usize]).iter().map(|n| self.canon(n)).collect();
                nodes.sort_unstable();
                nodes.dedup();
                self.classes[c as usize] = nodes.clone();
                for n in nodes {
                    match self.memo.get(&n) {
                        Some(&o) if self.find(o) != c => {
                            let o = self.find(o);
                            self.union(c, o);
                            joined = true;
                        }
                        _ => {
                            self.memo.insert(n, c);
                        }
                    }
                }
            }
            if !joined {
                return;
            }
        }
    }

    fn value_of(&self, c: Id) -> Option<f64> {
        self.classes[self.find(c) as usize].iter().find_map(|n| match n {
            N::Const(b) => Some(f64::from_bits(*b)),
            _ => None,
        })
    }

    fn size(&self) -> usize {
        self.classes.iter().map(Vec::len).sum()
    }

    /// What a rule says of one node: forms equal to it, as nodes (each is added and joined to the class).
    fn rewrites(&mut self, class: Id, node: &N, out: &mut Vec<(Id, N)>, zero: &mut Vec<Id>) {
        let (sum, kids) = match node {
            N::Add(k) => (true, k.clone()),
            N::Mul(k) => (false, k.clone()),
            _ => return,
        };
        let build = |kids: Vec<Id>| if sum { N::Add(kids) } else { N::Mul(kids) };
        // a sum in a sum, a product in a product
        for (i, &k) in kids.iter().enumerate() {
            for inner in self.classes[self.find(k) as usize].clone() {
                let cs = match (&inner, sum) {
                    (N::Add(cs), true) | (N::Mul(cs), false) => cs,
                    _ => continue,
                };
                if cs.iter().any(|&c| self.find(c) == self.find(class)) {
                    continue;
                }
                let mut next: Vec<Id> = kids.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &c)| c).collect();
                next.extend(cs.iter().copied());
                out.push((class, build(next)));
            }
        }
        // constants fold, and the identity goes
        let consts: Vec<(usize, f64)> = kids.iter().enumerate().filter_map(|(i, &k)| self.value_of(k).map(|v| (i, v))).collect();
        if !consts.is_empty() {
            let folded = consts.iter().map(|&(_, v)| v).reduce(|a, b| self.round(if sum { a + b } else { a * b })).unwrap();
            let rest: Vec<Id> = kids.iter().enumerate().filter(|(i, _)| !consts.iter().any(|&(j, _)| j == *i)).map(|(_, &k)| k).collect();
            let zero_made = folded == 0.0;
            let usable = folded.is_finite() && (!zero_made || self.may_zero || (sum && consts.len() == 1 && self.nsz));
            if consts.len() >= 2 && usable {
                let c = self.konst(folded);
                let mut next = rest.clone();
                next.push(c);
                out.push((class, build(next)));
            }
            if consts.len() == 1 {
                let identity = if sum { 0.0 } else { 1.0 };
                // `x + 0.0` is `x` unless x is `-0.0`; `x * 1.0` is always `x`
                if folded == identity && (!sum || self.nsz) {
                    out.push((class, build(rest.clone())));
                }
                if !sum && folded == 0.0 && self.may_zero {
                    zero.push(class);
                }
            }
        }
        if sum {
            // a value repeated is a product
            let mut seen: AHashMap<Id, usize> = AHashMap::new();
            for &k in &kids {
                *seen.entry(self.find(k)).or_default() += 1;
            }
            for (&k, &n) in &seen {
                if n >= 2 && self.value_of(k).is_none() {
                    let mut next: Vec<Id> = kids.iter().copied().filter(|&c| self.find(c) != k).collect();
                    let times = self.konst(n as f64);
                    let product = self.add(N::Mul(vec![k, times]));
                    next.push(product);
                    out.push((class, N::Add(next)));
                }
            }
            // a product and the rest of the sum are one fused op
            if self.contract && kids.len() >= 2 {
                for (i, &k) in kids.iter().enumerate() {
                    for inner in self.classes[self.find(k) as usize].clone() {
                        if let N::Mul(f) = inner {
                            if let [a, b] = f[..] {
                                let rest: Vec<Id> = kids.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &c)| c).collect();
                                let c = self.add(N::Add(rest));
                                out.push((class, N::Fma(a, b, c)));
                            }
                        }
                    }
                }
            }
            // a factor two terms have in common comes out of both
            let n = kids.len().min(PAIRS);
            for i in 0..n {
                for j in i + 1..n {
                    for a in self.factors(kids[i]) {
                        for b in self.factors(kids[j]) {
                            let Some(f) = a.iter().copied().find(|x| b.iter().any(|y| self.find(*x) == self.find(*y))) else { continue };
                            let strip = |g: &mut G, v: &[Id]| -> Id {
                                let mut v = v.to_vec();
                                let at = v.iter().position(|&x| g.find(x) == g.find(f)).unwrap();
                                v.remove(at);
                                g.add(N::Mul(v))
                            };
                            let (ra, rb) = (strip(self, &a), strip(self, &b));
                            let inner = self.add(N::Add(vec![ra, rb]));
                            let product = self.add(N::Mul(vec![f, inner]));
                            let mut next: Vec<Id> = kids.iter().enumerate().filter(|&(x, _)| x != i && x != j).map(|(_, &c)| c).collect();
                            next.push(product);
                            out.push((class, N::Add(next)));
                        }
                    }
                }
            }
        } else if kids.len() == 2 {
            // a constant times a sum goes into it
            for (c, s) in [(kids[0], kids[1]), (kids[1], kids[0])] {
                if self.value_of(c).is_none() {
                    continue;
                }
                for inner in self.classes[self.find(s) as usize].clone() {
                    if let N::Add(terms) = inner {
                        let each: Vec<Id> = terms.iter().map(|&t| self.add(N::Mul(vec![c, t]))).collect();
                        out.push((class, N::Add(each)));
                    }
                }
            }
        }
    }

    /// The ways a value is a product: the factors of each product node, and the value alone (a product of one).
    fn factors(&self, k: Id) -> Vec<Vec<Id>> {
        let mut out = vec![vec![self.find(k)]];
        for n in &self.classes[self.find(k) as usize] {
            if let N::Mul(f) = n {
                out.push(f.clone());
            }
        }
        out
    }

    fn saturate(&mut self) {
        self.rebuild();
        for _ in 0..ITERATIONS {
            let mut found: Vec<(Id, N)> = Vec::new();
            let mut zero: Vec<Id> = Vec::new();
            let snapshot: Vec<(Id, N)> = (0..self.classes.len() as Id)
                .filter(|&c| self.find(c) == c)
                .flat_map(|c| self.classes[c as usize].iter().cloned().map(move |n| (c, n)).collect::<Vec<_>>())
                .collect();
            for (c, n) in snapshot {
                self.rewrites(c, &n, &mut found, &mut zero);
                if self.size() + found.len() > self.limit {
                    break;
                }
            }
            let mut changed = false;
            found.sort_unstable_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
            found.dedup();
            for (c, n) in found {
                if self.size() > self.limit {
                    break;
                }
                let id = self.add(n);
                changed |= self.union(c, id);
            }
            for c in zero {
                let z = self.konst(0.0);
                changed |= self.union(c, z);
            }
            self.rebuild();
            if !changed || self.size() > self.limit {
                break;
            }
        }
    }

    /// The cheapest cost of each class, and the node that gives it; a leaf that `ok` refuses has none.
    fn costs(&self, model: &CostModel, ok: &dyn Fn(u32) -> bool) -> (Vec<u64>, Vec<usize>) {
        const INF: u64 = u64::MAX / 4;
        let n = self.classes.len();
        let mut best = vec![INF; n];
        let mut pick = vec![usize::MAX; n];
        let mut changed = true;
        while changed {
            changed = false;
            for c in 0..n {
                if self.find(c as Id) != c as Id {
                    continue;
                }
                for (i, node) in self.classes[c].iter().enumerate() {
                    let cost = match node {
                        N::Leaf(l) => {
                            if ok(*l) { 0 } else { INF }
                        }
                        N::Const(_) => 0,
                        N::Fma(a, b, c) => [a, b, c].iter().fold(u64::from(model.multiply), |t, &&x| t.saturating_add(best[self.find(x) as usize])).min(INF),
                        N::Add(k) | N::Mul(k) => {
                            let unit = if matches!(node, N::Add(_)) { u64::from(model.simple) } else { u64::from(model.multiply) };
                            let mut total = unit * (k.len() as u64 - 1);
                            for &x in k {
                                total = total.saturating_add(best[self.find(x) as usize]);
                            }
                            total.min(INF)
                        }
                    };
                    if cost < best[c] {
                        best[c] = cost;
                        pick[c] = i;
                        changed = true;
                    }
                }
            }
        }
        (best, pick)
    }
}

#[derive(Debug, Default)]
pub struct FloatEGraphPass;

impl Pass for FloatEGraphPass {
    fn name(&self) -> &'static str {
        "float-egraph"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        self.run_counting(cx, target).map(|_| ())
    }
}

impl FloatEGraphPass {
    pub fn run_counting(&mut self, cx: &mut PassCx<'_>, target: OpId) -> Result<u64, PassFailure> {
        let ctx = cx.ctx_shared();
        let blocks: Vec<BlockId> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| matches!(module.region(r).kind, RegionKind::SsaCfg | RegionKind::Callable))
                .flat_map(|r| module.region(r).blocks.to_vec())
                .collect()
        };
        let model = CostModel::for_target(&cx.module().target);
        let mut ed = cx.edit()?;
        let mut replaced = 0;
        for block in blocks {
            replaced += block_graph(&mut ed, ctx, model, block);
        }
        drop(ed);
        cx.stat("replaced", replaced);
        Ok(replaced)
    }
}

/// The leaves of a graph: the values it reads that no op of it makes (a constant is not one), each with its class and where it is defined.
struct Leaves {
    values: Vec<ValueId>,
    pos: Vec<i64>,
    class: AHashMap<ValueId, Id>,
}

impl Leaves {
    fn class(&mut self, g: &mut G, ed: &Editor<'_>, ctx: &Context, position: &AHashMap<OpId, usize>, class_of: &AHashMap<ValueId, Id>, v: ValueId) -> Id {
        if let Some(&c) = class_of.get(&v) {
            return c;
        }
        if let Some(&c) = self.class.get(&v) {
            return c;
        }
        let m = Matchers::new(ed.module(), ctx);
        let c = match m.const_real(v) {
            Some(r) => g.konst(crate::parser::convert::attrs::real_to_f64(r)),
            None => {
                let p = m.defining_op(v).and_then(|d| position.get(&d)).map_or(-1, |&p| p as i64);
                self.values.push(v);
                self.pos.push(p);
                g.add(N::Leaf(self.values.len() as u32 - 1))
            }
        };
        self.class.insert(v, c);
        c
    }
}

struct Member {
    op: OpId,
    pos: usize,
}

fn flags_of(m: &Matchers<'_>, op: OpId) -> FastMath {
    FastMath::of(m.module(), m.attr(op, "fastmath"))
}

fn fastmath_attr(m: &Matchers<'_>, ctx: &Context, op: OpId) -> Option<AttrId> {
    let key = m.module().attr_key("fastmath");
    match ctx.get_attr(m.module().op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        _ => None,
    }
}

fn float_kind(ctx: &Context, ty: TypeId) -> Option<bool> {
    match ctx.get_type(ty)? {
        Type::Float(FloatKind::F32) => Some(true),
        Type::Float(FloatKind::F64) => Some(false),
        _ => None,
    }
}

fn block_graph(ed: &mut Editor<'_>, ctx: &Context, model: CostModel, block: BlockId) -> u64 {
    let ops: Vec<OpId> = ed.module().block_ops(block).collect();
    let mut by_type: AHashMap<TypeId, Vec<Member>> = AHashMap::new();
    {
        let m = Matchers::new(ed.module(), ctx);
        for (pos, &op) in ops.iter().enumerate() {
            let name = m.name(op);
            if !matches!(name, "arith.addf" | "arith.subf" | "arith.mulf" | "arith.negf") || m.module().op(op).results.len() != 1 {
                continue;
            }
            let ty = m.module().value(m.module().op(op).results[0].0).ty;
            if float_kind(ctx, ty).is_none() || !flags_of(&m, op).has(FastMath::REASSOC) {
                continue;
            }
            by_type.entry(ty).or_default().push(Member { op, pos });
        }
    }
    let mut total = 0;
    for (ty, members) in by_type {
        if members.len() >= 3 {
            total += graph_of(ed, ctx, model, block, ty, members);
        }
    }
    total
}

fn graph_of(ed: &mut Editor<'_>, ctx: &Context, model: CostModel, block: BlockId, ty: TypeId, members: Vec<Member>) -> u64 {
    let single = float_kind(ctx, ty).unwrap();
    let (flag, may_zero, nsz, contract) = {
        let m = Matchers::new(ed.module(), ctx);
        let first = fastmath_attr(&m, ctx, members[0].op);
        // one set of flags for all of them: what is written is allowed what the ops were
        if members.iter().any(|mem| fastmath_attr(&m, ctx, mem.op) != first) {
            return 0;
        }
        let Some(flag) = first else { return 0 };
        let f = flags_of(&m, members[0].op);
        (flag, f.has(FastMath::NNAN) && f.has(FastMath::NINF) && f.has(FastMath::NSZ), f.has(FastMath::NSZ), f.has(FastMath::CONTRACT))
    };
    let in_graph: AHashSet<OpId> = members.iter().map(|m| m.op).collect();
    let mut g = G::new(single, may_zero, nsz, contract, (members.len() * NODES_PER_OP).max(NODES_MIN));
    let mut class_of: AHashMap<ValueId, Id> = AHashMap::new();
    let position: AHashMap<OpId, usize> = ed.module().block_ops(block).enumerate().map(|(i, o)| (o, i)).collect();
    let mut st = Leaves { values: Vec::new(), pos: Vec::new(), class: AHashMap::new() };
    let minus_one = g.konst(-1.0);
    let build = |g: &mut G, name: &str, cs: &[Id]| -> Option<Id> {
        Some(match (name, cs) {
            ("arith.addf", [a, b]) => g.add(N::Add(vec![*a, *b])),
            ("arith.subf", [a, b]) => {
                let nb = g.add(N::Mul(vec![*b, minus_one]));
                g.add(N::Add(vec![*a, nb]))
            }
            ("arith.mulf", [a, b]) => g.add(N::Mul(vec![*a, *b])),
            ("arith.negf", [a]) => g.add(N::Mul(vec![*a, minus_one])),
            _ => return None,
        })
    };
    for member in &members {
        let (name, reads, result) = {
            let m = Matchers::new(ed.module(), ctx);
            let op = ed.module().op(member.op);
            let reads: Vec<ValueId> = op.operands.iter().map(|u| u.value).collect();
            (m.name(member.op), reads, op.results[0].0)
        };
        let cs: Vec<Id> = reads.iter().map(|&v| st.class(&mut g, ed, ctx, &position, &class_of, v)).collect();
        let Some(id) = build(&mut g, name, &cs) else { return 0 };
        class_of.insert(result, id);
    }
    // a value of another block that a reassoc op made (the same flags) is also what that op says, so the graph can see it is the sum or the product it is read as
    let mut work: Vec<(ValueId, u8)> = st.values.iter().map(|&v| (v, 0)).collect();
    let mut budget = 48;
    while let Some((v, depth)) = work.pop() {
        if depth >= 3 || budget == 0 {
            continue;
        }
        let def = {
            let m = Matchers::new(ed.module(), ctx);
            m.defining_op(v).filter(|d| {
                !in_graph.contains(d)
                    && matches!(m.name(*d), "arith.addf" | "arith.subf" | "arith.mulf" | "arith.negf")
                    && m.module().op(*d).results.len() == 1
                    && m.module().value(v).ty == ty
                    && fastmath_attr(&m, ctx, *d) == Some(flag)
            }).map(|d| (m.name(d), m.module().op(d).operands.iter().map(|u| u.value).collect::<Vec<_>>()))
        };
        let Some((name, reads)) = def else { continue };
        budget -= 1;
        let before = st.values.len();
        let cs: Vec<Id> = reads.iter().map(|&r| st.class(&mut g, ed, ctx, &position, &class_of, r)).collect();
        for &r in &st.values[before..] {
            work.push((r, depth + 1));
        }
        let Some(made) = build(&mut g, name, &cs) else { continue };
        let whole = st.class(&mut g, ed, ctx, &position, &class_of, v);
        g.union(whole, made);
    }
    let (leaves, leaf_pos) = (st.values, st.pos);
    let roots: Vec<&Member> = members
        .iter()
        .filter(|m| {
            let result = ed.module().op(m.op).results[0].0;
            ed.uses().uses_of(result).iter().any(|u| !in_graph.contains(&u.op))
        })
        .collect();
    if roots.is_empty() {
        return 0;
    }
    let root_ids: Vec<Id> = roots.iter().map(|m| class_of[&ed.module().op(m.op).results[0].0]).collect();
    let started = std::time::Instant::now();
    g.saturate();
    if std::env::var_os("DARK_EGRAPH_TRACE").is_some() {
        eprintln!("float-egraph: {} ops, {} roots -> {} nodes in {:?}", members.len(), roots.len(), g.size(), started.elapsed());
    }

    // what each root is, class by class; the ops that several roots share are written once, before the first root that needs them
    let mut order: Vec<(Id, usize, usize)> = Vec::new(); // class, node, owner root
    let mut done: AHashSet<Id> = AHashSet::new();
    let mut root_class: Vec<Id> = Vec::new();
    for (i, &r) in root_ids.iter().enumerate() {
        let pos = roots[i].pos as i64;
        let (best, pick) = g.costs(&model, &|l| leaf_pos[l as usize] < pos);
        let r = g.find(r);
        if best[r as usize] >= u64::MAX / 8 {
            return 0;
        }
        root_class.push(r);
        // children first, with an explicit stack
        let mut stack: Vec<(Id, bool)> = vec![(r, false)];
        while let Some((c, expanded)) = stack.pop() {
            let c = g.find(c);
            if done.contains(&c) {
                continue;
            }
            let node = &g.classes[c as usize][pick[c as usize]];
            match node {
                N::Fma(fa, fb, fc) if !expanded => {
                    stack.push((c, true));
                    stack.push((*fa, false));
                    stack.push((*fb, false));
                    stack.push((*fc, false));
                }
                N::Add(k) | N::Mul(k) if !expanded => {
                    stack.push((c, true));
                    for &x in k {
                        stack.push((x, false));
                    }
                }
                _ => {
                    done.insert(c);
                    order.push((c, pick[c as usize], i));
                }
            }
        }
    }
    let new_ops: usize = order.iter().map(|&(c, n, _)| match &g.classes[c as usize][n] {
        N::Add(k) | N::Mul(k) => k.len() - 1,
        N::Fma(..) => 1,
        _ => 0,
    }).sum();
    if new_ops >= members.len() {
        return 0;
    }

    let mut values: AHashMap<Id, ValueId> = AHashMap::new();
    for &(c, n, owner) in &order {
        let anchor = roots[owner].op;
        let node = g.classes[c as usize][n].clone();
        let value = match node {
            N::Leaf(l) => leaves[l as usize],
            N::Const(bits) => {
                let (attr, cty) = {
                    let m = Matchers::new(ed.module(), ctx);
                    crate::parser::passes::float_value(&m, ty, f64::from_bits(bits)).expect("a float constant")
                };
                let made = ed.create_op_before(ctx, anchor, "arith.constant", &[], &[cty], &[("value", attr)]);
                ed.module().op(made).results[0].0
            }
            N::Fma(a, b, c) => {
                let (a, b, c) = (values[&g.find(a)], values[&g.find(b)], values[&g.find(c)]);
                let made = ed.create_op_before(ctx, anchor, "math.fma", &[a, b, c], &[ty], &[("fastmath", flag)]);
                ed.copy_loc(made, anchor);
                ed.module().op(made).results[0].0
            }
            N::Add(k) | N::Mul(k) => {
                let name = if matches!(g.classes[c as usize][n], N::Add(_)) { "arith.addf" } else { "arith.mulf" };
                // constants last, so a reader (and the rules for a constant on the right) finds them
                let mut kids: Vec<Id> = k.iter().map(|&x| g.find(x)).collect();
                kids.sort_by_key(|&x| (g.value_of(x).is_some(), x));
                let mut acc = values[&kids[0]];
                for &x in &kids[1..] {
                    let made = ed.create_op_before(ctx, anchor, name, &[acc, values[&x]], &[ty], &[("fastmath", flag)]);
                    ed.copy_loc(made, anchor);
                    acc = ed.module().op(made).results[0].0;
                }
                acc
            }
        };
        values.insert(c, value);
    }
    for (i, root) in roots.iter().enumerate() {
        let old = ed.module().op(root.op).results[0].0;
        ed.replace_all_uses(old, values[&root_class[i]]);
    }
    for member in members.iter().rev() {
        let result = ed.module().op(member.op).results[0].0;
        if ed.uses().uses_of(result).is_empty() {
            ed.erase_op(member.op);
        }
    }
    roots.len() as u64
}
