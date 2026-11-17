//! The pass: the integer arithmetic of each block goes into an e-graph, and what is cheaper comes out.
//!
//! One graph for each block and each integer type. The ops it knows (`arith` add, sub, mul, and, or,
//! xor, max, min and the shifts, of a type of 1 to 128 bits) are its nodes; everything else a value
//! comes from (a block argument, a load, a cast, a value of another block) is a leaf, and a constant is
//! a constant. The **roots** are the values something outside the graph reads. After saturating, each
//! root is planned again from the graph. The plan replaces the ops only when it is cheaper, all or
//! nothing for the graph, so the pass never makes a block worse by its own measure.
//!
//! A new op goes before the root it is for, and reads only what is defined before that root: a leaf of
//! the block is not offered to a root that comes first.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::sync_bump::SyncBump;
use rug::Integer;

use super::{
    extract::{Step, extract},
    sites::{Kind, Site, Src, has_site},
    graph::{Ac, EGraph, Id, Node, Shift, mask},
    rules::{Limits, PATIENCE, saturate_measured},
};
use crate::parser::{
    ir::{
        context::Context,
        flags::OpFlags,
        ids::{BlockId, OpId, TypeId, ValueId},
        op::RegionKind,
        types::Type,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::Matchers,
};

/// Whether a block is looked at for sites before its graph is made (a test turns it off to see what the look misses).
pub(super) static PRECHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `DARK_EGRAPH_TRACE=1` prints one line for each graph.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARK_EGRAPH_TRACE").is_some())
}

#[derive(Debug, Default)]
pub struct EGraphPass;

fn kind_of(name: &str) -> Option<Kind> {
    if name == "arith.subi" {
        return Some(Kind::Sub);
    }
    Ac::from_name(name)
        .map(Kind::Ac)
        .or_else(|| Shift::from_name(name).map(Kind::Shift))
}

/// An op the graph takes in.
struct Member {
    op: OpId,
    pos: usize,
    kind: Kind,
}

/// What a run did, summed over the graphs.
#[derive(Debug, Default, Clone, Copy)]
struct Totals {
    graphs: u64,
    replaced: u64,
    /// The cost of the ops that went, and of the ops that came in their place.
    before: u64,
    after: u64,
    /// Graphs that hit a limit before they saturated.
    limited: u64,
    /// Blocks the look at the ops (`sites`) found nothing in, so no graph was built.
    skipped: u64,
}

impl Pass for EGraphPass {
    fn name(&self) -> &'static str {
        "egraph"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        self.run_counting(cx, target).map(|_| ())
    }
}

impl EGraphPass {
    /// [`Pass::run`], and how many values it replaced (`0` when it left the IR as it was).
    pub fn run_counting(&mut self, cx: &mut PassCx<'_>, target: OpId) -> Result<u64, PassFailure> {
        let ctx = cx.ctx_shared();
        let blocks: Vec<BlockId> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| {
                    matches!(
                        module.region(r).kind,
                        RegionKind::SsaCfg | RegionKind::Callable
                    )
                })
                .flat_map(|r| module.region(r).blocks.to_vec())
                .collect()
        };
        let scratch = cx.scratch();
        let mut ed = cx.edit()?;
        let mut totals = Totals::default();
        for block in blocks {
            block_graphs(&mut ed, ctx, scratch, block, &mut totals);
        }
        drop(ed);
        cx.stat("graphs", totals.graphs);
        cx.stat("replaced", totals.replaced);
        cx.stat("cost-before", totals.before);
        cx.stat("cost-after", totals.after);
        cx.stat("limited", totals.limited);
        cx.stat("skipped", totals.skipped);
        Ok(totals.replaced)
    }
}

/// What the IR says of how big the unsigned value of `v` is: a value zero-extended from a narrower integer is less than `2^narrow`.
fn known_bound(m: &Matchers<'_>, ctx: &Context, v: ValueId, bits: u32) -> Option<u128> {
    let def = m.defining_op(v)?;
    if m.name(def) != "arith.extui" {
        return None;
    }
    let source = width(ctx, m.module().value(*m.module().op(def).operands.first().map(|u| &u.value)?).ty)?;
    (source < bits).then(|| mask(source))
}

/// The width of an integer type the graph can hold.
fn width(ctx: &Context, ty: TypeId) -> Option<u32> {
    if ty != ty.base() {
        return None;
    }
    match ctx.get_type(ty)? {
        Type::Integer(bits) if (1..=128).contains(bits) => Some(*bits),
        _ => None,
    }
}

fn block_graphs(ed: &mut Editor<'_>, ctx: &Context, scratch: &SyncBump, block: BlockId, totals: &mut Totals) {
    let ops: Vec<OpId> = ed.module().block_ops(block).collect();
    // the members, by the type they compute in
    let mut groups: AHashMap<TypeId, Vec<Member>> = AHashMap::new();
    for (pos, &op) in ops.iter().enumerate() {
        let data = ed.module().op(op);
        let Some(kind) = kind_of(ed.module().get_string(data.name)) else {
            continue;
        };
        // an unsigned division or remainder by a constant that is not zero cannot trap: it is as pure as a shift
        let division_by_constant = matches!(kind, Kind::Shift(Shift::DivU | Shift::RemU))
            && data.operands.len() == 2
            && Matchers::new(ed.module(), ctx).const_value(data.operands[1].value).is_some_and(|d| d != 0)
            && !data.flags.intersects(OpFlags::OBSERVABLE_EFFECTS.difference(OpFlags::MAY_TRAP));
        if !(data.flags.contains(OpFlags::PURE) && !data.flags.has_side_effects() || division_by_constant)
            || !data.regions.is_empty()
            || data.results.len() != 1
            || data.operands.len() != 2
        {
            continue;
        }
        let ty = ed.module().value(data.results[0].0).ty;
        if width(ctx, ty).is_none()
            || data
                .operands
                .iter()
                .any(|u| ed.module().value(u.value).ty != ty)
        {
            continue;
        }
        groups.entry(ty).or_default().push(Member { op, pos, kind });
    }
    let mut groups: Vec<(TypeId, Vec<Member>)> = groups.into_iter().collect();
    // a stable order, whatever the hash says
    groups.sort_by_key(|(_, members)| members[0].pos);
    for (ty, members) in groups {
        if members.len() >= 2 {
            graph_of(ed, ctx, scratch, &ops, ty, &members, totals);
        }
    }
}

fn graph_of(
    ed: &mut Editor<'_>,
    ctx: &Context,
    scratch: &SyncBump,
    block_ops: &[OpId],
    ty: TypeId,
    members: &[Member],
    totals: &mut Totals,
) {
    let Some(bits) = width(ctx, ty) else { return };
    // a block with nothing the rules can use is not worth a graph
    if PRECHECK.load(std::sync::atomic::Ordering::Relaxed) {
        let index: AHashMap<ValueId, usize> = members
            .iter()
            .enumerate()
            .map(|(i, m)| (ed.module().op(m.op).results[0].0, i))
            .collect();
        let matchers = Matchers::new(ed.module(), ctx);
        let source = |v: ValueId| -> Src {
            if let Some(&i) = index.get(&v) {
                return Src::Value(i);
            }
            match matchers.const_value(v).and_then(|c| c.to_i128()) {
                Some(c) => Src::Const(c as u128 & mask(bits)),
                None if known_bound(&matchers, ctx, v, bits).is_some() => Src::Narrow(dark_lang_adt::arena::ArenaKey::index(v) as usize),
                None => Src::Leaf(dark_lang_adt::arena::ArenaKey::index(v) as usize),
            }
        };
        let sites: Vec<Site> = members
            .iter()
            .map(|m| {
                let data = ed.module().op(m.op);
                Site {
                    kind: m.kind,
                    a: source(data.operands[0].value),
                    b: source(data.operands[1].value),
                }
            })
            .collect();
        if !has_site(&sites) {
            totals.skipped += 1;
            return;
        }
    }
    let position: AHashMap<OpId, usize> = block_ops.iter().enumerate().map(|(i, &o)| (o, i)).collect();
    let in_graph: AHashSet<OpId> = members.iter().map(|m| m.op).collect();

    // the operands of the nodes and what the rules make are in an arena of this graph, which gives its memory back to the pass's when it is dropped
    let bump = scratch.scratch();
    let mut g = EGraph::new(bits, &bump);
    let mut class_of: AHashMap<ValueId, Id> = AHashMap::new();
    let mut leaves: Vec<ValueId> = Vec::new();
    let mut leaf_pos: Vec<i64> = Vec::new();
    let mut leaf_class: AHashMap<ValueId, Id> = AHashMap::new();

    for member in members {
        let data = ed.module().op(member.op);
        let (a, b) = (data.operands[0].value, data.operands[1].value);
        let result = data.results[0].0;
        let mut class = |g: &mut EGraph, v: ValueId| -> Id {
            if let Some(&c) = class_of.get(&v) {
                return c;
            }
            if let Some(&c) = leaf_class.get(&v) {
                return c;
            }
            let m = Matchers::new(ed.module(), ctx);
            let constant = m
                .const_value(v)
                .and_then(|c| c.to_i128())
                .map(|c| c as u128 & mask(bits));
            let c = match constant {
                Some(c) => g.add(Node::Const(c)),
                None => {
                    let p = m
                        .defining_op(v)
                        .and_then(|d| position.get(&d))
                        .map_or(-1, |&p| p as i64);
                    leaves.push(v);
                    leaf_pos.push(p);
                    let leaf = leaves.len() as u32 - 1;
                    if let Some(bound) = known_bound(&m, ctx, v, bits) {
                        g.set_leaf_bound(leaf, bound);
                    }
                    g.add(Node::Leaf(leaf))
                }
            };
            leaf_class.insert(v, c);
            c
        };
        let (ca, cb) = (class(&mut g, a), class(&mut g, b));
        let id = match member.kind {
            Kind::Ac(op) => g.add_ac(op, &[ca, cb]),
            Kind::Sub => {
                let nb = g.add(Node::Neg(cb));
                g.add_ac(Ac::Add, &[ca, nb])
            }
            Kind::Shift(op) => g.add(Node::Shift(op, ca, cb)),
        };
        class_of.insert(result, id);
    }

    // what something outside the graph reads
    let roots: Vec<&Member> = members
        .iter()
        .filter(|m| {
            let result = ed.module().op(m.op).results[0].0;
            ed.uses()
                .uses_of(result)
                .iter()
                .any(|u| !in_graph.contains(&u.op))
        })
        .collect();
    if roots.is_empty() {
        return;
    }
    totals.graphs += 1;
    let original: u32 = members.iter().map(|m| m.kind.cost()).sum();

    let limits = Limits::scaled(g.node_count(), 32);
    let started = std::time::Instant::now();
    let root_ids: Vec<Id> = roots
        .iter()
        .map(|m| class_of[&ed.module().op(m.op).results[0].0])
        .collect();
    let root_pos: Vec<i64> = roots.iter().map(|m| m.pos as i64).collect();
    let leaf_ok = |l: u32, i: usize| leaf_pos[l as usize] < root_pos[i];
    let stats = saturate_measured(&mut g, limits, PATIENCE, &mut |g| super::extract::cost(g, &root_ids, &leaf_ok));
    let saturating = started.elapsed();
    totals.limited += u64::from(!stats.saturated);
    let started = std::time::Instant::now();
    let Some(plan) = extract(&g, &root_ids, &leaf_ok) else {
        return;
    };
    if trace() {
        eprintln!(
            "egraph: {} ops, {} roots -> {} nodes in {} rounds{} ({} scan, {} apply, {} rebuild, {} extract); cost {} -> {}",
            members.len(),
            roots.len(),
            stats.nodes,
            stats.iterations,
            if stats.saturated { "" } else { " (limit)" },
            format_args!("{:?}", stats.scan),
            format_args!("{:?}", stats.apply),
            format_args!("{:?}", stats.rebuild),
            format_args!("{:?}", started.elapsed()),
            original,
            plan.cost()
        );
        let _ = saturating;
    }
    if plan.cost() >= original {
        return;
    }
    totals.before += u64::from(original);
    totals.after += u64::from(plan.cost());

    // which root each step is made before: the first root whose plan reaches it
    let mut owner: Vec<usize> = vec![0; plan.steps.len()];
    let mut reach = 0usize;
    let mut step = 0usize;
    for (i, &root_step) in plan.roots.iter().enumerate() {
        reach = reach.max(root_step + 1);
        while step < reach {
            owner[step] = i;
            step += 1;
        }
    }
    let mut values: Vec<ValueId> = Vec::with_capacity(plan.steps.len());
    for (s, planned) in plan.steps.iter().enumerate() {
        let anchor = roots[owner[s].min(roots.len() - 1)].op;
        let value = match planned {
            Step::Leaf(l) => leaves[*l as usize],
            Step::Const(c) => {
                let attr = {
                    let m = Matchers::new(ed.module(), ctx);
                    crate::parser::passes::int_constant(&m, ty, bits, &Integer::from(*c)).0
                };
                let made = ed.create_op_before(ctx, anchor, "arith.constant", &[], &[ty], &[("value", attr)]);
                ed.module().op(made).results[0].0
            }
            Step::Bin(op, a, b) => {
                let made =
                    ed.create_op_before(ctx, anchor, op.name(), &[values[*a], values[*b]], &[ty], &[]);
                ed.copy_loc(made, anchor);
                ed.module().op(made).results[0].0
            }
        };
        values.push(value);
    }
    for (i, root) in roots.iter().enumerate() {
        let old = ed.module().op(root.op).results[0].0;
        ed.replace_all_uses(old, values[plan.roots[i]]);
    }
    // what only the roots read is dead now; the last ops go first
    for member in members.iter().rev() {
        let result = ed.module().op(member.op).results[0].0;
        if ed.uses().uses_of(result).is_empty() {
            ed.erase_op(member.op);
        }
    }
    totals.replaced += roots.len() as u64;
}
