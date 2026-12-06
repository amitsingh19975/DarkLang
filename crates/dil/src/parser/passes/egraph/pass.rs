//! The pass: the integer arithmetic of each block goes into an e-graph, and what is cheaper comes out.
//!
//! One graph for each block, with every integer width in it. The ops it knows (`arith` add, sub, mul, and, or,
//! xor, max, min, the shifts and divisions by constants, the changes of width, the comparisons and the selects, on integers of 1 to 128 bits) are its nodes;
//! everything else a value comes from (a block argument, a load, a value of another block) is a leaf, and a constant is a constant. The **roots** are the values something outside the graph reads. After saturating, each
//! root is planned again from the graph. The plan replaces the ops only when it is cheaper, all or
//! nothing for the graph, so the pass never makes a block worse by its own measure.
//!
//! A new op goes before the root it is for, and reads only what is defined before that root: a leaf of
//! the block is not offered to a root that comes first.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::sync_bump::SyncBump;
use rug::Integer;

use super::{
    cost::CostModel,
    extract::{Step, extract},
    graph::{Ac, CastKind, EGraph, Id, Node, Pred, Shift, mask},
    rules::{Limits, PATIENCE, saturate_measured},
    sites::{Kind, Site, Src, has_site},
};
use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        loc::TokenSpanIndex,
        flags::OpFlags,
        ids::{BlockId, OpId, ValueId},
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
                .filter(|&r| matches!(module.region(r).kind, RegionKind::SsaCfg | RegionKind::Callable))
                .flat_map(|r| module.region(r).blocks.to_vec())
                .collect()
        };
        let scratch = cx.scratch();
        // what an op costs on the target of the module
        let model = CostModel::for_target(&cx.module().target);
        let mut ed = cx.edit()?;
        let mut totals = Totals::default();
        for block in blocks {
            block_graph(&mut ed, ctx, scratch, model, block, &mut totals);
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

/// What the IR says of how big the unsigned value of `v` is: zero-extension from a narrower width,
/// bitmasking (`arith.andi`), unsigned remainder (`arith.remui`), `arith.assume_range`, or function
/// `arg_attrs` `{range = [lo, hi]}`.
fn known_bound(m: &Matchers<'_>, ctx: &Context, v: ValueId, bits: u32) -> Option<u128> {
    if let Some(def) = m.defining_op(v) {
        match m.name(def) {
            "arith.extui" => {
                let source = width(
                    ctx,
                    m.module()
                        .value(*m.module().op(def).operands.first().map(|u| &u.value)?)
                        .ty,
                )?;
                return (source < bits).then(|| mask(source));
            }
            "arith.andi" => {
                let ops = &m.module().op(def).operands;
                if ops.len() == 2 {
                    if let Some(c) = m.const_value(ops[1].value).and_then(|x| x.to_i128()) {
                        let u = c as u128 & mask(bits);
                        if u < mask(bits) {
                            return Some(u);
                        }
                    }
                    if let Some(c) = m.const_value(ops[0].value).and_then(|x| x.to_i128()) {
                        let u = c as u128 & mask(bits);
                        if u < mask(bits) {
                            return Some(u);
                        }
                    }
                }
            }
            "arith.remui" => {
                let ops = &m.module().op(def).operands;
                if ops.len() == 2
                    && let Some(c) = m.const_value(ops[1].value).and_then(|x| x.to_i128())
                {
                    let u = c as u128 & mask(bits);
                    if u > 0 && u - 1 < mask(bits) {
                        return Some(u - 1);
                    }
                }
            }
            "arith.assume_range" => {
                if let Some(AttrValue::List(items, _) | AttrValue::DenseArray { values: items, .. }) =
                    m.attr(def, "range")
                    && items.len() == 2
                {
                    let get = |a: &AttrValue| match a {
                        AttrValue::Int(id, _) => m.module().get_int(*id),
                        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                            AttrValue::Int(id, _) => m.module().get_int(*id),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let (Some(lo), Some(hi)) = (get(&items[0]), get(&items[1]))
                        && lo >= 0
                        && hi >= lo
                        && (hi as u128) < mask(bits)
                    {
                        return Some(hi as u128);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// The width of an integer type the graph can hold.
fn width(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> Option<u32> {
    if ty != ty.base() {
        return None;
    }
    match ctx.get_type(ty)? {
        Type::Integer(bits) if (1..=128).contains(bits) => Some(*bits),
        _ => None,
    }
}

/// An op the graph can take in: what it is, what it reads (up to three values), and what it makes.
#[derive(Clone, Copy)]
struct Eligible {
    kind: Kind,
    operands: [ValueId; 3],
    count: usize,
    result: ValueId,
}

impl Eligible {
    fn reads(&self) -> &[ValueId] {
        &self.operands[..self.count]
    }
}

/// Whether `op` is an integer op of the graph, and if it is, what it is: the arithmetic on one width (an unsigned or signed division or remainder only by a
/// constant that cannot make it trap), a change of width, a comparison (to a bit), or a select on a bit.
fn eligible(ed: &Editor<'_>, ctx: &Context, op: OpId) -> Option<Eligible> {
    let module = ed.module();
    let data = module.op(op);
    if data.results.len() != 1 || !data.regions.is_empty() {
        return None;
    }
    let name = module.get_string(data.name);
    let result = data.results[0].0;
    let wr = width(ctx, module.value(result).ty)?;
    let w = |i: usize| data.operands.get(i).and_then(|u| width(ctx, module.value(u.value).ty));
    let pure = data.flags.contains(OpFlags::PURE) && !data.flags.has_side_effects();
    let (kind, count) = if let Some(kind) = CastKind::from_name(name) {
        let wa = w(0)?;
        let ok = data.operands.len() == 1 && if kind == CastKind::Trunc { wr < wa } else { wr > wa };
        if !ok || !pure {
            return None;
        }
        (Kind::Cast(kind), 1)
    } else if name == "arith.cmpi" {
        let pred = match Matchers::new(module, ctx).attr(op, "predicate") {
            Some(AttrValue::Str(p, _)) => Pred::from_name(module.get_string(*p))?,
            _ => return None,
        };
        if data.operands.len() != 2 || wr != 1 || w(0)? != w(1)? || !pure {
            return None;
        }
        (Kind::Cmp(pred), 2)
    } else if name == "arith.select" {
        if data.operands.len() != 3 || w(0)? != 1 || w(1)? != wr || w(2)? != wr || !pure {
            return None;
        }
        (Kind::Select, 3)
    } else {
        let kind = if name == "arith.subi" {
            Kind::Sub
        } else {
            Ac::from_name(name).map(Kind::Ac).or_else(|| Shift::from_name(name).map(Kind::Shift))?
        };
        // an unsigned or signed division or remainder by a constant that cannot trap (`d != 0`, and for signed `d != -1`)
        let division_by_constant = matches!(kind, Kind::Shift(Shift::DivU | Shift::RemU | Shift::DivS | Shift::RemS))
            && data.operands.len() == 2
            && Matchers::new(module, ctx).const_value(data.operands[1].value).is_some_and(|d| {
                let unsigned = d.to_i128().map(|v| v as u128 & mask(wr));
                let minus_one = matches!(kind, Kind::Shift(Shift::DivS | Shift::RemS)) && unsigned == Some(mask(wr));
                d != 0 && !minus_one
            })
            && !data.flags.intersects(OpFlags::OBSERVABLE_EFFECTS.difference(OpFlags::MAY_TRAP));
        if !(pure || division_by_constant) || data.operands.len() != 2 || w(0)? != wr || w(1)? != wr {
            return None;
        }
        (kind, 2)
    };
    let mut operands = [data.operands[0].value; 3];
    for (slot, u) in operands.iter_mut().zip(data.operands.iter()) {
        *slot = u.value;
    }
    Some(Eligible { kind, operands, count, result })
}

/// How far down, and how many, of the definitions of values from other blocks are read into a graph.
const EXTERNAL_DEPTH: u8 = 3;
const EXTERNALS: usize = 48;

/// The ops of other blocks that make the values a graph reads (and what they read, down to [`EXTERNAL_DEPTH`]), each after what it reads. A value of a block
/// that dominates this one is there to be read whole, and what it is made of is there to be read as well: a mask of what is already masked, a sum with what
/// it was taken from. The walk has a stack of its own.
fn externals(ed: &Editor<'_>, ctx: &Context, members: &[Member], here: &AHashMap<OpId, usize>) -> Vec<Eligible> {
    let mut found: Vec<Eligible> = Vec::new();
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    let mut stack: Vec<(ValueId, bool, u8)> = Vec::new();
    let m = Matchers::new(ed.module(), ctx);
    for member in members {
        for operand in &ed.module().op(member.op).operands {
            stack.push((operand.value, false, 0));
        }
    }
    while let Some((v, expanded, depth)) = stack.pop() {
        if expanded {
            if let Some(def) = m.defining_op(v).and_then(|d| eligible(ed, ctx, d)) {
                found.push(def);
            }
            continue;
        }
        if !seen.insert(v) || found.len() >= EXTERNALS {
            continue;
        }
        let Some(op) = m.defining_op(v) else { continue };
        // the ops of this block are the members (or ops the graph does not take), and a constant is a constant
        if here.contains_key(&op) || m.const_value(v).is_some() {
            continue;
        }
        let Some(def) = eligible(ed, ctx, op) else { continue };
        if depth >= EXTERNAL_DEPTH {
            continue;
        }
        stack.push((v, true, depth));
        for &read in def.reads().iter().rev() {
            stack.push((read, false, depth + 1));
        }
    }
    found
}

fn block_graph(ed: &mut Editor<'_>, ctx: &Context, scratch: &SyncBump, model: CostModel, block: BlockId, totals: &mut Totals) {
    let ops: Vec<OpId> = ed.module().block_ops(block).collect();
    let members: Vec<Member> = ops
        .iter()
        .enumerate()
        .filter_map(|(pos, &op)| eligible(ed, ctx, op).map(|e| Member { op, pos, kind: e.kind }))
        .collect();
    graph_of(ed, ctx, scratch, model, &ops, &members, totals);
}

fn graph_of(
    ed: &mut Editor<'_>,
    ctx: &Context,
    scratch: &SyncBump,
    model: CostModel,
    block_ops: &[OpId],
    members: &[Member],
    totals: &mut Totals,
) {
    let position: AHashMap<OpId, usize> = block_ops.iter().enumerate().map(|(i, &o)| (o, i)).collect();
    let outside = externals(ed, ctx, members, &position);
    // one op alone is a graph only when it reads what other blocks made (a mask of what is already masked)
    if members.len() < 2 && (outside.is_empty() || members.is_empty()) {
        return;
    }
    let vwidth = |ed: &Editor<'_>, v: ValueId| width(ctx, ed.module().value(v).ty).expect("a value of the graph is an integer");
    // a block with nothing the rules can use is not worth a graph
    if PRECHECK.load(std::sync::atomic::Ordering::Relaxed) {
        let all: Vec<Eligible> = outside
            .iter()
            .copied()
            .chain(members.iter().map(|m| eligible(ed, ctx, m.op).expect("a member is eligible")))
            .collect();
        let index: AHashMap<ValueId, usize> = all.iter().enumerate().map(|(i, e)| (e.result, i)).collect();
        let matchers = Matchers::new(ed.module(), ctx);
        let source = |v: ValueId| -> Src {
            if let Some(&i) = index.get(&v) {
                return Src::Value(i);
            }
            let bits = vwidth(ed, v);
            match matchers.const_value(v).and_then(|c| c.to_i128()) {
                Some(c) => Src::Const(c as u128 & mask(bits)),
                None if known_bound(&matchers, ctx, v, bits).is_some() => Src::Narrow(dark_lang_adt::arena::ArenaKey::index(v) as usize),
                None => Src::Leaf(dark_lang_adt::arena::ArenaKey::index(v) as usize),
            }
        };
        let sites: Vec<Site> = all
            .iter()
            .map(|e| {
                let at = |i: usize| if i < e.count { source(e.operands[i]) } else { Src::Const(0) };
                Site { kind: e.kind, a: at(0), b: at(1), c: at(2) }
            })
            .collect();
        if !has_site(&sites) {
            totals.skipped += 1;
            return;
        }
    }
    let in_graph: AHashSet<OpId> = members.iter().map(|m| m.op).collect();

    // the operands of the nodes and what the rules make are in an arena of this graph, which gives its memory back to the pass's when it is dropped
    let bump = scratch.scratch();
    let mut g = EGraph::new(64, &bump);
    g.set_model(model);
    let mut class_of: AHashMap<ValueId, Id> = AHashMap::new();
    let mut leaves: Vec<ValueId> = Vec::new();
    let mut leaf_pos: Vec<i64> = Vec::new();
    let mut leaf_class: AHashMap<ValueId, Id> = AHashMap::new();

    // the class of a value that is not the result of a member: a constant, or a leaf (a value of another block is there to be read whole)
    let mut class = |g: &mut EGraph, class_of: &AHashMap<ValueId, Id>, v: ValueId| -> Id {
        if let Some(&c) = class_of.get(&v) {
            return c;
        }
        if let Some(&c) = leaf_class.get(&v) {
            return c;
        }
        let m = Matchers::new(ed.module(), ctx);
        let bits = vwidth(ed, v);
        let constant = m
            .const_value(v)
            .and_then(|c| c.to_i128())
            .map(|c| c as u128 & mask(bits));
        let c = match constant {
            Some(c) => g.konst(c, bits),
            None => {
                let p = m
                    .defining_op(v)
                    .and_then(|d| position.get(&d))
                    .map_or(-1, |&p| p as i64);
                leaves.push(v);
                leaf_pos.push(p);
                let leaf = leaves.len() as u32 - 1;
                g.set_leaf_width(leaf, bits);
                if let Some(bound) = known_bound(&m, ctx, v, bits) {
                    g.set_leaf_bound(leaf, bound);
                }
                g.add(Node::Leaf(leaf))
            }
        };
        leaf_class.insert(v, c);
        c
    };
    let node_of = |g: &mut EGraph, e: &Eligible, cs: [Id; 3], result_bits: u32| -> Id {
        match e.kind {
            Kind::Ac(op) => g.add_ac(op, &[cs[0], cs[1]]),
            Kind::Sub => {
                let nb = g.add(Node::Neg(cs[1]));
                g.add_ac(Ac::Add, &[cs[0], nb])
            }
            Kind::Shift(op) => g.add(Node::Shift(op, cs[0], cs[1])),
            Kind::Cast(kind) => g.add(Node::Cast(kind, cs[0], result_bits as u8)),
            Kind::Cmp(pred) => g.add(Node::Cmp(pred, cs[0], cs[1])),
            Kind::Select => g.add(Node::Select(cs[0], cs[1], cs[2])),
        }
    };

    // what the values of other blocks are made of: the class of such a value is the value itself and what it is made of
    for def in &outside {
        let mut cs = [0; 3];
        for (slot, &v) in cs.iter_mut().zip(def.reads()) {
            *slot = class(&mut g, &class_of, v);
        }
        let made = node_of(&mut g, def, cs, vwidth(ed, def.result));
        let whole = class(&mut g, &class_of, def.result);
        g.union(whole, made);
    }
    g.rebuild();
    for member in members {
        let e = eligible(ed, ctx, member.op).expect("a member is eligible");
        let mut cs = [0; 3];
        for (slot, &v) in cs.iter_mut().zip(e.reads()) {
            *slot = class(&mut g, &class_of, v);
        }
        let id = node_of(&mut g, &e, cs, vwidth(ed, e.result));
        class_of.insert(e.result, id);
    }

    // what something outside the graph reads
    let roots: Vec<&Member> = members
        .iter()
        .filter(|m| {
            let result = ed.module().op(m.op).results[0].0;
            ed.uses().uses_of(result).iter().any(|u| !in_graph.contains(&u.op))
        })
        .collect();
    if roots.is_empty() {
        return;
    }
    totals.graphs += 1;
    let original: u32 = members.iter().map(|m| m.kind.cost_in(&g.model())).sum();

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
    // cheaper, or as cheap and fewer ops (a minimum for a compare and a select)
    if plan.cost() > original || (plan.cost() == original && plan.ops() >= members.len()) {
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
    let int = |bits: u32| ctx.intern_type(Type::Integer(bits));
    let mut values: Vec<ValueId> = Vec::with_capacity(plan.steps.len());
    for (s, planned) in plan.steps.iter().enumerate() {
        let anchor = roots[owner[s].min(roots.len() - 1)].op;
        let bits = plan.widths[s];
        let value = match planned {
            Step::Leaf(l) => leaves[*l as usize],
            Step::Const(c, _) => {
                let ty = int(bits);
                let attr = {
                    let m = Matchers::new(ed.module(), ctx);
                    crate::parser::passes::int_constant(&m, ty, bits, &Integer::from(*c)).0
                };
                let made = ed.create_op_before(ctx, anchor, "arith.constant", &[], &[ty], &[("value", attr)]);
                ed.module().op(made).results[0].0
            }
            Step::Bin(op, a, b) => {
                let made = ed.create_op_before(ctx, anchor, op.name(), &[values[*a], values[*b]], &[int(bits)], &[]);
                ed.copy_loc(made, anchor);
                ed.module().op(made).results[0].0
            }
            Step::Cast(kind, a, to) => {
                let made = ed.create_op_before(ctx, anchor, kind.name(), &[values[*a]], &[int(*to)], &[]);
                ed.copy_loc(made, anchor);
                ed.module().op(made).results[0].0
            }
            Step::Cmp(pred, a, b) => {
                let name = ed.module().intern_string(pred.name());
                let attr = ctx.intern_attr(AttrValue::Str(name, TokenSpanIndex::INVALID));
                let made = ed.create_op_before(ctx, anchor, "arith.cmpi", &[values[*a], values[*b]], &[int(1)], &[("predicate", attr)]);
                ed.copy_loc(made, anchor);
                ed.module().op(made).results[0].0
            }
            Step::Select(c, a, b) => {
                let made = ed.create_op_before(ctx, anchor, "arith.select", &[values[*c], values[*a], values[*b]], &[int(bits)], &[]);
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
