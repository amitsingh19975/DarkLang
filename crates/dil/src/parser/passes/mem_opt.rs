//! Memory part of `gvn`: a value stored is not loaded again, and a store nobody reads is not made.
//!
//! For `memref.load` and `memref.store`. A load is forwarded from what is known on every path into its block (found
//! by dataflow over the function); a dead store is only found within a block:
//!
//! ```text
//! memref.store %x, %m[%i]          memref.store %x, %m[%i]
//! %a = memref.load %m[%i]    =>    (%a is %x)             a load of what was just stored or loaded
//! %b = memref.load %m[%i]          (%b is %x)
//!
//! memref.store %x, %m[%i]          (gone)                 a store overwritten before anything reads it
//! memref.store %y, %m[%i]          memref.store %y, %m[%i]
//! ```
//!
//! What a store may change decides what is still known after it, and that is where the ownership
//! modes pay off. Two places do not alias when they are
//! - the same buffer at indices that differ by a constant;
//! - different buffers, one of which is exclusive (an `{own}`, `{mut}` or `{out}` parameter: nothing
//!   else reaches it) or a local `alloc` / `alloca` that has not escaped, or both are local
//!   allocations, or one is a local allocation and the other a parameter.
//!
//! A call may write what it is given as `{mut}`, `{out}` or `{own}` (or with no mode), and what it can
//! reach of the rest. What survives it is what it cannot reach: a `{borrow}` parameter (read only for
//! the whole call), an exclusive parameter or a non-escaping local allocation not passed to it. An op
//! with effects this does not know ends everything.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, UseSlot},
    passes::{
        ownership::parameter_modes,
        purity::{callee_name, points_at_memory, pure_functions},
    },
    rewrite::Matchers,
};

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum Idx {
    Const(i128),
    Val(ValueId),
}

/// A place: the memref value and the indices.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct Key(pub(super) ValueId, pub(super) Vec<Idx>);

struct CallFact {
    callee: IdentifierId,
    operands: Vec<ValueId>,
    results: Vec<ValueId>,
    reads_memory: bool,
}

struct Fact {
    value: ValueId,
    /// The store that wrote it, while nothing has read it.
    store: Option<OpId>,
    read: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Root {
    /// A parameter marked `own`, `mut` or `out`: nothing else reaches it.
    Exclusive,
    /// A parameter marked `borrow`: read only.
    Borrowed,
    /// A parameter with no mode.
    Param,
    /// A `memref.alloc` or `memref.alloca` made here; whether it ever leaves.
    Local {
        escapes: bool,
    },
    Unknown,
}

/// What `forward` needs from the whole module: the functions, what the parameters of each say about aliasing, and
/// the functions that are pure. `None` when there is nothing to do (most programs touch no memref and make no call).
pub(super) struct Facts {
    functions: Vec<OpId>,
    modes: AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    pure: AHashSet<IdentifierId>,
}

pub(super) fn facts(module: &Module, ctx: &Context, target: OpId) -> Option<Facts> {
    let names = [
        "memref.load",
        "memref.store",
        "llvm.load",
        "llvm.store",
        "func.call",
    ]
    .map(|n| module.intern_string(n));
    if !module.ops.iter().any(|(_, op)| names.contains(&op.name)) {
        return None;
    }
    let root = module.root;
    let pure = pure_functions(module, ctx, root);
    let func = module.intern_string("func.func");
    let functions: Vec<OpId> = ops_under(module, target)
        .into_iter()
        .filter(|&o| module.op(o).name == func)
        .collect();
    let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(module, root)
        .into_iter()
        .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
        .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
        .collect();
    Some(Facts {
        functions,
        modes,
        pure,
    })
}

/// Forwards loads and drops dead stores in every function: (loads removed, stores removed).
pub(super) fn forward(ed: &mut Editor<'_>, ctx: &Context, facts: &Facts) -> (u64, u64) {
    let (mut forwarded, mut dead) = (0u64, 0u64);
    for &f in &facts.functions {
        let Some(&region) = ed.module().op(f).regions.first() else {
            continue;
        };
        if !matches!(
            ed.module().region(region).kind,
            RegionKind::SsaCfg | RegionKind::Callable
        ) {
            continue;
        }
        let roots = roots_of(ed, ctx, f, region, &facts.modes);
        let (fw, de) = function(ed, ctx, region, &roots, &facts.pure);
        forwarded += fw;
        dead += de;
    }
    (forwarded, dead)
}

/// Partial redundancy of loads. A load that is the first thing a block does (nothing but pure ops and other loads
/// before it) of a place that is known at the end of all but one of the blocks that branch to it is made redundant
/// on that path too: the missing path loads it (it was going to anyway), and the block takes the value as an argument.
/// Round a loop this lifts the load out: the back edge passes the argument on, which makes it trivial, and what is left
/// is one load before the loop. Returns how many loads were replaced.
fn load_pre(
    ed: &mut Editor<'_>,
    ctx: &Context,
    region: RegionId,
    order: &[BlockId],
    outs: &AHashMap<BlockId, Known>,
) -> u64 {
    use crate::parser::ir::flags::OpFlags;
    let dom = crate::parser::analysis::DominanceInfo::default();
    // every branch into each block: the op, which successor, the block it is in
    let mut edges: AHashMap<BlockId, Vec<(OpId, usize, BlockId)>> = AHashMap::new();
    let all: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for &b in &all {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            for (i, s) in ed.module().op(tail).successors.iter().enumerate() {
                edges.entry(s.block).or_default().push((tail, i, b));
            }
        }
    }
    let mut done = 0;
    for &b in order.iter().skip(1) {
        let Some(into) = edges.get(&b).cloned() else {
            continue;
        };
        // a branch from a block nothing reaches would need an argument too, and has no value to give
        if into.len() < 2 || into.iter().any(|(_, _, p)| !outs.contains_key(p)) {
            continue;
        }
        let ops: Vec<OpId> = ed.module().block_ops(b).collect();
        for op in ops {
            let module = ed.module();
            let data = module.op(op);
            let name = module.get_string(data.name);
            let load = matches!(name, "memref.load" | "llvm.load")
                && data.results.len() == 1
                && !data.operands.is_empty();
            if !load {
                // anything but a pure op ends the stretch in which a load is certain to happen before an effect
                if data.flags.has_side_effects()
                    || data
                        .flags
                        .intersects(OpFlags::MAY_LOAD | OpFlags::MAY_STORE)
                {
                    break;
                }
                continue;
            }
            let no_attrs = match ctx.get_attr(data.attrs) {
                None => true,
                Some(AttrValue::Dict(items, _)) => items.is_empty(),
                Some(_) => false,
            };
            if !no_attrs {
                continue;
            }
            let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
            let (result, ty) = (data.results[0].0, module.value(data.results[0].0).ty);
            let key = key_of(&Matchers::new(module, ctx), operands[0], &operands[1..]);
            // what each predecessor knows about the place
            let mut value_in: AHashMap<BlockId, ValueId> = AHashMap::new();
            let mut missing: Vec<BlockId> = Vec::new();
            for &(_, _, p) in &into {
                if value_in.contains_key(&p) || missing.contains(&p) {
                    continue;
                }
                match outs.get(&p).and_then(|o| {
                    o.iter()
                        .find(|(k, v)| *k == key && module.value(*v).ty == ty)
                }) {
                    Some((_, v)) => {
                        value_in.insert(p, *v);
                    }
                    None => missing.push(p),
                }
            }
            let [lacking] = missing[..] else { continue };
            if value_in.is_empty() {
                continue;
            }
            // the only way out of the missing block is into this one, and the address is there to be read
            let tail = module.block_tail(lacking);
            let straight = tail.is_valid()
                && module.get_string(module.op(tail).name) == "cf.br"
                && module.op(tail).successors.len() == 1;
            if !straight
                || !operands
                    .iter()
                    .all(|&v| dom.value_dominates(module, v, tail))
            {
                continue;
            }
            let name = name.to_owned();
            let loaded = ed.create_op_before(ctx, tail, &name, &operands, &[ty], &[]);
            let new = ed.module().op(loaded).results[0].0;
            let arg = ed.add_block_arg(b, ty);
            for &(branch, succ, p) in &into {
                ed.append_successor_arg(
                    branch,
                    succ,
                    if p == lacking { new } else { value_in[&p] },
                );
            }
            ed.replace_all_uses(result, arg);
            ed.erase_op(op);
            done += 1;
        }
    }
    done
}

/// Intersection of what is known at the end of each predecessor: a place and its value must be there on every one.
fn meet(outs: &[&Known]) -> Known {
    let Some((first, rest)) = outs.split_first() else {
        return Vec::new();
    };
    first
        .iter()
        .filter(|entry| rest.iter().all(|o| o.contains(entry)))
        .cloned()
        .collect()
}

/// Whether two sets of facts hold the same places and values (in any order).
fn same(a: &Known, b: &Known) -> bool {
    a.len() == b.len() && a.iter().all(|e| b.contains(e))
}

/// The most rounds the dataflow over a function's blocks may take before it gives up on knowledge across blocks.
const ROUNDS: usize = 12;

/// One function: what is known at the start of each block is what is known at the end of every block that branches
/// to it (found by iterating from "everything is known" down, as a must-analysis), and each block is then
/// optimized from that. Dead stores stay within a block: whether another path reads a store is not known here.
fn function(
    ed: &mut Editor<'_>,
    ctx: &Context,
    region: RegionId,
    roots: &AHashMap<ValueId, Root>,
    pure: &AHashSet<IdentifierId>,
) -> (u64, u64) {
    let order = super::gvn::reverse_post_order(ed.module(), region);
    let reachable: AHashSet<BlockId> = order.iter().copied().collect();
    let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
    for &b in &order {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            for s in ed.module().op(tail).successors.iter() {
                preds.entry(s.block).or_default().push(b);
            }
        }
    }
    let mut replaced: AHashMap<ValueId, ValueId> = AHashMap::new();
    // what is known at the start and the end of each block, and whether the iteration settled
    let analyse = |ed: &mut Editor<'_>, replaced: &mut AHashMap<ValueId, ValueId>| {
        let mut outs: AHashMap<BlockId, Known> = AHashMap::new();
        let mut ins: AHashMap<BlockId, Known> = AHashMap::new();
        let mut converged = false;
        for _ in 0..ROUNDS {
            let mut changed = false;
            for (i, &b) in order.iter().enumerate() {
                let known = if i == 0 {
                    Vec::new()
                } else {
                    let seen: Vec<&Known> = preds
                        .get(&b)
                        .into_iter()
                        .flatten()
                        .filter_map(|p| outs.get(p))
                        .collect();
                    meet(&seen)
                };
                let (_, _, out) = block(ed, ctx, b, roots, pure, &known, false, replaced);
                ins.insert(b, known);
                if outs.get(&b).is_none_or(|old| !same(old, &out)) {
                    outs.insert(b, out);
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        (ins, outs, converged)
    };
    let (mut ins, mut outs, mut converged) = analyse(ed, &mut replaced);
    let mut partial = 0;
    if converged {
        partial = load_pre(ed, ctx, region, &order, &outs);
        if partial > 0 {
            // the new loads and block arguments change what is known
            replaced.clear();
            (ins, outs, converged) = analyse(ed, &mut replaced);
        }
    }
    let _ = &outs;
    let (mut forwarded, mut dead) = (partial, 0);
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // blocks in reverse post order first: a value one of them replaces is replaced in what the next ones start with
    let canon = |v: ValueId, replaced: &AHashMap<ValueId, ValueId>| {
        let mut v = v;
        while let Some(&to) = replaced.get(&v) {
            v = to;
        }
        v
    };
    for b in order
        .iter()
        .copied()
        .chain(blocks.into_iter().filter(|b| !reachable.contains(b)))
    {
        let entry: Known = match ins.get(&b).filter(|_| converged) {
            Some(known) => known
                .iter()
                .map(|(k, v)| {
                    let idx = k.1.iter().map(|i| match i {
                        Idx::Val(x) => Idx::Val(canon(*x, &replaced)),
                        c => c.clone(),
                    });
                    (
                        Key(canon(k.0, &replaced), idx.collect()),
                        canon(*v, &replaced),
                    )
                })
                .collect(),
            None => Vec::new(),
        };
        let (fw, de, _) = block(ed, ctx, b, roots, pure, &entry, true, &mut replaced);
        forwarded += fw;
        dead += de;
    }
    (forwarded, dead)
}

/// What each memref the function can name is, for the memrefs that start somewhere: the parameters
/// and the allocations.
pub(super) fn roots_of(
    ed: &Editor<'_>,
    ctx: &Context,
    func: OpId,
    region: RegionId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> AHashMap<ValueId, Root> {
    let module = ed.module();
    let mut roots = AHashMap::new();
    if let Some(entry) = module.region(region).blocks.first() {
        let own = parameter_modes(module, ctx, func).unwrap_or_default();
        for (i, arg) in module.block(*entry).args.iter().enumerate() {
            roots.insert(
                *arg,
                match own.get(i).copied().flatten() {
                    Some("own" | "mut" | "out") => Root::Exclusive,
                    Some("borrow") => Root::Borrowed,
                    _ => Root::Param,
                },
            );
        }
    }
    for op in ops_under(module, func) {
        let name = module.get_string(module.op(op).name);
        if name == "memref.alloc" || name == "memref.alloca" {
            if let Some(&(v, _)) = module.op(op).results.first() {
                roots.insert(
                    v,
                    Root::Local {
                        escapes: escapes(ed, ctx, v, modes),
                    },
                );
            }
        }
    }
    roots
}

/// Whether the allocation `root` (or a view of it) is used for anything but looking at it and
/// writing into it, and lending it to a call that cannot keep it.
pub(super) fn escapes(
    ed: &Editor<'_>,
    ctx: &Context,
    root: ValueId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> bool {
    let module = ed.module();
    let m = Matchers::new(module, ctx);
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for site in ed.uses().uses_of(v) {
            let UseSlot::Operand(i) = site.slot else {
                return true;
            };
            match (module.get_string(module.op(site.op).name), i) {
                ("memref.load", 0)
                | ("memref.store", 1)
                | ("memref.dim", 0)
                | ("memref.copy", _)
                | ("memref.dealloc", 0) => {}
                ("memref.cast", 0) | ("memref.subview", 0) => {
                    match module.op(site.op).results.first() {
                        Some(&(view, _)) => work.push(view),
                        None => return true,
                    }
                }
                ("func.call", i) => {
                    let callee = match m.attr(site.op, "callee") {
                        Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                        _ => None,
                    };
                    let mode = callee
                        .and_then(|c| modes.get(&c))
                        .and_then(|p| p.get(i as usize).copied().flatten());
                    if matches!(mode, None | Some("own")) {
                        return true;
                    }
                }
                _ => return true,
            }
        }
    }
    false
}

pub(super) struct Alias<'a> {
    pub(super) module: &'a Module,
    pub(super) roots: &'a AHashMap<ValueId, Root>,
}

impl Alias<'_> {
    /// The memref a view is a view of, through `cast` and `subview`.
    pub(super) fn root(&self, mut v: ValueId) -> ValueId {
        loop {
            let ValueDef::OpResult { op } = self.module.value(v).def else {
                return v;
            };
            let data = self.module.op(op);
            match (self.module.get_string(data.name), data.operands.first()) {
                ("memref.cast" | "memref.subview", Some(src)) => v = src.value,
                _ => return v,
            }
        }
    }

    fn kind(&self, v: ValueId) -> Root {
        self.roots.get(&v).copied().unwrap_or(Root::Unknown)
    }

    pub(super) fn may_alias(&self, a: &Key, b: &Key) -> bool {
        if a.0 == b.0 {
            // one buffer: the same place unless an index differs by a constant
            return !a
                .1
                .iter()
                .zip(&b.1)
                .any(|(x, y)| matches!((x, y), (Idx::Const(p), Idx::Const(q)) if p != q));
        }
        let (ra, rb) = (self.root(a.0), self.root(b.0));
        if ra == rb {
            return true;
        }
        !self.distinct(ra, rb)
    }

    /// Two different roots that cannot be the same memory.
    fn distinct(&self, a: ValueId, b: ValueId) -> bool {
        use Root::*;
        match (self.kind(a), self.kind(b)) {
            (Exclusive, _) | (_, Exclusive) => true,
            (Local { escapes: false }, _) | (_, Local { escapes: false }) => true,
            (Local { .. }, Local { .. }) => true,
            (Local { .. }, Param | Borrowed) | (Param | Borrowed, Local { .. }) => true,
            _ => false,
        }
    }

    /// Whether what is known of `root` is still true after a call that was given `passed`.
    pub(super) fn survives_call(&self, root: ValueId, passed: &[ValueId]) -> bool {
        let given = passed.iter().any(|&p| self.root(p) == root);
        match self.kind(root) {
            Root::Borrowed => true,
            Root::Exclusive | Root::Local { escapes: false } => !given,
            _ => false,
        }
    }
}

pub(super) fn key_of(m: &Matchers<'_>, memref: ValueId, indices: &[ValueId]) -> Key {
    Key(
        memref,
        indices
            .iter()
            .map(|&i| match m.const_int(i) {
                Some(c) => Idx::Const(c),
                None => Idx::Val(i),
            })
            .collect(),
    )
}

/// What is known of the places a block starts with: each place and the value in it.
type Known = Vec<(Key, ValueId)>;

/// One block: (loads removed, stores removed, what is known at its end). `entry` is what is known on every path in.
/// With `edit` off nothing changes: the block is only read, for what it leaves known.
fn block(
    ed: &mut Editor<'_>,
    ctx: &Context,
    b: BlockId,
    roots: &AHashMap<ValueId, Root>,
    pure: &AHashSet<IdentifierId>,
    entry: &[(Key, ValueId)],
    edit: bool,
    replaced: &mut AHashMap<ValueId, ValueId>,
) -> (u64, u64, Known) {
    let mut facts: Vec<(Key, Fact)> = entry
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                Fact {
                    value: *v,
                    store: None,
                    read: false,
                },
            )
        })
        .collect();
    // pure calls made, and whether they read memory (a write may change what they give)
    let mut calls: Vec<CallFact> = Vec::new();
    let (mut forwarded, mut dead) = (0u64, 0u64);
    let ops: Vec<OpId> = ed.module().block_ops(b).collect();
    for op in ops {
        let module = ed.module();
        let data = module.op(op);
        let name = module.get_string(data.name).to_owned();
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let alias = Alias { module, roots };
        let m = Matchers::new(module, ctx);
        match name.as_str() {
            // A volatile access happens as written: it is never forwarded, merged or dropped, and what it reads or writes is no fact for
            // a later access. It may read what other places hold, so their stores stay; a store may change what is known of them.
            "memref.load" | "llvm.load" | "memref.store" | "llvm.store" if m.attr(op, "volatile").is_some() => {
                for (_, f) in facts.iter_mut() {
                    f.read = true;
                }
                if name.ends_with("store") && operands.len() >= 2 {
                    let key = key_of(&m, operands[1], &operands[2..]);
                    calls.retain(|c| !c.reads_memory);
                    facts.retain(|(k, _)| !alias.may_alias(k, &key));
                }
            }
            "memref.load" | "llvm.load" if !operands.is_empty() && data.results.len() == 1 => {
                let key = key_of(&m, operands[0], &operands[1..]);
                let result = data.results[0].0;
                match facts.iter().find(|(k, _)| *k == key) {
                    Some((_, fact)) if module.value(fact.value).ty == module.value(result).ty => {
                        let value = fact.value;
                        if edit {
                            ed.replace_all_uses(result, value);
                            ed.erase_op(op);
                            replaced.insert(result, value);
                            forwarded += 1;
                        }
                    }
                    _ => {
                        // it may read what other places hold: their stores are read now
                        for (k, f) in facts.iter_mut() {
                            if alias.may_alias(k, &key) {
                                f.read = true;
                            }
                        }
                        facts.retain(|(k, _)| *k != key);
                        facts.push((
                            key,
                            Fact {
                                value: result,
                                store: None,
                                read: false,
                            },
                        ));
                    }
                }
            }
            "memref.store" | "llvm.store" if operands.len() >= 2 => {
                let key = key_of(&m, operands[1], &operands[2..]);
                calls.retain(|c| !c.reads_memory);
                let mut earlier: Option<OpId> = None;
                facts.retain(|(k, f)| {
                    if *k == key {
                        if !f.read {
                            earlier = f.store;
                        }
                        return false;
                    }
                    !alias.may_alias(k, &key)
                });
                facts.push((
                    key,
                    Fact {
                        value: operands[0],
                        store: Some(op),
                        read: false,
                    },
                ));
                if let Some(old) = earlier.filter(|_| edit) {
                    ed.erase_op(old);
                    dead += 1;
                }
            }
            "memref.copy" if operands.len() == 2 => {
                calls.retain(|c| !c.reads_memory);
                let (src, dst) = (Key(operands[0], Vec::new()), Key(operands[1], Vec::new()));
                // reads all of the source, writes all of the destination
                for (k, f) in facts.iter_mut() {
                    if alias.may_alias_buffer(k, &src) {
                        f.read = true;
                    }
                }
                facts.retain(|(k, _)| !alias.may_alias_buffer(k, &dst));
            }
            "func.call" => {
                let callee = callee_name(module, ctx, op);
                if let Some(c) = callee.filter(|c| pure.contains(c)) {
                    // the same call again, with nothing written in between, has the same results
                    let results: Vec<ValueId> = data.results.iter().map(|(r, _)| *r).collect();
                    let same = calls.iter().find(|e| {
                        e.callee == c
                            && e.operands == operands
                            && e.results.len() == results.len()
                            && e.results
                                .iter()
                                .zip(&results)
                                .all(|(a, b)| module.value(*a).ty == module.value(*b).ty)
                    });
                    if let Some(earlier) = same {
                        if edit {
                            let earlier = earlier.results.clone();
                            for (old, new) in results.iter().zip(earlier) {
                                ed.replace_all_uses(*old, new);
                                replaced.insert(*old, new);
                            }
                            ed.erase_op(op);
                            forwarded += 1;
                        }
                        continue;
                    }
                    // it reads what it is given, and writes nothing: what is known stays known
                    for (k, f) in facts.iter_mut() {
                        if !alias.survives_call(alias.root(k.0), &operands) {
                            f.read = true;
                        }
                    }
                    let reads_memory = operands.iter().any(|&v| points_at_memory(module, ctx, v));
                    calls.push(CallFact {
                        callee: c,
                        operands: operands.clone(),
                        results,
                        reads_memory,
                    });
                } else {
                    calls.retain(|c| !c.reads_memory);
                    for (k, f) in facts.iter_mut() {
                        if !alias.survives_call(alias.root(k.0), &operands) {
                            f.read = true;
                        }
                    }
                    facts.retain(|(k, _)| alias.survives_call(alias.root(k.0), &operands));
                }
            }
            _ => {
                let flags = data.flags;
                let terminator = flags.intersects(
                    crate::parser::ir::flags::OpFlags::TERMINATOR
                        | crate::parser::ir::flags::OpFlags::BRANCH,
                );
                // an op with effects this does not know: nothing is known after it
                if !terminator && (flags.may_access_memory() || flags.has_side_effects()) {
                    facts.clear();
                    calls.retain(|c| !c.reads_memory);
                }
            }
        }
    }
    (
        forwarded,
        dead,
        facts.into_iter().map(|(k, f)| (k, f.value)).collect(),
    )
}

impl Alias<'_> {
    /// Whether the buffer `fact` is a place in may be (part of) the memref of `whole`.
    pub(super) fn may_alias_buffer(&self, fact: &Key, whole: &Key) -> bool {
        if fact.0 == whole.0 {
            return true;
        }
        let (ra, rb) = (self.root(fact.0), self.root(whole.0));
        ra == rb || !self.distinct(ra, rb)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("gvn, verify-structure, verify-types", &registry)
            .expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const DECLS: &str = "func.func private @pure_read(memref<4xi32> {borrow}) -> i32\nfunc.func private @write(memref<4xi32> {mut})\nfunc.func private @mystery(memref<4xi32>)\n";

    fn count(text: &str, what: &str) -> usize {
        text.matches(what).count()
    }

    #[test]
    fn a_load_of_what_was_stored_or_loaded_is_the_value() {
        let text = after(
            "func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %c = arith.addi %a, %b : i32\n func.return %c : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        assert!(text.contains("arith.addi %x, %x"), "{text}");
        // a load with nothing before it stays, and the second of two is its value
        let text = after(
            "func.func @f(%m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %c = arith.addi %a, %b : i32\n func.return %c : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 1, "{text}");
    }

    #[test]
    fn a_store_overwritten_before_it_is_read_is_not_made() {
        let text = after(
            "func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) {\n memref.store %x, %m[%i] : memref<4xi32>\n memref.store %y, %m[%i] : memref<4xi32>\n func.return\n}",
        );
        assert_eq!(count(&text, "memref.store"), 1, "{text}");
        assert!(text.contains("memref.store %y"), "{text}");
        // a call that may read it in between keeps it
        let text = after(&format!(
            "{DECLS}func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            func.call @mystery(%m) : (memref<4xi32>) -> ()\n memref.store %y, %m[%i] : memref<4xi32>\n func.return\n}}"
        ));
        assert_eq!(count(&text, "memref.store"), 2, "{text}");
    }

    #[test]
    fn a_store_elsewhere_ends_what_is_known_unless_it_cannot_alias() {
        // two exclusive buffers: a store to one leaves the other alone
        let text = after(&format!(
            "{DECLS}func.func @f(%a: memref<4xi32> {{mut}}, %b: memref<4xi32> {{mut}}, %x: i32, %i: index) -> i32 {{\n \
            memref.store %x, %a[%i] : memref<4xi32>\n memref.store %x, %b[%i] : memref<4xi32>\n %v = memref.load %a[%i] : memref<4xi32>\n func.return %v : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        // two parameters that say nothing: they may be one buffer
        let text = after(
            "func.func @f(%a: memref<4xi32>, %b: memref<4xi32>, %x: i32, %y: i32, %i: index) -> i32 {\n \
            memref.store %x, %a[%i] : memref<4xi32>\n memref.store %y, %b[%i] : memref<4xi32>\n %v = memref.load %a[%i] : memref<4xi32>\n func.return %v : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 1, "{text}");
        // the same buffer at two constant indices are two places
        let text = after(
            "func.func @f(%a: memref<4xi32>, %x: i32, %y: i32) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
            memref.store %x, %a[%c0] : memref<4xi32>\n memref.store %y, %a[%c1] : memref<4xi32>\n %v = memref.load %a[%c0] : memref<4xi32>\n func.return %v : i32\n}",
        );
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
    }

    #[test]
    fn what_a_call_cannot_reach_survives_it() {
        // a borrowed buffer is not written by anyone during the call; an exclusive one not given to it either
        let text = after(&format!(
            "{DECLS}func.func @f(%r: memref<4xi32> {{borrow}}, %m: memref<4xi32> {{mut}}, %other: memref<4xi32> {{mut}}, %i: index) -> i32 {{\n \
            %a = memref.load %r[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n func.call @write(%other) : (memref<4xi32>) -> ()\n \
            %c = memref.load %r[%i] : memref<4xi32>\n %d = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %c, %d : i32\n %t = arith.addi %s, %a : i32\n %u = arith.addi %t, %b : i32\n func.return %u : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 2, "{text}");
        // the one given to the call is read again
        let text = after(&format!(
            "{DECLS}func.func @f(%m: memref<4xi32> {{mut}}, %i: index) -> i32 {{\n %a = memref.load %m[%i] : memref<4xi32>\n \
            func.call @write(%m) : (memref<4xi32> ) -> ()\n %b = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 2, "{text}");
    }

    const PURE: &str = "func.func private @get(memref<4xi32> {borrow}, index) -> i32 attributes {pure}\nfunc.func private @norm(i32, i32) -> i32 attributes {pure}\n";

    #[test]
    fn two_equal_pure_calls_are_one_unless_something_was_written_between() {
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %a: i32, %b: i32) -> i32 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @norm(%a, %b) : (i32, i32) -> i32\n \
            %s = arith.addi %x, %y : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @norm"), 1, "{text}");
        // one that reads a buffer: a store in between changes what it gives
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {{\n %a = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n \
            memref.store %x, %m[%i] : memref<4xi32>\n %b = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @get"), 2, "{text}");
        // nothing between: one
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %i: index) -> i32 {{\n %a = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n \
            %b = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "func.call @get"), 1, "{text}");
    }

    #[test]
    fn a_pure_call_does_not_end_what_is_known_about_memory() {
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %i: index) -> i32 {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %g = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n %v = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %g, %v : i32\n func.return %s : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
        // and it reads the store, so the store is not dead
        let text = after(&format!(
            "{PURE}func.func @f(%m: memref<4xi32>, %x: i32, %y: i32, %i: index) -> i32 {{\n memref.store %x, %m[%i] : memref<4xi32>\n \
            %g = func.call @get(%m, %i) : (memref<4xi32>, index) -> i32\n memref.store %y, %m[%i] : memref<4xi32>\n func.return %g : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.store"), 2, "{text}");
    }

    #[test]
    fn a_local_buffer_that_never_leaves_is_known_across_a_call() {
        let text = after(&format!(
            "{DECLS}func.func @f(%x: i32, %other: memref<4xi32> {{mut}}) -> i32 {{\n %z = arith.constant 0 : index\n %m = memref.alloca() : memref<4xi32>\n \
            memref.store %x, %m[%z] : memref<4xi32>\n func.call @write(%other) : (memref<4xi32>) -> ()\n %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}}"
        ));
        assert_eq!(count(&text, "memref.load"), 0, "{text}");
    }
}
