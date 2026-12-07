//! `insert-drops`: an owner that a path ends without consuming is dropped where its last use is.
//!
//! The pass is the leak check run the other way: where `verify-ownership` would report `E169`, this puts
//! the drop in. A drop that is already written consumes the owner, so nothing is added to it and the pass
//! can be run over any program. It uses the same dataflow as the verifier (what is surely owned before an
//! op), so it never drops a value some path has moved, and the verifier proves the result.
//!
//! * An owner is dropped after the last use of it and of everything made from it (views, structs they are
//!   in, memory they are stored in), on every path: after the last use in its block, or, where the path
//!   leaves the live range along an edge, on that edge (a block of its own when the branch has two ways).
//! * A `memref` is dropped with `memref.dealloc`. Any other type is dropped by the function marked
//!   `attributes {drop}` that takes it as `{own}`: `func.func private @close(!res.fd {own}) attributes {drop}`.
//! * A type the front end wants to drop itself is marked `attributes {drop = "manual"}` on a function that takes
//!   it as `{own}`: nothing is inserted for that type, and a missing drop is `E169`.
//! * Several drops at one place go in the reverse of the order the values were made.
//! * A struct or memory that holds owners is not dropped: the front end knows what its destructor
//!   does, so it writes the drop, and the verifier reports it when it does not.

use super::*;
use crate::parser::ir::{attr::AttrValue, value::ValueDef};
use crate::parser::pass::Place;
use smallvec::smallvec;

/// How an owner is dropped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum How {
    Dealloc,
    Call(OpId),
}

/// Where a drop goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Anchor {
    /// Just before this op.
    Before(OpId),
    /// On the way from the block of `term` through its successor `succ`.
    Edge { term: OpId, succ: usize },
}

impl Anchor {
    /// The op whose state says whether the value is owned there.
    fn op(self) -> OpId {
        match self {
            Anchor::Before(op) => op,
            Anchor::Edge { term, .. } => term,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Placement {
    pub(super) anchor: Anchor,
    pub(super) value: ValueId,
    pub(super) how: How,
}

/// What `insert-drops` works out while the verifier's dataflow runs.
#[derive(Default)]
pub(super) struct DropPlan {
    /// The function that drops a type.
    pub(super) drop_fns: AHashMap<TypeId, OpId>,
    /// The types the front end drops itself (`{drop = "manual"}`): nothing is inserted for them.
    pub(super) manual: AHashSet<TypeId>,
    /// Who is asked about what: `(op, value)` pairs, answered when the dataflow gets to the op.
    queries: std::cell::RefCell<AHashMap<OpId, Vec<ValueId>>>,
    answers: std::cell::RefCell<AHashMap<(OpId, ValueId), bool>>,
    pending: std::cell::RefCell<Vec<Placement>>,
    /// The drops to insert.
    pub(super) sites: std::cell::RefCell<Vec<Placement>>,
}

/// What the placing of one owner looks at: who uses what, where each op is, and the predecessors of each region's blocks.
struct Scan<'s> {
    users: &'s AHashMap<ValueId, Vec<OpId>>,
    pos: &'s AHashMap<OpId, usize>,
    preds: std::cell::RefCell<AHashMap<RegionId, AHashMap<BlockId, Vec<BlockId>>>>,
}

impl DropPlan {
    pub(super) fn new(drop_fns: AHashMap<TypeId, OpId>, manual: AHashSet<TypeId>) -> Self {
        DropPlan {
            drop_fns,
            manual,
            ..DropPlan::default()
        }
    }

    /// Called by the dataflow before it runs `op`.
    pub(super) fn observe(&self, op: OpId, st: &State) {
        let queries = self.queries.borrow();
        if let Some(values) = queries.get(&op) {
            let mut answers = self.answers.borrow_mut();
            for &v in values {
                // surely owned: some path owns it, none has moved it, and none of its slots still
                // owns a buffer (memory that holds owners is not auto-dropped; see module doc)
                let holds_owned_slot = st.slots.keys().any(|k| k.0 == v);
                answers.insert(
                    (op, v),
                    st.live.contains(&v) && !st.moved.contains_key(&v) && !holds_owned_slot,
                );
            }
        }
    }
}

impl Checks<'_> {
    fn drop_how(&self, plan: &DropPlan, ty: TypeId) -> Option<How> {
        if plan.manual.contains(&ty.base()) {
            return None;
        }
        match self.ctx.get_type(ty.base()) {
            Some(Type::Memref { .. } | Type::Unranked { memref: true, .. }) => Some(How::Dealloc),
            _ => plan.drop_fns.get(&ty.base()).map(|f| How::Call(*f)),
        }
    }

    /// Finds where each owner of `f` that can be dropped should be, and asks the dataflow whether it is surely
    /// owned there.
    pub(super) fn plan_drops(&self, f: OpId, kinds: &AHashMap<ValueId, Kind>) {
        let Some(plan) = &self.drops else { return };
        let module = self.module;
        let mut cands: Vec<(ValueId, How)> = kinds
            .iter()
            .filter(|(_, k)| **k == Kind::Owned)
            .filter_map(|(v, _)| self.drop_how(plan, module.value(*v).ty).map(|h| (*v, h)))
            // a function that drops a type does not drop it by calling itself, and a call names it from where it is made
            .filter(|(_, h)| match h {
                How::Call(g) => *g != f && module.op(*g).parent == module.op(f).parent,
                How::Dealloc => true,
            })
            .collect();
        if cands.is_empty() {
            return;
        }
        cands.sort_by_key(|(v, _)| module.value(*v).name_span);

        let ops = ops_under(module, f);
        let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
        for &op in &ops {
            let d = module.op(op);
            for u in d
                .operands
                .iter()
                .chain(d.successors.iter().flat_map(|s| s.args.iter()))
            {
                let list = users.entry(u.value).or_default();
                if list.last() != Some(&op) {
                    list.push(op);
                }
            }
        }
        // where each op is in its block
        let mut pos: AHashMap<OpId, usize> = AHashMap::new();
        let mut blocks: AHashSet<BlockId> = AHashSet::new();
        for &op in std::iter::once(&f).chain(&ops) {
            for &r in &module.op(op).regions {
                blocks.extend(module.region(r).blocks.iter().copied());
            }
        }
        for &b in &blocks {
            for (i, op) in module.block_ops(b).enumerate() {
                pos.insert(op, i);
            }
        }
        let scan = Scan {
            users: &users,
            pos: &pos,
            preds: std::cell::RefCell::new(AHashMap::new()),
        };

        let mut placed: Vec<Placement> = Vec::new();
        for (v, how) in cands {
            let (def_block, def_op) = match module.value(v).def {
                ValueDef::BlockArg { block, .. } => (block, None),
                ValueDef::OpResult { op, .. } => (module.op(op).parent, Some(op)),
                _ => continue,
            };
            let region = module.block(def_block).parent;

            // everything that has to live no longer than the owner: views of it, what they are put in
            let mut dep: AHashSet<ValueId> = AHashSet::new();
            dep.insert(v);
            let mut work = vec![v];
            while let Some(x) = work.pop() {
                for &op in users.get(&x).map_or(&[][..], |u| u.as_slice()) {
                    let d = module.op(op);
                    let name = module.get_string(d.name);
                    let add = |y: ValueId, dep: &mut AHashSet<ValueId>, work: &mut Vec<ValueId>| {
                        if dep.insert(y) {
                            work.push(y);
                        }
                    };
                    let keeps = |y: ValueId| {
                        let ty = module.value(y).ty.base();
                        ownable(module, self.ctx, ty) || holds(module, self.ctx, ty)
                    };
                    // (what a function gives as its own result is a buffer of its own, not a view of what it was lent: `{own}` on the result)
                    let sig = if name == "func.call" { self.sig_of(op) } else { None };
                    for (i, &(r, _)) in d.results.iter().enumerate() {
                        let fresh = sig.is_some_and(|s| s.results.get(i).copied().flatten() == Some(super::modes::Mode::Own));
                        if keeps(r) && !fresh {
                            add(r, &mut dep, &mut work);
                        }
                    }
                    for s in &d.successors {
                        for (arg, used) in module.block(s.block).args.iter().zip(&s.args) {
                            if used.value == x {
                                add(*arg, &mut dep, &mut work);
                            }
                        }
                    }
                    for &r in &d.regions {
                        for &b in &module.region(r).blocks {
                            for &arg in &module.block(b).args {
                                if keeps(arg) {
                                    add(arg, &mut dep, &mut work);
                                }
                            }
                        }
                    }
                    if matches!(name, "memref.store" | "func.call" | "struct.insert") {
                        for u in &d.operands {
                            if u.value != x && self.container_of_buffers(module.value(u.value).ty) {
                                add(u.value, &mut dep, &mut work);
                            }
                        }
                    }
                }
            }

            self.place_in(&scan, region, def_block, def_op, v, how, &dep, &mut placed);
        }
        let mut queries = plan.queries.borrow_mut();
        for p in &placed {
            queries.entry(p.anchor.op()).or_default().push(p.value);
        }
        plan.pending.borrow_mut().extend(placed);
    }

    /// Where `v` is dropped in `region`, where it is defined (`def_block`, by `def_op` or as an argument), or entered
    /// from outside (the entry block of an arm).
    #[allow(clippy::too_many_arguments)]
    fn place_in(
        &self,
        scan: &Scan<'_>,
        region: RegionId,
        def_block: BlockId,
        def_op: Option<OpId>,
        v: ValueId,
        how: How,
        dep: &AHashSet<ValueId>,
        placed: &mut Vec<Placement>,
    ) {
        let module = self.module;
        // the ops of this region that use them (an op with a region stands for what is in it)
        let climb = |op: OpId| -> Option<(BlockId, OpId)> {
            let mut cur = op;
            loop {
                let b = module.op(cur).parent;
                // an op outside the region looked at: it is not one of its uses
                if !b.is_valid() {
                    return None;
                }
                let r = module.block(b).parent;
                if r == region {
                    return Some((b, cur));
                }
                let owner = module.region(r).parent;
                if !owner.is_valid() || owner == cur {
                    return None;
                }
                cur = owner;
            }
        };
        let mut mentions: AHashMap<BlockId, Vec<OpId>> = AHashMap::new();
        for &y in dep {
            for &op in scan.users.get(&y).map_or(&[][..], |u| u.as_slice()) {
                if let Some((b, top)) = climb(op) {
                    mentions.entry(b).or_default().push(top);
                }
            }
        }
        if let Some(op) = def_op {
            if module.op(op).parent == def_block {
                mentions.entry(def_block).or_default().push(op);
            }
        }
        let region_preds = scan
            .preds
            .borrow_mut()
            .entry(region)
            .or_insert_with(|| {
                let mut map: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
                for &b in module.region(region).blocks.iter() {
                    let tail = module.block_tail(b);
                    if tail.is_valid() {
                        for s in &module.op(tail).successors {
                            map.entry(s.block).or_default().push(b);
                        }
                    }
                }
                map
            })
            .clone();

        // the blocks the owner has to be alive on entering
        let mut live_in: AHashSet<BlockId> = AHashSet::new();
        let mut stack: Vec<BlockId> = Vec::new();
        for b in mentions.keys().copied().filter(|b| *b != def_block) {
            if live_in.insert(b) {
                stack.push(b);
            }
        }
        while let Some(b) = stack.pop() {
            for &p in region_preds.get(&b).map_or(&[][..], |p| p.as_slice()) {
                if p != def_block && live_in.insert(p) {
                    stack.push(p);
                }
            }
        }

        let mut scope: Vec<BlockId> = live_in.iter().copied().collect();
        scope.push(def_block);
        for b in scope {
            let tail = module.block_tail(b);
            let succs = if tail.is_valid() {
                module.op(tail).successors.len()
            } else {
                0
            };
            let live_out = tail.is_valid()
                && module
                    .op(tail)
                    .successors
                    .iter()
                    .any(|s| live_in.contains(&s.block));
            let here = mentions.get(&b);
            if !live_out {
                let last = here.and_then(|m| {
                    m.iter()
                        .copied()
                        .max_by_key(|o| scan.pos.get(o).copied().unwrap_or(0))
                });
                // the last use is an op of which one region runs: the owner is dropped in each of them, where it is still owned
                if let Some(last) = last {
                    let data = module.op(last);
                    if matches!(
                        module.get_string(data.name),
                        "scf.execute_region" | "scf.index_switch"
                    ) && !data.regions.is_empty()
                    {
                        for &arm in &data.regions {
                            if let Some(&entry) = module.region(arm).blocks.first() {
                                self.place_in(scan, arm, entry, None, v, how, dep, placed);
                            }
                        }
                        continue;
                    }
                }
                let anchor = match last {
                    Some(last) => {
                        let next = module.op(last).next;
                        // the last use ends the block: whatever it did with the owner is its own business
                        if !next.is_valid() {
                            continue;
                        }
                        next
                    }
                    // a block argument nothing uses
                    None => {
                        let head = module.block(b).head;
                        if !head.is_valid() {
                            continue;
                        }
                        head
                    }
                };
                placed.push(Placement {
                    anchor: Anchor::Before(anchor),
                    value: v,
                    how,
                });
            } else {
                // the owner goes on along some edges and stops at others
                if here.is_some_and(|m| m.contains(&tail)) {
                    continue;
                }
                for (i, s) in module.op(tail).successors.iter().enumerate() {
                    if live_in.contains(&s.block) {
                        continue;
                    }
                    let anchor = if succs == 1 {
                        Anchor::Before(tail)
                    } else {
                        Anchor::Edge {
                            term: tail,
                            succ: i,
                        }
                    };
                    placed.push(Placement {
                        anchor,
                        value: v,
                        how,
                    });
                }
            }
        }
    }

    /// Keeps the drops the dataflow found the owner surely owned at.
    pub(super) fn settle_drops(&self) {
        let Some(plan) = &self.drops else { return };
        {
            let answers = plan.answers.borrow();
            let mut sites = plan.sites.borrow_mut();
            for p in plan.pending.borrow_mut().drain(..) {
                if answers.get(&(p.anchor.op(), p.value)) == Some(&true) {
                    sites.push(p);
                }
            }
        }
        plan.queries.borrow_mut().clear();
        plan.answers.borrow_mut().clear();
    }
}

/// Puts the drops in. `sites` are in no order; the drops at one place are made last value first.
pub(super) fn insert(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    mut sites: Vec<Placement>,
) -> usize {
    let count = sites.len();
    // the value made last is dropped first
    sites.sort_by(|a, b| {
        ed.module()
            .value(b.value)
            .name_span
            .cmp(&ed.module().value(a.value).name_span)
    });
    let make = |ed: &mut crate::parser::pass::Editor<'_>, at: Place, p: &Placement| match p.how {
        How::Dealloc => {
            ed.create_op_at(ctx, at, "memref.dealloc", &[p.value], &[], &[], &[]);
        }
        How::Call(f) => {
            let name = ed.module().op(f).sym_name;
            let sym = ctx.intern_attr(AttrValue::SymbolRef(
                smallvec![name],
                crate::parser::ir::loc::TokenSpanIndex::INVALID,
            ));
            ed.create_op_at(
                ctx,
                at,
                "func.call",
                &[p.value],
                &[],
                &[("callee", sym)],
                &[],
            );
        }
    };
    let mut edges: Vec<((OpId, usize), Vec<Placement>)> = Vec::new();
    for p in sites {
        match p.anchor {
            Anchor::Before(op) => make(ed, Place::Before(op), &p),
            Anchor::Edge { term, succ } => match edges.iter_mut().find(|(k, _)| *k == (term, succ))
            {
                Some((_, list)) => list.push(p),
                None => edges.push(((term, succ), vec![p])),
            },
        }
    }
    for ((term, succ), list) in edges {
        let pred = ed.module().op(term).parent;
        let region = ed.module().block(pred).parent;
        let (to, args): (BlockId, Vec<ValueId>) = {
            let s = &ed.module().op(term).successors[succ];
            (s.block, s.args.iter().map(|u| u.value).collect())
        };
        let block = ed.create_block(region, Some(pred), &[]);
        for p in &list {
            make(ed, Place::End(block), p);
        }
        ed.create_op_at(
            ctx,
            Place::End(block),
            "cf.br",
            &[],
            &[],
            &[],
            &[(to, args.as_slice())],
        );
        ed.retarget_successor(term, succ, block, &[]);
    }
    count
}
