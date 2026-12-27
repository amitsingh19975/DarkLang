use ahash::{AHashMap, AHashSet};
use dark_lang_adt::bit_vec::BitVector;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::PassLoc,
    passes::{
        ownership::{
            Checks, HoldingAt, Kind, Loan, Loans, Mode, Sig, is_region_exit, module_value_order,
            paths_overlap, place_with, report,
        },
        place_tree::PlaceTree,
    },
    report as rep,
    rewrite::Matchers,
};

/// The backward Place Tree scan over a function's ops: which holders are still used after each op,
/// and what that op does to the places they hold loans on.
pub(super) struct PlaceScan<'a, 'b> {
    pub(super) c: &'b Checks<'a>,
    pub(super) func: OpId,
    pub(super) func_ops: &'b [OpId],
    pub(super) tree: PlaceTree,
    pub(super) kinds: &'b AHashMap<ValueId, Kind>,
    pub(super) loans: &'b AHashMap<ValueId, Loans>,
    pub(super) parent: &'b AHashMap<ValueId, ValueId>,
    pub(super) origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    pub(super) sig: &'b Sig,
    pub(super) params: &'b [ValueId],
    /// Where each memory has been given a view, and the memory whose only loans are of that kind.
    pub(super) holding_at: &'b HoldingAt,
    pub(super) stored_only: AHashSet<ValueId>,
    /// Dense bit-index mapping over `loans.keys()` for fast `BitVector` liveness sets.
    pub(super) holder_id: AHashMap<ValueId, usize>,
    pub(super) holder_val: Vec<ValueId>,
}

/// Which memory a loan's root stands for: `None` for any copy of the context (each assignment of `context` makes one, and
/// their allocator handles are the same allocators), else the root itself.
pub(super) fn memory_of(c: &Checks<'_>, root: ValueId) -> Option<ValueId> {
    (!is_context_memory(c, root, 0)).then_some(root)
}

fn is_context_memory(c: &Checks<'_>, v: ValueId, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    match c.module.value(v).def {
        ValueDef::BlockArg { block, index } => {
            // the context a function is passed is its last parameter
            let args = &c.module.block(block).args;
            index as usize + 1 == args.len()
                && matches!(c.ctx.get_type(c.module.value(v).ty.base()), Some(Type::Ptr))
        }
        ValueDef::OpResult { op } => match c.module.get_string(c.module.op(op).name) {
            "llvm.alloca" => !c.is_local_slot(v) || c.is_context_slot(op),
            // `currentContext(p)` and `fork(p, ..)` hand on the context they are given
            "func.call" | "llvm.load" | "llvm.getelementptr" => {
                let roots = c.roots_of(v);
                roots.iter().any(|&r| r != v && is_context_memory(c, r, depth + 1))
                    || c.module
                        .op(op)
                        .operands
                        .first()
                        .is_some_and(|u| is_context_memory(c, u.value, depth + 1))
            }
            _ => false,
        },
        _ => false,
    }
}

/// Whether `f` runs a function it is handed inside a region it opens on the scratch memory (`tempScope`, or a function
/// shaped like it).
fn runs_in_region(c: &Checks<'_>, f: OpId) -> bool {
    c.says(f, "rewinds_scratch")
        || ops_under(c.module, f).into_iter().any(|o| {
            c.module.get_string(c.module.op(o).name) == "func.call"
                && c.callee_op(o).is_some_and(|callee| c.says(callee, "opens_region"))
        })
}

/// For a call that runs a closure inside a region, or hands one on to what does: the captured addresses, when the closure
/// grows any of what it was given.
fn grown_in_region(c: &Checks<'_>, call: OpId) -> Vec<ValueId> {
    let module = c.module;
    let d = module.op(call);
    let Some(callee) = c.callee_op(call).filter(|_| module.get_string(d.name) == "func.call") else {
        return Vec::new();
    };
    let all = runs_in_region(c, callee);
    let def = |v: ValueId| match module.value(v).def {
        ValueDef::OpResult { op } => Some(op),
        _ => None,
    };
    let named = |op: OpId| module.get_string(module.op(op).name);
    let collect_env_caps = |env: ValueId, before_op: OpId, out: &mut Vec<ValueId>| {
        if let Some(tuple) = c.stored_in(env, before_op).and_then(def).filter(|&o| named(o) == "struct.make") {
            out.extend(module.op(tuple).operands.iter().skip(1).map(|u| u.value));
        } else {
            let blk = module.op(before_op).parent;
            let mut cur = module.block(blk).head;
            while cur.is_valid() && cur != before_op {
                let d = module.op(cur);
                if named(cur) == "llvm.store"
                    && let [val_u, dst_u] = d.operands.as_slice()
                    && let Some(gep) = def(dst_u.value).filter(|&o| named(o) == "llvm.getelementptr")
                    && module.op(gep).operands.first().is_some_and(|u| u.value == env)
                {
                    out.push(val_u.value);
                }
                cur = d.next;
            }
        }
    };
    let resolve_closure = |val: ValueId, at: OpId| -> Option<(OpId, OpId, ValueId)> {
        let mut made = def(val)?;
        if named(made) == "llvm.alloca" {
            let stored = c.stored_in(val, at)?;
            made = def(stored)?;
        }
        if named(made) != "struct.make" {
            return None;
        }
        let [code, environment] = module.op(made).operands.as_slice() else { return None };
        let mut code = def(code.value);
        if let Some(cast) = code.filter(|&o| named(o) == "builtin.unrealized_conversion_cast") {
            code = module.op(cast).operands.first().and_then(|u| def(u.value));
        }
        let body_sym = code.and_then(|o| match Matchers::new(module, c.ctx).attr(o, "value") {
            Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
            _ => None,
        })?;
        let body_fn = module.block_ops(module.module_block()).find(|&f| module.op(f).sym_name == body_sym)?;
        Some((made, body_fn, environment.value))
    };
    let mut grown = Vec::new();
    let mut work: Vec<(ValueId, OpId, u8)> = Vec::new();
    for (i, u) in d.operands.iter().enumerate() {
        if !all && !c.inferred().takes_in_child(callee, i) {
            continue;
        }
        work.push((u.value, call, 0));
    }
    let mut seen_envs: AHashSet<ValueId> = AHashSet::new();
    while let Some((val, at, depth)) = work.pop() {
        if depth > 4 {
            continue;
        }
        let Some((made, body, environment)) = resolve_closure(val, at) else { continue };
        if !seen_envs.insert(environment) {
            continue;
        }
        let directly_touches = c.inferred().touches(body, 0);
        let calls_indirect = ops_under(module, body)
            .into_iter()
            .any(|o| named(o) == "func.call_indirect");
        if !directly_touches && !calls_indirect {
            continue;
        }
        let mut caps = Vec::new();
        collect_env_caps(environment, made, &mut caps);
        if directly_touches {
            grown.push(environment);
            grown.extend(caps.iter().copied());
        }
        // Transitively inspect any captured closures invoked inside `body` (e.g. `tempScope { f() }`).
        for cap in caps {
            work.push((cap, made, depth + 1));
        }
    }
    grown
}

/// A borrowing closure or a block of an allocator that is the function's own, handed back: it goes with the function's
/// `Stack` scope when `func.return` runs.
/// A call that hands a borrow of a local, or a closure with its environment on this stack, to a parameter the callee keeps
/// in a global: what is kept there outlives the local.
pub(super) fn check_kept_globally(
    c: &Checks<'_>,
    ops: &[OpId],
    kinds: &AHashMap<ValueId, Kind>,
    loans: &AHashMap<ValueId, Loans>,
    out: &mut Vec<rep::Report>,
) {
    let module = c.module;
    let made_here = |v: ValueId| match module.value(v).def {
        ValueDef::OpResult { op } => Some(op),
        _ => None,
    };
    let local = |v: ValueId| made_here(v).is_some_and(|op| matches!(module.get_string(module.op(op).name), "llvm.alloca" | "memref.alloca" | "memref.alloc" | "func.call"));
    for &op in ops {
        if let Some(&env) = c.inferred().stored_globally.get(&op) {
            out.push(report(rep::Kind::KeptGlobally { root: env }, PassLoc::Operand { op, index: 0 }));
        }
        let Some(kept) = c.inferred().kept_globally.get(&op) else { continue };
        for &index in kept {
            let Some(u) = module.op(op).operands.get(index) else { continue };
            // a view of a local, or a closure that borrows one
            let viewed = c.brought(kinds, loans, u.value).into_iter().map(|l| l.root);
            let root = viewed.chain(c.closure_borrows(loans, u.value).map(|l| l.root)).find(|&root| local(root));
            // one that borrows nothing still has its environment in this frame
            let environment = made_here(u.value)
                .filter(|&made| module.get_string(module.op(made).name) == "struct.make")
                .and_then(|made| module.op(made).operands.get(1))
                .map(|e| e.value)
                .filter(|&e| c.is_local_slot(e));
            if let Some(root) = root.or(environment) {
                out.push(report(rep::Kind::KeptGlobally { root }, PassLoc::Operand { op, index }));
            }
        }
    }
}

pub(super) fn check_local_escapes(c: &Checks<'_>, f: OpId, ops: &[OpId], out: &mut Vec<rep::Report>) {
    let module = c.module;
    // only a function with a slot of its own that hands something back can: the summary is not asked for others
    if !ops.iter().any(|&op| module.get_string(module.op(op).name) == "llvm.alloca") {
        return;
    }
    let returns = ops.iter().copied().find(|&op| {
        module.get_string(module.op(op).name) == "func.return"
            && module.op(op).operands.iter().any(|u| c.can_point(module.value(u.value).ty))
    });
    let Some(op) = returns else { return };
    if let Some(&env) = c.inferred().escaping.get(&f).and_then(|envs| envs.first())
        && let Some(&(root, _)) = module.op(env).results.first()
    {
        // what the closure borrows is what to name: the address put in its environment
        let captured = ops
            .iter()
            .filter(|&&o| module.get_string(module.op(o).name) == "llvm.store")
            .filter_map(|&o| {
                let d = module.op(o);
                let dst = d.operands.get(1)?.value;
                let src = d.operands.first()?.value;
                if dst == root {
                    if let ValueDef::OpResult { op: made } = module.value(src).def {
                        return module
                            .op(made)
                            .operands
                            .iter()
                            .map(|u| u.value)
                            .find(|&v| {
                                matches!(module.value(v).def, ValueDef::OpResult { op } if module.get_string(module.op(op).name) == "llvm.alloca")
                            });
                    }
                    return None;
                }
                if let ValueDef::OpResult { op: gep } = module.value(dst).def
                    && module.get_string(module.op(gep).name) == "llvm.getelementptr"
                    && module.op(gep).operands.first().is_some_and(|u| u.value == root)
                    && matches!(module.value(src).def, ValueDef::OpResult { op } if module.get_string(module.op(op).name) == "llvm.alloca")
                {
                    return Some(src);
                }
                None
            })
            .next();
        let borrowed = captured.unwrap_or(root);
        let mut found = report(rep::Kind::ClosureEscapes { root: borrowed }, PassLoc::Operand { op, index: 0 });
        if let Some(declared) = captured
            && let Some(&written) = ops.iter().find(|&&o| {
                module.get_string(module.op(o).name) == "llvm.store"
                    && module.op(o).operands.get(1).is_some_and(|u| u.value == declared)
            })
        {
            found.labels.push((rep::Role::Declared { value: declared }, PassLoc::Op(written)));
        }
        let made = ops.iter().copied().find(|&o| {
            module.get_string(module.op(o).name) == "struct.make"
                && module.op(o).operands.get(1).is_some_and(|u| u.value == root)
        });
        if let Some(made) = made {
            found.labels.push((rep::Role::Borrowed { value: borrowed }, PassLoc::Op(made)));
        }
        out.push(found);
        return;
    }
    let Some(&slot) = c.inferred().blocks.get(&f).and_then(|slots| slots.first()) else { return };
    let (Some(value), Some(root)) = (module.op(op).operands.first(), module.op(slot).results.first()) else { return };
    // one that is read whole is moved out, and takes its memory with it
    let moved = ops.iter().any(|&o| {
        let d = module.op(o);
        module.get_string(d.name) == "llvm.load"
            && d.operands.first().is_some_and(|u| u.value == root.0)
            && d.results
                .first()
                .is_some_and(|r| matches!(c.ctx.get_type(module.value(r.0).ty.base()), Some(Type::Struct { .. })))
    });
    if moved {
        return;
    }
    let why = "it is an allocator of this function: the block handed back lies in its memory, which goes with it";
    out.push(report(
        rep::Kind::ReturnsLocalView { value: value.value, root: root.0, why },
        PassLoc::Operand { op, index: 0 },
    ));
}

impl PlaceScan<'_, '_> {
    #[inline]
    fn empty_live(&self) -> BitVector {
        BitVector::with_size(self.holder_val.len())
    }

    #[inline]
    fn live_set(&self, live: &mut BitVector, v: ValueId) {
        if let Some(&id) = self.holder_id.get(&v) {
            live.set(id);
        }
    }

    #[inline]
    fn live_clear(&self, live: &mut BitVector, v: ValueId) {
        if let Some(&id) = self.holder_id.get(&v) {
            live.reset(id);
        }
    }

    #[inline]
    fn live_has(&self, live: &BitVector, v: ValueId) -> bool {
        self.holder_id.get(&v).is_some_and(|&id| live.test(id))
    }

    /// What an op that has no regions does to the holders that are live: its results are defined here,
    /// and the holders it uses are live before it.
    pub(super) fn transfer(&self, op: OpId, live: &mut BitVector) {
        let d = self.c.module.op(op);
        for &(r, _) in &d.results {
            self.live_clear(live, r);
        }
        let name = self.c.module.get_string(d.name);
        // freeing memory does not read what it holds: the views in it are not kept alive by that
        let dropping = matches!(name, "memref.dealloc" | "memref.leak");
        // drop_glue on a closure only frees its owned heap env (if any); it does not read borrowed captures
        let drop_glue = name == "func.call"
            && self
                .c
                .callee_op(op)
                .is_some_and(|f| self.c.module.get_ident(self.c.module.op(f).sym_name).starts_with("drop_glue$"));
        // a view stored into a whole local slot replaces the view the slot held
        let whole_slot = |v: ValueId| {
            Matchers::new(self.c.module, self.c.ctx)
                .defining_op(v)
                .is_some_and(|d| {
                    matches!(
                        self.c.module.get_string(self.c.module.op(d).name),
                        "llvm.alloca" | "memref.alloca"
                    )
                })
        };
        let overwritten = (matches!(name, "memref.store" | "llvm.store")
            && d.operands.len() == 2
            && (self.loans.contains_key(&d.operands[0].value) || self.loans.contains_key(&d.operands[1].value))
            && whole_slot(d.operands[1].value))
        .then(|| d.operands[1].value);
        for u in d
            .operands
            .iter()
            .chain(d.successors.iter().flat_map(|s| s.args.iter()))
        {
            if Some(u.value) == overwritten {
                continue;
            }
            if let Some(held) = self.loans.get(&u.value)
                && !dropping
                && !(drop_glue && held.iter().all(|(_, l)| l.ends_only))
            {
                self.live_set(live, u.value);
            }
            let memory = place_with(self.loans, self.c.module, self.c.ctx, u.value).0;
            if memory != u.value
                && self.stored_only.contains(&memory)
                && !dropping
                && !(drop_glue && self.loans.get(&memory).is_some_and(|h| h.iter().all(|(_, l)| l.ends_only)))
            {
                self.live_set(live, memory);
            }
        }
        if let Some(slot) = overwritten {
            self.live_clear(live, slot);
        }
    }

    /// Whether `op` takes from, resets or divides memory whose cursor is held by a live child region.
    fn check_open_regions(&self, op: OpId, live: &BitVector, found: &mut Vec<rep::Report>) {
        // a closure run inside a region (`tempScope { .. }`) may not grow what it captured from the scratch memory outside
        for captured in grown_in_region(self.c, op) {
            let scratch = self
                .loans
                .get(&captured)
                .into_iter()
                .flatten()
                .any(|(_, l)| memory_of(self.c, l.root).is_none());
            if scratch {
                found.push(report(rep::Kind::RegionStillOpen, PassLoc::Op(op)));
                return;
            }
        }
        if self.tree.child_regions.is_empty() {
            return;
        }
        let c = self.c;
        let d = c.module.op(op);
        for &target in c.inferred().calls.get(&op).into_iter().flatten() {
            let Some(target) = d.operands.get(target).map(|u| u.value) else { continue };
            self.check_taken(op, target, live, found);
        }
    }

    /// `op` writes the cursor of the allocator `target` is made of.
    fn check_taken(&self, op: OpId, target: ValueId, live: &BitVector, found: &mut Vec<rep::Report>) {
        let c = self.c;
        let borrowed: SmallVec<[ValueId; 4]> = self.loans.get(&target).map_or_else(
            || {
                let mut v = SmallVec::new();
                v.push(place_with(self.loans, c.module, c.ctx, target).0);
                v
            },
            |l| l.iter().map(|(_, l)| l.root).collect(),
        );
        let cursors: SmallVec<[_; 4]> = borrowed
            .iter()
            .filter_map(|&r| self.tree.cursor_of(memory_of(c, r)))
            .collect();
        for region in &self.tree.child_regions {
            if region.opened == op
                || !self.live_has(live, region.slot)
                || borrowed.contains(&region.slot)
                || !cursors
                    .iter()
                    .any(|&cur| region.held_cursors.iter().any(|&held| self.tree.overlaps(held, cur)))
            {
                continue;
            }
            let mut r = report(rep::Kind::RegionStillOpen, PassLoc::Operand { op, index: 0 });
            r.labels.push((rep::Role::ContextSet, PassLoc::Op(region.opened)));
            found.push(r);
            break;
        }
    }

    /// The local slots every round of a loop whose body is `blocks` stores over before anything else it does with them.
    fn refilled(&self, blocks: &[BlockId]) -> AHashSet<ValueId> {
        let module = self.c.module;
        let mut ops: Vec<OpId> = Vec::new();
        let mut todo: Vec<OpId> = blocks.iter().flat_map(|&b| module.block_ops(b)).collect();
        todo.reverse();
        while let Some(op) = todo.pop() {
            ops.push(op);
            let inner: Vec<OpId> = module
                .op(op)
                .regions
                .iter()
                .flat_map(|&r| module.region(r).blocks.iter().flat_map(|&b| module.block_ops(b)))
                .collect();
            todo.extend(inner.into_iter().rev());
        }
        let under = |mut op: OpId, block: BlockId| {
            for _ in 0..32 {
                let parent = module.op(op).parent;
                if parent == block {
                    return true;
                }
                if !parent.is_valid() {
                    break;
                }
                op = module.region(module.block(parent).parent).parent;
            }
            false
        };
        let mut first: AHashMap<ValueId, Option<BlockId>> = AHashMap::new();
        for &op in &ops {
            let d = module.op(op);
            let name = module.get_string(d.name);
            for (i, u) in d.operands.iter().enumerate() {
                let filling = i == 1
                    && d.operands.len() == 2
                    && name == "llvm.store"
                    && self.c.is_local_slot(u.value);
                match first.get(&u.value) {
                    None => {
                        first.insert(u.value, filling.then_some(d.parent));
                    }
                    Some(&Some(block)) if !under(op, block) => {
                        first.insert(u.value, None);
                    }
                    _ => {}
                }
            }
        }
        first.into_iter().filter_map(|(v, block)| block.map(|_| v)).collect()
    }

    pub(super) fn ops(
        &self,
        ops: &[OpId],
        live: &mut BitVector,
        mut found: Option<&mut Vec<rep::Report>>,
    ) {
        for (at, &op) in ops.iter().enumerate().rev() {
            self.op(op, &ops[at + 1..], live, found.as_deref_mut());
        }
    }

    pub(super) fn region_blocks(&self, op: OpId, region: usize) -> Vec<BlockId> {
        let module = self.c.module;
        module
            .op(op)
            .regions
            .get(region)
            .map(|r| module.region(*r).blocks.to_vec())
            .unwrap_or_default()
    }

    pub(super) fn cfg(
        &self,
        blocks: &[BlockId],
        exit_live: &BitVector,
        found: Option<(&mut Vec<rep::Report>, bool)>,
    ) -> BitVector {
        let module = self.c.module;
        let Some(&entry) = blocks.first() else {
            return self.empty_live();
        };
        let position: AHashMap<BlockId, usize> =
            blocks.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let live_out = |b: BlockId, live_in: &[BitVector]| -> BitVector {
            let tail = module.block_tail(b);
            let mut live = self.empty_live();
            if !tail.is_valid() {
                return live;
            }
            let d = module.op(tail);
            if d.successors.is_empty() && is_region_exit(module.get_string(d.name)) {
                live.or_assign(exit_live);
            }
            for succ in &d.successors {
                if let Some(&j) = position.get(&succ.block) {
                    live.or_assign(&live_in[j]);
                }
            }
            live
        };
        let mut live_in: Vec<BitVector> = vec![self.empty_live(); blocks.len()];
        let mut at_entry = self.empty_live();
        let acyclic = blocks.iter().enumerate().all(|(i, &b)| {
            let tail = module.block_tail(b);
            !tail.is_valid()
                || module
                    .op(tail)
                    .successors
                    .iter()
                    .all(|s| position.get(&s.block).is_none_or(|&j| j > i))
        });
        if acyclic {
            let mut per_block: Vec<Vec<rep::Report>> = vec![Vec::new(); blocks.len()];
            for (i, &b) in blocks.iter().enumerate().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                if found.is_some() {
                    let mut here = Vec::new();
                    self.ops(&ops, &mut live, Some(&mut here));
                    here.reverse();
                    per_block[i] = here;
                } else {
                    self.ops(&ops, &mut live, None);
                }
                if b == entry {
                    at_entry = live.clone();
                }
                for &arg in &module.block(b).args {
                    self.live_clear(&mut live, arg);
                }
                live_in[i] = live;
            }
            if let Some((found, forward)) = found {
                let mut all: Vec<rep::Report> = per_block.into_iter().flatten().collect();
                if !forward {
                    all.reverse();
                }
                found.extend(all);
            }
            return at_entry;
        }
        for _ in 0..64 {
            let mut changed = false;
            for (i, &b) in blocks.iter().enumerate().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                self.ops(&ops, &mut live, None);
                if b == entry {
                    at_entry = live.clone();
                }
                for &arg in &module.block(b).args {
                    self.live_clear(&mut live, arg);
                }
                if live_in[i] != live {
                    live_in[i] = live;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if let Some((found, forward)) = found {
            let mut all: Vec<rep::Report> = Vec::new();
            for &b in blocks {
                let ops: Vec<OpId> = module.block_ops(b).collect();
                let mut live = live_out(b, &live_in);
                let mut here: Vec<rep::Report> = Vec::new();
                self.ops(&ops, &mut live, Some(&mut here));
                here.reverse();
                all.extend(here);
            }
            if !forward {
                all.reverse();
            }
            found.extend(all);
        }
        at_entry
    }

    pub(super) fn flat(&self, op: OpId) -> (AHashSet<ValueId>, AHashSet<ValueId>) {
        let module = self.c.module;
        let (mut used, mut defs) = (AHashSet::new(), AHashSet::new());
        let mut work: Vec<RegionId> = module.op(op).regions.to_vec();
        while let Some(r) = work.pop() {
            for &b in module.region(r).blocks.iter() {
                defs.extend(module.block(b).args.iter().copied());
                for o in module.block_ops(b) {
                    let d = module.op(o);
                    defs.extend(d.results.iter().map(|(v, _)| *v));
                    for u in d
                        .operands
                        .iter()
                        .chain(d.successors.iter().flat_map(|s| s.args.iter()))
                    {
                        if self.loans.contains_key(&u.value) {
                            used.insert(u.value);
                        }
                    }
                    work.extend(d.regions.iter().copied());
                }
            }
        }
        (used, defs)
    }

    pub(super) fn op(
        &self,
        op: OpId,
        later: &[OpId],
        live: &mut BitVector,
        mut found: Option<&mut Vec<rep::Report>>,
    ) {
        let module = self.c.module;
        if let Some(found) = found.as_deref_mut() {
            self.check(op, later, live, found);
        }
        let data = module.op(op);
        match module.get_string(data.name) {
            "scf.for" | "affine.for" | "scf.parallel" | "scf.forall" => {
                let blocks = self.region_blocks(op, 0);
                if blocks.is_empty() {
                    self.transfer(op, live);
                    return;
                }
                let pairs = self.c.region_flow(op);
                let yielded: AHashSet<ValueId> =
                    self.c.exit_operands(op, 0).into_iter().flatten().collect();
                let args: Vec<ValueId> = module.block(blocks[0]).args.to_vec();
                let after = live.clone();
                let (used, defs) = self.flat(op);
                let carriers: AHashSet<ValueId> =
                    args.iter().filter(|a| used.contains(a)).copied().collect();
                let mut exit = after.clone();
                let refilled = self.refilled(&blocks);
                for &v in used.iter().filter(|v| !defs.contains(v) && !refilled.contains(v)) {
                    self.live_set(&mut exit, v);
                }
                for (f, t) in &pairs {
                    if yielded.contains(f) && (self.live_has(&after, *t) || carriers.contains(t)) {
                        self.live_set(&mut exit, *f);
                    }
                }
                let head = self.cfg(&blocks, &exit, found.as_deref_mut().map(|f| (f, false)));
                let mut before = after.clone();
                for id in head.iter_set() {
                    let v = self.holder_val[id];
                    if !args.contains(&v) {
                        before.set(id);
                    }
                }
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f)
                        && (self.live_has(&after, *t) || self.live_has(&head, *t))
                    {
                        self.live_set(&mut before, *f);
                    }
                }
                *live = before;
                self.transfer(op, live);
            }
            "scf.while" => {
                let (before, after) = (self.region_blocks(op, 0), self.region_blocks(op, 1));
                if before.is_empty() || after.is_empty() {
                    self.transfer(op, live);
                    return;
                }
                let pairs = self.c.region_flow(op);
                let cond: AHashSet<ValueId> =
                    self.c.exit_operands(op, 0).into_iter().flatten().collect();
                let yielded: AHashSet<ValueId> =
                    self.c.exit_operands(op, 1).into_iter().flatten().collect();
                let (bargs, aargs): (Vec<ValueId>, Vec<ValueId>) = (
                    module.block(before[0]).args.to_vec(),
                    module.block(after[0]).args.to_vec(),
                );
                let exit = live.clone();
                let (used, defs) = self.flat(op);
                let mut through = exit.clone();
                let mut refilled = self.refilled(&before);
                refilled.extend(self.refilled(&after));
                for &v in used.iter().filter(|v| !defs.contains(v) && !refilled.contains(v)) {
                    self.live_set(&mut through, v);
                }
                let mut a_out = through.clone();
                for (y, t) in &pairs {
                    if yielded.contains(y) && bargs.contains(t) && used.contains(t) {
                        self.live_set(&mut a_out, *y);
                    }
                }
                let mut b_out = through;
                for (f, t) in &pairs {
                    if cond.contains(f)
                        && ((aargs.contains(t) && used.contains(t)) || self.live_has(&exit, *t))
                    {
                        self.live_set(&mut b_out, *f);
                    }
                }
                self.cfg(&after, &a_out, found.as_deref_mut().map(|f| (f, false)));
                let head = self.cfg(&before, &b_out, found.as_deref_mut().map(|f| (f, false)));
                let mut b = exit;
                for id in head.iter_set() {
                    let v = self.holder_val[id];
                    if !bargs.contains(&v) {
                        b.set(id);
                    }
                }
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f) && self.live_has(&head, *t) {
                        self.live_set(&mut b, *f);
                    }
                }
                *live = b;
                self.transfer(op, live);
            }
            "target.if"
            | "scf.execute_region"
            | "scf.index_switch"
            | "memref.generic_atomic_rmw" => {
                let after = live.clone();
                let mut all = after.clone();
                for region in 0..data.regions.len() {
                    let blocks = self.region_blocks(op, region);
                    let l = self.cfg(&blocks, &after, found.as_deref_mut().map(|f| (f, false)));
                    all.or_assign(&l);
                }
                *live = all;
                self.transfer(op, live);
            }
            _ => self.transfer(op, live),
        }
    }

    fn declared_between(&self, op: OpId, holder: ValueId, other: usize) -> bool {
        let c = self.c;
        let Some(sig) = c.sig_of(op) else {
            return false;
        };
        let holds = |a: usize, b: usize| {
            sig.param_region
                .get(b)
                .cloned()
                .flatten()
                .is_some_and(|r| sig.holds_any(a).contains(&r))
        };
        c.module
            .op(op)
            .operands
            .iter()
            .enumerate()
            .any(|(i, u)| u.value == holder && (holds(i, other) || holds(other, i)))
    }

    fn region_changed_for(&self, op: OpId, holder: ValueId) -> bool {
        let c = self.c;
        let Some(sig) = c.sig_of(op) else {
            return false;
        };
        let operands = &c.module.op(op).operands;
        operands.iter().enumerate().any(|(i, u)| {
            u.value == holder && {
                let holds = sig.holds_any(i);
                sig.param_region.iter().enumerate().any(|(j, r)| {
                    r.as_ref().is_some_and(|r| holds.contains(r))
                        && matches!(
                            sig.params.get(j).copied().flatten(),
                            Some(Mode::Mut | Mode::Own | Mode::Out)
                        )
                })
            }
        })
    }

    /// Checks if a borrowing closure still live after a block/region exit borrows a local whose
    /// initialization lives exclusively inside that exiting block (catching block-local `Copy`
    /// scalars with no `drop` call whose `llvm.alloca` was hoisted to the function entry block).
    fn check_block_local_closure_escapes(
        &self,
        op: OpId,
        live: &BitVector,
        found: &mut Vec<rep::Report>,
    ) {
        if live.none() {
            return;
        }
        let module = self.c.module;
        let name = module.get_string(module.op(op).name);
        let blk = module.op(op).parent;
        let reg = module.block(blk).parent;
        enum ExitKind {
            RegionExit,
            MergeBranch(BlockId),
        }
        let exit_kind = match name {
            "scf.yield" => {
                let owner = module.region(reg).parent;
                if owner.is_valid()
                    && matches!(
                        module.get_string(module.op(owner).name),
                        "scf.if" | "scf.for" | "scf.while" | "affine.for"
                    )
                {
                    ExitKind::RegionExit
                } else {
                    return;
                }
            }
            "cf.br" => {
                let entry = module.region(reg).blocks.first().copied();
                if entry == Some(blk) {
                    return;
                }
                let Some(succ) = module.op(op).successors.first() else {
                    return;
                };
                let target = succ.block;
                let preds = module
                    .region(reg)
                    .blocks
                    .iter()
                    .filter(|&&b| {
                        let t = module.block(b).tail;
                        t.is_valid()
                            && module.op(t).successors.iter().any(|s| s.block == target)
                    })
                    .count();
                if preds >= 2 {
                    ExitKind::MergeBranch(target)
                } else {
                    return;
                }
            }
            _ => return,
        };
        let func = self.func;
        let all_ops = self.func_ops;
        for id in live.iter_set() {
            let h = self.holder_val[id];
            let loans_here: Vec<&Loan> = if let Some(held) = self.holding_at.get(&op).and_then(|m| m.get(&h)) {
                held.iter().collect()
            } else if !self.stored_only.contains(&h)
                && let Some(held) = self.loans.get(&h)
            {
                held.iter().map(|(_, l)| l).collect()
            } else {
                continue;
            };
            for loan in loans_here {
                if !loan.ends_only {
                    continue;
                }
                let root = loan.root;
                let is_local_alloca = matches!(
                    module.value(root).def,
                    ValueDef::OpResult { op: def_op } if module.get_string(module.op(def_op).name) == "llvm.alloca"
                );
                if !is_local_alloca {
                    continue;
                }
                let mut store_blocks: AHashSet<BlockId> = AHashSet::new();
                for &o in all_ops.iter() {
                    let od = module.op(o);
                    let oname = module.get_string(od.name);
                    if !matches!(oname, "llvm.store" | "memref.store") {
                        continue;
                    }
                    let Some(dst) = od.operands.get(1) else { continue };
                    if place_with(&AHashMap::new(), module, self.c.ctx, dst.value).0 != root {
                        continue;
                    }
                    // Lift `od.parent` up to the block in `reg` that contains `o`, if any.
                    let mut cur_blk = od.parent;
                    while cur_blk.is_valid() && module.block(cur_blk).parent != reg {
                        let r = module.block(cur_blk).parent;
                        if !r.is_valid() {
                            cur_blk = BlockId::INVALID;
                            break;
                        }
                        let owner = module.region(r).parent;
                        if !owner.is_valid() || owner == func {
                            cur_blk = BlockId::INVALID;
                            break;
                        }
                        cur_blk = module.op(owner).parent;
                    }
                    if cur_blk.is_valid() {
                        store_blocks.insert(cur_blk);
                    }
                }
                if store_blocks.is_empty() {
                    continue;
                }
                let escapes_scope = match exit_kind {
                    ExitKind::RegionExit => {
                        // All stores are inside `blk` (none in outer regions).
                        store_blocks.len() == 1 && store_blocks.contains(&blk)
                    }
                    ExitKind::MergeBranch(target) => {
                        // If `target` is reachable from `reg`'s entry WITHOUT passing through any
                        // store to `root`, then `root` was declared inside a branch ending at `target`.
                        let Some(&entry) = module.region(reg).blocks.first() else {
                            continue;
                        };
                        let mut visited: AHashSet<BlockId> = AHashSet::new();
                        let mut work: Vec<BlockId> = Vec::new();
                        if !store_blocks.contains(&entry) {
                            visited.insert(entry);
                            work.push(entry);
                        }
                        let mut reachable_without_store = false;
                        while let Some(b) = work.pop() {
                            if b == target {
                                reachable_without_store = true;
                                break;
                            }
                            let t = module.block(b).tail;
                            if t.is_valid() {
                                for s in &module.op(t).successors {
                                    if !store_blocks.contains(&s.block) && visited.insert(s.block) {
                                        work.push(s.block);
                                    }
                                }
                            }
                        }
                        reachable_without_store
                    }
                };
                if escapes_scope {
                    let already = found.iter().any(|r| {
                        matches!(r.kind, rep::Kind::ClosureEscapes { root: prev } if prev == root)
                    });
                    if !already {
                        found.push(report(rep::Kind::ClosureEscapes { root }, PassLoc::Op(op)));
                    }
                }
            }
        }
    }

    /// What `op` does against the places and loans held at it (`live` is what is live after it).
    pub(super) fn check(
        &self,
        op: OpId,
        later: &[OpId],
        live: &BitVector,
        found: &mut Vec<rep::Report>,
    ) {
        let (c, kinds, loans, parent, origin) =
            (self.c, self.kinds, self.loans, self.parent, self.origin);
        let module = c.module;
        let d = module.op(op);
        self.check_open_regions(op, live, found);
        self.check_block_local_closure_escapes(op, live, found);
        if module.get_string(d.name) == "func.return" {
            for (index, u) in d.operands.iter().enumerate() {
                let bad = loans
                    .get(&u.value)
                    .into_iter()
                    .flatten()
                    .filter(|(_, l)| !l.ends_only && !self.tree.place_of(l.root).is_some_and(|p| self.tree.is_static(p)))
                    .find_map(|(_, l)| match kinds.get(&l.root) {
                        Some(Kind::Owned) => Some((
                            l.root,
                            "it is owned by this function, which frees it or gives it away before it returns",
                        )),
                        Some(Kind::Stack) => Some((
                            l.root,
                            "it is a stack slot, freed with the frame when the function returns",
                        )),
                        _ => None,
                    });
                let other = (|| {
                    let named = |from: &Vec<usize>| {
                        let n: Vec<String> = from.iter().map(|i| (i + 1).to_string()).collect();
                        format!("parameter {}", n.join(" and "))
                    };
                    for (leaf, l) in loans.get(&u.value).into_iter().flatten() {
                        let Some(from) = self.sig.result_sources(index, leaf) else {
                            if self.params.contains(&l.root)
                                && matches!(kinds.get(&l.root), Some(Kind::Borrowed | Kind::Exclusive | Kind::Alias))
                                && self.c.holds_allocator(module.value(u.value).ty, 0)
                            {
                                return Some((l.root, "none declared".to_owned()));
                            }
                            continue;
                        };
                        if let Some(at) = self.params.iter().position(|p| *p == l.root) {
                            if !from.contains(&at) {
                                return Some((l.root, named(&from)));
                            }
                        }
                    }
                    let from = self.sig.result_sources(index, "")?;
                    let lent = matches!(
                        kinds.get(&u.value),
                        Some(Kind::Borrowed | Kind::Exclusive | Kind::Alias)
                    );
                    let at = self
                        .params
                        .iter()
                        .position(|p| *p == u.value)
                        .filter(|_| lent)?;
                    (!from.contains(&at)).then(|| (u.value, named(&from)))
                })();
                if let Some((root, from)) = other {
                    let mut r = report(
                        rep::Kind::ReturnsOtherView { value: u.value, root, from },
                        PassLoc::Operand { op, index },
                    );
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((rep::Role::Origin { value: u.value, origin: o.clone() }, *l));
                    }
                    found.push(r);
                }
                if let Some((root, why)) = bad {
                    let mut r = report(
                        rep::Kind::ReturnsLocalView { value: u.value, root, why },
                        PassLoc::Operand { op, index },
                    );
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((rep::Role::Origin { value: u.value, origin: o.clone() }, *l));
                    }
                    if let Some((l, o)) = origin.get(&root) {
                        r.labels.push((rep::Role::Origin { value: root, origin: o.clone() }, *l));
                    }
                    found.push(r);
                }
            }
        }
        let accesses = c.accesses(op, kinds, loans);
        if accesses.is_empty() {
            return;
        }
        let is_call = module.get_string(d.name) == "func.call";
        for acc in accesses {
            let own = loans.get(&acc.value);
            let hit = self
                .tree
                .by_root
                .get(&acc.place.0)
                .map(|index| index.near(&acc.place.1))
                .into_iter()
                .flatten()
                .filter_map(|g| {
                    let clashing: SmallVec<[&Loan; 4]> = g
                        .loans
                        .iter()
                        .map(|(_, l)| l)
                        .filter(|l| {
                            l.root == acc.place.0
                                && paths_overlap(&l.path, &acc.place.1)
                                && if l.ends_only {
                                    acc.ends
                                } else {
                                    l.exclusive || acc.exclusive
                                }
                        })
                        .collect();
                    let first = clashing.first()?;
                    let same = own
                        .is_some_and(|o| clashing.iter().all(|l| o.iter().any(|(_, m)| m == *l)));
                    let exclusive = first.exclusive;
                    let holder = g.holders.iter().copied().find(|&h| {
                        let is_live = self.live_has(live, h);
                        if !(is_live || d.operands.iter().any(|u| u.value == h))
                            || d.results.iter().any(|(r, _)| *r == h)
                        {
                            return false;
                        }
                        if matches!(module.get_string(d.name), "llvm.store" | "memref.store")
                            && d.operands.first().is_some_and(|u| u.value == h)
                        {
                            return false;
                        }
                        if module.get_string(d.name) == "dyn.call"
                            && d.operands.iter().take(2).any(|u| u.value == h)
                        {
                            return false;
                        }
                        let derived = {
                            let mut up = parent.get(&h).copied();
                            let mut found = false;
                            for _ in 0..16 {
                                match up {
                                    Some(p) if p == acc.value => {
                                        found = true;
                                        break;
                                    }
                                    Some(p) => up = parent.get(&p).copied(),
                                    None => break,
                                }
                            }
                            found
                        };
                        if same && !derived {
                            return false;
                        }
                        if self.stored_only.contains(&h)
                            && !self
                                .holding_at
                                .get(&op)
                                .and_then(|held| held.get(&h))
                                .is_some_and(|held| {
                                    held.iter()
                                        .any(|l| clashing.iter().any(|c| c.root == l.root && c.path == l.path))
                                })
                        {
                            return false;
                        }
                        let invalidated =
                            is_call && is_live && self.region_changed_for(op, h);
                        let known = is_call && self.declared_between(op, h, acc.index);
                        if h == acc.value || (known && !invalidated) {
                            return false;
                        }
                        let mut up = parent.get(&acc.value).copied();
                        for _ in 0..16 {
                            match up {
                                Some(p) if p == h => return false,
                                Some(p) => up = parent.get(&p).copied(),
                                None => break,
                            }
                        }
                        true
                    })?;
                    Some((holder, exclusive, (*first).clone()))
                })
                .min_by_key(|(h, _, _)| module_value_order(module, *h));
            if let Some((holder, exclusive, first_loan)) = hit {
                let loc = PassLoc::Operand { op, index: acc.index };
                let mut r = report(
                    rep::Kind::LoanConflict {
                        value: acc.value,
                        holder,
                        exclusive,
                        access: acc.what,
                        via: self.c.callee_op(op),
                    },
                    loc,
                );
                let made_here = matches!(module.value(holder).def, ValueDef::OpResult { .. });
                let holder_at = merged_from(module, holder).unwrap_or(holder);
                let made_here = made_here || holder_at != holder;
                let holder = holder_at;
                let stored_at = match origin.get(&holder) {
                    Some((_, rep::Origin::Alloca { func })) => stored_into(module, *func, holder),
                    _ => None,
                };
                match origin.get(&holder).filter(|_| !made_here || stored_at.is_some()) {
                    Some((l, why)) => r.labels.push((
                        rep::Role::Origin { value: holder, origin: why.clone() },
                        stored_at
                            .or_else(|| self.loan_began(&first_loan, op).map(PassLoc::Op))
                            .or_else(|| self.made_at(holder, op).map(PassLoc::Op))
                            .unwrap_or(*l),
                    )),
                    None => r.labels.push((
                        rep::Role::Origin { value: holder, origin: rep::Origin::Holds },
                        self.loan_began(&first_loan, op)
                            .or_else(|| self.made_at(holder, op))
                            .map_or(PassLoc::Value(holder), PassLoc::Op),
                    )),
                }
                let after = later.iter().find_map(|&o| {
                    module
                        .op(o)
                        .operands
                        .iter()
                        .position(|u| u.value == holder)
                        .map(|index| PassLoc::Operand { op: o, index })
                });
                let after = after.or_else(|| {
                    let func = enclosing_func(module, op)?;
                    let all = ops_under(module, func);
                    let mut slots: Vec<ValueId> = all
                        .iter()
                        .filter(|&&o| matches!(module.get_string(module.op(o).name), "llvm.store" | "memref.store"))
                        .filter(|&&o| module.op(o).operands.first().is_some_and(|u| u.value == holder))
                        .filter_map(|&o| {
                            module
                                .op(o)
                                .operands
                                .get(1)
                                .map(|p| place_with(&AHashMap::new(), module, c.ctx, p.value).0)
                        })
                        .collect();
                    slots.push(holder);
                    let from = all.iter().position(|&o| o == op).map_or(0, |i| i + 1);
                    all[from..].iter().find_map(|&o| {
                        module
                            .op(o)
                            .operands
                            .iter()
                            .position(|u| slots.contains(&place_with(&AHashMap::new(), module, c.ctx, u.value).0))
                            .map(|index| PassLoc::Operand { op: o, index })
                    })
                });
                let after = after.or_else(|| {
                    let func = enclosing_func(module, op)?;
                    ops_under(module, func).into_iter().find_map(|o| {
                        (o != op).then(|| {
                            module
                                .op(o)
                                .operands
                                .iter()
                                .position(|u| u.value == holder)
                                .map(|index| PassLoc::Operand { op: o, index })
                        })?
                    })
                });
                if let Some(l) = after {
                    r.labels.push((rep::Role::StillUsed { value: holder }, l));
                }
                let duplicate = found.iter().any(|f| {
                    matches!(f.kind, rep::Kind::LoanConflict { .. })
                        && matches!((f.primary, r.primary),
                            (PassLoc::Operand { op: x, .. }, PassLoc::Operand { op: y, .. })
                                if x == y || module.op(x).loc == module.op(y).loc)
                });
                if !duplicate {
                    found.push(r);
                }
            }
        }
    }

    fn loan_began(&self, loan: &Loan, within: OpId) -> Option<OpId> {
        let module = self.c.module;
        let func_loc = enclosing_func(module, within).map(|f| module.op(f).loc);
        ops_under_function(module, within).into_iter().find(|&o| {
            Some(module.op(o).loc) != func_loc
                && module
                    .op(o)
                    .results
                    .iter()
                    .any(|(r, _)| self.loans.get(r).is_some_and(|held| held.iter().any(|(_, l)| l == loan)))
        })
    }

    fn made_at(&self, holder: ValueId, within: OpId) -> Option<OpId> {
        let module = self.c.module;
        if self.stored_only.contains(&holder) {
            return ops_under_function(module, within).into_iter().find(|o| {
                self.holding_at
                    .get(o)
                    .and_then(|held| held.get(&holder))
                    .is_some_and(|l| !l.is_empty())
            });
        }
        match module.value(holder).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }
}

fn merged_from(module: &Module, v: ValueId) -> Option<ValueId> {
    let ValueDef::BlockArg { block, index } = module.value(v).def else {
        return None;
    };
    let region = module.block(block).parent;
    module.region(region).blocks.iter().find_map(|&b| {
        let tail = module.block_tail(b);
        if !tail.is_valid() {
            return None;
        }
        module.op(tail).successors.iter().filter(|s| s.block == block).find_map(|s| {
            let given = s.args.get(index as usize)?.value;
            matches!(module.value(given).def, ValueDef::OpResult { .. }).then_some(given)
        })
    })
}

fn stored_into(module: &Module, func: OpId, slot: ValueId) -> Option<PassLoc> {
    ops_under(module, func).into_iter().find_map(|op| {
        let d = module.op(op);
        (matches!(module.get_string(d.name), "memref.store" | "llvm.store")
            && d.operands.get(1).is_some_and(|u| u.value == slot))
        .then_some(PassLoc::Operand { op, index: 0 })
    })
}

fn enclosing_func(module: &Module, mut op: OpId) -> Option<OpId> {
    loop {
        if module.get_string(module.op(op).name) == "func.func" {
            return Some(op);
        }
        let block = module.op(op).parent;
        if !block.is_valid() {
            return None;
        }
        op = module.region(module.block(block).parent).parent;
    }
}

fn ops_under_function(module: &Module, op: OpId) -> Vec<OpId> {
    let mut cur = op;
    loop {
        let block = module.op(cur).parent;
        if !block.is_valid() {
            return Vec::new();
        }
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if !owner.is_valid() {
            return Vec::new();
        }
        if module.get_string(module.op(owner).name) == "func.func" {
            return ops_under(module, owner);
        }
        cur = owner;
    }
}
