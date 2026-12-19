use super::*;

/// The backward scan over a function's ops for the loans that are held: which holders are still used
/// after each op, and what that op does to the memory they lent.
pub(super) struct LoanScan<'a, 'b> {
    pub(super) c: &'b Checks<'a>,
    pub(super) kinds: &'b AHashMap<ValueId, Kind>,
    pub(super) loans: &'b AHashMap<ValueId, Loans>,
    pub(super) parent: &'b AHashMap<ValueId, ValueId>,
    pub(super) origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    pub(super) sig: &'b Sig,
    pub(super) params: &'b [ValueId],
    /// For each memory, the loans held of it, so an access looks only at those that could meet it.
    pub(super) by_root: AHashMap<ValueId, RootIndex>,
    /// Where each memory has been given a view, and the memory whose only loans are of that kind.
    pub(super) holding_at: &'b HoldingAt,
    pub(super) stored_only: AHashSet<ValueId>,
    /// The child regions of this function.
    pub(super) regions: Vec<OpenRegion>,
}

/// A region opened on an allocator (`child()`): while it may still be used, its parent may not be grown, reset or given
/// another child, since the region's end rewinds the parent past whatever was taken meanwhile.
pub(super) struct OpenRegion {
    pub(super) opened: OpId,
    /// Where it is kept.
    pub(super) slot: ValueId,
    /// The memory its parent is (see `Checks::memory_of`).
    pub(super) parents: AHashSet<Option<ValueId>>,
}

/// Values that hold the same loans.
pub(super) struct Group {
    pub(super) loans: Loans,
    /// In the order they were written.
    pub(super) holders: Vec<ValueId>,
}

/// Where the first step of a path goes from its memory: a field, a span of elements, or anywhere.
pub(super) enum Key {
    /// The whole memory.
    Whole,
    Field(String),
    /// The elements from `.0` to `.1` along the first dimension (an element is a span of one).
    Span(i64, i64),
    /// An element or window that is only known at run time.
    Wild,
}

pub(super) fn key_of(path: &Path) -> Key {
    let Some(name) = path.first() else {
        return Key::Whole;
    };
    if let Some(dims) = window_dims(name) {
        return match dims.first() {
            Some(Dim {
                offset: Some(Off { base: 0, k }),
                size: Some(n),
                stride: Some(t),
            }) if *n >= 1 && *t != 0 => {
                match (n - 1).checked_mul(*t).and_then(|d| k.checked_add(d)) {
                    Some(end) => Key::Span((*k).min(end), (*k).max(end)),
                    None => Key::Wild,
                }
            }
            _ => Key::Wild,
        };
    }
    if name.starts_with('[') {
        return match index_of(name) {
            Some(i) if !i.is_empty() => Key::Span(i[0], i[0]),
            _ => Key::Wild,
        };
    }
    Key::Field(name.clone())
}

/// The loans held of one memory, sorted by where they begin so that those an access could meet are found
/// without looking at the others. A loan that is not a field or a span of known elements is always looked at.
#[derive(Default)]
pub(super) struct RootIndex {
    pub(super) groups: Vec<Group>,
    pub(super) fields: AHashMap<String, Vec<usize>>,
    /// `(first, last, group)` by `first`, and the largest `last` up to each.
    pub(super) spans: Vec<(i64, i64, usize)>,
    pub(super) reach: Vec<i64>,
    pub(super) wild: Vec<usize>,
}

impl RootIndex {
    pub(super) fn finish(&mut self) {
        self.spans.sort_by_key(|s| s.0);
        let mut most = i64::MIN;
        self.reach = self
            .spans
            .iter()
            .map(|s| {
                most = most.max(s.1);
                most
            })
            .collect();
    }

    /// The groups whose loans could meet an access at `path`.
    pub(super) fn near(&self, path: &Path) -> Vec<&Group> {
        let mut found: Vec<usize> = Vec::new();
        match key_of(path) {
            Key::Whole | Key::Wild => return self.groups.iter().collect(),
            Key::Field(f) => found.extend(self.fields.get(&f).into_iter().flatten().copied()),
            Key::Span(lo, hi) => {
                let upto = self.spans.partition_point(|s| s.0 <= hi);
                for i in (0..upto).rev() {
                    if self.reach[i] < lo {
                        break;
                    }
                    if self.spans[i].1 >= lo {
                        found.push(self.spans[i].2);
                    }
                }
            }
        }
        found.extend(self.wild.iter().copied());
        found.into_iter().map(|i| &self.groups[i]).collect()
    }
}

impl LoanScan<'_, '_> {
    /// What an op that has no regions does to the holders that are live: its results are defined here,
    /// and the holders it uses are live before it.
    pub(super) fn transfer(&self, op: OpId, live: &mut AHashSet<ValueId>) {
        let d = self.c.module.op(op);
        for &(r, _) in &d.results {
            live.remove(&r);
        }
        let name = self.c.module.get_string(d.name);
        // freeing memory does not read what it holds: the views in it are not kept alive by that
        let dropping = matches!(name, "memref.dealloc" | "memref.leak");
        // a view stored into a whole slot (`memref.store %v, %slot[]`, `%v` holding loans) replaces the view the slot
        // held: that one is not read again through it, so the slot is not live before the store (a local reassigned,
        // `v = r.view()`). A value stored through a view (`memref.store %x, %view[]`) uses the view.
        let whole_slot = |v: ValueId| {
            name == "memref.store"
                || Matchers::new(self.c.module, self.c.ctx)
                    .defining_op(v)
                    .is_some_and(|d| self.c.module.get_string(self.c.module.op(d).name) == "llvm.alloca")
        };
        let overwritten = (matches!(name, "memref.store" | "llvm.store")
            && d.operands.len() == 2
            && self.loans.contains_key(&d.operands[0].value)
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
            if self.loans.contains_key(&u.value) && !dropping {
                live.insert(u.value);
            }
            // a field of memory that holds views is reached through a pointer into it
            let memory = place_with(self.loans, self.c.module, self.c.ctx, u.value).0;
            if memory != u.value && self.stored_only.contains(&memory) && !dropping {
                live.insert(memory);
            }
        }
        if let Some(slot) = overwritten {
            live.remove(&slot);
        }
    }

    /// Whether `op` takes from, resets or divides memory that a region still to be used was opened on.
    fn check_open_regions(&self, op: OpId, live: &AHashSet<ValueId>, found: &mut Vec<rep::Report>) {
        if self.regions.is_empty() {
            return;
        }
        let c = self.c;
        let d = c.module.op(op);
        let name = c.module.get_string(d.name);
        let ends = |key: &str, of: OpId| matches!(Matchers::new(c.module, c.ctx).attr(of, key), Some(AttrValue::Str(s, _)) if c.module.get_string(*s) == "end");
        // what grows a container, takes from an allocator, ends what it handed out, or opens a region on it
        let targets: Vec<usize> = match name {
            "dyn.call" if ends("loans", op) => vec![0],
            "func.call" => c.callee_op(op).map_or_else(Vec::new, |f| c.takes_from(f).to_vec()),
            _ => Vec::new(),
        };
        for target in targets {
            let Some(target) = d.operands.get(target).map(|u| u.value) else { continue };
            self.check_taken(op, target, live, found);
        }
    }

    /// `op` takes from the memory `target` is made of.
    fn check_taken(&self, op: OpId, target: ValueId, live: &AHashSet<ValueId>, found: &mut Vec<rep::Report>) {
        let c = self.c;
        // what it borrows, or itself
        let borrowed: Vec<ValueId> = self.loans.get(&target).map_or_else(
            || vec![place_with(self.loans, c.module, c.ctx, target).0],
            |l| l.iter().map(|(_, l)| l.root).collect(),
        );
        let memory: Vec<Option<ValueId>> = borrowed.iter().map(|&r| c.memory_of(r)).collect();
        for region in &self.regions {
            // (what was made in the region borrows its slot: that is the region's own memory)
            if region.opened == op
                || !live.contains(&region.slot)
                || borrowed.contains(&region.slot)
                || !memory.iter().any(|m| region.parents.contains(m))
            {
                continue;
            }
            let mut r = report(rep::Kind::RegionStillOpen, PassLoc::Operand { op, index: 0 });
            r.labels.push((rep::Role::ContextSet, PassLoc::Op(region.opened)));
            found.push(r);
            break;
        }
    }

    /// The local slots every round of a loop whose body is `blocks` stores over before anything else it does with them
    /// (the arguments of a `println`): what one held in a round is dead in the next.
    fn refilled(&self, blocks: &[BlockId]) -> AHashSet<ValueId> {
        let module = self.c.module;
        // every op of the body, in the order written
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
                    // used where the store is not sure to have run
                    Some(&Some(block)) if !under(op, block) => {
                        first.insert(u.value, None);
                    }
                    _ => {}
                }
            }
        }
        first.into_iter().filter_map(|(v, block)| block.map(|_| v)).collect()
    }

    /// `ops` backward: `live` goes in as what is live after them and comes out as what is live before.
    /// With `found`, the conflicts are reported (last first).
    pub(super) fn ops(
        &self,
        ops: &[OpId],
        live: &mut AHashSet<ValueId>,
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

    /// The blocks of a region as a graph, backward: `exit_live` is what is live after an op that ends
    /// the region by yielding. Returns what is live at the start of the first block, its arguments
    /// included. With `found`, the conflicts are reported: in program order when the flag is set, and
    /// last first (for a scan that is itself going backward) when it is not.
    pub(super) fn cfg(
        &self,
        blocks: &[BlockId],
        exit_live: &AHashSet<ValueId>,
        found: Option<(&mut Vec<rep::Report>, bool)>,
    ) -> AHashSet<ValueId> {
        let module = self.c.module;
        let Some(&entry) = blocks.first() else {
            return AHashSet::new();
        };
        let inside: AHashSet<BlockId> = blocks.iter().copied().collect();
        let live_out =
            |b: BlockId, live_in: &AHashMap<BlockId, AHashSet<ValueId>>| -> AHashSet<ValueId> {
                let tail = module.block_tail(b);
                let mut live = AHashSet::new();
                if !tail.is_valid() {
                    return live;
                }
                let d = module.op(tail);
                if d.successors.is_empty() && is_region_exit(module.get_string(d.name)) {
                    live.extend(exit_live.iter().copied());
                }
                for succ in d.successors.iter().filter(|s| inside.contains(&s.block)) {
                    if let Some(l) = live_in.get(&succ.block) {
                        live.extend(l.iter().copied());
                    }
                }
                live
            };
        let mut live_in: AHashMap<BlockId, AHashSet<ValueId>> = AHashMap::new();
        let mut at_entry = AHashSet::new();
        // no branch goes back: a block's successors are all after it, so going from the last block to the
        // first settles every block at once, and reports on the way
        let position: AHashMap<BlockId, usize> =
            blocks.iter().enumerate().map(|(i, b)| (*b, i)).collect();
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
                for arg in &module.block(b).args {
                    live.remove(arg);
                }
                live_in.insert(b, live);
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
            for &b in blocks.iter().rev() {
                let mut live = live_out(b, &live_in);
                let ops: Vec<OpId> = module.block_ops(b).collect();
                self.ops(&ops, &mut live, None);
                if b == entry {
                    at_entry = live.clone();
                }
                for arg in &module.block(b).args {
                    live.remove(arg);
                }
                if live_in.get(&b) != Some(&live) {
                    live_in.insert(b, live);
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

    /// Every holder used anywhere under `op`, and every value defined there (block arguments and results).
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
        live: &mut AHashSet<ValueId>,
        mut found: Option<&mut Vec<rep::Report>>,
    ) {
        let module = self.c.module;
        if let Some(found) = found.as_deref_mut() {
            self.check(op, later, live, found);
        }
        let data = module.op(op);
        match module.get_string(data.name) {
            // A body runs again, so what it uses of the holders from outside is live all through it. Nothing
            // in the body defines such a holder, so those are the holders it uses at all; a carried value
            // keeps what it came from alive for as long as it lives. That is the whole fixpoint, so the
            // body is scanned once.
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
                exit.extend(used.iter().filter(|v| !defs.contains(v) && !refilled.contains(v)).copied());
                for (f, t) in &pairs {
                    if yielded.contains(f) && (after.contains(t) || carriers.contains(t)) {
                        exit.insert(*f);
                    }
                }
                let head = self.cfg(&blocks, &exit, found.as_deref_mut().map(|f| (f, false)));
                let mut before = after.clone();
                before.extend(head.iter().filter(|v| !args.contains(v)).copied());
                // what the loop is given stays live while the carrier made from it does
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f)
                        && (after.contains(t) || head.contains(t))
                    {
                        before.insert(*f);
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
                // live through both blocks: after the loop, or used in it from outside and not filled anew by each round
                let mut through = exit.clone();
                let mut refilled = self.refilled(&before);
                refilled.extend(self.refilled(&after));
                through.extend(used.iter().filter(|v| !defs.contains(v) && !refilled.contains(v)).copied());
                let mut a_out = through.clone();
                for (y, t) in &pairs {
                    if yielded.contains(y) && bargs.contains(t) && used.contains(t) {
                        a_out.insert(*y);
                    }
                }
                let mut b_out = through;
                for (f, t) in &pairs {
                    if cond.contains(f)
                        && ((aargs.contains(t) && used.contains(t)) || exit.contains(t))
                    {
                        b_out.insert(*f);
                    }
                }
                // reported back to front: the body, then the condition
                self.cfg(&after, &a_out, found.as_deref_mut().map(|f| (f, false)));
                let head = self.cfg(&before, &b_out, found.as_deref_mut().map(|f| (f, false)));
                let mut b = exit;
                b.extend(head.iter().filter(|v| !bargs.contains(v)).copied());
                for (f, t) in &pairs {
                    if data.operands.iter().any(|u| u.value == *f) && head.contains(t) {
                        b.insert(*f);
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
                    all.extend(l);
                }
                *live = all;
                self.transfer(op, live);
            }
            _ => self.transfer(op, live),
        }
    }

    /// Whether the callee of `op` says that its parameter `holder` is passed as holds views of the region the
    /// parameter `other` is, or the other way round.
    pub(super) fn declared_between(&self, op: OpId, holder: ValueId, other: usize) -> bool {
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

    /// Whether `op`, a call, takes `holder` as a parameter that holds a region which another parameter
    /// lets the callee change or take.
    pub(super) fn region_changed_for(&self, op: OpId, holder: ValueId) -> bool {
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

    /// What `op` does against the loans that are held at it (`live` is what is live after it).
    pub(super) fn check(
        &self,
        op: OpId,
        later: &[OpId],
        live: &AHashSet<ValueId>,
        found: &mut Vec<rep::Report>,
    ) {
        let (c, kinds, loans, parent, origin) =
            (self.c, self.kinds, self.loans, self.parent, self.origin);
        let module = c.module;
        let d = module.op(op);
        self.check_open_regions(op, live, found);
        if module.get_string(d.name) == "func.return" {
            for (index, u) in d.operands.iter().enumerate() {
                let bad = loans.get(&u.value).into_iter().flatten().find_map(|(_, l)| match kinds.get(&l.root) {
                    Some(Kind::Owned) => Some((l.root, "it is owned by this function, which frees it or gives it away before it returns")),
                    Some(Kind::Stack) => Some((l.root, "it is a stack slot, freed with the frame when the function returns")),
                    _ => None,
                });
                // a result that names the parameters it is a view of is a view of those: each field of it of its own
                let other = (|| {
                    let named = |from: &Vec<usize>| {
                        let n: Vec<String> = from.iter().map(|i| (i + 1).to_string()).collect();
                        format!("parameter {}", n.join(" and "))
                    };
                    for (leaf, l) in loans.get(&u.value).into_iter().flatten() {
                        let Some(from) = self.sig.result_sources(index, leaf) else {
                            // a result that holds a loan of a parameter (a container made under the context allocator it was given) and
                            // says nothing about where it comes from: callers would never learn of the loan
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
                    // a parameter returned as it is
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
                        rep::Kind::ReturnsOtherView {
                            value: u.value,
                            root,
                            from,
                        },
                        PassLoc::Operand { op, index },
                    );
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((
                            rep::Role::Origin {
                                value: u.value,
                                origin: o.clone(),
                            },
                            *l,
                        ));
                    }
                    found.push(r);
                }
                if let Some((root, why)) = bad {
                    let mut r = report(
                        rep::Kind::ReturnsLocalView {
                            value: u.value,
                            root,
                            why,
                        },
                        PassLoc::Operand { op, index },
                    );
                    if let Some((l, o)) = origin.get(&u.value) {
                        r.labels.push((
                            rep::Role::Origin {
                                value: u.value,
                                origin: o.clone(),
                            },
                            *l,
                        ));
                    }
                    if let Some((l, o)) = origin.get(&root) {
                        r.labels.push((
                            rep::Role::Origin {
                                value: root,
                                origin: o.clone(),
                            },
                            *l,
                        ));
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
            // the calls that made the mark of an `end, since` call: what is made after one of them ends
            let since: Vec<OpId> = acc.since.map(|m| self.mark_ops(m, 0)).unwrap_or_default();
            // The holders of a loan of this memory: the loans of a group either clash with the access
            // or not, whichever of its values it is; then the first one that is still held and is not
            // the access itself, or what it is used through, stands for the group.
            let hit = self
                .by_root
                .get(&acc.place.0)
                .map(|index| index.near(&acc.place.1))
                .into_iter()
                .flatten()
                .filter_map(|g| {
                    let clashing: Vec<&Loan> = g
                        .loans
                        .iter()
                        .map(|(_, l)| l)
                        .filter(|l| {
                            l.root == acc.place.0
                                && paths_overlap(&l.path, &acc.place.1)
                                && (l.exclusive || acc.exclusive)
                        })
                        .collect();
                    let first = clashing.first()?;
                    // the value accessed holds these loans itself: what holds them with it is the same party,
                    // unless it was made from the value, which it then must be done with
                    let same = own
                        .is_some_and(|o| clashing.iter().all(|l| o.iter().any(|(_, m)| m == *l)));
                    let exclusive = first.exclusive;
                    let holder = g.holders.iter().copied().find(|&h| {
                        if !(live.contains(&h) || d.operands.iter().any(|u| u.value == h))
                            || d.results.iter().any(|(r, _)| *r == h)
                        {
                            return false;
                        }
                        // `x = f(x)`: the value a store writes is read in full before the write, so a view of the memory it writes to is not
                        // held across it (a loan on the memory itself that the stored value carries is dropped from what it stores)
                        if matches!(module.get_string(d.name), "llvm.store" | "memref.store") && d.operands.first().is_some_and(|u| u.value == h) {
                            return false;
                        }
                        // the data and vtable pointers a `dyn.call` is given are its receiver (taken out of the handle): not another party
                        if module.get_string(d.name) == "dyn.call" && d.operands.iter().take(2).any(|u| u.value == h) {
                            return false;
                        }
                        // `@loans(end, since = m)`: a loan made before the mark is not the call's to end
                        if !since.is_empty() && !self.made_after(h, &since) {
                            return false;
                        }
                        // made from the value that is accessed: it is a reborrow, and the value waits for it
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
                        // memory holds a loan only once a view was put in it
                        if self.stored_only.contains(&h)
                            && !self.holding_at.get(&op).and_then(|held| held.get(&h)).is_some_and(|held| {
                                held.iter().any(|l| clashing.iter().any(|c| c.root == l.root && c.path == l.path))
                            })
                        {
                            return false;
                        }
                        // an operand of the call is looked at by the call itself; unless it holds a region the call
                        // lets the callee change, and is used after: its views are not what they were
                        let invalidated =
                            is_call && live.contains(&h) && self.region_changed_for(op, h);
                        // an operand that holds a loan of what the call also uses is a conflict like any other, unless the
                        // callee says that the one holds views of the other
                        let known = is_call && self.declared_between(op, h, acc.index);
                        if h == acc.value || (known && !invalidated) {
                            return false;
                        }
                        // taken from what it is used through: not another party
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
                let loc = PassLoc::Operand {
                    op,
                    index: acc.index,
                };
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
                // a view made by an op is shown where that op is (`a.asSlice()`), not where its variable was declared
                let made_here = matches!(module.value(holder).def, crate::parser::ir::value::ValueDef::OpResult { .. });
                // a view that is the join of two paths (`v = b.asSlice()` in one branch) has no place of its own: it is shown
                // where the value it was given was made
                let holder_at = merged_from(module, holder).unwrap_or(holder);
                let made_here = made_here || holder_at != holder;
                let holder = holder_at;
                // a local variable that holds a view is a slot: it has no place of its own, so it is shown where a view was
                // first stored in it (`v := a.asSlice()`)
                let stored_at = match origin.get(&holder) {
                    Some((_, rep::Origin::Alloca { func })) => stored_into(module, *func, holder),
                    _ => None,
                };
                match origin.get(&holder).filter(|_| !made_here || stored_at.is_some()) {
                    Some((l, why)) => r.labels.push((
                        rep::Role::Origin {
                            value: holder,
                            origin: why.clone(),
                        },
                        // where it was stored, else where the first value holding the loan was made (the header is the last resort)
                        stored_at
                            .or_else(|| self.loan_began(&first_loan, op).map(PassLoc::Op))
                            .or_else(|| self.made_at(holder, op).map(PassLoc::Op))
                            .unwrap_or(*l),
                    )),
                    None => r.labels.push((
                        rep::Role::Origin {
                            value: holder,
                            origin: rep::Origin::Holds,
                        },
                        // where the loan began: the first op that made a value that holds it (`arena.asDyn(..)`)
                        self.loan_began(&first_loan, op).or_else(|| self.made_at(holder, op)).map_or(PassLoc::Value(holder), PassLoc::Op),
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
                // a holder kept in a slot is used through the slot: the next op after the access that reads it
                let after = after.or_else(|| {
                    let func = enclosing_func(module, op)?;
                    let all = crate::parser::ir::walk::ops_under(module, func);
                    let mut slots: Vec<ValueId> = all
                        .iter()
                        .filter(|&&o| matches!(module.get_string(module.op(o).name), "llvm.store" | "memref.store"))
                        .filter(|&&o| module.op(o).operands.first().is_some_and(|u| u.value == holder))
                        .filter_map(|&o| module.op(o).operands.get(1).map(|p| place_with(&AHashMap::new(), module, c.ctx, p.value).0))
                        .collect();
                    // (the holder may be the slot itself)
                    slots.push(holder);
                    // (the ops after the access in the function's order, which goes on into the blocks that follow)
                    let from = all.iter().position(|&o| o == op).map_or(0, |i| i + 1);
                    all[from..].iter().find_map(|&o| {
                        module.op(o).operands.iter().position(|u| slots.contains(&place_with(&AHashMap::new(), module, c.ctx, u.value).0)).map(|index| PassLoc::Operand { op: o, index })
                    })
                });
                // in a loop the use that keeps the loan alive can be above the access, reached on the next round
                let after = after.or_else(|| {
                    let func = enclosing_func(module, op)?;
                    crate::parser::ir::walk::ops_under(module, func).into_iter().find_map(|o| {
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
                // one report for an access site: `a[0] = 1` is an access of `a` and of `a[0]`, and says it once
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
}

/// The value a block argument is given on the way in, when one of the branches to its block passes an op result: where
/// a diagnostic can point, since the argument itself has no place in the source.
fn merged_from(module: &Module, v: ValueId) -> Option<ValueId> {
    let crate::parser::ir::value::ValueDef::BlockArg { block, index } = module.value(v).def else {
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
            matches!(module.value(given).def, crate::parser::ir::value::ValueDef::OpResult { .. }).then_some(given)
        })
    })
}

/// Where the first view was stored into the slot `slot` of `func`.
fn stored_into(module: &Module, func: OpId, slot: ValueId) -> Option<PassLoc> {
    crate::parser::ir::walk::ops_under(module, func).into_iter().find_map(|op| {
        let d = module.op(op);
        (matches!(module.get_string(d.name), "memref.store" | "llvm.store") && d.operands.get(1).is_some_and(|u| u.value == slot))
            .then_some(PassLoc::Operand { op, index: 0 })
    })
}

/// The `func.func` an op is in.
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

impl LoanScan<'_, '_> {
    /// The ops that made `mark`: the calls that produced it, through the loads, field reads and casts it went through, and the writers of
    /// the slot it was kept in. Empty when that cannot be found, which makes every loan count as made after it (the call ends them all).
    fn mark_ops(&self, mark: ValueId, depth: usize) -> Vec<OpId> {
        use crate::parser::ir::value::ValueDef;
        let module = self.c.module;
        if depth > 6 {
            return Vec::new();
        }
        let ValueDef::OpResult { op, .. } = module.value(mark).def else {
            return Vec::new();
        };
        match module.get_string(module.op(op).name) {
            "func.call" | "dyn.call" => vec![op],
            "memref.load" | "llvm.load" => {
                // a value read from a slot: whatever wrote the slot made it
                let root = place_with(self.loans, module, self.c.ctx, module.op(op).operands[0].value).0;
                let mut found = Vec::new();
                for f in ops_under_function(module, op) {
                    if f == op {
                        continue;
                    }
                    let writes = self
                        .c
                        .accesses(f, self.kinds, self.loans)
                        .iter()
                        .any(|a| a.exclusive && a.place.0 == root);
                    if writes {
                        found.push(f);
                    }
                }
                found
            }
            "struct.extract" | "struct.insert" | "memref.cast" | "memref.subview" | "arith.bitcast" | "llvm.bitcast" => module
                .op(op)
                .operands
                .first()
                .map(|u| self.mark_ops(u.value, depth + 1))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// The first op, in the function's order, that made a value holding `loan`: where the borrow began.
    fn loan_began(&self, loan: &Loan, within: OpId) -> Option<OpId> {
        let module = self.c.module;
        // (ops the compiler made for the function as a whole, such as reading the context, carry the function's own place)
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

    /// The op where `holder` came to hold its loan: the op that made it, or for a slot that keeps a view, the first op that finds it held.
    fn made_at(&self, holder: ValueId, within: OpId) -> Option<OpId> {
        use crate::parser::ir::value::ValueDef;
        let module = self.c.module;
        if self.stored_only.contains(&holder) {
            return ops_under_function(module, within)
                .into_iter()
                .find(|o| self.holding_at.get(o).and_then(|held| held.get(&holder)).is_some_and(|l| !l.is_empty()));
        }
        match module.value(holder).def {
            ValueDef::OpResult { op, .. } => Some(op),
            _ => None,
        }
    }

    /// Whether the loan held by `holder` was made at an op reachable from one of `marks`: it may have been made after the mark.
    fn made_after(&self, holder: ValueId, marks: &[OpId]) -> bool {
        use crate::parser::ir::value::ValueDef;
        let module = self.c.module;
        // a slot that keeps a view (`h := arena.handle()`) is not where the loan was made: it was made at the first op the slot holds it
        if self.stored_only.contains(&holder) {
            let Some(&mark) = marks.first() else { return true };
            let first = ops_under_function(module, mark)
                .into_iter()
                .find(|o| self.holding_at.get(o).and_then(|held| held.get(&holder)).is_some_and(|l| !l.is_empty()));
            return first.is_some_and(|made| marks.iter().any(|&m| m != made && op_reaches(module, m, made)));
        }
        let ValueDef::OpResult { op: made, .. } = module.value(holder).def else {
            // a parameter or a block argument: it came in before any mark of this function
            return false;
        };
        marks.iter().any(|&m| m != made && op_reaches(module, m, made))
    }
}

/// The ops of the function that holds `op`.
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
            return crate::parser::ir::walk::ops_under(module, owner);
        }
        cur = owner;
    }
}

/// Whether `to` can run after `from`: later in the same block, or in a block that control flow can reach from it (round a loop too).
fn op_reaches(module: &Module, from: OpId, to: OpId) -> bool {
    let (fb, tb) = (module.op(from).parent, module.op(to).parent);
    if fb == tb {
        // in order within the block, else only by going round a loop
        let mut seen_from = false;
        for o in module.block_ops(fb) {
            if o == from {
                seen_from = true;
            } else if o == to {
                if seen_from {
                    return true;
                }
                break;
            }
        }
    }
    // control flow out of `from`'s block reaches `to`'s block
    let mut work: Vec<BlockId> = successors(module, fb);
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        if b == tb {
            return true;
        }
        work.extend(successors(module, b));
    }
    false
}

fn successors(module: &Module, block: BlockId) -> Vec<BlockId> {
    module
        .block_ops(block)
        .flat_map(|o| module.op(o).successors.iter().map(|s| s.block).collect::<Vec<_>>())
        .collect()
}
