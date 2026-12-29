use super::*;

/// One side of [`reaches_alike`]: a value put into a call or an aggregate.
#[derive(Clone, Copy)]
struct Argument {
    value: ValueId,
    /// Whether it is written itself (it is passed `inout` or `out`).
    writes: bool,
    /// How many bytes it is taken to point at, where the callee says.
    size: Option<i64>,
}

impl Argument {
    fn written(value: ValueId) -> Self {
        Argument { value, writes: true, size: None }
    }
}

/// Where a value was written: the order the holders of a loan are looked at in.
pub(in crate::parser::passes) fn module_value_order(
    module: &Module,
    v: ValueId,
) -> (crate::parser::ir::loc::TokenSpanIndex, u32) {
    // many values are at one place in the source: left tied, a hash map's order would choose between them
    (module.value(v).name_span, dark_lang_adt::arena::ArenaKey::index(v))
}

/// A use of memory: through which operand, of which part of which root.
pub(in crate::parser::passes) struct Access {
    pub(in crate::parser::passes) value: ValueId,
    pub(in crate::parser::passes) index: usize,
    pub(in crate::parser::passes) place: (ValueId, Path),
    pub(in crate::parser::passes) exclusive: bool,
    /// Whether this access ends the place (drop, move, free, region end, reset).
    pub(in crate::parser::passes) ends: bool,
    pub(in crate::parser::passes) what: &'static str,
}

/// What running the blocks of a region found.
pub(super) struct CfgRun {
    /// The blocks something reached.
    pub(super) reached: AHashSet<BlockId>,
    /// The blocks that end the region (no successor), with the state there.
    pub(super) exits: Vec<(BlockId, State)>,
}

/// Whether an op ends a region by handing control and values to the op that owns it.
pub(in crate::parser::passes) fn is_region_exit(name: &str) -> bool {
    matches!(
        name,
        "scf.yield"
            | "affine.yield"
            | "target.yield"
            | "scf.condition"
            | "scf.reduce"
            | "scf.forall.in_parallel"
            | "memref.atomic_yield"
    )
}

/// The loans each memory holds before each op (copy-on-write shared with `State::holding`).
pub(in crate::parser::passes) type HoldingAt =
    AHashMap<OpId, std::rc::Rc<AHashMap<ValueId, Vec<Loan>>>>;

pub(super) struct Env<'a, 'b> {
    pub(super) checks: &'b Checks<'a>,
    /// For each op that is run, what each memory may already hold of stored views before it (the last pass wins).
    pub(super) holding_at: std::cell::RefCell<HoldingAt>,
    /// The function's own parameters.
    pub(super) params: &'b [ValueId],
    pub(super) kinds: &'b AHashMap<ValueId, Kind>,
    pub(super) leaves: &'b AHashMap<ValueId, Leaves>,
    pub(super) loans: &'b AHashMap<ValueId, Loans>,
    pub(super) origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    pub(super) sig: &'b Sig,
}

impl Env<'_, '_> {
    /// `r` with the place where `v` started.
    pub(super) fn with_origin(&self, v: ValueId, mut r: rep::Report) -> rep::Report {
        if let Some((at, origin)) = self.origin.get(&v) {
            r.labels.push((
                rep::Role::Origin {
                    value: v,
                    origin: origin.clone(),
                },
                *at,
            ));
        }
        r
    }

    /// What `op` does to the state; what it does wrong goes to `out`.
    pub(super) fn step(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        if !st.holding.is_empty() {
            self.holding_at
                .borrow_mut()
                .insert(op, std::rc::Rc::clone(&st.holding));
        } else if !self.holding_at.borrow().is_empty() {
            self.holding_at.borrow_mut().remove(&op);
        }
        let module = c.module;
        let data = module.op(op);
        let operands: smallvec::SmallVec<[ValueId; 4]> =
            data.operands.iter().map(|u| u.value).collect();
        let name = module.get_string(data.name);

        if matches!(
            name,
            "scf.for"
                | "affine.for"
                | "scf.while"
                | "target.if"
                | "scf.execute_region"
                | "scf.index_switch"
                | "scf.parallel"
                | "scf.forall"
                | "memref.generic_atomic_rmw"
        ) {
            self.region_op(op, st, out);
            for &(r, _) in &data.results {
                if self.kinds.get(&r) == Some(&Kind::Owned) {
                    st.live.insert(r);
                }
            }
            return;
        }

        let mut roles: smallvec::SmallVec<[Role; 4]> =
            smallvec::smallvec![Role::Touch; operands.len()];
        let set = |roles: &mut smallvec::SmallVec<[Role; 4]>, i: usize, r: Role| {
            if let Some(slot) = roles.get_mut(i) {
                *slot = r;
            }
        };
        match name {
            "func.call" => {
                let sig = c.sig_of(op);
                let mut exclusive: Vec<(usize, ValueId)> = Vec::new();
                for (i, &v) in operands.iter().enumerate() {
                    // a struct whose fields have modes of their own is looked at field by field below
                    if sig
                        .and_then(|s| s.param_paths.get(i))
                        .is_some_and(|p| !p.is_empty())
                    {
                        roles[i] = Role::Touch;
                        continue;
                    }
                    let role = match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => {
                            exclusive.push((i, v));
                            Role::Consume
                        }
                        Some(Mode::Mut) => {
                            exclusive.push((i, v));
                            Role::Update
                        }
                        Some(Mode::Out) => {
                            exclusive.push((i, v));
                            Role::Write
                        }
                        // the slot `rls` added for the callee's result: written, though it is no argument lent for the call
                        None if sig.is_some_and(|s| s.result_slot.get(i) == Some(&true)) => Role::Write,
                        Some(Mode::Borrow) | None => Role::Read,
                        Some(Mode::Alias) => Role::Touch,
                    };
                    roles[i] = role;
                }
                // two arguments that are the same memory, one of them exclusive: the other cannot be
                // reached through the exclusive one. Views of different fields of a struct are not.
                if !exclusive.is_empty() && operands.len() > 1 && !c.is_unchecked(op) {
                    let callee = c.callee_op(op);
                    let is_alias = |i: usize| {
                        sig.and_then(|s| s.params.get(i).copied().flatten()) == Some(Mode::Alias)
                    };
                    // the context a call is passed is not an argument of the program's: a container that holds a loan of the memory the
                    // context lives in is not passed twice for being passed the context too
                    let context_operand = c.context_operand(op);
                    for i in 1..operands.len() {
                        for first in 0..i {
                            if is_alias(i) || is_alias(first) || context_operand == Some(i) || context_operand == Some(first) {
                                continue;
                            }
                            let exclusive_pair = exclusive.iter().any(|(k, _)| *k == i || *k == first);
                            if !exclusive_pair {
                                continue;
                            }
                            // the callee says the one holds views of the other: it knows
                            let declared = sig.is_some_and(|s| {
                                let holds = |a: usize, b: usize| {
                                    s.param_region
                                        .get(b)
                                        .cloned()
                                        .flatten()
                                        .is_some_and(|r| s.holds_any(a).contains(&r))
                                };
                                holds(i, first) || holds(first, i)
                            });
                            // or its author wrote `@contract(may_overlap(a, b))`: the body handles the overlap
                            let declared = declared
                                || sig.is_some_and(|s| {
                                    s.may_overlap.iter().any(|&(a, b)| (a, b) == (i, first) || (a, b) == (first, i))
                                });
                            // or it keeps one in the other, as its body shows
                            let declared = declared
                                || callee.is_some_and(|f| {
                                    let kept = c.kept(f);
                                    kept.iter().any(|&(a, b, view)| view && ((a, b) == (i, first) || (a, b) == (first, i)))
                                });
                            // memory the context's allocator gave that one argument only holds is not reached by the other
                            let shared = context_operand
                                .and_then(|k| operands.get(k))
                                .map(|&v| place_with(self.loans, c.module, c.ctx, v).0);
                            let argument = |k: usize| Argument {
                                value: operands[k],
                                writes: exclusive.iter().any(|(e, _)| *e == k),
                                size: c.call_param_dereferenceable(op, k),
                            };
                            if !declared && self.reaches_alike(argument(first), argument(i), shared) {
                                let mut r = report(
                                    rep::Kind::AliasInCall {
                                        value: operands[i],
                                        callee,
                                    },
                                    PassLoc::Operand { op, index: i },
                                );
                                r.labels.push((
                                    rep::Role::FirstUse {
                                        value: operands[first],
                                    },
                                    PassLoc::Operand { op, index: first },
                                ));
                                out.push(r);
                                break;
                            }
                        }
                    }
                }
            }
            "memref.dealloc" => set(&mut roles, 0, Role::Free),
            "bufferization.dealloc" => {
                // Operands are `(memrefs..., conds: i1..., retained...)`.
                // A non-retained memref whose condition is not statically `false` is freed by this op.
                let m = operands
                    .iter()
                    .take_while(|&&v| {
                        matches!(
                            c.ctx.get_type(module.value(v).ty.base()),
                            Some(Type::Memref { .. } | Type::Unranked { memref: true, .. })
                        )
                    })
                    .count();
                if m > 0 && operands.len() >= 2 * m {
                    let retained = operands.get(2 * m..).unwrap_or(&[]);
                    for i in 0..m {
                        let cond = operands.get(m + i).copied();
                        let statically_false = cond.is_some_and(|cv| {
                            if let crate::parser::ir::value::ValueDef::OpResult { op: cop, .. } =
                                module.value(cv).def
                                && module.get_string(module.op(cop).name) == "arith.constant"
                            {
                                matches!(
                                    Matchers::new(module, c.ctx).attr(cop, "value"),
                                    Some(AttrValue::Bool(false, _))
                                )
                            } else {
                                false
                            }
                        });
                        if !statically_false && !retained.contains(&operands[i]) {
                            set(&mut roles, i, Role::Free);
                        }
                    }
                }
            }
            // its lifetime is given up: a consume, like a free
            "memref.leak" => set(&mut roles, 0, Role::Consume),
            "memref.cast" => set(
                &mut roles,
                0,
                if self
                    .kinds
                    .get(operands.first().unwrap_or(&ValueId::INVALID))
                    == Some(&Kind::Owned)
                {
                    Role::Consume
                } else {
                    Role::Touch
                },
            ),
            "memref.load" | "vector.load" | "vector.transfer_read" | "llvm.load" => {
                set(&mut roles, 0, Role::Read)
            }
            "vector.store" | "vector.transfer_write" => set(&mut roles, 1, Role::Write),
            "memref.atomic_rmw" => set(&mut roles, 1, Role::Update),
            "memref.generic_atomic_rmw" => set(&mut roles, 0, Role::Update),
            // the source is read, the destination and the tag written; the indices of each come after it
            "memref.dma_start" => {
                let rank = |i: usize| match c.ctx.get_type(module.value(operands[i]).ty.base()) {
                    Some(Type::Memref { dims, .. }) => dims.len(),
                    _ => 0,
                };
                if !operands.is_empty() {
                    set(&mut roles, 0, Role::Read);
                    let dst = 1 + rank(0);
                    if dst < operands.len() {
                        set(&mut roles, dst, Role::Write);
                        let tag = dst + 2 + rank(dst);
                        if tag < operands.len() {
                            set(&mut roles, tag, Role::Write);
                        }
                    }
                }
            }
            // the old buffer goes: a consume, like a free
            "memref.realloc" => set(&mut roles, 0, Role::Consume),
            "memref.store" => {
                // an owned buffer moves in; a view of memory that is lent, or is static, stays a view, held by the memory
                let view = operands.first().is_some_and(|v| {
                    matches!(self.kinds.get(v), Some(Kind::Alias | Kind::Borrowed | Kind::Exclusive))
                });
                set(
                    &mut roles,
                    0,
                    if view { Role::Touch } else { Role::Consume },
                );
                set(&mut roles, 1, Role::Write);
            }
            "memref.copy" => {
                set(&mut roles, 0, Role::Read);
                set(&mut roles, 1, Role::Write);
            }
            "llvm.store" => {
                // Storing an owned/stack buffer moves/escapes it (`Consume`), while storing a
                // non-owning view (`Alias` from `memref.from_ptr`/`get_global`, `Borrowed`, `Exclusive`)
                // into a struct field or slot keeps it a view (`Touch`), matching `struct.make`/`memref.store`.
                let view = operands.first().is_some_and(|v| {
                    matches!(
                        self.kinds.get(v),
                        Some(Kind::Alias | Kind::Borrowed | Kind::Exclusive)
                    )
                });
                set(
                    &mut roles,
                    0,
                    if view { Role::Touch } else { Role::Consume },
                );
                set(&mut roles, 1, Role::Write);
            }
            "llvm.intr.memcpy" | "llvm.intr.memmove" => {
                set(&mut roles, 0, Role::Write);
                set(&mut roles, 1, Role::Read);
            }
            "llvm.intr.memset" => {
                set(&mut roles, 0, Role::Write);
            }
            // what a region yields leaves it: the value that receives it owns it
            "scf.yield"
            | "affine.yield"
            | "target.yield"
            | "scf.reduce"
            | "scf.forall.in_parallel"
            | "memref.atomic_yield" => roles.iter_mut().for_each(|r| *r = Role::Pass),
            "scf.condition" => roles.iter_mut().skip(1).for_each(|r| *r = Role::Pass),
            // an owned value is moved into the aggregate unless the op lends it
            "struct.make" | "struct.insert" => {
                for (i, &v) in operands.iter().enumerate() {
                    if name == "struct.insert" && i == 1 {
                        continue;
                    }
                    let Some(field) = c.stored_field(op, i) else {
                        continue;
                    };
                    let owned = self.kinds.get(&v) == Some(&Kind::Owned);
                    roles[i] = match c.store_mode(op, &field) {
                        Some(Mode::Borrow) => Role::Read,
                        Some(Mode::Mut) => Role::Update,
                        Some(Mode::Own) => Role::Consume,
                        _ if owned => Role::Consume,
                        _ => Role::Touch,
                    };
                }
            }
            "struct.unpack" => {
                let owned = operands
                    .first()
                    .is_some_and(|v| self.kinds.get(v) == Some(&Kind::Owned));
                let takes = c.unpack_mode(op) == Mode::Own;
                set(
                    &mut roles,
                    0,
                    if owned && takes {
                        Role::Consume
                    } else if takes {
                        Role::Touch
                    } else {
                        Role::Read
                    },
                );
            }
            "func.return" => {
                for (i, _) in operands.iter().enumerate() {
                    let own = self.sig.results.get(i).copied().flatten() == Some(Mode::Own);
                    let by_field = self.sig.result_paths.get(i).is_some_and(|p| !p.is_empty());
                    roles[i] = if by_field {
                        Role::Escape
                    } else if own {
                        Role::Consume
                    } else {
                        Role::Escape
                    };
                }
            }
            _ => {}
        }
        // one buffer put in twice, with a way to change it among them: the struct would hold two ways in
        if matches!(name, "struct.make" | "struct.insert") && !c.is_unchecked(op) {
            let changes = |k: usize| {
                if matches!(roles[k], Role::Update | Role::Consume | Role::Write) {
                    return true;
                }
                if roles[k] == Role::Read {
                    return false;
                }
                let v = operands[k];
                if matches!(
                    self.kinds.get(&v),
                    Some(Kind::Exclusive | Kind::Owned | Kind::Out)
                ) {
                    return true;
                }
                self.leaves.get(&v).is_some_and(|ls| {
                    ls.iter()
                        .any(|(_, kind)| matches!(kind, Kind::Exclusive | Kind::Owned | Kind::Out))
                })
            };
            if name == "struct.make" {
                'pairs: for i in 1..operands.len() {
                    for first in 0..i {
                        if (changes(i) || changes(first))
                            && (places_overlap(module, c.ctx, operands[first], operands[i])
                                || self.reaches_alike(Argument::written(operands[first]), Argument::written(operands[i]), None))
                        {
                            let mut r = report(
                                rep::Kind::AliasInAggregate {
                                    value: operands[i],
                                    op: name.to_owned(),
                                },
                                PassLoc::Operand { op, index: i },
                            );
                            r.labels.push((
                                rep::Role::FirstUse {
                                    value: operands[first],
                                },
                                PassLoc::Operand { op, index: first },
                            ));
                            out.push(r);
                            break 'pairs;
                        }
                    }
                }
            } else if let (Some(&val), Some(&agg)) = (operands.first(), operands.get(1)) {
                let field = c.field_attr(op);
                let val_mut = changes(0);
                let val_reach = self.reach(val);
                let conflict_other = self.loans.get(&agg).into_iter().flatten().any(|(leaf, l)| {
                    if field.as_deref().is_some_and(|f| is_under(leaf, f)) {
                        return false;
                    }
                    if st.taken.contains_key(&(agg, leaf.clone())) {
                        return false;
                    }
                    let other_mut = l.exclusive
                        || self
                            .leaves
                            .get(&agg)
                            .and_then(|ls| ls.iter().find(|(p, _)| p == leaf))
                            .is_some_and(|(_, k)| {
                                matches!(k, Kind::Exclusive | Kind::Owned | Kind::Out)
                            });
                    (val_mut || other_mut)
                        && val_reach
                            .iter()
                            .any(|(r, p)| *r == l.root && paths_overlap(p, &l.path))
                });
                if conflict_other {
                    let mut r = report(
                        rep::Kind::AliasInAggregate {
                            value: val,
                            op: name.to_owned(),
                        },
                        PassLoc::Operand { op, index: 0 },
                    );
                    r.labels.push((
                        rep::Role::FirstUse { value: agg },
                        PassLoc::Operand { op, index: 1 },
                    ));
                    out.push(r);
                }
            }
        }
        for (i, (&v, &role)) in operands.iter().zip(&roles).enumerate() {
            self.apply(op, Some(i), v, role, st, out);
        }
        // a branch passes a value on: it is consumed
        for s in &data.successors {
            for a in &s.args {
                self.apply(op, None, a.value, Role::Pass, st, out);
            }
        }
        match name {
            "struct.extract" if !c.is_unchecked(op) => self.extract_effects(op, st, out),
            "struct.insert" if !c.is_unchecked(op) => self.insert_effects(op, st, out),
            "memref.store" if !c.is_unchecked(op) => self.store_effects(op, st, out),
            "memref.load" if !c.is_unchecked(op) => self.load_effects(op, st, out),
            "llvm.store" if !c.is_unchecked(op) => self.view_effects(op, st, out),
            "func.call" if !c.is_unchecked(op) => {
                self.view_effects(op, st, out);
                self.call_effects(op, st);
                self.call_paths(op, st, out);
                self.call_regions(op, st, out);
            }
            "memref.copy" if !c.is_unchecked(op) => {
                self.view_effects(op, st, out);
                self.call_effects(op, st);
                self.call_paths(op, st, out);
            }
            "func.return" if !c.is_unchecked(op) => self.return_paths(op, st, out),
            _ => {}
        }
        for &(r, _) in &data.results {
            if self.kinds.get(&r) == Some(&Kind::Owned) {
                if c.leaks && st.live.contains(&r) {
                    out.push(self.with_origin(
                        r,
                        report(rep::Kind::OwnershipLeak { value: r }, PassLoc::Op(op)),
                    ));
                }
                st.moved.remove(&r);
                if name != "struct.insert" {
                    st.taken.retain(|k, _| k.0 != r);
                }
                st.live.insert(r);
            }
            // memory that can hold buffers is allocated holding none; re-executing an allocation
            // on a CFG back-edge while one of its slots still owns a buffer leaks that buffer
            if matches!(name, "memref.alloc" | "memref.alloca") {
                if c.leaks && !st.opaque.contains(&r) {
                    let mut full: Vec<String> = st
                        .slots
                        .keys()
                        .filter(|k| k.0 == r)
                        .map(|k| k.1.clone())
                        .collect();
                    full.sort();
                    for key in full {
                        let kind = rep::Kind::SlotStillOwns {
                            value: r,
                            place: place_text(&key),
                            how: "allocated again",
                        };
                        out.push(self.with_origin(r, report(kind, PassLoc::Op(op))));
                    }
                }
                st.slots.retain(|k, _| k.0 != r);
                st.maybe_empty.retain(|k| k.0 != r);
                st.viewed.retain(|k| k.0 != r);
                st.opaque.remove(&r);
                if let Some((root, keys)) = c.container_keys(r) {
                    for key in keys {
                        st.maybe_empty.insert((root, key));
                    }
                }
            }
        }
        if name == "struct.insert" {
            // a field that was taken out and is put back: only what is still in the struct counts
            for &(r, _) in &data.results {
                self.settle(r, st);
            }
        }
        if name == "func.return" {
            let mut uninit: Vec<ValueId> = st.uninit.iter().copied().collect();
            uninit.sort_by_key(|v| c.module.value(*v).name_span);
            for v in uninit {
                out.push(self.with_origin(
                    v,
                    report(rep::Kind::OutNotInitialized { value: v }, PassLoc::Op(op)),
                ));
            }
            if c.leaks {
                // memory on this frame goes with it, and so does what it owns
                let mut stacked: Vec<(ValueId, String)> = st
                    .slots
                    .keys()
                    .filter(|k| {
                        !st.opaque.contains(&k.0) && self.kinds.get(&k.0) == Some(&Kind::Stack)
                    })
                    .cloned()
                    .collect();
                stacked.sort_by(|a, b| {
                    c.module
                        .value(a.0)
                        .name_span
                        .cmp(&c.module.value(b.0).name_span)
                        .then(a.1.cmp(&b.1))
                });
                for (root, key) in stacked {
                    let kind = rep::Kind::SlotStillOwns {
                        value: root,
                        place: place_text(&key),
                        how: "gone with its frame",
                    };
                    out.push(self.with_origin(root, report(kind, PassLoc::Op(op))));
                }
                let mut live: Vec<ValueId> = st.live.iter().copied().collect();
                live.sort_by_key(|v| c.module.value(*v).name_span);
                for v in live {
                    out.push(self.with_origin(
                        v,
                        report(rep::Kind::OwnershipLeak { value: v }, PassLoc::Op(op)),
                    ));
                }
            }
        }
    }

    /// The values defined in a region: its block arguments and the results of every op in it.
    pub(super) fn defs_in(&self, region: RegionId) -> AHashSet<ValueId> {
        let module = self.checks.module;
        let mut found = AHashSet::new();
        let mut work = vec![region];
        while let Some(r) = work.pop() {
            for &b in module.region(r).blocks.iter() {
                found.extend(module.block(b).args.iter().copied());
                for op in module.block_ops(b) {
                    let d = module.op(op);
                    found.extend(d.results.iter().map(|(v, _)| *v));
                    work.extend(d.regions.iter().copied());
                }
            }
        }
        found
    }

    /// `st` without what was defined in a region: those values are gone when it ends or starts again.
    pub(super) fn forget(&self, st: &mut State, inner: &AHashSet<ValueId>) {
        st.moved.retain(|v, _| !inner.contains(v));
        st.live.retain(|v| !inner.contains(v));
        st.uninit.retain(|v| !inner.contains(v));
        st.taken.retain(|k, _| !inner.contains(&k.0));
        st.slots.retain(|k, _| !inner.contains(&k.0));
        st.maybe_empty.retain(|k| !inner.contains(&k.0));
        st.viewed.retain(|k| !inner.contains(&k.0));
        if !st.holding.is_empty() {
            std::rc::Rc::make_mut(&mut st.holding).retain(|v, _| !inner.contains(v));
        }
        st.field_holding.retain(|(v, _), _| !inner.contains(v));
        st.opaque.retain(|v| !inner.contains(v));
    }

    /// The state at the start of a pass through a region: its own values are new, and the arguments it
    /// is given own what they were given.
    pub(super) fn fresh(&self, st: &mut State, inner: &AHashSet<ValueId>, args: &[ValueId]) {
        self.forget(st, inner);
        for a in args {
            if self.kinds.get(a) == Some(&Kind::Owned) {
                st.live.insert(*a);
            }
        }
    }

    /// What a region owned and did not yield, move or free is leaked when it ends.
    pub(super) fn leak_inner(
        &self,
        b: BlockId,
        inner: &AHashSet<ValueId>,
        st: &State,
        out: &mut Vec<rep::Report>,
    ) {
        let c = self.checks;
        if !c.leaks {
            return;
        }
        let tail = c.module.block_tail(b);
        let mut stacked: Vec<(ValueId, String)> = st
            .slots
            .keys()
            .filter(|k| {
                !st.opaque.contains(&k.0)
                    && inner.contains(&k.0)
                    && self.kinds.get(&k.0) == Some(&Kind::Stack)
            })
            .cloned()
            .collect();
        stacked.sort_by(|a, b| {
            c.module
                .value(a.0)
                .name_span
                .cmp(&c.module.value(b.0).name_span)
                .then(a.1.cmp(&b.1))
        });
        for (root, key) in stacked {
            let kind = rep::Kind::SlotStillOwns {
                value: root,
                place: place_text(&key),
                how: "gone with its frame",
            };
            out.push(self.with_origin(root, report(kind, PassLoc::Op(tail))));
        }
        let mut live: Vec<ValueId> = st
            .live
            .iter()
            .copied()
            .filter(|v| inner.contains(v))
            .collect();
        live.sort_by_key(|v| c.module.value(*v).name_span);
        for v in live {
            out.push(self.with_origin(
                v,
                report(rep::Kind::OwnershipLeak { value: v }, PassLoc::Op(tail)),
            ));
        }
    }

    /// The blocks of a region of `op`.
    pub(super) fn region_blocks(&self, op: OpId, region: usize) -> Vec<BlockId> {
        let module = self.checks.module;
        module
            .op(op)
            .regions
            .get(region)
            .map(|r| module.region(*r).blocks.to_vec())
            .unwrap_or_default()
    }

    /// The blocks run from `start`: every block is followed to a fixpoint, so a branch back or round a
    /// diamond joins what its paths did. What is wrong goes to `out`, once, from the states that settled.
    pub(super) fn run_cfg(
        &self,
        blocks: &[BlockId],
        start: &State,
        out: Option<&mut Vec<rep::Report>>,
    ) -> CfgRun {
        let module = self.checks.module;
        let Some(&entry) = blocks.first() else {
            return CfgRun {
                reached: AHashSet::new(),
                exits: Vec::new(),
            };
        };
        if blocks.len() == 1 {
            let mut state = start.clone();
            let mut reached = AHashSet::with_capacity(1);
            reached.insert(entry);
            for arg in &module.block(entry).args {
                if self.kinds.get(arg) == Some(&Kind::Owned) {
                    state.live.insert(*arg);
                }
            }
            let mut sink = Vec::new();
            let out = out.unwrap_or(&mut sink);
            for op in module.block_ops(entry) {
                self.step(op, &mut state, out);
            }
            let mut exits = Vec::new();
            let tail = module.block_tail(entry);
            if tail.is_valid() && module.op(tail).successors.is_empty() {
                exits.push((entry, state));
            }
            return CfgRun { reached, exits };
        }
        let inside: AHashSet<BlockId> = blocks.iter().copied().collect();
        let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &b in blocks {
            let tail = module.block_tail(b);
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    if inside.contains(&succ.block) {
                        preds.entry(succ.block).or_default().push(b);
                    }
                }
            }
        }
        // no branch goes back: every block is reached after the blocks before it, so one pass settles
        // the states and reports, and a loop body nested in loops costs what it does once
        let position: AHashMap<BlockId, usize> =
            blocks.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let acyclic = blocks
            .iter()
            .enumerate()
            .all(|(i, b)| preds.get(b).into_iter().flatten().all(|p| position[p] < i));
        if acyclic {
            let mut outs: AHashMap<BlockId, State> = AHashMap::new();
            let mut reached: AHashSet<BlockId> = AHashSet::new();
            let mut exits = Vec::new();
            let mut sink = Vec::new();
            let out = out.unwrap_or(&mut sink);
            for &b in blocks {
                let mut state = if b == entry {
                    start.clone()
                } else {
                    State::default()
                };
                let mut here = b == entry;
                for p in preds.get(&b).into_iter().flatten() {
                    if let Some(o) = outs.get(p) {
                        state.join(o);
                        here = true;
                    }
                }
                if !here {
                    continue;
                }
                reached.insert(b);
                for arg in &module.block(b).args {
                    if self.kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                for op in module.block_ops(b) {
                    self.step(op, &mut state, out);
                }
                let tail = module.block_tail(b);
                if tail.is_valid() && module.op(tail).successors.is_empty() {
                    exits.push((b, state.clone()));
                }
                outs.insert(b, state);
            }
            return CfgRun { reached, exits };
        }
        let mut outs: AHashMap<BlockId, State> = AHashMap::new();
        let mut ins: AHashMap<BlockId, State> = AHashMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            changed = false;
            rounds += 1;
            for &b in blocks {
                let mut state = if b == entry {
                    start.clone()
                } else {
                    State::default()
                };
                let mut reached = b == entry;
                for p in preds.get(&b).into_iter().flatten() {
                    if let Some(o) = outs.get(p) {
                        state.join(o);
                        reached = true;
                    }
                }
                if !reached {
                    continue;
                }
                for arg in &module.block(b).args {
                    if self.kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                ins.insert(b, state.clone());
                let mut scratch = Vec::new();
                for op in module.block_ops(b) {
                    self.step(op, &mut state, &mut scratch);
                }
                if outs.get(&b) != Some(&state) {
                    outs.insert(b, state);
                    changed = true;
                }
            }
        }
        // report once, with the states that settled
        let reached: AHashSet<BlockId> = ins.keys().copied().collect();
        let mut exits = Vec::new();
        let mut sink = Vec::new();
        let out = out.unwrap_or(&mut sink);
        for &b in blocks {
            let Some(mut state) = ins.remove(&b) else {
                continue;
            };
            for op in module.block_ops(b) {
                self.step(op, &mut state, out);
            }
            let tail = module.block_tail(b);
            if tail.is_valid() && module.op(tail).successors.is_empty() {
                exits.push((b, state));
            }
        }
        CfgRun { reached, exits }
    }

    /// One pass through the blocks of a region, from `from` with the region's own values new: the states
    /// where a yield or a condition leaves it (a return or a trap leaves the function, not the region).
    pub(super) fn region_pass(
        &self,
        blocks: &[BlockId],
        inner: &AHashSet<ValueId>,
        from: &State,
        mut out: Option<&mut Vec<rep::Report>>,
    ) -> Vec<(BlockId, State)> {
        let module = self.checks.module;
        let Some(&entry) = blocks.first() else {
            return Vec::new();
        };
        let mut s = from.clone();
        self.fresh(&mut s, inner, &module.block(entry).args.to_vec());
        let run = self.run_cfg(blocks, &s, out.as_deref_mut());
        let mut exits = Vec::new();
        for (b, state) in run.exits {
            if !is_region_exit(module.get_string(module.op(module.block_tail(b)).name)) {
                continue;
            }
            if let Some(out) = out.as_deref_mut() {
                self.leak_inner(b, inner, &state, out);
            }
            exits.push((b, state));
        }
        exits
    }

    /// A structured op: its regions run from the state before it. A loop's body runs again and again,
    /// so what it moved the first time is moved the second; what it allocated must be gone by its end.
    pub(super) fn region_op(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let name = module.get_string(data.name);

        // bounds are read; a value a loop carries is handed to it
        let carried_from = match name {
            "scf.for" | "affine.for" | "scf.parallel" => {
                data.operands.len().saturating_sub(data.results.len())
            }
            "scf.while" => 0,
            _ => data.operands.len(),
        };
        for (i, u) in data.operands.iter().enumerate() {
            let role = if i >= carried_from {
                Role::Pass
            } else {
                Role::Touch
            };
            self.apply(op, Some(i), u.value, role, st, out);
        }
        let region_values = |i: usize| {
            data.regions
                .get(i)
                .map(|r| self.defs_in(*r))
                .unwrap_or_default()
        };
        // the states where the passes ended, joined
        let joined = |states: Vec<State>| -> Option<State> {
            let mut it = states.into_iter();
            let mut first = it.next()?;
            for s in it {
                first.join(&s);
            }
            Some(first)
        };

        match name {
            "scf.for" | "affine.for" | "scf.parallel" | "scf.forall" => {
                let blocks = self.region_blocks(op, 0);
                if blocks.is_empty() {
                    return;
                }
                let inner = region_values(0);
                let entry = st.clone();
                let mut head = entry.clone();
                // a pass from a head that does not change it is the settled pass: it reports
                let mut ends: Vec<State> = Vec::new();
                for round in 0..16 {
                    let mut found = Vec::new();
                    let mut next = head.clone();
                    ends.clear();
                    for (_, mut s) in self.region_pass(&blocks, &inner, &head, Some(&mut found)) {
                        self.forget(&mut s, &inner);
                        next.join(&s);
                        ends.push(s);
                    }
                    if next == head || round == 15 {
                        out.extend(found);
                        break;
                    }
                    head = next;
                }
                *st = entry;
                for s in &ends {
                    st.join(s);
                }
            }
            "scf.while" => {
                let (before, after) = (self.region_blocks(op, 0), self.region_blocks(op, 1));
                if before.is_empty() || after.is_empty() {
                    return;
                }
                let (ib, ia) = (region_values(0), region_values(1));
                let all: AHashSet<ValueId> = ib.union(&ia).copied().collect();
                // one pass: the condition block, then (if it goes on) the body; where it stops, and where it comes round
                let pass = |from: &State,
                            mut out: Option<&mut Vec<rep::Report>>|
                 -> (Vec<State>, Vec<State>) {
                    let mut stops = Vec::new();
                    let mut back = Vec::new();
                    for (_, cond) in self.region_pass(&before, &ib, from, out.as_deref_mut()) {
                        stops.push(cond.clone());
                        for (_, end) in self.region_pass(&after, &ia, &cond, out.as_deref_mut()) {
                            back.push(end);
                        }
                    }
                    (stops, back)
                };
                let entry = st.clone();
                let mut head = entry.clone();
                let mut stops: Vec<State> = Vec::new();
                for round in 0..16 {
                    let mut found = Vec::new();
                    let (stopped, back) = pass(&head, Some(&mut found));
                    let mut next = head.clone();
                    for mut s in back {
                        self.forget(&mut s, &all);
                        next.join(&s);
                    }
                    stops = stopped;
                    if next == head || round == 15 {
                        out.extend(found);
                        break;
                    }
                    head = next;
                }
                let stops: Vec<State> = stops
                    .into_iter()
                    .map(|mut s| {
                        self.forget(&mut s, &all);
                        s
                    })
                    .collect();
                if let Some(exit) = joined(stops) {
                    *st = exit;
                }
            }
            _ => {
                // target.if: one of the bodies runs (and none, without an else)
                let arms = Matchers::new(module, c.ctx);
                let queries = match arms.attr(op, "arms") {
                    Some(AttrValue::List(items, _)) => items.len(),
                    _ => data.regions.len(),
                };
                let entry = st.clone();
                // a region that always runs, or one of several of which one is chosen: none can be skipped
                let one_of = matches!(
                    name,
                    "scf.execute_region" | "scf.index_switch" | "memref.generic_atomic_rmw"
                );
                let mut result: Option<State> =
                    (!one_of && data.regions.len() <= queries).then(|| entry.clone());
                for i in 0..data.regions.len() {
                    let blocks = self.region_blocks(op, i);
                    let inner = region_values(i);
                    for (_, mut s) in self.region_pass(&blocks, &inner, &entry, Some(out)) {
                        self.forget(&mut s, &inner);
                        match result.as_mut() {
                            Some(r) => r.join(&s),
                            None => result = Some(s),
                        }
                    }
                }
                if let Some(r) = result {
                    *st = r;
                }
            }
        }
    }

    /// Whether the slots of the memory a slot is in are followed: it was allocated here and has not
    /// been given away, or lent to be changed.
    pub(super) fn followed(&self, slot: &Slot, st: &State) -> bool {
        slot.local
            && matches!(self.kinds.get(&slot.root), Some(Kind::Owned | Kind::Stack))
            && !st.opaque.contains(&slot.root)
    }

    /// The first time an element with an index known now is looked at, it is what an element no
    /// store has reached is: the state of the array as a whole.
    pub(super) fn materialize(&self, slot: &Slot, leaves: &[String], st: &mut State) {
        if !slot.element() || slot.dynamic() {
            return;
        }
        let (base, summary) = (slot.text(), slot.summary());
        for p in leaves {
            let (key, from) = (join(&base, p), join(&summary, p));
            let known = st.slots.contains_key(&(slot.root, key.clone()))
                || st.maybe_empty.contains(&(slot.root, key.clone()))
                || st.viewed.contains(&(slot.root, key.clone()));
            if known {
                continue;
            }
            if st.maybe_empty.contains(&(slot.root, from.clone())) {
                st.maybe_empty.insert((slot.root, key.clone()));
            }
            if let Some(m) = st.slots.get(&(slot.root, from)).cloned() {
                st.slots.insert((slot.root, key), m);
            }
        }
    }

    /// Memory that is freed, given away or leaked takes what its slots own with it: freeing it, or
    /// moving it into a local slot, aggregate, cast or branch where its slots are no longer followed,
    /// while a slot still owns a buffer leaks that buffer. Nothing is followed after.
    pub(super) fn leave_slots(
        &self,
        v: ValueId,
        how: Option<&'static str>,
        loc: PassLoc,
        st: &mut State,
        out: &mut Vec<rep::Report>,
    ) {
        let mut full: Vec<String> = st
            .slots
            .keys()
            .filter(|k| k.0 == v)
            .map(|k| k.1.clone())
            .collect();
        full.sort();
        if let Some(how) = how
            && !st.opaque.contains(&v)
        {
            for key in full {
                let kind = rep::Kind::SlotStillOwns {
                    value: v,
                    place: place_text(&key),
                    how,
                };
                out.push(self.with_origin(v, report(kind, loc)));
            }
        }
        st.slots.retain(|k, _| k.0 != v);
        st.maybe_empty.retain(|k| k.0 != v);
        st.viewed.retain(|k| k.0 != v);
        st.opaque.insert(v);
    }

    /// Memory given a view through a pointer, or by a callee, holds its loans from here. A view of what
    /// this function owns cannot stay in memory the caller gave.
    pub(super) fn view_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let is_llvm_store = c.module.get_string(c.module.op(op).name) == "llvm.store";
        if is_llvm_store
            && let [val_u, _] = c.module.op(op).operands.as_slice()
            && st.holding.is_empty()
            && st.field_holding.is_empty()
            && !self.loans.contains_key(&val_u.value)
            && !matches!(
                self.kinds.get(&val_u.value),
                Some(Kind::Borrowed | Kind::Exclusive)
            )
        {
            return;
        }
        let matchers = Matchers::new(c.module, c.ctx);
        // Track per-field overwrites on local `llvm.alloca` slots (`w.s = v2.asSlice()` or
        // `f = { 42usize }`) so replacing one field clears only that field's old loans.
        let mut handled_local_field: Option<ValueId> = None;
        if is_llvm_store
            && let [val_u, dst_u] = c.module.op(op).operands.as_slice()
        {
            let (root, path) = place_with(&AHashMap::new(), c.module, c.ctx, dst_u.value);
            if let Some(alloca_op) = matchers
                .defining_op(root)
                .filter(|&d| c.module.get_string(c.module.op(d).name) == "llvm.alloca")
            {
                let mut key = path.join(".");
                // If `dst_u` is a GEP into a struct `llvm.alloca` (including field 0 / byte offset 0!),
                // resolve the struct field name so overwriting field 0 does not wipe sibling fields.
                if key.is_empty() && dst_u.value != root
                    && let Some(gep_op) = matchers.defining_op(dst_u.value)
                    && c.module.get_string(c.module.op(gep_op).name) == "llvm.getelementptr"
                    && let Some(AttrValue::Type(alloca_ty, _)) = matchers.attr(alloca_op, "elem_type")
                    && let Some(Type::Struct { fields, .. }) = c.ctx.get_type(alloca_ty.base())
                {
                    let idx_vals: Option<Vec<i64>> = match matchers.attr(gep_op, "rawConstantIndices") {
                        Some(AttrValue::DenseArray { values, .. } | AttrValue::List(values, _)) => values
                            .iter()
                            .map(|v| match v {
                                AttrValue::Int(id, _) => c.module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                                _ => None,
                            })
                            .collect(),
                        _ => None,
                    };
                    if let Some(idxs) = idx_vals {
                        let field_idx = if idxs.len() == 2 && idxs[0] == 0 {
                            usize::try_from(idxs[1]).ok()
                        } else if idxs.len() == 1
                            && let Some(AttrValue::Type(et, _)) = matchers.attr(gep_op, "elem_type")
                            && matches!(c.ctx.get_type(et.base()), Some(Type::Integer(8)))
                            && let Some(offs) = crate::parser::ir::layout::field_offsets(c.module, c.ctx, alloca_ty.base())
                        {
                            offs.iter().position(|&o| o == idxs[0] as u64)
                        } else {
                            None
                        };
                        if let Some(fi) = field_idx
                            && let Some(f) = fields.get(fi)
                        {
                            key = if f.name.is_valid() {
                                c.module.get_string(f.name).to_owned()
                            } else {
                                fi.to_string()
                            };
                        }
                    }
                }
                if key.is_empty() && dst_u.value == root {
                    if st.holding.contains_key(&root) {
                        std::rc::Rc::make_mut(&mut st.holding).remove(&root);
                    }
                    st.field_holding.retain(|(v, _), _| *v != root);
                    if let Some(held) = self.loans.get(&val_u.value) {
                        for (fname, l) in held {
                            let fkey = fname.trim_start_matches('@').to_owned();
                            let entry = st.field_holding.entry((root, fkey)).or_default();
                            if !entry.contains(l) {
                                entry.push(l.clone());
                            }
                        }
                    }
                } else if !key.is_empty() {
                    let prefix = format!("{key}.");
                    st.field_holding
                        .retain(|(v, f), _| *v != root || (f != &key && !f.starts_with(&prefix)));
                    let mut new_loans: Vec<Loan> = Vec::new();
                    if let Some(held) = self.loans.get(&val_u.value) {
                        for (_, l) in held {
                            if !new_loans.contains(l) {
                                new_loans.push(l.clone());
                            }
                        }
                    } else if let Some(&k @ (Kind::Borrowed | Kind::Exclusive)) =
                        self.kinds.get(&val_u.value)
                    {
                        let (lroot, lpath) = place_with(self.loans, c.module, c.ctx, val_u.value);
                        new_loans.push(Loan {
                            root: lroot,
                            path: lpath,
                            exclusive: k == Kind::Exclusive,
                            ends_only: false,
                        });
                    }
                    if !new_loans.is_empty() {
                        st.field_holding.insert((root, key), new_loans);
                    }
                    let mut merged: Vec<Loan> = Vec::new();
                    for ((v, _), ls) in &st.field_holding {
                        if *v == root {
                            for l in ls {
                                if !merged.contains(l) {
                                    merged.push(l.clone());
                                }
                            }
                        }
                    }
                    if merged.is_empty() {
                        if st.holding.contains_key(&root) {
                            std::rc::Rc::make_mut(&mut st.holding).remove(&root);
                        }
                    } else {
                        std::rc::Rc::make_mut(&mut st.holding).insert(root, merged);
                    }
                    handled_local_field = Some(root);
                }
            }
        }
        for (memory, brought) in c.stored_views(op, self.kinds, self.loans) {
            if handled_local_field == Some(memory) {
                continue;
            }
            if self.params.contains(&memory) {
                let local = brought.iter().find(|l| {
                    matches!(self.kinds.get(&l.root), Some(Kind::Owned | Kind::Stack))
                        || matchers
                            .defining_op(l.root)
                            .is_some_and(|d| c.module.get_string(c.module.op(d).name) == "llvm.alloca")
                });
                if let Some(l) = local {
                    let value = c.module.op(op).operands[0].value;
                    let kind = rep::Kind::ViewOutlives {
                        value,
                        root: l.root,
                        container: memory,
                    };
                    out.push(self.with_origin(value, report(kind, PassLoc::Operand { op, index: 0 })));
                }
            }
            // a store over a whole local slot (`llvm.store %v, %slot`) replaces the views it held
            if c.module.op(op).operands.get(1).is_some_and(|u| u.value == memory)
                && matchers.defining_op(memory).is_some_and(|d| c.module.get_string(c.module.op(d).name) == "llvm.alloca")
                && st.holding.contains_key(&memory)
            {
                std::rc::Rc::make_mut(&mut st.holding).remove(&memory);
            }
            if !brought.is_empty() {
                let mine = std::rc::Rc::make_mut(&mut st.holding).entry(memory).or_default();
                for l in brought {
                    if !mine.contains(&l) {
                        mine.push(l);
                    }
                }
            }
        }
    }

    /// `memref.store %b, %slot[]`: an owned buffer moves into the slot, and one the slot already owns is
    /// lost. A view stored in memory that outlives this function must not be of what this function owns.
    pub(super) fn store_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let (Some(&v), Some(&container)) = (operands.first(), operands.get(1)) else {
            return;
        };
        let Some(slot) = c.slot_of(container, &operands[2..]) else {
            return;
        };
        // from here the memory holds the loans of what it was given, if that was a view
        let brought: Vec<Loan> = match self.loans.get(&v) {
            Some(held) => held.iter().map(|(_, l)| l.clone()).collect(),
            None => match self.kinds.get(&v) {
                Some(&k @ (Kind::Borrowed | Kind::Exclusive)) => {
                    let (root, path) = place_with(self.loans, c.module, c.ctx, v);
                    vec![Loan {
                        root,
                        path,
                        exclusive: k == Kind::Exclusive,
                        ends_only: false,
                    }]
                }
                _ => Vec::new(),
            },
        };
        {
            // a store over a whole slot of this function (`v = b.asSlice()`) replaces the views it held: from here it
            // is a view of the new one only (where paths meet, both are still held)
            if slot.local && operands.len() == 2 && container == slot.root && st.holding.contains_key(&slot.root) {
                std::rc::Rc::make_mut(&mut st.holding).remove(&slot.root);
            }
            if !brought.is_empty() {
                let mine = std::rc::Rc::make_mut(&mut st.holding).entry(slot.root).or_default();
                for l in brought {
                    if !mine.contains(&l) {
                        mine.push(l);
                    }
                }
            }
        }
        // a view of something this function owns, in memory it does not
        if !slot.local {
            let own_root = self.loans.get(&v).into_iter().flatten().find_map(|(_, l)| {
                match self.kinds.get(&l.root) {
                    Some(Kind::Owned | Kind::Stack) => Some(l.root),
                    _ => None,
                }
            });
            if let Some(root) = own_root {
                let kind = rep::Kind::ViewOutlives {
                    value: v,
                    root,
                    container: slot.root,
                };
                out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: 0 })));
            }
        }
        // memory the caller gave, that says its views are of a region: what is stored is a view of it
        if let Some(index) = self.params.iter().position(|p| *p == slot.root) {
            let named: &[String] = self
                .sig
                .param_holds
                .get(index)
                .map_or(&[], |h| h.as_slice());
            if !named.is_empty() {
                let roots: Vec<ValueId> = self
                    .sig
                    .region_params(named)
                    .into_iter()
                    .filter_map(|j| self.params.get(j).copied())
                    .collect();
                if self
                    .loans
                    .get(&v)
                    .into_iter()
                    .flatten()
                    .any(|(_, l)| !roots.contains(&l.root))
                {
                    let kind = rep::Kind::RegionMismatch {
                        value: v,
                        regions: named.join(", "),
                    };
                    out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: 0 })));
                }
            }
        }
        if !self.followed(&slot, st) {
            return;
        }
        let leaves = c.slot_leaves(slot.elem);
        let owned: Vec<String> = match self.leaves.get(&v) {
            Some(ls) => ls
                .iter()
                .filter(|(_, k)| *k == Kind::Owned)
                .map(|(p, _)| p.clone())
                .collect(),
            None if self.kinds.get(&v) == Some(&Kind::Owned) => vec![String::new()],
            None => Vec::new(),
        };
        let stored = Moved {
            op,
            index: Some(0),
            action: rep::Action::Store("memref.store".to_owned()),
        };
        let base = slot.text();
        if slot.dynamic() {
            // some element of the array: it may be any, so no element is surely empty or surely full. If any may
            // hold a buffer, this may be the one it is stored over
            if st.slots.keys().any(|k| k.0 == slot.root) {
                let field = if base.is_empty() {
                    "slot".to_owned()
                } else {
                    base.clone()
                };
                out.push(self.with_origin(
                    slot.root,
                    report(
                        rep::Kind::OverwriteOwned {
                            value: slot.root,
                            field,
                        },
                        PassLoc::Operand { op, index: 1 },
                    ),
                ));
            }
            if owned.is_empty() {
                for p in &leaves {
                    st.viewed.insert((slot.root, join(&base, p)));
                }
            } else {
                for p in owned {
                    st.slots
                        .insert((slot.root, join(&base, &p)), stored.clone());
                }
            }
            return;
        }
        self.materialize(&slot, &leaves, st);
        let summary = slot.summary();
        if let Some(key) = leaves.iter().find_map(|p| {
            let k = join(&base, p);
            let s = join(&summary, p);
            if st.slots.contains_key(&(slot.root, k.clone()))
                || (slot.element() && st.slots.contains_key(&(slot.root, s)))
            {
                Some(k)
            } else {
                None
            }
        }) {
            let field = if key.is_empty() {
                "slot".to_owned()
            } else {
                key
            };
            out.push(self.with_origin(
                slot.root,
                report(
                    rep::Kind::OverwriteOwned {
                        value: slot.root,
                        field,
                    },
                    PassLoc::Operand { op, index: 1 },
                ),
            ));
        }
        for p in &leaves {
            let key = (slot.root, join(&base, p));
            st.slots.remove(&key);
            st.maybe_empty.remove(&key);
            st.viewed.remove(&key);
            if owned.is_empty() {
                st.viewed.insert(key);
            }
        }
        for p in owned {
            st.slots
                .insert((slot.root, join(&base, &p)), stored.clone());
        }
    }

    /// `memref.load %slot[]`: the slot has to hold a buffer on every path to here; `{own}` takes it out.
    /// Memory that is someone else's can be read, and neither changed nor emptied.
    pub(super) fn load_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let Some(&container) = operands.first() else {
            return;
        };
        let Some(slot) = c.slot_of(container, &operands[1..]) else {
            return;
        };
        let (mode, loc) = (c.load_mode(op), PassLoc::Operand { op, index: 0 });
        if let Some(&k @ (Kind::Borrowed | Kind::Exclusive)) = self.kinds.get(&slot.root) {
            if mode == Mode::Own || (mode == Mode::Mut && k == Kind::Borrowed) {
                let wrong = if mode == Mode::Own {
                    rep::Kind::ConsumeBorrowed {
                        value: slot.root,
                        mode: k.label(),
                        action: rep::Action::Take {
                            field: place_text(&slot.text()),
                        },
                    }
                } else {
                    rep::Kind::WriteThroughBorrow { value: slot.root }
                };
                out.push(self.with_origin(slot.root, report(wrong, loc)));
            }
        }
        if !self.followed(&slot, st) {
            return;
        }
        let base = slot.text();
        let keys: Vec<String> = c
            .slot_leaves(slot.elem)
            .iter()
            .map(|p| join(&base, p))
            .collect();
        if slot.dynamic() {
            // any element: if any element of the array may be empty, a runtime index may hit it
            if st.maybe_empty.iter().any(|k| k.0 == slot.root) {
                let certain = !st.slots.keys().any(|k| k.0 == slot.root)
                    && !st.viewed.iter().any(|k| k.0 == slot.root);
                let kind = rep::Kind::EmptySlot {
                    value: slot.root,
                    place: place_text(&base),
                    certain,
                };
                out.push(self.with_origin(slot.root, report(kind, loc)));
            }
            if mode == Mode::Own {
                if st.viewed.iter().any(|k| k.0 == slot.root) {
                    let wrong = rep::Kind::ConsumeBorrowed {
                        value: slot.root,
                        mode: "view",
                        action: rep::Action::Take {
                            field: place_text(&base),
                        },
                    };
                    out.push(self.with_origin(slot.root, report(wrong, loc)));
                }
                for key in keys {
                    st.maybe_empty.insert((slot.root, key));
                }
            }
            return;
        }
        self.materialize(&slot, &c.slot_leaves(slot.elem), st);
        // empty on some path to here: nothing there to load, or not on every path
        if let Some(key) = keys
            .iter()
            .find(|k| st.maybe_empty.contains(&(slot.root, (*k).clone())))
        {
            let certain = !st.slots.contains_key(&(slot.root, key.clone()));
            let kind = rep::Kind::EmptySlot {
                value: slot.root,
                place: place_text(key),
                certain,
            };
            out.push(self.with_origin(slot.root, report(kind, loc)));
        }
        // what is stored may be a view, which the memory does not own and so cannot give
        if mode == Mode::Own {
            if let Some(key) = keys
                .iter()
                .find(|k| st.viewed.contains(&(slot.root, (*k).clone())))
            {
                let wrong = rep::Kind::ConsumeBorrowed {
                    value: slot.root,
                    mode: "view",
                    action: rep::Action::Take {
                        field: place_text(key),
                    },
                };
                out.push(self.with_origin(slot.root, report(wrong, loc)));
            }
            for key in keys {
                st.slots.remove(&(slot.root, key.clone()));
                st.viewed.remove(&(slot.root, key.clone()));
                st.maybe_empty.insert((slot.root, key));
            }
        }
    }

    /// The memory a value reaches: where it is, and what the views it holds are of.
    pub(super) fn reach(&self, v: ValueId) -> Vec<(ValueId, Path)> {
        let c = self.checks;
        let mut found = vec![place_with(self.loans, c.module, c.ctx, v)];
        found.extend(
            self.loans
                .get(&v)
                .into_iter()
                .flatten()
                .map(|(_, l)| (l.root, l.path.clone())),
        );
        found
    }

    /// What `argument` reaches, its own memory first: the bytes of it alone, where it is an address at a known offset
    /// into a place and the parameter says how many bytes it points at. Two fields of a struct passed by address are
    /// then apart, as two views of them are.
    fn reach_of(&self, argument: Argument) -> Vec<(ValueId, Path)> {
        let c = self.checks;
        let mut found = self.reach(argument.value);
        if let Some(size) = argument.size
            && found[0].1.is_empty()
            && let Some((base, offset)) = static_gep_offset(c.module, c.ctx, argument.value)
            && base == found[0].0
        {
            found[0].1.push(byte_window_segment(offset, size));
        }
        found
    }

    /// Whether two values can reach the same memory and one of them may write it: two that only read one memory are two
    /// readers of it. What a value only holds is written through an exclusive loan alone. `context` is where the context
    /// is: two values that each hold a loan of it (each was made with its allocator) don't reach each other through that.
    fn reaches_alike(&self, a: Argument, b: Argument, context: Option<ValueId>) -> bool {
        let (ra, rb) = (self.reach_of(a), self.reach_of(b));
        let (a, a_writes, b, b_writes) = (a.value, a.writes, b.value, b.writes);
        let writes = |v: ValueId, itself: bool, at: usize| match at {
            0 => itself,
            _ => self.loans.get(&v).and_then(|l| l.get(at - 1)).is_some_and(|(_, l)| l.exclusive),
        };
        // the first of each is the argument itself, the rest what it holds
        ra.iter().enumerate().any(|(i, x)| {
            rb.iter().enumerate().any(|(j, y)| {
                // `state.set(value)`: a handle into the context's memory, and a value holding some of its own
                let allocator = (i > 0 || j > 0) && Some(x.0) == context;
                !allocator && x.0 == y.0 && paths_overlap(&x.1, &y.1) && (writes(a, a_writes, i) || writes(b, b_writes, j))
            })
        })
    }

    /// An argument that holds views of a region has to hold views of what the call passes as that region.
    /// Each field is held to the regions it names; the views stored in memory that is passed, to its own.
    pub(super) fn call_regions(&self, op: OpId, st: &State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let Some(sig) = c.sig_of(op) else { return };
        let operands: Vec<ValueId> = c.module.op(op).operands.iter().map(|u| u.value).collect();
        for (i, &v) in operands.iter().enumerate() {
            let whole: &[String] = sig.param_holds.get(i).map_or(&[], |h| h.as_slice());
            let paths: &[(String, Vec<String>)] =
                sig.param_holds_paths.get(i).map_or(&[], |h| h.as_slice());
            if whole.is_empty() && paths.is_empty() {
                continue;
            }
            let mut stray: Option<String> = None;
            // what is held now: a field's own loans, and the views that have been stored in memory by here
            let root = place_with(self.loans, c.module, c.ctx, v).0;
            let now = self
                .loans
                .get(&v)
                .into_iter()
                .flatten()
                .filter(|(leaf, _)| !leaf.starts_with('@'))
                .map(|(leaf, l)| (leaf.clone(), l.clone()))
                .chain(
                    st.holding
                        .get(&root)
                        .into_iter()
                        .flatten()
                        .map(|l| (String::new(), l.clone())),
                );
            for (leaf, l) in now {
                let key = leaf.as_str();
                let names = holds_for(whole, paths, key);
                if names.is_empty() {
                    continue;
                }
                // the memory the call passes for those regions
                let given: Vec<ValueId> = sig
                    .region_params(names)
                    .into_iter()
                    .filter_map(|j| {
                        operands
                            .get(j)
                            .map(|&a| place_with(self.loans, c.module, c.ctx, a).0)
                    })
                    .collect();
                if !given.contains(&l.root) {
                    stray = Some(names.join(", "));
                    break;
                }
            }
            if let Some(regions) = stray {
                let kind = rep::Kind::RegionMismatch { value: v, regions };
                out.push(self.with_origin(v, report(kind, PassLoc::Operand { op, index: i })));
            }
        }
    }

    /// A struct given to a parameter whose fields have modes of their own: the fields it owns are
    /// taken out of the caller's struct, the ones lent are read or written in place.
    pub(super) fn call_paths(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let Some(sig) = c.sig_of(op) else { return };
        let callee = c.callee_op(op);
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            let Some(paths) = sig.param_paths.get(i).filter(|p| !p.is_empty()) else {
                continue;
            };
            let whole = sig.params.get(i).copied().flatten();
            let (s, Some(leaves)) = (u.value, self.leaves.get(&u.value)) else {
                continue;
            };
            if st.moved.contains_key(&s) {
                continue;
            }
            let loc = PassLoc::Operand { op, index: i };
            let action = rep::Action::GiveToParam {
                callee,
                param: i,
                keeps: false,
            };
            for (p, k) in leaves {
                let Some(mode) = leaf_mode(paths, whole, p) else {
                    continue;
                };
                if let Some(m) = st.taken.get(&(s, p.clone())).cloned() {
                    out.push(self.moved_report(s, &m, loc));
                    continue;
                }
                match (mode, *k) {
                    (Mode::Own, Kind::Owned) => {
                        st.taken.insert(
                            (s, p.clone()),
                            Moved {
                                op,
                                index: Some(i),
                                action: action.clone(),
                            },
                        );
                    }
                    (Mode::Own, k) => out.push(self.with_origin(
                        s,
                        report(
                            rep::Kind::ConsumeBorrowed {
                                value: s,
                                mode: k.label(),
                                action: action.clone(),
                            },
                            loc,
                        ),
                    )),
                    (Mode::Mut | Mode::Out, Kind::Borrowed) => {
                        out.push(self.with_origin(
                            s,
                            report(rep::Kind::WriteThroughBorrow { value: s }, loc),
                        ))
                    }
                    _ => {}
                }
            }
            self.settle(s, st);
        }
    }

    /// A struct returned with modes on its fields: the fields the result owns leave with it; the
    /// ones it does not are still the function's to drop.
    pub(super) fn return_paths(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            let Some(paths) = self.sig.result_paths.get(i).filter(|p| !p.is_empty()) else {
                continue;
            };
            let whole = self.sig.results.get(i).copied().flatten();
            let (s, Some(leaves)) = (u.value, self.leaves.get(&u.value)) else {
                continue;
            };
            if st.moved.contains_key(&s) {
                continue;
            }
            let loc = PassLoc::Operand { op, index: i };
            for (p, k) in leaves {
                if leaf_mode(paths, whole, p) != Some(Mode::Own)
                    || st.taken.contains_key(&(s, p.clone()))
                {
                    continue;
                }
                match k {
                    Kind::Owned => {
                        st.taken.insert(
                            (s, p.clone()),
                            Moved {
                                op,
                                index: Some(i),
                                action: rep::Action::Return,
                            },
                        );
                    }
                    k => out.push(self.with_origin(
                        s,
                        report(
                            rep::Kind::ConsumeBorrowed {
                                value: s,
                                mode: k.label(),
                                action: rep::Action::Return,
                            },
                            loc,
                        ),
                    )),
                }
            }
            self.settle(s, st);
        }
    }

    /// A callee that is given memory it may change, or take, can fill or empty its slots: they are not followed after.
    pub(super) fn call_effects(&self, op: OpId, st: &mut State) {
        let c = self.checks;
        if c.module.get_string(c.module.op(op).name) == "memref.copy" {
            // what is copied into memory may be buffers: not followed after
            if let Some(dst) = c.module.op(op).operands.get(1) {
                let root = place_of(c.module, c.ctx, dst.value).0;
                if matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                    st.slots.retain(|k, _| k.0 != root);
                    st.maybe_empty.retain(|k| k.0 != root);
                    st.opaque.insert(root);
                }
            }
            return;
        }
        let sig = c.sig_of(op);
        for (i, u) in c.module.op(op).operands.iter().enumerate() {
            if matches!(
                sig.and_then(|s| s.params.get(i).copied().flatten()),
                Some(Mode::Own | Mode::Mut | Mode::Out)
            ) {
                let root = place_of(c.module, c.ctx, u.value).0;
                if matches!(self.kinds.get(&root), Some(Kind::Owned | Kind::Stack)) {
                    st.slots.retain(|k, _| k.0 != root);
                    st.maybe_empty.retain(|k| k.0 != root);
                    st.opaque.insert(root);
                }
            }
        }
    }

    /// The report of a use of `v` after `m` took it, with the place that did.
    pub(super) fn moved_report(&self, v: ValueId, m: &Moved, loc: PassLoc) -> rep::Report {
        let mut r = report(
            rep::Kind::UseAfterMove {
                value: v,
                moved_by: m.action.clone(),
            },
            loc,
        );
        let at = match (&m.action, m.index) {
            // what took it is the function named, so that is what is shown
            (rep::Action::GiveToParam { .. }, Some(_)) => PassLoc::Callee(m.op),
            (_, Some(index)) => PassLoc::Operand { op: m.op, index },
            (_, None) => PassLoc::Op(m.op),
        };
        r.labels.push((
            rep::Role::Moved {
                value: v,
                action: m.action.clone(),
            },
            at,
        ));
        self.with_origin(v, r)
    }

    /// The first leaf of the struct `v` (inside the field `field`, if given) that was moved out.
    pub(super) fn first_taken(&self, v: ValueId, st: &State, field: Option<&str>) -> Option<Moved> {
        self.leaves
            .get(&v)?
            .iter()
            .filter(|(p, _)| field.is_none_or(|f| is_under(p, f)))
            .find_map(|(p, _)| st.taken.get(&(v, p.clone())).cloned())
    }

    /// A struct whose owned buffers have all been moved out owns nothing any more.
    pub(super) fn settle(&self, v: ValueId, st: &mut State) {
        let Some(leaves) = self.leaves.get(&v) else {
            return;
        };
        let owned = leaves.iter().filter(|(_, k)| *k == Kind::Owned);
        if owned.clone().next().is_some()
            && owned
                .into_iter()
                .all(|(p, _)| st.taken.contains_key(&(v, p.clone())))
        {
            st.live.remove(&v);
        }
    }

    /// `struct.extract %s, f`: reading a field that was taken is a use after a move; `{own}` takes it.
    pub(super) fn extract_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let (Some(s), Some(field)) = (data.operands.first().map(|u| u.value), c.field_attr(op))
        else {
            return;
        };
        let Some(all) = self.leaves.get(&s) else {
            return;
        };
        let loc = PassLoc::Operand { op, index: 0 };
        let mine: Vec<(String, Kind)> = all
            .iter()
            .filter(|(p, _)| is_under(p, &field))
            .cloned()
            .collect();
        if st.moved.contains_key(&s) {
            return;
        }
        if let Some(m) = mine
            .iter()
            .find_map(|(p, _)| st.taken.get(&(s, p.clone())).cloned())
        {
            out.push(self.moved_report(s, &m, loc));
            return;
        }
        if c.extract_mode(op) != Some(Mode::Own) {
            return;
        }
        let action = rep::Action::Take {
            field: field.clone(),
        };
        for (path, k) in mine {
            match k {
                Kind::Owned => {
                    st.taken.insert(
                        (s, path),
                        Moved {
                            op,
                            index: Some(0),
                            action: action.clone(),
                        },
                    );
                }
                k => out.push(self.with_origin(
                    s,
                    report(
                        rep::Kind::ConsumeBorrowed {
                            value: s,
                            mode: k.label(),
                            action: action.clone(),
                        },
                        loc,
                    ),
                )),
            }
        }
        self.settle(s, st);
    }

    /// `struct.insert %v into %s, f`: the struct is rebuilt, so `%s` is moved on into the result; the
    /// field it replaces must hold nothing owned.
    pub(super) fn insert_effects(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let data = c.module.op(op);
        let (Some(s), Some(&(r, _)), Some(field)) = (
            data.operands.get(1).map(|u| u.value),
            data.results.first(),
            c.field_attr(op),
        ) else {
            return;
        };
        if st.moved.contains_key(&s) {
            return;
        }
        if let Some(old) = self.leaves.get(&s) {
            for (p, k) in old.iter().filter(|(p, _)| is_under(p, &field)) {
                if *k == Kind::Owned && !st.taken.contains_key(&(s, p.clone())) {
                    let value = report(
                        rep::Kind::OverwriteOwned {
                            value: s,
                            field: field.clone(),
                        },
                        PassLoc::Op(op),
                    );
                    out.push(self.with_origin(s, value));
                    break;
                }
            }
            // what was taken out of the other fields stays out of the new struct
            let kept: Vec<(String, Moved)> = old
                .iter()
                .filter(|(p, _)| !is_under(p, &field))
                .filter_map(|(p, _)| {
                    st.taken
                        .get(&(s, p.clone()))
                        .map(|m| (p.clone(), m.clone()))
                })
                .collect();
            for (p, m) in kept {
                st.taken.insert((r, p), m);
            }
        }
        if self.kinds.get(&s) == Some(&Kind::Owned) {
            st.live.remove(&s);
            st.moved.insert(
                s,
                Moved {
                    op,
                    index: Some(1),
                    action: rep::Action::Pack("struct.insert".to_owned()),
                },
            );
        }
    }

    pub(super) fn apply(
        &self,
        op: OpId,
        index: Option<usize>,
        v: ValueId,
        role: Role,
        st: &mut State,
        out: &mut Vec<rep::Report>,
    ) {
        if role == Role::Touch && st.moved.is_empty() {
            return;
        }
        let c = self.checks;
        let loc = match index {
            Some(index) => PassLoc::Operand { op, index },
            None => PassLoc::Op(op),
        };
        // trusted: what the op moves is moved, and nothing is held against it
        if c.is_unchecked(op) {
            if matches!(role, Role::Consume | Role::Free | Role::Pass)
                && self.kinds.get(&v) == Some(&Kind::Owned)
            {
                let action = c.action(op, index);
                st.live.remove(&v);
                st.moved.insert(v, Moved { op, index, action });
                self.leave_slots(v, None, loc, st, out);
            }
            return;
        }
        if let Some(m) = st.moved.get(&v) {
            out.push(self.moved_report(v, m, loc));
            return;
        }
        if role == Role::Touch {
            return;
        }
        // a struct with a field taken out is used as a whole
        if !st.taken.is_empty() {
            if let Some(m) = self.first_taken(v, st, None) {
                out.push(self.moved_report(v, &m, loc));
                return;
            }
        }
        // a struct that holds a stack slot is the frame's too
        if matches!(role, Role::Escape | Role::Consume)
            && !matches!(c.action(op, index), rep::Action::Pack(_))
            && self.kinds.get(&v) != Some(&Kind::Stack)
            && self
                .leaves
                .get(&v)
                .is_some_and(|l| l.iter().any(|(_, k)| *k == Kind::Stack))
        {
            let action = if role == Role::Escape {
                rep::Action::Return
            } else {
                c.action(op, index)
            };
            out.push(
                self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action }, loc)),
            );
        }
        let kind = self.kinds.get(&v).copied();
        match role {
            Role::Touch => {}
            Role::Read => {
                if !st.uninit.is_empty() {
                    let root = place_with(self.loans, c.module, c.ctx, v).0;
                    if let Some(uninit_val) = st
                        .uninit
                        .contains(&v)
                        .then_some(v)
                        .or_else(|| st.uninit.contains(&root).then_some(root))
                    {
                        out.push(self.with_origin(
                            uninit_val,
                            report(rep::Kind::ReadUninitialized { value: uninit_val }, loc),
                        ));
                    }
                }
            }
            Role::Write | Role::Update => {
                if kind == Some(Kind::Borrowed) {
                    out.push(
                        self.with_origin(
                            v,
                            report(rep::Kind::WriteThroughBorrow { value: v }, loc),
                        ),
                    );
                }
                if !st.uninit.is_empty() {
                    let (root, path) = place_with(self.loans, c.module, c.ctx, v);
                    if role == Role::Update {
                        if let Some(uninit_val) = st
                            .uninit
                            .contains(&v)
                            .then_some(v)
                            .or_else(|| st.uninit.contains(&root).then_some(root))
                        {
                            out.push(self.with_origin(
                                uninit_val,
                                report(rep::Kind::ReadUninitialized { value: uninit_val }, loc),
                            ));
                        }
                    }
                    st.uninit.remove(&v);
                    if path.is_empty() {
                        st.uninit.remove(&root);
                    }
                }
            }
            Role::Escape => {
                if kind == Some(Kind::Stack) {
                    out.push(self.with_origin(
                        v,
                        report(
                            rep::Kind::StackEscapes {
                                value: v,
                                action: rep::Action::Return,
                            },
                            loc,
                        ),
                    ));
                }
            }
            Role::Pass | Role::Consume | Role::Free => {
                let action = c.action(op, index);
                let slot_how = match &action {
                    rep::Action::Free => Some("freed"),
                    rep::Action::Store(_) => Some("stored"),
                    rep::Action::Pack(_) => Some("put in a struct"),
                    rep::Action::PassOn { .. } => Some("passed to another block"),
                    rep::Action::Carry(_) => Some("carried by a loop"),
                    rep::Action::Cast => Some("cast"),
                    rep::Action::GiveToParam { .. }
                    | rep::Action::Return
                    | rep::Action::Leak
                    | rep::Action::Take { .. } => None,
                };
                match kind {
                    Some(Kind::Owned) => {
                        st.live.remove(&v);
                        st.moved.insert(v, Moved { op, index, action });
                        self.leave_slots(v, slot_how, loc, st, out);
                    }
                    // a stack slot goes along a branch inside the frame; every other way out of it is an escape
                    Some(Kind::Stack) if role == Role::Pass => {}
                    Some(Kind::Stack) if role == Role::Consume => {
                        out.push(self.with_origin(
                            v,
                            report(rep::Kind::StackEscapes { value: v, action }, loc),
                        ));
                    }
                    // a never-freed view is stored, returned and passed on freely; only freeing or giving it away is wrong
                    Some(Kind::Leaked)
                        if !matches!(
                            action,
                            rep::Action::GiveToParam { .. } | rep::Action::Free
                        ) => {}
                    Some(k) if role != Role::Pass => {
                        out.push(self.with_origin(
                            v,
                            report(
                                rep::Kind::ConsumeBorrowed {
                                    value: v,
                                    mode: k.label(),
                                    action,
                                },
                                loc,
                            ),
                        ));
                    }
                    None if role == Role::Free => {
                        let mut r = report(rep::Kind::FreeUnowned { value: v }, loc);
                        r.labels
                            .push((rep::Role::Given { value: v }, PassLoc::Value(v)));
                        out.push(r);
                    }
                    _ => {}
                }
            }
        }
    }
}
