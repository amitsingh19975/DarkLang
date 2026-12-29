use super::*;

impl Checks<'_> {
    /// The types of a function's parameters.
    pub(super) fn param_types(&self, f: OpId) -> Vec<Option<TypeId>> {
        let Some(AttrValue::Type(ty, _)) =
            Matchers::new(self.module, self.ctx).attr(f, "function_type")
        else {
            return Vec::new();
        };
        match self.ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => sig.inputs.iter().map(|t| Some(*t)).collect(),
            _ => Vec::new(),
        }
    }

    /// Whether a view is only read: loaded from, copied from or given to a `{borrow}` parameter, or a
    /// view of it is. A view that is written, kept or passed anywhere else is held exclusively.
    pub(super) fn only_read(
        &self,
        v: ValueId,
        uses: &AHashMap<ValueId, Vec<(OpId, Option<usize>)>>,
        depth: u32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let Some(list) = uses.get(&v) else {
            return true;
        };
        list.iter().all(|&(op, index)| {
            let Some(i) = index else { return false };
            let d = self.module.op(op);
            match self.module.get_string(d.name) {
                "memref.load" | "memref.dim" | "memref.copy" | "llvm.load" => i == 0,
                "llvm.intr.memcpy" | "llvm.intr.memmove" => i == 1,
                "func.call" => {
                    let mode = self
                        .sig_of(op)
                        .and_then(|s| s.params.get(i).copied().flatten());
                    mode == Some(Mode::Borrow)
                }
                "memref.cast"
                | "memref.field"
                | "memref.subview"
                | "memref.collapse_shape"
                | "memref.expand_shape"
                | "memref.transpose"
                | "memref.reshape"
                | "memref.reinterpret_cast"
                | "memref.view"
                | "memref.assume_alignment"
                | "memref.extract_strided_metadata"
                | "memref.as_ptr"
                | "llvm.getelementptr"
                | "llvm.bitcast"
                | "llvm.addrspacecast" => {
                    i == 0
                        && d.results
                            .first()
                            .is_some_and(|&(r, _)| self.only_read(r, uses, depth + 1))
                }
                _ => false,
            }
        })
    }

    /// If `op` is a direct `func.call` whose callee declares `dereferenceable = N` on parameter `i`,
    /// returns `Some(N)` (`N > 0`).
    pub(super) fn call_param_dereferenceable(&self, op: OpId, i: usize) -> Option<i64> {
        let callee = self.callee_op(op)?;
        let AttrValue::List(items, _) =
            Matchers::new(self.module, self.ctx).attr(callee, "arg_attrs")?
        else {
            return None;
        };
        let AttrValue::Dict(entries, _) = items.get(i)? else {
            return None;
        };
        let deref_k = self.module.attr_key("dereferenceable");
        let (_, val_id) = entries.iter().find(|(k, _)| *k == deref_k)?;
        let attr = match self.ctx.get_attr(*val_id)? {
            AttrValue::Typed { value, .. } => self.ctx.get_attr(*value)?,
            other => other,
        };
        let AttrValue::Int(int_id, _) = attr else {
            return None;
        };
        let n = self.module.integer(*int_id)?.to_i64()?;
        (n > 0).then_some(n)
    }

    /// The operands of the ops that end a region by yielding or forwarding (`scf.yield`, `scf.condition`),
    /// one list per such op in the region's blocks.
    pub(in crate::parser::passes) fn exit_operands(&self, op: OpId, region: usize) -> Vec<Vec<ValueId>> {
        let module = self.module;
        let Some(&r) = module.op(op).regions.get(region) else {
            return Vec::new();
        };
        let mut found = Vec::new();
        for &b in module.region(r).blocks.iter() {
            let t = module.block_tail(b);
            if t.is_valid() && is_region_exit(module.get_string(module.op(t).name)) {
                found.push(module.op(t).operands.iter().map(|u| u.value).collect());
            }
        }
        found
    }

    /// An op the program marks `{unchecked}`: its operands are trusted. What it moves is moved, and
    /// nothing it does is held against anything else.
    pub(super) fn is_unchecked(&self, op: OpId) -> bool {
        Matchers::new(self.module, self.ctx)
            .attr(op, "unchecked")
            .is_some()
    }

    /// What the check made of each value of a function, one line each: its kind and where that began, the
    /// buffers a struct holds with their kinds, and the loans it holds.
    pub(super) fn facts(
        &self,
        f: OpId,
        kinds: &AHashMap<ValueId, Kind>,
        leaves: &AHashMap<ValueId, Leaves>,
        loans: &AHashMap<ValueId, Loans>,
        origin: &AHashMap<ValueId, (PassLoc, rep::Origin)>,
    ) -> String {
        let module = self.module;
        let cx = rep::MapCx {
            module,
            ctx: self.ctx,
        };
        let mut values: Vec<ValueId> = kinds
            .keys()
            .chain(leaves.keys())
            .chain(loans.keys())
            .copied()
            .collect();
        values.sort_by_key(|v| module_value_order(module, *v));
        values.dedup();
        let mut text = format!("@{}\n", module.get_ident(module.op(f).sym_name));
        let place = |l: &Loan| {
            let path = if l.path.is_empty() {
                String::new()
            } else {
                format!(".{}", path_text(&l.path))
            };
            format!(
                "{} loan of {}{path}",
                if l.exclusive { "exclusive" } else { "shared" },
                cx.value_name(l.root)
            )
        };
        for v in values {
            let name = cx.value_name(v);
            let kind = kinds.get(&v).map_or("-", |k| k.label());
            let why = origin
                .get(&v)
                .map(|(_, o)| rep::origin_text(&cx, v, o))
                .unwrap_or_default();
            let why = why
                .strip_prefix(&format!("{name} "))
                .map_or(why.clone(), str::to_owned);
            text.push_str(&format!("  {name:<8} {kind:<8} {why}\n"));
            if let Some(ls) = leaves.get(&v) {
                let parts: Vec<String> = ls
                    .iter()
                    .map(|(p, k)| {
                        format!("{}: {}", if p.is_empty() { "(it)" } else { p }, k.label())
                    })
                    .collect();
                text.push_str(&format!("           holds buffers  {}\n", parts.join(", ")));
            }
            for (leaf, l) in loans.get(&v).into_iter().flatten() {
                let at = match leaf.as_str() {
                    "" => String::new(),
                    k if k.starts_with('@') => format!(
                        "(stored{}) ",
                        if k.len() > 1 {
                            format!(" at {}", &k[1..])
                        } else {
                            String::new()
                        }
                    ),
                    k => format!("({k}) "),
                };
                text.push_str(&format!("           {at}{}\n", place(l)));
            }
        }
        text
    }

    /// The values that flow from one place to another through a structured op: what a loop is given
    /// to what its body receives, what the body yields to what the loop returns and receives next time.
    pub(in crate::parser::passes) fn region_flow(&self, op: OpId) -> Vec<(ValueId, ValueId)> {
        let module = self.module;
        let data = module.op(op);
        let entry = |region: usize| {
            data.regions
                .get(region)
                .and_then(|r| module.region(*r).blocks.first().copied())
        };
        let mut pairs = Vec::new();
        match module.get_string(data.name) {
            "scf.for" | "affine.for" => {
                let (Some(body), n) = (entry(0), data.results.len()) else {
                    return pairs;
                };
                let args = &module.block(body).args;
                let inits = data.operands.len().saturating_sub(n);
                let exits = self.exit_operands(op, 0);
                for i in 0..n {
                    let (Some(init), Some(arg), Some(&(res, _))) = (
                        data.operands.get(inits + i),
                        args.get(1 + i),
                        data.results.get(i),
                    ) else {
                        continue;
                    };
                    pairs.push((init.value, *arg));
                    pairs.push((init.value, res));
                    for y in exits.iter().filter_map(|e| e.get(i)) {
                        pairs.push((*y, res));
                        pairs.push((*y, *arg));
                    }
                }
            }
            "scf.while" => {
                let (Some(before), Some(after)) = (entry(0), entry(1)) else {
                    return pairs;
                };
                let (bargs, aargs) = (&module.block(before).args, &module.block(after).args);
                for (init, arg) in data.operands.iter().zip(bargs) {
                    pairs.push((init.value, *arg));
                }
                for forwarded in self.exit_operands(op, 0) {
                    for (i, f) in forwarded.iter().skip(1).enumerate() {
                        if let Some(a) = aargs.get(i) {
                            pairs.push((*f, *a));
                        }
                        if let Some(&(r, _)) = data.results.get(i) {
                            pairs.push((*f, r));
                        }
                    }
                }
                for yielded in self.exit_operands(op, 1) {
                    for (y, arg) in yielded.iter().zip(bargs) {
                        pairs.push((*y, *arg));
                    }
                }
            }
            _ => {}
        }
        pairs
    }

    /// The loans a view that a call returns holds: one on everything the callee was lent that the
    /// result can be a view of (all of the arguments unless the result says `from`). A loan is
    /// exclusive when the argument was lent `{mut}` and the result is `{mut}` too.
    pub(super) fn call_loans(
        &self,
        flow: &Flow,
        op: OpId,
        result: usize,
        result_mut: bool,
        leaf: &str,
    ) -> Vec<Loan> {
        let module = self.module;
        let d = module.op(op);
        let sig = self.sig_of(op);
        // the arguments this part of the result is a view of: those its regions name, else all that were lent
        let from = sig.and_then(|s| s.result_sources(result, leaf));
        let mut found = Vec::new();
        for (j, u) in d.operands.iter().enumerate() {
            if from.as_ref().is_some_and(|f| !f.contains(&j)) {
                continue;
            }
            let pm = sig.and_then(|s| s.params.get(j).copied().flatten());
            let vty = module.value(u.value).ty;
            if matches!(pm, Some(Mode::Own | Mode::Out | Mode::Alias))
                || !(ownable(self.module, self.ctx, vty.base()) || holds(module, self.ctx, vty))
            {
                continue;
            }
            let exclusive = pm == Some(Mode::Mut) && result_mut;
            match flow.loans.get(&u.value) {
                // a view brings its own loans: what the result is a view of is what that is a view of
                Some(held) if !(self.is_local_slot(u.value) && held.iter().all(|(k, _)| k.starts_with('@'))) => {
                    found.extend(held.iter().map(|(_, l)| l.clone()))
                }
                // a pointer to a local that holds views: the result may be of the local itself, and of what it holds
                held => {
                    found.extend(held.into_iter().flatten().map(|(_, l)| l.clone()));
                    let (root, mut path) = flow.place(module, self.ctx, u.value);
                    // nothing the result can point into is at this address (a copied value passed by it for its size, or
                    // a `self` that keeps only views): the result takes what that holds
                    let holds_only = sig.is_some_and(|s| s.copied.get(j) == Some(&true));
                    if holds_only && self.is_local_slot(root) {
                        continue;
                    }
                    // what a parameter holds is the caller's and is not known here: the result is of the parameter,
                    // which can still be read and written
                    let ends_only = holds_only && matches!(flow.origin.get(&root), Some((_, rep::Origin::Param { .. })));
                    if path.is_empty()
                        && let Some((base, off)) = static_gep_offset(module, self.ctx, u.value)
                        && base == root
                        && let Some(sz) = self.call_param_dereferenceable(op, j)
                    {
                        path.push(byte_window_segment(off, sz));
                    }
                    found.push(Loan {
                        root,
                        path,
                        exclusive,
                        ends_only,
                    });
                }
            }
        }
        found
    }

    /// How `memref.load` holds the buffer it loads: `{own}` moves it out of the slot, `{mut}` lends it
    /// exclusively, and nothing written lends it read only.
    pub(super) fn load_mode(&self, op: OpId) -> Mode {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "own").is_some() {
            Mode::Own
        } else if m.attr(op, "mut").is_some() {
            Mode::Mut
        } else {
            Mode::Borrow
        }
    }

    /// A memory that holds a buffer or a struct of them: a slot, or an array of them.
    pub(super) fn container_of_buffers(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Memref { elem, .. }) if ownable(self.module, self.ctx, elem.base()) || holds(self.module, self.ctx, *elem))
    }

    /// The text of an element index: `[1,2]` when every index is a constant, `[*]` when one is only
    /// known at run time.
    pub(super) fn index_text(&self, indices: &[ValueId]) -> String {
        let m = Matchers::new(self.module, self.ctx);
        let known: Option<Vec<i64>> = indices
            .iter()
            .map(|&i| m.const_int(i).and_then(|k| i64::try_from(k).ok()))
            .collect();
        match known {
            Some(k) => format!(
                "[{}]",
                k.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
            ),
            None => "[*]".to_owned(),
        }
    }

    /// The slot a `memref.load` or `memref.store` through `container[indices]` names, when it holds a
    /// buffer or a struct of them: a rank 0 memref (or a field of one), or one element of an array.
    pub(super) fn slot_of(&self, container: ValueId, indices: &[ValueId]) -> Option<Slot> {
        let module = self.module;
        let Some(Type::Memref { elem, dims, .. }) =
            self.ctx.get_type(module.value(container).ty.base())
        else {
            return None;
        };
        if dims.len() != indices.len()
            || !(ownable(self.module, self.ctx, elem.base()) || holds(module, self.ctx, *elem))
        {
            return None;
        }
        let (root, mut path) = place_of(module, self.ctx, container);
        if !indices.is_empty() {
            path.push(self.index_text(indices));
            path = compose_windows(path);
        }
        let local = Matchers::new(module, self.ctx)
            .defining_op(root)
            .is_some_and(|d| {
                matches!(
                    module.get_string(module.op(d).name),
                    "memref.alloc" | "memref.alloca" | "bufferization.clone"
                )
            });
        Some(Slot {
            root,
            path,
            elem: *elem,
            local,
        })
    }

    /// The slots of a freshly allocated memory that can hold buffers: its memory and one key for each
    /// buffer in it (an array has the one key that stands for every element).
    pub(super) fn container_keys(&self, r: ValueId) -> Option<(ValueId, Vec<String>)> {
        let module = self.module;
        let Some(Type::Memref { elem, dims, .. }) = self.ctx.get_type(module.value(r).ty.base())
        else {
            return None;
        };
        if !(ownable(self.module, self.ctx, elem.base()) || holds(module, self.ctx, *elem)) {
            return None;
        }
        let leaves = self.slot_leaves(*elem);
        let keys = if dims.is_empty() {
            leaves
        } else {
            leaves.iter().map(|p| join("[*]", p)).collect()
        };
        Some((r, keys))
    }

    /// The buffers a type held in a slot is made of, as paths from the slot.
    pub(super) fn slot_leaves(&self, elem: TypeId) -> Vec<String> {
        let mut paths = Vec::new();
        leaf_paths(self.module, self.ctx, elem, "", &mut paths, 0);
        paths
    }

    /// The field an aggregate op names with its `field` attribute.
    pub(super) fn field_attr(&self, op: OpId) -> Option<String> {
        field_name(self.module, self.ctx, op)
    }

    /// The field that operand `i` of `struct.make` or `struct.insert` is stored into.
    pub(super) fn stored_field(&self, op: OpId, i: usize) -> Option<String> {
        let module = self.module;
        let data = module.op(op);
        match module.get_string(data.name) {
            "struct.make" => {
                let &(r, _) = data.results.first()?;
                fields_of(module, self.ctx, module.value(r).ty)?
                    .1
                    .into_iter()
                    .nth(i)
                    .map(|(n, _)| n)
            }
            _ => self.field_attr(op),
        }
    }

    /// How the value stored into `field` is held, when the op says: `own`, `borrow` or `mut` list the
    /// fields (`{borrow = ["a"]}`). With nothing written an owned value is moved in and a view stays the view.
    pub(super) fn store_mode(&self, op: OpId, field: &str) -> Option<Mode> {
        let m = Matchers::new(self.module, self.ctx);
        for (key, mode) in [
            ("own", Mode::Own),
            ("borrow", Mode::Borrow),
            ("mut", Mode::Mut),
        ] {
            let listed = match m.attr(op, key) {
                Some(AttrValue::List(items, _)) => items.iter().any(
                    |i| matches!(i, AttrValue::Str(s, _) if self.module.get_string(*s) == field),
                ),
                Some(AttrValue::Str(s, _)) => self.module.get_string(*s) == field,
                _ => false,
            };
            if listed {
                return Some(mode);
            }
        }
        None
    }

    /// How `struct.unpack` holds the fields: it takes them (and the struct) unless `{borrow}` or `{mut}`
    /// asks for views and leaves the struct as it was.
    pub(super) fn unpack_mode(&self, op: OpId) -> Mode {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "mut").is_some() {
            Mode::Mut
        } else if m.attr(op, "borrow").is_some() {
            Mode::Borrow
        } else {
            Mode::Own
        }
    }

    /// How `struct.extract` holds the field: `{own}` moves it out, `{mut}` lends it exclusively, and
    /// nothing written lends it read only.
    pub(super) fn extract_mode(&self, op: OpId) -> Option<Mode> {
        let m = Matchers::new(self.module, self.ctx);
        if m.attr(op, "own").is_some() {
            Some(Mode::Own)
        } else if m.attr(op, "mut").is_some() {
            Some(Mode::Mut)
        } else {
            Some(Mode::Borrow)
        }
    }

    /// The kinds of the buffers in the result of an aggregate op, as far as the function has shown.
    pub(super) fn aggregate_flow(&self, op: OpId, flow: &mut Flow) {
        let module = self.module;
        let data = module.op(op);
        let name = module.get_string(data.name);
        match name {
            "struct.make" | "struct.insert" => {
                let Some(&(r, _)) = data.results.first() else {
                    return;
                };
                let mut leaves: Leaves = Vec::new();
                let mut held: Loans = Vec::new();
                if name == "struct.insert" {
                    // the other fields stay what they were
                    let (Some(s), Some(field)) = (data.operands.get(1), self.field_attr(op)) else {
                        return;
                    };
                    if let Some(old) = flow.leaves.get(&s.value) {
                        leaves.extend(old.iter().filter(|(p, _)| !is_under(p, &field)).cloned());
                    }
                    if let Some(old) = flow.loans.get(&s.value) {
                        held.extend(old.iter().filter(|(p, _)| !is_under(p, &field)).cloned());
                    }
                }
                for (i, u) in data.operands.iter().enumerate() {
                    if name == "struct.insert" && i == 1 {
                        continue;
                    }
                    let Some(field) = self.stored_field(op, i) else {
                        continue;
                    };
                    let mode = self.store_mode(op, &field);
                    if let Some(parts) = flow.leaves.get(&u.value) {
                        leaves.extend(
                            parts
                                .iter()
                                .map(|(p, k)| (join(&field, p), lent_as(*k, mode))),
                        );
                        if let Some(inner) = flow.loans.get(&u.value) {
                            held.extend(inner.iter().map(|(p, l)| (join(&field, p), l.clone())));
                        }
                    } else if let Some(&k) = flow.kinds.get(&u.value) {
                        // a view brings its loan along; a buffer that is only lent is borrowed from here
                        let loan = match flow.loans.get(&u.value).and_then(|l| l.first()) {
                            Some((_, l)) => Some(l.clone()),
                            None if matches!(mode, Some(Mode::Borrow | Mode::Mut))
                                && k == Kind::Owned
                                || matches!(k, Kind::Borrowed | Kind::Exclusive) =>
                            {
                                let (root, path) = flow.place(module, self.ctx, u.value);
                                // asked for read only, it is read only, even of memory lent exclusively
                                let exclusive = match mode {
                                    Some(Mode::Borrow) => false,
                                    Some(Mode::Mut) => true,
                                    _ => k == Kind::Exclusive,
                                };
                                Some(Loan {
                                    root,
                                    path,
                                    exclusive,
                                    ends_only: false,
                                })
                            }
                            None => None,
                        };
                        if let Some(l) = loan {
                            held.push((field.clone(), l));
                        }
                        leaves.push((field, lent_as(k, mode)));
                    } else if let Some(inner) = flow.loans.get(&u.value) {
                        // a pointer that is a view of something (the data pointer of a `Dyn` handle) brings its loans into the aggregate
                        held.extend(inner.iter().map(|(p, l)| (join(&field, p), l.clone())));
                    }
                }
                held.extend(self.closure_loans(op, flow));
                if leaves.iter().any(|(_, k)| *k == Kind::Owned) {
                    flow.kind(
                        r,
                        Kind::Owned,
                        PassLoc::Op(op),
                        rep::Origin::Aggregate {
                            op: name.to_owned(),
                        },
                    );
                }
                flow.set_leaves(r, leaves);
                flow.set_loans(r, None, held);
            }
            "struct.extract" => {
                let (Some(s), Some(&(r, _)), Some(field)) = (
                    data.operands.first(),
                    data.results.first(),
                    self.field_attr(op),
                ) else {
                    return;
                };
                let Some(all) = flow.leaves.get(&s.value).cloned() else {
                    if let Some(held) = flow.loans.get(&s.value) {
                        let extracted: Loans = held
                            .iter()
                            .filter(|(p, _)| *p == field || p.is_empty())
                            .map(|(_, l)| (String::new(), l.clone()))
                            .collect();
                        flow.set_loans(r, Some(s.value), extracted);
                    }
                    return;
                };
                let parts = under(&all, &field);
                let mode = self.extract_mode(op);
                self.field_result(flow, op, s.value, r, &field, &parts, mode);
            }
            "struct.unpack" => {
                let (Some(s), Some((_, fields))) = (
                    data.operands.first(),
                    data.operands
                        .first()
                        .and_then(|s| fields_of(module, self.ctx, module.value(s.value).ty)),
                ) else {
                    return;
                };
                let Some(all) = flow.leaves.get(&s.value).cloned() else {
                    if let Some(held) = flow.loans.get(&s.value).cloned() {
                        for (&(r, _), (field, _)) in data.results.iter().zip(&fields) {
                            let extracted: Loans = held
                                .iter()
                                .filter(|(p, _)| *p == *field || p.is_empty())
                                .map(|(_, l)| (String::new(), l.clone()))
                                .collect();
                            flow.set_loans(r, Some(s.value), extracted);
                        }
                    }
                    return;
                };
                for (&(r, _), (field, _)) in data.results.iter().zip(&fields) {
                    let parts = under(&all, field);
                    self.field_result(
                        flow,
                        op,
                        s.value,
                        r,
                        field,
                        &parts,
                        Some(self.unpack_mode(op)),
                    );
                }
            }
            _ => {}
        }
    }

    /// The kind of the value `r` read out of the field `field` of the struct `from`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn field_result(
        &self,
        flow: &mut Flow,
        op: OpId,
        from: ValueId,
        r: ValueId,
        field: &str,
        parts: &[(String, Kind)],
        mode: Option<Mode>,
    ) {
        let before = parts;
        let parts: Leaves = parts
            .iter()
            .map(|(p, k)| (p.clone(), lent_as(*k, mode)))
            .collect();
        // a loan in the field goes with it; a buffer the struct owns is lent from the struct itself
        let mut held: Loans = Vec::new();
        for (rest, k) in before {
            let full = if rest.is_empty() {
                field.to_owned()
            } else {
                join(field, rest)
            };
            let inner = flow
                .loans
                .get(&from)
                .and_then(|l| l.iter().find(|(p, _)| *p == full))
                .map(|(_, l)| l.clone());
            let loan = match (inner, mode) {
                (Some(l), _) => Some(l),
                (None, Some(Mode::Borrow | Mode::Mut)) if *k == Kind::Owned => {
                    let (root, mut path) = flow.place(self.module, self.ctx, from);
                    path.extend(segments(&full));
                    Some(Loan {
                        root,
                        path,
                        exclusive: mode == Some(Mode::Mut),
                        ends_only: false,
                    })
                }
                _ => None,
            };
            if let Some(l) = loan {
                held.push((rest.clone(), l));
            }
        }
        flow.set_loans(r, Some(from), held);
        let why = |k: Kind| match mode {
            Some(Mode::Own) => rep::Origin::Taken {
                from,
                field: field.to_owned(),
            },
            _ => rep::Origin::Extracted {
                from,
                field: field.to_owned(),
                mode: k.label(),
            },
        };
        if ownable(self.module, self.ctx, self.module.value(r).ty.base()) {
            if let Some(k) = collapse(&parts) {
                flow.kind(r, k, PassLoc::Op(op), why(k));
            }
        } else if !parts.is_empty() {
            if parts.iter().any(|(_, k)| *k == Kind::Owned) {
                flow.kind(r, Kind::Owned, PassLoc::Op(op), why(Kind::Owned));
            }
            flow.set_leaves(r, parts);
        }
    }

    /// The function a call names, when it is defined here: the path is looked up from the call, so a
    /// name in a nested module is the one of that module.
    pub(in crate::parser::passes) fn callee_op(&self, op: OpId) -> Option<OpId> {
        if let Some(&cached) = self.callee_cache.borrow().get(&op) {
            return cached;
        }
        let resolved = match Matchers::new(self.module, self.ctx).attr(op, "callee") {
            Some(AttrValue::SymbolRef(path, _)) => self.symbols.resolve_from(self.module, op, path),
            _ => None,
        };
        self.callee_cache.borrow_mut().insert(op, resolved);
        resolved
    }

    /// The modes of the function a call names, when it has any.
    pub(in crate::parser::passes) fn sig_of(&self, op: OpId) -> Option<&Sig> {
        self.callee_op(op).and_then(|f| self.sigs.get(&f))
    }

    /// What `op` does with the value at operand `index` when it takes it away; `None` for a branch
    /// argument (the target block is named).
    pub(super) fn action(&self, op: OpId, index: Option<usize>) -> rep::Action {
        let module = self.module;
        let data = module.op(op);
        let Some(i) = index else {
            let target = data
                .successors
                .first()
                .map(|s| module.block(s.block).label)
                .filter(|l| l.is_valid())
                .map(|l| format!("^{}", module.get_ident(l)));
            return rep::Action::PassOn { target };
        };
        match module.get_string(data.name) {
            "memref.dealloc" => rep::Action::Free,
            "func.call" => rep::Action::GiveToParam {
                callee: self.callee_op(op),
                param: i,
                keeps: false,
            },
            "func.return" => rep::Action::Return,
            "memref.cast" => rep::Action::Cast,
            "memref.leak" => rep::Action::Leak,
            "struct.make" | "struct.insert" | "struct.unpack" => {
                rep::Action::Pack(module.get_string(data.name).to_owned())
            }
            "scf.for"
            | "affine.for"
            | "scf.while"
            | "scf.parallel"
            | "scf.yield"
            | "affine.yield"
            | "target.yield"
            | "scf.condition"
            | "scf.reduce"
            | "scf.forall.in_parallel"
            | "memref.atomic_yield" => rep::Action::Carry(module.get_string(data.name).to_owned()),
            other => rep::Action::Store(other.to_owned()),
        }
    }

    /// What each value of the function `f` is and what it holds.
    pub(super) fn flow_of(&self, f: OpId, entry: BlockId, sig: &Sig) -> Flow {
        let module = self.module;
        self.compute_pointees(f);
        let nested = rpo_ops_under(module, f);
        // where each value is used, built lazily only if an exclusive `memref.field`/window view needs `only_read`
        let uses_cell: std::cell::OnceCell<AHashMap<ValueId, Vec<(OpId, Option<usize>)>>> =
            std::cell::OnceCell::new();
        let get_uses = || {
            uses_cell.get_or_init(|| {
                let mut uses: AHashMap<ValueId, Vec<(OpId, Option<usize>)>> = AHashMap::new();
                for &op in &nested {
                    let d = module.op(op);
                    for (i, u) in d.operands.iter().enumerate() {
                        uses.entry(u.value).or_default().push((op, Some(i)));
                    }
                    for u in d.successors.iter().flat_map(|s| s.args.iter()) {
                        uses.entry(u.value).or_default().push((op, None));
                    }
                }
                uses
            })
        };

        // what each value is, and where that started
        let mut flow = Flow::default();
        for (index, (arg, ty)) in module
            .block(entry)
            .args
            .iter()
            .zip(self.param_types(f))
            .enumerate()
        {
            let whole = sig.params.get(index).copied().flatten();
            let paths: &[(String, Mode)] = sig.param_paths.get(index).map_or(&[], |p| p.as_slice());
            let Some(ty) = ty else { continue };
            if whole.is_none() && paths.is_empty() {
                continue;
            }
            let label = whole
                .or(paths.first().map(|(_, m)| *m))
                .map_or("", Mode::name);
            let why = rep::Origin::Param {
                mode: label,
                func: f,
            };
            if holds(module, self.ctx, ty) {
                // a struct: the mode of each buffer in it is the most specific one that names it
                let mut found = Vec::new();
                leaf_paths(module, self.ctx, ty, "", &mut found, 0);
                let leaves: Leaves = found
                    .into_iter()
                    .filter_map(|p| leaf_mode(paths, whole, &p).map(|m| (p, Kind::of(m))))
                    .collect();
                let kind = if leaves.iter().any(|(_, k)| *k == Kind::Owned) {
                    Kind::Owned
                } else if leaves.iter().any(|(_, k)| *k == Kind::Borrowed) {
                    Kind::Borrowed
                } else if leaves.iter().any(|(_, k)| *k == Kind::Exclusive) {
                    Kind::Exclusive
                } else {
                    leaves.first().map_or(Kind::Alias, |(_, k)| *k)
                };
                if !leaves.is_empty() {
                    flow.kinds.insert(*arg, kind);
                    flow.origin.insert(*arg, (PassLoc::Value(*arg), why));
                    flow.leaves.insert(*arg, leaves);
                }
            } else if let Some(mode) = whole {
                flow.kinds.insert(*arg, Kind::of(mode));
                flow.origin.insert(*arg, (PassLoc::Value(*arg), why));
            }
        }
        // views a parameter holds are views of the regions it names: the callee knows what they are of. A field
        // can have regions of its own, and the views stored in memory a parameter is can have regions too.
        let entry_args = module.block(entry).args.to_vec();
        for (index, arg) in entry_args.iter().enumerate() {
            let whole: &[String] = sig.param_holds.get(index).map_or(&[], |h| h.as_slice());
            let paths: &[(String, Vec<String>)] = sig
                .param_holds_paths
                .get(index)
                .map_or(&[], |h| h.as_slice());
            if whole.is_empty() && paths.is_empty() {
                continue;
            }
            let roots_of = |names: &[String]| -> Vec<ValueId> {
                sig.region_params(names)
                    .into_iter()
                    .filter_map(|j| entry_args.get(j).copied())
                    .collect()
            };
            let lent = |k: Kind| matches!(k, Kind::Borrowed | Kind::Exclusive);
            let mut held: Loans = Vec::new();
            if let Some(leaves) = flow.leaves.get(arg) {
                for (p, k) in leaves.iter().filter(|(_, k)| lent(*k)) {
                    held.extend(
                        roots_of(holds_for(whole, paths, p))
                            .into_iter()
                            .map(|root| {
                                (
                                    p.clone(),
                                    Loan {
                                        root,
                                        path: Vec::new(),
                                        exclusive: *k == Kind::Exclusive,
                                        ends_only: false,
                                    },
                                )
                            }),
                    );
                }
            } else if let Some(&k) = flow.kinds.get(arg).filter(|k| lent(**k)) {
                let ty = module.value(*arg).ty;
                if let Some(Type::Memref { elem, dims, .. }) = self
                    .ctx
                    .get_type(ty.base())
                    .filter(|_| self.container_of_buffers(ty))
                {
                    // memory that holds views: what is stored in it is a view of the region
                    let _ = elem;
                    let key = if dims.is_empty() { "@" } else { "@[*]" };
                    held.extend(roots_of(whole).into_iter().map(|root| {
                        (
                            key.to_owned(),
                            Loan {
                                root,
                                path: Vec::new(),
                                exclusive: false,
                                ends_only: false,
                            },
                        )
                    }));
                } else {
                    held.extend(roots_of(whole).into_iter().map(|root| {
                        (
                            String::new(),
                            Loan {
                                root,
                                path: Vec::new(),
                                exclusive: k == Kind::Exclusive,
                                ends_only: false,
                            },
                        )
                    }));
                }
            }
            flow.set_loans(*arg, None, held);
        }
        let relevant: Vec<OpId> = nested
            .iter()
            .copied()
            .filter(|&op| {
                let d = module.op(op);
                !d.regions.is_empty()
                    || !d.successors.is_empty()
                    || matches!(
                        module.get_string(d.name),
                        "memref.get_global"
                            | "memref.from_ptr"
                            | "memref.alloc"
                            | "memref.alloca"
                            | "memref.realloc"
                            | "bufferization.clone"
                            | "func.call_indirect"
                            | "func.call"
                            | "memref.leak"
                            | "memref.field"
                            | "memref.as_ptr"
                            | "llvm.getelementptr"
                            | "llvm.bitcast"
                            | "llvm.addrspacecast"
                            | "memref.subview"
                            | "memref.collapse_shape"
                            | "memref.expand_shape"
                            | "memref.transpose"
                            | "memref.reshape"
                            | "memref.reinterpret_cast"
                            | "memref.view"
                            | "memref.assume_alignment"
                            | "memref.extract_strided_metadata"
                            | "memref.load"
                            | "dyn.call"
                            | "llvm.load"
                            | "memref.store"
                            | "memref.cast"
                            | "struct.make"
                            | "struct.insert"
                            | "struct.extract"
                            | "struct.unpack"
                            | "llvm.store"
                    )
            })
            .collect();
        while flow.changed {
            flow.changed = false;
            {
                for &op in &relevant {
                    let d = module.op(op);
                    // what a loop is given reaches its body and its results, and what the body yields comes round
                    if !d.regions.is_empty() {
                        for (from, to) in self.region_flow(op) {
                            if let Some(&k) = flow.kinds.get(&from) {
                                flow.kind(
                                    to,
                                    k,
                                    PassLoc::Op(op),
                                    rep::Origin::BlockArg {
                                        from,
                                        mode: k.label(),
                                    },
                                );
                            }
                            if let Some(l) = flow.leaves.get(&from).cloned() {
                                flow.set_leaves(to, l);
                            }
                            if let Some(l) = flow.loans.get(&from).cloned() {
                                flow.set_loans(to, Some(from), l);
                            }
                        }
                    }
                    match module.get_string(d.name) {
                        // static / external memory: shared, read and written, never freed or given away
                        "memref.get_global" | "memref.from_ptr" => {
                            if let Some(&(r, _)) = d.results.first() {
                                flow.kind(r, Kind::Alias, PassLoc::Op(op), rep::Origin::Global);
                            }
                        }
                        "memref.alloc" | "memref.alloca" | "memref.realloc" | "bufferization.clone" => {
                            if let Some(&(r, _)) = d.results.first() {
                                let heap = module.get_string(d.name) != "memref.alloca";
                                let kind = if heap { Kind::Owned } else { Kind::Stack };
                                let why = if heap {
                                    rep::Origin::Alloc
                                } else {
                                    rep::Origin::Alloca { func: f }
                                };
                                flow.kind(r, kind, PassLoc::Op(op), why);
                            }
                        }
                        // a call through a function value is passed the context (unless it is a contextless function's): what it returns
                        // that stores an allocator holds what the context holds
                        "func.call_indirect" => {
                            self.scratch_results(&mut flow, op);
                            if Matchers::new(module, self.ctx).attr(op, "contextless").is_none() {
                                for &(r, _) in &d.results {
                                    if self.holds_allocator(module.value(r).ty, 0) {
                                        let held = self.context_loans(f, &flow, op);
                                        flow.set_loans(r, None, held);
                                    }
                                }
                            }
                        }
                        "func.call" => {
                            self.scratch_results(&mut flow, op);
                            self.handed_back_closures(&mut flow, op);
                            let sig = self.sig_of(op);
                            for (i, &(r, _)) in d.results.iter().enumerate() {
                                // what it returns stores the allocator it was given through the context: it holds what the context holds of it
                                // (a bare handle that says which parameter it views, `a.asDyn(..)`, is that one and not the context's)
                                let viewed = self.is_dyn_handle(module.value(r).ty)
                                    && sig.and_then(|s| s.result_holds.get(i)).is_some_and(|h| !h.is_empty());
                                if !viewed && self.holds_allocator(module.value(r).ty, 0) {
                                    let held = self.context_loans(f, &flow, op);
                                    flow.set_loans(r, None, held);
                                }
                                let whole = sig.and_then(|s| s.results.get(i).copied().flatten());
                                let paths: &[(String, Mode)] = sig
                                    .and_then(|s| s.result_paths.get(i))
                                    .map_or(&[], |p| p.as_slice());
                                if whole.is_none() && paths.is_empty() {
                                    if sig
                                        .and_then(|s| s.result_holds.get(i))
                                        .is_some_and(|h| !h.is_empty())
                                    {
                                        let held: Loans = self
                                            .call_loans(&flow, op, i, false, "")
                                            .into_iter()
                                            .map(|l| (String::new(), l))
                                            .collect();
                                        flow.set_loans(r, d.operands.first().map(|u| u.value), held);
                                    }
                                    continue;
                                }
                                let ty = module.value(r).ty;
                                // each buffer in the result, with its mode
                                let mut modes: Vec<(String, Mode)> = Vec::new();
                                if holds(module, self.ctx, ty) {
                                    let mut found = Vec::new();
                                    leaf_paths(module, self.ctx, ty, "", &mut found, 0);
                                    modes = found
                                        .into_iter()
                                        .filter_map(|p| leaf_mode(paths, whole, &p).map(|m| (p, m)))
                                        .collect();
                                } else if let Some(m) = whole {
                                    modes.push((String::new(), m));
                                }
                                if modes.is_empty() {
                                    continue;
                                }
                                let kind = if modes.iter().any(|(_, m)| *m == Mode::Own) {
                                    Kind::Owned
                                } else if modes.iter().any(|(_, m)| *m == Mode::Borrow) {
                                    Kind::Borrowed
                                } else {
                                    Kind::of(modes[0].1)
                                };
                                let shown = whole
                                    .or(paths.first().map(|(_, m)| *m))
                                    .map_or("", Mode::name);
                                flow.kind(
                                    r,
                                    kind,
                                    PassLoc::Op(op),
                                    rep::Origin::CallResult {
                                        callee: self.callee_op(op),
                                        mode: shown,
                                    },
                                );
                                if holds(module, self.ctx, ty) {
                                    flow.set_leaves(
                                        r,
                                        modes
                                            .iter()
                                            .map(|(p, m)| (p.clone(), Kind::of(*m)))
                                            .collect(),
                                    );
                                }
                                // a view the callee returns is taken from what it was lent
                                let mut held: Loans = Vec::new();
                                for (path, mode) in &modes {
                                    if matches!(mode, Mode::Borrow | Mode::Mut) {
                                        held.extend(
                                            self.call_loans(&flow, op, i, *mode == Mode::Mut, path)
                                                .into_iter()
                                                .map(|l| (path.clone(), l)),
                                        );
                                    }
                                }
                                flow.set_loans(r, d.operands.first().map(|u| u.value), held);
                            }
                        }
                        // the lifetime is given up: what is left is a view that is never freed
                        "memref.leak" => {
                            if let (Some(u), Some(&(r, _))) =
                                (d.operands.first(), d.results.first())
                            {
                                flow.kind(
                                    r,
                                    Kind::Leaked,
                                    PassLoc::Op(op),
                                    rep::Origin::Leaked { from: u.value },
                                );
                            }
                        }
                        // a view of one field: it can be written (unless the whole is read only) but not freed
                        "memref.field" => {
                            if let (Some(u), Some(&(r, _))) =
                                (d.operands.first(), d.results.first())
                            {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) {
                                        Kind::Exclusive
                                    } else {
                                        k
                                    };
                                    let field =
                                        field_name(module, self.ctx, op).unwrap_or_default();
                                    flow.kind(
                                        r,
                                        view,
                                        PassLoc::Op(op),
                                        rep::Origin::Field {
                                            from: u.value,
                                            field,
                                            mode: view.label(),
                                        },
                                    );
                                    let (root, path) = flow.place(module, self.ctx, r);
                                    let exclusive =
                                        view == Kind::Exclusive && !self.only_read(r, get_uses(), 0);
                                    flow.set_loans(
                                        r,
                                        Some(u.value),
                                        vec![(
                                            String::new(),
                                            Loan {
                                                root,
                                                path,
                                                exclusive,
                                                ends_only: false,
                                            },
                                        )],
                                    );
                                }
                            }
                        }
                        // Pure pointer arithmetic / casts: propagate kind & parent so `llvm.load`,
                        // `llvm.store`, `func.call`, and `func.return` see the root and kind via
                        // `place_of`, without creating a persistent loan that breaks GVN CSE of GEPs.
                        "memref.as_ptr"
                        | "llvm.getelementptr"
                        | "llvm.bitcast"
                        | "llvm.addrspacecast" => {
                            if let (Some(u), Some(&(r, _))) =
                                (d.operands.first(), d.results.first())
                            {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) {
                                        Kind::Exclusive
                                    } else {
                                        k
                                    };
                                    flow.kind(
                                        r,
                                        view,
                                        PassLoc::Op(op),
                                        rep::Origin::Window {
                                            from: u.value,
                                            mode: view.label(),
                                        },
                                    );
                                    flow.parent.entry(r).or_insert(u.value);
                                }
                            }
                        }
                        // a window is a view of part of the buffer: written to like the whole, freed never
                        "memref.subview"
                        | "memref.collapse_shape"
                        | "memref.expand_shape"
                        | "memref.transpose"
                        | "memref.reshape"
                        | "memref.reinterpret_cast"
                        | "memref.view"
                        | "memref.assume_alignment"
                        | "memref.extract_strided_metadata" => {
                            if let (Some(u), Some(&(r, _))) =
                                (d.operands.first(), d.results.first())
                            {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) {
                                        Kind::Exclusive
                                    } else {
                                        k
                                    };
                                    flow.kind(
                                        r,
                                        view,
                                        PassLoc::Op(op),
                                        rep::Origin::Window {
                                            from: u.value,
                                            mode: view.label(),
                                        },
                                    );
                                    let (root, path) = flow.place(module, self.ctx, r);
                                    let exclusive =
                                        view == Kind::Exclusive && !self.only_read(r, get_uses(), 0);
                                    if view != Kind::Alias {
                                        flow.set_loans(
                                            r,
                                            Some(u.value),
                                            vec![(
                                                String::new(),
                                                Loan {
                                                    root,
                                                    path,
                                                    exclusive,
                                                    ends_only: false,
                                                },
                                            )],
                                        );
                                    }
                                }
                            }
                        }
                        // a buffer loaded from memory: borrowed from the slot, or moved out of it
                        "memref.load" => {
                            let operands: Vec<ValueId> =
                                d.operands.iter().map(|u| u.value).collect();
                            let (Some(&container), Some(&(r, _))) =
                                (operands.first(), d.results.first())
                            else {
                                continue;
                            };
                            let Some(slot) = self.slot_of(container, &operands[1..]) else {
                                continue;
                            };
                            let Some(&root_kind) = flow.kinds.get(&slot.root) else {
                                continue;
                            };
                            if !matches!(
                                root_kind,
                                Kind::Owned | Kind::Stack | Kind::Borrowed | Kind::Exclusive
                            ) {
                                continue;
                            }
                            let mode = self.load_mode(op);
                            // memory that is someone else's is not emptied: what is loaded from it is a view
                            let ours = matches!(root_kind, Kind::Owned | Kind::Stack);
                            let kind = match mode {
                                Mode::Own if ours => Kind::Owned,
                                Mode::Mut if root_kind != Kind::Borrowed => Kind::Exclusive,
                                _ => Kind::Borrowed,
                            };
                            let why = rep::Origin::Slot {
                                from: container,
                                mode: kind.label(),
                            };
                            let rty = module.value(r).ty;
                            let exclusive = kind == Kind::Exclusive;
                            let base = slot.text();
                            let in_memory: Loans =
                                flow.loans.get(&slot.root).cloned().unwrap_or_default();
                            let stored = |leaf: &str| -> Vec<Loan> {
                                let key = join(&base, leaf);
                                in_memory
                                    .iter()
                                    .filter(|(k, _)| {
                                        k.strip_prefix('@').is_some_and(|k| keys_overlap(k, &key))
                                    })
                                    .map(|(_, l)| l.clone())
                                    .collect()
                            };
                            let paths: Vec<String> = if ownable(self.module, self.ctx, rty.base()) {
                                vec![String::new()]
                            } else if holds(module, self.ctx, rty) {
                                self.slot_leaves(rty)
                            } else {
                                continue;
                            };
                            if ownable(self.module, self.ctx, rty.base()) || kind == Kind::Owned {
                                flow.kind(r, kind, PassLoc::Op(op), why.clone());
                            }
                            if !ownable(self.module, self.ctx, rty.base()) {
                                flow.kind(r, kind, PassLoc::Op(op), why);
                                flow.set_leaves(
                                    r,
                                    paths.iter().map(|p| (p.clone(), kind)).collect(),
                                );
                            }
                            // a view of the slot, or of what was stored in it if the slot holds a view
                            let mut held: Loans = Vec::new();
                            for p in &paths {
                                let stored_loans = stored(p);
                                if !stored_loans.is_empty() {
                                    // The slot holds a view into another root; loading that view copies its
                                    // descriptor and borrows from the underlying root(s), not from the slot itself.
                                    held.extend(stored_loans.into_iter().map(|l| (p.clone(), l)));
                                } else if kind != Kind::Owned && !self.is_raw_pointer_leaf(rty, p) {
                                    // (a raw pointer read out of a struct is a copy of an address: it views nothing of the slot)
                                    held.push((
                                        p.clone(),
                                        Loan {
                                            root: slot.root,
                                            path: slot
                                                .path
                                                .iter()
                                                .cloned()
                                                .chain(segments(p))
                                                .collect(),
                                            exclusive,
                                            ends_only: false,
                                        },
                                    ));
                                }
                            }
                            flow.set_loans(r, Some(container), held);
                        }
                        "dyn.call" => self.scratch_results(&mut flow, op),
                        "llvm.load" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                let rty = module.value(r).ty;
                                let is_dyn = self.is_dyn_handle(rty);
                                if flow.loans.is_empty() && !is_dyn {
                                    continue;
                                }
                                let is_view = is_dyn || self.is_view_ty(rty, 0);
                                let memory = flow.place(module, self.ctx, u.value).0;
                                let mut held: Loans = flow
                                    .loans
                                    .get(&memory)
                                    .into_iter()
                                    .flatten()
                                    .filter(|(k, l)| k.starts_with('@') && (is_view || l.ends_only))
                                    .map(|(_, l)| (String::new(), l.clone()))
                                    .collect();
                                // a `Dyn` handle read out of memory nothing here put it in (`context.temp`, from the caller's context):
                                // it is a view of what that place points at, and the place is what two reads of it have in common
                                if is_dyn && held.is_empty() {
                                    let (root, path) = flow.place(module, self.ctx, u.value);
                                    // (only memory reached through a pointer the context analysis followed: a handle read out of any other
                                    // struct is whatever the struct holds)
                                    if self.pointees.borrow().contains_key(&root) {
                                        for root in self.roots_of(root) {
                                            held.push((String::new(), Loan { root, path: path.clone(), exclusive: false, ends_only: false }));
                                        }
                                    }
                                }
                                if !held.is_empty() {
                                    flow.set_loans(r, None, held);
                                }
                            }
                        }
                        // a view stored in memory: the memory holds its loan for as long as it lives
                        "memref.store" => {
                            let operands: Vec<ValueId> =
                                d.operands.iter().map(|u| u.value).collect();
                            let (Some(&v), Some(&container)) = (operands.first(), operands.get(1))
                            else {
                                continue;
                            };
                            let Some(slot) = self.slot_of(container, &operands[2..]) else {
                                continue;
                            };
                            let mut brought: Loans =
                                flow.loans.get(&v).cloned().unwrap_or_default();
                            if brought.is_empty() {
                                if let Some(&k @ (Kind::Borrowed | Kind::Exclusive)) =
                                    flow.kinds.get(&v)
                                {
                                    let (root, path) = flow.place(module, self.ctx, v);
                                    brought.push((
                                        String::new(),
                                        Loan {
                                            root,
                                            path,
                                            exclusive: k == Kind::Exclusive,
                                            ends_only: false,
                                        },
                                    ));
                                }
                            }
                            if brought.is_empty() {
                                continue;
                            }
                            let base = slot.text();
                            let mut merged =
                                flow.loans.get(&slot.root).cloned().unwrap_or_default();
                            for (leaf, l) in brought {
                                let key = format!("@{}", join(&base, &leaf));
                                if !merged.iter().any(|(k, m)| *k == key && *m == l) {
                                    merged.push((key, l));
                                }
                            }
                            flow.set_loans(slot.root, None, merged);
                        }
                        "memref.cast" => {
                            if let (Some(u), Some(&(r, _))) =
                                (d.operands.first(), d.results.first())
                            {
                                if let Some(&k) = flow.kinds.get(&u.value) {
                                    flow.kind(
                                        r,
                                        k,
                                        PassLoc::Op(op),
                                        rep::Origin::Cast {
                                            from: u.value,
                                            mode: k.label(),
                                        },
                                    );
                                    // the same object: what the operand holds, the result holds, and neither waits for the other
                                    let held =
                                        flow.loans.get(&u.value).cloned().unwrap_or_default();
                                    flow.set_loans(r, None, held);
                                }
                            }
                        }
                        "struct.make" | "struct.insert" | "struct.extract" | "struct.unpack" => {
                            self.aggregate_flow(op, &mut flow);
                        }
                        _ => {}
                    }
                    if matches!(module.get_string(d.name), "llvm.store" | "func.call") {
                        for (memory, brought) in self.stored_views(op, &flow.kinds, &flow.loans) {
                            let merged = brought.into_iter().map(|l| ("@".to_owned(), l)).collect();
                            flow.set_loans(memory, None, merged);
                        }
                    }
                    for succ in &d.successors {
                        for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                            if let Some(&k) = flow.kinds.get(&used.value) {
                                flow.kind(
                                    *arg,
                                    k,
                                    PassLoc::Block(succ.block),
                                    rep::Origin::BlockArg {
                                        from: used.value,
                                        mode: k.label(),
                                    },
                                );
                            }
                            if let Some(l) = flow.leaves.get(&used.value).cloned() {
                                flow.set_leaves(*arg, l);
                            }
                            if let Some(l) = flow.loans.get(&used.value).cloned() {
                                flow.set_loans(*arg, Some(used.value), l);
                            }
                        }
                    }
                }
            }
        }
        flow
    }

    /// Whether the leaf `path` of a struct of type `ty` is a raw pointer (not the whole value, not a memref).
    fn is_raw_pointer_leaf(&self, ty: TypeId, path: &str) -> bool {
        if path.is_empty() {
            return false;
        }
        let mut at = ty;
        for name in path.split('.') {
            let Some(Type::Struct { fields, .. }) = self.ctx.get_type(at.base()) else {
                return false;
            };
            let Some(field) = fields
                .iter()
                .find(|f| self.module.get_string(f.name) == name)
            else {
                return false;
            };
            at = field.ty;
        }
        matches!(self.ctx.get_type(at.base()), Some(Type::Ptr))
    }

    /// Whether `ty` is the layout of a `Dyn(Trait)` handle: `struct<data: !llvm.ptr, vtable: !llvm.ptr>`.
    pub(super) fn is_dyn_handle(&self, ty: TypeId) -> bool {
        let Some(Type::Struct { fields, .. }) = self.ctx.get_type(ty.base()) else {
            return false;
        };
        matches!(fields.as_slice(), [a, b]
            if self.module.get_string(a.name) == "data"
                && self.module.get_string(b.name) == "vtable"
                && matches!(self.ctx.get_type(a.ty.base()), Some(Type::Ptr))
                && matches!(self.ctx.get_type(b.ty.base()), Some(Type::Ptr)))
    }

    /// Whether a value of `ty` is a view or holds one (a raw pointer is not: nothing is promised of it).
    pub(super) fn is_view_ty(&self, ty: TypeId, depth: u32) -> bool {
        match self.ctx.get_type(ty.base()) {
            Some(Type::Memref { .. }) => true,
            // a `Dyn(Trait)` handle, `{ data, vtable }`: a view of the object behind `data` (a `Box(Dyn)` owns it, and is not this struct)
            _ if self.is_dyn_handle(ty) => true,
            Some(Type::Struct { fields, .. }) if depth < 16 => fields
                .iter()
                .any(|f| self.is_view_ty(f.ty, depth + 1)),
            _ => false,
        }
    }

    /// The loans a borrowing closure (`struct.make %code, %env_alloca`) holds on the locals its
    /// environment captures by reference, and on any loans those locals or by-value captures hold.
    fn closure_loans(&self, op: OpId, flow: &Flow) -> Loans {
        let module = self.module;
        if module.get_string(module.op(op).name) != "struct.make" {
            return Vec::new();
        }
        let def = |v: ValueId| match module.value(v).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => Some(op),
            _ => None,
        };
        let named = |o: OpId| module.get_string(module.op(o).name);
        let [code, environment] = module.op(op).operands.as_slice() else {
            return Vec::new();
        };
        let Some(cast) = def(code.value).filter(|&o| named(o) == "builtin.unrealized_conversion_cast") else {
            return Vec::new();
        };
        if !module
            .op(cast)
            .operands
            .first()
            .and_then(|u| def(u.value))
            .is_some_and(|o| named(o) == "func.constant")
        {
            return Vec::new();
        }
        if !def(environment.value).is_some_and(|o| named(o) == "llvm.alloca") {
            return Vec::new();
        }
        // Collect captured values: either from a whole-struct `struct.make` stored into `environment`,
        // or from placement-init `llvm.store %cap, (llvm.getelementptr %environment[off])` before `op`.
        let mut caps: Vec<ValueId> = Vec::new();
        if let Some(env_val) = self.stored_in(environment.value, op)
            && let Some(env_make) = def(env_val).filter(|&o| named(o) == "struct.make")
        {
            caps.extend(module.op(env_make).operands.iter().skip(1).map(|u| u.value));
        } else {
            let blk = module.op(op).parent;
            let mut cur = module.block(blk).head;
            while cur.is_valid() && cur != op {
                let d = module.op(cur);
                if named(cur) == "llvm.store"
                    && let [val_u, dst_u] = d.operands.as_slice()
                    && let Some(gep) = def(dst_u.value).filter(|&o| named(o) == "llvm.getelementptr")
                    && module.op(gep).operands.first().is_some_and(|u| u.value == environment.value)
                {
                    caps.push(val_u.value);
                }
                cur = d.next;
            }
        }
        if caps.is_empty() {
            return Vec::new();
        }
        let mut out: Loans = Vec::new();
        let mut push_unique = |loan: Loan| {
            if !out.iter().any(|(_, l)| *l == loan) {
                out.push((String::new(), loan));
            }
        };
        for cap in caps {
            let (root, path) = flow.place(module, self.ctx, cap);
            let is_by_ref = matches!(self.ctx.get_type(module.value(cap).ty.base()), Some(Type::Ptr))
                && match module.value(root).def {
                    crate::parser::ir::value::ValueDef::OpResult { op: def_op } => named(def_op) == "llvm.alloca",
                    crate::parser::ir::value::ValueDef::BlockArg { .. } => {
                        matches!(self.ctx.get_type(module.value(root).ty.base()), Some(Type::Ptr))
                    }
                    _ => false,
                };
            if is_by_ref {
                push_unique(Loan {
                    root,
                    path,
                    exclusive: false,
                    ends_only: true,
                });
                if let Some(held) = flow.loans.get(&root) {
                    for (_, l) in held {
                        push_unique(Loan {
                            root: l.root,
                            path: l.path.clone(),
                            exclusive: false,
                            ends_only: true,
                        });
                    }
                }
            }
            if let Some(held) = flow.loans.get(&cap) {
                for (k, l) in held {
                    if !k.starts_with('@') {
                        push_unique(Loan {
                            root: l.root,
                            path: l.path.clone(),
                            exclusive: false,
                            ends_only: true,
                        });
                    }
                }
            }
        }
        out
    }

    /// The loans memory takes on when `v` is put in it: those `v` holds, or one on what it is a view of.
    pub(in crate::parser::passes) fn brought(
        &self,
        kinds: &AHashMap<ValueId, Kind>,
        loans: &AHashMap<ValueId, Loans>,
        v: ValueId,
    ) -> Vec<Loan> {
        let is_view = self.is_view_ty(self.module.value(v).ty, 0);
        if let Some(held) = loans.get(&v) {
            if is_view {
                return held.iter().map(|(_, l)| l.clone()).collect();
            }
            let closure_loans: Vec<Loan> = held
                .iter()
                .filter(|(k, l)| !k.starts_with('@') && l.ends_only)
                .map(|(_, l)| l.clone())
                .collect();
            if !closure_loans.is_empty() {
                return closure_loans;
            }
        }
        if !is_view {
            return Vec::new();
        }
        match kinds.get(&v) {
            Some(&k @ (Kind::Borrowed | Kind::Exclusive)) => {
                let (root, path) = place_with(loans, self.module, self.ctx, v);
                vec![Loan {
                    root,
                    path,
                    exclusive: k == Kind::Exclusive,
                    ends_only: false,
                }]
            }
            _ => Vec::new(),
        }
    }

    /// The views `op` puts in memory it is given: each memory with the loans it takes on. A store
    /// through a pointer does, and a call whose callee keeps one argument in another.
    pub(super) fn stored_views(
        &self,
        op: OpId,
        kinds: &AHashMap<ValueId, Kind>,
        loans: &AHashMap<ValueId, Loans>,
    ) -> Vec<(ValueId, Vec<Loan>)> {
        let module = self.module;
        let d = module.op(op);
        let name = module.get_string(d.name);
        // Fast path for `llvm.store`: check if the stored value carries any views before calling `place_with`.
        let keeps = name == "func.call";
        let pairs: smallvec::SmallVec<[(usize, usize, bool); 2]> = match name {
            "llvm.store" => smallvec::smallvec![(1, 0, true)],
            "func.call" => {
                let Some(f) = self.callee_op(op) else {
                    return Vec::new();
                };
                if !self.inferred().keeps.contains_key(&f) {
                    return Vec::new();
                }
                self.kept(f).into_iter().collect()
            }
            _ => return Vec::new(),
        };
        let mut found = Vec::new();
        for (into, from, view) in pairs {
            let (Some(to), Some(u)) = (d.operands.get(into), d.operands.get(from)) else {
                continue;
            };
            let brought_all = match loans.get(&u.value) {
                // (a value handed over in memory: what that memory holds)
                Some(held) if keeps && view => held.iter().map(|(_, l)| l.clone()).collect(),
                _ if view => self.brought(kinds, loans, u.value),
                // no view is put there: only what a closure borrows goes with it
                _ => self.closure_borrows(loans, u.value).cloned().collect(),
            };
            if brought_all.is_empty() {
                continue;
            }
            // a pointer taken from a slot, or handed back by a call, may point at several things: the store is into each of them
            // (only for an allocator handle, which is what the context holds: any other store is into the memory its pointer names)
            let own = place_with(loans, module, self.ctx, to.value).0;
            let memories: smallvec::SmallVec<[ValueId; 2]> = if self.is_dyn_handle(module.value(u.value).ty) {
                let known = self.roots_of(to.value);
                if known.len() == 1 && known[0] != own {
                    smallvec::smallvec![own]
                } else {
                    known.into_iter().collect()
                }
            } else {
                smallvec::smallvec![own]
            };
            for memory in memories {
                let mut brought = brought_all.clone();
                // a loan on a slot that a buffer goes through is not a view of the slot's own storage
                brought.retain(|l| l.root != memory && !self.container_of_buffers(module.value(l.root).ty));
                if !brought.is_empty() {
                    found.push((memory, brought));
                }
            }
        }
        found
    }

    /// Whether a value of `ty` can point at memory.
    pub(in crate::parser::passes) fn can_point(&self, ty: TypeId) -> bool {
        crate::parser::passes::place_infer::can_point(self.ctx, ty, 0)
    }

    /// What each function and call takes from, ends or divides, worked out once when a rule asks.
    pub(in crate::parser::passes) fn inferred(&self) -> &crate::parser::passes::place_infer::Inferred {
        self.inferred.get_or_init(|| crate::parser::passes::place_infer::infer(self.module, self.ctx))
    }

    /// The value last stored in the slot `slot` among the ops written before `before` in its block.
    pub(in crate::parser::passes) fn stored_in(&self, slot: ValueId, before: OpId) -> Option<ValueId> {
        let module = self.module;
        let block = module.op(before).parent;
        let mut found = None;
        for op in module.block_ops(block) {
            if op == before {
                break;
            }
            let d = module.op(op);
            if module.get_string(d.name) == "llvm.store" && d.operands.get(1).is_some_and(|u| u.value == slot) {
                found = d.operands.first().map(|u| u.value);
            }
        }
        found
    }

    /// Whether the function `f` says `word` of itself (`@semantics`).
    pub(in crate::parser::passes) fn says(&self, f: OpId, word: &str) -> bool {
        matches!(Matchers::new(self.module, self.ctx).attr(f, "semantics"),
            Some(AttrValue::Str(s, _)) if self.module.get_string(*s).split(',').any(|w| w == word))
    }

    /// Which parameters of `f` are kept in the memory another is: `(into, from)`. Only what the caller lends to be written
    /// (`inout`, `out`) keeps anything: what goes where a large result is wanted is the result, not kept.
    pub(super) fn kept(&self, f: OpId) -> Vec<(usize, usize, bool)> {
        let Some(sig) = self.sigs.get(&f) else { return Vec::new() };
        let lent = |into: usize, view: bool| match sig.result_slot.get(into) {
            Some(&true) => !view,
            _ => matches!(sig.params.get(into), Some(Some(Mode::Mut | Mode::Out))),
        };
        self.inferred().keeps.get(&f).into_iter().flatten().copied().filter(|&(into, _, view)| lent(into, view)).collect()
    }

    /// The results of a call that can reach a function handing out scratch memory are in the caller's scratch memory too: they
    /// hold a loan of the context the call is given, which `reset` and `rewind` end.
    /// What a closure that the value `v` is, or that the slot `v` hands over, borrows. (A slot's own entries are those of
    /// what it holds, whatever their key.)
    pub(in crate::parser::passes) fn closure_borrows<'l>(&self, loans: &'l AHashMap<ValueId, Loans>, v: ValueId) -> impl Iterator<Item = &'l Loan> {
        let slot = self.is_local_slot(v);
        loans.get(&v).into_iter().flat_map(|l| l.iter()).filter(move |(k, l)| l.ends_only && (slot || !k.starts_with('@'))).map(|(_, l)| l)
    }

    /// A closure the callee hands back in its result (`Holder(f)`) takes what it borrows with it.
    fn handed_back_closures(&self, flow: &mut Flow, call: OpId) {
        let d = self.module.op(call);
        // only a result that can hold one, of a call that is given one that borrows
        if !d.results.iter().any(|&(r, _)| self.can_point(self.module.value(r).ty))
            || !d.operands.iter().any(|u| self.closure_borrows(&flow.loans, u.value).next().is_some())
        {
            return;
        }
        let Some(back) = self.inferred().handed_back.get(&call) else { return };
        let held: Loans = back
            .iter()
            .filter_map(|&i| d.operands.get(i))
            .flat_map(|u| self.closure_borrows(&flow.loans, u.value))
            .map(|l| (String::new(), l.clone()))
            .collect();
        if held.is_empty() {
            return;
        }
        for &(r, _) in &d.results {
            if self.can_point(self.module.value(r).ty) {
                flow.set_loans(r, None, held.clone());
            }
        }
    }

    fn scratch_results(&self, flow: &mut Flow, call: OpId) {
        let Some(reached) = self.scratch.calls.get(&call) else { return };
        if !reached.iter().any(|t| self.in_scratch().contains(t)) {
            return;
        }
        let Some(context) = self.module.op(call).operands.last().map(|u| u.value) else { return };
        let held: Loans = self
            .roots_of(context)
            .into_iter()
            .map(|root| (String::new(), Loan { root, path: Vec::new(), exclusive: false, ends_only: false }))
            .collect();
        for &(r, _) in &self.module.op(call).results {
            flow.set_loans(r, None, held.clone());
        }
    }

    /// Which of the candidates do hand out scratch memory: their results hold something of the context.
    fn in_scratch(&self) -> &AHashSet<OpId> {
        self.in_scratch.get_or_init(|| {
            if self.scratch.candidates.is_empty() {
                return AHashSet::new();
            }
            let of_context = &self.inferred().of_context;
            self.scratch.candidates.iter().copied().filter(|f| of_context.contains(f)).collect()
        })
    }

    /// What the context tree and place tree find across the module.
    fn region_findings(&self) -> &[crate::parser::passes::region_tree::Finding] {
        self.threads.get_or_init(|| crate::parser::passes::region_tree::check(self.module, self.ctx, self.in_scratch(), self.inferred))
    }

    /// Works out everything that is found once for the whole module.
    pub(super) fn module_findings(&self) {
        self.inferred();
        self.region_findings();
    }

    pub(super) fn function(&self, f: OpId, out: &mut Vec<rep::Report>) {
        let module = self.module;
        let data = module.op(f);
        let [region] = data.regions.as_slice() else {
            return;
        };
        let blocks: Vec<BlockId> = module.region(*region).blocks.to_vec();
        let Some(&entry) = blocks.first() else { return };
        let sig = self.sigs.get(&f).cloned().unwrap_or_default();

        let flow = self.flow_of(f, entry, &sig);
        let Flow {
            kinds,
            leaves,
            origin,
            loans,
            parent,
            ..
        } = flow;
        if let Some(text) = &self.explain {
            text.borrow_mut()
                .push_str(&self.facts(f, &kinds, &leaves, &loans, &origin));
        }

        let mut start = State::default();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            if kinds.get(arg) == Some(&Kind::Owned) {
                start.live.insert(*arg);
            }
            if *mode == Some(Mode::Out) {
                start.uninit.insert(*arg);
            }
        }

        for (v, held) in &loans {
            // only memory a caller lends (`inout`, `in`) can arrive holding a view. An `out` parameter is
            // uninitialized, and a pointer with no mode (the result slot a pass adds) promises nothing: each holds a
            // view only from where one is stored in it
            let lent = module
                .block(entry)
                .args
                .iter()
                .position(|a| a == v)
                .is_some_and(|i| matches!(sig.params.get(i), Some(Some(Mode::Mut | Mode::Borrow))));
            if lent && held.iter().all(|(k, _)| k.starts_with('@')) {
                std::rc::Rc::make_mut(&mut start.holding)
                    .insert(*v, held.iter().map(|(_, l)| l.clone()).collect());
            }
        }
        let env = Env {
            checks: self,
            holding_at: std::cell::RefCell::new(AHashMap::new()),
            params: &module.block(entry).args,
            kinds: &kinds,
            leaves: &leaves,
            loans: &loans,
            origin: &origin,
            sig: &sig,
        };
        let run = env.run_cfg(&blocks, &start, Some(out));
        // a block that takes an owned value must be given one on every path into it
        for &b in &blocks {
            let tail = module.block_tail(b);
            if !tail.is_valid() || !run.reached.contains(&b) {
                continue;
            }
            for succ in &module.op(tail).successors {
                for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                    if kinds.get(arg) == Some(&Kind::Owned)
                        && kinds.get(&used.value) != Some(&Kind::Owned)
                    {
                        let mut r = report(
                            rep::Kind::MixedOwnership {
                                value: *arg,
                                given: used.value,
                            },
                            PassLoc::Op(tail),
                        );
                        r.labels.push((
                            rep::Role::Given { value: used.value },
                            PassLoc::Value(used.value),
                        ));
                        out.push(r);
                    }
                }
            }
        }
        out.extend(self.region_findings().iter().filter(|x| x.func == f).map(crate::parser::passes::region_tree::report));
        let holding_at = env.holding_at.take();
        crate::parser::passes::place_tree::check_function(
            self,
            f,
            &blocks,
            &kinds,
            &loans,
            &parent,
            &origin,
            &sig,
            &module.block(entry).args,
            &holding_at,
            out,
        );
    }

    /// The memory `op` uses, and how: shared (read, borrowed) or exclusive (written, moved, freed, lent mutably).
    pub(in crate::parser::passes) fn accesses(
        &self,
        op: OpId,
        kinds: &AHashMap<ValueId, Kind>,
        loans: &AHashMap<ValueId, Loans>,
    ) -> smallvec::SmallVec<[Access; 2]> {
        let module = self.module;
        let data = module.op(op);
        if data.operands.is_empty() || self.is_unchecked(op) {
            return smallvec::SmallVec::new();
        }
        let name = module.get_string(data.name);
        if !matches!(
            name,
            "func.call"
                | "dyn.call"
                | "memref.load"
                | "vector.load"
                | "vector.transfer_read"
                | "llvm.load"
                | "vector.store"
                | "vector.transfer_write"
                | "llvm.store"
                | "llvm.intr.memcpy"
                | "llvm.intr.memmove"
                | "llvm.intr.memset"
                | "memref.store"
                | "memref.copy"
                | "memref.atomic_rmw"
                | "memref.generic_atomic_rmw"
                | "memref.dma_start"
                | "memref.realloc"
                | "memref.dealloc"
                | "memref.field"
                | "memref.subview"
                | "memref.collapse_shape"
                | "memref.expand_shape"
                | "memref.transpose"
                | "memref.reshape"
                | "memref.reinterpret_cast"
                | "memref.view"
                | "memref.assume_alignment"
                | "memref.extract_strided_metadata"
                | "memref.as_ptr"
                | "llvm.getelementptr"
                | "llvm.bitcast"
                | "llvm.addrspacecast"
                | "struct.make"
                | "struct.insert"
                | "struct.extract"
                | "struct.unpack"
                | "scf.for"
                | "affine.for"
                | "scf.parallel"
                | "scf.while"
                | "scf.yield"
                | "affine.yield"
                | "target.yield"
                | "scf.reduce"
                | "scf.forall.in_parallel"
                | "memref.atomic_yield"
                | "scf.condition"
                | "func.return"
        ) {
            return smallvec::SmallVec::new();
        }
        let operands: smallvec::SmallVec<[ValueId; 4]> = data.operands.iter().map(|u| u.value).collect();
        let at = |index: usize, exclusive: bool, what: &'static str| -> Option<Access> {
            let value = *operands.get(index)?;
            Some(Access {
                value,
                index,
                place: place_with(loans, module, self.ctx, value),
                exclusive,
                ends: matches!(what, "moved" | "freed" | "dropped"),
                what,
            })
        };
        // through `container[indices]`: the element when the memory is an array
        let element = |container: usize,
                       from: usize,
                       exclusive: bool,
                       what: &'static str|
         -> Option<Access> {
            let value = *operands.get(container)?;
            let mut place = place_with(loans, module, self.ctx, value);
            let indices = operands.get(from..).unwrap_or(&[]);
            if !indices.is_empty() {
                place.1.push(self.index_text(indices));
                place.1 = compose_windows(place.1);
            }
            Some(Access {
                value,
                index: container,
                place,
                exclusive,
                ends: matches!(what, "moved" | "freed" | "dropped"),
                what,
            })
        };
        let owned = |i: usize| {
            operands
                .get(i)
                .is_some_and(|v| kinds.get(v) == Some(&Kind::Owned))
        };
        let mut found: smallvec::SmallVec<[Option<Access>; 4]> = smallvec::SmallVec::new();
        match name {
            "func.call" => {
                let sig = self.sig_of(op);
                let callee = self.callee_op(op);
                let is_drop = callee.is_some_and(|f| {
                    let s = module.get_ident(module.op(f).sym_name);
                    s.starts_with("drop$") || s.starts_with("drop_glue$")
                });
                let ends_loans = sig.is_some_and(|s| s.ends_loans);
                for i in 0..operands.len() {
                    // a struct with modes on its fields: exclusive if the callee takes or changes any of them
                    if let Some(paths) = sig
                        .and_then(|s| s.param_paths.get(i))
                        .filter(|p| !p.is_empty())
                    {
                        let whole = sig.and_then(|s| s.params.get(i).copied().flatten());
                        let takes = paths
                            .iter()
                            .map(|(_, m)| *m)
                            .chain(whole)
                            .any(|m| m == Mode::Own);
                        let changes = paths
                            .iter()
                            .map(|(_, m)| *m)
                            .chain(whole)
                            .any(|m| matches!(m, Mode::Mut | Mode::Out));
                        found.push(if takes {
                            at(i, true, "moved")
                        } else if changes {
                            at(i, true, "written")
                        } else {
                            at(i, false, "read")
                        });
                        continue;
                    }
                    let mut acc = match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => at(i, true, "moved"),
                        // `@loans(keep)`: the callee changes values but never moves or frees what a loan points at,
                        // so the argument conflicts only with an exclusive loan
                        Some(Mode::Mut) if sig.is_some_and(|s| s.keeps_loans || s.no_resize.contains(&i)) => at(i, false, "read"),
                        Some(Mode::Mut) if i == 0 && is_drop => at(i, true, "dropped"),
                        Some(Mode::Mut | Mode::Out) => {
                            let mut a = at(i, true, "written");
                            if let Some(ref mut a) = a {
                                if ends_loans || callee.is_some_and(|f| self.inferred().ends(f, i)) {
                                    a.ends = true;
                                }
                                if callee.is_some_and(|f| self.inferred().reallocates(f, i)) {
                                    a.what = "reallocated";
                                }
                            }
                            a
                        }
                        Some(Mode::Borrow) | None => at(i, false, "read"),
                        // shared with others, and the callee promises nothing: there is nothing to hold it to
                        Some(Mode::Alias) => None,
                    };
                    if let Some(ref mut a) = acc
                        && a.place.1.is_empty()
                        && let Some((base, off)) = static_gep_offset(module, self.ctx, a.value)
                        && base == a.place.0
                        && let Some(sz) = self.call_param_dereferenceable(op, i)
                    {
                        a.place.1.push(byte_window_segment(off, sz));
                    }
                    found.push(acc);
                }
            }
            // a call through `Dyn(Trait)`: the implementation is not known, so what the trait says of the method is all there is. Its
            // receiver is operand 0 (the data pointer), lent as the method's `self` mode says; `@loans(keep)` and `no_resize` on `self`
            // make a write through it a shared access.
            "dyn.call" => {
                let text = |key: &str| match Matchers::new(module, self.ctx).attr(op, key) {
                    Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                    _ => None,
                };
                let has = |key: &str, word: &str| text(key).is_some_and(|t| t.split(|c| c == ',' || c == ';').any(|w| w == word));
                let keeps = text("loans").as_deref() == Some("keep") || has("semantics", "writes_elements") || has("no_resize", "0");
                let (exclusive, what) = match text("recv").as_deref() {
                    Some("mut") if keeps => (false, "read"),
                    Some("mut") => (true, "written"),
                    Some("own") if owned(0) => (true, "moved"),
                    Some(_) => (false, "read"),
                    None => {
                        found.push(None);
                        return found.into_iter().flatten().collect();
                    }
                };
                // the receiver is the data pointer taken out of a `Dyn` handle: the call is an access to the object the handle is a view of
                let handle = match operands.first().map(|&v| module.value(v).def) {
                    Some(crate::parser::ir::value::ValueDef::OpResult { op: taken, .. })
                        // (`dynData(handle)`, which is passed the context too)
                        if module.get_string(module.op(taken).name) == "func.call"
                            && module.op(taken).operands.len() == 1 + usize::from(self.context_operand(taken).is_some()) =>
                    {
                        Some(module.op(taken).operands[0].value)
                    }
                    _ => None,
                };
                // only a method that ends loans (`rewind`, `reset`) is an access to the object behind the handle: that is what has to
                // meet the loans others hold of it. Any other call through a handle is the handle's own business (`alloc`, `resize`).
                let ends_loans = text("loans").as_deref() == Some("end");
                match handle.filter(|_| ends_loans).and_then(|h| loans.get(&h).map(|held| (h, held))) {
                    Some((_, held)) if !held.is_empty() => {
                        for (_, l) in held {
                            found.push(Some(Access {
                                // the object itself, so what holds a loan of it (the handle, a container made from it) is another party
                                value: l.root,
                                index: 0,
                                place: (l.root, l.path.clone()),
                                exclusive,
                                ends: true,
                                what,
                            }));
                        }
                    }
                    _ => {
                        found.push(at(0, exclusive, what));
                    }
                }
            }
            "memref.load" => found.push(match self.load_mode(op) {
                Mode::Own => element(0, 1, true, "moved"),
                Mode::Mut => element(0, 1, true, "lent mutably"),
                _ => element(0, 1, false, "read"),
            }),
            "vector.load" | "vector.transfer_read" => found.push(element(0, 1, false, "read")),
            "llvm.load" => {
                use crate::parser::ir::layout::{Rules, layout_for};
                let mut acc = at(0, false, "read");
                if let Some(ref mut a) = acc
                    && a.place.1.is_empty()
                    && let Some((base, off)) = static_gep_offset(module, self.ctx, a.value)
                    && base == a.place.0
                    && let Some(&(r, _)) = data.results.first()
                    && let Some(sz) = layout_for(Rules::of(&module.target), self.ctx, module.value(r).ty.base())
                        .and_then(|l| i64::try_from(l.size).ok())
                    && sz > 0
                {
                    a.place.1.push(byte_window_segment(off, sz));
                }
                found.push(acc);
            }
            "vector.store" | "vector.transfer_write" => found.push(element(1, 2, true, "written")),
            "llvm.store" => {
                use crate::parser::ir::layout::{Rules, layout_for};
                found.push(if owned(0) {
                    at(0, true, "moved")
                } else {
                    at(0, false, "read")
                });
                let mut acc = at(1, true, "written");
                if let Some(ref mut a) = acc
                    && a.place.1.is_empty()
                    && let Some((base, off)) = static_gep_offset(module, self.ctx, a.value)
                    && base == a.place.0
                    && let Some(&val) = operands.first()
                    && let Some(sz) = layout_for(Rules::of(&module.target), self.ctx, module.value(val).ty.base())
                        .and_then(|l| i64::try_from(l.size).ok())
                    && sz > 0
                {
                    a.place.1.push(byte_window_segment(off, sz));
                }
                found.push(acc);
            }
            "llvm.intr.memcpy" | "llvm.intr.memmove" => {
                found.push(at(0, true, "written"));
                found.push(at(1, false, "read"));
            }
            "llvm.intr.memset" => found.push(at(0, true, "written")),
            "memref.store" => {
                found.push(if owned(0) {
                    at(0, true, "moved")
                } else {
                    at(0, false, "read")
                });
                found.push(element(1, 2, true, "written"));
            }
            "memref.copy" => {
                found.push(at(0, false, "read"));
                found.push(at(1, true, "written"));
            }
            // the old value is read and a new one written: an exclusive access to the element
            "memref.atomic_rmw" => found.push(element(1, 2, true, "written")),
            "memref.generic_atomic_rmw" => found.push(element(0, 1, true, "written")),
            // the source is read, the destination written
            "memref.dma_start" => {
                let rank = |i: usize| match self.ctx.get_type(module.value(operands[i]).ty.base()) {
                    Some(Type::Memref { dims, .. }) => dims.len(),
                    _ => 0,
                };
                if !operands.is_empty() {
                    found.push(at(0, false, "read"));
                    let dst = 1 + rank(0);
                    if dst < operands.len() {
                        found.push(at(dst, true, "written"));
                    }
                }
            }
            // the old buffer is consumed, the new one is the caller's
            "memref.realloc" => found.push(at(0, true, "moved")),
            // freeing ends the memory; a leak and a cast keep it (the views taken before stay valid)
            "memref.dealloc" => found.push(at(0, true, "freed")),
            // a view is a loan of the part it names
            "memref.field"
            | "memref.subview"
            | "memref.collapse_shape"
            | "memref.expand_shape"
            | "memref.transpose"
            | "memref.reshape"
            | "memref.reinterpret_cast"
            | "memref.view"
            | "memref.assume_alignment"
            | "memref.extract_strided_metadata"
            | "memref.as_ptr"
            | "llvm.getelementptr"
            | "llvm.bitcast"
            | "llvm.addrspacecast" => {
                if let (Some(&(r, _)), Some(u)) = (data.results.first(), operands.first()) {
                    if let Some((_, l)) = loans.get(&r).and_then(|l| l.first()) {
                        let what = if l.exclusive {
                            "lent mutably"
                        } else {
                            "borrowed"
                        };
                        found.push(Some(Access {
                            value: *u,
                            index: 0,
                            place: (l.root, l.path.clone()),
                            exclusive: l.exclusive,
                            ends: false,
                            what,
                        }));
                    }
                }
            }
            "struct.make" | "struct.insert" => {
                for i in 0..operands.len() {
                    if name == "struct.insert" && i == 1 {
                        found.push(if owned(1) { at(1, true, "moved") } else { None });
                        continue;
                    }
                    let Some(field) = self.stored_field(op, i) else {
                        continue;
                    };
                    found.push(match self.store_mode(op, &field) {
                        Some(Mode::Borrow) => at(i, false, "borrowed"),
                        Some(Mode::Mut) => at(i, true, "lent mutably"),
                        Some(Mode::Own) => at(i, true, "moved"),
                        _ if owned(i) => at(i, true, "moved"),
                        _ => None,
                    });
                }
            }
            "struct.extract" => {
                if let (Some(mut a), Some(field)) = (at(0, false, "borrowed"), self.field_attr(op))
                {
                    if name == "struct.extract" {
                        a.place.1.extend(segments(&field));
                    }
                    match self.extract_mode(op) {
                        Some(Mode::Own) => (a.exclusive, a.what) = (true, "moved"),
                        Some(Mode::Mut) => (a.exclusive, a.what) = (true, "lent mutably"),
                        _ => {}
                    }
                    found.push(Some(a));
                }
            }
            // a buffer handed to a loop, yielded, forwarded or returned is moved out of its place
            "scf.for" | "affine.for" | "scf.parallel" => {
                for i in operands.len().saturating_sub(data.results.len())..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.while" => {
                for i in 0..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.yield"
            | "affine.yield"
            | "target.yield"
            | "scf.reduce"
            | "scf.forall.in_parallel"
            | "memref.atomic_yield"
            | "func.return" => {
                for i in 0..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "scf.condition" => {
                for i in 1..operands.len() {
                    found.push(if owned(i) { at(i, true, "moved") } else { None });
                }
            }
            "struct.unpack" => found.push(match self.unpack_mode(op) {
                Mode::Own if owned(0) => at(0, true, "moved"),
                Mode::Mut => at(0, true, "lent mutably"),
                _ => at(0, false, "read"),
            }),
            _ => {}
        }
        self.apply_no_resize(op, found.into_iter().flatten().collect())
    }

    /// `@contract(no_resize(a)) unsafe { }`: a write to the local `a` from inside that block does not move or free what its views point at,
    /// so it is a shared access (it still meets an exclusive loan).
    fn apply_no_resize(&self, op: OpId, mut accesses: smallvec::SmallVec<[Access; 2]>) -> smallvec::SmallVec<[Access; 2]> {
        if accesses.iter().all(|a| !a.exclusive) {
            return accesses;
        }
        let module = self.module;
        let Some(func) = enclosing_function(module, op) else {
            return accesses;
        };
        let blocks = {
            let mut cache = self.no_resize_blocks.borrow_mut();
            cache
                .entry(func)
                .or_insert_with(|| std::rc::Rc::new(no_resize_blocks_of(module, self.ctx, func)))
                .clone()
        };
        if blocks.is_empty() {
            return accesses;
        }
        let Some((source, first, last)) = source_span(module, module.op(op).loc, 0) else {
            return accesses;
        };
        for acc in accesses.iter_mut().filter(|a| a.exclusive) {
            let name = module.value(acc.place.0).name;
            if !name.is_valid() {
                continue;
            }
            let name = module.get_ident(name);
            if blocks.iter().any(|b| b.name == name && b.source == source && b.first <= first && last <= b.last) {
                acc.exclusive = false;
            }
        }
        accesses
    }
}

/// The function that holds `op`.
fn enclosing_function(module: &Module, op: OpId) -> Option<OpId> {
    let mut cur = op;
    loop {
        let block = module.op(cur).parent;
        if !block.is_valid() {
            return None;
        }
        let owner = module.region(module.block(block).parent).parent;
        if !owner.is_valid() {
            return None;
        }
        if module.get_string(module.op(owner).name) == "func.func" {
            return Some(owner);
        }
        cur = owner;
    }
}

/// The tokens of a front end's buffer a location is: the source one, through tags and call sites (the caller's, which is the user's).
fn source_span(module: &Module, loc: crate::parser::ir::loc::LocId, depth: u8) -> Option<(u32, u32, u32)> {
    use crate::parser::ir::loc::Loc;
    if !loc.is_valid() || depth > 6 {
        return None;
    }
    match module.location(loc) {
        Loc::Source { source, first, last } => Some((*source, *first, *last)),
        Loc::Tagged { base, .. } => source_span(module, *base, depth + 1),
        Loc::Callsite { callee, caller } => source_span(module, *caller, depth + 1).or_else(|| source_span(module, *callee, depth + 1)),
        Loc::Fused { locs, .. } => locs.iter().find_map(|l| source_span(module, *l, depth + 1)),
        _ => None,
    }
}

/// The blocks a function's `no_resize_in` attribute lists (`"a:source:first:last;..."`).
fn no_resize_blocks_of(module: &Module, ctx: &Context, func: OpId) -> Vec<NoResizeBlock> {
    let Some(AttrValue::Str(text, _)) = Matchers::new(module, ctx).attr(func, "no_resize_in") else {
        return Vec::new();
    };
    module
        .get_string(*text)
        .split(';')
        .filter_map(|b| {
            let mut p = b.split(':');
            Some(NoResizeBlock {
                name: p.next()?.to_owned(),
                source: p.next()?.parse().ok()?,
                first: p.next()?.parse().ok()?,
                last: p.next()?.parse().ok()?,
            })
        })
        .collect()
}

/// Collects all ops nested under `root` with each region's blocks ordered in Reverse Post-Order
/// (RPO) so dominating stores/definitions are visited before dominated loads/uses on the first pass.
fn rpo_ops_under(module: &Module, root: OpId) -> Vec<OpId> {
    fn visit_region(module: &Module, reg: RegionId, out: &mut Vec<OpId>) {
        let blocks: Vec<BlockId> = module.region(reg).blocks.to_vec();
        if blocks.is_empty() {
            return;
        }
        let in_region: AHashSet<BlockId> = blocks.iter().copied().collect();
        let mut seen: AHashSet<BlockId> = AHashSet::with_capacity(blocks.len());
        let mut post: Vec<BlockId> = Vec::with_capacity(blocks.len());

        fn dfs(
            module: &Module,
            b: BlockId,
            in_region: &AHashSet<BlockId>,
            seen: &mut AHashSet<BlockId>,
            post: &mut Vec<BlockId>,
        ) {
            if !seen.insert(b) {
                return;
            }
            let tail = module.block(b).tail;
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    if in_region.contains(&succ.block) {
                        dfs(module, succ.block, in_region, seen, post);
                    }
                }
            }
            post.push(b);
        }

        dfs(module, blocks[0], &in_region, &mut seen, &mut post);
        post.reverse();
        for b in blocks {
            if seen.insert(b) {
                post.push(b);
            }
        }
        for b in post {
            for op in module.block_ops(b) {
                out.push(op);
                let regions: Vec<_> = module.op(op).regions.to_vec();
                for sub in regions {
                    visit_region(module, sub, out);
                }
            }
        }
    }

    let mut out = Vec::new();
    let regions: Vec<_> = module.op(root).regions.to_vec();
    for reg in regions {
        visit_region(module, reg, &mut out);
    }
    out
}
