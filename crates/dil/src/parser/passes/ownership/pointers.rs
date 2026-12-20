//! What a pointer may point at, for the pointers a program keeps in local slots.
//!
//! The context is a pointer that lives in a slot: a function that assigns `context.allocator` forks its context into a local, stores
//! a pointer to it in a slot, and reads that slot before each call. A load from a slot is its own root to [`place_with`], so a store
//! through a pointer taken from it (`currentContext(%p)`) reached nothing, and a call that was passed it could not find what the
//! context holds. This works out, for the pointer values of a function, the memory they may point at:
//!
//! * a pointer loaded from a slot may point at anything stored in that slot;
//! * a call of a function that hands back its parameter (`currentContext`) returns what that argument points at.
//!
//! It is flow insensitive and keeps every candidate, so a store through such a pointer is a store into each of them.

use super::*;

impl Checks<'_> {
    /// The parameter `f` hands back when every `func.return` of it returns that one (`fn(%a) -> !llvm.ptr { return %a }`).
    pub(super) fn returns_param(&self, f: OpId) -> Option<usize> {
        if let Some(found) = self.returns.borrow().get(&f) {
            return *found;
        }
        let module = self.module;
        let entry = module.op(f).regions.first().and_then(|&r| module.region(r).blocks.first().copied());
        let found = entry.and_then(|entry| {
            let args = &module.block(entry).args;
            let mut which: Option<usize> = None;
            for op in ops_under(module, f) {
                if module.get_string(module.op(op).name) != "func.return" {
                    continue;
                }
                let [value] = module.op(op).operands.as_slice() else { return None };
                let at = args.iter().position(|a| *a == value.value)?;
                if which.is_some_and(|w| w != at) {
                    return None;
                }
                which = Some(at);
            }
            which
        });
        self.returns.borrow_mut().insert(f, found);
        found
    }

    fn is_ptr(&self, v: ValueId) -> bool {
        matches!(self.ctx.get_type(self.module.value(v).ty.base()), Some(Type::Ptr))
    }

    /// The memory the pointer `v` may point at: what [`Self::compute_pointees`] found, else the root it is taken from.
    pub(in crate::parser::passes) fn roots_of(&self, v: ValueId) -> Vec<ValueId> {
        // a field of what a call handed back is a field of what that points at
        let root = place_with(&AHashMap::new(), self.module, self.ctx, v).0;
        let map = self.pointees.borrow();
        match map.get(&v).or_else(|| map.get(&root)) {
            Some(found) if !found.is_empty() => found.clone(),
            _ => vec![root],
        }
    }

    /// Works out what the pointers of `f` may point at (once for each function).
    pub(super) fn compute_pointees(&self, f: OpId) {
        if !self.pointees_done.borrow_mut().insert(f) {
            return;
        }
        let module = self.module;
        let ops = ops_under(module, f);
        let mut handle_stores = Vec::new();
        let mut ptr_ops: Vec<OpId> = Vec::new();
        for (i, &op) in ops.iter().enumerate() {
            let d = module.op(op);
            match module.get_string(d.name) {
                "llvm.store" => {
                    if let (Some(v), Some(p)) = (d.operands.first(), d.operands.get(1)) {
                        let vty = module.value(v.value).ty;
                        if matches!(self.ctx.get_type(vty.base()), Some(Type::Ptr)) {
                            ptr_ops.push(op);
                        } else if self.is_dyn_handle(vty) {
                            handle_stores.push((i, v.value, p.value));
                        }
                    }
                }
                "llvm.load" | "func.call" => {
                    if let Some(&(r, _)) = d.results.first()
                        && self.is_ptr(r)
                    {
                        ptr_ops.push(op);
                    }
                }
                _ => {}
            }
        }
        if !handle_stores.is_empty() {
            let index = ops.iter().enumerate().map(|(i, &o)| (o, i)).collect();
            self.fn_ops
                .borrow_mut()
                .insert(f, std::rc::Rc::new(FnOps { index, ops, handle_stores }));
        }
        if ptr_ops.is_empty() {
            return;
        }
        let none: AHashMap<ValueId, Loans> = AHashMap::new();
        let slot_of = |p: ValueId| {
            let (root, path) = place_with(&none, module, self.ctx, p);
            path.is_empty().then_some(root)
        };
        // what each slot of pointers may hold anywhere, and what the last store in the block being read held (a load after a store in its own
        // block reads that store, not an earlier one)
        let mut content: AHashMap<ValueId, Vec<ValueId>> = AHashMap::new();
        for _ in 0..6 {
            let mut changed = false;
            let mut last: AHashMap<ValueId, (BlockId, Vec<ValueId>)> = AHashMap::new();
            for &op in &ptr_ops {
                let d = module.op(op);
                match module.get_string(d.name) {
                    "llvm.store" => {
                        let (Some(v), Some(p)) = (d.operands.first(), d.operands.get(1)) else { continue };
                        if !self.is_ptr(v.value) {
                            continue;
                        }
                        let Some(slot) = slot_of(p.value) else { continue };
                        let roots = self.roots_of(v.value);
                        last.insert(slot, (d.parent, roots.clone()));
                        let held = content.entry(slot).or_default();
                        for root in roots {
                            if !held.contains(&root) {
                                held.push(root);
                                changed = true;
                            }
                        }
                    }
                    "llvm.load" => {
                        let (Some(p), Some(&(r, _))) = (d.operands.first(), d.results.first()) else { continue };
                        if !self.is_ptr(r) {
                            continue;
                        }
                        let Some(slot) = slot_of(p.value) else { continue };
                        let held: Option<&Vec<ValueId>> = match last.get(&slot) {
                            Some((block, roots)) if *block == d.parent => Some(roots),
                            _ => content.get(&slot),
                        };
                        if let Some(held) = held {
                            let mut map = self.pointees.borrow_mut();
                            let entry = map.entry(r).or_default();
                            for &root in held {
                                if !entry.contains(&root) {
                                    entry.push(root);
                                    changed = true;
                                }
                            }
                        }
                    }
                    "func.call" => {
                        let Some(&(r, _)) = d.results.first() else { continue };
                        if !self.is_ptr(r) {
                            continue;
                        }
                        let Some(i) = self.callee_op(op).and_then(|c| self.returns_param(c)) else { continue };
                        let Some(arg) = d.operands.get(i) else { continue };
                        let roots = self.roots_of(arg.value);
                        let mut map = self.pointees.borrow_mut();
                        let entry = map.entry(r).or_default();
                        for root in roots {
                            if !entry.contains(&root) {
                                entry.push(root);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Whether a value of `ty` stores an allocator handle (a `Dyn` somewhere in it): a `Vec`, a `String`, a `Box`.
    pub(in crate::parser::passes) fn holds_allocator(&self, ty: TypeId, depth: u32) -> bool {
        if self.is_dyn_handle(ty) {
            return true;
        }
        if depth >= 8 {
            return false;
        }
        let Some(Type::Struct { fields, .. }) = self.ctx.get_type(ty.base()) else {
            return false;
        };
        fields
            .iter()
            .any(|f| self.holds_allocator(f.ty, depth + 1))
    }

    /// Whether the slot `alloca` makes holds a context: a struct that starts with the two allocator handles.
    pub(in crate::parser::passes) fn is_context_slot(&self, alloca: OpId) -> bool {
        matches!(Matchers::new(self.module, self.ctx).attr(alloca, "elem_type"), Some(AttrValue::Type(t, _))
            if fields_of(self.module, self.ctx, *t)
                .is_some_and(|(_, f)| f.len() > 2 && self.is_dyn_handle(f[0].1) && self.is_dyn_handle(f[1].1)))
    }

    /// Whether `v` is the address of a local slot.
    pub(in crate::parser::passes) fn is_local_slot(&self, v: ValueId) -> bool {
        let crate::parser::ir::value::ValueDef::OpResult { op } = self.module.value(v).def else { return false };
        self.module.get_string(self.module.op(op).name) == "llvm.alloca"
    }

    /// The position of the context among a call's operands: the last, when the callee takes one (a direct callee marked `context_param`,
    /// or a call through a function value that is not a contextless function's).
    pub(super) fn context_operand(&self, call: OpId) -> Option<usize> {
        let module = self.module;
        let takes = match self.callee_op(call) {
            Some(callee) => Matchers::new(module, self.ctx).attr(callee, "context_param").is_some(),
            None => {
                module.get_string(module.op(call).name) == "func.call_indirect"
                    && Matchers::new(module, self.ctx).attr(call, "contextless").is_none()
            }
        };
        let n = module.op(call).operands.len();
        (takes && n > 0).then(|| n - 1)
    }

    /// The loans of the allocator handles stored through the context a call is passed, before the call: what a result that stores an
    /// allocator holds (it holds the one `context.allocator` was when it was made).
    pub(super) fn context_loans(&self, f: OpId, flow: &Flow, call: OpId) -> Loans {
        let module = self.module;
        // a direct call: the callee says it takes the context; through a function value: it does unless it is a contextless one's
        let takes_context = match self.callee_op(call) {
            Some(callee) => Matchers::new(module, self.ctx).attr(callee, "context_param").is_some(),
            None => module.get_string(module.op(call).name) == "func.call_indirect",
        };
        if !takes_context {
            return Vec::new();
        }
        let Some(ctx_arg) = module.op(call).operands.last() else { return Vec::new() };
        let Some(info) = self.fn_ops.borrow().get(&f).cloned() else { return Vec::new() };
        let Some(&at) = info.index.get(&call) else { return Vec::new() };
        let roots = self.roots_of(ctx_arg.value);
        let mut out: Loans = Vec::new();
        let field = |p: ValueId| static_gep_offset(module, self.ctx, p).map_or(0, |(_, offset)| offset);
        let block = |position: usize| info.ops.get(position).map(|&op| module.op(op).parent);
        for &(position, handle, into) in &info.handle_stores {
            if position >= at || !self.roots_of(into).iter().any(|r| roots.contains(r)) {
                continue;
            }
            // replaced before the call, by a later store to the same field in the same block: that one is what the call sees
            let replaced = info.handle_stores.iter().any(|&(later, _, other)| {
                later > position
                    && later < at
                    && block(later) == block(position)
                    && field(other) == field(into)
                    && self.roots_of(other).iter().any(|r| roots.contains(r))
            });
            if replaced {
                continue;
            }
            for l in self.brought(&flow.kinds, &flow.loans, handle) {
                if !out.iter().any(|(_, o)| *o == l) {
                    out.push((String::new(), l));
                }
            }
        }
        out
    }
}
