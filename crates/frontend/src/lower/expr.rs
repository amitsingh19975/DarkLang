//! Lowering a function's core (`desugar::core`) to DIL for [`FnCx`]: values, calls, structs, places, and `#ir`.

use std::borrow::Cow;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::convert::Section;
use dark_lang_dil::parser::passes::{AFTER_NEVER, ASSERT_SINK, USER_ASSERT};
use smallvec::SmallVec;

use super::control::Counted;
use super::{FnCx, Instance, Lowerer, Slot, place};
use crate::comptime::value::CtValue;
use crate::desugar::core::{Arg, Cmp, CoreId, DropTarget, DynSource, Kind, LocalId, Place, Root};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

const TUPLE_FIELDS: [&str; 16] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"];

/// Positional tuple / payload field name without heap allocation for indices `< 16`.
#[inline]
pub(super) fn tuple_field_name(index: u32) -> Cow<'static, str> {
    if let Some(&s) = TUPLE_FIELDS.get(index as usize) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(index.to_string())
    }
}

impl<'a> FnCx<'a> {
    /// Loads element `idx` of type `elem_ir` from a cyclic `memref<?xi8>` descriptor via `memref.as_ptr` +
    /// `llvm.getelementptr[elem_ir]` + `llvm.load`. Outlined to keep `lower_inner`'s stack frame small.
    #[inline(never)]
    fn lower_erased_memref_load(
        &self,
        b: &mut Builder,
        at: NodeId,
        ty: TypeId,
        memref_val: Value,
        idx: Value,
        elem_ir: Ty,
    ) -> Result<Option<Value>, String> {
        let ptr_ty = b.ptr();
        let base_ptr = b
            .op("memref.as_ptr")
            .operand(memref_val)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "memref.as_ptr"))?;
        let i64_ty = b.i64();
        let idx_i64 = b.index_cast(idx, i64_ty);
        let elem_ptr = b
            .op("llvm.getelementptr")
            .operand(base_ptr)
            .operand(idx_i64)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(elem_ir))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "llvm.getelementptr"))?;
        let out = b.op("llvm.load").operand(elem_ptr).result(elem_ir).build();
        Ok(out.iter().next().copied().map(|v| self.emit_range_hint(b, ty, v)))
    }
    /// Whether a function's body is one `#ir` snippet: `= #ir { … }` or `{ return #ir { … } }`.
    pub(super) fn is_ir_only(&self, body: NodeId) -> bool {
        ir_only(self.tree, body)
    }

    /// The ops made from here on point at `n` in the source.
    #[inline]
    /// The `@contract(no_resize(a)) unsafe { }` blocks in the body at `body`, as the IR attribute text `"name:source:first:last;..."`: the local
    /// and the tokens the block covers. The ownership pass lets a write to that local from an op located inside keep the views of it.
    pub(super) fn no_resize_blocks(&self, body: NodeId, source: u32) -> Option<String> {
        use crate::syntax::NodeKind as K;
        fn walk(fx: &FnCx<'_>, n: NodeId, source: u32, out: &mut Vec<String>) {
            let (tree, toks) = (fx.tree, fx.tokens);
            if tree.kind(n) == K::Unsafe {
                let block = tree.contained(n);
                for attrs in tree.nodes(n).filter(|&c| tree.kind(c) == K::Attrs) {
                    for attr in tree.nodes(attrs).filter(|&a| tree.kind(a) == K::Attr) {
                        // `contract(no_resize(a, b))`: the identifiers of the attribute, in order
                        let mut words: Vec<String> = Vec::new();
                        fn idents(fx: &FnCx<'_>, n: NodeId, out: &mut Vec<String>) {
                            for t in fx.tree.tokens(n) {
                                if fx.tokens.get_kind(t) == crate::syntax::Tok::Identifier {
                                    out.push(fx.tokens.get_token_text(t).to_string());
                                }
                            }
                            for c in fx.tree.nodes(n) {
                                idents(fx, c, out);
                            }
                        }
                        idents(fx, attr, &mut words);
                        if let [contract, kind, names @ ..] = words.as_slice()
                            && contract == "contract"
                            && kind == "no_resize"
                        {
                            let span = tree.span(block);
                            // a local the block declares under the same name is another local: the promise is not about it
                            let mut declared: Vec<String> = Vec::new();
                            fn declarations(fx: &FnCx<'_>, n: NodeId, out: &mut Vec<String>) {
                                let (tree, toks) = (fx.tree, fx.tokens);
                                let named = match tree.kind(n) {
                                    K::Var | K::Const => Some(tree.child(n, 1)),
                                    K::PatBind => tree.nodes(n).find(|&c| tree.kind(c) == K::Name),
                                    _ => None,
                                };
                                if let Some(name) = named.filter(|&x| tree.kind(x) == K::Name)
                                    && let Some(t) = tree.token(name)
                                {
                                    out.push(toks.get_token_text(t).to_string());
                                }
                                for c in tree.nodes(n) {
                                    declarations(fx, c, out);
                                }
                            }
                            declarations(fx, block, &mut declared);
                            for name in names.iter().filter(|n| !declared.contains(n)) {
                                out.push(format!("{name}:{source}:{}:{}", span.start_index().value(), span.end_index().value()));
                            }
                        }
                    }
                }
            }
            let _ = toks;
            for c in tree.nodes(n) {
                walk(fx, c, source, out);
            }
        }
        let mut out = Vec::new();
        walk(self, body, source, &mut out);
        (!out.is_empty()).then(|| out.join(";"))
    }

    pub(super) fn locate(&mut self, b: &mut Builder, source: u32, n: NodeId) {
        if !n.is_valid() || n.index() >= self.tree.len() {
            return;
        }
        if self.last_loc == n && self.last_exp_loc.is_none() {
            return;
        }
        self.last_loc = n;
        self.last_exp_loc = None;
        let span = self.tree.span(n);
        let loc = b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32);
        b.set_loc(Some(loc));
    }

    /// Sets the builder location for core node `id`: when `id` was synthesized from a `Code` expansion,
    /// attaches `loc(callsite("<expansions.dk>":line:col to end_line:end_col at <caller>))`; otherwise
    /// uses the fast `locate()` path with a single predicted branch.
    #[inline]
    pub(super) fn locate_core(&mut self, b: &mut Builder, source: u32, id: CoreId, at: NodeId) {
        if let Some(exp) = self.core.exp_loc(id) {
            if self.last_loc == at && self.last_exp_loc == Some(exp) {
                return;
            }
            self.last_loc = at;
            self.last_exp_loc = Some(exp);
            if !at.is_valid() || at.index() >= self.tree.len() {
                return;
            }
            let span = self.tree.span(at);
            let caller = b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32);
            let exp_loc = b.loc_range(self.s.expansions.path(), exp.line, exp.col, exp.end_line, exp.end_col);
            let callsite = b.loc_callsite(exp_loc, caller);
            b.set_loc(Some(callsite));
        } else {
            self.locate(b, source, at);
        }
    }

    /// Marks `need_ptr[l]` if `id` is a place expression rooted at a local variable.
    fn mark_ptr_root(&self, id: CoreId, need_ptr: &mut [bool]) {
        let mut cur = id;
        loop {
            match &self.core.node(cur).kind {
                Kind::Local(l) => {
                    need_ptr[l.0 as usize] = true;
                    return;
                }
                Kind::Field { base, .. }
                | Kind::Element { base, .. }
                | Kind::ArrayIndex { base, .. }
                | Kind::ArrayElem { base, .. } => cur = *base,
                Kind::Block { value: Some(v), .. } => cur = *v,
                _ => return,
            }
        }
    }

    /// True if a `Root::Expr` place refers to an already-initialized element or `-> inout` projection
    /// (as opposed to a raw `unsafe` pointer dereference `ptr.*` which may target uninitialized memory).
    fn expr_is_initialized_place(&self, id: CoreId) -> bool {
        let mut cur = id;
        loop {
            match &self.core.node(cur).kind {
                Kind::Block { value: Some(v), .. } => cur = *v,
                Kind::ArrayIndex { .. } | Kind::ArrayElem { .. } | Kind::Call { .. } => return true,
                Kind::Field { base, .. } | Kind::Element { base, .. } => cur = *base,
                _ => return false,
            }
        }
    }

    /// The slots of the locals assigned after they are declared (and the counters of loops that are `cf` blocks), and
    /// enum payload scratch slots, made at the function's start so a loop allocates nothing.
    pub(super) fn slots(&mut self, lw: &mut Lowerer, b: &mut Builder) -> Result<(), String> {
        self.entry_block = Some(b.current_block());
        let core = self.core;
        let mut need: SmallVec<[bool; 16]> = core.locals.iter().map(|l| l.assigned).collect();
        let mut need_ptr: SmallVec<[bool; 16]> = core
            .locals
            .iter()
            .map(|l| {
                let cty = self.concrete(l.ty);
                self.type_pass_by_ptr(cty) || matches!(self.s.types.get(cty), Type::SomeFn { .. })
            })
            .collect();
        let fn_returns_ptr = self.returns_ptr();
        let mut one_i64: Option<Value> = None;
        // Single pass over `core.nodes` for cf-loop counters, address-taken locals, and enum payload scratch slots.
        for node in &core.nodes {
            match &node.kind {
                Kind::Assign { place, value } if matches!(place.root, Root::Global(_)) => {
                    let ty = self.concrete(core.node(*value).ty);
                    if !crate::types::header::is_copy(self.s, ty) {
                        self.ensure_type_scratch(lw, b, node.at, ty)?;
                    }
                }
                Kind::Counted { var, exits, step, .. } if *exits || *step <= 0 => {
                    need[var.0 as usize] = true;
                }
                Kind::Parallel(pl) => {
                    for r in pl.reductions.iter() {
                        need[r.target.0 as usize] = true;
                    }
                }
                Kind::MakeDyn { source: DynSource::Place(p), .. } => {
                    if let Root::Local(l) = p.root {
                        need_ptr[l.0 as usize] = true;
                    }
                }
                Kind::AddrOf(inner) => {
                    self.mark_ptr_root(*inner, &mut need_ptr);
                }
                Kind::ArrayIndex { base, .. } => {
                    let bty = self.concrete(self.core.node(*base).ty);
                    if !matches!(self.s.types.get(bty), Type::MemRef { .. }) {
                        self.mark_ptr_root(*base, &mut need_ptr);
                    }
                }
                Kind::Return(Some(v)) if fn_returns_ptr => {
                    self.mark_ptr_root(*v, &mut need_ptr);
                }
                Kind::Call { f, args } => {
                    for a in core.args(*args) {
                        if let Arg::Place(p) = a
                            && let Root::Local(l) = p.root
                        {
                            // Every `Arg::Place` (`inout`, `out`, `@pinned`) passes `!llvm.ptr`.
                            need_ptr[l.0 as usize] = true;
                        }
                    }
                    if Some(*f) == self.s.well_known.target_define {
                        let ety = self.concrete(node.ty);
                        self.ensure_enum_scratch(lw, b, node.at, ety)?;
                    }
                }
                Kind::IndirectCall { args, .. }
                | Kind::DynCall { args, .. }
                | Kind::MakeClosure { captures: args, .. }
                | Kind::CallClosure { args, .. } => {
                    for a in core.args(*args) {
                        if let Arg::Place(p) = a
                            && let Root::Local(l) = p.root
                        {
                            need_ptr[l.0 as usize] = true;
                        }
                    }
                }
                Kind::OutlinedLoop(ol) => {
                    for col in &ol.cols {
                        match col {
                            crate::desugar::core::OutlinedCol::Invariant(Arg::Place(p)) => {
                                if let Root::Local(l) = p.root {
                                    need_ptr[l.0 as usize] = true;
                                }
                            }
                            crate::desugar::core::OutlinedCol::FieldOffset {
                                root: crate::desugar::core::OutlinedRoot::Local(l),
                                is_deref: false,
                                ..
                            } => {
                                need_ptr[l.0 as usize] = true;
                            }
                            _ => {}
                        }
                    }
                    if let crate::desugar::core::OutlinedReturn::Valued { local, .. } = ol.ret {
                        need_ptr[local.0 as usize] = true;
                    }
                }
                Kind::Variant { .. } => {
                    let ety = self.concrete(node.ty);
                    self.ensure_enum_scratch(lw, b, node.at, ety)?;
                }
                Kind::Const(v) => {
                    let cty = self.concrete(node.ty);
                    self.ensure_const_enum_scratches(lw, b, node.at, cty, v)?;
                }
                Kind::Param(i) => {
                    if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == *i) {
                        let cty = self.concrete(node.ty);
                        self.ensure_const_enum_scratches(lw, b, node.at, cty, v)?;
                    }
                }
                Kind::Payload { value, .. } => {
                    let ety = self.concrete(core.node(*value).ty);
                    self.ensure_enum_scratch(lw, b, node.at, ety)?;
                }
                Kind::KeyPathGet { base, .. } => {
                    let bty = self.concrete(core.node(*base).ty);
                    self.ensure_type_scratch(lw, b, node.at, bty)?;
                }
                Kind::KeyPathSet { place, .. } => {
                    let mut pty = self.concrete(place.ty);
                    for &fname in core.fields(place.fields) {
                        if let Some((ent, h, args)) = self.record(pty)
                            && let Some(f) = h.fields.iter().find(|f| f.name == fname)
                        {
                            pty = crate::types::subst::subst(self.s, f.ty, ent, args);
                        }
                    }
                    self.ensure_type_scratch(lw, b, node.at, pty)?;
                }
                Kind::IfAlive { target, .. } => {
                    if !self.drop_flags.contains_key(target) {
                        let one = *one_i64.get_or_insert_with(|| {
                            let i64_ty = b.i64();
                            b.const_int(i64_ty, 1)
                        });
                        let i1_ty = b.i1();
                        let ptr_ty = b.ptr();
                        let flag = b
                            .op("llvm.alloca")
                            .operand(one)
                            .attr("elem_type", Attr::ty(i1_ty))
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .unwrap_or(Value::POISON);
                        let init_alive = matches!(target, DropTarget::Param(_));
                        let init_val = b.const_bool(init_alive);
                        b.op("llvm.store").operand(init_val).operand(flag).build();
                        self.drop_flags.insert(*target, flag);
                    }
                }
                Kind::Drop { target, ty } => {
                    if let DropTarget::Param(p) = *target
                        && !self.param_is_move(p)
                    {
                        continue;
                    }
                    let cty = self.concrete(*ty);
                    let needs = match crate::types::layout::needs_drop_of_ty(self.s, self.stages, cty) {
                        _ if self.drops_by_instance(cty) => true,
                        Ok(v) => v,
                        Err(crate::types::layout::SizeStop::Wait(k)) => {
                            if !lw.need.contains(&k) {
                                lw.need.push(k);
                            }
                            return Err(format!("waits on {k:?}"));
                        }
                        Err(_) => false,
                    };
                    if needs {
                        if !self.drop_flags.contains_key(target) {
                            let one = *one_i64.get_or_insert_with(|| {
                                let i64_ty = b.i64();
                                b.const_int(i64_ty, 1)
                            });
                            let i1_ty = b.i1();
                            let ptr_ty = b.ptr();
                            let flag = b
                                .op("llvm.alloca")
                                .operand(one)
                                .attr("elem_type", Attr::ty(i1_ty))
                                .result(ptr_ty)
                                .build()
                                .iter()
                                .next()
                                .copied()
                                .unwrap_or(Value::POISON);
                            let init_alive = matches!(target, DropTarget::Param(_));
                            let init_val = b.const_bool(init_alive);
                            b.op("llvm.store").operand(init_val).operand(flag).build();
                            self.drop_flags.insert(*target, flag);
                        }
                        match *target {
                            DropTarget::Local(l) => {
                                need_ptr[l.0 as usize] = true;
                            }
                            DropTarget::Param(p) => {
                                if !self.param_by_ptr(p)
                                    && !self.param_drop_slots.contains_key(&p)
                                    && let Some(ir_ty) = self.ir(lw, node.at, cty)?
                                    && let Some(pv) = self.params.get(p as usize).copied().flatten()
                                {
                                    let one = *one_i64.get_or_insert_with(|| {
                                        let i64_ty = b.i64();
                                        b.const_int(i64_ty, 1)
                                    });
                                    let ptr_ty = b.ptr();
                                    let slot = b
                                        .op("llvm.alloca")
                                        .operand(one)
                                        .attr("elem_type", Attr::ty(ir_ty))
                                        .result(ptr_ty)
                                        .build()
                                        .iter()
                                        .next()
                                        .copied()
                                        .unwrap_or(Value::POISON);
                                    b.op("llvm.store").operand(pv).operand(slot).build();
                                    self.param_drop_slots.insert(p, slot);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.slots = Vec::with_capacity(core.locals.len());
        for (i, local) in core.locals.iter().enumerate() {
            let ir_ty = self.ir(lw, local.at, local.ty)?;
            let concrete_ty = self.concrete(local.ty);
            let local_align = ir_ty
                .and_then(|_| self.sizer_self().type_layout(concrete_ty).ok().map(|l| l.align))
                .unwrap_or(1);
            let ir_nat_align = ir_ty
                .and_then(|t| dark_lang_dil::parser::ir::layout::layout_for(self.s.rules, self.s.vm.context(), t.ir()).map(|l| l.align))
                .unwrap_or(1);
            let overaligned = local_align > ir_nat_align;
            // Raw `!llvm.ptr` slots (e.g. `Ptr(T)` or niche-optimized `Option(Ptr(T))` bound in `if ... is .some(p)`)
            // and over-aligned `@align(...)` structs must use `llvm.alloca` (`Slot::Ptr`) rather than `memref.alloca`,
            // so conditional initialization does not trigger `E179` and LLVM enforces the requested stack alignment.
            let use_ptr_slot = need_ptr[i]
                || (need[i] && overaligned)
                || (need[i]
                    && ir_ty.is_some_and(|ty| {
                        matches!(
                            self.s.vm.context().get_type(ty.ir().base()),
                            Some(dark_lang_dil::parser::ir::types::Type::Ptr)
                        )
                    }));
            let local_name = local.name.map(|id| self.s.stores.identifiers().get(id));
            let slot = match (use_ptr_slot, need[i], ir_ty) {
                (true, _, Some(ty)) => {
                    let i64_ty = b.i64();
                    let one = *one_i64.get_or_insert_with(|| b.const_int(i64_ty, 1));
                    let ptr_ty = b.ptr();
                    if let Some(name) = local_name {
                        b.named(name);
                    }
                    let mut alloca = b
                        .op("llvm.alloca")
                        .operand(one)
                        .attr("elem_type", Attr::ty(ty))
                        .result(ptr_ty);
                    if overaligned && local_align.is_power_of_two() {
                        alloca = alloca.attr("alignment", Attr::int_of(i64_ty, i128::from(local_align)));
                    }
                    let ptr = alloca
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON);
                    Slot::Ptr(ptr, ty)
                }
                (false, true, Some(ty)) => {
                    self.has_mem_slots = true;
                    let m = b.memref::<i64>(&[], ty);
                    if let Some(name) = local_name {
                        b.named(name);
                    }
                    Slot::Mem(b.alloca(m, &[]))
                }
                _ => Slot::None,
            };
            self.slots.push(slot);
        }
        Ok(())
    }

    /// Builds a `struct.make` for a record IR type `ir`, matching `(field_name, value)` pairs
    /// into `ir`'s physical field list and zero-filling any synthetic `__align_pad*` fields.
    pub(super) fn struct_make_named(&self, b: &mut Builder, ir: Ty, values: &[(IdentifierId, Value)]) -> Value {
        let ir_fields = match self.s.vm.context().get_type(ir.ir().base()) {
            Some(dark_lang_dil::parser::ir::types::Type::Struct { fields, .. }) => fields.clone(),
            _ => {
                let raw: SmallVec<[Value; 4]> = values.iter().map(|&(_, v)| v).collect();
                return b.struct_make(ir, &raw);
            }
        };
        let ids = self.s.stores.identifiers();
        let strs = self.s.stores.string_literals();
        let fast_match = ir_fields.len() == values.len()
            && ir_fields
                .iter()
                .zip(values.iter())
                .all(|(f, (id, _))| strs.get(f.name) == ids.get(*id));
        if fast_match {
            let raw: SmallVec<[Value; 4]> = values.iter().map(|&(_, v)| v).collect();
            return b.struct_make(ir, &raw);
        }
        let mut ordered = SmallVec::<[Value; 8]>::with_capacity(ir_fields.len());
        for f in &ir_fields {
            let fname = strs.get(f.name);
            if let Some(&(_, v)) = values.iter().find(|(id, _)| ids.get(*id) == fname) {
                ordered.push(v);
            } else {
                let fty = Ty::from_ir(f.ty);
                let z = b
                    .op("llvm.mlir.zero")
                    .result(fty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON);
                ordered.push(z);
            }
        }
        b.struct_make(ir, &ordered)
    }

    #[inline]
    fn ensure_type_scratch(&mut self, lw: &mut Lowerer, b: &mut Builder, at: NodeId, ty: TypeId) -> Result<(), String> {
        if let Some(ir) = self.ir(lw, at, ty)?
            && !self.scratch.contains_key(&ir)
        {
            let i64 = b.i64();
            let one = b.const_int(i64, 1);
            let ptr = b.ptr();
            let slot = b.op("llvm.alloca").operand(one).attr("elem_type", Attr::ty(ir)).result(ptr).build();
            self.scratch.insert(ir, slot.iter().next().copied().unwrap_or(Value::POISON));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn ensure_enum_scratch(&mut self, lw: &mut Lowerer, b: &mut Builder, at: NodeId, ety: TypeId) -> Result<(), String> {
        for storage in self.enum_scratch_tys(lw, at, ety)? {
            if !self.scratch.contains_key(&storage) {
                let i64 = b.i64();
                let one = b.const_int(i64, 1);
                let ptr = b.ptr();
                let slot = b.op("llvm.alloca").operand(one).attr("elem_type", Attr::ty(storage)).result(ptr).build();
                self.scratch.insert(storage, slot.iter().next().copied().unwrap_or(Value::POISON));
            }
        }
        Ok(())
    }

    /// Recursively ensures enum payload scratch slots for any payload-bearing enum inside a compile-time constant.
    fn ensure_const_enum_scratches(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ty: TypeId,
        v: &CtValue,
    ) -> Result<(), String> {
        let ty = self.concrete(ty);
        match (self.s.types.get(ty).clone(), v) {
            (Type::Tuple { elems, .. }, CtValue::Tuple(values)) => {
                for (&et, ev) in elems.iter().zip(values.iter()) {
                    self.ensure_const_enum_scratches(lw, b, at, et, ev)?;
                }
            }
            (Type::Array { elem, .. }, CtValue::Array(values)) => {
                for ev in values.iter() {
                    self.ensure_const_enum_scratches(lw, b, at, elem, ev)?;
                }
            }
            (Type::Nominal { entity, args }, CtValue::Record(values))
                if self.s.entities.get(entity).kind == EntityKind::Struct =>
            {
                if let Some(Header::Record(h)) = self.s.entities.header(entity) {
                    for f in h.fields.iter().filter(|f| !f.compile_time) {
                        if let Some((_, fv)) = values.iter().find(|(name, _)| *name == f.name) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            self.ensure_const_enum_scratches(lw, b, at, fty, fv)?;
                        }
                    }
                }
            }
            (Type::Nominal { entity, .. }, CtValue::Variant { .. })
                if self.s.entities.get(entity).kind == EntityKind::Enum =>
            {
                self.ensure_enum_scratch(lw, b, at, ty)?;
            }
            (Type::Nominal { entity, args }, CtValue::VariantOf { index, payload, .. })
                if self.s.entities.get(entity).kind == EntityKind::Enum =>
            {
                self.ensure_enum_scratch(lw, b, at, ty)?;
                if let Some(Header::Enum(h)) = self.s.entities.header(entity)
                    && let Some(var) = h.variants.get(*index as usize)
                {
                    for (&pt, pv) in var.payload.iter().zip(payload.iter()) {
                        let pt = crate::types::subst::subst(self.s, pt, entity, &args);
                        self.ensure_const_enum_scratches(lw, b, at, pt, pv)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    // MARK: Values

    /// The value of core node `id`; none for one of no run-time value (`()`, a branch that left).
    pub(super) fn lower(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, mut id: CoreId) -> Result<Option<Value>, String> {
        loop {
            let core = self.core;
            let node = core.node(id);
            let (at, ty) = (node.at, node.ty);
            self.find_restores(lw, at)?;
            if let Some(restore) = &self.restore {
                if restore.has_after(id) {
                    return self.lower_then_assert(lw, b, source, id);
                }
                if restore.has_before(id) {
                    self.assert_before(lw, b, source, at, id)?;
                }
            }
            self.locate_core(b, source, id, at);
            return match &node.kind {
            Kind::Unit | Kind::Undefined(_) => Ok(None),
            Kind::Global(g) => {
                let cty = self.concrete(ty);
                let Some(elem_ir) = self.ir(lw, at, cty)? else {
                    return Ok(None);
                };
                let ptr = self.global_addr(lw, b, at, *g)?;
                let loaded = b
                    .op("llvm.load")
                    .operand(ptr)
                    .result(elem_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "global load"))?;
                Ok(Some(loaded))
            }
            Kind::Int(v) => {
                let concrete_ty = self.concrete(ty);
                let Some(t) = self.ir(lw, at, ty)? else { return Ok(None) };
                match self.s.types.get(concrete_ty).clone() {
                    Type::Float { format, lanes, scalable } if lanes > 1 || scalable => {
                        let scalar_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                        let Some(st) = self.ir(lw, at, scalar_ty)? else { return Ok(None) };
                        let scalar = b.const_float(st, *v as f64);
                        Ok(b.op("vector.splat").operand(scalar).result(t).build().iter().next().copied())
                    }
                    Type::Int { bits, lanes, signed, scalable } if lanes > 1 || scalable => {
                        let scalar_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                        let Some(st) = self.ir(lw, at, scalar_ty)? else { return Ok(None) };
                        let scalar = b.const_int(st, *v);
                        Ok(b.op("vector.splat").operand(scalar).result(t).build().iter().next().copied())
                    }
                    Type::Float { .. } => Ok(Some(b.const_float(t, *v as f64))),
                    Type::Param { .. } if self.is_dil_generic() && *v == 0 => Ok(Some(b.gen_zero(t))),
                    Type::Param { .. } if self.is_dil_generic() && *v == 1 => Ok(Some(b.gen_one(t))),
                    _ => Ok(Some(b.const_int(t, *v))),
                }
            }
            Kind::BigInt(n) => self.big_int(lw, b, *n, ty),
            Kind::Real(n) => self.real(lw, b, *n, ty),
            Kind::Bool(v) => {
                let concrete_ty = self.concrete(ty);
                if matches!(self.s.types.get(concrete_ty), Type::Mask { lanes, scalable } if *lanes > 1 || *scalable) {
                    let Some(t) = self.ir(lw, at, ty)? else { return Ok(None) };
                    let scalar = b.const_bool(*v);
                    Ok(b.op("vector.splat").operand(scalar).result(t).build().iter().next().copied())
                } else {
                    Ok(Some(b.const_bool(*v)))
                }
            }
            Kind::Const(CtValue::Variant { index, .. }) => {
                let ty = self.concrete(ty);
                self.variant(lw, b, source, at, ty, *index, &[])
            }
            Kind::Const(v) => {
                let ty = self.concrete(ty);
                self.constant(lw, b, at, ty, v)
            }
            Kind::Fold { file, node } => {
                let ty = self.concrete(ty);
                let v = self.fold_value_or_wait_in(lw, *file, *node)?;
                self.constant(lw, b, at, ty, &v)
            }
            Kind::TraitHolds { file, node } => {
                let ty = self.concrete(ty);
                let v = self.trait_holds_or_wait(lw, *file, *node)?;
                self.constant(lw, b, at, ty, &v)
            }
            Kind::TypeCmp { lhs, rhs, eq } => {
                if !lw.reuse {
                    let resolve_ty = |fx: &mut Self, lw: &mut Lowerer, cid: CoreId| -> Result<Option<TypeId>, String> {
                        match &fx.core.node(cid).kind {
                            Kind::Const(CtValue::Type(t)) => Ok(Some(fx.concrete(*t))),
                            Kind::Fold { file, node } => match fx.fold_value_or_wait_in(lw, *file, *node) {
                                Ok(CtValue::Type(t)) => Ok(Some(fx.concrete(t))),
                                Ok(_) => Ok(None),
                                Err(e) if !lw.need.is_empty() => Err(e),
                                Err(_) => Ok(None),
                            },
                            _ => Ok(None),
                        }
                    };
                    if let (Some(lt), Some(rt)) = (resolve_ty(self, lw, *lhs)?, resolve_ty(self, lw, *rhs)?) {
                        return Ok(Some(b.const_bool(if *eq { lt == rt } else { lt != rt })));
                    }
                    let ty = self.concrete(ty);
                    let v = self.fold_value_or_wait(lw, at)?;
                    return self.constant(lw, b, at, ty, &v);
                }
                let Some(lv) = self.lower(lw, b, source, *lhs)? else {
                    return Err(self.not_yet(at, "type comparison missing lhs"));
                };
                let Some(rv) = self.lower(lw, b, source, *rhs)? else {
                    return Err(self.not_yet(at, "type comparison missing rhs"));
                };
                let pred = if *eq { IntPredicate::Eq } else { IntPredicate::Ne };
                Ok(Some(b.cmpi(pred, lv, rv)))
            }
            Kind::CtBuiltin { op, args } => {
                if !lw.reuse {
                    let ty = self.concrete(ty);
                    let v = self.fold_value_or_wait(lw, at)?;
                    return self.constant(lw, b, at, ty, &v);
                }
                let arg_ids: SmallVec<[CoreId; 4]> = core.items(*args).iter().copied().collect();
                let mut arg_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(arg_ids.len());
                let mut arg_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(arg_ids.len());
                for aid in arg_ids {
                    let aty = self.core.node(aid).ty;
                    let Some(ir_t) = self.ir(lw, self.core.node(aid).at, aty)? else {
                        return Err(self.not_yet(at, "comptime builtin arg has no IR type"));
                    };
                    let Some(v) = self.lower(lw, b, source, aid)? else {
                        return Err(self.not_yet(at, "comptime builtin arg produced no value"));
                    };
                    arg_vals.push(v);
                    arg_tys.push(ir_t);
                }
                let ret_ty = self.ir(lw, at, ty)?;
                let sym = op.host_symbol();
                if lw.ct_host_decls.insert(std::borrow::Cow::Borrowed(sym)) {
                    lw.pending_ct_hosts.push((std::borrow::Cow::Borrowed(sym), arg_tys, ret_ty));
                }
                let rets: SmallVec<[Ty; 1]> = ret_ty.into_iter().collect();
                let res = b
                    .op("func.call")
                    .attr("callee", Attr::sym(sym))
                    .operands(&arg_vals)
                    .results(&rets)
                    .build();
                Ok(res.iter().next().copied())
            }
            Kind::CtQuote(qidx) => self.lower_ct_quote(lw, b, source, at, ty, *qidx),
            Kind::CtTokens(tidx) => self.lower_ct_tokens(lw, b, source, at, ty, *tidx),
            Kind::CtInterp(iidx) => self.lower_ct_interp(lw, b, source, at, ty, *iidx),
            Kind::Bytes(bytes) => self.bytes(lw, b, at, bytes).map(Some),
            Kind::Local(l) => Ok(self.read(b, *l)),
            Kind::Param(i) => {
                if let Some((_, val)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == *i) {
                    let ty = self.concrete(ty);
                    return self.constant(lw, b, at, ty, val);
                }
                let v = self.params.get(*i as usize).copied().flatten();
                match v {
                    Some(ptr) if self.param_by_ptr(*i) => {
                        let elem = if self.is_closure {
                            let cty = self.concrete(ty);
                            self.ir(lw, at, cty)?
                        } else {
                            self.param_type(lw, *i as usize)?
                        };
                        let Some(elem_ty) = elem else {
                            return Ok(None);
                        };
                        Ok(b.op("llvm.load").operand(ptr).result(elem_ty).build().iter().next().copied())
                    }
                    v => Ok(v),
                }
            }
            Kind::Call { f, args } => self.call(lw, b, source, id, *f, core.args(*args)),
            Kind::Struct(fields) => {
                let ty = self.concrete(ty);
                let (entity, h, args) = self.record(ty).ok_or_else(|| self.not_yet(at, "a value of a type that is no struct"))?;
                let rec_fields = self
                    .s
                    .resolve_record_fields_cached(self.stages, entity, args, h)
                    .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                let mut values = SmallVec::<[(IdentifierId, TypeId, Value); 4]>::new();
                for (&f_id, fl) in core.items(*fields).iter().zip(rec_fields.iter().filter(|f| !f.compile_time)) {
                    let fty = crate::types::subst::subst(self.s, fl.ty, entity, args);
                    values.push((fl.name, fty, self.field_value(lw, b, source, f_id)?));
                }
                if self.s.build.safety_checks && !h.invariants.is_empty() {
                    self.locate(b, source, at);
                    self.emit_struct_invariant_checks(b, h, &values);
                }
                if self.transparent(h) {
                    return Ok(values.into_iter().find(|(_, fty, _)| !self.is_zst_marker(*fty)).map(|(_, _, v)| v));
                }
                let Some(ir) = self.ir(lw, at, ty)? else {
                    return Ok(None);
                };
                self.locate(b, source, at);
                let named: SmallVec<[(IdentifierId, Value); 4]> = values.into_iter().map(|(n, _, v)| (n, v)).collect();
                Ok(Some(self.struct_make_named(b, ir, &named)))
            }
            Kind::Union { value, .. } => {
                let ty = self.concrete(ty);
                let field_val = self.lower(lw, b, source, *value)?;
                let Some(union_ir) = self.ir(lw, at, ty)? else {
                    return Ok(None);
                };
                self.locate(b, source, at);
                let slot = self.alloc_local_ptr(b, union_ir)?;
                let u_size = self.sizer_self().type_layout(ty).map_or(0, |l| l.size);
                if u_size > 0 {
                    let zero = b.const_int(b.i8(), 0);
                    let len = b.const_int(b.i64(), i128::from(u_size));
                    b.op("llvm.intr.memset")
                        .operand(slot)
                        .operand(zero)
                        .operand(len)
                        .attr("isVolatile", Attr::Bool(false))
                        .build();
                }
                if let Some(v) = field_val {
                    b.op("llvm.store").operand(v).operand(slot).build();
                }
                Ok(b.op("llvm.load").operand(slot).result(union_ir).build().iter().next().copied())
            }
            Kind::Tuple(elems) => {
                let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "a tuple of no run-time value"))?;
                let mut values = SmallVec::<[Value; 4]>::new();
                for &e in core.items(*elems) {
                    values.push(self.field_value(lw, b, source, e)?);
                }
                self.locate(b, source, at);
                Ok(Some(b.struct_make(ir, &values)))
            }
            Kind::Array(elems) => {
                let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "an array of no run-time value"))?;
                let mut values = SmallVec::<[Value; 4]>::new();
                for &e in core.items(*elems) {
                    values.push(self.field_value(lw, b, source, e)?);
                }
                self.locate(b, source, at);
                let concrete_ty = self.concrete(ty);
                let op_name = if matches!(
                    self.s.types.get(concrete_ty),
                    Type::Int { lanes, scalable: false, .. }
                        | Type::Float { lanes, scalable: false, .. }
                        | Type::Mask { lanes, scalable: false }
                        if *lanes > 1
                ) {
                    "vector.from_elements"
                } else {
                    "array.make"
                };
                let out = b.op(op_name).operands(&values).result(ir).build();
                Ok(out.iter().next().copied())
            }
            Kind::ArrayElem { base, index } => {
                let Some(elem_ir) = self.ir(lw, at, ty)? else {
                    return Ok(None);
                };
                // Zero-copy fast path: when `base` already lives in memory (`Slot::Ptr`, pointer param, etc.),
                // GEP directly into it without loading the entire array.
                if self.can_expr_ptr(*base) {
                    let elem_ptr = self.expr_ptr(lw, b, source, id)?;
                    let out = b.op("llvm.load").operand(elem_ptr).result(elem_ir).build();
                    return Ok(out.iter().next().copied().map(|v| self.emit_range_hint(b, ty, v)));
                }
                let arr_val = self
                    .lower(lw, b, source, *base)?
                    .ok_or_else(|| self.not_yet(at, "an array of no run-time value"))?;
                self.locate(b, source, at);
                let idx_str = index.to_string();
                let out = b
                    .op("array.extract")
                    .operand(arr_val)
                    .attr("field", Attr::str(&idx_str))
                    .result(elem_ir)
                    .build();
                Ok(out.iter().next().copied().map(|v| self.emit_range_hint(b, ty, v)))
            }
            Kind::ArrayIndex { base, index } => self.lower_array_index(lw, b, source, id, at, ty, *base, *index),
            Kind::SliceFromArray { array, elem_ty, len } => {
                self.lower_slice_from_array(lw, b, source, at, ty, *array, *elem_ty, *len)
            }
            Kind::VariadicSliceConcat { parts, elem_ty } => {
                self.lower_variadic_slice_concat(lw, b, source, at, ty, *parts, *elem_ty)
            }
            Kind::Field { base, name } => self.lower_field(lw, b, source, at, ty, *base, *name),
            Kind::Deref(ptr_id) => {
                let ptr = self
                    .lower(lw, b, source, *ptr_id)?
                    .ok_or_else(|| self.not_yet(at, "dereferencing a pointer of no value"))?;
                let Some(elem_ir) = self.ir(lw, at, ty)? else {
                    return Ok(None);
                };
                self.locate(b, source, at);
                Ok(b
                    .op("llvm.load")
                    .operand(ptr)
                    .result(elem_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .map(|v| self.emit_range_hint(b, ty, v)))
            }
            Kind::AddrOf(inner) => {
                let ptr = self.expr_ptr(lw, b, source, *inner)?;
                Ok(Some(ptr))
            }
            Kind::Ir { file, form, values, types, attrs, spreads, strict } => {
                let out = self.ir_snippet(lw, b, source, (*file, *form), values, types, attrs, ty)?;
                self.ir_defaults(lw, b, *file, spreads, *strict)?;
                Ok(out)
            }
            Kind::Block { stmts, value } => {
                for &st in core.items(*stmts) {
                    if b.is_terminated() {
                        return Ok(None);
                    }
                    self.lower(lw, b, source, st)?;
                }
                match value {
                    Some(v) if !b.is_terminated() => {
                        id = *v;
                        continue;
                    }
                    _ => Ok(None),
                }
            }
            Kind::Let { local, value } => self.lower_let(lw, b, source, at, *local, *value),
            Kind::Assign { place, value } => self.lower_assign(lw, b, source, at, place, *value),
            Kind::MarkMoved(target) => {
                self.set_drop_flag(b, *target, false);
                Ok(None)
            }
            Kind::Drop { target, ty } => {
                self.emit_guarded_drop(lw, b, at, *target, *ty)?;
                Ok(None)
            }
            Kind::IfAlive { target, body } => self.lower_if_alive(lw, b, source, *target, *body),
            Kind::Scope { id, body } => self.scope(lw, b, source, at, ty, *id, *body),
            Kind::Element { base, index } => {
                let Some(res_ir) = self.ir(lw, at, ty)? else {
                    let _ = self.lower(lw, b, source, *base)?;
                    return Ok(None);
                };
                if self.can_expr_ptr(*base) {
                    let bty = self.concrete(core.node(*base).ty);
                    if let Ok(off) = self.sizer_self()
                        .keypath_byte_offset(bty, &[crate::comptime::value::KeyPathStep::TupleIndex(*index)])
                    {
                        let base_ptr = self.expr_ptr(lw, b, source, *base)?;
                        let elem_ptr = self.gep_byte_offset(b, at, base_ptr, off)?;
                        let loaded = b
                            .op("llvm.load")
                            .operand(elem_ptr)
                            .result(res_ir)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .unwrap_or(Value::POISON);
                        return Ok(Some(loaded));
                    }
                }
                let value = self.lower(lw, b, source, *base)?.ok_or_else(|| self.not_yet(at, "a tuple of no run-time value"))?;
                Ok(Some(b.struct_extract(value, &tuple_field_name(*index))))
            }
            Kind::Variant { index, payload } => {
                let ty = self.concrete(ty);
                self.variant(lw, b, source, at, ty, *index, core.items(*payload))
            }
            Kind::Is { value, index } => {
                let ety = self.concrete(core.node(*value).ty);
                if self.can_expr_ptr(*value) {
                    let ptr = self.expr_ptr(lw, b, source, *value)?;
                    if let Some(cmp) = self.is_variant_from_ptr(lw, b, at, ety, ptr, *index)? {
                        return Ok(Some(cmp));
                    }
                }
                let Some(v) = self.lower(lw, b, source, *value)? else {
                    // an enum that stores nothing has one variant, which the value is
                    if self.is_erased_zst(ety) {
                        return Ok(Some(b.const_bool(true)));
                    }
                    return Err(self.not_yet(at, "an enum of no run-time value"));
                };
                Ok(Some(self.is_variant(lw, b, at, ety, v, *index)?))
            }
            Kind::Payload { value, index, field } => {
                let ety = self.concrete(core.node(*value).ty);
                if self.can_expr_ptr(*value) {
                    let ptr = self.expr_ptr(lw, b, source, *value)?;
                    if let Some(loaded) = self.payload_from_ptr(lw, b, at, ety, ptr, *index, *field, ty)? {
                        return Ok(Some(self.emit_range_hint(b, ty, loaded)));
                    }
                }
                let v = self.lower(lw, b, source, *value)?.ok_or_else(|| self.not_yet(at, "an enum of no run-time value"))?;
                Ok(self.payload(lw, b, at, ety, v, *index, *field, ty)?.map(|pv| self.emit_range_hint(b, ty, pv)))
            }
            Kind::GenOp { op, lhs, rhs } => {
                use crate::desugar::core::GenOp;
                let l = self.lower(lw, b, source, *lhs)?.ok_or_else(|| self.not_yet(at, "missing lhs in generic op"))?;
                let r = self.lower(lw, b, source, *rhs)?.ok_or_else(|| self.not_yet(at, "missing rhs in generic op"))?;
                let unsigned = matches!(
                    self.s.types.get(self.core.node(*lhs).ty),
                    Type::Param { index, .. } if *index < 64 && (self.dil_unsigned_mask & (1u64 << *index)) != 0
                );
                self.locate_core(b, source, id, at);
                let out = match op {
                    GenOp::Add | GenOp::CheckedAdd => b.gen_add(l, r),
                    GenOp::Sub | GenOp::CheckedSub => b.gen_sub(l, r),
                    GenOp::Mul | GenOp::CheckedMul => b.gen_mul(l, r),
                    GenOp::And => b.gen_and(l, r),
                    GenOp::Or => b.gen_or(l, r),
                    GenOp::Xor => b.gen_xor(l, r),
                    GenOp::Eq => b.gen_eq(l, r),
                    GenOp::Ne => b.gen_ne(l, r),
                    GenOp::Lt => b.gen_lt(l, r, unsigned),
                    GenOp::Le => b.gen_le(l, r, unsigned),
                    GenOp::Gt => b.gen_gt(l, r, unsigned),
                    GenOp::Ge => b.gen_ge(l, r, unsigned),
                };
                Ok(Some(out))
            }
            Kind::Compare { op, a, b: rhs } => {
                // Constant string pattern equality (`s == "literal"` / `s is "literal"`):
                // compare length and bytes directly on the `@repr(transparent)` `memref<?xi8>`!
                if matches!(op, Cmp::Eq) {
                    let str_pair = match (&core.node(*a).kind, &core.node(*rhs).kind) {
                        (_, Kind::Bytes(lit)) => Some((*a, lit.clone())),
                        (Kind::Bytes(lit), _) => Some((*rhs, lit.clone())),
                        _ => None,
                    };
                    if let Some((str_node, lit)) = str_pair
                        && let Some(sval) = self.lower(lw, b, source, str_node)?
                        && matches!(
                            self.s.vm.context().get_type(sval.ty().ir().base()),
                            Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
                        )
                    {
                        return Ok(Some(self.emit_str_eq_const(b, sval, &lit)));
                    }
                }
                let aty = self.concrete(core.node(*a).ty);
                let x = self.lower(lw, b, source, *a)?.ok_or_else(|| self.not_yet(at, "a value of no run-time value"))?;
                let y = self.lower(lw, b, source, *rhs)?.ok_or_else(|| self.not_yet(at, "a value of no run-time value"))?;
                if matches!(self.s.types.get(aty), Type::Float { .. }) {
                    let fpred = match op {
                        Cmp::Eq => FloatPredicate::Oeq,
                        Cmp::Le => FloatPredicate::Ole,
                        Cmp::Ge => FloatPredicate::Oge,
                    };
                    return Ok(Some(b.cmpf(fpred, x, y)));
                }
                let signed = crate::types::ty::int_base_info(self.s, aty).is_some_and(|(_, _, s)| s);
                let pred = match (op, signed) {
                    (Cmp::Eq, _) => IntPredicate::Eq,
                    (Cmp::Le, true) => IntPredicate::Sle,
                    (Cmp::Le, false) => IntPredicate::Ule,
                    (Cmp::Ge, true) => IntPredicate::Sge,
                    (Cmp::Ge, false) => IntPredicate::Uge,
                };
                Ok(Some(b.cmpi(pred, x, y)))
            }
            Kind::Not(c) => {
                let v = self.lower(lw, b, source, *c)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?;
                let yes = b.const_bool(true);
                Ok(Some(b.xori(v, yes)))
            }
            Kind::KeyPathOffset(kp) => self.lower_keypath_offset(b, at, kp),
            Kind::KeyPathInfo(kp) => self.lower_keypath_info(lw, b, at, ty, kp),
            Kind::KeyPathGet { base, kp } => self.lower_keypath_get(lw, b, source, at, ty, *base, *kp),
            Kind::KeyPathSet { place, kp, value } => {
                self.lower_keypath_set(lw, b, source, at, place, *kp, *value)?;
                Ok(None)
            }
            Kind::MakeDyn { source: dyn_src, concrete, owned, .. } => {
                self.lower_make_dyn(lw, b, source, at, ty, *dyn_src, *concrete, *owned)
            }
            Kind::DynCall { receiver, slot, args, .. } => {
                self.lower_dyn_call(lw, b, source, at, ty, *receiver, *slot, core.args(*args))
            }
            Kind::DynField { receiver, slot, .. } => self.lower_dyn_field(lw, b, source, at, ty, *receiver, *slot),
            Kind::IndirectCall { callee, args } => {
                self.lower_indirect_call(lw, b, source, id, at, ty, *callee, core.args(*args))
            }
            Kind::MakeClosure { closure, captures } => {
                self.lower_make_closure(lw, b, source, at, ty, *closure, core.args(*captures))
            }
            Kind::CallClosure { closure, args } => {
                self.lower_call_closure(lw, b, source, at, ty, *closure, core.args(*args))
            }
            Kind::OutlinedLoop(ol) => {
                self.lower_outlined_loop(lw, b, source, at, ol)?;
                Ok(None)
            }
            Kind::WitnessVTable { concrete, trait_ty } => {
                self.lower_witness_vtable(lw, b, at, *concrete, *trait_ty)
            }
            Kind::WitnessMethod { concrete, trait_ty, name } => {
                self.lower_witness_method(lw, b, at, *concrete, *trait_ty, *name)
            }
            Kind::WitnessFieldOffset { concrete, name, .. } => {
                self.lower_witness_field_offset(b, at, *concrete, *name)
            }
            Kind::WitnessLayout { concrete, align } => self.lower_witness_layout(lw, b, at, *concrete, *align),
            Kind::VTableMeta { vtable, slot } => self.lower_vtable_meta(lw, b, source, at, *vtable, *slot),
            Kind::DynUpcast { source: src, sub_trait, slot, .. } => {
                let cty = self.concrete(ty);
                self.lower_dyn_upcast(lw, b, source, at, *src, *sub_trait, *slot, cty)
            }
            Kind::MemberDropThunk { drop_node } => self.lower_member_drop_thunk(lw, b, at, *drop_node),
            Kind::DropFn { ty_node, target_ty } => self.lower_drop_fn(lw, b, at, ty, *ty_node, *target_ty),
            Kind::Unreachable => {
                if !b.is_terminated() {
                    b.op("llvm.unreachable").build();
                }
                Ok(None)
            }
            Kind::If { cond, then, otherwise } => self.if_(lw, b, source, at, ty, *cond, *then, *otherwise),
            Kind::While { id: loop_id, cond, body, exits } => {
                let res = if *exits || cond.is_some_and(|c| self.chooses_branches(c)) {
                    self.cf_loop(lw, b, source, at, ty, *loop_id, None, *cond, *body)
                } else {
                    self.scf_while(lw, b, source, *cond, *body)
                };
                if let Some(hints) = self.core.loop_hint(id) {
                    self.stamp_loop_hints(b, hints);
                }
                res
            }
            Kind::Counted { id: loop_id, var, start, end, step, inclusive, body, exits } => {
                let counted = Counted { var: *var, start: *start, end: *end, step: *step, inclusive: *inclusive };
                let res = if *exits || *step <= 0 {
                    self.cf_loop(lw, b, source, at, ty, *loop_id, Some(counted), None, *body)
                } else {
                    self.counted(lw, b, source, at, counted, *body)
                };
                if let Some(hints) = self.core.loop_hint(id) {
                    self.stamp_loop_hints(b, hints);
                }
                res
            }
            Kind::Parallel(pl) => self.parallel_loop(lw, b, source, at, pl),
            Kind::Break { to, value } => {
                let targets = self.loops.get(to).copied().ok_or_else(|| self.not_yet(at, "a jump out of a structured loop"))?;
                if let (Some(dst_ptr), Some(v_id)) = (targets.dst_ptr, value) {
                    self.lower_into(lw, b, source, *v_id, dst_ptr)?;
                    if !b.is_terminated() {
                        let values = self.exit_carried(Some(targets));
                        b.br(targets.exit, &values);
                    }
                    return Ok(None);
                }
                let v = match value {
                    Some(v) => self.lower(lw, b, source, *v)?,
                    None => None,
                };
                if b.is_terminated() {
                    return Ok(None);
                }
                let mut values: SmallVec<[Value; 4]> = if targets.value { v.into_iter().collect() } else { SmallVec::new() };
                values.extend(self.exit_carried(Some(targets)));
                b.br(targets.exit, &values);
                Ok(None)
            }
            Kind::Continue(l) => {
                let targets = self.loops.get(l).copied().ok_or_else(|| self.not_yet(at, "a jump out of a structured loop"))?;
                b.br(targets.next, &[]);
                Ok(None)
            }
            // (run by the loop, in its header)
            Kind::Assert { clause: Some("loopChecks"), .. } => Ok(None),
            Kind::Assert { cond, msg: bound, clause: Some(tag @ ("measureDown" | "measureUp" | "measureUpTo")), .. } => self.lower_measure(lw, b, source, at, tag, *cond, *bound),
            Kind::Assert { cond, msg, loc, labels, clause, stripped } => match *stripped {
                false => self.lower_assert(lw, b, source, id, at, *cond, *msg, *loc, labels, *clause),
                // in a structured region there is no branch to take it out by, and nothing there is proved
                true if self.single_block => Ok(None),
                true => {
                    let i1 = b.i1();
                    // (a clause goes with the contracts, an `assert` with the safety checks)
                    let tag = if clause.is_some() { "contractCheck" } else { "safetyCheck" };
                    let on = b.op("arith.constant").attr("value", Attr::Bool(true)).attr(tag, Attr::unit()).result(i1).build();
                    let (check, done) = (b.block(&[]), b.block(&[]));
                    b.cond_br(on.one(), (check, &[]), (done, &[]));
                    b.at(check);
                    // it never prints, and building the message would be more than the proofs read
                    self.lower_assert(lw, b, source, id, at, *cond, None, *loc, &[], *clause)?;
                    b.br(done, &[]);
                    b.at(done);
                    Ok(None)
                }
            },
            Kind::Lifting { begin, unchecked, owed } => {
                let i1 = b.i1();
                let name = match (*owed, *begin) {
                    (false, true) => "liftBegin",
                    (false, false) => "liftEnd",
                    (true, true) => "owedBegin",
                    (true, false) => "owedEnd",
                };
                let mark = b.op("arith.constant").attr("value", Attr::Bool(true)).attr(name, Attr::unit());
                let mark = if *unchecked { mark.attr("liftUnchecked", Attr::unit()) } else { mark };
                mark.result(i1).build();
                Ok(None)
            }
            Kind::Panic { msg } => {
                let (tmpl, vals) = self.lower_trap_msg(lw, b, source, at, *msg, "explicit panic")?;
                self.locate_core(b, source, id, at);
                b.panic(&tmpl, &vals, &[]);
                Ok(None)
            }
            Kind::IntBase(val) => {
                id = *val;
                continue;
            }
            Kind::IntHolds { ty_node, val } => {
                let v = self
                    .lower(lw, b, source, *val)?
                    .ok_or_else(|| self.not_yet(at, "a restricted integer value of no run-time value"))?;
                let target_ty = match self.fold_value(*ty_node)? {
                    CtValue::Type(t) => self.concrete(t),
                    _ => return Err(self.not_yet(at, "a non-type argument to `builtin.integer.holds`")),
                };
                if let Some((_, range, _)) = crate::types::ty::within_range(self.s, target_ty) {
                    Ok(Some(self.emit_within_test(b, v, range)))
                } else {
                    Ok(Some(b.const_bool(true)))
                }
            }
            Kind::IntAssume(val) => self.lower_int_assume(lw, b, source, id, at, ty, *val),
            Kind::TypeInfoField { ty_node, ty_expr, field } => {
                self.lower_type_info_field(lw, b, source, at, ty, *ty_node, *ty_expr, *field)
            }
            Kind::TypeInfo { ty_node, target_ty } => {
                let resolved = match ty_node {
                    Some(tn) => self.fold_type(*tn)?,
                    None => self.concrete(*target_ty),
                };
                let record = self.type_info_const(lw, at, resolved)?;
                let Some(ir) = self.ir(lw, at, ty)? else {
                    return Ok(None);
                };
                let ptr = self.const_ptr(lw, b, at, &record)?;
                Ok(b.op("llvm.load").operand(ptr).result(ir).build().iter().next().copied())
            }
            Kind::Yield(v) => {
                if let Some(v) = v {
                    if let Some(val) = self.lower(lw, b, source, *v)? {
                        b.op("coro.yield").operand(val).build();
                    }
                }
                Ok(None)
            }
            Kind::Return(v) => self.lower_return(lw, b, source, at, *v),
        };
        }
    }

    #[inline(never)]
    fn lower_ct_quote(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        qidx: u32,
    ) -> Result<Option<Value>, String> {
        if !lw.reuse {
            let tree = self.s.sources.tree(self.file);
            let loc = if at.index() < tree.len() {
                super::place(self.s, self.file, tree.span(at).start_index())
            } else {
                "in expanded code".into()
            };
            return Err(format!("`#code {{ ... }}` is compile-time only and cannot be used at runtime ({loc})"));
        }
        let q = &self.core.ct_quotes[qidx as usize];
        let q_file = q.file;
        let q_body = q.body;
        let splice_items: SmallVec<[(NodeId, CoreId, TypeId); 4]> = q.splices.iter().copied().collect();
        let mut arg_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(splice_items.len());
        let mut arg_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(splice_items.len());
        let mut splice_specs: Vec<(NodeId, TypeId, bool)> = Vec::with_capacity(splice_items.len());
        for (ins_node, expr_core, raw_ty) in splice_items {
            let cty = self.concrete(raw_ty);
            let Some(ir_t) = self.ir(lw, self.core.node(expr_core).at, cty)? else {
                return Err(self.not_yet(at, "quote splice has no IR type"));
            };
            let by_ptr = self.type_pass_by_ptr(cty);
            let (val, sig_ty) = if by_ptr {
                if self.can_expr_ptr(expr_core) {
                    (self.expr_ptr(lw, b, source, expr_core)?, b.ptr())
                } else {
                    let v = self
                        .lower(lw, b, source, expr_core)?
                        .ok_or_else(|| self.not_yet(at, "quote splice produced no value"))?;
                    let slot = self.alloc_local_ptr(b, ir_t)?;
                    b.op("llvm.store").operand(v).operand(slot).build();
                    (slot, b.ptr())
                }
            } else {
                let v = self
                    .lower(lw, b, source, expr_core)?
                    .ok_or_else(|| self.not_yet(at, "quote splice produced no value"))?;
                (v, ir_t)
            };
            arg_vals.push(val);
            arg_tys.push(sig_ty);
            splice_specs.push((ins_node, cty, by_ptr));
        }
        let ret_ty = self.ir(lw, at, ty)?;
        let sym = format!("__ct_quote${}${}", q_file.index(), q_body.index());
        crate::comptime::host::ensure_quote_host_registered(
            self.s,
            &sym,
            q_file,
            q_body,
            splice_specs.into_boxed_slice(),
        );
        if lw.ct_host_decls.insert(std::borrow::Cow::Owned(sym.clone())) {
            lw.pending_ct_hosts.push((std::borrow::Cow::Owned(sym.clone()), arg_tys, ret_ty));
        }
        let rets: SmallVec<[Ty; 1]> = ret_ty.into_iter().collect();
        let res = b
            .op("func.call")
            .attr("callee", Attr::sym(&sym))
            .operands(&arg_vals)
            .results(&rets)
            .build();
        Ok(res.iter().next().copied())
    }

    #[inline(never)]
    fn lower_ct_tokens(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        tidx: u32,
    ) -> Result<Option<Value>, String> {
        if !lw.reuse {
            return Err(self.not_yet(at, "a `#tokens { ... }` quote at runtime"));
        }
        let q = &self.core.ct_token_quotes[tidx as usize];
        let q_file = q.file;
        let q_node = q.node;
        let ret_ty = self.ir(lw, at, ty)?;
        if q.splices.is_empty() {
            let tmpl = crate::comptime::token_stream::get_or_build_token_quote_template(
                self.s,
                q_file,
                q_node,
            );
            let handle = match tmpl.as_ref() {
                crate::comptime::token_stream::TokenQuoteTemplate::Static { stream, handle } => {
                    *handle.get_or_init(|| {
                        if stream.is_empty()
                            && matches!(stream.span, crate::comptime::value::CtTokenSpan::Synthetic)
                        {
                            self.s.vm.handles().empty_token_stream()
                        } else {
                            self.s
                                .vm
                                .handles()
                                .intern(CtValue::TokenStream(Box::new(stream.clone())))
                        }
                    })
                }
                crate::comptime::token_stream::TokenQuoteTemplate::Dynamic { .. } => {
                    self.s.vm.handles().empty_token_stream()
                }
            };
            return Ok(ret_ty.map(|t| b.const_int(t, i128::from(handle))));
        }
        let splice_items: SmallVec<[(CoreId, TypeId); 4]> = q.splices.iter().copied().collect();
        let mut arg_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(splice_items.len());
        let mut arg_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(splice_items.len());
        let mut splice_specs: Vec<(TypeId, bool)> = Vec::with_capacity(splice_items.len());
        let mut spec_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (expr_core, raw_ty) in splice_items {
            let cty = self.concrete(raw_ty);
            let Some(ir_t) = self.ir(lw, self.core.node(expr_core).at, cty)? else {
                return Err(self.not_yet(at, "token quote splice has no IR type"));
            };
            let by_ptr = self.type_pass_by_ptr(cty);
            let (val, sig_ty) = if by_ptr {
                if self.can_expr_ptr(expr_core) {
                    (self.expr_ptr(lw, b, source, expr_core)?, b.ptr())
                } else {
                    let v = self
                        .lower(lw, b, source, expr_core)?
                        .ok_or_else(|| self.not_yet(at, "token quote splice produced no value"))?;
                    let slot = self.alloc_local_ptr(b, ir_t)?;
                    b.op("llvm.store").operand(v).operand(slot).build();
                    (slot, b.ptr())
                }
            } else {
                let v = self
                    .lower(lw, b, source, expr_core)?
                    .ok_or_else(|| self.not_yet(at, "token quote splice produced no value"))?;
                (v, ir_t)
            };
            spec_hash = (spec_hash ^ (cty.index() as u64)).wrapping_mul(0x1000_0000_01b3);
            spec_hash = (spec_hash ^ u64::from(by_ptr)).wrapping_mul(0x1000_0000_01b3);
            arg_vals.push(val);
            arg_tys.push(sig_ty);
            splice_specs.push((cty, by_ptr));
        }
        let sym = format!("__ct_tokens${}${}${:x}", q_file.index(), q_node.index(), spec_hash);
        crate::comptime::host::ensure_token_quote_host_registered(
            self.s,
            &sym,
            q_file,
            q_node,
            splice_specs.into_boxed_slice(),
        );
        if lw.ct_host_decls.insert(std::borrow::Cow::Owned(sym.clone())) {
            lw.pending_ct_hosts.push((std::borrow::Cow::Owned(sym.clone()), arg_tys, ret_ty));
        }
        let rets: SmallVec<[Ty; 1]> = ret_ty.into_iter().collect();
        let res = b
            .op("func.call")
            .attr("callee", Attr::sym(&sym))
            .operands(&arg_vals)
            .results(&rets)
            .build();
        Ok(res.iter().next().copied())
    }

    #[inline(never)]
    fn lower_ct_interp(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        iidx: u32,
    ) -> Result<Option<Value>, String> {
        if !lw.reuse {
            return Err(self.not_yet(at, "an interpolated string at runtime"));
        }
        let interp = &self.core.ct_interps[iidx as usize];
        let i_file = interp.file;
        let i_node = interp.node;
        let arg_items: SmallVec<[(CoreId, TypeId); 4]> = interp.args.iter().copied().collect();
        let mut arg_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(arg_items.len());
        let mut arg_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(arg_items.len());
        let mut arg_specs: Vec<(TypeId, bool)> = Vec::with_capacity(arg_items.len());
        for (expr_core, raw_ty) in arg_items {
            let cty = self.concrete(raw_ty);
            let Some(ir_t) = self.ir(lw, self.core.node(expr_core).at, cty)? else {
                return Err(self.not_yet(at, "interpolated string arg has no IR type"));
            };
            let by_ptr = self.type_pass_by_ptr(cty);
            let (val, sig_ty) = if by_ptr {
                if self.can_expr_ptr(expr_core) {
                    (self.expr_ptr(lw, b, source, expr_core)?, b.ptr())
                } else {
                    let v = self
                        .lower(lw, b, source, expr_core)?
                        .ok_or_else(|| self.not_yet(at, "interpolated string arg produced no value"))?;
                    let slot = self.alloc_local_ptr(b, ir_t)?;
                    b.op("llvm.store").operand(v).operand(slot).build();
                    (slot, b.ptr())
                }
            } else {
                let v = self
                    .lower(lw, b, source, expr_core)?
                    .ok_or_else(|| self.not_yet(at, "interpolated string arg produced no value"))?;
                (v, ir_t)
            };
            arg_vals.push(val);
            arg_tys.push(sig_ty);
            arg_specs.push((cty, by_ptr));
        }
        let concrete_ret = self.concrete(ty);
        let ret_ty = self.ir(lw, at, concrete_ret)?;
        let mut spec_hash: u64 = 0xcbf29ce484222325;
        spec_hash = (spec_hash ^ concrete_ret.value() as u64).wrapping_mul(0x100000001b3);
        for &(t, bp) in &arg_specs {
            spec_hash = (spec_hash ^ t.value() as u64).wrapping_mul(0x100000001b3);
            spec_hash = (spec_hash ^ u64::from(bp)).wrapping_mul(0x100000001b3);
        }
        let sym = format!("__ct_interp${}${}${:x}", i_file.index(), i_node.index(), spec_hash);
        crate::comptime::host::ensure_interp_host_registered(
            self.s,
            &sym,
            i_file,
            i_node,
            arg_specs.into_boxed_slice(),
            concrete_ret,
        );
        if lw.ct_host_decls.insert(std::borrow::Cow::Owned(sym.clone())) {
            lw.pending_ct_hosts.push((std::borrow::Cow::Owned(sym.clone()), arg_tys, ret_ty));
        }
        let rets: SmallVec<[Ty; 1]> = ret_ty.into_iter().collect();
        let res = b
            .op("func.call")
            .attr("callee", Attr::sym(&sym))
            .operands(&arg_vals)
            .results(&rets)
            .build();
        Ok(res.iter().next().copied())
    }

    #[inline(never)]
    fn lower_array_index(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        ty: TypeId,
        base: CoreId,
        index: CoreId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let Some(elem_ir) = self.ir(lw, at, ty)? else {
            return Ok(None);
        };
        let bty = self.concrete(core.node(base).ty);
        if self.is_dil_generic()
            && matches!(self.s.types.get(bty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice)
        {
            let memref_val = self
                .lower(lw, b, source, base)?
                .ok_or_else(|| self.not_yet(at, "a generic slice of no run-time value"))?;
            let idx_val = self
                .lower(lw, b, source, index)?
                .ok_or_else(|| self.not_yet(at, "an index of no run-time value"))?;
            let idx_ty = b.index();
            let idx = if idx_val.ty() == idx_ty {
                idx_val
            } else {
                b.index_castui(idx_val, idx_ty)
            };
            self.locate(b, source, at);
            let c0 = b.const_index(0);
            let len = b
                .op("memref.dim")
                .operand(memref_val)
                .operand(c0)
                .result(idx_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "generic slice memref.dim"))?;
            let in_bounds = b.cmpi(dark_lang_dil::builder::prelude::IntPredicate::Ult, idx, len);
            let tmpl = dark_lang_dil::builder::prelude::Template::new().text("index out of bounds");
            b.assert(in_bounds, &tmpl, &[], &[]);
            let out = b
                .op("memref.load")
                .operand(memref_val)
                .operand(idx)
                .result(elem_ir)
                .build();
            return Ok(out.iter().next().copied());
        }
        if matches!(self.s.types.get(bty), Type::MemRef { .. }) {
            let memref_val = self
                .lower(lw, b, source, base)?
                .ok_or_else(|| self.not_yet(at, "a memref of no run-time value"))?;
            let idx_val = self
                .lower(lw, b, source, index)?
                .ok_or_else(|| self.not_yet(at, "an index of no run-time value"))?;
            let idx = if idx_val.ty() == b.index() {
                idx_val
            } else {
                b.index_castui(idx_val, b.index())
            };
            self.locate(b, source, at);
            let memref_elem_matches = matches!(
                self.s.vm.context().get_type(memref_val.ty().ir().base()),
                Some(dark_lang_dil::parser::ir::types::Type::Memref { elem, .. }) if *elem == elem_ir.ir()
            );
            if !memref_elem_matches {
                return self.lower_erased_memref_load(b, at, ty, memref_val, idx, elem_ir);
            }
            let out = b
                .op("memref.load")
                .operand(memref_val)
                .operand(idx)
                .result(elem_ir)
                .build();
            return Ok(out.iter().next().copied().map(|v| self.emit_range_hint(b, ty, v)));
        }
        // Zero-copy fast path: when `base` already lives in memory (`Slot::Ptr`, pointer param, etc.),
        // GEP directly into it without loading or spilling the array.
        if self.can_expr_ptr(base) {
            let elem_ptr = self.expr_ptr(lw, b, source, id)?;
            let out = b.op("llvm.load").operand(elem_ptr).result(elem_ir).build();
            return Ok(out.iter().next().copied().map(|v| self.emit_range_hint(b, ty, v)));
        }
        let arr_ty = core.node(base).ty;
        let arr_ir = self
            .ir(lw, at, arr_ty)?
            .ok_or_else(|| self.not_yet(at, "an array of no run-time value"))?;
        let arr_val = self
            .lower(lw, b, source, base)?
            .ok_or_else(|| self.not_yet(at, "an array of no run-time value"))?;
        self.locate(b, source, at);
        // Constant integer index: direct `array.extract` (no stack spill!).
        if let Kind::Int(k) = core.node(index).kind
            && k >= 0
        {
            let idx_str = k.to_string();
            let out = b
                .op("array.extract")
                .operand(arr_val)
                .attr("field", Attr::str(&idx_str))
                .result(elem_ir)
                .build();
            return Ok(out.iter().next().copied());
        }
        // Runtime index: spill array to a scratch slot, GEP element `index`, and load.
        let idx_val = self
            .lower(lw, b, source, index)?
            .ok_or_else(|| self.not_yet(at, "an index of no run-time value"))?;
        let idx_i64 = if idx_val.ty() == b.index() {
            b.index_castui(idx_val, b.i64())
        } else if idx_val.ty() == b.i64() {
            idx_val
        } else {
            b.extui(idx_val, b.i64())
        };
        let ptr_ty = b.ptr();
        let slot = self.alloc_local_ptr(b, arr_ir)?;
        b.op("llvm.store").operand(arr_val).operand(slot).build();
        let elem_ptr = b
            .op("llvm.getelementptr")
            .operand(slot)
            .operand(idx_i64)
            .attr("elem_type", Attr::ty(elem_ir))
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "array element GEP"))?;
        let out = b.op("llvm.load").operand(elem_ptr).result(elem_ir).build();
        Ok(out.iter().next().copied())
    }

    #[inline(never)]
    fn lower_slice_from_array(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        array: Option<CoreId>,
        elem_ty: TypeId,
        len: u64,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let elem_ty = self.concrete(elem_ty);
        let slice_ir = self
            .ir(lw, at, ty)?
            .ok_or_else(|| self.not_yet(at, "a variadic slice of no run-time value"))?;
        self.locate(b, source, at);
        let ptr_ty = b.ptr();
        let data_ptr = match array {
            Some(arr_id) if len > 0 => {
                let arr_ty = core.node(arr_id).ty;
                let arr_ir = self
                    .ir(lw, at, arr_ty)?
                    .ok_or_else(|| self.not_yet(at, "a variadic array of no run-time value"))?;
                let slot = self.alloc_local_ptr(b, arr_ir)?;
                if self.can_lower_into(arr_id) {
                    self.lower_into(lw, b, source, arr_id, slot)?;
                } else {
                    let arr_val = self
                        .lower(lw, b, source, arr_id)?
                        .ok_or_else(|| self.not_yet(at, "a variadic array of no run-time value"))?;
                    b.op("llvm.store").operand(arr_val).operand(slot).build();
                }
                slot
            }
            _ => {
                let align = self.sizer_self()
                    .type_layout(elem_ty)
                    .map(|l| l.align.max(1) as i64)
                    .unwrap_or(1);
                let word = b.const_int(b.i64(), align);
                b.op("llvm.inttoptr")
                    .operand(word)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "empty variadic slice pointer"))?
            }
        };
        let len_val = b.const_index(len as i64);
        Ok(Some(self.call_slice_from_raw(lw, b, at, elem_ty, slice_ir, data_ptr, len_val)?))
    }

    fn lower_variadic_slice_concat(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        parts: crate::desugar::core::CoreRange,
        elem_ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let elem_ty = self.concrete(elem_ty);
        let slice_ir = self
            .ir(lw, at, ty)?
            .ok_or_else(|| self.not_yet(at, "a variadic slice of no run-time value"))?;
        let elem_ir = self
            .ir(lw, at, elem_ty)?
            .ok_or_else(|| self.not_yet(at, "a variadic slice element of no run-time value"))?;
        let elem_size = self
            .sizer_self()
            .type_layout(elem_ty)
            .map(|l| l.size as i64)
            .unwrap_or(0);
        let ptr_ty = b.ptr();
        let i64_ty = b.i64();
        let idx_ty = b.index();
        let c0_idx = b.const_index(0);
        let c1_i64 = b.const_int(i64_ty, 1);

        enum PartVal {
            Scalar(Value),
            Slice { src_ptr: Value, len_i64: Value },
        }

        let part_ids: SmallVec<[CoreId; 8]> = core.items(parts).iter().copied().collect();
        let mut lowered: SmallVec<[PartVal; 8]> = SmallVec::with_capacity(part_ids.len());
        let mut total_i64 = b.const_int(i64_ty, 0);

        for pid in part_ids {
            let pty = self.concrete(core.node(pid).ty);
            let is_slice = matches!(self.s.types.get(pty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice);
            let val = self
                .lower(lw, b, source, pid)?
                .ok_or_else(|| self.not_yet(at, "variadic slice part has no run-time value"))?;
            self.locate(b, source, at);
            if is_slice {
                let p_ir = self
                    .ir(lw, at, pty)?
                    .ok_or_else(|| self.not_yet(at, "slice part has no IR type"))?;
                let (src_ptr, len_idx) = if matches!(
                    self.s.vm.context().get_type(p_ir.ir().base()),
                    Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
                ) {
                    let pidx = b
                        .op("memref.extract_aligned_pointer_as_index")
                        .operand(val)
                        .result(idx_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "memref ptr extract"))?;
                    let pi64 = b
                        .op("arith.index_cast")
                        .operand(pidx)
                        .result(i64_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "index_cast"))?;
                    let sp = b
                        .op("llvm.inttoptr")
                        .operand(pi64)
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "inttoptr"))?;
                    let lidx = b
                        .op("memref.dim")
                        .operand(val)
                        .operand(c0_idx)
                        .result(idx_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "memref.dim"))?;
                    (sp, lidx)
                } else {
                    (b.struct_extract(val, "ptr"), b.struct_extract(val, "len"))
                };
                let len_i64 = b
                    .op("arith.index_cast")
                    .operand(len_idx)
                    .result(i64_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "slice len index_cast"))?;
                total_i64 = b
                    .op("arith.addi")
                    .operand(total_i64)
                    .operand(len_i64)
                    .result(i64_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "slice total len add"))?;
                lowered.push(PartVal::Slice { src_ptr, len_i64 });
            } else {
                total_i64 = b
                    .op("arith.addi")
                    .operand(total_i64)
                    .operand(c1_i64)
                    .result(i64_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "slice total len add"))?;
                lowered.push(PartVal::Scalar(val));
            }
        }

        // Stack-allocate `max(total_i64, 1)` elements of `elem_ir`.
        let alloc_cnt = b
            .op("arith.maxsi")
            .operand(total_i64)
            .operand(c1_i64)
            .result(i64_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "variadic slice maxsi"))?;
        let buf = b
            .op("llvm.alloca")
            .operand(alloc_cnt)
            .attr("elem_type", Attr::ty(elem_ir))
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "variadic slice alloca"))?;

        let mut cursor = b.const_int(i64_ty, 0);
        let elem_sz_val = b.const_int(i64_ty, elem_size);
        for part in lowered {
            let dst = b
                .op("llvm.getelementptr")
                .operand(buf)
                .operand(cursor)
                .attr("elem_type", Attr::ty(elem_ir))
                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "variadic slice GEP"))?;
            match part {
                PartVal::Scalar(v) => {
                    b.op("llvm.store").operand(v).operand(dst).build();
                    cursor = b
                        .op("arith.addi")
                        .operand(cursor)
                        .operand(c1_i64)
                        .result(i64_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "variadic slice cursor add"))?;
                }
                PartVal::Slice { src_ptr, len_i64 } => {
                    let nbytes = b
                        .op("arith.muli")
                        .operand(len_i64)
                        .operand(elem_sz_val)
                        .result(i64_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "variadic slice nbytes"))?;
                    b.op("llvm.intr.memcpy")
                        .operand(dst)
                        .operand(src_ptr)
                        .operand(nbytes)
                        .build();
                    cursor = b
                        .op("arith.addi")
                        .operand(cursor)
                        .operand(len_i64)
                        .result(i64_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "variadic slice cursor add"))?;
                }
            }
        }

        let total_idx = b
            .op("arith.index_cast")
            .operand(total_i64)
            .result(idx_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "variadic slice len index_cast"))?;
        Ok(Some(self.call_slice_from_raw(lw, b, at, elem_ty, slice_ir, buf, total_idx)?))
    }

    #[inline(never)]
    fn lower_field(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        base: CoreId,
        name: IdentifierId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        if let Kind::Const(CtValue::Record(fields)) = &core.node(base).kind
            && let Some((_, fv)) = fields.iter().find(|(k, _)| *k == name)
        {
            return self.constant(lw, b, at, ty, fv);
        }
        let bty = self.concrete(core.node(base).ty);
        // In comptime VM mode, `Span` is an opaque `i64` handle: read `.file`/`.line`/`.col` via host intrinsics.
        if lw.reuse
            && matches!(self.s.types.get(bty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.span)
        {
            let Some(field_ir) = self.ir(lw, at, ty)? else {
                let _ = self.lower(lw, b, source, base)?;
                return Ok(None);
            };
            let handle_val = self
                .lower(lw, b, source, base)?
                .ok_or_else(|| self.not_yet(at, "Span base produced no handle"))?;
            let sym = match self.s.stores.identifiers().get(name) {
                "file" => "__ct_span_file",
                "line" => "__ct_span_line",
                "col" => "__ct_span_col",
                _ => return Err(self.not_yet(at, "unknown Span field")),
            };
            let mut arg_tys: SmallVec<[Ty; 4]> = SmallVec::new();
            arg_tys.push(handle_val.ty());
            if lw.ct_host_decls.insert(std::borrow::Cow::Borrowed(sym)) {
                lw.pending_ct_hosts.push((std::borrow::Cow::Borrowed(sym), arg_tys, Some(field_ir)));
            }
            let res = b
                .op("func.call")
                .attr("callee", Attr::sym(sym))
                .operands(&[handle_val])
                .results(&[field_ir])
                .build();
            return Ok(res.iter().next().copied());
        }
        // Union field projection: every field aliases byte offset 0 of the union's storage.
        if let Type::Nominal { entity, .. } = self.s.types.get(bty)
            && self.s.entities.get(*entity).kind == EntityKind::Union
        {
            let Some(field_ir) = self.ir(lw, at, ty)? else {
                let _ = self.lower(lw, b, source, base)?;
                return Ok(None);
            };
            if self.can_expr_ptr(base) {
                let ptr = self.expr_ptr(lw, b, source, base)?;
                self.locate(b, source, at);
                let Some(loaded) = b.op("llvm.load").operand(ptr).result(field_ir).build().iter().next().copied() else {
                    return Ok(None);
                };
                return Ok(Some(self.emit_range_hint(b, ty, loaded)));
            }
            let uval = self
                .lower(lw, b, source, base)?
                .ok_or_else(|| self.not_yet(at, "a union of no run-time value"))?;
            let union_ir = self
                .ir(lw, at, bty)?
                .ok_or_else(|| self.not_yet(at, "a union of no run-time value"))?;
            self.locate(b, source, at);
            let slot = self.alloc_local_ptr(b, union_ir)?;
            b.op("llvm.store").operand(uval).operand(slot).build();
            let Some(loaded) = b.op("llvm.load").operand(slot).result(field_ir).build().iter().next().copied() else {
                return Ok(None);
            };
            return Ok(Some(self.emit_range_hint(b, ty, loaded)));
        }
        let (entity, h, args) = self.record(bty).ok_or_else(|| self.not_yet(at, "a member of a value that is no struct"))?;
        // a `()` field: no run-time value to read
        let Some(field_ir) = self.ir(lw, at, ty)? else {
            let _ = self.lower(lw, b, source, base)?;
            return Ok(None);
        };
        if self.transparent(h) && self.is_zst_marker(self.concrete(ty)) {
            return Ok(Some(b.struct_make(field_ir, &[])));
        }
        let pure_base = matches!(core.node(base).kind, Kind::Local(_) | Kind::Param(_));
        // an invariant is a fact only where it is shown: with safety checks on, and not of a struct written here
        let assumed = self.s.build.safety_checks && !self.restore.as_ref().is_some_and(|r| r.written.contains(&entity));
        // Zero-copy fast path: when `base` lives in memory (`!llvm.ptr`) and is not bit-packed, GEP straight to the field and load only it.
        if !h.repr.contains(&self.s.common.packed) && self.can_expr_ptr(base) {
            let base_ptr = self.expr_ptr(lw, b, source, base)?;
            let field_ptr = if self.transparent(h) {
                base_ptr
            } else {
                self.gep_field_offset(b, at, base_ptr, bty, &[name])?
            };
            self.locate(b, source, at);
            let Some(loaded) = b.op("llvm.load").operand(field_ptr).result(field_ir).build().iter().next().copied() else {
                return Ok(None);
            };
            let mut out = self.emit_range_hint(b, ty, loaded);
            if assumed {
                out = self.emit_field_invariant_range_hint(b, h, name, ty, out);
            }
            if assumed && pure_base && !h.invariants.is_empty() {
                self.emit_relational_invariant_assumes_from_ptr(lw, b, at, entity, h, args, bty, base_ptr, name, ty, out)?;
            }
            return Ok(Some(out));
        }
        let value = self.lower(lw, b, source, base)?.ok_or_else(|| self.not_yet(at, "a struct of no run-time value"))?;
        if self.transparent(h) {
            let mut out = self.emit_range_hint(b, ty, value);
            if assumed {
                out = self.emit_field_invariant_range_hint(b, h, name, ty, out);
            }
            return Ok(Some(out));
        }
        self.locate(b, source, at);
        let extracted = b.struct_extract(value, self.s.stores.identifiers().get(name));
        let mut out = self.emit_range_hint(b, ty, extracted);
        if assumed {
            out = self.emit_field_invariant_range_hint(b, h, name, ty, out);
        }
        if assumed && pure_base && !h.invariants.is_empty() {
            self.emit_relational_invariant_assumes_from_val(entity, h, args, b, value, name, ty, out);
        }
        Ok(Some(out))
    }

    #[inline(never)]
    fn lower_let(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        local: LocalId,
        value: CoreId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let local_ty = self.concrete(core.locals[local.0 as usize].ty);
        let val_ty = self.concrete(core.node(value).ty);
        let is_some_fn_coerce = matches!(self.s.types.get(val_ty), Type::SomeFn { .. })
            && matches!(self.s.types.get(local_ty), Type::Fn { .. });
        // Result Location Semantics (RLS): initialize pointer-backed locals in place,
        // avoiding whole-aggregate `struct.make`/`array.make` + `llvm.store` copies.
        if !is_some_fn_coerce
            && local_ty == val_ty
            && let Slot::Ptr(p, _) = self.slots[local.0 as usize]
            && self.can_lower_into(value)
        {
            self.lower_into(lw, b, source, value, p)?;
            self.set_drop_flag(b, DropTarget::Local(local), true);
            return Ok(None);
        }
        let v = if is_some_fn_coerce {
            Some(self.coerce_some_fn_to_fn(lw, b, source, at, value, val_ty, local_ty)?)
        } else {
            self.lower(lw, b, source, value)?
        };
        match (self.slots[local.0 as usize], v) {
            (Slot::Mem(m), Some(v)) => b.store(v, m, &[]),
            (Slot::Ptr(p, _), Some(v)) => {
                b.op("llvm.store").operand(v).operand(p).build();
            }
            (_, Some(v)) => {
                if let Some(id) = self.core.local(local).name
                    && b.value_name(v).is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
                {
                    b.rename(v, self.s.stores.identifiers().get(id));
                }
                self.slots[local.0 as usize] = Slot::Value(v);
                if self.top && self.entry_block == Some(b.current_block()) && !self.core.local(local).assigned {
                    self.top_locals.insert(local);
                }
            }
            _ => {}
        }
        self.set_drop_flag(b, DropTarget::Local(local), true);
        Ok(None)
    }

    #[inline(never)]
    fn lower_assign(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        place: &Place,
        value: CoreId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let place_ty = self.concrete(place.ty);
        let val_ty = self.concrete(core.node(value).ty);
        let is_some_fn_coerce = matches!(self.s.types.get(val_ty), Type::SomeFn { .. })
            && matches!(self.s.types.get(place_ty), Type::Fn { .. });
        let is_overwrite_drop_place = !crate::types::header::is_copy(self.s, val_ty)
            && self.place_is_ptr(place)
            && match place.root {
                Root::Local(_) => !place.fields.is_empty(),
                Root::Param(p) => {
                    if place.fields.is_empty() {
                        self.param_is_inout(p)
                    } else {
                        !self.param_is_out(p)
                    }
                }
                Root::Global(_) => true,
                Root::Expr(e) => self.expr_is_initialized_place(e),
            };
        // a global's old value is dropped from a copy, once the new one is in place
        let in_global = matches!(place.root, Root::Global(_)) && is_overwrite_drop_place;
        if !is_some_fn_coerce
            && !in_global
            && (place.fields.is_empty() || !matches!(self.s.types.get(val_ty), Type::SomeFn { .. }))
            && (!place.fields.is_empty() || place_ty == val_ty)
            && self.place_is_ptr(place)
            && self.can_lower_into(value)
            && !self.assign_may_alias(place, value)
        {
            let target_ptr = self.place_ptr(lw, b, source, at, place)?;
            if is_overwrite_drop_place
                && let Some(glue_sym) = self.intern_drop_glue(lw, at, val_ty)?
            {
                b.op("func.call").attr("callee", Attr::sym(&glue_sym)).operand(target_ptr).build();
            }
            self.lower_into(lw, b, source, value, target_ptr)?;
            if place.fields.is_empty() {
                match place.root {
                    Root::Local(l) => self.set_drop_flag(b, DropTarget::Local(l), true),
                    Root::Param(p) => self.set_drop_flag(b, DropTarget::Param(p), true),
                    Root::Global(_) | Root::Expr(_) => {}
                }
            }
            return Ok(None);
        }
        let v = if is_some_fn_coerce {
            Some(self.coerce_some_fn_to_fn(lw, b, source, at, value, val_ty, place_ty)?)
        } else {
            self.lower(lw, b, source, value)?
        };
        if is_overwrite_drop_place
            && let Some(glue_sym) = self.intern_drop_glue(lw, at, val_ty)?
        {
            let target_ptr = self.place_ptr(lw, b, source, at, place)?;
            let old = if in_global { self.copy_out(lw, b, at, target_ptr, val_ty)? } else { target_ptr };
            if !in_global {
                b.op("func.call").attr("callee", Attr::sym(&glue_sym)).operand(old).build();
            }
            if let Some(v) = v {
                b.op("llvm.store").operand(v).operand(target_ptr).build();
            }
            if in_global {
                b.op("func.call").attr("callee", Attr::sym(&glue_sym)).operand(old).build();
            }
            return Ok(None);
        }
        if let Some(v) = v {
            self.write(lw, b, source, at, place, v)?;
            if place.fields.is_empty()
                && let Root::Param(p) = place.root
                && let Some(&slot) = self.param_drop_slots.get(&p)
            {
                b.op("llvm.store").operand(v).operand(slot).build();
            }
        }
        if place.fields.is_empty() {
            match place.root {
                Root::Local(l) => self.set_drop_flag(b, DropTarget::Local(l), true),
                Root::Param(p) => self.set_drop_flag(b, DropTarget::Param(p), true),
                Root::Global(_) | Root::Expr(_) => {}
            }
        }
        Ok(None)
    }

    #[inline(never)]
    fn lower_if_alive(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        target: DropTarget,
        body_id: CoreId,
    ) -> Result<Option<Value>, String> {
        if b.is_terminated() {
            return Ok(None);
        }
        let Some(&flag) = self.drop_flags.get(&target) else {
            let _ = self.lower(lw, b, source, body_id)?;
            return Ok(None);
        };
        let i1_ty = b.i1();
        let alive = b
            .op("llvm.load")
            .operand(flag)
            .result(i1_ty)
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);
        let single_block = self.single_block;
        let mut body_err: Option<String> = None;
        let mut run_body = |b: &mut Builder| {
            self.set_drop_flag(b, target, false);
            if let Err(e) = self.lower(lw, b, source, body_id) {
                body_err = Some(e);
            }
        };
        if single_block {
            b.execute_region(&[], |b| {
                let then_b = b.block(&[]);
                let done_b = b.block(&[]);
                b.cond_br(alive, (then_b, &[]), (done_b, &[]));
                b.at(then_b);
                run_body(b);
                if !b.is_terminated() {
                    b.br(done_b, &[]);
                }
                b.at(done_b);
                Values::new()
            });
        } else {
            let then_b = b.block(&[]);
            let done_b = b.block(&[]);
            b.cond_br(alive, (then_b, &[]), (done_b, &[]));
            b.at(then_b);
            run_body(b);
            if !b.is_terminated() {
                b.br(done_b, &[]);
            }
            b.at(done_b);
        }
        if let Some(e) = body_err {
            return Err(e);
        }
        Ok(None)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn lower_assert(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        cond: CoreId,
        msg: Option<CoreId>,
        loc: Option<crate::desugar::core::CtSpanLoc>,
        labels: &[crate::desugar::core::AssertLabel],
        clause: Option<&'static str>,
    ) -> Result<Option<Value>, String> {
        use crate::desugar::core::AssertLabel;
        use dark_lang_dil::parser::ir::template::{Spec, Template};
        let core = self.core;
        let Some(cond_v) = self.lower(lw, b, source, cond)? else {
            return Err(self.not_yet(at, "an assert condition of no value"));
        };
        let is_trivial_assert_val = |cid: CoreId| -> bool {
            matches!(
                self.core.node(cid).kind,
                Kind::Local(_)
                    | Kind::Param(_)
                    | Kind::Int(_)
                    | Kind::BigInt(_)
                    | Kind::Real(_)
                    | Kind::Bool(_)
                    | Kind::Bytes(_)
                    | Kind::Const(_)
            )
        };
        let has_runtime_msg = msg.is_some_and(|m| {
            !matches!(self.core.node(m).kind, Kind::Bytes(_) | Kind::Const(CtValue::Bytes(_)))
        });
        let has_expensive_labels = labels.iter().any(|l| match l {
            AssertLabel::Value { val, .. } => {
                let vty = self.concrete(core.node(*val).ty);
                !is_trivial_assert_val(*val)
                    || matches!(self.s.types.get(vty), Type::Nominal { .. })
            }
            AssertLabel::Text { .. } => false,
        });
        let wants_sink = has_runtime_msg || has_expensive_labels;
        // one the program wrote itself (the library's `assertLt` and the like carry the place they were called from)
        let user = clause.is_none() && !self.h.is_test && {
            let package = self.s.sources.get(loc.map_or(self.file, |l| l.file)).package;
            Some(package) != self.s.workspace.std && Some(package) != self.s.workspace.core
        };
        let sink_via_region = self.single_block && wants_sink;
        let sink_trap = !self.single_block && wants_sink;
        let mut emit_assert_body = |this: &mut Self, b: &mut Builder, trap_only: bool| -> Result<(), String> {
            let ok_block = if trap_only {
                let ok_blk = b.block(&[]);
                let trap_blk = b.block(&[]);
                b.cond_br(cond_v, (ok_blk, &[]), (trap_blk, &[]));
                b.at(trap_blk);
                Some(ok_blk)
            } else {
                None
            };
            let (mut tmpl, mut vals) = this.lower_trap_msg(lw, b, source, at, msg, "assertion failed")?;
            let caller_loc = if let Some(l) = loc {
                let src = lw.source(this.s, l.file);
                b.loc_tokens(src, l.start.value() as u32, l.end.value() as u32)
            } else {
                let span = this.tree.span(at);
                b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32)
            };
            let cap_id = lw.next_capture;
            lw.next_capture += 1;
            let cap_name = format!("assert_{cap_id}");
            let exp_loc = this
                .core
                .exp_loc(id)
                .map(|exp| (exp, b.loc_range(this.s.expansions.path(), exp.line, exp.col, exp.end_line, exp.end_col)));
            let base_loc = match exp_loc {
                Some((_, eloc)) => b.loc_callsite(eloc, caller_loc),
                None => caller_loc,
            };
            tmpl = tmpl.text(" (`").capture("cond").text("`)");

            if !labels.is_empty() {
                let mut part_names: SmallVec<[String; 4]> = SmallVec::with_capacity(labels.len());
                for i in 0..labels.len() {
                    part_names.push(format!("p{i}"));
                }
                let mut parts: SmallVec<[(&str, dark_lang_dil::builder::Loc); 6]> =
                    smallvec::smallvec![("whole", caller_loc), ("cond", caller_loc)];
                let mut label_storage: SmallVec<[(usize, Template, SmallVec<[Value; 2]>); 4]> = SmallVec::new();
                let mut summary_count = 0usize;
                let append_val = |t: Template, spec: Spec, quoted: bool| -> Template {
                    if quoted {
                        t.text("\"").value(spec).text("\"")
                    } else {
                        t.value(spec)
                    }
                };
                for (i, lbl) in labels.iter().enumerate() {
                    match lbl {
                        AssertLabel::Value { loc: l, prefix, val } => {
                            let val_ty = this.concrete(core.node(*val).ty);
                            let Some(v) = this.lower(lw, b, source, *val)? else { continue };
                            let src = lw.source(this.s, l.file);
                            let lloc = b.loc_tokens(src, l.start.value() as u32, l.end.value() as u32);
                            if let Some((spec, quoted, fvals)) = this.assert_format_value(lw, b, at, val_ty, v)? {
                                parts.push((part_names[i].as_str(), lloc));
                                if summary_count == 0 {
                                    tmpl = tmpl.text(" [");
                                } else {
                                    tmpl = tmpl.text(", ");
                                }
                                tmpl = append_val(tmpl.text(&format!("{prefix} = ")), spec, quoted);
                                vals.extend(fvals.iter().copied());
                                summary_count += 1;
                                let ltmpl = append_val(Template::new().text(&format!("{prefix} = ")), spec, quoted);
                                label_storage.push((i, ltmpl, fvals));
                            }
                        }
                        AssertLabel::Text { loc: l, text } => {
                            let src = lw.source(this.s, l.file);
                            let lloc = b.loc_tokens(src, l.start.value() as u32, l.end.value() as u32);
                            parts.push((part_names[i].as_str(), lloc));
                            label_storage.push((i, Template::new().text(text), SmallVec::new()));
                        }
                    }
                }
                if summary_count > 0 {
                    tmpl = tmpl.text("]");
                }
                if !label_storage.is_empty() {
                    if let Some((_, eloc)) = exp_loc {
                        parts.push(("expanded", eloc));
                    }
                    let table = b.capture_table(&cap_name, &parts);
                    let tagged_loc = b.loc_tagged(Some(base_loc), table);
                    let label_refs: SmallVec<[(&str, &Template, &[Value]); 4]> = label_storage
                        .iter()
                        .map(|(i, t, vs)| (part_names[*i].as_str(), t, vs.as_slice()))
                        .collect();
                    this.last_loc = NodeId::INVALID;
                    this.last_exp_loc = None;
                    b.set_loc(Some(tagged_loc));
                    if let Some(ok_blk) = ok_block {
                        b.panic(&tmpl, &vals, &label_refs);
                        mark(b, user, USER_ASSERT);
                        mark(b, true, ASSERT_SINK);
                        b.at(ok_blk);
                    } else {
                        b.trap_unless(clause.unwrap_or("cf.assert"), cond_v, &tmpl, &vals, &label_refs);
                        mark(b, user, USER_ASSERT);
                    }
                    return Ok(());
                }
            }

            let (tagged_loc, exp_note) = if let Some((exp, eloc)) = exp_loc {
                let table = b.capture_table(&cap_name, &[("whole", caller_loc), ("cond", caller_loc), ("expanded", eloc)]);
                let note = format!(
                    "condition `{{cond:src}}` was false (expanded at {}:{}:{})",
                    this.s.expansions.path(),
                    exp.line,
                    exp.col
                );
                (b.loc_tagged(Some(base_loc), table), note)
            } else {
                let table = b.capture_table(&cap_name, &[("whole", caller_loc), ("cond", caller_loc)]);
                (b.loc_tagged(Some(base_loc), table), "condition `{cond:src}` was false".to_owned())
            };
            let cond_label = Template::parse(&exp_note).unwrap_or_else(|_| Template::new().text("condition was false"));
            this.last_loc = NodeId::INVALID;
            this.last_exp_loc = None;
            b.set_loc(Some(tagged_loc));
            if let Some(ok_blk) = ok_block {
                b.panic(&tmpl, &vals, &[("cond", &cond_label, &[])]);
                mark(b, user, USER_ASSERT);
                mark(b, true, ASSERT_SINK);
                b.at(ok_blk);
            } else {
                b.trap_unless(clause.unwrap_or("cf.assert"), cond_v, &tmpl, &vals, &[("cond", &cond_label, &[])]);
                mark(b, user, USER_ASSERT);
            }
            Ok(())
        };
        if sink_via_region {
            let mut failed = None;
            let saved = (self.single_block, self.top);
            (self.single_block, self.top) = (false, false);
            b.execute_region(&[], |b| {
                if let Err(e) = emit_assert_body(self, b, true) {
                    failed = Some(e);
                }
                Values::new()
            });
            (self.single_block, self.top) = saved;
            if let Some(e) = failed {
                return Err(e);
            }
        } else {
            emit_assert_body(self, b, sink_trap)?;
        }
        Ok(None)
    }

    /// What a loop says goes down, or up to a bound: a comparison the verifier reads the two sides of. Going up, never
    /// passing the bound is checked like an `invariant`; going down needs no check.
    #[inline(never)]
    fn lower_measure(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, tag: &'static str, value: CoreId, bound: Option<CoreId>) -> Result<Option<Value>, String> {
        let none = || self.not_yet(at, "a measure of no value");
        let (missing, value) = (none(), self.lower(lw, b, source, value)?);
        let value = value.ok_or(missing)?;
        let bound = match bound {
            Some(bound) => {
                let (missing, bound) = (self.not_yet(at, "a measure of no value"), self.lower(lw, b, source, bound)?);
                Some(bound.ok_or(missing)?)
            }
            None => None,
        };
        let i1 = b.i1();
        let (other, predicate) = match bound {
            Some(bound) => (bound, "ule"),
            None => (b.const_int(value.ty(), 0), "uge"),
        };
        let held = b.op("arith.cmpi").operand(value).operand(other).attr("predicate", Attr::str(predicate)).attr(tag, Attr::unit()).result(i1).build().one();
        if bound.is_some() {
            use dark_lang_dil::parser::ir::template::Template;
            b.trap_unless("contract.requires", held, &Template::new().text("the loop's measure passed its bound"), &[], &[]);
        }
        Ok(None)
    }

    #[inline(never)]
    fn lower_int_assume(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        ty: TypeId,
        val: CoreId,
    ) -> Result<Option<Value>, String> {
        use dark_lang_dil::parser::ir::template::{Spec, Template};
        let v = self
            .lower(lw, b, source, val)?
            .ok_or_else(|| self.not_yet(at, "a restricted integer value of no run-time value"))?;
        let wty = self.concrete(ty);
        let Some((_, range, signed)) = crate::types::ty::within_range(self.s, wty) else {
            return Ok(Some(v));
        };
        if range.is_full() {
            return Ok(Some(v));
        }
        if self.s.build.safety_checks {
            let ok = self.emit_within_test(b, v, range);
            let ty_name = crate::types::display::name(self.s, wty);
            let spec = if signed { Spec::Default } else { Spec::Unsigned };
            let tmpl = Template::new()
                .text("value ")
                .value(spec)
                .text(&format!(" is outside `{ty_name}`"));
            self.locate_core(b, source, id, at);
            b.assert(ok, &tmpl, &[v], &[]);
        }
        let lo_val = crate::types::ty::pattern_to_i128(range.lo, range.bits, true);
        let hi_val = crate::types::ty::pattern_to_i128(range.hi, range.bits, true);
        let res = b
            .op("arith.assume_range")
            .operand(v)
            .result(v.ty())
            .attr("lo", Attr::int_of(v.ty(), lo_val))
            .attr("hi", Attr::int_of(v.ty(), hi_val))
            .build();
        Ok(res.iter().next().copied().or(Some(v)))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn lower_type_info_field(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        ty_node: NodeId,
        ty_expr: Option<CoreId>,
        field: IdentifierId,
    ) -> Result<Option<Value>, String> {
        use crate::types::layout::{SizeStop, Unsized, eval_type_info_field, type_info_field_tag};
        let c = &self.s.common;
        let folded = self.fold_type(ty_node).or_else(|e| match ty_expr {
            Some(cid) => match self.core.node(cid).kind {
                Kind::Const(CtValue::Type(t)) => Ok(self.concrete(t)),
                _ => Err(e),
            },
            None => Err(e),
        });
        if let Ok(target_ty) = folded {
            if field == c.name {
                let display = crate::types::display::name(self.s, target_ty);
                let ct = CtValue::Bytes(std::sync::Arc::from(display.as_bytes()));
                return self.constant(lw, b, at, ty, &ct);
            }
            let Some(ir) = self.ir(lw, at, ty)? else {
                return Ok(None);
            };
            let Some(tag) = type_info_field_tag(c, field) else {
                return Err(self.not_yet(at, "unknown TypeInfo field"));
            };
            let val = match eval_type_info_field(self.s, self.stages, target_ty, tag) {
                Ok(v) => v,
                Err(SizeStop::Wait(key)) => {
                    if !lw.need.contains(&key) {
                        lw.need.push(key);
                    }
                    return Err(format!("waits on {key:?}"));
                }
                Err(SizeStop::Unsized(Unsized::Scalable, _)) => {
                    return Err(self.not_yet(
                        at,
                        "compile-time size/align of a scalable SIMD type (use `V.byteSize()` at runtime or `Simd(T, .fixed(N))`)",
                    ));
                }
                Err(_) => return Err(self.not_yet(at, "layout of an unsized type")),
            };
            return Ok(Some(b.const_int(ir, val)));
        }
        if lw.reuse
            && let Some(ty_cid) = ty_expr
        {
            let Some(ty_val) = self.lower(lw, b, source, ty_cid)? else {
                return Err(self.not_yet(at, "dynamic TypeInfo type expression produced no value"));
            };
            let i64_ty = b.i64();
            if field == c.name {
                let ret_ty = self.ir(lw, at, ty)?;
                let sym = "__ct_type_info_name";
                if lw.ct_host_decls.insert(std::borrow::Cow::Borrowed(sym)) {
                    lw.pending_ct_hosts.push((
                        std::borrow::Cow::Borrowed(sym),
                        smallvec::smallvec![i64_ty],
                        ret_ty,
                    ));
                }
                let rets: SmallVec<[Ty; 1]> = ret_ty.into_iter().collect();
                let res = b
                    .op("func.call")
                    .attr("callee", Attr::sym(sym))
                    .operands(&[ty_val])
                    .results(&rets)
                    .build();
                return Ok(res.iter().next().copied());
            }
            let Some(ir) = self.ir(lw, at, ty)? else {
                return Ok(None);
            };
            let Some(tag) = type_info_field_tag(c, field) else {
                return Err(self.not_yet(at, "unknown TypeInfo field"));
            };
            let tag_val = b.const_int(i64_ty, i128::from(tag));
            let sym = "__ct_type_info_field";
            if lw.ct_host_decls.insert(std::borrow::Cow::Borrowed(sym)) {
                lw.pending_ct_hosts.push((
                    std::borrow::Cow::Borrowed(sym),
                    smallvec::smallvec![i64_ty, i64_ty],
                    Some(i64_ty),
                ));
            }
            let call_res = b
                .op("func.call")
                .attr("callee", Attr::sym(sym))
                .operands(&[ty_val, tag_val])
                .results(&[i64_ty])
                .build();
            let raw = call_res.iter().next().copied().ok_or_else(|| self.not_yet(at, "TypeInfo host call"))?;
            if ir == i64_ty {
                return Ok(Some(raw));
            }
            if ir == b.index() {
                let cast = b.op("arith.index_castui").operands(&[raw]).results(&[ir]).build();
                return Ok(cast.iter().next().copied());
            }
            let trunc = b.op("arith.trunci").operands(&[raw]).results(&[ir]).build();
            return Ok(trunc.iter().next().copied());
        }
        Err(folded.unwrap_err())
    }

    #[inline(never)]
    /// The `post` checks of a function about to return `value` (`by_ptr`: it returns a pointer to the value), with `result` bound to it.
    pub(super) fn lower_posts(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        value: Option<Value>,
        by_ptr: bool,
    ) -> Result<(), String> {
        let core = self.core;
        for &(local, check) in &core.posts {
            if let Some(v) = value {
                self.slots[local.0 as usize] = if by_ptr { Slot::Ptr(v, v.ty()) } else { Slot::Value(v) };
            }
            self.lower(lw, b, source, check)?;
        }
        if !self.is_closure && self.s.well_known.start_deinit == Some(self.me) {
            self.drop_globals(lw, b)?;
        }
        self.assert_at_exit(lw, b, source)
    }

    /// The value at `address` copied into the function's slot for its type, and the slot. What drops a global's value is
    /// given the copy: handed the global itself by reference, what it calls could also reach the global by name (E378).
    fn copy_out(&mut self, lw: &mut Lowerer, b: &mut Builder, at: NodeId, address: Value, ty: TypeId) -> Result<Value, String> {
        self.ensure_type_scratch(lw, b, at, ty)?;
        let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "a global of no IR type"))?;
        let slot = self.scratch.get(&ir).copied().ok_or_else(|| self.not_yet(at, "a global's slot"))?;
        let value = b
            .op("llvm.load")
            .operand(address)
            .result(ir)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "loading a global"))?;
        b.op("llvm.store").operand(value).operand(slot).build();
        Ok(slot)
    }

    /// Drops what the program's own globals own, the last declared first: the body of `std.start`'s `deinit`.
    fn drop_globals(&mut self, lw: &mut Lowerer, b: &mut Builder) -> Result<(), String> {
        let at = self.core.node(self.core.root).at;
        for i in (0..self.s.entities.len()).rev() {
            let e = crate::ids::EntityId::new(i as i32);
            let entity = self.s.entities.get(e);
            if entity.kind != EntityKind::Variable {
                continue;
            }
            let package = Some(self.s.sources.get(entity.file).package);
            if package == self.s.workspace.core || package == self.s.workspace.std {
                continue;
            }
            // (one with no header is used nowhere, so nothing was ever put in it)
            let Some(Header::Variable(global)) = self.s.entities.header(e) else { continue };
            if global.thread_local {
                continue;
            }
            let ty = self.concrete(global.ty);
            let Some(glue) = self.intern_drop_glue(lw, at, ty)? else { continue };
            let address = self.global_addr(lw, b, at, crate::desugar::core::GlobalRef::Entity(e))?;
            let old = self.copy_out(lw, b, at, address, ty)?;
            b.op("func.call").attr("callee", Attr::sym(&glue)).operand(old).build();
        }
        Ok(())
    }

    fn lower_return(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        v: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        if self.in_generator_step {
            if !b.is_terminated() {
                let z = b.const_int(b.i1(), 0);
                b.ret(&[z]);
            }
            return Ok(None);
        }
        if self.returns_ptr() {
            let values: SmallVec<[Value; 1]> = match v {
                Some(v) => {
                    let res_ty = self.concrete(core.node(v).ty);
                    if self.ir(lw, at, res_ty)?.is_none() {
                        SmallVec::new()
                    } else {
                        smallvec::smallvec![self.expr_ptr(lw, b, source, v)?]
                    }
                }
                None => SmallVec::new(),
            };
            if !b.is_terminated() {
                self.lower_posts(lw, b, source, values.first().copied(), true)?;
                b.ret(&values);
            }
            return Ok(None);
        }
        let values: SmallVec<[Value; 1]> = match v {
            Some(v) => self.lower(lw, b, source, v)?.into_iter().collect(),
            None => SmallVec::new(),
        };
        if !b.is_terminated() {
            // only control flow can have returned on every path: a plain value that lowers to nothing is one known while
            // compiling (a `type`), and it is returned
            let diverged = v.is_some_and(|vid| {
                use crate::desugar::core::Kind;
                if !matches!(core.node(vid).kind, Kind::Block { .. } | Kind::Scope { .. } | Kind::If { .. }) {
                    return false;
                }
                let v_ty = self.concrete(core.node(vid).ty);
                matches!(self.s.types.get(v_ty), crate::types::ty::Type::Never)
                    || self.ir(lw, at, v_ty).ok().flatten().is_some()
            });
            if diverged && values.is_empty() {
                // `v` diverged (e.g. every arm of `match` or `#if` already returned).
                b.op("llvm.unreachable").build();
            } else {
                self.lower_posts(lw, b, source, values.first().copied(), false)?;
                b.ret(&values);
            }
        }
        Ok(None)
    }

    /// Builds the DIL [`Template`] and runtime operand list for `cf.assert` / `cf.panic`.
    /// Constant byte strings lower directly to literal templates; runtime `str` / `Slice(u8)` values
    /// extract `(ptr, len)` for `{(%ptr, %len):str}`.
    fn lower_trap_msg(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        msg: Option<CoreId>,
        default_text: &str,
    ) -> Result<(dark_lang_dil::parser::ir::template::Template, SmallVec<[Value; 2]>), String> {
        use dark_lang_dil::parser::ir::template::{Spec, Template};
        let Some(m) = msg else {
            return Ok((Template::new().text(default_text), SmallVec::new()));
        };
        let node = self.core.node(m);
        match &node.kind {
            Kind::Bytes(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                return Ok((Template::new().text(&text), SmallVec::new()));
            }
            Kind::Const(CtValue::Bytes(bytes)) => {
                let text = String::from_utf8_lossy(bytes);
                return Ok((Template::new().text(&text), SmallVec::new()));
            }
            _ => {}
        }
        let m_ty = self.concrete(node.ty);
        let Some(v) = self.lower(lw, b, source, m)? else {
            return Ok((Template::new().text(default_text), SmallVec::new()));
        };
        let slice_val = if matches!(self.s.types.get(m_ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice) {
            v
        } else if let Some((_, h, _)) = self.record(m_ty)
            && let Some(only) = h.fields.iter().find(|f| !f.compile_time)
        {
            if self.transparent(h) {
                v
            } else {
                let fname = self.s.stores.identifiers().get(only.name);
                b.struct_extract(v, fname)
            }
        } else {
            return Err(self.not_yet(at, "an assert/panic message that is not `str` or `Slice(u8)`"));
        };
        if matches!(
            self.s.vm.context().get_type(slice_val.ty().ir().base()),
            Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
        ) {
            let ptr_ty = b.ptr();
            let idx_ty = b.index();
            let ptr = b
                .op("memref.as_ptr")
                .operand(slice_val)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
            let zero = b.const_index(0);
            let len = b
                .op("memref.dim")
                .operand(slice_val)
                .operand(zero)
                .result(idx_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
            return Ok((Template::new().value(Spec::Str), smallvec::smallvec![ptr, len]));
        }
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
        let ptr = self.call_slice_accessor(lw, b, at, self.s.well_known.slice_as_ptr, u8_ty, b.ptr(), slice_val)?;
        let len = self.call_slice_accessor(lw, b, at, self.s.well_known.slice_len, u8_ty, b.index(), slice_val)?;
        Ok((Template::new().value(Spec::Str), smallvec::smallvec![ptr, len]))
    }

    /// Converts an already-lowered operand `val` of type `ty` into `(Spec, quoted, operands)` for a DIL
    /// `cf.assert` message/label.
    fn assert_format_value(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ty: TypeId,
        val: Value,
    ) -> Result<Option<(dark_lang_dil::parser::ir::template::Spec, bool, SmallVec<[Value; 2]>)>, String> {
        use dark_lang_dil::parser::ir::template::Spec;
        if let Some((_, bits, signed)) = crate::types::ty::int_base_info(self.s, ty) {
            if bits <= 128 {
                let spec = if signed { Spec::Default } else { Spec::Unsigned };
                return Ok(Some((spec, false, smallvec::smallvec![val])));
            }
            return Ok(None);
        }
        match self.s.types.get(ty).clone() {
            Type::Mask { lanes: 1, scalable: false } => Ok(Some((Spec::Default, false, smallvec::smallvec![val]))),
            Type::Float { lanes: 1, scalable: false, .. } => {
                Ok(Some((Spec::Default, false, smallvec::smallvec![val])))
            }
            Type::Ptr { .. } => Ok(Some((Spec::Hex, false, smallvec::smallvec![val]))),
            Type::Nominal { entity, args } => {
                if Some(entity) == self.s.well_known.ptr {
                    return Ok(Some((Spec::Hex, false, smallvec::smallvec![val])));
                }
                let is_u8_slice = Some(entity) == self.s.well_known.slice
                    && matches!(
                        args.first(),
                        Some(CtValue::Type(elem)) if matches!(self.s.types.get(*elem), Type::Int { bits: 8, lanes: 1, signed: false, scalable: false })
                    );
                let is_str = self
                    .s
                    .well_known
                    .default_string
                    .and_then(|e| self.s.entities.header(e))
                    .is_some_and(|h| matches!(h, Header::Constant(CtValue::Type(str_ty)) if ty == *str_ty));
                if is_u8_slice || is_str {
                    let slice_val = if is_u8_slice {
                        val
                    } else if let Some((_, h, _)) = self.record(ty)
                        && let Some(only) = h.fields.iter().find(|f| !f.compile_time)
                    {
                        if self.transparent(h) {
                            val
                        } else {
                            let fname = self.s.stores.identifiers().get(only.name);
                            b.struct_extract(val, fname)
                        }
                    } else {
                        return Ok(None);
                    };
                    let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
                    let ptr = self.call_slice_accessor(lw, b, at, self.s.well_known.slice_as_ptr, u8_ty, b.ptr(), slice_val)?;
                    let len = self.call_slice_accessor(lw, b, at, self.s.well_known.slice_len, u8_ty, b.index(), slice_val)?;
                    return Ok(Some((Spec::Str, true, smallvec::smallvec![ptr, len])));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// A local's value: its SSA value, or its slot's.
    pub(super) fn read(&mut self, b: &mut Builder, l: LocalId) -> Option<Value> {
        match self.slots[l.0 as usize] {
            Slot::Mem(m) => Some(b.load(m, &[])),
            Slot::Ptr(p, ty) => b.op("llvm.load").operand(p).result(ty).build().iter().next().copied(),
            Slot::Value(v) => Some(v),
            Slot::None => None,
        }
    }

    /// A field's or an element's value: a `()` one is an empty struct in its aggregate's layout.
    pub(super) fn field_value(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId) -> Result<Value, String> {
        let at = self.core.node(id).at;
        match self.lower(lw, b, source, id)? {
            Some(v) => Ok(v),
            None => Ok(b.struct_make(self.empty(lw, at)?, &[])),
        }
    }

    /// A float literal at its concrete format: rounded once, to nearest (splatted if SIMD).
    fn real(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId) -> Result<Option<Value>, String> {
        let at = self.tree.token(n).expect("a literal's token");
        let ty = self.concrete(ty);
        let (format, is_simd) = match self.s.types.get(ty) {
            Type::Float { format, lanes, scalable } => (*format, *lanes > 1 || *scalable),
            _ => return Err(self.not_yet(n, "a float literal of a type that is no float")),
        };
        let kind = crate::lower::types::float_kind(format);
        let r = self.tokens.value_store.get_real(&self.tokens.get_real_literal(at));
        let value = dark_lang_dil::vm::num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
            .map_err(|e| self.not_yet(n, &format!("a float literal ({e})")))?;
        let scalar_ty = if is_simd {
            self.s.types.intern(Type::Float { format, lanes: 1, scalable: false })
        } else {
            ty
        };
        let scalar_ir = self.ir(lw, n, scalar_ty)?.ok_or_else(|| self.not_yet(n, "a float of no type"))?;
        // an `f128` is more than the builder's `f64` holds: it is written as its bits
        let scalar_val = if let dark_lang_dil::vm::Value::BigFloat(wide) = &value {
            let bits = dark_lang_dil::vm::boxed::f128_to_bits(wide);
            let i128_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(128)));
            let raw = b.const_int(i128_ty, bits as i128);
            b.op("arith.bitcast").operand(raw).result(scalar_ir).build().iter().next().copied()
                .ok_or_else(|| self.not_yet(n, "a wide float bitcast"))?
        } else {
            let value = value.float().map_err(|e| self.not_yet(n, &format!("a float literal ({e})")))?;
            b.const_float(scalar_ir, value)
        };
        if is_simd {
            let vec_ir = self.ir(lw, n, ty)?.ok_or_else(|| self.not_yet(n, "a SIMD float of no type"))?;
            return Ok(b.op("vector.splat").operand(scalar_val).result(vec_ir).build().iter().next().copied());
        }
        Ok(Some(scalar_val))
    }

    fn big_int(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId) -> Result<Option<Value>, String> {
        let (neg, at) = match self.tree.kind(n) {
            K::Int => (false, self.tree.token(n).expect("a literal's token")),
            K::Prefix => {
                let operand = self.tree.nodes(n).next().expect("a negative literal's operand");
                let int_node = if self.tree.kind(operand) == K::Suffixed {
                    self.tree.child(operand, 0)
                } else {
                    operand
                };
                (true, self.tree.token(int_node).expect("a literal's token"))
            }
            _ => return Err(self.not_yet(n, "a wide integer literal")),
        };
        let mag = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at));
        let concrete_ty = self.concrete(ty);
        let Some(t) = self.ir(lw, n, ty)? else { return Ok(None) };
        match self.s.types.get(concrete_ty).clone() {
            Type::Float { format, lanes, scalable } if lanes > 1 || scalable => {
                let scalar_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                let Some(st) = self.ir(lw, n, scalar_ty)? else { return Ok(None) };
                let v = mag.to_f64();
                let scalar = b.const_float(st, if neg { -v } else { v });
                Ok(b.op("vector.splat").operand(scalar).result(t).build().iter().next().copied())
            }
            Type::Int { bits, lanes, signed, scalable } if lanes > 1 || scalable => {
                let scalar_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                let Some(st) = self.ir(lw, n, scalar_ty)? else { return Ok(None) };
                let scalar = if neg { b.const_int(st, -mag.clone()) } else { b.const_int(st, mag) };
                Ok(b.op("vector.splat").operand(scalar).result(t).build().iter().next().copied())
            }
            Type::Float { .. } => {
                let v = mag.to_f64();
                Ok(Some(b.const_float(t, if neg { -v } else { v })))
            }
            _ => {
                Ok(Some(if neg { b.const_int(t, -mag.clone()) } else { b.const_int(t, mag) }))
            }
        }
    }

    /// A call of `f` with `args` (in the parameters' order) evaluated as a value.
    /// If `f` returns a borrowed `!llvm.ptr` projection (`-> inout T`, or large/`@pinned` `-> in T`),
    /// loads the pointee value automatically.
    fn call(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId, f: crate::ids::EntityId, args: &[Arg]) -> Result<Option<Value>, String> {
        let (ret, returns_ptr) = self.call_raw(lw, b, source, id, f, args)?;
        if returns_ptr
            && let Some(ptr) = ret
        {
            let node = self.core.node(id);
            let Some(elem_ir) = self.ir(lw, node.at, node.ty)? else {
                return Ok(None);
            };
            self.locate_core(b, source, id, node.at);
            return Ok(b.op("llvm.load").operand(ptr).result(elem_ir).build().iter().next().copied());
        }
        Ok(ret)
    }

    /// Lowers `@compiler(Tensor.view)`: emits `memref.view %bytes[%shift][%d0, ...] : memref<?xi8> to M`
    /// where `M` is an N-D `memref<...xT>` with any mix of static and dynamic (`?`) dimensions.
    #[inline(never)]
    fn lower_tensor_view(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        // Signature: `makeMemrefView :: fn($M: type, bytes: []u8, shift: usize, dynDims: []usize) -> M`
        let (bytes_cid, shift_cid, dims_cid) = match args {
            [Arg::Value(b), Arg::Value(s), Arg::Value(d)] => (*b, *s, *d),
            [_, Arg::Value(b), Arg::Value(s), Arg::Value(d)] => (*b, *s, *d),
            _ => return Err(self.not_yet(at, "`Tensor.view` expects `(M, bytes, shift, dynDims)`")),
        };
        let Some(bytes_val) = self.lower(lw, b, source, bytes_cid)? else {
            return Err(self.not_yet(at, "`Tensor.view` zero-sized bytes"));
        };
        let Some(shift_val) = self.lower(lw, b, source, shift_cid)? else {
            return Err(self.not_yet(at, "`Tensor.view` zero-sized shift"));
        };
        let Some(dims_val) = self.lower(lw, b, source, dims_cid)? else {
            return Err(self.not_yet(at, "`Tensor.view` zero-sized dynDims"));
        };
        let res_ty = self.core.node(id).ty;
        let Some(res_ir) = self.ir(lw, at, res_ty)? else {
            return Ok(None);
        };
        let dyn_count = match self.s.types.get(res_ty) {
            Type::MemRef { dims: None, .. } => 1,
            Type::MemRef { dims: Some(CtValue::Array(elems)), .. } => {
                elems.iter().filter(|e| matches!(e, CtValue::Int(-1))).count()
            }
            _ => return Err(self.not_yet(at, "`Tensor.view` result must be a memref type")),
        };
        self.locate_core(b, source, id, at);
        let idx_ty = b.index();
        let mut dyn_vals = Vec::with_capacity(dyn_count);
        for j in 0..dyn_count {
            let cj = b.const_index(j as i64);
            let dv = b
                .op("memref.load")
                .operand(dims_val)
                .operand(cj)
                .result(idx_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "`Tensor.view` memref.load"))?;
            dyn_vals.push(dv);
        }
        let mut op = b
            .op("memref.view")
            .operand(bytes_val)
            .operand(shift_val)
            .result(res_ir);
        for dv in dyn_vals {
            op = op.operand(dv);
        }
        let shift_attr = Attr::list(vec![Attr::unit()]);
        let sizes_attr = Attr::list(vec![Attr::unit(); dyn_count]);
        let res = op
            .attr("static_byte_shift", shift_attr)
            .attr("static_sizes", sizes_attr)
            .build()
            .iter()
            .next()
            .copied();
        Ok(res)
    }

    /// Lowers `@compiler(Gpu.run)`: marks its closure `schedule = "gpu"`, calls it directly, and emits `gpu.wait`.
    #[inline(never)]
    fn lower_gpu_run(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        args: &[Arg],
    ) -> Result<(), String> {
        let [Arg::Value(body_cid)] = args else {
            return Err(self.not_yet(at, "`gpu.run` expects a closure argument"));
        };
        let ptr_ty = b.ptr();
        let direct_closure = match self.core.node(*body_cid).kind {
            Kind::MakeClosure { closure, .. } => {
                let cl = &self.core.closures[closure as usize];
                if cl.is_thin { None } else { Some(closure) }
            }
            _ => None,
        };
        let closure_val = self
            .lower(lw, b, source, *body_cid)?
            .ok_or_else(|| self.not_yet(at, "zero-sized `gpu.run` closure"))?;
        let env_ptr = if closure_val.ty() == ptr_ty {
            None
        } else {
            b.op("struct.extract")
                .operand(closure_val)
                .result(ptr_ty)
                .attr("field", Attr::str("1"))
                .build()
                .iter()
                .next()
                .copied()
        };
        self.locate_core(b, source, id, at);
        if let Some(cl_idx) = direct_closure {
            let sym = format!("{}$cl{cl_idx}", self.sym_name);
            lw.gpu_run_closures.insert(sym.clone());
            let mut call = b.op("func.call").attr("callee", Attr::sym(&sym));
            if let Some(env) = env_ptr {
                call = call.operand(env);
            }
            call.build();
        } else {
            let raw_fn = if closure_val.ty() == ptr_ty {
                closure_val
            } else {
                b.op("struct.extract")
                    .operand(closure_val)
                    .result(ptr_ty)
                    .attr("field", Attr::str("0"))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "extracting `gpu.run` closure fn ptr"))?
            };
            let inputs: SmallVec<[Ty; 1]> = env_ptr.into_iter().map(|_| ptr_ty).collect();
            let fn_ty = self.fn_ir_type(&inputs, &[]);
            if let Some(&fn_val) = b
                .op("builtin.unrealized_conversion_cast")
                .operand(raw_fn)
                .result(fn_ty)
                .build()
                .first()
            {
                let mut call = b.op("func.call_indirect").operand(fn_val);
                if let Some(env) = env_ptr {
                    call = call.operand(env);
                }
                call.build();
            }
        }
        b.op("gpu.wait").build();
        Ok(())
    }

    /// Lowers `@compiler(Gpu.launch)` calls to a DIL `gpu.launch` operation:
    /// `gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) [buffers(...)] [stream(%s)] { <call body>; gpu.terminator }`.
    #[inline(never)]
    fn lower_gpu_launch(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        args: &[Arg],
        is_async: bool,
    ) -> Result<Option<Value>, String> {
        let idx_ty = b.index();
        let ptr_ty = b.ptr();
        let c1 = b.const_index(1);
        let lower_dim3 = |cx: &mut Self, lw: &mut Lowerer, b: &mut Builder, arg: &Arg| -> Result<[Value; 3], String> {
            let Arg::Value(cid) = arg else {
                return Err(cx.not_yet(at, "non-value grid/block dimension in `gpu.launch`"));
            };
            let v = cx
                .lower(lw, b, source, *cid)?
                .ok_or_else(|| cx.not_yet(at, "zero-sized grid/block dimension in `gpu.launch`"))?;
            if v.ty() == idx_ty {
                Ok([v, c1, c1])
            } else {
                let mut dims = [c1; 3];
                for (i, d) in dims.iter_mut().enumerate() {
                    *d = b
                        .op("struct.extract")
                        .operand(v)
                        .result(idx_ty)
                        .attr("field", Attr::str(TUPLE_FIELDS[i]))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| cx.not_yet(at, "extracting 3D dimension in `gpu.launch`"))?;
                }
                Ok(dims)
            }
        };
        if args.len() < 3 || args.len() > 4 {
            return Err(self.not_yet(at, "`gpu.launch` expects 3 or 4 arguments"));
        }
        let grid = lower_dim3(self, lw, b, &args[0])?;
        let block = lower_dim3(self, lw, b, &args[1])?;
        let (stream_arg, body_arg) = if args.len() == 4 {
            (Some(&args[2]), &args[3])
        } else {
            (None, &args[2])
        };
        let stream_val = match stream_arg {
            None => None,
            Some(Arg::Place(p)) => {
                let p_ptr = self.place_ptr(lw, b, source, at, p)?;
                let i64_ty = b.i64();
                let handle = b
                    .op("llvm.load")
                    .operand(p_ptr)
                    .result(i64_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "loading `gpu.Stream` handle"))?;
                Some(handle)
            }
            Some(Arg::Value(cid)) => {
                let v = self
                    .lower(lw, b, source, *cid)?
                    .ok_or_else(|| self.not_yet(at, "zero-sized `gpu.Stream`"))?;
                let i64_ty = b.i64();
                if v.ty() == i64_ty {
                    Some(v)
                } else {
                    let handle = b
                        .op("struct.extract")
                        .operand(v)
                        .result(i64_ty)
                        .attr("field", Attr::str("handle"))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "extracting `gpu.Stream` handle"))?;
                    Some(handle)
                }
            }
            Some(_) => None,
        };
        let Arg::Value(body_cid) = *body_arg else {
            return Err(self.not_yet(at, "`gpu.launch` body must be a closure value"));
        };

        // Collect captured `Slice(T)` buffers (`ptr`, `bytes`) so hardware GPU backends can stage them.
        let mut buffers: SmallVec<[Value; 8]> = SmallVec::new();
        let direct_closure: Option<u32> = match self.core.node(body_cid).kind {
            Kind::MakeClosure { closure, captures } => {
                let caps = self.core.args(captures);
                for cap in caps {
                    let Some(raw_ty) = self.arg_ty(cap) else { continue };
                    let cap_ty = self.concrete(raw_ty);
                    if !matches!(self.s.types.get(cap_ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice) {
                        continue;
                    }
                    let slice_val = match cap {
                        Arg::Place(p) => {
                            let ptr = self.place_ptr(lw, b, source, at, p)?;
                            let Some(ir_ty) = self.ir(lw, at, cap_ty)? else { continue };
                            b.op("llvm.load").operand(ptr).result(ir_ty).build().iter().next().copied()
                        }
                        Arg::Value(cid) => self.lower(lw, b, source, *cid)?,
                        _ => continue,
                    };
                    let Some(sv) = slice_val else { continue };
                    let elem_size = match self.s.types.get(cap_ty) {
                        Type::Nominal { args, .. } => match args.first() {
                            Some(CtValue::Type(et)) => self.sizer_self().type_layout(*et).map(|l| l.size as i64).unwrap_or(1),
                            _ => 1,
                        },
                        _ => 1,
                    };
                    let Some(base_ptr) = b.op("memref.as_ptr").operand(sv).result(ptr_ty).build().iter().next().copied() else {
                        continue;
                    };
                    let c0 = b.const_index(0);
                    let Some(len) = b.op("memref.dim").operand(sv).operand(c0).result(idx_ty).build().iter().next().copied() else {
                        continue;
                    };
                    let elem_c = b.const_index(elem_size);
                    let Some(bytes) = b.op("arith.muli").operand(len).operand(elem_c).result(idx_ty).build().iter().next().copied() else {
                        continue;
                    };
                    buffers.push(base_ptr);
                    buffers.push(bytes);
                }
                let cl = &self.core.closures[closure as usize];
                if cl.is_thin { None } else { Some(closure) }
            }
            _ => None,
        };

        let closure_val = self
            .lower(lw, b, source, body_cid)?
            .ok_or_else(|| self.not_yet(at, "zero-sized `gpu.launch` closure"))?;
        let env_ptr = if closure_val.ty() == ptr_ty {
            None
        } else {
            b.op("struct.extract")
                .operand(closure_val)
                .result(ptr_ty)
                .attr("field", Attr::str("1"))
                .build()
                .iter()
                .next()
                .copied()
        };
        let raw_fn_ptr = if direct_closure.is_some() {
            None
        } else if closure_val.ty() == ptr_ty {
            Some(closure_val)
        } else {
            b.op("struct.extract")
                .operand(closure_val)
                .result(ptr_ty)
                .attr("field", Attr::str("0"))
                .build()
                .iter()
                .next()
                .copied()
        };

        let mut operands: SmallVec<[Value; 16]> = SmallVec::with_capacity(6 + buffers.len() + 1);
        operands.extend_from_slice(&grid);
        operands.extend_from_slice(&block);
        operands.extend_from_slice(&buffers);
        if let Some(s) = stream_val {
            operands.push(s);
        }

        let direct_sym = direct_closure.map(|c| format!("{}$cl{c}", self.sym_name));
        let indirect_fn_ty = if direct_sym.is_none() {
            let inputs: SmallVec<[Ty; 1]> = env_ptr.into_iter().map(|_| ptr_ty).collect();
            Some(self.fn_ir_type(&inputs, &[]))
        } else {
            None
        };

        let i64_ty = b.i64();
        self.locate_core(b, source, id, at);
        let mut op = b.op("gpu.launch").operands(&operands);
        if is_async {
            op = op.result(i64_ty);
        }
        op.with_region(dark_lang_dil::parser::ir::op::RegionKind::SsaCfg, &[], |b, _| {
            if let Some(sym) = &direct_sym {
                let mut call = b.op("func.call").attr("callee", Attr::sym(sym));
                if let Some(env) = env_ptr {
                    call = call.operand(env);
                }
                call.build();
            } else if let (Some(raw_fn), Some(fn_ty)) = (raw_fn_ptr, indirect_fn_ty) {
                if let Some(&fn_val) = b
                    .op("builtin.unrealized_conversion_cast")
                    .operand(raw_fn)
                    .result(fn_ty)
                    .build()
                    .first()
                {
                    let mut call = b.op("func.call_indirect").operand(fn_val);
                    if let Some(env) = env_ptr {
                        call = call.operand(env);
                    }
                    call.build();
                }
            }
            b.op("gpu.terminator").build();
        });
        let results = op.build();
        if is_async {
            let tok_i64 = results
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "`gpu.launchAsync` token result"))?;
            let tok_ty = self.concrete(self.core.node(id).ty);
            if let Some(ir_ty) = self.ir(lw, at, tok_ty)?
                && ir_ty != tok_i64.ty()
            {
                return Ok(Some(b.struct_make(ir_ty, &[tok_i64])));
            }
            return Ok(Some(tok_i64));
        }
        Ok(None)
    }

    /// Lowers a call to `f`, returning `(raw_result, callee_returns_ptr)`.
    /// When `callee_returns_ptr` is true, `raw_result` is the `!llvm.ptr` returned by the projection callee.
    fn call_raw(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        f: crate::ids::EntityId,
        args: &[Arg],
    ) -> Result<(Option<Value>, bool), String> {
        let core = self.core;
        let at = core.node(id).at;
        if self.s.well_known.gpu_launch.contains(&f) {
            let is_async = self.s.well_known.gpu_launch_async.contains(&f);
            let res = self.lower_gpu_launch(lw, b, source, id, at, args, is_async)?;
            return Ok((res, false));
        }
        if self.s.well_known.gpu_run == Some(f) {
            self.lower_gpu_run(lw, b, source, id, at, args)?;
            return Ok((None, false));
        }
        if self.s.well_known.tensor_view == Some(f) {
            let res = self.lower_tensor_view(lw, b, source, id, at, args)?;
            return Ok((res, false));
        }
        if self.s.well_known.context_set == Some(f)
            && let [Arg::Value(context)] = args
        {
            // a marker the context pass reads, in the function that writes it
            let Some(pointer) = self.lower(lw, b, source, *context)? else {
                return Ok((None, false));
            };
            self.locate_core(b, source, id, at);
            b.op("func.call").attr("callee", Attr::sym("dark_context_set")).operand(pointer).build();
            return Ok((None, false));
        }
        if crate::comptime::target::is_target_binding(self.s, f) {
            return Ok((self.lower_target_binding(lw, b, source, id, f, args)?, false));
        }
        // (at run time a `Loc` is read from its table; at compile time the VM is asked)
        if !lw.reuse
            && self.is_loc_reader(f)
            && let Some(Arg::Value(recv)) = args.first()
        {
            let result = self.concrete(self.core.node(id).ty);
            let Some(loc) = self.lower(lw, b, source, *recv)? else {
                return Err(self.not_yet(at, "a `Loc` of no value"));
            };
            return Ok((self.read_loc(lw, b, at, f, loc, result)?, false));
        }
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return Err(self.not_yet(at, "a call of something that is no function"));
        };
        // Compute extension arguments first so dependent parameter/result patterns (`f: fn(T.Elem) -> $U`) can fold `T.Elem`.
        let mut ext: Box<[CtValue]> = Box::new([]);
        if let Some(x) = self.s.entities.get(f).owner
            && let Some(Header::Extension { target, binders: eb, .. }) = self.s.entities.header(x)
            && !eb.is_empty()
        {
            let has_self = h.params.first().is_some_and(|p| p.name == self.s.common.self_);
            let mut binds: SmallVec<[Option<CtValue>; 2]> = SmallVec::from_elem(None, eb.len());
            let try_match_target = |this: &Self, cand: TypeId, binds: &mut SmallVec<[Option<CtValue>; 2]>| {
                if matches!(this.s.types.get(*target), Type::Dependent { owner, .. } if *owner == x) {
                    let mut folder = crate::comptime::fold::Folder::new(this.s, this.stages);
                    if let Ok(Some(matched)) =
                        crate::types::traits::match_extension_target(&mut folder, x, *target, cand, eb)
                    {
                        for (slot, v) in binds.iter_mut().zip(matched.into_iter()) {
                            *slot = Some(v);
                        }
                    }
                } else {
                    crate::types::subst::unify(this.s, *target, cand, x, binds);
                }
            };
            if has_self && let Some(r) = args.first().and_then(|a| self.arg_ty(a)) {
                try_match_target(self, r, &mut binds);
            }
            // Static generic extension call (`u8x16.splat(x)`, `Mask(16).prefix(n)`, `NonZero(u32).holds(x)`):
            // fold the explicit static receiver type before falling back to params / return type.
            if !has_self
                && binds.iter().any(Option::is_none)
                && self.tree.kind(at) == K::Call
                && self.tree.kind(self.tree.child(at, 0)) == K::Member
            {
                let base = self.tree.child(self.tree.child(at, 0), 0);
                if let Ok(CtValue::Type(static_ty)) = self.fold_value(base) {
                    let static_ty = self.concrete(static_ty);
                    try_match_target(self, static_ty, &mut binds);
                }
            }
            // Static generic extension methods (`Box.empty()`, `Box.of(42)`):
            // unify extension binders from arguments and/or the call's concrete return type.
            if binds.iter().any(Option::is_none) {
                for (p, a) in h.params.iter().zip(args) {
                    if let Some(t) = self.arg_ty(a) {
                        crate::types::subst::unify(self.s, p.ty, t, x, &mut binds);
                    }
                }
            }
            if binds.iter().any(Option::is_none) {
                let res_actual = self.concrete(core.node(id).ty);
                if let Some(res_pat) = h.result {
                    crate::types::subst::unify(self.s, res_pat, res_actual, x, &mut binds);
                }
                if binds.iter().any(Option::is_none) {
                    try_match_target(self, res_actual, &mut binds);
                }
            }
            match binds.into_iter().collect::<Option<Box<[CtValue]>>>() {
                Some(a) => ext = a,
                None => return Err(self.not_yet(at, "a call of a generic extension's member whose receiver doesn't say its arguments")),
            }
        }
        // Inside a DIL-generic template (`!gen.t<pos>`), lower `std.core.mem.sizeOf(T)` / `alignOf(T)`
        // directly to `gen.sizeof` / `gen.alignof` before attempting concrete binder folding.
        if self.is_dil_generic()
            && let Some(is_sizeof) = super::generic::is_sizeof_or_alignof(self.s, f)
            && let Some(arg_ty) = args.iter().find_map(|a| match a {
                Arg::KnownType(t) => Some(*t),
                Arg::Type(tn) => {
                    let name = self.tree.token(*tn).map(|tok| self.tokens.get_token_text(tok))?;
                    let ids = self.s.stores.identifiers();
                    self.h.params.iter().enumerate().find_map(|(i, p)| {
                        (ids.get(p.name) == name)
                            .then(|| self.s.types.intern(Type::Param { owner: self.me, index: i as u16 }))
                    })
                }
                _ => None,
            })
            && super::generic::contains_owner_param(self.s, arg_ty, self.me)
            && let Some(ir_t) = self.ir(lw, at, arg_ty)?
        {
            self.locate_core(b, source, id, at);
            let idx = if is_sizeof { b.gen_sizeof(ir_t) } else { b.gen_alignof(ir_t) };
            return Ok((Some(idx), false));
        }
        // Inside a DIL-generic template, lower `Slice($T)` `len` / `getUnchecked` / `index`
        // directly to `memref.dim` / `memref.load` on `memref<?x!gen.t<pos>>`.
        if self.is_dil_generic()
            && let Some(slice_op) = super::generic::is_slice_method(self.s, f)
            && let Some(&(owner, _, _)) = self.dil_generic_params.first()
        {
            let mut val_args = args.iter().filter_map(|a| match a {
                Arg::Value(v) => Some(*v),
                _ => None,
            });
            if let Some(recv) = val_args.next()
                && let Type::Nominal { entity, args: sargs } = self.s.types.get(self.concrete(self.core.node(recv).ty)).clone()
                && Some(entity) == self.s.well_known.slice
                && let [CtValue::Type(elem_ty)] = sargs.as_ref()
                && super::generic::contains_owner_param(self.s, *elem_ty, owner)
            {
                let recv_v = self
                    .lower(lw, b, source, recv)?
                    .ok_or_else(|| self.not_yet(at, "generic slice receiver"))?;
                let idx_ty = b.index();
                match slice_op {
                    super::generic::GenericSliceOp::Len => {
                        self.locate_core(b, source, id, at);
                        let c0 = b.const_index(0);
                        let len = b
                            .op("memref.dim")
                            .operand(recv_v)
                            .operand(c0)
                            .result(idx_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .ok_or_else(|| self.not_yet(at, "generic slice memref.dim"))?;
                        return Ok((Some(len), false));
                    }
                    super::generic::GenericSliceOp::GetUnchecked
                    | super::generic::GenericSliceOp::Index
                    | super::generic::GenericSliceOp::Subscript => {
                        if let Some(idx_node) = val_args.next() {
                            let idx_raw = self
                                .lower(lw, b, source, idx_node)?
                                .ok_or_else(|| self.not_yet(at, "generic slice index"))?;
                            let idx_scalar = if matches!(
                                self.s.vm.context().get_type(idx_raw.ty().ir().base()),
                                Some(dark_lang_dil::parser::ir::types::Type::Array { .. })
                            ) {
                                b.op("array.extract")
                                    .operand(idx_raw)
                                    .attr("index", Attr::int(0))
                                    .result(idx_ty)
                                    .build()
                                    .iter()
                                    .next()
                                    .copied()
                                    .ok_or_else(|| self.not_yet(at, "generic slice index extract"))?
                            } else {
                                idx_raw
                            };
                            let idx_v = if idx_scalar.ty() == idx_ty {
                                idx_scalar
                            } else {
                                b.index_castui(idx_scalar, idx_ty)
                            };
                            let Some(elem_ir) = self.ir(lw, at, *elem_ty)? else {
                                return Ok((None, false));
                            };
                            self.locate_core(b, source, id, at);
                            if matches!(
                                slice_op,
                                super::generic::GenericSliceOp::Index | super::generic::GenericSliceOp::Subscript
                            ) {
                                let c0 = b.const_index(0);
                                let len = b
                                    .op("memref.dim")
                                    .operand(recv_v)
                                    .operand(c0)
                                    .result(idx_ty)
                                    .build()
                                    .iter()
                                    .next()
                                    .copied()
                                    .ok_or_else(|| self.not_yet(at, "generic slice memref.dim"))?;
                                let in_bounds = b.cmpi(dark_lang_dil::builder::prelude::IntPredicate::Ult, idx_v, len);
                                let tmpl = dark_lang_dil::builder::prelude::Template::new().text("index out of bounds");
                                b.assert(in_bounds, &tmpl, &[], &[]);
                            }
                            let loaded = b
                                .op("memref.load")
                                .operand(recv_v)
                                .operand(idx_v)
                                .result(elem_ir)
                                .build()
                                .iter()
                                .next()
                                .copied()
                                .ok_or_else(|| self.not_yet(at, "generic slice memref.load"))?;
                            return Ok((Some(loaded), false));
                        }
                    }
                }
            }
        }
        // the instance: each binder's type from its arguments (including nested binders) and return type,
        // the extension's from the receiver or static return type
        let (binders, const_binders): (Box<[Option<TypeId>]>, Box<[(u16, CtValue)]>) = if h.is_plain {
            (Box::new([]), Box::new([]))
        } else {
            let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
            let mut consts: SmallVec<[(u16, CtValue); 2]> = SmallVec::new();
            let mut generic = false;
            // the literal or variant given for a choice (`v: i32 | .wrap`) is part of the instance
            if !h.where_.is_empty() {
                let file = self.s.entities.get(f).file;
                let caller = self.s.entities.get(self.me).file;
                for (i, (p, a)) in h.params.iter().zip(args).enumerate() {
                    let Arg::Value(v) = *a else { continue };
                    let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                    let members = folder.choice_members(file, &h.where_, p.name);
                    if members.is_empty() {
                        continue;
                    }
                    let written = self.core.node(v).at;
                    if let Some(given) = folder.literal_value(caller, written).filter(|g| members.contains(g)) {
                        consts.push((i as u16, given));
                        generic = true;
                    }
                }
            }
            for a in args {
                match *a {
                    Arg::ModeBind { binder, access } => {
                        if let Some(v) = crate::types::header::access_ct_value(self.s, access) {
                            consts.push((binder, v));
                            generic = true;
                        }
                    }
                    Arg::ModeForward { binder, caller_binder } => {
                        if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == caller_binder) {
                            consts.push((binder, v.clone()));
                            generic = true;
                        }
                    }
                    _ => {}
                }
            }
            for (i, (p, a)) in h.params.iter().zip(args).enumerate() {
                match a {
                    Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
                    Arg::Value(_) | Arg::Place(_) => {
                        if let Some(t) = self.arg_ty(a) {
                            let pat = self.resolve_dep_pattern(f, h, &ext, p.ty, &binders);
                            if self.bind_param_types(pat, t, f, &mut binders, &mut consts) {
                                generic = true;
                            }
                            if let Some(sf) = p.some_fn {
                                let sf_pat = self.resolve_dep_pattern(f, h, &ext, sf, &binders);
                                if self.bind_param_types(sf_pat, t, f, &mut binders, &mut consts) {
                                    generic = true;
                                }
                            }
                        }
                    }
                    // `$U: type`: the type the argument names is the instance's (`_` is solved from other args / return type)
                    Arg::Type(n) => {
                        if self.tree.kind(*n) == K::Hole || *n == at {
                            generic = true;
                            continue;
                        }
                        let ty = if self.is_dil_generic()
                            && let Some(param_ty) = self.tree.token(*n).and_then(|tok| {
                                let name = self.tokens.get_token_text(tok);
                                let ids = self.s.stores.identifiers();
                                self.h.params.iter().enumerate().find_map(|(j, p)| {
                                    (ids.get(p.name) == name).then(|| {
                                        self.s.types.intern(Type::Param { owner: self.me, index: j as u16 })
                                    })
                                })
                            })
                        {
                            param_ty
                        } else {
                            self.fold_type(*n)?
                        };
                        binders[i] = Some(ty);
                        generic = true;
                    }
                    Arg::KnownType(ty) => {
                        binders[i] = Some(self.concrete(*ty));
                        generic = true;
                    }
                    // `$n: usize` / `$e: E` / `$$n: usize`: fold the compile-time value argument into `const_binders`.
                    Arg::Const { file, node, ty, pre } => {
                        if p.value_match.is_some() {
                            continue;
                        }
                        let mut resolved_ty = self.resolve_dep_pattern(f, h, &ext, *ty, &binders);
                        if let Some(x) = self.s.entities.get(f).owner
                            && !ext.is_empty()
                        {
                            resolved_ty = crate::types::subst::subst(self.s, resolved_ty, x, &ext);
                        }
                        if binders.iter().any(Option::is_some) {
                            let sub_args: SmallVec<[CtValue; 4]> = binders
                                .iter()
                                .enumerate()
                                .map(|(j, b)| {
                                    CtValue::Type(b.unwrap_or_else(|| {
                                        self.s.types.intern(Type::Param { owner: f, index: j as u16 })
                                    }))
                                })
                                .collect();
                            resolved_ty = crate::types::subst::subst(self.s, resolved_ty, f, &sub_args);
                        }
                        let expected = (resolved_ty != self.s.types.type_type()
                            && !self.s.types.has_param(resolved_ty))
                            .then_some(resolved_ty);
                        let val = match pre {
                            Some(i) => self.core.const_args[*i as usize].clone(),
                            None => self.fold_value_expected_or_wait_in(lw, *file, *node, expected)?,
                        };
                        consts.push((i as u16, val));
                        generic = true;
                    }
                    // Omitted `$` / `$$` compile-time parameter: resolve its default type or value into `binders` / `const_binders`.
                    Arg::DefaultConst(param_idx) => {
                        let dp = &h.params[*param_idx as usize];
                        let type_ty = self.s.types.type_type();
                        let def_file = dp.default_file.unwrap_or_else(|| self.s.entities.get(f).file);
                        let mut def_env = crate::comptime::fold::Env::new(def_file);
                        for (j, prev) in h.params.iter().enumerate().take(*param_idx as usize) {
                            if let Some(Some(t)) = binders.get(j) {
                                def_env.bind(prev.name, CtValue::Type(*t));
                            } else if let Some((_, v)) = consts.iter().find(|&&(idx, _)| idx == j as u16) {
                                def_env.bind(prev.name, v.clone());
                            }
                        }
                        if dp.ty == type_ty {
                            let ty = if let Some(crate::comptime::value::CtDefault::Value(v)) = dp.default_val.as_ref()
                                && let CtValue::Type(t) = **v
                            {
                                t
                            } else if let Some(dnode) = dp.default {
                                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                                folder.ty(&def_env, dnode).map_err(|_| {
                                    self.not_yet(at, &format!("a default compile-time type (parameter {param_idx})"))
                                })?
                            } else {
                                return Err(self.not_yet(at, &format!("a default compile-time type (parameter {param_idx})")));
                            };
                            binders[i] = Some(ty);
                        } else {
                            let resolved_ty = self.resolve_dep_pattern(f, h, &ext, dp.ty, &binders);
                            let expected = (!self.s.types.has_param(resolved_ty)).then_some(resolved_ty);
                            let val = if let Some(crate::comptime::value::CtDefault::Value(v)) = dp.default_val.as_ref() {
                                if let CtValue::Member(mname) = **v
                                    && let Some(exp) = expected
                                    && let Type::Nominal { entity, .. } = *self.s.types.get(exp)
                                {
                                    let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                                    folder
                                        .variant(&def_env, at, entity, mname)
                                        .ok()
                                        .flatten()
                                        .unwrap_or_else(|| (**v).clone())
                                } else {
                                    (**v).clone()
                                }
                            } else if let Some(dnode) = dp.default {
                                let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                                match folder.fold_expected(&def_env, dnode, expected) {
                                    Ok(v) => v,
                                    Err(crate::comptime::fold::Stop::Wait(key)) => {
                                        if !lw.need.contains(&key) {
                                            lw.need.push(key);
                                        }
                                        return Err(format!("waits on {key:?}"));
                                    }
                                    Err(_) => {
                                        return Err(self.not_yet(
                                            at,
                                            &format!("a default compile-time value (parameter {param_idx})"),
                                        ));
                                    }
                                }
                            } else {
                                return Err(self.not_yet(
                                    at,
                                    &format!("a default compile-time value (parameter {param_idx})"),
                                ));
                            };
                            consts.push((i as u16, val));
                        }
                        generic = true;
                    }
                }
            }
            if let Some(res_pat) = h.result {
                let res_actual = self.concrete(core.node(id).ty);
                let pat = self.resolve_dep_pattern(f, h, &ext, res_pat, &binders);
                if self.bind_param_types(pat, res_actual, f, &mut binders, &mut consts) {
                    generic = true;
                }
            }
            if generic {
                let b: Box<[Option<TypeId>]> = if binders.iter().any(Option::is_some) {
                    binders.into_iter().collect()
                } else {
                    Box::new([])
                };
                (b, consts.into_iter().collect())
            } else {
                (Box::new([]), Box::new([]))
            }
        };
        let mut dil_gen_bindings: Option<Vec<Attr>> = None;
        let mut dil_gen_drops = None;
        let call_inst = if !self.comptime_vm
            && (!binders.is_empty() || !const_binders.is_empty() || !ext.is_empty())
            && let Some(pmap) = super::generic::generic_param_map(self.s, f, h)
        {
            if self.s.cores.get(&f).is_none() {
                lw.need.push(self.stages.key(crate::units::UnitId::Entity(f), crate::units::EntityStage::Desugared));
                return Err("waits on generic template desugaring".to_owned());
            }
            if let Some(Ok(callee_core)) = self.s.cores.get(&f) {
                let mut missing = Vec::new();
                super::generic::missing_generic_callee_cores(self.s, callee_core, f, &mut missing);
                if !missing.is_empty() {
                    for mc in missing {
                        lw.need.push(self.stages.key(crate::units::UnitId::Entity(mc), crate::units::EntityStage::Desugared));
                    }
                    return Err("waits on nested generic template desugaring".to_owned());
                }
            }
            let is_ext_call = pmap[0].owner != f;
            let eligible = if self.is_dil_generic() {
                self.s.cores.get(&f).is_some_and(|res| {
                    res.as_ref().is_ok_and(|c| super::generic::can_lower_generic_core(self.s, c, f))
                })
            } else {
                super::generic::can_call_generic_dil(
                    self.s,
                    self.stages,
                    f,
                    h,
                    &binders,
                    &const_binders,
                    &ext,
                    self.comptime_vm,
                )
            };
            if eligible {
                let mut bound_attrs = Vec::with_capacity(pmap.len());
                let mut drops = Vec::with_capacity(pmap.len());
                let mut all_ok = true;
                let callee_usages = self
                    .s
                    .cores
                    .get(&f)
                    .and_then(|res| res.as_ref().ok())
                    .map(|c| super::generic::param_usages(self.s, c, f))
                    .unwrap_or_default();
                let mut unsigned_mask: u64 = 0;
                for gp in &pmap {
                    if gp.is_value {
                        let val = if is_ext_call {
                            ext.get(gp.dark_index as usize)
                        } else {
                            const_binders.iter().find(|&&(i, _)| i == gp.dark_index).map(|(_, v)| v)
                        };
                        if let Some(CtValue::Int(n)) = val
                            && *n >= 0
                        {
                            bound_attrs.push(Attr::int(*n));
                            drops.push(Attr::unit());
                        } else {
                            all_ok = false;
                            break;
                        }
                        continue;
                    }
                    let arg_ty = if is_ext_call {
                        match ext.get(gp.dark_index as usize) {
                            Some(CtValue::Type(t)) => Some(*t),
                            _ => None,
                        }
                    } else {
                        binders.get(gp.dark_index as usize).and_then(|o| *o)
                    };
                    if let Some(cty) = arg_ty
                        && let Some(ir_t) = self.ir(lw, at, cty)?
                    {
                        if gp.dark_index < 64
                            && callee_usages.iter().any(|&(i, u)| i == gp.dark_index && u.uses_ordered_cmp)
                        {
                            let is_u = match self.s.types.get(cty) {
                                Type::Param { index, .. } if self.is_dil_generic() => {
                                    *index < 64 && (self.dil_unsigned_mask & (1u64 << *index)) != 0
                                }
                                _ => super::generic::is_unsigned_int(self.s, cty),
                            };
                            if is_u {
                                unsigned_mask |= 1u64 << gp.dark_index;
                            }
                        }
                        bound_attrs.push(Attr::Type(ir_t));
                        // (a parameter of this body's own is passed on by specialization)
                        let glue = match self.drops_by_instance(cty) {
                            true => None,
                            false => self.intern_drop_glue(lw, at, cty)?,
                        };
                        // (a type consumed by hand is never dropped: an instance that would is refused)
                        let explicit = !self.drops_by_instance(cty)
                            && crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, cty)
                                .is_ok_and(|info| info.is_some());
                        drops.push(match glue {
                            _ if explicit => Attr::str(dark_lang_dil::parser::dialects::generic::EXPLICIT),
                            Some(glue) => Attr::sym(&lw.intern_value_drop(&glue, ir_t)),
                            None => Attr::unit(),
                        });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    dil_gen_bindings = Some(bound_attrs);
                    if drops.iter().any(|d| *d != Attr::unit()) {
                        dil_gen_drops = Some(drops);
                    }
                    lw.has_dil_generics = true;
                    let inst_consts: Box<[(u16, CtValue)]> = if unsigned_mask != 0 {
                        Box::new([(
                            super::generic::DIL_GEN_UNSIGNED_MARKER,
                            CtValue::Int(i128::from(unsigned_mask)),
                        )])
                    } else {
                        Box::new([])
                    };
                    Instance {
                        f,
                        binders: Box::new([]),
                        const_binders: inst_consts,
                        ext: Box::new([]),
                    }
                } else {
                    Instance { f, binders, const_binders, ext }
                }
            } else {
                Instance { f, binders, const_binders, ext }
            }
        } else {
            Instance { f, binders, const_binders, ext }
        };
        let name = lw.name(self.s, call_inst)?;
        let mut values: SmallVec<[Value; 4]> = SmallVec::new();
        let mut out_arm_targets: SmallVec<[DropTarget; 2]> = SmallVec::new();
        for (arg_idx, (p_hdr, a)) in h.params.iter().zip(args).enumerate() {
            match a {
                Arg::Value(v) => {
                    let target_ty = self.concrete(core.node(*v).ty);
                    if Self::uses_c_abi(h) && matches!(self.s.types.get(p_hdr.ty), Type::Fn { .. }) {
                        values.push(self.lower_thin_c_callback(lw, b, source, at, *v, target_ty)?);
                    } else if matches!(self.s.types.get(target_ty), Type::SomeFn { .. })
                        && matches!(self.s.types.get(p_hdr.ty), Type::Fn { thin: false, .. })
                    {
                        let fn_ty = self.s.types.intern(Type::Fn {
                            params: match self.s.types.get(target_ty) {
                                Type::SomeFn { params, .. } => params.clone(),
                                _ => unreachable!(),
                            },
                            result: match self.s.types.get(target_ty) {
                                Type::SomeFn { result, .. } => *result,
                                _ => unreachable!(),
                            },
                            modes: match self.s.types.get(target_ty) {
                                Type::SomeFn { modes, .. } => *modes,
                                _ => unreachable!(),
                            },
                            thin: false,
                            contextless: false,
                            once: matches!(self.s.types.get(p_hdr.ty), Type::Fn { once: true, .. }),
                        });
                        values.push(self.coerce_some_fn_to_fn(lw, b, source, at, *v, target_ty, fn_ty)?);
                    } else {
                        let eff_mode = p_hdr
                            .mode_binder
                            .and_then(|slot| {
                                self.resolve_arg_mode_bind(args, crate::types::header::MODE_BINDERS + slot)
                                    .map(crate::types::header::access_to_param_mode)
                            })
                            .unwrap_or(p_hdr.mode);
                        let is_view_recv = arg_idx == 0 && self.s.is_view_receiver_by_ptr(f);
                        if is_view_recv
                            || super::types::param_mode_by_ptr(self.s, self.stages, h, eff_mode, target_ty, self.comptime_vm)
                        {
                            if self.ir(lw, at, target_ty)?.is_none() {
                                continue;
                            }
                            let readonly = matches!(
                                eff_mode,
                                crate::types::header::Mode::Default | crate::types::header::Mode::In
                            );
                            if readonly
                                && let Kind::Const(cv) = &core.node(*v).kind
                                && let Some(ptr) = self.const_aggregate_ptr(lw, b, at, target_ty, cv)?
                            {
                                values.push(ptr);
                            } else {
                                let mut ptr = self.lower_as_ptr(lw, b, source, at, *v)?;
                                if !is_view_recv && self.can_expr_ptr(*v) {
                                    ptr = self.own_copy(lw, b, at, eff_mode, target_ty, ptr)?;
                                }
                                values.push(ptr);
                            }
                        } else if let Some(val) = self.lower(lw, b, source, *v)? {
                            values.push(val);
                        }
                    }
                }
                // `inout`, `out`, and `@pinned` arguments always pass `!llvm.ptr` directly (zero copy).
                // Mode-polymorphic (`$m`) place arguments pass `!llvm.ptr` when the concrete mode is by-ptr,
                // or load the SSA value when the concrete mode is `in`/`move` for a small (`<= 16 B`) value.
                Arg::Place(p) => {
                    let target_ty = self.arg_ty(a).unwrap_or_else(|| self.concrete(p.ty));
                    if p_hdr.mode == crate::types::header::Mode::Out
                        && p.fields.is_empty()
                        && let Root::Local(l) = p.root
                    {
                        self.emit_guarded_drop(lw, b, at, DropTarget::Local(l), target_ty)?;
                        out_arm_targets.push(DropTarget::Local(l));
                    }
                    let place_by_ptr = if p_hdr.mode_binder.is_some() {
                        let eff_mode = p_hdr
                            .mode_binder
                            .and_then(|slot| {
                                self.resolve_arg_mode_bind(args, crate::types::header::MODE_BINDERS + slot)
                                    .map(crate::types::header::access_to_param_mode)
                            })
                            .unwrap_or(p_hdr.mode);
                        (arg_idx == 0 && self.s.is_view_receiver_by_ptr(f))
                            || super::types::param_mode_by_ptr(self.s, self.stages, h, eff_mode, target_ty, self.comptime_vm)
                    } else {
                        true
                    };
                    if matches!(self.s.types.get(target_ty), Type::SomeFn { .. })
                        && matches!(self.s.types.get(p_hdr.ty), Type::Fn { .. })
                    {
                        values.push(self.coerce_some_fn_place_to_fn_ptr(lw, b, source, at, p, target_ty)?);
                    } else if let Some(ir_ty) = self.ir(lw, at, target_ty)? {
                        let ptr = self.place_ptr(lw, b, source, at, p)?;
                        if place_by_ptr {
                            let view_recv = arg_idx == 0 && self.s.is_view_receiver_by_ptr(f);
                            values.push(if view_recv { ptr } else { self.own_copy(lw, b, at, p_hdr.mode, target_ty, ptr)? });
                        } else if let Some(loaded) = b.op("llvm.load").operand(ptr).result(ir_ty).build().iter().next().copied() {
                            values.push(loaded);
                        }
                    } else {
                        continue;
                    }
                }
                Arg::Type(_) | Arg::KnownType(_) | Arg::Const { .. } | Arg::DefaultConst(_) | Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
            }
        }
        self.locate_core(b, source, id, at);
        let res_ty = self.concrete(core.node(id).ty);
        let res_ir = self.ir(lw, at, res_ty)?;
        let eff_res_mode = h
            .result_mode_binder
            .and_then(|slot| {
                self.resolve_arg_mode_bind(args, crate::types::header::MODE_BINDERS + slot)
                    .map(crate::types::header::access_to_result_mode)
            })
            .unwrap_or(h.result_mode);
        let returns_ptr = res_ir.is_some()
            && super::types::result_mode_by_ptr_with_mode(self.s, self.stages, h, eff_res_mode, res_ty, self.comptime_vm);
        let result: SmallVec<[Ty; 1]> = if returns_ptr {
            smallvec::smallvec![b.ptr()]
        } else {
            res_ir.into_iter().collect()
        };
        if b.is_terminated() {
            return Ok((None, false));
        }
        let mut call_op = b.op("func.call").operands(&values).results(&result).attr("callee", Attr::sym(name));
        if let Some(bound_attrs) = dil_gen_bindings {
            call_op = call_op.attr("bindings", Attr::list(bound_attrs));
        }
        if let Some(drops) = dil_gen_drops {
            call_op = call_op.attr(dark_lang_dil::parser::dialects::generic::DROPS, Attr::list(drops));
        }
        match self.core.call_tailcall(id) {
            crate::types::header::TailCallMode::Hint => {
                call_op = call_op.attr("tail", Attr::unit());
            }
            crate::types::header::TailCallMode::Always => {
                call_op = call_op.attr("musttail", Attr::unit());
            }
            crate::types::header::TailCallMode::Never => {
                call_op = call_op.attr("notail", Attr::unit());
            }
            crate::types::header::TailCallMode::Default => {}
        }
        let out = call_op.build();
        let ret = out.iter().next().copied();
        for dt in out_arm_targets {
            self.set_drop_flag(b, dt, true);
        }
        if matches!(self.s.types.get(res_ty), Type::Never) && !self.single_block && !b.is_terminated() {
            b.op("llvm.unreachable").build();
            b.set_last_op_attr(AFTER_NEVER, Attr::unit());
        }
        Ok((ret, returns_ptr))
    }

    #[inline]
    /// Whether this is a shared generic body and `ty` one of its type parameters.
    fn drops_by_instance(&self, ty: TypeId) -> bool {
        self.is_dil_generic() && matches!(self.s.types.get(ty), Type::Param { .. })
    }

    pub(super) fn set_drop_flag(&self, b: &mut Builder, target: DropTarget, alive: bool) {
        if let Some(&flag) = self.drop_flags.get(&target)
            && !b.is_terminated()
        {
            let v = b.const_bool(alive);
            b.op("llvm.store").operand(v).operand(flag).build();
        }
    }

    fn emit_guarded_drop(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        target: DropTarget,
        ty: TypeId,
    ) -> Result<(), String> {
        if b.is_terminated() {
            return Ok(());
        }
        let Some(&flag) = self.drop_flags.get(&target) else {
            return Ok(());
        };
        let cty = self.concrete(ty);
        // in a shared generic body, what dropping a `T` takes is the instance's to say: `gen.drop` of the value
        let by_instance = match self.drops_by_instance(cty) {
            true => self.ir(lw, at, cty)?,
            false => None,
        };
        let glue_sym = match by_instance {
            Some(_) => None,
            None => match self.intern_drop_glue(lw, at, cty)? {
                Some(glue) => Some(glue),
                None => return Ok(()),
            },
        };
        let ptr_ty = b.ptr();
        let slot_ptr = match target {
            DropTarget::Local(l) => match self.slots[l.0 as usize] {
                Slot::Ptr(p, _) => p,
                _ => b
                    .op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON),
            },
            DropTarget::Param(p) => self
                .param_drop_slots
                .get(&p)
                .copied()
                .or_else(|| self.params.get(p as usize).copied().flatten())
                .unwrap_or_else(|| {
                    b.op("llvm.mlir.zero")
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .unwrap_or(Value::POISON)
                }),
        };
        let i1_ty = b.i1();
        let alive = b
            .op("llvm.load")
            .operand(flag)
            .result(i1_ty)
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);
        let emit_body = |b: &mut Builder| {
            let zero = b.const_bool(false);
            b.op("llvm.store").operand(zero).operand(flag).build();
            match (by_instance, &glue_sym) {
                (Some(ir_ty), _) => {
                    if let Some(value) = b.op("llvm.load").operand(slot_ptr).result(ir_ty).build().iter().next().copied() {
                        b.op("gen.drop").operand(value).build();
                    }
                }
                (None, Some(glue)) => {
                    b.op("func.call").attr("callee", Attr::sym(glue)).operand(slot_ptr).build();
                }
                (None, None) => {}
            }
        };
        if self.single_block {
            b.execute_region(&[], |b| {
                let then_b = b.block(&[]);
                let done_b = b.block(&[]);
                b.cond_br(alive, (then_b, &[]), (done_b, &[]));
                b.at(then_b);
                emit_body(b);
                if !b.is_terminated() {
                    b.br(done_b, &[]);
                }
                b.at(done_b);
                Values::new()
            });
        } else {
            let then_b = b.block(&[]);
            let done_b = b.block(&[]);
            b.cond_br(alive, (then_b, &[]), (done_b, &[]));
            b.at(then_b);
            emit_body(b);
            if !b.is_terminated() {
                b.br(done_b, &[]);
            }
            b.at(done_b);
        }
        Ok(())
    }

    /// Lowers a `@compiler(Target.*)` hook directly to DIL constants.
    fn lower_target_binding(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        f: crate::ids::EntityId,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        use std::borrow::Cow;
        use std::str::FromStr;

        use dark_lang_features::target::TargetSpec;

        use crate::comptime::fold::Stop;
        use crate::comptime::target;

        let at = self.core.node(id).at;
        let result_ty = self.concrete(self.core.node(id).ty);
        let wk = &self.s.well_known;
        let some = Some(f);

        let ct_val = if some == wk.target_current || some == wk.target_host || some == wk.target_build_info {
            match target::eval_target_binding(self.s, self.stages, f, &[], lw.reuse) {
                Ok(Some(v)) => v,
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(String::new());
                }
                _ => return Err(self.not_yet(at, "evaluating `@compiler(Target.*)`")),
            }
        } else if some == wk.target_in_comptime {
            CtValue::Bool(lw.reuse)
        } else if some == wk.target_has_feature {
            let Some(Arg::Value(recv_id)) = args.first() else {
                return Err(self.not_yet(at, "`Target.hasFeature` without a receiver"));
            };
            let Some(Arg::Value(name_id)) = args.get(1) else {
                return Err(self.not_yet(at, "`Target.hasFeature` without a feature name"));
            };
            let Some(name) = self.const_str_core(*name_id) else {
                return Err(self.not_yet(at, "`Target.hasFeature` with a non-constant feature name"));
            };
            let spec: Cow<'_, TargetSpec> = self.target_spec_for_core(*recv_id, 0);
            CtValue::Bool(spec.has_feature(&name))
        } else if some == wk.target_simd_lanes {
            let Some(Arg::Value(recv_id)) = args.first() else {
                return Err(self.not_yet(at, "`Target.simdLanes` without a receiver"));
            };
            let Some(Arg::Type(type_node)) = args.get(1) else {
                return Err(self.not_yet(at, "`Target.simdLanes` without a type argument"));
            };
            let elem_ty = self.fold_type(*type_node)?;
            let spec: Cow<'_, TargetSpec> = self.target_spec_for_core(*recv_id, 0);
            let lanes = target::simd_lanes(self.s, &spec, elem_ty);
            CtValue::Int(i128::from(lanes))
        } else if some == wk.target_define {
            let Some(Arg::Type(type_node)) = args.first() else {
                return Err(self.not_yet(at, "`core.build.define` without a type argument"));
            };
            let Some(Arg::Value(name_id)) = args.get(1) else {
                return Err(self.not_yet(at, "`core.build.define` without a name"));
            };
            let Some(name) = self.const_str_core(*name_id) else {
                return Err(self.not_yet(at, "`core.build.define` with a non-constant name"));
            };
            let elem_ty = self.fold_type(*type_node)?;
            match target::eval_define(self.s, self.stages, elem_ty, &name) {
                Ok(v) => v,
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(String::new());
                }
                Err(_) => return Err(self.not_yet(at, "evaluating `core.build.define`")),
            }
        } else {
            return Err(self.not_yet(at, "unknown `@compiler(Target.*)` hook"));
        };

        let _ = TargetSpec::from_str;
        self.locate(b, source, at);
        self.constant(lw, b, at, result_ty, &ct_val)
    }

    /// Extracts a compile-time string from a Core IR node (string literal `fromString(Bytes)`, `Const(Bytes)`, or `Bytes`).
    fn const_str_core(&self, id: CoreId) -> Option<String> {
        match &self.core.node(id).kind {
            Kind::Bytes(bytes) | Kind::Const(CtValue::Bytes(bytes)) => {
                std::str::from_utf8(bytes).ok().map(str::to_owned)
            }
            Kind::Call { args, .. } => {
                let [Arg::Value(inner)] = self.core.args(*args) else { return None };
                self.const_str_core(*inner)
            }
            Kind::Struct(fields) => {
                let [inner] = self.core.items(*fields) else { return None };
                self.const_str_core(*inner)
            }
            Kind::Local(local) if !self.core.local(*local).assigned => {
                for node in &self.core.nodes {
                    if let Kind::Let { local: l, value } = &node.kind
                        && l == local
                    {
                        return self.const_str_core(*value);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Resolves which `TargetSpec` a Core IR expression of type `Target` refers to (e.g. `target()`, `host()`,
    /// `info().host`, a constant `Target`, or a local initialized from one).
    fn target_spec_for_core(&self, id: CoreId, depth: u8) -> std::borrow::Cow<'_, dark_lang_features::target::TargetSpec> {
        use std::borrow::Cow;
        use std::str::FromStr;

        if depth >= 8 {
            return Cow::Borrowed(&self.s.build.target);
        }
        let wk = &self.s.well_known;
        match &self.core.node(id).kind {
            Kind::Call { f, .. } if Some(*f) == wk.target_host => Cow::Borrowed(&self.s.build.host),
            Kind::Call { f, .. } if Some(*f) == wk.target_current => Cow::Borrowed(&self.s.build.target),
            Kind::Field { name, .. } => match self.s.stores.identifiers().get(*name) {
                "host" => Cow::Borrowed(&self.s.build.host),
                "target" => Cow::Borrowed(&self.s.build.target),
                _ => Cow::Borrowed(&self.s.build.target),
            },
            Kind::Const(CtValue::Record(fields)) => crate::comptime::target::spec_from_target_record(self.s, fields),
            Kind::Struct(fields) => {
                if let Some(&triple_node) = self.core.items(*fields).last()
                    && let Some(triple) = self.const_str_core(triple_node)
                {
                    if triple == self.s.build.target.triple.to_string() {
                        return Cow::Borrowed(&self.s.build.target);
                    }
                    if triple == self.s.build.host.triple.to_string() {
                        return Cow::Borrowed(&self.s.build.host);
                    }
                    if let Ok(spec) = dark_lang_features::target::TargetSpec::from_str(&triple) {
                        return Cow::Owned(spec);
                    }
                }
                Cow::Borrowed(&self.s.build.target)
            }
            Kind::Local(local) if !self.core.local(*local).assigned => {
                for node in &self.core.nodes {
                    if let Kind::Let { local: l, value } = &node.kind
                        && l == local
                    {
                        return self.target_spec_for_core(*value, depth + 1);
                    }
                }
                Cow::Borrowed(&self.s.build.target)
            }
            _ => Cow::Borrowed(&self.s.build.target),
        }
    }

    /// `bytes` as a `Slice(u8)`: a read-only global of them, its address and its length.
    pub(super) fn bytes(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, bytes: &[u8]) -> Result<Value, String> {
        let global = match lw.strings.get(bytes) {
            Some(g) => g.clone(),
            None => {
                let g = format!("str${}${}", lw.module, lw.strings.len());
                lw.strings.insert(bytes.to_vec(), g.clone());
                g
            }
        };
        // `Slice(u8)`: constructed via `@compiler(Slice.fromRaw)` so `Slice`'s fields stay encapsulated in `core/slice.dk`
        let slice_entity = self.s.well_known.slice.ok_or_else(|| self.not_yet(n, "a string without `@compiler(Slice.fromRaw)`"))?;
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
        let slice = self.s.types.intern(Type::Nominal { entity: slice_entity, args: Box::new([CtValue::Type(u8_ty)]) });
        let slice_ir = self.ir(lw, n, slice)?.ok_or_else(|| self.not_yet(n, "a slice of no run-time value"))?;
        let ptr = b.ptr();
        let address = b
            .op("llvm.mlir.addressof")
            .attr("global_name", Attr::sym(global))
            .result(ptr)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(n, "a string's address"))?;
        let len = b.const_index(bytes.len() as i64);
        self.call_slice_from_raw(lw, b, n, u8_ty, slice_ir, address, len)
    }

    /// Constructs a `Slice(elem_ty)` value directly via `memref.from_ptr` when backed by `memref<?xT>`,
    /// or falls back to calling `@compiler(Slice.fromRaw)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_slice_from_raw(
        &self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        elem_ty: TypeId,
        slice_ir: Ty,
        ptr_val: Value,
        len_val: Value,
    ) -> Result<Value, String> {
        if matches!(
            self.s.vm.context().get_type(slice_ir.ir().base()),
            Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
        ) {
            return b
                .op("memref.from_ptr")
                .operand(ptr_val)
                .operand(len_val)
                .result(slice_ir)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "memref.from_ptr"));
        }
        let from_raw = self
            .s
            .well_known
            .slice_from_raw
            .ok_or_else(|| self.not_yet(at, "a slice without `@compiler(Slice.fromRaw)`"))?;
        if self.s.entities.header(from_raw).is_none() {
            let k = self
                .stages
                .key(crate::units::UnitId::Entity(from_raw), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        }
        let inst = Instance {
            f: from_raw,
            binders: Box::new([]),
            const_binders: Box::new([]),
            ext: Box::new([CtValue::Type(elem_ty)]),
        };
        let sym = lw.name(self.s, inst)?;
        let out = b
            .op("func.call")
            .attr("callee", Attr::sym(sym))
            .operands(&[ptr_val, len_val])
            .result(slice_ir)
            .build();
        out.iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`Slice.fromRaw` call"))
    }

    /// Calls a 1-arg accessor method (`@compiler(Slice.asPtr)` / `@compiler(Slice.len)`) on a `Slice(elem_ty)`.
    #[allow(clippy::too_many_arguments)]
    fn call_slice_accessor(
        &self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        method: Option<crate::ids::EntityId>,
        elem_ty: TypeId,
        ret_ir: Ty,
        slice_val: Value,
    ) -> Result<Value, String> {
        let f = method.ok_or_else(|| self.not_yet(at, "a slice without `@compiler(Slice.asPtr)` / `@compiler(Slice.len)`"))?;
        if self.s.entities.header(f).is_none() {
            let k = self
                .stages
                .key(crate::units::UnitId::Entity(f), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        }
        let inst = Instance {
            f,
            binders: Box::new([]),
            const_binders: Box::new([]),
            ext: Box::new([CtValue::Type(elem_ty)]),
        };
        let sym = lw.name(self.s, inst)?;
        let out = b
            .op("func.call")
            .attr("callee", Attr::sym(sym))
            .operand(slice_val)
            .result(ret_ir)
            .build();
        out.iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`Slice` accessor call"))
    }

    /// The IR type of `()` where a layout holds one (a struct's field): an empty struct. Cached on `Lowerer`.
    pub(super) fn empty(&self, lw: &mut Lowerer, n: NodeId) -> Result<Ty, String> {
        if let Some(ty) = lw.empty_ty {
            return Ok(ty);
        }
        let ty = self.sizer_self()
            .ir(self.s.types.unit())
            .map(Ty::from_ir)
            .map_err(|_| self.not_yet(n, "a `()` field"))?;
        lw.empty_ty = Some(ty);
        Ok(ty)
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`: the IR converted where it is, with the parameters, the bindings' values and
    /// the bound types named as it names them.
    #[allow(clippy::too_many_arguments)]
    /// Gives the ops of the `#ir` just made what its header spreads, then what the build says (not to a `#ir.strict`).
    fn ir_defaults(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        file: crate::ids::FileId,
        spreads: &[(NodeId, TypeId)],
        strict: bool,
    ) -> Result<(), String> {
        let ids = self.s.stores.identifiers();
        let mut given: SmallVec<[(&str, Attr); 2]> = SmallVec::new();
        // a later spread's attribute is the one kept
        for &(written, written_ty) in spreads.iter().rev() {
            let value = self.fold_value_or_wait_in(lw, file, written)?;
            let concrete = self.concrete(written_ty);
            let fields: SmallVec<[(IdentifierId, TypeId, Option<CtValue>); 2]> = match (self.s.types.get(concrete), &value) {
                (Type::Tuple { elems, names }, CtValue::Tuple(values)) => {
                    names.iter().zip(elems.iter()).zip(values.iter()).map(|((&n, &t), v)| (n, t, Some(v.clone()))).collect()
                }
                (Type::Nominal { entity, .. }, CtValue::Record(values)) => match self.s.entities.header(*entity) {
                    Some(Header::Record(h)) => h
                        .fields
                        .iter()
                        .map(|f| (f.name, f.ty, values.iter().find(|(n, _)| *n == f.name).map(|(_, v)| v.clone())))
                        .collect(),
                    _ => return Err(self.not_yet(written, "a spread that isn't a set of attributes")),
                },
                _ => return Err(self.not_yet(written, "a spread that isn't a set of attributes")),
            };
            for (name, field_ty, value) in fields {
                let name = ids.get(name);
                let Some(value) = value else { continue };
                if given.iter().any(|(n, _)| *n == name) {
                    continue;
                }
                let attr = match value {
                    // a flag: there when true
                    CtValue::Bool(true) => Attr::Unit,
                    CtValue::Bool(false) => continue,
                    other => {
                        let ir = self.ir(lw, written, field_ty)?;
                        crate::comptime::ir_fold::ir_attr(&other, ir)
                            .ok_or_else(|| self.not_yet(written, "an attribute of a value that isn't a number, bool or str"))?
                    }
                };
                given.push((name, attr));
            }
        }
        let math = self.s.build.fast_math;
        if !strict && math != Default::default() && !given.iter().any(|(n, _)| *n == "fastmath") {
            given.push(("fastmath", Attr::str(math.names())));
        }
        b.default_attrs(&given);
        Ok(())
    }

    fn ir_snippet(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        (file, n): (crate::ids::FileId, NodeId),
        binds: &[(IdentifierId, CoreId)],
        type_binds: &[(IdentifierId, NodeId)],
        attr_binds: &[(IdentifierId, NodeId, TypeId)],
        ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let t = self.s.sources.tree(file);
        let body = t.child(n, 2);
        let ids = self.s.stores.identifiers();
        let mut values: SmallVec<[(IdentifierId, Value); 4]> =
            self.h.params.iter().map(|p| p.name).zip(self.params.iter().copied()).filter_map(|(n, v)| Some((n, v?))).collect();
        let results: SmallVec<[Ty; 1]> = self.ir(lw, n, ty)?.into_iter().collect();
        let mut zst_erased = false;
        for &(name, v) in binds {
            let at = self.core.node(v).at;
            match self.lower(lw, b, source, v)? {
                Some(val) => values.push((name, val)),
                None if results.is_empty() => zst_erased = true,
                None => return Err(self.not_yet(at, "a binding of no run-time value")),
            }
        }
        let mut types: SmallVec<[(&str, Ty); 2]> = SmallVec::new();
        for &(name, written) in type_binds {
            let folded = self.fold_type_in(file, written)?;
            match self.ir(lw, written, folded)? {
                Some(ir) => types.push((ids.get(name), ir)),
                None if results.is_empty() => zst_erased = true,
                None => return Err(self.not_yet(written, "a type of no run-time value")),
            }
        }
        if zst_erased {
            return Ok(None);
        }
        let mut attrs: SmallVec<[(&str, Attr); 2]> = SmallVec::new();
        for &(name, written, written_ty) in attr_binds {
            let value = self.fold_value_or_wait_in(lw, file, written)?;
            let concrete = self.concrete(written_ty);
            let ir = self.ir(lw, written, concrete)?;
            let attr = crate::comptime::ir_fold::ir_attr(&value, ir)
                .ok_or_else(|| self.not_yet(written, "an attribute of a value that isn't a number, bool or str"))?;
            attrs.push((ids.get(name), attr));
        }
        let tokens = self.s.sources.lexed_arc(file).clone();
        let open = TokenIndex::new(t.span(body).start_index().value() + 1);
        // parsed with the file; one that didn't parse was reported then, and its body never checked
        let cst = t.ir_section(body).ok_or_else(|| format!("the IR at {} didn't parse", place(self.s, file, open)))?;
        let consumer = self.s.consumer.clone();
        // (a quote's snippet is written in the quote's file: its ops are located there)
        let written_in = lw.source(self.s, file);
        let section = Section { buf: tokens, cst, source: written_in };
        if file == self.file {
            self.locate(b, source, n);
        }
        let out = b
            .ir_section(section, &values, &types, &attrs, &results, &consumer, self.s.codes.clone())
            .ok_or_else(|| format!("the IR at {} doesn't convert", place(self.s, file, open)))?;
        Ok(out.iter().next().copied())
    }

    // MARK: Places

    /// Resolves a `Type::Dependent` parameter or result pattern (such as `f: fn(T.Elem) -> $U` or `-> Map(T, T.Elem, U)`)
    /// with extension arguments and already-known `binders`, keeping unbound nested `$U` binders as `Type::Param`
    /// so [`Self::bind_param_types`] can extract their concrete types from the call arguments / return type.
    fn resolve_dep_pattern(
        &self,
        f: crate::ids::EntityId,
        h: &crate::types::header::FnHeader,
        ext: &[CtValue],
        raw_ty: TypeId,
        binders: &[Option<TypeId>],
    ) -> TypeId {
        let Type::Dependent { node, .. } = *self.s.types.get(raw_ty) else {
            return raw_ty;
        };
        if h.nested_binders.is_empty() {
            return raw_ty;
        }
        let entity = self.s.entities.get(f);
        let mut env = crate::comptime::fold::Env::new(entity.file);
        if let Some(x) = entity.owner
            && let Some(Header::Extension { target, binders: eb, .. }) = self.s.entities.header(x)
        {
            let target_ty = if !ext.is_empty() {
                crate::types::subst::subst(self.s, *target, x, ext)
            } else {
                *target
            };
            env.bind(self.s.common.self_type, CtValue::Type(target_ty));
            for (i, &b) in eb.iter().enumerate() {
                if let Some(v) = ext.get(i) {
                    env.bind(b, v.clone());
                }
            }
        }
        for (i, p) in h.params.iter().enumerate() {
            if let Some(Some(t)) = binders.get(i) {
                if p.kind != crate::types::header::ParamKind::Run {
                    env.bind(p.name, CtValue::Type(*t));
                } else {
                    env.bind(p.name, CtValue::Typed(*t));
                }
                if let Some(b) = p.binder {
                    env.bind(b, CtValue::Type(*t));
                }
            }
        }
        for (k, &b) in h.nested_binders.iter().enumerate() {
            let idx = crate::types::header::NESTED_BINDERS + k as u16;
            let ty = binders
                .get(idx as usize)
                .copied()
                .flatten()
                .unwrap_or_else(|| self.s.types.intern(Type::Param { owner: f, index: idx }));
            env.bind(b, CtValue::Type(ty));
        }
        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
        folder.generic = true;
        folder.ty(&env, node).unwrap_or(raw_ty)
    }

    fn bind_param_ct(
        &self,
        p: &CtValue,
        act: &CtValue,
        owner: crate::ids::EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
        const_binders: &mut SmallVec<[(u16, CtValue); 2]>,
    ) -> bool {
        let mut record = |index: u16, val: &CtValue| -> bool {
            if !const_binders.iter().any(|&(i, _)| i == index) {
                const_binders.push((index, val.clone()));
            }
            true
        };
        match (p, act) {
            (CtValue::Param { owner: o, index }, act) if *o == owner => record(*index, act),
            (CtValue::Type(pt), CtValue::Type(at)) => {
                self.bind_param_types(*pt, *at, owner, binders, const_binders)
            }
            (CtValue::Type(pt), act) => match self.s.types.get(*pt) {
                Type::Param { owner: o, index } if *o == owner => record(*index, act),
                _ => false,
            },
            (CtValue::Array(pa), CtValue::Array(aa)) if pa.len() == aa.len() => {
                let mut bound = false;
                for (pe, ae) in pa.iter().zip(aa.iter()) {
                    bound |= self.bind_param_ct(pe, ae, owner, binders, const_binders);
                }
                bound
            }
            (CtValue::Tuple(pa), CtValue::Tuple(aa)) if pa.len() == aa.len() => {
                let mut bound = false;
                for (pe, ae) in pa.iter().zip(aa.iter()) {
                    bound |= self.bind_param_ct(pe, ae, owner, binders, const_binders);
                }
                bound
            }
            _ => false,
        }
    }

    /// Structurally extracts concrete types for `owner`'s `Type::Param` binders by matching `pattern` against `actual`.
    /// Returns true if any binder belonging to `owner` was bound.
    fn bind_param_types(
        &self,
        pattern: TypeId,
        actual: TypeId,
        owner: crate::ids::EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
        const_binders: &mut SmallVec<[(u16, CtValue); 2]>,
    ) -> bool {
        if !crate::types::subst::holds_param_of(self.s, pattern, owner) {
            return false;
        }
        let types = &self.s.types;
        let bind_const = |index: u16, val: &CtValue, const_binders: &mut SmallVec<[(u16, CtValue); 2]>| -> bool {
            if !const_binders.iter().any(|&(i, _)| i == index) {
                const_binders.push((index, val.clone()));
            }
            true
        };
        match (types.get(pattern), types.get(actual)) {
            (Type::Param { owner: o, index }, _) if *o == owner => {
                let i = *index as usize;
                if binders.len() <= i {
                    binders.resize(i + 1, None);
                }
                binders[i] = Some(actual);
                true
            }
            (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: aa })
                if a == b && pa.len() == aa.len() =>
            {
                let mut bound = false;
                for (p, act) in pa.iter().zip(aa.iter()) {
                    bound |= self.bind_param_ct(p, act, owner, binders, const_binders);
                }
                bound
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: a }) => {
                self.bind_param_types(*p, *a, owner, binders, const_binders)
            }
            (Type::MemRef { elem: p, dims: dp }, Type::MemRef { elem: a, dims: da }) => {
                let mut bound = self.bind_param_types(*p, *a, owner, binders, const_binders);
                if let (Some(p_ct), Some(a_ct)) = (dp, da) {
                    bound |= self.bind_param_ct(p_ct, a_ct, owner, binders, const_binders);
                }
                bound
            }
            (Type::Array { elem: p, len: pl }, Type::Array { elem: a, len: al }) => {
                let mut bound = self.bind_param_types(*p, *a, owner, binders, const_binders);
                if let CtValue::Param { owner: o, index } = pl
                    && *o == owner
                {
                    bound |= bind_const(*index, al, const_binders);
                }
                bound
            }
            (Type::Tuple { elems: pe, .. }, Type::Tuple { elems: ae, .. }) if pe.len() == ae.len() => {
                let mut bound = false;
                for (&p, &a) in pe.iter().zip(ae.iter()) {
                    bound |= self.bind_param_types(p, a, owner, binders, const_binders);
                }
                bound
            }
            (
                Type::Fn { params: pp, result: pr, .. } | Type::SomeFn { params: pp, result: pr, .. },
                Type::Fn { params: ap, result: ar, .. } | Type::SomeFn { params: ap, result: ar, .. },
            ) if pp.len() == ap.len() => {
                let mut bound = false;
                for (&p, &a) in pp.iter().zip(ap.iter()) {
                    bound |= self.bind_param_types(p, a, owner, binders, const_binders);
                }
                bound |= self.bind_param_types(*pr, *ar, owner, binders, const_binders);
                bound
            }
            _ => false,
        }
    }

    /// The concrete type of a call's argument (a place's is its value's).
    fn arg_ty(&self, a: &Arg) -> Option<TypeId> {
        match a {
            Arg::Value(v) => Some(self.concrete(self.core.node(*v).ty)),
            Arg::Place(p) => {
                let mut ty = self.concrete(p.ty);
                for &name in self.core.fields(p.fields) {
                    let (entity, h, args) = self.record(ty)?;
                    let rec_fields = self
                        .s
                        .resolve_record_fields_cached(self.stages, entity, args, h)
                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                    let f = rec_fields.iter().find(|f| f.name == name)?;
                    ty = crate::types::subst::subst(self.s, f.ty, entity, args);
                }
                Some(ty)
            }
            Arg::Type(_) | Arg::KnownType(_)
            | Arg::Const { .. }
            | Arg::DefaultConst(_)
            | Arg::ModeBind { .. }
            | Arg::ModeForward { .. } => None,
        }
    }

    /// Resolves the concrete `Access` variant (`0 = .in`, `1 = .inout`, `2 = .move`) for mode binder `target`
    /// from a call's argument list (handling both `Arg::ModeBind` and `Arg::ModeForward`).
    fn resolve_arg_mode_bind(&self, args: &[Arg], target: u16) -> Option<u8> {
        args.iter().find_map(|arg| match *arg {
            Arg::ModeBind { binder, access } if binder == target => Some(access),
            Arg::ModeForward { binder, caller_binder } if binder == target => self
                .inst
                .const_binders
                .iter()
                .find_map(|&(idx, ref v)| (idx == caller_binder).then(|| crate::types::header::access_variant_of(self.s, v)).flatten()),
            _ => None,
        })
    }

    /// True if `ty` is a zero-sized marker struct (e.g. `Pinned`, 0 runtime fields).
    pub(super) fn is_zst_marker(&self, ty: TypeId) -> bool {
        if let Type::Nominal { entity, .. } = self.s.types.get(ty)
            && self.s.entities.get(*entity).kind == EntityKind::Struct
            && let Some(Header::Record(h)) = self.s.entities.header(*entity)
        {
            return h.splices.is_empty() && h.fields.iter().all(|f| f.compile_time);
        }
        false
    }

    /// Pure structural predicate: true if `id` can produce a direct `!llvm.ptr` address via [`expr_ptr`]
    /// without emitting any IR or copying the value.
    pub(super) fn can_expr_ptr(&self, id: CoreId) -> bool {
        let node = self.core.node(id);
        match &node.kind {
            Kind::Local(l) => matches!(self.slots[l.0 as usize], Slot::Ptr(..)),
            Kind::Param(i) => self.param_by_ptr(*i),
            Kind::Deref(_) => true,
            Kind::Field { base, .. }
            | Kind::Element { base, .. }
            | Kind::ArrayElem { base, .. } => self.can_expr_ptr(*base),
            Kind::ArrayIndex { base, .. } => {
                let bty = self.concrete(self.core.node(*base).ty);
                matches!(self.s.types.get(bty), Type::MemRef { .. }) || self.can_expr_ptr(*base)
            }
            Kind::Call { f, args } => {
                if let Some(Header::Function(h)) = self.s.entities.header(*f) {
                    let res_ty = self.concrete(node.ty);
                    let eff_res_mode = h
                        .result_mode_binder
                        .and_then(|slot| {
                            self.resolve_arg_mode_bind(self.core.args(*args), crate::types::header::MODE_BINDERS + slot)
                                .map(crate::types::header::access_to_result_mode)
                        })
                        .unwrap_or(h.result_mode);
                    super::types::result_mode_by_ptr_with_mode(self.s, self.stages, h, eff_res_mode, res_ty, self.comptime_vm)
                } else {
                    false
                }
            }
            Kind::Block { value: Some(v), .. } => self.can_expr_ptr(*v),
            _ => false,
        }
    }

    /// Computes the exact `!llvm.ptr` address of a place expression `id` with zero copying.
    /// Computes a `!llvm.ptr` pointing to the place of expression `id` (never spills by-value calls).
    pub(super) fn expr_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
    ) -> Result<Value, String> {
        let ptr = self.expr_ptr_inner(lw, b, source, id, false)?;
        if let Some(restore) = &mut self.restore
            && let Some((watched, seen)) = &mut restore.watch
            && *watched == id
        {
            *seen = Some(ptr);
        }
        Ok(ptr)
    }

    /// Like [`expr_ptr`](Self::expr_ptr), but when a read-only `-> in T` projection call returns a
    /// small `Copy` value in registers (`returns_ptr == false`, e.g. `Box.deref(in self)`), spills
    /// the returned value into a temporary stack slot so borrowed `Dyn(Tr)` receives a valid `!llvm.ptr`.
    pub(super) fn expr_ptr_or_spill(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
    ) -> Result<Value, String> {
        self.expr_ptr_inner(lw, b, source, id, true)
    }

    fn expr_ptr_inner(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        allow_spill: bool,
    ) -> Result<Value, String> {
        let core = self.core;
        let node = core.node(id);
        let at = node.at;
        self.find_restores(lw, at)?;
        if self.restore.as_ref().is_some_and(|r| r.has_before(id)) {
            self.assert_before(lw, b, source, at, id)?;
        }
        self.locate_core(b, source, id, at);
        match &node.kind {
            Kind::TypeInfo { ty_node, target_ty } => {
                let resolved = match ty_node {
                    Some(tn) => self.fold_type(*tn)?,
                    None => self.concrete(*target_ty),
                };
                let record = self.type_info_const(lw, at, resolved)?;
                self.const_ptr(lw, b, at, &record)
            }
            Kind::Local(l) => match self.slots[l.0 as usize] {
                Slot::Ptr(ptr, _) => Ok(ptr),
                _ => {
                    let lty = self.concrete(node.ty);
                    if self.ir(lw, at, lty)?.is_none() {
                        let ptr_ty = b.ptr();
                        let one = b.const_int(b.i64(), 1);
                        return b
                            .op("llvm.inttoptr")
                            .operand(one)
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .ok_or_else(|| self.not_yet(at, "ZST local dangling ptr"));
                    }
                    Err(self.not_yet(at, "taking address of a local with no address slot"))
                }
            },
            Kind::Param(i) => {
                let p_val = self
                    .params
                    .get(*i as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| self.not_yet(at, "a parameter of no value"))?;
                if self.param_by_ptr(*i) {
                    Ok(p_val)
                } else {
                    let p_ty = self.concrete(node.ty);
                    let p_ir = self.ir(lw, at, p_ty)?.ok_or_else(|| self.not_yet(at, "zero-sized parameter address"))?;
                    let slot = self.alloc_local_ptr(b, p_ir)?;
                    b.op("llvm.store").operand(p_val).operand(slot).build();
                    Ok(slot)
                }
            }
            Kind::Deref(ptr_id) => self
                .lower(lw, b, source, *ptr_id)?
                .ok_or_else(|| self.not_yet(at, "dereferencing a pointer of no value")),
            Kind::Field { base, name } => {
                let bty = self.concrete(core.node(*base).ty);
                let base_ptr = self.expr_ptr(lw, b, source, *base)?;
                if matches!(self.s.types.get(bty), Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Union) {
                    return Ok(base_ptr);
                }
                if let Some((_, h, _)) = self.record(bty)
                    && self.transparent(h)
                {
                    return Ok(base_ptr);
                }
                self.gep_field_offset(b, at, base_ptr, bty, &[*name])
            }
            Kind::Element { base, index } => {
                let bty = self.concrete(core.node(*base).ty);
                let base_ptr = self.expr_ptr(lw, b, source, *base)?;
                let off = self.sizer_self()
                    .keypath_byte_offset(bty, &[crate::comptime::value::KeyPathStep::TupleIndex(*index)])
                    .map_err(|_| self.not_yet(at, "tuple element offset"))?;
                self.gep_byte_offset(b, at, base_ptr, off)
            }
            Kind::ArrayIndex { base, index } => {
                let bty = self.concrete(core.node(*base).ty);
                let base_ptr = if matches!(self.s.types.get(bty), Type::MemRef { .. }) {
                    let memref_val = self
                        .lower(lw, b, source, *base)?
                        .ok_or_else(|| self.not_yet(at, "a memref of no run-time value"))?;
                    let ptr_ty = b.ptr();
                    b.op("memref.as_ptr")
                        .operand(memref_val)
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "memref base pointer"))?
                } else {
                    self.expr_ptr(lw, b, source, *base)?
                };
                let elem_ir = self
                    .ir(lw, at, node.ty)?
                    .ok_or_else(|| self.not_yet(at, "an array element of no run-time value"))?;
                let ptr_ty = b.ptr();
                if let Kind::Int(k) = core.node(*index).kind
                    && k >= 0
                {
                    if k == 0 {
                        return Ok(base_ptr);
                    }
                    if let Ok(k_i32) = i32::try_from(k) {
                        return b
                            .op("llvm.getelementptr")
                            .operand(base_ptr)
                            .attr("elem_type", Attr::ty(elem_ir))
                            .attr("inbounds", Attr::unit())
                            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(k_i32).into())]))
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .ok_or_else(|| self.not_yet(at, "array element GEP"));
                    }
                }
                let idx_val = self
                    .lower(lw, b, source, *index)?
                    .ok_or_else(|| self.not_yet(at, "an index of no run-time value"))?;
                let idx_i64 = if idx_val.ty() == b.index() {
                    b.index_castui(idx_val, b.i64())
                } else if idx_val.ty() == b.i64() {
                    idx_val
                } else {
                    b.extui(idx_val, b.i64())
                };
                b.op("llvm.getelementptr")
                    .operand(base_ptr)
                    .operand(idx_i64)
                    .attr("elem_type", Attr::ty(elem_ir))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "array element GEP"))
            }
            Kind::ArrayElem { base, index } => {
                let base_ptr = self.expr_ptr(lw, b, source, *base)?;
                if *index == 0 {
                    return Ok(base_ptr);
                }
                let elem_ir = self
                    .ir(lw, at, node.ty)?
                    .ok_or_else(|| self.not_yet(at, "an array element of no run-time value"))?;
                let ptr_ty = b.ptr();
                if let Ok(idx_i32) = i32::try_from(*index) {
                    return b
                        .op("llvm.getelementptr")
                        .operand(base_ptr)
                        .attr("elem_type", Attr::ty(elem_ir))
                        .attr("inbounds", Attr::unit())
                        .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(idx_i32).into())]))
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "array element GEP"));
                }
                let idx_i64 = b.const_int(b.i64(), i128::from(*index));
                b.op("llvm.getelementptr")
                    .operand(base_ptr)
                    .operand(idx_i64)
                    .attr("elem_type", Attr::ty(elem_ir))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "array element GEP"))
            }
            Kind::Call { f, args } => {
                // `p.*` read by value has no address of its own to give: the place is where `p` points
                if self.s.well_known.ptr_deref == Some(*f)
                    && let Some(Arg::Value(pointer)) = core.args(*args).first()
                {
                    return self.lower(lw, b, source, *pointer)?.ok_or_else(|| self.not_yet(at, "a `Ptr` of no value"));
                }
                let (ret, returns_ptr) = self.call_raw(lw, b, source, id, *f, core.args(*args))?;
                if !returns_ptr {
                    if allow_spill
                        && let Some(val) = ret
                        && let Some(ty_ir) = self.ir(lw, at, node.ty)?
                    {
                        let slot = self.alloc_local_ptr(b, ty_ir)?;
                        b.op("llvm.store").operand(val).operand(slot).build();
                        return Ok(slot);
                    }
                    return Err(self.not_yet(at, "taking address of a non-projection call"));
                }
                ret.ok_or_else(|| self.not_yet(at, "a projection call of no pointer value"))
            }
            Kind::Block { stmts, value: Some(v) } => {
                for &st in core.items(*stmts) {
                    if b.is_terminated() {
                        return Err(self.not_yet(at, "terminated block in place expression"));
                    }
                    self.lower(lw, b, source, st)?;
                }
                self.expr_ptr_inner(lw, b, source, *v, allow_spill)
            }
            Kind::Global(g) => self.global_addr(lw, b, at, *g),
            _ => Err(self.not_yet(at, "taking pointer address of a non-place expression")),
        }
    }

    /// Evaluates `id` as a `!llvm.ptr`: zero-copy via [`expr_ptr`] if it already lives in memory,
    /// direct in-place initialization via RLS [`lower_into`] for aggregate literals/branches,
    /// otherwise spills the lowered rvalue once into a stack slot.
    /// The address to pass for a `move` parameter taken by address. A value that is copied stays the caller's, so
    /// the callee, which owns what it is handed and may write to it, gets a copy of its own.
    fn own_copy(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        mode: crate::types::header::Mode,
        ty: TypeId,
        ptr: Value,
    ) -> Result<Value, String> {
        if mode != crate::types::header::Mode::Move || !crate::types::header::is_copy(self.s, ty) {
            return Ok(ptr);
        }
        let Some(ir_ty) = self.ir(lw, at, ty)? else { return Ok(ptr) };
        let Some(value) = b.op("llvm.load").operand(ptr).result(ir_ty).build().iter().next().copied() else {
            return Ok(ptr);
        };
        let slot = self.alloc_local_ptr(b, ir_ty)?;
        b.op("llvm.store").operand(value).operand(slot).build();
        Ok(slot)
    }

    pub(super) fn lower_as_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        id: CoreId,
    ) -> Result<Value, String> {
        if self.can_expr_ptr(id) {
            return self.expr_ptr(lw, b, source, id);
        }
        let ty = self.concrete(self.core.node(id).ty);
        if self.can_lower_into(id)
            && let Some(ir_ty) = self.ir(lw, at, ty)?
        {
            let slot = self.alloc_local_ptr(b, ir_ty)?;
            self.lower_into(lw, b, source, id, slot)?;
            return Ok(slot);
        }
        let val = self
            .lower(lw, b, source, id)?
            .ok_or_else(|| self.not_yet(at, "passing zero-sized value by pointer"))?;
        let slot = self.alloc_local_ptr(b, val.ty())?;
        b.op("llvm.store").operand(val).operand(slot).build();
        Ok(slot)
    }

    /// Returns `true` when `id` benefits from direct Result Location Semantics (`lower_into`),
    /// constructing fields/elements/branches straight into a caller-supplied `!llvm.ptr`.
    pub(super) fn can_lower_into(&self, id: CoreId) -> bool {
        let node = self.core.node(id);
        let ty = self.concrete(node.ty);
        match &node.kind {
            Kind::Struct(fields) => {
                if fields.is_empty() {
                    return false;
                }
                let Some((_, h, _)) = self.record(ty) else { return false };
                !self.transparent(h) && !h.repr.contains(&self.s.common.packed)
            }
            Kind::Tuple(elems) => !elems.is_empty(),
            Kind::Array(elems) => {
                !elems.is_empty()
                    && self.sizer_self()
                        .type_layout(ty)
                        .is_ok_and(|l| l.size > 0)
            }
            Kind::Block { value: Some(v), .. } => self.can_lower_into(*v),
            Kind::If { then, otherwise: Some(els), .. } => {
                self.affine_depth == 0 && (self.can_lower_into(*then) || self.can_lower_into(*els))
            }
            Kind::Scope { .. } => self.affine_depth == 0,
            Kind::Variant { .. } => true,
            _ => false,
        }
    }

    /// Conservative alias check for `Assign { place, value }`: returns `true` if `value` might
    /// read from `place.root` (so initializing fields in place could clobber a later field read).
    fn assign_may_alias(&self, place: &Place, value: CoreId) -> bool {
        // An `out` parameter is uninitialized on entry and cannot be read before initialization.
        if let Root::Param(i) = place.root
            && self.h.params.get(i as usize).is_some_and(|p| p.mode == crate::types::header::Mode::Out)
        {
            return false;
        }
        let target = match place.root {
            Root::Local(l) => (Some(l), None),
            Root::Param(i) => (None, Some(i)),
            Root::Global(_) | Root::Expr(_) => return true,
        };
        fn scan(core: &crate::desugar::core::Body, id: CoreId, target: (Option<LocalId>, Option<u16>), depth: u8) -> bool {
            if depth > 32 {
                return true;
            }
            match &core.node(id).kind {
                Kind::Local(l) => target.0 == Some(*l),
                Kind::Param(i) => target.1 == Some(*i),
                Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
                    core.items(*items).iter().any(|&c| scan(core, c, target, depth + 1))
                }
                Kind::Union { value, .. } => scan(core, *value, target, depth + 1),
                Kind::Block { stmts, value } => {
                    core.items(*stmts).iter().any(|&c| scan(core, c, target, depth + 1))
                        || value.is_some_and(|v| scan(core, v, target, depth + 1))
                }
                Kind::If { cond, then, otherwise } => {
                    scan(core, *cond, target, depth + 1)
                        || scan(core, *then, target, depth + 1)
                        || otherwise.is_some_and(|o| scan(core, o, target, depth + 1))
                }
                Kind::Field { base, .. }
                | Kind::Element { base, .. }
                | Kind::ArrayElem { base, .. }
                | Kind::Not(base)
                | Kind::AddrOf(base) => scan(core, *base, target, depth + 1),
                Kind::ArrayIndex { base, index } => {
                    scan(core, *base, target, depth + 1) || scan(core, *index, target, depth + 1)
                }
                Kind::Compare { a, b, .. } => {
                    scan(core, *a, target, depth + 1) || scan(core, *b, target, depth + 1)
                }
                Kind::GenOp { lhs, rhs, .. } => {
                    scan(core, *lhs, target, depth + 1) || scan(core, *rhs, target, depth + 1)
                }
                Kind::Int(_) | Kind::BigInt(_) | Kind::Real(_) | Kind::Bool(_) | Kind::Bytes(_) | Kind::Const(_) | Kind::Fold { .. } | Kind::TraitHolds { .. } | Kind::Unit => false,
                Kind::TypeCmp { lhs, rhs, .. } => {
                    scan(core, *lhs, target, depth + 1) || scan(core, *rhs, target, depth + 1)
                }
                Kind::CtBuiltin { args, .. } => {
                    core.items(*args).iter().any(|&a| scan(core, a, target, depth + 1))
                }
                // Calls, derefs, loops, inline IR could read an escaping pointer or `inout` param.
                _ => true,
            }
        }
        scan(self.core, value, target, 0)
    }

    /// Result Location Semantics (RLS): lowers `id` directly into caller-provided memory `dst_ptr`,
    /// recursively initializing struct/tuple/array fields and `if`/`else` arms in place with zero
    /// intermediate whole-aggregate `struct.make`/`array.make` or stack-to-stack copies.
    pub(super) fn lower_into(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        dst_ptr: Value,
    ) -> Result<(), String> {
        let core = self.core;
        let node = core.node(id);
        let at = node.at;
        let ty = self.concrete(node.ty);
        // a plain read goes on to `lower`, which asserts for itself
        if !matches!(node.kind, Kind::Local(_) | Kind::Param(_) | Kind::Field { .. }) {
            self.find_restores(lw, at)?;
            if self.restore.as_ref().is_some_and(|r| r.has_before(id)) {
                self.assert_before(lw, b, source, at, id)?;
            }
        }
        match &node.kind {
            Kind::Struct(fields) => {
                let (entity, h, args) = self
                    .record(ty)
                    .ok_or_else(|| self.not_yet(at, "a value of a type that is no struct"))?;
                if self.transparent(h) || h.repr.contains(&self.s.common.packed) {
                    if let Some(v) = self.lower(lw, b, source, id)? {
                        b.op("llvm.store").operand(v).operand(dst_ptr).build();
                    }
                    return Ok(());
                }
                let rec_fields = self
                    .s
                    .resolve_record_fields_cached(self.stages, entity, args, h)
                    .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                for (&f_id, fl) in core.items(*fields).iter().zip(rec_fields.iter().filter(|f| !f.compile_time)) {
                    let fty = crate::types::subst::subst(self.s, fl.ty, entity, args);
                    if self.ir(lw, at, fty)?.is_none() || self.is_zst_marker(fty) {
                        let _ = self.lower(lw, b, source, f_id)?;
                        continue;
                    }
                    let field_ptr = self.gep_field_offset(b, at, dst_ptr, ty, &[fl.name])?;
                    if self.can_lower_into(f_id) {
                        self.lower_into(lw, b, source, f_id, field_ptr)?;
                    } else {
                        let fv = self.field_value(lw, b, source, f_id)?;
                        self.locate(b, source, at);
                        b.op("llvm.store").operand(fv).operand(field_ptr).build();
                    }
                }
                Ok(())
            }
            Kind::Tuple(elems) => {
                let sizer = self.sizer_self();
                for (i, &e_id) in core.items(*elems).iter().enumerate() {
                    let ety = self.concrete(core.node(e_id).ty);
                    if self.ir(lw, at, ety)?.is_none() {
                        let _ = self.lower(lw, b, source, e_id)?;
                        continue;
                    }
                    let off = sizer
                        .keypath_byte_offset(ty, &[crate::comptime::value::KeyPathStep::TupleIndex(i as u32)])
                        .map_err(|_| self.not_yet(at, "tuple element byte offset for RLS"))?;
                    let elem_ptr = self.gep_byte_offset(b, at, dst_ptr, off)?;
                    if self.can_lower_into(e_id) {
                        self.lower_into(lw, b, source, e_id, elem_ptr)?;
                    } else {
                        let ev = self.field_value(lw, b, source, e_id)?;
                        self.locate(b, source, at);
                        b.op("llvm.store").operand(ev).operand(elem_ptr).build();
                    }
                }
                Ok(())
            }
            Kind::Array(elems) => {
                let items = core.items(*elems);
                if items.is_empty() {
                    return Ok(());
                }
                let elem_ty = self.concrete(core.node(items[0]).ty);
                let elem_layout = self.sizer_self()
                    .type_layout(elem_ty)
                    .map_err(|_| self.not_yet(at, "array element stride for RLS"))?;
                let elem_stride = elem_layout.size;
                let total_bytes = items.len() as u64 * elem_stride;
                if items.len() >= 8 && total_bytes >= 32 {
                    if let Some(byte) = self.const_array_splat_byte(items, elem_ty, elem_stride) {
                        self.locate(b, source, at);
                        let byte_val = b.const_int(b.i8(), i128::from(byte));
                        let len_val = b.const_int(b.i64(), i128::from(total_bytes));
                        b.op("llvm.intr.memset")
                            .operand(dst_ptr)
                            .operand(byte_val)
                            .operand(len_val)
                            .attr("isVolatile", Attr::Bool(false))
                            .build();
                        return Ok(());
                    }
                    if let Some(bytes) = self.const_array_rodata_bytes(items, elem_ty, elem_stride) {
                        self.locate(b, source, at);
                        let sym = lw.add_global(bytes, elem_layout.align.max(1) as u32, Vec::new());
                        let ptr_ty = b.ptr();
                        let src_ptr = b
                            .op("llvm.mlir.addressof")
                            .attr("global_name", Attr::sym(&sym))
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .ok_or_else(|| self.not_yet(at, "rodata array address"))?;
                        let len_val = b.const_int(b.i64(), i128::from(total_bytes));
                        b.op("llvm.intr.memcpy")
                            .operand(dst_ptr)
                            .operand(src_ptr)
                            .operand(len_val)
                            .attr("isVolatile", Attr::Bool(false))
                            .build();
                        return Ok(());
                    }
                }
                for (i, &e_id) in items.iter().enumerate() {
                    let elem_ptr = self.gep_byte_offset(b, at, dst_ptr, i as u64 * elem_stride)?;
                    if self.can_lower_into(e_id) {
                        self.lower_into(lw, b, source, e_id, elem_ptr)?;
                    } else {
                        let ev = self.field_value(lw, b, source, e_id)?;
                        self.locate(b, source, at);
                        b.op("llvm.store").operand(ev).operand(elem_ptr).build();
                    }
                }
                Ok(())
            }
            Kind::Block { stmts, value } => {
                for &st in core.items(*stmts) {
                    if b.is_terminated() {
                        return Ok(());
                    }
                    self.lower(lw, b, source, st)?;
                }
                if let Some(v) = value
                    && !b.is_terminated()
                {
                    self.lower_into(lw, b, source, *v, dst_ptr)?;
                }
                Ok(())
            }
            Kind::If { cond, then, otherwise: Some(els) } if self.affine_depth == 0 => {
                let mut run_branches = |this: &mut Self, b: &mut Builder| -> Result<(), String> {
                    let c = this
                        .lower(lw, b, source, *cond)?
                        .ok_or_else(|| this.not_yet(at, "a condition of no value"))?;
                    let then_block = b.block(&[]);
                    let else_block = b.block(&[]);
                    let mut join = None;
                    b.cond_br(c, (then_block, &[]), (else_block, &[]));
                    for (block, arm) in [(then_block, *then), (else_block, *els)] {
                        b.at(block);
                        this.lower_into(lw, b, source, arm, dst_ptr)?;
                        if !b.is_terminated() {
                            let target = *join.get_or_insert_with(|| b.block(&[]));
                            b.br(target, &[]);
                        }
                    }
                    if let Some(j) = join {
                        b.at(j);
                    }
                    Ok(())
                };
                if !self.single_block {
                    run_branches(self, b)
                } else {
                    let mut failed = None;
                    let saved = (self.single_block, self.top);
                    (self.single_block, self.top) = (false, false);
                    b.execute_region(&[], |b| {
                        if let Err(e) = run_branches(self, b) {
                            failed = Some(e);
                        }
                        Values::new()
                    });
                    (self.single_block, self.top) = saved;
                    match failed {
                        Some(e) => Err(e),
                        None => Ok(()),
                    }
                }
            }
            Kind::Scope { id: scope_id, body } if self.affine_depth == 0 => {
                self.scope_into(lw, b, source, at, *scope_id, *body, dst_ptr)
            }
            Kind::Variant { index, payload } => {
                self.variant_into(lw, b, source, at, ty, *index, core.items(*payload), dst_ptr)
            }
            _ => {
                if let Some(v) = self.lower(lw, b, source, id)? {
                    b.op("llvm.store").operand(v).operand(dst_ptr).build();
                }
                Ok(())
            }
        }
    }

    /// GEPs `base_ptr` by a static byte offset `off` (no-op when `off == 0`).
    /// Emits a 1-operand static `llvm.getelementptr` when `off <= i32::MAX` so DIL's SROA,
    /// PEA, and memory optimizers recognize constant field offsets directly.
    pub(super) fn gep_byte_offset(&self, b: &mut Builder, at: NodeId, base_ptr: Value, off: u64) -> Result<Value, String> {
        if off == 0 {
            return Ok(base_ptr);
        }
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        if let Ok(off_i32) = i32::try_from(off) {
            return b
                .op("llvm.getelementptr")
                .operand(base_ptr)
                .result(ptr_ty)
                .attr("elem_type", Attr::ty(i8_ty))
                .attr("inbounds", Attr::unit())
                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(off_i32).into())]))
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "GEP for field place"));
        }
        let off_val = b.const_index(off as i64);
        b.op("llvm.getelementptr")
            .operand(base_ptr)
            .operand(off_val)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "GEP for field place"))
    }

    /// GEPs `base_ptr` (pointing to `root_ty`) across struct `fields` by their layout byte offset.
    pub(super) fn gep_field_offset(
        &self,
        b: &mut Builder,
        at: NodeId,
        base_ptr: Value,
        root_ty: TypeId,
        fields: &[IdentifierId],
    ) -> Result<Value, String> {
        if fields.is_empty() {
            return Ok(base_ptr);
        }
        let steps: SmallVec<[crate::comptime::value::KeyPathStep; 4]> =
            fields.iter().map(|&f| crate::comptime::value::KeyPathStep::Field(f)).collect();
        let off = self.sizer_self()
            .keypath_byte_offset(root_ty, &steps)
            .map_err(|_| self.not_yet(at, "field offset for memory place"))?;
        self.gep_byte_offset(b, at, base_ptr, off)
    }

    /// Computes the exact `!llvm.ptr` address of a memory `Place` (local `Slot::Ptr`, pointer parameter `!llvm.ptr`,
    /// `Root::Expr` projection/deref, or field projection via `Sizer::keypath_byte_offset` + `llvm.getelementptr`) with zero copying.
    pub(super) fn place_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        p: &Place,
    ) -> Result<Value, String> {
        let base_ptr = match p.root {
            Root::Local(l) => match self.slots[l.0 as usize] {
                Slot::Ptr(ptr, _) => ptr,
                Slot::Value(v) => {
                    let root_ty = self.concrete(p.ty);
                    let root_ir = self.ir(lw, at, root_ty)?.ok_or_else(|| self.not_yet(at, "zero-sized local address"))?;
                    let slot = self.alloc_local_ptr(b, root_ir)?;
                    b.op("llvm.store").operand(v).operand(slot).build();
                    slot
                }
                _ => return Err(self.not_yet(at, "a local passed by pointer with no address slot")),
            },
            Root::Param(i) => {
                let p_val = self
                    .params
                    .get(i as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| self.not_yet(at, "a parameter of no value"))?;
                if self.param_by_ptr(i) {
                    p_val
                } else {
                    let root_ty = self.concrete(p.ty);
                    let root_ir = self.ir(lw, at, root_ty)?.ok_or_else(|| self.not_yet(at, "zero-sized parameter address"))?;
                    let slot = self.alloc_local_ptr(b, root_ir)?;
                    b.op("llvm.store").operand(p_val).operand(slot).build();
                    slot
                }
            }
            Root::Global(g) => self.global_addr(lw, b, at, g)?,
            Root::Expr(e) => self.expr_ptr(lw, b, source, e)?,
        };
        if p.fields.is_empty() {
            return Ok(base_ptr);
        }
        let root_ty = self.concrete(p.ty);
        let fields: SmallVec<[IdentifierId; 4]> = self.core.fields(p.fields).into();
        self.gep_field_offset(b, at, base_ptr, root_ty, &fields)
    }

    /// True if `p` is backed by a `!llvm.ptr` (`inout`/`out` param, `Root::Expr`, or `Slot::Ptr` local).
    #[inline]
    fn place_is_ptr(&self, p: &Place) -> bool {
        match p.root {
            Root::Param(i) => self.param_by_ptr(i),
            Root::Global(_) | Root::Expr(_) => true,
            Root::Local(l) => matches!(self.slots[l.0 as usize], Slot::Ptr(..)),
        }
    }

    /// Ensures the `@static` / `@threadLocal` global `gref` is registered in `lw` and emits
    /// `llvm.mlir.addressof @sym : !llvm.ptr`.
    #[inline(never)]
    pub(super) fn global_addr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        gref: crate::desugar::core::GlobalRef,
    ) -> Result<Value, String> {
        let sym = if let Some(existing) = lw.static_globals.get(&gref) {
            existing.clone()
        } else {
            let (ty, init, thread_local, base_name) = match gref {
                crate::desugar::core::GlobalRef::Entity(e) => {
                    let Some(Header::Variable(vh)) = self.s.entities.header(e) else {
                        return Err(self.not_yet(at, "unresolved `@static` global"));
                    };
                    let name = self
                        .s
                        .entities
                        .get(e)
                        .name
                        .map_or_else(|| "global".to_owned(), |id| self.s.stores.identifiers().get(id).to_owned());
                    (vh.ty, vh.init.clone(), vh.thread_local, name)
                }
                crate::desugar::core::GlobalRef::Local { file, node } => {
                    use dark_lang_common::index::Index;
                    let Some(sl) = self
                        .s
                        .instance_sides
                        .get(&self.me)
                        .and_then(|sd| sd.static_local(node))
                        .or_else(|| self.s.sides.get(&file).and_then(|sd| sd.static_local(node)))
                    else {
                        return Err(self.not_yet(at, "unresolved local `@static`"));
                    };
                    let name = format!("local_{}", node.index());
                    (sl.ty, sl.init.clone(), sl.thread_local, name)
                }
            };
            let cty = self.concrete(ty);
            let (size, align) = if let Some(ir_ty) = self.ir(lw, at, cty)? {
                let ctx = self.s.vm.context();
                if let Some(layout) = dark_lang_dil::parser::ir::layout::layout_for(self.s.rules, ctx, ir_ty.ir()) {
                    (layout.size.max(1) as usize, layout.align.max(1) as u32)
                } else {
                    (1, 1)
                }
            } else {
                (1, 1)
            };
            let mut bytes = vec![0u8; size];
            let mut relocs = Vec::new();
            if let Some(v) = &init {
                self.serialize_ct_into_bytes(lw, at, &mut bytes, &mut relocs, 0, cty, v)?;
            }
            let file = match gref {
                crate::desugar::core::GlobalRef::Entity(e) => self.s.entities.get(e).file,
                crate::desugar::core::GlobalRef::Local { file, .. } => file,
            };
            let name = lw.add_static_global(gref, &base_name, bytes, align, relocs, thread_local);
            if self.s.sources.package_named("std") == Some(self.s.sources.get(file).package) {
                lw.runtime_globals.insert(name.clone());
            }
            name
        };
        let ptr_ty = b.ptr();
        b.op("llvm.mlir.addressof")
            .attr("global_name", Attr::sym(&sym))
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "global addressof"))
    }

    /// Writes `v` to the place: direct in-place `llvm.store` (with field GEP) for pointer-backed places,
    /// or `replace_field` + store for scalar/small non-address-taken locals.
    fn write(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, p: &Place, v: Value) -> Result<(), String> {
        if self.place_is_ptr(p) {
            let target_ptr = self.place_ptr(lw, b, source, at, p)?;
            b.op("llvm.store").operand(v).operand(target_ptr).build();
            return Ok(());
        }
        let Root::Local(l) = p.root else {
            return Err(self.not_yet(at, "writing to a non-local, non-pointer place"));
        };
        let root_ty = self.concrete(p.ty);
        let value = if p.fields.is_empty() {
            v
        } else {
            let base = self.read(b, l).ok_or_else(|| self.not_yet(at, "a field of a value of no run-time value"))?;
            let fields = self.core.fields(p.fields);
            self.replace_field(lw, b, at, base, root_ty, fields, v)?
        };
        match self.slots[l.0 as usize] {
            Slot::Mem(m) => b.store(value, m, &[]),
            Slot::Ptr(ptr, _) => {
                b.op("llvm.store").operand(value).operand(ptr).build();
            }
            _ => self.slots[l.0 as usize] = Slot::Value(value),
        }
        Ok(())
    }

    /// `base` (a struct or union of type `ty`) with the field at `path` replaced by `v`.
    #[allow(clippy::too_many_arguments)]
    fn replace_field(&mut self, lw: &mut Lowerer, b: &mut Builder, at: NodeId, base: Value, ty: TypeId, path: &[IdentifierId], v: Value) -> Result<Value, String> {
        let Some((&name, rest)) = path.split_first() else { return Ok(v) };
        if let Type::Nominal { entity, args } = self.s.types.get(ty).clone()
            && self.s.entities.get(entity).kind == EntityKind::Union
            && let Some(Header::Record(h)) = self.s.entities.header(entity)
        {
            let f = h.fields.iter().find(|f| f.name == name).ok_or_else(|| self.not_yet(at, "a field the union doesn't have"))?;
            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
            let union_ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "union of no IR type"))?;
            let ptr_ty = b.ptr();
            let one = b.const_int(b.i64(), 1);
            let slot = b
                .op("llvm.alloca")
                .operand(one)
                .attr("elem_type", Attr::ty(union_ir))
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "union alloca"))?;
            b.op("llvm.store").operand(base).operand(slot).build();
            let inner = if rest.is_empty() {
                v
            } else {
                let field_ir = self.ir(lw, at, fty)?.ok_or_else(|| self.not_yet(at, "union field of no IR type"))?;
                let sub = b
                    .op("llvm.load")
                    .operand(slot)
                    .result(field_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "union field load"))?;
                self.replace_field(lw, b, at, sub, fty, rest, v)?
            };
            b.op("llvm.store").operand(inner).operand(slot).build();
            return b
                .op("llvm.load")
                .operand(slot)
                .result(union_ir)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "union reload"));
        }
        let (entity, h, args) = self.record(ty).ok_or_else(|| self.not_yet(at, "a field of a value that is no struct"))?;
        let f = h.fields.iter().find(|f| f.name == name).ok_or_else(|| self.not_yet(at, "a field the struct doesn't have"))?;
        let fty = crate::types::subst::subst(self.s, f.ty, entity, args);
        if self.transparent(h) {
            return self.replace_field(lw, b, at, base, fty, rest, v);
        }
        let text = self.s.stores.identifiers().get(name);
        let inner = if rest.is_empty() {
            v
        } else {
            let sub = b.struct_extract(base, text);
            self.replace_field(lw, b, at, sub, fty, rest, v)?
        };
        let _ = lw;
        Ok(b.struct_insert(inner, base, text))
    }

    // MARK: KeyPaths

    fn lower_keypath_offset(&self, b: &mut Builder, at: NodeId, kp: &crate::comptime::value::CtKeyPath) -> Result<Option<Value>, String> {
        use crate::comptime::value::CtKeyPath;
        use crate::types::layout::{KeyPathOffsetErr, Sizer};
        match kp {
            CtKeyPath::Field { root, steps, .. } => {
                let root = self.concrete(*root);
                let sizer = Sizer::eager(self.s, self.stages);
                let off = match sizer.keypath_byte_offset(root, steps) {
                    Ok(off) => off,
                    Err(KeyPathOffsetErr::Packed { field, .. }) => {
                        let fname = self.s.stores.identifiers().get(field);
                        return Err(self.not_yet(at, &format!("a runtime KeyPath into `@repr(packed)` field `{fname}`")));
                    }
                    Err(_) => return Err(self.not_yet(at, "computing key path byte offset")),
                };
                Ok(Some(b.const_int(b.index(), i128::from(off))))
            }
            CtKeyPath::Case { index, .. } => Ok(Some(b.const_int(b.index(), i128::from(*index)))),
            CtKeyPath::Member { .. } => Ok(None),
        }
    }

    fn lower_keypath_info(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        ty: TypeId,
        kp: &crate::comptime::value::CtKeyPath,
    ) -> Result<Option<Value>, String> {
        use crate::comptime::value::CtKeyPath;
        let concrete_kp = match kp {
            CtKeyPath::Field { root, value, steps } => CtKeyPath::Field {
                root: self.concrete(*root),
                value: self.concrete(*value),
                steps: steps.clone(),
            },
            other => other.clone(),
        };
        let mut ti_err: Option<String> = None;
        let built = crate::lower::typeinfo::build_keypath_member_ct(self.s, self.stages, &concrete_kp, |child_ty| {
            match self.type_info_const(lw, at, child_ty) {
                Ok(ptr) => Ok(CtValue::Ptr(ptr)),
                Err(e) => {
                    ti_err = Some(e);
                    Ok(CtValue::Ptr(crate::comptime::value::CtPtr::Null))
                }
            }
        });
        if let Some(e) = ti_err {
            return Err(e);
        }
        let member_ct = match built {
            Ok(Some(v)) => v,
            Ok(None) => return Err(self.not_yet(at, "key path reflection metadata")),
            Err(crate::types::layout::SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => return Err(self.not_yet(at, "key path reflection metadata")),
        };
        self.constant(lw, b, at, ty, &member_ct)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_keypath_get(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        val_ty: TypeId,
        base: CoreId,
        kp: CoreId,
    ) -> Result<Option<Value>, String> {
        let base_ty = self.concrete(self.core.node(base).ty);
        let kp_val = self.lower(lw, b, source, kp)?.ok_or_else(|| self.not_yet(at, "a KeyPath of no run-time value"))?;
        let Some(val_ir) = self.ir(lw, at, val_ty)? else {
            let _ = self.lower(lw, b, source, base)?;
            return Ok(None);
        };
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        let slot = if self.can_expr_ptr(base) {
            self.expr_ptr(lw, b, source, base)?
        } else {
            let base_val = self.lower(lw, b, source, base)?.ok_or_else(|| self.not_yet(at, "indexing a zero-sized value by KeyPath"))?;
            let base_ir = self.ir(lw, at, base_ty)?.ok_or_else(|| self.not_yet(at, "a KeyPath base of no run-time value"))?;
            let s = self.scratch.get(&base_ir).copied().ok_or_else(|| self.not_yet(at, "missing KeyPath scratch slot"))?;
            b.op("llvm.store").operand(base_val).operand(s).build();
            s
        };
        let field_ptr = b
            .op("llvm.getelementptr")
            .operand(slot)
            .operand(kp_val)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "KeyPath GEP"))?;
        let loaded = b
            .op("llvm.load")
            .operand(field_ptr)
            .result(val_ir)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "KeyPath load"))?;
        Ok(Some(loaded))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_keypath_set(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        place: &Place,
        kp: CoreId,
        value: CoreId,
    ) -> Result<(), String> {
        let kp_val = self.lower(lw, b, source, kp)?.ok_or_else(|| self.not_yet(at, "a KeyPath of no run-time value"))?;
        let Some(new_val) = self.lower(lw, b, source, value)? else {
            return Ok(());
        };
        // Fast zero-copy path for pointer-backed places (`inout`/`out` params, `Slot::Ptr` locals, `Root::Expr`).
        if self.place_is_ptr(place) {
            let base_ptr = self.place_ptr(lw, b, source, at, place)?;
            let ptr_ty = b.ptr();
            let i8_ty = b.i8();
            let field_ptr = b
                .op("llvm.getelementptr")
                .operand(base_ptr)
                .operand(kp_val)
                .result(ptr_ty)
                .attr("elem_type", Attr::ty(i8_ty))
                .attr("inbounds", Attr::unit())
                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "KeyPath GEP"))?;
            b.op("llvm.store").operand(new_val).operand(field_ptr).build();
            return Ok(());
        }
        // Read current target struct value from `place` (walking any prefix `place.fields`)
        let Root::Local(l) = place.root else {
            return Err(self.not_yet(at, "assigning through a KeyPath on a non-local, non-pointer place"));
        };
        let mut cur_ty = self.concrete(place.ty);
        let mut cur_val = self
            .read(b, l)
            .ok_or_else(|| self.not_yet(at, "assigning through a KeyPath on a zero-sized value"))?;
        let fields: SmallVec<[IdentifierId; 4]> = self.core.fields(place.fields).into();
        for &fname in &fields {
            let (entity, h, args) = self.record(cur_ty).ok_or_else(|| self.not_yet(at, "a field of a non-struct"))?;
            let f = h.fields.iter().find(|f| f.name == fname).ok_or_else(|| self.not_yet(at, "missing struct field"))?;
            let fty = crate::types::subst::subst(self.s, f.ty, entity, args);
            if !self.transparent(h) {
                let text = self.s.stores.identifiers().get(fname);
                cur_val = b.struct_extract(cur_val, text);
            }
            cur_ty = fty;
        }
        let target_ir = self.ir(lw, at, cur_ty)?.ok_or_else(|| self.not_yet(at, "a KeyPath target of no run-time value"))?;
        let slot = self.scratch.get(&target_ir).copied().ok_or_else(|| self.not_yet(at, "missing KeyPath scratch slot"))?;
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        b.op("llvm.store").operand(cur_val).operand(slot).build();
        let field_ptr = b
            .op("llvm.getelementptr")
            .operand(slot)
            .operand(kp_val)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "KeyPath GEP"))?;
        b.op("llvm.store").operand(new_val).operand(field_ptr).build();
        let updated = b
            .op("llvm.load")
            .operand(slot)
            .result(target_ir)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "KeyPath reload"))?;
        self.write(lw, b, source, at, place, updated)
    }

    /// Writes `val` into `self.slots[local]` (handling `Slot::None` -> `Value`, `Slot::Mem`, and `Slot::Ptr`).
    pub(super) fn store_local_slot(&mut self, b: &mut Builder, local: LocalId, val: Value) {
        match self.slots[local.0 as usize] {
            Slot::Mem(slot) => {
                b.op("memref.store").operand(val).operand(slot).build();
            }
            Slot::Ptr(ptr, _) => {
                b.op("llvm.store").operand(val).operand(ptr).build();
            }
            Slot::None | Slot::Value(_) => {
                self.slots[local.0 as usize] = Slot::Value(val);
            }
        }
    }

    /// Lowers `Kind::CallClosure`: direct `func.call` to a thin sibling [`ClosureBody`] (no env struct).
    #[allow(clippy::too_many_arguments)]
    fn lower_call_closure(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        closure: u32,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        let cl = &self.core.closures[closure as usize];
        let default_sym = format!("{}$cl{closure}", self.sym_name);
        let cl_sym = if let Some(key) = &cl.outline_key {
            lw.outlined_helpers
                .entry(key.clone())
                .or_insert_with(|| default_sym.clone())
                .clone()
        } else {
            default_sym
        };
        let mut operands: SmallVec<[Value; 8]> = SmallVec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let mode = cl.param_modes.get(i).copied().unwrap_or(crate::types::header::Mode::Default);
            let pty = self.concrete(cl.params[i]);
            let by_ptr = matches!(mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                || self.type_pass_by_ptr(pty);
            match a {
                Arg::Place(p) => {
                    if let Some(ir_ty) = self.ir(lw, at, pty)? {
                        let ptr = self.place_ptr(lw, b, source, at, p)?;
                        if by_ptr {
                            operands.push(ptr);
                        } else {
                            let loaded = b.op("llvm.load").operand(ptr).result(ir_ty).build();
                            if let Some(&v) = loaded.first() {
                                operands.push(v);
                            }
                        }
                    }
                }
                Arg::Value(v) => {
                    let readonly = matches!(
                        mode,
                        crate::types::header::Mode::Default | crate::types::header::Mode::In
                    );
                    if by_ptr
                        && readonly
                        && let Kind::Const(cv) = &self.core.node(*v).kind
                        && let Some(ptr) = self.const_aggregate_ptr(lw, b, at, pty, cv)?
                    {
                        operands.push(ptr);
                    } else if let Some(val) = self.lower(lw, b, source, *v)? {
                        if by_ptr {
                            let ir_ty = self.ir(lw, at, pty)?.expect("sized by-ptr arg");
                            let one = b.const_int(b.i64(), 1);
                            let ptr_ty = b.ptr();
                            let slot = b
                                .op("llvm.alloca")
                                .operand(one)
                                .attr("elem_type", Attr::ty(ir_ty))
                                .result(ptr_ty)
                                .build()[0];
                            b.op("llvm.store").operand(val).operand(slot).build();
                            operands.push(slot);
                        } else {
                            operands.push(val);
                        }
                    }
                }
                Arg::Type(_)
                | Arg::KnownType(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => {}
            }
        }
        let res_ty = self.concrete(ty);
        let ret_ir = self.ir(lw, at, res_ty)?;
        let mut call = b.op("func.call").attr("callee", Attr::sym(&cl_sym));
        for op in operands {
            call = call.operand(op);
        }
        if let Some(rty) = ret_ir {
            call = call.result(rty);
        }
        let res = call.build();
        Ok(res.iter().next().copied())
    }

    /// Lowers `Kind::OutlinedLoop`: packs per-iteration field byte offsets and constant pointers
    /// into a single deduplicated `.rodata` table and emits one runtime loop in exact declaration order.
    fn lower_outlined_loop(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ol: &crate::desugar::core::OutlinedLoop,
    ) -> Result<(), String> {
        use crate::desugar::core::{CoreRange, OutlinedCol, OutlinedReturn, OutlinedRoot};
        use dark_lang_dil::parser::ir::layout::layout_for;
        use dark_lang_dil::vm::memory::put_uint;

        let len = ol.len as usize;
        let num_groups = ol.closures.len();
        let has_group = num_groups > 1;
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        let i64_ty = b.i64();
        let i1_ty = b.i1();
        let little = self.s.build.target.is_little_endian();

        // Resolve symbol names for all helper groups (honoring cross-monomorphization deduplication).
        let mut cl_syms: SmallVec<[String; 8]> = SmallVec::with_capacity(num_groups);
        for &cl_idx in &ol.closures {
            let cl = &self.core.closures[cl_idx as usize];
            let default_sym = format!("{}$cl{cl_idx}", self.sym_name);
            let sym = if let Some(key) = &cl.outline_key {
                lw.outlined_helpers
                    .entry(key.clone())
                    .or_insert_with(|| default_sym.clone())
                    .clone()
            } else {
                default_sym
            };
            cl_syms.push(sym);
        }

        // Assign word slots in each `.rodata` table row for varying columns (`FieldOffset` and `ConstNodes`).
        let mut word_count = usize::from(has_group);
        let mut col_word: SmallVec<[Option<usize>; 8]> = SmallVec::with_capacity(ol.cols.len());
        for col in &ol.cols {
            match col {
                OutlinedCol::Invariant(_) => col_word.push(None),
                OutlinedCol::FieldOffset { .. } | OutlinedCol::ConstNodes(_) => {
                    col_word.push(Some(word_count));
                    word_count += 1;
                }
            }
        }
        let row_bytes = word_count * 8;

        // Try serializing the entire `.rodata` table (skip in comptime VM mode `lw.reuse`).
        let mut table_bytes = if !lw.reuse && row_bytes > 0 {
            Some(vec![0u8; len * row_bytes])
        } else {
            None
        };
        let mut table_relocs: Vec<(u32, String, i64)> = Vec::new();
        if let Some(ref mut bytes) = table_bytes {
            if has_group {
                for (j, &g) in ol.row_groups.iter().enumerate() {
                    let off = j * row_bytes;
                    put_uint(&mut bytes[off..off + 8], u128::from(g), little);
                }
            }
            'pack: for (ci, col) in ol.cols.iter().enumerate() {
                let Some(w) = col_word[ci] else { continue };
                match col {
                    OutlinedCol::Invariant(_) => {}
                    OutlinedCol::FieldOffset { root_ty, fields, .. } => {
                        let concrete_root = self.concrete(*root_ty);
                        for (j, &fname) in fields.iter().enumerate() {
                            let step = [crate::comptime::value::KeyPathStep::Field(fname)];
                            let Ok(foff) = self.sizer_self().keypath_byte_offset(concrete_root, &step)
                            else {
                                table_bytes = None;
                                break 'pack;
                            };
                            let off = j * row_bytes + w * 8;
                            put_uint(&mut bytes[off..off + 8], u128::from(foff), little);
                        }
                    }
                    OutlinedCol::ConstNodes(cids) => {
                        for (j, &cid) in cids.iter().enumerate() {
                            let cty = self.concrete(self.core.node(cid).ty);
                            let Some(ir_ty) = self.ir(lw, at, cty)? else { continue };
                            let Some(layout) = layout_for(self.s.rules, self.s.vm.context(), ir_ty.ir()) else {
                                table_bytes = None;
                                break 'pack;
                            };
                            let size = layout.size as usize;
                            if size == 0 {
                                continue;
                            }
                            let ct_val = match &self.core.node(cid).kind {
                                Kind::Bytes(raw) => crate::comptime::value::CtValue::Bytes(raw.clone()),
                                Kind::Const(v) => v.clone(),
                                _ => {
                                    table_bytes = None;
                                    break 'pack;
                                }
                            };
                            let mut cbytes = vec![0u8; size];
                            let mut crelocs = Vec::new();
                            if self
                                .serialize_ct_into_bytes(lw, at, &mut cbytes, &mut crelocs, 0, cty, &ct_val)
                                .is_err()
                            {
                                table_bytes = None;
                                break 'pack;
                            }
                            let calign = layout.align.clamp(1, 16384) as u32;
                            let sym = lw.intern_const_global(cbytes, calign, crelocs);
                            table_relocs.push(((j * row_bytes + w * 8) as u32, sym, 0));
                        }
                    }
                }
            }
        }

        // Fallback for comptime VM (`lw.reuse`) or unserializable constants: unroll direct calls.
        let Some(bytes) = table_bytes else {
            return self.lower_outlined_loop_unrolled_fallback(lw, b, source, at, ol, &cl_syms);
        };

        let table_sym = lw.intern_const_global(bytes, 8, table_relocs);
        let table_ptr = b
            .op("llvm.mlir.addressof")
            .attr("global_name", Attr::sym(&table_sym))
            .result(ptr_ty)
            .build()[0];

        // Precompute loop-invariant arguments and base struct pointers ONCE before the loop.
        enum PreCol {
            InvVal(Option<Value>),
            InvPtr(Option<Value>),
            FieldBase(Value),
            ConstTable,
        }
        let mut pre_cols: SmallVec<[PreCol; 8]> = SmallVec::with_capacity(ol.cols.len());
        let first_cl = &self.core.closures[ol.closures[0] as usize];
        for (ci, col) in ol.cols.iter().enumerate() {
            match col {
                OutlinedCol::Invariant(Arg::Value(v)) => {
                    let pty = self.concrete(first_cl.params[ci]);
                    let by_ptr = self.type_pass_by_ptr(pty);
                    if by_ptr {
                        if self.ir(lw, at, pty)?.is_none() {
                            pre_cols.push(PreCol::InvPtr(None));
                        } else {
                            let ptr = self.lower_as_ptr(lw, b, source, at, *v)?;
                            pre_cols.push(PreCol::InvPtr(Some(ptr)));
                        }
                    } else {
                        pre_cols.push(PreCol::InvVal(self.lower(lw, b, source, *v)?));
                    }
                }
                OutlinedCol::Invariant(Arg::Place(p)) => {
                    let pty = self.concrete(first_cl.params[ci]);
                    if self.ir(lw, at, pty)?.is_some() {
                        let ptr = self.place_ptr(lw, b, source, at, p)?;
                        pre_cols.push(PreCol::InvPtr(Some(ptr)));
                    } else {
                        pre_cols.push(PreCol::InvPtr(None));
                    }
                }
                OutlinedCol::Invariant(_) => pre_cols.push(PreCol::InvVal(None)),
                OutlinedCol::FieldOffset { root, root_ty, is_deref, .. } => {
                    let base_ptr = if *is_deref {
                        match *root {
                            OutlinedRoot::Local(l) => self
                                .read(b, l)
                                .ok_or_else(|| self.not_yet(at, "deref local base pointer"))?,
                            OutlinedRoot::Param(p) => {
                                let pv = self
                                    .params
                                    .get(p as usize)
                                    .copied()
                                    .flatten()
                                    .ok_or_else(|| self.not_yet(at, "deref param base pointer"))?;
                                if self.param_by_ptr(p) {
                                    b.op("llvm.load").operand(pv).result(ptr_ty).build()[0]
                                } else {
                                    pv
                                }
                            }
                        }
                    } else {
                        let p = Place {
                            root: match *root {
                                OutlinedRoot::Local(l) => Root::Local(l),
                                OutlinedRoot::Param(p) => Root::Param(p),
                            },
                            fields: CoreRange::EMPTY,
                            ty: *root_ty,
                        };
                        self.place_ptr(lw, b, source, at, &p)?
                    };
                    pre_cols.push(PreCol::FieldBase(base_ptr));
                }
                OutlinedCol::ConstNodes(_) => pre_cols.push(PreCol::ConstTable),
            }
        }

        let ret_ptr = match ol.ret {
            OutlinedReturn::Valued { local, ty } => {
                let p = Place { root: Root::Local(local), fields: CoreRange::EMPTY, ty };
                Some(self.place_ptr(lw, b, source, at, &p)?)
            }
            OutlinedReturn::None | OutlinedReturn::Void => None,
        };

        // Emit counted loop `for idx in 0..len`.
        let zero = b.const_int(i64_ty, 0);
        let one = b.const_int(i64_ty, 1);
        let len_val = b.const_int(i64_ty, len as i64);
        let stride_val = b.const_int(i64_ty, row_bytes as i64);

        let hdr_bb = b.block(&[i64_ty]);
        let body_bb = b.block(&[]);
        let exit_bb = b.block(&[]);
        let has_early_ret = !matches!(ol.ret, OutlinedReturn::None);
        let after_call_bb = if has_group {
            Some(if has_early_ret { b.block(&[i1_ty]) } else { b.block(&[]) })
        } else {
            None
        };

        b.br(hdr_bb, &[zero]);

        // Header: `idx < len`
        b.at(hdr_bb);
        let idx = b.block_arg(hdr_bb, 0);
        let cmp = b.cmpi(IntPredicate::Slt, idx, len_val);
        b.cond_br(cmp, (body_bb, &[]), (exit_bb, &[]));

        // Body: compute `row_ptr = table_ptr + idx * row_bytes`, load offsets & const ptrs.
        b.at(body_bb);
        let row_off = b.op("arith.muli").operand(idx).operand(stride_val).result(i64_ty).build()[0];
        let row_ptr = b
            .op("llvm.getelementptr")
            .operand(table_ptr)
            .operand(row_off)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()[0];

        let load_word_ptr = |b: &mut Builder, w: usize| -> Value {
            if w == 0 {
                row_ptr
            } else {
                b.op("llvm.getelementptr")
                    .operand(row_ptr)
                    .result(ptr_ty)
                    .attr("elem_type", Attr::ty(i8_ty))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(((w * 8) as i64).into())]))
                    .build()[0]
            }
        };

        // Preload dynamic field pointers and constant pointers for this row.
        let mut row_ptrs: SmallVec<[Option<Value>; 8]> = SmallVec::with_capacity(ol.cols.len());
        for (ci, col) in ol.cols.iter().enumerate() {
            match col {
                OutlinedCol::Invariant(_) => row_ptrs.push(None),
                OutlinedCol::FieldOffset { .. } => {
                    let w = col_word[ci].unwrap();
                    let wp = load_word_ptr(b, w);
                    let foff = b.op("llvm.load").operand(wp).result(i64_ty).build()[0];
                    let PreCol::FieldBase(base_ptr) = pre_cols[ci] else { unreachable!() };
                    let fptr = b
                        .op("llvm.getelementptr")
                        .operand(base_ptr)
                        .operand(foff)
                        .result(ptr_ty)
                        .attr("elem_type", Attr::ty(i8_ty))
                        .attr("inbounds", Attr::unit())
                        .attr(
                            "rawConstantIndices",
                            Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]),
                        )
                        .build()[0];
                    row_ptrs.push(Some(fptr));
                }
                OutlinedCol::ConstNodes(_) => {
                    let w = col_word[ci].unwrap();
                    let wp = load_word_ptr(b, w);
                    let cptr = b.op("llvm.load").operand(wp).result(ptr_ty).build()[0];
                    row_ptrs.push(Some(cptr));
                }
            }
        }

        // Helper closure to emit a direct `func.call` to group `g` in the current block.
        let emit_group_call = |fx: &mut Self,
                               lw: &mut Lowerer,
                               b: &mut Builder,
                               g: usize|
         -> Result<Option<Value>, String> {
            let cl_idx = ol.closures[g];
            let cl = &fx.core.closures[cl_idx as usize];
            let mut ops: SmallVec<[Value; 8]> = SmallVec::with_capacity(ol.cols.len() + 1);
            for (ci, col) in ol.cols.iter().enumerate() {
                let pty = fx.concrete(cl.params[ci]);
                let mode = cl
                    .param_modes
                    .get(ci)
                    .copied()
                    .unwrap_or(crate::types::header::Mode::Default);
                let by_ptr = matches!(
                    mode,
                    crate::types::header::Mode::Inout | crate::types::header::Mode::Out
                ) || fx.type_pass_by_ptr(pty);
                let Some(ir_ty) = fx.ir(lw, at, pty)? else { continue };
                match col {
                    OutlinedCol::Invariant(_) => match pre_cols[ci] {
                        PreCol::InvPtr(Some(p)) => {
                            if by_ptr {
                                ops.push(p);
                            } else {
                                ops.push(b.op("llvm.load").operand(p).result(ir_ty).build()[0]);
                            }
                        }
                        PreCol::InvVal(Some(v)) => ops.push(v),
                        _ => {}
                    },
                    OutlinedCol::FieldOffset { .. } | OutlinedCol::ConstNodes(_) => {
                        let p = row_ptrs[ci].unwrap();
                        if by_ptr {
                            ops.push(p);
                        } else {
                            ops.push(b.op("llvm.load").operand(p).result(ir_ty).build()[0]);
                        }
                    }
                }
            }
            if let Some(rp) = ret_ptr {
                ops.push(rp);
            }
            let mut call = b.op("func.call").attr("callee", Attr::sym(&cl_syms[g]));
            for op in ops {
                call = call.operand(op);
            }
            if has_early_ret {
                call = call.result(i1_ty);
            }
            Ok(call.build().iter().next().copied())
        };

        let early_ret_val = if !has_group {
            emit_group_call(self, lw, b, 0)?
        } else {
            let gid = b.op("llvm.load").operand(row_ptr).result(i64_ty).build()[0];
            let join_bb = after_call_bb.unwrap();
            let mut call_bbs: SmallVec<[Block; 8]> = SmallVec::with_capacity(num_groups);
            for _ in 0..num_groups {
                call_bbs.push(b.block(&[]));
            }
            for g in 0..num_groups {
                if g + 1 == num_groups {
                    b.br(call_bbs[g], &[]);
                } else {
                    let g_const = b.const_int(i64_ty, g as i64);
                    let is_g = b.cmpi(IntPredicate::Eq, gid, g_const);
                    let next_check = b.block(&[]);
                    b.cond_br(is_g, (call_bbs[g], &[]), (next_check, &[]));
                    b.at(next_check);
                }
            }
            for (g, &cbb) in call_bbs.iter().enumerate() {
                b.at(cbb);
                let res = emit_group_call(self, lw, b, g)?;
                if let Some(rv) = res {
                    b.br(join_bb, &[rv]);
                } else {
                    b.br(join_bb, &[]);
                }
            }
            b.at(join_bb);
            if has_early_ret { Some(b.block_arg(join_bb, 0)) } else { None }
        };

        // Early return check + loop backedge.
        if let Some(er) = early_ret_val {
            let ret_bb = b.block(&[]);
            let cont_bb = b.block(&[]);
            b.cond_br(er, (ret_bb, &[]), (cont_bb, &[]));

            b.at(ret_bb);
            match ol.ret {
                OutlinedReturn::Void => {
                    b.ret(&[]);
                }
                OutlinedReturn::Valued { ty, .. } => {
                    let rp = ret_ptr.unwrap();
                    let rty = self.concrete(ty);
                    if self.returns_ptr() {
                        b.ret(&[rp]);
                    } else if let Some(rir) = self.ir(lw, at, rty)? {
                        let rv = b.op("llvm.load").operand(rp).result(rir).build()[0];
                        b.ret(&[rv]);
                    } else {
                        b.ret(&[]);
                    }
                }
                OutlinedReturn::None => unreachable!(),
            }

            b.at(cont_bb);
        }
        let next = b.op("arith.addi").operand(idx).operand(one).result(i64_ty).build()[0];
        b.br(hdr_bb, &[next]);

        b.at(exit_bb);
        Ok(())
    }

    /// Fallback unrolled lowering for `Kind::OutlinedLoop` in comptime VM mode (`lw.reuse`) or when
    /// a constant column cannot be serialized into static `.rodata` bytes.
    fn lower_outlined_loop_unrolled_fallback(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ol: &crate::desugar::core::OutlinedLoop,
        cl_syms: &[String],
    ) -> Result<(), String> {
        use crate::desugar::core::{CoreRange, OutlinedCol, OutlinedReturn, OutlinedRoot};
        let ret_ty = match ol.ret {
            OutlinedReturn::None => self.s.types.intern(Type::Unit),
            OutlinedReturn::Void | OutlinedReturn::Valued { .. } => self
                .s
                .well_known
                .default_bool
                .and_then(|wk| match self.s.entities.header(wk) {
                    Some(crate::types::header::Header::Constant(crate::comptime::value::CtValue::Type(t))) => Some(*t),
                    _ => None,
                })
                .unwrap_or_else(|| self.s.types.intern(Type::Unit)),
        };
        let ret_ptr = match ol.ret {
            OutlinedReturn::Valued { local, ty } => {
                let p = Place { root: Root::Local(local), fields: CoreRange::EMPTY, ty };
                Some(self.place_ptr(lw, b, source, at, &p)?)
            }
            OutlinedReturn::None | OutlinedReturn::Void => None,
        };
        let ptr_ty = b.ptr();
        for j in 0..ol.len as usize {
            let g = if ol.row_groups.is_empty() { 0 } else { ol.row_groups[j] as usize };
            let cl_idx = ol.closures[g];
            let cl = &self.core.closures[cl_idx as usize];
            let cl_sym = &cl_syms[g];
            let mut operands: SmallVec<[Value; 8]> = SmallVec::with_capacity(ol.cols.len() + 1);
            for (ci, col) in ol.cols.iter().enumerate() {
                let pty = self.concrete(cl.params[ci]);
                let mode = cl
                    .param_modes
                    .get(ci)
                    .copied()
                    .unwrap_or(crate::types::header::Mode::Default);
                let by_ptr = matches!(
                    mode,
                    crate::types::header::Mode::Inout | crate::types::header::Mode::Out
                ) || self.type_pass_by_ptr(pty);
                let Some(ir_ty) = self.ir(lw, at, pty)? else { continue };
                match col {
                    OutlinedCol::Invariant(Arg::Value(v)) => {
                        if by_ptr {
                            operands.push(self.lower_as_ptr(lw, b, source, at, *v)?);
                        } else if let Some(val) = self.lower(lw, b, source, *v)? {
                            operands.push(val);
                        }
                    }
                    OutlinedCol::Invariant(Arg::Place(p)) => {
                        let ptr = self.place_ptr(lw, b, source, at, p)?;
                        if by_ptr {
                            operands.push(ptr);
                        } else {
                            operands.push(b.op("llvm.load").operand(ptr).result(ir_ty).build()[0]);
                        }
                    }
                    OutlinedCol::Invariant(_) => {}
                    OutlinedCol::FieldOffset { root, root_ty, is_deref, fields, .. } => {
                        let base_ptr = if *is_deref {
                            match *root {
                                OutlinedRoot::Local(l) => self
                                    .read(b, l)
                                    .ok_or_else(|| self.not_yet(at, "deref local base pointer"))?,
                                OutlinedRoot::Param(p) => {
                                    let pv = self
                                        .params
                                        .get(p as usize)
                                        .copied()
                                        .flatten()
                                        .ok_or_else(|| self.not_yet(at, "deref param base pointer"))?;
                                    if self.param_by_ptr(p) {
                                        b.op("llvm.load").operand(pv).result(ptr_ty).build()[0]
                                    } else {
                                        pv
                                    }
                                }
                            }
                        } else {
                            let p = Place {
                                root: match *root {
                                    OutlinedRoot::Local(l) => Root::Local(l),
                                    OutlinedRoot::Param(p) => Root::Param(p),
                                },
                                fields: CoreRange::EMPTY,
                                ty: *root_ty,
                            };
                            self.place_ptr(lw, b, source, at, &p)?
                        };
                        // a field of a bit-packed record has no address: read it out of the whole record, and give a closure that takes it by
                        // pointer a copy (it cannot write it back: `inout` of a packed field stays unsupported)
                        let root_concrete = self.concrete(*root_ty);
                        if let Some((_, h, _)) = self.record(root_concrete)
                            && h.repr.contains(&self.s.common.packed)
                        {
                            if matches!(mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out) {
                                return Err(self.not_yet(at, "a write to a field of a packed record in a `#for`"));
                            }
                            let record_ir = self
                                .ir(lw, at, root_concrete)?
                                .ok_or_else(|| self.not_yet(at, "a packed record of no run-time value"))?;
                            let whole = b.op("llvm.load").operand(base_ptr).result(record_ir).build()[0];
                            let value = b.struct_extract(whole, self.s.stores.identifiers().get(fields[j]));
                            if by_ptr {
                                let one = b.const_int(b.i64(), 1);
                                let slot = b
                                    .op("llvm.alloca")
                                    .operand(one)
                                    .attr("elem_type", Attr::ty(ir_ty))
                                    .result(ptr_ty)
                                    .build()[0];
                                b.op("llvm.store").operand(value).operand(slot).build();
                                operands.push(slot);
                            } else {
                                operands.push(value);
                            }
                            continue;
                        }
                        let fptr = self.gep_field_offset(b, at, base_ptr, root_concrete, &[fields[j]])?;
                        if by_ptr {
                            operands.push(fptr);
                        } else {
                            operands.push(b.op("llvm.load").operand(fptr).result(ir_ty).build()[0]);
                        }
                    }
                    OutlinedCol::ConstNodes(cids) => {
                        if let Some(val) = self.lower(lw, b, source, cids[j])? {
                            if by_ptr {
                                let one = b.const_int(b.i64(), 1);
                                let slot = b
                                    .op("llvm.alloca")
                                    .operand(one)
                                    .attr("elem_type", Attr::ty(ir_ty))
                                    .result(ptr_ty)
                                    .build()[0];
                                b.op("llvm.store").operand(val).operand(slot).build();
                                operands.push(slot);
                            } else {
                                operands.push(val);
                            }
                        }
                    }
                }
            }
            if let Some(rp) = ret_ptr {
                operands.push(rp);
            }
            let res_ir = self.ir(lw, at, self.concrete(ret_ty))?;
            let mut call = b.op("func.call").attr("callee", Attr::sym(cl_sym.as_str()));
            for op in operands {
                call = call.operand(op);
            }
            if let Some(r) = res_ir {
                call = call.result(r);
            }
            let built = call.build();
            if let Some(er) = built.iter().next().copied()
                && !matches!(ol.ret, OutlinedReturn::None)
            {
                let ret_bb = b.block(&[]);
                let next_bb = b.block(&[]);
                b.cond_br(er, (ret_bb, &[]), (next_bb, &[]));
                b.at(ret_bb);
                match ol.ret {
                    OutlinedReturn::Void => b.ret(&[]),
                    OutlinedReturn::Valued { ty, .. } => {
                        let rp = ret_ptr.unwrap();
                        let rty = self.concrete(ty);
                        if self.returns_ptr() {
                            b.ret(&[rp]);
                        } else if let Some(rir) = self.ir(lw, at, rty)? {
                            let rv = b.op("llvm.load").operand(rp).result(rir).build()[0];
                            b.ret(&[rv]);
                        } else {
                            b.ret(&[]);
                        }
                    }
                    OutlinedReturn::None => unreachable!(),
                }
                b.at(next_bb);
            }
        }
        Ok(())
    }

    /// Lowers `Kind::MakeClosure`: packs captured env values/pointers into a stack env slot (or null when
    /// capturing nothing) and returns `{ cast(func.constant @cl_sym), env_ptr }`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_make_closure(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        closure_idx: u32,
        captures: &[Arg],
    ) -> Result<Option<Value>, String> {
        let concrete_ty = self.concrete(ty);
        if matches!(self.s.types.get(concrete_ty), Type::SomeFn { .. }) {
            // Concrete value closure (`-> some fn(...)`): pack captures directly into an inline struct value
            // (0 bytes / `None` when captureless) — zero heap allocations, zero stack-pointer escape!
            if captures.is_empty() {
                return Ok(None);
            }
            let mut env_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(captures.len());
            let mut env_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(captures.len());
            for a in captures {
                match a {
                    Arg::Place(p) => {
                        let pval = self.place_ptr(lw, b, source, at, p)?;
                        env_tys.push(pval.ty());
                        env_vals.push(pval);
                    }
                    Arg::Value(cid) => {
                        if let Some(v) = self.lower(lw, b, source, *cid)? {
                            env_tys.push(v.ty());
                            env_vals.push(v);
                        }
                    }
                    Arg::Type(_) | Arg::KnownType(_)
                    | Arg::Const { .. }
                    | Arg::DefaultConst(_)
                    | Arg::ModeBind { .. }
                    | Arg::ModeForward { .. } => {}
                }
            }
            if env_vals.is_empty() {
                return Ok(None);
            }
            let env_struct_ty = self.tuple_ir_type(&env_tys);
            return Ok(Some(b.struct_make(env_struct_ty, &env_vals)));
        }

        let cl = &self.core.closures[closure_idx as usize];
        let cl_sym = format!("{}$cl{closure_idx}", self.sym_name);
        let ptr_ty = b.ptr();
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + cl.params.len());
        fn_inputs.push(ptr_ty);
        for (pi, &pty) in cl.params.iter().enumerate() {
            let cty = self.concrete(pty);
            let mode = cl.param_modes.get(pi).copied().unwrap_or(crate::types::header::Mode::Default);
            let by_ptr = matches!(mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                || self.type_pass_by_ptr(cty);
            if let Some(ir) = self.ir(lw, at, cty)? {
                fn_inputs.push(if by_ptr { ptr_ty } else { ir });
            }
        }
        let res_ty = self.concrete(cl.result);
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, res_ty)?.into_iter().collect();
        if cl.is_thin || matches!(self.s.types.get(concrete_ty), Type::Fn { thin: true, .. }) {
            let thin_inputs = &fn_inputs[1..];
            let thin_fn_ty = self.fn_ir_type(thin_inputs, &ret_tys);
            let fn_const = b
                .op("func.constant")
                .attr("value", Attr::sym(&cl_sym))
                .result(thin_fn_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "thin closure func.constant"))?;
            let fn_ptr = b
                .op("builtin.unrealized_conversion_cast")
                .operand(fn_const)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "thin closure fn ptr cast"))?;
            return Ok(Some(fn_ptr));
        }
        let fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
        let fn_const = b
            .op("func.constant")
            .attr("value", Attr::sym(&cl_sym))
            .result(fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "closure func.constant"))?;
        let fn_ptr = b
            .op("builtin.unrealized_conversion_cast")
            .operand(fn_const)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "closure fn ptr cast"))?;

        let env_ptr = if captures.is_empty() {
            b.op("llvm.mlir.zero")
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "closure null env"))?
        } else {
            let mut env_vals: SmallVec<[Value; 4]> = SmallVec::with_capacity(captures.len());
            let mut env_tys: SmallVec<[Ty; 4]> = SmallVec::with_capacity(captures.len());
            for a in captures {
                match a {
                    Arg::Place(p) => {
                        let pval = self.place_ptr(lw, b, source, at, p)?;
                        env_tys.push(pval.ty());
                        env_vals.push(pval);
                    }
                    Arg::Value(cid) => {
                        if let Some(v) = self.lower(lw, b, source, *cid)? {
                            env_tys.push(v.ty());
                            env_vals.push(v);
                        }
                    }
                    Arg::Type(_) | Arg::KnownType(_)
                    | Arg::Const { .. }
                    | Arg::DefaultConst(_)
                    | Arg::ModeBind { .. }
                    | Arg::ModeForward { .. } => {}
                }
            }
            if env_vals.is_empty() {
                b.op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "closure empty env"))?
            } else {
                let core = self.core;
                let closure = &core.closures[closure_idx as usize];
                let inline_env = (env_vals.len() == 1).then(|| {
                    let cap_ty = self.concrete(closure.captures[0].ty);
                    closure_inline_env(self.s, closure, false, cap_ty)
                }).flatten();
                if let Some(inline) = inline_env {
                    self.pack_inline_env(b, at, env_vals[0], inline)?
                } else {
                    let heap = closure_on_heap(closure);
                    let owns = !closure.called_once && (heap || self.closure_drop_hook(lw, at, closure)?.is_some());
                    let header = self.env_header(b, at, owns.then(|| format!("{cl_sym}$drop")))?;
                    let env_struct_ty = self.env_ir_type(ptr_ty, &env_tys);
                    let slot = if heap { self.heap_block(b, at, env_struct_ty)? } else { self.alloc_local_ptr(b, env_struct_ty)? };
                    // Placement-init: store header and each capture directly at its byte offset inside `slot`,
                    // avoiding intermediate `struct.make` aggregate construction and extra copies.
                    let offsets = dark_lang_dil::parser::ir::layout::field_offsets(
                        b.module(),
                        self.s.vm.context(),
                        env_struct_ty.ir(),
                    );
                    if let Some(offs) = offsets {
                        b.op("llvm.store").operand(header).operand(slot).build();
                        for (i, &val) in env_vals.iter().enumerate() {
                            let field_ptr = self.gep_byte_offset(b, at, slot, offs[i + 1])?;
                            b.op("llvm.store").operand(val).operand(field_ptr).build();
                        }
                    } else {
                        env_vals.insert(0, header);
                        let env_val = b.struct_make(env_struct_ty, &env_vals);
                        b.op("llvm.store").operand(env_val).operand(slot).build();
                    }
                    slot
                }
            }
        };

        let Some(fn_pair_ty) = self.ir(lw, at, ty)? else {
            return Ok(None);
        };
        Ok(Some(b.struct_make(fn_pair_ty, &[fn_ptr, env_ptr])))
    }

    /// The by-value captures of the closure that need dropping, by their field in the environment, with what drops each; `None`
    /// when nothing does.
    pub(super) fn closure_drop_hook(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        closure: &crate::desugar::core::ClosureBody,
    ) -> Result<Option<Vec<(usize, String)>>, String> {
        let mut field = 0usize;
        let mut held = Vec::new();
        for cap in closure.captures.iter() {
            let ty = self.concrete(cap.ty);
            if !cap.by_ref && self.ir(lw, at, ty)?.is_none() {
                continue;
            }
            if !cap.by_ref
                && let Some(glue) = self.intern_drop_glue(lw, at, ty)?
            {
                held.push((field, glue));
            }
            field += 1;
        }
        Ok((!held.is_empty()).then_some(held))
    }

    /// The environment of a `some fn` value seen as a `fn`: what drops what the value holds (run only where the `fn` owns it,
    /// as when the value was moved into it), then where the value is.
    fn view_env(&mut self, b: &mut Builder, at: NodeId, held: Value, hook: Option<String>) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        let header = self.env_header(b, at, hook)?;
        let env_ty = self.env_ir_type(ptr_ty, &[ptr_ty]);
        let value = b.struct_make(env_ty, &[header, held]);
        let slot = self.alloc_local_ptr(b, env_ty)?;
        b.op("llvm.store").operand(value).operand(slot).build();
        Ok(slot)
    }

    /// Room for a `ty` on the heap, which its drop function gives back.
    fn heap_block(&mut self, b: &mut Builder, at: NodeId, ty: Ty) -> Result<Value, String> {
        let size = dark_lang_dil::parser::ir::layout::layout_of(b.module(), self.s.vm.context(), ty.ir())
            .ok_or_else(|| self.not_yet(at, "closure env size"))?
            .size;
        let (ptr_ty, i8_ty) = (b.ptr(), b.i8());
        let bytes = b.memref(&[-1i64], i8_ty);
        let len = b.const_index(size as i64);
        let made = b.op("memref.alloc").operand(len).result(bytes).build().iter().next().copied();
        let made = made.ok_or_else(|| self.not_yet(at, "closure env alloc"))?;
        // (the closure value answers for it from here)
        let kept = b.op("memref.leak").operand(made).result(bytes).build().iter().next().copied();
        let kept = kept.ok_or_else(|| self.not_yet(at, "closure env leak"))?;
        b.op("memref.as_ptr").operand(kept).result(ptr_ty).build().iter().next().copied().ok_or_else(|| self.not_yet(at, "closure env address"))
    }

    /// Packs a single small scalar capture directly into the 8-byte `%env` pointer word.
    pub(super) fn pack_inline_env(
        &self,
        b: &mut Builder,
        at: NodeId,
        val: Value,
        mode: InlineEnv,
    ) -> Result<Value, String> {
        let i64_ty = b.i64();
        let ptr_ty = b.ptr();
        let as_bits = |b: &mut Builder, v: Value, bits: u32, is_float: bool| -> Result<Value, String> {
            let int_v = if is_float {
                let int_ty = if bits == 32 { b.i32() } else { b.i64() };
                b.op("arith.bitcast")
                    .operand(v)
                    .result(int_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "inline env float bitcast"))?
            } else {
                v
            };
            if bits < 64 {
                Ok(b.extui(int_v, i64_ty))
            } else if int_v.ty() != i64_ty {
                Ok(b.index_castui(int_v, i64_ty))
            } else {
                Ok(int_v)
            }
        };
        let word = match mode {
            InlineEnv::TaggedInt { bits, is_float } => {
                let raw = as_bits(b, val, bits, is_float)?;
                let one = b.const_int(i64_ty, 1);
                let shifted = b.shli(raw, one);
                b.ori(shifted, one)
            }
            InlineEnv::DirectWord { bits, is_float } => as_bits(b, val, bits, is_float)?,
        };
        b.op("llvm.inttoptr")
            .operand(word)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "inline env inttoptr"))
    }

    /// Unpacks a single small scalar capture from the 8-byte `%env` pointer word.
    pub(super) fn unpack_inline_env(
        &self,
        b: &mut Builder,
        at: NodeId,
        env_ptr: Value,
        target_ty: Ty,
        mode: InlineEnv,
    ) -> Result<Value, String> {
        let i64_ty = b.i64();
        let word = b
            .op("llvm.ptrtoint")
            .operand(env_ptr)
            .result(i64_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "inline env ptrtoint"))?;
        let (bits, is_float, raw) = match mode {
            InlineEnv::TaggedInt { bits, is_float } => {
                let one = b.const_int(i64_ty, 1);
                (bits, is_float, b.shrui(word, one))
            }
            InlineEnv::DirectWord { bits, is_float } => (bits, is_float, word),
        };
        let int_v = if bits < 64 {
            let int_ty = match bits {
                1 => b.i1(),
                8 => b.i8(),
                16 => b.i16(),
                32 => b.i32(),
                _ => target_ty,
            };
            b.trunci(raw, int_ty)
        } else if !is_float && target_ty != i64_ty {
            b.index_castui(raw, target_ty)
        } else {
            raw
        };
        if is_float {
            b.op("arith.bitcast")
                .operand(int_v)
                .result(target_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "inline env float unbitcast"))
        } else {
            Ok(int_v)
        }
    }

    /// What an environment starts with: the function that drops what it owns, or null.
    pub(super) fn env_header(&mut self, b: &mut Builder, at: NodeId, hook: Option<String>) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        let made = match hook {
            Some(sym) => {
                let hook_ty = self.fn_ir_type(&[ptr_ty], &[]);
                let function = b
                    .op("func.constant")
                    .attr("value", Attr::sym(&sym))
                    .result(hook_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "closure drop function"))?;
                b.op("builtin.unrealized_conversion_cast").operand(function).result(ptr_ty).build().iter().next().copied()
            }
            None => b.op("llvm.mlir.zero").result(ptr_ty).build().iter().next().copied(),
        };
        made.ok_or_else(|| self.not_yet(at, "closure drop function"))
    }

    /// Builds `{ cast(func.constant @cl_sym), env_ptr }` (16-byte borrowed `Type::Fn` view)
    /// from a `Type::SomeFn` value expression `cid`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coerce_some_fn_to_fn(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        cid: CoreId,
        some_fn_ty: TypeId,
        fn_ty: TypeId,
    ) -> Result<Value, String> {
        let sf = lw.resolve_some_fn(self.s, self.stages, some_fn_ty)?;
        let ptr_ty = b.ptr();
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + sf.params.len());
        fn_inputs.push(ptr_ty);
        for &pty in sf.params.iter() {
            let cty = self.concrete(pty);
            if let Some(ir) = self.ir(lw, at, cty)? {
                fn_inputs.push(if self.type_pass_by_ptr(cty) { ptr_ty } else { ir });
            }
        }
        let res_ty = self.concrete(sf.result);
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, res_ty)?.into_iter().collect();
        let ir_fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
        // (with captures, through the forwarder: a `fn` environment starts with what drops it, a `some fn` value does not)
        let code = if sf.env_ty.is_some() { format!("{}$view", sf.cl_sym) } else { sf.cl_sym.clone() };
        let fn_const = b
            .op("func.constant")
            .attr("value", Attr::sym(&code))
            .result(ir_fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "some fn func.constant"))?;
        let fn_ptr = b
            .op("builtin.unrealized_conversion_cast")
            .operand(fn_const)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "some fn ptr cast"))?;
        let env_ptr = if sf.env_ty.is_none() {
            let _ = self.lower(lw, b, source, cid)?;
            b.op("llvm.mlir.zero")
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "some fn null env"))?
        } else {
            let held = self.lower_as_ptr(lw, b, source, at, cid)?;
            self.view_env(b, at, held, (!sf.owned.is_empty()).then(|| format!("{}$viewdrop", sf.cl_sym)))?
        };
        let fn_pair_ty = self
            .ir(lw, at, fn_ty)?
            .ok_or_else(|| self.not_yet(at, "fn pair type"))?;
        Ok(b.struct_make(fn_pair_ty, &[fn_ptr, env_ptr]))
    }

    /// Materializes a temporary stack `{ fn_ptr, env_ptr }` pointing at `place` (of type `Type::SomeFn`)
    /// so `&f` can be passed to an `inout fn(...)` parameter while mutating `f`'s env in-place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn coerce_some_fn_place_to_fn_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        place: &Place,
        some_fn_ty: TypeId,
    ) -> Result<Value, String> {
        let sf = lw.resolve_some_fn(self.s, self.stages, some_fn_ty)?;
        let ptr_ty = b.ptr();
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + sf.params.len());
        fn_inputs.push(ptr_ty);
        for &pty in sf.params.iter() {
            let cty = self.concrete(pty);
            if let Some(ir) = self.ir(lw, at, cty)? {
                fn_inputs.push(if self.type_pass_by_ptr(cty) { ptr_ty } else { ir });
            }
        }
        let res_ty = self.concrete(sf.result);
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, res_ty)?.into_iter().collect();
        let ir_fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
        // (with captures, through the forwarder: a `fn` environment starts with what drops it, a `some fn` value does not)
        let code = if sf.env_ty.is_some() { format!("{}$view", sf.cl_sym) } else { sf.cl_sym.clone() };
        let fn_const = b
            .op("func.constant")
            .attr("value", Attr::sym(&code))
            .result(ir_fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "some fn place func.constant"))?;
        let fn_ptr = b
            .op("builtin.unrealized_conversion_cast")
            .operand(fn_const)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "some fn place ptr cast"))?;
        let env_ptr = if sf.env_ty.is_none() {
            b.op("llvm.mlir.zero")
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "some fn place null env"))?
        } else {
            let held = self.place_ptr(lw, b, source, at, place)?;
            self.view_env(b, at, held, (!sf.owned.is_empty()).then(|| format!("{}$viewdrop", sf.cl_sym)))?
        };
        let fn_pair_ty = self.tuple_ir_type(&[ptr_ty, ptr_ty]);
        let pair_val = b.struct_make(fn_pair_ty, &[fn_ptr, env_ptr]);
        let slot = self.alloc_local_ptr(b, fn_pair_ty)?;
        b.op("llvm.store").operand(pair_val).operand(slot).build();
        Ok(slot)
    }

    /// Lowers a captureless closure or plain function argument to a thin 8-byte C (`cc = "c"`) function pointer
    /// (`!llvm.ptr` with no `%env` argument) for `@import(..., cc = .c)` / `@export(..., cc = .c)` parameters.
    pub(super) fn lower_thin_c_callback(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        cid: CoreId,
        fn_ty: TypeId,
    ) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        let (fn_params, fn_result) = match self.s.types.get(fn_ty).clone() {
            Type::Fn { params, result, .. } => (params, result),
            _ => return Err(self.not_yet(at, "non-function passed as C callback")),
        };
        let mut c_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(fn_params.len());
        for &pty in fn_params.iter() {
            let cty = self.concrete(pty);
            if let Some(ir) = self.ir(lw, at, cty)? {
                c_inputs.push(ir);
            }
        }
        let res_ty = self.concrete(fn_result);
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, res_ty)?.into_iter().collect();
        let c_fn_ty = self.fn_ir_type(&c_inputs, &ret_tys);

        match &self.core.node(cid).kind {
            Kind::MakeClosure { closure, .. } => {
                let cl_sym = format!("{}$cl{closure}", self.sym_name);
                let pass_null_env = !self.core.closures[*closure as usize].is_thin;
                let wrap_sym = lw.intern_c_callback_wrapper(&cl_sym, pass_null_env, &c_inputs, &ret_tys);
                let fn_const = b
                    .op("func.constant")
                    .attr("value", Attr::sym(&wrap_sym))
                    .result(c_fn_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "C callback func.constant"))?;
                b.op("builtin.unrealized_conversion_cast")
                    .operand(fn_const)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "C callback ptr cast"))
            }
            Kind::Const(CtValue::Function(target_f)) => {
                let target_f = *target_f;
                let target_sym = lw.name(
                    self.s,
                    Instance { f: target_f, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) },
                )?;
                let already_c = matches!(
                    self.s.entities.header(target_f),
                    Some(Header::Function(th)) if Self::uses_c_abi(th)
                );
                let sym = if already_c {
                    target_sym
                } else {
                    lw.intern_c_callback_wrapper(&target_sym, false, &c_inputs, &ret_tys)
                };
                let fn_const = b
                    .op("func.constant")
                    .attr("value", Attr::sym(&sym))
                    .result(c_fn_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "C callback fn func.constant"))?;
                b.op("builtin.unrealized_conversion_cast")
                    .operand(fn_const)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "C callback fn ptr cast"))
            }
            _ => {
                // Pre-existing thin C callback parameter or fat `{ fn_ptr, env_ptr }` value:
                let val = self
                    .lower(lw, b, source, cid)?
                    .ok_or_else(|| self.not_yet(at, "zero-sized C callback"))?;
                if val.ty() == ptr_ty {
                    Ok(val)
                } else {
                    b.op("struct.extract")
                        .operand(val)
                        .result(ptr_ty)
                        .attr("field", Attr::str("0"))
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .ok_or_else(|| self.not_yet(at, "C callback fn ptr extract"))
                }
            }
        }
    }

    /// Emits a runtime `bool` (`i1`) testing whether scalar integer `v` lies in `range`
    /// (unsigned bit-pattern order, wrapping when `range.lo > range.hi`).
    fn emit_within_test(
        &self,
        b: &mut Builder,
        v: Value,
        range: dark_lang_dil::parser::ir::range::IntRange,
    ) -> Value {
        if range.is_full() {
            return b.const_bool(true);
        }
        let ty = v.ty();
        let max = if range.bits >= 128 { u128::MAX } else { (1u128 << range.bits) - 1 };
        let (lo, hi) = (range.lo & max, range.hi & max);
        let c = |b: &mut Builder, n: u128| {
            let signed_val = crate::types::ty::pattern_to_i128(n, range.bits, true);
            b.const_int(ty, signed_val)
        };
        if lo <= hi {
            if lo == 0 && hi == max {
                b.const_bool(true)
            } else if lo == 0 {
                let chi = c(b, hi);
                b.cmpi(IntPredicate::Ule, v, chi)
            } else if hi == max {
                let clo = c(b, lo);
                b.cmpi(IntPredicate::Uge, v, clo)
            } else if lo == hi {
                let clo = c(b, lo);
                b.cmpi(IntPredicate::Eq, v, clo)
            } else {
                // Single unsigned range test: `(v - lo) u<= (hi - lo)` (wrapping mod 2^bits).
                let clo = c(b, lo);
                let span = c(b, hi - lo);
                let diff = b.subi(v, clo);
                b.cmpi(IntPredicate::Ule, diff, span)
            }
        } else if lo == (hi.wrapping_add(2) & max) {
            let excluded = hi.wrapping_add(1) & max;
            let cex = c(b, excluded);
            b.cmpi(IntPredicate::Ne, v, cex)
        } else {
            // Wrapping range `[lo..=max] U [0..=hi]`: equivalent to `(v - lo) u<= ((hi - lo) & max)`.
            let clo = c(b, lo);
            let span = c(b, hi.wrapping_sub(lo) & max);
            let diff = b.subi(v, clo);
            b.cmpi(IntPredicate::Ule, diff, span)
        }
    }

    /// Emits `arith.assume_range` on a loaded/unpacked scalar whose Dark type carries a non-trivial
    /// range (`Type::Within`, `NonZero`, or fieldless `Enum`), feeding VRP, `hl-egraph`, and LLVM.
    fn emit_range_hint(&self, b: &mut Builder, ty: TypeId, v: Value) -> Value {
        let ir = v.ty().ir();
        if !matches!(
            self.s.vm.context().get_type(ir.base()),
            Some(dark_lang_dil::parser::ir::types::Type::Integer(w)) if *w > 1
        ) && !matches!(
            self.s.vm.context().get_type(ir.base()),
            Some(dark_lang_dil::parser::ir::types::Type::Index)
        ) {
            return v;
        }
        let sizer = self.sizer_self();
        let hints = sizer.scalar_hints(ty, ir);
        let Some((lo_u, hi_u, bits)) = hints.range else {
            return v;
        };
        let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
        let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
        b.op("arith.assume_range")
            .operand(v)
            .result(v.ty())
            .attr("lo", Attr::int_of(v.ty(), lo))
            .attr("hi", Attr::int_of(v.ty(), hi))
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(v)
    }

    /// Returns `(bits, signed)` if `ty` is a scalar integer/index/within type.
    pub(super) fn scalar_int_info(&self, ty: TypeId) -> Option<(u32, bool)> {
        let ty = self.concrete(ty);
        match self.s.types.get(ty) {
            Type::Int { signed, bits, lanes: 1, scalable: false } => Some((u32::from(*bits), *signed)),
            Type::Index { signed } => Some((self.s.rules.pointer_width, *signed)),
            Type::Within { base, .. } => self.scalar_int_info(*base),
            _ => None,
        }
    }

    /// Maps an [`InvariantCmp`] + signedness to a DIL [`IntPredicate`].
    fn invariant_pred(cmp: crate::types::header::InvariantCmp, signed: bool) -> IntPredicate {
        use crate::types::header::InvariantCmp as C;
        match (cmp, signed) {
            (C::Eq, _) => IntPredicate::Eq,
            (C::Ne, _) => IntPredicate::Ne,
            (C::Lt, true) => IntPredicate::Slt,
            (C::Lt, false) => IntPredicate::Ult,
            (C::Le, true) => IntPredicate::Sle,
            (C::Le, false) => IntPredicate::Ule,
            (C::Gt, true) => IntPredicate::Sgt,
            (C::Gt, false) => IntPredicate::Ugt,
            (C::Ge, true) => IntPredicate::Sge,
            (C::Ge, false) => IntPredicate::Uge,
        }
    }

    /// Whether `ty` is a view of zero-sized elements. Such a view holds no storage, and a container may count more elements
    /// than it is long (a `Vec` of them never allocates), so an `@invariant` term over its `.len()` is neither asserted
    /// nor assumed.
    fn views_zero_sized(&self, ty: TypeId) -> bool {
        let Type::Nominal { args, .. } = self.s.types.get(self.concrete(ty)) else {
            return false;
        };
        let Some(&CtValue::Type(elem)) = args.first() else {
            return false;
        };
        self.sizer_self().type_layout(self.concrete(elem)).is_ok_and(|l| l.size == 0)
    }

    /// Evaluates one `@invariant(...)` term against constructed struct field values.
    fn eval_invariant_term(
        &self,
        b: &mut Builder,
        term: &crate::types::header::InvariantTerm,
        fields: &[(IdentifierId, TypeId, Value)],
    ) -> Option<(Value, bool)> {
        use crate::types::header::InvariantTerm as T;
        match term {
            T::Field(fid) => {
                let &(_, fty, val) = fields.iter().find(|(n, _, _)| *n == *fid)?;
                let (_, signed) = self.scalar_int_info(fty)?;
                Some((val, signed))
            }
            T::FieldLen(fid) => {
                let &(_, fty, val) = fields.iter().find(|(n, _, _)| *n == *fid)?;
                if self.views_zero_sized(fty) {
                    return None;
                }
                if !matches!(
                    self.s.vm.context().get_type(val.ty().ir().base()),
                    Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
                ) {
                    return None;
                }
                let c0 = b.const_index(0);
                let idx_ty = b.index();
                let dim = b
                    .op("memref.dim")
                    .operand(val)
                    .operand(c0)
                    .result(idx_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()?;
                Some((dim, false))
            }
            T::Const(_) => None,
        }
    }

    /// Emits `cf.assert` checks for all `@invariant(...)` predicates on struct literal construction
    /// (called only when `self.s.safety_checks` is enabled).
    pub(super) fn emit_struct_invariant_checks(
        &self,
        b: &mut Builder,
        h: &crate::types::header::RecordHeader,
        fields: &[(IdentifierId, TypeId, Value)],
    ) {
        use crate::types::header::InvariantTerm as T;
        let ids = self.s.stores.identifiers();
        for inv in &h.invariants {
            let (lhs, rhs, signed) = match (&inv.lhs, &inv.rhs) {
                (T::Const(c), other) => {
                    let Some((rv, signed)) = self.eval_invariant_term(b, other, fields) else { continue };
                    (b.const_int(rv.ty(), *c), rv, signed)
                }
                (other, T::Const(c)) => {
                    let Some((lv, signed)) = self.eval_invariant_term(b, other, fields) else { continue };
                    (lv, b.const_int(lv.ty(), *c), signed)
                }
                (a, b_term) => {
                    let (Some((lv, ls)), Some((rv, rs))) =
                        (self.eval_invariant_term(b, a, fields), self.eval_invariant_term(b, b_term, fields))
                    else {
                        continue;
                    };
                    if lv.ty() != rv.ty() {
                        continue;
                    }
                    (lv, rv, ls && rs)
                }
            };
            let cond = b.cmpi(Self::invariant_pred(inv.cmp, signed), lhs, rhs);
            let fmt_term = |t: &T| match t {
                T::Field(fid) => format!("self.{}", ids.get(*fid)),
                T::FieldLen(fid) => format!("self.{}.len()", ids.get(*fid)),
                T::Const(c) => c.to_string(),
            };
            let op_str = match inv.cmp {
                crate::types::header::InvariantCmp::Eq => "==",
                crate::types::header::InvariantCmp::Ne => "!=",
                crate::types::header::InvariantCmp::Lt => "<",
                crate::types::header::InvariantCmp::Le => "<=",
                crate::types::header::InvariantCmp::Gt => ">",
                crate::types::header::InvariantCmp::Ge => ">=",
            };
            let msg = format!(
                "struct invariant violated: {} {} {}",
                fmt_term(&inv.lhs),
                op_str,
                fmt_term(&inv.rhs)
            );
            let tmpl = Template::new().text(&msg);
            b.assert(cond, &tmpl, &[], &[]);
        }
    }

    /// Emits `arith.assume_range` for constant-bound `@invariant(...)` predicates on a struct field read.
    fn emit_field_invariant_range_hint(
        &self,
        b: &mut Builder,
        h: &crate::types::header::RecordHeader,
        field: IdentifierId,
        ty: TypeId,
        v: Value,
    ) -> Value {
        if h.invariants.is_empty() {
            return v;
        }
        let Some((bits, signed)) = self.scalar_int_info(ty) else {
            return v;
        };
        let Some((lo_u, hi_u)) = h.field_invariant_range(field, bits, signed) else {
            return v;
        };
        let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
        let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
        b.op("arith.assume_range")
            .operand(v)
            .result(v.ty())
            .attr("lo", Attr::int_of(v.ty(), lo))
            .attr("hi", Attr::int_of(v.ty(), hi))
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(v)
    }

    /// Emits `llvm.intr.assume` for relational `@invariant(self.field <cmp> self.other[.len()])`
    /// predicates when reading `field` from a pure place in memory (`base_ptr`).
    #[allow(clippy::too_many_arguments)]
    fn emit_relational_invariant_assumes_from_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        entity: crate::ids::EntityId,
        h: &crate::types::header::RecordHeader,
        args: &[CtValue],
        bty: TypeId,
        base_ptr: Value,
        field: IdentifierId,
        field_ty: TypeId,
        field_val: Value,
    ) -> Result<(), String> {
        use crate::types::header::InvariantTerm as T;
        let Some((_, lhs_signed)) = self.scalar_int_info(field_ty) else {
            return Ok(());
        };
        let rec_fields = self
            .s
            .resolve_record_fields_cached(self.stages, entity, args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        for inv in &h.invariants {
            let (other_term, cmp) = match (&inv.lhs, &inv.rhs) {
                (T::Field(f), other @ (T::Field(_) | T::FieldLen(_))) if *f == field => (other, inv.cmp),
                _ => continue,
            };
            let (other_fid, want_len) = match other_term {
                T::Field(fid) => (*fid, false),
                T::FieldLen(fid) => (*fid, true),
                T::Const(_) => continue,
            };
            let Some(ofl) = rec_fields.iter().find(|fl| !fl.compile_time && fl.name == other_fid) else {
                continue;
            };
            let ofty = crate::types::subst::subst(self.s, ofl.ty, entity, args);
            let Some(oir) = self.ir(lw, at, ofty)? else { continue };
            let other_ptr = self.gep_field_offset(b, at, base_ptr, bty, &[other_fid])?;
            let Some(loaded) = b.op("llvm.load").operand(other_ptr).result(oir).build().iter().next().copied() else {
                continue;
            };
            let (rhs_val, rhs_signed) = if want_len {
                if self.views_zero_sized(ofty) {
                    continue;
                }
                if !matches!(
                    self.s.vm.context().get_type(loaded.ty().ir().base()),
                    Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
                ) {
                    continue;
                }
                let c0 = b.const_index(0);
                let idx_ty = b.index();
                let Some(dim) = b.op("memref.dim").operand(loaded).operand(c0).result(idx_ty).build().iter().next().copied() else {
                    continue;
                };
                (dim, false)
            } else {
                let Some((_, rs)) = self.scalar_int_info(ofty) else { continue };
                (loaded, rs)
            };
            if field_val.ty() != rhs_val.ty() {
                continue;
            }
            let cond = b.cmpi(Self::invariant_pred(cmp, lhs_signed && rhs_signed), field_val, rhs_val);
            b.op("llvm.intr.assume").operand(cond).build();
        }
        Ok(())
    }

    /// Emits `llvm.intr.assume` for relational `@invariant(self.field <cmp> self.other[.len()])`
    /// predicates when extracting `field` from a pure SSA struct value.
    #[allow(clippy::too_many_arguments)]
    fn emit_relational_invariant_assumes_from_val(
        &self,
        entity: crate::ids::EntityId,
        h: &crate::types::header::RecordHeader,
        args: &[CtValue],
        b: &mut Builder,
        struct_val: Value,
        field: IdentifierId,
        field_ty: TypeId,
        field_val: Value,
    ) {
        use crate::types::header::InvariantTerm as T;
        let Some((_, lhs_signed)) = self.scalar_int_info(field_ty) else {
            return;
        };
        let ids = self.s.stores.identifiers();
        let rec_fields = self
            .s
            .resolve_record_fields_cached(self.stages, entity, args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        for inv in &h.invariants {
            let (other_term, cmp) = match (&inv.lhs, &inv.rhs) {
                (T::Field(f), other @ (T::Field(_) | T::FieldLen(_))) if *f == field => (other, inv.cmp),
                _ => continue,
            };
            let (other_fid, want_len) = match other_term {
                T::Field(fid) => (*fid, false),
                T::FieldLen(fid) => (*fid, true),
                T::Const(_) => continue,
            };
            let Some(ofl) = rec_fields.iter().find(|fl| !fl.compile_time && fl.name == other_fid) else {
                continue;
            };
            let ofty = crate::types::subst::subst(self.s, ofl.ty, entity, args);
            let extracted = b.struct_extract(struct_val, ids.get(other_fid));
            let (rhs_val, rhs_signed) = if want_len {
                if self.views_zero_sized(ofty) {
                    continue;
                }
                if !matches!(
                    self.s.vm.context().get_type(extracted.ty().ir().base()),
                    Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
                ) {
                    continue;
                }
                let c0 = b.const_index(0);
                let idx_ty = b.index();
                let Some(dim) = b.op("memref.dim").operand(extracted).operand(c0).result(idx_ty).build().iter().next().copied() else {
                    continue;
                };
                (dim, false)
            } else {
                let Some((_, rs)) = self.scalar_int_info(ofty) else { continue };
                (extracted, rs)
            };
            if field_val.ty() != rhs_val.ty() {
                continue;
            }
            let cond = b.cmpi(Self::invariant_pred(cmp, lhs_signed && rhs_signed), field_val, rhs_val);
            b.op("llvm.intr.assume").operand(cond).build();
        }
    }

    /// Extracts the raw bit pattern (in a `u128`) of a constant scalar element (int, bool, or IEEE float).
    fn const_scalar_bits(&self, e_id: CoreId, elem_ty: TypeId, elem_size: u64) -> Option<u128> {
        use crate::types::ty::FloatFormat;
        let ty = self.s.types.get(elem_ty);
        match (ty, &self.core.node(e_id).kind) {
            (Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }, Kind::Int(v))
            | (Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }, Kind::Const(CtValue::Int(v))) => {
                Some(*v as u128)
            }
            (Type::Mask { lanes: 1, scalable: false }, Kind::Bool(v))
            | (Type::Mask { lanes: 1, scalable: false }, Kind::Const(CtValue::Bool(v)))
                if elem_size == 1 =>
            {
                Some(u128::from(*v))
            }
            (Type::Float { format: FloatFormat::F32, lanes: 1, scalable: false }, Kind::Const(CtValue::Float(bits)))
                if elem_size == 4 =>
            {
                Some(u128::from((f64::from_bits(*bits) as f32).to_bits()))
            }
            (Type::Float { format: FloatFormat::F64, lanes: 1, scalable: false }, Kind::Const(CtValue::Float(bits)))
                if elem_size == 8 =>
            {
                Some(u128::from(*bits))
            }
            (Type::Float { format: format @ (FloatFormat::F32 | FloatFormat::F64), lanes: 1, scalable: false }, Kind::Real(n)) => {
                let at = self.tree.token(*n)?;
                let kind = crate::lower::types::float_kind(*format);
                let r = self.tokens.value_store.get_real(&self.tokens.get_real_literal(at));
                let val = dark_lang_dil::vm::num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
                    .and_then(|v| v.float())
                    .ok()?;
                match format {
                    FloatFormat::F32 if elem_size == 4 => Some(u128::from((val as f32).to_bits())),
                    FloatFormat::F64 if elem_size == 8 => Some(u128::from(val.to_bits())),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// If every element in `items` has the exact same repeated byte value across its full
    /// representation (`0`, `-1`, `+0.0`, uniform `u8`/`i8`/`bool`), returns that byte for `llvm.intr.memset`.
    fn const_array_splat_byte(&self, items: &[CoreId], elem_ty: TypeId, elem_size: u64) -> Option<u8> {
        if elem_size == 0 || elem_size > 16 {
            return None;
        }
        let mut expected: Option<u8> = None;
        for &e_id in items {
            let raw = self.const_scalar_bits(e_id, elem_ty, elem_size)?;
            let b0 = (raw & 0xFF) as u8;
            let ok = (0..elem_size as usize).all(|k| ((raw >> (k * 8)) & 0xFF) as u8 == b0);
            if !ok {
                return None;
            }
            match expected {
                None => expected = Some(b0),
                Some(prev) if prev == b0 => {}
                Some(_) => return None,
            }
        }
        expected
    }

    /// If every element in `items` is a scalar integer/bool/float constant, packs all elements into a
    /// target-endian byte buffer for `.rodata` interning + `llvm.intr.memcpy`.
    fn const_array_rodata_bytes(&self, items: &[CoreId], elem_ty: TypeId, elem_size: u64) -> Option<Vec<u8>> {
        if elem_size == 0 || elem_size > 16 {
            return None;
        }
        let size = elem_size as usize;
        let little = self.s.build.target.is_little_endian();
        let mut out = vec![0u8; items.len().checked_mul(size)?];
        for (i, &e_id) in items.iter().enumerate() {
            let raw = self.const_scalar_bits(e_id, elem_ty, elem_size)?;
            let dst = &mut out[i * size..(i + 1) * size];
            for (k, slot) in dst.iter_mut().enumerate() {
                let shift = if little { k * 8 } else { (size - 1 - k) * 8 };
                *slot = ((raw >> shift) & 0xFF) as u8;
            }
        }
        Some(out)
    }
}

/// Whether a function's body is one `#ir` snippet: `= #ir { … }` or `{ return #ir { … } }`.
pub(super) fn ir_only(t: &crate::syntax::Tree, body: NodeId) -> bool {
    let ir = |n: NodeId| t.kind(n) == K::Form && t.builtin_form(n) == Some(BuiltinForm::IrSnippet);
    match t.kind(body) {
        K::ExprBody => ir(t.child(body, 0)),
        K::Block => {
            let stmts: SmallVec<[NodeId; 2]> = t.nodes(body).collect();
            match stmts.as_slice() {
                [one] if t.kind(*one) == K::Return => ir(t.return_parts(*one).1),
                [one] if t.kind(*one) == K::Form && t.builtin_form(*one) == Some(BuiltinForm::CtIf) => {
                    let mut saw_arm = false;
                    let all_ir = t.nodes(*one).all(|c| match t.kind(c) {
                        K::Block => {
                            saw_arm = true;
                            ir_only(t, c)
                        }
                        _ => true,
                    });
                    saw_arm && all_ir
                }
                [one] => ir(*one),
                _ => false,
            }
        }
        _ => false,
    }
}

/// How a single small scalar capture can be packed directly into the 8-byte `%env` word (zero alloc/alloca).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum InlineEnv {
    /// Lossless bit-0 tagged scalar (`(zext(v) << 1) | 1`): safe with `drop_glue` even when escaping.
    TaggedInt { bits: u32, is_float: bool },
    /// Raw 64-bit scalar word: used only when `called_once` proves `drop_glue` never runs on `%env`.
    DirectWord { bits: u32, is_float: bool },
}

pub(super) fn closure_inline_env(
    s: &crate::session::Session,
    closure: &crate::desugar::core::ClosureBody,
    used_as_some_fn: bool,
    cap_ty: TypeId,
) -> Option<InlineEnv> {
    if used_as_some_fn || closure.is_thin || closure.contextless || closure.captures.len() != 1 {
        return None;
    }
    let cap = closure.captures[0];
    if cap.by_ref || closure.body.locals[cap.local.0 as usize].assigned {
        return None;
    }
    let (bits, is_float) = match s.types.get(cap_ty) {
        Type::Mask { lanes: 1, scalable: false } => (1, false),
        Type::Int { bits, lanes: 1, scalable: false, .. } if matches!(*bits, 8 | 16 | 32 | 64) => (u32::from(*bits), false),
        Type::Index { .. } => (64, false),
        Type::Float { format: crate::types::ty::FloatFormat::F32, lanes: 1, scalable: false } => (32, true),
        Type::Float { format: crate::types::ty::FloatFormat::F64, lanes: 1, scalable: false } => (64, true),
        _ => return None,
    };
    if bits <= 32 {
        Some(InlineEnv::TaggedInt { bits, is_float })
    } else if closure.called_once {
        Some(InlineEnv::DirectWord { bits, is_float })
    } else {
        None
    }
}

/// Whether the environment of `closure` is on the heap: it owns all it captures, so it may outlive the function that made it.
pub(super) fn closure_on_heap(closure: &crate::desugar::core::ClosureBody) -> bool {
    closure.owned
        && closure.escapes
        && !closure.is_thin
        && !closure.contextless
        && !closure.captures.is_empty()
        && closure.captures.iter().all(|c| !c.by_ref)
}

/// Gives the trap just built the attribute `key`, `if` it is so.
fn mark(b: &mut Builder, is: bool, key: &str) {
    if is {
        b.set_last_op_attr(key, Attr::unit());
    }
}
