//! Expression, call, binary operator, string, struct, member, and `#ir` snippet desugaring for [`Desugarer`].

use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, CoreId, CoreRange, DynSource, Kind, Place, Root};
use super::{Desugarer, strip_ref};
use crate::check::side::{DynInfo, NodeState, Resolution};
use crate::comptime::value::{CtKeyPath, CtValue, KeyPathStep};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Desugarer<'a> {
    /// The type of direct field `name` of the record type `ty` (including spliced fields).
    pub(super) fn field_type(&self, ty: TypeId, name: IdentifierId) -> Option<TypeId> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return None };
        let Some(Header::Record(h)) = self.header(*entity) else { return None };
        let fields = self
            .s
            .resolve_record_fields_cached(self.stages, *entity, args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        let f = fields.iter().find(|f| f.name == name)?;
        Some(crate::types::subst::subst(self.s, f.ty, *entity, args))
    }

    /// Resolves a runtime field `name` on record type `ty`, searching direct fields first and then
    /// recursively through `using` promoted fields (Jai-style). Returns the chain of `(field_name, field_ty)`
    /// steps from `ty` down to the target runtime field.
    pub(super) fn resolve_field_path(
        &self,
        ty: TypeId,
        name: IdentifierId,
    ) -> Option<SmallVec<[(IdentifierId, TypeId); 4]>> {
        self.resolve_field_path_depth(ty, name, 0)
    }

    fn resolve_field_path_depth(
        &self,
        ty: TypeId,
        name: IdentifierId,
        depth: u8,
    ) -> Option<SmallVec<[(IdentifierId, TypeId); 4]>> {
        if depth >= 16 {
            return None;
        }
        let Type::Nominal { entity, args } = self.s.types.get(ty).clone() else { return None };
        let kind = self.s.entities.get(entity).kind;
        if !matches!(kind, EntityKind::Struct | EntityKind::Union) {
            return None;
        }
        let Some(Header::Record(h)) = self.header(entity) else { return None };
        let fields = self
            .s
            .resolve_record_fields_cached(self.stages, entity, &args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        if let Some(f) = fields.iter().find(|f| f.name == name && !f.compile_time) {
            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
            let mut out = SmallVec::new();
            out.push((f.name, fty));
            return Some(out);
        }
        for f in fields.iter().filter(|f| f.using && !f.compile_time) {
            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
            if let Some(rest) = self.resolve_field_path_depth(fty, name, depth + 1) {
                let mut out = SmallVec::with_capacity(1 + rest.len());
                out.push((f.name, fty));
                out.extend(rest);
                return Some(out);
            }
        }
        None
    }

    /// Whether `name` names a compile-time (`$`) field on `ty` (directly or through `using` fields).
    fn has_compile_time_field(&self, ty: TypeId, name: IdentifierId, depth: u8) -> bool {
        if depth >= 16 {
            return false;
        }
        let Type::Nominal { entity, args } = self.s.types.get(ty).clone() else { return false };
        let Some(Header::Record(h)) = self.header(entity) else { return false };
        let fields = self
            .s
            .resolve_record_fields_cached(self.stages, entity, &args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        if fields.iter().any(|f| f.name == name && f.compile_time) {
            return true;
        }
        for f in fields.iter().filter(|f| f.using) {
            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
            if self.has_compile_time_field(fty, name, depth + 1) {
                return true;
            }
        }
        false
    }

    /// Expands a sequence of source-level place field accesses into concrete runtime struct/union
    /// field steps (expanding any `using` promoted fields along the path).
    pub(super) fn expand_place_fields(
        &self,
        mut cur_ty: TypeId,
        raw: &[IdentifierId],
    ) -> SmallVec<[IdentifierId; 4]> {
        let mut out = SmallVec::with_capacity(raw.len());
        for &name in raw {
            if let Some(path) = self.resolve_field_path(cur_ty, name) {
                for (step, step_ty) in path {
                    out.push(step);
                    cur_ty = step_ty;
                }
            } else {
                out.push(name);
                if let Some(next_ty) = self.field_type(cur_ty, name) {
                    cur_ty = next_ty;
                }
            }
        }
        out
    }

    /// The place of variant `name` in the enum type `ty`.
    pub(super) fn variant_index(&self, ty: TypeId, name: IdentifierId) -> Option<u32> {
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else { return None };
        let Some(Header::Enum(h)) = self.header(*entity) else { return None };
        h.variants.iter().position(|v| v.name == name).map(|i| i as u32)
    }

    /// The type of payload value `field` of variant `index` of the enum type `ty`.
    pub(super) fn payload_type(&self, ty: TypeId, index: u32, field: u32) -> Option<TypeId> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return None };
        let Some(Header::Enum(h)) = self.header(*entity) else { return None };
        let p = *h.variants.get(index as usize)?.payload.get(field as usize)?;
        Some(crate::types::subst::subst(self.s, p, *entity, args))
    }

    /// `-1` / `-1i8`: the literal's value.
    pub(super) fn negative(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        let raw = t.nodes(n).next()?;
        let operand = if t.kind(raw) == K::Suffixed { t.child(raw, 0) } else { raw };
        if t.kind(operand) != K::Int || self.tokens.get_identifier(t.token(n)?) != self.s.common.minus {
            return None;
        }
        let at = t.token(operand)?;
        Some(-self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()?)
    }

    pub(super) fn expr(&mut self, n: NodeId) -> Result<CoreId, String> {
        match self.lowered_expr(n) {
            Err(_) if self.lenient => Ok(self.opaque(n)),
            Ok(value) if self.lenient && self.tree.kind(n) == K::Call => Ok(self.moved_by_call(n, value)),
            done => done,
        }
    }

    /// What a call moves that its lowering doesn't say, for the check: a `fn.once` it calls, and an argument written
    /// `move` that the expansion of a macro only borrows.
    fn moved_by_call(&mut self, n: NodeId, call: CoreId) -> CoreId {
        let t = self.tree;
        let callee = t.child(n, 0);
        let mut written = SmallVec::<[NodeId; 2]>::new();
        let once = self.side.contains(callee) && self.ty(callee).is_ok_and(|ty| matches!(self.s.types.get(ty), Type::Fn { once: true, .. }));
        if once || self.side.consuming_calls.contains(&callee) {
            // one held in a field or an element is used up with what holds it
            let mut held = callee;
            while matches!(t.kind(held), K::Paren | K::Member | K::Index) {
                held = t.child(held, 0);
            }
            written.push(held);
        }
        if self.side.expansion(n).is_some() {
            written.extend(t.nodes(n).skip(1).filter(|&a| {
                t.kind(a) == K::WithMode
                    && t.token(a).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.move_)
            }));
        }
        let mut marks = SmallVec::<[CoreId; 4]>::new();
        for at in written {
            let name = if t.kind(at) == K::WithMode { t.child(at, 0) } else { at };
            if t.kind(name) != K::Name {
                continue;
            }
            let Ok(value) = self.lowered_expr(name) else { continue };
            let target = match self.nodes[value.0 as usize].kind {
                Kind::Local(l) => super::DropTarget::Local(l),
                Kind::Param(p) => super::DropTarget::Param(p),
                _ => continue,
            };
            marks.push(self.node(Kind::MarkMoved(target), self.unit(), at));
        }
        if marks.is_empty() {
            return call;
        }
        // (marked once the call has read them)
        let ty = self.ty_of(call);
        let tmp = self.hidden(n, ty, false);
        let unit = self.unit();
        let mut stmts = SmallVec::<[CoreId; 4]>::new();
        stmts.push(self.node(Kind::Let { local: tmp, value: call }, unit, n));
        stmts.extend(marks);
        let stmts = self.push_items(&stmts);
        let value = self.node(Kind::Local(tmp), ty, n);
        self.node(Kind::Block { stmts, value: Some(value) }, ty, n)
    }

    pub(super) fn lowered_expr(&mut self, n: NodeId) -> Result<CoreId, String> {
        if self.expanding_curried != Some(n) && self.side.curried_body(n).is_some() {
            return self.desugar_closure(n);
        }
        if let Some(idx) = self.side.hole_index(n) {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::Param(1 + idx), ty, n));
        }
        if let Some(&DynInfo::Identity) = self.side.dyn_op(n) {
            if self.tree.kind(n) == K::Call && self.tree.kind(self.tree.child(n, 0)) == K::Member {
                let src = self.tree.child(self.tree.child(n, 0), 0);
                return self.expr(src);
            }
        }
        if let Some(&DynInfo::Upcast { sub_trait, super_trait, slot, target_ty }) = self.side.dyn_op(n) {
            let src = if self.tree.kind(n) == K::Call && self.tree.kind(self.tree.child(n, 0)) == K::Member {
                let callee = self.tree.child(n, 0);
                if self.ident(self.tree.child(callee, 1)).is_some_and(|id| self.s.stores.identifiers().get(id) == "asDyn") {
                    self.tree.child(callee, 0)
                } else {
                    n
                }
            } else {
                n
            };
            let source = if src == n { self.expr_raw(n)? } else { self.expr(src)? };
            return Ok(self.node(Kind::DynUpcast { source, sub_trait, super_trait, slot }, target_ty, n));
        }
        if matches!(self.side.dyn_op(n), Some(DynInfo::Coerce { .. })) {
            return self.desugar_dyn_coerce_node(n);
        }
        if let Some(vc) = self.side.view_coerce(n).cloned()
            && !vc.mutable
        {
            return self.desugar_view_coerce(n, &vc);
        }
        self.expr_raw(n)
    }

    /// Applies a resolved `DerefAction` chain starting from CST expression `base_node`, returning the
    /// final dereferenced `CoreId` (and appending any temporary `Let` bindings to `prelude`).
    pub(super) fn apply_deref_steps(
        &mut self,
        base_node: NodeId,
        steps: &[crate::check::side::DerefAction],
        at: NodeId,
        use_expr_raw_on_first: bool,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> Result<CoreId, String> {
        let mut cur_expr: Option<CoreId> = None;
        let mut cur_ty = self.ty(base_node)?;
        for (i, step) in steps.iter().enumerate() {
            let Some(m) = step.method else {
                // Internal raw `Type::Ptr` primitive (`self.raw.*` inside `core/ptr.dk`).
                let ptr_val = match cur_expr {
                    Some(e) => e,
                    None if use_expr_raw_on_first => self.expr_raw(base_node)?,
                    None => self.expr(base_node)?,
                };
                cur_expr = Some(self.node(Kind::Deref(ptr_val), step.target_ty, at));
                cur_ty = step.target_ty;
                continue;
            };
            let access: u8 = match step.mode {
                crate::check::side::DerefUseMode::Read => 0,
                crate::check::side::DerefUseMode::Mut => 1,
                crate::check::side::DerefUseMode::Move => 2,
            };
            let self_mode = match self.s.entities.header(m) {
                Some(Header::Function(h)) => h.params.first().map_or(Mode::In, |p| {
                    if p.mode_binder.is_some() {
                        crate::types::header::access_to_param_mode(access)
                    } else {
                        p.mode
                    }
                }),
                _ => Mode::In,
            };
            let arg = match self_mode {
                Mode::Inout | Mode::Out => {
                    let place = if i == 0 {
                        self.place(base_node)?
                    } else {
                        let prev = cur_expr.expect("prev step");
                        Place { root: Root::Expr(prev), fields: CoreRange::EMPTY, ty: cur_ty }
                    };
                    Arg::Place(place)
                }
                Mode::Move => {
                    let val = match cur_expr {
                        Some(e) => e,
                        None if use_expr_raw_on_first => self.expr_raw(base_node)?,
                        None => self.expr(base_node)?,
                    };
                    Arg::Value(self.consume_moved(val, at))
                }
                Mode::In | Mode::Default => {
                    let val = if i == 0 {
                        // Mark addressable locals so `-> in T` projections borrow the real stack slot, not a copy.
                        if let Some(p) = self.place_for_view(base_node)
                            && let Root::Local(l) = p.root
                        {
                            self.locals[l.0 as usize].assigned = true;
                        }
                        if use_expr_raw_on_first {
                            self.expr_raw(base_node)?
                        } else {
                            self.expr(base_node)?
                        }
                    } else {
                        cur_expr.expect("prev step")
                    };
                    // If a non-place temporary is borrowed by an `in self` witness whose parameter passes by pointer,
                    // `lower_as_ptr` spills it automatically; keep `Arg::Value(val)` so `@copy` pointers like `Ptr(T)`
                    // pass by register value while large/non-copy wrappers pass by pointer.
                    let _ = prelude;
                    Arg::Value(val)
                }
            };
            let args = if let Some(binder) = step.mode_binder {
                self.push_args(&[arg, Arg::ModeBind { binder, access }])
            } else {
                self.push_args(&[arg])
            };
            cur_expr = Some(self.node(Kind::Call { f: m, args }, step.target_ty, at));
            cur_ty = step.target_ty;
        }
        Ok(cur_expr.expect("non-empty deref plan"))
    }

    /// Convenience wrapper around [`apply_deref_steps`] wrapping any prelude bindings in a `Kind::Block`.
    pub(super) fn apply_deref_steps_expr(
        &mut self,
        base_node: NodeId,
        steps: &[crate::check::side::DerefAction],
        at: NodeId,
        use_expr_raw_on_first: bool,
    ) -> Result<CoreId, String> {
        let mut prelude = SmallVec::<[CoreId; 2]>::new();
        let val = self.apply_deref_steps(base_node, steps, at, use_expr_raw_on_first, &mut prelude)?;
        if prelude.is_empty() {
            Ok(val)
        } else {
            let ty = self.ty_of(val);
            let stmts = self.push_items(&prelude);
            Ok(self.node(Kind::Block { stmts, value: Some(val) }, ty, at))
        }
    }

    fn desugar_view_coerce(&mut self, n: NodeId, vc: &crate::check::side::ViewCoerce) -> Result<CoreId, String> {
        let mut prelude = SmallVec::<[CoreId; 2]>::new();
        let val = self.desugar_view_coerce_val(n, n, vc, true, &mut prelude)?;
        if prelude.is_empty() {
            Ok(val)
        } else {
            let stmts = self.push_items(&prelude);
            Ok(self.node(Kind::Block { stmts, value: Some(val) }, vc.target_ty, n))
        }
    }

    fn apply_view_steps(
        &mut self,
        at: NodeId,
        initial_place: Place,
        steps: &[crate::check::side::ViewStep],
        mutable: bool,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> CoreId {
        let mut cur_place = initial_place;
        let mut out_val = CoreId(0);
        for (i, step) in steps.iter().enumerate() {
            let args = if let Some(binder) = step.mode_binder {
                self.push_args(&[Arg::Place(cur_place), Arg::ModeBind { binder, access: u8::from(mutable) }])
            } else {
                self.push_args(&[Arg::Place(cur_place)])
            };
            let call = self.node(Kind::Call { f: step.method, args }, step.target_ty, at);
            if i + 1 < steps.len() {
                let tmp = self.hidden(at, step.target_ty, true);
                prelude.push(self.node(Kind::Let { local: tmp, value: call }, self.unit(), at));
                cur_place = Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: step.target_ty };
            } else {
                out_val = call;
            }
        }
        out_val
    }

    fn desugar_view_coerce_val(
        &mut self,
        at: NodeId,
        src: NodeId,
        vc: &crate::check::side::ViewCoerce,
        use_expr_raw: bool,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> Result<CoreId, String> {
        if !vc.deref_steps.is_empty() {
            let derefed = self.apply_deref_steps(src, &vc.deref_steps, at, use_expr_raw, prelude)?;
            if vc.view_steps.is_empty() {
                return Ok(derefed);
            }
            let cur_ty = self.ty_of(derefed);
            let returns_ptr = match &self.nodes[derefed.0 as usize].kind {
                Kind::Deref(_) => true,
                Kind::Call { f, args } => {
                    let call_args = &self.args[args.start as usize..(args.start + args.len) as usize];
                    match self.s.entities.header(*f) {
                        Some(Header::Function(h)) => {
                            let res_mode = if let Some(slot) = h.result_mode_binder {
                                let target_b = crate::types::header::MODE_BINDERS + slot;
                                call_args
                                    .iter()
                                    .find_map(|a| match *a {
                                        Arg::ModeBind { binder, access } if binder == target_b => {
                                            Some(crate::types::header::access_to_result_mode(access))
                                        }
                                        _ => None,
                                    })
                                    .unwrap_or(h.result_mode)
                            } else {
                                h.result_mode
                            };
                            res_mode == Mode::Inout
                                || (res_mode == Mode::In
                                    && (!crate::types::header::is_copy(self.s, cur_ty)
                                        || crate::types::header::is_pinned(self.s, cur_ty)))
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
            let src_place = if returns_ptr {
                Place { root: Root::Expr(derefed), fields: CoreRange::EMPTY, ty: cur_ty }
            } else {
                let tmp = self.hidden(at, cur_ty, true);
                prelude.push(self.node(Kind::Let { local: tmp, value: derefed }, self.unit(), at));
                Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: cur_ty }
            };
            return Ok(self.apply_view_steps(at, src_place, &vc.view_steps, vc.mutable, prelude));
        }
        debug_assert!(!vc.view_steps.is_empty(), "view coerce without deref steps has view steps");
        let src_place = if let Some(place) = self.place_for_view(src) {
            place
        } else {
            let val = if use_expr_raw { self.expr_raw(src)? } else { self.expr(src)? };
            let src_ty = self.ty(src)?;
            let tmp = self.hidden(at, src_ty, true);
            prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), at));
            Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: src_ty }
        };
        Ok(self.apply_view_steps(at, src_place, &vc.view_steps, vc.mutable, prelude))
    }

    /// Materializes a place for an `out []T` argument (supporting `Slice(Uninit(T)) -> Slice(T)` coercion
    /// and rvalue slices like `out dst.slice(0, k)` or `out vec.spareCapacity()`).
    fn desugar_out_slice_place(
        &mut self,
        at: NodeId,
        inner: NodeId,
        param_ty: TypeId,
        arg_ty: Option<TypeId>,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> Result<Place, String> {
        // Coerce `Slice(Uninit(E))` -> `Slice(E)` when the callee expects `out Slice(P)` where `P` is not `Uninit(_)`.
        // Use caller's concrete `E` (never callee's possibly-generic `param_ty`) so `Type::Param` cannot leak.
        if let Some(at_ty) = arg_ty
            && let (Some(slice_ent), Some(uninit_ent), Some(helper)) = (
                self.s.well_known.slice,
                self.s.well_known.uninit,
                self.s.well_known.uninit_as_out_slice,
            )
            && let Type::Nominal { entity: pe, args: pa } = self.s.types.get(param_ty)
            && *pe == slice_ent
            && !matches!(
                pa.first(),
                Some(CtValue::Type(pelem))
                    if matches!(self.s.types.get(*pelem), Type::Nominal { entity: ue, .. } if *ue == uninit_ent)
            )
            && let Type::Nominal { entity: fe, args: fa } = self.s.types.get(at_ty)
            && *fe == slice_ent
            && let Some(CtValue::Type(felem)) = fa.first()
            && let Type::Nominal { entity: ue, args: ua } = self.s.types.get(*felem)
            && *ue == uninit_ent
            && let Some(CtValue::Type(inner_elem)) = ua.first()
        {
            let inner_elem = *inner_elem;
            let out_slice_ty = self.s.types.intern(Type::Nominal {
                entity: slice_ent,
                args: Box::new([CtValue::Type(inner_elem)]),
            });
            let val = self.expr(inner)?;
            let args = self.push_args(&[Arg::Value(val)]);
            let converted = self.node(Kind::Call { f: helper, args }, out_slice_ty, at);
            let tmp = self.hidden(at, out_slice_ty, true);
            prelude.push(self.node(Kind::Let { local: tmp, value: converted }, self.unit(), at));
            return Ok(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: out_slice_ty });
        }
        if let Ok(place) = self.place(inner) {
            return Ok(place);
        }
        let val = self.expr(inner)?;
        let vty = self.ty_of(val);
        let tmp = self.hidden(at, vty, true);
        prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), at));
        Ok(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: vty })
    }

    /// Whether a fixed array is given as a slice to `out`: its elements are written, not read.
    fn fills_array(&self, array: TypeId, target: TypeId) -> bool {
        crate::check::Checker::is_slice_ty(self.s, target) && crate::check::Checker::is_array_ty(self.s, array)
    }

    fn desugar_view_coerce_inout_place(
        &mut self,
        at: NodeId,
        src: NodeId,
        vc: &crate::check::side::ViewCoerce,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> Result<Place, String> {
        if !vc.deref_steps.is_empty() {
            let derefed = self.apply_deref_steps(src, &vc.deref_steps, at, false, prelude)?;
            let cur_ty = self.ty_of(derefed);
            let deref_place = Place { root: Root::Expr(derefed), fields: CoreRange::EMPTY, ty: cur_ty };
            if vc.view_steps.is_empty() {
                // Pure safe `Deref(.inout)` coercion: pass the projected `inout Target` place directly (zero copies)!
                return Ok(deref_place);
            }
            // Chained `Deref(.inout)* -> View(.inout)+` (e.g. `&box_vec` -> `inout TensorView`):
            let view_val = self.apply_view_steps(at, deref_place, &vc.view_steps, true, prelude);
            let tmp = self.hidden(at, vc.target_ty, true);
            prelude.push(self.node(Kind::Let { local: tmp, value: view_val }, self.unit(), at));
            return Ok(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: vc.target_ty });
        }
        debug_assert!(!vc.view_steps.is_empty(), "View(.inout) coerce has view steps");
        let src_place = self.place(src)?;
        // for the check an array lent to be filled is passed as itself: the view function would count as a read of it
        if self.lenient && self.fills_array(src_place.ty, vc.target_ty) {
            return Ok(src_place);
        }
        let view_val = self.apply_view_steps(at, src_place, &vc.view_steps, true, prelude);
        let tmp = self.hidden(at, vc.target_ty, true);
        prelude.push(self.node(Kind::Let { local: tmp, value: view_val }, self.unit(), at));
        Ok(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: vc.target_ty })
    }

    pub(super) fn expr_raw(&mut self, n: NodeId) -> Result<CoreId, String> {
        if let Some(exp) = self.side.expansion(n) {
            return self.desugar_expansion(n, exp);
        }
        if let Some(&(local, ty)) = self
            .closure_state
            .as_ref()
            .and_then(|cs| cs.bubbled_clones.iter().find(|&&(node, _, _)| node == n).map(|&(_, l, ty)| (l, ty)))
            .as_ref()
        {
            return Ok(self.node(Kind::Local(local), ty, n));
        }
        let t = self.tree;
        match t.kind(n) {
            K::Paren | K::WithMode => self.expr(t.child(n, 0)),
            K::Insert => self.desugar_splice(n),
            K::Char => {
                let at = t.token(n).expect("a char literal's token");
                let ty = self.ty(n)?;
                let code = i128::from(self.tokens.get_char_literal(at) as u32);
                Ok(self.node(Kind::Int(code), ty, n))
            }
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                let ty = self.ty(n)?;
                match self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128() {
                    Some(value) => Ok(self.node(Kind::Int(value), ty, n)),
                    None => Ok(self.node(Kind::BigInt(n), ty, n)),
                }
            }
            K::Within | K::ArrayType | K::SliceType | K::VecType | K::TensorType => {
                Ok(self.node(Kind::Fold { file: self.file, node: n }, self.s.types.type_type(), n))
            }
            K::Quote => {
                let ty = self.ty(n)?;
                let body = t.child(n, 0);
                let mut splices: Vec<(NodeId, CoreId, TypeId)> = Vec::new();
                if t.kind(body) == K::Block && t.nodes(body).next().is_some() {
                    let bstart = crate::check::first(t, body).index();
                    let mut insert_nodes: SmallVec<[NodeId; 4]> = SmallVec::new();
                    let mut k = body.index();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match t.kind(cur) {
                            K::Quote | K::TokenQuote => k = crate::check::first(t, cur).index(),
                            K::Insert => {
                                insert_nodes.push(cur);
                                k = crate::check::first(t, cur).index();
                            }
                            _ => {}
                        }
                    }
                    insert_nodes.reverse();
                    for ins in insert_nodes {
                        let expr_node = t.child(ins, 0);
                        let expr_core = self.expr(expr_node)?;
                        let expr_ty = self.nodes[expr_core.0 as usize].ty;
                        splices.push((ins, expr_core, expr_ty));
                    }
                }
                let idx = self.ct_quotes.len() as u32;
                self.ct_quotes.push(super::core::CtQuoteData {
                    file: self.file,
                    body,
                    splices: splices.into_boxed_slice(),
                });
                Ok(self.node(Kind::CtQuote(idx), ty, n))
            }
            K::TokenQuote => {
                let ty = self.ty(n)?;
                let mut splices: Vec<(CoreId, TypeId)> = Vec::new();
                for ins in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    if t.kind(ins) == K::Insert {
                        let expr_node = t.child(ins, 0);
                        let expr_core = self.expr(expr_node)?;
                        let expr_ty = self.nodes[expr_core.0 as usize].ty;
                        splices.push((expr_core, expr_ty));
                    }
                }
                let idx = self.ct_token_quotes.len() as u32;
                self.ct_token_quotes.push(super::core::CtTokenQuoteData {
                    file: self.file,
                    node: n,
                    splices: splices.into_boxed_slice(),
                });
                Ok(self.node(Kind::CtTokens(idx), ty, n))
            }
            K::Interp => {
                let ty = self.ty(n)?;
                let is_ct_str = self.s.well_known.default_string.is_some_and(|e| {
                    matches!(
                        self.s.entities.header(e),
                        Some(Header::Constant(CtValue::Type(t))) if *t == ty
                    )
                });
                if is_ct_str || self.s.well_known.fmt_format.is_none() {
                    let mut args: Vec<(CoreId, TypeId)> = Vec::new();
                    for c in t.nodes(n) {
                        if t.kind(c) == K::Placeholder {
                            let expr_node = t.child(c, 0);
                            let expr_core = self.expr(expr_node)?;
                            let expr_ty = self.nodes[expr_core.0 as usize].ty;
                            args.push((expr_core, expr_ty));
                        }
                    }
                    let idx = self.ct_interps.len() as u32;
                    self.ct_interps.push(super::core::CtInterpData {
                        file: self.file,
                        node: n,
                        args: args.into_boxed_slice(),
                    });
                    Ok(self.node(Kind::CtInterp(idx), ty, n))
                } else {
                    self.desugar_runtime_interp(n, ty)
                }
            }
            // `#loc`: the place it is written
            K::HashName => {
                let ty = self.ty(n)?;
                Ok(self.loc_here(n, ty))
            }
            K::Prefix => {
                if self.ty(n).ok() == Some(self.s.types.type_type()) {
                    return Ok(self.node(Kind::Fold { file: self.file, node: n }, self.s.types.type_type(), n));
                }
                if let Some(value) = self.negative(n) {
                    let ty = self.ty(n)?;
                    return Ok(self.node(Kind::Int(value), ty, n));
                }
                if let Some(operand) = t.nodes(n).next()
                    && t.token(n).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.minus)
                {
                    if t.kind(operand) == K::Int {
                        let ty = self.ty(n)?;
                        return Ok(self.node(Kind::BigInt(n), ty, n));
                    }
                    // `-4i3`, `-128i8`, `-1i1024`: negated type-suffixed integer literal
                    if t.kind(operand) == K::Suffixed
                        && t.kind(t.child(operand, 0)) == K::Int
                        && matches!(self.side.res(operand), Resolution::None)
                    {
                        let ty = self.ty(n)?;
                        let at = t.token(t.child(operand, 0)).expect("a literal's token");
                        return match self
                            .tokens
                            .value_store
                            .get_int(&self.tokens.get_int_literal(at))
                            .to_i128()
                            .and_then(i128::checked_neg)
                        {
                            Some(value) => Ok(self.node(Kind::Int(value), ty, n)),
                            None => Ok(self.node(Kind::BigInt(n), ty, n)),
                        };
                    }
                }
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(n, n, &operands)
            }
            K::Real => {
                let ty = self.ty(n)?;
                if self.expansion_at.is_some()
                    && let Some(at) = t.token(n)
                    && let Ok(v) = self.tokens.get_token_text(at).replace('_', "").parse::<f64>()
                {
                    return Ok(self.node(Kind::Const(CtValue::float(v)), ty, n));
                }
                Ok(self.node(Kind::Real(n), ty, n))
            }
            // `e.(T)`: `e`, its type said
            K::Ascribe => self.expr(t.child(n, 0)),
            // `Path"/tmp"`: the string, typed; `sql"select 1"`: the prefix function given the string
            K::Prefixed => {
                let text = self.expr(t.child(n, 1))?;
                match self.side.res(n) {
                    Resolution::Entity(f) => {
                        let ty = self.ty(n)?;
                        let args = self.push_args(&[Arg::Value(text)]);
                        Ok(self.node(Kind::Call { f, args }, ty, n))
                    }
                    _ => Ok(text),
                }
            }
            // `5u8`: the literal, typed; `2.5ms`: the suffix function given the literal
            K::Suffixed => {
                let lit = self.expr(t.child(n, 0))?;
                match self.side.res(n) {
                    Resolution::Entity(f) => {
                        let ty = self.ty(n)?;
                        let args = self.push_args(&[Arg::Value(lit)]);
                        Ok(self.node(Kind::Call { f, args }, ty, n))
                    }
                    _ => Ok(lit),
                }
            }
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Bool(self.tokens.get_kind(at) == Tok::TrueLiteral), ty, n))
            }
            K::Unit => Ok(self.node(Kind::Unit, self.unit(), n)),
            K::Name if self.is_context_name(n) => {
                let pointer = self.context_pointer(n)?;
                let Some((context, _)) = self.s.context_types() else {
                    return Err(self.not_yet(n, "`context` without `std.context`"));
                };
                Ok(self.node(Kind::Deref(pointer), context, n))
            }
            K::Name => self.name(n),
            K::Run => {
                let inner = t.child(n, 0);
                // a `#run` that reads the function's `$` parameters ran once for this instance
                if let Some(of) = self.s.entities.instance_of(self.me)
                    && of.run.is_none()
                    && let Some(re) = self.s.entities.instance(&crate::units::entity::InstanceOf { run: Some(inner), ..(*of).clone() })
                {
                    let v = self.s.comptime.get(&re).ok_or_else(|| self.not_yet(n, "a `#run` that didn't run"))?.clone();
                    let ty = self.ty(n)?;
                    return Ok(self.node(Kind::Const(v), ty, n));
                }
                let e = self.s.entities.computed(self.file, inner).ok_or_else(|| self.not_yet(n, "`#run` in a quote"))?;
                let v = self.s.comptime.get(&e).ok_or_else(|| self.not_yet(n, "a `#run` that didn't run"))?.clone();
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Const(v), ty, n))
            }
            K::Tuple => {
                let mut elems = SmallVec::<[CoreId; 4]>::new();
                for e in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                    let v = self.expr(e)?;
                    elems.push(self.consume_moved(v, e));
                }
                let ty = self.ty(n)?;
                let elems = self.push_items(&elems);
                Ok(self.node(Kind::Tuple(elems), ty, n))
            }
            K::Array => {
                let ty = self.ty(n)?;
                // Generalized 1D / N-D `Tensor(T, Dims)` literal (`[2, 4]f32`, `[?, ?]f32`, `[2, ?, 3]i32`):
                // flatten row-major elements into a `Slice(T)` and invoke `Tensor.fromSlice(flat, ...dynDims)`.
                if let Some(tensor_e) = self.s.tensor_entity()
                    && let Type::Nominal { entity, args } = self.s.types.get(ty).clone()
                    && entity == tensor_e
                    && let [CtValue::Type(elem_ty), CtValue::Array(dim_vals)] = &args[..]
                    && !dim_vals.is_empty()
                {
                    let slice_e = self
                        .s
                        .well_known
                        .slice
                        .ok_or_else(|| self.not_yet(n, "`Tensor` literal without `Slice`"))?;
                    let from_slice = self
                        .s
                        .tensor_from_slice_entity()
                        .ok_or_else(|| self.not_yet(n, "`Tensor` literal without `Tensor.fromSlice`"))?;
                    let dims: SmallVec<[i64; 4]> = dim_vals
                        .iter()
                        .map(|d| match *d {
                            CtValue::Int(v) => v as i64,
                            _ => -1,
                        })
                        .collect();
                    let mut shape: SmallVec<[u64; 4]> = dims.iter().map(|&d| if d >= 0 { d as u64 } else { 0 }).collect();
                    let mut flat_elems = SmallVec::<[CoreId; 16]>::new();

                    fn flatten_tensor_array(
                        ds: &mut Desugarer<'_>,
                        node: NodeId,
                        rank: usize,
                        axis: usize,
                        shape: &mut [u64],
                        flat: &mut SmallVec<[CoreId; 16]>,
                    ) -> Result<(), String> {
                        let items: SmallVec<[NodeId; 8]> = ds.tree.nodes(node).collect();
                        if shape[axis] == 0 {
                            shape[axis] = items.len() as u64;
                        }
                        if axis + 1 == rank {
                            for e in items {
                                let v = ds.expr(e)?;
                                flat.push(ds.consume_moved(v, e));
                            }
                        } else {
                            for sub in items {
                                flatten_tensor_array(ds, sub, rank, axis + 1, shape, flat)?;
                            }
                        }
                        Ok(())
                    }

                    flatten_tensor_array(self, n, dims.len(), 0, &mut shape, &mut flat_elems)?;
                    let slice_ty = self.s.types.intern(Type::Nominal {
                        entity: slice_e,
                        args: Box::new([CtValue::Type(*elem_ty)]),
                    });
                    let total_len = flat_elems.len() as u64;
                    let array = if flat_elems.is_empty() {
                        None
                    } else {
                        let arr_ty = match self.s.well_known.fixed_array {
                            Some(fa) => self.s.types.intern(Type::Nominal {
                                entity: fa,
                                args: Box::new([CtValue::Type(*elem_ty), CtValue::Int(i128::from(total_len))]),
                            }),
                            None => self.s.types.intern(Type::Array {
                                elem: *elem_ty,
                                len: CtValue::Int(i128::from(total_len)),
                            }),
                        };
                        let items = self.push_items(&flat_elems);
                        Some(self.node(Kind::Array(items), arr_ty, n))
                    };
                    let slice_val = self.node(Kind::SliceFromArray { array, elem_ty: *elem_ty, len: total_len }, slice_ty, n);
                    let usize_ty = self.s.types.intern(Type::Index { signed: false });
                    let mut dyn_items = SmallVec::<[CoreId; 4]>::new();
                    for (ax, &d) in dims.iter().enumerate() {
                        if d < 0 {
                            dyn_items.push(self.node(Kind::Int(i128::from(shape[ax])), usize_ty, n));
                        }
                    }
                    let dyn_count = dyn_items.len() as u64;
                    let dyn_arr_ty = match self.s.well_known.fixed_array {
                        Some(fa) => self.s.types.intern(Type::Nominal {
                            entity: fa,
                            args: Box::new([CtValue::Type(usize_ty), CtValue::Int(i128::from(dyn_count))]),
                        }),
                        None => self.s.types.intern(Type::Array {
                            elem: usize_ty,
                            len: CtValue::Int(i128::from(dyn_count)),
                        }),
                    };
                    let dyn_items_range = self.push_items(&dyn_items);
                    let dyn_arr_val = self.node(Kind::Array(dyn_items_range), dyn_arr_ty, n);
                    let call_args = self.push_args(&[Arg::Value(slice_val), Arg::Value(dyn_arr_val)]);
                    return Ok(self.node(Kind::Call { f: from_slice, args: call_args }, ty, n));
                }
                let is_fixed = matches!(
                    self.s.types.get(ty),
                    Type::Array { .. }
                ) || matches!(
                    self.s.types.get(ty),
                    Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.fixed_array
                ) || matches!(
                    self.s.types.get(ty),
                    Type::Int { lanes, scalable: false, .. }
                        | Type::Float { lanes, scalable: false, .. }
                        | Type::Mask { lanes, scalable: false }
                        if *lanes > 1
                );
                let mut elems = SmallVec::<[CoreId; 4]>::new();
                for e in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    let v = self.expr(e)?;
                    elems.push(self.consume_moved(v, e));
                }
                if is_fixed {
                    let elems = self.push_items(&elems);
                    return Ok(self.node(Kind::Array(elems), ty, n));
                }
                let slice_elem = match self.s.types.get(ty) {
                    Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.slice => match &args[..] {
                        [CtValue::Type(elem)] => Some(*elem),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(elem_ty) = slice_elem {
                    let len = elems.len() as u64;
                    let array = if elems.is_empty() {
                        None
                    } else {
                        let arr_ty = match self.s.well_known.fixed_array {
                            Some(fa) => self.s.types.intern(Type::Nominal {
                                entity: fa,
                                args: Box::new([CtValue::Type(elem_ty), CtValue::Int(i128::from(len))]),
                            }),
                            None => self.s.types.intern(Type::Array { elem: elem_ty, len: CtValue::Int(i128::from(len)) }),
                        };
                        let items = self.push_items(&elems);
                        Some(self.node(Kind::Array(items), arr_ty, n))
                    };
                    return Ok(self.node(Kind::SliceFromArray { array, elem_ty, len }, ty, n));
                }
                let vec_elem = self.s.vec_entity().and_then(|vec_e| match self.s.types.get(ty) {
                    Type::Nominal { entity, args } if *entity == vec_e => match &args[..] {
                        [CtValue::Type(elem)] => Some(*elem),
                        _ => None,
                    },
                    _ => None,
                });
                if let Some(elem_ty) = vec_elem {
                    let slice_e = self
                        .s
                        .well_known
                        .slice
                        .ok_or_else(|| self.not_yet(n, "`Vec` literal without `Slice`"))?;
                    let from_slice = self
                        .s
                        .vec_from_slice_entity()
                        .ok_or_else(|| self.not_yet(n, "`Vec` literal without `Vec.fromSlice`"))?;
                    let slice_ty = self.s.types.intern(Type::Nominal {
                        entity: slice_e,
                        args: Box::new([CtValue::Type(elem_ty)]),
                    });
                    let len = elems.len() as u64;
                    let array = if elems.is_empty() {
                        None
                    } else {
                        let arr_ty = match self.s.well_known.fixed_array {
                            Some(fa) => self.s.types.intern(Type::Nominal {
                                entity: fa,
                                args: Box::new([CtValue::Type(elem_ty), CtValue::Int(i128::from(len))]),
                            }),
                            None => self.s.types.intern(Type::Array { elem: elem_ty, len: CtValue::Int(i128::from(len)) }),
                        };
                        let items = self.push_items(&elems);
                        Some(self.node(Kind::Array(items), arr_ty, n))
                    };
                    let slice_val = self.node(Kind::SliceFromArray { array, elem_ty, len }, slice_ty, n);
                    let call_args = self.push_args(&[Arg::Value(slice_val)]);
                    return Ok(self.node(Kind::Call { f: from_slice, args: call_args }, ty, n));
                }
                Err(self.not_yet(n, "`Array`"))
            }
            K::Dict => {
                let ty = self.ty(n)?;
                if ty == self.s.types.type_type() {
                    return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
                }
                let entries: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
                let entry_count = entries.iter().filter(|&&e| t.kind(e) == K::Entry).count();
                if entry_count == 0 {
                    let dict_new = self
                        .s
                        .dict_new_entity()
                        .ok_or_else(|| self.not_yet(n, "`Dict` literal without `Dict.new`"))?;
                    return Ok(self.node(Kind::Call { f: dict_new, args: CoreRange::EMPTY }, ty, n));
                }
                let new_call = if let Some(dict_with_cap) = self.s.dict_with_capacity_entity() {
                    let usize_ty = self.s.types.intern(Type::Index { signed: false });
                    let cap_val = self.node(Kind::Int(entry_count as i128), usize_ty, n);
                    let cap_args = self.push_args(&[Arg::Value(cap_val)]);
                    self.node(Kind::Call { f: dict_with_cap, args: cap_args }, ty, n)
                } else {
                    let dict_new = self
                        .s
                        .dict_new_entity()
                        .ok_or_else(|| self.not_yet(n, "`Dict` literal without `Dict.new`"))?;
                    self.node(Kind::Call { f: dict_new, args: CoreRange::EMPTY }, ty, n)
                };
                let dict_insert = self
                    .s
                    .dict_insert_entity()
                    .ok_or_else(|| self.not_yet(n, "`Dict` literal without `Dict.insert`"))?;
                let opt_val_ty = self
                    .s
                    .well_known
                    .option
                    .and_then(|opt| match self.s.types.get(ty) {
                        Type::Nominal { args, .. } if args.len() == 2 => Some(self.s.types.intern(Type::Nominal {
                            entity: opt,
                            args: Box::new([args[1].clone()]),
                        })),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unit());
                let tmp = self.hidden(n, ty, true);
                let mut stmts = SmallVec::<[CoreId; 8]>::new();
                stmts.push(self.node(Kind::Let { local: tmp, value: new_call }, self.unit(), n));
                for e in entries {
                    if t.kind(e) != K::Entry {
                        continue;
                    }
                    let (kn, vn) = t.children2(e);
                    let kv = self.expr(kn)?;
                    let vv = self.expr(vn)?;
                    let call_args = self.push_args(&[
                        Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty }),
                        Arg::Value(kv),
                        Arg::Value(vv),
                    ]);
                    let ins = self.node(Kind::Call { f: dict_insert, args: call_args }, opt_val_ty, e);
                    stmts.push(ins);
                }
                let result = self.node(Kind::Local(tmp), ty, n);
                let stmts = self.push_items(&stmts);
                Ok(self.node(Kind::Block { stmts, value: Some(result) }, ty, n))
            }
            // `.blue`: a variant with no payload, of the enum it was given
            K::ImplicitMember => {
                let ty = self.ty(n)?;
                // a variant of a parameter's choice (`v: i32 | .wrap`) is no value at run time
                if ty == self.unit() {
                    return Ok(self.node(Kind::Unit, ty, n));
                }
                let name = t
                    .tokens(n)
                    .find(|&at| matches!(self.tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier))
                    .map(|at| self.tokens.get_identifier(at));
                let index = name.and_then(|name| self.variant_index(ty, name));
                let index = index.ok_or_else(|| self.not_yet(n, "a `.name` that is no variant"))?;
                Ok(self.node(Kind::Variant { index, payload: CoreRange::EMPTY }, ty, n))
            }
            K::Block => {
                if matches!(self.ty(n).ok().map(|ty| self.s.types.get(ty)), Some(Type::Fn { .. } | Type::SomeFn { .. })) {
                    self.desugar_closure(n)
                } else {
                    self.block(n)
                }
            }
            K::Closure | K::MoveClosure | K::Fn => self.desugar_closure(n),
            K::PositionalParam => {
                let idx = self.positional_index(n);
                let ty = self.ty(n)?;
                // Param 0 of every closure is `%env: !llvm.ptr`, so `$0` is Param(1), `$1` is Param(2), ...
                Ok(self.node(Kind::Param(1 + idx), ty, n))
            }
            // `$err`: the error the innermost `??` holds
            K::Binder if self.errors.last().is_some() => {
                let ty = self.ty(n)?;
                let local = *self.errors.last().expect("checked");
                Ok(self.node(Kind::Local(local), ty, n))
            }
            K::Unsafe | K::Scoped => self.block(t.contained(n)),
            K::Binary => self.binary(n),
            K::Call => self.call(n),
            K::Str => self.string(n),
            K::StructLit | K::ImplicitStruct => self.struct_value(n),
            K::KeyPath => self.keypath(n),
            K::Index => self.index(n),
            K::Postfix => self.postfix(n),
            K::Member => self.member(n),
            K::Is | K::NotIs => self.is(n),
            K::Form => match t.builtin_form(n) {
                Some(BuiltinForm::IrSnippet) => self.ir_snippet(n),
                Some(BuiltinForm::If | BuiltinForm::CtIf) => self.if_chain(n),
                Some(BuiltinForm::Match) => self.match_(n),
                Some(BuiltinForm::While) => {
                    let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                    // (a `while` declared with other parts than the standard one has)
                    let &[first, cond, checks, body] = captures.as_slice() else {
                        return Err(self.not_yet(n, "a `while` form of another shape"));
                    };
                    self.while_loop(n, Some(first), Some(cond), Some(checks), body)
                }
                Some(BuiltinForm::Loop) => {
                    let captures: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                    let checks = (captures.len() > 1).then(|| captures[0]);
                    self.while_loop(n, None, None, checks, captures[captures.len() - 1])
                }
                Some(BuiltinForm::For) => self.for_loop(n),
                Some(BuiltinForm::ForParallel) => self.for_parallel(n),
                Some(BuiltinForm::ForReduce) => self.for_reduce(n),
                Some(BuiltinForm::CtContinue | BuiltinForm::CtBreak) => {
                    Ok(self.node(Kind::Unit, self.unit(), n))
                }
                Some(BuiltinForm::CtMatch | BuiltinForm::CtFor) => {
                    if let Some(exp) = self.side.expansion(n) {
                        self.desugar_expansion(n, exp)
                    } else {
                        Ok(self.node(Kind::Unit, self.unit(), n))
                    }
                }
                _ => {
                    if let Some(exp) = self.side.expansion(n) {
                        self.desugar_expansion(n, exp)
                    } else {
                        Err(self.not_yet(n, "this form"))
                    }
                }
            },
            K::Capture => self.expr(t.child(n, 0)),
            K::Attributed => {
                let tc = self.parse_call_tailcall_attr(t.child(n, 0));
                let inner = self.expr(t.child(n, 1))?;
                if tc != crate::types::header::TailCallMode::Default {
                    self.call_tailcalls.push((inner, tc));
                }
                Ok(inner)
            }
            K::Directive => Ok(self.node(Kind::Unit, self.unit(), n)),
            K::Var | K::Const | K::Discard | K::Return | K::Yield | K::Break | K::Continue | K::Labeled | K::Assign => self.stmt(n),
            kind => Err(self.not_yet(n, &format!("`{}`", kind.name()))),
        }
    }

    /// Parses `@tailcall`, `@tailcall(always)`/`@tailcall(must)`, `@tailcall(hint)`, or `@tailcall(never)`
    /// attached to an expression via `K::Attributed`.
    fn parse_call_tailcall_attr(&self, attrs: NodeId) -> crate::types::header::TailCallMode {
        use crate::types::header::TailCallMode;
        let t = self.tree;
        let toks = self.tokens;
        let c = &self.s.common;
        let attr_iter = if t.kind(attrs) == K::Attrs {
            t.nodes(attrs).collect::<SmallVec<[NodeId; 2]>>()
        } else if t.kind(attrs) == K::Attr {
            smallvec::smallvec![attrs]
        } else {
            return TailCallMode::Default;
        };
        for attr in attr_iter {
            if t.kind(attr) != K::Attr {
                continue;
            }
            let head = t.child(attr, 0);
            let is_tc = t
                .token(head)
                .filter(|&tk| toks.get_kind(tk) == Tok::Identifier)
                .is_some_and(|tk| toks.get_identifier(tk) == c.tailcall);
            if !is_tc {
                continue;
            }
            let args: SmallVec<[NodeId; 2]> = t.nodes(attr).skip(1).collect();
            if args.is_empty() {
                return TailCallMode::Hint;
            }
            let arg = args[0];
            let ident = match t.kind(arg) {
                K::Name => t
                    .token(arg)
                    .filter(|&tk| toks.get_kind(tk) == Tok::Identifier)
                    .map(|tk| toks.get_identifier(tk)),
                K::ImplicitMember => t
                    .tokens(arg)
                    .find(|&tk| toks.get_kind(tk) == Tok::Identifier)
                    .map(|tk| toks.get_identifier(tk)),
                _ => None,
            };
            return match ident {
                Some(id) if id == c.always || id == c.must => TailCallMode::Always,
                Some(id) if id == c.never => TailCallMode::Never,
                Some(id) if id == c.hint => TailCallMode::Hint,
                _ => TailCallMode::Default,
            };
        }
        TailCallMode::Default
    }

    /// A name read: a local, a parameter, or a constant's value.
    fn name(&mut self, n: NodeId) -> Result<CoreId, String> {
        if let Some(exp) = self.side.expansion(n) {
            return self.desugar_expansion(n, exp);
        }
        if let Some(&(local, ty)) = self
            .closure_state
            .as_ref()
            .and_then(|cs| cs.bubbled_clones.iter().find(|&&(node, _, _)| node == n).map(|&(_, l, ty)| (l, ty)))
            .as_ref()
        {
            return Ok(self.node(Kind::Local(local), ty, n));
        }
        let ty = self.ty(n)?;
        match self.side.res(n) {
            Resolution::Local(decl) => {
                if self.tree.kind(decl) == K::Capture {
                    return Ok(self.loc_here(self.tree.child(decl, 0), ty));
                }
                if let Some(sl) = self.side.static_local(decl) {
                    Ok(self.node(Kind::Global(super::core::GlobalRef::Local { file: self.file, node: decl }), sl.ty, n))
                } else if let Some((ptr_local, elem_ty)) = self.lookup_ref_local(decl) {
                    let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem_ty });
                    let p = self.node(Kind::Local(ptr_local), ptr_ty, n);
                    Ok(self.node(Kind::Deref(p), elem_ty, n))
                } else if let Some(l) = self.lookup_local(decl) {
                    Ok(self.node(Kind::Local(l), ty, n))
                } else if let Some((p_idx, _)) = self.lookup_closure_param(decl) {
                    Ok(self.node(Kind::Param(p_idx), ty, n))
                } else if let Some((cap_local, cap_ty, by_ref)) =
                    self.capture_outer(super::OuterKey::Local(self.current_scope, decl), n)
                {
                    if by_ref {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                        let p = self.node(Kind::Local(cap_local), ptr_ty, n);
                        Ok(self.node(Kind::Deref(p), cap_ty, n))
                    } else {
                        Ok(self.node(Kind::Local(cap_local), cap_ty, n))
                    }
                } else if self.closure_state.is_none()
                    && let Some(i) = self.param_of(decl)
                {
                    // the receiver (`self`), declared in the parameters
                    Ok(self.node(Kind::Param(i), ty, n))
                } else if ty == self.unit() {
                    Ok(self.node(Kind::Unit, ty, n))
                } else {
                    Err(self.not_yet(n, "a local declared where this can't see it"))
                }
            }
            Resolution::Param(i) => {
                if let Some(&(_, binding)) = self.active_inline_params.iter().find(|&&(k, _)| k == i) {
                    match binding {
                        super::InlineParam::Local(l, lty) => Ok(self.node(Kind::Local(l), lty, n)),
                        super::InlineParam::Place(p) => {
                            let mut cur = match p.root {
                                Root::Local(l) => self.node(Kind::Local(l), p.ty, n),
                                Root::Param(pi) => self.node(Kind::Param(pi), p.ty, n),
                                Root::Global(g) => self.node(Kind::Global(g), p.ty, n),
                                Root::Expr(e) => e,
                            };
                            let mut cur_ty = p.ty;
                            let pfields: SmallVec<[IdentifierId; 4]> =
                                self.fields[p.fields.as_usize_range()].into();
                            for fname in pfields {
                                let next_ty = self.field_type(cur_ty, fname).unwrap_or(cur_ty);
                                cur = self.node(Kind::Field { base: cur, name: fname }, next_ty, n);
                                cur_ty = next_ty;
                            }
                            Ok(cur)
                        }
                    }
                } else if self.closure_state.is_some() {
                    if let Some((cap_local, cap_ty, by_ref)) =
                        self.capture_outer(super::OuterKey::Param(i), n)
                    {
                        if by_ref {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let p = self.node(Kind::Local(cap_local), ptr_ty, n);
                            Ok(self.node(Kind::Deref(p), cap_ty, n))
                        } else {
                            Ok(self.node(Kind::Local(cap_local), cap_ty, n))
                        }
                    } else {
                        Err(self.not_yet(n, "captured outer parameter"))
                    }
                } else {
                    Ok(self.node(Kind::Param(i), ty, n))
                }
            }
            Resolution::Entity(e) => match self.header(e) {
                Some(Header::Constant(v @ CtValue::Type(_))) if ty == self.s.types.type_type() => {
                    Ok(self.node(Kind::Const(v.clone()), ty, n))
                }
                _ if ty == self.s.types.type_type()
                    && (matches!(self.s.entities.get(e).kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
                        // a trait however it is written (`Copy` is a `fn.trait`)
                        || crate::types::traits::is_trait(self.s.entities.get(e).kind)) =>
                {
                    let nom = self.s.entities.nominal_type(e, &self.s.types);
                    Ok(self.node(Kind::Const(CtValue::Type(nom)), ty, n))
                }
                Some(Header::Constant(v)) if !matches!(v, CtValue::Type(_) | CtValue::Function(_) | CtValue::Module(_)) => {
                    Ok(self.node(Kind::Const(v.clone()), ty, n))
                }
                Some(Header::Function(h)) if !h.has_generic_params => {
                    Ok(self.node(Kind::Const(CtValue::Function(e)), ty, n))
                }
                Some(Header::Variable(vh)) => {
                    Ok(self.node(Kind::Global(super::core::GlobalRef::Entity(e)), vh.ty, n))
                }
                _ => Err(self.not_yet(n, "a global, or a constant that isn't a value, read as a value")),
            },
            Resolution::None => {
                if ty == self.s.types.type_type() {
                    return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
                }
                if self.is_const_value_binder(n)
                    || crate::names::scope::visible_ident_resolvers(&self.s.sources, &self.s.entities, self.file)
                        .is_ok_and(|r| !r.is_empty())
                {
                    return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
                }
                Err(self.not_yet(n, "a name the checker left unresolved"))
            }
        }
    }

    /// `a + b`; `a += b` is `a = a + b`, with `+` the function the checker chose; `a && b` and `a || b` read `b` only when
    /// it decides.
    fn binary(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        let id = self.ident(n);
        let c = &self.s.common;
        if id == Some(c.coalesce) && operands.len() == 2 {
            return self.coalesce(n, operands[0], operands[1]);
        }
        if (id == Some(c.and_and) || id == Some(c.or_or)) && operands.len() == 2 {
            let ty = self.ty(n)?;
            if let Some((links, negated)) = self.binding_links(n) {
                return self.bool_chain(&links, negated, n);
            }
            let c = &self.s.common;
            let (a, b) = (self.expr(operands[0])?, self.expr(operands[1])?);
            let and = id == Some(c.and_and);
            let fixed = self.node(Kind::Bool(!and), ty, n);
            let (then, otherwise) = if and { (b, fixed) } else { (fixed, b) };
            return Ok(self.node(Kind::If { cond: a, then, otherwise: Some(otherwise) }, ty, n));
        }
        // `T ! E`: type shorthand folded at compile time
        if self.ty(n).ok() == Some(self.s.types.type_type()) {
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, self.s.types.type_type(), n));
        }
        // `T == i32`: types compared (`Kind::TypeCmp` lowers to `i64` cmp in comptime VM mode, or folds per instance)
        if (id == Some(c.eq_eq) || id == Some(c.not_eq))
            && operands.len() == 2
            && operands.iter().all(|&o| self.ty(o).ok() == Some(self.s.types.type_type()))
        {
            let ty = self.ty(n)?;
            if let (Ok(lhs), Ok(rhs)) = (self.expr(operands[0]), self.expr(operands[1])) {
                return Ok(self.node(Kind::TypeCmp { lhs, rhs, eq: id == Some(c.eq_eq) }, ty, n));
            }
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
        }
        // Payload-less enum equality (`target().os == .linux`, `a != b`): compared directly by tag.
        if (id == Some(c.eq_eq) || id == Some(c.not_eq))
            && self.side.res(n) == Resolution::None
            && operands.len() == 2
            && let Ok(lhs_ty) = self.ty(operands[0])
            && let Type::Nominal { entity, .. } = *self.s.types.get(lhs_ty)
            && self.s.entities.get(entity).kind == EntityKind::Enum
            && let Some(Header::Enum(h)) = self.header(entity)
            && h.variants.iter().all(|v| v.payload.is_empty())
        {
            let ty = self.ty(n)?;
            let is_eq = id == Some(c.eq_eq);
            if h.variants.len() <= 1 {
                let _ = self.expr(operands[0])?;
                let _ = self.expr(operands[1])?;
                return Ok(self.node(Kind::Bool(is_eq), ty, n));
            }
            let a = self.expr(operands[0])?;
            let b = self.expr(operands[1])?;
            let eq = self.node(Kind::Compare { op: super::core::Cmp::Eq, a, b }, ty, n);
            return Ok(if is_eq { eq } else { self.node(Kind::Not(eq), ty, n) });
        }
        // Zero-alloc compound assignment detection: only check trailing `=` when the resolved function has a different name.
        let compound = match (id, self.side.res(n)) {
            (Some(op_id), Resolution::Entity(f)) if self.s.entities.get(f).name != Some(op_id) => {
                self.s.stores.identifiers().get(op_id).ends_with('=')
            }
            _ => false,
        };
        if !compound {
            // In a generic template body (not an instance), an operator on an open `Type::Param`
            // (whether deferred with `Resolution::None` or resolved to a generic `fn.op` in stdlib)
            // emits `Kind::GenOp` so eligible generic functions lower directly to DIL's `gen` dialect.
            if operands.len() == 2
                && self.s.entities.instance_of(self.me).is_none()
                && self.h.has_generic_params
                && let Some(op_id) = id
            {
                let int_zero_or_one = |node: NodeId| -> Option<i128> {
                    if t.kind(node) == K::Int
                        && self.ty(node).map_or(true, |ty| {
                            ty == self.s.types.deferred()
                                || matches!(self.s.types.get(ty), Type::Param { owner, .. } if *owner == self.me)
                        })
                    {
                        let text = self.tokens.get_token_text(t.token(node)?);
                        match text.as_ref() {
                            "0" => Some(0),
                            "1" => Some(1),
                            _ => None,
                        }
                    } else {
                        None
                    }
                };
                let l_lit = int_zero_or_one(operands[0]);
                let r_lit = int_zero_or_one(operands[1]);
                let raw_l_ok = l_lit.is_some()
                    || self.ty(operands[0]).is_ok_and(|ty| {
                        ty == self.s.types.deferred()
                            || matches!(self.s.types.get(ty), Type::Param { owner, .. } if *owner == self.me)
                    });
                let raw_r_ok = r_lit.is_some()
                    || self.ty(operands[1]).is_ok_and(|ty| {
                        ty == self.s.types.deferred()
                            || matches!(self.s.types.get(ty), Type::Param { owner, .. } if *owner == self.me)
                    });
                if raw_l_ok && raw_r_ok && !(l_lit.is_some() && r_lit.is_some()) {
                    use super::core::GenOp;
                    let op_text = self.s.stores.identifiers().get(op_id);
                    let gen_op = match op_text {
                        "+%" => Some((GenOp::Add, false)),
                        "-%" => Some((GenOp::Sub, false)),
                        "*%" => Some((GenOp::Mul, false)),
                        "+" => Some((GenOp::CheckedAdd, false)),
                        "-" => Some((GenOp::CheckedSub, false)),
                        "*" => Some((GenOp::CheckedMul, false)),
                        "&" => Some((GenOp::And, false)),
                        "|" => Some((GenOp::Or, false)),
                        "^" => Some((GenOp::Xor, false)),
                        "==" => Some((GenOp::Eq, true)),
                        "!=" => Some((GenOp::Ne, true)),
                        "<" => Some((GenOp::Lt, true)),
                        "<=" => Some((GenOp::Le, true)),
                        ">" => Some((GenOp::Gt, true)),
                        ">=" => Some((GenOp::Ge, true)),
                        _ => None,
                    };
                    if let Some((op, is_cmp)) = gen_op {
                        let pair = match (l_lit, r_lit) {
                            (None, None) => {
                                let lhs = self.expr(operands[0])?;
                                let rhs = self.expr(operands[1])?;
                                let lty = self.ty_of(lhs);
                                let rty = self.ty_of(rhs);
                                (lty == rty
                                    && matches!(self.s.types.get(lty), Type::Param { owner, .. } if *owner == self.me))
                                .then_some((lhs, rhs, lty))
                            }
                            (None, Some(v)) => {
                                let lhs = self.expr(operands[0])?;
                                let lty = self.ty_of(lhs);
                                matches!(self.s.types.get(lty), Type::Param { owner, .. } if *owner == self.me)
                                    .then(|| (lhs, self.node(Kind::Int(v), lty, operands[1]), lty))
                            }
                            (Some(v), None) => {
                                let rhs = self.expr(operands[1])?;
                                let rty = self.ty_of(rhs);
                                matches!(self.s.types.get(rty), Type::Param { owner, .. } if *owner == self.me)
                                    .then(|| (self.node(Kind::Int(v), rty, operands[0]), rhs, rty))
                            }
                            (Some(_), Some(_)) => None,
                        };
                        if let Some((lhs, rhs, pty)) = pair {
                            let res_ty = if is_cmp {
                                self.s.types.intern(Type::Int { bits: 1, lanes: 1, signed: false, scalable: false })
                            } else {
                                pty
                            };
                            return Ok(self.node(Kind::GenOp { op, lhs, rhs }, res_ty, n));
                        }
                    }
                }
            }
            return self.call_resolved(n, n, &operands);
        }
        let mut place = if self.in_reduce
            && t.kind(super::strip_parens(t, operands[0])) == K::Name
            && let Resolution::Local(decl) = self.side.res(super::strip_parens(t, operands[0]))
            && let Some(&(_, _, contrib_local, _, rty)) =
                self.parallel_reduces.iter().rev().find(|&&(d, _, _, _, _)| d == decl)
        {
            Place { root: Root::Local(contrib_local), fields: CoreRange::EMPTY, ty: rty }
        } else {
            self.place(operands[0])?
        };
        let mut prelude = SmallVec::<[CoreId; 2]>::new();
        if let Root::Expr(e) = place.root {
            // Evaluate `Root::Expr` once (`m[f()] += 1`, `p.* += 1`) into a hidden pointer local
            // so neither the projection call nor any side-effectful index runs twice.
            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: place.ty });
            let addr = self.node(Kind::AddrOf(e), ptr_ty, operands[0]);
            let tmp = self.hidden(operands[0], ptr_ty, false);
            prelude.push(self.node(Kind::Let { local: tmp, value: addr }, self.unit(), operands[0]));
            let tmp_read = self.node(Kind::Local(tmp), ptr_ty, operands[0]);
            let deref = self.node(Kind::Deref(tmp_read), place.ty, operands[0]);
            place.root = Root::Expr(deref);
        }
        let read = self.read_place(&place, operands[0]);
        let place_ty = self.ty_of(read);
        let Resolution::Entity(f) = self.side.res(n) else { unreachable!("a compound operator resolves") };
        let rhs = self.expr(operands[1])?;
        let args = self.push_args(&[Arg::Value(read), Arg::Value(rhs)]);
        let value = self.node(Kind::Call { f, args }, place_ty, n);
        let assign = self.node(Kind::Assign { place, value }, self.unit(), n);
        if prelude.is_empty() {
            Ok(assign)
        } else {
            prelude.push(assign);
            let stmts = self.push_items(&prelude);
            Ok(self.node(Kind::Block { stmts, value: None }, self.unit(), n))
        }
    }

    /// `f(a, b)`, `a.f(b)`, `.some(x)`, `Shape.circle(r)`: the function the checker chose, with the receiver first for a
    /// method; a variant with its payload.
    fn call(&mut self, n: NodeId) -> Result<CoreId, String> {
        // (a callee spliced in twice has two: the latest is its own)
        if let Some(&(_, local)) = self.olds.iter().rev().find(|&&(call, _)| call == n) {
            let ty = self.locals[local.0 as usize].ty;
            return Ok(self.node(Kind::Local(local), ty, n));
        }
        let t = self.tree;
        let callee = t.child(n, 0);
        // `#known(p)`: compile-time boolean decided per instance (true when baked/constant, false at runtime).
        if t.kind(callee) == K::HashName
            && t.tokens(callee).any(|tok| {
                self.tokens.get_kind(tok) == Tok::Identifier
                    && self.s.stores.identifiers().get(self.tokens.get_identifier(tok)) == "known"
            })
        {
            let ty = self.ty(n)?;
            let is_known = self.side.known(n).unwrap_or_else(|| {
                t.nodes(n).nth(1).is_some_and(|mut arg| {
                    while t.kind(arg) == K::Paren {
                        arg = t.child(arg, 0);
                    }
                    match self.side.res(arg) {
                        Resolution::Param(idx) => self.inst_consts.iter().any(|&(k, _)| k == idx),
                        _ => matches!(t.kind(arg), K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit),
                    }
                })
            });
            return Ok(self.node(Kind::Bool(is_known), ty, n));
        }
        // Partial-application call (`f(1, _)`, `f(_, a, ..)`, `f(a, .., b = 4)`, `obj.m(1, ..)`, `fn_val(1, ..)`).
        if self.expanding_curried == Some(n)
            && let Some(plan) = self.side.partial_call(n).cloned()
        {
            return self.desugar_partial_call(n, callee, &plan);
        }
        // Virtual dispatch call through `DynDispatch(Tr)` (`d.area()`, `d.add(5)`)
        if let Some(DynInfo::Call { trait_entity, slot, param_modes, result, .. }) = self.side.dyn_op(n).cloned() {
            let base = t.child(callee, 0);
            let receiver = self.expr(base)?;
            let amp = self.s.common.amp;
            let mut out = SmallVec::<[Arg; 4]>::new();
            let mut prelude = SmallVec::<[CoreId; 2]>::new();
            for (idx, a) in t.nodes(n).skip(1).collect::<SmallVec<[NodeId; 4]>>().into_iter().enumerate() {
                let a = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                let inner = strip_ref(t, self.tokens, amp, a);
                let p_mode = param_modes.get(idx).copied().unwrap_or(Mode::Default);
                let arg_ty = self.ty(inner).ok();
                let is_pinned = arg_ty.is_some_and(|at| crate::types::header::is_pinned(self.s, at));
                if matches!(p_mode, Mode::Inout | Mode::Out) || inner != a {
                    out.push(Arg::Place(self.place(inner)?));
                } else if is_pinned {
                    if let Some(place) = self.place_for_pinned(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        let aty = arg_ty.unwrap_or_else(|| self.unit());
                        let val = self.expr(inner)?;
                        let tmp = self.hidden(a, aty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                    }
                } else if p_mode == Mode::Move {
                    let val = self.expr(inner)?;
                    out.push(Arg::Value(self.consume_moved(val, a)));
                } else {
                    out.push(Arg::Value(self.expr(inner)?));
                }
            }
            let args = self.push_args(&out);
            let outs = param_modes.iter().take(64).enumerate().fold(0, |bits, (i, &m)| bits | (u64::from(m == Mode::Out) << i));
            let call = self.node(Kind::DynCall { receiver, trait_entity, slot, args, outs }, result, n);
            if prelude.is_empty() {
                return Ok(call);
            }
            let stmts = self.push_items(&prelude);
            return Ok(self.node(Kind::Block { stmts, value: Some(call) }, result, n));
        }
        // a variant: `.some(x)`, `Shape.circle(r)`
        let variant_name = match t.kind(callee) {
            K::ImplicitMember => t
                .tokens(callee)
                .find(|&at| matches!(self.tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier))
                .map(|at| self.tokens.get_identifier(at)),
            K::Member if self.side.ty(t.child(callee, 0)) == Some(self.s.types.type_type()) && !matches!(self.side.res(n), Resolution::Entity(_)) => {
                self.ident(t.child(callee, 1))
            }
            _ => None,
        };
        if let Some(name) = variant_name
            && let Ok(ty) = self.ty(n)
            && let Some(index) = self.variant_index(ty, name)
        {
            let mut payload = SmallVec::<[CoreId; 3]>::new();
            for a in t.nodes(n).skip(1).collect::<SmallVec<[NodeId; 3]>>() {
                let a = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                let v = self.expr(a)?;
                payload.push(self.consume_moved(v, a));
            }
            let payload = self.push_items(&payload);
            return Ok(self.node(Kind::Variant { index, payload }, ty, n));
        }
        // `builtin.assert(cond, msg?)` and `builtin.panic(msg?)` -> `Kind::Assert` / `Kind::Panic`.
        if t.kind(callee) == K::Member
            && t.kind(t.child(callee, 0)) == K::Name
            && let Some(base_id) = self.ident(t.child(callee, 0))
            && let crate::names::scope::Lookup::Found(ids) =
                crate::names::scope::lookup(&self.s.sources, &self.s.entities, self.file, base_id)
            && ids.len() == 1
            && self.s.entities.get(ids[0]).kind
                == EntityKind::Import(crate::units::entity::Import::Compiler)
            && let Some(field_id) = self.ident(t.child(callee, 1))
        {
            let name = self.s.stores.identifiers().get(field_id);
            if name == "unreachable" {
                let ty = self.ty(n)?;
                return Ok(self.node(Kind::Unreachable, ty, n));
            }
            if name == "assert" || name == "panic" {
                let positional: SmallVec<[NodeId; 3]> =
                    t.nodes(n).skip(1).filter(|&a| t.kind(a) != K::NamedArg).collect();
                let ty = self.ty(n)?;
                if name == "assert" {
                    let Some(&cond_node) = positional.first() else {
                        return Err(self.not_yet(n, "`builtin.assert` without a condition"));
                    };
                    // Extract optional `loc = ...` and `labels = [...]` named metadata arguments.
                    let mut explicit_loc: Option<super::core::CtSpanLoc> = None;
                    let mut labels: Vec<super::core::AssertLabel> = Vec::new();
                    let mut stripped = false;
                    for a in t.nodes(n).skip(1) {
                        if t.kind(a) != K::NamedArg {
                            continue;
                        }
                        let Some(k_id) = self.ident(t.child(a, 0)) else { continue };
                        let key = self.s.stores.identifiers().get(k_id);
                        let val_node = t.child(a, 1);
                        if key == "loc" {
                            explicit_loc = self.desugar_ct_loc(val_node);
                        } else if key == "stripped" {
                            stripped = true;
                        } else if key == "labels" {
                            self.desugar_assert_labels(val_node, &mut labels)?;
                        }
                    }
                    // If `cond_node` is a `#insert(cond)` splicing a caller node, tag the lowered `cf.assert`
                    // with the caller's exact condition span for crisp failure locations.
                    let assert_at = if t.kind(cond_node) == K::Insert
                        && let Some(splices) = self.splices
                        && let Ok(idx) = splices.binary_search_by_key(&cond_node, |&(k, _)| k)
                        && let crate::check::side::SpliceValue::CallerNode { node: orig, .. } = &splices[idx].1
                    {
                        Some(*orig)
                    } else {
                        None
                    };
                    let cond = self.expr(cond_node)?;
                    let msg = match positional.get(1) {
                        // a message that is a `$msg: str` parameter of this instance is a literal, as one written there
                        Some(&m) if matches!(self.side.res(m), Resolution::Param(_)) && self.const_param_bytes(m).is_some() => {
                            let bytes = self.const_param_bytes(m).expect("checked");
                            let str_ty = self.ty(m)?;
                            Some(self.node(Kind::Const(CtValue::Bytes(bytes)), str_ty, m))
                        }
                        Some(&m) => Some(self.expr(m)?),
                        None => None,
                    };
                    let kind = Kind::Assert {
                        cond,
                        msg,
                        loc: explicit_loc,
                        labels: labels.into_boxed_slice(),
                        clause: None,
                        stripped,
                    };
                    if let Some(orig) = assert_at {
                        self.nodes.push(super::core::Node { kind, ty, at: orig });
                        let id = CoreId(self.nodes.len() as u32 - 1);
                        if let Some(active) = self.active_exp {
                            let range = self.quote_node_exp_range(active, n);
                            self.exp_locs.push((id, range));
                        }
                        return Ok(id);
                    }
                    return Ok(self.node(kind, ty, n));
                } else {
                    let msg = match positional.first() {
                        Some(&m) => Some(self.expr(m)?),
                        None => None,
                    };
                    let panics = self.node(Kind::Panic { msg }, ty, n);
                    return self.after_panic_handler(panics, ty, n);
                }
            }
        }
        // `builtin.integer.{assume, baseValue, holds, low, high}` and comptime type ops `builtin.{integer,float,mask,index,array,ptr,memref,never}.*`.
        if t.kind(callee) == K::Member {
            let parent = t.child(callee, 0);
            if t.kind(parent) == K::Member
                && t.kind(t.child(parent, 0)) == K::Name
                && let Some(root_id) = self.ident(t.child(parent, 0))
                && let crate::names::scope::Lookup::Found(ids) =
                    crate::names::scope::lookup(&self.s.sources, &self.s.entities, self.file, root_id)
                && ids.len() == 1
                && self.s.entities.get(ids[0]).kind
                    == EntityKind::Import(crate::units::entity::Import::Compiler)
                && let Some(ns_id) = self.ident(t.child(parent, 1))
                && let Some(op_id) = self.ident(t.child(callee, 1))
            {
                let c = &self.s.common;
                let ty = self.ty(n)?;
                let positional: SmallVec<[NodeId; 4]> =
                    t.nodes(n).skip(1).filter(|&a| t.kind(a) != K::NamedArg).collect();
                if ns_id == c.integer {
                    if op_id == c.low || op_id == c.high {
                        return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
                    }
                    if op_id == c.assume {
                        let &[_, val_node] = positional.as_slice() else {
                            return Err(self.not_yet(n, "`builtin.integer.assume` expects (T, x)"));
                        };
                        let val = self.expr(val_node)?;
                        return Ok(self.node(Kind::IntAssume(val), ty, n));
                    }
                    if op_id == c.base_value {
                        let &[val_node] = positional.as_slice() else {
                            return Err(self.not_yet(n, "`builtin.integer.baseValue` expects (x)"));
                        };
                        let val = self.expr(val_node)?;
                        return Ok(self.node(Kind::IntBase(val), ty, n));
                    }
                    if op_id == c.holds {
                        let &[ty_node, val_node] = positional.as_slice() else {
                            return Err(self.not_yet(n, "`builtin.integer.holds` expects (T, x)"));
                        };
                        let val = self.expr(val_node)?;
                        return Ok(self.node(Kind::IntHolds { ty_node, val }, ty, n));
                    }
                }
                let ct_op = if ns_id == c.integer {
                    if op_id == c.is {
                        Some(super::core::CtBuiltinOp::IntIs)
                    } else if op_id == c.base {
                        Some(super::core::CtBuiltinOp::IntBase)
                    } else if op_id == c.make {
                        Some(super::core::CtBuiltinOp::IntMake)
                    } else {
                        None
                    }
                } else if ns_id == c.float {
                    if op_id == c.is {
                        Some(super::core::CtBuiltinOp::FloatIs)
                    } else if op_id == c.make {
                        Some(super::core::CtBuiltinOp::FloatMake)
                    } else {
                        None
                    }
                } else if ns_id == c.mask {
                    if op_id == c.is {
                        Some(super::core::CtBuiltinOp::MaskIs)
                    } else if op_id == c.make {
                        Some(super::core::CtBuiltinOp::MaskMake)
                    } else {
                        None
                    }
                } else if ns_id == c.index && op_id == c.make {
                    Some(super::core::CtBuiltinOp::IndexMake)
                } else if ns_id == c.array && op_id == c.make {
                    Some(super::core::CtBuiltinOp::ArrayMake)
                } else if ns_id == c.ptr && op_id == c.make {
                    Some(super::core::CtBuiltinOp::PtrMake)
                } else if ns_id == c.memref && op_id == c.make {
                    Some(super::core::CtBuiltinOp::MemrefMake)
                } else if ns_id == c.never && op_id == c.make {
                    Some(super::core::CtBuiltinOp::NeverMake)
                } else {
                    None
                };
                if let Some(op) = ct_op {
                    let bool_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                    let i8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
                    let mut desugared: SmallVec<[CoreId; 4]> = SmallVec::with_capacity(positional.len());
                    let mut ok = true;
                    for &a in &positional {
                        if t.kind(a) == K::ImplicitMember
                            && let Some(tok) = t.tokens(a).find(|&at| self.tokens.get_kind(at) == Tok::Identifier)
                        {
                            let word = self.s.stores.identifiers().get(self.tokens.get_identifier(tok));
                            let node = match word {
                                "signed" => Some(self.node(Kind::Bool(true), bool_ty, a)),
                                "unsigned" => Some(self.node(Kind::Bool(false), bool_ty, a)),
                                "f16" => Some(self.node(Kind::Int(0), i8_ty, a)),
                                "bf16" => Some(self.node(Kind::Int(1), i8_ty, a)),
                                "f32" => Some(self.node(Kind::Int(2), i8_ty, a)),
                                "f64" => Some(self.node(Kind::Int(3), i8_ty, a)),
                                "f128" => Some(self.node(Kind::Int(4), i8_ty, a)),
                                _ => None,
                            };
                            if let Some(cid) = node {
                                desugared.push(cid);
                                continue;
                            }
                            ok = false;
                            break;
                        }
                        match self.expr(a) {
                            Ok(cid) => desugared.push(cid),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        // For `IntMake`, `FloatMake`, and `IndexMake`, if the sign/format argument is a user/core enum
                        // value (rather than an already-canonicalized `.signed`/`.f32` implicit member), pass its enum
                        // `EntityId` so the host intrinsic resolves the variant by name/binding regardless of tag order.
                        let i64_ty = self.s.types.intern(Type::Int { bits: 64, lanes: 1, signed: true, scalable: false });
                        let enum_arg_idx = match op {
                            super::core::CtBuiltinOp::IntMake => Some((2usize, 4usize)),
                            super::core::CtBuiltinOp::FloatMake => Some((0usize, 3usize)),
                            super::core::CtBuiltinOp::IndexMake => Some((0usize, 1usize)),
                            _ => None,
                        };
                        if let Some((eidx, pad_to)) = enum_arg_idx
                            && let Some(&cid) = desugared.get(eidx)
                            && let Type::Nominal { entity, .. } = *self.s.types.get(self.ty_of(cid))
                            && self.s.entities.get(entity).kind == EntityKind::Enum
                        {
                            while desugared.len() < pad_to {
                                desugared.push(self.node(Kind::Bool(false), bool_ty, n));
                            }
                            desugared.push(self.node(Kind::Int(i128::from(entity.value())), i64_ty, n));
                        }
                        let args = self.push_items(&desugared);
                        return Ok(self.node(Kind::CtBuiltin { op, args }, ty, n));
                    }
                    return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
                }
            }
        }
        // Indirect call through a function-typed value (`self.writeFn(data, n)` or `f(x)`)
        // (a constant of function type, `ADD5 :: makeAdder(5)`, is such a value too: it is no function to call directly)
        let is_constant = |side: Resolution| {
            matches!(side, Resolution::Entity(e) if self.s.entities.get(e).kind == EntityKind::Constant)
        };
        if (self.side.res(n) == Resolution::None || is_constant(self.side.res(n)))
            && (!matches!(self.side.res(callee), Resolution::Entity(_)) || is_constant(self.side.res(callee)))
            && let Ok(callee_ty) = self.ty(callee)
            && let Type::Fn { params: fn_params, modes, .. } | Type::SomeFn { params: fn_params, modes, .. } =
                self.s.types.get(callee_ty).clone()
        {
            let callee_val = self.expr(callee)?;
            let amp = self.s.common.amp;
            let mut out = SmallVec::<[Arg; 4]>::new();
            let mut prelude = SmallVec::<[CoreId; 2]>::new();
            for (idx, a) in t.nodes(n).skip(1).collect::<SmallVec<[NodeId; 4]>>().into_iter().enumerate() {
                let a = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                let inner = strip_ref(t, self.tokens, amp, a);
                let pty = fn_params.get(idx).copied();
                let arg_ty = self.ty(inner).ok();
                let is_pinned = pty.is_some_and(|pt| crate::types::header::is_pinned(self.s, pt))
                    || arg_ty.is_some_and(|at| crate::types::header::is_pinned(self.s, at));
                if modes.get(idx) == Mode::Move && !is_pinned {
                    let val = self.expr(inner)?;
                    out.push(Arg::Value(self.consume_moved(val, a)));
                } else if matches!(modes.get(idx), Mode::Inout | Mode::Out) {
                    out.push(Arg::Place(self.place(inner)?));
                } else if is_pinned {
                    if let Some(place) = self.place_for_pinned(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        let aty = arg_ty.or(pty).unwrap_or_else(|| self.unit());
                        let val = self.expr(inner)?;
                        let tmp = self.hidden(a, aty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                    }
                } else {
                    out.push(Arg::Value(self.expr(inner)?));
                }
            }
            let ty = self.ty(n)?;
            let args = self.push_args(&out);
            let call = self.node(Kind::IndirectCall { callee: callee_val, args }, ty, n);
            if prelude.is_empty() {
                return Ok(call);
            }
            let stmts = self.push_items(&prelude);
            return Ok(self.node(Kind::Block { stmts, value: Some(call) }, ty, n));
        }
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            // a method: the receiver first (a static member `T.f()` has none, nor a call through a trait `Add.add(a, b)`,
            // whose name the checker leaves unresolved)
            let named_trait =
                t.kind(base) == K::Name && self.side.res(base) == Resolution::None && !self.is_const_value_binder(base);
            let is_module = matches!(
                self.side.res(base),
                Resolution::Entity(e) if matches!(self.s.entities.get(e).kind, EntityKind::Import(crate::units::entity::Import::Module(_)))
            );
            let type_alias = matches!(
                self.side.res(base),
                Resolution::Entity(e) if matches!(self.header(e), Some(Header::Constant(CtValue::Type(_))))
            );
            let res_at_preview = if matches!(self.side.res(n), Resolution::Entity(_)) { n } else { callee };
            let receiver_is_type_method = matches!(
                self.side.res(res_at_preview),
                Resolution::Entity(e) if matches!(
                    self.header(e),
                    Some(Header::Function(fh))
                        if fh.params.first().is_some_and(|p| p.name == self.s.common.self_ && p.ty == self.s.types.type_type())
                )
            );
            if matches!(self.side.state(base), NodeState::Done)
                && (self.ty(base).ok() != Some(self.s.types.type_type()) || receiver_is_type_method)
                && !named_trait
                && !is_module
                && !type_alias
            {
                args.push(base);
            }
        }
        args.extend(t.nodes(n).skip(1));
        let res_at = if matches!(self.side.res(n), Resolution::Entity(_)) { n } else { callee };
        self.call_resolved(n, res_at, &args)
    }

    /// Lowers a resolved partial-application call (`f(1, _)`, `f(_, a, ..)`, `f(a, .., b = 4)`, `obj.m(1, ..)`,
    /// `fn_val(1, ..)`) inside its synthesized closure body.
    fn desugar_partial_call(
        &mut self,
        n: NodeId,
        callee: NodeId,
        plan: &crate::check::side::PartialCallPlan,
    ) -> Result<CoreId, String> {
        use crate::check::side::PartialSlot;
        let t = self.tree;
        let amp = self.s.common.amp;
        let mut out = SmallVec::<[Arg; 6]>::new();
        let mut prelude = SmallVec::<[CoreId; 2]>::new();

        if let Some(f) = plan.callee {
            let Some(Header::Function(h)) = self.header(f) else {
                return Err(self.not_yet(n, "a partial call of something that is no function"));
            };
            let call_mode = self.side.call_mode(n);
            let push_expr_arg = |this: &mut Self,
                                 out: &mut SmallVec<[Arg; 6]>,
                                 prelude: &mut SmallVec<[CoreId; 2]>,
                                 param_idx: usize,
                                 a: NodeId|
             -> Result<(), String> {
                let p = &h.params[param_idx];
                let p_mode = if p.mode_binder.is_some()
                    && let Some((_, crate::check::side::ModeSource::Const(acc))) = call_mode
                {
                    crate::types::header::access_to_param_mode(acc)
                } else {
                    p.mode
                };
                let p_mode_forwarded = p.mode_binder.is_some()
                    && matches!(call_mode, Some((_, crate::check::side::ModeSource::Caller(_))));
                let inner = strip_ref(t, this.tokens, amp, a);
                let arg_ty = this.ty(inner).ok();
                let pinned_by_ref = (param_idx == 0 && this.s.is_view_receiver_by_ptr(f))
                    || (matches!(p_mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out)
                        && (crate::types::header::is_pinned(this.s, p.ty)
                            || arg_ty.is_some_and(|at| crate::types::header::is_pinned(this.s, at))));
                if pinned_by_ref {
                    if let Some(place) = this.place_for_view(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        let aty = arg_ty.unwrap_or(p.ty);
                        let val = this.expr(inner)?;
                        let tmp = this.hidden(a, aty, true);
                        prelude.push(this.node(Kind::Let { local: tmp, value: val }, this.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                    }
                } else if p_mode_forwarded {
                    if let Some(place) = this.place_for_view(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        out.push(Arg::Value(this.expr(inner)?));
                    }
                } else if matches!(p_mode, Mode::Inout | Mode::Out) {
                    if let Some(vc) = this.side.view_coerce(a).or_else(|| this.side.view_coerce(inner)).cloned() {
                        let place = this.desugar_view_coerce_inout_place(a, inner, &vc, prelude)?;
                        out.push(Arg::Place(place));
                    } else if p_mode == Mode::Out && crate::check::Checker::is_slice_ty(this.s, p.ty) {
                        let place = this.desugar_out_slice_place(a, inner, p.ty, arg_ty, prelude)?;
                        out.push(Arg::Place(place));
                    } else {
                        out.push(Arg::Place(this.place(inner)?));
                    }
                } else {
                    let val = if let Some(vc) = this.side.view_coerce(a).or_else(|| this.side.view_coerce(inner)).cloned() {
                        this.desugar_view_coerce_val(a, inner, &vc, false, prelude)?
                    } else {
                        this.expr(inner)?
                    };
                    out.push(Arg::Value(val));
                }
                Ok(())
            };

            let skip = usize::from(plan.receiver.is_some());
            if let Some(recv) = plan.receiver {
                push_expr_arg(self, &mut out, &mut prelude, 0, recv)?;
            }
            for (si, &slot) in plan.slots.iter().enumerate() {
                let pi = si + skip;
                match slot {
                    PartialSlot::Expr(arg_node) => {
                        push_expr_arg(self, &mut out, &mut prelude, pi, arg_node)?;
                    }
                    PartialSlot::Param(idx, ty) => {
                        let p = &h.params[pi];
                        let p_mode = if p.mode_binder.is_some()
                            && let Some((_, crate::check::side::ModeSource::Const(acc))) = call_mode
                        {
                            crate::types::header::access_to_param_mode(acc)
                        } else {
                            p.mode
                        };
                        let pinned_by_ref = (pi == 0 && self.s.is_view_receiver_by_ptr(f))
                            || (matches!(p_mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out)
                                && (crate::types::header::is_pinned(self.s, p.ty)
                                    || crate::types::header::is_pinned(self.s, ty)));
                        if pinned_by_ref || matches!(p_mode, Mode::Inout | Mode::Out) {
                            out.push(Arg::Place(Place {
                                root: Root::Param(1 + idx),
                                fields: CoreRange::EMPTY,
                                ty,
                            }));
                        } else {
                            out.push(Arg::Value(self.node(Kind::Param(1 + idx), ty, n)));
                        }
                    }
                    PartialSlot::Default(orig_idx) => {
                        let dp = &h.params[orig_idx as usize];
                        self.default_owner = Some(f);
                        let Some(def_core) = self.desugar_default_value(
                            n,
                            dp.default,
                            dp.default_file.unwrap_or_else(|| self.s.entities.get(f).file),
                            dp.default_val.as_ref(),
                            dp.ty,
                        )? else {
                            return Err(self.not_yet(n, "a partial call leaving a parameter to an unsupported default"));
                        };
                        out.push(Arg::Value(def_core));
                    }
                }
            }
            if let Some((binder, src)) = call_mode {
                match src {
                    crate::check::side::ModeSource::Const(access) => out.push(Arg::ModeBind { binder, access }),
                    crate::check::side::ModeSource::Caller(caller_binder) => {
                        out.push(Arg::ModeForward { binder, caller_binder });
                    }
                }
            }
            let args = self.push_args(&out);
            let call = self.node(Kind::Call { f, args }, plan.body_ty, n);
            if prelude.is_empty() {
                return Ok(call);
            }
            let stmts = self.push_items(&prelude);
            return Ok(self.node(Kind::Block { stmts, value: Some(call) }, plan.body_ty, n));
        }

        // Indirect partial call through a function-typed value (`fn_val(1, ..)`).
        let callee_val = self.expr(callee)?;
        for &slot in &plan.slots {
            match slot {
                PartialSlot::Expr(arg_node) => {
                    let inner = strip_ref(t, self.tokens, amp, arg_node);
                    let arg_ty = self.ty(inner).ok();
                    if inner != arg_node {
                        out.push(Arg::Place(self.place(inner)?));
                    } else if arg_ty.is_some_and(|at| crate::types::header::is_pinned(self.s, at)) {
                        if let Some(place) = self.place_for_pinned(inner) {
                            out.push(Arg::Place(place));
                        } else {
                            let aty = arg_ty.unwrap_or_else(|| self.unit());
                            let val = self.expr(inner)?;
                            let tmp = self.hidden(arg_node, aty, true);
                            prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), arg_node));
                            out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                        }
                    } else {
                        out.push(Arg::Value(self.expr(inner)?));
                    }
                }
                PartialSlot::Param(idx, ty) => {
                    if crate::types::header::is_pinned(self.s, ty) {
                        out.push(Arg::Place(Place {
                            root: Root::Param(1 + idx),
                            fields: CoreRange::EMPTY,
                            ty,
                        }));
                    } else {
                        out.push(Arg::Value(self.node(Kind::Param(1 + idx), ty, n)));
                    }
                }
                PartialSlot::Default(_) => {
                    return Err(self.not_yet(n, "a default argument in an indirect partial call"));
                }
            }
        }
        let args = self.push_args(&out);
        let call = self.node(Kind::IndirectCall { callee: callee_val, args }, plan.body_ty, n);
        if prelude.is_empty() {
            return Ok(call);
        }
        let stmts = self.push_items(&prelude);
        Ok(self.node(Kind::Block { stmts, value: Some(call) }, plan.body_ty, n))
    }

    /// A call of the function the checker resolved at `res_at`, with `args` (by position, then by name).
    fn call_resolved(&mut self, n: NodeId, res_at: NodeId, args: &[NodeId]) -> Result<CoreId, String> {
        let t = self.tree;
        if let Some(cc) = self.side.caller_call(n).cloned() {
            return self.desugar_caller_inline(n, cc, args);
        }
        let Resolution::Entity(f) = self.side.res(res_at) else {
            return Err(self.not_yet(n, "a call the checker deferred to its instance, or of a function value"));
        };
        if let Some(special) = self.desugar_keypath_call(n, f, args)? {
            return Ok(special);
        }
        if let Some(special) = self.desugar_dyn_call(n, f, args)? {
            return Ok(special);
        }
        if Some(f) == self.s.well_known.type_info
            && let Some(&arg) = args.first()
        {
            if self.is_type_value(arg) {
                return self.type_info_lookup(n, arg);
            }
            let ty = self.ty(n)?;
            if t.kind(arg) == K::Member
                && self.ident(t.child(arg, 1)) == Some(self.s.common.type_field)
                && let Ok(target_ty) = self.ty(t.child(arg, 0))
            {
                return Ok(self.node(Kind::TypeInfo { ty_node: None, target_ty }, ty, n));
            }
            return Ok(self.node(
                Kind::TypeInfo { ty_node: Some(arg), target_ty: crate::ids::TypeId::INVALID },
                ty,
                n,
            ));
        }
        if (Some(f) == self.s.well_known.any_view || Some(f) == self.s.well_known.any_view_of)
            && let Some(&arg) = args.first()
        {
            let any_ty = self.ty(n)?;
            let inner = strip_ref(t, self.tokens, self.s.common.amp, arg);
            let arg_ty = self.ty(inner)?;
            if let Some(ti_ty) = crate::lower::typeinfo::type_info_struct_ty(self.s)
                && let Some(ptr_ent) = self.s.well_known.ptr
                && let Type::Nominal { entity: any_ent, .. } = *self.s.types.get(any_ty)
                && let Some(Header::Record(any_h)) = self.s.entities.header(any_ent)
                && any_h.fields.len() == 2
            {
                let ptr_ti_ty = self.s.types.intern(Type::Nominal {
                    entity: ptr_ent,
                    args: Box::new([CtValue::Type(ti_ty)]),
                });
                let u8_ty = self.s.types.intern(Type::Int {
                    bits: 8,
                    lanes: 1,
                    signed: false,
                    scalable: false,
                });
                let ptr_u8_ty = self.s.types.intern(Type::Nominal {
                    entity: ptr_ent,
                    args: Box::new([CtValue::Type(u8_ty)]),
                });
                let ti_node = self.node(Kind::TypeInfo { ty_node: None, target_ty: arg_ty }, ti_ty, n);
                let type_ptr = self.node(Kind::AddrOf(ti_node), ptr_ti_ty, n);
                let (data_ptr, prelude) = if let Some(place) = self.place_for_view(inner) {
                    let mut cur = match place.root {
                        Root::Local(l) => self.node(Kind::Local(l), place.ty, inner),
                        Root::Param(i) => self.node(Kind::Param(i), place.ty, inner),
                        Root::Global(g) => self.node(Kind::Global(g), place.ty, inner),
                        Root::Expr(e) => e,
                    };
                    let mut cur_ty = place.ty;
                    let fields: SmallVec<[IdentifierId; 4]> = self.fields
                        [place.fields.start as usize..(place.fields.start + place.fields.len) as usize]
                        .into();
                    for name in fields {
                        let next_ty = self.field_type(cur_ty, name).unwrap_or(cur_ty);
                        cur = self.node(Kind::Field { base: cur, name }, next_ty, inner);
                        cur_ty = next_ty;
                    }
                    (self.node(Kind::AddrOf(cur), ptr_u8_ty, n), None)
                } else {
                    let val = self.expr(inner)?;
                    let tmp = self.hidden(n, arg_ty, true);
                    let let_n = self.node(Kind::Let { local: tmp, value: val }, self.unit(), n);
                    let read = self.node(Kind::Local(tmp), arg_ty, n);
                    (self.node(Kind::AddrOf(read), ptr_u8_ty, n), Some(let_n))
                };
                // `AnyView :: struct { data: Ptr(u8), info: Ptr(TypeInfo) }`
                let fields = self.push_items(&[data_ptr, type_ptr]);
                let any_struct = self.node(Kind::Struct(fields), any_ty, n);
                if let Some(let_n) = prelude {
                    let stmts = self.push_items(&[let_n]);
                    return Ok(self.node(Kind::Block { stmts, value: Some(any_struct) }, any_ty, n));
                }
                return Ok(any_struct);
            }
        }
        if Some(f) == self.s.well_known.drop_fn
            && let Some(&arg) = args.last()
        {
            let ty = self.ty(n)?;
            let ty_node = self.unwrap_parens(arg);
            return Ok(self.node(Kind::DropFn { ty_node: Some(ty_node), target_ty: self.unit() }, ty, n));
        }
        if Some(f) == self.s.well_known.any_drop_thunk
            && let Some(&arg) = args.last()
        {
            let ty = self.ty(n)?;
            let drop_node = self.unwrap_parens(arg);
            return Ok(self.node(Kind::MemberDropThunk { drop_node }, ty, n));
        }
        if (Some(f) == self.s.well_known.ptr_of
            || Some(f) == self.s.well_known.fixed_array_as_ptr)
            && let Some(&recv) = args.first()
        {
            let ty = self.ty(n)?;
            let inner = strip_ref(t, self.tokens, self.s.common.amp, recv);
            if Some(f) == self.s.well_known.ptr_of
                && ((t.kind(inner) == K::Member && self.ident(t.child(inner, 1)) == Some(self.s.common.info))
                    || (t.kind(inner) == K::Call
                        && [inner, t.child(inner, 0)]
                            .iter()
                            .any(|&at| matches!(self.side.res(at), Resolution::Entity(e) if Some(e) == self.s.well_known.type_info))))
            {
                let ti_expr = self.expr(inner)?;
                return Ok(self.node(Kind::AddrOf(ti_expr), ty, n));
            }
            if let Some(place) = self.place_for_view(inner) {
                let mut cur = match place.root {
                    Root::Local(l) => self.node(Kind::Local(l), place.ty, inner),
                    Root::Param(i) => self.node(Kind::Param(i), place.ty, inner),
                    Root::Global(g) => self.node(Kind::Global(g), place.ty, inner),
                    Root::Expr(e) => e,
                };
                let mut cur_ty = place.ty;
                let fields: SmallVec<[IdentifierId; 4]> = self.fields
                    [place.fields.start as usize..(place.fields.start + place.fields.len) as usize]
                    .into();
                for name in fields {
                    let next_ty = self
                        .field_type(cur_ty, name)
                        .unwrap_or(cur_ty);
                    cur = self.node(Kind::Field { base: cur, name }, next_ty, inner);
                    cur_ty = next_ty;
                }
                return Ok(self.node(Kind::AddrOf(cur), ty, n));
            }
            let val = self.expr(inner)?;
            let src_ty = self.ty(inner)?;
            let tmp = self.hidden(n, src_ty, true);
            let let_n = self.node(Kind::Let { local: tmp, value: val }, self.unit(), n);
            let read = self.node(Kind::Local(tmp), src_ty, n);
            let addr = self.node(Kind::AddrOf(read), ty, n);
            let stmts = self.push_items(&[let_n]);
            return Ok(self.node(Kind::Block { stmts, value: Some(addr) }, ty, n));
        }
        if self.ty(n).ok() == Some(self.s.types.type_type())
            && matches!(
                self.s.entities.get(f).kind,
                EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait
            )
        {
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, self.s.types.type_type(), n));
        }
        // `PartialEq(T)`: whether `T` satisfies the trait, answered while compiling
        if crate::types::traits::is_trait(self.s.entities.get(f).kind) {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::TraitHolds { file: self.file, node: n }, ty, n));
        }
        let Some(Header::Function(h)) = self.header(f) else {
            return Err(self.not_yet(n, "a call of something that is no function"));
        };
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            return Err(self.not_yet(n, "a call of a type"));
        }
        // a call given a type as a value (`intSpec(a.Type)`): in a runtime function, a type has no run-time value so
        // it is folded per instance; inside a comptime `type`-value function (taking/returning `type`), keep the real
        // `Kind::Call` so it runs directly on the comptime DIL VM with `type` lowered to `i64(TypeId)`.
        let type_ty = self.s.types.type_type();
        // a computed body (`#run`) executes on the VM, where a `type` is a value: such calls are real calls there
        let in_ct_type_fn = self.s.entities.is_computed(self.me)
            || self.h.result == Some(type_ty)
            || self.h.params.iter().any(|p| p.kind == ParamKind::Run && p.ty == type_ty);
        // an argument read from a local (a type in `for t in ts`) is known only where the code runs: nothing to fold
        let from_local = args.iter().any(|&a| matches!(self.side.res(a), Resolution::Local(_)));
        if !in_ct_type_fn && !from_local && h.params.iter().any(|p| p.kind == ParamKind::Run && p.ty == type_ty) {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
        }
        let has_named_args = args.iter().any(|&a| t.kind(a) == K::NamedArg);
        let trailing_last_block = args.last().is_some_and(|&a| {
            matches!(t.kind(a), K::Block | K::Closure | K::MoveClosure)
        }) && h.params.len() >= 2
            && !args.iter().any(|&a| {
                t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(h.params.last().unwrap().name)
            })
            && (has_named_args
                || (args.len() < h.params.len()
                    && h.params.last().is_some_and(|p| p.default.is_none() && p.default_val.is_none())));
        let main_args = if trailing_last_block { &args[..args.len() - 1] } else { args };
        let positional: SmallVec<[NodeId; 4]> = main_args
            .iter()
            .copied()
            .filter(|&a| !matches!(t.kind(a), K::NamedArg | K::ArgSplice))
            .collect();
        let amp = self.s.common.amp;
        let mut out = SmallVec::<[Arg; 4]>::new();
        let mut prelude = SmallVec::<[CoreId; 2]>::new();

        // Expand any `..pack` / `..cfg` argument splices into named argument sources.
        #[derive(Clone, Copy)]
        enum SplicedArg {
            PackParam { idx: u16, ty: TypeId, at: NodeId },
            StructField { local: crate::desugar::core::LocalId, base_ty: TypeId, field: IdentifierId, fty: TypeId, at: NodeId },
            TupleElem { local: crate::desugar::core::LocalId, base_ty: TypeId, elem_idx: u32, fty: TypeId, at: NodeId },
        }
        let mut spliced_named = SmallVec::<[(IdentifierId, SplicedArg); 4]>::new();
        for &a in args {
            if t.kind(a) != K::ArgSplice {
                continue;
            }
            let inner = self.unwrap_parens(t.child(a, 0));
            if t.kind(inner) == K::Name
                && let Resolution::Local(decl) = self.side.res(inner)
                && t.kind(decl) == K::ParamSplice
                && let Some(pack) = self.h.packs.iter().find(|pk| pk.decl == decl)
            {
                let start = pack.start as usize;
                let end = (start + pack.len as usize).min(self.h.params.len());
                for (off, pp) in self.h.params[start..end].iter().enumerate() {
                    spliced_named.push((
                        pp.name,
                        SplicedArg::PackParam { idx: (start + off) as u16, ty: pp.ty, at: a },
                    ));
                }
                continue;
            }
            let sty = self.ty(inner)?;
            let sval = self.expr(inner)?;
            let tmp = self.hidden(a, sty, false);
            prelude.push(self.node(Kind::Let { local: tmp, value: sval }, self.unit(), a));
            match self.s.types.get(sty).clone() {
                Type::Tuple { elems, names } if names.len() == elems.len() => {
                    for (ei, (&name, &fty)) in names.iter().zip(elems.iter()).enumerate() {
                        spliced_named.push((
                            name,
                            SplicedArg::TupleElem { local: tmp, base_ty: sty, elem_idx: ei as u32, fty, at: a },
                        ));
                    }
                }
                Type::Nominal { entity, args: sargs } => {
                    if let Some(Header::Record(sh)) = self.header(entity) {
                        let sfields = self
                            .s
                            .resolve_record_fields_cached(self.stages, entity, &sargs, sh)
                            .unwrap_or(std::borrow::Cow::Borrowed(&sh.fields));
                        for sf in sfields.iter().filter(|fl| !fl.compile_time) {
                            let fty = crate::types::subst::subst(self.s, sf.ty, entity, &sargs);
                            spliced_named.push((
                                sf.name,
                                SplicedArg::StructField { local: tmp, base_ty: sty, field: sf.name, fty, at: a },
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        let variadic_idx = h.variadic_index();
        let named_v_pos = variadic_idx.and_then(|vi| {
            let v_name = h.params[vi].name;
            args.iter()
                .position(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(v_name))
        });
        let pos_before: SmallVec<[NodeId; 4]> = match named_v_pos {
            Some(vp) => args[..vp].iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect(),
            None => SmallVec::new(),
        };
        let pos_after: SmallVec<[NodeId; 4]> = match named_v_pos {
            Some(vp) => args[vp + 1..].iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect(),
            None => SmallVec::new(),
        };

        // For non-variadic calls with fixed-size spreads (`f(...arr)`, `item.get(...i)`), unpack spreads positionally.
        #[derive(Clone, Copy)]
        enum PosArg {
            Node(NodeId),
            SpreadElem { at: NodeId, tmp: crate::desugar::core::LocalId, arr_ty: TypeId, elem_ty: TypeId, idx: u64, is_tuple: bool },
        }
        let expanded_positional: Option<SmallVec<[PosArg; 4]>> = if variadic_idx.is_none()
            && positional.iter().any(|&a| t.kind(a) == K::Spread)
        {
            let mut exp = SmallVec::<[PosArg; 4]>::new();
            for &a in &positional {
                if t.kind(a) != K::Spread {
                    exp.push(PosArg::Node(a));
                    continue;
                }
                let inner = t.child(a, 0);
                if matches!(t.kind(inner), K::Array | K::Tuple) {
                    for e in t.nodes(inner) {
                        let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                        exp.push(PosArg::Node(e));
                    }
                    continue;
                }
                let inner_ty = self.ty(inner)?;
                if let Type::Tuple { elems, .. } = self.s.types.get(inner_ty).clone() {
                    let tup_val = self.expr(inner)?;
                    let tmp = self.hidden(a, inner_ty, false);
                    prelude.push(self.node(Kind::Let { local: tmp, value: tup_val }, self.unit(), a));
                    for (idx, elem_ty) in elems.iter().copied().enumerate() {
                        exp.push(PosArg::SpreadElem {
                            at: a,
                            tmp,
                            arr_ty: inner_ty,
                            elem_ty,
                            idx: idx as u64,
                            is_tuple: true,
                        });
                    }
                    continue;
                }
                let (elem_ty, len) = match self.s.types.get(inner_ty) {
                    Type::Array { elem, len: CtValue::Int(n) } => {
                        (*elem, u64::try_from(*n).map_err(|_| self.not_yet(a, "negative array length in spread"))?)
                    }
                    Type::Nominal { entity, args: fa_args } if Some(*entity) == self.s.well_known.fixed_array => {
                        match &fa_args[..] {
                            [CtValue::Type(elem), CtValue::Int(n)] => (
                                *elem,
                                u64::try_from(*n).map_err(|_| self.not_yet(a, "negative FixedArray length in spread"))?,
                            ),
                            _ => return Err(self.not_yet(a, "spreading a non-fixed-size value into a non-variadic call")),
                        }
                    }
                    _ => return Err(self.not_yet(a, "spreading a non-fixed-size value into a non-variadic call")),
                };
                let arr_val = self.expr(inner)?;
                let tmp = self.hidden(a, inner_ty, false);
                prelude.push(self.node(Kind::Let { local: tmp, value: arr_val }, self.unit(), a));
                for idx in 0..len {
                    exp.push(PosArg::SpreadElem { at: a, tmp, arr_ty: inner_ty, elem_ty, idx, is_tuple: false });
                }
            }
            Some(exp)
        } else {
            None
        };

        let call_mode = self.side.call_mode(n);
        for (i, p) in h.params.iter().enumerate() {
            let p_mode = if p.mode_binder.is_some()
                && let Some((_, crate::check::side::ModeSource::Const(acc))) = call_mode
            {
                crate::types::header::access_to_param_mode(acc)
            } else {
                p.mode
            };
            let p_mode_forwarded = p.mode_binder.is_some()
                && matches!(call_mode, Some((_, crate::check::side::ModeSource::Caller(_))));
            if Some(i) == variadic_idx {
                let vc = self.side.variadic_call(n).or_else(|| {
                    p.variadic.map(|v| crate::check::side::VariadicCall {
                        elem_ty: v.elem(),
                        container_ty: p.ty,
                        is_slice: matches!(v, crate::types::header::Variadic::Slice { .. }),
                    })
                });
                let Some(vc) = vc else {
                    return Err(self.not_yet(n, "variadic call without resolved element type"));
                };
                let packed = if let Some(vp) = named_v_pos {
                    let val_node = t.child(args[vp], 1);
                    self.desugar_variadic_container(n, val_node, vc)?
                } else {
                    let pack_nodes = &positional[i..];
                    self.desugar_variadic_pack(n, pack_nodes, vc, &mut prelude)?
                };
                out.push(Arg::Value(packed));
                continue;
            }
            if let Some(ref exp) = expanded_positional
                && let Some(PosArg::SpreadElem { at, tmp, arr_ty, elem_ty, idx, is_tuple }) = exp.get(i).copied()
            {
                let read = self.node(Kind::Local(tmp), arr_ty, at);
                let elem = if is_tuple {
                    self.node(Kind::Element { base: read, index: idx as u32 }, elem_ty, at)
                } else {
                    self.node(Kind::ArrayElem { base: read, index: idx }, elem_ty, at)
                };
                let pinned_by_ref = matches!(p_mode, Mode::Default | Mode::In | Mode::Inout)
                    && (crate::types::header::is_pinned(self.s, p.ty)
                        || crate::types::header::is_pinned(self.s, elem_ty));
                if pinned_by_ref {
                    let slot = self.hidden(at, elem_ty, true);
                    prelude.push(self.node(Kind::Let { local: slot, value: elem }, self.unit(), at));
                    out.push(Arg::Place(Place { root: Root::Local(slot), fields: CoreRange::EMPTY, ty: elem_ty }));
                } else {
                    out.push(Arg::Value(elem));
                }
                continue;
            }
            let a_opt = if let Some(vi) = variadic_idx
                && named_v_pos.is_some()
            {
                if i < vi {
                    pos_before.get(i).copied().or_else(|| {
                        args.iter()
                            .copied()
                            .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name))
                            .map(|a| t.child(a, 1))
                    })
                } else {
                    let off = i - vi - 1;
                    pos_after.get(off).copied().or_else(|| {
                        args.iter()
                            .copied()
                            .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name))
                            .map(|a| t.child(a, 1))
                    })
                }
            } else if variadic_idx.is_some_and(|vi| i > vi) {
                args.iter()
                    .copied()
                    .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name))
                    .map(|a| t.child(a, 1))
            } else if let Some(ref exp) = expanded_positional {
                match exp.get(i) {
                    Some(&PosArg::Node(a)) => Some(a),
                    _ => args
                        .iter()
                        .copied()
                        .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name))
                        .map(|a| t.child(a, 1)),
                }
            } else if trailing_last_block && i + 1 == h.params.len() {
                args.last().copied()
            } else {
                match positional.get(i) {
                    Some(&a) => Some(a),
                    None => args
                        .iter()
                        .copied()
                        .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name))
                        .map(|a| t.child(a, 1)),
                }
            };
            let callee_file = self.s.entities.get(f).file;
            let Some(a) = a_opt else {
                if let Some(&(_, sa)) = spliced_named.iter().find(|&&(sname, _)| sname == p.name) {
                    match sa {
                        SplicedArg::PackParam { idx, ty: pty, at } => {
                            if matches!(p_mode, Mode::Inout | Mode::Out) {
                                out.push(Arg::Place(Place { root: Root::Param(idx), fields: CoreRange::EMPTY, ty: pty }));
                            } else {
                                out.push(Arg::Value(self.node(Kind::Param(idx), pty, at)));
                            }
                            continue;
                        }
                        SplicedArg::StructField { local, base_ty, field, fty, at } => {
                            let read = self.node(Kind::Local(local), base_ty, at);
                            let val = self.node(Kind::Field { base: read, name: field }, fty, at);
                            out.push(Arg::Value(val));
                            continue;
                        }
                        SplicedArg::TupleElem { local, base_ty, elem_idx, fty, at } => {
                            let read = self.node(Kind::Local(local), base_ty, at);
                            let val = self.node(Kind::Element { base: read, index: elem_idx }, fty, at);
                            out.push(Arg::Value(val));
                            continue;
                        }
                    }
                }
                if matches!(p.kind, ParamKind::Const | ParamKind::Bake) {
                    if p.default.is_some() || p.default_val.is_some() {
                        out.push(Arg::DefaultConst(i as u16));
                        continue;
                    }
                    if p.ty == type_ty {
                        out.push(Arg::Type(n));
                        continue;
                    }
                } else if let Some(def_core) = self.with_default_owner(f).desugar_default_value(
                    n,
                    p.default,
                    p.default_file.unwrap_or(callee_file),
                    p.default_val.as_ref(),
                    p.ty,
                )? {
                    out.push(Arg::Value(def_core));
                    continue;
                }
                return Err(self.not_yet(n, "a call that leaves a parameter to its default"));
            };
            if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && !(p.kind == ParamKind::Bake && p.ty != type_ty && !self.is_known(a)) {
                if p.ty == type_ty {
                    out.push(match (t.kind(a), self.side.res(a), self.side.expansion(a)) {
                        (K::Name, Resolution::Local(decl), Some(crate::check::side::ExpandedCode::Const(CtValue::Type(ty))))
                            if t.kind(decl) == K::Const =>
                        {
                            Arg::KnownType(*ty)
                        }
                        _ => Arg::Type(a),
                    });
                } else {
                    // an `#insert(..)` of a compile-time value (in a quote): the value is the splice's
                    let pre = self.spliced_const(a).map(|v| {
                        self.const_args.push(v);
                        self.const_args.len() as u32 - 1
                    });
                    out.push(Arg::Const { file: self.file, node: a, ty: p.ty, pre });
                }
            } else {
                let inner = strip_ref(t, self.tokens, amp, a);
                // Auto-deref receiver (`p.method(...)`, `b[i]` calling `[]` overload) recorded on call/index node `n`.
                if i == 0
                    && let Some(plan) = self.side.deref_plan(n).cloned()
                    && !plan.steps.is_empty()
                {
                    let derefed = self.apply_deref_steps(inner, &plan.steps, n, false, &mut prelude)?;
                    let deref_ty = self.ty_of(derefed);
                    let pinned_by_ref = self.s.is_view_receiver_by_ptr(f)
                        || (matches!(p_mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out)
                            && (crate::types::header::is_pinned(self.s, p.ty)
                                || crate::types::header::is_pinned(self.s, deref_ty)));
                    if pinned_by_ref || p_mode_forwarded || matches!(p_mode, Mode::Inout | Mode::Out) {
                        out.push(Arg::Place(Place {
                            root: Root::Expr(derefed),
                            fields: CoreRange::EMPTY,
                            ty: deref_ty,
                        }));
                    } else {
                        out.push(Arg::Value(derefed));
                    }
                    continue;
                }
                let arg_ty = self.ty(inner).ok();
                let pinned_by_ref = (i == 0 && self.s.is_view_receiver_by_ptr(f))
                    || (matches!(p_mode, Mode::Default | Mode::In | Mode::Inout | Mode::Out)
                        && (crate::types::header::is_pinned(self.s, p.ty)
                            || arg_ty.is_some_and(|at| crate::types::header::is_pinned(self.s, at))));
                if pinned_by_ref {
                    if let Some(place) = self.place_for_view(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        let aty = arg_ty.unwrap_or(p.ty);
                        let val = self.expr(inner)?;
                        let tmp = self.hidden(a, aty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                    }
                } else if p_mode_forwarded {
                    if let Some(place) = self.place_for_view(inner) {
                        out.push(Arg::Place(place));
                    } else {
                        out.push(Arg::Value(self.expr(inner)?));
                    }
                } else if matches!(p_mode, Mode::Inout | Mode::Out) {
                    // If an `inout Target` or `out []T` parameter received a `&x`/`out x` implementing `View(Target, .inout)`:
                    if let Some(vc) = self.side.view_coerce(a).or_else(|| self.side.view_coerce(inner)).cloned() {
                        let place = self.desugar_view_coerce_inout_place(a, inner, &vc, &mut prelude)?;
                        out.push(Arg::Place(place));
                    } else if p_mode == Mode::Out && crate::check::Checker::is_slice_ty(self.s, p.ty) {
                        let place = self.desugar_out_slice_place(a, inner, p.ty, arg_ty, &mut prelude)?;
                        out.push(Arg::Place(place));
                    } else if p_mode == Mode::Inout
                        && let Some(&DynInfo::Upcast { sub_trait, super_trait, slot, target_ty }) =
                            self.side.dyn_op(a).or_else(|| self.side.dyn_op(inner))
                    {
                        let src_val = self.expr_raw(inner)?;
                        let dyn_val = self.node(Kind::DynUpcast { source: src_val, sub_trait, super_trait, slot }, target_ty, a);
                        let tmp = self.hidden(a, target_ty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: dyn_val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: target_ty }));
                    } else if p_mode == Mode::Inout
                        && matches!(
                            self.side.dyn_op(a).or_else(|| self.side.dyn_op(inner)),
                            Some(DynInfo::Coerce { .. })
                        )
                    {
                        let (dyn_val, target_ty) = self.desugar_inout_dyn_arg(a, inner)?;
                        let tmp = self.hidden(a, target_ty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: dyn_val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: target_ty }));
                    } else if p_mode == Mode::Inout
                        && arg_ty.is_some_and(|at| matches!(self.s.types.get(at), Type::Fn { .. } | Type::SomeFn { .. }))
                        && matches!(t.kind(inner), K::Closure | K::MoveClosure | K::Fn | K::Block)
                    {
                        // Inline closure literal passed directly to an `inout fn(...)` parameter (e.g. `arr.forEach { ... }`):
                        // materialize the closure value into a temporary stack slot and pass its address.
                        let aty = arg_ty.unwrap_or(p.ty);
                        let cl_val = self.expr(inner)?;
                        let tmp = self.hidden(a, aty, true);
                        prelude.push(self.node(Kind::Let { local: tmp, value: cl_val }, self.unit(), a));
                        out.push(Arg::Place(Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: aty }));
                    } else {
                        // the callee reads/writes (or initializes for `out`) the caller's place (`&x`, `inout x`, `out x`, or receiver)
                        out.push(Arg::Place(self.place(inner)?));
                    }
                } else if let Some(vc) = self.side.view_coerce(a).or_else(|| self.side.view_coerce(inner)).cloned()
                    && !vc.mutable
                {
                    let view_val = self.desugar_view_coerce_val(a, inner, &vc, true, &mut prelude)?;
                    out.push(Arg::Value(view_val));
                } else if p_mode == Mode::Move {
                    let val = self.expr(inner)?;
                    out.push(Arg::Value(self.consume_moved(val, a)));
                } else {
                    out.push(Arg::Value(self.expr(inner)?));
                }
            }
        }
        if let Some((binder, src)) = call_mode {
            match src {
                crate::check::side::ModeSource::Const(access) => out.push(Arg::ModeBind { binder, access }),
                crate::check::side::ModeSource::Caller(caller_binder) => {
                    out.push(Arg::ModeForward { binder, caller_binder });
                }
            }
        }
        let ty = self.ty(n)?;
        let args = self.push_args(&out);
        let call = self.node(Kind::Call { f, args }, ty, n);
        if prelude.is_empty() {
            Ok(call)
        } else {
            let stmts = self.push_items(&prelude);
            Ok(self.node(Kind::Block { stmts, value: Some(call) }, ty, n))
        }
    }

    /// Desugars a named variadic container expression (`args = [1, 2, 3, 4]`, `args = mySlice`, `args = myArr`).
    fn desugar_variadic_container(
        &mut self,
        call_node: NodeId,
        val_node: NodeId,
        vc: crate::check::side::VariadicCall,
    ) -> Result<CoreId, String> {
        let inner = strip_ref(self.tree, self.tokens, self.s.common.amp, val_node);
        let inner_ty = self.ty(inner)?;
        if !vc.is_slice {
            return self.expr(inner);
        }
        if matches!(self.s.types.get(inner_ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice) {
            return self.expr(inner);
        }
        let len = match self.s.types.get(inner_ty) {
            Type::Array { len: CtValue::Int(n), .. } => u64::try_from(*n).ok(),
            Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.fixed_array => match &args[..] {
                [_, CtValue::Int(n)] => u64::try_from(*n).ok(),
                _ => None,
            },
            _ => None,
        };
        if let Some(len) = len {
            let array = if len > 0 { Some(self.expr(inner)?) } else { None };
            return Ok(self.node(
                Kind::SliceFromArray { array, elem_ty: vc.elem_ty, len },
                vc.container_ty,
                call_node,
            ));
        }
        self.expr(inner)
    }

    /// Packs variadic call arguments (and `...spread`s) into either a `FixedArray(elem_ty, N)` (`Kind::Array`)
    /// or a `Slice(elem_ty)` (`Kind::SliceFromArray` or direct `Slice` pass-through).
    fn desugar_variadic_pack(
        &mut self,
        call_node: NodeId,
        pack_nodes: &[NodeId],
        vc: crate::check::side::VariadicCall,
        prelude: &mut SmallVec<[CoreId; 2]>,
    ) -> Result<CoreId, String> {
        let t = self.tree;
        let amp = self.s.common.amp;
        let array_len = |ty: TypeId| -> Option<u64> {
            match self.s.types.get(ty) {
                Type::Array { len: CtValue::Int(n), .. } => u64::try_from(*n).ok(),
                Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.fixed_array => match &args[..] {
                    [_, CtValue::Int(n)] => u64::try_from(*n).ok(),
                    _ => None,
                },
                _ => None,
            }
        };
        let is_slice_ty = |ty: TypeId| -> bool {
            matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice)
        };

        // Fast path: single spread `f(...xs)`
        if let &[only] = pack_nodes
            && t.kind(only) == K::Spread
        {
            let inner = t.child(only, 0);
            let inner_ty = self.ty(inner)?;
            if !vc.is_slice {
                // `...[N]` / `...[$N]`: `...arr` passes the `FixedArray(T, N)` directly!
                return self.expr(inner);
            }
            if is_slice_ty(inner_ty) {
                // `...xs: T`: `...slice` passes the `Slice(T)` directly!
                return self.expr(inner);
            }
            if let Some(len) = array_len(inner_ty) {
                let arr_val = self.expr(inner)?;
                return Ok(self.node(
                    Kind::SliceFromArray {
                        array: (len > 0).then_some(arr_val),
                        elem_ty: vc.elem_ty,
                        len,
                    },
                    vc.container_ty,
                    call_node,
                ));
            }
        }

        // Empty variadic `f()`
        if pack_nodes.is_empty() {
            if vc.is_slice {
                return Ok(self.node(
                    Kind::SliceFromArray { array: None, elem_ty: vc.elem_ty, len: 0 },
                    vc.container_ty,
                    call_node,
                ));
            }
            let empty = self.push_items(&[]);
            return Ok(self.node(Kind::Array(empty), vc.container_ty, call_node));
        }

        // General case: collect all elements (unpacking fixed arrays & tuples; if any spread is a dynamic
        // `Slice` in a slice-variadic call, emit `Kind::VariadicSliceConcat`).
        let mut elems = SmallVec::<[CoreId; 8]>::new();
        let mut has_dynamic_slice = false;
        for &a in pack_nodes {
            if t.kind(a) == K::Spread {
                let inner = t.child(a, 0);
                if t.kind(inner) == K::Tuple {
                    for e in t.nodes(inner) {
                        let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                        elems.push(self.expr(e)?);
                    }
                    continue;
                }
                let inner_ty = self.ty(inner)?;
                if vc.is_slice
                    && matches!(self.s.types.get(inner_ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.slice)
                {
                    has_dynamic_slice = true;
                    elems.push(self.expr(inner)?);
                    continue;
                }
                let (len, is_tuple) = if let Type::Tuple { elems: tup_elems, .. } = self.s.types.get(inner_ty) {
                    (tup_elems.len() as u64, true)
                } else if let Some(n) = array_len(inner_ty) {
                    (n, false)
                } else {
                    return Err(self.not_yet(a, "spreading a non-fixed-array in a mixed variadic list"));
                };
                let arr_val = self.expr(inner)?;
                if len > 0 {
                    // Zero-copy when `arr_val` is already a `Local` or `Param` (elements are extracted immediately with no intervening user code).
                    let direct_base = match self.nodes[arr_val.0 as usize].kind {
                        Kind::Local(l) => Some((Some(l), None)),
                        Kind::Param(p) => Some((None, Some(p))),
                        _ => None,
                    };
                    let tmp = if direct_base.is_none() {
                        let l = self.hidden(a, inner_ty, false);
                        prelude.push(self.node(Kind::Let { local: l, value: arr_val }, self.unit(), a));
                        Some(l)
                    } else {
                        None
                    };
                    for idx in 0..len {
                        let read = match direct_base {
                            Some((Some(l), _)) => self.node(Kind::Local(l), inner_ty, a),
                            Some((_, Some(p))) => self.node(Kind::Param(p), inner_ty, a),
                            _ => self.node(Kind::Local(tmp.unwrap()), inner_ty, a),
                        };
                        let item = if is_tuple {
                            self.node(Kind::Element { base: read, index: idx as u32 }, vc.elem_ty, a)
                        } else {
                            self.node(Kind::ArrayElem { base: read, index: idx }, vc.elem_ty, a)
                        };
                        elems.push(item);
                    }
                }
            } else {
                let inner = strip_ref(t, self.tokens, amp, a);
                elems.push(self.expr(inner)?);
            }
        }
        let total = elems.len() as u64;
        let items = self.push_items(&elems);
        if vc.is_slice {
            if has_dynamic_slice {
                return Ok(self.node(
                    Kind::VariadicSliceConcat { parts: items, elem_ty: vc.elem_ty },
                    vc.container_ty,
                    call_node,
                ));
            }
            if total == 0 {
                return Ok(self.node(
                    Kind::SliceFromArray { array: None, elem_ty: vc.elem_ty, len: 0 },
                    vc.container_ty,
                    call_node,
                ));
            }
            let arr_ty = crate::types::header::fixed_array_type(self.s, vc.elem_ty, CtValue::Int(i128::from(total)));
            let arr = self.node(Kind::Array(items), arr_ty, call_node);
            Ok(self.node(
                Kind::SliceFromArray { array: Some(arr), elem_ty: vc.elem_ty, len: total },
                vc.container_ty,
                call_node,
            ))
        } else {
            Ok(self.node(Kind::Array(items), vc.container_ty, call_node))
        }
    }

    /// `"abc"`: the type's `fromString` hook (the checker found it) given the bytes as a `Slice(u8)`.
    fn string(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Resolution::Entity(hook) = self.side.res(n) else {
            return Err(self.not_yet(n, "a string of a type with no `fromString`"));
        };
        let at = self.tree.token(n).expect("a literal's token");
        let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(at));
        let slice_ty = match self.slice_u8_ty {
            Some(ty) => ty,
            None => {
                let slice = self.s.well_known.slice.ok_or_else(|| self.not_yet(n, "a string without the library's `Slice`"))?;
                let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
                let ty = self.s.types.intern(Type::Nominal { entity: slice, args: Box::new([CtValue::Type(u8_ty)]) });
                self.slice_u8_ty = Some(ty);
                ty
            }
        };
        let bytes = self.node(Kind::Bytes(Arc::from(text.as_bytes())), slice_ty, n);
        let ty = self.ty(n)?;
        let args = self.push_args(&[Arg::Value(bytes)]);
        Ok(self.node(Kind::Call { f: hook, args }, ty, n))
    }

    /// `T { a = 1, b }`, `.{ a = 1 }`, `T { a = 1, ..base }`: its fields in declaration order; the base is read once.
    fn struct_value(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let ty = self.ty(n)?;
        // `A.{}` / `.{}` resolved to `A.default()` via the `Default` trait.
        if !t.nodes(n).any(|c| matches!(t.kind(c), K::FieldInit | K::StructBase))
            && let Resolution::Entity(f) = self.side.res(n)
        {
            return Ok(self.node(Kind::Call { f, args: CoreRange::EMPTY }, ty, n));
        }
        let (entity, args): (_, &'a [CtValue]) = match self.s.types.get(ty) {
            Type::Nominal { entity, args } => (*entity, args),
            _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
        };
        let kind = self.s.entities.get(entity).kind;
        let h = match self.header(entity) {
            Some(Header::Record(h)) if matches!(kind, EntityKind::Struct | EntityKind::Union) => h,
            _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
        };
        if kind == EntityKind::Union {
            let init = t
                .nodes(n)
                .find(|&c| t.kind(c) == K::FieldInit)
                .ok_or_else(|| self.not_yet(n, "union literal without field initializer"))?;
            let fname_node = t.child(init, 0);
            let field = self
                .ident(fname_node)
                .ok_or_else(|| self.not_yet(init, "union field initializer without name"))?;
            let val_node = t.child(init, 1);
            let value = self.expr(if t.kind(val_node) == K::None { fname_node } else { val_node })?;
            return Ok(self.node(Kind::Union { field, value }, ty, n));
        }
        let rec_fields = self
            .s
            .resolve_record_fields_cached(self.stages, entity, args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        let inits: SmallVec<[NodeId; 4]> = t.nodes(n).filter(|&c| matches!(t.kind(c), K::FieldInit | K::StructBase)).collect();
        let mut stmts = SmallVec::<[CoreId; 2]>::new();
        #[derive(Clone, Copy)]
        enum BaseRef {
            Local(crate::desugar::core::LocalId),
            Param(u16),
        }
        enum BaseKind {
            SameStruct(BaseRef, NodeId),
            Pack { decl: NodeId, at: NodeId },
            OtherStruct { base_ref: BaseRef, base_ty: TypeId, fields: SmallVec<[IdentifierId; 8]>, at: NodeId },
            NamedTuple { base_ref: BaseRef, base_ty: TypeId, names: Box<[IdentifierId]>, at: NodeId },
        }
        let mut base = None;
        if let Some(&b) = inits.iter().find(|&&i| t.kind(i) == K::StructBase) {
            let base_expr = self.unwrap_parens(t.child(b, 0));
            if t.kind(base_expr) == K::None {
                let Resolution::Entity(f) = self.side.res(b) else {
                    return Err(self.not_yet(b, "`..` default base without resolved `Default.default`"));
                };
                let v = self.node(Kind::Call { f, args: CoreRange::EMPTY }, ty, b);
                let local = self.local(b, ty);
                stmts.push(self.node(Kind::Let { local, value: v }, self.unit(), b));
                base = Some(BaseKind::SameStruct(BaseRef::Local(local), b));
            } else if t.kind(base_expr) == K::Name
                && let Resolution::Local(decl) = self.side.res(base_expr)
                && t.kind(decl) == K::ParamSplice
            {
                base = Some(BaseKind::Pack { decl, at: b });
            } else {
                let bty = self.ty(base_expr)?;
                let v = self.expr(base_expr)?;
                // Reuse immutable (`in`/by-value) parameter directly without copying the base struct into a temp local.
                let base_ref = match self.nodes[v.0 as usize].kind {
                    Kind::Param(pi)
                        if self.closure_state.is_none()
                            && self.h.params.get(pi as usize).is_some_and(|p| {
                                !matches!(p.mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                            }) =>
                    {
                        BaseRef::Param(pi)
                    }
                    _ => {
                        let local = self.local(b, bty);
                        stmts.push(self.node(Kind::Let { local, value: v }, self.unit(), b));
                        BaseRef::Local(local)
                    }
                };
                if bty == ty {
                    base = Some(BaseKind::SameStruct(base_ref, b));
                } else {
                    match self.s.types.get(bty).clone() {
                        Type::Tuple { names, .. } if !names.is_empty() => {
                            base = Some(BaseKind::NamedTuple { base_ref, base_ty: bty, names, at: b });
                        }
                        Type::Nominal { entity: be, args: bargs } => {
                            let bfields: SmallVec<[IdentifierId; 8]> = match self.header(be) {
                                Some(Header::Record(bh)) => self
                                    .s
                                    .resolve_record_fields_cached(self.stages, be, &bargs, bh)
                                    .unwrap_or(std::borrow::Cow::Borrowed(&bh.fields))
                                    .iter()
                                    .filter(|fl| !fl.compile_time)
                                    .map(|fl| fl.name)
                                    .collect(),
                                _ => SmallVec::new(),
                            };
                            base = Some(BaseKind::OtherStruct { base_ref, base_ty: bty, fields: bfields, at: b });
                        }
                        _ => {
                            base = Some(BaseKind::SameStruct(base_ref, b));
                        }
                    }
                }
            }
        }
        let rec_file = self.s.entities.get(entity).file;
        let mut fields = SmallVec::<[CoreId; 8]>::new();
        for f in rec_fields.iter().filter(|f| !f.compile_time) {
            let fty = crate::types::subst::subst(self.s, f.ty, entity, args);
            let init = inits.iter().copied().find(|&i| t.kind(i) == K::FieldInit && self.ident(t.child(i, 0)) == Some(f.name));
            let from_base: Option<CoreId> = if init.is_some() {
                None
            } else {
                match &base {
                    Some(BaseKind::SameStruct(base_ref, at)) => {
                        let read = match *base_ref {
                            BaseRef::Local(l) => self.node(Kind::Local(l), ty, *at),
                            BaseRef::Param(p) => self.node(Kind::Param(p), ty, *at),
                        };
                        Some(self.node(Kind::Field { base: read, name: f.name }, fty, *at))
                    }
                    Some(BaseKind::Pack { decl, at }) => self
                        .h
                        .packs
                        .iter()
                        .find(|pk| pk.decl == *decl)
                        .and_then(|pack| {
                            let start = pack.start as usize;
                            let end = (start + pack.len as usize).min(self.h.params.len());
                            self.h.params[start..end]
                                .iter()
                                .position(|p| p.name == f.name)
                                .map(|off| self.node(Kind::Param((start + off) as u16), fty, *at))
                        }),
                    Some(BaseKind::OtherStruct { base_ref, base_ty, fields: bfields, at }) => {
                        if bfields.contains(&f.name) {
                            let read = match *base_ref {
                                BaseRef::Local(l) => self.node(Kind::Local(l), *base_ty, *at),
                                BaseRef::Param(p) => self.node(Kind::Param(p), *base_ty, *at),
                            };
                            Some(self.node(Kind::Field { base: read, name: f.name }, fty, *at))
                        } else {
                            None
                        }
                    }
                    Some(BaseKind::NamedTuple { base_ref, base_ty, names, at }) => {
                        names.iter().position(|&nm| nm == f.name).map(|idx| {
                            let read = match *base_ref {
                                BaseRef::Local(l) => self.node(Kind::Local(l), *base_ty, *at),
                                BaseRef::Param(p) => self.node(Kind::Param(p), *base_ty, *at),
                            };
                            self.node(Kind::Element { base: read, index: idx as u32 }, fty, *at)
                        })
                    }
                    None => None,
                }
            };
            let v = if let Some(i) = init {
                let value = t.child(i, 1);
                // `b` alone: the local `b`
                let raw = self.expr(if t.kind(value) == K::None { t.child(i, 0) } else { value })?;
                self.consume_moved(raw, i)
            } else if let Some(bv) = from_base {
                bv
            } else if let Some(dv) = self.desugar_default_value(
                n,
                f.default,
                f.default_file.unwrap_or(rec_file),
                f.default_val.as_ref(),
                fty,
            )? {
                dv
            } else {
                let name = self.s.stores.identifiers().get(f.name);
                return Err(self.not_yet(n, &format!("a field left to its default (`{name}`)")));
            };
            fields.push(v);
        }
        let fields = self.push_items(&fields);
        let value = self.node(Kind::Struct(fields), ty, n);
        if stmts.is_empty() {
            return Ok(value);
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: Some(value) }, ty, n))
    }

    /// Desugars an omitted field or parameter default (`default` AST node or synthesized `CtDefault`).
    fn desugar_default_value(
        &mut self,
        at: NodeId,
        default_node: Option<NodeId>,
        default_file: crate::ids::FileId,
        default_val: Option<&crate::comptime::value::CtDefault>,
        target_ty: TypeId,
    ) -> Result<Option<CoreId>, String> {
        use crate::comptime::value::{CtCode, CtDefault};
        // 1. Synthesized compile-time `CtDefault` (from `Schema.field(..., default = ...)`, `Partial`, `Default.code(...)`)
        if let Some(dv) = default_val {
            match dv {
                CtDefault::None => return Ok(None),
                CtDefault::Value(val) => {
                    return Ok(Some(self.desugar_ct_default_val(at, val, target_ty)?));
                }
                CtDefault::Node { file, node } => {
                    return self.desugar_default_node(at, *file, *node, target_ty);
                }
                CtDefault::Code(code) => match &**code {
                    CtCode::Node { file, node } => {
                        return self.desugar_default_node(at, *file, *node, target_ty);
                    }
                    CtCode::Quote { file, body, .. } => {
                        let qtree = self.s.sources.tree(*file);
                        if let Some(last) = qtree.nodes(*body).last() {
                            return self.desugar_default_node(at, *file, last, target_ty);
                        }
                    }
                    CtCode::Empty => return Ok(None),
                },
            }
        }
        // 2. Declared CST default expression (`x: T = expr`)
        if let Some(def_node) = default_node {
            return self.desugar_default_node(at, default_file, def_node, target_ty);
        }
        Ok(None)
    }

    fn desugar_ct_default_val(&mut self, at: NodeId, val: &CtValue, target_ty: TypeId) -> Result<CoreId, String> {
        match val {
            CtValue::Member(mname) => {
                if let Some(idx) = self.variant_index(target_ty, *mname) {
                    return Ok(self.node(Kind::Variant { index: idx, payload: CoreRange::EMPTY }, target_ty, at));
                }
                Ok(self.node(Kind::Const(val.clone()), target_ty, at))
            }
            CtValue::Variant { index, .. } => {
                Ok(self.node(Kind::Variant { index: *index, payload: CoreRange::EMPTY }, target_ty, at))
            }
            _ => Ok(self.node(Kind::Const(val.clone()), target_ty, at)),
        }
    }

    fn with_default_owner(&mut self, f: crate::ids::EntityId) -> &mut Self {
        self.default_owner = Some(f);
        self
    }

    fn default_on_vm(
        &mut self,
        def_file: crate::ids::FileId,
        def_node: NodeId,
        problems: &[crate::comptime::fold::Located],
    ) -> Result<Option<CtValue>, String> {
        let needs_vm = !problems.is_empty()
            && problems.iter().all(|p| matches!(p.problem, crate::comptime::fold::Problem::NeedsVm));
        let Some(owner) = self.default_owner.filter(|&f| needs_vm && self.s.entities.get(f).file == def_file) else {
            return Ok(None);
        };
        let of = std::sync::Arc::new(crate::units::entity::InstanceOf {
            f: owner,
            binders: Box::new([]),
            const_binders: Box::new([]),
            ext: Box::new([]),
            run: None,
        });
        let cid = self.s.entities.get_or_create_run_instance(self.stages, &of, def_node);
        self.s.entities.mark_implicit_comptime(cid);
        let unit = crate::units::UnitId::Entity(cid);
        match self.stages.check_stage(unit, crate::units::EntityStage::Runnable) {
            Err(Some(key)) => {
                self.need.borrow_mut().push(key);
                Err("waiting on comptime default".to_owned())
            }
            Ok(()) => Ok(self.s.comptime.get(&cid).map(|v| v.clone())),
            Err(None) => Ok(None),
        }
    }

    fn desugar_default_node(
        &mut self,
        at: NodeId,
        def_file: crate::ids::FileId,
        def_node: NodeId,
        target_ty: TypeId,
    ) -> Result<Option<CoreId>, String> {
        let def_tree = self.s.sources.tree(def_file);
        let def_tokens = self.s.sources.lexed(def_file);
        let ident_in = |node: NodeId| -> Option<IdentifierId> {
            let tok = def_tree.token(node)?;
            matches!(def_tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier)
                .then(|| def_tokens.get_identifier(tok))
        };
        // Implicit enum variant default (`.none`, `.ok`)
        if def_tree.kind(def_node) == K::ImplicitMember
            && let Some(tok) = def_tree.tokens(def_node).find(|&tk| {
                matches!(def_tokens.get_kind(tk), Tok::Identifier | Tok::RawIdentifier)
            })
        {
            let vname = def_tokens.get_identifier(tok);
            if let Some(idx) = self.variant_index(target_ty, vname) {
                return Ok(Some(self.node(Kind::Variant { index: idx, payload: CoreRange::EMPTY }, target_ty, at)));
            }
        }
        // Compile-time foldable default (`8080`, `"localhost"`, `true`, `1 + 2`, `.b(42)`, etc.)
        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
        let env = crate::comptime::fold::Env::new(def_file);
        // (a struct written with fields left out, `.{}`, holds them at their defaults)
        let folded = folder
            .fold_expected(&env, def_node, Some(target_ty))
            .and_then(|val| crate::types::tags::completed(&mut folder, val, target_ty, 0));
        match folded {
            Ok(val) => return Ok(Some(self.desugar_ct_default_val(at, &val, target_ty)?)),
            Err(crate::comptime::fold::Stop::Wait(k)) => {
                self.need.borrow_mut().push(k);
                return Err("waiting on comptime default".to_owned());
            }
            // only the compile-time VM can compute it (float arithmetic, say): run it in the scope of the function
            // that declares the default, as the checker does for such an expression
            Err(_) if matches!(def_tree.kind(def_node), K::Binary | K::Prefix | K::Paren) => {
                if let Some(v) = self.default_on_vm(def_file, def_node, &folder.problems)? {
                    return Ok(Some(self.desugar_ct_default_val(at, &v, target_ty)?));
                }
            }
            Err(_) => {}
        }
        // Empty slice default (`labels: Slice(T) = []`)
        if def_tree.kind(def_node) == K::Array
            && def_tree.nodes(def_node).next().is_none()
            && let Type::Nominal { entity, args: sargs } = self.s.types.get(target_ty)
            && Some(*entity) == self.s.well_known.slice
            && let Some(CtValue::Type(elem_ty)) = sargs.first()
        {
            return Ok(Some(self.node(
                Kind::SliceFromArray { array: None, elem_ty: *elem_ty, len: 0 },
                target_ty,
                at,
            )));
        }
        // Call-site `#loc` default (`at: Loc = #loc`)
        if def_tree.kind(def_node) == K::HashName {
            return Ok(Some(self.loc_here(at, target_ty)));
        }
        // Struct literal default (`.{}`, `Foo.{}`, `.{ x = 1 }`) — handles both ZST markers and structs
        // with runtime field defaults recursively.
        if matches!(def_tree.kind(def_node), K::ImplicitStruct | K::StructLit)
            && let Type::Nominal { entity, args } = self.s.types.get(target_ty).clone()
            && self.s.entities.get(entity).kind == EntityKind::Struct
            && let Some(Header::Record(rh)) = self.header(entity)
        {
            let rec_file = self.s.entities.get(entity).file;
            let rec_fields = self
                .s
                .resolve_record_fields_cached(self.stages, entity, &args, rh)
                .unwrap_or(std::borrow::Cow::Borrowed(&rh.fields));
            let inits: SmallVec<[NodeId; 4]> = def_tree
                .nodes(def_node)
                .filter(|&c| def_tree.kind(c) == K::FieldInit)
                .collect();
            let mut fields = SmallVec::<[CoreId; 8]>::new();
            for rf in rec_fields.iter().filter(|f| !f.compile_time) {
                let rfty = crate::types::subst::subst(self.s, rf.ty, entity, &args);
                let init = inits
                    .iter()
                    .copied()
                    .find(|&i| ident_in(def_tree.child(i, 0)) == Some(rf.name));
                let fv = if let Some(i) = init {
                    let val_node = def_tree.child(i, 1);
                    let expr_node = if def_tree.kind(val_node) == K::None {
                        def_tree.child(i, 0)
                    } else {
                        val_node
                    };
                    let Some(v) = self.desugar_default_node(at, def_file, expr_node, rfty)? else {
                        return Ok(None);
                    };
                    v
                } else {
                    let Some(v) = self.desugar_default_value(
                        at,
                        rf.default,
                        rf.default_file.unwrap_or(rec_file),
                        rf.default_val.as_ref(),
                        rfty,
                    )? else {
                        return Ok(None);
                    };
                    v
                };
                fields.push(fv);
            }
            let fields = self.push_items(&fields);
            return Ok(Some(self.node(Kind::Struct(fields), target_ty, at)));
        }
        // Runtime call default (`.new()`, `.zero()`, `Color.white()`, `FontId.default()`, `makeDefault(...)`).
        if def_tree.kind(def_node) == K::Call {
            return self.desugar_default_call(at, def_file, def_node, target_ty);
        }
        Ok(None)
    }

    fn desugar_default_call(
        &mut self,
        at: NodeId,
        def_file: crate::ids::FileId,
        def_node: NodeId,
        target_ty: TypeId,
    ) -> Result<Option<CoreId>, String> {
        let def_tree = self.s.sources.tree(def_file);
        let def_tokens = self.s.sources.lexed(def_file);
        let ident_in = |node: NodeId| -> Option<IdentifierId> {
            let tok = def_tree.token(node)?;
            matches!(def_tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier)
                .then(|| def_tokens.get_identifier(tok))
        };
        let callee = def_tree.child(def_node, 0);
        let raw_args: SmallVec<[NodeId; 4]> = def_tree.nodes(def_node).skip(1).collect();

        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
        let env = crate::comptime::fold::Env::new(def_file);

        let mut candidates: Vec<(crate::ids::EntityId, Vec<CtValue>)> = Vec::new();
        match def_tree.kind(callee) {
            K::ImplicitMember => {
                let Some(tok) = def_tree.tokens(callee).find(|&tk| {
                    matches!(def_tokens.get_kind(tk), Tok::Identifier | Tok::RawIdentifier)
                }) else {
                    return Ok(None);
                };
                let mname = def_tokens.get_identifier(tok);
                match crate::types::traits::members_of(&mut folder, def_file, target_ty, Some(mname)) {
                    Ok(ms) => candidates = ms,
                    Err(crate::comptime::fold::Stop::Wait(k)) => {
                        self.need.borrow_mut().push(k);
                        return Err("waiting on default static method".to_owned());
                    }
                    Err(_) => return Ok(None),
                }
            }
            K::Member => {
                let base = def_tree.child(callee, 0);
                let Some(mname) = ident_in(def_tree.child(callee, 1)) else {
                    return Ok(None);
                };
                match folder.ty(&env, base) {
                    Ok(recv_ty) => {
                        match crate::types::traits::members_of(&mut folder, def_file, recv_ty, Some(mname)) {
                            Ok(ms) => candidates = ms,
                            Err(crate::comptime::fold::Stop::Wait(k)) => {
                                self.need.borrow_mut().push(k);
                                return Err("waiting on default member method".to_owned());
                            }
                            Err(_) => {}
                        }
                    }
                    Err(crate::comptime::fold::Stop::Wait(k)) => {
                        self.need.borrow_mut().push(k);
                        return Err("waiting on default receiver type".to_owned());
                    }
                    Err(_) => {}
                }
                if candidates.is_empty()
                    && def_tree.kind(base) == K::Name
                    && let Some(bname) = ident_in(base)
                    && let crate::names::scope::Lookup::Found(ents) =
                        crate::names::scope::lookup(&self.s.sources, &self.s.entities, def_file, bname)
                {
                    for e in ents {
                        if let EntityKind::Import(crate::units::entity::Import::Module(mod_file)) =
                            self.s.entities.get(e).kind
                            && let crate::names::scope::Offered::Found(fents) = crate::names::scope::offered(
                                &self.s.sources,
                                &self.s.entities,
                                mod_file,
                                mname,
                                def_file,
                            )
                        {
                            for fe in fents {
                                candidates.push((fe, Vec::new()));
                            }
                        }
                    }
                }
            }
            K::Name => {
                let Some(fname) = ident_in(callee) else {
                    return Ok(None);
                };
                match crate::names::scope::lookup(&self.s.sources, &self.s.entities, def_file, fname) {
                    crate::names::scope::Lookup::Found(ents) => {
                        for e in ents {
                            candidates.push((e, Vec::new()));
                        }
                    }
                    crate::names::scope::Lookup::Wait(wf) => {
                        self.need.borrow_mut().push(self.stages.key(
                            crate::units::UnitId::File(wf),
                            crate::units::FileStage::Declared,
                        ));
                        return Err("waiting on default callee module".to_owned());
                    }
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        }

        let type_ty = self.s.types.type_type();
        let positional: SmallVec<[NodeId; 4]> = raw_args
            .iter()
            .copied()
            .filter(|&a| def_tree.kind(a) != K::NamedArg)
            .collect();

        for (f, ext_args) in candidates {
            if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
                continue;
            }
            let Some(Header::Function(fh)) = self.header(f) else {
                return Err("waiting on default callee header".to_owned());
            };
            // Static/free call: skip methods expecting a `self` receiver.
            if fh.params.first().is_some_and(|p| p.name == self.s.common.self_) {
                continue;
            }
            if fh.params.iter().any(|p| p.variadic.is_some()) {
                continue;
            }
            let callee_file = self.s.entities.get(f).file;
            let owner = self.s.entities.get(f).owner;
            let mut out = SmallVec::<[Arg; 4]>::new();
            let mut pos_idx = 0usize;
            let mut ok = true;

            for (i, p) in fh.params.iter().enumerate() {
                let pty = if let Some(ext) = owner
                    && !ext_args.is_empty()
                {
                    crate::types::subst::subst(self.s, p.ty, ext, &ext_args)
                } else {
                    p.ty
                };
                let named = raw_args
                    .iter()
                    .copied()
                    .find(|&a| def_tree.kind(a) == K::NamedArg && ident_in(def_tree.child(a, 0)) == Some(p.name))
                    .map(|a| def_tree.child(a, 1));
                let matched = named.or_else(|| {
                    if pos_idx < positional.len() {
                        let a = positional[pos_idx];
                        pos_idx += 1;
                        Some(a)
                    } else {
                        None
                    }
                });
                if matches!(p.kind, ParamKind::Const | ParamKind::Bake) {
                    if matched.is_none() && (p.default.is_some() || p.default_val.is_some()) {
                        out.push(Arg::DefaultConst(i as u16));
                    } else if p.ty == type_ty {
                        out.push(Arg::Type(at));
                    } else {
                        ok = false;
                        break;
                    }
                } else if let Some(arg_node) = matched {
                    match self.desugar_default_node(at, def_file, arg_node, pty)? {
                        Some(v) => out.push(Arg::Value(v)),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                } else if let Some(v) = self.desugar_default_value(
                    at,
                    p.default,
                    p.default_file.unwrap_or(callee_file),
                    p.default_val.as_ref(),
                    pty,
                )? {
                    out.push(Arg::Value(v));
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && pos_idx == positional.len() {
                let args = self.push_args(&out);
                return Ok(Some(self.node(Kind::Call { f, args }, target_ty, at)));
            }
        }
        Ok(None)
    }

    /// Whether a `$$` argument is known while compiling: written with literals, constants, `$` parameters and operators
    /// on those, or `#run`. A call is not, so that baking never runs one the program didn't ask to run now.
    fn is_known(&self, n: NodeId) -> bool {
        let t = self.tree;
        match t.kind(n) {
            K::Int | K::Real | K::Str | K::Char | K::Bool | K::ImplicitMember | K::Run => true,
            K::NamedArg => self.is_known(t.child(n, 1)),
            K::Paren | K::Prefix | K::Binary => t.nodes(n).all(|c| self.is_known(c)),
            // `Color.red`
            K::Member => matches!(self.side.res(t.child(n, 0)), Resolution::Entity(_)),
            K::Name => match self.side.res(n) {
                Resolution::Local(decl) => t.kind(decl) == K::Const,
                Resolution::Param(i) => self.h.params.get(i as usize).is_some_and(|p| p.kind == ParamKind::Const),
                Resolution::Entity(e) => self.s.entities.get(e).kind == EntityKind::Constant,
                Resolution::None => true,
            },
            _ => false,
        }
    }

    /// The record of a type that is a value while a `#run` executes: a call of `typeInfo`, whose `$$T` takes it as an
    /// ordinary argument.
    fn type_info_lookup(&mut self, n: NodeId, ty_node: NodeId) -> Result<CoreId, String> {
        let (Some(lookup), Some(info_ty)) = (self.s.well_known.type_info, crate::lower::typeinfo::type_info_struct_ty(self.s)) else {
            return Err(self.not_yet(n, "a type record lookup without `core.reflection`"));
        };
        // nothing else names the lookup, so ask for its header here (waiting for it if need be)
        if self.header(lookup).is_none() {
            return Err(self.not_yet(n, "a type record lookup that isn't declared yet"));
        }
        let value = self.expr(ty_node)?;
        let args = self.push_args(&[Arg::Value(value)]);
        Ok(self.node(Kind::Call { f: lookup, args }, info_ty, n))
    }

    /// `s.field`, `t.0`: a run-time field of a struct, an element of a tuple; a member of a compile-time value is folded.
    /// Whether `n` reads a `type` that only has a value at run time: a local, or a plain `T: type` parameter (a `$T` one
    /// is known per instance).
    fn is_type_value(&self, n: NodeId) -> bool {
        match self.side.res(n) {
            Resolution::Local(decl) => {
                self.tree.kind(decl) != K::Const
                    && (self.ty(n).ok() == Some(self.s.types.type_type())
                        || self.side.ty(n) == Some(self.s.types.type_type()))
            }
            Resolution::Param(i) => self
                .h
                .params
                .get(i as usize)
                .is_some_and(|p| p.kind == ParamKind::Run && p.ty == self.s.types.type_type()),
            _ => false,
        }
    }

    /// The position `x.#insert(m.index)` spliced in for a tuple's element.
    fn spliced_index(&self, field: NodeId) -> Option<u32> {
        match self.side.expansion(field) {
            Some(crate::check::side::ExpandedCode::Const(CtValue::Int(i))) if self.tree.kind(field) == K::Insert => {
                u32::try_from(*i).ok()
            }
            _ => None,
        }
    }

    fn member(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        if let Some(&DynInfo::Field { trait_entity, slot, ty }) = self.side.dyn_op(n) {
            let receiver = self.expr(base)?;
            return Ok(self.node(Kind::DynField { receiver, trait_entity, slot }, ty, n));
        }
        // `DynamicMember` read (`x.foo` -> `x.getMember("foo")`).
        if let Resolution::Entity(f) = self.side.res(n)
            && self.s.entities.get(f).name == Some(self.s.common.get_member)
            && let Some(fname) = self.ident(field)
        {
            let ty = self.ty(n)?;
            let recv_core = if let Some(plan) = self.side.deref_plan(n).cloned()
                && !plan.steps.is_empty()
            {
                self.apply_deref_steps_expr(base, &plan.steps, n, false)?
            } else {
                self.expr(base)?
            };
            let name_bytes = self.s.stores.identifiers().get(fname).as_bytes().to_vec();
            let pre_idx = self.const_args.len() as u32;
            self.const_args.push(CtValue::Bytes(Arc::from(name_bytes.into_boxed_slice())));
            let str_ty = self
                .s
                .well_known
                .default_string
                .and_then(|e| match self.s.entities.header(e) {
                    Some(Header::Constant(CtValue::Type(t))) => Some(*t),
                    _ => Some(self.s.entities.nominal_type(e, &self.s.types)),
                })
                .unwrap_or(self.s.types.error());
            let args = self.push_args(&[
                Arg::Value(recv_core),
                Arg::Const { file: self.file, node: field, ty: str_ty, pre: Some(pre_idx) },
            ]);
            return Ok(self.node(Kind::Call { f, args }, ty, n));
        }
        // Module-qualified entity read (`mod.CONST`, `mod.Type`, `mod.fnVal`)
        if matches!(self.side.res(n), Resolution::Entity(_)) {
            return self.name(n);
        }
        // `T.Info.{size, align, bits, lanes, kind, format, name}` and
        // `T.Info.flags.{copy, needsDrop, zeroValid, noPadding, allBitsValid, sized, pinned, signed, scalable, isPacked, isTransparent, comptimeOnly}`:
        // fold directly from the per-`TypeId` cached `TypeSummary` without needing a runtime blob.
        if let Some(fname) = self.ident(field) {
            let c = &self.s.common;
            let info_node = if fname == c.size
                || fname == c.align
                || fname == c.bits
                || fname == c.lanes
                || fname == c.kind
                || fname == c.format
                || fname == c.name
            {
                Some(base)
            } else if (fname == c.copy
                || fname == c.needs_drop
                || fname == c.zero_valid
                || fname == c.no_padding
                || fname == c.all_bits_valid
                || fname == c.sized
                || fname == c.pinned
                || fname == c.signed
                || fname == c.scalable
                || fname == c.is_packed
                || fname == c.is_transparent
                || fname == c.comptime_only
                || fname == c.explicit_drop)
                && t.kind(base) == K::Member
                && self.ident(t.child(base, 1)) == Some(c.flags)
            {
                Some(t.child(base, 0))
            } else {
                None
            };
            if let Some(info_node) = info_node
                && t.kind(info_node) == K::Member
                && self.ident(t.child(info_node, 1)) == Some(c.info)
                // a type that is a run-time value is read from its record, looked up while the code runs (below)
                && !self.is_type_value(t.child(info_node, 0))
            {
                let ty_node = t.child(info_node, 0);
                let ty = self.ty(n)?;
                let type_ty = self.s.types.intern(Type::Type);
                let ty_expr = (self.side.ty(ty_node) == Some(type_ty))
                    .then(|| self.expr(ty_node).ok())
                    .flatten();
                return Ok(self.node(Kind::TypeInfoField { ty_node, ty_expr, field: fname }, ty, n));
            }
        }
        // Direct zero-copy parameter projection for `..pack: Schema` (`pack.field` -> `Kind::Param(idx)`).
        if t.kind(base) == K::Name
            && let Resolution::Local(decl) = self.side.res(base)
            && t.kind(decl) == K::ParamSplice
            && let Some(pack) = self.h.packs.iter().find(|pk| pk.decl == decl)
            && let Some(fname) = self.ident(field)
        {
            let start = pack.start as usize;
            let end = (start + pack.len as usize).min(self.h.params.len());
            if let Some((off, p)) = self.h.params[start..end].iter().enumerate().find(|(_, p)| p.name == fname) {
                return Ok(self.node(Kind::Param((start + off) as u16), p.ty, n));
            }
        }
        let bty = self.ty(base)?;
        let ty = self.ty(n)?;
        // `x.Type` reads the static type of `x` as a compile-time `type` value.
        if self.ident(field) == Some(self.s.common.type_field) && ty == self.s.types.type_type() {
            return Ok(self.node(Kind::Const(CtValue::Type(bty)), ty, n));
        }
        // `t.Info` of a type that is a run-time value (a local, or a plain `T: type` parameter, in code that executes in
        // a `#run`): looked up while it runs
        if self.ident(field) == Some(self.s.common.info) && self.is_type_value(base) {
            return self.type_info_lookup(n, base);
        }
        // `T.Info`: whole `TypeInfo` descriptor (for `ptrOf(T.Info)`, `T.Info.detail`, or `in TypeInfo`).
        if self.ident(field) == Some(self.s.common.info) && bty == self.s.types.type_type() {
            if t.kind(base) == K::Member
                && self.ident(t.child(base, 1)) == Some(self.s.common.type_field)
                && let Ok(target_ty) = self.ty(t.child(base, 0))
            {
                return Ok(self.node(Kind::TypeInfo { ty_node: None, target_ty }, ty, n));
            }
            return Ok(self.node(
                Kind::TypeInfo { ty_node: Some(base), target_ty: crate::ids::TypeId::INVALID },
                ty,
                n,
            ));
        }
        // Auto-deref through `Deref` / `UnsafeDeref` (recorded by checker in `side.deref_plan(n)`).
        if let Some(plan) = self.side.deref_plan(n).cloned()
            && !plan.steps.is_empty()
        {
            let mut cur = self.apply_deref_steps_expr(base, &plan.steps, n, false)?;
            let cur_ty = self.ty_of(cur);
            if let Type::Tuple { names, .. } = self.s.types.get(cur_ty) {
                let names: &'a [IdentifierId] = names;
                let index = if let Some(i) = self.spliced_index(field) {
                    Some(i)
                } else if t.kind(field) == K::Name
                    && self.tokens.get_kind(t.token(field).expect("a name")) == Tok::IntLiteral
                {
                    let at = t.token(field).expect("a literal");
                    self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_u32()
                } else {
                    let name = self.ident(field);
                    names.iter().position(|&m| Some(m) == name).map(|i| i as u32)
                };
                let index = index.ok_or_else(|| self.not_yet(n, "a tuple member that is no element"))?;
                return Ok(self.node(Kind::Element { base: cur, index }, ty, n));
            }
            let name = self.ident(field).ok_or_else(|| self.not_yet(n, "a member with no name"))?;
            if let Some(path) = self.resolve_field_path(cur_ty, name) {
                for (step, step_ty) in path {
                    cur = self.node(Kind::Field { base: cur, name: step }, step_ty, n);
                }
                return Ok(cur);
            }
        }
        // a tuple's element, by its place or its name
        if let Type::Tuple { names, .. } = self.s.types.get(bty) {
            let names: &'a [IdentifierId] = names;
            let index = if let Some(i) = self.spliced_index(field) {
                Some(i)
            } else if t.kind(field) == K::Name && self.tokens.get_kind(t.token(field).expect("a name")) == Tok::IntLiteral {
                let at = t.token(field).expect("a literal");
                self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_u32()
            } else {
                let name = self.ident(field);
                names.iter().position(|&m| Some(m) == name).map(|i| i as u32)
            };
            let index = index.ok_or_else(|| self.not_yet(n, "a tuple member that is no element"))?;
            let b = self.expr(base)?;
            return Ok(self.node(Kind::Element { base: b, index }, ty, n));
        }
        let rec_info = match self.s.types.get(bty) {
            Type::Nominal { entity, args } => match self.header(*entity) {
                Some(Header::Record(h))
                    if matches!(self.s.entities.get(*entity).kind, EntityKind::Struct | EntityKind::Union) =>
                {
                    Some((*entity, args.clone(), h))
                }
                _ => None,
            },
            _ => None,
        };
        // a variant with no payload named through its type (`Shape.dot`)
        if bty == self.s.types.type_type()
            && let Some(name) = self.ident(field)
            && let Some(index) = self.variant_index(ty, name)
        {
            return Ok(self.node(Kind::Variant { index, payload: CoreRange::EMPTY }, ty, n));
        }
        // a member of a compile-time value (`intSpec(a.Type).bits`): folded per instance
        let Some((_entity, _args, _h)) = rec_info else {
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
        };
        let name = self.ident(field).ok_or_else(|| self.not_yet(n, "a member with no name"))?;
        if let Some(path) = self.resolve_field_path(bty, name) {
            let mut cur = self.expr(base)?;
            for (step, step_ty) in path {
                cur = self.node(Kind::Field { base: cur, name: step }, step_ty, n);
            }
            return Ok(cur);
        }
        if self.has_compile_time_field(bty, name, 0) {
            return Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n));
        }
        Err(self.not_yet(n, "a member that is no run-time field"))
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`.
    fn ir_snippet(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let binds = t.child(n, 0);
        let mut values = Vec::new();
        let mut types = Vec::new();
        let mut attrs = Vec::new();
        let mut spreads = Vec::new();
        let strict = t.tokens(n).any(|at| {
            self.tokens.get_kind(at) == Tok::Identifier && self.s.stores.identifiers().get(self.tokens.get_identifier(at)) == "strict"
        });
        if t.kind(binds) != K::None {
            for bind in t.nodes(binds).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(bind).collect();
                match t.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let Some(name) = t.tokens(parts[0]).find(|&at| self.tokens.get_kind(at) == Tok::Identifier) else { continue };
                        let v = self.expr(parts[1])?;
                        values.push((self.tokens.get_identifier(name), v));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let name = self.ident(parts[0]).ok_or_else(|| self.not_yet(bind, "a type binding with no name"))?;
                        types.push((name, parts[1]));
                    }
                    Some(BuiltinForm::IrSpread) => spreads.push((parts[0], self.ty(parts[0])?)),
                    Some(BuiltinForm::IrAttrBind) => {
                        let name = self.ident(parts[0]).ok_or_else(|| self.not_yet(bind, "an attribute binding with no name"))?;
                        attrs.push((name, parts[1], self.ty(parts[1])?));
                    }
                    _ => {}
                }
            }
        }
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Ir { file: self.file, form: n, values: values.into(), types: types.into(), attrs: attrs.into(), spreads: spreads.into(), strict }, ty, n))
    }

    // MARK: KeyPaths

    /// `\Point.y`, `\.name`, `\Option(i32).some`: lowered via its resolved [`CtKeyPath`].
    fn keypath(&mut self, n: NodeId) -> Result<CoreId, String> {
        let ty = self.ty(n)?;
        let Some(ct) = self.side.keypath(n).cloned() else {
            return Err(self.not_yet(n, "an unresolved key path"));
        };
        if let Type::Fn { params, result, .. } = self.s.types.get(ty).clone() {
            return self.keypath_closure(n, &ct, ty, params[0], result);
        }
        Ok(self.node(Kind::KeyPathOffset(Box::new(ct)), ty, n))
    }

    /// `\.name` as a function: a closure of no captures that reads the path from its argument.
    fn keypath_closure(&mut self, n: NodeId, ct: &CtKeyPath, fn_ty: TypeId, root: TypeId, result: TypeId) -> Result<CoreId, String> {
        let CtKeyPath::Field { steps, .. } = ct else {
            return Err(self.not_yet(n, "this key path as a function"));
        };
        // (reading out of the borrowed argument copies, which only a plain value allows)
        if !self.s.types.has_param(result) && !crate::types::header::is_copy(self.s, result) {
            return Err(self.not_yet(n, "a key path to a value that is not `Copy` as a function"));
        }
        let (outer_nodes, outer_args) = (std::mem::take(&mut self.nodes), std::mem::take(&mut self.args));
        let mut cur = self.node(Kind::Param(1), root, n);
        let mut cur_ty = root;
        for &step in steps.iter() {
            match step {
                KeyPathStep::Field(name) => {
                    let path = self.resolve_field_path(cur_ty, name).ok_or_else(|| self.not_yet(n, "a key path field step"))?;
                    for (name, next) in path {
                        cur = self.node(Kind::Field { base: cur, name }, next, n);
                        cur_ty = next;
                    }
                }
                KeyPathStep::TupleIndex(index) => {
                    let Type::Tuple { elems, .. } = self.s.types.get(cur_ty) else {
                        return Err(self.not_yet(n, "a key path tuple index"));
                    };
                    cur_ty = elems[index as usize];
                    cur = self.node(Kind::Element { base: cur, index }, cur_ty, n);
                }
            }
        }
        cur = self.node(Kind::Return(Some(cur)), self.unit(), n);
        let nodes = std::mem::replace(&mut self.nodes, outer_nodes);
        let args = std::mem::replace(&mut self.args, outer_args);
        let closure = self.closures.len() as u32;
        self.closures.push(super::core::ClosureBody {
            at: n,
            params: Box::new([root]),
            param_modes: Box::new([Mode::Default]),
            result,
            captures: Box::default(),
            owned: false,
            escapes: true,
            consumes_captures: false,
            called_once: false,
            is_thin: false,
            contextless: false,
            inline_hint: true,
            outline_key: None,
            body: super::core::Body {
                posts: Box::default(),
                contract: Box::default(),
                olds: Box::default(),
                measure: None,
                file: self.file,
                nodes,
                locals: Default::default(),
                args,
                items: Default::default(),
                fields: Default::default(),
                exp_locs: Default::default(),
                closures: Default::default(),
                ct_quotes: Default::default(),
                ct_token_quotes: Default::default(),
                ct_interps: Default::default(),
                const_args: Default::default(),
                local_consts: Default::default(),
                loop_hints: Default::default(),
                call_tailcalls: Default::default(),
                root: cur,
                owned: Box::default(),
                copies: self.side.copies.as_slice().into(),
            },
        });
        let captures = self.push_args(&[]);
        Ok(self.node(Kind::MakeClosure { closure, captures }, fn_ty, n))
    }

    /// `base[idx]`: static key-path field/element chain, runtime `KeyPathGet`, or `[]` operator overload.
    fn index(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let base = t.child(n, 0);
        let indices: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
        if indices.len() == 1 {
            let idx = indices[0];
            // Static key path literal (`p[\Point.y]`, `p[\.address.city]`, `p[\.0]`): direct field/element chain!
            if let Some(CtKeyPath::Field { root, steps, .. }) = self.side.keypath(idx).cloned() {
                let mut cur_val = self.expr(base)?;
                let mut cur_ty = root;
                for &step in steps.iter() {
                    match step {
                        KeyPathStep::Field(name) => {
                            let path = self
                                .resolve_field_path(cur_ty, name)
                                .ok_or_else(|| self.not_yet(idx, "a key path field step"))?;
                            for (step_name, next_ty) in path {
                                cur_val = self.node(Kind::Field { base: cur_val, name: step_name }, next_ty, n);
                                cur_ty = next_ty;
                            }
                        }
                        KeyPathStep::TupleIndex(ti) => {
                            let next_ty = match self.s.types.get(cur_ty) {
                                Type::Tuple { elems, .. } => *elems
                                    .get(ti as usize)
                                    .ok_or_else(|| self.not_yet(idx, "a key path tuple index"))?,
                                _ => return Err(self.not_yet(idx, "a key path tuple index")),
                            };
                            cur_val = self.node(Kind::Element { base: cur_val, index: ti }, next_ty, n);
                            cur_ty = next_ty;
                        }
                    }
                }
                return Ok(cur_val);
            }
            // Runtime `KeyPath(Root, Value)` value (`p[kp]`): byte-offset read
            if self.is_keypath_node(idx) {
                let base_val = self.expr(base)?;
                let kp_val = self.expr(idx)?;
                let ty = self.ty(n)?;
                return Ok(self.node(Kind::KeyPathGet { base: base_val, kp: kp_val }, ty, n));
            }
            // Inside a generic template, `xs[i]` on `Slice($T)` (where `[]` is deferred or resolves to
            // `std.core.index.[]`) lowers directly to `Kind::ArrayIndex` with element type `$T` so
            // DIL's `gen` dialect can lower it to bounds-checked `memref.load` on `memref<?x!gen.t<pos>>`.
            if self.s.entities.instance_of(self.me).is_none()
                && self.h.has_generic_params
                && self.ty(idx).is_ok_and(|it| matches!(self.s.types.get(it), Type::Index { .. } | Type::Int { .. }))
                && let Ok(bty) = self.ty(base)
                && let Type::Nominal { entity, args } = self.s.types.get(bty).clone()
                && Some(entity) == self.s.well_known.slice
                && let [CtValue::Type(elem_ty)] = args.as_ref()
                && matches!(self.s.types.get(*elem_ty), Type::Param { owner, .. } if *owner == self.me)
            {
                let base_val = self.expr(base)?;
                let idx_val = self.expr(idx)?;
                return Ok(self.node(Kind::ArrayIndex { base: base_val, index: idx_val }, *elem_ty, n));
            }
        }
        // Fallback: `[]` operator overload
        if matches!(self.side.res(n), Resolution::Entity(_)) {
            let mut all = SmallVec::<[NodeId; 3]>::new();
            all.push(base);
            all.extend_from_slice(&indices);
            return self.call_resolved(n, n, &all);
        }
        // Raw inline array or memref storage (`self.raw[i]` inside `FixedArray.[]` / `Slice.[]`),
        // optionally reached through a `Deref` chain.
        if indices.len() == 1 {
            if let Some(plan) = self.side.deref_plan(n).cloned()
                && !plan.steps.is_empty()
            {
                let base_val = self.apply_deref_steps_expr(base, &plan.steps, n, false)?;
                let bty = self.ty_of(base_val);
                if matches!(self.s.types.get(bty), Type::Array { .. } | Type::MemRef { .. }) {
                    let idx_val = self.expr(indices[0])?;
                    let ty = self.ty(n)?;
                    return Ok(self.node(Kind::ArrayIndex { base: base_val, index: idx_val }, ty, n));
                }
            }
            if let Ok(bty) = self.ty(base)
                && matches!(self.s.types.get(bty), Type::Array { .. } | Type::MemRef { .. })
            {
                let base_val = self.expr(base)?;
                let idx_val = self.expr(indices[0])?;
                let ty = self.ty(n)?;
                return Ok(self.node(Kind::ArrayIndex { base: base_val, index: idx_val }, ty, n));
            }
        }
        Err(self.not_yet(n, "indexing"))
    }

    /// Desugar-inlines a call to an `@inline` function with a `@caller` return-scope parameter directly
    /// into the caller's `Core` IR so `return@ret val` returns out of the caller frame (running all open
    /// `defer`s and drops in LIFO order) while normal `return v` yields the call's value.
    fn desugar_caller_inline(
        &mut self,
        call_at: NodeId,
        cc: crate::check::side::CallerCallInfo,
        args: &[NodeId],
    ) -> Result<CoreId, String> {
        let callee_base = self.s.entities.get(cc.f);
        let is_inst = !cc.binders.is_empty() || !cc.const_binders.is_empty() || !cc.ext.is_empty();
        let body_entity = if is_inst {
            let of = crate::units::entity::InstanceOf {
                f: cc.f,
                binders: cc.binders.clone(),
                const_binders: cc.const_binders.clone(),
                ext: cc.ext.clone(),
                run: None,
            };
            let inst_e = self.s.entities.get_or_create_instance(self.stages, of, *callee_base);
            let cf = self.s.entities.instance_call_site(self.me).unwrap_or(self.file);
            if cf != callee_base.file {
                self.s.entities.set_instance_call_site(inst_e, cf);
            }
            inst_e
        } else {
            cc.f
        };

        // Guard against recursive `@caller` inlining.
        if body_entity == self.me || self.inline_frames.iter().any(|f| f.callee_entity == body_entity) {
            return Err(self.not_yet(call_at, "recursive `@caller` function cannot be inlined"));
        }

        let body_key = self.stages.key(crate::units::UnitId::Entity(body_entity), crate::units::EntityStage::Body);
        if !self.stages.reached(body_key) {
            self.need.borrow_mut().push(body_key);
            return Ok(self.node(Kind::Unit, self.ty(call_at).unwrap_or_else(|_| self.unit()), call_at));
        }

        let callee_ent = self.s.entities.get(body_entity);
        let callee_file = callee_ent.file;
        let callee_tree = self.s.sources.tree(callee_file);
        let callee_tokens = self.s.sources.lexed(callee_file);
        let Some(callee_side) = (if is_inst {
            self.s.instance_sides.get(&body_entity)
        } else {
            self.s.sides.get(&callee_file)
        }) else {
            self.need.borrow_mut().push(body_key);
            return Ok(self.node(Kind::Unit, self.ty(call_at).unwrap_or_else(|_| self.unit()), call_at));
        };
        let Some(Header::Function(callee_h)) = self.s.entities.header(body_entity) else {
            return Err(self.not_yet(call_at, "`@caller` callee has no function header"));
        };
        let fn_node = callee_tree.child(callee_ent.node, 3);
        let callee_body = callee_tree.child(fn_node, 4);
        if !matches!(callee_tree.kind(callee_body), K::Block | K::ExprBody) {
            return Err(self.not_yet(call_at, "`@caller` callee has no body to inline"));
        }

        // Arrange positional and named arguments in callee parameter order (in the caller's frame!).
        let mut prelude = SmallVec::<[CoreId; 4]>::new();
        let mut param_bindings = SmallVec::<[(u16, super::InlineParam); 4]>::new();
        let mut ordered: SmallVec<[Option<NodeId>; 4]> = SmallVec::from_elem(None, callee_h.params.len());
        let mut pos_idx = 0usize;
        for &a in args {
            if self.tree.kind(a) == K::NamedArg {
                if let Some(name_id) = self.ident(self.tree.child(a, 0))
                    && let Some(idx) = callee_h.params.iter().position(|p| p.name == name_id)
                {
                    ordered[idx] = Some(self.tree.child(a, 1));
                }
            } else {
                while pos_idx < callee_h.params.len() && ordered[pos_idx].is_some() {
                    pos_idx += 1;
                }
                if pos_idx < callee_h.params.len() {
                    ordered[pos_idx] = Some(a);
                    pos_idx += 1;
                }
            }
        }

        let unit = self.unit();
        for (i, p) in callee_h.params.iter().enumerate() {
            if p.caller || !matches!(p.kind, crate::types::header::ParamKind::Run) {
                continue;
            }
            if let Some(arg_node) = ordered[i] {
                if matches!(p.mode, Mode::Inout | Mode::Out) {
                    let inner = super::strip_ref(self.tree, self.tokens, self.s.common.amp, arg_node);
                    let place = self.place(inner)?;
                    param_bindings.push((i as u16, super::InlineParam::Place(place)));
                } else {
                    let raw = self.expr(arg_node)?;
                    let val = if p.mode == Mode::Move {
                        self.consume_moved(raw, arg_node)
                    } else {
                        raw
                    };
                    let l = self.hidden(call_at, p.ty, false);
                    if p.mode == Mode::Move {
                        self.register_owned(super::DropTarget::Local(l), p.ty);
                    }
                    prelude.push(self.node(Kind::Let { local: l, value: val }, unit, call_at));
                    param_bindings.push((i as u16, super::InlineParam::Local(l, p.ty)));
                }
            } else if let Some(def_node) = p.default {
                // Evaluate default expression in callee's file context.
                let def_file = p.default_file.unwrap_or(callee_file);
                let saved_file = self.file;
                let saved_tree = self.tree;
                let saved_tokens = self.tokens;
                let saved_side = self.side;
                let saved_exp = self.expansion_at;
                self.file = def_file;
                self.tree = self.s.sources.tree(def_file);
                self.tokens = self.s.sources.lexed(def_file);
                if let Some(ds) = self.s.sides.get(&def_file) {
                    self.side = ds;
                }
                self.expansion_at = Some(self.expansion_at.unwrap_or(call_at));
                let def_val = self.expr(def_node);
                self.file = saved_file;
                self.tree = saved_tree;
                self.tokens = saved_tokens;
                self.side = saved_side;
                self.expansion_at = saved_exp;
                let val = def_val?;
                let l = self.hidden(call_at, p.ty, false);
                if p.mode == Mode::Move {
                    self.register_owned(super::DropTarget::Local(l), p.ty);
                }
                prelude.push(self.node(Kind::Let { local: l, value: val }, unit, call_at));
                param_bindings.push((i as u16, super::InlineParam::Local(l, p.ty)));
            }
        }

        let res_ty = self.ty(call_at)?;
        let normal_return_loop = {
            let id = super::LoopId(self.next_loop);
            self.next_loop += 1;
            id
        };
        let caller_return_target = if cc.forward_from.is_some() {
            self.inline_frames
                .last()
                .map(|f| f.caller_return_target)
                .unwrap_or(super::CallerReturnTarget::EnclosingFn)
        } else if let Some(outer) = self.inline_frames.last() {
            super::CallerReturnTarget::InlineScope {
                to: outer.normal_return_loop,
                block_depth_base: outer.block_depth_base,
                loops_base: outer.loops_base,
            }
        } else {
            super::CallerReturnTarget::EnclosingFn
        };

        let new_scope = self.next_scope;
        self.next_scope += 1;
        let saved_inline_params = std::mem::replace(&mut self.active_inline_params, param_bindings);
        self.inline_frames.push(super::InlineFrame {
            callee_entity: body_entity,
            saved_me: self.me,
            saved_file: self.file,
            saved_tree: self.tree,
            saved_tokens: self.tokens,
            saved_side: self.side,
            saved_h: self.h,
            saved_scope: self.current_scope,
            saved_expansion_at: self.expansion_at,
            saved_active_exp: self.active_exp,
            saved_splices: self.splices,
            saved_inline_params,
            block_depth_base: self.block_depth,
            loops_base: self.loops.len(),
            normal_return_loop,
            caller_param: cc.caller_param,
            caller_return_target,
        });
        self.me = body_entity;
        self.file = callee_file;
        self.tree = callee_tree;
        self.tokens = callee_tokens;
        self.side = callee_side;
        self.h = callee_h;
        self.current_scope = new_scope;
        self.expansion_at = Some(self.expansion_at.unwrap_or(call_at));
        self.active_exp = None;
        self.splices = None;

        let (posts_base, olds_base) = (self.posts.len(), self.spliced_olds.len());
        let body_res = if callee_tree.kind(callee_body) == K::Block {
            self.block(callee_body)
        } else {
            self.expr(callee_tree.child(callee_body, 0))
        };

        let frame = self.inline_frames.pop().expect("balanced inline frame");
        self.me = frame.saved_me;
        self.file = frame.saved_file;
        self.tree = frame.saved_tree;
        self.tokens = frame.saved_tokens;
        self.side = frame.saved_side;
        self.h = frame.saved_h;
        self.current_scope = frame.saved_scope;
        self.expansion_at = frame.saved_expansion_at;
        self.active_exp = frame.saved_active_exp;
        self.splices = frame.saved_splices;
        self.active_inline_params = frame.saved_inline_params;

        let inner = body_res?;
        let mut scope_node = self.node(Kind::Scope { id: normal_return_loop, body: inner }, res_ty, call_at);
        // the callee's `post`s are about what it gives back, not what the function it is spliced into returns
        prelude.extend(self.spliced_olds.drain(olds_base..));
        let posts: SmallVec<[(crate::desugar::core::LocalId, CoreId); 2]> = self.posts.drain(posts_base..).collect();
        if !posts.is_empty() {
            let unit = self.unit();
            let mut checks = SmallVec::<[CoreId; 4]>::new();
            for (local, check) in posts {
                checks.push(self.node(Kind::Let { local, value: scope_node }, unit, call_at));
                checks.push(check);
                scope_node = self.node(Kind::Local(local), res_ty, call_at);
            }
            let stmts = self.push_items(&checks);
            scope_node = self.node(Kind::Block { stmts, value: Some(scope_node) }, res_ty, call_at);
        }
        if prelude.is_empty() {
            Ok(scope_node)
        } else {
            let stmts = self.push_items(&prelude);
            Ok(self.node(Kind::Block { stmts, value: Some(scope_node) }, res_ty, call_at))
        }
    }

    /// `p.*`: place indirection via `core.deref`, or any postfix `fn.op` operator (e.g. `e?`).
    fn postfix(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let operand = t.nodes(n).next().ok_or_else(|| self.not_yet(n, "a postfix with no operand"))?;
        if self.ident(n) != Some(self.s.common.dot_star) {
            return self.call_resolved(n, n, &[operand]);
        }
        if let Some(plan) = self.side.deref_plan(n).cloned()
            && !plan.steps.is_empty()
        {
            return self.apply_deref_steps_expr(operand, &plan.steps, n, false);
        }
        let ptr = self.expr(operand)?;
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Deref(ptr), ty, n))
    }

    /// True if expression `idx` has type `KeyPath(Root, Value)` (handling `K::Name` locals/params whose
    /// type lives on the declaration rather than `side.ty`).
    fn is_keypath_node(&self, idx: NodeId) -> bool {
        let Some(kp_entity) = self.s.well_known.key_path else { return false };
        let idx = self.unwrap_parens(idx);
        let ty = if self.tree.kind(idx) == K::Name {
            match self.side.res(idx) {
                Resolution::Local(decl) => self
                    .lookup_local(decl)
                    .map(|l| self.locals[l.0 as usize].ty)
                    .or_else(|| self.param_of(decl).map(|i| self.h.params[i as usize].ty)),
                Resolution::Param(i) => self.h.params.get(i as usize).map(|p| p.ty),
                _ => self.side.ty(idx),
            }
        } else {
            self.side.ty(idx)
        };
        matches!(ty.map(|t| self.s.types.get(t)), Some(Type::Nominal { entity, .. }) if *entity == kp_entity)
    }

    /// Desugars `base[idx] = rhs` when `idx` is a `KeyPath`.
    pub(super) fn desugar_keypath_assign(
        &mut self,
        assign_node: NodeId,
        base: NodeId,
        idx: NodeId,
        rhs: NodeId,
    ) -> Result<Option<CoreId>, String> {
        let unit = self.unit();
        // Static key path literal (`p[\.y] = v`, `u[\.addr.city] = v`): extend Place directly if all steps are fields.
        if let Some(CtKeyPath::Field { steps, .. }) = self.side.keypath(idx).cloned() {
            if steps.iter().all(|s| matches!(s, KeyPathStep::Field(_))) {
                let mut place = self.place(base)?;
                let mut all_fields: SmallVec<[IdentifierId; 6]> = self.fields[place.fields.as_usize_range()].into();
                for s in steps.iter() {
                    if let KeyPathStep::Field(id) = *s {
                        all_fields.push(id);
                    }
                }
                let start = self.fields.len() as u32;
                self.fields.extend_from_slice(&all_fields);
                place.fields = CoreRange { start, len: all_fields.len() as u32 };
                let value = self.expr(rhs)?;
                return Ok(Some(self.node(Kind::Assign { place, value }, unit, assign_node)));
            }
            // Tuple index step inside static key path: lower via KeyPathSet with static offset
            let place = self.place(base)?;
            let kp = self.expr(idx)?;
            let value = self.expr(rhs)?;
            return Ok(Some(self.node(Kind::KeyPathSet { place, kp, value }, unit, assign_node)));
        }
        // Runtime `KeyPath(Root, Value)` variable (`p[kp] = v`)
        if self.is_keypath_node(idx) {
            let place = self.place(base)?;
            let kp = self.expr(idx)?;
            let value = self.expr(rhs)?;
            return Ok(Some(self.node(Kind::KeyPathSet { place, kp, value }, unit, assign_node)));
        }
        Ok(None)
    }

    /// Desugars compiler-bound `KeyPath` / `MemberPath` / `CasePath` intrinsics (`offsetOf`, `name`, `path`, `extract`, `embed`).
    fn desugar_keypath_call(
        &mut self,
        n: NodeId,
        f: crate::ids::EntityId,
        args: &[NodeId],
    ) -> Result<Option<CoreId>, String> {
        let wk = &self.s.well_known;
        // `offsetOf(\Point.y)`
        if Some(f) == wk.key_path_offset_of && args.len() == 1 {
            let ty = self.ty(n)?;
            let arg = args[0];
            let arg = if self.tree.kind(arg) == K::Paren { self.tree.child(arg, 0) } else { arg };
            if let Some(ct) = self.side.keypath(arg).cloned() {
                return Ok(Some(self.node(Kind::KeyPathOffset(Box::new(ct)), ty, n)));
            }
            return Ok(Some(self.expr(args[0])?));
        }
        // `.name()` on `KeyPath` / `FieldPath` / `MemberPath` / `CasePath`
        if (Some(f) == wk.key_path_name
            || Some(f) == wk.field_path_name
            || Some(f) == wk.member_path_name
            || Some(f) == wk.case_path_name)
            && args.len() == 1
        {
            let recv = self.unwrap_parens(args[0]);
            if let Some(ct) = self.side.keypath(recv).cloned() {
                let ids = self.s.stores.identifiers();
                let text = match &ct {
                    CtKeyPath::Field { steps, .. } => match steps.last() {
                        Some(KeyPathStep::Field(id)) => ids.get(*id).to_string(),
                        Some(KeyPathStep::TupleIndex(i)) => i.to_string(),
                        None => "self".to_string(),
                    },
                    CtKeyPath::Member { name, .. } => ids.get(*name).to_string(),
                    CtKeyPath::Case { variant, .. } => ids.get(*variant).to_string(),
                };
                let ty = self.ty(n)?;
                return Ok(Some(self.node(Kind::Const(CtValue::Bytes(Arc::from(text.as_bytes()))), ty, n)));
            }
        }
        // `.path()` on `KeyPath` / `FieldPath`
        if (Some(f) == wk.key_path_path || Some(f) == wk.field_path_path) && args.len() == 1 {
            let recv = self.unwrap_parens(args[0]);
            if let Some(CtKeyPath::Field { steps, .. }) = self.side.keypath(recv).cloned() {
                let ids = self.s.stores.identifiers();
                let full = if steps.is_empty() {
                    "self".to_string()
                } else {
                    steps
                        .iter()
                        .map(|s| match s {
                            KeyPathStep::Field(id) => ids.get(*id).to_string(),
                            KeyPathStep::TupleIndex(i) => i.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(".")
                };
                let ty = self.ty(n)?;
                return Ok(Some(self.node(Kind::Const(CtValue::Bytes(Arc::from(full.as_bytes()))), ty, n)));
            }
        }
        // `.info()` on `KeyPath` / `FieldPath`
        if (Some(f) == wk.key_path_info || Some(f) == wk.field_path_info) && args.len() == 1 {
            let recv = self.unwrap_parens(args[0]);
            if let Some(ct) = self.side.keypath(recv).cloned() {
                let ty = self.ty(n)?;
                return Ok(Some(self.node(Kind::KeyPathInfo(Box::new(ct)), ty, n)));
            }
        }
        // `CasePath.embed(payload)`
        if Some(f) == wk.case_path_embed && args.len() == 2 {
            let recv = self.unwrap_parens(args[0]);
            if let Some(CtKeyPath::Case { root, index, .. }) = self.side.keypath(recv).cloned() {
                let p_count = match self.s.types.get(root) {
                    Type::Nominal { entity, .. } => match self.header(*entity) {
                        Some(Header::Enum(eh)) => eh.variants.get(index as usize).map_or(0, |v| v.payload.len()),
                        _ => 0,
                    },
                    _ => 0,
                };
                let ty = self.ty(n)?;
                let payload = if p_count == 0 {
                    CoreRange::EMPTY
                } else if p_count == 1 {
                    let pv = self.expr(args[1])?;
                    self.push_items(&[pv])
                } else {
                    let pv = self.expr(args[1])?;
                    let mut elems = SmallVec::<[CoreId; 4]>::new();
                    for fi in 0..p_count as u32 {
                        let ety = self.payload_type(root, index, fi).unwrap_or_else(|| self.unit());
                        elems.push(self.node(Kind::Element { base: pv, index: fi }, ety, n));
                    }
                    self.push_items(&elems)
                };
                return Ok(Some(self.node(Kind::Variant { index, payload }, ty, n)));
            }
        }
        // `CasePath.extract(root)` -> `Option(Payload)`
        if Some(f) == wk.case_path_extract && args.len() == 2 {
            let recv = self.unwrap_parens(args[0]);
            if let Some(CtKeyPath::Case { root, payload: payload_ty, index, .. }) = self.side.keypath(recv).cloned() {
                let ty = self.ty(n)?; // `Option(Payload)`
                let none_id = self.s.stores.identifiers().intern("none");
                let some_id = self.s.stores.identifiers().intern("some");
                let none_idx = self.variant_index(ty, none_id).unwrap_or(0);
                let some_idx = self.variant_index(ty, some_id).unwrap_or(1);
                let bool_ty = self.bool_ty();
                let root_val = self.expr(args[1])?;
                let direct_root = match self.nodes[root_val.0 as usize].kind {
                    Kind::Local(l) => Some((Some(l), None)),
                    Kind::Param(p) => Some((None, Some(p))),
                    _ => None,
                };
                let (bind_opt, tmp_opt) = if direct_root.is_none() {
                    let tmp = self.local(n, root);
                    let bind = self.node(Kind::Let { local: tmp, value: root_val }, self.unit(), n);
                    (Some(bind), Some(tmp))
                } else {
                    (None, None)
                };
                let mk_read = |this: &mut Self| match direct_root {
                    Some((Some(l), _)) => this.node(Kind::Local(l), root, n),
                    Some((_, Some(p))) => this.node(Kind::Param(p), root, n),
                    _ => this.node(Kind::Local(tmp_opt.unwrap()), root, n),
                };
                let read = mk_read(self);
                let cond = self.node(Kind::Is { value: read, index }, bool_ty, n);
                let p_count = match self.s.types.get(root) {
                    Type::Nominal { entity, .. } => match self.header(*entity) {
                        Some(Header::Enum(eh)) => eh.variants.get(index as usize).map_or(0, |v| v.payload.len()),
                        _ => 0,
                    },
                    _ => 0,
                };
                let extracted = if p_count == 0 {
                    self.node(Kind::Unit, self.unit(), n)
                } else if p_count == 1 {
                    let read2 = mk_read(self);
                    self.node(Kind::Payload { value: read2, index, field: 0 }, payload_ty, n)
                } else {
                    let mut elems = SmallVec::<[CoreId; 4]>::new();
                    for fi in 0..p_count as u32 {
                        let read_i = mk_read(self);
                        let ety = self.payload_type(root, index, fi).unwrap_or_else(|| self.unit());
                        elems.push(self.node(Kind::Payload { value: read_i, index, field: fi }, ety, n));
                    }
                    let elems = self.push_items(&elems);
                    self.node(Kind::Tuple(elems), payload_ty, n)
                };
                let some_payload = self.push_items(&[extracted]);
                let then_v = self.node(Kind::Variant { index: some_idx, payload: some_payload }, ty, n);
                let else_v = self.node(Kind::Variant { index: none_idx, payload: CoreRange::EMPTY }, ty, n);
                let if_node = self.node(Kind::If { cond, then: then_v, otherwise: Some(else_v) }, ty, n);
                return if let Some(bind) = bind_opt {
                    let stmts = self.push_items(&[bind]);
                    Ok(Some(self.node(Kind::Block { stmts, value: Some(if_node) }, ty, n)))
                } else {
                    Ok(Some(if_node))
                };
            }
        }
        Ok(None)
    }

    pub(super) fn unwrap_parens(&self, mut n: NodeId) -> NodeId {
        while self.tree.kind(n) == K::Paren {
            n = self.tree.child(n, 0);
        }
        n
    }

    // MARK: Dyn & Witness

    /// Out-of-line helper for `inout` dynamic-coercion arguments to keep `args()`'s stack frame small.
    #[inline(never)]
    fn desugar_inout_dyn_arg(&mut self, a: NodeId, inner: NodeId) -> Result<(CoreId, TypeId), String> {
        let Some(DynInfo::Coerce { concrete, trait_entity, target_ty, owned, deref }) =
            self.side.dyn_op(a).or_else(|| self.side.dyn_op(inner)).cloned()
        else {
            unreachable!("checked by caller");
        };
        let val = self.desugar_make_dyn(a, inner, concrete, trait_entity, target_ty, owned, deref.as_deref().unwrap_or(&[]))?;
        Ok((val, target_ty))
    }

    /// Out-of-line helper for `DynInfo::Coerce` in [`expr`](Self::expr) to keep `expr`'s stack frame small.
    #[inline(never)]
    fn desugar_dyn_coerce_node(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Some(DynInfo::Coerce { concrete, trait_entity, target_ty, owned, deref }) = self.side.dyn_op(n).cloned() else {
            unreachable!("checked by caller");
        };
        let src = if self.tree.kind(n) == K::Call && self.tree.kind(self.tree.child(n, 0)) == K::Member {
            let callee = self.tree.child(n, 0);
            if self.ident(self.tree.child(callee, 1)).is_some_and(|id| self.s.stores.identifiers().get(id) == "asDyn") {
                self.tree.child(callee, 0)
            } else {
                n
            }
        } else {
            n
        };
        self.desugar_make_dyn(n, src, concrete, trait_entity, target_ty, owned, deref.as_deref().unwrap_or(&[]))
    }

    /// Desugars a dynamic coercion (`x` -> `Dyn(Tr)` or custom `FromDyn` / `FromDynOwned` container).
    #[allow(clippy::too_many_arguments)]
    fn desugar_make_dyn(
        &mut self,
        at: NodeId,
        src: NodeId,
        concrete: TypeId,
        trait_entity: crate::ids::EntityId,
        target_ty: TypeId,
        owned: bool,
        deref: &[crate::check::side::DerefAction],
    ) -> Result<CoreId, String> {
        let amp = self.s.common.amp;
        let inner = strip_ref(self.tree, self.tokens, amp, src);
        let source = if !deref.is_empty() {
            let derefed = self.apply_deref_steps_expr(inner, deref, at, inner == at)?;
            DynSource::Place(Place { root: Root::Expr(derefed), fields: CoreRange::EMPTY, ty: concrete })
        } else if !owned
            && let Some(place) = self.place(inner).ok().or_else(|| self.place_for_pinned(inner))
        {
            DynSource::Place(place)
        } else {
            let raw = if inner == at { self.expr_raw(inner)? } else { self.expr(inner)? };
            let val = if owned { self.consume_moved(raw, at) } else { raw };
            DynSource::Value(val)
        };
        Ok(self.node(Kind::MakeDyn { source, concrete, trait_entity, owned }, target_ty, at))
    }

    /// Desugars compiler-bound `Witness.*` and `VTable.*` intrinsics.
    fn desugar_dyn_call(
        &mut self,
        n: NodeId,
        f: crate::ids::EntityId,
        args: &[NodeId],
    ) -> Result<Option<CoreId>, String> {
        let wk = &self.s.well_known;
        if (Some(f) == wk.vtable_size || Some(f) == wk.vtable_align || Some(f) == wk.vtable_info) && args.len() == 1 {
            let vtable = self.expr(args[0])?;
            let ty = self.ty(n)?;
            let slot = if Some(f) == wk.vtable_size {
                0
            } else if Some(f) == wk.vtable_align {
                1
            } else {
                2
            };
            return Ok(Some(self.node(Kind::VTableMeta { vtable, slot }, ty, n)));
        }
        let is_witness = Some(f) == wk.witness_vtable
            || Some(f) == wk.witness_method
            || Some(f) == wk.witness_field_offset
            || Some(f) == wk.witness_size
            || Some(f) == wk.witness_align
            || Some(f) == wk.witness_drop_fn;
        if !is_witness || args.is_empty() {
            return Ok(None);
        }
        let recv_ty = self.ty(args[0])?;
        let Some(w_entity) = wk.witness else { return Ok(None) };
        let Type::Nominal { entity, args: w_args } = self.s.types.get(recv_ty) else { return Ok(None) };
        if *entity != w_entity {
            return Ok(None);
        }
        let [CtValue::Type(concrete), CtValue::Type(trait_ty)] = &w_args[..] else {
            return Ok(None);
        };
        let (concrete, trait_ty) = (*concrete, *trait_ty);
        let ty = self.ty(n)?;
        if Some(f) == wk.witness_vtable && args.len() == 1 {
            return Ok(Some(self.node(Kind::WitnessVTable { concrete, trait_ty }, ty, n)));
        }
        if Some(f) == wk.witness_size && args.len() == 1 {
            return Ok(Some(self.node(Kind::WitnessLayout { concrete, align: false }, ty, n)));
        }
        if Some(f) == wk.witness_align && args.len() == 1 {
            return Ok(Some(self.node(Kind::WitnessLayout { concrete, align: true }, ty, n)));
        }
        if Some(f) == wk.witness_drop_fn && args.len() == 1 {
            return Ok(Some(self.node(Kind::DropFn { ty_node: None, target_ty: concrete }, ty, n)));
        }
        if Some(f) == wk.witness_method && args.len() == 2 {
            let arg = self.unwrap_parens(args[1]);
            let Some(CtKeyPath::Member { name, .. }) = self.side.keypath(arg).cloned() else {
                return Err(self.not_yet(arg, "`Witness.method` with a non-MemberPath argument"));
            };
            return Ok(Some(self.node(Kind::WitnessMethod { concrete, trait_ty, name }, ty, n)));
        }
        if Some(f) == wk.witness_field_offset && args.len() == 2 {
            let arg = self.unwrap_parens(args[1]);
            let Some(CtKeyPath::Field { steps, .. }) = self.side.keypath(arg).cloned() else {
                return Err(self.not_yet(arg, "`Witness.fieldOffset` with a non-KeyPath argument"));
            };
            let Some(KeyPathStep::Field(name)) = steps.first().copied() else {
                return Err(self.not_yet(arg, "`Witness.fieldOffset` with an empty or non-field KeyPath"));
            };
            return Ok(Some(self.node(Kind::WitnessFieldOffset { concrete, trait_ty, name }, ty, n)));
        }
        Ok(None)
    }

    /// Lambda-lifts a closure expression (`{ $0 * 2 }`, `{ |x| ... }`, `move { ... }`, `fn(x) = ...`)
    /// into a sibling [`super::core::ClosureBody`] and emits `Kind::MakeClosure`.
    pub(super) fn desugar_closure(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let (is_move, inner) = if t.kind(n) == K::MoveClosure {
            (true, t.child(n, 0))
        } else {
            (false, n)
        };
        let escape_copy = ((self.side.closure_flags(n) | self.side.closure_flags(inner))
            & crate::check::side::CLOSURE_ESCAPE_COPY)
            != 0;
        let fn_ty = self.ty(n)?;
        let is_thin = matches!(self.s.types.get(fn_ty), Type::Fn { thin: true, .. });
        let contextless = matches!(self.s.types.get(fn_ty), Type::Fn { contextless: true, .. });
        let (params, result, modes) = match self.s.types.get(fn_ty).clone() {
            Type::Fn { params, result, modes, .. } | Type::SomeFn { params, result, modes, .. } => (params, result, modes),
            _ => return Err(self.not_yet(n, "a closure with non-function type")),
        };
        let mut available_outer = if is_thin { SmallVec::new() } else { self.snapshot_outer() };
        if !is_thin && !is_move && !escape_copy && !available_outer.is_empty() {
            self.mark_written_outer_sources(n, &mut available_outer);
        }
        let forced_by_ref = if is_thin || available_outer.is_empty() {
            SmallVec::new()
        } else {
            self.collect_forced_by_ref_in_body(inner, &available_outer)
        };
        let mut child = Desugarer {
                            pending_checks: None,
            olds: Vec::new(),
            lift: None,
            lenient: self.lenient,
            default_owner: None,
            posts: Vec::new(),
            contract: Vec::new(),
            entry_olds: Vec::new(),
            measure: None,
            s: self.s,
            me: self.me,
            file: self.file,
            tree: self.tree,
            tokens: self.tokens,
            side: self.side,
            h: self.h,
            nodes: Vec::with_capacity(32),
            locals: Vec::with_capacity(8),
            args: Vec::with_capacity(16),
            items: Vec::with_capacity(16),
            fields: Vec::new(),
            exp_locs: Vec::new(),
            closures: Vec::new(),
            ct_quotes: Vec::new(),
            ct_token_quotes: Vec::new(),
            ct_interps: Vec::new(),
            const_args: Vec::new(),
            inst_consts: self.inst_consts.clone(),
            local_consts: Vec::new(),
            loop_hints: Vec::new(),
            call_tailcalls: Vec::new(),
            parallel_reduces: SmallVec::new(),
            in_reduce: false,
            closure_state: Some(super::ClosureState {
                is_move,
                escape_copy,
                param_decls: SmallVec::new(),
                available_outer,
                forced_by_ref,
                bubbled_vars: SmallVec::new(),
                bubbled_clones: SmallVec::new(),
                captures: Vec::new(),
            }),
            local_of: SmallVec::new(),
            ref_locals: SmallVec::new(),
            current_scope: self.current_scope,
            next_scope: self.next_scope,
            expansion_at: self.expansion_at,
            active_exp: self.active_exp,
            splices: self.splices,
            quote_frames: self.quote_frames.clone(),
            // (a closure is a function of its own: no `$err` reaches into it)
            errors: SmallVec::new(),
            inline_frames: SmallVec::new(),
            spliced_olds: SmallVec::new(),
            active_inline_params: SmallVec::new(),
            loops: SmallVec::new(),
            next_loop: 0,
            label: None,
            block_depth: 0,
            defers: SmallVec::new(),
            context_statement: [None; 2],
            spliced: Vec::new(),
            contextless,
            owned_targets: SmallVec::new(),
            drop_facts: Default::default(),
            views: SmallVec::new(),
            bool_ty: self.bool_ty,
            slice_u8_ty: self.slice_u8_ty,
            expanding_curried: None,
            stages: self.stages,
            need: self.need,
        };

        let mut owned = is_move || escape_copy;
        let mut explicit_captures: SmallVec<[(super::core::ClosureCapture, Arg); 4]> = SmallVec::new();
        if t.kind(inner) == K::Closure {
            let cap_list = t.child(inner, 0);
            if t.kind(cap_list) != K::None {
                let items: SmallVec<[NodeId; 4]> = t.nodes(cap_list).collect();
                for item in items {
                    if t.kind(item) != K::CaptureItem {
                        continue;
                    }
                    let (mode_node, name_node, init_node) = t.children3(item);
                    let cap_ty = self.ty(item)?;
                    if t.kind(init_node) != K::None {
                        owned = true;
                        let val = self.expr(init_node)?;
                        let local = child.hidden(item, cap_ty, false);
                        child.local_of.push((child.current_scope, item, local));
                        explicit_captures.push((
                            super::core::ClosureCapture { local, ty: cap_ty, by_ref: false },
                            Arg::Value(val),
                        ));
                    } else {
                        let mode_txt = (t.kind(mode_node) != K::None)
                            .then(|| t.token(mode_node).map(|tok| self.tokens.get_token_text(tok)))
                            .flatten();
                        let outer_key = match self.side.res(name_node) {
                            Resolution::Local(decl) => Some(super::OuterKey::Local(self.current_scope, decl)),
                            Resolution::Param(i) => Some(super::OuterKey::Param(i)),
                            _ => None,
                        };
                        let is_addressable = outer_key
                            .and_then(|k| {
                                child
                                    .closure_state
                                    .as_ref()
                                    .unwrap()
                                    .available_outer
                                    .iter()
                                    .find(|s| s.key == k)
                                    .map(|s| s.addressable)
                            })
                            .unwrap_or(false);
                        let can_copy = crate::types::header::is_copy(self.s, cap_ty)
                            && !crate::types::header::is_pinned(self.s, cap_ty);
                        owned |= mode_txt.as_deref() == Some("move");
                        let by_ref = match mode_txt.as_deref() {
                            Some("move") => false,
                            Some("inout" | "&") => true,
                            Some("in") => !is_move && !(escape_copy && can_copy) && is_addressable,
                            _ => !is_move && !can_copy && is_addressable,
                        };
                        if by_ref {
                            let key = outer_key
                                .ok_or_else(|| self.not_yet(item, "by-ref capture of non-place"))?;
                            let arg = self.materialize_capture(item, key, cap_ty, true)?;
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: cap_ty });
                            let local = child.hidden(item, ptr_ty, false);
                            child.ref_locals.push((child.current_scope, item, local, cap_ty));
                            explicit_captures.push((
                                super::core::ClosureCapture { local, ty: cap_ty, by_ref: true },
                                arg,
                            ));
                        } else {
                            let mut val = self.expr(name_node)?;
                            if !can_copy {
                                val = self.consume_moved(val, item);
                            }
                            let local = child.hidden(item, cap_ty, false);
                            child.local_of.push((child.current_scope, item, local));
                            explicit_captures.push((
                                super::core::ClosureCapture { local, ty: cap_ty, by_ref: false },
                                Arg::Value(val),
                            ));
                        }
                    }
                }
            }
        }

        // Bubble `v.clone()` on outer variables (including `a := v.clone()`) up to owned init-captures.
        if !is_thin {
            let mut bubbled: SmallVec<[(Option<NodeId>, NodeId); 4]> = SmallVec::new();
            let avail = &child.closure_state.as_ref().unwrap().available_outer;
            self.collect_bubbled_clones_in_body(inner, avail, &mut bubbled);
            for (var_decl, clone_call) in bubbled {
                let cap_ty = self.ty(clone_call)?;
                let val = self.expr(clone_call)?;
                owned = true;
                if let Some(vd) = var_decl {
                    let local = child.hidden(vd, cap_ty, false);
                    child.local_of.push((child.current_scope, vd, local));
                    child.closure_state.as_mut().unwrap().bubbled_vars.push(vd);
                    explicit_captures.push((
                        super::core::ClosureCapture { local, ty: cap_ty, by_ref: false },
                        Arg::Value(val),
                    ));
                } else {
                    let local = child.hidden(clone_call, cap_ty, false);
                    child.closure_state.as_mut().unwrap().bubbled_clones.push((clone_call, local, cap_ty));
                    explicit_captures.push((
                        super::core::ClosureCapture { local, ty: cap_ty, by_ref: false },
                        Arg::Value(val),
                    ));
                }
            }
        }

        let mut prologue: SmallVec<[CoreId; 4]> = SmallVec::new();
        let mut param_modes = vec![crate::types::header::Mode::Default; params.len()];
        let mode_of_node = |c: NodeId| -> Option<crate::types::header::Mode> {
            if matches!(t.kind(c), K::Mode | K::WithMode)
                && let Some(at) = t.token(c)
            {
                let id = self.tokens.get_identifier(at);
                if id == self.s.common.in_ {
                    return Some(crate::types::header::Mode::In);
                } else if id == self.s.common.inout {
                    return Some(crate::types::header::Mode::Inout);
                } else if id == self.s.common.out {
                    return Some(crate::types::header::Mode::Out);
                } else if id == self.s.common.move_ {
                    return Some(crate::types::header::Mode::Move);
                }
            }
            None
        };
        let mode_of_param = |p: NodeId| -> crate::types::header::Mode {
            for c in t.nodes(p) {
                if let Some(m) = mode_of_node(c) {
                    return m;
                }
                if t.kind(c) == K::PatBind
                    && let Some(m) = mode_of_node(t.child(c, 0))
                {
                    return m;
                }
            }
            crate::types::header::Mode::Default
        };
        match t.kind(inner) {
            K::Closure => {
                let params_node = t.child(inner, 1);
                if t.kind(params_node) != K::None {
                    for (i, p) in t.nodes(params_node).enumerate() {
                        let Some(&pty) = params.get(i) else { break };
                        let pmode = mode_of_param(p);
                        if let Some(slot) = param_modes.get_mut(i) {
                            *slot = pmode;
                        }
                        let is_mut = matches!(pmode, Mode::Inout | Mode::Out);
                        let pat = t.child(p, 0);
                        let param_idx = 1 + i as u16;
                        match t.kind(pat) {
                            K::Name => {
                                let cs = child.closure_state.as_mut().unwrap();
                                cs.param_decls.push((pat, param_idx, pty, is_mut));
                                cs.param_decls.push((p, param_idx, pty, is_mut));
                            }
                            K::PatBind => {
                                let cs = child.closure_state.as_mut().unwrap();
                                cs.param_decls.push((pat, param_idx, pty, is_mut));
                                cs.param_decls.push((p, param_idx, pty, is_mut));
                            }
                            K::Insert => {
                                if let Some(splices) = self.splices
                                    && let Ok(idx) = splices.binary_search_by_key(&pat, |&(k, _)| k)
                                    && let crate::check::side::SpliceValue::CallerNode { node: caller_pat, .. } =
                                        splices[idx].1
                                {
                                    let cs = child.closure_state.as_mut().unwrap();
                                    cs.param_decls.push((caller_pat, param_idx, pty, is_mut));
                                    cs.param_decls.push((pat, param_idx, pty, is_mut));
                                    cs.param_decls.push((p, param_idx, pty, is_mut));
                                }
                            }
                            K::Wildcard => {}
                            _ => {
                                let pv = child.node(Kind::Param(param_idx), pty, pat);
                                let mut tests = super::Tests::default();
                                child.pattern(pat, pv, pty, &mut tests)?;
                                for (local, value) in tests.binds {
                                    let let_n = child.node(Kind::Let { local, value }, child.unit(), pat);
                                    prologue.push(let_n);
                                }
                            }
                        }
                    }
                }
            }
            K::Fn => {
                let params_node = t.child(inner, 1);
                let mut idx = 0usize;
                for p in t.nodes(params_node) {
                    if !matches!(t.kind(p), K::Param | K::VariadicParam) {
                        continue;
                    }
                    let Some(&pty) = params.get(idx) else { break };
                    let pmode = mode_of_param(p);
                    if let Some(slot) = param_modes.get_mut(idx) {
                        *slot = pmode;
                    }
                    let is_mut = matches!(pmode, Mode::Inout | Mode::Out);
                    let param_idx = 1 + idx as u16;
                    let name_node = t.child(p, 2);
                    let cs = child.closure_state.as_mut().unwrap();
                    cs.param_decls.push((p, param_idx, pty, is_mut));
                    if t.kind(name_node) == K::Name {
                        cs.param_decls.push((name_node, param_idx, pty, is_mut));
                    }
                    idx += 1;
                }
            }
            K::Block => {
                // Shorthand `{ $0 + 1 }` or 0-arg `{ work() }`: params accessed via `K::PositionalParam`.
            }
            _ if self.side.curried_body(inner).is_some() => {
                // Curried placeholder expression (`_ > 0`, `_ * 2 + 1`, `add(1, _)`, `_.len()`):
                // params accessed via `K::Hole` / wildcard `K::Name` with recorded hole index.
            }
            _ => return Err(self.not_yet(inner, "this closure form")),
        }

        // what the closure's type says it takes is its own to free, written `move` or not
        for (i, (&pty, mode)) in params.iter().zip(param_modes.iter_mut()).enumerate() {
            if *mode == Mode::Default {
                *mode = modes.get(i);
            }
            if *mode == Mode::Move {
                child.register_owned(super::DropTarget::Param(1 + i as u16), pty);
            }
        }

        let unit = child.unit();
        let body_core = match t.kind(inner) {
            K::Closure => {
                let body_node = t.child(inner, 3);
                let v = if t.kind(body_node) == K::Block {
                    child.block(body_node)?
                } else {
                    child.expr(body_node)?
                };
                if result == unit {
                    let ret = child.node(Kind::Return(None), unit, body_node);
                    let stmts = child.push_items(&[v, ret]);
                    child.node(Kind::Block { stmts, value: None }, unit, body_node)
                } else {
                    child.node(Kind::Return(Some(v)), unit, body_node)
                }
            }
            K::Fn => {
                let body_node = t.child(inner, 4);
                match t.kind(body_node) {
                    K::ExprBody => {
                        let v = child.expr(t.child(body_node, 0))?;
                        if result == unit {
                            let ret = child.node(Kind::Return(None), unit, body_node);
                            let stmts = child.push_items(&[v, ret]);
                            child.node(Kind::Block { stmts, value: None }, unit, body_node)
                        } else {
                            child.node(Kind::Return(Some(v)), unit, body_node)
                        }
                    }
                    K::Block if result == unit => {
                        // (the way out at its end, where the `out` parameters are checked)
                        let v = child.block(body_node)?;
                        let ret = child.node(Kind::Return(None), unit, body_node);
                        let stmts = child.push_items(&[v, ret]);
                        child.node(Kind::Block { stmts, value: None }, unit, body_node)
                    }
                    K::Block => child.block(body_node)?,
                    _ => return Err(self.not_yet(body_node, "an inline function body")),
                }
            }
            K::Block => {
                let v = child.block(inner)?;
                if result == unit {
                    let ret = child.node(Kind::Return(None), unit, inner);
                    let stmts = child.push_items(&[v, ret]);
                    child.node(Kind::Block { stmts, value: None }, unit, inner)
                } else {
                    child.node(Kind::Return(Some(v)), unit, inner)
                }
            }
            _ if self.side.curried_body(inner).is_some() => {
                child.expanding_curried = Some(inner);
                let v = child.expr(inner)?;
                child.expanding_curried = None;
                if result == unit {
                    let ret = child.node(Kind::Return(None), unit, inner);
                    let stmts = child.push_items(&[v, ret]);
                    child.node(Kind::Block { stmts, value: None }, unit, inner)
                } else {
                    child.node(Kind::Return(Some(v)), unit, inner)
                }
            }
            _ => unreachable!(),
        };

        let root = if prologue.is_empty() {
            body_core
        } else {
            prologue.push(body_core);
            let stmts = child.push_items(&prologue);
            child.node(Kind::Block { stmts, value: None }, unit, inner)
        };

        let captures_raw = child.closure_state.take().unwrap().captures;
        let mut closure_captures_vec = Vec::with_capacity(explicit_captures.len() + captures_raw.len());
        let mut parent_args = SmallVec::<[Arg; 4]>::with_capacity(explicit_captures.len() + captures_raw.len());
        for (cap, arg) in explicit_captures {
            closure_captures_vec.push(cap);
            parent_args.push(arg);
        }
        for (key, cap) in captures_raw {
            closure_captures_vec.push(cap);
            parent_args.push(self.materialize_capture(n, key, cap.ty, cap.by_ref)?);
        }
        let closure_captures: Box<[super::core::ClosureCapture]> = closure_captures_vec.into_boxed_slice();
        child.settle_views();
        let (mut child_owned, child_facts) = (child.owned_targets, child.drop_facts);
        let consumes_captures = child.nodes.iter().any(|node| {
            matches!(
                node.kind,
                Kind::MarkMoved(super::core::DropTarget::Local(l))
                    if closure_captures.iter().any(|c| !c.by_ref && c.local == l)
            )
        });
        if consumes_captures {
            for cap in closure_captures.iter().filter(|c| !c.by_ref) {
                child_owned.push((super::core::DropTarget::Local(cap.local), cap.ty));
            }
        }
        let mut child_body = super::core::Body {
            posts: Box::default(),
            contract: Box::default(),
            olds: Box::default(),
            measure: None,
            file: child.file,
            nodes: child.nodes,
            locals: child.locals,
            args: child.args,
            items: child.items,
            fields: child.fields,
            exp_locs: child.exp_locs,
            closures: child.closures,
            ct_quotes: child.ct_quotes,
            ct_token_quotes: child.ct_token_quotes,
            ct_interps: child.ct_interps,
            const_args: child.const_args,
            local_consts: child.local_consts.into_boxed_slice(),
            loop_hints: child.loop_hints.into_boxed_slice(),
            call_tailcalls: child.call_tailcalls.into_boxed_slice(),
            root,
            owned: if self.lenient { child_owned.iter().copied().collect() } else { Box::default() },
            copies: self.side.copies.as_slice().into(),
        };
        super::mark_closure_escapes(self.s, &mut child_body);
        if !self.lenient {
            let (kept, facts) = super::temporaries::own_temporaries(self.s, self.stages, &mut child_body, &child_owned, &child_facts);
            super::drops::insert_last_use_drops(self.s, &mut child_body, &kept, &facts);
        }
        let closure_idx = self.closures.len() as u32;
        self.closures.push(super::core::ClosureBody {
            at: n,
            params,
            param_modes: param_modes.into_boxed_slice(),
            result,
            captures: closure_captures,
            owned,
            escapes: true,
            consumes_captures,
            called_once: false,
            is_thin,
            contextless,
            inline_hint: false,
            outline_key: None,
            body: child_body,
        });

        let captures_range = self.push_args(&parent_args);
        Ok(self.node(Kind::MakeClosure { closure: closure_idx, captures: captures_range }, fn_ty, n))
    }

    /// Marks any [`OuterSource`] in `available` that may be written inside closure `closure_node`,
    /// after `closure_node` is created, or inside a loop enclosing `closure_node`.
    fn mark_written_outer_sources(&self, closure_node: NodeId, available: &mut [super::OuterSource]) {
        let entity = self.s.entities.get(self.me);
        if entity.file != self.file {
            for src in available.iter_mut() {
                src.written = true;
            }
            return;
        }
        let t = self.tree;
        let root = if self.s.entities.is_computed(self.me) {
            entity.node
        } else {
            t.child(t.child(entity.node, 3), 4)
        };
        let closure_start = t.span(closure_node).start_index().index();
        let closure_end = t.span(closure_node).end_index().index();

        fn root_res(t: &crate::syntax::Tree, side: &crate::check::side::Side, mut e: NodeId) -> Resolution {
            loop {
                match t.kind(e) {
                    K::Paren | K::WithMode | K::Ascribe | K::Member | K::Index | K::Postfix => {
                        e = t.child(e, 0);
                    }
                    _ => return side.res(e),
                }
            }
        }

        let mark_res = |res: Resolution, available: &mut [super::OuterSource]| {
            for src in available.iter_mut() {
                let hit = match (res, src.key) {
                    (Resolution::Local(d), super::OuterKey::Local(_, sd)) => d == sd,
                    (Resolution::Param(p), super::OuterKey::Param(sp)) => p == sp,
                    _ => false,
                };
                if hit {
                    src.written = true;
                }
            }
        };

        fn scan(
            this: &Desugarer<'_>,
            node: NodeId,
            closure_start: usize,
            closure_end: usize,
            in_enclosing_loop: bool,
            available: &mut [super::OuterSource],
            mark_res: &impl Fn(Resolution, &mut [super::OuterSource]),
        ) {
            let t = this.tree;
            let k = t.kind(node);
            if k == K::None {
                return;
            }
            let sp = t.span(node);
            let encloses_closure = sp.start_index().index() <= closure_start && sp.end_index().index() >= closure_end;
            let next_in_loop = in_enclosing_loop
                || (encloses_closure
                    && matches!(
                        t.builtin_form(node),
                        Some(BuiltinForm::While | BuiltinForm::For | BuiltinForm::Loop)
                    ));
            let relevant = in_enclosing_loop || sp.end_index().index() >= closure_start;
            if relevant {
                match k {
                    K::Assign => {
                        let lhs = t.child(node, 0);
                        mark_res(root_res(t, this.side, lhs), available);
                    }
                    // `v += 1` writes `v` too
                    K::Binary => {
                        let writes = t.token(node).is_some_and(|tok| {
                            let op = this.tokens.get_token_text(tok);
                            op.ends_with('=') && !matches!(op.as_ref(), "==" | "!=" | "<=" | ">=")
                        });
                        if writes {
                            mark_res(root_res(t, this.side, t.child(node, 0)), available);
                        }
                    }
                    K::Prefix => {
                        if let Some(tok) = t.token(node)
                            && this.tokens.get_token_text(tok) == "&"
                        {
                            let inner = t.child(node, 0);
                            mark_res(root_res(t, this.side, inner), available);
                        }
                    }
                    K::WithMode => {
                        if let Some(tok) = t.token(node) {
                            let id = this.tokens.get_identifier(tok);
                            if id == this.s.common.inout || id == this.s.common.out {
                                mark_res(root_res(t, this.side, t.child(node, 0)), available);
                            }
                        }
                    }
                    K::Call => {
                        let callee = t.child(node, 0);
                        let res = match this.side.res(node) {
                            Resolution::Entity(f) => Resolution::Entity(f),
                            _ => this.side.res(callee),
                        };
                        let fn_hdr = match res {
                            Resolution::Entity(f) => match this.s.entities.header(f) {
                                Some(Header::Function(h)) => Some(h),
                                _ => None,
                            },
                            _ => None,
                        };
                        let is_mut_param = |p: &crate::types::header::Param| {
                            matches!(p.mode, Mode::Inout | Mode::Out) || p.mode_binder.is_some()
                        };
                        let mut param_idx = 0usize;
                        if t.kind(callee) == K::Member {
                            let recv = t.child(callee, 0);
                            if fn_hdr.and_then(|h| h.params.first()).is_some_and(is_mut_param) {
                                mark_res(root_res(t, this.side, recv), available);
                            }
                            param_idx = 1;
                        }
                        for arg in t.nodes(node).skip(1) {
                            let expr = if t.kind(arg) == K::NamedArg { t.child(arg, 1) } else { arg };
                            if fn_hdr.and_then(|h| h.params.get(param_idx)).is_some_and(is_mut_param) {
                                mark_res(root_res(t, this.side, expr), available);
                            }
                            param_idx += 1;
                        }
                    }
                    _ => {}
                }
            }
            for child in t.nodes(node) {
                scan(this, child, closure_start, closure_end, next_in_loop, available, mark_res);
            }
        }

        scan(self, root, closure_start, closure_end, false, available, &mark_res);
    }

    /// Scans the closure body of `inner` (skipping nested closures) for `in v` / `inout v`
    /// body shorthands referencing an outer binding, forcing those bindings to be captured by-ref.
    fn collect_forced_by_ref_in_body(
        &self,
        inner: NodeId,
        available: &[super::OuterSource],
    ) -> SmallVec<[super::OuterKey; 4]> {
        let t = self.tree;
        let body = match t.kind(inner) {
            K::Closure => t.child(inner, 3),
            K::Fn => t.child(inner, 4),
            _ => inner,
        };
        let mut out = SmallVec::new();
        fn walk(
            this: &Desugarer<'_>,
            node: NodeId,
            root_body: NodeId,
            available: &[super::OuterSource],
            out: &mut SmallVec<[super::OuterKey; 4]>,
        ) {
            let t = this.tree;
            match t.kind(node) {
                K::None => return,
                K::Closure | K::MoveClosure | K::Fn if node != root_body => return,
                K::Block if node != root_body && this.side.ty(node).is_some_and(|ty| {
                    matches!(this.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. })
                }) => return,
                K::WithMode => {
                    if let Some(tok) = t.token(node) {
                        let id = this.tokens.get_identifier(tok);
                        if id == this.s.common.in_ || id == this.s.common.inout {
                            let mut target = t.child(node, 0);
                            loop {
                                match t.kind(target) {
                                    K::Paren | K::Member | K::Index | K::Postfix => target = t.child(target, 0),
                                    K::Call if t.kind(t.child(target, 0)) == K::Member => {
                                        target = t.child(t.child(target, 0), 0);
                                    }
                                    _ => break,
                                }
                            }
                            let res = this.side.res(target);
                            for src in available {
                                let hit = match (res, src.key) {
                                    (Resolution::Local(d), super::OuterKey::Local(_, sd)) => d == sd,
                                    (Resolution::Param(p), super::OuterKey::Param(sp)) => p == sp,
                                    _ => false,
                                };
                                if hit && !out.contains(&src.key) {
                                    out.push(src.key);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            for c in t.nodes(node) {
                walk(this, c, root_body, available, out);
            }
        }
        walk(self, body, body, available, &mut out);
        out
    }

    /// Scans the closure body of `inner` (skipping nested closures and loops) for `v.clone()` on
    /// outer variables (`a := v.clone()` or standalone `v.clone()`).
    fn collect_bubbled_clones_in_body(
        &self,
        inner: NodeId,
        available: &[super::OuterSource],
        out: &mut SmallVec<[(Option<NodeId>, NodeId); 4]>,
    ) {
        let t = self.tree;
        let body = match t.kind(inner) {
            K::Closure => t.child(inner, 3),
            K::Fn => t.child(inner, 4),
            _ => inner,
        };
        let is_outer_clone = |node: NodeId| -> bool {
            if t.kind(node) != K::Call || t.nodes(node).count() != 1 {
                return false;
            }
            let callee = t.child(node, 0);
            if t.kind(callee) != K::Member {
                return false;
            }
            let Some(mtok) = t.token(t.child(callee, 1)) else {
                return false;
            };
            if self.tokens.get_token_text(mtok) != "clone" {
                return false;
            }
            let base = t.child(callee, 0);
            let res = self.side.res(base);
            available.iter().any(|src| match (res, src.key) {
                (Resolution::Local(d), super::OuterKey::Local(_, sd)) => d == sd,
                (Resolution::Param(p), super::OuterKey::Param(sp)) => p == sp,
                _ => false,
            })
        };
        fn walk(
            this: &Desugarer<'_>,
            node: NodeId,
            root_body: NodeId,
            is_outer_clone: &impl Fn(NodeId) -> bool,
            out: &mut SmallVec<[(Option<NodeId>, NodeId); 4]>,
        ) {
            let t = this.tree;
            match t.kind(node) {
                K::None => return,
                K::Closure | K::MoveClosure | K::Fn if node != root_body => return,
                K::Block if node != root_body && this.side.ty(node).is_some_and(|ty| {
                    matches!(this.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. })
                }) => return,
                K::Form
                    if matches!(
                        t.builtin_form(node),
                        Some(BuiltinForm::While | BuiltinForm::For | BuiltinForm::Loop)
                    ) =>
                {
                    return;
                }
                K::Var => {
                    let init = t.child(node, 3);
                    if is_outer_clone(init) {
                        out.push((Some(node), init));
                        return;
                    }
                }
                K::Call => {
                    if is_outer_clone(node) {
                        out.push((None, node));
                        return;
                    }
                }
                _ => {}
            }
            for c in t.nodes(node) {
                walk(this, c, root_body, is_outer_clone, out);
            }
        }
        walk(self, body, body, &is_outer_clone, out);
    }

    /// Desugars a runtime interpolated string (`f"hello {x:04x}"`) into a zero-allocation stack
    /// closure wrapped in `std.core.fmt.Text` (and optionally materialized via `FromInterpolation.fromText`).
    fn desugar_runtime_interp(&mut self, n: NodeId, ty: TypeId) -> Result<CoreId, String> {
        let t = self.tree;
        let wk = &self.s.well_known;
        let text_entity = wk.text.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.Text`"))?;
        let writer_entity = wk.fmt_writer.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.Writer`"))?;
        let format_entity = wk.fmt_format.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.Format`"))?;
        let align_entity = wk.fmt_text_align.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.TextAlign`"))?;
        let sign_entity = wk.fmt_sign.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.Sign`"))?;
        let style_entity = wk.fmt_style.ok_or_else(|| self.not_yet(n, "interpolated string without `std.core.fmt.Style`"))?;
        let option_entity = wk.option.ok_or_else(|| self.not_yet(n, "interpolated string without `Option`"))?;
        let dyn_entity = wk.dyn_ty.ok_or_else(|| self.not_yet(n, "interpolated string without `Dyn`"))?;

        let unit = self.unit();
        let bool_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
        let usize_ty = self.s.types.intern(Type::Index { signed: false });
        let slice_u8_ty = match self.slice_u8_ty {
            Some(s_ty) => s_ty,
            None => {
                let slice_ent = wk.slice.ok_or_else(|| self.not_yet(n, "interpolated string without `Slice`"))?;
                let s_ty = self.s.types.intern(Type::Nominal {
                    entity: slice_ent,
                    args: Box::new([CtValue::Type(u8_ty)]),
                });
                self.slice_u8_ty = Some(s_ty);
                s_ty
            }
        };

        let text_ty = self.s.types.intern(Type::Nominal { entity: text_entity, args: Box::new([]) });
        let writer_ty = self.s.types.intern(Type::Nominal { entity: writer_entity, args: Box::new([]) });
        let dyn_writer_ty = self.s.types.intern(Type::Nominal {
            entity: dyn_entity,
            args: Box::new([CtValue::Type(writer_ty)]),
        });
        let format_ty = self.s.types.intern(Type::Nominal { entity: format_entity, args: Box::new([]) });
        // `Format.custom`'s type (`str`), read from the declaration
        let custom_id = self.s.stores.identifiers().intern("custom");
        let fmt_str_ty = match self.header(format_entity) {
            Some(Header::Record(h)) => h.fields.iter().find(|f| f.name == custom_id).map(|f| f.ty),
            _ => None,
        }
        .ok_or_else(|| self.not_yet(n, "interpolated string with a `std.core.fmt.Format` that has no `custom`"))?;
        let align_ty = self.s.types.intern(Type::Nominal { entity: align_entity, args: Box::new([]) });
        let sign_ty = self.s.types.intern(Type::Nominal { entity: sign_entity, args: Box::new([]) });
        let style_ty = self.s.types.intern(Type::Nominal { entity: style_entity, args: Box::new([]) });
        let opt_align_ty = self.s.types.intern(Type::Nominal {
            entity: option_entity,
            args: Box::new([CtValue::Type(align_ty)]),
        });
        let opt_usize_ty = self.s.types.intern(Type::Nominal {
            entity: option_entity,
            args: Box::new([CtValue::Type(usize_ty)]),
        });
        let render_fn_ty = self.s.types.intern(Type::Fn {
            params: Box::new([dyn_writer_ty]),
            result: unit,
            modes: Default::default(),
            thin: false,
            contextless: false,
            once: false,
        });

        let some_idx = self.variant_index(opt_usize_ty, self.s.common.some).unwrap_or(0);
        let none_idx = if some_idx == 1 { 0 } else { 1 };

        let mut child = Desugarer {
                            pending_checks: None,
            olds: Vec::new(),
            lift: None,
            lenient: self.lenient,
            default_owner: None,
            posts: Vec::new(),
            contract: Vec::new(),
            entry_olds: Vec::new(),
            measure: None,
            s: self.s,
            me: self.me,
            file: self.file,
            tree: self.tree,
            tokens: self.tokens,
            side: self.side,
            h: self.h,
            nodes: Vec::with_capacity(32),
            locals: Vec::with_capacity(8),
            args: Vec::with_capacity(16),
            items: Vec::with_capacity(32),
            fields: Vec::new(),
            exp_locs: Vec::new(),
            closures: Vec::new(),
            ct_quotes: Vec::new(),
            ct_token_quotes: Vec::new(),
            ct_interps: Vec::new(),
            const_args: Vec::new(),
            inst_consts: self.inst_consts.clone(),
            local_consts: Vec::new(),
            loop_hints: Vec::new(),
            call_tailcalls: Vec::new(),
            parallel_reduces: SmallVec::new(),
            in_reduce: false,
            closure_state: None,
            local_of: SmallVec::new(),
            ref_locals: SmallVec::new(),
            current_scope: self.current_scope,
            next_scope: self.next_scope,
            expansion_at: self.expansion_at,
            active_exp: self.active_exp,
            splices: self.splices,
            quote_frames: self.quote_frames.clone(),
            // (a closure is a function of its own: no `$err` reaches into it)
            errors: SmallVec::new(),
            inline_frames: SmallVec::new(),
            spliced_olds: SmallVec::new(),
            active_inline_params: SmallVec::new(),
            loops: SmallVec::new(),
            next_loop: 0,
            label: None,
            block_depth: 0,
            defers: SmallVec::new(),
            context_statement: [None; 2],
            spliced: Vec::new(),
            contextless: false,
            owned_targets: SmallVec::new(),
            drop_facts: Default::default(),
            views: SmallVec::new(),
            bool_ty: self.bool_ty,
            slice_u8_ty: Some(slice_u8_ty),
            expanding_curried: None,
            stages: self.stages,
            need: self.need,
        };

        let mut outer_stmts: SmallVec<[CoreId; 4]> = SmallVec::new();
        let mut closure_captures: Vec<super::core::ClosureCapture> = Vec::new();
        let mut parent_args: SmallVec<[Arg; 8]> = SmallVec::new();
        let mut body_stmts: SmallVec<[CoreId; 16]> = SmallVec::new();

        let emit_write_bytes = |child: &mut Desugarer<'_>, stmts: &mut SmallVec<[CoreId; 16]>, bytes: Arc<[u8]>, at: NodeId| {
            if bytes.is_empty() {
                return;
            }
            let w_val = child.node(Kind::Param(1), dyn_writer_ty, at);
            let bytes_node = child.node(Kind::Bytes(bytes), slice_u8_ty, at);
            let args = child.push_args(&[Arg::Value(bytes_node)]);
            let call = child.node(
                Kind::DynCall { receiver: w_val, trait_entity: writer_entity, slot: crate::types::traits::VTABLE_HEADER_WORDS, args, outs: 0 },
                unit,
                at,
            );
            stmts.push(call);
        };

        let children: SmallVec<[NodeId; 16]> = t.nodes(n).collect();
        for c in children {
            match t.kind(c) {
                K::InterpText => {
                    if let Some(tok) = t.token(c)
                        && self.tokens.get_kind(tok) == Tok::FormatText
                    {
                        let lit = dark_lang_common::value_store::StringLiteralId::new(
                            self.tokens.get_token_info(tok).payload,
                        );
                        let s = self.s.stores.string_literals().get(lit);
                        if !s.is_empty() {
                            emit_write_bytes(&mut child, &mut body_stmts, Arc::from(s.as_bytes()), c);
                        }
                    }
                }
                K::Placeholder => {
                    let expr_node = t.child(c, 0);
                    let mut expr_ty = self.ty(expr_node)?;
                    let parsed = crate::check::data::parse_format_spec(self.s, t, self.tokens, c)
                        .map_err(|e| self.not_yet(c, &e))?;
                    // a type has no value at run time: print its Dark declaration (`Point :: struct { ... }`)
                    let mut type_name = None;
                    if expr_ty == self.s.types.type_type() {
                        let str_ty = self
                            .s
                            .well_known
                            .default_string
                            .and_then(|e| match self.s.entities.header(e) {
                                Some(Header::Constant(CtValue::Type(t))) => Some(*t),
                                _ => None,
                            })
                            .ok_or_else(|| self.not_yet(expr_node, "printing a type without `str`"))?;
                        // `v.Type`: `v` has no value while compiling, but its type is known here
                        let of_value = (t.kind(expr_node) == K::Member)
                            .then(|| t.children2(expr_node))
                            .filter(|&(_, field)| t.token(field).is_some_and(|at| self.tokens.get_identifier(at) == self.s.stores.identifiers().intern("Type")))
                            .map(|(base, _)| base)
                            .filter(|&base| matches!(self.side.res(base), Resolution::Local(_) | Resolution::Param(_)) || t.kind(base) == K::Name);
                        // (reading the name gives its type; the read itself is not used)
                        let of_value = match of_value.and_then(|base| self.expr(base).ok()) {
                            Some(read) => Some(self.nodes[read.0 as usize].ty),
                            None => None,
                        }
                        .filter(|&of| of != self.unit() && of != self.s.types.type_type() && !self.s.types.has_param(of));
                        let resolved_ty = of_value.or_else(|| {
                            let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
                            let env = crate::comptime::fold::Env::new(self.file);
                            folder.ty(&env, expr_node).ok().filter(|&ty| !self.s.types.has_param(ty))
                        });
                        type_name = Some(match resolved_ty {
                            Some(of) => {
                                let decl = crate::types::display::type_decl(self.s, self.stages, of, parsed.pretty);
                                self.node(Kind::Const(CtValue::Bytes(Arc::from(decl.as_bytes()))), str_ty, expr_node)
                            }
                            None => {
                                let field = self.s.common.name;
                                self.node(Kind::TypeInfoField { ty_node: expr_node, ty_expr: None, field }, str_ty, expr_node)
                            }
                        });
                        expr_ty = str_ty;
                    }

                    // 1. Capture the placeholder expression (value for Copy, pointer borrow for non-Copy/Pinned).
                    let is_copy = crate::types::header::is_copy(self.s, expr_ty)
                        && !crate::types::header::is_pinned(self.s, expr_ty);
                    let (cap_local, by_ref) = if is_copy {
                        let val_core = match type_name {
                            Some(v) => v,
                            None => self.expr(expr_node)?,
                        };
                        let cap_local = child.hidden(expr_node, expr_ty, false);
                        closure_captures.push(super::core::ClosureCapture {
                            local: cap_local,
                            ty: expr_ty,
                            by_ref: false,
                        });
                        parent_args.push(Arg::Value(val_core));
                        (cap_local, false)
                    } else {
                        let place = match self.place(expr_node) {
                            Ok(p) => p,
                            Err(_) => {
                                let val_core = self.expr(expr_node)?;
                                let tmp = self.hidden(expr_node, expr_ty, false);
                                outer_stmts.push(self.node(Kind::Let { local: tmp, value: val_core }, unit, expr_node));
                                Place { root: Root::Local(tmp), fields: CoreRange::EMPTY, ty: expr_ty }
                            }
                        };
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: expr_ty });
                        let cap_local = child.hidden(expr_node, ptr_ty, false);
                        closure_captures.push(super::core::ClosureCapture {
                            local: cap_local,
                            ty: expr_ty,
                            by_ref: true,
                        });
                        parent_args.push(Arg::Place(place));
                        (cap_local, true)
                    };

                    // 2. Capture any dynamic width/precision holes (`{x:>{w}.{p}}`) in source order.
                    let width_cap = match parsed.width {
                        crate::check::data::SpecValue::Dynamic(hole) => {
                            let h_core = self.expr(hole)?;
                            let h_local = child.hidden(hole, usize_ty, false);
                            closure_captures.push(super::core::ClosureCapture {
                                local: h_local,
                                ty: usize_ty,
                                by_ref: false,
                            });
                            parent_args.push(Arg::Value(h_core));
                            Some(h_local)
                        }
                        _ => None,
                    };
                    let prec_cap = match parsed.precision {
                        crate::check::data::SpecValue::Dynamic(hole) => {
                            let h_core = self.expr(hole)?;
                            let h_local = child.hidden(hole, usize_ty, false);
                            closure_captures.push(super::core::ClosureCapture {
                                local: h_local,
                                ty: usize_ty,
                                by_ref: false,
                            });
                            parent_args.push(Arg::Value(h_core));
                            Some(h_local)
                        }
                        _ => None,
                    };

                    // 3. Emit `{x=}` source prefix `"expr = "` if requested.
                    if parsed.has_eq {
                        let span = t.span(expr_node);
                        let expr_src = crate::report::source_text(self.tokens, span.start_index(), span.end_index());
                        let expr_src = expr_src.trim();
                        let mut label = String::with_capacity(expr_src.len() + 3);
                        label.push_str(expr_src);
                        label.push_str(" = ");
                        emit_write_bytes(&mut child, &mut body_stmts, Arc::from(label.as_bytes()), expr_node);
                    }

                    // 4. Construct `Format` struct in declaration order:
                    //    (style, pretty, alternate, sign, fill, align, zeroPad, thousands, width, precision, custom)
                    let style_val = child.node(
                        Kind::Variant { index: u32::from(parsed.style), payload: CoreRange::EMPTY },
                        style_ty,
                        c,
                    );
                    let pretty_val = child.node(Kind::Bool(parsed.pretty), bool_ty, c);
                    let alt_val = child.node(Kind::Bool(parsed.alternate), bool_ty, c);
                    let sign_val = child.node(
                        Kind::Variant { index: u32::from(parsed.sign), payload: CoreRange::EMPTY },
                        sign_ty,
                        c,
                    );
                    let fill_val = child.node(Kind::Int(i128::from(parsed.fill)), u8_ty, c);
                    let align_val = match parsed.align {
                        Some(al) => {
                            let inner = child.node(
                                Kind::Variant { index: u32::from(al), payload: CoreRange::EMPTY },
                                align_ty,
                                c,
                            );
                            let pay = child.push_items(&[inner]);
                            child.node(Kind::Variant { index: some_idx, payload: pay }, opt_align_ty, c)
                        }
                        None => child.node(Kind::Variant { index: none_idx, payload: CoreRange::EMPTY }, opt_align_ty, c),
                    };
                    let zero_val = child.node(Kind::Bool(parsed.zero_pad), bool_ty, c);
                    let thou_val = child.node(Kind::Bool(parsed.thousands), bool_ty, c);
                    let width_val = match (parsed.width, width_cap) {
                        (crate::check::data::SpecValue::Const(v), _) => {
                            let iv = child.node(Kind::Int(v as i128), usize_ty, c);
                            let pay = child.push_items(&[iv]);
                            child.node(Kind::Variant { index: some_idx, payload: pay }, opt_usize_ty, c)
                        }
                        (_, Some(loc)) => {
                            let lv = child.node(Kind::Local(loc), usize_ty, c);
                            let pay = child.push_items(&[lv]);
                            child.node(Kind::Variant { index: some_idx, payload: pay }, opt_usize_ty, c)
                        }
                        _ => child.node(Kind::Variant { index: none_idx, payload: CoreRange::EMPTY }, opt_usize_ty, c),
                    };
                    let prec_val = match (parsed.precision, prec_cap) {
                        (crate::check::data::SpecValue::Const(v), _) => {
                            let iv = child.node(Kind::Int(v as i128), usize_ty, c);
                            let pay = child.push_items(&[iv]);
                            child.node(Kind::Variant { index: some_idx, payload: pay }, opt_usize_ty, c)
                        }
                        (_, Some(loc)) => {
                            let lv = child.node(Kind::Local(loc), usize_ty, c);
                            let pay = child.push_items(&[lv]);
                            child.node(Kind::Variant { index: some_idx, payload: pay }, opt_usize_ty, c)
                        }
                        _ => child.node(Kind::Variant { index: none_idx, payload: CoreRange::EMPTY }, opt_usize_ty, c),
                    };
                    let custom_bytes = child.node(Kind::Bytes(Arc::from(&*parsed.custom)), slice_u8_ty, c);
                    let custom_items = child.push_items(&[custom_bytes]);
                    let custom_val = child.node(Kind::Struct(custom_items), fmt_str_ty, c);
                    let nested_val = child.node(Kind::Bool(parsed.nested && type_name.is_none()), bool_ty, c);
                    let depth_val = child.node(Kind::Int(0), u8_ty, c);
                    let max_depth_val = child.node(Kind::Int(16), u8_ty, c);
                    let fmt_fields = child.push_items(&[
                        style_val, pretty_val, alt_val, sign_val, fill_val, align_val, zero_val, thou_val, width_val,
                        prec_val, custom_val, nested_val, depth_val, max_depth_val,
                    ]);
                    let fmt_val = child.node(Kind::Struct(fmt_fields), format_ty, c);

                    // 5. Call the resolved `show` method on the captured value.
                    let method_id = match self.side.res(c) {
                        Resolution::Entity(f) => f,
                        _ => {
                            return Err(self.not_yet(c, "interpolated placeholder without resolved formatter"));
                        }
                    };
                    let self_val = if by_ref {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: expr_ty });
                        let p = child.node(Kind::Local(cap_local), ptr_ty, expr_node);
                        child.node(Kind::Deref(p), expr_ty, expr_node)
                    } else {
                        child.node(Kind::Local(cap_local), expr_ty, expr_node)
                    };
                    let w_place = Place { root: Root::Param(1), fields: CoreRange::EMPTY, ty: dyn_writer_ty };
                    let call_args = child.push_args(&[
                        Arg::Value(self_val),
                        Arg::Place(w_place),
                        Arg::Value(fmt_val),
                    ]);
                    let fmt_call = child.node(Kind::Call { f: method_id, args: call_args }, unit, c);
                    body_stmts.push(fmt_call);
                }
                _ => {}
            }
        }

        let ret_node = child.node(Kind::Return(None), unit, n);
        body_stmts.push(ret_node);
        let stmts_range = child.push_items(&body_stmts);
        let root = child.node(Kind::Block { stmts: stmts_range, value: None }, unit, n);
        child.settle_views();
        let (child_owned, child_facts) = (child.owned_targets, child.drop_facts);
        let mut child_body = super::core::Body {
            posts: Box::default(),
            contract: Box::default(),
            olds: Box::default(),
            measure: None,
            file: child.file,
            nodes: child.nodes,
            locals: child.locals,
            args: child.args,
            items: child.items,
            fields: child.fields,
            exp_locs: child.exp_locs,
            closures: child.closures,
            ct_quotes: child.ct_quotes,
            ct_token_quotes: child.ct_token_quotes,
            ct_interps: child.ct_interps,
            const_args: child.const_args,
            local_consts: child.local_consts.into_boxed_slice(),
            loop_hints: child.loop_hints.into_boxed_slice(),
            call_tailcalls: child.call_tailcalls.into_boxed_slice(),
            root,
            owned: Box::default(),
            copies: self.side.copies.as_slice().into(),
        };
        if !self.lenient {
            let (kept, facts) = super::temporaries::own_temporaries(self.s, self.stages, &mut child_body, &child_owned, &child_facts);
            super::drops::insert_last_use_drops(self.s, &mut child_body, &kept, &facts);
        }

        let closure_idx = self.closures.len() as u32;
        self.closures.push(super::core::ClosureBody {
            at: n,
            params: Box::new([dyn_writer_ty]),
            param_modes: Box::new([crate::types::header::Mode::Default]),
            result: unit,
            captures: closure_captures.into_boxed_slice(),
            owned: false,
            escapes: false,
            consumes_captures: false,
            called_once: false,
            is_thin: false,
            contextless: false,
            inline_hint: false,
            outline_key: None,
            body: child_body,
        });

        let captures_range = self.push_args(&parent_args);
        let make_cl = self.node(Kind::MakeClosure { closure: closure_idx, captures: captures_range }, render_fn_ty, n);
        let text_fields = self.push_items(&[make_cl]);
        let text_val = self.node(Kind::Struct(text_fields), text_ty, n);

        let result_val = if ty == text_ty {
            text_val
        } else if let Resolution::Entity(from_text_fn) = self.side.res(n) {
            let args = self.push_args(&[Arg::Value(text_val)]);
            self.node(Kind::Call { f: from_text_fn, args }, ty, n)
        } else {
            text_val
        };

        if outer_stmts.is_empty() {
            Ok(result_val)
        } else {
            let stmts = self.push_items(&outer_stmts);
            Ok(self.node(Kind::Block { stmts, value: Some(result_val) }, ty, n))
        }
    }

    /// The `Loc` of the source `n` is written at.
    fn loc_here(&mut self, n: NodeId, ty: TypeId) -> CoreId {
        let span = self.tree.span(n);
        let value = CtValue::Loc { file: self.file, start: span.start_index(), end: span.end_index() };
        self.node(Kind::Const(value), ty, n)
    }

    /// Extracts a compile-time [`CtSpanLoc`] from a spliced `Loc` node (`#insert(Loc.of(...))`).
    fn desugar_ct_loc(&self, node: NodeId) -> Option<super::core::CtSpanLoc> {
        if self.tree.kind(node) == K::Insert
            && let Some(splices) = self.splices
            && let Ok(idx) = splices.binary_search_by_key(&node, |&(k, _)| k)
            && let crate::check::side::SpliceValue::Const {
                value: CtValue::Loc { file, start, end },
                ..
            } = &splices[idx].1
        {
            return Some(super::core::CtSpanLoc { file: *file, start: *start, end: *end });
        }
        // a compile-time `$loc: Loc` parameter of this instance (`assertEq`'s), read by name
        if let Resolution::Param(i) = self.side.res(node)
            && let Some((_, CtValue::Loc { file, start, end })) = self.inst_consts.iter().find(|&&(idx, _)| idx == i)
        {
            return Some(super::core::CtSpanLoc { file: *file, start: *start, end: *end });
        }
        None
    }

    /// The bytes of a `$` parameter of this instance that holds a string (`$msg: str`), when `node` reads one.
    fn const_param_bytes(&self, node: NodeId) -> Option<Arc<[u8]>> {
        let Resolution::Param(i) = self.side.res(node) else { return None };
        match self.inst_consts.iter().find(|&&(idx, _)| idx == i) {
            Some((_, CtValue::Bytes(b))) => Some(b.clone()),
            _ => None,
        }
    }

    /// The compile-time value an `#insert(..)` splices (`#insert(Loc.of(x.span()))`), when its splice is one.
    fn spliced_const(&self, node: NodeId) -> Option<CtValue> {
        if self.tree.kind(node) == K::Insert
            && let Some(splices) = self.splices
            && let Ok(idx) = splices.binary_search_by_key(&node, |&(k, _)| k)
            && let crate::check::side::SpliceValue::Const { value, .. } = &splices[idx].1
        {
            return Some(value.clone());
        }
        None
    }

    /// Extracts a compile-time string from a string literal or spliced `CtValue::Bytes`.
    fn desugar_ct_str(&self, node: NodeId) -> Option<Arc<str>> {
        if self.tree.kind(node) == K::Str
            && let Some(at) = self.tree.token(node)
        {
            let id = self.tokens.get_string_literal(at);
            return Some(Arc::from(self.s.stores.string_literals().get(id)));
        }
        if self.tree.kind(node) == K::Insert
            && let Some(splices) = self.splices
            && let Ok(idx) = splices.binary_search_by_key(&node, |&(k, _)| k)
            && let crate::check::side::SpliceValue::Const { value: CtValue::Bytes(b), .. } = &splices[idx].1
        {
            return Some(Arc::from(String::from_utf8_lossy(b).as_ref()));
        }
        None
    }

    /// Extracts `AssertLabel` entries from `builtin.assert(..., labels = ...)` (either an array literal of
    /// `Label.value(loc, prefix, val)` / `Label.{ at, text }` items, or a spliced compile-time `Slice(Label)`).
    fn desugar_assert_labels(
        &mut self,
        node: NodeId,
        out: &mut Vec<super::core::AssertLabel>,
    ) -> Result<(), String> {
        let t = self.tree;
        if t.kind(node) == K::Insert
            && let Some(splices) = self.splices
            && let Ok(idx) = splices.binary_search_by_key(&node, |&(k, _)| k)
            && let crate::check::side::SpliceValue::Const { value: CtValue::Array(items), .. } = &splices[idx].1
        {
            for item in items.iter() {
                if let CtValue::Record(fields) = item {
                    let mut loc = None;
                    let mut text = None;
                    for (k, v) in fields.iter() {
                        match (self.s.stores.identifiers().get(*k), v) {
                            ("at", CtValue::Loc { file, start, end }) => {
                                loc = Some(super::core::CtSpanLoc { file: *file, start: *start, end: *end });
                            }
                            ("text", CtValue::Bytes(b)) => {
                                text = Some(Arc::from(String::from_utf8_lossy(b).as_ref()));
                            }
                            _ => {}
                        }
                    }
                    if let (Some(loc), Some(text)) = (loc, text) {
                        out.push(super::core::AssertLabel::Text { loc, text });
                    }
                }
            }
            return Ok(());
        }
        if t.kind(node) != K::Array {
            return Ok(());
        }
        let elems: SmallVec<[NodeId; 4]> = t.nodes(node).collect();
        for elem in elems {
            if t.kind(elem) == K::Call
                && let Resolution::Entity(f) = self.side.res(elem)
                && Some(f) == self.s.well_known.label_value
            {
                let args: SmallVec<[NodeId; 3]> = t.nodes(elem).skip(1).collect();
                if let &[loc_node, prefix_node, val_node] = args.as_slice()
                    && let Some(loc) = self.desugar_ct_loc(loc_node)
                    && let Some(prefix) = self.desugar_ct_str(prefix_node)
                {
                    let val = self.expr(val_node)?;
                    out.push(super::core::AssertLabel::Value { loc, prefix, val });
                }
            } else if matches!(t.kind(elem), K::StructLit | K::ImplicitStruct) {
                let skip = usize::from(t.kind(elem) == K::StructLit);
                let mut loc = None;
                let mut text = None;
                for fi in t.nodes(elem).skip(skip) {
                    if t.kind(fi) != K::FieldInit {
                        continue;
                    }
                    let Some(k_id) = self.ident(t.child(fi, 0)) else { continue };
                    let vnode = t.child(fi, 1);
                    match self.s.stores.identifiers().get(k_id) {
                        "at" => loc = self.desugar_ct_loc(vnode),
                        "text" => text = self.desugar_ct_str(vnode),
                        _ => {}
                    }
                }
                if let (Some(loc), Some(text)) = (loc, text) {
                    out.push(super::core::AssertLabel::Text { loc, text });
                }
            }
        }
        Ok(())
    }
}
