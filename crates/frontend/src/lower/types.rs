//! Type concretization, dependent signature solving, and cached DIL type lowering for [`FnCx`].

use dark_lang_common::index::Index;
use dark_lang_dil::builder::prelude::Ty;
use smallvec::SmallVec;

use super::{FnCx, Lowerer};
use crate::comptime::fold::{Env, Folder};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::{Header, ParamKind, RecordHeader};
use crate::types::layout::Sizer;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> FnCx<'a> {
    /// Instantiation call-site file for this lowered generic instance, if recorded.
    fn call_site_file(&self) -> Option<FileId> {
        if self.inst.binders.is_empty() && self.inst.const_binders.is_empty() && self.inst.ext.is_empty() {
            return None;
        }
        let of = crate::units::entity::InstanceOf {
            f: self.inst.f,
            binders: self.inst.binders.clone(),
            const_binders: self.inst.const_binders.clone(),
            ext: self.inst.ext.clone(),
            run: None,
        };
        let ie = self.s.entities.instance(&of)?;
        self.s.entities.instance_call_site(ie)
    }

    /// `ty` in this instance: its binders and its extension's put in.
    #[inline]
    pub(super) fn concrete(&self, ty: TypeId) -> TypeId {
        if (self.inst.binders.is_empty() && self.inst.const_binders.is_empty() && self.inst.ext.is_empty())
            || !self.s.types.is_open(ty)
        {
            return ty;
        }
        let mut t = ty;
        if !self.inst.binders.is_empty() {
            let mut args: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(self.inst.binders.len());
            for (i, b) in self.inst.binders.iter().enumerate() {
                args.push(match b {
                    Some(t) => CtValue::Type(*t),
                    None => CtValue::Type(self.s.types.intern(Type::Param { owner: self.me, index: i as u16 })),
                });
            }
            t = crate::types::subst::subst(self.s, t, self.me, &args);
        }
        if !self.inst.const_binders.is_empty() {
            t = crate::types::subst::subst_const(self.s, t, self.me, &self.inst.const_binders);
        }
        let t = match self.ext {
            Some(ext) if !self.inst.ext.is_empty() => crate::types::subst::subst(self.s, t, ext, &self.inst.ext),
            _ => t,
        };
        if let Type::Dependent { owner, node } = *self.s.types.get(t) {
            let owner_file = self.s.entities.get(owner).file;
            let mut env = self.fold_env_in(owner_file);
            if let Some(Header::Record(rh)) = self.s.entities.header(owner)
                && let Some(ext) = self.ext
                && !self.inst.ext.is_empty()
                && let Some(Header::Extension { target, .. }) = self.s.entities.header(ext)
                && let Type::Nominal { entity: te, args: targs } = self.s.types.get(*target)
                && *te == owner
            {
                for (p, a) in rh.params.iter().zip(targs.iter()) {
                    let sub_a = match a {
                        CtValue::Type(ty) => {
                            CtValue::Type(crate::types::subst::subst(self.s, *ty, ext, &self.inst.ext))
                        }
                        CtValue::Param { owner: po, index } if *po == ext => {
                            self.inst.ext.get(*index as usize).cloned().unwrap_or_else(|| a.clone())
                        }
                        other => other.clone(),
                    };
                    env.bind(p.name, sub_a);
                }
            }
            let mut folder = Folder::new(self.s, self.stages);
            folder.call_site_file = self.call_site_file();
            if let Ok(resolved) = folder.ty(&env, node) {
                return resolved;
            }
        }
        if let Type::Nominal { entity, args } = self.s.types.get(t).clone()
            && args.iter().any(|a| matches!(a, CtValue::Type(at) if self.s.types.is_open(*at)))
        {
            let mut changed = false;
            let new_args: Box<[CtValue]> = args
                .iter()
                .map(|a| match a {
                    CtValue::Type(at) if self.s.types.is_open(*at) => {
                        let c = self.concrete(*at);
                        if c != *at {
                            changed = true;
                        }
                        CtValue::Type(c)
                    }
                    other => other.clone(),
                })
                .collect();
            if changed {
                return self.s.types.intern(Type::Nominal { entity, args: new_args });
            }
        }
        t
    }

    /// True when `ty` is a non-pinned, non-C-repr all-compile-time zero-sized struct erased at runtime.
    pub(super) fn is_erased_zst(&self, ty: TypeId) -> bool {
        is_erased_zst(self.s, ty)
    }

    /// Sizer for this lowering session (`Sizer::eager_comptime` in comptime VM mode so `type` and opaque handles size as `i64`).
    #[inline]
    pub(super) fn sizer(&self, lw: &Lowerer) -> Sizer<'a> {
        if lw.reuse {
            Sizer::eager_comptime(self.s, self.stages)
        } else {
            Sizer::eager(self.s, self.stages)
        }
    }

    #[inline]
    pub(super) fn sizer_self(&self) -> Sizer<'a> {
        if self.comptime_vm {
            Sizer::eager_comptime(self.s, self.stages)
        } else {
            Sizer::eager(self.s, self.stages)
        }
    }

    /// True while lowering a generic template once using DIL's `gen` dialect (`!gen.t<pos>`).
    #[inline]
    pub(super) fn is_dil_generic(&self) -> bool {
        !self.dil_generic_params.is_empty() || !self.dil_value_params.is_empty()
    }

    #[inline]
    pub(super) fn dil_generic_owner(&self) -> Option<EntityId> {
        self.dil_generic_params
            .first()
            .map(|&(o, _, _)| o)
            .or_else(|| self.dil_value_params.first().map(|&(o, _, _)| o))
    }

    /// The IR type of `ty` in this instance; none for `()` and `never` (no value). Cached in `lw.ir_types`.
    pub(super) fn ir(&self, lw: &mut Lowerer, n: NodeId, ty: TypeId) -> Result<Option<Ty>, String> {
        let ty = match self.s.types.get(ty) {
            Type::Dependent { owner, .. } if *owner == self.me => self.solve(ty, self.h.params.len())?,
            _ => self.concrete(ty),
        };
        if let Some(owner) = self.dil_generic_owner()
            && super::generic::contains_owner_param(self.s, ty, owner)
        {
            return self.ir_generic(lw, n, ty);
        }
        if let Some(&cached) = lw.ir_types.get(&ty) {
            return Ok(cached);
        }
        match self.s.types.get(ty) {
            Type::Unit | Type::Never => {
                lw.ir_types.insert(ty, None);
                return Ok(None);
            }
            Type::Type if lw.reuse => {
                let res = Some(Ty::from_ir(
                    self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(64)),
                ));
                lw.ir_types.insert(ty, res);
                return Ok(res);
            }
            Type::SomeFn { .. } => {
                let sf = lw.resolve_some_fn(self.s, self.stages, ty)?;
                return Ok(sf.env_ty);
            }
            _ if self.is_erased_zst(ty) => {
                lw.ir_types.insert(ty, None);
                return Ok(None);
            }
            Type::Deferred | Type::Param { .. } | Type::Dependent { .. } => {
                return Err(self.not_yet(n, "a generic body that needs its instance checked"));
            }
            _ => {}
        }
        let sizer = self.sizer(lw);
        match sizer.ir(ty) {
            Ok(ir) => {
                let res = Some(Ty::from_ir(ir));
                lw.ir_types.insert(ty, res);
                Ok(res)
            }
            // a declaration whose header isn't made yet: lowering stops for it and starts over (`LowerStop::Need`)
            Err(crate::types::layout::SizeStop::Wait(key)) => {
                lw.need.push(key);
                Err(format!("waits on {key:?}"))
            }
            Err(_) => Err(self.not_yet(n, &format!("a value of `{}`", crate::types::display::name(self.s, ty)))),
        }
    }

    /// Lowers a type mentioning active DIL-generic `Type::Param`s into DIL's `gen` dialect
    /// (`!gen.t<pos>`, generic structs/tuples, generic arrays). Never cached in `lw.ir_types`
    /// because `!gen.t<pos>` positions are scoped to the enclosing generic function.
    fn ir_generic(&self, lw: &mut Lowerer, n: NodeId, ty: TypeId) -> Result<Option<Ty>, String> {
        use dark_lang_dil::parser::ir::types::{Dim, Field, StructLayout, Type as DilType};
        match self.s.types.get(ty).clone() {
            Type::Param { owner, index } => {
                if let Some(&(_, _, dil_ty)) = self
                    .dil_generic_params
                    .iter()
                    .find(|&&(o, idx, _)| o == owner && idx == index)
                {
                    return Ok(Some(dil_ty));
                }
                Err(self.not_yet(n, "unbound generic parameter in DIL generic lowering"))
            }
            Type::Tuple { elems, .. } => {
                let ctx = self.s.vm.context();
                let mut fields = Vec::with_capacity(elems.len());
                for (i, &e) in elems.iter().enumerate() {
                    let Some(et) = self.ir(lw, n, e)? else {
                        continue;
                    };
                    let name = ctx.value_store().string_literals().intern(i.to_string());
                    fields.push(Field { name, ty: et.ir() });
                }
                if fields.is_empty() {
                    return Ok(None);
                }
                Ok(Some(Ty::from_ir(ctx.intern_type(DilType::Struct {
                    fields: fields.into(),
                    layout: StructLayout::empty(),
                }))))
            }
            Type::Nominal { entity, args } => {
                if Some(entity) == self.s.well_known.slice
                    && let [CtValue::Type(elem)] = args.as_ref()
                {
                    let Some(et) = self.ir(lw, n, *elem)? else {
                        return Ok(None);
                    };
                    let ctx = self.s.vm.context();
                    return Ok(Some(Ty::from_ir(ctx.intern_type(DilType::Memref {
                        elem: et.ir(),
                        dims: smallvec::smallvec![Dim::Dynamic],
                        attrs: dark_lang_dil::parser::ir::ids::AttrId::INVALID,
                    }))));
                }
                if Some(entity) == self.s.well_known.fixed_array
                    && let [CtValue::Type(elem), len] = args.as_ref()
                {
                    let Some(et) = self.ir(lw, n, *elem)? else {
                        return Ok(None);
                    };
                    let dim = match len {
                        CtValue::Int(k) if *k >= 0 => Dim::Fixed(*k as u64),
                        CtValue::Param { owner, index } => {
                            let Some(&(_, _, var)) = self
                                .dil_value_params
                                .iter()
                                .find(|&&(o, idx, _)| o == *owner && idx == *index)
                            else {
                                return Err(self.not_yet(n, "unbound generic value parameter in FixedArray"));
                            };
                            Dim::Param(var)
                        }
                        _ => return Err(self.not_yet(n, "unsupported generic FixedArray length")),
                    };
                    let ctx = self.s.vm.context();
                    return Ok(Some(Ty::from_ir(ctx.intern_type(DilType::Array {
                        elem: et.ir(),
                        len: dim,
                    }))));
                }
                let Some(crate::types::header::Header::Record(rh)) = self.s.entities.header(entity) else {
                    return Err(self.not_yet(n, "a generic nominal type that needs its instance checked"));
                };
                let ctx = self.s.vm.context();
                let ids = self.s.stores.identifiers();
                let mut fields = Vec::with_capacity(rh.fields.len());
                for fld in &rh.fields {
                    if fld.compile_time {
                        continue;
                    }
                    let fty = crate::types::subst::subst(self.s, fld.ty, entity, &args);
                    let Some(ft) = self.ir(lw, n, fty)? else {
                        continue;
                    };
                    let name = ctx.value_store().string_literals().intern(ids.get(fld.name));
                    fields.push(Field { name, ty: ft.ir() });
                }
                if fields.is_empty() {
                    return Ok(None);
                }
                let layout = if rh.repr.contains(&self.s.common.reorder) {
                    StructLayout::REORDER
                } else {
                    StructLayout::empty()
                };
                Ok(Some(Ty::from_ir(ctx.intern_type(DilType::Struct {
                    fields: fields.into(),
                    layout,
                }))))
            }
            Type::Array { elem, len } => {
                let Some(et) = self.ir(lw, n, elem)? else {
                    return Ok(None);
                };
                let dim = match len {
                    CtValue::Int(k) if k >= 0 => Dim::Fixed(k as u64),
                    CtValue::Param { owner, index } => {
                        let Some(&(_, _, var)) = self
                            .dil_value_params
                            .iter()
                            .find(|&&(o, idx, _)| o == owner && idx == index)
                        else {
                            return Err(self.not_yet(n, "unbound generic value parameter in Array"));
                        };
                        Dim::Param(var)
                    }
                    _ => return Err(self.not_yet(n, "a generic array length that needs its instance checked")),
                };
                let ctx = self.s.vm.context();
                Ok(Some(Ty::from_ir(ctx.intern_type(DilType::Array {
                    elem: et.ir(),
                    len: dim,
                }))))
            }
            _ => Err(self.not_yet(n, "a generic body that needs its instance checked")),
        }
    }

    /// Pre-warms `lw.ir_types` for all locals and nodes in `self.core` before touching the DIL builder, recording any
    /// unreached type headers in `lw.need` so the function can be deferred without emitting partial IR.
    pub(super) fn prewarm_core_types(&self, lw: &mut Lowerer) {
        let mut check_ty = |raw: TypeId| {
            if !raw.is_valid() {
                return;
            }
            let ty = match self.s.types.get(raw) {
                Type::Dependent { owner, .. } if *owner == self.me => match self.solve(raw, self.h.params.len()) {
                    Ok(t) => t,
                    Err(_) => return,
                },
                _ => self.concrete(raw),
            };
            if lw.ir_types.contains_key(&ty) {
                return;
            }
            match self.s.types.get(ty) {
                Type::Unit | Type::Never => {
                    lw.ir_types.insert(ty, None);
                }
                Type::Type if lw.reuse => {
                    let res = Some(Ty::from_ir(
                        self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(64)),
                    ));
                    lw.ir_types.insert(ty, res);
                }
                Type::SomeFn { .. } => {
                    let _ = lw.resolve_some_fn(self.s, self.stages, ty);
                }
                _ if self.is_erased_zst(ty) => {
                    lw.ir_types.insert(ty, None);
                }
                Type::Deferred | Type::Param { .. } | Type::Dependent { .. } => {}
                _ => match self.sizer(lw).ir(ty) {
                    Ok(ir) => {
                        lw.ir_types.insert(ty, Some(Ty::from_ir(ir)));
                    }
                    Err(crate::types::layout::SizeStop::Wait(key)) => {
                        if !lw.need.contains(&key) {
                            lw.need.push(key);
                        }
                    }
                    Err(_) => {}
                },
            }
        };
        for local in &self.core.locals {
            check_ty(local.ty);
        }
        for node in &self.core.nodes {
            check_ty(node.ty);
        }
        for cl in &self.core.closures {
            for &p in cl.params.iter() {
                check_ty(p);
            }
            check_ty(cl.result);
            for cap in cl.captures.iter() {
                check_ty(cap.ty);
            }
            for local in &cl.body.locals {
                check_ty(local.ty);
            }
            for node in &cl.body.nodes {
                check_ty(node.ty);
            }
        }
        drop(check_ty);
        for node in &self.core.nodes {
            match &node.kind {
                crate::desugar::core::Kind::Call { f, .. }
                    if crate::comptime::target::is_target_binding(self.s, *f) =>
                {
                    crate::comptime::target::prewarm_target_binding(self.s, self.stages, *f, &mut lw.need);
                }
                crate::desugar::core::Kind::Drop { ty, .. } => {
                    let cty = self.concrete(*ty);
                    if let Err(crate::types::layout::SizeStop::Wait(key)) = self.sizer(lw).needs_drop(cty)
                        && !lw.need.contains(&key)
                    {
                        lw.need.push(key);
                    }
                }
                _ => {}
            }
        }
    }

    /// Maximum size (in bytes) for passing an aggregate value in SSA registers for `in` / `move` parameters
    /// and `-> in T` return projections. Values larger than this (or `@pinned`) pass by `!llvm.ptr`.
    pub(super) const BY_PTR_THRESHOLD: u64 = 16;

    /// Whether function `h` must keep exact C/external ABI types rather than Dark's internal pointer-passing ABI.
    #[inline]
    pub(super) fn uses_c_abi(h: &crate::types::header::FnHeader) -> bool {
        h.extern_.is_some() || h.export.as_ref().is_some_and(|e| e.cc != "dark")
    }

    /// Whether a concrete value of type `ty` is passed by `!llvm.ptr` for `in` / `move` (internal Dark ABI):
    /// `@pinned` types ALWAYS pass by pointer; scalars, SIMD vectors, pointers, and aggregates `<= 16 B` pass by SSA value;
    /// aggregates `> 16 B` pass by `!llvm.ptr`.
    pub(super) fn type_pass_by_ptr(&self, ty: TypeId) -> bool {
        type_pass_by_ptr_with(self.s, self.stages, ty, self.comptime_vm)
    }

    /// The concrete parameter mode of `p` in this instance (resolving `$m` mode binders).
    pub(super) fn inst_param_mode(&self, p: &crate::types::header::Param) -> crate::types::header::Mode {
        if let Some(slot) = p.mode_binder {
            let target = crate::types::header::MODE_BINDERS + slot;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == target)
                && let Some(acc) = crate::types::header::access_variant_of(self.s, v)
            {
                return crate::types::header::access_to_param_mode(acc);
            }
        }
        p.mode
    }

    /// The concrete result mode of `self.h` in this instance (resolving `$m` mode binders).
    pub(super) fn inst_result_mode(&self) -> crate::types::header::Mode {
        if let Some(slot) = self.h.result_mode_binder {
            let target = crate::types::header::MODE_BINDERS + slot;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == target)
                && let Some(acc) = crate::types::header::access_variant_of(self.s, v)
            {
                return crate::types::header::access_to_result_mode(acc);
            }
        }
        self.h.result_mode
    }

    /// Whether parameter `i` of `self.h` is passed by `!llvm.ptr`:
    /// - `inout` and `out`: always `!llvm.ptr` (zero-copy in-place mutation/initialization, supports fields & projections).
    /// - `@pinned` (`in`/`Default`): always `!llvm.ptr` (exact address stability).
    /// - `in`/`Default`/`move` on internal Dark functions: `!llvm.ptr` when `size > 16 B`, SSA value otherwise.
    pub(super) fn param_by_ptr(&self, i: u16) -> bool {
        if let Some(flags) = &self.closure_param_by_ptr {
            return flags.get(i as usize).copied().unwrap_or(false);
        }
        let Some(p) = self.h.params.get(i as usize) else { return false };
        if !self.passed_at_run(i as usize, p.kind) {
            return false;
        }
        if i == 0 && self.s.is_view_receiver_by_ptr(self.inst.f) {
            return true;
        }
        let Ok(ty) = self.solve(p.ty, i as usize) else { return false };
        param_mode_by_ptr(self.s, self.stages, self.h, self.inst_param_mode(p), ty, self.comptime_vm)
    }

    pub(super) fn param_is_move(&self, i: u16) -> bool {
        if self.is_closure {
            return i < 64 && self.closure_moves & (1 << i) != 0;
        }
        self.h
            .params
            .get(i as usize)
            .is_some_and(|p| self.inst_param_mode(p) == crate::types::header::Mode::Move)
    }

    pub(super) fn param_is_inout(&self, i: u16) -> bool {
        if self.is_closure {
            return false;
        }
        self.h
            .params
            .get(i as usize)
            .is_some_and(|p| self.inst_param_mode(p) == crate::types::header::Mode::Inout)
    }

    pub(super) fn param_is_out(&self, i: u16) -> bool {
        if self.is_closure {
            return false;
        }
        self.h
            .params
            .get(i as usize)
            .is_some_and(|p| self.inst_param_mode(p) == crate::types::header::Mode::Out)
    }

    /// Whether this function returns a borrowed `!llvm.ptr` projection (`-> inout T`, or `-> in T` when `T` passes by pointer).
    pub(super) fn returns_ptr(&self) -> bool {
        if self.is_closure {
            return false;
        }
        let Some(r) = self.h.result else { return false };
        let Ok(ty) = self.solve(r, self.h.params.len()) else { return false };
        result_mode_by_ptr_with_mode(self.s, self.stages, self.h, self.inst_result_mode(), ty, self.comptime_vm)
    }

    /// Builds a positional `struct<0: T0, 1: T1, ...>` DIL type (used for closure env structs and fat fn pairs).
    pub(super) fn tuple_ir_type(&self, elems: &[Ty]) -> Ty {
        self.tuple_with(elems, dark_lang_dil::parser::ir::types::StructLayout::empty())
    }

    /// A captured environment: what drops it (a function, or null), then the captures, in order.
    pub(super) fn env_ir_type(&self, header: Ty, captures: &[Ty]) -> Ty {
        let elems: smallvec::SmallVec<[Ty; 6]> = std::iter::once(header).chain(captures.iter().copied()).collect();
        self.tuple_with(&elems, dark_lang_dil::parser::ir::types::StructLayout::empty())
    }

    fn tuple_with(&self, elems: &[Ty], layout: dark_lang_dil::parser::ir::types::StructLayout) -> Ty {
        use dark_lang_dil::parser::ir::types::{Field, Type as Ir};
        let ctx = self.s.vm.context();
        let strs = self.s.stores.string_literals();
        let fields = elems
            .iter()
            .enumerate()
            .map(|(i, &ty)| Field { name: strs.intern(i.to_string()), ty: ty.ir() })
            .collect();
        Ty::from_ir(ctx.intern_type(Ir::Struct { fields, layout }))
    }

    /// Whether parameter `i` is an argument of this instance: an ordinary one, or a `$$` value it holds no baked value
    /// for.
    pub(super) fn passed_at_run(&self, i: usize, kind: ParamKind) -> bool {
        match kind {
            ParamKind::Run | ParamKind::Pack => true,
            ParamKind::Const => false,
            ParamKind::Bake => {
                self.h.params.get(i).is_some_and(|p| p.ty != self.s.types.type_type())
                    && !self.inst.const_binders.iter().any(|&(at, _)| at == i as u16)
            }
        }
    }

    /// Each parameter's IR type; none for a compile-time one (`$U: type`), which the instance holds instead, and for `()`.
    pub(super) fn param_types(&self, lw: &mut Lowerer) -> Result<Vec<Option<Ty>>, String> {
        let mut out = Vec::with_capacity(self.h.params.len());
        for (i, p) in self.h.params.iter().enumerate() {
            if !self.passed_at_run(i, p.kind) {
                out.push(None);
                continue;
            }
            // none for `()`: no run-time value, so no IR parameter (its argument has none either)
            let t = self.param_type(lw, i)?;
            let t = match t {
                Some(_) if self.param_by_ptr(i as u16) => {
                    let ctx = self.s.vm.context();
                    Some(Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Ptr)))
                }
                t => t,
            };
            out.push(t);
        }
        Ok(out)
    }

    /// Whether an IR type is ownable or holds a buffer/pointer in DIL's ownership system
    /// (`memref`, unranked memref, `!llvm.ptr`, or a struct transitively containing one).
    fn ir_ty_ownable_or_holds(ctx: &dark_lang_dil::parser::ir::context::Context, ty: dark_lang_dil::parser::ir::ids::TypeId, depth: u32) -> bool {
        use dark_lang_dil::parser::ir::types::Type as Ir;
        if depth > 8 {
            return false;
        }
        match ctx.get_type(ty.base()) {
            Some(Ir::Memref { .. } | Ir::Unranked { memref: true, .. } | Ir::Ptr) => true,
            Some(Ir::Struct { fields, .. }) => fields
                .iter()
                .any(|f| Self::ir_ty_ownable_or_holds(ctx, f.ty, depth + 1)),
            _ => false,
        }
    }

    /// Computes which parameter indices carry DIL `region = "r{i}"`, which parameter regions each
    /// parameter holds (`param_holds[j]`), and which parameter regions the return value holds (`result_sources`).
    fn resolved_region_plan(
        &self,
        params: &[Option<Ty>],
    ) -> (
        smallvec::SmallVec<[u16; 4]>,
        Vec<smallvec::SmallVec<[u16; 2]>>,
        smallvec::SmallVec<[u16; 2]>,
    ) {
        use crate::types::header::{FromTarget, ResultRegionResolution};
        let ctx = self.s.vm.context();
        let can_region = |idx: usize| -> bool {
            params.get(idx).copied().flatten().is_some_and(|ir_ty| {
                self.param_by_ptr(idx as u16) || Self::ir_ty_ownable_or_holds(ctx, ir_ty.ir(), 0)
            })
        };
        let resolved_params: Vec<TypeId> = self
            .h
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| self.solve(p.ty, i).unwrap_or(p.ty))
            .collect();
        let resolved_result = self
            .h
            .result
            .map(|r| self.solve(r, self.h.params.len()).unwrap_or(r));

        let mut region_needed: smallvec::SmallVec<[u16; 4]> = smallvec::SmallVec::new();
        let mut result_sources: smallvec::SmallVec<[u16; 2]> = smallvec::SmallVec::new();
        if let ResultRegionResolution::Params(srcs) =
            self.h.resolve_result_regions(self.s, Some(&resolved_params), resolved_result)
        {
            for src in srcs {
                if can_region(src as usize) {
                    if !result_sources.contains(&src) {
                        result_sources.push(src);
                    }
                    if !region_needed.contains(&src) {
                        region_needed.push(src);
                    }
                }
            }
        }
        let mut param_holds: Vec<smallvec::SmallVec<[u16; 2]>> =
            vec![smallvec::SmallVec::new(); self.h.params.len()];
        for (j, p) in self.h.params.iter().enumerate() {
            if !can_region(j) || p.from.is_empty() {
                continue;
            }
            for &target in &p.from {
                if let FromTarget::Param(src) = target
                    && (src as usize) != j
                    && can_region(src as usize)
                {
                    if !param_holds[j].contains(&src) {
                        param_holds[j].push(src);
                    }
                    if !region_needed.contains(&src) {
                        region_needed.push(src);
                    }
                }
            }
        }
        (region_needed, param_holds, result_sources)
    }

    /// Per-parameter DIL ownership modes, synthesized regions (`region`/`holds`), and scalar/ABI
    /// metadata (`arg_attrs`):
    /// - Pointer-passed (`!llvm.ptr`) and slice (`memref<?xT>`) parameters emit DIL ownership modes
    ///   (`borrow` for `in`/default, `mut` for `inout`/caller-stack `move`, `out` for `out`) plus
    ///   `region = "r{i}"` / `holds = [...]` when referenced by a returned projection/view or `from(...)`.
    /// - `strip-ownership` (in `LOWER` and `FOR_MLIR`) lowers these modes + regions into verified
    ///   LLVM hints (`readonly`, `noalias`, `writeonly`, `nocapture`), preventing `writeonly` UB on
    ///   write-then-read `out` bodies and preserving `nocapture` on non-source parameters.
    /// - Orthogonal ABI/value metadata (`nonnull`, `noundef`, `dereferenceable`, `align`, `lo`/`hi`)
    ///   is emitted alongside the ownership attributes.
    pub(super) fn param_arg_attrs(&self, params: &[Option<Ty>]) -> Option<dark_lang_dil::builder::prelude::Attr> {
        use crate::types::header::Mode;
        use dark_lang_dil::builder::prelude::Attr;
        let (region_needed, param_holds, _) = self.resolved_region_plan(params);
        let sizer = self.sizer_self();
        let mut entries: Vec<Attr> = Vec::new();
        let mut any = false;
        let mode_attr = |m: Mode| -> &'static str {
            match m {
                Mode::Default | Mode::In => "borrow",
                // Caller-stack `move` ABI pointers remain owned by the caller's stack frame (`mut`:
                // exclusive & non-captured, without requiring the callee to deallocate the slot).
                Mode::Inout | Mode::Move => "mut",
                Mode::Out => "out",
            }
        };
        for (i, (p, t)) in self.h.params.iter().zip(params.iter()).enumerate() {
            let Some(ir_ty) = *t else {
                continue;
            };
            let region_str = region_needed
                .contains(&(i as u16))
                .then(|| format!("r{i}"));
            let holds_list: Vec<Attr> = param_holds
                .get(i)
                .map(|hs| hs.iter().map(|src| Attr::Str(format!("r{src}"))).collect())
                .unwrap_or_default();
            if self.param_by_ptr(i as u16) {
                any = true;
                let eff_mode = self.inst_param_mode(p);
                let pty_opt = self.solve(p.ty, i).ok();
                let is_str = pty_opt.is_some_and(|pty| {
                    self.s.well_known.default_string.is_some_and(|ds| {
                        matches!(
                            self.s.entities.header(ds),
                            Some(Header::Constant(crate::comptime::value::CtValue::Type(t))) if *t == pty
                        ) || matches!(
                            self.s.types.get(pty),
                            crate::types::ty::Type::Nominal { entity, .. } if *entity == ds
                        )
                    })
                });
                let attr_name = if eff_mode == Mode::Out
                    && pty_opt.is_some_and(|pty| crate::check::Checker::is_slice_ty(self.s, pty))
                {
                    // `dst: out []T` passes an initialized slice header `(ptr, len)` whose *elements* are uninitialized.
                    "mut"
                } else if eff_mode == Mode::Move
                    && (is_str || pty_opt.is_some_and(|pty| p.moves_a_copied_view(self.s, pty)))
                {
                    // `str` is an immutable UTF-8 view (`memref<?xi8>`): generic `move $T` instantiated
                    // with `str` (e.g. `From(str).from(value: move str)`) still only reads the slice.
                    "borrow"
                } else {
                    mode_attr(eff_mode)
                };
                let mut attrs: Vec<(&str, Attr)> = vec![(attr_name, Attr::Unit)];
                // a result can't be a view of this address: nothing a view could point into is kept there. So of a
                // copied value passed by address for its size, and of a `self` that a method changes and returns a
                // view from by value (an iterator's `next`, whose items point where `self` does and not into it)
                let changed_receiver = attr_name == "mut"
                    && i == 0
                    && p.name == self.s.common.self_
                    && !matches!(self.h.result_mode, Mode::In | Mode::Inout)
                    && !self.h.has_explicit_result_from;
                if (attr_name == "borrow" || changed_receiver)
                    && !self.returns_ptr()
                    && !(i == 0 && self.s.is_view_receiver_by_ptr(self.inst.f))
                    && pty_opt.is_some_and(|pty| {
                        crate::types::header::is_copy(self.s, pty)
                            && !crate::types::header::is_pinned(self.s, pty)
                            && !crate::types::header::has_inline_elements(self.s, pty)
                    })
                {
                    attrs.push(("copied", Attr::Unit));
                }
                if let Some(reg) = region_str {
                    attrs.push(("region", Attr::Str(reg)));
                }
                if !holds_list.is_empty() {
                    attrs.push(("holds", Attr::List(holds_list)));
                }
                attrs.push(("nonnull", Attr::Unit));
                attrs.push(("noundef", Attr::Unit));
                if let Ok(pty) = self.solve(p.ty, i)
                    && let Ok(layout) = sizer.type_layout(pty)
                {
                    let i64_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(64)));
                    if layout.size > 0 {
                        attrs.push(("dereferenceable", Attr::int_of(i64_ty, layout.size as i128)));
                    }
                    if layout.align > 1 && layout.align.is_power_of_two() {
                        attrs.push(("align", Attr::int_of(i64_ty, layout.align as i128)));
                    }
                }
                entries.push(Attr::dict(attrs));
            } else if let Some(dark_lang_dil::parser::ir::types::Type::Memref { elem, .. }) =
                self.s.vm.context().get_type(ir_ty.ir().base()).cloned()
            {
                // `Slice(T)` (`memref<?xT>`) passes by SSA descriptor value; `strip-ownership` and
                // `func/mlir.rs` forward its verified hints onto the unpacked aligned-pointer argument.
                any = true;
                let eff_mode = self.inst_param_mode(p);
                let pty_opt = self.solve(p.ty, i).ok();
                let is_str = pty_opt.is_some_and(|pty| {
                    self.s.well_known.default_string.is_some_and(|ds| {
                        matches!(
                            self.s.entities.header(ds),
                            Some(Header::Constant(crate::comptime::value::CtValue::Type(t))) if *t == pty
                        ) || matches!(
                            self.s.types.get(pty),
                            crate::types::ty::Type::Nominal { entity, .. } if *entity == ds
                        )
                    })
                });
                let attr_name = if eff_mode == Mode::Out
                    && pty_opt.is_some_and(|pty| crate::check::Checker::is_slice_ty(self.s, pty))
                {
                    // `dst: out []T` passes an initialized slice header `(ptr, len)` whose *elements* are uninitialized.
                    "mut"
                } else if eff_mode == Mode::Move
                    && (is_str
                        || p.moves_a_view_shared(self.s)
                        || pty_opt.is_some_and(|pty| p.moves_a_copied_view(self.s, pty)))
                {
                    // `str` is an immutable UTF-8 view (`memref<?xi8>`): generic `move $T` instantiated
                    // with `str` (e.g. `From(str).from(value: move str)`) still only reads the slice.
                    "borrow"
                } else {
                    mode_attr(eff_mode)
                };
                let mut attrs: Vec<(&str, Attr)> = vec![(attr_name, Attr::Unit)];
                if let Some(reg) = region_str {
                    attrs.push(("region", Attr::Str(reg)));
                }
                if !holds_list.is_empty() {
                    attrs.push(("holds", Attr::List(holds_list)));
                }
                // a slice's pointer is never null (an empty one dangles), but an enum kept in the pointer's niche, `.none`
                // of an `Option(str)`, is told by a null one
                let is_enum = self.solve(p.ty, i).is_ok_and(|ty| {
                    matches!(self.s.types.get(ty), crate::types::ty::Type::Nominal { entity, .. }
                        if self.s.entities.get(*entity).kind == crate::units::entity::EntityKind::Enum)
                });
                if !is_enum {
                    attrs.push(("nonnull", Attr::Unit));
                }
                if let Some(elem_l) = dark_lang_dil::parser::ir::layout::layout_for(self.s.rules, self.s.vm.context(), elem)
                    && elem_l.align > 1
                    && elem_l.align.is_power_of_two()
                {
                    let i64_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(64)));
                    attrs.push(("align", Attr::int_of(i64_ty, elem_l.align as i128)));
                }
                entries.push(Attr::dict(attrs));
            } else if let Ok(pty) = self.solve(p.ty, i) {
                let hints = sizer.scalar_hints(pty, ir_ty.ir());
                let mut attrs: Vec<(&str, Attr)> = Vec::new();
                if let Some(reg) = region_str {
                    attrs.push(("region", Attr::Str(reg)));
                }
                if !holds_list.is_empty() {
                    attrs.push(("holds", Attr::List(holds_list)));
                }
                if let Some((lo_u, hi_u, bits)) = hints.range {
                    let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
                    let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
                    attrs.push(("lo", Attr::int_of(ir_ty, lo)));
                    attrs.push(("hi", Attr::int_of(ir_ty, hi)));
                }
                if hints.nonnull {
                    attrs.push(("nonnull", Attr::Unit));
                }
                if hints.noundef {
                    attrs.push(("noundef", Attr::Unit));
                }
                // an `fn.ir`'s context parameter travels in its own register
                if self.h.context_slot == Some(i as u16) {
                    attrs.push(("swiftself", Attr::Unit));
                }
                if !attrs.is_empty() {
                    any = true;
                }
                entries.push(Attr::dict(attrs));
            } else {
                let mut attrs: Vec<(&str, Attr)> = Vec::new();
                if let Some(reg) = region_str {
                    attrs.push(("region", Attr::Str(reg)));
                    any = true;
                }
                if !holds_list.is_empty() {
                    attrs.push(("holds", Attr::List(holds_list)));
                    any = true;
                }
                entries.push(Attr::dict(attrs));
            }
        }
        any.then_some(Attr::List(entries))
    }

    /// Return-value ownership/region metadata (`res_attrs`): emits `borrow`/`mut` + `holds = [...]`
    /// for returned projections and views, plus `lo`/`hi`, `nonnull`, `noundef`, `dereferenceable`, `align`.
    /// The facts of `assumes(..)` / `ensures(..)` as the IR attribute text `"lo..hi:index,..."`: bounds the type's own ends fill in
    /// (signed or unsigned as the parameter's type is), and `1..-1` for "every value but 0". A fact about a type that is not a
    /// scalar integer is dropped.
    pub(super) fn semantic_facts(&self, facts: &[crate::types::header::RangeFact], result: bool) -> Option<String> {
        // facts about one parameter are one range: `n > 0 && n <= 100` is two comparisons
        let mut merged: Vec<crate::types::header::RangeFact> = Vec::new();
        for fact in facts {
            match merged.iter_mut().find(|m| m.index == fact.index) {
                Some(m) => {
                    m.lo = m.lo.into_iter().chain(fact.lo).max();
                    m.hi = m.hi.into_iter().chain(fact.hi).min();
                    m.nonzero |= fact.nonzero;
                }
                None => merged.push(*fact),
            }
        }
        let mut out: Vec<String> = Vec::new();
        for fact in &merged {
            let (raw, upto) = if result {
                (self.h.result?, self.h.params.len())
            } else {
                (self.h.params.get(fact.index)?.ty, fact.index)
            };
            let Ok(ty) = self.solve(raw, upto) else { continue };
            let Some((bits, signed)) = self.scalar_int_info(ty) else { continue };
            let bits = bits.min(127);
            let (min, max) = if signed { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits) - 1) };
            let (lo, hi) = if fact.nonzero && fact.lo.is_none() && fact.hi.is_none() {
                (1, -1)
            } else {
                (fact.lo.unwrap_or(min).max(min), fact.hi.unwrap_or(max).min(max))
            };
            out.push(format!("{lo}..{hi}:{}", fact.index));
        }
        (!out.is_empty()).then(|| out.join(","))
    }

    pub(super) fn result_res_attrs(
        &self,
        params: &[Option<Ty>],
        result: Option<Ty>,
    ) -> Option<dark_lang_dil::builder::prelude::Attr> {
        use crate::types::header::Mode;
        use dark_lang_dil::builder::prelude::Attr;
        let ir_ty = result?;
        let (_, _, result_sources) = self.resolved_region_plan(params);
        let holds_list: Vec<Attr> = result_sources
            .iter()
            .map(|src| Attr::Str(format!("r{src}")))
            .collect();
        if self.returns_ptr() {
            let mut attrs: Vec<(&str, Attr)> = vec![(
                if self.inst_result_mode() == Mode::Inout { "mut" } else { "borrow" },
                Attr::Unit,
            )];
            if !holds_list.is_empty() {
                attrs.push(("holds", Attr::List(holds_list)));
            }
            attrs.push(("nonnull", Attr::Unit));
            attrs.push(("noundef", Attr::Unit));
            if let Some(res_raw) = self.h.result
                && let Ok(rty) = self.solve(res_raw, self.h.params.len())
                && let Ok(layout) = self.sizer_self().type_layout(rty)
            {
                let i64_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(64)));
                if layout.size > 0 {
                    attrs.push(("dereferenceable", Attr::int_of(i64_ty, layout.size as i128)));
                }
                if layout.align > 1 && layout.align.is_power_of_two() {
                    attrs.push(("align", Attr::int_of(i64_ty, layout.align as i128)));
                }
            }
            return Some(Attr::List(vec![Attr::dict(attrs)]));
        }
        let mut attrs: Vec<(&str, Attr)> = Vec::new();
        if !holds_list.is_empty()
            && Self::ir_ty_ownable_or_holds(self.s.vm.context(), ir_ty.ir(), 0)
        {
            match self.inst_result_mode() {
                Mode::In => attrs.push(("borrow", Attr::Unit)),
                Mode::Inout => attrs.push(("mut", Attr::Unit)),
                // Plain `-> Slice(T)` / `-> str` carries `holds = [...]` for region & `nocapture` tracking
                // without marking raw/mutable slice constructors (`asBytes`, `fromRaw`) read-only.
                Mode::Default | Mode::Out | Mode::Move => {}
            }
            attrs.push(("holds", Attr::List(holds_list)));
        }
        if let Some(res_raw) = self.h.result
            && let Ok(rty) = self.solve(res_raw, self.h.params.len())
        {
            let sizer = self.sizer_self();
            let hints = sizer.scalar_hints(rty, ir_ty.ir());
            if let Some((lo_u, hi_u, bits)) = hints.range {
                let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
                let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
                attrs.push(("lo", Attr::int_of(ir_ty, lo)));
                attrs.push(("hi", Attr::int_of(ir_ty, hi)));
            }
            if hints.nonnull {
                attrs.push(("nonnull", Attr::Unit));
            }
            if hints.noundef {
                attrs.push(("noundef", Attr::Unit));
            }
        }
        (!attrs.is_empty()).then_some(Attr::List(vec![Attr::dict(attrs)]))
    }

    /// Parameter `i`'s type: a binder's, a dependent type folded with the parameters before it, or as written.
    /// For `cc = .c` functions (`@import(..., cc = .c)` / `@export(..., cc = .c)`), `Type::Fn` parameters
    /// use an 8-byte thin C function pointer (`!llvm.ptr`) rather than a 16-byte `{ fn_ptr, env_ptr }` pair.
    pub(super) fn param_type(&self, lw: &mut Lowerer, i: usize) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        let ty = self.solve(self.h.params[i].ty, i)?;
        if Self::uses_c_abi(self.h) && matches!(self.s.types.get(ty), Type::Fn { .. }) {
            let ctx = self.s.vm.context();
            return Ok(Some(Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Ptr))));
        }
        self.ir(lw, at, ty)
    }

    /// A signature type in this instance: `Dependent` ones folded with the parameters (the first `upto` of them) bound.
    pub(super) fn solve(&self, ty: TypeId, upto: usize) -> Result<TypeId, String> {
        let Type::Dependent { owner, node } = *self.s.types.get(ty) else {
            let c = self.concrete(ty);
            if let Type::Nominal { entity, args } = self.s.types.get(c).clone()
                && args.iter().any(|a| matches!(a, CtValue::Type(at) if self.s.types.is_open(*at)))
            {
                let mut new_args = Vec::with_capacity(args.len());
                for a in args.iter() {
                    match a {
                        CtValue::Type(at) if self.s.types.is_open(*at) => {
                            new_args.push(CtValue::Type(self.solve(*at, upto)?));
                        }
                        other => new_args.push(other.clone()),
                    }
                }
                return Ok(self.s.types.intern(Type::Nominal { entity, args: new_args.into_boxed_slice() }));
            }
            return Ok(c);
        };
        let mut env = Env::new(self.s.entities.get(owner).file);
        if let Some(ext) = self.ext
            && let Some(Header::Extension { target, binders, .. }) = self.s.entities.header(ext)
        {
            let folder = Folder::new(self.s, self.stages);
            crate::types::header::extension_env(&folder, &mut env, ext, *target, binders);
            for (i, &b) in binders.iter().enumerate() {
                if let Some(v) = self.inst.ext.get(i) {
                    env.bind(b, v.clone());
                }
            }
            env.bind(self.s.common.self_type, CtValue::Type(self.concrete(*target)));
            crate::types::header::bind_trait_params(&folder, &mut env, ext);
        }
        for (k, &b) in self.h.nested_binders.iter().enumerate() {
            let idx = crate::types::header::NESTED_BINDERS + k as u16;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(bi, _)| bi == idx) {
                env.bind(b, v.clone());
            } else if let Some(Some(t)) = self.inst.binders.get(idx as usize) {
                env.bind(b, CtValue::Type(*t));
            }
        }
        let access_ty = self.s.well_known.access_ty.map(|e| self.s.types.intern(Type::Nominal { entity: e, args: Box::new([]) }));
        for (k, &mname) in self.h.mode_binders.iter().enumerate() {
            if mname == self.s.common.wildcard {
                continue;
            }
            let idx = crate::types::header::MODE_BINDERS + k as u16;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(bi, _)| bi == idx) {
                if let Some(aty) = access_ty {
                    env.bind_typed(mname, v.clone(), aty);
                } else {
                    env.bind(mname, v.clone());
                }
            }
        }
        Folder::new(self.s, self.stages).bind_choices(
            &mut env,
            self.s.entities.get(self.me).file,
            self.h,
            |i| self.inst.const_binders.iter().find(|&&(at, _)| at == i).map(|(_, v)| v.clone()),
            None,
        );
        for (i, p) in self.h.params.iter().enumerate().take(upto.max(self.h.params.len())) {
            let pt = match self.s.types.get(p.ty) {
                Type::Dependent { .. } if i >= upto => continue,
                Type::Dependent { .. } => self.solve(p.ty, i)?,
                _ => self.concrete(p.ty),
            };
            if self.passed_at_run(i, p.kind) {
                env.bind(p.name, CtValue::Typed(pt));
            } else if let Some(Some(t)) = self.inst.binders.get(i) {
                env.bind(p.name, CtValue::Type(*t));
            } else if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == i as u16) {
                env.bind_typed(p.name, v.clone(), pt);
            }
            if let Some(crate::types::header::Variadic::Inferred { count_name: Some(count_name), count_binder, .. }) = p.variadic
                && let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == count_binder)
            {
                env.bind(count_name, v.clone());
            }
            if let Some(b) = p.binder {
                let bound_ty = p.variadic.map_or(pt, |v| self.concrete(v.elem()));
                env.bind(b, CtValue::Type(bound_ty));
            }
        }
        let mut folder = Folder::new(self.s, self.stages);
        folder.call_site_file = self.call_site_file();
        folder.ty(&env, node).map_err(|_| {
            let at = self.tree.child(self.s.entities.get(self.me).node, 3);
            self.not_yet(at, "a signature type its instance can't fold")
        })
    }

    /// The result's IR type (none for `()`). Returns `!llvm.ptr` for `-> inout T` and large/`@pinned` `-> in T`.
    pub(super) fn result_type(&self, lw: &mut Lowerer) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        let res_opt = self.h.result.or_else(|| {
            if self.h.result_bound.is_some() {
                self.s.opaque_returns.get(&self.me).map(|r| *r)
            } else {
                None
            }
        });
        match res_opt {
            Some(r) => {
                let ty = self.solve(r, self.h.params.len())?;
                let ir = self.ir(lw, at, ty)?;
                if ir.is_some()
                    && result_mode_by_ptr_with_mode(
                        self.s,
                        self.stages,
                        self.h,
                        self.inst_result_mode(),
                        ty,
                        self.comptime_vm,
                    )
                {
                    let ctx = self.s.vm.context();
                    return Ok(Some(Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Ptr))));
                }
                Ok(ir)
            }
            None => Ok(None),
        }
    }

    /// The record `ty` is (a struct, maybe an instance), with its declaration and arguments.
    pub(super) fn record(&self, ty: TypeId) -> Option<(EntityId, &'a RecordHeader, &'a [CtValue])> {
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } => match self.s.entities.header(*entity) {
                Some(Header::Record(h)) if self.s.entities.get(*entity).kind == EntityKind::Struct => {
                    Some((*entity, h, args))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether the struct `h` is `transparent`: its value is its one field's.
    #[inline]
    pub(super) fn transparent(&self, h: &RecordHeader) -> bool {
        h.repr.contains(&self.s.common.transparent)
    }

    /// A type written in the body, folded in this instance (`Base(a.Type)` with `a` the instance's).
    pub(super) fn fold_type(&self, n: NodeId) -> Result<TypeId, String> {
        self.fold_type_in(self.file, n)
    }

    pub(super) fn fold_type_in(&self, file: FileId, n: NodeId) -> Result<TypeId, String> {
        let env = self.fold_env_in(file);
        let mut folder = Folder::new(self.s, self.stages);
        folder.ty(&env, n).map_err(|_| {
            let span = self.s.sources.tree(file).span(n);
            let expr = crate::report::source_text(self.s.sources.lexed(file), span.start_index(), span.end_index());
            self.not_yet_in(file, n, &format!("type `{expr}` its instance can't fold"))
        })
    }

    /// A value written in the body that this instance knows at compile time (`intSpec(a.Type).bits`).
    pub(super) fn fold_value(&self, n: NodeId) -> Result<CtValue, String> {
        self.fold_value_in(self.file, n)
    }

    pub(super) fn fold_value_in(&self, file: FileId, n: NodeId) -> Result<CtValue, String> {
        let env = self.fold_env_in(file);
        let mut folder = Folder::new(self.s, self.stages);
        folder.fold(&env, n).map_err(|_| {
            let span = self.s.sources.tree(file).span(n);
            let expr = crate::report::source_text(self.s.sources.lexed(file), span.start_index(), span.end_index());
            self.not_yet_in(file, n, &format!("compile-time value `{expr}` its instance can't fold"))
        })
    }

    /// Like [`Self::fold_value`], recording any unreached stage dependency in `lw.need` so lowering retries once ready.
    pub(super) fn fold_value_or_wait(&self, lw: &mut Lowerer, n: NodeId) -> Result<CtValue, String> {
        self.fold_value_expected_or_wait_in(lw, self.file, n, None)
    }

    pub(super) fn fold_value_or_wait_in(&self, lw: &mut Lowerer, file: FileId, n: NodeId) -> Result<CtValue, String> {
        self.fold_value_expected_or_wait_in(lw, file, n, None)
    }

    /// Like [`Self::fold_value_or_wait`], passing an optional expected type (e.g. for implicit enum arguments `.a`, `.b(x)`).
    pub(super) fn fold_value_expected_or_wait(
        &self,
        lw: &mut Lowerer,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, String> {
        self.fold_value_expected_or_wait_in(lw, self.file, n, expected)
    }

    pub(super) fn fold_value_expected_or_wait_in(
        &self,
        lw: &mut Lowerer,
        file: FileId,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, String> {
        let env = self.fold_env_in(file);
        let mut folder = Folder::new(self.s, self.stages);
        match folder.fold_expected_or_vm(&env, n, expected) {
            Ok(v) => Ok(v),
            Err(crate::comptime::fold::Stop::Wait(key)) => {
                if !lw.need.contains(&key) {
                    lw.need.push(key);
                }
                Err(format!("waits on {key:?}"))
            }
            Err(_) => {
                let in_core = self.s.workspace.core == Some(self.s.sources.get(file).package);
                if !in_core
                    && file == self.file
                    && !folder.problems.is_empty()
                    && folder
                        .problems
                        .iter()
                        .all(|p| matches!(p.problem, crate::comptime::fold::Problem::NeedsVm))
                {
                    let of = crate::units::entity::InstanceOf {
                        f: self.inst.f,
                        binders: self.inst.binders.clone(),
                        const_binders: self.inst.const_binders.clone(),
                        ext: self.inst.ext.clone(),
                        run: None,
                    };
                    let cid = self.s.entities.get_or_create_run_instance(self.stages, &of, n);
                    self.s.entities.mark_implicit_comptime(cid);
                    match self.stages.check_stage(
                        crate::units::UnitId::Entity(cid),
                        crate::units::EntityStage::Runnable,
                    ) {
                        Err(Some(key)) => {
                            if !lw.need.contains(&key) {
                                lw.need.push(key);
                            }
                            return Err(format!("waits on {key:?}"));
                        }
                        Ok(()) => {
                            if let Some(v) = self.s.comptime.get(&cid) {
                                return Ok(v.clone());
                            }
                        }
                        Err(None) => {}
                    }
                }
                Err(self.not_yet_in(file, n, "a compile-time value its instance can't fold"))
            }
        }
    }

    /// Whether the subject of the trait question `n` satisfies it, in this instance.
    pub(super) fn trait_holds_or_wait(&self, lw: &mut Lowerer, file: FileId, n: NodeId) -> Result<CtValue, String> {
        let env = self.fold_env_in(file);
        let mut folder = Folder::new(self.s, self.stages);
        match folder.trait_holds(&env, n) {
            Ok(v) => Ok(v),
            Err(crate::comptime::fold::Stop::Wait(key)) => {
                if !lw.need.contains(&key) {
                    lw.need.push(key);
                }
                Err(format!("waits on {key:?}"))
            }
            Err(_) => Err(self.not_yet_in(file, n, "a trait question its instance can't answer")),
        }
    }

    fn fold_env_in(&self, file: FileId) -> Env {
        let mut env = Env::new(file);
        Folder::new(self.s, self.stages).bind_choices(
            &mut env,
            self.s.entities.get(self.me).file,
            self.h,
            |i| self.inst.const_binders.iter().find(|&&(at, _)| at == i).map(|(_, v)| v.clone()),
            None,
        );
        for (i, p) in self.h.params.iter().enumerate() {
            let is_dep = matches!(self.s.types.get(p.ty), Type::Dependent { .. })
                || p.variadic.is_some_and(|v| matches!(self.s.types.get(v.elem()), Type::Dependent { .. }));
            let pt = if is_dep { p.ty } else { self.solve(p.ty, i).unwrap_or(p.ty) };
            match p.kind {
                ParamKind::Run | ParamKind::Pack => env.bind(p.name, CtValue::Typed(pt)),
                _ => {
                    if let Some(Some(t)) = self.inst.binders.get(i) {
                        env.bind(p.name, CtValue::Type(*t));
                    } else if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == i as u16) {
                        env.bind_typed(p.name, v.clone(), pt);
                    }
                }
            }
            if let Some(b) = p.binder {
                let bound_ty = p.variadic.map_or(pt, |v| self.concrete(v.elem()));
                env.bind(b, CtValue::Type(bound_ty));
            }
            if let Some(crate::types::header::Variadic::Inferred { count_name: Some(count_name), count_binder, .. }) = p.variadic
                && let Some((_, v)) = self.inst.const_binders.iter().find(|&&(idx, _)| idx == count_binder)
            {
                env.bind(count_name, v.clone());
            }
        }
        if let Some(ext) = self.ext
            && let Some(Header::Extension { target, binders, .. }) = self.s.entities.header(ext)
        {
            let self_ty = crate::types::traits::concrete_ext_target(self.s, self.stages, ext, *target, binders, &self.inst.ext)
                .unwrap_or_else(|| self.concrete(*target));
            env.bind(self.s.common.self_type, CtValue::Type(self_ty));
            for (i, &bname) in binders.iter().enumerate() {
                if let Some(v) = self.inst.ext.get(i) {
                    env.bind(bname, v.clone());
                }
            }
        }
        for (k, &b) in self.h.nested_binders.iter().enumerate() {
            let idx = crate::types::header::NESTED_BINDERS + k as u16;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(bi, _)| bi == idx) {
                env.bind(b, v.clone());
            } else if let Some(Some(t)) = self.inst.binders.get(idx as usize) {
                env.bind(b, CtValue::Type(*t));
            }
        }
        let access_ty = self.s.well_known.access_ty.map(|e| self.s.types.intern(Type::Nominal { entity: e, args: Box::new([]) }));
        for (k, &mname) in self.h.mode_binders.iter().enumerate() {
            if mname == self.s.common.wildcard {
                continue;
            }
            let idx = crate::types::header::MODE_BINDERS + k as u16;
            if let Some((_, v)) = self.inst.const_binders.iter().find(|&&(bi, _)| bi == idx) {
                if let Some(aty) = access_ty {
                    env.bind_typed(mname, v.clone(), aty);
                } else {
                    env.bind(mname, v.clone());
                }
            }
        }
        if file == self.file {
            let type_ty = self.s.types.type_type();
            for loc in &self.core.locals {
                if let Some(name) = loc.name
                    && loc.ty != type_ty
                    && env.get(name).is_none()
                {
                    env.bind(name, CtValue::Typed(self.concrete(loc.ty)));
                }
            }
        }
        for &(cname, cnode, cty) in &self.core.local_consts {
            let concrete_ty = self.concrete(cty);
            let mut folder = Folder::new(self.s, self.stages);
            folder.call_site_file = self.call_site_file();
            let expected = (concrete_ty != self.s.types.type_type()).then_some(concrete_ty);
            if let Ok(v) = folder.fold_expected(&env, cnode, expected) {
                if concrete_ty == self.s.types.type_type() {
                    env.bind(cname, v);
                } else {
                    env.bind_typed(cname, v, concrete_ty);
                }
            }
        }
        env
    }
}

/// Free helper: whether a concrete value of type `ty` uses pass-by-`!llvm.ptr` ABI for `in` / `move` / `-> in`.
pub(crate) fn type_pass_by_ptr_with(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    ty: TypeId,
    comptime_vm: bool,
) -> bool {
    // Scalars, SIMD vectors, raw pointers, function pointers, and zero-sized primitives always pass in SSA registers
    // (and can never be `~Move`/pinned).
    if matches!(
        s.types.get(ty),
        Type::Int { .. }
            | Type::Float { .. }
            | Type::Index { .. }
            | Type::Within { .. }
            | Type::Mask { .. }
            | Type::Ptr { .. }
            | Type::MemRef { .. }
            | Type::Fn { .. }
            | Type::SomeFn { .. }
            | Type::Unit
            | Type::Never
            | Type::Type
            | Type::Error
            | Type::Param { .. }
            | Type::Dependent { .. }
    ) {
        return false;
    }
    if crate::types::header::is_pinned(s, ty) {
        return true;
    }
    // Opaque comptime handles (`Diag`, `Code`, `TokenStream`, `Token`, `Span`, `Loc`, `Schema`, `CtVal`) are 8-byte `i64`s in VM mode.
    if comptime_vm && crate::types::layout::is_ct_handle_type(s, ty) {
        return false;
    }
    // `Slice(T)`, `str`, and any `@repr(transparent)` wrapper around `memref<?xT>` pass directly as
    // SSA `memref<?xT>` so DIL's `mem_opt`/`licm`/`sroa` see the memref in function signatures
    // without `!llvm.ptr` indirection or 40-byte stack spills.
    let sizer = if comptime_vm {
        crate::types::layout::Sizer::eager_comptime(s, stages)
    } else {
        crate::types::layout::Sizer::eager(s, stages)
    };
    let Ok(ir) = sizer.ir(ty) else {
        return false;
    };
    let ctx = s.vm.context();
    if matches!(
        ctx.get_type(ir.base()),
        Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
    ) {
        return false;
    }
    dark_lang_dil::parser::ir::layout::layout_for(s.rules, ctx, ir)
        .is_some_and(|l| l.size > FnCx::BY_PTR_THRESHOLD)
}

/// True when `ty` is a non-pinned, non-C-repr all-compile-time zero-sized struct erased at runtime.
pub(crate) fn is_erased_zst(s: &crate::session::Session, ty: TypeId) -> bool {
    let Type::Nominal { entity, .. } = s.types.get(ty) else {
        return false;
    };
    if crate::types::header::is_pinned(s, ty) {
        return false;
    }
    // an enum of at most one variant that holds nothing and has no tag written has nothing to store, like a struct of
    // no fields: building one gives no value, so no parameter or local waits for one
    if let Some(Header::Enum(h)) = s.entities.header(*entity) {
        return h.variants.len() <= 1
            && h.tag.is_none()
            && h.repr.is_empty()
            && h.variants.iter().all(|v| v.payload.is_empty() && !v.explicit);
    }
    if s.entities.get(*entity).kind != EntityKind::Struct {
        return false;
    }
    matches!(
        s.entities.header(*entity),
        Some(Header::Record(h))
            if h.variant.is_none()
                && h.repr.is_empty()
                && h.splices.is_empty()
                && h.fields.iter().all(|f| f.compile_time)
    )
}

/// Free helper: whether a parameter with `mode` and concrete type `ty` on function `h` passes by `!llvm.ptr`.
pub(crate) fn param_mode_by_ptr(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    h: &crate::types::header::FnHeader,
    mode: crate::types::header::Mode,
    ty: TypeId,
    comptime_vm: bool,
) -> bool {
    use crate::types::header::Mode;
    match mode {
        Mode::Inout | Mode::Out => true,
        Mode::Default | Mode::In => {
            if FnCx::uses_c_abi(h) {
                crate::types::header::is_pinned(s, ty)
            } else {
                type_pass_by_ptr_with(s, stages, ty, comptime_vm)
            }
        }
        Mode::Move => !FnCx::uses_c_abi(h) && type_pass_by_ptr_with(s, stages, ty, comptime_vm),
    }
}

/// Free helper: whether function `h` with concrete return type `ty` returns a borrowed `!llvm.ptr` projection.
pub(crate) fn result_mode_by_ptr(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    h: &crate::types::header::FnHeader,
    ty: TypeId,
    comptime_vm: bool,
) -> bool {
    result_mode_by_ptr_with_mode(s, stages, h, h.result_mode, ty, comptime_vm)
}

/// Free helper: like [`result_mode_by_ptr`], using an explicit resolved `result_mode` (for `$m`-polymorphic callees).
pub(crate) fn result_mode_by_ptr_with_mode(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    h: &crate::types::header::FnHeader,
    result_mode: crate::types::header::Mode,
    ty: TypeId,
    comptime_vm: bool,
) -> bool {
    use crate::types::header::Mode;
    if FnCx::uses_c_abi(h) {
        return false;
    }
    match result_mode {
        Mode::Inout => true,
        Mode::In => type_pass_by_ptr_with(s, stages, ty, comptime_vm),
        _ => false,
    }
}

/// The IR's float kind of a float format.
pub(super) fn float_kind(format: crate::types::ty::FloatFormat) -> dark_lang_dil::parser::ir::types::FloatKind {
    use crate::types::ty::FloatFormat as F;
    use dark_lang_dil::parser::ir::types::FloatKind as K;
    match format {
        F::F16 => K::F16,
        F::BF16 => K::BF16,
        F::F32 => K::F32,
        F::F64 => K::F64,
        F::F128 => K::F128,
    }
}
