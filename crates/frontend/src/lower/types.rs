//! Type concretization, dependent signature solving, and cached DIL type lowering for [`FnCx`].

use dark_lang_common::index::Index;
use dark_lang_dil::builder::prelude::Ty;
use smallvec::SmallVec;

use super::{FnCx, Lowerer};
use crate::comptime::fold::{Env, Folder};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::{Header, ParamKind, RecordHeader};
use crate::types::layout::Sizer;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> FnCx<'a> {
    /// `ty` in this instance: its binders and its extension's put in.
    #[inline]
    pub(super) fn concrete(&self, ty: TypeId) -> TypeId {
        if (self.inst.binders.is_empty() && self.inst.const_binders.is_empty() && self.inst.ext.is_empty())
            || !self.s.types.has_param(ty)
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
        match self.ext {
            Some(ext) if !self.inst.ext.is_empty() => crate::types::subst::subst(self.s, t, ext, &self.inst.ext),
            _ => t,
        }
    }

    /// The IR type of `ty` in this instance; none for `()` and `never` (no value). Cached in `lw.ir_types`.
    pub(super) fn ir(&self, lw: &mut Lowerer, n: NodeId, ty: TypeId) -> Result<Option<Ty>, String> {
        let ty = match self.s.types.get(ty) {
            Type::Dependent { owner, .. } if *owner == self.me => self.solve(ty, self.h.params.len())?,
            _ => self.concrete(ty),
        };
        if let Some(&cached) = lw.ir_types.get(&ty) {
            return Ok(cached);
        }
        match self.s.types.get(ty) {
            Type::Unit | Type::Never => {
                lw.ir_types.insert(ty, None);
                return Ok(None);
            }
            Type::Nominal { entity, .. }
                if self.s.entities.get(*entity).kind == EntityKind::Struct
                    && !crate::types::header::is_pinned(self.s, ty) =>
            {
                if let Some(Header::Record(h)) = self.s.entities.header(*entity)
                    && h.repr.is_empty()
                    && h.fields.iter().all(|f| f.compile_time)
                {
                    lw.ir_types.insert(ty, None);
                    return Ok(None);
                }
            }
            Type::Deferred | Type::Param { .. } | Type::Dependent { .. } => {
                return Err(self.not_yet(n, "a generic body that needs its instance checked"));
            }
            _ => {}
        }
        let sizer = Sizer::eager(self.s, self.stages);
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
                Type::Deferred | Type::Param { .. } | Type::Dependent { .. } => {}
                _ => match Sizer::eager(self.s, self.stages).ir(ty) {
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
        drop(check_ty);
        for node in &self.core.nodes {
            if let crate::desugar::core::Kind::Call { f, .. } = &node.kind
                && crate::comptime::target::is_target_binding(self.s, *f)
            {
                crate::comptime::target::prewarm_target_binding(self.s, self.stages, *f, &mut lw.need);
            }
        }
    }

    /// Whether parameter `i` is a `Pinned` value passed by `!llvm.ptr` (guaranteed pass-by-pointer regardless of size).
    pub(super) fn pinned_param(&self, i: u16) -> bool {
        let Some(p) = self.h.params.get(i as usize) else { return false };
        if !matches!(p.kind, ParamKind::Run | ParamKind::Pack)
            || !matches!(
                p.mode,
                crate::types::header::Mode::Default
                    | crate::types::header::Mode::In
                    | crate::types::header::Mode::Inout
            )
        {
            return false;
        }
        self.solve(p.ty, i as usize)
            .is_ok_and(|ty| crate::types::header::is_pinned(self.s, ty))
    }

    /// Each parameter's IR type; none for a compile-time one (`$U: type`), which the instance holds instead, and for `()`.
    pub(super) fn param_types(&self, lw: &mut Lowerer) -> Result<Vec<Option<Ty>>, String> {
        let mut out = Vec::with_capacity(self.h.params.len());
        for (i, p) in self.h.params.iter().enumerate() {
            if !matches!(p.kind, ParamKind::Run | ParamKind::Pack) {
                out.push(None);
                continue;
            }
            // none for `()`: no run-time value, so no IR parameter (its argument has none either)
            let t = self.param_type(lw, i)?;
            // `Pinned` (`in`/`inout`) always passes by `!llvm.ptr`; non-pinned `inout` passes by `memref<T>`.
            let t = match t {
                Some(_) if self.pinned_param(i as u16) => {
                    let ctx = self.s.vm.context();
                    Some(Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Ptr)))
                }
                Some(t) if p.mode == crate::types::header::Mode::Inout => {
                    let ctx = self.s.vm.context();
                    Some(Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Memref {
                        elem: t.ir(),
                        dims: Default::default(),
                        attrs: dark_lang_dil::parser::ir::ids::AttrId::INVALID,
                    })))
                }
                t => t,
            };
            out.push(t);
        }
        Ok(out)
    }

    /// Parameter `i`'s type: a binder's, a dependent type folded with the parameters before it, or as written.
    pub(super) fn param_type(&self, lw: &mut Lowerer, i: usize) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        let ty = self.solve(self.h.params[i].ty, i)?;
        self.ir(lw, at, ty)
    }

    /// A signature type in this instance: `Dependent` ones folded with the parameters (the first `upto` of them) bound.
    pub(super) fn solve(&self, ty: TypeId, upto: usize) -> Result<TypeId, String> {
        let Type::Dependent { owner, node } = *self.s.types.get(ty) else {
            return Ok(self.concrete(ty));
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
        }
        for (i, p) in self.h.params.iter().enumerate().take(upto.max(self.h.params.len())) {
            let pt = match self.s.types.get(p.ty) {
                Type::Dependent { .. } if i >= upto => continue,
                Type::Dependent { .. } => self.solve(p.ty, i)?,
                _ => self.concrete(p.ty),
            };
            if matches!(p.kind, ParamKind::Run | ParamKind::Pack) {
                env.bind(p.name, CtValue::Typed(pt));
            } else if let Some(Some(t)) = self.inst.binders.get(i) {
                env.bind(p.name, CtValue::Type(*t));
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
        folder.ty(&env, node).map_err(|_| {
            let at = self.tree.child(self.s.entities.get(self.me).node, 3);
            self.not_yet(at, "a signature type its instance can't fold")
        })
    }

    /// The result's IR type (none for `()`).
    pub(super) fn result_type(&self, lw: &mut Lowerer) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        match self.h.result {
            Some(r) => {
                let ty = self.solve(r, self.h.params.len())?;
                self.ir(lw, at, ty)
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
        let env = self.fold_env();
        let mut folder = Folder::new(self.s, self.stages);
        folder.ty(&env, n).map_err(|_| self.not_yet(n, "a type its instance can't fold"))
    }

    /// A value written in the body that this instance knows at compile time (`intSpec(a.Type).bits`).
    pub(super) fn fold_value(&self, n: NodeId) -> Result<CtValue, String> {
        let env = self.fold_env();
        let mut folder = Folder::new(self.s, self.stages);
        folder.fold(&env, n).map_err(|_| self.not_yet(n, "a compile-time value its instance can't fold"))
    }

    /// What a folded expression of the body sees: the parameters (types, the instance's binders), the extension's.
    fn fold_env(&self) -> Env {
        let mut env = Env::new(self.file);
        for (i, p) in self.h.params.iter().enumerate() {
            let pt = self.solve(p.ty, i).unwrap_or(p.ty);
            match p.kind {
                ParamKind::Run | ParamKind::Pack => env.bind(p.name, CtValue::Typed(pt)),
                _ => {
                    if let Some(Some(t)) = self.inst.binders.get(i) {
                        env.bind(p.name, CtValue::Type(*t));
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
            env.bind(self.s.common.self_type, CtValue::Type(self.concrete(*target)));
            for (i, &bname) in binders.iter().enumerate() {
                if let Some(v) = self.inst.ext.get(i) {
                    env.bind(bname, v.clone());
                }
            }
        }
        env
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
