//! Extensible dynamic dispatch checking (`Dyn`, `Witness`, `FromDyn`, `FromDynOwned`, `DynDispatch`, section 20).

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::{DynInfo, NodeState, Resolution};
use super::{Checker, Problem, Val, Visit};
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::{CtKeyPath, CtValue};
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Mode;
use crate::types::traits::{ObjectSafetyError, VTableLayout, dyn_container_info, is_trait, vtable_layout};
use crate::types::ty::Type;

impl<'a> Checker<'a> {
    /// Extracts `(T, Tr)` if `ty` is `Witness(T, Tr)`.
    pub(super) fn witness_parts(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        let w = self.s.well_known.witness?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == w => match &args[..] {
                [CtValue::Type(t), CtValue::Type(tr)] => Some((*t, *tr)),
                _ => None,
            },
            _ => None,
        }
    }

    /// `Ptr(u8)` (or raw `Type::Ptr { pointee: u8 }` if `Ptr` isn't bound).
    fn ptr_u8_ty(&self) -> TypeId {
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
        match self.s.well_known.ptr {
            Some(e) => self.s.types.intern(Type::Nominal {
                entity: e,
                args: Box::new([CtValue::Type(u8_ty)]),
            }),
            None => self.s.types.intern(Type::Ptr { pointee: u8_ty }),
        }
    }

    /// Replaces the receiver parameter (param 0) of a trait method signature with `Ptr(u8)`.
    fn erase_method_sig(&self, sig: TypeId) -> TypeId {
        let ptr_u8 = self.ptr_u8_ty();
        match self.s.types.get(sig) {
            Type::Fn { params, result, moves, thin, contextless, once } => {
                let mut erased = Vec::with_capacity(params.len().max(1));
                erased.push(ptr_u8);
                if params.len() > 1 {
                    erased.extend_from_slice(&params[1..]);
                }
                self.s.types.intern(Type::Fn { params: erased.into_boxed_slice(), result: *result, moves: *moves, thin: *thin, contextless: *contextless, once: *once })
            }
            _ => sig,
        }
    }

    /// Computes [`VTableLayout`] for `tr`, reporting an object-safety error at `at` if not object-safe.
    fn require_vtable_layout(&mut self, at: NodeId, tr: EntityId) -> Result<VTableLayout, Visit> {
        let res = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            vtable_layout(&mut folder, tr)
        };
        match res {
            Ok(Ok(layout)) => Ok(layout),
            Ok(Err(err)) => {
                let tr_name = self
                    .s
                    .entities
                    .get(tr)
                    .name
                    .map(|id| self.s.stores.identifiers().get(id).to_string())
                    .unwrap_or_else(|| "Trait".into());
                let ids = self.s.stores.identifiers();
                let help = match err {
                    ObjectSafetyError::Incomplete => format!(
                        "`{tr_name}` is not object-safe because its trait body inspects a concrete type (e.g. loops over fields)"
                    ),
                    ObjectSafetyError::StaticMethod(m) => format!(
                        "`{tr_name}` is not object-safe because `{}` has no `self` receiver",
                        ids.get(m)
                    ),
                    ObjectSafetyError::GenericMethod(m) => format!(
                        "`{tr_name}` is not object-safe because `{}` has generic `$` parameters",
                        ids.get(m)
                    ),
                    ObjectSafetyError::SelfInSignature(m) => format!(
                        "`{tr_name}` is not object-safe because `{}` uses `Self` in a parameter or return type",
                        ids.get(m)
                    ),
                };
                self.problem(at, Problem::NotAValue(tr_name).help(help))
            }
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Err(Visit::Error),
        }
    }

    /// Cached lookup of [`DynContainerInfo`] for `ty` in the current file.
    pub(super) fn dyn_container_info_cached(
        &mut self,
        ty: TypeId,
    ) -> Result<Option<crate::types::traits::DynContainerInfo>, Visit> {
        let wk = &self.s.well_known;
        if wk.dyn_from_borrowed.is_none() && wk.dyn_from_owned.is_none() && wk.dyn_dispatch.is_none() {
            return Ok(None);
        }
        if !matches!(self.s.types.get(ty), Type::Nominal { .. }) || self.is_open(ty) {
            return Ok(None);
        }
        let key = (self.walk.file, ty);
        if let Some(cached) = self.caches.dyn_containers.get(&key) {
            return Ok(cached.clone());
        }
        match dyn_container_info(self.s, self.stages, self.walk.file, ty) {
            Ok(info) => {
                self.caches.dyn_containers.insert(key, info.clone());
                Ok(info)
            }
            Err(k) => Err(Visit::Wait(k)),
        }
    }

    /// Fast candidate check for overload resolution: can concrete type `concrete` coerce to `expected`
    /// (where `expected` conforms to `FromDyn(Tr)` or `FromDynOwned(Tr)`)?
    pub(super) fn dyn_coerces_candidate(&self, concrete: TypeId, expected: TypeId) -> bool {
        if concrete == expected || self.is_open(expected) || self.is_open(concrete) {
            return false;
        }
        if self.s.well_known.dyn_from_borrowed.is_none() && self.s.well_known.dyn_from_owned.is_none() {
            return false;
        }
        if !matches!(self.s.types.get(expected), Type::Nominal { .. }) {
            return false;
        }
        if let Some(cached) = self.caches.dyn_containers.get(&(self.walk.file, expected)) {
            return matches!(cached, Some(info) if info.from_borrowed.is_some() || info.from_owned.is_some());
        }
        matches!(
            dyn_container_info(self.s, self.stages, self.walk.file, expected),
            Ok(Some(info)) if info.from_borrowed.is_some() || info.from_owned.is_some()
        )
    }

    /// Attempts to coerce `concrete` at CST node `n` into `expected` via `FromDyn(Tr)` / `FromDynOwned(Tr)`.
    /// Follows safe `Deref` chains (e.g. `Box(T) -> T -> Dyn(Tr)`) for borrowed dynamic containers.
    pub(super) fn fit_dyn(&mut self, n: NodeId, concrete: TypeId, expected: TypeId) -> Result<bool, Visit> {
        self.fit_dyn_ex(n, concrete, expected, false, false)
    }

    /// Mutable (`inout`) variant of [`fit_dyn`](Self::fit_dyn): requires `Deref(.inout)` when dereferencing
    /// smart pointers such as `Box(T)` into `inout Dyn(Tr)`.
    pub(super) fn fit_dyn_mut(&mut self, n: NodeId, concrete: TypeId, expected: TypeId) -> Result<bool, Visit> {
        self.fit_dyn_ex(n, concrete, expected, true, false)
    }

    /// Core dynamic coercion check.
    ///
    /// - `mutable`: require mutable deref (`DerefUseMode::Mut`) when walking `Deref` steps.
    /// - `allow_unsafe_ptr`: allow `@unsafe deref` (e.g. `Ptr(T)`) for explicit `.asDyn(...)` calls
    ///   (requiring an `unsafe` block at `n`).
    pub(super) fn fit_dyn_ex(
        &mut self,
        n: NodeId,
        concrete: TypeId,
        expected: TypeId,
        mutable: bool,
        allow_unsafe_ptr: bool,
    ) -> Result<bool, Visit> {
        if concrete == expected || self.is_open(expected) || self.is_open(concrete) {
            return Ok(false);
        }
        let info = match self.dyn_container_info_cached(expected)? {
            Some(i) if i.from_borrowed.is_some() || i.from_owned.is_some() => i,
            _ => return Ok(false),
        };
        // Check object safety of `Tr`
        let _ = self.require_vtable_layout(n, info.trait_entity)?;
        // Covariant trait upcasting: if `expected` is borrowed `Dyn(Super)` and `concrete` is a
        // `DynDispatch(Sub)` container where `Sub` refines `Super` (`B :: trait : A`), upcast via
        // the supertrait vtable pointer slot in `VTable(Sub)`.
        let is_default_borrowed_dyn = info.from_borrowed.is_some()
            && matches!(
                self.s.types.get(expected),
                Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.dyn_ty
            );
        if is_default_borrowed_dyn
            && let Some(src_info) = self.dyn_container_info_cached(concrete)?
            && src_info.dyn_data.is_some()
            && src_info.dyn_vtable.is_some()
            && src_info.trait_entity != info.trait_entity
        {
            let sub_layout = self.require_vtable_layout(n, src_info.trait_entity)?;
            if let Some(vs) = sub_layout.supers.iter().find(|s| s.trait_entity == info.trait_entity) {
                self.side.set_dyn(
                    n,
                    DynInfo::Upcast {
                        sub_trait: src_info.trait_entity,
                        super_trait: info.trait_entity,
                        slot: vs.slot,
                        target_ty: expected,
                    },
                );
                return Ok(true);
            }
        }
        let owned = info.from_borrowed.is_none();
        // Check `concrete` satisfies `Tr` directly.
        if self.satisfies(info.trait_entity, concrete)? == Some(true) {
            self.side.set_dyn(
                n,
                DynInfo::Coerce {
                    concrete,
                    trait_entity: info.trait_entity,
                    target_ty: expected,
                    owned,
                    deref: None,
                },
            );
            return Ok(true);
        }
        // For borrowed dynamic containers (`FromDyn(Tr)`), follow `Deref` chains (e.g. `Box(T) -> T -> Dyn(Tr)`,
        // or `unsafe { p.asDyn(Tr) }` for `Ptr(T) -> T -> Dyn(Tr)`).
        if !owned {
            return self.fit_dyn_via_deref(n, concrete, expected, &info, mutable, allow_unsafe_ptr);
        }
        let found = self.ty_name(concrete);
        let tr_name = self.ty_name(info.trait_ty);
        let exp_name = self.ty_name(expected);
        let help = format!("`{found}` does not satisfy `{tr_name}` required by `{exp_name}`");
        self.problem(n, Problem::Mismatch { expected: exp_name, found }.help(help))
    }

    #[inline(never)]
    fn fit_dyn_via_deref(
        &mut self,
        n: NodeId,
        concrete: TypeId,
        expected: TypeId,
        info: &crate::types::traits::DynContainerInfo,
        mutable: bool,
        allow_unsafe_ptr: bool,
    ) -> Result<bool, Visit> {
        let mut blocked_unsafe_target: Option<TypeId> = None;
        let mut blocked_readonly_deref = false;
        let mut cur = concrete;
        let mut deref_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
        for _ in 0..super::DEREF_STEPS {
            let Some(step) = self.deref_step(cur)? else { break };
            if step.is_unsafe {
                if !allow_unsafe_ptr {
                    blocked_unsafe_target = Some(step.target);
                    break;
                }
                if !self.in_unsafe(n) {
                    return self.needs_unsafe(
                        n,
                        "converting a raw pointer to a dynamic trait object",
                        "dereferencing a raw pointer for `.asDyn(...)` requires an `unsafe` block",
                    );
                }
            }
            if mutable && !step.can_mut {
                blocked_readonly_deref = true;
                break;
            }
            deref_steps.push(step.action(if mutable {
                super::side::DerefUseMode::Mut
            } else {
                super::side::DerefUseMode::Read
            }));
            cur = step.target;
            if self.satisfies(info.trait_entity, cur)? == Some(true) {
                self.side.set_dyn(
                    n,
                    DynInfo::Coerce {
                        concrete: cur,
                        trait_entity: info.trait_entity,
                        target_ty: expected,
                        owned: false,
                        deref: Some(deref_steps.into_boxed_slice()),
                    },
                );
                return Ok(true);
            }
        }
        let found = self.ty_name(concrete);
        let tr_name = self.ty_name(info.trait_ty);
        let exp_name = self.ty_name(expected);
        let help = if let Some(inner_ty) = blocked_unsafe_target
            && self.satisfies(info.trait_entity, inner_ty)? == Some(true)
        {
            format!(
                "`{found}` is a raw pointer and cannot coerce to `{exp_name}` implicitly; use `unsafe {{ ptr.asDyn({tr_name}) }}`"
            )
        } else if blocked_readonly_deref {
            format!(
                "`{found}` only supports read-only `Deref`, not `Deref(.inout)` required for `inout {exp_name}`"
            )
        } else {
            format!("`{found}` does not satisfy `{tr_name}` required by `{exp_name}`")
        };
        self.problem(n, Problem::Mismatch { expected: exp_name, found }.help(help))
    }

    /// True if `n` is a `K::Call` of the form `x.asDyn(...)`.
    pub(super) fn is_as_dyn_call(&self, n: NodeId) -> bool {
        let t = self.tree;
        if t.kind(n) != K::Call {
            return false;
        }
        let callee = t.child(n, 0);
        t.kind(callee) == K::Member
            && t.token(t.child(callee, 1))
                .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.as_dyn)
    }

    /// Resolves the default dynamic container type constructor declared by `@compiler(Dyn.default)` (e.g. `DefaultDynType :: Dyn`).
    fn default_dyn_entity(&mut self, at: NodeId) -> Result<EntityId, Visit> {
        let Some(default_const) = self.s.well_known.default_dyn else {
            return self.problem(at, Problem::NoDefault("Dyn"));
        };
        match self.header(default_const)? {
            crate::types::header::Header::Constant(CtValue::Type(t)) => match *self.s.types.get(*t) {
                Type::Nominal { entity, .. } => Ok(entity),
                _ => self.problem(at, Problem::NoDefault("Dyn")),
            },
            _ => self.problem(at, Problem::NoDefault("Dyn")),
        }
    }

    /// Handles `x.asDyn(Trait)`, `x.asDyn(Container)`, or `x.asDyn()`.
    ///
    /// - Explicit container (`x.asDyn(CustomDyn(Shape))` / `x.asDyn(FastCounter)`): resolves immediately to that container.
    /// - Trait hint (`x.asDyn(Shape)`) or no arg (`x.asDyn()`): stays `Visit::Soft` (`Val::DynCast`), so an expected container
    ///   type (`d: CustomDyn(Shape) = x.asDyn(Shape)`) is inferred from context, and unconstrained `d := x.asDyn(Shape)`
    ///   defaults via `@compiler(Dyn.default)`.
    pub(super) fn as_dyn_call(&mut self, n: NodeId, base_ty: TypeId, arg: Option<NodeId>) -> Visit {
        let Some(arg_node) = arg else {
            return Visit::Soft;
        };
        let arg_ty = match self.fold_type(arg_node) {
            Ok(t) => t,
            Err(v) => return v,
        };
        // Explicit container type (e.g. `r.asDyn(CustomDyn(Shape))` or `r.asDyn(FastCounter)`)
        match self.dyn_container_info_cached(arg_ty) {
            Ok(Some(info)) if info.from_borrowed.is_some() || info.from_owned.is_some() => {
                if base_ty == arg_ty {
                    self.side.set_dyn(n, DynInfo::Identity);
                    return Visit::Done(arg_ty);
                }
                return match self.fit_dyn_ex(n, base_ty, arg_ty, false, true) {
                    Ok(true) => Visit::Done(arg_ty),
                    Ok(false) => Visit::Error,
                    Err(v) => v,
                };
            }
            Err(v) => return v,
            _ => {}
        }
        // Trait hint (e.g. `r.asDyn(Shape)`): check it is a valid object-safe trait, then defer target container to context/default.
        let Type::Nominal { entity: tr_entity, .. } = *self.s.types.get(arg_ty) else {
            return self.report(
                arg_node,
                Problem::Mismatch { expected: "a trait or dynamic container".into(), found: self.ty_name(arg_ty) },
            );
        };
        if !is_trait(self.s.entities.get(tr_entity).kind) {
            return self.report(
                arg_node,
                Problem::Mismatch { expected: "a trait or dynamic container".into(), found: self.ty_name(arg_ty) },
            );
        }
        if let Err(v) = self.require_vtable_layout(n, tr_entity) {
            return v;
        }
        Visit::Soft
    }

    /// Fits a soft `x.asDyn(Trait)` / `x.asDyn()` node against an expected dynamic container type `expected`.
    pub(super) fn fit_dyn_cast(&mut self, n: NodeId, cast: NodeId, expected: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        let base = t.child(t.child(cast, 0), 0);
        let Val::Typed(base_ty) = self.value(base)? else {
            return Err(Visit::Error);
        };
        let info = match self.dyn_container_info_cached(expected)? {
            Some(i) if i.from_borrowed.is_some() || i.from_owned.is_some() => i,
            _ => {
                let exp_name = self.ty_name(expected);
                let help = format!("`{exp_name}` does not implement `FromDyn` or `FromDynOwned`");
                return self.problem(n, Problem::Mismatch { expected: exp_name, found: self.text(cast) }.help(help));
            }
        };
        // If a trait argument was written (`r.asDyn(Shape)`), verify it matches the expected container's trait!
        if let Some(tr_arg) = t.nodes(cast).nth(1) {
            let tr_ty = self.fold_type(tr_arg)?;
            if tr_ty != info.trait_ty {
                let expected_name = self.ty_name(expected);
                let found_tr = self.ty_name(tr_ty);
                let need_tr = self.ty_name(info.trait_ty);
                let help = format!("`{expected_name}` expects trait `{need_tr}`, not `{found_tr}`");
                return self.problem(n, Problem::Mismatch { expected: expected_name, found: found_tr }.help(help));
            }
        }
        if base_ty == expected {
            self.side.set_dyn(cast, DynInfo::Identity);
            self.side.set(cast, NodeState::Done, Some(expected));
            return Ok(());
        }
        self.fit_dyn_ex(cast, base_ty, expected, false, true)?;
        self.side.set(cast, NodeState::Done, Some(expected));
        Ok(())
    }

    /// Settles an unconstrained `x.asDyn(Trait)` using `@compiler(Dyn.default)` (e.g. `Dyn(Trait)`).
    pub(super) fn settle_dyn_cast(&mut self, n: NodeId, cast: NodeId) -> Result<TypeId, Visit> {
        let t = self.tree;
        let base = t.child(t.child(cast, 0), 0);
        let Val::Typed(base_ty) = self.value(base)? else {
            return Err(Visit::Error);
        };
        let Some(tr_arg) = t.nodes(cast).nth(1) else {
            return self.problem(n, Problem::NeedsType(self.text(cast)));
        };
        let tr_ty = self.fold_type(tr_arg)?;
        let dyn_entity = self.default_dyn_entity(cast)?;
        let default_ty = self.s.types.intern(Type::Nominal {
            entity: dyn_entity,
            args: Box::new([CtValue::Type(tr_ty)]),
        });
        if base_ty == default_ty {
            self.side.set_dyn(cast, DynInfo::Identity);
            self.side.set(cast, NodeState::Done, Some(default_ty));
            return Ok(default_ty);
        }
        self.fit_dyn_ex(cast, base_ty, default_ty, false, true)?;
        self.side.set(cast, NodeState::Done, Some(default_ty));
        Ok(default_ty)
    }

    /// Fast overload check: can soft `x.asDyn(...)` fit parameter type `ty`?
    pub(super) fn dyn_cast_fits(&self, _cast: NodeId, ty: TypeId) -> bool {
        if self.is_open(ty) || !matches!(self.s.types.get(ty), Type::Nominal { .. }) {
            return false;
        }
        if let Some(cached) = self.caches.dyn_containers.get(&(self.walk.file, ty)) {
            return matches!(cached, Some(i) if i.from_borrowed.is_some() || i.from_owned.is_some());
        }
        matches!(
            dyn_container_info(self.s, self.stages, self.walk.file, ty),
            Ok(Some(i)) if i.from_borrowed.is_some() || i.from_owned.is_some()
        )
    }

    /// Handles compile-time witness queries `w.method(\.write)` and `w.fieldOffset(\.name)` with root inferred from `Witness(T, Tr)`.
    pub(super) fn witness_method_call(
        &mut self,
        n: NodeId,
        recv_ty: TypeId,
        name: IdentifierId,
        arg_nodes: &[NodeId],
    ) -> Result<Option<TypeId>, Visit> {
        let Some((_t, tr_ty)) = self.witness_parts(recv_ty) else {
            return Ok(None);
        };
        let mname = self.s.stores.identifiers().get(name);
        match mname {
            "method" if arg_nodes.len() == 1 => {
                let Some(f) = self.s.well_known.witness_method else { return Ok(None) };
                let arg = arg_nodes[0];
                let ct = match self.value(arg)? {
                    Val::KeyPath(kp_node) => {
                        let (kp_ty, ct) = self.resolve_keypath(kp_node, Some(tr_ty))?;
                        self.side.set_keypath(kp_node, ct.clone());
                        self.side.set(kp_node, NodeState::Done, Some(kp_ty));
                        ct
                    }
                    Val::Typed(_) => match self.side.keypath(arg).cloned() {
                        Some(ct) => ct,
                        None => return self.problem(arg, Problem::Mismatch { expected: "a MemberPath".into(), found: self.text(arg) }),
                    },
                    _ => return self.problem(arg, Problem::Mismatch { expected: "a MemberPath".into(), found: self.text(arg) }),
                };
                let CtKeyPath::Member { sig, .. } = ct else {
                    return self.problem(arg, Problem::Mismatch { expected: "a MemberPath".into(), found: self.text(arg) });
                };
                self.side.resolve(n, Resolution::Entity(f));
                Ok(Some(self.erase_method_sig(sig)))
            }
            "fieldOffset" if arg_nodes.len() == 1 => {
                let Some(f) = self.s.well_known.witness_field_offset else { return Ok(None) };
                let arg = arg_nodes[0];
                let ct = match self.value(arg)? {
                    Val::KeyPath(kp_node) => {
                        let (kp_ty, ct) = self.resolve_keypath(kp_node, Some(tr_ty))?;
                        self.side.set_keypath(kp_node, ct.clone());
                        self.side.set(kp_node, NodeState::Done, Some(kp_ty));
                        ct
                    }
                    Val::Typed(_) => match self.side.keypath(arg).cloned() {
                        Some(ct) => ct,
                        None => return self.problem(arg, Problem::Mismatch { expected: "a KeyPath".into(), found: self.text(arg) }),
                    },
                    _ => return self.problem(arg, Problem::Mismatch { expected: "a KeyPath".into(), found: self.text(arg) }),
                };
                let CtKeyPath::Field { .. } = ct else {
                    return self.problem(arg, Problem::Mismatch { expected: "a KeyPath".into(), found: self.text(arg) });
                };
                self.side.resolve(n, Resolution::Entity(f));
                Ok(Some(self.s.types.intern(Type::Index { signed: false })))
            }
            _ => Ok(None),
        }
    }

    /// Resolves a virtual method call `d.foo(args...)` on any type conforming to `DynDispatch(Tr)`.
    pub(super) fn dyn_method_call(
        &mut self,
        n: NodeId,
        base: NodeId,
        base_ty: TypeId,
        field: NodeId,
        name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<TypeId>, Visit> {
        let info = match self.dyn_container_info_cached(base_ty)? {
            Some(i) if i.dyn_data.is_some() && i.dyn_vtable.is_some() => i,
            _ => return Ok(None),
        };
        let layout = self.require_vtable_layout(field, info.trait_entity)?;
        let Some(method) = layout.methods.iter().find(|m| m.name == name) else {
            return Ok(None);
        };
        // Check receiver mutability for `inout self` trait methods
        if method.receiver_mode == Mode::Inout && !self.is_mutable_dyn_receiver(base) {
            let mname = self.s.stores.identifiers().get(name);
            let btext = self.short_expr_text(base).unwrap_or_else(|| self.text(base));
            let bat = self.tokens_at(base);
            let mut diag = dark_lang_diagnostics::errors::diganostic_error::NotAssignable::diag(&btext);
            diag.help = None;
            return self.emit_error(bat, |e| {
                e.error(base.into(), diag)
                    .found_at_loc(
                        base.into(),
                        dark_lang_diagnostics::diag_msg!(
                            "cannot call " code("inout self") " method " code(mname) " on read-only receiver"
                        ),
                    )
                    .help(dark_lang_diagnostics::diag_msg!(
                        code(mname) " takes " code("inout self") "; mark " code(&btext) " as " code("inout")
                        " or copy it into a mutable local"
                    ))
                    .emit()
            });
        }
        // the container only lends the value it holds: nothing could stop its owner freeing it again
        if method.receiver_mode == Mode::Move {
            let mname = self.s.stores.identifiers().get(name);
            let ty = self.ty_name(base_ty);
            let p = Problem::BadArgMode(format!("cannot call `move self` method `{mname}` through `{ty}`"))
                .help(format!("call `{mname}` on the value itself; a dynamic value only lends it"));
            return self.problem(n, p);
        }
        if args.len() != method.params.len() {
            let what = format!("{} argument(s), not {}", method.params.len(), args.len());
            return self.problem(n, Problem::Arguments(what));
        }
        let mut arg_vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for &a in args {
            arg_vals.push((a, self.arg_value(a)?));
        }
        for ((&(anode, v), &pty), &pmode) in arg_vals
            .iter()
            .zip(method.params.iter())
            .zip(method.param_modes.iter().chain(std::iter::repeat(&Mode::Default)))
        {
            self.fit_call_arg(anode, v, pty)?;
            self.check_call_arg_mode(n, anode, pmode, pty, false)?;
        }
        self.side.set_dyn(
            n,
            DynInfo::Call {
                trait_entity: info.trait_entity,
                slot: method.slot,
                receiver_mode: method.receiver_mode,
                param_modes: method.param_modes.clone(),
                result: method.result,
            },
        );
        Ok(Some(method.result))
    }

    /// True if `base` is a mutable place (a local `Var`, an `inout`/`out` parameter, or field of one).
    fn is_mutable_dyn_receiver(&mut self, mut base: NodeId) -> bool {
        let t = self.tree;
        loop {
            match t.kind(base) {
                K::Paren => base = t.child(base, 0),
                K::Member | K::Index => base = t.child(base, 0),
                K::Name => {
                    let Some(at) = t.token(base) else { return false };
                    let id = self.tokens.get_identifier(at);
                    let Some(decl) = t.local(id, base) else {
                        if matches!(
                            self.side.res(base),
                            Resolution::Entity(e) if self.s.entities.get(e).kind == crate::units::entity::EntityKind::Variable
                        ) {
                            return true;
                        }
                        if let crate::names::scope::Lookup::Found(ids) = self.lookup_module(id)
                            && ids.len() == 1
                            && self.s.entities.get(ids[0]).kind == crate::units::entity::EntityKind::Variable
                        {
                            return true;
                        }
                        return false;
                    };
                    return match t.kind(decl) {
                        K::Var => true,
                        K::Param | K::VariadicParam => {
                            if let Some(idx) = self.param_nodes.iter().position(|&p| p == decl) {
                                self.header
                                    .params
                                    .get(idx)
                                    .is_some_and(|p| matches!(p.mode, Mode::Inout | Mode::Out))
                            } else {
                                t.kind(t.child(decl, 1)) == K::Mode
                                    && t.token(t.child(decl, 1)).is_some_and(|m| {
                                        let id = self.tokens.get_identifier(m);
                                        id == self.s.common.inout || id == self.s.common.out
                                    })
                            }
                        }
                        _ => false,
                    };
                }
                _ => return false,
            }
        }
    }

    /// Resolves a virtual field read `d.name` on any type conforming to `DynDispatch(Tr)`.
    pub(super) fn dyn_field_read(
        &mut self,
        n: NodeId,
        base_ty: TypeId,
        name: IdentifierId,
    ) -> Result<Option<TypeId>, Visit> {
        let info = match self.dyn_container_info_cached(base_ty)? {
            Some(i) if i.dyn_data.is_some() && i.dyn_vtable.is_some() => i,
            _ => return Ok(None),
        };
        let layout = self.require_vtable_layout(n, info.trait_entity)?;
        let Some(vf) = layout.fields.iter().find(|f| f.name == name) else {
            return Ok(None);
        };
        self.side.set_dyn(
            n,
            DynInfo::Field {
                trait_entity: info.trait_entity,
                slot: vf.slot,
                ty: vf.ty,
            },
        );
        Ok(Some(vf.ty))
    }
}
