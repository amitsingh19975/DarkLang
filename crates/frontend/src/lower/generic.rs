//! Frontend -> DIL `gen` dialect generic lowering (`crates/dil/src/doc/generics.md`,
//! `crates/dil/src/doc/frontend-arch.md` section 9).
//!
//! Eligible generic Dark functions are lowered **once** as generic DIL `func.func` definitions
//! with `!gen.t<i: type>` parameters, instead of being eagerly monomorphized into separate
//! `InstanceOf` entities in the frontend. DIL and MLIR then optimize the generic body once
//! before specializing it (`specialize` for the VM, `specialize-for-mlir` + `gen-specialize`
//! for MLIR/native).
//!
//! Functions that rely on compile-time branching (`#if`, `#for`, `#run`), `#ir`, `Drop` glue,
//! ZST erasure, or large by-pointer ABI arguments seamlessly fall back to frontend `InstanceOf`
//! monomorphization.

use std::sync::atomic::{AtomicUsize, Ordering};

use dark_lang_common::index::Index;
use dark_lang_dil::parser::{
    dialects::generic::{Meaning, SpecializeHook},
    ir::{
        context::Context,
        ids::{OpId, TypeId as DilTypeId},
        types::Bindings,
    },
};
use smallvec::SmallVec;

use crate::comptime::value::CtValue;
use crate::desugar::core::{Arg, Body, Kind, Root};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::syntax::{forms::BuiltinForm, NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::Stages;

/// One generic type parameter slot of a DIL-generic function: `(dark_param_index, dil_gen_position)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GenericParamMap {
    pub(super) dark_index: u16,
    pub(super) dil_pos: u32,
}

/// Frontend hook attached to DIL's [`Context`] when generic DIL functions are emitted.
///
/// Observes DIL specialization events and can supply frontend-specific lowering knowledge to
/// `SpecializePass` without forcing eager frontend monomorphization.
#[derive(Debug, Default)]
pub struct FrontendSpecializeHook {
    specialized_count: AtomicUsize,
}

impl FrontendSpecializeHook {
    pub fn new() -> Self {
        Self { specialized_count: AtomicUsize::new(0) }
    }

    pub fn specialized_count(&self) -> usize {
        self.specialized_count.load(Ordering::Relaxed)
    }
}

impl SpecializeHook for FrontendSpecializeHook {
    fn on_specialize(
        &self,
        _ed: &mut dark_lang_dil::parser::pass::Editor<'_>,
        _ctx: &Context,
        _generic: OpId,
        _instance: OpId,
        _bindings: &Bindings,
    ) {
        self.specialized_count.fetch_add(1, Ordering::Relaxed);
    }

    fn meaning(&self, _ctx: &Context, _op: &str, _ty: DilTypeId, _unsigned: bool) -> Option<Meaning> {
        None
    }
}

/// Returns `true` if `ty` contains any `Type::Param` belonging to `owner`.
pub(super) fn contains_owner_param(s: &Session, ty: TypeId, owner: EntityId) -> bool {
    if !ty.is_valid() {
        return false;
    }
    match s.types.get(ty) {
        Type::Param { owner: o, .. } => *o == owner,
        Type::Tuple { elems, .. } => elems.iter().any(|&e| contains_owner_param(s, e, owner)),
        Type::Array { elem, .. } => contains_owner_param(s, *elem, owner),
        Type::Nominal { args, .. } => args.iter().any(|a| match a {
            CtValue::Type(t) => contains_owner_param(s, *t, owner),
            _ => false,
        }),
        Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
            params.iter().any(|&p| contains_owner_param(s, p, owner)) || contains_owner_param(s, *result, owner)
        }
        Type::Dependent { owner: o, .. } => *o == owner,
        _ => false,
    }
}

fn collect_owner_params(s: &Session, ty: TypeId, owner: EntityId, out: &mut SmallVec<[u16; 4]>) {
    if !ty.is_valid() {
        return;
    }
    match s.types.get(ty) {
        Type::Param { owner: o, index } if *o == owner => {
            if !out.contains(index) {
                out.push(*index);
            }
        }
        Type::Tuple { elems, .. } => {
            let elems: SmallVec<[TypeId; 4]> = elems.iter().copied().collect();
            for e in elems {
                collect_owner_params(s, e, owner, out);
            }
        }
        Type::Array { elem, .. } => {
            let elem = *elem;
            collect_owner_params(s, elem, owner, out);
        }
        Type::Nominal { args, .. } => {
            let args: SmallVec<[TypeId; 4]> = args
                .iter()
                .filter_map(|a| match a {
                    CtValue::Type(t) => Some(*t),
                    _ => None,
                })
                .collect();
            for t in args {
                collect_owner_params(s, t, owner, out);
            }
        }
        _ => {}
    }
}

/// Checks whether a generic type `ty` (from `owner`'s signature/body) can be represented directly
/// in DIL's `gen` dialect (`!gen.t<i: type>`, tuples/arrays of them, or concrete types).
fn dil_generic_type_supported(s: &Session, ty: TypeId, owner: EntityId) -> bool {
    if !ty.is_valid() {
        return false;
    }
    if !contains_owner_param(s, ty, owner) {
        return !matches!(s.types.get(ty), Type::Deferred | Type::Dependent { .. } | Type::Param { .. });
    }
    match s.types.get(ty) {
        Type::Param { owner: o, .. } => *o == owner,
        Type::Tuple { elems, .. } => {
            let elems: SmallVec<[TypeId; 4]> = elems.iter().copied().collect();
            !elems.is_empty() && elems.iter().all(|&e| dil_generic_type_supported(s, e, owner))
        }
        Type::Array { elem, len: CtValue::Int(n) } if *n >= 0 => {
            let elem = *elem;
            dil_generic_type_supported(s, elem, owner)
        }
        _ => false,
    }
}

/// Header-level eligibility check: returns the ordered mapping of Dark `Type::Param` indices to
/// DIL `!gen.t<pos>` positions if `f` can be lowered once as a generic DIL function.
pub(super) fn generic_param_map(s: &Session, f: EntityId, h: &FnHeader) -> Option<SmallVec<[GenericParamMap; 4]>> {
    if !h.has_generic_params || h.extern_.is_some() || h.export.is_some() || h.is_naked() {
        return None;
    }
    if !h.where_.is_empty() || !h.packs.is_empty() || !h.mode_binders.is_empty() || h.result_bound.is_some() {
        return None;
    }
    if !matches!(h.result_mode, Mode::Default) || h.result_mode_binder.is_some() {
        return None;
    }
    let entity = s.entities.get(f);
    if entity.owner.is_some() {
        return None;
    }
    let tree = s.sources.tree(entity.file);
    let body = tree.nodes(entity.node).nth(3).and_then(|n| tree.nodes(n).nth(4))?;
    if !matches!(tree.kind(body), K::Block | K::ExprBody) {
        return None;
    }
    // Reject bodies containing compile-time control flow, local `::` comptime bindings, `#ir` snippets,
    // or nodes skipped during generic template checking (those must be instantiated per concrete argument).
    let start = crate::check::first(tree, body).index();
    let side = s.sides.get(&entity.file);
    for j in start..=body.index() {
        let m = NodeId::new(j as i32);
        if side.is_some_and(|sd| sd.state(m) == crate::check::side::NodeState::Skipped) {
            return None;
        }
        match tree.kind(m) {
            K::Run | K::IrBody | K::Insert | K::Const => return None,
            K::Form
                if matches!(
                    tree.builtin_form(m),
                    Some(BuiltinForm::CtIf | BuiltinForm::CtMatch | BuiltinForm::CtFor | BuiltinForm::IrSnippet)
                ) =>
            {
                return None;
            }
            _ => {}
        }
    }
    let mut param_indices = SmallVec::<[u16; 4]>::new();
    for (i, p) in h.params.iter().enumerate() {
        if p.mode_binder.is_some() || matches!(p.mode, Mode::Inout | Mode::Out) || p.bound.is_some() {
            return None;
        }
        match p.kind {
            ParamKind::Run => {
                if !dil_generic_type_supported(s, p.ty, f) {
                    return None;
                }
                collect_owner_params(s, p.ty, f, &mut param_indices);
            }
            ParamKind::Const => {
                if !matches!(s.types.get(p.ty), Type::Type) {
                    return None;
                }
                let idx = i as u16;
                if !param_indices.contains(&idx) {
                    param_indices.push(idx);
                }
            }
            ParamKind::Bake | ParamKind::Pack => return None,
        }
    }
    if let Some(res) = h.result {
        if !dil_generic_type_supported(s, res, f) {
            return None;
        }
        collect_owner_params(s, res, f, &mut param_indices);
    }
    if param_indices.is_empty() {
        return None;
    }
    param_indices.sort_unstable();
    Some(
        param_indices
            .into_iter()
            .enumerate()
            .map(|(pos, dark_index)| GenericParamMap {
                dark_index,
                dil_pos: pos as u32,
            })
            .collect(),
    )
}

/// Returns `Some(true)` for `std.core.mem.sizeOf`, `Some(false)` for `std.core.mem.alignOf`.
pub(super) fn is_sizeof_or_alignof(s: &Session, f: EntityId) -> Option<bool> {
    let entity = s.entities.get(f);
    let name = entity.name.map(|n| s.stores.identifiers().get(n))?;
    let is_sizeof = match name {
        "sizeOf" => true,
        "alignOf" => false,
        _ => return None,
    };
    let path = s.sources.lexed(entity.file).source().id();
    if path.ends_with("core/mem.dk") || path.ends_with("core\\mem.dk") {
        Some(is_sizeof)
    } else {
        None
    }
}

/// Body-level eligibility check on the desugared template `core::Body`: ensures every node in `core`
/// can be lowered generically with `!gen.t<pos>` (no `#if`, `#ir`, closures, drop glue on `Param`,
/// or non-generic calls taking `Param`).
pub(super) fn can_lower_generic_core(s: &Session, core: &Body, f: EntityId) -> bool {
    if !core.closures.is_empty() || !core.ct_quotes.is_empty() || !core.ct_token_quotes.is_empty() {
        return false;
    }
    for local in &core.locals {
        if local.ty.is_valid() && !dil_generic_type_supported(s, local.ty, f) {
            return false;
        }
    }
    for node in &core.nodes {
        if node.ty.is_valid() && !dil_generic_type_supported(s, node.ty, f) {
            return false;
        }
        match &node.kind {
            Kind::Param(_)
            | Kind::Local(_)
            | Kind::Unit
            | Kind::Bool(_)
            | Kind::Int(_)
            | Kind::Real(_)
            | Kind::Block { .. }
            | Kind::Scope { .. }
            | Kind::Let { .. }
            | Kind::Return(_)
            | Kind::Assign { .. }
            | Kind::Tuple(_)
            | Kind::Element { .. }
            | Kind::Array(_)
            | Kind::If { .. }
            | Kind::Break { .. }
            | Kind::Compare { .. }
            | Kind::Not(_)
            | Kind::MarkMoved(_) => {}
            Kind::Const(_) => {
                if contains_owner_param(s, node.ty, f) {
                    return false;
                }
            }
            Kind::Call { f: callee, args } => {
                if is_sizeof_or_alignof(s, *callee).is_some() {
                    continue;
                }
                let callee_args = &core.args[args.as_usize_range()];
                let any_param_arg = callee_args.iter().any(|a| match a {
                    Arg::Value(v) => contains_owner_param(s, core.node(*v).ty, f),
                    Arg::Place(p) => match p.root {
                        Root::Local(l) => contains_owner_param(s, core.locals[l.0 as usize].ty, f),
                        Root::Param(_) | Root::Global(_) | Root::Expr(_) => true,
                    },
                    Arg::KnownType(t) => contains_owner_param(s, *t, f),
                    Arg::Type(_) => true,
                    _ => false,
                });
                if any_param_arg || contains_owner_param(s, node.ty, f) {
                    return false;
                }
            }
            // `can_call_generic_dil` guarantees all concrete type arguments satisfy `!needs_drop`,
            // so `Kind::Drop` on a `Type::Param` of `f` is a no-op.
            Kind::Drop { .. } => {}
            // Any other node (including `Kind::Fold`, `Kind::TraitHolds`, `Kind::Ir`, `Kind::OutlinedLoop`,
            // `Kind::Witness*`, `Kind::DropFn`, etc.) may depend on concrete type metadata at lowering time.
            _ => return false,
        }
    }
    true
}

/// Call-site eligibility check: whether a concrete call to generic function `f` with `binders`
/// should call the DIL-generic `@f$id` function instead of creating a frontend `InstanceOf`.
pub(super) fn can_call_generic_dil(
    s: &Session,
    stages: &Stages,
    f: EntityId,
    h: &FnHeader,
    binders: &[Option<TypeId>],
    const_binders: &[(u16, CtValue)],
    ext: &[CtValue],
    comptime_vm: bool,
) -> bool {
    if comptime_vm || !const_binders.is_empty() || !ext.is_empty() {
        return false;
    }
    let Some(param_map) = generic_param_map(s, f, h) else {
        return false;
    };
    // Check that the template's desugared core is already ready and eligible.
    let Some(Ok(core)) = s.cores.get(&f) else {
        return false;
    };
    if !can_lower_generic_core(s, core, f) {
        return false;
    }
    // Every type parameter must be bound to a concrete, non-ZST, pass-by-value, non-Drop type.
    for gp in &param_map {
        let Some(Some(ty)) = binders.get(gp.dark_index as usize) else {
            return false;
        };
        if !ty.is_valid()
            || matches!(
                s.types.get(*ty),
                Type::Unit | Type::Never | Type::Type | Type::Param { .. } | Type::Deferred | Type::Dependent { .. }
            )
        {
            return false;
        }
        if super::types::is_erased_zst(s, *ty) {
            return false;
        }
        if super::types::type_pass_by_ptr_with(s, stages, *ty, comptime_vm) {
            return false;
        }
        if !matches!(crate::types::layout::needs_drop_of_ty(s, stages, *ty), Ok(false)) {
            return false;
        }
    }
    // Also verify every runtime parameter and result type instantiated with `binders` is pass-by-value
    // if its pattern mentions a type parameter of `f`, so the caller's SSA ABI matches `!gen.t<pos>`.
    let mut sub_args = SmallVec::<[CtValue; 4]>::new();
    for b in binders {
        sub_args.push(match b {
            Some(t) => CtValue::Type(*t),
            None => CtValue::Tuple(std::sync::Arc::from([])),
        });
    }
    for p in &h.params {
        if matches!(p.kind, ParamKind::Run) && contains_owner_param(s, p.ty, f) {
            let concrete = crate::types::subst::subst(s, p.ty, f, &sub_args);
            if super::types::type_pass_by_ptr_with(s, stages, concrete, comptime_vm) {
                return false;
            }
        }
    }
    if let Some(res) = h.result
        && contains_owner_param(s, res, f)
    {
        let concrete = crate::types::subst::subst(s, res, f, &sub_args);
        if super::types::result_mode_by_ptr_with_mode(s, stages, h, h.result_mode, concrete, comptime_vm) {
            return false;
        }
    }
    true
}
