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
use crate::desugar::core::{Arg, Body, GenOp, Kind, Root};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::syntax::{forms::BuiltinForm, NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::Stages;

/// Sentinel `const_binders` index marking an unsigned-variant DIL-generic template instance
/// (`const_binders = [(DIL_GEN_UNSIGNED_MARKER, CtValue::Int(mask))]`), where bit `dark_index`
/// is set when parameter `dark_index` requires `{unsigned}` on ordered `gen.*` comparisons.
pub(super) const DIL_GEN_UNSIGNED_MARKER: u16 = u16::MAX;

/// Extracts the unsigned-parameter bitmask if `const_binders` is a DIL-generic template marker
/// (empty -> `Some(0)`, `[(DIL_GEN_UNSIGNED_MARKER, CtValue::Int(m))]` -> `Some(m as u64)`).
pub(super) fn dil_gen_unsigned_mask(const_binders: &[(u16, CtValue)]) -> Option<u64> {
    match const_binders {
        [] => Some(0),
        [(k, CtValue::Int(m))] if *k == DIL_GEN_UNSIGNED_MARKER => Some(*m as u64),
        _ => None,
    }
}

/// Returns `true` if `ty` is an unsigned scalar integer (`u8`..`u64`, `usize`, or a `within` of one).
pub(super) fn is_unsigned_int(s: &Session, ty: TypeId) -> bool {
    match *s.types.get(ty) {
        Type::Int { signed: false, lanes: 1, .. } | Type::Index { signed: false } => true,
        Type::Within { base, .. } => is_unsigned_int(s, base),
        _ => false,
    }
}

/// One generic parameter slot of a DIL-generic function or generic extension method:
/// `(owner_entity, dark_param_index, dil_gen_position, is_value)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GenericParamMap {
    pub(super) owner: EntityId,
    pub(super) dark_index: u16,
    pub(super) dil_pos: u32,
    pub(super) is_value: bool,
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
        Type::Array { elem, len } => {
            contains_owner_param(s, *elem, owner)
                || matches!(len, CtValue::Param { owner: o, .. } if *o == owner)
        }
        Type::Nominal { args, .. } => args.iter().any(|a| match a {
            CtValue::Type(t) => contains_owner_param(s, *t, owner),
            CtValue::Param { owner: o, .. } => *o == owner,
            _ => false,
        }),
        Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
            params.iter().any(|&p| contains_owner_param(s, p, owner)) || contains_owner_param(s, *result, owner)
        }
        Type::Dependent { owner: o, .. } => *o == owner,
        _ => false,
    }
}

fn collect_owner_params(s: &Session, ty: TypeId, owner: EntityId, out: &mut SmallVec<[(u16, bool); 4]>) {
    if !ty.is_valid() {
        return;
    }
    match s.types.get(ty) {
        Type::Param { owner: o, index } if *o == owner => {
            if !out.iter().any(|&(i, _)| i == *index) {
                out.push((*index, false));
            }
        }
        Type::Tuple { elems, .. } => {
            let elems: SmallVec<[TypeId; 4]> = elems.iter().copied().collect();
            for e in elems {
                collect_owner_params(s, e, owner, out);
            }
        }
        Type::Array { elem, len } => {
            let elem = *elem;
            let len_param = match len {
                CtValue::Param { owner: o, index } if *o == owner => Some(*index),
                _ => None,
            };
            collect_owner_params(s, elem, owner, out);
            if let Some(idx) = len_param
                && !out.iter().any(|&(i, _)| i == idx)
            {
                out.push((idx, true));
            }
        }
        Type::Nominal { args, .. } => {
            let mut ty_args = SmallVec::<[TypeId; 4]>::new();
            let mut val_params = SmallVec::<[u16; 2]>::new();
            for a in args.iter() {
                match a {
                    CtValue::Type(t) => ty_args.push(*t),
                    CtValue::Param { owner: o, index } if *o == owner => val_params.push(*index),
                    _ => {}
                }
            }
            for t in ty_args {
                collect_owner_params(s, t, owner, out);
            }
            for idx in val_params {
                if !out.iter().any(|&(i, _)| i == idx) {
                    out.push((idx, true));
                }
            }
        }
        _ => {}
    }
}

/// Checks whether a generic type `ty` (from `owner`'s signature/body) can be represented directly
/// in DIL's `gen` dialect (`!gen.t<i: type>`, tuples/arrays/plain structs of them, or concrete types).
fn dil_generic_type_supported(s: &Session, ty: TypeId, owner: EntityId) -> bool {
    if !ty.is_valid() {
        return false;
    }
    if !contains_owner_param(s, ty, owner) {
        return !matches!(s.types.get(ty), Type::Deferred | Type::Dependent { .. } | Type::Param { .. });
    }
    match s.types.get(ty).clone() {
        Type::Param { owner: o, .. } => o == owner,
        Type::Tuple { elems, .. } => {
            !elems.is_empty() && elems.iter().all(|&e| dil_generic_type_supported(s, e, owner))
        }
        Type::Array { elem, len: CtValue::Int(n) } if n >= 0 => {
            dil_generic_type_supported(s, elem, owner)
        }
        Type::Array { elem, len: CtValue::Param { owner: o, .. } } if o == owner => {
            dil_generic_type_supported(s, elem, owner)
        }
        Type::Nominal { entity, args } => {
            if Some(entity) == s.well_known.slice {
                return matches!(args.as_ref(), [CtValue::Type(elem)] if dil_generic_type_supported(s, *elem, owner));
            }
            if Some(entity) == s.well_known.fixed_array {
                return match args.as_ref() {
                    [CtValue::Type(elem), CtValue::Int(n)] if *n >= 0 => {
                        dil_generic_type_supported(s, *elem, owner)
                    }
                    [CtValue::Type(elem), CtValue::Param { owner: o, .. }] if *o == owner => {
                        dil_generic_type_supported(s, *elem, owner)
                    }
                    _ => false,
                };
            }
            if s.entities.get(entity).kind != crate::units::entity::EntityKind::Struct {
                return false;
            }
            let Some(crate::types::header::Header::Record(rh)) = s.entities.header(entity) else {
                return false;
            };
            if rh.repr.contains(&s.common.packed)
                || rh.repr.contains(&s.common.transparent)
                || rh.align.is_some()
                || !rh.invariants.is_empty()
                || rh.fields.is_empty()
                || rh.fields.iter().any(|f| f.compile_time)
            {
                return false;
            }
            rh.fields.iter().all(|fld| {
                let fty = crate::types::subst::subst(s, fld.ty, entity, &args);
                dil_generic_type_supported(s, fty, owner)
            })
        }
        _ => false,
    }
}

/// Returns the parameter owner entity (`f` for a generic function, or `ext_e` for a method on a
/// generic struct extension) when `f` is eligible for DIL generic lowering.
pub(super) fn param_owner(s: &Session, f: EntityId, h: &FnHeader) -> Option<EntityId> {
    // Functions annotated with `@cost(...)` participate in Stage 1 `hl-egraph` rewrites,
    // which match concrete monomorphic `func.call` symbols rather than generic `@f<T>` calls.
    if h.cost.is_some() {
        return None;
    }
    let entity = s.entities.get(f);
    match entity.owner {
        None if h.has_generic_params => Some(f),
        Some(ext_e) if !h.has_generic_params => {
            if let Some(crate::types::header::Header::Extension { binders, target, .. }) = s.entities.header(ext_e)
                && !binders.is_empty()
                && matches!(s.types.get(*target), Type::Nominal { .. })
            {
                Some(ext_e)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// What DIL `gen` operations a generic type parameter requires in its body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ParamUsage {
    pub(super) uses_arith_or_eq: bool,
    pub(super) uses_ordered_cmp: bool,
    pub(super) uses_bitwise: bool,
    pub(super) uses_checked_arith: bool,
}

impl ParamUsage {
    pub(super) fn dil_constraint(self) -> &'static str {
        if self.uses_bitwise {
            "integer"
        } else if self.uses_arith_or_eq || self.uses_ordered_cmp || self.uses_checked_arith {
            "number"
        } else {
            "type"
        }
    }

    pub(super) fn merge(&mut self, other: ParamUsage) {
        self.uses_arith_or_eq |= other.uses_arith_or_eq;
        self.uses_ordered_cmp |= other.uses_ordered_cmp;
        self.uses_bitwise |= other.uses_bitwise;
        self.uses_checked_arith |= other.uses_checked_arith;
    }
}

/// Computes per-parameter DIL `gen` operation requirements across `core` (including transitive
/// generic-to-generic calls).
pub(super) fn param_usages(s: &Session, core: &Body, f: EntityId) -> SmallVec<[(u16, ParamUsage); 4]> {
    let mut out = SmallVec::<[(u16, ParamUsage); 4]>::new();
    let mut visited = SmallVec::<[EntityId; 8]>::new();
    collect_param_usages(s, core, f, &mut out, &mut visited);
    out
}

fn record_usage(out: &mut SmallVec<[(u16, ParamUsage); 4]>, idx: u16, u: ParamUsage) {
    if let Some((_, existing)) = out.iter_mut().find(|(i, _)| *i == idx) {
        existing.merge(u);
    } else {
        out.push((idx, u));
    }
}

fn collect_param_usages(
    s: &Session,
    core: &Body,
    f: EntityId,
    out: &mut SmallVec<[(u16, ParamUsage); 4]>,
    visited: &mut SmallVec<[EntityId; 8]>,
) {
    if visited.contains(&f) {
        return;
    }
    visited.push(f);
    let expected_owner = match s.entities.header(f) {
        Some(crate::types::header::Header::Function(fh)) => param_owner(s, f, fh).unwrap_or(f),
        _ => f,
    };
    for node in &core.nodes {
        match &node.kind {
            Kind::GenOp { op, lhs, .. } => {
                if let Type::Param { owner, index } = *s.types.get(core.node(*lhs).ty)
                    && owner == expected_owner
                {
                    let mut u = ParamUsage::default();
                    match op {
                        GenOp::Add | GenOp::Sub | GenOp::Mul | GenOp::Eq | GenOp::Ne => u.uses_arith_or_eq = true,
                        GenOp::CheckedAdd | GenOp::CheckedSub | GenOp::CheckedMul => u.uses_checked_arith = true,
                        GenOp::Lt | GenOp::Le | GenOp::Gt | GenOp::Ge => u.uses_ordered_cmp = true,
                        GenOp::And | GenOp::Or | GenOp::Xor => u.uses_bitwise = true,
                    }
                    record_usage(out, index, u);
                }
            }
            Kind::Int(0 | 1) => {
                if let Type::Param { owner, index } = *s.types.get(node.ty)
                    && owner == expected_owner
                {
                    record_usage(
                        out,
                        index,
                        ParamUsage { uses_arith_or_eq: true, ..Default::default() },
                    );
                }
            }
            Kind::Call { f: callee, args } => {
                if *callee == f
                    || is_sizeof_or_alignof(s, *callee).is_some()
                    || is_slice_method(s, *callee).is_some()
                {
                    continue;
                }
                let Some(crate::types::header::Header::Function(ch)) = s.entities.header(*callee) else {
                    continue;
                };
                let Some(Ok(callee_core)) = s.cores.get(callee) else {
                    continue;
                };
                let mut callee_usages: SmallVec<[(u16, ParamUsage); 4]> = SmallVec::new();
                collect_param_usages(s, callee_core, *callee, &mut callee_usages, visited);
                if callee_usages.is_empty() {
                    continue;
                }
                let callee_args = &core.args[args.as_usize_range()];
                for (p_idx, (p, a)) in ch.params.iter().zip(callee_args).enumerate() {
                    if let Type::Param { owner: co, index: ci } = *s.types.get(p.ty)
                        && co == *callee
                        && let Some((_, cu)) = callee_usages.iter().find(|&&(i, _)| i == ci)
                        && let Arg::Value(v) = a
                        && let Type::Param { owner: fo, index: fi } = *s.types.get(core.node(*v).ty)
                        && fo == expected_owner
                    {
                        record_usage(out, fi, *cu);
                    }
                    let _ = p_idx;
                }
            }
            _ => {}
        }
    }
}

/// Returns the DIL constraint string (`"type"`, `"number"`, `"integer"`) for `dark_index` in `f`.
pub(super) fn dil_constraint_for(s: &Session, core: &Body, f: EntityId, dark_index: u16) -> &'static str {
    param_usages(s, core, f)
        .iter()
        .find(|&&(i, _)| i == dark_index)
        .map_or("type", |&(_, u)| u.dil_constraint())
}

/// Header-level eligibility check: returns the ordered mapping of Dark `Type::Param` indices to
/// DIL `!gen.t<pos>` positions if `f` can be lowered once as a generic DIL function or extension method.
pub(super) fn generic_param_map(s: &Session, f: EntityId, h: &FnHeader) -> Option<SmallVec<[GenericParamMap; 4]>> {
    if h.extern_.is_some()
        || h.export.is_some()
        || h.is_naked()
        || matches!(
            h.inline,
            crate::types::header::InlineMode::Always | crate::types::header::InlineMode::Hint
        )
    {
        return None;
    }
    if !h.packs.is_empty() || !h.mode_binders.is_empty() || h.result_bound.is_some() {
        return None;
    }
    if !matches!(h.result_mode, Mode::Default) || h.result_mode_binder.is_some() {
        return None;
    }
    let owner = param_owner(s, f, h)?;
    let entity = s.entities.get(f);
    let tree = s.sources.tree(entity.file);
    let body = tree.nodes(entity.node).nth(3).and_then(|n| tree.nodes(n).nth(4))?;
    if !matches!(tree.kind(body), K::Block | K::ExprBody) {
        return None;
    }
    // Reject bodies containing compile-time control flow, local `::` comptime bindings, or `#ir` snippets
    // (those must be instantiated per concrete argument).
    let start = crate::check::first(tree, body).index();
    for j in start..=body.index() {
        let m = NodeId::new(j as i32);
        match tree.kind(m) {
            K::Run | K::IrBody | K::Insert | K::Const | K::ConstElse => return None,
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
    let mut param_indices = SmallVec::<[(u16, bool); 4]>::new();
    let mut const_val_indices = SmallVec::<[u16; 2]>::new();
    for (i, p) in h.params.iter().enumerate() {
        if p.mode_binder.is_some() || matches!(p.mode, Mode::Inout | Mode::Out) || p.bound.is_some() {
            return None;
        }
        match p.kind {
            ParamKind::Run => {
                if !dil_generic_type_supported(s, p.ty, owner) {
                    return None;
                }
                collect_owner_params(s, p.ty, owner, &mut param_indices);
            }
            ParamKind::Const => {
                if owner != f {
                    return None;
                }
                match s.types.get(p.ty) {
                    Type::Type => {
                        let idx = i as u16;
                        if !param_indices.iter().any(|&(k, _)| k == idx) {
                            param_indices.push((idx, false));
                        }
                    }
                    Type::Index { .. } => {
                        // Value parameter (`$N: usize`): only eligible if used as an array extent
                        // in the function signature (collected below) and never read as a runtime value.
                        const_val_indices.push(i as u16);
                    }
                    _ => return None,
                }
            }
            ParamKind::Bake | ParamKind::Pack => return None,
        }
    }
    if let Some(res) = h.result {
        if !dil_generic_type_supported(s, res, owner) {
            return None;
        }
        collect_owner_params(s, res, owner, &mut param_indices);
    }
    // Every `$N: usize` const parameter must actually appear as an array extent in the signature.
    for idx in const_val_indices {
        if !param_indices.iter().any(|&(k, is_val)| k == idx && is_val) {
            return None;
        }
    }
    if param_indices.is_empty() {
        return None;
    }
    param_indices.sort_unstable_by_key(|&(idx, _)| idx);
    Some(
        param_indices
            .into_iter()
            .enumerate()
            .map(|(pos, (dark_index, is_value))| GenericParamMap {
                owner,
                dark_index,
                dil_pos: pos as u32,
                is_value,
            })
            .collect(),
    )
}

/// `Slice($T)` method recognized for direct DIL `memref` lowering inside a DIL-generic template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GenericSliceOp {
    Len,
    GetUnchecked,
    Index,
    Subscript,
}

/// Returns `Some(op)` for `Slice.len`, `Slice.getUnchecked`, `Slice.index` from `std/core/slice.dk`,
/// or `[]` subscript from `std/core/index.dk`.
pub(super) fn is_slice_method(s: &Session, f: EntityId) -> Option<GenericSliceOp> {
    if Some(f) == s.well_known.slice_len {
        return Some(GenericSliceOp::Len);
    }
    let entity = s.entities.get(f);
    let name = entity.name.map(|n| s.stores.identifiers().get(n))?;
    let path = s.sources.lexed(entity.file).source().id();
    if name == "[]" && (path.ends_with("core/index.dk") || path.ends_with("core\\index.dk")) {
        return Some(GenericSliceOp::Subscript);
    }
    let op = match name {
        "getUnchecked" => GenericSliceOp::GetUnchecked,
        "index" => GenericSliceOp::Index,
        _ => return None,
    };
    if path.ends_with("core/slice.dk") || path.ends_with("core\\slice.dk") {
        Some(op)
    } else {
        None
    }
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
/// can be lowered generically with `!gen.t<pos>` (no `#if`, `#ir`, closures, or non-generic calls taking `Param`).
pub(super) fn can_lower_generic_core(s: &Session, core: &Body, f: EntityId) -> bool {
    let mut visited = SmallVec::<[EntityId; 8]>::new();
    can_lower_generic_core_inner(s, core, f, &mut visited)
}

fn can_lower_generic_core_inner(
    s: &Session,
    core: &Body,
    f: EntityId,
    visited: &mut SmallVec<[EntityId; 8]>,
) -> bool {
    if visited.contains(&f) {
        return true;
    }
    visited.push(f);
    let Some(crate::types::header::Header::Function(fh)) = s.entities.header(f) else {
        return false;
    };
    let Some(owner) = param_owner(s, f, fh) else {
        return false;
    };
    if !core.closures.is_empty() || !core.ct_quotes.is_empty() || !core.ct_token_quotes.is_empty() {
        return false;
    }
    for local in &core.locals {
        if local.ty.is_valid() && !dil_generic_type_supported(s, local.ty, owner) {
            return false;
        }
    }
    for node in &core.nodes {
        if node.ty.is_valid() && !dil_generic_type_supported(s, node.ty, owner) {
            return false;
        }
        match &node.kind {
            Kind::Param(idx) => {
                if fh.params.get(*idx as usize).is_some_and(|p| !matches!(p.kind, ParamKind::Run)) {
                    return false;
                }
            }
            Kind::Local(_)
            | Kind::Unit
            | Kind::Bool(_)
            | Kind::Block { .. }
            | Kind::Scope { .. }
            | Kind::Let { .. }
            | Kind::Return(_)
            | Kind::Assign { .. }
            | Kind::Tuple(_)
            | Kind::Element { .. }
            | Kind::Struct(_)
            | Kind::Field { .. }
            | Kind::Array(_)
            | Kind::ArrayIndex { .. }
            | Kind::If { .. }
            | Kind::While { .. }
            | Kind::Counted { .. }
            | Kind::Break { .. }
            | Kind::Continue(_)
            | Kind::Assert { .. }
            | Kind::Compare { .. }
            | Kind::GenOp { .. }
            | Kind::Not(_)
            | Kind::MarkMoved(_) | Kind::Undefined(_) => {}
            Kind::Int(0 | 1) => {
                if contains_owner_param(s, node.ty, owner)
                    && !matches!(s.types.get(node.ty), Type::Param { owner: o, .. } if *o == owner)
                {
                    return false;
                }
            }
            Kind::Int(_) | Kind::Real(_) | Kind::Const(_) => {
                if contains_owner_param(s, node.ty, owner) {
                    return false;
                }
            }
            Kind::Call { f: callee, args } => {
                if is_sizeof_or_alignof(s, *callee).is_some() || is_slice_method(s, *callee).is_some() {
                    continue;
                }
                let callee_args = &core.args[args.as_usize_range()];
                let any_param_arg = callee_args.iter().any(|a| match a {
                    Arg::Value(v) => contains_owner_param(s, core.node(*v).ty, owner),
                    Arg::Place(p) => match p.root {
                        Root::Local(l) => contains_owner_param(s, core.locals[l.0 as usize].ty, owner),
                        Root::Param(_) | Root::Global(_) | Root::Expr(_) => true,
                    },
                    Arg::KnownType(t) => contains_owner_param(s, *t, owner),
                    Arg::Type(_) => true,
                    _ => false,
                });
                if any_param_arg || contains_owner_param(s, node.ty, owner) {
                    // Allow generic-to-generic calls when the callee is also DIL-generic-eligible.
                    let Some(crate::types::header::Header::Function(ch)) = s.entities.header(*callee) else {
                        return false;
                    };
                    if generic_param_map(s, *callee, ch).is_none() {
                        return false;
                    }
                    let Some(Ok(callee_core)) = s.cores.get(callee) else {
                        return false;
                    };
                    if !can_lower_generic_core_inner(s, callee_core, *callee, visited) {
                        return false;
                    }
                }
            }
            // `can_call_generic_dil` guarantees all concrete type arguments satisfy `!needs_drop`,
            // so `Kind::Drop` on a `Type::Param` of `owner` is a no-op.
            Kind::Drop { .. } => {}
            // Any other node (including `Kind::Fold`, `Kind::TraitHolds`, `Kind::Ir`, `Kind::OutlinedLoop`,
            // `Kind::Witness*`, `Kind::DropFn`, etc.) may depend on concrete type metadata at lowering time.
            _ => return false,
        }
    }
    true
}

/// Whether everything the body of `f` drops, and everything the generic functions it calls drop, is either a type
/// parameter itself or has no parameter in it.
fn drops_bare_parameters(s: &Session, core: &Body, f: EntityId, visited: &mut SmallVec<[EntityId; 8]>) -> bool {
    if visited.contains(&f) {
        return true;
    }
    visited.push(f);
    let Some(crate::types::header::Header::Function(h)) = s.entities.header(f) else {
        return false;
    };
    let Some(owner) = param_owner(s, f, h) else {
        return false;
    };
    let bare = |ty: TypeId| !contains_owner_param(s, ty, owner) || matches!(s.types.get(ty), Type::Param { .. });
    core.nodes.iter().all(|node| match &node.kind {
        Kind::Drop { ty, .. } => bare(*ty),
        Kind::Call { f: callee, args } if *callee != f => {
            let passes_bare = core.args(*args).iter().all(|a| match a {
                Arg::Value(v) => bare(core.node(*v).ty),
                Arg::KnownType(t) => bare(*t),
                _ => true,
            });
            passes_bare
                && match s.cores.get(callee) {
                    Some(Ok(body)) => match s.entities.header(*callee) {
                        Some(crate::types::header::Header::Function(ch)) if generic_param_map(s, *callee, ch).is_some() => {
                            drops_bare_parameters(s, body, *callee, visited)
                        }
                        _ => true,
                    },
                    _ => true,
                }
        }
        _ => true,
    })
}

/// Collects all direct DIL-generic callees inside `core` whose template `EntityStage::Desugared`
/// has not been computed yet, so the caller can wait on them before checking eligibility.
pub(super) fn missing_generic_callee_cores(
    s: &Session,
    core: &Body,
    f: EntityId,
    out: &mut Vec<EntityId>,
) {
    for node in &core.nodes {
        if let Kind::Call { f: callee, .. } = &node.kind {
            if *callee == f
                || is_sizeof_or_alignof(s, *callee).is_some()
                || is_slice_method(s, *callee).is_some()
            {
                continue;
            }
            if let Some(crate::types::header::Header::Function(ch)) = s.entities.header(*callee)
                && generic_param_map(s, *callee, ch).is_some()
                && s.cores.get(callee).is_none()
                && !out.contains(callee)
            {
                out.push(*callee);
            }
        }
    }
}

/// Call-site eligibility check: whether a concrete call to generic function or extension method `f`
/// with `binders`/`ext` should call the DIL-generic `@f$id` function instead of creating a frontend `InstanceOf`.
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
    if comptime_vm {
        return false;
    }
    let Some(param_map) = generic_param_map(s, f, h) else {
        return false;
    };
    let owner = param_map[0].owner;
    let is_ext = owner != f;
    if is_ext && (!binders.is_empty() || !const_binders.is_empty() || ext.is_empty()) {
        return false;
    }
    if !is_ext && (!ext.is_empty() || (binders.is_empty() && const_binders.is_empty())) {
        return false;
    }
    // Any const_binder passed at the call site must correspond to a value parameter in `param_map`.
    for &(cb_idx, _) in const_binders {
        if !param_map.iter().any(|gp| gp.is_value && gp.dark_index == cb_idx) {
            return false;
        }
    }
    // Check that the template's desugared core is already ready and eligible.
    let Some(Ok(core)) = s.cores.get(&f) else {
        return false;
    };
    if !can_lower_generic_core(s, core, f) {
        return false;
    }
    let usages = param_usages(s, core, f);
    let mut dropped = false;
    // Every parameter must be bound to a concrete non-negative extent (for value params) or
    // concrete, non-ZST, pass-by-value type (for type params).
    for gp in &param_map {
        if gp.is_value {
            let val = if is_ext {
                ext.get(gp.dark_index as usize)
            } else {
                const_binders.iter().find(|&&(i, _)| i == gp.dark_index).map(|(_, v)| v)
            };
            if !matches!(val, Some(CtValue::Int(n)) if *n >= 0) {
                return false;
            }
            continue;
        }
        let ty = if is_ext {
            match ext.get(gp.dark_index as usize) {
                Some(CtValue::Type(t)) => *t,
                _ => return false,
            }
        } else {
            match binders.get(gp.dark_index as usize) {
                Some(Some(t)) => *t,
                _ => return false,
            }
        };
        if !ty.is_valid()
            || matches!(
                s.types.get(ty),
                Type::Unit | Type::Never | Type::Type | Type::Param { .. } | Type::Deferred | Type::Dependent { .. }
            )
        {
            return false;
        }
        if let Some((_, u)) = usages.iter().find(|&&(i, _)| i == gp.dark_index) {
            let is_int = matches!(s.types.get(ty), Type::Int { lanes: 1, .. } | Type::Index { .. });
            let is_float = matches!(s.types.get(ty), Type::Float { lanes: 1, .. });
            if u.uses_bitwise && !is_int {
                return false;
            }
            if u.uses_arith_or_eq && !(is_int || is_float) {
                return false;
            }
            if u.uses_ordered_cmp && !(is_int || is_float) {
                return false;
            }
            if u.uses_checked_arith && !is_float {
                return false;
            }
        }
        if super::types::is_erased_zst(s, ty) {
            return false;
        }
        if super::types::type_pass_by_ptr_with(s, stages, ty, comptime_vm) {
            return false;
        }
        match crate::types::layout::needs_drop_of_ty(s, stages, ty) {
            Ok(needs) => dropped |= needs,
            Err(_) => return false,
        }
    }
    // Also verify every runtime parameter and result type instantiated with `binders`/`ext` is pass-by-value
    // if its pattern mentions a type parameter of `owner`, so the caller's SSA ABI matches `!gen.t<pos>`.
    let mut sub_args = SmallVec::<[CtValue; 4]>::new();
    if is_ext {
        sub_args.extend(ext.iter().cloned());
    } else {
        for b in binders {
            sub_args.push(match b {
                Some(t) => CtValue::Type(*t),
                None => CtValue::Tuple(std::sync::Arc::from([])),
            });
        }
    }
    // a value that needs dropping is dropped through `gen.drop`, which says only a parameter itself
    if dropped && !drops_bare_parameters(s, core, f, &mut SmallVec::new()) {
        return false;
    }
    for p in &h.params {
        if matches!(p.kind, ParamKind::Run) && contains_owner_param(s, p.ty, owner) {
            let mut concrete = crate::types::subst::subst(s, p.ty, owner, &sub_args);
            if !const_binders.is_empty() {
                concrete = crate::types::subst::subst_const(s, concrete, owner, const_binders);
            }
            if super::types::type_pass_by_ptr_with(s, stages, concrete, comptime_vm)
                || (dropped && super::types::param_mode_by_ptr(s, stages, h, p.mode, concrete, comptime_vm))
            {
                return false;
            }
        }
    }
    if let Some(res) = h.result
        && contains_owner_param(s, res, owner)
    {
        let mut concrete = crate::types::subst::subst(s, res, owner, &sub_args);
        if !const_binders.is_empty() {
            concrete = crate::types::subst::subst_const(s, concrete, owner, const_binders);
        }
        if super::types::result_mode_by_ptr_with_mode(s, stages, h, h.result_mode, concrete, comptime_vm) {
            return false;
        }
    }
    true
}
