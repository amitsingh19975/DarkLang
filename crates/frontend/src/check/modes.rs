//! Post-typecheck linear mode & initialization checks (`move`, `out`, uninitialized locals, and projection escapes).
//!
//! Runs once after a function body finishes type checking with zero type errors:
//! - Rejects moving out of borrowed (`in` / `Default` / `inout`) parameters for non-`@copy` types.
//! - Rejects using a non-`@copy` local (or `move` parameter) after moving it, until reassigned or re-initialized via `out`.
//! - Rejects reading an uninitialized `out` parameter or uninitialized local (`x: T`) before first write.
//! - Rejects returning (or falling through) while any `out` parameter remains uninitialized.
//! - Rejects returning a reference to a local variable from an `-> inout T` (or non-copy/pinned `-> in T`) projection.
//!
//! Designed to stay completely frictionless for normal code: primitives, `@copy` types, and normal `in`/`inout` calls
//! incur zero extra ceremony and zero heap allocations when no `out`/uninit/`move` state is tracked.

use crate::check::place::Places;
use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenIndex, TokenKind};
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::errors::diganostic_error::{
    DuplicateDeferredDrop, LinearBranchMismatch, UnconsumedLinear,
};
use smallvec::SmallVec;

use super::SubjectKind;
use super::report::CheckLoc;
use super::side::{CLOSURE_ESCAPE_COPY, ExpandedCode, NodeState, Resolution, Side, SpliceUse};
use super::{Checker, Problem, first};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{
    DropAttr, FnHeader, Header, Mode, ParamKind, ResultRegionResolution, has_explicit_no_copy, is_any_view_type,
    is_copy_with_bounds, is_pinned, is_view_type,
};
use crate::types::layout::{ExplicitDropper, LinearFieldKey, format_explicit_drop_help};
use crate::types::ty::Type;
use crate::units::{EntityStage, Key, Stages, UnitId};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ClosureReqMode {
    In,
    Inout,
    Move,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CaptureKind {
    InBorrow,
    InoutBorrow,
    ByValue,
}

#[derive(Clone, Copy, Debug)]
struct CaptureFact {
    outer_decl: NodeId,
    at: NodeId,
    ty: TypeId,
    kind: CaptureKind,
}

#[derive(Clone, Default)]
struct ClosureSummary {
    req_mode: Option<ClosureReqMode>,
    mut_culprit: Option<NodeId>,
    move_culprit: Option<NodeId>,
    captures: SmallVec<[CaptureFact; 4]>,
    has_any_capture: bool,
}

impl ClosureSummary {
    fn req(&self) -> ClosureReqMode {
        self.req_mode.unwrap_or(ClosureReqMode::In)
    }

    fn bump_mode(&mut self, m: ClosureReqMode, culprit: NodeId) {
        if m > self.req() {
            self.req_mode = Some(m);
        }
        match m {
            ClosureReqMode::Inout if self.mut_culprit.is_none() => self.mut_culprit = Some(culprit),
            ClosureReqMode::Move if self.move_culprit.is_none() => self.move_culprit = Some(culprit),
            _ => {}
        }
    }
}

#[derive(Default)]
struct ClosureTracker {
    summaries: FastMap<NodeId, ClosureSummary>,
    var_closures: FastMap<NodeId, NodeId>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VarState {
    Uninit,
    /// An `out []T` slice parameter whose header `(ptr, len)` is initialized while its elements are uninitialized.
    OutSlice,
    Moved(TokenIndex),
    /// Moved on *some* paths and still live on others (e.g. after `if cond { tx.commit() }` with `defer tx.rollback()`).
    /// Reading/moving again is still an error, while a move-aware deferred drop runs conditionally via a drop flag.
    MaybeMoved(TokenIndex),
}

#[derive(Clone, Debug)]
struct LinearBinding {
    decl: NodeId,
    ty: TypeId,
    /// When `true`, only the individual linear fields in `fields` must be consumed (plain wrapper struct/tuple
    /// with no direct `@drop(.explicit)` of its own, or `self` inside a `@drop` / `@drop(.explicit)` method).
    fields_only: bool,
    /// Direct owned linear fields of `ty` (empty if `ty` is directly `@drop(.explicit)` with no linear fields, or enum/array).
    fields: SmallVec<[(LinearFieldKey, TypeId); 4]>,
}

#[derive(Clone, Copy, Debug)]
struct DeferEntry {
    inner: NodeId,
    /// Present when `defer` is a direct single call to a `@drop(.explicit)` method on `(decl, field_opt)`.
    /// Move-aware deferred drops auto-disarm on paths where the target was already moved (replacing `errdefer`).
    drop_target: Option<(NodeId, Option<LinearFieldKey>)>,
}

/// Concrete type-argument substitution for monomorphized linear checking of a generic function/method.
#[derive(Clone, Default, PartialEq, Eq, Hash, Debug)]
pub(crate) struct LinearSubst {
    pub fn_owner: Option<EntityId>,
    pub fn_args: SmallVec<[CtValue; 4]>,
    pub ext_owner: Option<EntityId>,
    pub ext_args: SmallVec<[CtValue; 4]>,
}

impl LinearSubst {
    pub(crate) fn apply(&self, s: &Session, mut ty: TypeId) -> TypeId {
        if let Some(ext) = self.ext_owner
            && !self.ext_args.is_empty()
        {
            ty = crate::types::subst::subst(s, ty, ext, &self.ext_args);
        }
        if let Some(f) = self.fn_owner
            && !self.fn_args.is_empty()
        {
            ty = crate::types::subst::subst(s, ty, f, &self.fn_args);
        }
        ty
    }
}

/// One monomorphized linear violation found while checking a generic callee instantiation.
#[derive(Clone, Debug)]
pub(crate) struct LinearInstError {
    pub file: FileId,
    pub node: NodeId,
    pub callee: EntityId,
    pub target: Option<String>,
    pub ty_str: String,
    pub reason: String,
    pub help: AnnotatedString,
}

#[derive(Default)]
struct LinearTracker {
    /// Lexical scopes of declared linear bindings (`@drop(.explicit, ...)`).
    scopes: Vec<SmallVec<[LinearBinding; 4]>>,
    /// Deferred statements registered in each lexical scope (parallel to `scopes`, in source order).
    defers: Vec<SmallVec<[DeferEntry; 2]>>,
    /// Enclosing breakable targets `(scope_depth, optional_label, is_loop)` for `break` / `continue`.
    exits: SmallVec<[(usize, Option<dark_lang_common::value_store::IdentifierId>, bool); 4]>,
    /// Generic calls whose concrete type arguments include a linear type, verified after walking the body.
    generic_linear_calls: SmallVec<[(NodeId, EntityId, LinearSubst); 2]>,
}

impl LinearTracker {
    fn has_deferred_drop(&self, decl: NodeId, field: Option<LinearFieldKey>) -> bool {
        self.defers.iter().any(|scope| {
            scope.iter().any(|d| match d.drop_target {
                Some((td, tf)) => td == decl && (tf == field || tf.is_none()),
                None => false,
            })
        })
    }

    fn allows_field_move(&self, decl: NodeId, field: LinearFieldKey) -> bool {
        self.scopes.iter().any(|scope| {
            scope.iter().any(|b| b.decl == decl && b.fields_only && b.fields.iter().any(|&(fk, _)| fk == field))
        })
    }
}

/// Compact inline map backed by `SmallVec`, avoiding heap allocations and hash-table clones on
/// branch/loop forks for `ModeState` (typically 0–4 entries).
#[derive(Clone)]
struct SmallMap<K, V>(SmallVec<[(K, V); 4]>);

impl<K, V> Default for SmallMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self(SmallVec::new())
    }
}

impl<K: PartialEq, V> SmallMap<K, V> {
    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        for (k, v) in &self.0 {
            if k == key {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: K, val: V) {
        for (k, v) in &mut self.0 {
            if *k == key {
                *v = val;
                return;
            }
        }
        self.0.push((key, val));
    }

    #[inline]
    fn insert_if_absent(&mut self, key: K, val: V) {
        if self.get(&key).is_none() {
            self.0.push((key, val));
        }
    }

    #[inline]
    fn remove(&mut self, key: &K) {
        if let Some(pos) = self.0.iter().position(|(k, _)| k == key) {
            self.0.swap_remove(pos);
        }
    }

    #[inline]
    fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        self.0.retain(|(k, v)| f(k, v));
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.0.iter().map(|(k, v)| (k, v))
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[derive(Clone, Default)]
struct ModeState {
    /// Only non-`Init` variables (`Uninit`, `Moved`, or `MaybeMoved`) are stored; absent means initialized and live.
    vars: SmallMap<NodeId, VarState>,
    /// Per-field moved state for wrapper structs/tuples and `self` inside `@drop` / `@drop(.explicit)`.
    moved_fields: SmallMap<(NodeId, LinearFieldKey), VarState>,
    /// Active borrowed views (`view_decl -> owner_decl`, e.g. `v := s.view()` -> `v -> s`).
    view_owners: SmallMap<NodeId, NodeId>,
    /// Active borrowing closures (`closure_decl -> borrowed_decls`): invalidated only on move, not mutation.
    closure_borrows: SmallMap<NodeId, SmallVec<[NodeId; 4]>>,
    /// Borrowed views whose owning container was mutated or moved (`view_decl -> (owner_decl, at_node, is_move)`).
    /// Checked lazily on read (NLL / last-use precise: mutating `s` after the last use of `v` is allowed).
    invalidated_views: SmallMap<NodeId, (NodeId, NodeId, bool)>,
    /// True once control flow has unconditionally exited (`return`, `break`, `continue`, `panic`).
    diverged: bool,
}

impl ModeState {
    #[inline]
    fn clear_decl(&mut self, decl: NodeId) {
        self.vars.remove(&decl);
        if !self.moved_fields.is_empty() {
            self.moved_fields.retain(|&(d, _), _| d != decl);
        }
        if !self.view_owners.is_empty() {
            self.view_owners.remove(&decl);
        }
        if !self.closure_borrows.is_empty() {
            self.closure_borrows.remove(&decl);
        }
        if !self.invalidated_views.is_empty() {
            self.invalidated_views.remove(&decl);
        }
    }

    #[inline]
    fn invalidate_views_of(&mut self, owner: NodeId, at: NodeId, is_move: bool) {
        if !self.view_owners.is_empty() {
            let to_inv: SmallVec<[NodeId; 4]> = self
                .view_owners
                .iter()
                .filter_map(|(&v, &o)| (o == owner && v != owner).then_some(v))
                .collect();
            for v in to_inv {
                if self.invalidated_views.get(&v).is_none() {
                    self.invalidated_views.insert(v, (owner, at, is_move));
                }
            }
        }
        if is_move && !self.closure_borrows.is_empty() {
            let to_inv: SmallVec<[NodeId; 4]> = self
                .closure_borrows
                .iter()
                .filter_map(|(&v, owners)| (v != owner && owners.contains(&owner)).then_some(v))
                .collect();
            for v in to_inv {
                if self.invalidated_views.get(&v).is_none() {
                    self.invalidated_views.insert(v, (owner, at, true));
                }
            }
        }
    }

    #[inline]
    fn merge_var_state(a: Option<VarState>, b: Option<VarState>) -> Option<VarState> {
        match (a, b) {
            (None, None) => None,
            (Some(VarState::Uninit), _) | (_, Some(VarState::Uninit)) => Some(VarState::Uninit),
            (Some(VarState::OutSlice), _) | (_, Some(VarState::OutSlice)) => Some(VarState::OutSlice),
            (Some(VarState::Moved(t)), Some(VarState::Moved(_))) => Some(VarState::Moved(t)),
            (Some(VarState::Moved(t) | VarState::MaybeMoved(t)), None)
            | (None, Some(VarState::Moved(t) | VarState::MaybeMoved(t)))
            | (Some(VarState::MaybeMoved(t)), Some(VarState::Moved(_) | VarState::MaybeMoved(_)))
            | (Some(VarState::Moved(t)), Some(VarState::MaybeMoved(_))) => Some(VarState::MaybeMoved(t)),
        }
    }

    fn merge(a: &ModeState, b: &ModeState) -> ModeState {
        match (a.diverged, b.diverged) {
            (true, true) => ModeState {
                vars: SmallMap::default(),
                moved_fields: SmallMap::default(),
                view_owners: SmallMap::default(),
                closure_borrows: SmallMap::default(),
                invalidated_views: SmallMap::default(),
                diverged: true,
            },
            (true, false) => b.clone(),
            (false, true) => a.clone(),
            (false, false) => {
                if a.vars.is_empty()
                    && b.vars.is_empty()
                    && a.moved_fields.is_empty()
                    && b.moved_fields.is_empty()
                    && a.view_owners.is_empty()
                    && b.view_owners.is_empty()
                    && a.closure_borrows.is_empty()
                    && b.closure_borrows.is_empty()
                    && a.invalidated_views.is_empty()
                    && b.invalidated_views.is_empty()
                {
                    return ModeState::default();
                }
                let mut vars = SmallMap::default();
                for (&decl, &st_a) in a.vars.iter() {
                    if let Some(st) = Self::merge_var_state(Some(st_a), b.vars.get(&decl).copied()) {
                        vars.0.push((decl, st));
                    }
                }
                for (&decl, &st_b) in b.vars.iter() {
                    if a.vars.get(&decl).is_none()
                        && let Some(st) = Self::merge_var_state(None, Some(st_b))
                    {
                        vars.0.push((decl, st));
                    }
                }
                let mut moved_fields = SmallMap::default();
                for (&key, &st_a) in a.moved_fields.iter() {
                    if let Some(st) = Self::merge_var_state(Some(st_a), b.moved_fields.get(&key).copied()) {
                        moved_fields.0.push((key, st));
                    }
                }
                for (&key, &st_b) in b.moved_fields.iter() {
                    if a.moved_fields.get(&key).is_none()
                        && let Some(st) = Self::merge_var_state(None, Some(st_b))
                    {
                        moved_fields.0.push((key, st));
                    }
                }
                let mut view_owners = a.view_owners.clone();
                for (&v, &o) in b.view_owners.iter() {
                    if view_owners.get(&v).is_none() {
                        view_owners.0.push((v, o));
                    }
                }
                let mut closure_borrows = a.closure_borrows.clone();
                for (v, owners) in b.closure_borrows.iter() {
                    if let Some((_, existing)) = closure_borrows.0.iter_mut().find(|(k, _)| k == v) {
                        for &o in owners {
                            if !existing.contains(&o) {
                                existing.push(o);
                            }
                        }
                    } else {
                        closure_borrows.0.push((*v, owners.clone()));
                    }
                }
                let mut invalidated_views = a.invalidated_views.clone();
                for (&v, &info) in b.invalidated_views.iter() {
                    if invalidated_views.get(&v).is_none() {
                        invalidated_views.0.push((v, info));
                    }
                }
                ModeState { vars, moved_fields, view_owners, closure_borrows, invalidated_views, diverged: false }
            }
        }
    }
}

/// Who keeps a value that may not be moved.
#[derive(Clone, Copy)]
enum Borrowed {
    /// A borrowed parameter, by its declaration.
    Param(NodeId),
    /// The value a pattern bound it out of a part of.
    Part,
}

impl<'a> Checker<'a> {
    /// Runs the linear mode, initialization, closure capture/mode, and escape pass on the checked body.
    /// Returns `Err(keys)` if any nominal type/extension header needed for `@drop` / `@drop(.explicit)`
    /// checking has not been built yet so the scheduler can run those headers and resume cleanly.
    pub(super) fn check_modes(&mut self) -> Result<(), SmallVec<[crate::units::Key; 4]>> {
        // Populate generic `where` / param bounds facts so `is_copy_in_fn` recognizes `Copy(T)` / `some Copy`.
        if self.is_generic_fn()
            && let Some(copy_tr) = self.s.well_known.copy_trait
            && let Err(super::Visit::Wait(k)) = self.has_fact(copy_tr, self.s.types.error())
        {
            return Err(smallvec::smallvec![k]);
        }
        // Pre-warm `@drop` / `@drop(.explicit)` metadata for all types referenced in this body so
        // `explicit_drop_of` / `needs_drop_of` never silently miss unbuilt headers under lazy/parallel scheduling.
        // Uses decoupled free functions (never initializes DIL/MLIR `Context`) + lock-free `TypeTable` cache skip.
        let mut wait_keys: SmallVec<[crate::units::Key; 4]> = SmallVec::new();
        {
            let has_any_exp = self.s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed);
            let mut seen_tys: SmallVec<[TypeId; 16]> = SmallVec::new();
            let mut warm = |ty: TypeId| {
                if self.is_primitive_no_drop(ty) {
                    return;
                }
                let nd_cached = self.s.types.cached_prop(ty, crate::types::ty::PROP_NEEDS_DROP).is_some();
                let exp_cached = !has_any_exp
                    || self.s.types.cached_prop(ty, crate::types::ty::PROP_HAS_EXPLICIT_DROP).is_some();
                if nd_cached && exp_cached {
                    return;
                }
                if seen_tys.contains(&ty) {
                    return;
                }
                seen_tys.push(ty);
                if !exp_cached
                    && let Err(crate::types::layout::SizeStop::Wait(k)) =
                        crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, ty)
                    && !wait_keys.contains(&k)
                {
                    wait_keys.push(k);
                }
                if !nd_cached
                    && let Err(crate::types::layout::SizeStop::Wait(k)) =
                        crate::types::layout::needs_drop_of_ty(self.s, self.stages, ty)
                    && !wait_keys.contains(&k)
                {
                    wait_keys.push(k);
                }
            };
            for p in &self.header.params {
                warm(p.ty);
            }
            for idx in self.walk.start..=self.walk.end {
                let nid = NodeId::new(idx as i32);
                if self.side.contains(nid)
                    && let Some(ty) = self.side.ty(nid)
                {
                    warm(ty);
                }
            }
        }
        if !wait_keys.is_empty() {
            return Err(wait_keys);
        }

        let body = NodeId::new(self.walk.end as i32);
        let mut state = ModeState::default();
        let mut closures = ClosureTracker::default();
        let mut linear = LinearTracker::default();
        let mut root_scope: SmallVec<[LinearBinding; 4]> = SmallVec::new();
        let is_mem_forget = self.s.well_known.mem_forget == Some(self.me);
        let is_drop_method = !matches!(self.header.drop_attr, DropAttr::None);
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                let init_state = if Self::is_slice_ty(self.s, p.ty) {
                    VarState::OutSlice
                } else {
                    VarState::Uninit
                };
                state.vars.insert(pnode, init_state);
            } else if p.mode == Mode::Move
                && !is_mem_forget
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                if i == 0 && is_drop_method {
                    // Inside `@drop` or `@drop(.explicit)` on `Self`: `Self`'s own linear obligation is discharged,
                    // but any linear fields of `Self` (e.g. `self.tx`) must STILL be explicitly consumed!
                    let fields = self.linear_fields_of(p.ty);
                    if !fields.is_empty() {
                        root_scope.push(LinearBinding {
                            decl: pnode,
                            ty: p.ty,
                            fields_only: true,
                            fields,
                        });
                    }
                } else if let Some(binding) = self.make_linear_binding(pnode, p.ty) {
                    root_scope.push(binding);
                }
            }
        }
        linear.scopes.push(root_scope);
        linear.defers.push(SmallVec::new());
        self.mode_node(body, &mut state, &mut closures, &mut linear);
        if !state.diverged {
            self.check_out_params_initialized(body, &state);
            let root_vars = linear.scopes[0].clone();
            for b in root_vars.iter().rev() {
                self.check_binding_consumed(b.decl, b, &state, "goes out of scope");
            }
        }
        linear.defers.pop();
        linear.scopes.pop();
        if !self.is_generic_fn() && !linear.generic_linear_calls.is_empty() {
            let mut visited: FastSet<(EntityId, LinearSubst)> = FastSet::default();
            for (call_node, callee, sub) in &linear.generic_linear_calls {
                match check_linear_instance(
                    self.s,
                    self.stages,
                    *callee,
                    sub,
                    Some((self.walk.file, self.side)),
                    &mut visited,
                ) {
                    Ok(errs) => {
                        for e in errs {
                            let cname = self
                                .s
                                .entities
                                .get(e.callee)
                                .name
                                .map(|n| self.s.stores.identifiers().get(n).to_owned())
                                .unwrap_or_else(|| "generic function".to_owned());
                            let mut diag = UnconsumedLinear::diag(
                                e.target.as_deref().unwrap_or(""),
                                &e.ty_str,
                                &e.reason,
                            );
                            let mut msg = AnnotatedString::builder().text("linear value ");
                            if let Some(t) = &e.target {
                                msg = msg.identifier(t.as_str()).text(" ");
                            }
                            msg = msg
                                .text("of type ")
                                .syntax(|s| s.ty(e.ty_str.as_str()))
                                .text(" ")
                                .text(e.reason.as_str())
                                .text(" without being explicitly consumed (in generic instantiation of ")
                                .syntax(|s| s.global(cname.as_str()))
                                .text(")");
                            diag.message = msg.build();
                            let found_lbl = AnnotatedString::builder()
                                .text("instantiates ")
                                .syntax(|s| s.global(cname.as_str()))
                                .text(" with linear type ")
                                .syntax(|s| s.ty(e.ty_str.as_str()))
                                .build();
                            let callee_loc = if e.file == self.walk.file {
                                CheckLoc::Node(e.node)
                            } else {
                                CheckLoc::InFile { file: e.file, node: e.node }
                            };
                            let note_lbl = AnnotatedString::builder()
                                .text("unconsumed linear value in ")
                                .syntax(|s| s.global(cname.as_str()))
                                .text(" here")
                                .build();
                            let call_at = *call_node;
                            let help = e.help;
                            self.emit_mode_diag(call_at, |em| {
                                em.error(CheckLoc::Node(call_at), diag)
                                    .found_at_loc(CheckLoc::Node(call_at), found_lbl)
                                    .note_at_loc(callee_loc, note_lbl)
                                    .help(help)
                                    .emit()
                            });
                        }
                    }
                    Err(mut keys) => {
                        wait_keys.append(&mut keys);
                    }
                }
            }
            if !wait_keys.is_empty() {
                return Err(wait_keys);
            }
        }
        Ok(())
    }

    fn is_generic_fn(&self) -> bool {
        if self.header.has_generic_params {
            return true;
        }
        if let Some(ext) = self.extension
            && let Some(Header::Extension { binders, .. }) = self.s.entities.header(ext)
            && !binders.is_empty()
        {
            return true;
        }
        false
    }

    #[inline]
    fn is_primitive_no_drop(&self, ty: TypeId) -> bool {
        match self.s.types.get(ty) {
            Type::Int { .. }
            | Type::Index { .. }
            | Type::Float { .. }
            | Type::Within { .. }
            | Type::Mask { .. }
            | Type::Ptr { .. }
            | Type::MemRef { .. }
            | Type::Fn { thin: true, .. }
            | Type::Fn { contextless: true, .. }
            | Type::Unit
            | Type::Never
            | Type::Error
            | Type::Type
            | Type::Deferred => true,
            Type::Nominal { entity, .. } => {
                let wk = &self.s.well_known;
                Some(*entity) == wk.ptr
                    || Some(*entity) == wk.slice
                    || Some(*entity) == wk.default_string
                    || Some(*entity) == wk.default_bool
                    || Some(*entity) == wk.key_path
                    || Some(*entity) == wk.field_path
                    || Some(*entity) == wk.case_path
            }
            _ => false,
        }
    }

    #[inline]
    fn has_explicit_drop(&self, ty: TypeId) -> bool {
        if self.is_primitive_no_drop(ty) {
            return false;
        }
        crate::types::layout::has_explicit_drop_ty(self.s, self.stages, ty).unwrap_or(false)
    }

    #[inline]
    fn explicit_drop_of(&self, ty: TypeId) -> Option<(TypeId, SmallVec<[ExplicitDropper; 2]>)> {
        if self.is_primitive_no_drop(ty) {
            return None;
        }
        crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, ty)
            .ok()
            .flatten()
    }

    #[inline]
    fn linear_fields_of(&self, ty: TypeId) -> SmallVec<[(LinearFieldKey, TypeId); 4]> {
        if self.is_primitive_no_drop(ty) {
            return SmallVec::new();
        }
        crate::types::layout::linear_fields_of_ty(self.s, self.stages, ty).unwrap_or_default()
    }

    fn make_linear_binding(&self, decl: NodeId, ty: TypeId) -> Option<LinearBinding> {
        if !self.has_explicit_drop(ty) {
            return None;
        }
        let direct = crate::types::layout::direct_explicit_droppers_of_ty(self.s, self.stages, ty)
            .unwrap_or_default();
        if !direct.is_empty() {
            return Some(LinearBinding { decl, ty, fields_only: false, fields: SmallVec::new() });
        }
        let fields = crate::types::layout::linear_fields_of_ty(self.s, self.stages, ty)
            .unwrap_or_default();
        let fields_only = !fields.is_empty();
        Some(LinearBinding { decl, ty, fields_only, fields })
    }

    #[inline]
    fn needs_drop_of(&self, ty: TypeId) -> bool {
        if self.is_primitive_no_drop(ty) {
            return false;
        }
        crate::types::layout::needs_drop_of_ty(self.s, self.stages, ty).unwrap_or(false)
    }

    /// True if `ty` is trivially copyable in this function's scope (either structurally `Copy`
    /// or bounded by `Copy` via `where Copy(T)`, `$T: Copy`, `some Copy`, or `where T.Info.flags.copy`).
    #[inline]
    fn is_copy_in_fn(&self, ty: TypeId) -> bool {
        if !self.s.types.has_param(ty) {
            return crate::types::header::is_copy(self.s, ty);
        }
        let mut copy_params: SmallVec<[(EntityId, u16); 2]> = SmallVec::new();
        if let Some(copy_tr) = self.s.well_known.copy_trait
            && let Some(facts) = self.walk.facts.as_ref()
        {
            for &(pred, bound_ty) in facts {
                if pred == copy_tr
                    && let Type::Param { owner, index } = *self.s.types.get(bound_ty)
                {
                    copy_params.push((owner, index));
                }
            }
        }
        is_copy_with_bounds(self.s, ty, &copy_params)
    }

    #[inline]
    pub(super) fn needs_owned_move(&self, ty: TypeId) -> bool {
        if self.is_primitive_no_drop(ty) || self.is_copy_in_fn(ty) {
            return false;
        }
        self.has_explicit_drop(ty)
            || self.needs_drop_of(ty)
            || has_explicit_no_copy(self.s, ty)
    }

    /// True for `move self` (parameter 0) inside an `extend T` method (allows extracting fields out of `self`).
    fn is_ext_move_self_param(&self, param_idx: usize) -> bool {
        param_idx == 0 && self.extension.is_some() && h_param_mode(self.header, 0) == Mode::Move
    }

    fn field_key_text(&self, key: LinearFieldKey) -> String {
        match key {
            LinearFieldKey::Named(id) => self.s.stores.identifiers().get(id).to_owned(),
            LinearFieldKey::Tuple(idx) => idx.to_string(),
        }
    }

    /// If `n` is a direct single-hop field/tuple access `x.f` or `x.0` on a local/param `x`,
    /// returns `(decl, field_key, param_idx)`.
    fn direct_field_place(&self, mut n: NodeId) -> Option<(NodeId, LinearFieldKey, Option<usize>)> {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode | K::Ascribe => n = t.child(n, 0),
                _ => break,
            }
        }
        if t.kind(n) != K::Member {
            return None;
        }
        let base = t.child(n, 0);
        let member = t.child(n, 1);
        let (decl, true, param_idx) = self.root_decl(base)? else {
            return None;
        };
        let tok = t.token(member)?;
        let key = match self.tokens.get_kind(tok) {
            crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier => {
                LinearFieldKey::Named(self.tokens.get_identifier(tok))
            }
            crate::syntax::Tok::IntLiteral => {
                let idx: u32 = self.tokens.get_token_text(tok).parse().ok()?;
                LinearFieldKey::Tuple(idx)
            }
            _ => return None,
        };
        Some((decl, key, param_idx))
    }

    fn returns_by_value(&self) -> bool {
        !matches!(self.header.result_mode, Mode::In | Mode::Inout) && self.header.result_mode_binder.is_none()
    }

    fn emit_mode_diag(
        &mut self,
        at_node: NodeId,
        f: impl FnOnce(&dark_lang_diagnostics::emitter::Emitter<'_, CheckLoc>) -> std::io::Result<()>,
    ) {
        let at = self.tree.span(at_node).start_index();
        let _ = self.emit_error::<()>(at, f);
    }

    fn report_unconsumed_linear(
        &mut self,
        at: NodeId,
        decl: Option<NodeId>,
        field: Option<LinearFieldKey>,
        ty: TypeId,
        reason: &str,
    ) {
        let Some((lin_ty, droppers)) = self.explicit_drop_of(ty) else {
            return;
        };
        let ty_str = self.ty_name(lin_ty);
        let target_desc = match (decl, field) {
            (Some(d), Some(fk)) => format!("{}.{}", self.decl_name(d), self.field_key_text(fk)),
            (Some(d), None) => self.decl_name(d),
            (None, _) => ty_str.clone(),
        };
        let mut diag = UnconsumedLinear::diag(
            if decl.is_some() { &target_desc } else { "" },
            &ty_str,
            reason,
        );
        let mut msg = AnnotatedString::builder().text("linear value ");
        if decl.is_some() {
            msg = msg.identifier(target_desc.as_str()).text(" ");
        }
        diag.message = msg
            .text("of type ")
            .syntax(|s| s.ty(ty_str.as_str()))
            .text(" ")
            .text(reason)
            .text(" without being explicitly consumed")
            .build();

        let found_lbl = if decl.is_some() {
            AnnotatedString::builder()
                .identifier(target_desc.as_str())
                .text(" ")
                .text(reason)
                .text(" unconsumed")
                .build()
        } else {
            AnnotatedString::builder()
                .text("linear ")
                .syntax(|s| s.ty(ty_str.as_str()))
                .text(" ")
                .text(reason)
                .build()
        };
        let decl_note = decl.filter(|&d| d != at).map(|d| {
            let name = self.decl_name(d);
            (
                CheckLoc::Node(d),
                AnnotatedString::builder()
                    .identifier(name.as_str())
                    .text(" declared here")
                    .build(),
            )
        });
        let help = format_explicit_drop_help(self.s, self.walk.file, &target_desc, &droppers);
        self.emit_mode_diag(at, |em| {
            let mut b = em
                .error(CheckLoc::Node(at), diag)
                .found_at_loc(CheckLoc::Node(at), found_lbl);
            if let Some((loc, nmsg)) = decl_note {
                b = b.note_at_loc(loc, nmsg);
            }
            b.help(help).emit()
        });
    }

    fn check_binding_consumed(&mut self, at: NodeId, b: &LinearBinding, state: &ModeState, reason: &str) {
        if matches!(state.vars.get(&b.decl), Some(VarState::Moved(_) | VarState::Uninit)) {
            return;
        }
        if b.fields_only {
            for &(fk, fty) in &b.fields {
                if !matches!(state.moved_fields.get(&(b.decl, fk)), Some(VarState::Moved(_) | VarState::Uninit)) {
                    self.report_unconsumed_linear(at, Some(b.decl), Some(fk), fty, reason);
                }
            }
        } else {
            self.report_unconsumed_linear(at, Some(b.decl), None, b.ty, reason);
        }
    }

    /// Detects if a `defer <inner>` body is a direct single call to a `@drop(.explicit)` method on a local/param
    /// (e.g. `defer a.deinit(inout alloc)` or `defer tx.rollback()`), returning `(decl, optional_field_key)`.
    /// Compound `defer { ... }` blocks return `None` so arbitrary side effects are never silently skipped.
    fn detect_deferred_explicit_drop(&self, inner: NodeId) -> Option<(NodeId, Option<LinearFieldKey>)> {
        if !self.s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let t = self.tree;
        let mut cur = inner;
        while t.kind(cur) == K::Paren {
            cur = t.child(cur, 0);
        }
        if t.kind(cur) != K::Call {
            return None;
        }
        let callee = t.child(cur, 0);
        let res = match self.side.res(cur) {
            Resolution::None => self.side.res(callee),
            r => r,
        };
        let Resolution::Entity(f) = res else {
            return None;
        };
        let is_exp = match self.s.entities.header(f) {
            Some(Header::Function(fh)) => matches!(fh.drop_attr, DropAttr::Explicit(_)),
            _ => {
                let ent = self.s.entities.get(f);
                let ftree = self.s.sources.tree(ent.file);
                crate::types::header::parse_explicit_drop_attr(self.s, ent.file, ftree.child(ent.node, 0)).is_some()
            }
        };
        if !is_exp {
            return None;
        }

        // Find the `self` receiver argument (method call `x.close(...)` or UFCS `T.close(x, ...)`).
        let recv = if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            let named_trait = t.kind(base) == K::Name && self.side.res(base) == Resolution::None;
            if matches!(self.side.state(base), NodeState::Done)
                && self.side.ty(base) != Some(self.s.types.type_type())
                && !named_trait
            {
                base
            } else {
                t.nodes(cur).nth(1)?
            }
        } else {
            t.nodes(cur).nth(1)?
        };
        let recv = self.unwrap_call_arg(recv);
        if let Some((decl, true, _)) = self.root_decl(recv) {
            return Some((decl, None));
        }
        None
    }

    fn run_defer_entry(
        &mut self,
        entry: DeferEntry,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let inner = entry.inner;
        if let Some((decl, field_opt)) = entry.drop_target {
            let cur_state = match field_opt {
                None => state.vars.get(&decl).copied(),
                Some(fk) => state.vars.get(&decl).copied().or_else(|| state.moved_fields.get(&(decl, fk)).copied()),
            };
            match cur_state {
                // Definitely moved (e.g. returned in `.ok(...)` or already `.commit()`ed) or uninit -> auto-disarm!
                Some(VarState::Moved(_) | VarState::Uninit | VarState::OutSlice) => return,
                // Conditionally moved -> clear `MaybeMoved` temporarily so the deferred call's other args
                // (`inout alloc`, etc.) are checked cleanly, then mark definitely moved below.
                Some(VarState::MaybeMoved(_)) => match field_opt {
                    None => {
                        state.vars.remove(&decl);
                    }
                    Some(fk) => {
                        state.moved_fields.remove(&(decl, fk));
                    }
                },
                None => {}
            }
        }
        let before = self.walk.problems.len();
        let saved_diverged = state.diverged;
        state.diverged = false;
        let is_block = self.tree.kind(inner) == K::Block;
        if !is_block {
            linear.scopes.push(SmallVec::new());
            linear.defers.push(SmallVec::new());
        }
        self.mode_node(inner, state, closures, linear);
        if !is_block {
            if !state.diverged
                && !matches!(
                    self.tree.kind(inner),
                    K::Var | K::Assign | K::Return | K::Yield | K::Break | K::Continue | K::Defer | K::Discard
                )
                && let Some(sty) = self.expr_type(inner)
                && self.explicit_drop_of(sty).is_some()
                && self.root_decl(inner).is_none()
            {
                self.report_unconsumed_linear(inner, None, None, sty, "is discarded");
            }
            let inner_defers = linear.defers.pop().unwrap_or_default();
            let inner_vars = linear.scopes.pop().unwrap_or_default();
            if !state.diverged {
                for d in inner_defers.into_iter().rev() {
                    self.run_defer_entry(d, state, closures, linear);
                }
                for b in inner_vars.iter().rev() {
                    self.check_binding_consumed(b.decl, b, state, "goes out of scope");
                }
            }
        }
        state.diverged = saved_diverged;
        // Deduplicate mode errors when the same `defer` body runs on multiple exit paths.
        let mut i = before;
        while i < self.walk.problems.len() {
            let at = self.walk.problems[i].0;
            if self.walk.problems[..before].iter().any(|(pa, _)| *pa == at) {
                self.walk.problems.remove(i);
            } else {
                i += 1;
            }
        }
    }

    fn unwind_scopes(
        &mut self,
        at: NodeId,
        from_depth: usize,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
        reason: &str,
    ) {
        let top = linear.scopes.len();
        for depth in (from_depth..top).rev() {
            let defers = linear.defers[depth].clone();
            for d in defers.into_iter().rev() {
                self.run_defer_entry(d, state, closures, linear);
            }
            let vars = linear.scopes[depth].clone();
            for b in vars.iter().rev() {
                self.check_binding_consumed(at, b, state, reason);
            }
        }
    }

    fn resolve_exit_depth(&self, n: NodeId, is_break: bool, linear: &LinearTracker) -> usize {
        let label_node = self.tree.child(n, 0);
        let label = (self.tree.kind(label_node) != K::None)
            .then(|| self.tree.token(label_node).map(|at| self.tokens.get_identifier(at)))
            .flatten();
        if let Some(lbl) = label {
            if let Some(&(depth, _, _)) = linear.exits.iter().rev().find(|&&(_, l, is_loop)| {
                l == Some(lbl) && (is_break || is_loop)
            }) {
                return depth;
            }
        }
        linear
            .exits
            .iter()
            .rev()
            .find(|&&(_, _, is_loop)| is_loop)
            .map(|&(depth, _, _)| depth)
            .unwrap_or(linear.scopes.len())
    }

    fn check_linear_scope_range(
        &mut self,
        at: NodeId,
        from_depth: usize,
        state: &ModeState,
        linear: &LinearTracker,
        reason: &str,
    ) {
        for scope in linear.scopes.iter().skip(from_depth).rev() {
            for b in scope.iter().rev() {
                self.check_binding_consumed(at, b, state, reason);
            }
        }
    }

    fn check_linear_branch_mismatch(
        &mut self,
        at: NodeId,
        a: &ModeState,
        b: &ModeState,
        linear: &LinearTracker,
    ) {
        if a.diverged || b.diverged {
            return;
        }
        let report_mismatch = |this: &mut Self,
                               decl: NodeId,
                               field: Option<LinearFieldKey>,
                               ty: TypeId,
                               tok: TokenIndex| {
            let Some((lin_ty, droppers)) = this.explicit_drop_of(ty) else {
                return;
            };
            let target_desc = match field {
                Some(fk) => format!("{}.{}", this.decl_name(decl), this.field_key_text(fk)),
                None => this.decl_name(decl),
            };
            let ty_str = this.ty_name(lin_ty);
            let decl_name = this.decl_name(decl);
            let mut diag = LinearBranchMismatch::diag(&target_desc, &ty_str);
            diag.message = AnnotatedString::builder()
                .text("linear value ")
                .identifier(target_desc.as_str())
                .text(" of type ")
                .syntax(|s| s.ty(ty_str.as_str()))
                .text(" is consumed on one branch but not another")
                .build();
            let found_lbl = AnnotatedString::builder()
                .identifier(target_desc.as_str())
                .text(" is consumed on only some branches")
                .build();
            let decl_note = AnnotatedString::builder()
                .identifier(decl_name.as_str())
                .text(" declared here")
                .build();
            let moved_note = AnnotatedString::builder()
                .identifier(target_desc.as_str())
                .text(" consumed on this branch")
                .build();
            let drop_help = format_explicit_drop_help(this.s, this.walk.file, &target_desc, &droppers);
            let help = AnnotatedString::builder()
                .text("consume ")
                .identifier(target_desc.as_str())
                .text(" on every branch, register a fallback ")
                .syntax(|s| s.keyword("defer"))
                .text(", or ")
                .extend(drop_help)
                .build();
            this.emit_mode_diag(at, |em| {
                em.error(CheckLoc::Node(at), diag)
                    .found_at_loc(CheckLoc::Node(at), found_lbl)
                    .note_at_loc(CheckLoc::Node(decl), decl_note)
                    .note_at_loc(CheckLoc::Token(tok), moved_note)
                    .help(help)
                    .emit()
            });
        };
        for scope in &linear.scopes {
            for bnd in scope {
                let sa = a.vars.get(&bnd.decl).copied();
                let sb = b.vars.get(&bnd.decl).copied();
                if bnd.fields_only {
                    // Check each linear field independently (whole-var move on a branch covers all fields).
                    for &(fk, fty) in &bnd.fields {
                        if linear.has_deferred_drop(bnd.decl, Some(fk)) {
                            continue;
                        }
                        let fa = sa.or_else(|| a.moved_fields.get(&(bnd.decl, fk)).copied());
                        let fb = sb.or_else(|| b.moved_fields.get(&(bnd.decl, fk)).copied());
                        let moved_tok = match (fa, fb) {
                            (None, Some(VarState::Moved(tok) | VarState::MaybeMoved(tok)))
                            | (Some(VarState::Moved(tok) | VarState::MaybeMoved(tok)), None) => Some(tok),
                            _ => None,
                        };
                        if let Some(tok) = moved_tok {
                            report_mismatch(self, bnd.decl, Some(fk), fty, tok);
                        }
                    }
                } else {
                    if linear.has_deferred_drop(bnd.decl, None) {
                        continue;
                    }
                    let moved_tok = match (sa, sb) {
                        (None, Some(VarState::Moved(tok) | VarState::MaybeMoved(tok)))
                        | (Some(VarState::Moved(tok) | VarState::MaybeMoved(tok)), None) => Some(tok),
                        _ => None,
                    };
                    if let Some(tok) = moved_tok {
                        report_mismatch(self, bnd.decl, None, bnd.ty, tok);
                    }
                }
            }
        }
    }

    /// Marks `expr` as moved when ownership is transferred (e.g. `return`, `let`, `=`, struct/tuple/array/enum init).
    /// Whose value `decl` is, if not its own: a borrowed parameter's (the parameter itself, or a name a pattern bound
    /// out of it), or that of the place a pattern bound it out of.
    fn borrowed_from(&self, decl: NodeId, param_idx: Option<usize>) -> Option<Borrowed> {
        if let Some(pi) = param_idx {
            return matches!(h_param_mode(self.header, pi), Mode::Default | Mode::In | Mode::Inout)
                .then_some(Borrowed::Param(decl));
        }
        // `result` in a `post` clause only looks at what is being returned
        if self.tree.kind(decl) == K::ResultName {
            return Some(Borrowed::Param(decl));
        }
        let (_, subject, SubjectKind::Match | SubjectKind::Is | SubjectKind::Failure) = self.pattern_subject_of(decl)? else {
            return None;
        };
        if let Some((from, _, pi)) = self.root_decl(subject)
            && let Some(borrowed) = self.borrowed_from(from, pi)
        {
            return Some(borrowed);
        }
        // a linear scrutinee is moved into the `match`, which is checked where it is moved
        let linear = self.expr_type(subject).is_some_and(|ty| self.explicit_drop_of(ty).is_some());
        (!linear && (self.places().is_part(subject) || self.global_root(subject).is_some())).then_some(Borrowed::Part)
    }

    fn global_move(&mut self, at: NodeId, name: &str) {
        let err = Problem::BadArgMode(format!("cannot move out of global `{name}`"))
            .help("use it where it is, or call `.clone()` if its type implements `Clone`");
        self.mode_error(at, err);
    }

    /// The name of the global `n` is, or is a part of. A global is never moved from: whatever reads it next would find
    /// what was taken.
    fn global_root(&self, mut n: NodeId) -> Option<String> {
        let t = self.tree;
        loop {
            if let Resolution::Entity(e) = self.side.res(n)
                && self.s.entities.get(e).kind == crate::units::entity::EntityKind::Variable
            {
                let name = self.s.entities.get(e).name?;
                return Some(self.s.stores.identifiers().get(name).to_owned());
            }
            if !matches!(t.kind(n), K::Paren | K::Member | K::Index) {
                return None;
            }
            n = t.child(n, 0);
        }
    }

    /// Whether `decl` names a parameter of a closure or inline `fn` that is only lent to it: the caller keeps the value
    /// and drops it, so the body can't take it. `move` and `out` parameters are the body's own.
    fn is_borrowed_closure_param(&self, decl: NodeId) -> bool {
        let t = self.tree;
        let owns = |c: NodeId| {
            matches!(t.kind(c), K::Mode | K::WithMode)
                && t.token(c).map(|m| self.tokens.get_identifier(m)).is_some_and(|m| m == self.s.common.move_ || m == self.s.common.out)
        };
        match t.kind(decl) {
            K::Param | K::VariadicParam if !self.param_nodes.contains(&decl) => {
                // (`move` written on it, or taken because the function type the closure is written for takes it)
                !t.nodes(decl).any(owns)
                    && !self.walk.closure_moves.iter().any(|(&closure, &moves)| {
                        t.nodes(t.child(closure, 1)).position(|p| p == decl).is_some_and(|i| i < 64 && moves & (1 << i) != 0)
                    })
            }
            K::PatBind => {
                // a binding of the pattern in `|...|`, not one a `match` or a `:=` makes
                // the tree is in post order: the first later nodes that reach back to `decl` are its ancestors
                let ancestors = (decl.index() + 1..=self.walk.end)
                    .map(|i| NodeId::new(i as i32))
                    .filter(|&n| super::first(t, n).index() <= decl.index());
                let mut in_closure_params = false;
                for p in ancestors {
                    match t.kind(p) {
                        K::ClosureParam => {
                            in_closure_params = true;
                            break;
                        }
                        K::Closure | K::Block | K::Fn => break,
                        _ => {}
                    }
                }
                in_closure_params && !owns(t.child(decl, 0))
            }
            _ => false,
        }
    }

    /// The closure body from `lo` to `hi` moves `expr`: refused when that is (part of) a parameter only lent to it.
    fn check_lent_move(&mut self, expr: NodeId, lo: usize, hi: usize) {
        let t = self.tree;
        let mut inner = expr;
        while matches!(t.kind(inner), K::Paren | K::Ascribe) {
            inner = t.child(inner, 0);
        }
        // a view of the value only reads it
        if self.side.view_coerce(expr).is_some() || self.side.view_coerce(inner).is_some() {
            return;
        }
        if !self.expr_type(inner).is_some_and(|ty| self.needs_owned_move(ty)) {
            return;
        }
        let mut root = inner;
        while matches!(t.kind(root), K::Paren | K::Member | K::Index) {
            root = t.child(root, 0);
        }
        let name = if let Some(&super::PosOwner::Block { index, .. }) = self.walk.pos_owners.get(&root) {
            Some(format!("${index}"))
        } else {
            self.resolve_decl_for_capture(root)
                .map(|(decl, _, _)| decl)
                .filter(|&d| d.index() >= lo && d.index() <= hi && self.is_borrowed_closure_param(d))
                .map(|d| self.decl_name(d))
        };
        if let Some(name) = name {
            self.lent_move_error(expr, &name);
        }
    }

    fn lent_move_error(&mut self, at: NodeId, name: &str) {
        let err = Problem::BadArgMode(format!("cannot move out of borrowed parameter `{name}`"))
            .help("its caller keeps the value: call `.clone()` if the type implements `Clone`");
        self.mode_error(at, err);
    }

    fn places(&self) -> Places<'_> {
        Places { s: self.s, tree: self.tree, tokens: self.tokens, side: &self.side, header: self.header }
    }

    /// Whether `n` is a `??` of a value that stays where it is: one that is, or comes from, a borrowed parameter, or
    /// the place a projection gives.
    fn is_borrowed_coalesce(&self, n: NodeId) -> bool {
        let t = self.tree;
        if !t.is_coalesce(self.tokens, n) {
            return false;
        }
        let lhs = t.child(n, 0);
        match self.root_decl(lhs) {
            Some((decl, _, param_idx)) => self.borrowed_from(decl, param_idx).is_some(),
            None => self.places().is_part(lhs),
        }
    }

    /// Whether `n` is a `match` of a borrowed value whose arms give parts of it: each leaves, or gives what its pattern
    /// bound. One with a new value in some arm owns that value, so its other arms may not hand out borrowed ones.
    fn is_borrowed_match(&self, n: NodeId) -> bool {
        let t = self.tree;
        if t.builtin_form(n) != Some(BuiltinForm::Match) {
            return false;
        }
        let captures: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        let [subject, arms] = captures[..] else { return false };
        let borrowed = |e: NodeId| self.root_decl(e).is_some_and(|(decl, _, pi)| self.borrowed_from(decl, pi).is_some());
        if !borrowed(subject) {
            return false;
        }
        let mut gives = false;
        let each_borrows = t.nodes(arms).all(|arm| {
            let Some(mut body) = t.nodes(arm).last() else { return false };
            if self.expr_type(body) == Some(self.s.types.never()) {
                return true;
            }
            while t.kind(body) == K::Block {
                let Some(tail) = t.nodes(body).last() else { return false };
                body = tail;
            }
            gives = true;
            borrowed(body)
        });
        each_borrows && gives
    }

    /// A function named as a value. A `fn` type has no result mode, so a call through it would own what a projection
    /// only lends.
    fn check_projection_value(&mut self, n: NodeId, f: EntityId) {
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return;
        };
        let result = match self.side.ty(n).map(|ty| self.s.types.get(ty)) {
            Some(Type::Fn { result, .. }) => Some(*result),
            _ => h.result,
        };
        if self.places().projects(n, f) == Some(true) && result.is_some_and(|ty| self.needs_owned_move(ty)) {
            let err = Problem::BadArgMode("a projection can't be a function value yet".to_string())
                .help("call it where it is needed: `{ |x| use(first(x)) }`");
            self.mode_error(n, err);
        }
    }

    fn is_borrowed_struct_field(&self, struct_lit: NodeId, field_init: NodeId) -> bool {
        let Some(ty) = self.expr_type(struct_lit) else {
            return false;
        };
        let Type::Nominal { entity, .. } = *self.s.types.get(ty) else {
            return false;
        };
        let Some(Header::Record(rec)) = self.s.entities.header(entity) else {
            return false;
        };
        let fname_node = self.tree.child(field_init, 0);
        let Some(tok) = self.tree.token(fname_node) else {
            return false;
        };
        let name = self.tokens.get_identifier(tok);
        rec.fields
            .iter()
            .find(|f| f.name == name)
            .is_some_and(|f| matches!(f.mode, Mode::In | Mode::Inout))
    }

    fn borrowed_move(&mut self, from: Borrowed, at: NodeId) {
        match from {
            Borrowed::Param(decl) if self.tree.kind(decl) == K::ResultName => {
                let err = Problem::BadArgMode("cannot move `result` in a `post` condition: the function still returns it".to_string())
                    .help("read it (`result.len()`), or pass it to an `in` parameter");
                self.mode_error(at, err);
            }
            Borrowed::Param(decl) => {
                let name = self.decl_name(decl);
                let err = Problem::BadArgMode(format!("cannot move out of borrowed parameter `{name}`"))
                    .help(format!("change parameter `{name}` to `move`, or call `.clone()` if its type implements `Clone`"));
                self.mode_error(at, err);
            }
            Borrowed::Part => self.part_move(at),
        }
    }

    /// A move at `at` of a part of a value, which something else still owns.
    fn part_move(&mut self, at: NodeId) {
        let err = Problem::BadArgMode("cannot move out of what is part of a value that keeps it".to_string())
            .help("use it where it is, or call `.clone()` if its type implements `Clone`");
        self.mode_error(at, err);
    }

    fn mark_expr_moved(&mut self, expr: NodeId, at_node: NodeId, state: &mut ModeState, linear: &LinearTracker) {
        let t = self.tree;
        let mut inner = expr;
        loop {
            match t.kind(inner) {
                K::Paren | K::WithMode | K::Ascribe => inner = t.child(inner, 0),
                _ => break,
            }
        }
        // a macro call that gives one of its arguments gives it up as the argument itself would
        if t.kind(inner) == K::Call {
            let given = match self.side.expansion(inner) {
                Some(ExpandedCode::Quote(q)) => q.value,
                Some(&ExpandedCode::CallerNode(a)) => Some(a),
                _ => None,
            };
            if let Some(given) = given {
                return self.mark_expr_moved(given, at_node, state, linear);
            }
        }
        if self.side.view_coerce(expr).is_some()
            || self.side.view_coerce(inner).is_some()
            || matches!(
                self.side.dyn_op(expr),
                Some(crate::check::side::DynInfo::Coerce { owned: false, .. } | crate::check::side::DynInfo::Upcast { .. })
            )
            || matches!(
                self.side.dyn_op(inner),
                Some(crate::check::side::DynInfo::Coerce { owned: false, .. } | crate::check::side::DynInfo::Upcast { .. })
            )
        {
            return;
        }
        let Some(ty) = self.expr_type(inner) else {
            return;
        };
        if !self.needs_owned_move(ty) {
            return;
        }
        if let Some(name) = self.global_root(inner) {
            self.global_move(at_node, &name);
            return;
        }
        let Some((decl, is_whole, param_idx)) = self.root_decl(inner) else {
            if self.places().is_part(inner) {
                self.part_move(at_node);
            }
            return;
        };
        if let Some(from) = self.borrowed_from(decl, param_idx) {
            self.borrowed_move(from, at_node);
            return;
        }
        let tok = t.span(at_node).start_index();
        if is_whole {
            state.vars.insert(decl, VarState::Moved(tok));
        } else if let Some((fdecl, fk, _)) = self.direct_field_place(inner)
            && (linear.allows_field_move(fdecl, fk) || param_idx.is_some_and(|pi| self.is_ext_move_self_param(pi)))
        {
            state.moved_fields.insert((fdecl, fk), VarState::Moved(tok));
        } else if !param_idx.is_some_and(|pi| self.is_ext_move_self_param(pi)) {
            let name = self.decl_name(decl);
            let err = Problem::BadArgMode(format!("cannot move out of field of `{name}`"))
                .help(format!("move `{name}` as a whole, or add a `move self` method to extract the field"));
            self.mode_error(at_node, err);
        }
    }

    fn collect_linear_pattern_bindings(
        &mut self,
        pat: NodeId,
        scope: &mut SmallVec<[LinearBinding; 4]>,
    ) {
        let t = self.tree;
        match t.kind(pat) {
            K::PatBind => {
                if let Some(ty) = self.side.ty(pat)
                    && !scope.iter().any(|b| b.decl == pat)
                    && let Some(binding) = self.make_linear_binding(pat, ty)
                {
                    scope.push(binding);
                }
            }
            K::Wildcard => {
                if let Some(ty) = self.side.ty(pat)
                    && self.explicit_drop_of(ty).is_some()
                {
                    self.report_unconsumed_linear(pat, None, None, ty, "is ignored by `_`");
                }
            }
            K::PatVariant | K::PatOr => {
                let subs: SmallVec<[NodeId; 4]> = t.nodes(pat).collect();
                for sub in subs {
                    self.collect_linear_pattern_bindings(sub, scope);
                }
            }
            _ => {}
        }
    }

    pub(super) fn mode_error(&mut self, n: NodeId, p: Problem) {
        let at = self.tree.span(n).start_index();
        self.walk.problems.push((at, p));
    }

    fn decl_name(&self, decl: NodeId) -> String {
        let t = self.tree;
        match t.kind(decl) {
            K::Var => {
                let name = t.child(decl, 1);
                if t.kind(name) == K::Name {
                    return self.text(name);
                }
            }
            K::Param | K::VariadicParam => {
                let name = t.child(decl, 2);
                if t.kind(name) == K::Name {
                    return self.text(name);
                }
            }
            K::PatBind => {
                let name = t.child(decl, 1);
                if t.kind(name) == K::Name {
                    return self.text(name);
                }
            }
            _ => {}
        }
        self.text(decl)
    }

    /// Resolves a variable/field/index expression `n` back to `(decl_node, is_whole_var, enclosing_param_index)`.
    fn root_decl(&self, mut n: NodeId) -> Option<(NodeId, bool, Option<usize>)> {
        let t = self.tree;
        let mut is_whole = true;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                // `r ?? ...` and `match r { ... }` of a borrowed `r` are a part of `r`, as a field of it is: read in place,
                // never moved out
                K::Binary if self.is_borrowed_coalesce(n) => {
                    is_whole = false;
                    n = t.child(n, 0);
                }
                K::Form if self.is_borrowed_match(n) => {
                    is_whole = false;
                    n = t.child(n, 0);
                }
                K::Member | K::Index => {
                    is_whole = false;
                    n = t.child(n, 0);
                }
                // a macro call that gives one of its arguments is that argument
                K::Call if let Some(ExpandedCode::Quote(q)) = self.side.expansion(n) && let Some(given) = q.value => {
                    n = given;
                }
                _ => break,
            }
        }
        if t.kind(n) != K::Name {
            return None;
        }
        let (decl, param_idx) = match self.side.res(n) {
            Resolution::Local(d) => (d, None),
            Resolution::Param(i) => {
                let idx = i as usize;
                (*self.param_nodes.get(idx)?, Some(idx))
            }
            _ => {
                let at = t.token(n)?;
                if !self.tokens.get_kind(at).is_identifier() {
                    return None;
                }
                let d = t.local(self.tokens.get_identifier(at), n)?;
                let pidx = self.param_nodes.iter().position(|&p| p == d);
                (d, pidx)
            }
        };
        Some((decl, is_whole, param_idx))
    }

    fn side_ty_any(&self, n: NodeId) -> Option<TypeId> {
        if self.side.contains(n) {
            return self.side.ty(n);
        }
        for outer in self.outer_sides.iter().rev() {
            if outer.contains(n) {
                return outer.ty(n);
            }
        }
        None
    }

    fn expr_type(&self, mut n: NodeId) -> Option<TypeId> {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        // `K::Name` carries placeholder `()` in `side.ty` on the fast walk; always read its declaration's real type first!
        if t.kind(n) == K::Name
            && let Some((decl, true, param_idx)) = self.root_decl(n)
        {
            if let Some(idx) = param_idx {
                return self.header.params.get(idx).map(|p| p.ty);
            }
            if let Some(ty) = self.side_ty_any(decl) {
                return Some(ty);
            }
        }
        self.side_ty_any(n)
    }

    /// "cannot read uninitialized `x`": the read says what is wrong (not the generic mode label), a
    /// note marks where `x` was declared without a value, and the help lists the ways to give it one.
    fn uninit_read_problem(&self, decl: NodeId, name: &str, out_slice: bool) -> Problem {
        let t = self.tree;
        let (msg, label) = if out_slice {
            (
                format!("cannot read uninitialized `out` slice `{name}`"),
                format!("`{name}` is read here, but its elements were not all written yet"),
            )
        } else {
            (
                format!("cannot read uninitialized `{name}`"),
                format!("`{name}` is read here before it has been given a value"),
            )
        };
        let mut p = Problem::BadArgMode(msg).found_label(crate::report::rich_text(&label));
        let name_idx = match t.kind(decl) {
            K::Param | K::VariadicParam => 2,
            _ => 1,
        };
        if let Some(name_node) = t.nodes(decl).nth(name_idx)
            && let Some(tok) = t.token(name_node)
        {
            let note = if t.kind(decl) == K::Param {
                format!("`{name}` is an `out` parameter: it has no value until it is assigned")
            } else {
                format!("`{name}` is declared here without a value")
            };
            p = p.note(tok, note);
        }
        if !out_slice {
            p = p.help(format!(
                "give `{name}` a value before this read: initialize it where it is declared, assign `{name} = ...`, or pass `&{name}` to an `out` parameter"
            ));
        }
        p
    }

    fn check_readable(&mut self, n: NodeId, decl: NodeId, state: &ModeState) {
        if let Some(&vs) = state.vars.get(&decl) {
            let name = self.decl_name(decl);
            match vs {
                VarState::Uninit => {
                    if !self.in_unsafe(n) {
                        let p = self.uninit_read_problem(decl, &name, false);
                        self.mode_error(n, p);
                    }
                }
                VarState::OutSlice => {
                    if !self.in_unsafe(n) {
                        let p = self
                            .uninit_read_problem(decl, &name, true)
                            .help(format!(
                                "write elements via `{name}[i] = ...`, pass `out {name}` to another `out` slice parameter, or convert the initialized prefix inside `unsafe`"
                            ));
                        self.mode_error(n, p);
                    }
                }
                // (a use after a move is `check_moves`'s to report)
                VarState::Moved(_) | VarState::MaybeMoved(_) => {}
            }
            return;
        }
        if let Some(&(owner, at_node, is_move)) = state.invalidated_views.get(&decl) {
            let name = self.decl_name(decl);
            let owner_name = self.decl_name(owner);
            let action = if is_move { "moved" } else { "mutated" };
            let p = Problem::BadArgMode(format!(
                "cannot use borrowed view `{name}` after `{owner_name}` was {action}"
            ))
            .note(
                self.tree.span(at_node).start_index(),
                format!("`{owner_name}` was {action} here while `{name}` still borrows it"),
            )
            .help(format!(
                "finish using `{name}` before `{owner_name}` is {action}, or clone `{owner_name}` first"
            ));
            self.mode_error(n, p);
            return;
        }
    }

    fn check_field_readable(&mut self, n: NodeId, decl: NodeId, state: &ModeState) {
        if let Some(&vs) = state.vars.get(&decl) {
            let name = self.decl_name(decl);
            match vs {
                VarState::Uninit => {
                    if !self.in_unsafe(n) {
                        let p = self.uninit_read_problem(decl, &name, false);
                        self.mode_error(n, p);
                    }
                }
                VarState::OutSlice => {
                    if !self.in_unsafe(n) {
                        let p = self
                            .uninit_read_problem(decl, &name, true)
                            .help(format!(
                                "write elements via `{name}[i] = ...`, pass `out {name}` to another `out` slice parameter, or convert the initialized prefix inside `unsafe`"
                            ));
                        self.mode_error(n, p);
                    }
                }
                // (a use after a move is `check_moves`'s to report)
                VarState::Moved(_) | VarState::MaybeMoved(_) => {}
            }
            return;
        }
    }

    fn check_out_params_initialized(&mut self, at_node: NodeId, state: &ModeState) {
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
                && state.vars.get(&pnode) == Some(&VarState::Uninit)
            {
                let name = self.s.stores.identifiers().get(p.name).to_owned();
                let decl_tok = self.tree.span(pnode).start_index();
                let err = Problem::BadArgMode(format!("`out` parameter `{name}` must be initialized before returning"))
                    .note(decl_tok, format!("`{name}` is declared `out` here"))
                    .help(format!("assign `{name} = ...` or pass `&{name}` to an `out` parameter on all return paths"));
                self.mode_error(at_node, err);
            }
        }
    }

    fn is_static_view_root(&self, n: NodeId) -> bool {
        let t = self.tree;
        match t.kind(n) {
            K::Str => true,
            K::Name => matches!(
                self.side.res(n),
                Resolution::Entity(e)
                    if matches!(
                        self.s.entities.get(e).kind,
                        crate::units::entity::EntityKind::Constant | crate::units::entity::EntityKind::Variable
                    )
            ),
            _ => false,
        }
    }

    fn check_view_value_escape(&mut self, val_node: NodeId, report_at: NodeId, res_ty: TypeId, depth: u8) -> bool {
        let t = self.tree;
        let mut cur = val_node;
        loop {
            match t.kind(cur) {
                K::Paren | K::WithMode => cur = t.child(cur, 0),
                _ => break,
            }
        }
        let is_any_view = is_any_view_type(self.s, res_ty);

        // 1. Implicit `View` coercion on the returned expression (`Any -> AnyView`, `String -> str`, `Vec -> Slice`, etc.).
        if self.side.view_coerce(cur).is_some() {
            if let Some((decl, _, param_idx)) = self.root_decl(cur) {
                if param_idx.is_none() && t.kind(decl) == K::Var {
                    let name = self.decl_name(decl);
                    let err = Problem::BadArgMode(format!(
                        "cannot return borrowed view of local variable `{name}`"
                    ))
                    .help(if is_any_view {
                        "return an owned `Any` instead, or borrow from a parameter"
                    } else {
                        "return the owned value instead, or borrow from a parameter"
                    });
                    self.mode_error(report_at, err);
                    return true;
                }
                if let Some(pi) = param_idx
                    && h_param_mode(self.header, pi) == Mode::Move
                {
                    let name = self.decl_name(decl);
                    let err = Problem::BadArgMode(format!(
                        "cannot return borrowed view of `move` parameter `{name}`"
                    ))
                    .help(format!(
                        "change parameter `{name}` to `in` (or default read-only), or return the owned value instead"
                    ));
                    self.mode_error(report_at, err);
                    return true;
                }
                return false;
            }
            if !self.is_static_view_root(cur) {
                let err = Problem::BadArgMode("cannot return borrowed view of temporary value".to_string()).help(
                    if is_any_view {
                        "return `Any` instead of `AnyView`, or borrow from a parameter"
                    } else {
                        "return the owned value instead, or bind it in the caller and pass it as a parameter"
                    },
                );
                self.mode_error(report_at, err);
                return true;
            }
            return false;
        }

        // 2. Direct call to `AnyView.of(...)` / `Any.view(...)` or `.asView()` borrowing a local/temporary/`move` param.
        if t.kind(cur) == K::Call {
            let callee = t.child(cur, 0);
            let res = match self.side.res(cur) {
                Resolution::None => self.side.res(callee),
                r => r,
            };
            let is_any_view_ctor = matches!(
                res,
                Resolution::Entity(e)
                    if Some(e) == self.s.well_known.any_view || Some(e) == self.s.well_known.any_view_of
            );
            if is_any_view_ctor {
                if let Some(raw_arg) = t.nodes(cur).nth(1) {
                    let arg = self.unwrap_call_arg(raw_arg);
                    if let Some((decl, _, param_idx)) = self.root_decl(arg) {
                        if param_idx.is_none() && t.kind(decl) == K::Var {
                            let name = self.decl_name(decl);
                            let err = Problem::BadArgMode(format!(
                                "cannot return `AnyView` borrowing local variable `{name}`"
                            ))
                            .help(format!(
                                "return an owned `Any` via `Any.new(move {name})` instead, or borrow from a parameter"
                            ));
                            self.mode_error(report_at, err);
                            return true;
                        }
                        if let Some(pi) = param_idx {
                            let pmode = h_param_mode(self.header, pi);
                            if pmode == Mode::Move {
                                let name = self.decl_name(decl);
                                let err = Problem::BadArgMode(format!(
                                    "cannot return `AnyView` borrowing `move` parameter `{name}`"
                                ))
                                .help(format!(
                                    "change parameter `{name}` to `in` (or `inout`), or return `Any` via `Any.new(move {name})`"
                                ));
                                self.mode_error(report_at, err);
                                return true;
                            }
                            if let Some(p) = self.header.params.get(pi)
                                && !self.s.types.has_param(p.ty)
                                && !crate::lower::types::param_mode_by_ptr(
                                    self.s,
                                    self.stages,
                                    self.header,
                                    pmode,
                                    p.ty,
                                    false,
                                )
                            {
                                let name = self.decl_name(decl);
                                let err = Problem::BadArgMode(format!(
                                    "cannot return `AnyView` borrowing by-value parameter `{name}`"
                                ))
                                .help(format!(
                                    "parameter `{name}` is passed by value; take `inout {name}` or return an owned `Any` via `Any.new({name})`"
                                ));
                                self.mode_error(report_at, err);
                                return true;
                            }
                        }
                    } else if !self.is_static_view_root(arg) {
                        let err =
                            Problem::BadArgMode("cannot return `AnyView` borrowing temporary value".to_string()).help(
                                "return an owned `Any` via `Any.new(...)` instead, or borrow from a parameter",
                            );
                        self.mode_error(report_at, err);
                        return true;
                    }
                }
                return false;
            }
            // Explicit `x.asView()` method call on a local, temporary, or `move` parameter.
            if t.kind(callee) == K::Member
                && t.token(t.child(callee, 1))
                    .is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.as_view)
            {
                let base = self.unwrap_call_arg(t.child(callee, 0));
                if let Some((decl, _, param_idx)) = self.root_decl(base) {
                    if param_idx.is_none() && t.kind(decl) == K::Var {
                        let name = self.decl_name(decl);
                        let err = Problem::BadArgMode(format!(
                            "cannot return borrowed view of local variable `{name}`"
                        ))
                        .help(if is_any_view {
                            "return an owned `Any` instead, or borrow from a parameter"
                        } else {
                            "return the owned value instead, or borrow from a parameter"
                        });
                        self.mode_error(report_at, err);
                        return true;
                    }
                    if let Some(pi) = param_idx
                        && h_param_mode(self.header, pi) == Mode::Move
                    {
                        let name = self.decl_name(decl);
                        let err = Problem::BadArgMode(format!(
                            "cannot return borrowed view of `move` parameter `{name}`"
                        ))
                        .help(format!(
                            "change parameter `{name}` to `in` (or default read-only), or return the owned value instead"
                        ));
                        self.mode_error(report_at, err);
                        return true;
                    }
                } else if !self.is_static_view_root(base) {
                    let err = Problem::BadArgMode("cannot return borrowed view of temporary value".to_string()).help(
                        if is_any_view {
                            "return `Any` instead of `AnyView`, or borrow from a parameter"
                        } else {
                            "return the owned value instead, or bind it in the caller and pass it as a parameter"
                        },
                    );
                    self.mode_error(report_at, err);
                    return true;
                }
                return false;
            }
        }

        // 3. Local variable holding a view (`v := AnyView.of(x); return v` or `v: AnyView = a; return v`).
        if depth < 4
            && let Some((decl, true, None)) = self.root_decl(cur)
            && t.kind(decl) == K::Var
        {
            let init = t.child(decl, 3);
            if init.is_valid() && t.kind(init) != K::None {
                return self.check_view_value_escape(init, report_at, res_ty, depth + 1);
            }
        }
        false
    }

    fn check_projection_return(&mut self, val_node: NodeId) {
        let mode = self.header.result_mode;
        let res_ty = self.result();
        let is_ptr_projection = mode == Mode::Inout
            || (mode == Mode::In
                && (is_pinned(self.s, res_ty)
                    || !self.is_copy_in_fn(res_ty)
                    || crate::lower::types::result_mode_by_ptr(self.s, self.stages, self.header, res_ty, false)))
            || self.header.result_mode_binder.is_some();
        let is_view = is_view_type(self.s, res_ty);
        if !is_ptr_projection && !is_view {
            return;
        }
        // 0. Check borrowed-view escapes (`AnyView.of(local)`, `View`-coerced local/temporary like
        //    `return Any.new(42)` into `-> AnyView` or `return String.from("hi")` into `-> str`).
        if is_view {
            if self.check_view_value_escape(val_node, val_node, res_ty, 0) {
                return;
            }
        }
        let Some((decl, _, param_idx)) = self.root_decl(val_node) else {
            return;
        };
        // 1. Reject returning a pointer projection rooted at a local variable (`K::Var`).
        if is_ptr_projection && param_idx.is_none() && self.tree.kind(decl) == K::Var {
            let name = self.decl_name(decl);
            let err = Problem::BadArgMode(format!("cannot return reference to local variable `{name}`"))
                .help("return a field/element borrowed from a parameter, or return by value instead");
            self.mode_error(val_node, err);
            return;
        }
        // 2. Reject escalating a read-only (`in` / default) or owned (`move`) parameter into an `-> inout`
        //    (or mode-polymorphic `-> $m` without matching `$m` on that parameter) direct field/index projection.
        if let Some(p_idx) = param_idx {
            let param_has_mode_binder = self.header.params.get(p_idx).is_some_and(|p| p.mode_binder.is_some());
            let returns_mut = mode == Mode::Inout || (self.header.result_mode_binder.is_some() && !param_has_mode_binder);
            if returns_mut {
                let mut cur = val_node;
                let mut via_deref = false;
                loop {
                    if self.side.deref_plan(cur).is_some() {
                        via_deref = true;
                        break;
                    }
                    match self.tree.kind(cur) {
                        K::Paren | K::Member | K::Index => cur = self.tree.child(cur, 0),
                        _ => break,
                    }
                }
                if !via_deref {
                    let pmode = h_param_mode(self.header, p_idx);
                    if pmode != Mode::Inout {
                        let pname = self.decl_name(decl);
                        let err = if pmode == Mode::Move {
                            Problem::BadArgMode(format!(
                                "cannot return `inout` mutable projection from `move` parameter `{pname}`"
                            ))
                            .help(format!("change `{pname}` to `inout`, or return by value instead"))
                        } else {
                            Problem::BadArgMode(format!(
                                "cannot return `inout` mutable projection from read-only parameter `{pname}`"
                            ))
                            .help(format!(
                                "change `{pname}` to `inout` (or `$m {pname}` to match `-> m`), or return `in` instead"
                            ))
                        };
                        self.mode_error(val_node, err);
                        return;
                    }
                }
            }
        }
        // 3. When returning a projection/view rooted at a parameter, verify it belongs to the resolved region(s).
        if let Some(p_idx) = param_idx {
            match self.header.resolve_result_regions(self.s, None, Some(res_ty)) {
                ResultRegionResolution::Params(allowed) => {
                    if !allowed.contains(&(p_idx as u16)) {
                        let pname = self.decl_name(decl);
                        let allowed_names: Vec<String> = allowed
                            .iter()
                            .filter_map(|&i| self.header.params.get(i as usize))
                            .map(|p| format!("`{}`", self.s.stores.identifiers().get(p.name)))
                            .collect();
                        let mut suggestion: Vec<String> = allowed
                            .iter()
                            .filter_map(|&i| self.header.params.get(i as usize))
                            .map(|p| self.s.stores.identifiers().get(p.name).to_owned())
                            .collect();
                        suggestion.push(pname.clone());
                        let err = Problem::BadArgMode(format!(
                            "cannot return view borrowed from `{pname}`; return borrows from {}",
                            allowed_names.join(", ")
                        ))
                        .help(format!(
                            "write `@borrows({pname})` or `@borrows({})` on the function",
                            suggestion.join(", ")
                        ));
                        self.mode_error(val_node, err);
                    }
                }
                ResultRegionResolution::None if self.header.has_explicit_result_from => {
                    let pname = self.decl_name(decl);
                    let err = Problem::BadArgMode(format!(
                        "cannot return view borrowed from parameter `{pname}` when return provenance is not from a parameter"
                    ))
                    .help(format!("change it to `@borrows({pname})` or return an owned/static value"));
                    self.mode_error(val_node, err);
                }
                _ => {}
            }
        }
    }

    fn mode_block(
        &mut self,
        n: NodeId,
        force_yields: bool,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let t = self.tree;
        let is_root_body = n.index() == self.walk.end;
        let block_ty = self.side.ty(n);
        let yields_value = force_yields
            || if is_root_body {
                let res = self.result();
                res != self.s.types.unit() && res != self.s.types.never() && res != self.s.types.error()
            } else {
                block_ty.is_some_and(|ty| {
                    ty != self.s.types.unit() && ty != self.s.types.never() && ty != self.s.types.error()
                })
            };
        linear.scopes.push(SmallVec::new());
        linear.defers.push(SmallVec::new());
        let stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
        let count = stmts.len();
        for (si, s) in stmts.into_iter().enumerate() {
            if state.diverged {
                break;
            }
            self.mode_node(s, state, closures, linear);
            if state.diverged {
                break;
            }
            let is_trailing = yields_value && si + 1 == count;
            if is_trailing {
                if !is_root_body || self.returns_by_value() {
                    self.mark_expr_moved(s, s, state, linear);
                }
            } else if !matches!(
                t.kind(s),
                K::Var | K::Assign | K::Return | K::Break | K::Continue | K::Defer | K::Discard
            ) && let Some(sty) = self.expr_type(s)
                && self.explicit_drop_of(sty).is_some()
                && self.root_decl(s).is_none()
            {
                self.report_unconsumed_linear(s, None, None, sty, "is discarded");
            }
        }
        let scope_defers = linear.defers.pop().unwrap_or_default();
        let scope_vars = linear.scopes.pop().unwrap_or_default();
        if !state.diverged {
            for d in scope_defers.into_iter().rev() {
                self.run_defer_entry(d, state, closures, linear);
            }
            for b in scope_vars.iter().rev() {
                self.check_binding_consumed(b.decl, b, state, "goes out of scope");
            }
        }
    }

    fn mode_node(
        &mut self,
        n: NodeId,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        if state.diverged {
            return;
        }
        let t = self.tree;
        if self.side.state(n) == NodeState::Skipped && !matches!(t.kind(n), K::Name) {
            return;
        }
        if !self.walk.curried_exprs.is_empty() && self.walk.curried_exprs.contains(&n) {
            self.analyze_closure(n, state, closures);
            return;
        }
        match t.kind(n) {
            K::None | K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit | K::KeyPath | K::ImplicitMember | K::Hole | K::Rest => {}
            K::Member
                if t.token(t.child(n, 1))
                    .is_some_and(|tok| matches!(self.tokens.get_token_text(tok).as_ref(), "Type" | "Info")) => {}
            K::Quote => {
                let body = t.child(n, 0);
                if t.kind(body) == K::Block {
                    let bstart = super::first(t, body).index();
                    let mut k = body.index();
                    let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match t.kind(cur) {
                            K::Quote | K::TokenQuote => k = super::first(t, cur).index(),
                            K::Insert => {
                                let expr = t.child(cur, 0);
                                if expr.is_valid() && t.kind(expr) != K::None {
                                    exprs.push(expr);
                                }
                                k = super::first(t, cur).index();
                            }
                            _ => {}
                        }
                    }
                    for expr in exprs.into_iter().rev() {
                        self.mode_node(expr, state, closures, linear);
                    }
                }
            }
            K::TokenQuote => {
                for ins in t.nodes(n) {
                    if t.kind(ins) == K::Insert {
                        let expr = t.child(ins, 0);
                        if expr.is_valid() && t.kind(expr) != K::None {
                            self.mode_node(expr, state, closures, linear);
                        }
                    }
                }
            }
            K::Run | K::Const => {}
            K::Closure | K::MoveClosure => {
                self.analyze_closure(n, state, closures);
            }
            K::Fn => {
                if t.kind(t.child(n, 4)) != K::None {
                    self.analyze_closure(n, state, closures);
                }
            }
            K::ExprBody => {
                let inner = t.child(n, 0);
                self.mode_node(inner, state, closures, linear);
                if self.returns_by_value() {
                    self.mark_expr_moved(inner, n, state, linear);
                }
                self.check_projection_return(inner);
                self.check_closure_escape(inner, true, closures);
                self.check_out_params_initialized(n, state);
                self.check_linear_scope_range(n, 0, state, linear, "is not consumed before returning");
                state.diverged = true;
            }
            K::Block => {
                // Shorthand `{ $0 + 1 }` or 0-arg `{ work() }` closure block: analyze captures/modes as a closure.
                if n.index() != self.walk.end
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n))
                {
                    self.analyze_closure(n, state, closures);
                    return;
                }
                self.mode_block(n, false, state, closures, linear);
            }
            K::LetElse => {
                self.mode_node(t.child(n, 1), state, closures, linear);
                self.view_pattern(t.child(n, 1), t.child(n, 0), state);
                // the block leaves: what it moves is not moved after the statement
                let mut leaving = state.clone();
                self.mode_node(t.child(n, 2), &mut leaving, closures, linear);
            }
            K::Discard => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                    if !state.diverged
                        && let Some(ty) = self.expr_type(c)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        let decl_opt = self.root_decl(c).filter(|&(_, whole, _)| whole).map(|(d, _, _)| d);
                        let field_opt = if decl_opt.is_none() {
                            self.direct_field_place(c).map(|(d, fk, _)| (d, fk))
                        } else {
                            None
                        };
                        let (rdecl, rfield) = match (decl_opt, field_opt) {
                            (Some(d), _) => (Some(d), None),
                            (None, Some((d, fk))) => (Some(d), Some(fk)),
                            (None, None) => (None, None),
                        };
                        self.report_unconsumed_linear(n, rdecl, rfield, ty, "cannot be discarded");
                        if let Some(d) = decl_opt {
                            state.vars.insert(d, VarState::Moved(t.span(n).start_index()));
                        } else if let Some((d, fk)) = field_opt {
                            state.moved_fields.insert((d, fk), VarState::Moved(t.span(n).start_index()));
                        }
                    }
                }
            }
            K::Unsafe | K::Scoped => {
                let inner = t.contained(n);
                if t.kind(inner) == K::Block {
                    let u_yields = self.side.ty(n).is_some_and(|ty| {
                        ty != self.s.types.unit() && ty != self.s.types.never() && ty != self.s.types.error()
                    });
                    self.mode_block(inner, u_yields, state, closures, linear);
                } else {
                    self.mode_node(inner, state, closures, linear);
                }
                if t.kind(n) == K::Scoped {
                    self.check_scoped_block_escape(n, inner);
                }
            }
            K::Paren | K::Ascribe | K::Suffixed | K::Prefixed | K::Spread | K::Capture => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                }
            }
            K::Labeled => {
                let lbl_node = t.child(n, 0);
                let label = t.token(lbl_node).map(|at| self.tokens.get_identifier(at));
                let inner = t.child(n, 1);
                linear.exits.push((linear.scopes.len(), label, false));
                self.mode_node(inner, state, closures, linear);
                linear.exits.pop();
            }
            K::Defer => {
                let inner = t.child(n, 0);
                let drop_target = self.detect_deferred_explicit_drop(inner);
                let entry = DeferEntry { inner, drop_target };
                if let Some((decl, fk)) = drop_target
                    && let Some(defers) = linear.defers.last()
                    && let Some(prev) = defers.iter().find(|d| d.drop_target == Some((decl, fk)))
                {
                    let desc = match fk {
                        Some(k) => format!("{}.{}", self.decl_name(decl), self.field_key_text(k)),
                        None => self.decl_name(decl),
                    };
                    let prev_inner = prev.inner;
                    let diag = DuplicateDeferredDrop::diag(&desc);
                    let found_lbl = AnnotatedString::builder()
                        .text("second deferred drop for ")
                        .identifier(desc.as_str())
                        .build();
                    let prev_note = diag_msg!("previous deferred drop registered here");
                    let help = AnnotatedString::builder()
                        .text("keep a single fallback ")
                        .syntax(|s| s.keyword("defer"))
                        .text(" for ")
                        .identifier(desc.as_str())
                        .text(", and call the alternate consumer explicitly on the branch that needs it")
                        .build();
                    self.emit_mode_diag(n, |em| {
                        em.error(CheckLoc::Node(n), diag)
                            .found_at_loc(CheckLoc::Node(n), found_lbl)
                            .note_at_loc(CheckLoc::Node(prev_inner), prev_note)
                            .help(help)
                            .emit()
                    });
                }
                if let Some(defers) = linear.defers.last_mut() {
                    defers.push(entry);
                } else {
                    self.run_defer_entry(entry, state, closures, linear);
                }
            }
            K::Var => {
                let value = t.child(n, 3);
                let is_uninit_val = t.kind(value) == K::None
                    || t.kind(value) == K::Hole
                    || (t.kind(value) == K::Name
                        && t.token(value).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard));
                if is_uninit_val {
                    state.vars.insert(n, VarState::Uninit);
                } else {
                    self.mode_node(value, state, closures, linear);
                    self.mark_expr_moved(value, n, state, linear);
                    if self.side.ty(n).is_some_and(|ty| is_view_type(self.s, ty)) {
                        self.check_viewed_temporary(value);
                    }
                    // Re-executing a local declaration inside a loop freshly initializes it.
                    state.clear_decl(n);
                    if self.side.ty(n).is_some_and(|ty| is_view_type(self.s, ty))
                        && let Some(owner) = self.local_view_owner(value, state)
                    {
                        state.view_owners.insert(n, owner);
                    }
                    if let Some(cl) = self.resolve_closure_node(value, closures) {
                        closures.var_closures.insert(n, cl);
                        if let Some(sum) = closures.summaries.get(&cl) {
                            let borrowed: SmallVec<[NodeId; 4]> = sum
                                .captures
                                .iter()
                                .filter(|c| matches!(c.kind, CaptureKind::InBorrow | CaptureKind::InoutBorrow))
                                .map(|c| c.outer_decl)
                                .collect();
                            if !borrowed.is_empty() {
                                state.closure_borrows.insert(n, borrowed);
                            }
                        }
                    }
                }
                if let Some(ty) = self.side.ty(n)
                    && let Some(binding) = self.make_linear_binding(n, ty)
                    && let Some(scope) = linear.scopes.last_mut()
                    && !scope.iter().any(|b| b.decl == n)
                {
                    scope.push(binding);
                }
            }
            K::Name => {
                if let Resolution::Entity(f) = self.side.res(n) {
                    self.check_projection_value(n, f);
                }
                if let Resolution::Param(i) = self.side.res(n)
                    && self.header.params.get(i as usize).is_some_and(|p| p.caller)
                {
                    // `@caller` return scopes may only be used as `return@ret ...` labels or forwarded
                    // directly as an argument to another `@caller` call.
                    let parent = self.parent(n);
                    let call_node = match parent {
                        Some(p) if t.kind(p) == K::NamedArg => self.parent(p),
                        other => other,
                    };
                    let forwarded = call_node.is_some_and(|c| {
                        t.kind(c) == K::Call
                            && self.side.caller_call(c).is_some_and(|cc| cc.forward_from == Some(i))
                    });
                    if !forwarded {
                        let name = self.s.stores.identifiers().get(self.header.params[i as usize].name);
                        self.mode_error(
                            n,
                            Problem::ClosureEscape(format!(
                                "`@caller` return scope `{name}` cannot be used as a value or escape its call frame"
                            ))
                            .help(format!(
                                "use `return@{name} <value>` or forward `{name}` directly to another `@caller` parameter"
                            )),
                        );
                    }
                }
                if let Some((decl, true, _)) = self.root_decl(n) {
                    self.check_readable(n, decl, state);
                }
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.mode_node(rhs, state, closures, linear);
                if t.kind(lhs) == K::Name
                    && t.token(lhs).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard)
                {
                    if !state.diverged
                        && let Some(ty) = self.expr_type(rhs)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        let decl_opt = self.root_decl(rhs).filter(|&(_, whole, _)| whole).map(|(d, _, _)| d);
                        let field_opt = if decl_opt.is_none() {
                            self.direct_field_place(rhs).map(|(d, fk, _)| (d, fk))
                        } else {
                            None
                        };
                        let (rdecl, rfield) = match (decl_opt, field_opt) {
                            (Some(d), _) => (Some(d), None),
                            (None, Some((d, fk))) => (Some(d), Some(fk)),
                            (None, None) => (None, None),
                        };
                        self.report_unconsumed_linear(n, rdecl, rfield, ty, "cannot be discarded with `_ = ...`");
                        if let Some(d) = decl_opt {
                            state.vars.insert(d, VarState::Moved(t.span(n).start_index()));
                        } else if let Some((d, fk)) = field_opt {
                            state.moved_fields.insert((d, fk), VarState::Moved(t.span(n).start_index()));
                        }
                    }
                    return;
                }
                if self.expr_type(lhs).is_some_and(|ty| is_view_type(self.s, ty)) {
                    self.check_viewed_temporary(rhs);
                }
                if let Some((decl, true, param_idx)) = self.root_decl(lhs) {
                    state.invalidate_views_of(decl, n, false);
                    if self.expr_type(lhs).is_some_and(|ty| is_view_type(self.s, ty)) {
                        state.invalidated_views.remove(&decl);
                        if let Some(owner) = self.local_view_owner(rhs, state) {
                            state.view_owners.insert(decl, owner);
                        } else {
                            state.view_owners.remove(&decl);
                        }
                    }
                    if let Some(ty) = self.expr_type(lhs)
                        && let Some(binding) = self.make_linear_binding(decl, ty)
                    {
                        self.check_binding_consumed(n, &binding, state, "is overwritten");
                    }
                    self.mark_expr_moved(rhs, n, state, linear);
                    // Whole-variable assignment initializes an `out`/uninit variable and restores a moved variable.
                    state.clear_decl(decl);
                    if param_idx.is_some() {
                        // Storing a closure into an `inout`/`out` parameter lets it escape this function!
                        self.check_closure_escape(rhs, false, closures);
                    } else if let Some(cl) = self.resolve_closure_node(rhs, closures) {
                        closures.var_closures.insert(decl, cl);
                        if let Some(sum) = closures.summaries.get(&cl) {
                            let borrowed: SmallVec<[NodeId; 4]> = sum
                                .captures
                                .iter()
                                .filter(|c| matches!(c.kind, CaptureKind::InBorrow | CaptureKind::InoutBorrow))
                                .map(|c| c.outer_decl)
                                .collect();
                            if !borrowed.is_empty() {
                                state.closure_borrows.insert(decl, borrowed);
                            }
                        }
                    } else {
                        closures.var_closures.remove(&decl);
                    }
                } else if let Some((decl, fk, _)) = self.direct_field_place(lhs) {
                    self.mark_expr_moved(rhs, n, state, linear);
                    if let Some(ty) = self.expr_type(lhs)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        let already_moved = matches!(
                            state.vars.get(&decl).copied().or_else(|| state.moved_fields.get(&(decl, fk)).copied()),
                            Some(VarState::Moved(_) | VarState::Uninit)
                        );
                        if !already_moved {
                            self.report_unconsumed_linear(n, Some(decl), Some(fk), ty, "is overwritten");
                        }
                        state.moved_fields.remove(&(decl, fk));
                    }
                    let escapes = self.place_escapes_function(lhs);
                    if escapes {
                        self.check_closure_escape(rhs, false, closures);
                    }
                    // Verify base binding itself isn't uninitialized or wholly moved (partial moves on other fields are OK).
                    if let Some(&vs) = state.vars.get(&decl) {
                        let name = self.decl_name(decl);
                        match vs {
                            VarState::Uninit | VarState::OutSlice => {
                                let p = Problem::BadArgMode(format!("cannot assign field of uninitialized `{name}`"))
                                    .help(format!("initialize `{name}` before assigning to its fields"));
                                self.mode_error(lhs, p);
                            }
                            VarState::Moved(_) | VarState::MaybeMoved(_) => {}
                        }
                    }
                } else {
                    // Partial place assignment (`s.x.y = v`, `m[r, c] = v`, `p.* = v`): check base and index expressions.
                    self.mark_expr_moved(rhs, n, state, linear);
                    if let Some(ty) = self.expr_type(lhs)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        self.report_unconsumed_linear(n, None, None, ty, "is overwritten");
                    }
                    let escapes = self.place_escapes_function(lhs);
                    if escapes {
                        self.check_closure_escape(rhs, false, closures);
                    }
                    // Allow element writes `buf[i] = v` / `dst[i] = v` on uninitialized arrays and `out` slices
                    // without requiring the container to be readable first.
                    let mut lhs_inner = lhs;
                    while t.kind(lhs_inner) == K::Paren {
                        lhs_inner = t.child(lhs_inner, 0);
                    }
                    if t.kind(lhs_inner) == K::Index
                        && let Some((decl, true, _)) = self.root_decl(t.child(lhs_inner, 0))
                        && match state.vars.get(&decl) {
                            Some(VarState::OutSlice) => true,
                            Some(VarState::Uninit) => self.expr_type(t.child(lhs_inner, 0)).is_some_and(|ty| {
                                matches!(self.s.types.get(ty), Type::Array { .. })
                                    || matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.fixed_array)
                            }),
                            _ => false,
                        }
                    {
                        let idx_nodes: SmallVec<[NodeId; 4]> = t.nodes(lhs_inner).skip(1).collect();
                        for idx in idx_nodes {
                            self.mode_node(idx, state, closures, linear);
                        }
                    } else {
                        self.mode_place_expr(lhs, state, closures, linear);
                    }
                }
            }
            K::Yield => {
                let val = t.yield_value(n);
                if t.kind(val) != K::None {
                    self.mode_node(val, state, closures, linear);
                    self.mark_expr_moved(val, n, state, linear);
                }
            }
            K::Return => {
                let (_, value) = t.return_parts(n);
                let is_caller_ret = self.side.caller_return(n).is_some();
                if t.kind(value) != K::None {
                    self.mode_node(value, state, closures, linear);
                    if is_caller_ret || self.returns_by_value() {
                        self.mark_expr_moved(value, n, state, linear);
                    }
                    if !is_caller_ret {
                        self.check_projection_return(value);
                    }
                    self.check_closure_escape(value, true, closures);
                }
                self.unwind_scopes(n, 0, state, closures, linear, "is not consumed before returning");
                if !is_caller_ret {
                    self.check_out_params_initialized(n, state);
                }
                state.diverged = true;
            }
            K::Break => {
                let value = t.child(n, 1);
                if t.kind(value) != K::None {
                    self.mode_node(value, state, closures, linear);
                    self.mark_expr_moved(value, n, state, linear);
                }
                let depth = self.resolve_exit_depth(n, true, linear);
                self.unwind_scopes(n, depth, state, closures, linear, "is not consumed before `break`");
                state.diverged = true;
            }
            K::Continue => {
                let depth = self.resolve_exit_depth(n, false, linear);
                self.unwind_scopes(n, depth, state, closures, linear, "is not consumed before `continue`");
                state.diverged = true;
            }
            K::Call => self.mode_call(n, state, closures, linear),
            K::Binary => {
                let ops: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                if ops.len() == 2 {
                    self.mode_node(ops[0], state, closures, linear);
                    if !t.is_coalesce(self.tokens, n) {
                        self.mode_node(ops[1], state, closures, linear);
                        return;
                    }
                    // `b` of `a ?? b` runs on one path only: a `return` in it ends that path and not what follows
                    let mut without = state.clone();
                    self.mode_node(ops[1], &mut without, closures, linear);
                    if !without.diverged {
                        *state = ModeState::merge(state, &without);
                    }
                    if !self.expr_type(n).is_some_and(|ty| self.needs_owned_move(ty)) {
                        return;
                    }
                    if !self.is_borrowed_coalesce(n) {
                        // the value is taken out of `a`, which no longer has it
                        self.mark_expr_moved(ops[0], n, state, linear);
                    } else if !without.diverged {
                        // a borrowed `a` keeps its value, so a new one made here would have no owner to drop it
                        let err = match self.root_decl(ops[0]) {
                            Some((decl, ..)) => {
                                let name = self.decl_name(decl);
                                Problem::BadArgMode(format!("borrowed `{name}` can't be given a new value to fall back on yet"))
                                    .help(format!("leave instead (`?? return`), make `{name}` a `move` parameter, or use `match`"))
                            }
                            None => Problem::BadArgMode("a projection can't be given a new value to fall back on yet".to_string())
                                .help("leave instead (`?? return`), or use `match`"),
                        };
                        self.mode_error(ops[1], err);
                    }
                }
            }
            K::Prefix | K::WithMode => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                }
            }
            K::Postfix => {
                let children: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for &c in &children {
                    self.mode_node(c, state, closures, linear);
                }
                if let Some(plan) = self.side.deref_plan(n)
                    && plan.steps.first().is_some_and(|st| st.mode == super::side::DerefUseMode::Move)
                    && let Some(&op) = children.first()
                    && let Some((decl, true, param_idx)) = self.root_decl(op)
                {
                    let op_ty = self.expr_type(op).unwrap_or_else(|| self.s.types.unit());
                    if !self.is_copy_in_fn(op_ty) {
                        match self.borrowed_from(decl, param_idx) {
                            Some(Borrowed::Param(from)) => {
                                let name = self.decl_name(from);
                                self.mode_error(
                                    n,
                                    Problem::BadArgMode(format!(
                                        "cannot move out of borrowed parameter `{name}` via `DerefMove`"
                                    ))
                                    .help(format!("change parameter `{name}` to `move`")),
                                );
                            }
                            Some(Borrowed::Part) => self.part_move(n),
                            None => {
                                state.vars.insert(decl, VarState::Moved(t.span(n).start_index()));
                            }
                        }
                    }
                } else if let Resolution::Entity(f) = self.side.res(n)
                    && let Some(Header::Function(h)) = self.s.entities.header(f)
                    && let Some(&op) = children.first()
                {
                    // Postfix `fn.op` (e.g. `e?`): apply parameter 0's mode (e.g. `move`) to operand.
                    if let Some(p0) = h.params.first()
                        && p0.mode == Mode::Move
                    {
                        self.mark_expr_moved(op, n, state, linear);
                    }
                    if self.side.caller_call(n).is_some() {
                        self.check_caller_early_return(n, state, closures, linear);
                    }
                }
            }
            K::Member => {
                if let Resolution::Entity(f) = self.side.res(n) {
                    self.check_projection_value(n, f);
                }
                if let Some((decl, _, _)) = self.direct_field_place(n) {
                    self.check_field_readable(n, decl, state);
                } else {
                    let base = t.child(n, 0);
                    self.mode_node(base, state, closures, linear);
                }
            }
            K::Index => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                }
            }
            K::Tuple | K::Array => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                    self.mark_expr_moved(c, c, state, linear);
                }
            }
            K::Interp | K::Placeholder | K::FormatSpec => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.mode_node(c, state, closures, linear);
                }
            }
            K::StructLit | K::ImplicitStruct => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    if t.kind(c) == K::FieldInit {
                        let val = t.child(c, 1);
                        self.mode_node(val, state, closures, linear);
                        if !self.is_borrowed_struct_field(n, c) {
                            self.mark_expr_moved(val, val, state, linear);
                        }
                    } else if t.kind(c) == K::StructBase {
                        let base = t.child(c, 0);
                        self.mode_node(base, state, closures, linear);
                    }
                }
            }
            K::Is | K::NotIs => {
                let subject = t.child(n, 0);
                self.mode_node(subject, state, closures, linear);
                self.view_pattern(subject, t.child(n, 1), state);
            }
            // a clause is an expression like any other: what a `pre` moves is gone for the body
            K::Pre | K::Decreases => self.mode_node(t.child(n, 0), state, closures, linear),
            K::Increases => t.nodes(n).for_each(|e| self.mode_node(e, state, closures, linear)),
            K::Post => self.mode_node(t.child(n, 1), state, closures, linear),
            K::Form => self.mode_form(n, state, closures, linear),
            _ => {}
        }
    }

    /// Walks sub-expressions inside a partial LHS place (`s.x = v`, `m[i, j] = v`, `p.* = v`).
    fn mode_place_expr(
        &mut self,
        mut n: NodeId,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member => n = t.child(n, 0),
                K::Index => {
                    let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                    for &idx in children.iter().skip(1) {
                        self.mode_node(idx, state, closures, linear);
                    }
                    n = children[0];
                }
                K::Postfix => {
                    if let Some(op) = t.nodes(n).next() {
                        self.mode_node(op, state, closures, linear);
                    }
                    return;
                }
                K::Call => {
                    self.mode_call(n, state, closures, linear);
                    return;
                }
                K::Name => {
                    if let Some((decl, true, _)) = self.root_decl(n) {
                        self.check_readable(n, decl, state);
                    }
                    return;
                }
                _ => {
                    self.mode_node(n, state, closures, linear);
                    return;
                }
            }
        }
    }

    /// A macro call does to its arguments what its expansion does to them, where it inserts them. `false` if `n` is
    /// no macro call.
    fn mode_expansion(
        &mut self,
        n: NodeId,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) -> bool {
        let t = self.tree;
        let (effects, given) = match self.side.expansion(n) {
            Some(ExpandedCode::Quote(q)) => (q.effects.to_vec(), None),
            Some(&ExpandedCode::CallerNode(a)) => (Vec::new(), Some(a)),
            _ => return false,
        };
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        let written = |a: NodeId| if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
        // (an argument the expansion inserts nothing of is read as any other)
        for &a in &args {
            let arg = written(a);
            let lo = first(t, arg).index();
            let inserted = effects.iter().any(|e| lo <= e.node.index() && e.node.index() <= arg.index());
            if !inserted && given.is_none() {
                self.mode_node(arg, state, closures, linear);
            }
        }
        if let Some(a) = given {
            self.mode_node(a, state, closures, linear);
        }
        for e in effects {
            for _ in 0..1 + usize::from(e.looped && e.usage == SpliceUse::Move) {
                match (e.usage, self.root_decl(e.node)) {
                    (SpliceUse::Write, Some((decl, true, _))) => state.clear_decl(decl),
                    (SpliceUse::Move, _) => {
                        self.mode_node(e.node, state, closures, linear);
                        self.mark_expr_moved(e.node, e.node, state, linear);
                    }
                    _ => self.mode_node(e.node, state, closures, linear),
                }
            }
        }
        // `m(move x)` moves `x` even where the expansion only reads it
        for a in args {
            let arg = written(a);
            let marked = t.kind(arg) == K::WithMode
                && t.token(arg).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.move_);
            if marked {
                let value = t.child(arg, 0);
                if self.root_decl(value).is_some_and(|(decl, _, _)| state.vars.get(&decl).is_none()) {
                    self.mark_expr_moved(value, a, state, linear);
                }
            }
        }
        true
    }

    fn mode_call(
        &mut self,
        n: NodeId,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let t = self.tree;
        if self.mode_expansion(n, state, closures, linear) {
            return;
        }
        let callee = t.child(n, 0);
        // Check `builtin.panic(...)` divergence.
        let res = match self.side.res(n) {
            Resolution::None => self.side.res(callee),
            r => r,
        };
        let raw_args: SmallVec<[NodeId; 6]> = t.nodes(n).skip(1).collect();
        let mut all_args: SmallVec<[NodeId; 6]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            let named_trait = t.kind(base) == K::Name && self.side.res(base) == Resolution::None;
            let base_is_type_or_mod = matches!(
                self.side.res(base),
                Resolution::Entity(te)
                    if matches!(
                        self.s.entities.get(te).kind,
                        crate::units::entity::EntityKind::Struct
                            | crate::units::entity::EntityKind::Enum
                            | crate::units::entity::EntityKind::Union
                            | crate::units::entity::EntityKind::Trait
                            | crate::units::entity::EntityKind::Library
                    )
            );
            if matches!(self.side.state(base), NodeState::Done)
                && self.side.ty(base) != Some(self.s.types.type_type())
                && !named_trait
                && !base_is_type_or_mod
            {
                all_args.push(base);
            }
        } else if !matches!(res, Resolution::Entity(_)) {
            // Indirect call through function value: check callee expression itself.
            self.mode_node(callee, state, closures, linear);
            // Calling a `fn.once(...)` consumes the closure value so it cannot be called twice.
            if self
                .expr_type(callee)
                .is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { once: true, .. }))
            {
                self.mark_expr_moved(callee, n, state, linear);
            } else {
                self.call_consuming_closure(callee, n, state, closures);
            }
        }
        all_args.extend_from_slice(&raw_args);

        let diverges = self.side.ty(n) == Some(self.s.types.never());
        if diverges {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures, linear);
            }
            state.diverged = true;
            return;
        }

        // Enum variant / tuple struct constructors move their payload arguments into the constructed value.
        // Function-value calls (`Local` / `Param` / `Type::Fn` / `Type::SomeFn`) are NOT data constructors.
        let callee_is_fn_val = matches!(res, Resolution::Local(_) | Resolution::Param(_))
            || self
                .side
                .ty(callee)
                .is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. }));
        let is_dyn_non_move = matches!(
            self.side.dyn_op(n),
            Some(
                crate::check::side::DynInfo::Call { .. }
                    | crate::check::side::DynInfo::Identity
                    | crate::check::side::DynInfo::Coerce { owned: false, .. }
                    | crate::check::side::DynInfo::Upcast { .. }
            )
        );
        let is_data_ctor = !callee_is_fn_val
            && !is_dyn_non_move
            && self.side.ty(n).is_some_and(|ty| {
                matches!(self.s.types.get(ty), Type::Nominal { entity, .. }
                    if matches!(self.s.entities.header(*entity), Some(Header::Enum(_) | Header::Record(_))))
            });

        let Resolution::Entity(f) = res else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures, linear);
                if is_data_ctor {
                    self.mark_expr_moved(inner, a, state, linear);
                }
            }
            return;
        };

        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            for a in all_args {
                let inner = self.unwrap_call_arg(a);
                self.mode_node(inner, state, closures, linear);
                if is_data_ctor {
                    self.mark_expr_moved(inner, a, state, linear);
                }
            }
            return;
        };

        if h.scoped_params_mask != 0 {
            let fn_name = self
                .s
                .entities
                .get(f)
                .name
                .map(|id| self.s.stores.identifiers().get(id).to_string())
                .unwrap_or_else(|| "scoped".to_string());
            self.check_scoped_call_escape(n, h, &all_args, &fn_name);
        }

        // Align arguments with `h.params` (matching positional + named args, including named variadic packs).
        let mut out_inits: SmallVec<[NodeId; 2]> = SmallVec::new();
        let mut moves: SmallVec<[(NodeId, Option<LinearFieldKey>, TokenIndex); 2]> = SmallVec::new();
        let variadic_idx = h.variadic_index();
        let named_v_pos = variadic_idx.and_then(|vi| {
            let v_name = h.params[vi].name;
            all_args.iter().position(|&a| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok)) == Some(v_name)
            })
        });
        let mut pos_idx = 0usize;

        for (arg_i, &a) in all_args.iter().enumerate() {
            let (param_opt, inner) = if t.kind(a) == K::NamedArg {
                let pname = t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok));
                let p = pname.and_then(|id| h.params.iter().find(|p| p.name == id));
                if named_v_pos == Some(arg_i)
                    && let Some(vi) = variadic_idx
                {
                    pos_idx = vi + 1;
                }
                (p, self.unwrap_call_arg(t.child(a, 1)))
            } else {
                let inner = self.unwrap_call_arg(a);
                let arg_is_type = self.side.contains(inner)
                    && (self.side.ty(inner) == Some(self.s.types.type_type())
                        || matches!(
                            self.side.res(inner),
                            Resolution::Entity(te)
                                if matches!(
                                    self.s.entities.get(te).kind,
                                    crate::units::entity::EntityKind::Struct
                                        | crate::units::entity::EntityKind::Enum
                                        | crate::units::entity::EntityKind::Union
                                        | crate::units::entity::EntityKind::Trait
                                )
                        ));
                let arg_is_keypath = self.side.contains(inner) && self.side.keypath(inner).is_some();
                let rem_args = all_args.len() - arg_i;
                while h.params.get(pos_idx).is_some_and(|p| {
                    matches!(p.kind, ParamKind::Const | ParamKind::Bake)
                        && !(p.ty == self.s.types.type_type() && arg_is_type)
                        && !arg_is_keypath
                        && h.params[pos_idx + 1..]
                            .iter()
                            .filter(|q| !matches!(q.kind, ParamKind::Const | ParamKind::Bake))
                            .count()
                            >= rem_args
                }) {
                    pos_idx += 1;
                }
                let is_trailing_block = arg_i + 1 == all_args.len()
                    && matches!(t.kind(inner), K::Block | K::Closure | K::MoveClosure)
                    && pos_idx + 1 < h.params.len()
                    && all_args[..arg_i].iter().any(|&prev| t.kind(prev) == K::NamedArg);
                let p = if is_trailing_block { h.params.last() } else { h.params.get(pos_idx) };
                if !is_trailing_block && p.is_some_and(|p| p.variadic.is_none() || named_v_pos.is_some()) {
                    pos_idx += 1;
                }
                (p, inner)
            };
            let call_mode_acc = self.side.call_mode(n).and_then(|(_, src)| match src {
                super::side::ModeSource::Const(acc) => Some(acc),
                super::side::ModeSource::Caller(_) => None,
            });
            let mode = param_opt.map_or(Mode::Default, |p| {
                if p.mode_binder.is_some()
                    && let Some(acc) = call_mode_acc
                {
                    crate::types::header::access_to_param_mode(acc)
                } else {
                    p.mode
                }
            });
            match mode {
                Mode::Out => {
                    let is_out_slice = param_opt.is_some_and(|p| Self::is_slice_ty(self.s, p.ty));
                    if let Some((decl, true, _)) = self.root_decl(inner) {
                        if !is_out_slice {
                            if let Some(ty) = self.expr_type(inner)
                                && let Some(binding) = self.make_linear_binding(decl, ty)
                            {
                                self.check_binding_consumed(a, &binding, state, "is overwritten by `out` parameter");
                            }
                            // Whole variable passed to `out`: do NOT require initialized; mark initialized after call.
                            out_inits.push(decl);
                        } else {
                            // `out []T` reads the slice header `(ptr, len)` unless forwarding an `OutSlice`
                            // or coercing an uninitialized fixed-size array (`buf: [N]T = _`).
                            let allow_uninit_buf = match state.vars.get(&decl) {
                                Some(VarState::OutSlice) => true,
                                Some(VarState::Uninit) => self.expr_type(inner).is_some_and(|ty| {
                                    matches!(self.s.types.get(ty), Type::Array { .. })
                                        || matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.fixed_array)
                                }),
                                _ => false,
                            };
                            if !allow_uninit_buf {
                                self.check_readable(inner, decl, state);
                            }
                        }
                    } else if is_out_slice {
                        // Allow `out dst.slice(a, b)` on an `OutSlice` without triggering read-before-init on `dst`.
                        let mut sub = inner;
                        while t.kind(sub) == K::Paren {
                            sub = t.child(sub, 0);
                        }
                        if t.kind(sub) == K::Call
                            && t.kind(t.child(sub, 0)) == K::Member
                            && let Some((decl, true, _)) = self.root_decl(t.child(t.child(sub, 0), 0))
                            && state.vars.get(&decl) == Some(&VarState::OutSlice)
                            && let Some(mname) = t.token(t.child(t.child(sub, 0), 1)).map(|tok| self.tokens.get_identifier(tok))
                            && matches!(self.s.stores.identifiers().get(mname), "slice" | "sliceUnchecked")
                        {
                            let sub_args: SmallVec<[NodeId; 4]> = t.nodes(sub).skip(1).collect();
                            for sa in sub_args {
                                self.mode_node(sa, state, closures, linear);
                            }
                        } else {
                            self.mode_node(inner, state, closures, linear);
                        }
                    } else {
                        self.mode_place_expr(inner, state, closures, linear);
                    }
                }
                Mode::Move => {
                    if let Some((decl, is_whole, param_idx)) = self.root_decl(inner) {
                        let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                        if !self.is_copy_in_fn(ty) {
                            if let Some(from) = self.borrowed_from(decl, param_idx) {
                                self.borrowed_move(from, a);
                            } else if is_whole {
                                self.check_readable(inner, decl, state);
                                moves.push((decl, None, t.span(a).start_index()));
                            } else if let Some((fdecl, fk, _)) = self.direct_field_place(inner)
                                && (linear.allows_field_move(fdecl, fk)
                                    || param_idx.is_some_and(|pi| self.is_ext_move_self_param(pi)))
                            {
                                self.check_field_readable(inner, fdecl, state);
                                moves.push((fdecl, Some(fk), t.span(a).start_index()));
                            } else {
                                self.mode_node(inner, state, closures, linear);
                                if self.needs_owned_move(ty) {
                                    let name = self.decl_name(decl);
                                    let err = Problem::BadArgMode(format!("cannot move out of field of `{name}`"))
                                        .help(format!("move `{name}` as a whole, or add a `move self` method to extract the field"));
                                    self.mode_error(a, err);
                                }
                            }
                        } else {
                            self.mode_node(inner, state, closures, linear);
                        }
                    } else {
                        self.mode_node(inner, state, closures, linear);
                        if self.expr_type(inner).is_some_and(|ty| self.needs_owned_move(ty)) {
                            if let Some(name) = self.global_root(inner) {
                                self.global_move(a, &name);
                            } else if self.places().is_part(inner) {
                                self.part_move(a);
                            }
                        }
                    }
                }
                Mode::Default | Mode::In | Mode::Inout => {
                    // Metadata-only slice queries (`len`, `isEmpty`, `asPtr`) never read uninitialized elements
                    // of an `out []T` slice parameter.
                    let is_safe_out_slice_meta = param_opt.is_some_and(|p| p.name == self.s.common.self_)
                        && self.root_decl(inner).is_some_and(|(decl, is_whole, _)| {
                            is_whole && state.vars.get(&decl) == Some(&VarState::OutSlice)
                        })
                        && self.s.entities.get(f).name.is_some_and(|nm| {
                            matches!(self.s.stores.identifiers().get(nm), "len" | "isEmpty" | "asPtr")
                        });
                    if !is_safe_out_slice_meta {
                        self.mode_node(inner, state, closures, linear);
                    }
                    if mode == Mode::Inout
                        && let Some((decl, true, _)) = self.root_decl(inner)
                    {
                        state.invalidate_views_of(decl, a, false);
                    }
                }
            }
            // Enforce closure capture mutability (`in` / `inout` / `move`) against the callee parameter's mode.
            self.check_closure_arg_mode(a, inner, mode, closures);
            if mode == Mode::Move
                && let Some(p) = param_opt
                && matches!(self.s.types.get(p.ty), Type::Fn { once: false, .. })
                && self.consumes_capture(inner, closures)
            {
                let err = Problem::ClosureModeViolation(
                    "closure consumes a captured value and requires a `fn.once` parameter".into(),
                )
                .help("declare the parameter `move fn.once()`: a `fn()` may be called again");
                self.mode_error(a, err);
            }
            // Enforce that a `$drop: MemberPath(T, fn(T) -> ())` passed to `Any.dropThunk` or a
            // `drop` parameter targets a consuming `fn(move self)` method.
            if let Some(p) = param_opt
                && (Some(f) == self.s.well_known.any_drop_thunk || p.name == self.s.common.drop)
                && let Some(crate::comptime::value::CtKeyPath::Member {
                    entity: Some(method_ent),
                    name,
                    ..
                }) = self.side.keypath(inner).cloned()
                && let Some(Header::Function(mh)) = self.s.entities.header(method_ent)
            {
                let runtime_params: SmallVec<[&crate::types::header::Param; 4]> = mh
                    .params
                    .iter()
                    .filter(|mp| !matches!(mp.kind, ParamKind::Const | ParamKind::Bake))
                    .collect();
                let ok = runtime_params.len() == 1
                    && runtime_params[0].mode == Mode::Move
                    && mh.result.is_none_or(|r| r == self.s.types.unit());
                if !ok {
                    let mname = self.s.stores.identifiers().get(name);
                    let err = Problem::BadArgMode(format!(
                        "custom destructor `\\.{mname}` must take `move self` and return `()`"
                    ))
                    .help(format!(
                        "pass a consuming method with signature `fn(move self)` (for example `\\.{mname}` taking `move self`)"
                    ));
                    self.mode_error(a, err);
                }
            }
            // Reject capturing closures passed as thin C (`cc = .c`) function pointers.
            let callee_is_c_abi = h.extern_.as_ref().is_some_and(|e| e.cc == "c")
                || h.export.as_ref().is_some_and(|e| e.cc == "c");
            if callee_is_c_abi
                && param_opt.is_some_and(|p| matches!(self.s.types.get(p.ty), Type::Fn { .. }))
            {
                if let Some(summary) =
                    self.resolve_closure_node(inner, closures).and_then(|cid| closures.summaries.get(&cid))
                    && summary.has_any_capture
                {
                    self.mode_error(
                        a,
                        Problem::ClosureEscape(
                            "capturing closure cannot be passed to a C (`cc = .c`) function".into(),
                        )
                        .help("remove captures or write `{ [] ... }` for a captureless thin C function pointer"),
                    );
                } else if self
                    .expr_type(inner)
                    .is_some_and(|ty| matches!(self.s.types.get(ty), Type::SomeFn { .. }))
                {
                    self.mode_error(
                        a,
                        Problem::ClosureEscape(
                            "cannot pass a `some fn` value closure to a C (`cc = .c`) function".into(),
                        )
                        .help("pass a captureless `{ [] ... }` closure or a plain function instead"),
                    );
                }
            }
        }
        for (decl, fk, tok) in moves {
            match fk {
                None => {
                    state.vars.insert(decl, VarState::Moved(tok));
                    state.invalidate_views_of(decl, n, true);
                }
                Some(k) => {
                    state.moved_fields.insert((decl, k), VarState::Moved(tok));
                }
            }
        }
        for decl in out_inits {
            state.invalidate_views_of(decl, n, false);
            state.clear_decl(decl);
        }
        if f != self.s.well_known.mem_forget.unwrap_or(EntityId::new(-1))
            && h.extern_.is_none()
            && !self.is_generic_fn()
            && let Some(sub) = self.build_generic_linear_subst(n, f, h, &all_args)
        {
            linear.generic_linear_calls.push((n, f, sub));
        }
        if self.side.caller_call(n).is_some() {
            self.check_caller_early_return(n, state, closures, linear);
        }
        self.check_send_sync_call(n, f, h, &all_args, closures);
    }

    /// Verifies that all live `@drop(.explicit)` linear locals and `out` parameters are safely handled
    /// on the potential early-return edge of a `@caller` function call (such as `e?`).
    fn check_caller_early_return(
        &mut self,
        n: NodeId,
        state: &ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let mut err_state = state.clone();
        self.unwind_scopes(
            n,
            0,
            &mut err_state,
            closures,
            linear,
            "is not consumed before early return",
        );
        self.check_out_params_initialized(n, &err_state);
    }

    /// If `f` is a generic function or member of a generic extension and at least one concrete type argument
    /// at call `n` contains a linear (`@drop(.explicit)`) type, returns the [`LinearSubst`] for monomorphized
    /// linear verification.
    fn build_generic_linear_subst(
        &self,
        call_node: NodeId,
        f: EntityId,
        h: &FnHeader,
        all_args: &[NodeId],
    ) -> Option<LinearSubst> {
        if !self.s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let t = self.tree;
        let f_ent = self.s.entities.get(f);
        let ext_info = f_ent.owner.and_then(|ext| match self.s.entities.header(ext) {
            Some(Header::Extension { target, binders, .. }) if !binders.is_empty() => Some((ext, *target, binders.len())),
            _ => None,
        });
        let is_fn_generic = h.has_generic_params || !h.is_plain;
        if !is_fn_generic && ext_info.is_none() {
            return None;
        }

        let mut ext_owner = None;
        let mut ext_args: SmallVec<[CtValue; 4]> = SmallVec::new();
        if let Some((ext, target, nbind)) = ext_info {
            ext_owner = Some(ext);
            let mut binds: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; nbind];
            if let Some(&first_arg) = all_args.first()
                && let Some(rty) = self.expr_type(self.unwrap_call_arg(first_arg))
            {
                crate::types::subst::unify(self.s, target, rty, ext, &mut binds);
            }
            if binds.iter().any(Option::is_none) {
                for (p, &a) in h.params.iter().zip(all_args) {
                    if let Some(aty) = self.expr_type(self.unwrap_call_arg(a)) {
                        crate::types::subst::unify(self.s, p.ty, aty, ext, &mut binds);
                    }
                }
            }
            if binds.iter().any(Option::is_none)
                && let Some(res_actual) = self.side.ty(call_node)
            {
                if let Some(res_pat) = h.result {
                    crate::types::subst::unify(self.s, res_pat, res_actual, ext, &mut binds);
                }
                if binds.iter().any(Option::is_none) {
                    crate::types::subst::unify(self.s, target, res_actual, ext, &mut binds);
                }
            }
            for b in binds {
                ext_args.push(b.unwrap_or(CtValue::Type(self.s.types.error())));
            }
        }

        let mut fn_owner = None;
        let mut fn_args: SmallVec<[CtValue; 4]> = SmallVec::new();
        if is_fn_generic {
            fn_owner = Some(f);
            let mut binds: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; h.params.len()];
            // Align runtime and explicit type arguments against `h.params`.
            let mut pos_idx = 0usize;
            for &a in all_args {
                let (p_idx_opt, inner) = if t.kind(a) == K::NamedArg {
                    let pname = t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok));
                    let idx = pname.and_then(|id| h.params.iter().position(|p| p.name == id));
                    (idx, self.unwrap_call_arg(t.child(a, 1)))
                } else {
                    let idx = pos_idx;
                    if h.params.get(pos_idx).is_some_and(|p| p.variadic.is_none()) {
                        pos_idx += 1;
                    }
                    (Some(idx), self.unwrap_call_arg(a))
                };
                if let Some(pi) = p_idx_opt
                    && let Some(p) = h.params.get(pi)
                {
                    if p.kind == ParamKind::Const && p.ty == self.s.types.type_type() {
                        if let Resolution::Entity(te) = self.side.res(inner)
                            && matches!(
                                self.s.entities.get(te).kind,
                                crate::units::entity::EntityKind::Struct | crate::units::entity::EntityKind::Enum
                            )
                        {
                            binds[pi] = Some(CtValue::Type(self.s.entities.nominal_type(te, &self.s.types)));
                        }
                    } else if let Some(aty) = self.expr_type(inner) {
                        let pat = if let Some(ext) = ext_owner {
                            crate::types::subst::subst(self.s, p.ty, ext, &ext_args)
                        } else {
                            p.ty
                        };
                        crate::types::subst::unify(self.s, pat, aty, f, &mut binds);
                    }
                }
            }
            if let Some(res_pat) = h.result
                && let Some(res_actual) = self.side.ty(call_node)
            {
                let pat = if let Some(ext) = ext_owner {
                    crate::types::subst::subst(self.s, res_pat, ext, &ext_args)
                } else {
                    res_pat
                };
                crate::types::subst::unify(self.s, pat, res_actual, f, &mut binds);
            }
            for b in binds {
                fn_args.push(b.unwrap_or(CtValue::Type(self.s.types.error())));
            }
        }

        let has_linear = ext_args
            .iter()
            .chain(fn_args.iter())
            .any(|v| matches!(v, CtValue::Type(ty) if *ty != self.s.types.error() && self.has_explicit_drop(*ty)));
        if !has_linear {
            return None;
        }
        Some(LinearSubst { fn_owner, fn_args, ext_owner, ext_args })
    }

    fn unwrap_call_arg(&self, mut n: NodeId) -> NodeId {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::WithMode => n = t.child(n, 0),
                K::Prefix if t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.amp) => {
                    n = t.child(n, 0);
                }
                _ => return n,
            }
        }
    }

    fn mode_form(
        &mut self,
        n: NodeId,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let t = self.tree;
        let form_yields_value = self.side.ty(n).is_some_and(|ty| {
            ty != self.s.types.unit() && ty != self.s.types.never() && ty != self.s.types.error()
        });
        match t.builtin_form(n) {
            Some(BuiltinForm::If | BuiltinForm::CtIf) => {
                let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                if captures.len() < 4 {
                    return;
                }
                linear.exits.push((linear.scopes.len(), Some(self.s.common.if_), false));
                let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                arms.push((captures[0], captures[1]));
                for arm in t.nodes(captures[2]) {
                    let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
                    if parts.len() >= 2 {
                        arms.push((parts[0], parts[1]));
                    }
                }
                let else_node = (t.kind(captures[3]) != K::None).then_some(captures[3]);
                let mut fallthrough = state.clone();
                let mut merged: Option<ModeState> = None;
                let mut unconditional_taken = false;
                for (cond, body) in arms {
                    if self.side.known(cond) == Some(false) {
                        continue;
                    }
                    self.mode_node(cond, &mut fallthrough, closures, linear);
                    let mut branch = fallthrough.clone();
                    // Handle `if x is .some(v) { ... }` when `x` has linear type (e.g. `Option(Tx)`):
                    // consume `x` on the matched branch, track pattern bindings in a scope around `body`,
                    // and if all non-matching variants have no linear payload (like `Option.none`), discharge `x` on `fallthrough`.
                    let mut is_arm_scope: Option<SmallVec<[LinearBinding; 4]>> = None;
                    if t.kind(cond) == K::Is {
                        let subj = t.child(cond, 0);
                        let pat = t.child(cond, 1);
                        if let Some(subj_ty) = self.expr_type(subj)
                            && self.explicit_drop_of(subj_ty).is_some()
                        {
                            self.mark_expr_moved(subj, cond, &mut branch, linear);
                            let mut sc = SmallVec::new();
                            self.collect_linear_pattern_bindings(pat, &mut sc);
                            is_arm_scope = Some(sc);
                            if self.non_matching_variants_are_non_linear(subj_ty, pat) {
                                self.mark_expr_moved(subj, cond, &mut fallthrough, linear);
                            }
                        }
                    }
                    if let Some(sc) = is_arm_scope {
                        linear.scopes.push(sc);
                        linear.defers.push(SmallVec::new());
                        self.mode_node(body, &mut branch, closures, linear);
                        if form_yields_value && t.kind(body) != K::Block && !branch.diverged {
                            self.mark_expr_moved(body, body, &mut branch, linear);
                        }
                        let arm_defers = linear.defers.pop().unwrap_or_default();
                        let arm_vars = linear.scopes.pop().unwrap_or_default();
                        if !branch.diverged {
                            for d in arm_defers.into_iter().rev() {
                                self.run_defer_entry(d, &mut branch, closures, linear);
                            }
                            for b in arm_vars.iter().rev() {
                                self.check_binding_consumed(b.decl, b, &branch, "goes out of scope");
                            }
                        }
                    } else {
                        self.mode_node(body, &mut branch, closures, linear);
                        if form_yields_value && t.kind(body) != K::Block && !branch.diverged {
                            self.mark_expr_moved(body, body, &mut branch, linear);
                        }
                    }
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => {
                            self.check_linear_branch_mismatch(n, &acc, &branch, linear);
                            ModeState::merge(&acc, &branch)
                        }
                    });
                    if self.side.known(cond) == Some(true) {
                        unconditional_taken = true;
                        break;
                    }
                }
                if !unconditional_taken {
                    if let Some(els) = else_node {
                        let mut branch = fallthrough;
                        self.mode_node(els, &mut branch, closures, linear);
                        if form_yields_value && t.kind(els) != K::Block && !branch.diverged {
                            self.mark_expr_moved(els, els, &mut branch, linear);
                        }
                        merged = Some(match merged {
                            None => branch,
                            Some(acc) => {
                                self.check_linear_branch_mismatch(n, &acc, &branch, linear);
                                ModeState::merge(&acc, &branch)
                            }
                        });
                    } else {
                        merged = Some(match merged {
                            None => fallthrough,
                            Some(acc) => {
                                self.check_linear_branch_mismatch(n, &acc, &fallthrough, linear);
                                ModeState::merge(&acc, &fallthrough)
                            }
                        });
                    }
                }
                if let Some(m) = merged {
                    *state = m;
                }
                linear.exits.pop();
            }
            Some(BuiltinForm::Match) => {
                let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if captures.len() < 2 {
                    return;
                }
                linear.exits.push((linear.scopes.len(), Some(self.s.common.match_), false));
                self.mode_node(captures[0], state, closures, linear);
                let scrutinee_linear = self
                    .expr_type(captures[0])
                    .is_some_and(|ty| self.explicit_drop_of(ty).is_some());
                if scrutinee_linear {
                    self.mark_expr_moved(captures[0], n, state, linear);
                }
                let base = state.clone();
                let mut merged: Option<ModeState> = None;
                for arm in t.nodes(captures[1]) {
                    // Match arm: (pat, guard | None, body)
                    let parts: SmallVec<[NodeId; 3]> = t.nodes(arm).collect();
                    if parts.len() < 3 {
                        continue;
                    }
                    let mut branch = base.clone();
                    let mut arm_scope: SmallVec<[LinearBinding; 4]> = SmallVec::new();
                    if scrutinee_linear {
                        self.collect_linear_pattern_bindings(parts[0], &mut arm_scope);
                    }
                    linear.scopes.push(arm_scope);
                    linear.defers.push(SmallVec::new());
                    self.view_pattern(captures[0], parts[0], &mut branch);
                    if t.kind(parts[1]) != K::None {
                        self.mode_node(parts[1], &mut branch, closures, linear);
                    }
                    self.mode_node(parts[2], &mut branch, closures, linear);
                    // (a `match` that is a part of a borrowed value moves nothing: what takes its result is checked there)
                    if form_yields_value && t.kind(parts[2]) != K::Block && !branch.diverged && !self.is_borrowed_match(n) {
                        self.mark_expr_moved(parts[2], parts[2], &mut branch, linear);
                    }
                    let arm_defers = linear.defers.pop().unwrap_or_default();
                    let arm_vars = linear.scopes.pop().unwrap_or_default();
                    if !branch.diverged {
                        for d in arm_defers.into_iter().rev() {
                            self.run_defer_entry(d, &mut branch, closures, linear);
                        }
                        for b in arm_vars.iter().rev() {
                            self.check_binding_consumed(b.decl, b, &branch, "goes out of scope");
                        }
                    }
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => {
                            self.check_linear_branch_mismatch(n, &acc, &branch, linear);
                            ModeState::merge(&acc, &branch)
                        }
                    });
                }
                if let Some(m) = merged {
                    *state = m;
                }
                linear.exits.pop();
            }
            Some(BuiltinForm::While) => {
                let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if captures.len() < 4 {
                    return;
                }
                self.mode_node(captures[0], state, closures, linear);
                self.mode_node(captures[2], state, closures, linear);
                self.mode_loop_body(n, captures[3], true, state, closures, linear);
            }
            Some(BuiltinForm::For) => {
                let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                let Some(&body) = captures.last() else { return };
                // Check iterator expressions before the loop body.
                if let Some(&clauses) = captures.first() {
                    for clause in t.nodes(clauses) {
                        let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
                        if parts.len() >= 2 {
                            self.mode_node(parts[1], state, closures, linear);
                        }
                    }
                }
                self.mode_loop_body(n, body, true, state, closures, linear);
            }
            Some(BuiltinForm::Loop) => {
                let Some(body) = t.nodes(n).last() else { return };
                self.mode_loop_body(n, body, false, state, closures, linear);
            }
            _ => {}
        }
    }

    fn mode_loop_body(
        &mut self,
        loop_node: NodeId,
        body: NodeId,
        may_skip_zero: bool,
        state: &mut ModeState,
        closures: &mut ClosureTracker,
        linear: &mut LinearTracker,
    ) {
        let before = state.clone();
        let mut iter1 = before.clone();
        let body_label = if self.tree.kind(body) == K::Labeled {
            self.tree.token(self.tree.child(body, 0)).map(|at| self.tokens.get_identifier(at))
        } else {
            None
        };
        let loop_inner = if self.tree.kind(body) == K::Labeled {
            self.tree.child(body, 1)
        } else {
            body
        };
        linear.exits.push((linear.scopes.len(), body_label, true));
        self.mode_node(loop_inner, &mut iter1, closures, linear);
        // If an outer variable that was live before the loop became moved on iteration 1 and wasn't
        // reinitialized before the end of the body, check iteration 2 so repeated moves in loops are caught.
        let newly_moved = !iter1.diverged
            && iter1.vars.iter().any(|(d, st)| {
                matches!(st, VarState::Moved(_)) && !matches!(before.vars.get(d), Some(VarState::Moved(_)))
            });
        if newly_moved {
            let mut iter2 = iter1.clone();
            // what the loop declares (a local, a pattern's name) is new on every iteration
            let span = self.tree.span(loop_node);
            let inside = |decl: NodeId| {
                let at = self.tree.span(decl).start_index();
                at >= span.start_index() && at <= span.end_index()
            };
            let fresh: SmallVec<[NodeId; 8]> = iter1
                .vars
                .iter()
                .map(|(&d, _)| d)
                .chain(iter1.moved_fields.iter().map(|(&(d, _), _)| d))
                .filter(|&d| inside(d))
                .collect();
            for decl in fresh {
                iter2.clear_decl(decl);
            }
            self.mode_node(loop_inner, &mut iter2, closures, linear);
        }
        linear.exits.pop();
        if may_skip_zero {
            for scope in &linear.scopes {
                for bnd in scope {
                    if !bnd.fields_only
                        && !linear.has_deferred_drop(bnd.decl, None)
                        && before.vars.get(&bnd.decl).is_none()
                        && let Some(VarState::Moved(tok) | VarState::MaybeMoved(tok)) = iter1.vars.get(&bnd.decl)
                        && let Some((lin_ty, droppers)) = self.explicit_drop_of(bnd.ty)
                    {
                        let name = self.decl_name(bnd.decl);
                        let ty_str = self.ty_name(lin_ty);
                        let mut diag = UnconsumedLinear::diag(&name, &ty_str, "may not be consumed if the loop runs 0 times");
                        diag.message = AnnotatedString::builder()
                            .text("linear value ")
                            .identifier(name.as_str())
                            .text(" of type ")
                            .syntax(|s| s.ty(ty_str.as_str()))
                            .text(" may not be consumed if the loop runs 0 times")
                            .build();
                        let found_lbl = AnnotatedString::builder()
                            .text("loop may execute 0 times leaving ")
                            .identifier(name.as_str())
                            .text(" unconsumed")
                            .build();
                        let decl_note = AnnotatedString::builder()
                            .identifier(name.as_str())
                            .text(" declared here")
                            .build();
                        let moved_note = AnnotatedString::builder()
                            .identifier(name.as_str())
                            .text(" consumed inside the loop here")
                            .build();
                        let drop_help = format_explicit_drop_help(self.s, self.walk.file, &name, &droppers);
                        let help = AnnotatedString::builder()
                            .text("consume ")
                            .identifier(name.as_str())
                            .text(" unconditionally outside the loop, register a fallback ")
                            .syntax(|s| s.keyword("defer"))
                            .text(", or ")
                            .extend(drop_help)
                            .build();
                        let bdecl = bnd.decl;
                        let mtok = *tok;
                        self.emit_mode_diag(loop_node, |em| {
                            em.error(CheckLoc::Node(loop_node), diag)
                                .found_at_loc(CheckLoc::Node(loop_node), found_lbl)
                                .note_at_loc(CheckLoc::Node(bdecl), decl_note)
                                .note_at_loc(CheckLoc::Token(mtok), moved_note)
                                .help(help)
                                .emit()
                        });
                    }
                }
            }
        }
        // Conservative loop exit: `Uninit` from before persists (loop may run 0 times); any move in body persists
        // (as `MaybeMoved` if the loop may run 0 times, so a move-aware `defer` still runs if skipped).
        for (&decl, &st) in iter1.vars.iter() {
            if let VarState::Moved(tok) | VarState::MaybeMoved(tok) = st {
                let exit_st = if may_skip_zero && before.vars.get(&decl).is_none() {
                    VarState::MaybeMoved(tok)
                } else {
                    st
                };
                state.vars.insert_if_absent(decl, exit_st);
            }
        }
        for (&key, &st) in iter1.moved_fields.iter() {
            if let VarState::Moved(tok) | VarState::MaybeMoved(tok) = st {
                let exit_st = if may_skip_zero && before.moved_fields.get(&key).is_none() {
                    VarState::MaybeMoved(tok)
                } else {
                    st
                };
                state.moved_fields.insert_if_absent(key, exit_st);
            }
        }
    }

    /// True if `subj_ty` is an enum and every variant OTHER than the one matched by `pat` has no linear payload
    /// (e.g. `Option(Tx)` matched against `.some(tx)` leaves only `.none`, which has no linear payload).
    fn non_matching_variants_are_non_linear(&self, subj_ty: TypeId, pat: NodeId) -> bool {
        let Type::Nominal { entity, args } = self.s.types.get(subj_ty).clone() else {
            return false;
        };
        let Some(Header::Enum(h)) = self.s.entities.header(entity) else {
            return false;
        };
        if self.tree.kind(pat) != K::PatVariant {
            return false;
        }
        let vname_node = self.tree.child(pat, 0);
        let Some(vtok) = self
            .tree
            .tokens(vname_node)
            .chain(self.tree.tokens(pat))
            .find(|&tok| self.tokens.get_kind(tok).is_identifier())
        else {
            return false;
        };
        let matched = self.tokens.get_identifier(vtok);
        let sub = |t: TypeId| crate::types::subst::subst(self.s, t, entity, &args);
        h.variants.iter().filter(|v| v.name != matched).all(|v| {
            v.payload.iter().all(|&p| self.explicit_drop_of(sub(p)).is_none())
        })
    }

    // ── Closure capture analysis, mode checking (`E328`/`E329`), and escape analysis (`E330`) ──

    fn resolve_closure_node(&self, mut n: NodeId, closures: &ClosureTracker) -> Option<NodeId> {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode => n = t.child(n, 0),
                K::Labeled => n = t.child(n, 1),
                _ => break,
            }
        }
        if closures.summaries.contains_key(&n) {
            return Some(n);
        }
        if t.kind(n) == K::Name
            && let Some((decl, true, None)) = self.root_decl(n)
            && let Some(&cl) = closures.var_closures.get(&decl)
        {
            return Some(cl);
        }
        None
    }

    fn place_escapes_function(&self, mut lhs: NodeId) -> bool {
        let t = self.tree;
        loop {
            match t.kind(lhs) {
                K::Paren | K::Member => lhs = t.child(lhs, 0),
                K::Index => lhs = t.child(lhs, 0),
                K::Postfix => return true, // `p.* = ...` writes through raw pointer
                K::Name => {
                    return matches!(self.root_decl(lhs), Some((_, _, Some(_))));
                }
                _ => return false,
            }
        }
    }

    fn analyze_closure(&mut self, c: NodeId, outer_state: &mut ModeState, closures: &mut ClosureTracker) {
        if closures.summaries.contains_key(&c) {
            return;
        }
        let t = self.tree;
        let (is_move, inner) = if t.kind(c) == K::MoveClosure {
            (true, t.child(c, 0))
        } else {
            (false, c)
        };
        let (captures_node, body_node) = match t.kind(inner) {
            K::Closure => (Some(t.child(inner, 0)).filter(|&n| t.kind(n) != K::None), t.child(inner, 3)),
            K::Fn => (None, t.child(inner, 4)),
            K::Block => (None, inner),
            _ if self.walk.curried_exprs.contains(&inner) => (None, inner),
            _ => return,
        };

        let lo = first(t, c).index();
        let hi = c.index();
        let mut summary = ClosureSummary::default();
        let mut has_explicit_list = false;
        let mut has_rest = false;
        let mut explicit_items: FastMap<NodeId, (CaptureKind, NodeId, TypeId)> = FastMap::default();
        let mut seen_cap_names: SmallVec<[dark_lang_common::value_store::IdentifierId; 4]> = SmallVec::new();

        let is_thin_fn = self
            .side
            .ty(c)
            .or_else(|| self.side.ty(inner))
            .is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { thin: true, .. }));
        if let Some(cap_list) = captures_node {
            has_explicit_list = true;
            let list_children: SmallVec<[NodeId; 4]> = t.nodes(cap_list).collect();
            for item in list_children {
                match t.kind(item) {
                    K::CaptureRest => has_rest = true,
                    K::CaptureItem => {
                        let (mode_node, name_node, init_node) = t.children3(item);
                        if is_thin_fn {
                            let name = self.text(name_node);
                            self.mode_error(
                                item,
                                Problem::ClosureCaptureNotAllowed(format!(
                                    "thin function pointer `fn.thin` cannot capture `{name}`"
                                ))
                                .help("remove the capture or use a fat `fn(...)` closure type instead"),
                            );
                            continue;
                        }
                        if let Some(tok) = t.token(name_node)
                            && self.tokens.get_kind(tok).is_identifier()
                        {
                            let id = self.tokens.get_identifier(tok);
                            if seen_cap_names.contains(&id) {
                                let name = self.text(name_node);
                                self.mode_error(
                                    name_node,
                                    Problem::ClosureCaptureNotAllowed(format!(
                                        "duplicate capture `{name}` in capture list"
                                    )),
                                );
                            } else {
                                seen_cap_names.push(id);
                            }
                        }
                        let ty = self.side.ty(item).unwrap_or_else(|| self.s.types.error());
                        if t.kind(init_node) != K::None {
                            let mut cap_linear = LinearTracker::default();
                            self.mode_node(init_node, outer_state, closures, &mut cap_linear);
                            self.mark_expr_moved(init_node, item, outer_state, &cap_linear);
                            summary.has_any_capture = true;
                            summary.captures.push(CaptureFact {
                                outer_decl: item,
                                at: item,
                                ty,
                                kind: CaptureKind::ByValue,
                            });
                            explicit_items.insert(item, (CaptureKind::ByValue, item, ty));
                        } else {
                            let mode_txt = (t.kind(mode_node) != K::None)
                                .then(|| t.token(mode_node).map(|tok| self.tokens.get_token_text(tok)))
                                .flatten();
                            let outer_decl = self.root_decl(name_node);
                            let kind = match mode_txt.as_deref() {
                                Some("move") => {
                                    if let Some((decl, is_whole, param_idx)) = outer_decl {
                                        if !self.is_copy_in_fn(ty) {
                                            if let Some(pi) = param_idx
                                                && matches!(
                                                    h_param_mode(self.header, pi),
                                                    Mode::Default | Mode::In | Mode::Inout
                                                )
                                            {
                                                let name = self.decl_name(decl);
                                                self.mode_error(
                                                    item,
                                                    Problem::BadArgMode(format!(
                                                        "cannot move out of borrowed parameter `{name}`"
                                                    ))
                                                    .help(format!(
                                                        "change `{name}` to `move`, or call `.clone()` if its type implements `Clone`"
                                                    )),
                                                );
                                            } else if is_whole {
                                                self.check_readable(name_node, decl, outer_state);
                                                outer_state.vars.insert(
                                                    decl,
                                                    VarState::Moved(t.span(item).start_index()),
                                                );
                                            }
                                        } else {
                                            self.check_readable(name_node, decl, outer_state);
                                        }
                                    }
                                    CaptureKind::ByValue
                                }
                                Some("inout" | "&") => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    summary.bump_mode(ClosureReqMode::Inout, item);
                                    CaptureKind::InoutBorrow
                                }
                                Some("in") => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    CaptureKind::InBorrow
                                }
                                _ => {
                                    if let Some((decl, _, _)) = outer_decl {
                                        self.check_readable(name_node, decl, outer_state);
                                    }
                                    if self.is_copy_in_fn(ty) && !is_pinned(self.s, ty) {
                                        CaptureKind::ByValue
                                    } else {
                                        CaptureKind::InBorrow
                                    }
                                }
                            };
                            let decl = outer_decl.map_or(item, |(d, _, _)| d);
                            summary.has_any_capture = true;
                            summary.captures.push(CaptureFact { outer_decl: decl, at: item, ty, kind });
                            explicit_items.insert(item, (kind, decl, ty));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Walk the closure body to collect implicit captures, detect unlisted captures under closed `[...]`
        // or forbidden captures inside `fn.thin`, and infer the closure's required receiver mode.
        let mut recorded_outer: FastMap<NodeId, usize> = FastMap::default();
        let closed_policy = if is_thin_fn {
            2u8
        } else if has_explicit_list && !has_rest {
            1u8
        } else {
            0u8
        };
        // Body shorthands `in v` / `inout v` act like `[in v]` / `[inout v]` for outer variables.
        if closed_policy == 0 {
            let mut body_modes: SmallVec<[(NodeId, NodeId, TypeId, CaptureKind); 4]> = SmallVec::new();
            self.collect_body_capture_modes(body_node, body_node, lo, hi, &mut body_modes);
            for (decl, wm_node, ty, kind) in body_modes {
                if explicit_items.values().any(|&(_, d, _)| d == decl) {
                    continue;
                }
                self.check_readable(wm_node, decl, outer_state);
                summary.has_any_capture = true;
                if kind == CaptureKind::InoutBorrow {
                    summary.bump_mode(ClosureReqMode::Inout, wm_node);
                }
                summary.captures.push(CaptureFact { outer_decl: decl, at: wm_node, ty, kind });
                explicit_items.insert(decl, (kind, decl, ty));
            }
        }

        // Bubble `v.clone()` on outer variables (including `a := v.clone()`) up to owned init-captures.
        if closed_policy == 0 {
            let mut bubbled: SmallVec<[(Option<NodeId>, NodeId, NodeId, TypeId); 4]> = SmallVec::new();
            self.collect_bubbled_clones(body_node, body_node, lo, hi, &explicit_items, &mut bubbled);
            for (var_decl, clone_call, outer_decl, clone_ty) in bubbled {
                self.check_readable(clone_call, outer_decl, outer_state);
                summary.has_any_capture = true;
                let key = var_decl.unwrap_or(clone_call);
                summary.captures.push(CaptureFact {
                    outer_decl: key,
                    at: clone_call,
                    ty: clone_ty,
                    kind: CaptureKind::ByValue,
                });
                explicit_items.insert(clone_call, (CaptureKind::ByValue, key, clone_ty));
                if let Some(vd) = var_decl {
                    explicit_items.insert(vd, (CaptureKind::ByValue, vd, clone_ty));
                }
            }
        }

        if t.kind(body_node) == K::Block {
            let stmts: SmallVec<[NodeId; 8]> = t.nodes(body_node).collect();
            for stmt in stmts {
                self.scan_closure_body(
                    stmt,
                    lo,
                    hi,
                    is_move,
                    closed_policy,
                    &explicit_items,
                    &mut recorded_outer,
                    &mut summary,
                    outer_state,
                    closures,
                );
            }
        } else {
            self.scan_closure_body(
                body_node,
                lo,
                hi,
                is_move,
                closed_policy,
                &explicit_items,
                &mut recorded_outer,
                &mut summary,
                outer_state,
                closures,
            );
        }
        // the closure's value is moved out to its caller
        let gives_owned = self.side.ty(c).or_else(|| self.side.ty(inner)).is_some_and(|ty| {
            let (Type::Fn { result, .. } | Type::SomeFn { result, .. }) = self.s.types.get(ty) else {
                return false;
            };
            self.needs_owned_move(*result)
        });
        if gives_owned {
            let mut tail = body_node;
            loop {
                tail = match t.kind(tail) {
                    K::Block => {
                        let Some(last) = t.nodes(tail).last() else { break };
                        last
                    }
                    K::ExprBody => t.child(tail, 0),
                    _ => break,
                };
            }
            self.check_lent_move(tail, lo, hi);
        }
        self.record_closure_captures(c, inner, &summary, false);
        closures.summaries.insert(c, summary.clone());
        if c != inner {
            closures.summaries.insert(inner, summary);
        }
    }

    /// Publishes closure capture metadata onto `Session::closure_captures` so `Sizer` (`Type::SomeFn` layout)
    /// and `traits::satisfies_auto_thread_trait` (`Send` / `Sync`) can inspect any closure's exact capture env.
    fn record_closure_captures(&self, c: NodeId, inner: NodeId, summary: &ClosureSummary, escape_copy: bool) {
        let metas: std::sync::Arc<[crate::session::ClosureCaptureMeta]> = summary
            .captures
            .iter()
            .map(|cap| {
                let by_val = match cap.kind {
                    CaptureKind::ByValue => true,
                    CaptureKind::InBorrow => escape_copy && self.is_copy_in_fn(cap.ty) && !is_pinned(self.s, cap.ty),
                    CaptureKind::InoutBorrow => false,
                };
                crate::session::ClosureCaptureMeta {
                    ty: cap.ty,
                    by_val,
                    is_mut: cap.kind == CaptureKind::InoutBorrow,
                }
            })
            .collect();
        self.s.closure_captures.insert((self.me, Some(c)), metas.clone());
        if c != inner {
            self.s.closure_captures.insert((self.me, Some(inner)), metas.clone());
        }
        if matches!(self.s.types.get(self.result()), Type::SomeFn { owner, closure: None, .. } if *owner == self.me) {
            self.s.closure_captures.insert((self.me, None), metas);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_closure_body(
        &mut self,
        n: NodeId,
        lo: usize,
        hi: usize,
        is_move: bool,
        closed_list: u8,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
        closures: &mut ClosureTracker,
    ) {
        let t = self.tree;
        if self.side.state(n) == NodeState::Skipped && !matches!(t.kind(n), K::Name) {
            return;
        }
        if !self.walk.curried_exprs.is_empty() && n.index() != hi && self.walk.curried_exprs.contains(&n) {
            self.analyze_closure(n, outer_state, closures);
            if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                for cap in child_sum.captures {
                    if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                        self.record_outer_use(
                            cap.at,
                            cap.outer_decl,
                            cap.ty,
                            cap.kind == CaptureKind::InoutBorrow,
                            cap.kind == CaptureKind::ByValue && !self.is_copy_in_fn(cap.ty),
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                        );
                    }
                }
            }
            return;
        }
        match t.kind(n) {
            K::None | K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit | K::KeyPath | K::ImplicitMember | K::Hole | K::Rest => {}
            K::Member
                if t.token(t.child(n, 1))
                    .is_some_and(|tok| matches!(self.tokens.get_token_text(tok).as_ref(), "Type" | "Info")) => {}
            K::Member => {
                // Only scan the receiver (child 0); child 1 is a field/method name, never a variable capture.
                self.scan_closure_body(
                    t.child(n, 0),
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
            }
            K::Quote => {
                let body = t.child(n, 0);
                if t.kind(body) == K::Block {
                    let bstart = super::first(t, body).index();
                    let mut k = body.index();
                    let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match t.kind(cur) {
                            K::Quote | K::TokenQuote => k = super::first(t, cur).index(),
                            K::Insert => {
                                let expr = t.child(cur, 0);
                                if expr.is_valid() && t.kind(expr) != K::None {
                                    exprs.push(expr);
                                }
                                k = super::first(t, cur).index();
                            }
                            _ => {}
                        }
                    }
                    for expr in exprs.into_iter().rev() {
                        self.scan_closure_body(
                            expr,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                }
            }
            K::TokenQuote => {
                for ins in t.nodes(n) {
                    if t.kind(ins) == K::Insert {
                        let expr = t.child(ins, 0);
                        if expr.is_valid() && t.kind(expr) != K::None {
                            self.scan_closure_body(
                                expr,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                    }
                }
            }
            K::Closure | K::MoveClosure => {
                // Analyze nested closure first, then propagate any outer captures that belong outside `[lo..=hi]`.
                self.analyze_closure(n, outer_state, closures);
                if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                    for cap in child_sum.captures {
                        if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                            self.record_outer_use(
                                cap.at,
                                cap.outer_decl,
                                cap.ty,
                                cap.kind == CaptureKind::InoutBorrow,
                                cap.kind == CaptureKind::ByValue && !self.is_copy_in_fn(cap.ty),
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                            );
                        }
                    }
                }
            }
            K::Fn if t.kind(t.child(n, 4)) != K::None => {
                self.analyze_closure(n, outer_state, closures);
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.scan_closure_move_expr(
                    rhs,
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
                self.record_place_mutation(
                    lhs,
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
            }
            K::Var => {
                let init = t.child(n, 3);
                if t.kind(init) != K::None {
                    self.scan_closure_move_expr(
                        init,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::Return => {
                let (_, value) = t.return_parts(n);
                if t.kind(value) != K::None {
                    self.scan_closure_move_expr(
                        value,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::Yield => {
                let val = t.yield_value(n);
                if t.kind(val) != K::None {
                    self.scan_closure_move_expr(
                        val,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::Break => {
                let value = t.child(n, 1);
                if t.kind(value) != K::None {
                    self.scan_closure_move_expr(
                        value,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::Tuple | K::Array => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.scan_closure_move_expr(
                        c,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::StructLit | K::ImplicitStruct => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    if t.kind(c) == K::FieldInit {
                        let val = t.child(c, 1);
                        if !self.is_borrowed_struct_field(n, c) {
                            self.scan_closure_move_expr(
                                val,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        } else {
                            self.scan_closure_body(
                                val,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                    } else if t.kind(c) == K::StructBase {
                        let base = t.child(c, 0);
                        self.scan_closure_body(
                            base,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                }
            }
            K::Binary => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                let op_is_assign = t.token(n).is_some_and(|tok| {
                    let txt = self.tokens.get_token_text(tok);
                    txt.ends_with('=') && !matches!(txt.as_ref(), "==" | "!=" | "<=" | ">=")
                });
                let lhs_mut = op_is_assign
                    || matches!(
                        self.side.res(n),
                        Resolution::Entity(f)
                            if matches!(
                                self.s.entities.header(f),
                                Some(Header::Function(h)) if h.params.first().is_some_and(|p| p.mode == Mode::Inout)
                            )
                    );
                self.scan_closure_body(
                    rhs,
                    lo,
                    hi,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                    closures,
                );
                if lhs_mut {
                    self.record_place_mutation(
                        lhs,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                } else {
                    self.scan_closure_body(
                        lhs,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            K::Call => {
                let callee = t.child(n, 0);
                if let Some(plan) = self.side.partial_call(n).cloned() {
                    if let Some(recv) = plan.receiver {
                        self.scan_closure_body(
                            recv,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    } else if plan.callee.is_none() {
                        self.scan_closure_body(
                            callee,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                    let fn_header = plan.callee.and_then(|f| match self.s.entities.header(f) {
                        Some(Header::Function(h)) => Some(h),
                        _ => None,
                    });
                    let skip = usize::from(plan.receiver.is_some());
                    for (si, slot) in plan.slots.iter().enumerate() {
                        let crate::check::side::PartialSlot::Expr(arg_node) = *slot else { continue };
                        let mode = fn_header
                            .and_then(|h| h.params.get(si + skip))
                            .map_or(Mode::Default, |p| p.mode);
                        let inner = self.unwrap_call_arg(arg_node);
                        match mode {
                            Mode::Inout | Mode::Out => {
                                self.record_place_mutation(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                            Mode::Move => {
                                if let Some((decl, _, _)) = self.resolve_decl_for_capture(inner) {
                                    let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                                    if explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi {
                                        self.record_outer_use(
                                            inner,
                                            decl,
                                            ty,
                                            false,
                                            !self.is_copy_in_fn(ty),
                                            is_move,
                                            closed_list,
                                            explicit_items,
                                            recorded_outer,
                                            summary,
                                            outer_state,
                                        );
                                        continue;
                                    }
                                }
                                self.check_lent_move(inner, lo, hi);
                                self.scan_closure_body(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                            Mode::Default | Mode::In => {
                                self.scan_closure_body(
                                    inner,
                                    lo,
                                    hi,
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                    closures,
                                );
                            }
                        }
                        self.check_closure_arg_mode(arg_node, inner, mode, closures);
                    }
                    return;
                }
                if explicit_items.contains_key(&n) {
                    return;
                }
                let res = match self.side.res(n) {
                    Resolution::None => self.side.res(callee),
                    r => r,
                };
                let raw_args: SmallVec<[NodeId; 6]> = t.nodes(n).skip(1).collect();
                let mut all_args: SmallVec<[NodeId; 6]> = SmallVec::new();
                if t.kind(callee) == K::Member {
                    let base = t.child(callee, 0);
                    let named_trait = t.kind(base) == K::Name && self.side.res(base) == Resolution::None;
                    if matches!(self.side.state(base), NodeState::Done)
                        && self.side.ty(base) != Some(self.s.types.type_type())
                        && !named_trait
                    {
                        all_args.push(base);
                    }
                } else if !matches!(res, Resolution::Entity(_)) {
                    self.scan_closure_body(
                        callee,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
                all_args.extend_from_slice(&raw_args);
                let fn_header = match res {
                    Resolution::Entity(f) => match self.s.entities.header(f) {
                        Some(Header::Function(h)) => Some(h),
                        _ => None,
                    },
                    _ => None,
                };
                let mut pos_idx = 0usize;
                for (arg_i, &a) in all_args.iter().enumerate() {
                    let (mode, inner) = if let Some(h) = fn_header {
                        if t.kind(a) == K::NamedArg {
                            let pname = t
                                .token(t.child(a, 0))
                                .filter(|&tok| self.tokens.get_kind(tok).is_identifier())
                                .map(|tok| self.tokens.get_identifier(tok));
                            let m = pname
                                .and_then(|id| h.params.iter().find(|p| p.name == id))
                                .map_or(Mode::Default, |p| p.mode);
                            (m, self.unwrap_call_arg(t.child(a, 1)))
                        } else {
                            while h.params.get(pos_idx).is_some_and(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake)) {
                                pos_idx += 1;
                            }
                            let unwrapped = self.unwrap_call_arg(a);
                            let is_trailing_block = arg_i + 1 == all_args.len()
                                && matches!(t.kind(unwrapped), K::Block | K::Closure | K::MoveClosure)
                                && pos_idx + 1 < h.params.len()
                                && all_args[..arg_i].iter().any(|&prev| t.kind(prev) == K::NamedArg);
                            let p = if is_trailing_block { h.params.last() } else { h.params.get(pos_idx) };
                            if !is_trailing_block && p.is_some_and(|p| p.variadic.is_none()) {
                                pos_idx += 1;
                            }
                            (p.map_or(Mode::Default, |p| p.mode), unwrapped)
                        }
                    } else {
                        (Mode::Default, self.unwrap_call_arg(a))
                    };
                    match mode {
                        Mode::Inout | Mode::Out => {
                            self.record_place_mutation(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                        Mode::Move => {
                            if let Some((decl, _, _)) = self.resolve_decl_for_capture(inner) {
                                let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
                                if explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi {
                                    self.record_outer_use(
                                        inner,
                                        decl,
                                        ty,
                                        false,
                                        !self.is_copy_in_fn(ty),
                                        is_move,
                                        closed_list,
                                        explicit_items,
                                        recorded_outer,
                                        summary,
                                        outer_state,
                                    );
                                    continue;
                                }
                            }
                            self.check_lent_move(inner, lo, hi);
                            self.scan_closure_body(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                        Mode::Default | Mode::In => {
                            self.scan_closure_body(
                                inner,
                                lo,
                                hi,
                                is_move,
                                closed_list,
                                explicit_items,
                                recorded_outer,
                                summary,
                                outer_state,
                                closures,
                            );
                        }
                    }
                    self.check_closure_arg_mode(a, inner, mode, closures);
                }
                if let (Resolution::Entity(cf), Some(ch)) = (res, fn_header) {
                    self.check_send_sync_call(n, cf, ch, &all_args, closures);
                }
            }
            K::Name => {
                if let Some((decl, _, _)) = self.resolve_decl_for_capture(n)
                    && (explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi)
                {
                    let ty = self.expr_type(n).unwrap_or_else(|| self.s.types.error());
                    self.record_outer_use(
                        n,
                        decl,
                        ty,
                        false,
                        false,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                    );
                }
            }
            K::Block => {
                // Nested shorthand closure block inside this closure
                if n.index() != hi
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n))
                    && t.kind(n) == K::Block
                {
                    self.analyze_closure(n, outer_state, closures);
                    if let Some(child_sum) = closures.summaries.get(&n).cloned() {
                        for cap in child_sum.captures {
                            if cap.outer_decl.index() < lo || cap.outer_decl.index() > hi {
                                self.record_outer_use(
                                    cap.at,
                                    cap.outer_decl,
                                    cap.ty,
                                    cap.kind == CaptureKind::InoutBorrow,
                                    cap.kind == CaptureKind::ByValue && !self.is_copy_in_fn(cap.ty),
                                    is_move,
                                    closed_list,
                                    explicit_items,
                                    recorded_outer,
                                    summary,
                                    outer_state,
                                );
                            }
                        }
                    }
                    return;
                }
                let children: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
                for c in children {
                    self.scan_closure_body(
                        c,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
            _ => {
                let children: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in children {
                    self.scan_closure_body(
                        c,
                        lo,
                        hi,
                        is_move,
                        closed_list,
                        explicit_items,
                        recorded_outer,
                        summary,
                        outer_state,
                        closures,
                    );
                }
            }
        }
    }

    /// Collects `v.clone()` calls on outer variables inside a closure body (skipping nested closures and loops)
    /// so they bubble up to owned init-captures (`[a = v.clone()]` for `a := v.clone()`, or anonymous `[__c = v.clone()]`).
    fn collect_bubbled_clones(
        &self,
        n: NodeId,
        root_body: NodeId,
        lo: usize,
        hi: usize,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        out: &mut SmallVec<[(Option<NodeId>, NodeId, NodeId, TypeId); 4]>,
    ) {
        let t = self.tree;
        match t.kind(n) {
            K::None => return,
            K::Closure | K::MoveClosure | K::Fn if n != root_body => return,
            K::Block
                if n != root_body
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n)) =>
            {
                return;
            }
            K::Form
                if matches!(
                    t.builtin_form(n),
                    Some(BuiltinForm::While | BuiltinForm::For | BuiltinForm::Loop)
                ) =>
            {
                return;
            }
            K::Var => {
                let init = t.child(n, 3);
                if let Some((outer_decl, clone_ty)) = self.outer_clone_call(init, lo, hi, explicit_items) {
                    out.push((Some(n), init, outer_decl, clone_ty));
                    return;
                }
            }
            K::Call => {
                if let Some((outer_decl, clone_ty)) = self.outer_clone_call(n, lo, hi, explicit_items) {
                    out.push((None, n, outer_decl, clone_ty));
                    return;
                }
            }
            _ => {}
        }
        for c in t.nodes(n) {
            self.collect_bubbled_clones(c, root_body, lo, hi, explicit_items, out);
        }
    }

    fn outer_clone_call(
        &self,
        n: NodeId,
        lo: usize,
        hi: usize,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
    ) -> Option<(NodeId, TypeId)> {
        let t = self.tree;
        if t.kind(n) != K::Call || t.nodes(n).count() != 1 {
            return None;
        }
        let callee = t.child(n, 0);
        if t.kind(callee) != K::Member || self.text(t.child(callee, 1)) != "clone" {
            return None;
        }
        let base = t.child(callee, 0);
        let (decl, true, _) = self.resolve_decl_for_capture(base)? else {
            return None;
        };
        if (decl.index() >= lo && decl.index() <= hi)
            || t.kind(decl) == K::Const
            || explicit_items.values().any(|&(_, d, _)| d == decl)
        {
            return None;
        }
        let clone_ty = self.expr_type(n)?;
        Some((decl, clone_ty))
    }

    /// Collects body capture shorthands (`in v` / `inout v`) inside a closure body, skipping nested closures.
    fn collect_body_capture_modes(
        &self,
        n: NodeId,
        root_body: NodeId,
        lo: usize,
        hi: usize,
        out: &mut SmallVec<[(NodeId, NodeId, TypeId, CaptureKind); 4]>,
    ) {
        let t = self.tree;
        match t.kind(n) {
            K::None => return,
            K::Closure | K::MoveClosure | K::Fn if n != root_body => return,
            K::Block
                if n != root_body
                    && (self.walk.shorthand_blocks.contains_key(&n) || self.walk.closure_ret.contains_key(&n)) =>
            {
                return;
            }
            K::WithMode => {
                if let Some(tok) = t.token(n) {
                    let id = self.tokens.get_identifier(tok);
                    let kind = if id == self.s.common.in_ {
                        Some(CaptureKind::InBorrow)
                    } else if id == self.s.common.inout {
                        Some(CaptureKind::InoutBorrow)
                    } else {
                        None
                    };
                    if let Some(kind) = kind {
                        let mut target = t.child(n, 0);
                        loop {
                            match t.kind(target) {
                                K::Paren | K::Member | K::Index | K::Postfix => target = t.child(target, 0),
                                K::Call if t.kind(t.child(target, 0)) == K::Member => {
                                    target = t.child(t.child(target, 0), 0);
                                }
                                _ => break,
                            }
                        }
                        if let Some((decl, _, _)) = self.resolve_decl_for_capture(target)
                            && (decl.index() < lo || decl.index() > hi)
                            && t.kind(decl) != K::Const
                        {
                            let ty = self.expr_type(target).unwrap_or_else(|| self.s.types.error());
                            if let Some(existing) = out.iter_mut().find(|(d, _, _, _)| *d == decl) {
                                if kind == CaptureKind::InoutBorrow {
                                    existing.3 = CaptureKind::InoutBorrow;
                                }
                            } else {
                                out.push((decl, n, ty, kind));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        for c in t.nodes(n) {
            self.collect_body_capture_modes(c, root_body, lo, hi, out);
        }
    }

    /// Resolves `n` to `(decl, is_whole, param_idx)` including `K::CaptureItem` bindings.
    fn resolve_decl_for_capture(&self, mut n: NodeId) -> Option<(NodeId, bool, Option<usize>)> {
        let t = self.tree;
        let mut is_whole = true;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member | K::Index => {
                    is_whole = false;
                    n = t.child(n, 0);
                }
                _ => break,
            }
        }
        if t.kind(n) != K::Name {
            return None;
        }
        match self.side.res(n) {
            Resolution::Local(decl) => Some((decl, is_whole, None)),
            Resolution::Param(idx) => {
                let pnode = self.param_nodes.get(idx as usize).copied()?;
                Some((pnode, is_whole, Some(idx as usize)))
            }
            Resolution::None => {
                let at = t.token(n)?;
                if !self.tokens.get_kind(at).is_identifier() {
                    return None;
                }
                let id = self.tokens.get_identifier(at);
                let decl = t.local(id, n)?;
                if matches!(t.kind(decl), K::Var | K::Param | K::VariadicParam | K::PatBind | K::CaptureItem) {
                    let p_idx = self.param_nodes.iter().position(|&p| p == decl);
                    Some((decl, is_whole, p_idx))
                } else {
                    None
                }
            }
            Resolution::Entity(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_closure_move_expr(
        &mut self,
        expr: NodeId,
        lo: usize,
        hi: usize,
        is_move: bool,
        closed_list: u8,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
        closures: &mut ClosureTracker,
    ) {
        let mut inner = expr;
        while self.tree.kind(inner) == K::Paren {
            inner = self.tree.child(inner, 0);
        }
        if let Some((decl, _, _)) = self.resolve_decl_for_capture(inner)
            && (explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi)
        {
            let ty = self.expr_type(inner).unwrap_or_else(|| self.s.types.error());
            if !self.is_copy_in_fn(ty) {
                self.record_outer_use(
                    inner,
                    decl,
                    ty,
                    false,
                    true,
                    is_move,
                    closed_list,
                    explicit_items,
                    recorded_outer,
                    summary,
                    outer_state,
                );
                return;
            }
        }
        self.check_lent_move(inner, lo, hi);
        self.scan_closure_body(
            expr,
            lo,
            hi,
            is_move,
            closed_list,
            explicit_items,
            recorded_outer,
            summary,
            outer_state,
            closures,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_place_mutation(
        &mut self,
        lhs: NodeId,
        lo: usize,
        hi: usize,
        is_move: bool,
        closed_list: u8,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
        closures: &mut ClosureTracker,
    ) {
        let t = self.tree;
        if let Some((decl, _, _)) = self.resolve_decl_for_capture(lhs)
            && (explicit_items.contains_key(&decl) || decl.index() < lo || decl.index() > hi)
        {
            let ty = self.expr_type(lhs).unwrap_or_else(|| self.s.types.error());
            self.record_outer_use(
                lhs,
                decl,
                ty,
                true,
                false,
                is_move,
                closed_list,
                explicit_items,
                recorded_outer,
                summary,
                outer_state,
            );
        }
        // Also scan any index sub-expressions inside `a[idx] = ...`.
        let mut cur = lhs;
        loop {
            match t.kind(cur) {
                K::Paren | K::Member => cur = t.child(cur, 0),
                K::Index => {
                    let children: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                    for &idx in children.iter().skip(1) {
                        self.scan_closure_body(
                            idx,
                            lo,
                            hi,
                            is_move,
                            closed_list,
                            explicit_items,
                            recorded_outer,
                            summary,
                            outer_state,
                            closures,
                        );
                    }
                    cur = children[0];
                }
                _ => break,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_outer_use(
        &mut self,
        use_node: NodeId,
        decl: NodeId,
        ty: TypeId,
        mutated: bool,
        moved_non_copy: bool,
        is_move: bool,
        closed_list: u8,
        explicit_items: &FastMap<NodeId, (CaptureKind, NodeId, TypeId)>,
        recorded_outer: &mut FastMap<NodeId, usize>,
        summary: &mut ClosureSummary,
        outer_state: &mut ModeState,
    ) {
        if moved_non_copy && !explicit_items.contains_key(&decl) && self.is_borrowed_closure_param(decl) {
            let name = self.decl_name(decl);
            self.lent_move_error(use_node, &name);
        }
        // Explicit `K::CaptureItem` bound in this closure's own `[...]` list:
        if let Some(&(cap_kind, _, _)) = explicit_items.get(&decl) {
            if mutated {
                if cap_kind == CaptureKind::InBorrow {
                    let name = if self.tree.kind(decl) == K::CaptureItem {
                        self.text(self.tree.child(decl, 1))
                    } else {
                        self.decl_name(decl)
                    };
                    self.mode_error(
                        use_node,
                        Problem::ClosureModeViolation(format!(
                            "cannot mutate read-only captured variable `{name}`"
                        )),
                    );
                } else {
                    summary.bump_mode(ClosureReqMode::Inout, use_node);
                }
            }
            if moved_non_copy {
                if cap_kind != CaptureKind::ByValue {
                    let name = if self.tree.kind(decl) == K::CaptureItem {
                        self.text(self.tree.child(decl, 1))
                    } else {
                        self.decl_name(decl)
                    };
                    self.mode_error(
                        use_node,
                        Problem::ClosureModeViolation(format!(
                            "cannot move out of borrowed capture `{name}`"
                        ))
                        .help(format!("capture `{name}` as `move {name}` in `[...]`")),
                    );
                } else {
                    summary.bump_mode(ClosureReqMode::Move, use_node);
                }
            }
            return;
        }

        // Compile-time local constants (`F :: ...`) are never runtime captures.
        if self.tree.kind(decl) == K::Const {
            return;
        }
        // Unlisted outer variable reference inside a `fn.thin` closure or closed `[...]` capture list -> `E328`!
        if closed_list == 2 {
            let name = self.decl_name(decl);
            self.mode_error(
                use_node,
                Problem::ClosureCaptureNotAllowed(format!(
                    "thin function pointer `fn.thin` cannot capture `{name}`"
                ))
                .help("remove the capture or use a fat `fn(...)` closure type instead"),
            );
            return;
        }
        if closed_list == 1 {
            let name = self.decl_name(decl);
            self.mode_error(
                use_node,
                Problem::ClosureCaptureNotAllowed(format!(
                    "closure cannot capture `{name}` because it is not listed in `[...]`"
                ))
                .help(format!("add `{name}` (or `..`) to the closure's `[...]` capture list")),
            );
            return;
        }

        let already_captured = recorded_outer.contains_key(&decl);
        if !already_captured {
            self.check_readable(use_node, decl, outer_state);
        }
        summary.has_any_capture = true;

        let kind = if is_move {
            if !already_captured && !self.is_copy_in_fn(ty) {
                if let Some(pi) = self.param_nodes.iter().position(|&p| p == decl)
                    && matches!(h_param_mode(self.header, pi), Mode::Default | Mode::In | Mode::Inout)
                {
                    let name = self.decl_name(decl);
                    self.mode_error(
                        use_node,
                        Problem::BadArgMode(format!(
                            "cannot move borrowed parameter `{name}` into `move` closure"
                        ))
                        .help(format!("change parameter `{name}` to `move`, or call `.clone()` if its type implements `Clone`")),
                    );
                } else {
                    outer_state
                        .vars
                        .insert(decl, VarState::Moved(self.tree.span(use_node).start_index()));
                }
            }
            if mutated {
                summary.bump_mode(ClosureReqMode::Inout, use_node);
            }
            if moved_non_copy {
                summary.bump_mode(ClosureReqMode::Move, use_node);
            }
            CaptureKind::ByValue
        } else if mutated {
            summary.bump_mode(ClosureReqMode::Inout, use_node);
            CaptureKind::InoutBorrow
        } else if moved_non_copy {
            summary.bump_mode(ClosureReqMode::Move, use_node);
            outer_state
                .vars
                .insert(decl, VarState::Moved(self.tree.span(use_node).start_index()));
            CaptureKind::ByValue
        } else {
            CaptureKind::InBorrow
        };

        if let Some(&slot) = recorded_outer.get(&decl) {
            let cur = &mut summary.captures[slot];
            // Escalate InBorrow -> InoutBorrow / ByValue, and InoutBorrow -> ByValue if later uses move it.
            if (cur.kind == CaptureKind::InBorrow && kind != CaptureKind::InBorrow)
                || (cur.kind == CaptureKind::InoutBorrow && kind == CaptureKind::ByValue)
            {
                cur.kind = kind;
            }
        } else {
            let slot = summary.captures.len();
            recorded_outer.insert(decl, slot);
            summary.captures.push(CaptureFact { outer_decl: decl, at: use_node, ty, kind });
        }
    }

    /// Whether `n` is (a name of) a closure whose body moves a value it captured: it has the value only once.
    fn consumes_capture(&self, n: NodeId, closures: &ClosureTracker) -> bool {
        self.resolve_closure_node(n, closures)
            .and_then(|cl| closures.summaries.get(&cl))
            .is_some_and(|sum| sum.req() == ClosureReqMode::Move)
    }

    /// A call of a named closure that moves a capture, made a second time: what it would move is gone.
    fn call_consuming_closure(&mut self, callee: NodeId, at: NodeId, state: &mut ModeState, closures: &ClosureTracker) {
        if !self.consumes_capture(callee, closures) {
            return;
        }
        let Some((decl, true, _)) = self.root_decl(callee) else {
            return;
        };
        if let Some(&(VarState::Moved(first) | VarState::MaybeMoved(first))) = state.vars.get(&decl) {
            let name = self.decl_name(decl);
            let err = Problem::BadArgMode(format!("closure `{name}` moves a captured value and can only be called once"))
                .note(first, format!("`{name}` was called here"))
                .help("capture a copy (`.clone()`), or make the closure again before calling it");
            self.mode_error(at, err);
        }
        state.vars.insert(decl, VarState::Moved(self.tree.span(at).start_index()));
    }

    fn check_closure_arg_mode(
        &mut self,
        arg_node: NodeId,
        inner: NodeId,
        param_mode: Mode,
        closures: &ClosureTracker,
    ) {
        let Some(cl) = self.resolve_closure_node(inner, closures) else {
            return;
        };
        let Some(sum) = closures.summaries.get(&cl) else {
            return;
        };
        match (param_mode, sum.req()) {
            (Mode::Default | Mode::In, ClosureReqMode::Inout) => {
                let err = Problem::ClosureModeViolation(
                    "closure mutates captured state and cannot be passed to a read-only `in` parameter".into(),
                )
                .help("accept the closure as `inout` (e.g. `f: inout fn(...)`), or avoid mutating captured variables");
                let err = if let Some(culprit) = sum.mut_culprit {
                    err.note(self.tree.span(culprit).start_index(), "captured variable is mutated here")
                } else {
                    err
                };
                self.mode_error(arg_node, err);
            }
            (Mode::Default | Mode::In | Mode::Inout, ClosureReqMode::Move) => {
                let err = Problem::ClosureModeViolation(
                    "closure consumes a captured value and requires a `move` function parameter".into(),
                )
                .help("accept the closure as `move` (e.g. `f: move fn(...)`)");
                let err = if let Some(culprit) = sum.move_culprit {
                    err.note(self.tree.span(culprit).start_index(), "captured value is moved here")
                } else {
                    err
                };
                self.mode_error(arg_node, err);
            }
            _ => {}
        }
    }

    /// True if `ty` cannot safely escape a `scoped { ... }` block (or a function that runs a
    /// closure parameter inside `scoped { ... }`) because it owns heap memory (non-`Copy`, e.g.
    /// `Vec`, `String`, `Box`, `OwnedDyn`) or carries pointers/slices (`str`, `Slice`, `Ptr`,
    /// `Dyn`, `AnyView`) that could dangle once the scope ends.
    /// Uninstantiated generic type parameters (`Type::Param`) are deferred to concrete call sites.
    fn escapes_scoped_ty(&self, ty: TypeId) -> bool {
        if ty == self.s.types.unit() || ty == self.s.types.never() || ty == self.s.types.error() {
            return false;
        }
        if matches!(self.s.types.get(ty), Type::Param { .. }) {
            return false;
        }
        !self.is_copy_in_fn(ty) || crate::types::header::contains_memref_or_ptr(self.s, ty)
    }

    /// Enforces escape safety for a direct `scoped { ... }` block.
    fn check_scoped_block_escape(&mut self, scoped_node: NodeId, inner: NodeId) {
        if let Some(res_ty) = self.side.ty(scoped_node)
            && self.escapes_scoped_ty(res_ty)
        {
            let ty_name = self.ty_name(res_ty);
            let err = Problem::BadArgMode(format!(
                "cannot return `{ty_name}` from `scoped` block: heap-allocated or pointer-bearing values cannot escape a `scoped` block"
            ))
            .help(
                "values allocated inside a `scoped` block cannot outlive it; return a plain value type or copy into an outer allocator",
            );
            self.mode_error(scoped_node, err);
        }
        let span = self.tree.span(inner);
        self.scan_scoped_body(inner, span.start_index(), span.end_index(), "scoped", true);
    }

    /// Enforces escape safety at a call to a function whose body runs one or more closure
    /// parameters inside `scoped { ... }` (e.g. `usingTemp`, `tempScope`, or user `withArena`).
    fn check_scoped_call_escape(
        &mut self,
        call_node: NodeId,
        h: &crate::types::header::FnHeader,
        all_args: &[NodeId],
        fn_name: &str,
    ) {
        if let Some(res_ty) = self.side.ty(call_node)
            && self.escapes_scoped_ty(res_ty)
        {
            let ty_name = self.ty_name(res_ty);
            let err = Problem::BadArgMode(format!(
                "cannot return `{ty_name}` from `{fn_name}`: heap-allocated or pointer-bearing values cannot escape a `scoped` block"
            ))
            .help(format!(
                "allocations inside `{fn_name}` run in a `scoped` block and cannot outlive it; return a plain value type or copy into an outer allocator"
            ));
            self.mode_error(call_node, err);
        }

        let t = self.tree;
        for (pos, &arg) in all_args.iter().enumerate() {
            let param_idx = if t.kind(arg) == K::NamedArg {
                t.token(t.child(arg, 0))
                    .map(|tok| self.tokens.get_identifier(tok))
                    .and_then(|name| h.params.iter().position(|p| p.name == name))
            } else {
                Some(pos)
            };
            let Some(pi) = param_idx else { continue };
            if pi < 64 && (h.scoped_params_mask & (1u64 << pi)) != 0 {
                let body = self.unwrap_call_arg(arg);
                let body_span = self.tree.span(body);
                self.scan_scoped_body(body, body_span.start_index(), body_span.end_index(), fn_name, false);
            }
        }
    }

    fn is_outer_decl(
        &self,
        decl: NodeId,
        param_idx: Option<usize>,
        body_start: dark_lang_common::lexer::token_buffer::TokenIndex,
        body_end: dark_lang_common::lexer::token_buffer::TokenIndex,
    ) -> bool {
        if param_idx.is_some() {
            return true;
        }
        let dspan = self.tree.span(decl);
        dspan.start_index() < body_start || dspan.start_index() >= body_end
    }

    fn scan_scoped_body(
        &mut self,
        node: NodeId,
        body_start: dark_lang_common::lexer::token_buffer::TokenIndex,
        body_end: dark_lang_common::lexer::token_buffer::TokenIndex,
        scope_name: &str,
        check_returns: bool,
    ) {
        let t = self.tree;
        match t.kind(node) {
            K::Return if check_returns => {
                if let Some(val) = t.nodes(node).next()
                    && let Some(val_ty) = self.expr_type(val)
                    && self.escapes_scoped_ty(val_ty)
                    && !self.is_static_view_root(val)
                {
                    let val_is_outer = self.root_decl(val).is_some_and(|(rd, _, rpi)| {
                        self.is_outer_decl(rd, rpi, body_start, body_end)
                    });
                    if !val_is_outer {
                        let ty_name = self.ty_name(val_ty);
                        let err = Problem::BadArgMode(format!(
                            "cannot return `{ty_name}` from `{scope_name}` block: heap-allocated or pointer-bearing values cannot escape"
                        ))
                        .help(
                            "values allocated inside a `scoped` block cannot outlive it; return a plain value type or copy into an outer allocator",
                        );
                        self.mode_error(node, err);
                    }
                }
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(node, 0), t.child(node, 1));
                if let Some((decl, _, param_idx)) = self.root_decl(lhs)
                    && self.is_outer_decl(decl, param_idx, body_start, body_end)
                    && let Some(val_ty) = self.expr_type(rhs).or_else(|| self.expr_type(lhs))
                    && self.escapes_scoped_ty(val_ty)
                {
                    let rhs_is_outer = self.root_decl(rhs).is_some_and(|(rd, _, rpi)| {
                        self.is_outer_decl(rd, rpi, body_start, body_end)
                            && !self.is_static_view_root(rhs)
                    });
                    if !rhs_is_outer && !self.is_static_view_root(rhs) {
                        let name = self.decl_name(decl);
                        let ty_name = self.ty_name(val_ty);
                        let err = Problem::BadArgMode(format!(
                            "cannot store `{ty_name}` into outer variable `{name}` inside `{scope_name}`"
                        ))
                        .help(format!(
                            "allocations inside `{scope_name}` cannot escape into outer bindings"
                        ));
                        self.mode_error(node, err);
                    }
                }
            }
            K::Call => {
                let callee = t.child(node, 0);
                if t.kind(callee) == K::Member {
                    let recv = t.child(callee, 0);
                    if let Some((rdecl, _, rpi)) = self.root_decl(recv)
                        && self.is_outer_decl(rdecl, rpi, body_start, body_end)
                    {
                        let call_res = match self.side.res(node) {
                            Resolution::None => self.side.res(callee),
                            r => r,
                        };
                        let callee_params = match call_res {
                            Resolution::Entity(f) => match self.s.entities.header(f) {
                                Some(Header::Function(h)) => Some(&h.params),
                                _ => None,
                            },
                            _ => None,
                        };
                        for (arg_idx, a) in t.nodes(node).skip(1).enumerate() {
                            let inner = self.unwrap_call_arg(a);
                            if let Some(aty) = self.expr_type(inner)
                                && self.escapes_scoped_ty(aty)
                                && !self.is_static_view_root(inner)
                            {
                                // Passing a non-Copy value by explicit `in` borrow to an outer receiver
                                // (e.g. `renderer.render(tree, viewport)` where `in tree: UiTree`) cannot
                                // transfer or copy ownership of `tree` into the receiver.
                                let borrowed_non_copy = !self.is_copy_in_fn(aty)
                                    && callee_params.is_some_and(|ps| {
                                        ps.get(arg_idx + 1)
                                            .is_some_and(|p| p.mode == crate::types::header::Mode::In)
                                    });
                                if borrowed_non_copy {
                                    continue;
                                }
                                let arg_is_outer = self.root_decl(inner).is_some_and(|(ad, _, api)| {
                                    self.is_outer_decl(ad, api, body_start, body_end)
                                });
                                if !arg_is_outer {
                                    let name = self.decl_name(rdecl);
                                    let ty_name = self.ty_name(aty);
                                    let err = Problem::BadArgMode(format!(
                                        "cannot pass scoped `{ty_name}` into outer `{name}` inside `{scope_name}`"
                                    ))
                                    .help(format!(
                                        "allocations inside `{scope_name}` cannot escape into outer containers"
                                    ));
                                    self.mode_error(a, err);
                                }
                            }
                        }
                    }
                }
            }
            // Do not treat `return` inside a nested closure as returning from the enclosing `scoped` block.
            K::Closure => {
                for child in t.nodes(node) {
                    self.scan_scoped_body(child, body_start, body_end, scope_name, false);
                }
                return;
            }
            _ => {}
        }
        for child in t.nodes(node) {
            self.scan_scoped_body(child, body_start, body_end, scope_name, check_returns);
        }
    }

    /// Checks whether any closure inside escaping expression `val_node` borrows stack state or escapes as a
    /// 16-byte borrowed `fn(...)` view (`E330`). Auto-promotes `@copy` `in`-captures on escaping closures.
    fn check_closure_escape(&mut self, val_node: NodeId, is_return: bool, closures: &ClosureTracker) {
        let t = self.tree;
        let mut cur = val_node;
        while matches!(t.kind(cur), K::Paren | K::WithMode) {
            cur = t.child(cur, 0);
        }
        match t.kind(cur) {
            K::Tuple | K::Array => {
                let elems: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                for e in elems {
                    self.check_closure_escape(e, is_return, closures);
                }
                return;
            }
            K::StructLit | K::ImplicitStruct => {
                let fields: SmallVec<[NodeId; 4]> = t.nodes(cur).collect();
                for f in fields {
                    if t.kind(f) == K::FieldInit {
                        self.check_closure_escape(t.child(f, 1), is_return, closures);
                    } else if t.kind(f) == K::StructBase {
                        self.check_closure_escape(t.child(f, 0), is_return, closures);
                    }
                }
                return;
            }
            _ => {}
        }
        let Some(cl) = self.resolve_closure_node(cur, closures) else {
            return;
        };
        let Some(sum) = closures.summaries.get(&cl) else {
            return;
        };
        if !sum.has_any_capture {
            return;
        }
        // 1. Check each capture for `inout` or non-`@copy` `in` borrow escape.
        let mut had_capture_err = false;
        let mut needs_escape_copy = false;
        for cap in &sum.captures {
            match cap.kind {
                CaptureKind::InoutBorrow => {
                    let name = self.decl_name(cap.outer_decl);
                    self.mode_error(
                        cur,
                        Problem::ClosureEscape(format!(
                            "closure capturing `{name}` by `inout` cannot escape its defining scope"
                        ))
                        .note(self.tree.span(cap.at).start_index(), format!("`{name}` is mutably borrowed here"))
                        .help(format!("capture `{name}` by `move` or compute a snapshot value `[n = ...]` instead")),
                    );
                    had_capture_err = true;
                }
                CaptureKind::InBorrow => {
                    if self.is_copy_in_fn(cap.ty) && !is_pinned(self.s, cap.ty) {
                        needs_escape_copy = true;
                    } else {
                        let name = self.decl_name(cap.outer_decl);
                        self.mode_error(
                            cur,
                            Problem::ClosureEscape(format!(
                                "escaping closure borrows non-`Copy` variable `{name}`"
                            ))
                            .note(self.tree.span(cap.at).start_index(), format!("`{name}` is borrowed here"))
                            .help(format!("use `move {{ ... }}` or `[move {name}]` to transfer ownership")),
                        );
                        had_capture_err = true;
                    }
                }
                CaptureKind::ByValue => {}
            }
        }
        if !had_capture_err {
            self.side.set_closure_flag(cl, CLOSURE_ESCAPE_COPY);
            let unwrapped = self.unwrap_closure(cl);
            if unwrapped != cl {
                self.side.set_closure_flag(unwrapped, CLOSURE_ESCAPE_COPY);
            }
            if needs_escape_copy {
                self.record_closure_captures(cl, unwrapped, sum, true);
            }
        }
    }

    /// Checks whether concrete type `ty` satisfies a well-known auto-trait (`Send` or `Sync`).
    fn type_satisfies_well_known(&mut self, tr: Option<EntityId>, ty: TypeId) -> bool {
        let Some(tr) = tr else { return true };
        if self.s.types.is_open(ty) || ty == self.s.types.error() {
            return true;
        }
        let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
        crate::types::traits::satisfies_trait(&mut folder, self.walk.file, tr, ty).unwrap_or(true)
    }

    /// Returns the local variable `owner_decl` borrowed by a view expression `val_node`
    /// (`s.view()`, `xs.asSlice()`, implicit `View` coercion `String -> str`, or chaining `v2 := v`).
    /// The new value a view kept from `n` would be into: nothing holds it, so the view would outlive it
    /// (`x: str = make()`, `keep(make())`, `make().view()`).
    fn viewed_temporary(&self, mut n: NodeId) -> Option<NodeId> {
        let t = self.tree;
        while matches!(t.kind(n), K::Paren | K::WithMode | K::Ascribe) {
            n = t.child(n, 0);
        }
        if self.side.view_coerce(n).is_some() {
            let mut root = n;
            while matches!(t.kind(root), K::Paren | K::Member) {
                root = t.child(root, 0);
            }
            if self.is_owned_temporary(root) {
                return Some(root);
            }
        }
        match t.kind(n) {
            K::Call if self.expr_type(n).is_some_and(|ty| self.is_bare_view(ty)) => {
                let h = self.called_header(n)?;
                let callee = t.child(n, 0);
                let mut args: SmallVec<[(Mode, NodeId); 4]> = SmallVec::new();
                let mut next = 0;
                if t.kind(callee) == K::Member && h.params.first().is_some_and(|p| p.name == self.s.common.self_) {
                    args.push((h.params[0].mode, t.child(callee, 0)));
                    next = 1;
                }
                for a in t.nodes(n).skip(1) {
                    let (param, value) = if t.kind(a) == K::NamedArg {
                        let name = t.token(t.child(a, 0)).map(|at| self.tokens.get_identifier(at));
                        (h.params.iter().find(|p| Some(p.name) == name), t.child(a, 1))
                    } else {
                        next += 1;
                        (h.params.get(next - 1), a)
                    };
                    if let Some(p) = param {
                        args.push((p.mode, value));
                    }
                }
                args.into_iter()
                    .filter(|&(mode, _)| matches!(mode, Mode::Default | Mode::In))
                    .find_map(|(_, a)| if self.is_owned_temporary(a) { Some(a) } else { self.viewed_temporary(a) })
            }
            // a variant holds what it is given
            K::Call if t.kind(t.child(n, 0)) == K::ImplicitMember => {
                t.nodes(n).skip(1).find_map(|a| self.viewed_temporary(a))
            }
            K::StructLit | K::ImplicitStruct | K::Tuple | K::Array => t.nodes(n).find_map(|c| {
                let value = if matches!(t.kind(c), K::NamedArg | K::FieldInit) { t.child(c, 1) } else { c };
                self.viewed_temporary(value)
            }),
            K::Block => t.nodes(n).last().and_then(|last| self.viewed_temporary(last)),
            _ => None,
        }
    }

    /// A view that is only a window into something else. A `Result`, `Option` or tuple that can hold one may not (its
    /// view may be the `.err` side), so a call giving one is not taken to.
    fn is_bare_view(&self, ty: TypeId) -> bool {
        let wk = &self.s.well_known;
        let wraps = match self.s.types.get(ty) {
            crate::types::ty::Type::Nominal { entity, .. } => {
                Some(*entity) == wk.option || Some(*entity) == wk.result
            }
            crate::types::ty::Type::Tuple { .. } => true,
            _ => false,
        };
        !wraps && is_view_type(self.s, ty)
    }

    /// Whether `n` is a call that makes a value of its own with something to free.
    fn is_owned_temporary(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while matches!(t.kind(n), K::Paren | K::WithMode) {
            n = t.child(n, 0);
        }
        t.kind(n) == K::Call
            && self.called_header(n).is_some_and(|h| {
                !h.is_unsafe && h.result_mode_binder.is_none() && !matches!(h.result_mode, Mode::In | Mode::Inout)
            })
            && self.expr_type(n).is_some_and(|ty| !is_view_type(self.s, ty) && !self.is_copy_in_fn(ty))
    }

    /// The header of the function the call `n` names.
    fn called_header(&self, n: NodeId) -> Option<&FnHeader> {
        let res = match self.side.res(n) {
            Resolution::None => self.side.res(self.tree.child(n, 0)),
            r => r,
        };
        match res {
            Resolution::Entity(f) => match self.s.entities.header(f) {
                Some(Header::Function(h)) => Some(h),
                _ => None,
            },
            _ => None,
        }
    }

    fn check_viewed_temporary(&mut self, value: NodeId) {
        if let Some(temporary) = self.viewed_temporary(value) {
            let err = Problem::BadArgMode("cannot keep a borrowed view of temporary value".to_string())
                .help("bind the value to a name first, so that it lives as long as the view");
            self.mode_error(temporary, err);
        }
    }

    fn local_view_owner(&self, val_node: NodeId, state: &ModeState) -> Option<NodeId> {
        let t = self.tree;
        let mut cur = val_node;
        loop {
            match t.kind(cur) {
                K::Paren | K::WithMode => cur = t.child(cur, 0),
                _ => break,
            }
        }
        if self.is_static_view_root(cur) {
            return None;
        }
        if self.side.view_coerce(cur).is_some()
            && let Some((decl, true, _)) = self.root_decl(cur)
        {
            return Some(state.view_owners.get(&decl).copied().unwrap_or(decl));
        }
        if t.kind(cur) == K::Call {
            let callee = t.child(cur, 0);
            if t.kind(callee) == K::Member {
                let base = self.unwrap_call_arg(t.child(callee, 0));
                if let Some((decl, true, _)) = self.root_decl(base) {
                    let is_view_res = self.expr_type(cur).is_some_and(|ty| is_view_type(self.s, ty));
                    let is_owner_container = self
                        .expr_type(base)
                        .is_some_and(|ty| !is_view_type(self.s, ty) && !self.is_copy_in_fn(ty));
                    if is_view_res && (is_owner_container || state.view_owners.get(&decl).is_some()) {
                        return Some(state.view_owners.get(&decl).copied().unwrap_or(decl));
                    }
                }
            }
        }
        if let Some((decl, true, _)) = self.root_decl(cur) {
            return state.view_owners.get(&decl).copied();
        }
        None
    }

    /// What `pattern` binds out of the named value `subject` is a view of it, where there is something to own: moving
    /// or changing the value ends the view.
    fn view_pattern(&mut self, subject: NodeId, pattern: NodeId, state: &mut ModeState) {
        let Some((decl, _, _)) = self.root_decl(subject) else { return };
        let owner = state.view_owners.get(&decl).copied().unwrap_or(decl);
        let t = self.tree;
        for i in super::first(t, pattern).index()..=pattern.index() {
            let bind = NodeId::new(i as i32);
            if t.kind(bind) == K::PatBind && self.side.ty(bind).is_some_and(|ty| self.needs_drop_of(ty)) {
                state.clear_decl(bind);
                state.view_owners.insert(bind, owner);
            }
        }
    }

    /// Returns the local variable / `move` param / temporary origin borrowed by a view expression `val_node`
    /// (such as `s.view()`, `s.asView()`, or an implicit `String -> str` coercion), or `None` if static/owned.
    fn borrowed_view_origin(&self, val_node: NodeId, depth: u8) -> Option<Option<NodeId>> {
        if depth > 4 {
            return None;
        }
        let t = self.tree;
        let mut cur = val_node;
        loop {
            match t.kind(cur) {
                K::Paren | K::WithMode => cur = t.child(cur, 0),
                _ => break,
            }
        }
        if self.is_static_view_root(cur) {
            return None;
        }
        if self.side.view_coerce(cur).is_some() {
            if let Some((decl, _, _)) = self.root_decl(cur) {
                return Some(Some(decl));
            }
            return Some(None);
        }
        if t.kind(cur) == K::Call {
            let callee = t.child(cur, 0);
            if t.kind(callee) == K::Member
                && let Some(tok) = t.token(t.child(callee, 1))
            {
                let mname = self.tokens.get_token_text(tok);
                if mname == "view" || mname == "asView" {
                    let base = self.unwrap_call_arg(t.child(callee, 0));
                    if self.is_static_view_root(base) {
                        return None;
                    }
                    if let Some((decl, _, _)) = self.root_decl(base) {
                        return Some(Some(decl));
                    }
                    return Some(None);
                }
            }
        }
        if let Some((decl, true, None)) = self.root_decl(cur)
            && t.kind(decl) == K::Var
        {
            let init = t.child(decl, 3);
            if init.is_valid() && t.kind(init) != K::None {
                return self.borrowed_view_origin(init, depth + 1);
            }
        }
        None
    }

    /// Scans `where` expression `n` in `callee_file` for `Send(...)` / `Sync(...)` bounds on parameters of `h`,
    /// setting bit 0 for `Send` and bit 1 for `Sync` in `req_flags[param_idx]`.
    fn collect_where_send_sync(
        &self,
        callee_file: crate::ids::FileId,
        n: NodeId,
        h: &crate::types::header::FnHeader,
        req_flags: &mut [u8],
    ) {
        let ct = self.s.sources.tree(callee_file);
        let ctoks = self.s.sources.lexed(callee_file);
        match ct.kind(n) {
            K::Paren => self.collect_where_send_sync(callee_file, ct.child(n, 0), h, req_flags),
            K::Binary => {
                if ct.token(n).is_some_and(|tok| ctoks.get_token_text(tok) == "&&") {
                    self.collect_where_send_sync(callee_file, ct.child(n, 0), h, req_flags);
                    self.collect_where_send_sync(callee_file, ct.child(n, 1), h, req_flags);
                }
            }
            K::Call => {
                let cal = ct.child(n, 0);
                let pred_name = match ct.kind(cal) {
                    K::Name => ct.token(cal).map(|tok| ctoks.get_token_text(tok)),
                    K::Member => ct.token(ct.child(cal, 1)).map(|tok| ctoks.get_token_text(tok)),
                    _ => None,
                };
                let bit: u8 = match pred_name.as_deref() {
                    Some("Send") => 1,
                    Some("Sync") => 2,
                    _ => return,
                };
                let Some(arg) = ct.nodes(n).nth(1) else { return };
                // Match either `Send(A)` (binder name) or `Send(f.Type)` (param name `.Type`).
                let (is_param_type, ident_id) = match ct.kind(arg) {
                    K::Name => (false, ct.token(arg).map(|tok| ctoks.get_identifier(tok))),
                    K::Member => {
                        let base = ct.child(arg, 0);
                        let field = ct.child(arg, 1);
                        let is_type_field = ct.token(field).is_some_and(|tok| ctoks.get_token_text(tok) == "Type");
                        if is_type_field && ct.kind(base) == K::Name {
                            (true, ct.token(base).map(|tok| ctoks.get_identifier(tok)))
                        } else {
                            (false, None)
                        }
                    }
                    _ => (false, None),
                };
                let Some(id) = ident_id else { return };
                for (i, p) in h.params.iter().enumerate() {
                    if i >= req_flags.len() {
                        break;
                    }
                    let matches_param = if is_param_type {
                        p.name == id
                    } else {
                        p.binder == Some(id) || (p.kind != crate::types::header::ParamKind::Run && p.name == id)
                    };
                    if matches_param {
                        req_flags[i] |= bit;
                    }
                }
            }
            _ => {}
        }
    }

    /// General `Send` / `Sync` enforcement for ANY function call whose parameters require `Send` or `Sync`
    /// (via `where Send(T)`, `where Send(f.Type)`, `where Sync(f.Type)`, `some Send`, or `some Sync`):
    /// - For `Send` closures: rejects borrowing stack locals (auto-promoting `Copy` `in`-captures),
    ///   verifies every capture is `Send`, and rejects captured borrowed views of local variables.
    /// - For `Send` view arguments: rejects borrowed views of local variables (static `"..."` is allowed).
    /// - For `Sync` closures: rejects `inout` borrows and verifies every `in`/`by_val` capture is `Sync`.
    fn check_send_sync_call(
        &mut self,
        _call_node: NodeId,
        callee: EntityId,
        h: &crate::types::header::FnHeader,
        all_args: &[NodeId],
        closures: &ClosureTracker,
    ) {
        let send_tr = self.s.well_known.send_trait;
        let sync_tr = self.s.well_known.sync_trait;
        if h.where_.is_empty() && !h.params.iter().any(|p| p.bound == send_tr || p.bound == sync_tr) {
            return;
        }
        let mut req_flags: SmallVec<[u8; 6]> = SmallVec::from_elem(0, h.params.len());
        for (i, p) in h.params.iter().enumerate() {
            if p.bound.is_some() && p.bound == send_tr {
                req_flags[i] |= 1;
            }
            if p.bound.is_some() && p.bound == sync_tr {
                req_flags[i] |= 2;
            }
        }
        let callee_file = self.s.entities.get(callee).file;
        for &w in &h.where_ {
            self.collect_where_send_sync(callee_file, w, h, &mut req_flags);
        }
        if req_flags.iter().all(|&b| b == 0) {
            return;
        }

        for (i, (&flags, &arg_node)) in req_flags.iter().zip(all_args.iter()).enumerate() {
            let _ = i;
            if flags == 0 {
                continue;
            }
            let req_send = (flags & 1) != 0;
            let req_sync = (flags & 2) != 0;
            let inner = self.unwrap_call_arg(arg_node);

            if let Some(cl) = self.resolve_closure_node(inner, closures) {
                let Some(sum) = closures.summaries.get(&cl).cloned() else { continue };
                let mut needs_escape_copy = false;
                for cap in &sum.captures {
                    let name = self.decl_name(cap.outer_decl);
                    if req_send {
                        match cap.kind {
                            CaptureKind::InoutBorrow => {
                                self.mode_error(
                                    arg_node,
                                    Problem::ClosureEscape(format!(
                                        "closure mutably borrows `{name}` and cannot satisfy `Send`"
                                    ))
                                    .note(
                                        self.tree.span(cap.at).start_index(),
                                        format!("`{name}` is mutably borrowed here"),
                                    )
                                    .help("use `move { ... }` to transfer ownership, or a scoped `Sync` closure"),
                                );
                                continue;
                            }
                            CaptureKind::InBorrow => {
                                if self.is_copy_in_fn(cap.ty) && !is_pinned(self.s, cap.ty) {
                                    needs_escape_copy = true;
                                } else {
                                    self.mode_error(
                                        arg_node,
                                        Problem::ClosureEscape(format!(
                                            "closure borrows `{name}` and cannot satisfy `Send`"
                                        ))
                                        .note(
                                            self.tree.span(cap.at).start_index(),
                                            format!("`{name}` is borrowed here"),
                                        )
                                        .help(format!(
                                            "use `move {{ ... }}` to transfer ownership of `{name}`, or use a scoped `Sync` closure"
                                        )),
                                    );
                                    continue;
                                }
                            }
                            CaptureKind::ByValue => {}
                        }
                        if !self.type_satisfies_well_known(send_tr, cap.ty) {
                            let ty_name = crate::types::display::name(self.s, cap.ty);
                            self.mode_error(
                                arg_node,
                                Problem::ClosureEscape(format!(
                                    "closure captures non-`Send` variable `{name}` of type `{ty_name}`"
                                ))
                                .note(
                                    self.tree.span(cap.at).start_index(),
                                    format!("`{name}` is captured here"),
                                )
                                .help("use a thread-safe type such as `Arc` / `Mutex`, or keep it on the current thread"),
                            );
                        } else if is_view_type(self.s, cap.ty)
                            && self.tree.kind(cap.outer_decl) == K::Var
                        {
                            let init = self.tree.child(cap.outer_decl, 3);
                            if init.is_valid()
                                && self.tree.kind(init) != K::None
                                && let Some(origin) = self.borrowed_view_origin(init, 0)
                            {
                                let msg = match origin {
                                    Some(orig_decl) => format!(
                                        "cannot capture borrowed view `{name}` of `{}` in a `Send` closure",
                                        self.decl_name(orig_decl)
                                    ),
                                    None => format!(
                                        "cannot capture borrowed view `{name}` of a temporary value in a `Send` closure"
                                    ),
                                };
                                self.mode_error(
                                    arg_node,
                                    Problem::ClosureEscape(msg)
                                        .note(
                                            self.tree.span(cap.at).start_index(),
                                            format!("`{name}` is captured here"),
                                        )
                                        .help("capture an owned value (`move` / `.clone()`), a static string literal, or use a scoped closure"),
                                );
                            }
                        }
                    }
                    if req_sync {
                        if cap.kind == CaptureKind::InoutBorrow {
                            self.mode_error(
                                arg_node,
                                Problem::ClosureEscape(format!(
                                    "closure mutably borrows `{name}` and cannot satisfy `Sync`"
                                ))
                                .note(
                                    self.tree.span(cap.at).start_index(),
                                    format!("`{name}` is mutably borrowed here"),
                                )
                                .help("wrap shared mutable state in `Mutex`, `RwLock`, or `Atomic`"),
                            );
                        } else if !self.type_satisfies_well_known(sync_tr, cap.ty) {
                            let ty_name = crate::types::display::name(self.s, cap.ty);
                            self.mode_error(
                                arg_node,
                                Problem::ClosureEscape(format!(
                                    "closure captures non-`Sync` variable `{name}` of type `{ty_name}`"
                                ))
                                .note(
                                    self.tree.span(cap.at).start_index(),
                                    format!("`{name}` is captured here"),
                                )
                                .help("wrap shared state in `Mutex` or `RwLock` for synchronized concurrent access"),
                            );
                        }
                    }
                }
                if needs_escape_copy {
                    self.side.set_closure_flag(cl, CLOSURE_ESCAPE_COPY);
                    let unwrapped = self.unwrap_closure(cl);
                    if unwrapped != cl {
                        self.side.set_closure_flag(unwrapped, CLOSURE_ESCAPE_COPY);
                    }
                    self.record_closure_captures(cl, unwrapped, &sum, true);
                }
            } else if req_send
                && let Some(arg_ty) = self.expr_type(inner)
                && is_view_type(self.s, arg_ty)
                && let Some(origin) = self.borrowed_view_origin(inner, 0)
            {
                let msg = match origin {
                    Some(decl) => format!(
                        "cannot pass borrowed view of `{}` to a `Send` parameter",
                        self.decl_name(decl)
                    ),
                    None => "cannot pass borrowed view of temporary value to a `Send` parameter".to_owned(),
                };
                self.mode_error(
                    arg_node,
                    Problem::ClosureEscape(msg)
                        .help("pass an owned value (`move` / `.clone()`), a static string literal, or use `thread.scope`"),
                );
            }
        }
    }
}

#[inline]
fn h_param_mode(h: &crate::types::header::FnHeader, idx: usize) -> Mode {
    h.params.get(idx).map_or(Mode::Default, |p| p.mode)
}

/// Runs monomorphized linear checking on generic function/method `callee` under concrete type
/// substitution `subst` (recursing transitively into any generic calls inside `callee`).
/// Returns `Err(wait_keys)` if any required callee `EntityStage::Body` or nominal header is not ready yet.
pub(crate) fn check_linear_instance(
    s: &Session,
    stages: &Stages,
    callee: EntityId,
    subst: &LinearSubst,
    caller_side: Option<(FileId, &Side)>,
    visited: &mut FastSet<(EntityId, LinearSubst)>,
) -> Result<Vec<LinearInstError>, SmallVec<[Key; 4]>> {
    if !s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(Vec::new());
    }
    if s.well_known.mem_forget == Some(callee) {
        return Ok(Vec::new());
    }
    let cache_key = (callee, subst.clone());
    if let Some(cached) = s.linear_inst_cache.get(&cache_key) {
        return Ok(cached.to_vec());
    }
    let is_top = visited.is_empty();
    if !visited.insert(cache_key.clone()) {
        return Ok(Vec::new());
    }
    match stages.check_stage(UnitId::Entity(callee), EntityStage::Body) {
        Ok(()) => {}
        Err(Some(k)) => {
            let mut ks = SmallVec::new();
            ks.push(k);
            return Err(ks);
        }
        Err(None) => return Ok(Vec::new()),
    }
    let Some(Header::Function(h)) = s.entities.header(callee) else {
        return Ok(Vec::new());
    };
    if h.extern_.is_some() {
        return Ok(Vec::new());
    }
    let ent = *s.entities.get(callee);
    let side = match s.sides.get(&ent.file) {
        Some(side) => side,
        None => match caller_side {
            Some((cf, cside)) if cf == ent.file => cside,
            _ => return Ok(Vec::new()),
        },
    };
    let tree = s.sources.tree(ent.file);
    let tokens = s.sources.lexed(ent.file);
    let func = tree.child(ent.node, 3);
    if tree.kind(func) != K::Fn {
        return Ok(Vec::new());
    }
    let body = tree.child(func, 4);
    if tree.kind(body) == K::None {
        return Ok(Vec::new());
    }
    let params_node = tree.child(func, 1);
    let param_nodes: SmallVec<[NodeId; 8]> = tree
        .nodes(params_node)
        .filter(|&p| matches!(tree.kind(p), K::Param | K::VariadicParam))
        .collect();

    let mut inst = LinearInstChecker {
        s,
        stages,
        file: ent.file,
        me: callee,
        header: h,
        tree,
        tokens,
        side,
        param_nodes,
        subst,
        body_root: body,
        errors: Vec::new(),
        nested_calls: SmallVec::new(),
        in_generic_ct_if: false,
    };
    inst.run()?;

    let mut errors = inst.errors;
    let nested = inst.nested_calls;
    let mut wait_keys: SmallVec<[Key; 4]> = SmallVec::new();
    for (nested_callee, nested_sub) in nested {
        match check_linear_instance(s, stages, nested_callee, &nested_sub, caller_side, visited) {
            Ok(mut sub_errs) => errors.append(&mut sub_errs),
            Err(mut ks) => {
                for k in ks.drain(..) {
                    if !wait_keys.contains(&k) {
                        wait_keys.push(k);
                    }
                }
            }
        }
    }
    if !wait_keys.is_empty() {
        return Err(wait_keys);
    }
    if is_top {
        s.linear_inst_cache.insert(cache_key, std::sync::Arc::from(errors.as_slice()));
    }
    Ok(errors)
}

/// Read-only monomorphized linear verifier over a generic function's already-checked [`Side`].
struct LinearInstChecker<'a> {
    s: &'a Session,
    stages: &'a Stages,
    file: FileId,
    me: EntityId,
    header: &'a FnHeader,
    tree: &'a Tree,
    tokens: &'a Tokens,
    side: &'a Side,
    param_nodes: SmallVec<[NodeId; 8]>,
    subst: &'a LinearSubst,
    body_root: NodeId,
    errors: Vec<LinearInstError>,
    nested_calls: SmallVec<[(EntityId, LinearSubst); 2]>,
    in_generic_ct_if: bool,
}

impl<'a> LinearInstChecker<'a> {
    #[inline]
    fn sub(&self, ty: TypeId) -> TypeId {
        self.subst.apply(self.s, ty)
    }

    #[inline]
    fn has_explicit_drop(&self, ty: TypeId) -> bool {
        let ty = self.sub(ty);
        crate::types::layout::has_explicit_drop_ty(self.s, self.stages, ty).unwrap_or(false)
    }

    #[inline]
    fn explicit_drop_of(&self, ty: TypeId) -> Option<(TypeId, SmallVec<[ExplicitDropper; 2]>)> {
        let ty = self.sub(ty);
        crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, ty)
            .ok()
            .flatten()
    }

    fn make_binding(&self, decl: NodeId, raw_ty: TypeId) -> Option<LinearBinding> {
        let ty = self.sub(raw_ty);
        if !crate::types::layout::has_explicit_drop_ty(self.s, self.stages, ty).unwrap_or(false) {
            return None;
        }
        let direct = crate::types::layout::direct_explicit_droppers_of_ty(self.s, self.stages, ty)
            .unwrap_or_default();
        if !direct.is_empty() {
            return Some(LinearBinding { decl, ty, fields_only: false, fields: SmallVec::new() });
        }
        let fields = crate::types::layout::linear_fields_of_ty(self.s, self.stages, ty)
            .unwrap_or_default();
        let fields_only = !fields.is_empty();
        Some(LinearBinding { decl, ty, fields_only, fields })
    }

    fn run(&mut self) -> Result<(), SmallVec<[Key; 4]>> {
        let mut state = ModeState::default();
        let mut linear = LinearTracker::default();
        let mut root_scope: SmallVec<[LinearBinding; 4]> = SmallVec::new();
        let is_drop_method = !matches!(self.header.drop_attr, DropAttr::None);
        for (i, p) in self.header.params.iter().enumerate() {
            if p.mode == Mode::Out
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                let init_state = if super::Checker::is_slice_ty(self.s, self.sub(p.ty)) {
                    VarState::OutSlice
                } else {
                    VarState::Uninit
                };
                state.vars.insert(pnode, init_state);
            } else if p.mode == Mode::Move
                && let Some(&pnode) = self.param_nodes.get(i)
            {
                let pty = self.sub(p.ty);
                if i == 0 && is_drop_method {
                    let fields = crate::types::layout::linear_fields_of_ty(self.s, self.stages, pty)
                        .unwrap_or_default();
                    if !fields.is_empty() {
                        root_scope.push(LinearBinding {
                            decl: pnode,
                            ty: pty,
                            fields_only: true,
                            fields,
                        });
                    }
                } else if let Some(b) = self.make_binding(pnode, pty) {
                    root_scope.push(b);
                }
            }
        }
        linear.scopes.push(root_scope);
        linear.defers.push(SmallVec::new());
        let root = self.body_root;
        self.walk(root, &mut state, &mut linear);
        if !state.diverged && self.tree.kind(root) != K::Block {
            let res_ty = self.header.result.map(|r| self.sub(r)).unwrap_or_else(|| self.s.types.unit());
            if res_ty != self.s.types.unit() && res_ty != self.s.types.never() && res_ty != self.s.types.error() {
                self.mark_moved(root, root, &mut state, &linear);
            }
        }
        if !state.diverged {
            let root_vars = linear.scopes[0].clone();
            for b in root_vars.iter().rev() {
                self.check_consumed(b.decl, b, &state, "goes out of scope");
            }
        }
        linear.defers.pop();
        linear.scopes.pop();
        Ok(())
    }

    fn decl_name(&self, decl: NodeId) -> String {
        let t = self.tree;
        let node = match t.kind(decl) {
            K::Var | K::PatBind => t.child(decl, 1),
            K::Param | K::VariadicParam => t.child(decl, 2),
            _ => decl,
        };
        t.token(node)
            .map(|tok| self.tokens.get_token_text(tok).into_owned())
            .unwrap_or_else(|| "_".to_owned())
    }

    fn field_text(&self, fk: LinearFieldKey) -> String {
        match fk {
            LinearFieldKey::Named(id) => self.s.stores.identifiers().get(id).to_owned(),
            LinearFieldKey::Tuple(i) => i.to_string(),
        }
    }

    fn ty_name(&self, ty: TypeId) -> String {
        crate::types::display::name(self.s, ty)
    }

    fn expr_ty(&self, mut n: NodeId) -> Option<TypeId> {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        // `K::Name` carries placeholder `()` in `side.ty` on the fast walk; read its declaration's real type first!
        if t.kind(n) == K::Name
            && let Some((decl, true)) = self.root_decl(n)
        {
            if let Some(idx) = self.param_nodes.iter().position(|&p| p == decl) {
                return self.header.params.get(idx).map(|p| self.sub(p.ty));
            }
            if self.side.contains(decl)
                && let Some(ty) = self.side.ty(decl)
            {
                return Some(self.sub(ty));
            }
        }
        if self.side.contains(n) {
            self.side.ty(n).map(|ty| self.sub(ty))
        } else {
            None
        }
    }

    fn root_decl(&self, mut n: NodeId) -> Option<(NodeId, bool)> {
        let t = self.tree;
        let mut whole = true;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode | K::Ascribe => n = t.child(n, 0),
                K::Member | K::Index => {
                    whole = false;
                    n = t.child(n, 0);
                }
                _ => break,
            }
        }
        if t.kind(n) != K::Name {
            return None;
        }
        let resolved = if self.side.contains(n) {
            match self.side.res(n) {
                Resolution::Local(d) => Some(d),
                Resolution::Param(i) => self.param_nodes.get(i as usize).copied(),
                _ => None,
            }
        } else {
            None
        };
        let decl = match resolved {
            Some(d) => d,
            None => {
                let at = t.token(n)?;
                if !self.tokens.get_kind(at).is_identifier() {
                    return None;
                }
                let id = self.tokens.get_identifier(at);
                if let Some(d) = t.local(id, n) {
                    d
                } else {
                    let pi = self.header.params.iter().position(|p| p.name == id)?;
                    *self.param_nodes.get(pi)?
                }
            }
        };
        Some((decl, whole))
    }

    fn direct_field_place(&self, mut n: NodeId) -> Option<(NodeId, LinearFieldKey)> {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode | K::Ascribe => n = t.child(n, 0),
                _ => break,
            }
        }
        if t.kind(n) != K::Member {
            return None;
        }
        let (decl, true) = self.root_decl(t.child(n, 0))? else {
            return None;
        };
        let tok = t.token(t.child(n, 1))?;
        let fk = match self.tokens.get_kind(tok) {
            crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier => {
                LinearFieldKey::Named(self.tokens.get_identifier(tok))
            }
            crate::syntax::Tok::IntLiteral => {
                let idx: u32 = self.tokens.get_token_text(tok).parse().ok()?;
                LinearFieldKey::Tuple(idx)
            }
            _ => return None,
        };
        Some((decl, fk))
    }

    fn push_unconsumed(
        &mut self,
        at: NodeId,
        decl: Option<NodeId>,
        field: Option<LinearFieldKey>,
        ty: TypeId,
        reason: &str,
    ) {
        let Some((lin_ty, droppers)) = self.explicit_drop_of(ty) else {
            return;
        };
        let ty_str = self.ty_name(lin_ty);
        let target = decl.map(|d| match field {
            Some(fk) => format!("{}.{}", self.decl_name(d), self.field_text(fk)),
            None => self.decl_name(d),
        });
        let target_desc = target.as_deref().unwrap_or(&ty_str);
        let help = format_explicit_drop_help(self.s, self.file, target_desc, &droppers);
        self.errors.push(LinearInstError {
            file: self.file,
            node: at,
            callee: self.me,
            target,
            ty_str,
            reason: reason.to_owned(),
            help,
        });
    }

    fn check_consumed(&mut self, at: NodeId, b: &LinearBinding, state: &ModeState, reason: &str) {
        if matches!(state.vars.get(&b.decl), Some(VarState::Moved(_) | VarState::Uninit)) {
            return;
        }
        if b.fields_only {
            for &(fk, fty) in &b.fields {
                if !matches!(state.moved_fields.get(&(b.decl, fk)), Some(VarState::Moved(_) | VarState::Uninit)) {
                    self.push_unconsumed(at, Some(b.decl), Some(fk), fty, reason);
                }
            }
        } else {
            self.push_unconsumed(at, Some(b.decl), None, b.ty, reason);
        }
    }

    fn mark_moved(&self, expr: NodeId, at_node: NodeId, state: &mut ModeState, linear: &LinearTracker) {
        let t = self.tree;
        let mut inner = expr;
        loop {
            match t.kind(inner) {
                K::Paren | K::WithMode | K::Ascribe => inner = t.child(inner, 0),
                _ => break,
            }
        }
        if (self.side.contains(expr)
            && (self.side.view_coerce(expr).is_some()
                || matches!(
                    self.side.dyn_op(expr),
                    Some(crate::check::side::DynInfo::Coerce { owned: false, .. } | crate::check::side::DynInfo::Upcast { .. })
                )))
            || (self.side.contains(inner)
                && (self.side.view_coerce(inner).is_some()
                    || matches!(
                        self.side.dyn_op(inner),
                        Some(crate::check::side::DynInfo::Coerce { owned: false, .. } | crate::check::side::DynInfo::Upcast { .. })
                    )))
        {
            return;
        }
        let Some(ty) = self.expr_ty(inner) else {
            return;
        };
        if self.explicit_drop_of(ty).is_none() {
            return;
        }
        let tok = t.span(at_node).start_index();
        if let Some((decl, true)) = self.root_decl(inner) {
            state.vars.insert(decl, VarState::Moved(tok));
        } else if let Some((decl, fk)) = self.direct_field_place(inner)
            && linear.allows_field_move(decl, fk)
        {
            state.moved_fields.insert((decl, fk), VarState::Moved(tok));
        }
    }

    fn unwrap_arg(&self, mut n: NodeId) -> NodeId {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode => n = t.child(n, 0),
                K::Prefix if t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.amp) => {
                    n = t.child(n, 0);
                }
                _ => return n,
            }
        }
    }

    fn detect_deferred_drop(&self, inner: NodeId) -> Option<NodeId> {
        let t = self.tree;
        let mut cur = inner;
        while t.kind(cur) == K::Paren {
            cur = t.child(cur, 0);
        }
        if t.kind(cur) != K::Call || !self.side.contains(cur) {
            return None;
        }
        let callee = t.child(cur, 0);
        let res = match self.side.res(cur) {
            Resolution::None if self.side.contains(callee) => self.side.res(callee),
            r => r,
        };
        let Resolution::Entity(f) = res else { return None };
        let is_exp = match self.s.entities.header(f) {
            Some(Header::Function(fh)) => matches!(fh.drop_attr, DropAttr::Explicit(_)),
            _ => {
                let ent = self.s.entities.get(f);
                let ftree = self.s.sources.tree(ent.file);
                crate::types::header::parse_explicit_drop_attr(self.s, ent.file, ftree.child(ent.node, 0)).is_some()
            }
        };
        if !is_exp {
            return None;
        }
        let recv = if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            if self.side.contains(base) && self.side.ty(base) != Some(self.s.types.type_type()) {
                base
            } else {
                t.nodes(cur).nth(1)?
            }
        } else {
            t.nodes(cur).nth(1)?
        };
        let (decl, true) = self.root_decl(self.unwrap_arg(recv))? else { return None };
        Some(decl)
    }

    fn run_defer(&mut self, entry: DeferEntry, state: &mut ModeState, linear: &mut LinearTracker) {
        if let Some((decl, None)) = entry.drop_target {
            match state.vars.get(&decl).copied() {
                Some(VarState::Moved(_) | VarState::Uninit | VarState::OutSlice) => return,
                Some(VarState::MaybeMoved(_)) => {
                    state.vars.remove(&decl);
                }
                None => {}
            }
        }
        let saved = state.diverged;
        state.diverged = false;
        self.walk(entry.inner, state, linear);
        state.diverged = saved;
    }

    fn unwind(&mut self, at: NodeId, from: usize, state: &mut ModeState, linear: &mut LinearTracker, reason: &str) {
        let top = linear.scopes.len();
        for depth in (from..top).rev() {
            let defers = linear.defers[depth].clone();
            for d in defers.into_iter().rev() {
                self.run_defer(d, state, linear);
            }
            let vars = linear.scopes[depth].clone();
            for b in vars.iter().rev() {
                self.check_consumed(at, b, state, reason);
            }
        }
    }

    fn collect_pat(&mut self, pat: NodeId, scope: &mut SmallVec<[LinearBinding; 4]>) {
        let t = self.tree;
        match t.kind(pat) {
            K::PatBind => {
                if self.side.contains(pat)
                    && let Some(ty) = self.side.ty(pat)
                    && !scope.iter().any(|b| b.decl == pat)
                    && let Some(b) = self.make_binding(pat, ty)
                {
                    scope.push(b);
                }
            }
            K::Wildcard => {
                if self.side.contains(pat)
                    && let Some(ty) = self.side.ty(pat)
                    && self.explicit_drop_of(ty).is_some()
                {
                    self.push_unconsumed(pat, None, None, self.sub(ty), "is ignored by `_`");
                }
            }
            K::PatVariant | K::PatOr => {
                let subs: SmallVec<[NodeId; 4]> = t.nodes(pat).collect();
                for s in subs {
                    self.collect_pat(s, scope);
                }
            }
            _ => {}
        }
    }

    fn walk_block(&mut self, n: NodeId, force_yields: bool, state: &mut ModeState, linear: &mut LinearTracker) {
        let t = self.tree;
        let is_root = n == self.body_root;
        let res_ty = if is_root {
            self.header.result.map(|r| self.sub(r)).unwrap_or_else(|| self.s.types.unit())
        } else {
            self.expr_ty(n).unwrap_or_else(|| self.s.types.unit())
        };
        let yields = force_yields
            || (res_ty != self.s.types.unit()
                && res_ty != self.s.types.never()
                && res_ty != self.s.types.error());
        linear.scopes.push(SmallVec::new());
        linear.defers.push(SmallVec::new());
        let stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
        let count = stmts.len();
        for (si, st) in stmts.into_iter().enumerate() {
            if state.diverged {
                break;
            }
            self.walk(st, state, linear);
            if state.diverged {
                break;
            }
            let is_trailing = yields && si + 1 == count;
            if is_trailing {
                self.mark_moved(st, st, state, linear);
            } else if !matches!(
                t.kind(st),
                K::Var | K::Assign | K::Return | K::Break | K::Continue | K::Defer | K::Discard
            ) && let Some(sty) = self.expr_ty(st)
                && self.explicit_drop_of(sty).is_some()
                && self.root_decl(st).is_none()
            {
                self.push_unconsumed(st, None, None, sty, "is discarded");
            }
        }
        let defers = linear.defers.pop().unwrap_or_default();
        let vars = linear.scopes.pop().unwrap_or_default();
        if !state.diverged {
            for d in defers.into_iter().rev() {
                self.run_defer(d, state, linear);
            }
            for b in vars.iter().rev() {
                self.check_consumed(b.decl, b, state, "goes out of scope");
            }
        }
    }

    fn walk(&mut self, n: NodeId, state: &mut ModeState, linear: &mut LinearTracker) {
        let t = self.tree;
        if state.diverged || t.kind(n) == K::None {
            return;
        }
        if !self.in_generic_ct_if
            && self.side.contains(n)
            && self.side.state(n) == NodeState::Skipped
            && !matches!(t.kind(n), K::Name)
        {
            return;
        }
        match t.kind(n) {
            K::ExprBody => {
                let inner = t.child(n, 0);
                self.walk(inner, state, linear);
                if !state.diverged {
                    self.mark_moved(inner, n, state, linear);
                }
            }
            K::Block => self.walk_block(n, false, state, linear),
            K::Defer => {
                let inner = t.child(n, 0);
                let drop_target = self.detect_deferred_drop(inner).map(|d| (d, None));
                let entry = DeferEntry { inner, drop_target };
                if let Some(defers) = linear.defers.last_mut() {
                    defers.push(entry);
                } else {
                    self.run_defer(entry, state, linear);
                }
            }
            K::Var => {
                let val = t.child(n, 3);
                let is_uninit_val = t.kind(val) == K::None
                    || t.kind(val) == K::Hole
                    || (t.kind(val) == K::Name
                        && t.token(val).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard));
                if is_uninit_val {
                    state.vars.insert(n, VarState::Uninit);
                } else {
                    self.walk(val, state, linear);
                    self.mark_moved(val, n, state, linear);
                    state.clear_decl(n);
                }
                if self.side.contains(n)
                    && let Some(ty) = self.side.ty(n)
                    && let Some(b) = self.make_binding(n, ty)
                    && let Some(scope) = linear.scopes.last_mut()
                    && !scope.iter().any(|x| x.decl == n)
                {
                    scope.push(b);
                }
            }
            K::LetElse => {
                self.walk(t.child(n, 1), state, linear);
                let mut leaving = state.clone();
                self.walk(t.child(n, 2), &mut leaving, linear);
            }
            K::Discard => {
                let cs: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                for c in cs {
                    self.walk(c, state, linear);
                    if !state.diverged
                        && let Some(ty) = self.expr_ty(c)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        let decl = self.root_decl(c).filter(|&(_, w)| w).map(|(d, _)| d);
                        self.push_unconsumed(n, decl, None, ty, "cannot be discarded");
                        if let Some(d) = decl {
                            state.vars.insert(d, VarState::Moved(t.span(n).start_index()));
                        }
                    }
                }
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                self.walk(rhs, state, linear);
                if t.kind(lhs) == K::Name
                    && t.token(lhs).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard)
                {
                    if !state.diverged
                        && let Some(ty) = self.expr_ty(rhs)
                        && self.explicit_drop_of(ty).is_some()
                    {
                        let decl = self.root_decl(rhs).filter(|&(_, w)| w).map(|(d, _)| d);
                        self.push_unconsumed(n, decl, None, ty, "cannot be discarded with `_ = ...`");
                        if let Some(d) = decl {
                            state.vars.insert(d, VarState::Moved(t.span(n).start_index()));
                        }
                    }
                    return;
                }
                if let Some((decl, true)) = self.root_decl(lhs) {
                    if let Some(ty) = self.expr_ty(lhs)
                        && let Some(b) = self.make_binding(decl, ty)
                    {
                        self.check_consumed(n, &b, state, "is overwritten");
                    }
                    self.mark_moved(rhs, n, state, linear);
                    state.clear_decl(decl);
                } else {
                    self.mark_moved(rhs, n, state, linear);
                    if let Some((decl, fk)) = self.direct_field_place(lhs) {
                        state.moved_fields.remove(&(decl, fk));
                    }
                }
            }
            K::Yield => {
                let val = t.yield_value(n);
                if t.kind(val) != K::None {
                    self.walk(val, state, linear);
                    self.mark_moved(val, n, state, linear);
                }
            }
            K::Return => {
                let (_, val) = t.return_parts(n);
                if t.kind(val) != K::None {
                    self.walk(val, state, linear);
                    self.mark_moved(val, n, state, linear);
                }
                self.unwind(n, 0, state, linear, "is not consumed before returning");
                state.diverged = true;
            }
            K::Break => {
                let val = t.child(n, 1);
                if t.kind(val) != K::None {
                    self.walk(val, state, linear);
                    self.mark_moved(val, n, state, linear);
                }
                let depth = linear.exits.last().map_or(linear.scopes.len(), |&(d, _, _)| d);
                self.unwind(n, depth, state, linear, "is not consumed before `break`");
                state.diverged = true;
            }
            K::Continue => {
                let depth = linear
                    .exits
                    .iter()
                    .rev()
                    .find(|&&(_, _, is_loop)| is_loop)
                    .map_or(linear.scopes.len(), |&(d, _, _)| d);
                self.unwind(n, depth, state, linear, "is not consumed before `continue`");
                state.diverged = true;
            }
            K::Labeled => {
                let lbl = t.token(t.child(n, 0)).map(|at| self.tokens.get_identifier(at));
                linear.exits.push((linear.scopes.len(), lbl, false));
                self.walk(t.child(n, 1), state, linear);
                linear.exits.pop();
            }
            K::Call => self.walk_call(n, state, linear),
            K::Tuple | K::Array => {
                let cs: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in cs {
                    self.walk(c, state, linear);
                    self.mark_moved(c, c, state, linear);
                }
            }
            K::StructLit | K::ImplicitStruct => {
                let cs: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in cs {
                    if t.kind(c) == K::FieldInit {
                        let v = t.child(c, 1);
                        self.walk(v, state, linear);
                        if !self.is_borrowed_struct_field(n, c) {
                            self.mark_moved(v, v, state, linear);
                        }
                    } else if t.kind(c) == K::StructBase {
                        self.walk(t.child(c, 0), state, linear);
                    }
                }
            }
            K::Form => self.walk_form(n, state, linear),
            K::Unsafe | K::Scoped => {
                let inner = t.contained(n);
                if t.kind(inner) == K::Block {
                    let u_yields = self.expr_ty(n).is_some_and(|ty| {
                        ty != self.s.types.unit() && ty != self.s.types.never() && ty != self.s.types.error()
                    });
                    self.walk_block(inner, u_yields, state, linear);
                } else {
                    self.walk(inner, state, linear);
                }
            }
            K::Paren | K::Ascribe | K::Suffixed | K::Prefixed | K::Spread | K::Binary | K::Prefix | K::WithMode | K::Postfix | K::Index | K::Interp | K::Placeholder | K::FormatSpec => {
                let cs: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                for c in cs {
                    self.walk(c, state, linear);
                }
            }
            K::Capture => self.walk(t.child(n, 0), state, linear),
            K::Attributed => self.walk(t.child(n, 1), state, linear),
            K::Member => self.walk(t.child(n, 0), state, linear),
            K::Is | K::NotIs => self.walk(t.child(n, 0), state, linear),
            _ => {}
        }
    }

    fn walk_call(&mut self, n: NodeId, state: &mut ModeState, linear: &mut LinearTracker) {
        let t = self.tree;
        let callee = t.child(n, 0);
        let res = if self.side.contains(n) {
            match self.side.res(n) {
                Resolution::None if self.side.contains(callee) => self.side.res(callee),
                r => r,
            }
        } else {
            Resolution::None
        };
        let raw_args: SmallVec<[NodeId; 6]> = t.nodes(n).skip(1).collect();
        let mut all_args: SmallVec<[NodeId; 6]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            let base_is_type_or_mod = self.side.contains(base)
                && matches!(
                    self.side.res(base),
                    Resolution::Entity(te)
                        if matches!(
                            self.s.entities.get(te).kind,
                            crate::units::entity::EntityKind::Struct
                                | crate::units::entity::EntityKind::Enum
                                | crate::units::entity::EntityKind::Union
                                | crate::units::entity::EntityKind::Trait
                                | crate::units::entity::EntityKind::Library
                        )
                );
            let named_non_value = t.kind(base) == K::Name
                && self.side.contains(base)
                && self.side.res(base) == Resolution::None
                && self.root_decl(base).is_none();
            if self.side.contains(base)
                && matches!(self.side.state(base), NodeState::Done)
                && self.side.ty(base) != Some(self.s.types.type_type())
                && !base_is_type_or_mod
                && !named_non_value
            {
                all_args.push(base);
            }
        } else if !matches!(res, Resolution::Entity(_)) {
            self.walk(callee, state, linear);
        }
        all_args.extend_from_slice(&raw_args);
        let is_skipped_panic = self.in_generic_ct_if
            && matches!(res, Resolution::None)
            && t.kind(callee) == K::Name
            && t.token(callee).is_some_and(|tok| self.tokens.get_token_text(tok) == "panic");
        if self.expr_ty(n) == Some(self.s.types.never()) || is_skipped_panic {
            for a in all_args {
                self.walk(self.unwrap_arg(a), state, linear);
            }
            state.diverged = true;
            return;
        }
        let callee_is_fn_val = matches!(res, Resolution::Local(_) | Resolution::Param(_))
            || self
                .expr_ty(callee)
                .is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. }));
        let is_ctor = !callee_is_fn_val
            && self.expr_ty(n).is_some_and(|ty| {
                matches!(self.s.types.get(ty), Type::Nominal { entity, .. }
                    if matches!(self.s.entities.header(*entity), Some(Header::Enum(_) | Header::Record(_))))
            });
        let is_explicit_move = |a: NodeId| {
            let arg = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
            t.kind(arg) == K::WithMode
                && t.token(arg)
                    .is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.move_)
        };
        let Resolution::Entity(f) = res else {
            for a in all_args {
                let inner = self.unwrap_arg(a);
                self.walk(inner, state, linear);
                if is_ctor || is_explicit_move(a) {
                    self.mark_moved(inner, a, state, linear);
                }
            }
            return;
        };
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            for a in all_args {
                let inner = self.unwrap_arg(a);
                self.walk(inner, state, linear);
                if is_ctor {
                    self.mark_moved(inner, a, state, linear);
                }
            }
            return;
        };
        let mut pos_idx = 0usize;
        let mut moves: SmallVec<[(NodeId, Option<LinearFieldKey>, TokenIndex); 2]> = SmallVec::new();
        let mut out_inits: SmallVec<[NodeId; 2]> = SmallVec::new();
        for (arg_i, &a) in all_args.iter().enumerate() {
            let (p_opt, inner) = if t.kind(a) == K::NamedArg {
                let pname = t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok));
                (pname.and_then(|id| h.params.iter().find(|p| p.name == id)), self.unwrap_arg(t.child(a, 1)))
            } else {
                let inner = self.unwrap_arg(a);
                let arg_is_type = self.side.contains(inner)
                    && (self.side.ty(inner) == Some(self.s.types.type_type())
                        || matches!(
                            self.side.res(inner),
                            Resolution::Entity(te)
                                if matches!(
                                    self.s.entities.get(te).kind,
                                    crate::units::entity::EntityKind::Struct
                                        | crate::units::entity::EntityKind::Enum
                                        | crate::units::entity::EntityKind::Union
                                        | crate::units::entity::EntityKind::Trait
                                )
                        ));
                let arg_is_keypath = self.side.contains(inner) && self.side.keypath(inner).is_some();
                let rem_args = all_args.len() - arg_i;
                while h.params.get(pos_idx).is_some_and(|p| {
                    matches!(p.kind, ParamKind::Const | ParamKind::Bake)
                        && !(p.ty == self.s.types.type_type() && arg_is_type)
                        && !arg_is_keypath
                        && h.params[pos_idx + 1..]
                            .iter()
                            .filter(|q| !matches!(q.kind, ParamKind::Const | ParamKind::Bake))
                            .count()
                            >= rem_args
                }) {
                    pos_idx += 1;
                }
                let p = h.params.get(pos_idx);
                if p.is_some_and(|p| p.variadic.is_none()) {
                    pos_idx += 1;
                }
                (p, inner)
            };
            let mode = p_opt.map_or(Mode::Default, |p| p.mode);
            match mode {
                Mode::Out => {
                    let is_out_slice = p_opt.is_some_and(|p| super::Checker::is_slice_ty(self.s, self.sub(p.ty)));
                    if !is_out_slice && let Some((decl, true)) = self.root_decl(inner) {
                        out_inits.push(decl);
                    }
                }
                Mode::Move => {
                    if let Some((decl, true)) = self.root_decl(inner) {
                        moves.push((decl, None, t.span(a).start_index()));
                    } else if let Some((decl, fk)) = self.direct_field_place(inner)
                        && linear.allows_field_move(decl, fk)
                    {
                        moves.push((decl, Some(fk), t.span(a).start_index()));
                    } else {
                        self.walk(inner, state, linear);
                    }
                }
                _ => self.walk(inner, state, linear),
            }
        }
        for (d, fk, tok) in moves {
            match fk {
                None => {
                    state.vars.insert(d, VarState::Moved(tok));
                }
                Some(k) => {
                    state.moved_fields.insert((d, k), VarState::Moved(tok));
                }
            }
        }
        for d in out_inits {
            state.clear_decl(d);
        }
        // Transitive generic call with a linear type argument!
        if f != self.s.well_known.mem_forget.unwrap_or(EntityId::new(-1)) && h.extern_.is_none() {
            let f_ent = self.s.entities.get(f);
            let ext_info = f_ent.owner.and_then(|ext| match self.s.entities.header(ext) {
                Some(Header::Extension { target, binders, .. }) if !binders.is_empty() => Some((ext, *target, binders.len())),
                _ => None,
            });
            let is_fn_gen = h.has_generic_params || !h.is_plain;
            if is_fn_gen || ext_info.is_some() {
                let mut ext_owner = None;
                let mut ext_args: SmallVec<[CtValue; 4]> = SmallVec::new();
                if let Some((ext, target, nbind)) = ext_info {
                    ext_owner = Some(ext);
                    let mut binds: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; nbind];
                    if let Some(&fa) = all_args.first()
                        && let Some(rty) = self.expr_ty(self.unwrap_arg(fa))
                    {
                        crate::types::subst::unify(self.s, target, rty, ext, &mut binds);
                    }
                    for b in binds {
                        ext_args.push(b.unwrap_or(CtValue::Type(self.s.types.error())));
                    }
                }
                let mut fn_owner = None;
                let mut fn_args: SmallVec<[CtValue; 4]> = SmallVec::new();
                if is_fn_gen {
                    fn_owner = Some(f);
                    let mut binds: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; h.params.len()];
                    let mut pi = 0usize;
                    for &a in &all_args {
                        let inner = self.unwrap_arg(a);
                        if let Some(p) = h.params.get(pi) {
                            if let Some(aty) = self.expr_ty(inner) {
                                let pat = if let Some(ext) = ext_owner {
                                    crate::types::subst::subst(self.s, p.ty, ext, &ext_args)
                                } else {
                                    p.ty
                                };
                                crate::types::subst::unify(self.s, pat, aty, f, &mut binds);
                            }
                            if p.variadic.is_none() {
                                pi += 1;
                            }
                        }
                    }
                    for b in binds {
                        fn_args.push(b.unwrap_or(CtValue::Type(self.s.types.error())));
                    }
                }
                let has_lin = ext_args
                    .iter()
                    .chain(fn_args.iter())
                    .any(|v| matches!(v, CtValue::Type(ty) if *ty != self.s.types.error() && self.has_explicit_drop(*ty)));
                if has_lin {
                    self.nested_calls.push((f, LinearSubst { fn_owner, fn_args, ext_owner, ext_args }));
                }
            }
        }
    }

    fn walk_form(&mut self, n: NodeId, state: &mut ModeState, linear: &mut LinearTracker) {
        let t = self.tree;
        let yields = self.expr_ty(n).is_some_and(|ty| {
            ty != self.s.types.unit() && ty != self.s.types.never() && ty != self.s.types.error()
        });
        match t.builtin_form(n) {
            Some(BuiltinForm::If | BuiltinForm::CtIf) => {
                let is_ct_if = t.builtin_form(n) == Some(BuiltinForm::CtIf);
                let caps: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                if caps.len() < 4 {
                    return;
                }
                let saved_in_ct = self.in_generic_ct_if;
                if is_ct_if && self.side.known(caps[0]).is_none() {
                    self.in_generic_ct_if = true;
                }
                let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                arms.push((caps[0], caps[1]));
                for arm in t.nodes(caps[2]) {
                    let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
                    if parts.len() >= 2 {
                        arms.push((parts[0], parts[1]));
                    }
                }
                let else_node = (t.kind(caps[3]) != K::None).then_some(caps[3]);
                let mut fallthrough = state.clone();
                let mut merged: Option<ModeState> = None;
                for (cond, body) in arms {
                    if self.side.known(cond) == Some(false) {
                        continue;
                    }
                    self.walk(cond, &mut fallthrough, linear);
                    let mut branch = fallthrough.clone();
                    self.walk(body, &mut branch, linear);
                    if yields && t.kind(body) != K::Block && !branch.diverged {
                        self.mark_moved(body, body, &mut branch, linear);
                    }
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => ModeState::merge(&acc, &branch),
                    });
                    if self.side.known(cond) == Some(true) {
                        self.in_generic_ct_if = saved_in_ct;
                        *state = merged.expect("set");
                        return;
                    }
                }
                let tail = if let Some(els) = else_node {
                    let mut branch = fallthrough;
                    self.walk(els, &mut branch, linear);
                    if yields && t.kind(els) != K::Block && !branch.diverged {
                        self.mark_moved(els, els, &mut branch, linear);
                    }
                    branch
                } else {
                    fallthrough
                };
                self.in_generic_ct_if = saved_in_ct;
                *state = match merged {
                    None => tail,
                    Some(acc) => ModeState::merge(&acc, &tail),
                };
            }
            Some(BuiltinForm::Match) => {
                let caps: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if caps.len() < 2 {
                    return;
                }
                self.walk(caps[0], state, linear);
                let subj_lin = self.expr_ty(caps[0]).is_some_and(|ty| self.explicit_drop_of(ty).is_some());
                if subj_lin {
                    self.mark_moved(caps[0], n, state, linear);
                }
                let base = state.clone();
                let mut merged: Option<ModeState> = None;
                for arm in t.nodes(caps[1]) {
                    let parts: SmallVec<[NodeId; 3]> = t.nodes(arm).collect();
                    if parts.len() < 3 {
                        continue;
                    }
                    let mut branch = base.clone();
                    let mut sc = SmallVec::new();
                    if subj_lin {
                        self.collect_pat(parts[0], &mut sc);
                    }
                    linear.scopes.push(sc);
                    linear.defers.push(SmallVec::new());
                    if t.kind(parts[1]) != K::None {
                        self.walk(parts[1], &mut branch, linear);
                    }
                    self.walk(parts[2], &mut branch, linear);
                    if yields && t.kind(parts[2]) != K::Block && !branch.diverged {
                        self.mark_moved(parts[2], parts[2], &mut branch, linear);
                    }
                    let arm_defers = linear.defers.pop().unwrap_or_default();
                    let arm_vars = linear.scopes.pop().unwrap_or_default();
                    if !branch.diverged {
                        for d in arm_defers.into_iter().rev() {
                            self.run_defer(d, &mut branch, linear);
                        }
                        for b in arm_vars.iter().rev() {
                            self.check_consumed(b.decl, b, &branch, "goes out of scope");
                        }
                    }
                    merged = Some(match merged {
                        None => branch,
                        Some(acc) => ModeState::merge(&acc, &branch),
                    });
                }
                if let Some(m) = merged {
                    *state = m;
                }
            }
            Some(BuiltinForm::While) => {
                let caps: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                if caps.len() >= 4 {
                    self.walk(caps[0], state, linear);
                    let mut iter = state.clone();
                    linear.exits.push((linear.scopes.len(), None, true));
                    self.walk(caps[2], &mut iter, linear);
                    self.walk(caps[3], &mut iter, linear);
                    linear.exits.pop();
                }
            }
            Some(BuiltinForm::For) => {
                let caps: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                if let Some(&body) = caps.last() {
                    let mut iter = state.clone();
                    linear.exits.push((linear.scopes.len(), None, true));
                    self.walk(body, &mut iter, linear);
                    linear.exits.pop();
                }
            }
            Some(BuiltinForm::Loop) => {
                if let Some(body) = t.nodes(n).last() {
                    linear.exits.push((linear.scopes.len(), None, true));
                    self.walk(body, state, linear);
                    linear.exits.pop();
                }
            }
            _ => {}
        }
    }

    fn is_borrowed_struct_field(&self, struct_lit: NodeId, field_init: NodeId) -> bool {
        let Some(ty) = self.expr_ty(struct_lit) else {
            return false;
        };
        let Type::Nominal { entity, .. } = *self.s.types.get(ty) else {
            return false;
        };
        let Some(Header::Record(rec)) = self.s.entities.header(entity) else {
            return false;
        };
        let fname_node = self.tree.child(field_init, 0);
        let Some(tok) = self.tree.token(fname_node) else {
            return false;
        };
        let name = self.tokens.get_identifier(tok);
        rec.fields
            .iter()
            .find(|f| f.name == name)
            .is_some_and(|f| matches!(f.mode, Mode::In | Mode::Inout))
    }
}
