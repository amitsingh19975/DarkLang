//! Overload resolution, named/default argument arrangement, and generic candidate instantiation/caching.

use smallvec::SmallVec;

use super::side::{NodeState, Resolution, VariadicCall};
use super::{CalleeDesc, Checker, DefaultType, Fit, Method, Problem, Val, Visit};
use crate::comptime::fold::{Env, Folder, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Header, ParamKind, ParamMatch, Variadic, fixed_array_type, slice_type};
use crate::types::ty::Type;

/// Arguments arranged in parameter order: borrowed without copying in the common positional case.
enum Arranged<'b> {
    Borrowed(&'b [(NodeId, Val)]),
    Owned(SmallVec<[(NodeId, Val); 4]>),
    /// Variadic call: `pre` maps to `h.params[..v_idx]`, `pack` maps to `h.params[v_idx]`,
    /// `post` maps to `h.params[v_idx + 1..]` (by name, default, or positionally after a named variadic pack).
    Variadic {
        v_idx: usize,
        /// True when the variadic parameter itself was passed by name (`args = [1, 2, 3]`, `args = xs`):
        /// `pack` holds that single container expression directly instead of spread/element items.
        named_pack: bool,
        pre: SmallVec<[(NodeId, Val); 4]>,
        pack: SmallVec<[(NodeId, Val); 4]>,
        post: SmallVec<[(NodeId, Val); 2]>,
    },
}

impl<'b> Arranged<'b> {
    #[inline(always)]
    fn as_slice(&self) -> &[(NodeId, Val)] {
        match self {
            Arranged::Borrowed(s) => s,
            Arranged::Owned(v) => v.as_slice(),
            Arranged::Variadic { .. } => &[],
        }
    }

    fn into_owned(self) -> Arranged<'static> {
        match self {
            Arranged::Borrowed(s) => Arranged::Owned(SmallVec::from_slice(s)),
            Arranged::Owned(v) => Arranged::Owned(v),
            Arranged::Variadic { v_idx, named_pack, pre, pack, post } => {
                Arranged::Variadic { v_idx, named_pack, pre, pack, post }
            }
        }
    }

    fn has_open(&self, c: &Checker<'_>) -> bool {
        let is_open_val = |&(_, val): &(NodeId, Val)| matches!(val, Val::Typed(t) if c.is_open(t));
        match self {
            Arranged::Borrowed(s) => s.iter().any(is_open_val),
            Arranged::Owned(v) => v.iter().any(is_open_val),
            Arranged::Variadic { pre, pack, post, .. } => {
                pre.iter().any(is_open_val) || pack.iter().any(is_open_val) || post.iter().any(is_open_val)
            }
        }
    }
}

/// One element or spread inside a variadic call's pack arguments.
enum PackItem {
    Elem(Val),
    FixedSpread { elem_ty: TypeId },
    SoftArraySpread { elems: SmallVec<[(NodeId, Val); 4]> },
    SliceSpread { elem_ty: TypeId },
}

impl<'a> Checker<'a> {
    /// Resolves a call of extension methods: their signatures given the arguments their extensions' binders got.
    pub(super) fn overload_methods(&mut self, n: NodeId, what: CalleeDesc, methods: &[Method], args: &[NodeId]) -> Visit {
        let has_inst = methods.iter().any(|m| m.inst.is_some());
        if has_inst {
            self.instances.clear();
            self.instances.extend(
                methods
                    .iter()
                    .filter_map(|m| m.inst.as_ref().map(|(ext, a)| (m.f, *ext, a.clone()))),
            );
        }
        let candidates: SmallVec<[EntityId; 4]> = methods.iter().map(|m| m.f).collect();
        let visit = self.overload(n, what, &candidates, args);
        if has_inst {
            self.instances.clear();
        }
        visit
    }

    /// Read-only check: whether any candidate in `methods` can accept `args` (with no diagnostics recorded).
    /// Used on `DynDispatch(Tr)` receivers so `extend Dyn(Tr)` overloads coexist with `Tr`'s vtable methods.
    pub(super) fn any_method_fits(
        &mut self,
        n: NodeId,
        methods: &[Method],
        args: &[NodeId],
    ) -> Result<bool, Visit> {
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for &a in args {
            vals.push((a, self.arg_value(a)?));
        }
        self.any_method_fits_vals(n, methods, &vals)
    }

    /// Read-only check: whether any candidate in `methods` can accept already-evaluated `vals` (no diagnostics).
    pub(super) fn any_method_fits_vals(
        &mut self,
        n: NodeId,
        methods: &[Method],
        vals: &[(NodeId, Val)],
    ) -> Result<bool, Visit> {
        let has_named = vals.iter().any(|&(a, _)| self.tree.kind(a) == K::NamedArg);
        let any_open = vals.iter().any(|&(_, v)| matches!(v, Val::Typed(t) if self.is_open(t)));
        let has_inst = methods.iter().any(|m| m.inst.is_some());
        if has_inst {
            self.instances.clear();
            self.instances.extend(
                methods
                    .iter()
                    .filter_map(|m| m.inst.as_ref().map(|(ext, a)| (m.f, *ext, a.clone()))),
            );
        }
        let mut found = false;
        for m in methods {
            if let Some((arranged, h)) = self.arrange(m.f, n, vals, has_named)? {
                let res = self.try_arranged(n, m.f, h, &arranged, any_open, None, true, false, None);
                if matches!(res, Ok(Some(_))) {
                    found = true;
                    break;
                }
                if let Err(v @ (Visit::Wait(_) | Visit::Blocked)) = res {
                    if has_inst {
                        self.instances.clear();
                    }
                    return Err(v);
                }
            }
        }
        if has_inst {
            self.instances.clear();
        }
        Ok(found)
    }

    /// Resolves extension methods for values already known (a receiver that is no node of its own: an iterator, or an operator).
    pub(super) fn resolve_methods(
        &mut self,
        n: NodeId,
        what: CalleeDesc,
        methods: &[Method],
        vals: &[(NodeId, Val)],
    ) -> Result<TypeId, Visit> {
        self.resolve_methods_detailed(n, what, methods, vals, false).map(|(t, _)| t)
    }

    /// Like `resolve_methods`, also returning `(winner, params, unique_sig)` when resolved cleanly so `operator()`
    /// can populate `CheckCaches::resolved_ops`. When `track_int_sig` is true, `unique_sig` verifies that no other
    /// candidate could match for any integer literal value.
    pub(super) fn resolve_methods_detailed(
        &mut self,
        n: NodeId,
        what: CalleeDesc,
        methods: &[Method],
        vals: &[(NodeId, Val)],
        track_int_sig: bool,
    ) -> Result<(TypeId, Option<(EntityId, SmallVec<[TypeId; 4]>, bool)>), Visit> {
        let has_inst = methods.iter().any(|m| m.inst.is_some());
        if has_inst {
            self.instances.clear();
            self.instances.extend(
                methods
                    .iter()
                    .filter_map(|m| m.inst.as_ref().map(|(ext, a)| (m.f, *ext, a.clone()))),
            );
        }
        let candidates: SmallVec<[EntityId; 4]> = methods.iter().map(|m| m.f).collect();
        let r = self.resolve_vals_inner(n, what, &candidates, vals, track_int_sig);
        if has_inst {
            self.instances.clear();
        }
        r
    }

    /// A call whose callee is several functions, or a generic one: its arguments by position.
    pub(super) fn overloaded_call(&mut self, n: NodeId, candidates: &[EntityId]) -> Visit {
        let t = self.tree;
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        self.overload(n, CalleeDesc::Name(t.child(n, 0)), candidates, &args)
    }

    /// The one candidate whose parameters `args` fit: its binders bound by the arguments' types (and their bounds
    /// hold), its dependent parameter types and `where` folded with them. A literal takes its parameter's type, or
    /// the default when nothing else binds it (literals default late).
    pub(super) fn overload(&mut self, n: NodeId, what: CalleeDesc, candidates: &[EntityId], args: &[NodeId]) -> Visit {
        match self.resolve(n, what, candidates, args) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// `overload`'s work: the result type of the one candidate that fits.
    fn resolve(&mut self, n: NodeId, what: CalleeDesc, candidates: &[EntityId], args: &[NodeId]) -> Result<TypeId, Visit> {
        // every argument first: a wait comes before any report
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for &a in args {
            vals.push((a, self.arg_value(a)?));
        }
        self.resolve_vals(n, what, candidates, &vals)
    }

    /// An argument's value: unwraps `name = v`, spread `...xs`, and call-site mode markers (`&x`, `inout x`, `out x`, `in x`, `move x`).
    #[inline]
    pub(super) fn arg_value(&mut self, a: NodeId) -> Result<Val, Visit> {
        let expr = if self.tree.kind(a) == K::NamedArg {
            self.tree.child(a, 1)
        } else {
            a
        };
        if matches!(self.tree.kind(expr), K::Spread | K::ArgSplice) {
            return self.value(self.tree.child(expr, 0));
        }
        if let Some((marker, inner)) = self.arg_mode_marker(expr) {
            return match marker {
                super::expr::CallArgMarker::Inout | super::expr::CallArgMarker::Out => {
                    let ty = self.place(inner)?;
                    self.side.set(expr, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                super::expr::CallArgMarker::Amp
                | super::expr::CallArgMarker::In
                | super::expr::CallArgMarker::Move => {
                    let val = self.value(inner)?;
                    if let Val::Typed(ty) = val {
                        self.side.set(expr, NodeState::Done, Some(ty));
                    }
                    Ok(val)
                }
            };
        }
        self.value(expr)
    }

    /// The arguments in `f`'s parameters' order: by position, then by name (`at = at`), and a parameter with a default
    /// that none gives counts as given (its default's type). None when they don't line up.
    fn arrange<'b>(
        &mut self,
        f: EntityId,
        n: NodeId,
        vals: &'b [(NodeId, Val)],
        has_named: bool,
    ) -> Result<Option<(Arranged<'b>, &'a FnHeader)>, Visit> {
        let Header::Function(h) = self.header(f)? else { return Ok(None) };
        let t = self.tree;
        if let Some(v_idx) = h.variadic_index() {
            let named_id = |c: &Self, a: NodeId| c.tokens.get_identifier(t.token(t.child(a, 0)).expect("a name"));
            let v_name = h.params[v_idx].name;
            let named_v_pos = vals
                .iter()
                .position(|&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == v_name);
            if let Some(v_pos) = named_v_pos {
                // Named variadic pack (`test(4, args = [1, 2, 3, 4], 5)` or `test(4, args = xs, b = 5)`):
                // Positional args before `args = ...` bind to `h.params[..v_idx]`, and positional args after it
                // bind to `h.params[v_idx + 1..]`; remaining params bind by name or default.
                let mut seen_named = SmallVec::<[usize; 4]>::new();
                for &(a, _) in vals.iter().filter(|&&(a, _)| t.kind(a) == K::NamedArg) {
                    if t.kind(t.child(a, 1)) == K::Spread {
                        return Ok(None);
                    }
                    let id = named_id(self, a);
                    let Some(pi) = h.params.iter().position(|p| p.name == id) else {
                        return Ok(None);
                    };
                    if seen_named.contains(&pi) {
                        return Ok(None);
                    }
                    seen_named.push(pi);
                }
                let pos_before: SmallVec<[(NodeId, Val); 4]> = vals[..v_pos]
                    .iter()
                    .copied()
                    .filter(|&(a, _)| t.kind(a) != K::NamedArg)
                    .collect();
                let pos_after: SmallVec<[(NodeId, Val); 4]> = vals[v_pos + 1..]
                    .iter()
                    .copied()
                    .filter(|&(a, _)| t.kind(a) != K::NamedArg)
                    .collect();
                if pos_before.len() > v_idx
                    || pos_after.len() > h.params.len() - 1 - v_idx
                    || pos_before.iter().any(|&(a, _)| t.kind(a) == K::Spread)
                    || pos_after.iter().any(|&(a, _)| t.kind(a) == K::Spread)
                {
                    return Ok(None);
                }
                let mut pre = SmallVec::<[(NodeId, Val); 4]>::with_capacity(v_idx);
                for (i, p) in h.params[..v_idx].iter().enumerate() {
                    if i < pos_before.len() {
                        if seen_named.contains(&i) {
                            return Ok(None);
                        }
                        pre.push(pos_before[i]);
                    } else if let Some(&(a, v)) =
                        vals.iter().find(|&&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == p.name)
                    {
                        pre.push((t.child(a, 1), v));
                    } else if p.default.is_some() {
                        let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                        pre.push((n, Val::Typed(ty)));
                    } else {
                        return Ok(None);
                    }
                }
                let (va, vv) = vals[v_pos];
                let pack: SmallVec<[(NodeId, Val); 4]> = smallvec::smallvec![(t.child(va, 1), vv)];
                let mut post = SmallVec::<[(NodeId, Val); 2]>::new();
                for (off, p) in h.params[v_idx + 1..].iter().enumerate() {
                    let pi = v_idx + 1 + off;
                    if off < pos_after.len() {
                        if seen_named.contains(&pi) {
                            return Ok(None);
                        }
                        post.push(pos_after[off]);
                    } else if let Some(&(a, v)) =
                        vals.iter().find(|&&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == p.name)
                    {
                        post.push((t.child(a, 1), v));
                    } else if p.default.is_some() {
                        let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                        post.push((n, Val::Typed(ty)));
                    } else {
                        return Ok(None);
                    }
                }
                return Ok(Some((Arranged::Variadic { v_idx, named_pack: true, pre, pack, post }, h)));
            }
            let positional: SmallVec<[(NodeId, Val); 4]> =
                vals.iter().copied().filter(|&(a, _)| t.kind(a) != K::NamedArg).collect();
            if positional.len() < v_idx {
                return Ok(None);
            }
            // Spread `...xs` is only valid inside the variadic parameter's arguments.
            if positional[..v_idx].iter().any(|&(a, _)| t.kind(a) == K::Spread) {
                return Ok(None);
            }
            // Parameters after the variadic one are given by name when the variadic itself is positional.
            for &(a, _) in vals.iter().filter(|&&(a, _)| t.kind(a) == K::NamedArg) {
                let id = named_id(self, a);
                match h.params.iter().position(|p| p.name == id) {
                    Some(i) if i > v_idx => {}
                    _ => return Ok(None),
                }
            }
            let pre: SmallVec<[(NodeId, Val); 4]> = positional[..v_idx].iter().copied().collect();
            let pack: SmallVec<[(NodeId, Val); 4]> = positional[v_idx..].iter().copied().collect();
            let mut post = SmallVec::<[(NodeId, Val); 2]>::new();
            for p in &h.params[v_idx + 1..] {
                if let Some(&(a, v)) = vals.iter().find(|&&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == p.name) {
                    let val_node = t.child(a, 1);
                    if t.kind(val_node) == K::Spread {
                        return Ok(None);
                    }
                    post.push((val_node, v));
                } else if p.default.is_some() {
                    let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                    post.push((n, Val::Typed(ty)));
                } else {
                    return Ok(None);
                }
            }
            return Ok(Some((Arranged::Variadic { v_idx, named_pack: false, pre, pack, post }, h)));
        }
        // Named arguments cannot be `...` spreads.
        if vals.iter().any(|&(a, _)| t.kind(a) == K::NamedArg && t.kind(t.child(a, 1)) == K::Spread) {
            return Ok(None);
        }
        let has_spread = vals.iter().any(|&(a, _)| t.kind(a) == K::Spread);
        let has_arg_splice = vals.iter().any(|&(a, _)| t.kind(a) == K::ArgSplice);
        let trailing_last_block = vals.last().is_some_and(|&(a, _)| {
            matches!(t.kind(a), K::Block | K::Closure | K::MoveClosure)
        }) && h.params.len() >= 2
            && !vals.iter().any(|&(a, _)| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok))
                        == Some(h.params.last().unwrap().name)
            })
            && (has_named
                || (vals.len() < h.params.len()
                    && h.params.last().is_some_and(|p| p.default.is_none() && p.default_val.is_none())));
        let type_ty = self.s.types.type_type();
        let res_has_param = h.result.is_some_and(|r| self.holds_param_of(r, f));
        let can_infer_type = |p: &crate::types::header::Param| {
            p.kind != ParamKind::Run && p.ty == type_ty && res_has_param && !p.written
        };
        if !has_named && !has_spread && !has_arg_splice && !trailing_last_block {
            if vals.len() == h.params.len() {
                return Ok(Some((Arranged::Borrowed(vals), h)));
            }
            if vals.len() > h.params.len()
                || !h.params[vals.len()..]
                    .iter()
                    .all(|p| p.default.is_some() || p.default_val.is_some() || p.caller || can_infer_type(p))
            {
                return Ok(None);
            }
            let mut out = SmallVec::from_slice(vals);
            for p in &h.params[vals.len()..] {
                if p.caller {
                    let Some(scope_ty) = self.caller_return_scope_ty(n)? else {
                        return Ok(None);
                    };
                    out.push((n, Val::Typed(scope_ty)));
                } else {
                    let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                    out.push((n, Val::Typed(ty)));
                }
            }
            return Ok(Some((Arranged::Owned(out), h)));
        }
        let mut positional = SmallVec::<[(NodeId, Val); 4]>::new();
        let mut spliced_named = SmallVec::<[(dark_lang_common::value_store::IdentifierId, NodeId, Val); 4]>::new();
        let main_vals = if trailing_last_block { &vals[..vals.len() - 1] } else { vals };
        for &(a, v) in main_vals {
            if t.kind(a) == K::NamedArg {
                continue;
            }
            if t.kind(a) == K::ArgSplice {
                let Val::Typed(sty) = v else { return Ok(None) };
                match self.s.types.get(sty).clone() {
                    Type::Tuple { elems, names } if names.len() == elems.len() && !names.is_empty() => {
                        for (&name, &fty) in names.iter().zip(elems.iter()) {
                            spliced_named.push((name, a, Val::Typed(fty)));
                        }
                    }
                    Type::Nominal { .. } => {
                        let Some((s_owner, s_h, s_args)) = self.record_of(sty)? else { return Ok(None) };
                        let s_fields = self.record_fields_of(s_owner, s_h, s_args)?;
                        for f in s_fields.iter().filter(|f| !f.compile_time) {
                            let fty = self.subst(f.ty, s_owner, s_args);
                            spliced_named.push((f.name, a, Val::Typed(fty)));
                        }
                    }
                    _ => return Ok(None),
                }
            } else if t.kind(a) == K::Spread {
                match v {
                    Val::Array(arr) | Val::Tuple(arr) => {
                        let elems: SmallVec<[NodeId; 4]> = t.nodes(arr).collect();
                        for e in elems {
                            let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                            positional.push((e, self.value(e)?));
                        }
                    }
                    Val::Typed(ty) => {
                        if let Type::Tuple { elems, .. } = self.s.types.get(ty).clone() {
                            for ety in elems.iter().copied() {
                                positional.push((a, Val::Typed(ety)));
                            }
                        } else if let Some((elem_ty, count)) = self.array_parts(ty) {
                            for _ in 0..count as usize {
                                positional.push((a, Val::Typed(elem_ty)));
                            }
                        } else {
                            return Ok(None);
                        }
                    }
                    _ => return Ok(None),
                }
            } else {
                positional.push((a, v));
            }
        }
        if positional.len() > h.params.len() {
            return Ok(None);
        }
        let named_id = |c: &Self, a: NodeId| c.tokens.get_identifier(t.token(t.child(a, 0)).expect("a name"));
        // a name that is no parameter, or one given by position too
        for &(a, _) in vals.iter().filter(|&&(a, _)| t.kind(a) == K::NamedArg) {
            let id = named_id(self, a);
            match h.params.iter().position(|p| p.name == id) {
                Some(i) if i >= positional.len() => {}
                _ => return Ok(None),
            }
        }
        for &(id, _, _) in &spliced_named {
            match h.params.iter().position(|p| p.name == id) {
                Some(i) if i >= positional.len() => {}
                _ => return Ok(None),
            }
        }
        let mut out = positional;
        let base_len = out.len();
        let last_param_idx = h.params.len().saturating_sub(1);
        for (off, p) in h.params[base_len..].iter().enumerate() {
            let p_idx = base_len + off;
            if trailing_last_block && p_idx == last_param_idx {
                out.push(*vals.last().unwrap());
            } else if let Some(&(a, v)) = vals.iter().find(|&&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == p.name) {
                out.push((t.child(a, 1), v));
            } else if let Some(&(_, a, v)) = spliced_named.iter().find(|&&(id, _, _)| id == p.name) {
                out.push((a, v));
            } else if p.caller {
                let Some(scope_ty) = self.caller_return_scope_ty(n)? else {
                    return Ok(None);
                };
                out.push((n, Val::Typed(scope_ty)));
            } else if p.default.is_some() || p.default_val.is_some() || can_infer_type(p) {
                let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                out.push((n, Val::Typed(ty)));
            } else {
                return Ok(None);
            }
        }
        Ok(Some((Arranged::Owned(out), h)))
    }

    /// Whether the expression `n` of `file` (an extension's `where`) names a trait.
    fn names_a_trait(&self, file: crate::ids::FileId, n: NodeId) -> bool {
        use crate::names::scope::{Lookup, lookup};
        let tree = self.s.sources.tree(file);
        let named = tree.kind(n) == K::Name
            && tree.token(n).is_some_and(|at| {
                let id = self.s.sources.lexed(file).get_identifier(at);
                matches!(lookup(&self.s.sources, &self.s.entities, file, id), Lookup::Found(found)
                    if found.iter().any(|&e| self.s.entities.get(e).kind == crate::units::entity::EntityKind::Trait))
            });
        named || tree.nodes(n).any(|c| self.names_a_trait(file, c))
    }

    /// `resolve` for arguments already read.
    pub(super) fn resolve_vals(
        &mut self,
        n: NodeId,
        what: CalleeDesc,
        candidates: &[EntityId],
        vals: &[(NodeId, Val)],
    ) -> Result<TypeId, Visit> {
        self.resolve_vals_inner(n, what, candidates, vals, false).map(|(t, _)| t)
    }

    fn resolve_vals_inner(
        &mut self,
        n: NodeId,
        what: CalleeDesc,
        candidates: &[EntityId],
        vals: &[(NodeId, Val)],
        track_int_sig: bool,
    ) -> Result<(TypeId, Option<(EntityId, SmallVec<[TypeId; 4]>, bool)>), Visit> {
        let has_named = vals.iter().any(|&(a, _)| self.tree.kind(a) == K::NamedArg);
        let open = vals.iter().any(|&(_, v)| matches!(v, Val::Typed(t) if self.is_open(t)));
        let mut fits = SmallVec::<[(EntityId, Fit, Arranged<'_>); 2]>::new();
        let mut sig_matches = 0usize;
        for &f in candidates {
            let Some((arranged, h)) = self.arrange(f, n, vals, has_named)? else { continue };
            let args_open = open || arranged.has_open(self);
            let mut matched_sig = false;
            let res = self.try_arranged(
                n,
                f,
                h,
                &arranged,
                args_open,
                None,
                false,
                false,
                track_int_sig.then_some(&mut matched_sig),
            )?;
            if matched_sig {
                sig_matches += 1;
            }
            if let Some(fit) = res {
                fits.push((f, fit, arranged));
            }
        }
        if fits.len() > 1 && fits.iter().any(|(_, fit, _)| !fit.used_unsigned_fallback) {
            fits.retain(|(_, fit, _)| !fit.used_unsigned_fallback);
        }
        // Prefer overloads with more compile-time value/tag pattern matches (`fn(0)` beats `fn(n: i32)`).
        if fits.len() > 1 {
            let max_vm = fits
                .iter()
                .map(|(f, _, _)| match self.s.entities.header(*f) {
                    Some(Header::Function(h)) => h.params.iter().filter(|p| p.value_match.is_some()).count(),
                    _ => 0,
                })
                .max()
                .unwrap_or(0);
            if max_vm > 0 {
                fits.retain(|(f, _, _)| match self.s.entities.header(*f) {
                    Some(Header::Function(h)) => h.params.iter().filter(|p| p.value_match.is_some()).count() == max_vm,
                    _ => false,
                });
            }
        }
        // A method written for a type replaces a blanket `extend $T` one that takes the same arguments, whatever the two
        // return: an enum's own `tag` is the one meant, not the one every enum has. Not a blanket over a trait's types
        // (`extend $A where Allocator(A)`): that one adds to what each of them has, an overload by result among them.
        if fits.len() > 1 {
            let default_for = |f: EntityId| {
                self.s.entities.get(f).owner.is_some_and(|x| match self.s.entities.header(x) {
                    Some(Header::Extension { target, where_, .. }) if matches!(self.s.types.get(*target), Type::Param { .. }) => {
                        !where_.is_some_and(|w| self.names_a_trait(self.s.entities.get(x).file, w))
                    }
                    _ => false,
                })
            };
            // the parameters after the receiver
            let rest = |f: EntityId| match self.s.entities.header(f) {
                Some(Header::Function(h)) => h.params.iter().skip(1).map(|p| p.ty).collect::<SmallVec<[TypeId; 4]>>(),
                _ => SmallVec::new(),
            };
            let own: SmallVec<[SmallVec<[TypeId; 4]>; 2]> = fits
                .iter()
                .filter(|(f, _, _)| !default_for(*f) && self.s.entities.get(*f).owner.is_some())
                .map(|(f, _, _)| rest(*f))
                .collect();
            if !own.is_empty() {
                fits.retain(|(f, _, _)| !default_for(*f) || !own.contains(&rest(*f)));
            }
        }
        // C++'s ordering (`ordering`): a signature another's pattern covers, then conditions that include another's.
        // Only where every fit is certain: what a generic body leaves open is its instance's to order.
        if fits.len() > 1 && fits.iter().all(|(_, fit, _)| fit.sure) {
            let candidates: SmallVec<[EntityId; 4]> = fits.iter().map(|(f, _, _)| *f).collect();
            // a blanket over a trait's types adds overloads to each of them: one that gives something else is picked by
            // the type expected, so neither is more precise than the other
            let adds: SmallVec<[bool; 4]> = candidates
                .iter()
                .map(|&f| {
                    self.s.entities.get(f).owner.is_some_and(|x| match self.s.entities.header(x) {
                        Some(Header::Extension { target, where_, .. }) if matches!(self.s.types.get(*target), Type::Param { .. }) => {
                            where_.is_some_and(|w| self.names_a_trait(self.s.entities.get(x).file, w))
                        }
                        _ => false,
                    })
                })
                .collect();
            let apart = |i: usize, j: usize| (adds[i] || adds[j]) && fits[i].1.result != fits[j].1.result;
            let mut kept = self.keep_most_precise(&candidates, vals.len(), &apart).into_iter();
            fits.retain(|_| kept.next().unwrap_or(true));
        }
        // Prefer the more specific signature (section 20): a member of an `extend` of some type beats one of a blanket
        // `extend $T`, and then a candidate whose parameters name fewer open type parameters beats one that is generic
        // over them, so a type's own `eq` (a generic type's too) beats the structural one. Candidates that give different
        // results are left to the expected type (overloading on the result).
        if fits.len() > 1 && fits.iter().all(|(_, fit, _)| fit.result == fits[0].1.result) {
            let generality = |f: EntityId| {
                let blanket = self.s.entities.get(f).owner.is_some_and(|x| {
                    matches!(self.s.entities.header(x), Some(Header::Extension { target, .. }) if matches!(self.s.types.get(*target), Type::Param { .. }))
                });
                let open = match self.s.entities.header(f) {
                    Some(Header::Function(h)) => h.params.iter().filter(|p| self.s.types.has_param(p.ty)).count(),
                    _ => usize::MAX,
                };
                (blanket, open)
            };
            if let Some(best) = fits.iter().map(|(f, _, _)| generality(*f)).min()
                && fits.iter().any(|(f, _, _)| generality(*f) != best)
            {
                fits.retain(|(f, _, _)| generality(*f) == best);
            }
        }
        // Prefer exact parameter type matches over implicit `View`/`Dyn` coercions
        // (e.g. `String.eq(in String)` beats `String.eq(in str)` when comparing two `String`s).
        if fits.len() > 1 && fits.iter().all(|(_, fit, _)| fit.result == fits[0].1.result) {
            let coerced_count = |fit: &Fit, arranged: &Arranged<'_>| -> usize {
                let slice: &[(NodeId, Val)] = match arranged {
                    Arranged::Borrowed(s) => s,
                    Arranged::Owned(s) => s.as_slice(),
                    Arranged::Variadic { pre, .. } => pre.as_slice(),
                };
                fit.params
                    .iter()
                    .zip(slice.iter())
                    .filter(|&(&pty, &(_, v))| matches!(v, Val::Typed(at) if at != pty))
                    .count()
            };
            if let Some(best) = fits.iter().map(|(_, fit, arr)| coerced_count(fit, arr)).min()
                && fits.iter().any(|(_, fit, arr)| coerced_count(fit, arr) != best)
            {
                fits.retain(|(_, fit, arr)| coerced_count(fit, arr) == best);
            }
        }
        // Prefer scalar numeric parameters over SIMD splat when an untyped scalar literal fits both
        // (e.g. `mat * 2` picks `Mat * T -> Mat` over `Mat * Simd(T, .fixed(C)) -> Simd(T, .fixed(R))`).
        if fits.len() > 1 {
            let splat_count = |fit: &Fit, arranged: &Arranged<'_>| -> usize {
                let slice: &[(NodeId, Val)] = match arranged {
                    Arranged::Borrowed(s) => s,
                    Arranged::Owned(s) => s.as_slice(),
                    Arranged::Variadic { pre, .. } => pre.as_slice(),
                };
                fit.params
                    .iter()
                    .zip(slice.iter())
                    .filter(|&(&pty, &(_, v))| {
                        matches!(v, Val::Int(_) | Val::BigInt(_) | Val::Real(_))
                            && matches!(
                                self.s.types.get(pty),
                                Type::Int { lanes, scalable, .. }
                                | Type::Float { lanes, scalable, .. }
                                | Type::Mask { lanes, scalable }
                                    if *lanes > 1 || *scalable
                            )
                    })
                    .count()
            };
            if let Some(best) = fits.iter().map(|(_, fit, arr)| splat_count(fit, arr)).min()
                && fits.iter().any(|(_, fit, arr)| splat_count(fit, arr) != best)
            {
                fits.retain(|(_, fit, arr)| splat_count(fit, arr) == best);
            }
        }
        // At compile time an interpolated string may be a `str` too; where a `Text` is also taken it stays one, as it
        // is at run time (`#run println(f"{n}")`).
        if fits.len() > 1
            && vals.iter().any(|&(_, v)| matches!(v, Val::Interp(_)))
            && let Some(str_ty) = self.s.well_known.default_string.and_then(|e| match self.s.entities.header(e) {
                Some(crate::types::header::Header::Constant(crate::comptime::value::CtValue::Type(t))) => Some(*t),
                _ => None,
            })
        {
            let as_str = |fit: &Fit, arranged: &Arranged<'_>| -> usize {
                let slice: &[(NodeId, Val)] = match arranged {
                    Arranged::Borrowed(s) => s,
                    Arranged::Owned(s) => s.as_slice(),
                    Arranged::Variadic { pre, .. } => pre.as_slice(),
                };
                fit.params.iter().zip(slice.iter()).filter(|&(&pty, &(_, v))| matches!(v, Val::Interp(_)) && pty == str_ty).count()
            };
            if let Some(best) = fits.iter().map(|(_, fit, arr)| as_str(fit, arr)).min() {
                fits.retain(|(_, fit, arr)| as_str(fit, arr) == best);
            }
        }
        if fits.len() > 1 {
            self.disambiguate_fits_by_mode(n, &mut fits);
        }
        // in a generic body, what its binders decide and its bounds don't is the instance's (section 19)
        if fits.is_empty() && open {
            return Ok((self.s.types.deferred(), None));
        }
        // Left-to-right closure synthesis: if an earlier argument / receiver bound the closure's parameter types
        // while the closure's return type binds another generic (`apply(10i64, { |x| x + 1 })`, `opt.map({ |x| x * 2 })`),
        // seed the closure's parameter types and block this call until the closure body synthesizes its return type!
        if fits.is_empty()
            && vals.iter().any(|&(_, v)| {
                matches!(v, Val::Closure(c) | Val::Block(c) if self.side.state(c) == NodeState::Soft)
            })
            && self.try_seed_closures(n, candidates, vals, has_named)?
        {
            return Err(Visit::Blocked);
        }
        // Uniform deferral for ALL generic calls and operators (`1 + 2`, `1.5 + 2.5`, custom `2 ** 3`, `add(1, 2)`,
        // `wrap(42)`, `makeNone()`): whenever a candidate's return type carries generic parameters not yet bound by
        // any concrete argument, defer to the expected return type (or settle with defaults / NeedsType at statement wall).
        if fits.is_empty() {
            let mut deferred_cands = SmallVec::<[(EntityId, Option<super::DeferredExt>); 2]>::new();
            for &f in candidates {
                if let Some((arranged, h)) = self.arrange(f, n, vals, has_named)?
                    && self.has_deferrable_return_param_arranged(n, f, h, &arranged)?
                {
                    let ext_ctx = self
                        .instances
                        .iter()
                        .find(|(m, ..)| *m == f)
                        .map(|(_, ext, args)| super::DeferredExt::Bound { ext: *ext, args: args.clone() });
                    deferred_cands.push((f, ext_ctx));
                }
            }
            if !deferred_cands.is_empty() {
                let args: SmallVec<[(NodeId, Val); 4]> = vals.iter().copied().collect();
                self.walk.deferred_calls.insert(n, super::DeferredCall { what, candidates: deferred_cands, args });
                return Err(Visit::Soft);
            }
        }
        // An argument whose type only the instance knows (a trait method of an open receiver) fits every overload: the
        // instance picks.
        let unknown = vals.iter().any(|&(_, v)| matches!(v, Val::Typed(t) if t == self.s.types.deferred()));
        if fits.len() > 1 && (unknown || fits.iter().any(|(_, fit, _)| !fit.sure)) {
            let first = fits[0].1.result;
            let ty = if fits.iter().all(|(_, fit, _)| fit.result == first) { first } else { self.s.types.deferred() };
            return Ok((ty, None));
        }
        // The only one that fits what a generic body knows may not be the one an instance picks: `f(x: Wrap($T))`
        // takes what `f(x: $T)` was bound for when `x` turns out to be a `Wrap`.
        if let [(f, fit, _)] = fits.as_slice()
            && !fit.sure
            && self.narrower_may_fit(*f, fit.result, candidates, vals)
        {
            return Ok((fit.result, None));
        }
        match fits.len() {
            1 => {
                let (f, fit, arranged) = fits.pop().expect("one");
                self.apply_fit_args(n, f, what, &arranged, &fit)?;
                let unique_sig = fit.sure && (!track_int_sig || sig_matches == 1);
                Ok((fit.result, Some((f, fit.params, unique_sig))))
            }
            0 => self.report_no_overload(n, what, candidates, vals),
            _ => {
                // the same arguments fit each, and each gives another type: the type expected where the call is read picks
                // (Swift's overloading on the result); the call reads as a value of no type until then
                // (only overloads that take the same parameters: ones that differ in them are an ambiguity of the arguments)
                let mut results: SmallVec<[TypeId; 2]> = SmallVec::new();
                for (_, fit, _) in &fits {
                    if results.contains(&fit.result) || fit.params != fits[0].1.params {
                        let what_str = self.format_callee(what);
                        return self.problem(n, Problem::Ambiguous(what_str));
                    }
                    results.push(fit.result);
                }
                let args: SmallVec<[(NodeId, Val); 4]> = vals.iter().copied().collect();
                let fits = fits.into_iter().map(|(f, fit, _)| (f, fit.params, fit.result)).collect();
                self.walk.by_result.insert(n, super::ByResult { what, fits, args });
                Err(Visit::Soft)
            }
        }
    }

    /// Whether a free function takes a narrower type than `chosen` does, where an argument's type is a parameter of
    /// this generic body: the instance, which knows the type, is to pick between them.
    fn narrower_may_fit(&self, chosen: EntityId, result: TypeId, candidates: &[EntityId], vals: &[(NodeId, Val)]) -> bool {
        let free = |f: EntityId| match self.s.entities.header(f) {
            Some(Header::Function(h)) if self.s.entities.get(f).owner.is_none() => Some(h),
            _ => None,
        };
        let is_param = |t: TypeId| matches!(self.s.types.get(t), Type::Param { .. });
        let Some(wide) = free(chosen) else { return false };
        candidates.iter().filter(|&&f| f != chosen).filter_map(|&f| free(f)).any(|narrow| {
            narrow.result == Some(result)
                && narrow.params.len() == vals.len()
                && wide.params.len() == vals.len()
                && wide.params.iter().zip(&narrow.params).zip(vals).any(|((w, n), &(_, v))| {
                    matches!(v, Val::Typed(t) if is_param(t)) && is_param(w.ty) && !is_param(n.ty)
                })
        })
    }

    /// Disambiguates multiple overloads that fit by parameter types when they differ by parameter/receiver/result mode
    /// (e.g. `index(in self, ...) -> in T` vs `index(inout self, ...) -> inout T`, or `foo(in x)` vs `foo(inout x)`).
    fn disambiguate_fits_by_mode(
        &mut self,
        n: NodeId,
        fits: &mut SmallVec<[(EntityId, Fit, Arranged<'_>); 2]>,
    ) {
        use crate::types::header::Mode;
        let eff_modes = |f: EntityId, fit: &Fit| -> Option<(Mode, Mode)> {
            let Header::Function(h) = self.s.entities.header(f)? else { return None };
            let self_mode = h.params.first().map_or(Mode::In, |p| {
                if p.mode_binder.is_some()
                    && let Some((_, super::side::ModeSource::Const(acc))) = fit.mode_access
                {
                    crate::types::header::access_to_param_mode(acc)
                } else {
                    p.mode
                }
            });
            let res_mode = if h.result_mode_binder.is_some()
                && let Some((_, super::side::ModeSource::Const(acc))) = fit.mode_access
            {
                crate::types::header::access_to_result_mode(acc)
            } else {
                h.result_mode
            };
            Some((self_mode, res_mode))
        };

        // 1. Explicit call-site mode markers (`&x`, `inout x`, `out x`, `move x`, `in x`).
        let mut matches_markers: SmallVec<[bool; 4]> = SmallVec::with_capacity(fits.len());
        let mut any_explicit = false;
        for (f, fit, arranged) in fits.iter() {
            let Some(Header::Function(h)) = self.s.entities.header(*f) else {
                matches_markers.push(true);
                continue;
            };
            let arg_slice: &[(NodeId, Val)] = match arranged {
                Arranged::Borrowed(s) => s,
                Arranged::Owned(s) => s.as_slice(),
                Arranged::Variadic { pre, .. } => pre.as_slice(),
            };
            let mut ok = true;
            for (i, &(anode, _)) in arg_slice.iter().enumerate() {
                let Some((marker, _)) = self.arg_mode_marker(anode) else { continue };
                any_explicit = true;
                let Some(p) = h.params.get(i) else { continue };
                let p_mode = if p.mode_binder.is_some()
                    && let Some((_, super::side::ModeSource::Const(acc))) = fit.mode_access
                {
                    crate::types::header::access_to_param_mode(acc)
                } else {
                    p.mode
                };
                let good = match marker {
                    super::expr::CallArgMarker::Amp => matches!(p_mode, Mode::Inout | Mode::Out),
                    super::expr::CallArgMarker::Inout => p_mode == Mode::Inout,
                    super::expr::CallArgMarker::Out => p_mode == Mode::Out,
                    super::expr::CallArgMarker::Move => p_mode == Mode::Move,
                    super::expr::CallArgMarker::In => matches!(p_mode, Mode::In | Mode::Default),
                };
                if !good {
                    ok = false;
                    break;
                }
            }
            matches_markers.push(ok);
        }
        if any_explicit && matches_markers.iter().any(|&b| b) && matches_markers.iter().any(|&b| !b) {
            let mut idx = 0;
            fits.retain(|_| {
                let keep = matches_markers[idx];
                idx += 1;
                keep
            });
        }
        if fits.len() <= 1 {
            return;
        }

        // 2. Mutating place / `-> inout` return context vs read-only context.
        let mut_ctx = self.is_mut_place_context(n);
        if mut_ctx {
            let has_mut_ret = fits.iter().any(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(_, r)| r == Mode::Inout));
            let has_non_mut_ret =
                fits.iter().any(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(_, r)| r != Mode::Inout));
            if has_mut_ret && has_non_mut_ret {
                fits.retain(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(_, r)| r == Mode::Inout));
                return;
            }
            let has_mut_self = fits.iter().any(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(s, _)| s == Mode::Inout));
            let has_non_mut_self =
                fits.iter().any(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(s, _)| s != Mode::Inout));
            if has_mut_self && has_non_mut_self {
                fits.retain(|(f, fit, _)| eff_modes(*f, fit).is_some_and(|(s, _)| s == Mode::Inout));
            }
        } else {
            let is_read = |f: EntityId, fit: &Fit| {
                eff_modes(f, fit).is_some_and(|(s, r)| matches!(s, Mode::In | Mode::Default) && r != Mode::Inout)
            };
            let is_mut_or_move = |f: EntityId, fit: &Fit| {
                eff_modes(f, fit).is_some_and(|(s, r)| matches!(s, Mode::Inout | Mode::Move) || r == Mode::Inout)
            };
            if fits.iter().any(|(f, fit, _)| is_read(*f, fit))
                && fits.iter().any(|(f, fit, _)| is_mut_or_move(*f, fit))
            {
                fits.retain(|(f, fit, _)| is_read(*f, fit));
            }
        }
    }

    /// Emits `Problem::NoOverload` for `what` with formatted argument descriptions and candidate signatures.
    fn report_no_overload<T>(
        &mut self,
        n: NodeId,
        what: CalleeDesc,
        candidates: &[EntityId],
        vals: &[(NodeId, Val)],
    ) -> Result<T, Visit> {
        let what_str = self.format_callee(what);
        let found: Vec<String> = vals
            .iter()
            .map(|&(_, v)| match v {
                Val::Typed(t) => self.ty_name(t),
                Val::Int(_) | Val::BigInt(_) => "an integer literal".into(),
                Val::Member(m) => format!(".{}", self.s.stores.identifiers().get(m)),
                Val::Struct(_) => "a struct literal".into(),
                Val::KeyPath(_) => "a key path".into(),
                Val::Variant(_) => "a variant".into(),
                Val::Closure(_) => "a closure".into(),
                Val::Block(_) => "a block".into(),
                Val::Real(_) => "a float literal".into(),
                Val::Char(_) => "a character literal".into(),
                Val::Tuple(_) => "a tuple".into(),
                Val::Array(_) => "an array literal".into(),
                Val::Dict(_) => "a dictionary literal".into(),
                Val::Interp(_) => "an interpolated string".into(),
                Val::DynCast(_) => "a dynamic coercion".into(),
                Val::Branch(_) => "a conditional expression".into(),
                Val::DeferredCall(_) => "a generic call".into(),
                Val::Opaque(_) => "a compiler value".into(),
            })
            .collect();
        let p = Problem::NoOverload { what: what_str.clone(), args: found.join(" and ") };
        let shown: Vec<String> = candidates
            .iter()
            .take(6)
            .map(|&f| {
                let mut shown = format!("    {}", self.signature(f));
                for line in self.rejection(f) {
                    shown.push_str("\n        rejected: ");
                    shown.push_str(&line);
                }
                shown
            })
            .collect();
        // one candidate whose argument is bounded to a few types: say which, rather than leave them to its `where`
        let choice = match candidates {
            [f] => self.one_of_types(*f),
            _ => None,
        };
        // methods an extension's `where` kept from this receiver are not candidates at all: find them to say why
        let hidden = match (what, candidates.is_empty()) {
            (CalleeDesc::Method(name), true) => match vals.first() {
                Some(&(_, Val::Typed(receiver))) => self.methods_refused(receiver, name),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let p = if !hidden.is_empty() {
            p.help(hidden.join("\n"))
        } else if let Some((param, types)) = choice {
            let listed = types.iter().map(|t| format!("`{t}`")).collect::<Vec<_>>().join(" or ");
            let mut help = format!("`{param}` of {what_str} takes {listed}");
            // a literal written as the wrong kind: how it is written as one that fits
            if let Some(&(_, Val::Int(i))) = vals.last() {
                let as_text = [("str", format!("`\"{i}\"`")), ("char", format!("`'{i}'`"))];
                let writes: Vec<String> = as_text
                    .into_iter()
                    .filter(|(ty, text)| types.iter().any(|t| t == ty) && (*ty == "str" || text.len() == 5))
                    .map(|(_, text)| text)
                    .collect();
                if !writes.is_empty() {
                    help.push_str(&format!(": write {}", writes.join(" or ")));
                }
            }
            p.help(help)
        } else if shown.is_empty() {
            p.help(format!("no function {what_str} is in scope: declare one, or import it with `use`"))
        } else {
            let more = if candidates.len() > shown.len() { "\n    …" } else { "" };
            p.help(format!("none of these fits (their parameters, bounds and `where` are tried):\n{}{more}", shown.join("\n")))
        };
        self.problem(n, p)
    }

    /// Why the last try of `f` found its `where` false; nothing if it didn't.
    fn rejection(&mut self, f: EntityId) -> Vec<String> {
        let Some((_, env, w)) = self.walk.where_rejections.iter().find(|(of, _, _)| *of == f) else { return Vec::new() };
        let (env, w) = (env.clone(), *w);
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        crate::types::why::why_false(&mut folder, self.walk.file, &env, w)
    }

    /// The methods named `name` that extensions of `receiver`'s type declare but don't give it, their `where` being false,
    /// each with why.
    fn methods_refused(&mut self, receiver: TypeId, name: dark_lang_common::value_store::IdentifierId) -> Vec<String> {
        use crate::types::ty::Type;
        let Type::Nominal { entity, args } = self.s.types.get(receiver) else { return Vec::new() };
        let (entity, args) = (*entity, args.clone());
        let mut out = Vec::new();
        for file in [self.walk.file, self.s.entities.get(entity).file] {
            let Some(scope) = self.s.sources.get(file).lookup_scope() else { continue };
            for (ext, members) in scope.extensions() {
                if !members.iter().any(|&(n, _)| n == name) {
                    continue;
                }
                let Some(Header::Extension { target, binders, where_: Some(clause), .. }) = self.s.entities.header(*ext) else { continue };
                if !matches!(self.s.types.get(*target), Type::Nominal { entity: of, .. } if *of == entity) || binders.len() != args.len() {
                    continue;
                }
                let mut env = crate::comptime::fold::Env::new(self.s.entities.get(*ext).file);
                for (&binder, arg) in binders.iter().zip(args.iter()) {
                    env.bind(binder, arg.clone());
                }
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                let lines = crate::types::why::why_false(&mut folder, self.walk.file, &env, *clause);
                if lines.is_empty() {
                    continue;
                }
                let ty = self.ty_name(receiver);
                let method = self.s.stores.identifiers().get(name);
                let line = format!("`.{method}` is declared for this type, but its extension's `where` refuses `{ty}`:\n    {}", lines.join("\n    "));
                if !out.contains(&line) {
                    out.push(line);
                }
            }
        }
        out
    }

    /// The parameter of `f` whose `where` only lists the types its binder may be (`T == str || T == char`, or
    /// `T == str | char`), with those types as written.
    fn one_of_types(&self, f: EntityId) -> Option<(String, Vec<String>)> {
        let entity = self.s.entities.get(f);
        let tree = self.s.sources.tree(entity.file);
        let tokens = self.s.sources.lexed(entity.file);
        if !matches!(entity.kind, crate::units::entity::EntityKind::Function(_)) {
            return None;
        }
        let text = |n: NodeId| tree.token(n).map(|at| tokens.get_token_text(at).to_string());
        let params = tree.child(tree.child(entity.node, 3), 1);
        for param in tree.nodes(params) {
            // `v: str | char`, or a `where` on the parameter that says the same
            let written = (tree.kind(param) == K::Param).then(|| tree.child(param, 3)).filter(|&ty| {
                tree.kind(ty) == K::Binary && text(ty).as_deref() == Some("|")
            });
            let Some(clause) = written.or_else(|| {
                tree.nodes(param).find(|&c| tree.kind(c) == K::Where).map(|c| tree.child(c, 0))
            }) else {
                continue;
            };
            let mut types = Vec::new();
            let mut pending: SmallVec<[NodeId; 8]> = smallvec::smallvec![clause];
            let mut only_types = true;
            while let Some(node) = pending.pop() {
                let operator = (tree.kind(node) == K::Binary).then(|| text(node)).flatten();
                match operator.as_deref() {
                    Some("||" | "|") => pending.extend(tree.nodes(node).collect::<SmallVec<[NodeId; 2]>>().into_iter().rev()),
                    Some("==") => pending.push(tree.child(node, 1)),
                    _ => match (tree.kind(node), text(node)) {
                        (K::Name, Some(ty)) => types.push(ty),
                        _ => only_types = false,
                    },
                }
            }
            if only_types && types.len() > 1 {
                return Some((text(tree.child(param, 2))?, types));
            }
        }
        None
    }

    /// Whether `f` takes `args`, and the types it gives them and its result.
    ///
    /// Separates binder-dependent signature instantiation (bounds, dependent parameter types, `where`, result — cached
    /// per `(f, binders)`) from argument fitting (`fits(v, ty)`), so repeated calls/operators on the same types avoid
    /// re-folding predicates, dependent types, and `where` clauses.
    /// Returns the caller's mode binder (`MODE_BINDERS + slot`) if expression `n` is rooted
    /// in an enclosing parameter that itself uses a `$m` mode binder (e.g., `self` or `self.buf` inside `fn($m self)`).
    fn expr_caller_mode_binder(&self, mut n: NodeId) -> Option<u16> {
        if self.header.mode_binders.is_empty() {
            return None;
        }
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren => n = t.child(n, 0),
                K::Member | K::Index | K::Postfix => n = t.child(n, 0),
                K::Name => {
                    let id = self.tokens.get_identifier(t.token(n)?);
                    let decl = t.local(id, n)?;
                    let pi = self.param_nodes.iter().position(|&p| p == decl)?;
                    let slot = self.header.params.get(pi)?.mode_binder?;
                    return Some(crate::types::header::MODE_BINDERS + slot);
                }
                _ => return None,
            }
        }
    }

    /// Infers `(MODE_BINDERS, ModeSource)` for a call to a mode-polymorphic function (`!h.mode_binders.is_empty()`).
    fn infer_call_mode_access(
        &mut self,
        call: NodeId,
        h: &FnHeader,
        args: &[(NodeId, Val)],
    ) -> Option<(u16, super::side::ModeSource)> {
        use super::side::ModeSource;
        if h.mode_binders.is_empty() {
            return None;
        }
        // 1. Explicit call-site mode marker on any mode-polymorphic parameter (`&x`, `inout x`, `move x`, `in x`).
        for (p, &(anode, _)) in h.params.iter().zip(args) {
            if p.mode_binder.is_some()
                && let Some((marker, _)) = self.arg_mode_marker(anode)
            {
                let acc = match marker {
                    super::expr::CallArgMarker::Amp | super::expr::CallArgMarker::Inout => 1,
                    super::expr::CallArgMarker::Move => 2,
                    super::expr::CallArgMarker::In | super::expr::CallArgMarker::Out => 0,
                };
                return Some((crate::types::header::MODE_BINDERS, ModeSource::Const(acc)));
            }
        }
        // 2. Return context of an `-> inout T` or `-> m T` function (e.g. `item.index(...i)`, `self.buf.getUnchecked(i)`).
        if h.result_mode_binder.is_some() && self.is_return_context(call) {
            if self.header.result_mode == crate::types::header::Mode::Inout {
                return Some((crate::types::header::MODE_BINDERS, ModeSource::Const(1)));
            }
            if let Some(slot) = self.header.result_mode_binder {
                return Some((
                    crate::types::header::MODE_BINDERS,
                    ModeSource::Caller(crate::types::header::MODE_BINDERS + slot),
                ));
            }
        }
        // 3. Forwarding caller's `$m` parameter into a mode-polymorphic parameter (e.g. `self.inner.asView()` inside `fn($m self)`).
        for (p, &(anode, _)) in h.params.iter().zip(args) {
            if p.mode_binder.is_some()
                && let Some(caller_b) = self.expr_caller_mode_binder(anode)
            {
                return Some((crate::types::header::MODE_BINDERS, ModeSource::Caller(caller_b)));
            }
        }
        // 4. Default to `.in` (upgraded to `.inout` by `place_in` if used as an assignment/mutable place).
        Some((crate::types::header::MODE_BINDERS, ModeSource::Const(0)))
    }

    /// Whether call argument `(node, val)` matches a compile-time [`ParamMatch`] pattern
    /// (`3`, `"hello"`, `true`, `'a'`, `.try`).
    fn matches_param_value(&mut self, node: NodeId, val: Val, pat: &ParamMatch) -> Result<bool, Visit> {
        use crate::syntax::Tok;
        match pat {
            ParamMatch::Tag(expected) => Ok(matches!(val, Val::Member(id) if id == *expected)),
            ParamMatch::Int(expected) => {
                if let Val::Int(n) = val {
                    return Ok(n == *expected);
                }
                if matches!(val, Val::Member(_) | Val::Closure(_) | Val::Block(_) | Val::Struct(_) | Val::Variant(_)) {
                    return Ok(false);
                }
                if let Some(CtValue::Int(n)) = self.fold_const_quiet(node)? {
                    return Ok(n == *expected);
                }
                Ok(false)
            }
            ParamMatch::Str(expected) => {
                if self.tree.kind(node) == K::Str
                    && let Some(tok) = self.tree.token(node)
                    && self.tokens.get_kind(tok) == Tok::StringLiteral
                {
                    let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(tok));
                    return Ok(text == expected.as_ref());
                }
                if matches!(val, Val::Member(_) | Val::Closure(_) | Val::Block(_) | Val::Struct(_) | Val::Variant(_)) {
                    return Ok(false);
                }
                if let Some(CtValue::Bytes(bytes)) = self.fold_const_quiet(node)? {
                    return Ok(bytes.as_ref() == expected.as_bytes());
                }
                Ok(false)
            }
            ParamMatch::Bool(expected) => {
                if self.tree.kind(node) == K::Bool
                    && let Some(tok) = self.tree.token(node)
                {
                    return Ok((self.tokens.get_kind(tok) == Tok::TrueLiteral) == *expected);
                }
                if matches!(val, Val::Member(_) | Val::Closure(_) | Val::Block(_) | Val::Struct(_) | Val::Variant(_)) {
                    return Ok(false);
                }
                if let Some(CtValue::Bool(b)) = self.fold_const_quiet(node)? {
                    return Ok(b == *expected);
                }
                Ok(false)
            }
            ParamMatch::Char(expected) => {
                if let Val::Char(ch) = val {
                    return Ok(ch == *expected);
                }
                if self.tree.kind(node) == K::Char
                    && let Some(tok) = self.tree.token(node)
                    && self.tokens.get_kind(tok) == Tok::CharLiteral
                {
                    return Ok(self.tokens.get_char_literal(tok) == *expected);
                }
                if matches!(val, Val::Member(_) | Val::Closure(_) | Val::Block(_) | Val::Struct(_) | Val::Variant(_)) {
                    return Ok(false);
                }
                if let Some(CtValue::Int(n)) = self.fold_const_quiet(node)? {
                    return Ok(n == i128::from(*expected as u32));
                }
                Ok(false)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_candidate(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        any_open: bool,
        expected_ret: Option<TypeId>,
        allow_default_literals: bool,
        ignore_int_range: bool,
        mut sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        if h.params.len() != args.len() || h.params.iter().any(|p| p.kind == ParamKind::Pack) {
            return Ok(None);
        }
        // Check compile-time value / tag parameter patterns (`3`, `"hello"`, `true`, `'a'`, `.try`) first.
        for (p, &(anode, v)) in h.params.iter().zip(args) {
            if let Some(ref vm) = p.value_match
                && !self.matches_param_value(anode, v, vm)?
            {
                return Ok(None);
            }
        }
        // `v: i32 | .wrap` given `.wrap`: the instance is for that variant, as for a `$` argument
        let mut const_binders: SmallVec<[(u16, CtValue); 4]> = SmallVec::new();
        let mut chosen: SmallVec<[u16; 2]> = SmallVec::new();
        if !h.where_.is_empty() {
            let file = self.s.entities.get(f).file;
            for (i, (p, &(anode, _))) in h.params.iter().zip(args).enumerate() {
                if p.kind != ParamKind::Run {
                    continue;
                }
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                let members = folder.choice_members(file, &h.where_, p.name);
                if members.is_empty() {
                    continue;
                }
                if let Some(v) = folder.literal_value(self.walk.file, anode).filter(|v| members.contains(v)) {
                    if matches!(v, CtValue::Member(_)) {
                        chosen.push(i as u16);
                    }
                    const_binders.push((i as u16, v));
                }
            }
        }
        // a variant has no value at run time
        let as_units: SmallVec<[(NodeId, Val); 4]>;
        let args = if chosen.is_empty() {
            args
        } else {
            as_units = args
                .iter()
                .enumerate()
                .map(|(i, &(n, v))| (n, if chosen.contains(&(i as u16)) { Val::Typed(self.unit()) } else { v }))
                .collect();
            &as_units
        };
        // `.allocates` against `f: Fact`: the enum's variants are read from its header, which may not be made yet.
        // Also prewarm `View`/`ViewMut` and `Dyn` extension headers for concrete mismatches.
        for (p, &(_, v)) in h.params.iter().zip(args) {
            if matches!(v, Val::Member(_) | Val::Variant(_) | Val::Struct(_))
                && let Type::Nominal { entity, .. } = self.s.types.get(p.ty)
            {
                self.header(*entity)?;
            } else if let Val::Typed(t) = v
                && t != p.ty
                && !matches!(self.s.types.get(p.ty), Type::Param { .. })
            {
                if matches!(
                    p.mode,
                    crate::types::header::Mode::Default
                        | crate::types::header::Mode::In
                        | crate::types::header::Mode::Inout
                        | crate::types::header::Mode::Out
                ) {
                    let mutable = matches!(
                        p.mode,
                        crate::types::header::Mode::Inout | crate::types::header::Mode::Out
                    );
                    self.prewarm_view_headers(t, mutable)?;
                    if mutable && self.is_open(p.ty) {
                        self.prewarm_view_headers(t, false)?;
                    }
                }
                if !self.is_open(p.ty)
                    && (self.s.well_known.dyn_from_borrowed.is_some()
                        || self.s.well_known.dyn_from_owned.is_some())
                    && matches!(self.s.types.get(p.ty), Type::Nominal { .. })
                {
                    let _ = self.dyn_container_info_cached(p.ty)?;
                }
            }
        }
        let inst_idx = if self.instances.is_empty() {
            None
        } else {
            self.instances.iter().position(|(m, ..)| *m == f)
        };

        // Fast path: plain non-generic, non-dependent, no-`where` candidate (e.g. `pick(i32)`, `p.sum()`).
        if inst_idx.is_none() && h.is_plain {
            if let Some(flag) = sig_match.as_deref_mut()
                && h.params
                    .iter()
                    .zip(args)
                    .all(|(p, &(_, v))| self.fits_ignoring_int_range_for_mode(v, p.ty, p.mode))
            {
                *flag = true;
            }
            let all_fit = if ignore_int_range {
                h.params
                    .iter()
                    .zip(args)
                    .all(|(p, &(_, v))| self.fits_ignoring_int_range_for_mode(v, p.ty, p.mode))
            } else {
                h.params
                    .iter()
                    .zip(args)
                    .all(|(p, &(_, v))| self.fits_for_mode(v, p.ty, p.mode))
            };
            if !all_fit {
                return Ok(None);
            }
            let params: SmallVec<[TypeId; 4]> = h.params.iter().map(|p| p.ty).collect();
            let caller_call = self.build_caller_call_info(call, f, h, args, &[], None);
            return Ok(Some(Fit {
                params,
                result: h.result.unwrap_or_else(|| self.unit()),
                sure: true,
                used_unsigned_fallback: false,
                variadic: None,
                mode_access: None,
                caller_call,
            }));
        }

        // Phase 1: bind generic parameters from typed arguments; a binder only literals reach is left for phase 2.
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
        let mut literal_only: SmallVec<[usize; 2]> = SmallVec::new();
        // If an expected return type was pushed top-down (`o: Option(i64) = makeNone()`, `x: i64 = 1 + 2`), pre-bind return generics from it.
        if let (Some(exp), Some(res_pat)) = (expected_ret, h.result) {
            let res_pat = match inst_idx {
                Some(idx) => {
                    let (_, ext, ref ext_args) = self.instances[idx];
                    self.subst(res_pat, ext, ext_args)
                }
                None => res_pat,
            };
            if self.holds_param_of(res_pat, f)
                && !self.bind_structural_with_consts(res_pat, exp, f, &mut binders, &mut const_binders)
            {
                return Ok(None);
            }
        }
        // `$U: type`: the argument is the type itself (`x.wrapTo(u8)`)
        // `$K: usize` / `$$len: usize`: non-type comptime value parameter (e.g. `fn(v: $T, $W: type, $K: usize) -> [K]W`)
        let type_ty = self.s.types.type_type();
        for (i, (p, &(node, _))) in h.params.iter().zip(args).enumerate() {
            if p.kind != ParamKind::Run && p.ty == type_ty {
                if self.tree.kind(node) == K::Hole || node == call {
                    continue;
                }
                match self.fold_type_quiet(node)? {
                    Some(t) => binders[i] = Some(t),
                    None => return Ok(None),
                }
            } else if p.kind != ParamKind::Run
                && node != call
                && self.tree.kind(node) != K::Hole
                && !const_binders.iter().any(|&(ci, _)| ci == i as u16)
            {
                let caller_env = self.env();
                let expected = (!self.is_open(p.ty)).then_some(p.ty);
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                match folder.fold_expected(&caller_env, node, expected) {
                    Ok(v) => const_binders.push((i as u16, v)),
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    Err(_) => {}
                }
            }
        }
        // `t: Tag($T)` or `f: fn(T.Elem) -> $U` or `f: some fn(...) -> $R`: the binders in a parameter's type, from the argument's type
        for (p_idx, (p, &(arg_node, v))) in h.params.iter().zip(args).enumerate() {
            let p_ty_raw = p.some_fn.unwrap_or(p.ty);
            let p_ty = self.resolve_dep_param_ty(f, h, inst_idx, p_ty_raw, &binders)?;
            if p.some_fn.is_some() {
                if let Val::Typed(t) = v {
                    // Match `t` against `p.some_fn` (`fn(...) -> $R`) to bind nested binders like `$R`.
                    let fn_view = match self.s.types.get(t).clone() {
                        Type::Fn { params, result, modes, .. } => {
                            Some((params, result, modes, true))
                        }
                        Type::SomeFn { params, result, modes, .. } => {
                            Some((params, result, modes, false))
                        }
                        _ => None,
                    };
                    let Some((arg_params, arg_result, arg_moves, is_plain_fn)) = fn_view else {
                        return Ok(None);
                    };
                    let match_ty = self.s.types.intern(Type::Fn {
                        params: arg_params.clone(),
                        result: arg_result,
                        modes: arg_moves,
                        thin: false,
                        contextless: false,
                        once: false,
                    });
                    if self.holds_param_of(p_ty, f) && !self.bind_structural(p_ty, match_ty, f, &mut binders) {
                        return Ok(None);
                    }
                    // Bind the `some fn` parameter itself to a concrete `Type::SomeFn` when the argument is a closure literal.
                    let inner_arg = self.unwrap_arg_for_some_fn(arg_node);
                    let is_cl_lit = matches!(
                        self.tree.kind(inner_arg),
                        K::Closure | K::MoveClosure | K::Fn | K::Block
                    );
                    let bound_ty = if is_plain_fn && is_cl_lit {
                        let sf_owner = self.instance.as_ref().map_or(self.me, |of| of.f);
                        let sf_args = self.current_fn_some_fn_args();
                        self.s.types.intern(Type::SomeFn {
                            owner: sf_owner,
                            args: sf_args,
                            closure: Some(inner_arg),
                            quote_id: self.quote_id,
                            params: arg_params,
                            result: arg_result,
                            modes: arg_moves,
                        })
                    } else {
                        t
                    };
                    if p_idx < binders.len() {
                        binders[p_idx] = Some(bound_ty);
                    }
                }
                continue;
            }
            if !matches!(self.s.types.get(p_ty), Type::Param { .. }) && self.holds_param_of(p_ty, f) {
                match v {
                    Val::Typed(t) => {
                        // When passing `Slice(Uninit(E))` to `out Slice($T)` (where the param's
                        // element is not explicitly `Uninit(...)`), unwrap `Uninit(E)` -> `E`
                        // before structural binding so `$T` binds to `E` rather than `Uninit(E)`.
                        let t_eff = if p.mode == crate::types::header::Mode::Out
                            && Self::is_slice_ty(self.s, p_ty)
                            && let Some(slice_ent) = self.s.well_known.slice
                            && let Some(uninit_ent) = self.s.well_known.uninit
                            && let Type::Nominal { args: pa, .. } = self.s.types.get(p_ty)
                            && !matches!(
                                pa.first(),
                                Some(CtValue::Type(pelem))
                                    if matches!(self.s.types.get(*pelem), Type::Nominal { entity: ue, .. } if *ue == uninit_ent)
                            )
                            && let Type::Nominal { entity: fe, args: fa } = self.s.types.get(t)
                            && *fe == slice_ent
                            && let Some(CtValue::Type(elem_ty)) = fa.first()
                            && let Type::Nominal { entity: ue, args: ua } = self.s.types.get(*elem_ty)
                            && *ue == uninit_ent
                            && let Some(CtValue::Type(inner_elem)) = ua.first()
                        {
                            let inner_elem = *inner_elem;
                            self.s.types.intern(Type::Nominal {
                                entity: slice_ent,
                                args: Box::new([CtValue::Type(inner_elem)]),
                            })
                        } else {
                            t
                        };
                        if !self.bind_structural_with_consts(p_ty, t_eff, f, &mut binders, &mut const_binders) {
                            let mut bound = false;
                            let mutable = matches!(
                                p.mode,
                                crate::types::header::Mode::Inout | crate::types::header::Mode::Out
                            );
                            if !bound
                                && let Some(views) = self.caches.view_coercions.get(&(self.walk.file, t, mutable)).cloned()
                            {
                                for (vt, _, _) in views {
                                    if self.bind_structural_with_consts(p_ty, vt, f, &mut binders, &mut const_binders) {
                                        bound = true;
                                        break;
                                    }
                                }
                            }
                            if !bound {
                                return Ok(None);
                            }
                        }
                    }
                    Val::KeyPath(kp_node) => {
                        // Resolve soft root-inferred key path (`\.id`, `\Self.id`, `\Self`) once
                        // earlier arguments have bound the root type (e.g. `virtualListFor(items, id = \.id)`).
                        let ct_args: SmallVec<[CtValue; 4]> = (0..binders.len())
                            .map(|i| match binders[i] {
                                Some(t) => CtValue::Type(t),
                                None => CtValue::Type(self.s.types.intern(Type::Param { owner: f, index: i as u16 })),
                            })
                            .collect();
                        let sub_ty = self.subst(p_ty, f, &ct_args);
                        let inferred_root = if let Some((r, _)) = self.keypath_parts(sub_ty) {
                            Some(r)
                        } else if let Some(r) = self.field_path_parts(sub_ty) {
                            Some(r)
                        } else if let Some((r, _)) = self.member_path_parts(sub_ty) {
                            Some(r)
                        } else if let Some((r, _)) = self.case_path_parts(sub_ty) {
                            Some(r)
                        } else if let Type::Fn { params, .. } = self.s.types.get(sub_ty)
                            && params.len() == 1
                        {
                            Some(params[0])
                        } else {
                            None
                        };
                        if let Some(root) = inferred_root
                            && !self.holds_param_of(root, f)
                            && !self.is_open(root)
                            && let Ok((kp_ty, _)) = self.resolve_keypath(kp_node, Some(root))
                        {
                            let _ = self.bind_structural_with_consts(p_ty, kp_ty, f, &mut binders, &mut const_binders);
                        }
                    }
                    Val::Variant(call) => {
                        if let Type::Nominal { entity, args: pat_args } = self.s.types.get(p_ty).clone()
                            && self.s.entities.get(entity).kind == crate::units::entity::EntityKind::Enum
                            && let Header::Enum(eh) = self.header(entity)?
                            && let Some(mname) = self.implicit_name(self.tree.child(call, 0))
                        {
                            let call_args: SmallVec<[NodeId; 4]> = self.tree.nodes(call).skip(1).collect();
                            if let Some(var) =
                                eh.variants.iter().find(|var| var.name == mname && var.payload.len() == call_args.len())
                            {
                                let payload_tys: SmallVec<[TypeId; 4]> = var.payload.iter().copied().collect();
                                for (&arg_node, &pty) in call_args.iter().zip(&payload_tys) {
                                    if let Ok(Val::Typed(arg_ty)) = self.value(arg_node) {
                                        let inst_p = crate::types::subst::subst(self.s, pty, entity, &pat_args);
                                        if self.holds_param_of(inst_p, f)
                                            && !self.bind_structural(inst_p, arg_ty, f, &mut binders)
                                        {
                                            return Ok(None);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Val::Block(b) => {
                        if let Some(hook_f) = self.from_block_hook(p_ty)?
                            && self.walk.active_from_block != Some(hook_f)
                        {
                            let prev = self.walk.active_from_block;
                            self.walk.active_from_block = Some(hook_f);
                            let visit = self.expand_code_call(b, hook_f, &[b], false);
                            self.walk.active_from_block = prev;
                            match visit {
                                Visit::Done(expanded_ty) => {
                                    self.side.set(b, NodeState::Done, Some(expanded_ty));
                                    if !self.bind_structural(p_ty, expanded_ty, f, &mut binders) {
                                        return Ok(None);
                                    }
                                }
                                v @ (Visit::Wait(_) | Visit::Blocked) => return Err(v),
                                _ => return Ok(None),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut has_non_literal_soft = false;
        for literals in [false, true] {
            for (p, &(_, v)) in h.params.iter().zip(args) {
                if (p.kind != ParamKind::Run && p.ty == type_ty) || p.some_fn.is_some() {
                    continue;
                }
                let Type::Param { owner, index } = *self.s.types.get(p.ty) else { continue };
                let index = index as usize;
                if owner != f || index >= binders.len() {
                    continue;
                }
                match (v, literals) {
                    (Val::Typed(t), false) => match binders[index] {
                        Some(b) if b != t => return Ok(None),
                        _ => binders[index] = Some(t),
                    },
                    (Val::Int(_) | Val::BigInt(_) | Val::Real(_) | Val::Char(_) | Val::DeferredCall(_), true)
                        if binders[index].is_none() && !literal_only.contains(&index) =>
                    {
                        literal_only.push(index)
                    }
                    (Val::Member(_) | Val::Variant(_), true) if binders[index].is_none() => {
                        has_non_literal_soft = true;
                        if !literal_only.contains(&index) {
                            literal_only.push(index);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mode_access = self.infer_call_mode_access(call, h, args);
        if literal_only.is_empty() {
            return self.fit_with(call, f, h, args, binders, &const_binders, inst_idx, mode_access, any_open, ignore_int_range, sig_match);
        }

        // Phase 2: a literal's binder takes an expected return type (or its type args) first when pushed top-down
        // (supporting dependent return types like `+ :: fn.op(a: Signed, b: Base(a.Type)) -> Base(a.Type)`), then
        // another typed argument's type (`0..k` with `k: u8` counts in `u8`), else — unless a literal-only binder
        // affects `h.result` and we are deferring (`!allow_default_literals`) — the library's default int/float type.
        let mut tries: SmallVec<[TypeId; 4]> = SmallVec::new();
        if let Some(exp) = expected_ret {
            tries.push(exp);
            if let Type::Nominal { args: exp_args, .. } = self.s.types.get(exp) {
                for a in exp_args.iter() {
                    if let CtValue::Type(t) = a
                        && !tries.contains(t)
                    {
                        tries.push(*t);
                    }
                }
            }
        }
        let mut wants_float = false;
        let mut wants_char = false;
        for &(_, v) in args {
            match v {
                Val::Typed(t) if !tries.contains(&t) => tries.push(t),
                Val::Real(_) => wants_float = true,
                Val::Char(_) => wants_char = true,
                Val::DeferredCall(c) if self.deferred_call_has_real(c) => wants_float = true,
                _ => {}
            }
        }
        // `v: i64 | bool` given `5`: a literal may be any of the types the parameter names, in the order written
        for &i in &literal_only {
            for t in self.choice_types(f, h, i)? {
                if !tries.contains(&t) {
                    tries.push(t);
                }
            }
        }
        // `where Mul(T, Rhs)` with concrete `T` and literal `$Rhs` (e.g. `angle * 2`, `vec * 3`, `dur * 2`):
        // seed `tries` with the concrete type arguments of trait conformances declared on `T` for traits
        // actually referenced in `h.where_`.
        if !h.where_.is_empty() {
            let mut concrete_tys: SmallVec<[TypeId; 4]> = SmallVec::new();
            let mut ext_files: SmallVec<[crate::ids::FileId; 4]> = smallvec::smallvec![self.walk.file];
            for &(_, v) in args {
                if let Val::Typed(t) = v {
                    if !concrete_tys.contains(&t) {
                        concrete_tys.push(t);
                    }
                    if let Type::Nominal { entity, .. } = *self.s.types.get(t) {
                        let ef = self.s.entities.get(entity).file;
                        if !ext_files.contains(&ef) {
                            ext_files.push(ef);
                        }
                    }
                }
            }
            if !concrete_tys.is_empty() {
                // Collect callee identifier names from `h.where_` so we only inspect extensions implementing
                // traits that appear in the function's `where` clauses.
                let mut where_trait_names: SmallVec<[_; 4]> = SmallVec::new();
                let fn_file = self.s.entities.get(f).file;
                let fn_tree = self.s.sources.tree(fn_file);
                let fn_lex = self.s.sources.lexed(fn_file);
                let mut stack: SmallVec<[NodeId; 8]> = h.where_.iter().copied().collect();
                while let Some(n) = stack.pop() {
                    if fn_tree.kind(n) == K::Call {
                        let callee = fn_tree.child(n, 0);
                        let name_node = match fn_tree.kind(callee) {
                            K::Member => fn_tree.child(callee, 1),
                            _ => callee,
                        };
                        if let Some(tok) = fn_tree.token(name_node) {
                            let id = self.s.stores.identifiers().intern(fn_lex.get_token_text(tok));
                            if !where_trait_names.contains(&id) {
                                where_trait_names.push(id);
                            }
                        }
                    }
                    for c in fn_tree.nodes(n) {
                        stack.push(c);
                    }
                }
                if !where_trait_names.is_empty() {
                    for &ef in &ext_files {
                        let Some(scope) = self.s.sources.get(ef).lookup_scope() else {
                            continue;
                        };
                        for &(ext_id, _) in scope.extensions() {
                            let (target, ext_binders, ext_traits) = match self.header(ext_id) {
                                Ok(crate::types::header::Header::Extension {
                                    target,
                                    binders,
                                    traits,
                                    ..
                                }) => (*target, binders, traits),
                                Ok(_) => continue,
                                Err(v @ Visit::Wait(_)) => return Err(v),
                                Err(_) => continue,
                            };
                            if ext_traits.is_empty() {
                                continue;
                            }
                            // Quick pre-filter: skip extensions whose traits aren't mentioned in `h.where_`.
                            let any_matching_trait = ext_traits.iter().any(|&tr_ty| {
                                matches!(
                                    self.s.types.get(tr_ty),
                                    Type::Nominal { entity, args }
                                        if !args.is_empty()
                                            && self.s.entities.get(*entity).name.is_some_and(|n| where_trait_names.contains(&n))
                                )
                            });
                            if !any_matching_trait {
                                continue;
                            }
                            for &ct in &concrete_tys {
                                let mut ubinds: SmallVec<[Option<CtValue>; 4]> =
                                    smallvec::smallvec![None; ext_binders.len()];
                                if target != ct
                                    && !crate::types::subst::unify(self.s, target, ct, ext_id, &mut ubinds)
                                {
                                    continue;
                                }
                                let ct_args: SmallVec<[CtValue; 4]> = ubinds
                                    .into_iter()
                                    .enumerate()
                                    .map(|(idx, v)| {
                                        v.unwrap_or_else(|| {
                                            CtValue::Type(self.s.types.intern(Type::Param {
                                                owner: ext_id,
                                                index: idx as u16,
                                            }))
                                        })
                                    })
                                    .collect();
                                for &tr_ty in ext_traits {
                                    if let Type::Nominal { entity: tr_ent, args: tr_args } =
                                        self.s.types.get(tr_ty)
                                        && self.s.entities.get(*tr_ent).name.is_some_and(|n| where_trait_names.contains(&n))
                                    {
                                        for a in tr_args.iter() {
                                            if let CtValue::Type(arg_ty) = *a {
                                                let sub = if ct_args.is_empty() {
                                                    arg_ty
                                                } else {
                                                    crate::types::subst::subst(
                                                        self.s,
                                                        arg_ty,
                                                        ext_id,
                                                        &ct_args,
                                                    )
                                                };
                                                if !self.s.types.is_open(sub) && !tries.contains(&sub) {
                                                    tries.push(sub);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for &t in &tries {
            let mut b = binders.clone();
            for &i in &literal_only {
                b[i] = Some(t);
            }
            if let Some(fit) =
                self.fit_with(call, f, h, args, b, &const_binders, inst_idx, mode_access, any_open, ignore_int_range, sig_match.as_deref_mut())?
            {
                return Ok(Some(fit));
            }
        }
        if has_non_literal_soft {
            return Ok(None);
        }
        if !allow_default_literals && let Some(res) = h.result {
            let result_depends_on_literal = if matches!(self.s.types.get(res), Type::Dependent { .. }) {
                true
            } else {
                let mut res_params = SmallVec::<[u16; 4]>::new();
                self.collect_param_indices(res, f, &mut res_params);
                literal_only.iter().any(|&i| res_params.contains(&(i as u16)))
            };
            if result_depends_on_literal {
                return Ok(None);
            }
        }
        let mut defaults: SmallVec<[(TypeId, bool); 2]> = SmallVec::new();
        if wants_float {
            defaults.push((self.default_type(DefaultType::Float)?, false));
        } else if wants_char {
            defaults.push((self.default_type(DefaultType::Char)?, false));
        } else {
            let mut max_s: u32 = 1;
            let mut max_u: Option<u32> = Some(1);
            for &(_, v) in args {
                self.collect_int_bits(v, &mut max_s, &mut max_u);
            }
            defaults.push((self.default_int_type(max_s, true)?, false));
            if let Some(ub) = max_u {
                let u_ty = self.default_int_type(ub, false)?;
                if !defaults.iter().any(|&(t, _)| t == u_ty) {
                    defaults.push((u_ty, true));
                }
            }
        }
        for (default, is_u_fallback) in defaults {
            if !tries.contains(&default) {
                let mut b = binders.clone();
                for &i in &literal_only {
                    b[i] = Some(default);
                }
                if let Some(mut fit) = self.fit_with(
                    call,
                    f,
                    h,
                    args,
                    b,
                    &const_binders,
                    inst_idx,
                    mode_access,
                    any_open,
                    ignore_int_range,
                    sig_match.as_deref_mut(),
                )? {
                    fit.used_unsigned_fallback = is_u_fallback;
                    return Ok(Some(fit));
                }
            }
        }
        Ok(None)
    }

    /// Phases 3 and 4 of a candidate: its signature for `binders` (cached when not a generic extension method), then
    /// every argument value (literal ranges too) against it.
    /// The types parameter `i` of `h` names, when it is written `v: A | B`.
    fn choice_types(&mut self, f: EntityId, h: &FnHeader, i: usize) -> Result<SmallVec<[TypeId; 4]>, Visit> {
        let file = self.s.entities.get(f).file;
        let mut types = SmallVec::new();
        let Some(name) = h.params.get(i).map(|p| p.name) else { return Ok(types) };
        let env = Env::new(file);
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        for &w in &h.where_ {
            let Some((of, choice)) = folder.param_alternatives(file, w) else { continue };
            if of != name {
                continue;
            }
            for alternative in choice {
                match folder.ty(&env, alternative) {
                    Ok(ty) => types.push(ty),
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    Err(_) => {}
                }
            }
        }
        Ok(types)
    }

    /// Whether the clause `w` of `h` names a `$` parameter that is a value.
    fn reads_value(&self, file: crate::ids::FileId, w: NodeId, h: &FnHeader) -> bool {
        let tree = self.s.sources.tree(file);
        let type_ty = self.s.types.type_type();
        let named = tree.kind(w) == K::Name
            && tree.token(w).is_some_and(|at| {
                let name = self.s.sources.lexed(file).get_identifier(at);
                h.params.iter().any(|p| p.name == name && p.kind != ParamKind::Run && p.ty != type_ty)
            });
        named || tree.nodes(w).any(|c| self.reads_value(file, c, h))
    }

    /// The `where` clauses that read a `$` parameter's value, with the values this call gives: false if one doesn't
    /// hold. A value not known yet, in a generic body, leaves `fit` unsure.
    fn value_clauses(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        binders: &[Option<TypeId>],
        inst_idx: Option<usize>,
        fit: &mut Fit,
    ) -> Result<bool, Visit> {
        let file = self.s.entities.get(f).file;
        let clauses: SmallVec<[NodeId; 1]> = h.where_.iter().copied().filter(|&w| self.reads_value(file, w, h)).collect();
        if clauses.is_empty() {
            return Ok(true);
        }
        let mut env = Env::new(file);
        if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            if let Header::Extension { target, binders: names, .. } = self.header(ext)? {
                env.bind(self.s.common.self_type, CtValue::Type(self.subst(*target, ext, ext_args)));
                for (&name, value) in names.iter().zip(ext_args.iter()) {
                    env.bind(name, value.clone());
                }
            }
        }
        let type_ty = self.s.types.type_type();
        for (i, (p, &ty)) in h.params.iter().zip(&fit.params).enumerate() {
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(ty));
            }
            if p.kind == ParamKind::Run {
                env.bind(p.name, CtValue::Typed(ty));
            } else if p.ty == type_ty {
                env.bind(p.name, CtValue::Type(binders.get(i).copied().flatten().unwrap_or(self.s.types.deferred())));
            } else {
                let here = self.env();
                let (folded, fold_problems) = {
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = self.instance.is_none();
                    let res = match args.get(i) {
                        Some(&(arg, _)) => Some(folder.fold_expected(&here, arg, Some(ty))),
                        None => None,
                    };
                    (res, folder.problems)
                };
                let value = match (args.get(i), folded) {
                    (Some(_), Some(Ok(value))) => value,
                    (_, Some(Err(Stop::Wait(k)))) => return Err(Visit::Wait(k)),
                    (_, Some(Err(Stop::Generic))) => {
                        fit.sure = false;
                        return Ok(true);
                    }
                    (Some(&(arg, _)), Some(Err(Stop::Failed))) => {
                        match self.try_eval_ct_on_vm(arg, &fold_problems) {
                            Ok(Some((v, _))) => v,
                            Ok(None) => CtValue::Typed(ty),
                            Err(k) => return Err(Visit::Wait(k)),
                        }
                    }
                    _ => CtValue::Typed(ty),
                };
                env.bind_typed(p.name, value, ty);
            }
        }
        for w in clauses {
            let mut folder = Folder::new(self.s, self.stages);
            folder.generic = true;
            match self.where_holds(&mut folder, &env, w, Some(&h.params))? {
                Ok(true) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => fit.sure = false,
                other => {
                    if matches!(other, Ok(false)) {
                        self.walk.where_rejections.retain(|(of, _, _)| *of != f);
                        self.walk.where_rejections.push((f, env.clone(), w));
                    }
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn fit_with(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        binders: SmallVec<[Option<TypeId>; 4]>,
        const_binders: &[(u16, CtValue)],
        inst_idx: Option<usize>,
        mode_access: Option<(u16, super::side::ModeSource)>,
        any_open: bool,
        ignore_int_range: bool,
        sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        let given = binders.clone();
        let fit = self.fit_types(call, f, h, args, binders, const_binders, inst_idx, mode_access, any_open, ignore_int_range, sig_match)?;
        let Some(mut fit) = fit else { return Ok(None) };
        Ok(self.value_clauses(f, h, args, &given, inst_idx, &mut fit)?.then_some(fit))
    }

    /// [`Self::fit_with`] but for the clauses that read values: what the types alone say.
    #[allow(clippy::too_many_arguments)]
    fn fit_types(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        binders: SmallVec<[Option<TypeId>; 4]>,
        const_binders: &[(u16, CtValue)],
        inst_idx: Option<usize>,
        mode_access: Option<(u16, super::side::ModeSource)>,
        any_open: bool,
        ignore_int_range: bool,
        mut sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        let caller_binders = h.caller_param().map(|_| binders.clone());
        let eff_mode = |p: &crate::types::header::Param| {
            if p.mode_binder.is_some()
                && let Some((_, super::side::ModeSource::Const(acc))) = mode_access
            {
                crate::types::header::access_to_param_mode(acc)
            } else {
                p.mode
            }
        };
        let has_closure_or_fn_for_where = !h.where_.is_empty()
            && args.iter().enumerate().any(|(i, &(an, _))| {
                h.params.get(i).is_some_and(|p| p.some_fn.is_none() && matches!(self.s.types.get(p.ty), Type::Fn { thin: false, .. }))
                    && {
                        let inner = self.unwrap_arg_for_some_fn(an);
                        matches!(self.tree.kind(inner), K::Closure | K::MoveClosure | K::Fn | K::Block)
                            || matches!(
                                self.side.res(inner),
                                Resolution::Entity(e) if matches!(self.s.entities.get(e).kind, crate::units::entity::EntityKind::Function(_))
                            )
                    }
            });
        let fit = if mode_access.is_some() || has_closure_or_fn_for_where || !const_binders.is_empty() {
            let (solved, _) = self.instantiate_candidate(f, h, &binders, const_binders, inst_idx, mode_access, Some(args))?;
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        } else if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            let key = (f, ext, ext_args.iter().cloned().collect(), binders);
            if let Some(cached) = self.caches.inst_candidates.get(&key) {
                match cached {
                    Some(fit) => {
                        let fit = fit.clone();
                        for (&(_, v), &ty) in args.iter().zip(&fit.params) {
                            if matches!(v, Val::Member(_) | Val::Variant(_) | Val::Struct(_))
                                && let Type::Nominal { entity, .. } = *self.s.types.get(ty)
                            {
                                self.header(entity)?;
                            }
                        }
                        if let Some(flag) = sig_match.as_deref_mut()
                            && args
                                .iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, p.mode)
                                })
                        {
                            *flag = true;
                        }
                        let all_fit = if ignore_int_range {
                            args.iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, p.mode)
                                })
                        } else {
                            args.iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_for_mode(v, ty, p.mode)
                                })
                        };
                        if !all_fit {
                            return Ok(None);
                        }
                        let mut fit = fit;
                        if let Some(ref cb) = caller_binders {
                            fit.caller_call = self.build_caller_call_info(call, f, h, args, cb, inst_idx);
                        }
                        if any_open {
                            fit.sure = false;
                        }
                        return Ok(Some(fit));
                    }
                    None => return Ok(None),
                }
            }
            let (solved, clean) = self.instantiate_candidate(f, h, &key.3, &[], Some(idx), None, Some(args))?;
            if clean && solved.as_ref().is_none_or(|fit| fit.sure) {
                self.caches.inst_candidates.insert(key, solved.clone());
            }
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        } else {
            let key = (f, binders);
            if let Some(cached) = self.caches.candidates.get(&key) {
                match cached {
                    Some(fit) => {
                        let fit = fit.clone();
                        for (&(_, v), &ty) in args.iter().zip(&fit.params) {
                            if matches!(v, Val::Member(_) | Val::Variant(_) | Val::Struct(_))
                                && let Type::Nominal { entity, .. } = *self.s.types.get(ty)
                            {
                                self.header(entity)?;
                            }
                        }
                        if let Some(flag) = sig_match.as_deref_mut()
                            && args
                                .iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, p.mode)
                                })
                        {
                            *flag = true;
                        }
                        let all_fit = if ignore_int_range {
                            args.iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, p.mode)
                                })
                        } else {
                            args.iter()
                                .zip(&fit.params)
                                .zip(&h.params)
                                .all(|((&(_, v), &ty), p)| {
                                    p.value_match.is_some() || self.fits_for_mode(v, ty, p.mode)
                                })
                        };
                        if !all_fit {
                            return Ok(None);
                        }
                        let mut fit = fit;
                        if let Some(ref cb) = caller_binders {
                            fit.caller_call = self.build_caller_call_info(call, f, h, args, cb, inst_idx);
                        }
                        if any_open {
                            fit.sure = false;
                        }
                        return Ok(Some(fit));
                    }
                    None => return Ok(None),
                }
            }
            let (solved, clean) = self.instantiate_candidate(f, h, &key.1, &[], None, None, Some(args))?;
            if clean && solved.as_ref().is_none_or(|fit| fit.sure) {
                self.caches.candidates.insert(key, solved.clone());
            }
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        };

        // Prewarm enum/struct headers for resolved generic parameter types paired with implicit members/variants/structs.
        for (&(_, v), &ty) in args.iter().zip(&fit.params) {
            if matches!(v, Val::Member(_) | Val::Variant(_) | Val::Struct(_))
                && let Type::Nominal { entity, .. } = *self.s.types.get(ty)
            {
                self.header(entity)?;
            }
        }
        if let Some(flag) = sig_match.as_deref_mut()
            && args
                .iter()
                .zip(&fit.params)
                .zip(&h.params)
                .all(|((&(_, v), &ty), p)| {
                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, eff_mode(p))
                })
        {
            *flag = true;
        }
        let all_fit = if ignore_int_range {
            args.iter()
                .zip(&fit.params)
                .zip(&h.params)
                .all(|((&(_, v), &ty), p)| {
                    p.value_match.is_some() || self.fits_ignoring_int_range_for_mode(v, ty, eff_mode(p))
                })
        } else {
            args.iter()
                .zip(&fit.params)
                .zip(&h.params)
                .all(|((&(_, v), &ty), p)| p.value_match.is_some() || self.fits_for_mode(v, ty, eff_mode(p)))
        };
        if !all_fit {
            return Ok(None);
        }
        let mut fit = fit;
        if let Some(ref cb) = caller_binders {
            fit.caller_call = self.build_caller_call_info(call, f, h, args, cb, inst_idx);
        }
        // an argument this generic body doesn't know yet decides nothing now
        if any_open {
            fit.sure = false;
        }
        Ok(Some(fit))
    }

    /// Evaluates bounds, parameter types, `where` clause, and result type for `(f, binders)`.
    /// Returns `(Option<Fit>, cacheable)` where `cacheable` is true when no folder problems were emitted. In a generic
    /// body, what a binder of the body decides and its bounds don't makes the fit unsure (section 19).
    #[allow(clippy::too_many_arguments)]
    fn instantiate_candidate(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        binders: &[Option<TypeId>],
        const_binders: &[(u16, CtValue)],
        inst_idx: Option<usize>,
        mode_access: Option<(u16, super::side::ModeSource)>,
        call_args: Option<&[(NodeId, Val)]>,
    ) -> Result<(Option<Fit>, bool), Visit> {
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            if let Header::Extension { target, binders: eb, .. } = self.header(ext)? {
                let target_ty = crate::types::traits::concrete_ext_target(self.s, self.stages, ext, *target, eb, ext_args)
                    .unwrap_or_else(|| self.subst(*target, ext, ext_args));
                env.bind(self.s.common.self_type, CtValue::Type(target_ty));
                for (i, &b) in eb.iter().enumerate() {
                    if let Some(v) = ext_args.get(i) {
                        env.bind(b, v.clone());
                    }
                }
            }
        }
        Folder::with_caches(self.s, self.stages, self.caches).bind_choices(
            &mut env,
            entity.file,
            h,
            |i| const_binders.iter().find(|&&(at, _)| at == i).map(|(_, v)| v.clone()),
            None,
        );
        for (k, &b) in h.nested_binders.iter().enumerate() {
            let idx = crate::types::header::NESTED_BINDERS + k as u16;
            if let Some((_, val)) = const_binders.iter().find(|&&(i, _)| i == idx) {
                env.bind(b, val.clone());
            } else if let Some(Some(t)) = binders.get(idx as usize) {
                env.bind(b, CtValue::Type(*t));
            }
        }
        if let Some((_, super::side::ModeSource::Const(acc))) = mode_access
            && let Some(&mname) = h.mode_binders.first()
            && mname != self.s.common.wildcard
            && let Some(val) = crate::types::header::access_ct_value(self.s, acc)
        {
            if let Some(ae) = self.s.well_known.access_ty {
                let aty = self.s.types.intern(Type::Nominal { entity: ae, args: Box::new([]) });
                env.bind_typed(mname, val, aty);
            } else {
                env.bind(mname, val);
            }
        }
        let mut sure = true;

        // Check predicate/trait bounds (`a: some Integer`, `$T: Integer`, ...) for each bound generic parameter.
        let type_ty = self.s.types.type_type();
        for (i, p) in h.params.iter().enumerate() {
            let Some(pred) = p.bound else { continue };
            let binder_idx = if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty {
                i
            } else {
                let Type::Param { owner, index } = *self.s.types.get(p.ty) else { continue };
                if owner != f {
                    continue;
                }
                index as usize
            };
            let Some(t) = binders.get(binder_idx).copied().flatten() else {
                return Ok((None, true));
            };
            // a trait: satisfied structurally or explicitly (with optional trait args like `some Deref(.inout)`)
            if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                match self.satisfies_args(pred, t, &p.bound_args)? {
                    Some(true) => {}
                    Some(false) => return Ok((None, true)),
                    None => {
                        if !self.has_fact(pred, t)? {
                            sure = false;
                        }
                    }
                }
                continue;
            }
            let memo_key = (pred, smallvec::smallvec![CtValue::Type(t)]);
            if let Some(cached) = self.caches.memo.get(&memo_key) {
                if matches!(cached, CtValue::Bool(true)) {
                    continue;
                }
                return Ok((None, true));
            }
            let (applied, clean) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let res = folder.apply(&env, entity.node, pred, &[CtValue::Type(t)]);
                (res, folder.problems.is_empty())
            };
            match applied {
                Ok(v @ CtValue::Bool(true)) => {
                    self.caches.memo.insert(memo_key, v);
                }
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                // a binder of this body: its bounds say it, or the instance will
                Err(Stop::Generic) => {
                    if !self.has_fact(pred, t)? {
                        sure = false;
                    }
                }
                Ok(v) => {
                    if clean {
                        self.caches.memo.insert(memo_key, v);
                    }
                    return Ok((None, clean));
                }
                Err(_) => return Ok((None, clean)),
            }
        }
        // Check trait/predicate bounds on nested `some Trait` binders inside `some fn(...)` parameters.
        for &(binder_idx, pred, ref bound_args) in &h.nested_bounds {
            let Some(t) = binders.get(binder_idx as usize).copied().flatten() else {
                return Ok((None, true));
            };
            if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                match self.satisfies_args(pred, t, bound_args)? {
                    Some(true) => {}
                    Some(false) => return Ok((None, true)),
                    None => {
                        if !self.has_fact(pred, t)? {
                            sure = false;
                        }
                    }
                }
                continue;
            }
            let memo_key = (pred, smallvec::smallvec![CtValue::Type(t)]);
            if let Some(cached) = self.caches.memo.get(&memo_key) {
                if matches!(cached, CtValue::Bool(true)) {
                    continue;
                }
                return Ok((None, true));
            }
            let (applied, clean) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let res = folder.apply(&env, entity.node, pred, &[CtValue::Type(t)]);
                (res, folder.problems.is_empty())
            };
            match applied {
                Ok(CtValue::Bool(true)) => {
                    if clean {
                        self.caches.memo.insert(memo_key, CtValue::Bool(true));
                    }
                }
                Ok(CtValue::Bool(false)) => {
                    if clean {
                        self.caches.memo.insert(memo_key, CtValue::Bool(false));
                    }
                    return Ok((None, true));
                }
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => {
                    if !self.has_fact(pred, t)? {
                        sure = false;
                    }
                }
                Ok(v) => {
                    if clean {
                        self.caches.memo.insert(memo_key, v);
                    }
                    return Ok((None, clean));
                }
                Err(_) => return Ok((None, clean)),
            }
        }
        let mut folder = Folder::new(self.s, self.stages);
        folder.generic = true;
        folder.call_site_file = Some(self.instance_call_site().unwrap_or(self.walk.file));

        let subst_inst = |c: &Self, t: TypeId| match inst_idx {
            Some(idx) => {
                let (_, ext, ref a) = c.instances[idx];
                c.subst(t, ext, a)
            }
            None => t,
        };

        // Solve each parameter type in order (dependent types see earlier parameters).
        let mut params = SmallVec::<[TypeId; 4]>::new();
        for p in &h.params {
            let ty = match self.solve(&mut folder, &env, f, p.ty, binders, const_binders, &mut sure)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            };
            let index = params.len();
            if p.kind != ParamKind::Run && ty == self.s.types.type_type() {
                // `$U: type`: the type the call gives (`x.wrapTo(u8)`), for the rest of the signature
                let given = binders.get(index).copied().flatten().unwrap_or(self.s.types.deferred());
                env.bind(p.name, CtValue::Type(given));
            } else if p.kind != ParamKind::Run {
                // `$K: usize` / `$$len: usize`: bind to the call's comptime value (or a generic Param placeholder)
                // so dependent parameter/return types like `[K]W` fold cleanly.
                let val = const_binders
                    .iter()
                    .find(|&&(ci, _)| ci == index as u16)
                    .map(|(_, v)| v.clone())
                    .unwrap_or(CtValue::Param { owner: f, index: index as u16 });
                env.bind_typed(p.name, val, ty);
            } else {
                // For a fat `fn(...)` parameter checked by `where Send(f.Type)` / `Sync(f.Type)`:
                // an inline closure literal defers capture verification to `modes.rs::check_send_sync_call`,
                // and a top-level function entity is captureless (`thin: true`). Opaque `fn(...)` variables
                // remain `Type::Fn { thin: false }` and are rejected by `Send`/`Sync`.
                let mut env_ty = ty;
                if let Some(cargs) = call_args
                    && let Some(&(an, _)) = cargs.get(index)
                    && let Type::Fn { params: fp, result: fr, modes, thin: false, contextless, .. } =
                        self.s.types.get(ty).clone()
                {
                    let inner = self.unwrap_arg_for_some_fn(an);
                    if matches!(self.tree.kind(inner), K::Closure | K::MoveClosure | K::Fn | K::Block) {
                        env_ty = self.s.types.intern(Type::SomeFn {
                            owner: self.me,
                            args: Box::new([]),
                            closure: Some(inner),
                            quote_id: self.quote_id,
                            params: fp,
                            result: fr,
                            modes,
                        });
                    } else if matches!(
                        self.side.res(inner),
                        Resolution::Entity(e)
                            if matches!(self.s.entities.get(e).kind, crate::units::entity::EntityKind::Function(_))
                    ) {
                        env_ty = self.s.types.intern(Type::Fn {
                            params: fp,
                            result: fr,
                            modes,
                            thin: true,
                            contextless,
                            once: false,
                        });
                    }
                }
                env.bind(p.name, CtValue::Typed(env_ty));
            }
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(ty));
            }
            params.push(ty);
        }

        if let Some((_, super::side::ModeSource::Const(acc))) = mode_access
            && let Some(&mname) = h.mode_binders.first()
            && mname != self.s.common.wildcard
            && let Some(val) = crate::types::header::access_ct_value(self.s, acc)
        {
            if let Some(ae) = self.s.well_known.access_ty {
                let aty = self.s.types.intern(Type::Nominal { entity: ae, args: Box::new([]) });
                env.bind_typed(mname, val, aty);
            } else {
                env.bind(mname, val);
            }
        }
        self.walk.where_rejections.retain(|(of, _, _)| *of != f);
        for &w in &h.where_ {
            // one that reads a `$` parameter's value is each call's to judge (`value_clauses`), not the types'
            if self.reads_value(entity.file, w, h) {
                continue;
            }
            match self.where_holds(&mut folder, &env, w, Some(&h.params))? {
                Ok(true) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => sure = false,
                other => {
                    // kept for the report, if nothing else fits either
                    if matches!(other, Ok(false)) {
                        self.walk.where_rejections.push((f, env.clone(), w));
                    }
                    return Ok((None, folder.problems.is_empty()));
                }
            }
        }

        let result = match h.result {
            Some(r) => match self.solve(&mut folder, &env, f, r, binders, const_binders, &mut sure)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            },
            None => self.unit(),
        };

        let clean = folder.problems.is_empty();
        if !clean {
            self.walk.foreign.append(&mut folder.problems);
        }
        Ok((Some(Fit { params, result, sure, used_unsigned_fallback: false, variadic: None, mode_access, caller_call: None }), clean))
    }

    /// Dispatches candidate matching for both ordinary and variadic arranged arguments.
    #[allow(clippy::too_many_arguments)]
    fn try_arranged(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &'a FnHeader,
        arranged: &Arranged<'_>,
        any_open: bool,
        expected_ret: Option<TypeId>,
        allow_default_literals: bool,
        ignore_int_range: bool,
        sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        match arranged {
            Arranged::Borrowed(s) => self.try_candidate(
                call,
                f,
                h,
                s,
                any_open,
                expected_ret,
                allow_default_literals,
                ignore_int_range,
                sig_match,
            ),
            Arranged::Owned(v) => self.try_candidate(
                call,
                f,
                h,
                v.as_slice(),
                any_open,
                expected_ret,
                allow_default_literals,
                ignore_int_range,
                sig_match,
            ),
            Arranged::Variadic { v_idx, named_pack, pre, pack, post } => self.try_variadic_candidate(
                call,
                f,
                h,
                *v_idx,
                *named_pack,
                pre,
                pack,
                post,
                any_open,
                expected_ret,
                allow_default_literals,
                ignore_int_range,
            ),
        }
    }

    /// Commits a winning `Fit` onto `side` and fits/checks every argument (including variadic elements and spreads).
    fn apply_fit_args(
        &mut self,
        call: NodeId,
        f: EntityId,
        what: CalleeDesc,
        arranged: &Arranged<'_>,
        fit: &Fit,
    ) -> Result<(), Visit> {
        self.side.resolve(call, Resolution::Entity(f));
        if let Some(cm) = fit.mode_access {
            self.side.set_call_mode(call, cm);
        }
        if let Some(cc) = &fit.caller_call {
            self.side.set_caller_call(call, cc.clone());
        }
        self.check_callee(call, f)?;
        let caller_param_idx = match self.s.entities.header(f) {
            Some(Header::Function(h)) => h.caller_param().map(|(i, _)| i),
            _ => None,
        };
        let modes: SmallVec<[crate::types::header::Mode; 4]> = match self.s.entities.header(f) {
            Some(Header::Function(h)) => h
                .params
                .iter()
                .map(|p| {
                    if p.mode_binder.is_some()
                        && let Some((_, super::side::ModeSource::Const(acc))) = fit.mode_access
                    {
                        crate::types::header::access_to_param_mode(acc)
                    } else {
                        p.mode
                    }
                })
                .collect(),
            _ => SmallVec::new(),
        };
        let value_matched: SmallVec<[bool; 4]> = match self.s.entities.header(f) {
            Some(Header::Function(h)) => h.params.iter().map(|p| p.value_match.is_some()).collect(),
            _ => SmallVec::new(),
        };
        let has_implicit_receiver =
            matches!(what, CalleeDesc::Method(_) | CalleeDesc::Op(_) | CalleeDesc::Literal(_));
        match arranged {
            Arranged::Borrowed(_) | Arranged::Owned(_) => {
                for (i, ((&(node, v), &ty), &mode)) in arranged
                    .as_slice()
                    .iter()
                    .zip(&fit.params)
                    .zip(modes.iter().chain(std::iter::repeat(&crate::types::header::Mode::Default)))
                    .enumerate()
                {
                    if caller_param_idx == Some(i) && node == call {
                        continue;
                    }
                    // (a variant of a parameter's choice has no value at run time either)
                    if value_matched.get(i).copied().unwrap_or(false) || (matches!(v, Val::Member(_)) && ty == self.unit()) {
                        if self.side.state(node) != NodeState::Done {
                            self.side.set(node, NodeState::Done, Some(self.unit()));
                        }
                        continue;
                    }
                    if self.tree.kind(node) == K::Spread {
                        let inner_ty = self.side.ty(self.tree.child(node, 0));
                        self.side.set(node, NodeState::Done, inner_ty);
                    } else if !matches!(v, Val::Typed(t) if t == ty) {
                        if self.s.well_known.gpu_launch.contains(&f)
                            && matches!(self.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. })
                        {
                            let inner = self.unwrap_closure(node);
                            self.walk.gpu_closures.insert(inner);
                        }
                        self.fit_call_arg_with_mode(node, v, ty, mode)?;
                    }
                    let is_receiver = has_implicit_receiver && i == 0;
                    self.check_call_arg_mode(call, node, mode, ty, is_receiver)?;
                }
            }
            Arranged::Variadic { v_idx, named_pack, pre, pack, post } => {
                let vc = fit.variadic.expect("variadic fit carries VariadicCall");
                self.side.set_variadic_call(call, vc);
                // 1. Pre-variadic parameters
                for (i, &(node, v)) in pre.iter().enumerate() {
                    if value_matched.get(i).copied().unwrap_or(false) {
                        if self.side.state(node) != NodeState::Done {
                            self.side.set(node, NodeState::Done, Some(self.unit()));
                        }
                        continue;
                    }
                    let ty = fit.params[i];
                    let mode = modes.get(i).copied().unwrap_or(crate::types::header::Mode::Default);
                    if !matches!(v, Val::Typed(t) if t == ty) {
                        self.fit_call_arg_with_mode(node, v, ty, mode)?;
                    }
                    let is_receiver = has_implicit_receiver && i == 0;
                    self.check_call_arg_mode(call, node, mode, ty, is_receiver)?;
                }
                // 2. Variadic pack items (individual elements, `...spread`s, or a named container `args = [1, 2, 3]`)
                let v_mode = modes.get(*v_idx).copied().unwrap_or(crate::types::header::Mode::Default);
                for &(node, v) in pack.iter() {
                    if *named_pack {
                        if let Val::Array(arr) = v {
                            let len = self.tree.nodes(arr).count() as u64;
                            let arr_ty = fixed_array_type(self.s, vc.elem_ty, CtValue::Int(i128::from(len)));
                            self.fit(node, v, arr_ty)?;
                        }
                        self.check_call_arg_mode(call, node, v_mode, vc.container_ty, false)?;
                    } else if self.tree.kind(node) == K::Spread {
                        let inner = self.tree.child(node, 0);
                        match v {
                            Val::Array(arr) => {
                                let len = self.tree.nodes(arr).count() as u64;
                                let arr_ty = fixed_array_type(self.s, vc.elem_ty, CtValue::Int(i128::from(len)));
                                self.fit(inner, v, arr_ty)?;
                                self.side.set(node, NodeState::Done, Some(arr_ty));
                            }
                            Val::Tuple(tup) => {
                                let len = self.tree.nodes(tup).count();
                                let tup_ty = self.s.types.intern(Type::Tuple {
                                    elems: vec![vc.elem_ty; len].into_boxed_slice(),
                                    names: Box::new([]),
                                });
                                self.fit(inner, v, tup_ty)?;
                                self.side.set(node, NodeState::Done, Some(tup_ty));
                            }
                            Val::Typed(t) => {
                                self.side.set(node, NodeState::Done, Some(t));
                            }
                            _ => {}
                        }
                    } else {
                        if !matches!(v, Val::Typed(t) if t == vc.elem_ty) {
                            self.fit_call_arg(node, v, vc.elem_ty)?;
                        }
                        self.check_call_arg_mode(call, node, v_mode, vc.elem_ty, false)?;
                    }
                }
                // 3. Post-variadic parameters (named / default)
                for (off, &(node, v)) in post.iter().enumerate() {
                    let i = *v_idx + 1 + off;
                    if value_matched.get(i).copied().unwrap_or(false) {
                        if self.side.state(node) != NodeState::Done {
                            self.side.set(node, NodeState::Done, Some(self.unit()));
                        }
                        continue;
                    }
                    let ty = fit.params[i];
                    let mode = modes.get(i).copied().unwrap_or(crate::types::header::Mode::Default);
                    if !matches!(v, Val::Typed(t) if t == ty) {
                        self.fit_call_arg(node, v, ty)?;
                    }
                    self.check_call_arg_mode(call, node, mode, ty, false)?;
                }
            }
        }
        Ok(())
    }

    /// Computes `Return(enclosing_ret_ty)` for synthesizing an omitted `@caller` argument at `call`.
    fn caller_return_scope_ty(&mut self, call: NodeId) -> Result<Option<TypeId>, Visit> {
        let Some(ret_ent) = self.s.well_known.return_scope else {
            return Ok(None);
        };
        // Find the innermost enclosing closure (if any); otherwise use the enclosing function's return type.
        let mut at = call;
        let mut enclosing_closure = None;
        while let Some(p) = self.parent(at) {
            if matches!(self.tree.kind(p), K::Closure | K::MoveClosure | K::Fn)
                && !self.walk.eager_blocks.contains(&p)
            {
                enclosing_closure = Some(p);
                break;
            }
            at = p;
        }
        let ret_ty = match enclosing_closure {
            Some(c) => match self.walk.closure_ret.get(&c).copied() {
                Some(r) => r,
                None => return Err(Visit::Blocked),
            },
            None => self.result(),
        };
        Ok(Some(self.s.types.intern(Type::Nominal {
            entity: ret_ent,
            args: Box::new([CtValue::Type(ret_ty)]),
        })))
    }

    /// Builds [`super::side::CallerCallInfo`] when candidate `f` declares a `@caller` parameter.
    fn build_caller_call_info(
        &self,
        call: NodeId,
        f: EntityId,
        h: &FnHeader,
        args: &[(NodeId, Val)],
        binders: &[Option<TypeId>],
        inst_idx: Option<usize>,
    ) -> Option<super::side::CallerCallInfo> {
        let (cp_idx, _) = h.caller_param()?;
        let forward_from = args.get(cp_idx).and_then(|&(arg_node, _)| {
            if arg_node == call || self.tree.kind(arg_node) != K::Name {
                return None;
            }
            match self.side.res(arg_node) {
                Resolution::Param(j) if self.header.params.get(j as usize).is_some_and(|p| p.caller) => Some(j),
                _ => None,
            }
        });
        let ext = match inst_idx {
            Some(idx) => self.instances[idx].2.as_slice().to_vec().into_boxed_slice(),
            None => Box::new([]),
        };
        Some(super::side::CallerCallInfo {
            f,
            binders: binders.to_vec().into_boxed_slice(),
            const_binders: Box::new([]),
            ext,
            caller_param: cp_idx as u16,
            forward_from,
        })
    }

    /// Scans variadic pack arguments into elements and spreads, returning `None` if an invalid spread is present.
    fn scan_pack_items(
        &mut self,
        pack: &[(NodeId, Val)],
        variadic: Variadic,
        named_pack: bool,
    ) -> Result<Option<(SmallVec<[PackItem; 4]>, Option<u64>)>, Visit> {
        let t = self.tree;
        let mut items = SmallVec::<[PackItem; 4]>::new();
        let mut static_count: Option<u64> = Some(0);
        for &(node, v) in pack {
            if named_pack || t.kind(node) == K::Spread {
                match v {
                    Val::Typed(spread_ty) => {
                        if let Some((elem_ty, len)) = self.array_parts(spread_ty) {
                            if let Some(c) = static_count.as_mut() {
                                *c += len;
                            }
                            items.push(PackItem::FixedSpread { elem_ty });
                        } else if let Type::Tuple { elems, .. } = self.s.types.get(spread_ty).clone() {
                            if let Some(c) = static_count.as_mut() {
                                *c += elems.len() as u64;
                            }
                            for ety in elems.iter().copied() {
                                items.push(PackItem::Elem(Val::Typed(ety)));
                            }
                        } else if let Some(elem_ty) = self.slice_elem(spread_ty) {
                            // Dynamic `Slice` spread/container is allowed for dynamic slice variadics (`...xs: T`).
                            if !matches!(variadic, Variadic::Slice { .. }) {
                                return Ok(None);
                            }
                            static_count = None;
                            items.push(PackItem::SliceSpread { elem_ty });
                        } else {
                            return Ok(None);
                        }
                    }
                    Val::Array(arr) | Val::Tuple(arr) => {
                        let mut elems = SmallVec::<[(NodeId, Val); 4]>::new();
                        for e in t.nodes(arr) {
                            let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                            elems.push((e, self.value(e)?));
                        }
                        if let Some(c) = static_count.as_mut() {
                            *c += elems.len() as u64;
                        }
                        items.push(PackItem::SoftArraySpread { elems });
                    }
                    _ => return Ok(None),
                }
            } else {
                if let Some(c) = static_count.as_mut() {
                    *c += 1;
                }
                items.push(PackItem::Elem(v));
            }
        }
        Ok(Some((items, static_count)))
    }

    /// Candidate matching for functions with a variadic parameter (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`).
    #[allow(clippy::too_many_arguments)]
    fn try_variadic_candidate(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &'a FnHeader,
        v_idx: usize,
        named_pack: bool,
        pre: &[(NodeId, Val)],
        pack: &[(NodeId, Val)],
        post: &[(NodeId, Val)],
        any_open: bool,
        expected_ret: Option<TypeId>,
        allow_default_literals: bool,
        ignore_int_range: bool,
    ) -> Result<Option<Fit>, Visit> {
        for (i, &(anode, v)) in pre.iter().enumerate() {
            if let Some(ref vm) = h.params[i].value_match
                && !self.matches_param_value(anode, v, vm)?
            {
                return Ok(None);
            }
        }
        for (off, &(anode, v)) in post.iter().enumerate() {
            if let Some(ref vm) = h.params[v_idx + 1 + off].value_match
                && !self.matches_param_value(anode, v, vm)?
            {
                return Ok(None);
            }
        }
        let mode_access = self.infer_call_mode_access(call, h, pre);
        let Some(variadic) = h.params[v_idx].variadic else {
            return Ok(None);
        };
        let Some((pack_items, static_count)) = self.scan_pack_items(pack, variadic, named_pack)? else {
            return Ok(None);
        };
        // Static arity checks for fixed / inferred variadics
        match variadic {
            Variadic::Fixed { count: Some(expected), .. } => {
                if static_count != Some(expected) {
                    return Ok(None);
                }
            }
            Variadic::Inferred { .. } => {
                if static_count.is_none() {
                    return Ok(None);
                }
            }
            Variadic::Fixed { count: None, .. } => {
                if static_count.is_none() {
                    return Ok(None);
                }
            }
            Variadic::Slice { .. } => {}
        }

        let inst_idx = if self.instances.is_empty() {
            None
        } else {
            self.instances.iter().position(|(m, ..)| *m == f)
        };
        let subst_ext = |c: &Self, t: TypeId| match inst_idx {
            Some(idx) => {
                let (_, ext, ref ext_args) = c.instances[idx];
                c.subst(t, ext, ext_args)
            }
            None => t,
        };
        let mut const_binders = SmallVec::<[(u16, CtValue); 2]>::new();
        if let Variadic::Inferred { count_binder, .. } = variadic {
            const_binders.push((count_binder, CtValue::Int(i128::from(static_count.unwrap()))));
        }

        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
        let mut literal_only: SmallVec<[usize; 2]> = SmallVec::new();

        // Pre-bind return generics from expected_ret
        if let (Some(exp), Some(res_pat)) = (expected_ret, h.result) {
            let res_pat = subst_ext(self, res_pat);
            let res_pat = crate::types::subst::subst_const(self.s, res_pat, f, &const_binders);
            if self.holds_param_of(res_pat, f) && !self.bind_structural(res_pat, exp, f, &mut binders) {
                return Ok(None);
            }
        }

        // Bind `$U: type` parameters in `pre` and `post`
        let type_ty = self.s.types.type_type();
        for (i, &(node, _)) in pre.iter().enumerate() {
            let p = &h.params[i];
            if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty {
                if self.tree.kind(node) == K::Hole || node == call {
                    continue;
                }
                match self.fold_type_quiet(node)? {
                    Some(t) => binders[i] = Some(t),
                    None => return Ok(None),
                }
            }
        }
        for (off, &(node, _)) in post.iter().enumerate() {
            let i = v_idx + 1 + off;
            let p = &h.params[i];
            if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty {
                if self.tree.kind(node) == K::Hole || node == call {
                    continue;
                }
                match self.fold_type_quiet(node)? {
                    Some(t) => binders[i] = Some(t),
                    None => return Ok(None),
                }
            }
        }

        // Bind structural & direct type params from `pre`, `post`, and `pack_items`
        let bind_from_val = |c: &Self,
                             p_ty: TypeId,
                             v: Val,
                             literals_pass: bool,
                             binders: &mut SmallVec<[Option<TypeId>; 4]>,
                             literal_only: &mut SmallVec<[usize; 2]>|
         -> bool {
            let p_ty = subst_ext(c, p_ty);
            if !literals_pass
                && !matches!(c.s.types.get(p_ty), Type::Param { .. })
                && c.holds_param_of(p_ty, f)
                && let Val::Typed(t) = v
            {
                return c.bind_structural(p_ty, t, f, binders);
            }
            if let Type::Param { owner, index } = *c.s.types.get(p_ty)
                && owner == f
            {
                let idx = index as usize;
                if idx < binders.len() {
                    match (v, literals_pass) {
                        (Val::Typed(t), false) => match binders[idx] {
                            Some(b) if b != t => return false,
                            _ => binders[idx] = Some(t),
                        },
                        (Val::Int(_) | Val::BigInt(_) | Val::Real(_) | Val::Char(_) | Val::DeferredCall(_), true)
                            if binders[idx].is_none() && !literal_only.contains(&idx) =>
                        {
                            literal_only.push(idx);
                        }
                        _ => {}
                    }
                }
            }
            true
        };

        let elem_pat = variadic.elem();
        // Prewarm `View` extension headers for concrete variadic pack elements (e.g. `Step(Range, usize) -> AxisSlice`).
        for item in &pack_items {
            if let PackItem::Elem(Val::Typed(t)) = item
                && *t != elem_pat
                && !matches!(self.s.types.get(elem_pat), Type::Param { .. })
            {
                let mutable = matches!(
                    h.params[v_idx].mode,
                    crate::types::header::Mode::Inout | crate::types::header::Mode::Out
                );
                self.prewarm_view_headers(*t, mutable)?;
            }
        }
        for literals_pass in [false, true] {
            for (i, &(_, v)) in pre.iter().enumerate() {
                if h.params[i].kind == ParamKind::Run
                    && !bind_from_val(self, h.params[i].ty, v, literals_pass, &mut binders, &mut literal_only)
                {
                    return Ok(None);
                }
            }
            for item in &pack_items {
                match item {
                    PackItem::Elem(v) => {
                        if !bind_from_val(self, elem_pat, *v, literals_pass, &mut binders, &mut literal_only) {
                            return Ok(None);
                        }
                    }
                    PackItem::FixedSpread { elem_ty } | PackItem::SliceSpread { elem_ty } => {
                        if !bind_from_val(
                            self,
                            elem_pat,
                            Val::Typed(*elem_ty),
                            literals_pass,
                            &mut binders,
                            &mut literal_only,
                        ) {
                            return Ok(None);
                        }
                    }
                    PackItem::SoftArraySpread { elems } => {
                        for &(_, v) in elems {
                            if !bind_from_val(self, elem_pat, v, literals_pass, &mut binders, &mut literal_only) {
                                return Ok(None);
                            }
                        }
                    }
                }
            }
            for (off, &(_, v)) in post.iter().enumerate() {
                let i = v_idx + 1 + off;
                if h.params[i].kind == ParamKind::Run
                    && !bind_from_val(self, h.params[i].ty, v, literals_pass, &mut binders, &mut literal_only)
                {
                    return Ok(None);
                }
            }
        }

        // Phase 2: resolve literal-only binders
        if !literal_only.is_empty() {
            let mut tries = SmallVec::<[TypeId; 4]>::new();
            if let Some(exp) = expected_ret {
                tries.push(exp);
                if let Type::Nominal { args: exp_args, .. } = self.s.types.get(exp) {
                    for a in exp_args.iter() {
                        if let CtValue::Type(t) = a && !tries.contains(t) {
                            tries.push(*t);
                        }
                    }
                }
            }
            let mut wants_float = false;
            let mut wants_char = false;
            for item in &pack_items {
                match item {
                    PackItem::Elem(Val::Real(_)) => wants_float = true,
                    PackItem::Elem(Val::Char(_)) => wants_char = true,
                    PackItem::Elem(Val::DeferredCall(c)) if self.deferred_call_has_real(*c) => wants_float = true,
                    PackItem::SoftArraySpread { elems } => {
                        for &(_, v) in elems {
                            if matches!(v, Val::Real(_))
                                || matches!(v, Val::DeferredCall(c) if self.deferred_call_has_real(c))
                            {
                                wants_float = true;
                            } else if matches!(v, Val::Char(_)) {
                                wants_char = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            for &(_, v) in pre.iter().chain(post.iter()) {
                if let Val::Typed(t) = v && !tries.contains(&t) {
                    tries.push(t);
                }
                if matches!(v, Val::Real(_)) {
                    wants_float = true;
                } else if matches!(v, Val::Char(_)) {
                    wants_char = true;
                }
            }
            let res_depends = h.result.is_some_and(|r| {
                matches!(self.s.types.get(r), Type::Dependent { .. }) || self.holds_param_of(r, f)
            });
            let mut u_fallback_ty: Option<TypeId> = None;
            if allow_default_literals || !res_depends || expected_ret.is_some() {
                if wants_float {
                    let def = self.default_type(DefaultType::Float)?;
                    if !tries.contains(&def) {
                        tries.push(def);
                    }
                } else if wants_char {
                    let def = self.default_type(DefaultType::Char)?;
                    if !tries.contains(&def) {
                        tries.push(def);
                    }
                } else {
                    let mut max_s: u32 = 1;
                    let mut max_u: Option<u32> = Some(1);
                    for &(_, v) in pre.iter().chain(post.iter()) {
                        self.collect_int_bits(v, &mut max_s, &mut max_u);
                    }
                    for item in &pack_items {
                        match item {
                            PackItem::Elem(v) => self.collect_int_bits(*v, &mut max_s, &mut max_u),
                            PackItem::SoftArraySpread { elems } => {
                                for &(_, v) in elems {
                                    self.collect_int_bits(v, &mut max_s, &mut max_u);
                                }
                            }
                            _ => {}
                        }
                    }
                    let def = self.default_int_type(max_s, true)?;
                    if !tries.contains(&def) {
                        tries.push(def);
                    }
                    if let Some(ub) = max_u {
                        let u_def = self.default_int_type(ub, false)?;
                        if !tries.contains(&u_def) {
                            tries.push(u_def);
                            u_fallback_ty = Some(u_def);
                        }
                    }
                }
            }
            for &t in &tries {
                let mut try_binders = binders.clone();
                for &idx in &literal_only {
                    try_binders[idx] = Some(t);
                }
                if let Some(mut fit) = self.fit_variadic_with(
                    f,
                    h,
                    v_idx,
                    variadic,
                    pre,
                    &pack_items,
                    post,
                    static_count,
                    &try_binders,
                    &const_binders,
                    inst_idx,
                    mode_access,
                    any_open,
                    ignore_int_range,
                )? {
                    if u_fallback_ty == Some(t) {
                        fit.used_unsigned_fallback = true;
                    }
                    return Ok(Some(fit));
                }
            }
            return Ok(None);
        }

        self.fit_variadic_with(
            f,
            h,
            v_idx,
            variadic,
            pre,
            &pack_items,
            post,
            static_count,
            &binders,
            &const_binders,
            inst_idx,
            mode_access,
            any_open,
            ignore_int_range,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_variadic_with(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        v_idx: usize,
        variadic: Variadic,
        pre: &[(NodeId, Val)],
        pack_items: &[PackItem],
        post: &[(NodeId, Val)],
        static_count: Option<u64>,
        binders: &[Option<TypeId>],
        const_binders: &[(u16, CtValue)],
        inst_idx: Option<usize>,
        mode_access: Option<(u16, super::side::ModeSource)>,
        any_open: bool,
        ignore_int_range: bool,
    ) -> Result<Option<Fit>, Visit> {
        let mut sure = !any_open;
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            if let Header::Extension { target, binders: eb, .. } = self.header(ext)? {
                let target_ty = crate::types::traits::concrete_ext_target(self.s, self.stages, ext, *target, eb, ext_args)
                    .unwrap_or_else(|| self.subst(*target, ext, ext_args));
                env.bind(self.s.common.self_type, CtValue::Type(target_ty));
                for (i, &b) in eb.iter().enumerate() {
                    if let Some(v) = ext_args.get(i) {
                        env.bind(b, v.clone());
                    }
                }
            }
        }
        // Check trait/predicate bounds (`a: some Integer`, `$T: Integer`, `...xs: some Integer`) on bound params
        let type_ty = self.s.types.type_type();
        for (i, p) in h.params.iter().enumerate() {
            let Some(pred) = p.bound else { continue };
            let binder_idx = if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty {
                i
            } else {
                let bound_ty = p.variadic.map_or(p.ty, Variadic::elem);
                let Type::Param { owner, index } = *self.s.types.get(bound_ty) else { continue };
                if owner != f {
                    continue;
                }
                index as usize
            };
            let Some(t) = binders.get(binder_idx).copied().flatten() else { return Ok(None) };
            if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                match self.satisfies_args(pred, t, &p.bound_args)? {
                    Some(true) => {}
                    Some(false) => return Ok(None),
                    None => {
                        if !self.has_fact(pred, t)? {
                            sure = false;
                        }
                    }
                }
                continue;
            }
            let memo_key = (pred, smallvec::smallvec![CtValue::Type(t)]);
            if let Some(cached) = self.caches.memo.get(&memo_key) {
                if matches!(cached, CtValue::Bool(true)) {
                    continue;
                }
                return Ok(None);
            }
            let (applied, clean) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let res = folder.apply(&env, entity.node, pred, &[CtValue::Type(t)]);
                (res, folder.problems.is_empty())
            };
            match applied {
                Ok(v @ CtValue::Bool(true)) => {
                    self.caches.memo.insert(memo_key, v);
                }
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => {
                    if !self.has_fact(pred, t)? {
                        sure = false;
                    }
                }
                Ok(v) => {
                    if clean {
                        self.caches.memo.insert(memo_key, v);
                    }
                    return Ok(None);
                }
                Err(_) => return Ok(None),
            }
        }

        // Check trait/predicate bounds on nested `some Trait` binders inside `some fn(...)` parameters.
        for &(binder_idx, pred, ref bound_args) in &h.nested_bounds {
            let Some(t) = binders.get(binder_idx as usize).copied().flatten() else {
                return Ok(None);
            };
            if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                match self.satisfies_args(pred, t, bound_args)? {
                    Some(true) => {}
                    Some(false) => return Ok(None),
                    None => {
                        if !self.has_fact(pred, t)? {
                            sure = false;
                        }
                    }
                }
                continue;
            }
            let memo_key = (pred, smallvec::smallvec![CtValue::Type(t)]);
            if let Some(cached) = self.caches.memo.get(&memo_key) {
                if matches!(cached, CtValue::Bool(true)) {
                    continue;
                }
                return Ok(None);
            }
            let (applied, clean) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let res = folder.apply(&env, entity.node, pred, &[CtValue::Type(t)]);
                (res, folder.problems.is_empty())
            };
            match applied {
                Ok(CtValue::Bool(true)) => {
                    if clean {
                        self.caches.memo.insert(memo_key, CtValue::Bool(true));
                    }
                }
                Ok(CtValue::Bool(false)) => {
                    if clean {
                        self.caches.memo.insert(memo_key, CtValue::Bool(false));
                    }
                    return Ok(None);
                }
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => {
                    if !self.has_fact(pred, t)? {
                        sure = false;
                    }
                }
                Ok(v) => {
                    if clean {
                        self.caches.memo.insert(memo_key, v);
                    }
                    return Ok(None);
                }
                Err(_) => return Ok(None),
            }
        }

        let mut folder = Folder::new(self.s, self.stages);
        folder.generic = true;
        folder.call_site_file = Some(self.instance_call_site().unwrap_or(self.walk.file));
        let subst_all = |c: &Self, ty: TypeId| -> TypeId {
            let t = crate::types::subst::subst_const(c.s, ty, f, const_binders);
            match inst_idx {
                Some(idx) => {
                    let (_, ext, ref a) = c.instances[idx];
                    c.subst(t, ext, a)
                }
                None => t,
            }
        };

        let mut params = SmallVec::<[TypeId; 4]>::new();
        let mut resolved_elem = self.s.types.error();
        let mut resolved_container = self.s.types.error();
        let mut is_slice = false;

        for (i, p) in h.params.iter().enumerate() {
            if i == v_idx {
                let elem_ty = match self.solve(&mut folder, &env, f, variadic.elem(), binders, const_binders, &mut sure)? {
                    Some(t) => subst_all(self, t),
                    None => return Ok(None),
                };
                if let Some(b) = p.binder {
                    env.bind(b, CtValue::Type(elem_ty));
                }
                let container_ty = match variadic {
                    Variadic::Slice { .. } => {
                        is_slice = true;
                        slice_type(self.s, elem_ty)
                    }
                    Variadic::Fixed { count: Some(n), .. } => {
                        fixed_array_type(self.s, elem_ty, CtValue::Int(i128::from(n)))
                    }
                    Variadic::Fixed { count: None, count_node, .. } => match folder.fold(&env, count_node) {
                        Ok(CtValue::Int(n)) if n >= 0 => {
                            if static_count != Some(n as u64) {
                                return Ok(None);
                            }
                            fixed_array_type(self.s, elem_ty, CtValue::Int(n))
                        }
                        Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(Stop::Generic) => {
                            sure = false;
                            fixed_array_type(self.s, elem_ty, CtValue::Int(i128::from(static_count.unwrap_or(0))))
                        }
                        _ => return Ok(None),
                    },
                    Variadic::Inferred { count_name, .. } => {
                        let n = static_count.unwrap_or(0);
                        if let Some(count_name) = count_name {
                            env.bind(count_name, CtValue::Int(i128::from(n)));
                        }
                        fixed_array_type(self.s, elem_ty, CtValue::Int(i128::from(n)))
                    }
                };
                env.bind(p.name, CtValue::Typed(container_ty));
                resolved_elem = elem_ty;
                resolved_container = container_ty;
                params.push(container_ty);
            } else {
                let ty = match self.solve(&mut folder, &env, f, p.ty, binders, const_binders, &mut sure)? {
                    Some(t) => subst_all(self, t),
                    None => return Ok(None),
                };
                if matches!(p.kind, ParamKind::Const | ParamKind::Bake) && ty == self.s.types.type_type() {
                    let given = binders.get(i).copied().flatten().unwrap_or(self.s.types.deferred());
                    env.bind(p.name, CtValue::Type(given));
                } else {
                    env.bind(p.name, CtValue::Typed(ty));
                }
                if let Some(b) = p.binder {
                    env.bind(b, CtValue::Type(ty));
                }
                params.push(ty);
            }
        }

        if let Some((_, super::side::ModeSource::Const(acc))) = mode_access
            && let Some(&mname) = h.mode_binders.first()
            && mname != self.s.common.wildcard
            && let Some(val) = crate::types::header::access_ct_value(self.s, acc)
        {
            if let Some(ae) = self.s.well_known.access_ty {
                let aty = self.s.types.intern(Type::Nominal { entity: ae, args: Box::new([]) });
                env.bind_typed(mname, val, aty);
            } else {
                env.bind(mname, val);
            }
        }
        for &w in &h.where_ {
            match self.where_holds(&mut folder, &env, w, Some(&h.params))? {
                Ok(true) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => sure = false,
                _ => return Ok(None),
            }
        }

        let result = match h.result {
            Some(r) => {
                let r = crate::types::subst::subst_const(self.s, r, f, const_binders);
                match self.solve(&mut folder, &env, f, r, binders, const_binders, &mut sure)? {
                    Some(t) => subst_all(self, t),
                    None => return Ok(None),
                }
            }
            None => self.unit(),
        };

        // Check every argument actually fits its solved type (including implicit `View` coercions).
        let arg_fits = |c: &Self, v: Val, ty: TypeId, mode: crate::types::header::Mode| {
            if ignore_int_range {
                c.fits_ignoring_int_range(v, ty)
            } else {
                c.fits_for_mode(v, ty, mode)
            }
        };
        for (i, &(_, v)) in pre.iter().enumerate() {
            if h.params[i].value_match.is_none() && !arg_fits(self, v, params[i], h.params[i].mode) {
                return Ok(None);
            }
        }
        let v_mode = h.params[v_idx].mode;
        for item in pack_items {
            let ok = match item {
                PackItem::Elem(v) => arg_fits(self, *v, resolved_elem, v_mode),
                PackItem::FixedSpread { elem_ty } | PackItem::SliceSpread { elem_ty } => {
                    *elem_ty == resolved_elem || self.is_open(*elem_ty) || self.is_open(resolved_elem)
                }
                PackItem::SoftArraySpread { elems } => {
                    elems.iter().all(|&(_, v)| arg_fits(self, v, resolved_elem, v_mode))
                }
            };
            if !ok {
                return Ok(None);
            }
        }
        for (off, &(_, v)) in post.iter().enumerate() {
            let i = v_idx + 1 + off;
            if h.params[i].value_match.is_none() && !arg_fits(self, v, params[i], h.params[i].mode) {
                return Ok(None);
            }
        }

        if !folder.problems.is_empty() {
            self.walk.foreign.append(&mut folder.problems);
        }
        Ok(Some(Fit {
            params,
            result,
            sure,
            used_unsigned_fallback: false,
            variadic: Some(VariadicCall {
                elem_ty: resolved_elem,
                container_ty: resolved_container,
                is_slice,
            }),
            mode_access,
            caller_call: None,
        }))
    }

    fn has_deferrable_return_param_arranged(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &FnHeader,
        arranged: &Arranged<'_>,
    ) -> Result<bool, Visit> {
        match arranged {
            Arranged::Borrowed(s) => self.has_deferrable_return_param(call, f, h, s),
            Arranged::Owned(v) => self.has_deferrable_return_param(call, f, h, v.as_slice()),
            Arranged::Variadic { v_idx, named_pack, pre, pack, post } => {
                let Some(res) = h.result else { return Ok(false) };
                let Some(variadic) = h.params[*v_idx].variadic else { return Ok(false) };
                let Some((pack_items, static_count)) = self.scan_pack_items(pack, variadic, *named_pack)? else {
                    return Ok(false);
                };
                match variadic {
                    Variadic::Fixed { count: Some(n), .. } if static_count != Some(n) => return Ok(false),
                    Variadic::Inferred { .. } | Variadic::Fixed { count: None, .. } if static_count.is_none() => {
                        return Ok(false);
                    }
                    _ => {}
                }
                let is_dep = matches!(self.s.types.get(res), Type::Dependent { .. });
                if !is_dep && !self.holds_param_of(res, f) {
                    return Ok(false);
                }
                let mut res_params = SmallVec::<[u16; 4]>::new();
                if is_dep {
                    for p in &h.params {
                        self.collect_param_indices(p.ty, f, &mut res_params);
                        if let Some(sf) = p.some_fn {
                            self.collect_param_indices(sf, f, &mut res_params);
                        }
                    }
                } else {
                    self.collect_param_indices(res, f, &mut res_params);
                }
                if res_params.is_empty() {
                    return Ok(false);
                }
                let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
                for (i, &(_, v)) in pre.iter().enumerate() {
                    if let Val::Typed(t) = v {
                        let _ = self.bind_structural(h.params[i].ty, t, f, &mut binders);
                    }
                }
                for item in &pack_items {
                    let typed = match item {
                        PackItem::Elem(Val::Typed(t)) => Some(*t),
                        PackItem::FixedSpread { elem_ty } | PackItem::SliceSpread { elem_ty } => Some(*elem_ty),
                        _ => None,
                    };
                    if let Some(t) = typed {
                        let _ = self.bind_structural(variadic.elem(), t, f, &mut binders);
                    }
                }
                for (off, &(_, v)) in post.iter().enumerate() {
                    if let Val::Typed(t) = v {
                        let _ = self.bind_structural(h.params[*v_idx + 1 + off].ty, t, f, &mut binders);
                    }
                }
                Ok(res_params.iter().any(|&idx| binders.get(idx as usize).copied().flatten().is_none()))
            }
        }
    }

    /// A signature's type for one call: a binder's value, a dependent type folded, a type holding binders with them
    /// put in (`Tag(T)`), or itself. What a binder of the calling body decides is `Deferred` (and `sure` is cleared).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        folder: &mut Folder<'_>,
        env: &Env,
        f: EntityId,
        ty: TypeId,
        binders: &[Option<TypeId>],
        const_binders: &[(u16, CtValue)],
        sure: &mut bool,
    ) -> Result<Option<TypeId>, Visit> {
        match *self.s.types.get(ty) {
            Type::Param { owner, index } if owner == f => Ok(binders.get(index as usize).copied().flatten()),
            Type::Dependent { node, .. } => match folder.ty(env, node) {
                Ok(t) => Ok(Some(t)),
                Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
                Err(Stop::Generic) => {
                    *sure = false;
                    Ok(Some(self.s.types.deferred()))
                }
                Err(_) => Ok(None),
            },
            _ if self.holds_param_of(ty, f) => {
                let args: SmallVec<[CtValue; 4]> = (0..binders.len())
                    .map(|i| match binders[i] {
                        Some(t) => CtValue::Type(t),
                        None => CtValue::Type(self.s.types.intern(Type::Param { owner: f, index: i as u16 })),
                    })
                    .collect();
                let mut sub = self.subst(ty, f, &args);
                if !const_binders.is_empty() {
                    sub = crate::types::subst::subst_const(self.s, sub, f, const_binders);
                }
                if self.holds_param_of(sub, f) {
                    return Ok(None);
                }
                Ok(Some(sub))
            }
            _ => Ok(Some(ty)),
        }
    }

    /// Resolves a parameter's pattern type with extension binders and any already-known `binders`
    /// applied — including re-folding `Type::Dependent` patterns such as `f: fn(T.Elem) -> $U` or
    /// `f: fn(Acc, T.Elem) -> Acc` while keeping unbound nested `$U` binders as `Type::Param`.
    fn resolve_dep_param_ty(
        &mut self,
        f: EntityId,
        h: &FnHeader,
        inst_idx: Option<usize>,
        raw_ty: TypeId,
        binders: &[Option<TypeId>],
    ) -> Result<TypeId, Visit> {
        let p_ty = match inst_idx {
            Some(idx) => {
                let (_, ext, ref ext_args) = self.instances[idx];
                self.subst(raw_ty, ext, ext_args)
            }
            None => raw_ty,
        };
        let Type::Dependent { node, .. } = *self.s.types.get(p_ty) else {
            return Ok(p_ty);
        };
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            if let Header::Extension { target, binders: eb, .. } = self.header(ext)? {
                let target_ty = crate::types::traits::concrete_ext_target(self.s, self.stages, ext, *target, eb, ext_args)
                    .unwrap_or_else(|| self.subst(*target, ext, ext_args));
                env.bind(self.s.common.self_type, CtValue::Type(target_ty));
                for (i, &b) in eb.iter().enumerate() {
                    if let Some(v) = ext_args.get(i) {
                        env.bind(b, v.clone());
                    }
                }
            }
        }
        for (i, p) in h.params.iter().enumerate() {
            if let Some(Some(t)) = binders.get(i) {
                if p.kind != ParamKind::Run {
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
        let mut folder = Folder::new(self.s, self.stages);
        folder.generic = true;
        folder.call_site_file = Some(self.instance_call_site().unwrap_or(self.walk.file));
        match folder.ty(&env, node) {
            Ok(t) => Ok(t),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(p_ty),
        }
    }

    /// Left-to-right closure parameter seeding for generic calls whose non-closure arguments (or extension receiver)
    /// determine concrete parameter types for a soft `Val::Closure` argument whose return type binds an output generic.
    fn try_seed_closures(
        &mut self,
        n: NodeId,
        candidates: &[EntityId],
        vals: &[(NodeId, Val)],
        has_named: bool,
    ) -> Result<bool, Visit> {
        type SeedList = SmallVec<[(NodeId, SmallVec<[TypeId; 4]>, crate::types::ty::FnModes, bool); 2]>;
        let mut agreed: Option<SeedList> = None;
        let type_ty = self.s.types.type_type();
        for &f in candidates {
            let Some((arranged, h)) = self.arrange(f, n, vals, has_named)? else { continue };
            let args = arranged.as_slice();
            if h.params.len() != args.len() {
                continue;
            }
            let inst_idx = if self.instances.is_empty() {
                None
            } else {
                self.instances.iter().position(|(m, ..)| *m == f)
            };
            let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
            let mut literal_only: SmallVec<[(usize, u8, u32); 2]> = SmallVec::new();
            // Bind `$U: type`, structural `Val::Typed`, plain `Val::Typed`, and literal-only fallback
            for (i, (p, &(node, _))) in h.params.iter().zip(args).enumerate() {
                if p.kind != ParamKind::Run && p.ty == type_ty {
                    if self.tree.kind(node) == K::Hole || node == n {
                        continue;
                    }
                    if let Some(t) = self.fold_type_quiet(node)? {
                        binders[i] = Some(t);
                    }
                }
            }
            for (p, &(_, v)) in h.params.iter().zip(args) {
                let p_ty = match inst_idx {
                    Some(idx) => {
                        let (_, ext, ref ext_args) = self.instances[idx];
                        self.subst(p.ty, ext, ext_args)
                    }
                    None => p.ty,
                };
                if !matches!(self.s.types.get(p_ty), Type::Param { .. })
                    && self.holds_param_of(p_ty, f)
                    && let Val::Typed(t) = v
                {
                    if !self.bind_structural(p_ty, t, f, &mut binders) {
                    return Ok(false);
                }
                }
            }
            for (p, &(_, v)) in h.params.iter().zip(args) {
                if p.kind != ParamKind::Run {
                    continue;
                }
                let Type::Param { owner, index } = *self.s.types.get(p.ty) else { continue };
                let idx = index as usize;
                if owner != f || idx >= binders.len() {
                    continue;
                }
                match v {
                    Val::Typed(t) => binders[idx] = Some(t),
                    Val::Int(_) | Val::BigInt(_) if binders[idx].is_none() => {
                        let bits = self.int_val_bits(v, true).unwrap_or(1);
                        literal_only.push((idx, 0u8, bits));
                    }
                    Val::Real(_) if binders[idx].is_none() => literal_only.push((idx, 1u8, 1)),
                    Val::Char(_) if binders[idx].is_none() => literal_only.push((idx, 2u8, 1)),
                    Val::DeferredCall(c) if binders[idx].is_none() => {
                        literal_only.push((idx, u8::from(self.deferred_call_has_real(c)), 1))
                    }
                    _ => {}
                }
            }
            for (idx, kind, bits) in literal_only {
                if binders[idx].is_none() {
                    let def = match kind {
                        1 => self.default_type(DefaultType::Float)?,
                        2 => self.default_type(DefaultType::Char)?,
                        _ => self.default_int_type(bits, true)?,
                    };
                    binders[idx] = Some(def);
                }
            }
            let ct_args: SmallVec<[CtValue; 4]> = (0..binders.len())
                .map(|i| match binders[i] {
                    Some(t) => CtValue::Type(t),
                    None => CtValue::Type(self.s.types.intern(Type::Param { owner: f, index: i as u16 })),
                })
                .collect();
            let mut seeds: SeedList = SmallVec::new();
            for (p, &(_, v)) in h.params.iter().zip(args) {
                let (c, is_block) = match v {
                    Val::Closure(c) => (c, false),
                    Val::Block(b) => (b, true),
                    _ => continue,
                };
                if self.side.state(c) != NodeState::Soft {
                    continue;
                }
                let p_ty = self.resolve_dep_param_ty(f, h, inst_idx, p.some_fn.unwrap_or(p.ty), &binders)?;
                let sub = self.subst(p_ty, f, &ct_args);
                let (fn_params, modes) = match self.s.types.get(sub) {
                    Type::Fn { params, modes, .. } | Type::SomeFn { params, modes, .. } => (params, *modes),
                    _ => continue,
                };
                let once = matches!(self.s.types.get(sub), Type::Fn { once: true, .. });
                let arity_ok = if is_block {
                    fn_params.is_empty()
                } else {
                    self.closure_arity_fits(c, fn_params.len())
                };
                if !arity_ok {
                    continue;
                }
                if fn_params.iter().all(|&pt| !self.holds_param_of(pt, f) && !self.is_open(pt)) {
                    seeds.push((c, fn_params.iter().copied().collect(), modes, once));
                }
            }
            if seeds.is_empty() {
                continue;
            }
            match &mut agreed {
                None => agreed = Some(seeds),
                // (a closure that need not be called once fits where one that need be is wanted)
                Some(prev) if prev.len() == seeds.len() && prev.iter().zip(&seeds).all(|(a, b)| (a.0, &a.1, a.2) == (b.0, &b.1, b.2)) => {
                    prev.iter_mut().zip(&seeds).for_each(|(a, b)| a.3 &= b.3);
                }
                Some(_) => return Ok(false),
            }
        }
        let Some(seeds) = agreed else { return Ok(false) };
        for (c, params, modes, once) in seeds {
            // (how it takes them, and whether it is called once, come with the types)
            let inner = self.unwrap_closure(c);
            if !modes.is_plain() {
                self.walk.closure_modes.insert(inner, modes);
            }
            if once {
                self.walk.closure_once.insert(inner);
            }
            self.seed_closure_params(c, &params)?;
        }
        Ok(true)
    }

    /// Unwraps `NamedArg` / `Paren` / `WithMode` around a call argument to find an underlying closure literal node.
    fn unwrap_arg_for_some_fn(&self, mut n: NodeId) -> NodeId {
        let t = self.tree;
        if t.kind(n) == K::NamedArg {
            n = t.child(n, 1);
        }
        loop {
            match t.kind(n) {
                K::Paren | K::WithMode => n = t.child(n, 0),
                _ => return n,
            }
        }
    }

    /// Builds the `args` vector identifying the current function's generic instantiation for `Type::SomeFn`.
    fn current_fn_some_fn_args(&self) -> Box<[CtValue]> {
        if let Some(of) = &self.instance {
            let max_const = of.const_binders.iter().map(|&(idx, _)| idx as usize + 1).max().unwrap_or(0);
            let len = of.binders.len().max(max_const);
            if len == 0 {
                return Box::new([]);
            }
            let empty_tuple = CtValue::Tuple(std::sync::Arc::from([]));
            let mut out = vec![empty_tuple; len];
            for (i, b) in of.binders.iter().enumerate() {
                if let Some(t) = b {
                    out[i] = CtValue::Type(*t);
                }
            }
            for &(idx, ref val) in of.const_binders.iter() {
                out[idx as usize] = val.clone();
            }
            return out.into_boxed_slice();
        }
        let any_generic = !self.header.nested_binders.is_empty()
            || self.header.params.iter().any(|p| {
                p.binder.is_some()
                    || p.bound.is_some()
                    || p.some_fn.is_some()
                    || matches!(p.kind, ParamKind::Const | ParamKind::Bake)
            });
        if !any_generic {
            return Box::new([]);
        }
        let empty_tuple = CtValue::Tuple(std::sync::Arc::from([]));
        let mut out: Vec<CtValue> = self
            .header
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if p.binder.is_some()
                    || p.bound.is_some()
                    || p.some_fn.is_some()
                    || matches!(self.s.types.get(p.ty), Type::Type)
                {
                    CtValue::Type(self.s.types.intern(Type::Param { owner: self.me, index: i as u16 }))
                } else if matches!(p.kind, ParamKind::Const | ParamKind::Bake) {
                    CtValue::Param { owner: self.me, index: i as u16 }
                } else {
                    empty_tuple.clone()
                }
            })
            .collect();
        if !self.header.nested_binders.is_empty() {
            let base = crate::types::header::NESTED_BINDERS as usize;
            let needed = base + self.header.nested_binders.len();
            if out.len() < needed {
                out.resize(needed, empty_tuple);
            }
            for k in 0..self.header.nested_binders.len() {
                let idx = crate::types::header::NESTED_BINDERS + k as u16;
                out[base + k] = CtValue::Type(self.s.types.intern(Type::Param { owner: self.me, index: idx }));
            }
        }
        out.into_boxed_slice()
    }

    /// True if `h.result` mentions at least one `Type::Param` of `f` that does NOT appear in any parameter of `h`
    /// (e.g. `makeNone :: fn() -> Option($T)`, `zero :: fn() -> $T where Integer(T)`).
    fn has_return_only_param(&self, f: EntityId, h: &FnHeader) -> bool {
        let Some(res) = h.result else { return false };
        if !self.holds_param_of(res, f) {
            return false;
        }
        let mut in_params = SmallVec::<[u16; 4]>::new();
        for p in &h.params {
            self.collect_param_indices(p.ty, f, &mut in_params);
            if let Some(sf) = p.some_fn {
                self.collect_param_indices(sf, f, &mut in_params);
            }
        }
        let mut in_res = SmallVec::<[u16; 4]>::new();
        self.collect_param_indices(res, f, &mut in_res);
        in_res.iter().any(|idx| !in_params.contains(idx))
    }

    /// True if `h.result` depends on at least one `Type::Param` of `f` (directly via `Type::Param` or via a
    /// `Type::Dependent` return type like `-> Base(a.Type)` / `-> a.Type`) that is NOT bound by any concrete
    /// (`Val::Typed` or `$U: type`) argument in `args`. Unifies return-only generics (`makeNone()`), generic functions
    /// with untyped literals (`add(1, 2)`, `wrap(42)`), and all operators (`1 + 2`, `2 ** 3`, `1..10`).
    fn has_deferrable_return_param(
        &mut self,
        call: NodeId,
        f: EntityId,
        h: &FnHeader,
        args: &[(NodeId, Val)],
    ) -> Result<bool, Visit> {
        let Some(res) = h.result else { return Ok(false) };
        let is_dep = matches!(self.s.types.get(res), Type::Dependent { .. });
        if !is_dep && !self.holds_param_of(res, f) {
            return Ok(false);
        }
        let mut res_params = SmallVec::<[u16; 4]>::new();
        if is_dep {
            for p in &h.params {
                self.collect_param_indices(p.ty, f, &mut res_params);
                if let Some(sf) = p.some_fn {
                    self.collect_param_indices(sf, f, &mut res_params);
                }
            }
        } else {
            self.collect_param_indices(res, f, &mut res_params);
        }
        if res_params.is_empty() {
            return Ok(false);
        }
        let inst_idx = if self.instances.is_empty() {
            None
        } else {
            self.instances.iter().position(|(m, ..)| *m == f)
        };
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
        let type_ty = self.s.types.type_type();
        for (i, (p, &(node, v))) in h.params.iter().zip(args).enumerate() {
            if let Some(ref vm) = p.value_match {
                if !self.matches_param_value(node, v, vm)? {
                    return Ok(false);
                }
                continue;
            }
            if p.kind != ParamKind::Run && p.ty == type_ty {
                if self.tree.kind(node) == K::Hole || node == call {
                    continue;
                }
                match self.fold_type_quiet(node)? {
                    Some(t) => binders[i] = Some(t),
                    None => return Ok(false),
                }
                continue;
            }
            if let Val::Typed(t) = v {
                let p_ty = match inst_idx {
                    Some(idx) => {
                        let (_, ext, ref ext_args) = self.instances[idx];
                        self.subst(p.ty, ext, ext_args)
                    }
                    None => p.ty,
                };
                if !self.bind_structural(p_ty, t, f, &mut binders) {
                    return Ok(false);
                }
            }
        }
        Ok(res_params.iter().any(|&idx| binders.get(idx as usize).copied().flatten().is_none()))
    }

    fn collect_param_indices(&self, ty: TypeId, owner: EntityId, out: &mut SmallVec<[u16; 4]>) {
        if !self.holds_param_of(ty, owner) {
            return;
        }
        match self.s.types.get(ty) {
            Type::Param { owner: o, index } if *o == owner => {
                if !out.contains(index) {
                    out.push(*index);
                }
            }
            Type::Nominal { args, .. } => {
                for a in args.iter() {
                    if let CtValue::Type(t) = a {
                        self.collect_param_indices(*t, owner, out);
                    }
                }
            }
            Type::Ptr { pointee } => self.collect_param_indices(*pointee, owner, out),
            Type::MemRef { elem, .. } => self.collect_param_indices(*elem, owner, out),
            Type::Array { elem, .. } => self.collect_param_indices(*elem, owner, out),
            Type::Tuple { elems, .. } => {
                for &e in elems.iter() {
                    self.collect_param_indices(e, owner, out);
                }
            }
            Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
                for &p in params.iter() {
                    self.collect_param_indices(p, owner, out);
                }
                self.collect_param_indices(*result, owner, out);
            }
            _ => {}
        }
    }

    /// True if a deferred generic call (or any nested deferred call in its arguments) contains a float literal.
    fn deferred_call_has_real(&self, call: NodeId) -> bool {
        let Some(pending) = self.walk.deferred_calls.get(&call) else { return false };
        pending.args.iter().any(|&(_, v)| match v {
            Val::Real(_) => true,
            Val::DeferredCall(inner) => self.deferred_call_has_real(inner),
            _ => false,
        })
    }

    /// Marks `call` and any enclosing `K::Paren` wrappers from `at` down to `call` as `Done(ty)`.
    fn mark_call_done(&mut self, at: NodeId, call: NodeId, ty: TypeId) {
        self.side.set(call, NodeState::Done, Some(ty));
        let mut cur = at;
        while cur != call && self.tree.kind(cur) == K::Paren {
            self.side.set(cur, NodeState::Done, Some(ty));
            cur = self.tree.child(cur, 0);
        }
    }

    /// Fast candidate check for `Val::DeferredCall`: can `call` possibly produce `ty` with its current arguments?
    pub(super) fn deferred_call_fits(&self, call: NodeId, ty: TypeId) -> bool {
        self.deferred_call_fits_inner(call, ty, false)
    }

    /// Like `deferred_call_fits`, ignoring integer literal range bounds (for cache soundness and range-error reporting).
    pub(super) fn deferred_call_fits_ignoring_range(&self, call: NodeId, ty: TypeId) -> bool {
        self.deferred_call_fits_inner(call, ty, true)
    }

    fn deferred_call_fits_inner(&self, call: NodeId, ty: TypeId, ignore_int_range: bool) -> bool {
        let Some(pending) = self.walk.deferred_calls.get(&call) else { return false };
        if self.is_open(ty) {
            return true;
        }
        let arg_fits = |v: Val, pty: TypeId| {
            if ignore_int_range { self.fits_ignoring_int_range(v, pty) } else { self.fits(v, pty) }
        };
        let has_named = pending.args.iter().any(|&(a, _)| self.tree.kind(a) == K::NamedArg);
        for (f, ext_info) in &pending.candidates {
            let f = *f;
            let Some(Header::Function(h)) = self.s.entities.header(f) else { continue };
            let Some(res) = h.result else { continue };
            if !has_named && !h.has_variadic() && pending.args.len() > h.params.len() {
                continue;
            }
            let ext_subst: Option<(EntityId, SmallVec<[CtValue; 2]>)> = match ext_info {
                Some(super::DeferredExt::Unbound { ext, target, nb }) => {
                    let mut ext_binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, *nb);
                    crate::types::subst::unify(self.s, res, ty, *ext, &mut ext_binds);
                    if ext_binds.iter().any(Option::is_none) {
                        crate::types::subst::unify(self.s, *target, ty, *ext, &mut ext_binds);
                    }
                    if ext_binds.iter().any(Option::is_none) {
                        for (p, &(_, v)) in h.params.iter().zip(pending.args.iter()) {
                            if let Val::Typed(at) = v {
                                crate::types::subst::unify(self.s, p.ty, at, *ext, &mut ext_binds);
                            }
                        }
                    }
                    let Some(ext_args) = ext_binds.into_iter().collect::<Option<SmallVec<[CtValue; 2]>>>() else {
                        continue;
                    };
                    Some((*ext, ext_args))
                }
                Some(super::DeferredExt::Bound { ext, args }) => Some((*ext, args.clone())),
                None => None,
            };
            let sub_res = match &ext_subst {
                Some((ext, ext_args)) => self.subst(res, *ext, ext_args),
                None => res,
            };
            // Dependent return type (`-> Base(a.Type)`, `-> a.Type`, `-> Range(a.Type)`):
            // check whether `ty` (or one of its nominal type arguments) fits every argument of `pending`.
            if let Type::Dependent { owner: dep_owner, node: dep_node } = *self.s.types.get(sub_res) {
                let mut cand_tys = SmallVec::<[TypeId; 4]>::new();
                cand_tys.push(ty);
                // `ty`'s own arguments are candidates only when the result is written as `ty`'s constructor applied
                // (`-> Range(a.Type)` against `Range(usize)`): `-> Base(a.Type)` gives no `Range(usize)` for `1 + 1`
                // the type whose constructor the result is written as (`Range` of `Range(a.Type)`)
                let ctor = {
                    let file = self.s.entities.get(dep_owner).file;
                    let tree = self.s.sources.tree(file);
                    let callee = (tree.kind(dep_node) == K::Call).then(|| tree.child(dep_node, 0));
                    callee.filter(|&c| tree.kind(c) == K::Name).and_then(|c| tree.token(c)).and_then(|at| {
                        let id = self.s.sources.lexed(file).get_identifier(at);
                        match crate::names::scope::lookup(&self.s.sources, &self.s.entities, file, id) {
                            crate::names::scope::Lookup::Found(ids) if ids.len() == 1 => Some(ids[0]),
                            _ => None,
                        }
                    })
                };
                let same_ctor = matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if ctor == Some(*entity));
                // a struct's constructor gives that struct and nothing else: `1..4` is no `usize`
                if !same_ctor && ctor.is_some_and(|e| matches!(self.s.entities.get(e).kind, crate::units::entity::EntityKind::Struct)) {
                    continue;
                }
                if same_ctor && let Type::Nominal { args: ty_args, .. } = self.s.types.get(ty) {
                    for a in ty_args.iter() {
                        if let CtValue::Type(t) = a
                            && !cand_tys.contains(t)
                        {
                            cand_tys.push(*t);
                        }
                    }
                }
                let ok = cand_tys.iter().any(|&ct| {
                    pending.args.iter().zip(&h.params).all(|(&(_, v), p)| {
                        let pty = match &ext_subst {
                            Some((ext, ext_args)) => self.subst(p.ty, *ext, ext_args),
                            None => p.ty,
                        };
                        if p.bound.is_some()
                            || matches!(self.s.types.get(pty), Type::Param { .. } | Type::Dependent { .. })
                        {
                            arg_fits(v, ct)
                        } else {
                            arg_fits(v, pty)
                        }
                    })
                });
                if ok {
                    return true;
                }
                continue;
            }
            let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
            if self.holds_param_of(sub_res, f) {
                if !self.bind_structural(sub_res, ty, f, &mut binders) {
                    continue;
                }
            } else if sub_res != ty {
                continue;
            }
            if !has_named {
                for (&(_, v), p) in pending.args.iter().zip(&h.params) {
                    if let Val::Typed(t) = v {
                        let pty = match &ext_subst {
                            Some((ext, ext_args)) => self.subst(p.ty, *ext, ext_args),
                            None => p.ty,
                        };
                        let _ = self.bind_structural(pty, t, f, &mut binders);
                    }
                }
                let ct_args: SmallVec<[CtValue; 4]> = (0..binders.len())
                    .map(|i| match binders[i] {
                        Some(t) => CtValue::Type(t),
                        None => CtValue::Type(self.s.types.intern(Type::Param { owner: f, index: i as u16 })),
                    })
                    .collect();
                let all_fit = pending.args.iter().zip(&h.params).all(|(&(_, v), p)| {
                    let pty = match &ext_subst {
                        Some((ext, ext_args)) => self.subst(p.ty, *ext, ext_args),
                        None => p.ty,
                    };
                    let pty = self.subst(pty, f, &ct_args);
                    self.holds_param_of(pty, f) || arg_fits(v, pty)
                });
                if !all_fit {
                    continue;
                }
            }
            return true;
        }
        false
    }

    /// Tries all candidates of `pending` against `expected` (optionally ignoring integer literal range bounds).
    fn match_deferred_candidates(
        &mut self,
        call: NodeId,
        pending: &super::DeferredCall,
        expected: Option<TypeId>,
        ignore_int_range: bool,
    ) -> Result<SmallVec<[(EntityId, Fit, Arranged<'static>); 2]>, Visit> {
        let has_named = pending.args.iter().any(|&(a, _)| self.tree.kind(a) == K::NamedArg);
        let open = pending.args.iter().any(|&(_, v)| matches!(v, Val::Typed(t) if self.is_open(t)));
        let mut matched: SmallVec<[(EntityId, Fit, Arranged<'static>); 2]> = SmallVec::new();
        for (f, ext_info) in &pending.candidates {
            let f = *f;
            let Some((arranged, h)) = self.arrange(f, call, &pending.args, has_named)? else { continue };
            let saved_instances = self.instances.len();
            match ext_info {
                Some(super::DeferredExt::Unbound { ext, target, nb }) => {
                    let mut ext_binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, *nb);
                    if let Some(exp) = expected {
                        if let Some(res) = h.result {
                            crate::types::subst::unify(self.s, res, exp, *ext, &mut ext_binds);
                        }
                        if ext_binds.iter().any(Option::is_none) {
                            crate::types::subst::unify(self.s, *target, exp, *ext, &mut ext_binds);
                        }
                    }
                    for (p, &(_, v)) in h.params.iter().zip(arranged.as_slice()) {
                        if let Val::Typed(t) = v {
                            crate::types::subst::unify(self.s, p.ty, t, *ext, &mut ext_binds);
                        }
                    }
                    if expected.is_none() {
                        for (p, &(_, v)) in h.params.iter().zip(arranged.as_slice()) {
                            let def_ty = match v {
                                Val::Int(_) | Val::BigInt(_) => Some(self.default_int_for(v)?),
                                Val::Real(_) => Some(self.default_type(DefaultType::Float)?),
                                Val::Char(_) => Some(self.default_type(DefaultType::Char)?),
                                Val::DeferredCall(c) => Some(if self.deferred_call_has_real(c) {
                                    self.default_type(DefaultType::Float)?
                                } else {
                                    let mut max_s = 1;
                                    let mut max_u = Some(1);
                                    self.collect_int_bits(v, &mut max_s, &mut max_u);
                                    self.default_int_type(max_s, true)?
                                }),
                                _ => None,
                            };
                            if let Some(t) = def_ty {
                                crate::types::subst::unify(self.s, p.ty, t, *ext, &mut ext_binds);
                            }
                        }
                    }
                    let Some(ext_args) = ext_binds.into_iter().collect::<Option<SmallVec<[CtValue; 2]>>>() else {
                        continue;
                    };
                    self.instances.push((f, *ext, ext_args));
                }
                Some(super::DeferredExt::Bound { ext, args }) => {
                    self.instances.push((f, *ext, args.clone()));
                }
                None => {}
            }
            let res = self.try_arranged(call, f, h, &arranged, open, expected, true, ignore_int_range, None);
            self.instances.truncate(saved_instances);
            if let Some(fit) = res?
                && expected.is_none_or(|exp| fit.result == exp || exp == self.s.types.error())
            {
                matched.push((f, fit, arranged.into_owned()));
            }
        }
        if matched.len() > 1 && matched.iter().any(|(_, fit, _)| !fit.used_unsigned_fallback) {
            matched.retain(|(_, fit, _)| !fit.used_unsigned_fallback);
        }
        Ok(matched)
    }

    /// Resolves a deferred generic call or operator (`b: Box(i32) = Box.empty()`, `o: Option(i64) = makeNone()`,
    /// `x: i64 = 1 + 2 * 3`, `x: i64 = add(1, 2)`) using `expected`.
    pub(super) fn fit_deferred_call(&mut self, at: NodeId, call: NodeId, expected: TypeId) -> Result<(), Visit> {
        let Some(mut pending) = self.walk.deferred_calls.remove(&call) else {
            return Err(Visit::Error);
        };
        for (_, v) in &mut pending.args {
            if let Val::DeferredCall(c) = *v
                && self.side.state(c) == NodeState::Done
                && let Some(t) = self.side.ty(c)
            {
                *v = Val::Typed(t);
            }
        }
        let res = self.fit_deferred_call_inner(at, call, expected, &pending);
        if matches!(res, Err(Visit::Wait(_) | Visit::Blocked)) {
            self.walk.deferred_calls.insert(call, pending);
        }
        res
    }

    fn fit_deferred_call_inner(
        &mut self,
        at: NodeId,
        call: NodeId,
        expected: TypeId,
        pending: &super::DeferredCall,
    ) -> Result<(), Visit> {
        let mut matched = self.match_deferred_candidates(call, pending, Some(expected), false)?;
        match matched.len() {
            1 => {
                let (f, fit, arranged) = matched.pop().expect("one");
                self.apply_fit_args(call, f, pending.what, &arranged, &fit)?;
                self.mark_call_done(at, call, fit.result);
                Ok(())
            }
            0 => {
                // Check whether a unique candidate matches when ignoring integer literal ranges
                // (`x: u8 = 300 + 1`, `x: u8 = add(300, 1)`): if so, fit its args so the exact
                // `E271: 300 does not fit u8` diagnostic points directly at the offending literal!
                let mut range_matched = self.match_deferred_candidates(call, pending, Some(expected), true)?;
                if range_matched.len() == 1 {
                    let (f, fit, arranged) = range_matched.pop().expect("one");
                    self.side.resolve(call, Resolution::Entity(f));
                    let mut failed = false;
                    for (&(node, v), &ty) in arranged.as_slice().iter().zip(&fit.params) {
                        if !matches!(v, Val::Typed(t) if t == ty) {
                            match self.fit(node, v, ty) {
                                Ok(()) => {}
                                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                                Err(_) => failed = true,
                            }
                        }
                    }
                    if failed {
                        self.side.set(call, NodeState::Poison, None);
                        return Err(Visit::Error);
                    }
                    self.mark_call_done(at, call, fit.result);
                    return Ok(());
                }
                // Otherwise check if the expression has a unique default type (e.g. `1 + 2` -> `i32`,
                // `wrap(42)` -> `Box(i32)`) so `s: str = 1 + 2` reports `expected str, found i32`.
                let (found_ty, found_desc) = {
                    let defaults = self.match_deferred_candidates(call, pending, None, false)?;
                    if defaults.len() == 1 {
                        (Some(defaults[0].1.result), None)
                    } else {
                        let what_str = self.format_callee(pending.what);
                        (None, Some(format!("a call of {what_str}")))
                    }
                };
                self.side.set(call, NodeState::Poison, None);
                self.emit_mismatch(at, expected, found_ty, found_desc, None)
            }
            _ => {
                let what_str = self.format_callee(pending.what);
                self.side.set(call, NodeState::Poison, None);
                self.problem(at, Problem::Ambiguous(what_str))
            }
        }
    }

    /// Settles an unconstrained deferred generic call or operator at a statement boundary:
    /// - If arguments (with default int/float literals) determine a unique candidate (`1 + 2`, `add(1, 2)`,
    ///   `2 ** 3`, `Box.of(42)`), resolves cleanly.
    /// - If a return-only generic parameter remains unbound (`b := Box.empty()`, `o := makeNone()`), enforces the
    ///   **statement-boundary wall** (`E278: NeedsType`).
    /// - If all binders were reached by arguments but no overload fits (`1 + 1.5`), reports `NoOverload`.
    pub(super) fn settle_deferred_call(&mut self, at: NodeId, call: NodeId) -> Result<TypeId, Visit> {
        let Some(mut pending) = self.walk.deferred_calls.remove(&call) else {
            return Err(Visit::Error);
        };
        for (_, v) in &mut pending.args {
            if let Val::DeferredCall(c) = *v
                && self.side.state(c) == NodeState::Done
                && let Some(t) = self.side.ty(c)
            {
                *v = Val::Typed(t);
            }
        }
        let res = self.settle_deferred_call_inner(at, call, &pending);
        if matches!(res, Err(Visit::Wait(_) | Visit::Blocked)) {
            self.walk.deferred_calls.insert(call, pending);
        }
        res
    }

    fn settle_deferred_call_inner(
        &mut self,
        at: NodeId,
        call: NodeId,
        pending: &super::DeferredCall,
    ) -> Result<TypeId, Visit> {
        if !pending.args.is_empty() {
            let mut matched = self.match_deferred_candidates(call, pending, None, false)?;
            if matched.len() == 1 {
                let (f, fit, arranged) = matched.pop().expect("one");
                self.apply_fit_args(call, f, pending.what, &arranged, &fit)?;
                self.mark_call_done(at, call, fit.result);
                return Ok(fit.result);
            }
            if matched.len() > 1 {
                let what_str = self.format_callee(pending.what);
                self.side.set(call, NodeState::Poison, None);
                return self.problem(at, Problem::Ambiguous(what_str));
            }
        }
        // Distinguish "missing return type annotation" (return-only binder / unbound generic static extension)
        // from "no overload fits these arguments" (`1 + 1.5`, out-of-range default literal).
        let needs_return_type = pending.candidates.iter().any(|(f, ext_info)| {
            matches!(ext_info, Some(super::DeferredExt::Unbound { .. }))
                || matches!(self.s.entities.header(*f), Some(Header::Function(h)) if self.has_return_only_param(*f, h))
        });
        if needs_return_type {
            let what_str = self.format_callee(pending.what);
            let help = "give its type (`x: T = ...`), or pass explicit type arguments (`Type(Args).method(...)`)";
            self.side.set(call, NodeState::Poison, None);
            return self.problem(at, Problem::NeedsType(what_str).help(help));
        }
        let cand_ids: SmallVec<[EntityId; 4]> = pending.candidates.iter().map(|&(f, _)| f).collect();
        self.side.set(call, NodeState::Poison, None);
        self.report_no_overload(at, pending.what, &cand_ids, &pending.args)
    }
}
