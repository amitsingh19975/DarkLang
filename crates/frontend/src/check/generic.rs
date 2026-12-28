//! Generic bodies (frontend-syntax.md section 19): what a body's bounds say of its binders (`a: Integer`,
//! `where Integer(T)`), checked once; what they don't say is `Deferred`, known and checked per instance.

use dark_lang_common::lexer::token_buffer::TokenKind;
use smallvec::SmallVec;

use super::{Checker, Visit};
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::names::scope::Lookup;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Checker<'a> {
    /// Whether `t` holds something a generic body doesn't know yet: a binder, a dependent type, a deferred one. O(1).
    #[inline(always)]
    pub(super) fn is_open(&self, t: TypeId) -> bool {
        self.s.types.is_open(t)
    }

    /// Whether `t` is `expected` but for parts of `t` that a generic body doesn't know (deferred or dependent),
    /// inside pointers and the arguments of one declared type.
    pub(super) fn unknown_within(&self, t: TypeId, expected: TypeId) -> bool {
        if t == expected {
            return true;
        }
        if !self.is_open(t) {
            return false;
        }
        match (self.s.types.get(t), self.s.types.get(expected)) {
            (Type::Deferred | Type::Dependent { .. }, _) => true,
            (&Type::Ptr { pointee: a }, &Type::Ptr { pointee: b }) => self.unknown_within(a, b),
            (Type::Nominal { entity: a, args: given }, Type::Nominal { entity: b, args }) => {
                a == b
                    && given.len() == args.len()
                    && given.iter().zip(args.iter()).all(|(x, y)| match (x, y) {
                        (CtValue::Type(x), CtValue::Type(y)) => self.unknown_within(*x, *y),
                        _ => x == y,
                    })
            }
            _ => false,
        }
    }

    /// `pattern` (a candidate's parameter type with its binders in it, `Tag(T)`) against an argument's type, binding
    /// the binders of `owner` it holds. False when they differ where the pattern is concrete.
    pub(super) fn bind_structural(
        &self,
        pattern: TypeId,
        ty: TypeId,
        owner: EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
    ) -> bool {
        let mut consts: SmallVec<[(u16, CtValue); 4]> = SmallVec::new();
        self.bind_structural_with_consts(pattern, ty, owner, binders, &mut consts)
    }

    fn bind_ct_structural(
        &self,
        p: &CtValue,
        t: &CtValue,
        owner: EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
        const_binders: &mut SmallVec<[(u16, CtValue); 4]>,
    ) -> bool {
        let record_const = |index: u16, val: &CtValue, cb: &mut SmallVec<[(u16, CtValue); 4]>| -> bool {
            if let Some((_, existing)) = cb.iter().find(|&&(i, _)| i == index) {
                existing == val
            } else {
                cb.push((index, val.clone()));
                true
            }
        };
        match (p, t) {
            (CtValue::Param { owner: o, index }, act) if *o == owner => {
                record_const(*index, act, const_binders)
            }
            (CtValue::Type(pt), CtValue::Type(tt)) => {
                self.bind_structural_with_consts(*pt, *tt, owner, binders, const_binders)
            }
            (CtValue::Type(pt), act) => match self.s.types.get(*pt) {
                Type::Param { owner: o, index } if *o == owner => {
                    record_const(*index, act, const_binders)
                }
                _ => false,
            },
            (CtValue::Array(pa), CtValue::Array(ta)) if pa.len() == ta.len() => {
                pa.iter()
                    .zip(ta.iter())
                    .all(|(pe, te)| self.bind_ct_structural(pe, te, owner, binders, const_binders))
            }
            (CtValue::Tuple(pa), CtValue::Tuple(ta)) if pa.len() == ta.len() => {
                pa.iter()
                    .zip(ta.iter())
                    .all(|(pe, te)| self.bind_ct_structural(pe, te, owner, binders, const_binders))
            }
            _ => p == t,
        }
    }

    /// Like [`Self::bind_structural`], also binding compile-time value parameters (`$D`, `[$M, $N]`)
    /// found inside nominal/memref/array type arguments into `const_binders`.
    pub(super) fn bind_structural_with_consts(
        &self,
        pattern: TypeId,
        ty: TypeId,
        owner: EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
        const_binders: &mut SmallVec<[(u16, CtValue); 4]>,
    ) -> bool {
        if pattern == ty || ty == self.s.types.deferred() {
            return true;
        }
        let types = &self.s.types;
        match (types.get(pattern), types.get(ty)) {
            (Type::Param { owner: o, index }, _) if *o == owner => {
                let i = *index as usize;
                if binders.len() <= i {
                    binders.resize(i + 1, None);
                }
                match binders[i] {
                    Some(b) => b == ty,
                    None => {
                        binders[i] = Some(ty);
                        true
                    }
                }
            }
            (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: ta }) if a == b && pa.len() == ta.len() => {
                pa.iter()
                    .zip(ta.iter())
                    .all(|(p, t)| self.bind_ct_structural(p, t, owner, binders, const_binders))
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => {
                self.bind_structural_with_consts(*p, *t, owner, binders, const_binders)
            }
            (Type::MemRef { elem: p, dims: dp }, Type::MemRef { elem: t, dims: dt }) => {
                let dims_ok = match (dp, dt) {
                    (None, None) => true,
                    (Some(a), Some(b)) => self.bind_ct_structural(a, b, owner, binders, const_binders),
                    _ => false,
                };
                dims_ok && self.bind_structural_with_consts(*p, *t, owner, binders, const_binders)
            }
            (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) => {
                self.bind_ct_structural(a, b, owner, binders, const_binders)
                    && self.bind_structural_with_consts(*p, *t, owner, binders, const_binders)
            }
            (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: te, names: tn }) if pn == tn && pe.len() == te.len() => {
                pe.iter()
                    .zip(te.iter())
                    .all(|(&p, &t)| self.bind_structural_with_consts(p, t, owner, binders, const_binders))
            }
            (Type::Fn { params: pp, result: pr, modes: pm, thin: _, contextless: pc, once: po }, Type::Fn { params: tp, result: tr, modes: tm, thin: _, contextless: tc, once: to })
                if pm == tm && pc == tc && (*po || !*to) && pp.len() == tp.len() =>
            {
                pp.iter()
                    .zip(tp.iter())
                    .all(|(&p, &t)| self.bind_structural_with_consts(p, t, owner, binders, const_binders))
                    && self.bind_structural_with_consts(*pr, *tr, owner, binders, const_binders)
            }
            (Type::Fn { params: pp, result: pr, thin: false, contextless: false, .. }, Type::SomeFn { params: tp, result: tr, .. })
                if pp.len() == tp.len() =>
            {
                pp.iter()
                    .zip(tp.iter())
                    .all(|(&p, &t)| self.bind_structural_with_consts(p, t, owner, binders, const_binders))
                    && self.bind_structural_with_consts(*pr, *tr, owner, binders, const_binders)
            }
            // `KeyPath(Root, Value)` coerces to `FieldPath(Root)` in generic calls (`Omit(User, \.id)`)
            (
                Type::Nominal { entity: pe, args: pa },
                Type::Nominal { entity: te, args: ta },
            ) if Some(*pe) == self.s.well_known.field_path
                && Some(*te) == self.s.well_known.key_path
                && pa.len() == 1
                && ta.len() == 2 =>
            {
                if let (CtValue::Type(pr), CtValue::Type(tr)) = (&pa[0], &ta[0]) {
                    self.bind_structural_with_consts(*pr, *tr, owner, binders, const_binders)
                } else {
                    false
                }
            }
            // `KeyPath(Root, Value)` coerces to `fn(Root) -> Value` in generic calls (`map(users, kp)`)
            (Type::Fn { params: pp, result: pr, thin: false, contextless: false, .. }, Type::Nominal { entity, args })
                if pp.len() == 1 && Some(*entity) == self.s.well_known.key_path && args.len() == 2 =>
            {
                if let (CtValue::Type(r), CtValue::Type(v)) = (&args[0], &args[1]) {
                    self.bind_structural_with_consts(pp[0], *r, owner, binders, const_binders)
                        && self.bind_structural_with_consts(*pr, *v, owner, binders, const_binders)
                } else {
                    false
                }
            }
            _ => {
                // Generalized transitive `View(Target)` coercion in generic calls (up to `MAX_VIEW_STEPS` hops,
                // e.g. `sum :: fn(xs: []$T)` or `dot :: fn(xs: TensorView($T, [$N]))` called with `[3]i32` or `[..]i32`).
                if self.holds_param_of(pattern, owner) && !self.is_open(ty) {
                    let mut visited = SmallVec::<[TypeId; 8]>::new();
                    visited.push(ty);
                    let mut frontier = SmallVec::<[TypeId; 8]>::new();
                    frontier.push(ty);
                    for _ in 0..Self::MAX_VIEW_STEPS {
                        let mut next = SmallVec::<[TypeId; 8]>::new();
                        for cur_ty in frontier {
                            let direct: SmallVec<[TypeId; 4]> =
                                if let Some(views) = self.caches.view_coercions.get(&(self.walk.file, cur_ty, false)) {
                                    views.iter().map(|&(t, _, _)| t).collect()
                                } else {
                                    let mut folder = Folder::new(self.s, self.stages);
                                    match crate::types::traits::view_coercions_of(&mut folder, self.walk.file, cur_ty, false) {
                                        Ok(views) => views.into_iter().map(|(t, _, _)| t).collect(),
                                        Err(_) => continue,
                                    }
                                };
                            for target_ty in direct {
                                let mut trial = binders.clone();
                                let mut trial_c = const_binders.clone();
                                if self.bind_structural_with_consts(pattern, target_ty, owner, &mut trial, &mut trial_c) {
                                    *binders = trial;
                                    *const_binders = trial_c;
                                    return true;
                                }
                                if !visited.contains(&target_ty) {
                                    visited.push(target_ty);
                                    next.push(target_ty);
                                }
                            }
                        }
                        if next.is_empty() {
                            break;
                        }
                        frontier = next;
                    }
                }
                !self.holds_param_of(pattern, owner) && pattern == ty
            }
        }
    }

    /// A `where` clause at a call: a trait applied to a type (`Ord(T)`) is the structural check, the rest folds; `&&` of
    /// both. `Err(Generic)` when a binder of this body decides it.
    pub(super) fn where_holds(
        &mut self,
        folder: &mut Folder<'_>,
        env: &crate::comptime::fold::Env,
        w: NodeId,
        callee_params: Option<&[crate::types::header::Param]>,
    ) -> Result<Result<bool, Stop>, Visit> {
        let outer = std::mem::replace(&mut folder.in_where, true);
        let holds = self.where_part(folder, env, w, callee_params);
        folder.in_where = outer;
        holds
    }

    fn where_part(
        &mut self,
        folder: &mut Folder<'_>,
        env: &crate::comptime::fold::Env,
        w: NodeId,
        callee_params: Option<&[crate::types::header::Param]>,
    ) -> Result<Result<bool, Stop>, Visit> {
        let file = env.file;
        let tree = self.s.sources.tree(file);
        let tokens = self.s.sources.lexed(file);
        match tree.kind(w) {
            K::Paren => return self.where_holds(folder, env, tree.child(w, 0), callee_params),
            K::Prefix if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.bang) => {
                return match self.where_holds(folder, env, tree.child(w, 0), callee_params)? {
                    Ok(b) => Ok(Ok(!b)),
                    other => Ok(other),
                };
            }
            K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.and_and) => {
                return match self.where_holds(folder, env, tree.child(w, 0), callee_params)? {
                    Ok(true) => self.where_holds(folder, env, tree.child(w, 1), callee_params),
                    other => Ok(other),
                };
            }
            K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.or_or) => {
                return match self.where_holds(folder, env, tree.child(w, 0), callee_params)? {
                    Ok(true) => Ok(Ok(true)),
                    Ok(false) => self.where_holds(folder, env, tree.child(w, 1), callee_params),
                    other => Ok(other),
                };
            }
            K::Call => {
                let callee = tree.child(w, 0);
                let args: SmallVec<[NodeId; 4]> = tree.nodes(w).skip(1).collect();
                if tree.kind(callee) == K::Name && !args.is_empty() {
                    let id = tokens.get_identifier(tree.token(callee).expect("a name"));
                    let tr = if let Some(ids) = self.caches.lookups.get(&(file, id)) {
                        (ids.len() == 1 && crate::types::traits::is_trait(self.s.entities.get(ids[0]).kind))
                            .then_some(ids[0])
                    } else {
                        match crate::names::scope::lookup(&self.s.sources, &self.s.entities, file, id) {
                            Lookup::Found(ids) => {
                                let res = (ids.len() == 1
                                    && crate::types::traits::is_trait(self.s.entities.get(ids[0]).kind))
                                    .then_some(ids[0]);
                                self.caches.lookups.insert((file, id), ids.into_iter().collect());
                                res
                            }
                            Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                            _ => None,
                        }
                    };
                    if let Some(tr) = tr {
                        let t = match folder.ty(env, args[0]) {
                            Ok(t) => t,
                            Err(e) => return Ok(Err(e)),
                        };
                        let trait_args: SmallVec<[CtValue; 2]> = if args.len() > 1 {
                            let th_params = match folder.header(tr) {
                                Ok(Header::Trait(th)) => th.params.clone(),
                                Ok(_) => Vec::new(),
                                Err(e) => return Ok(Err(e)),
                            };
                            let prev_acc = folder.inferred_access;
                            if let Some(ps) = callee_params
                                && tree.kind(args[0]) == K::Name
                                && let Some(tok) = tree.token(args[0])
                            {
                                let subj_name = tokens.get_identifier(tok);
                                folder.inferred_access = self.inferred_access_for_name(ps, subj_name);
                            }
                            let res = folder.resolve_trait_call_args(env, w, tr, &th_params, &args[1..]);
                            folder.inferred_access = prev_acc;
                            match res {
                                Ok(vs) => vs.into_iter().collect(),
                                Err(e) => return Ok(Err(e)),
                            }
                        } else {
                            SmallVec::new()
                        };
                        if trait_args.is_empty() {
                            return Ok(match self.satisfies(tr, t)? {
                                Some(b) => Ok(b),
                                None if self.has_fact(tr, t)? => Ok(true),
                                None => Err(Stop::Generic),
                            });
                        }
                        return Ok(match self.satisfies_args(tr, t, &trait_args)? {
                            Some(b) => Ok(b),
                            None => Err(Stop::Generic),
                        });
                    }
                }
            }
            _ => {}
        }
        let prev_cs = folder.call_site_file;
        folder.call_site_file = Some(self.walk.file);
        let saved_problems = folder.problems.len();
        let folded = folder.fold(env, w);
        folder.call_site_file = prev_cs;
        Ok(match folded {
            Ok(CtValue::Bool(b)) => Ok(b),
            Ok(_) => Ok(false),
            // a clause only the compile-time VM can answer (`partsSatisfy` loops), asked where the VM doesn't run (a
            // body of the core library itself): it doesn't hold here, which is no error of the code asking (what the
            // folder reported after it stopped, such as a loop variable it never bound, goes with it)
            Err(Stop::Failed)
                if folder.problems.len() > saved_problems
                    && folder.problems[saved_problems..].iter().any(|p| matches!(p.problem, crate::comptime::fold::Problem::NeedsVm)) =>
            {
                folder.problems.truncate(saved_problems);
                Ok(false)
            }
            Err(e) => Err(e),
        })
    }

    /// Whether the type `t` satisfies the trait `tr` with `trait_args` (section 20). None when `t` or any
    /// trait argument is open (a binder of a generic body).
    pub(super) fn satisfies_args(&mut self, tr: EntityId, t: TypeId, trait_args: &[CtValue]) -> Result<Option<bool>, Visit> {
        if trait_args.is_empty() {
            return self.satisfies(tr, t);
        }
        if self.is_open(t)
            || trait_args.iter().any(|v| match v {
                CtValue::Type(ty) => self.is_open(*ty),
                CtValue::Param { .. } => true,
                _ => false,
            })
        {
            return Ok(None);
        }
        let call_site = self.instance_call_site();
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        match crate::types::traits::satisfies_trait_args(&mut folder, self.walk.file, tr, trait_args, t) {
            Ok(true) => Ok(Some(true)),
            Ok(false) => {
                if let Some(cs) = call_site {
                    match crate::types::traits::satisfies_trait_args(&mut folder, cs, tr, trait_args, t) {
                        Ok(b) => Ok(Some(b)),
                        Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
                        Err(_) => Ok(Some(false)),
                    }
                } else {
                    Ok(Some(false))
                }
            }
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(Some(false)),
        }
    }

    /// Whether the type `t` satisfies the trait `tr` structurally (section 20): it has a member of each name the trait (and
    /// the traits it refines) requires as a function. None when `t` is open (a binder of a generic body: its bounds or
    /// its instance say).
    pub(super) fn satisfies(&mut self, tr: EntityId, t: TypeId) -> Result<Option<bool>, Visit> {
        if self.is_open(t) {
            return Ok(None);
        }
        if let Some(&known) = self.caches.satisfies.get(&(self.walk.file, tr, t)) {
            if known || self.instance_call_site().is_none() {
                return Ok(Some(known));
            }
        }
        if let Some(known) = self.s.trait_cache.satisfies.get(&(self.walk.file, tr, t)).map(|v| *v) {
            self.caches.satisfies.insert((self.walk.file, tr, t), known);
            if known || self.instance_call_site().is_none() {
                return Ok(Some(known));
            }
        }
        let ok = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait(&mut folder, self.walk.file, tr, t) {
                Ok(b) => b,
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => false,
            }
        };
        self.s.trait_cache.satisfies.insert((self.walk.file, tr, t), ok);
        self.caches.satisfies.insert((self.walk.file, tr, t), ok);
        if !ok
            && let Some(cs) = self.instance_call_site()
        {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait(&mut folder, cs, tr, t) {
                Ok(b) => return Ok(Some(b)),
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => return Ok(Some(false)),
            }
        }
        Ok(Some(ok))
    }

    /// Resolves `Deref` capability facts `(can_mut, can_move, is_unsafe)` for a generic `Type::Param` `t`
    /// from parameter bounds (`p: in some Deref(...)`, `$P: Deref(...)`) and `where Deref(P, ...)` clauses.
    pub(super) fn deref_fact(&mut self, t: TypeId) -> Result<Option<(bool, bool, bool)>, Visit> {
        let Some(deref_tr) = self.s.well_known.deref else {
            return Ok(None);
        };
        let mut found = false;
        let mut can_mut = false;
        let mut can_move = false;
        let mut any_safe = false;
        let type_ty = self.s.types.type_type();
        let mut apply_args = |args: &[CtValue]| {
            found = true;
            let acc = args
                .first()
                .and_then(|v| crate::types::header::access_variant_of(self.s, v))
                .unwrap_or(0);
            let is_unsafe = args
                .get(1)
                .and_then(|v| crate::types::header::safety_variant_of(self.s, v))
                .unwrap_or(false);
            if acc == 1 {
                can_mut = true;
            } else if acc == 2 {
                can_move = true;
            }
            if !is_unsafe {
                any_safe = true;
            }
        };
        // 1. Parameter bounds (`p: in some Deref(...)`, `$P: Deref(...)`)
        for (i, p) in self.header.params.iter().enumerate() {
            if p.bound != Some(deref_tr) {
                continue;
            }
            let bound_ty = if matches!(p.kind, crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake)
                && p.ty == type_ty
            {
                self.s.types.intern(Type::Param { owner: self.me, index: i as u16 })
            } else {
                p.variadic.map_or(p.ty, crate::types::header::Variadic::elem)
            };
            if bound_ty == t {
                apply_args(&p.bound_args);
            }
        }
        // 2. `where` clauses (`where Deref(P)`, `where Deref(P, .inout)`, `where Deref(P, safety = .unsafe)`, ...)
        let mut where_items: SmallVec<[(crate::ids::FileId, NodeId); 2]> = SmallVec::new();
        let owner_file = self.s.entities.get(self.me).file;
        for &w in &self.header.where_ {
            where_items.push((owner_file, w));
        }
        if let Some(ext) = self.extension
            && let Header::Extension { where_: Some(w), .. } = self.header(ext)?
        {
            where_items.push((self.s.entities.get(ext).file, *w));
        }
        let deref_params: Vec<crate::types::header::Generic> = match self.header(deref_tr)? {
            Header::Trait(th) => th.params.clone(),
            _ => Vec::new(),
        };
        for (file, root) in where_items {
            let mut stack: SmallVec<[NodeId; 4]> = smallvec::smallvec![root];
            let tree = self.s.sources.tree(file);
            let tokens = self.s.sources.lexed(file);
            while let Some(n) = stack.pop() {
                match tree.kind(n) {
                    K::Paren => stack.push(tree.child(n, 0)),
                    K::Binary if tree.token(n).is_some_and(|at| tokens.get_identifier(at) == self.s.common.and_and) => {
                        stack.push(tree.child(n, 0));
                        stack.push(tree.child(n, 1));
                    }
                    K::Call => {
                        let callee = tree.child(n, 0);
                        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
                        if tree.kind(callee) != K::Name || args.is_empty() {
                            continue;
                        }
                        let id = tokens.get_identifier(tree.token(callee).expect("a name"));
                        let pred = match crate::names::scope::lookup(&self.s.sources, &self.s.entities, file, id) {
                            Lookup::Found(ids) if ids.len() == 1 => ids[0],
                            Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                            _ => continue,
                        };
                        if pred != deref_tr {
                            continue;
                        }
                        let subj_opt = if file == self.walk.file {
                            self.fold_type_quiet(args[0])?
                        } else {
                            let mut env = self.env();
                            env.file = file;
                            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                            folder.generic = true;
                            match folder.ty(&env, args[0]) {
                                Ok(ty) => Some(ty),
                                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                Err(_) => None,
                            }
                        };
                        if subj_opt != Some(t) {
                            continue;
                        }
                        let inf_acc = self.inferred_access_for_ty(&self.header.params, t);
                        let mut env = self.env();
                        env.file = file;
                        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                        folder.inferred_access = inf_acc;
                        match folder.resolve_trait_call_args(&env, n, deref_tr, &deref_params, &args[1..]) {
                            Ok(targs) => apply_args(&targs),
                            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                            Err(_) => apply_args(&[]),
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(found.then_some((can_mut, can_move, !any_safe)))
    }

    /// Infers the strongest `Access` (`2 = .move` > `1 = .inout` > `0 = .in`) from parameters bound to type binder `subj_name`.
    fn inferred_access_for_name(
        &self,
        params: &[crate::types::header::Param],
        subj_name: dark_lang_common::value_store::IdentifierId,
    ) -> Option<u8> {
        let mut best: Option<u8> = None;
        let const_param_idx = params.iter().position(|p| {
            matches!(p.kind, crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake)
                && p.name == subj_name
        });
        for p in params {
            if !matches!(p.kind, crate::types::header::ParamKind::Run | crate::types::header::ParamKind::Pack) {
                continue;
            }
            let matches_subj = p.binder == Some(subj_name)
                || const_param_idx.is_some_and(|ci| {
                    matches!(self.s.types.get(p.ty), Type::Param { index, .. } if usize::from(*index) == ci)
                });
            if matches_subj {
                let acc = match p.mode {
                    crate::types::header::Mode::Move => 2,
                    crate::types::header::Mode::Inout => 1,
                    _ => 0,
                };
                best = Some(best.map_or(acc, |prev| prev.max(acc)));
            }
        }
        best
    }

    /// Infers the strongest `Access` (`2 = .move` > `1 = .inout` > `0 = .in`) from parameters having type `t`.
    fn inferred_access_for_ty(&self, params: &[crate::types::header::Param], t: TypeId) -> Option<u8> {
        let mut best: Option<u8> = None;
        for p in params {
            if !matches!(p.kind, crate::types::header::ParamKind::Run | crate::types::header::ParamKind::Pack) {
                continue;
            }
            let pty = p.variadic.map_or(p.ty, crate::types::header::Variadic::elem);
            if pty == t {
                let acc = match p.mode {
                    crate::types::header::Mode::Move => 2,
                    crate::types::header::Mode::Inout => 1,
                    _ => 0,
                };
                best = Some(best.map_or(acc, |prev| prev.max(acc)));
            }
        }
        best
    }

    /// Whether `t` holds a binder of `owner`. O(1) when `t` contains no generic parameters.
    #[inline]
    pub(super) fn holds_param_of(&self, t: TypeId, owner: EntityId) -> bool {
        crate::types::subst::holds_param_of(self.s, t, owner)
    }

    /// A type written at `n`, folded with nothing reported: none when it can't be one (an overload's argument).
    pub(super) fn fold_type_quiet(&mut self, n: NodeId) -> Result<Option<TypeId>, Visit> {
        self.fold_type_quiet_inner(n, false)
    }

    /// Like `fold_type_quiet`, also allowing `_` inference placeholders (`e.(Option(_))`, `e.(Dyn(_))`).
    pub(super) fn fold_type_quiet_with_infer(&mut self, n: NodeId) -> Result<Option<TypeId>, Visit> {
        self.fold_type_quiet_inner(n, true)
    }

    fn fold_type_quiet_inner(&mut self, n: NodeId, allow_infer: bool) -> Result<Option<TypeId>, Visit> {
        if let Some(ty) = self.checked_type_field(n) {
            return Ok(Some(ty));
        }
        let mut env = self.env();
        self.bind_local_vars_for_type_query(&mut env, n)?;
        let call_site = self.instance_call_site();
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        folder.generic = true;
        folder.allow_infer = allow_infer;
        folder.call_site_file = call_site;
        match folder.ty(&env, n) {
            Ok(t) => Ok(Some(t)),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(Stop::Generic) => Ok(Some(self.s.types.deferred())),
            Err(_) => Ok(None),
        }
    }

    /// Whether a value of `ty` can be an IR attribute: an integer, `bool`, float or `str`.
    fn attribute_type(&self, ty: TypeId) -> bool {
        match self.s.types.get(ty) {
            Type::Int { .. } | Type::Index { .. } | Type::Float { .. } | Type::Mask { .. } | Type::Error => true,
            Type::Nominal { entity, .. } => {
                self.s.entities.get(*entity).name.is_some_and(|n| self.s.stores.identifiers().get(n) == "str")
            }
            _ => false,
        }
    }

    /// Whether `value` reads a local or a parameter that only has a value at run time.
    fn reads_run_time(&self, value: NodeId) -> bool {
        use crate::types::header::ParamKind;
        let t = self.tree;
        let mut pending: smallvec::SmallVec<[NodeId; 8]> = smallvec::smallvec![value];
        while let Some(n) = pending.pop() {
            let run_time = t.kind(n) == K::Name
                && match self.side.res(n) {
                    super::side::Resolution::Local(decl) => t.kind(decl) != K::Const,
                    super::side::Resolution::Param(i) => self.header.params.get(i as usize).is_some_and(|p| p.kind == ParamKind::Run),
                    _ => false,
                };
            if run_time {
                return true;
            }
            pending.extend(t.nodes(n));
        }
        false
    }

    /// `..set` of an `#ir` (its type `ty`): a named tuple or a struct, known while compiling, whose fields are attributes
    /// a snippet can be given.
    pub(super) fn ir_spread(&mut self, value: NodeId, ty: TypeId) -> Visit {
        if self.reads_run_time(value) {
            return self.report(value, super::Problem::IrSpread("this reads a run-time value".into()));
        }
        let ids = self.s.stores.identifiers();
        let fields: Vec<(&str, TypeId)> = match self.s.types.get(ty) {
            Type::Tuple { elems, names } if names.len() == elems.len() => {
                names.iter().zip(elems.iter()).map(|(&n, &t)| (ids.get(n), t)).collect()
            }
            Type::Nominal { entity, .. } => match self.s.entities.header(*entity) {
                Some(Header::Record(h)) => h.fields.iter().map(|f| (ids.get(f.name), f.ty)).collect(),
                _ => Vec::new(),
            },
            Type::Error => return Visit::Done(self.unit()),
            _ => Vec::new(),
        };
        if fields.is_empty() {
            return self.report(value, super::Problem::IrSpread("this has no named fields".into()));
        }
        for (name, field_ty) in fields {
            if !dark_lang_dil::builder::DEFAULTABLE.contains(&name) {
                let known = dark_lang_dil::builder::DEFAULTABLE.join(", ");
                return self.report(value, super::Problem::IrSpread(format!("`{name}` isn't one ({known})")));
            }
            if !self.attribute_type(field_ty) {
                return self.report(value, super::Problem::IrSpread(format!("`{name}` isn't a number, bool or str")));
            }
        }
        Visit::Done(self.unit())
    }

    /// `#a = value` of an `#ir` (its type `ty`): a constant an attribute can hold. It is folded at each instance (it may
    /// be a `$` parameter), so what is checked here is that it reads nothing of run time and has such a type.
    pub(super) fn ir_attribute(&mut self, name: NodeId, value: NodeId, ty: TypeId) -> Visit {
        let holds = self.attribute_type(ty);
        let run_time = self.reads_run_time(value);
        if holds && !run_time {
            return Visit::Done(self.unit());
        }
        let name = format!("#{}", self.text(name));
        self.report(value, super::Problem::IrAttribute(name))
    }

    /// Quietly folds a compile-time constant expression without recording diagnostics.
    pub(super) fn fold_const_quiet(&mut self, n: NodeId) -> Result<Option<crate::comptime::value::CtValue>, Visit> {
        let mut env = self.env();
        self.bind_local_vars_for_type_query(&mut env, n)?;
        let call_site = self.instance_call_site();
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        folder.generic = true;
        folder.call_site_file = call_site;
        match folder.fold(&env, n) {
            Ok(v) => Ok(Some(v)),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(None),
        }
    }

    /// Whether this body's bounds say `pred(t)`: a parameter's (`a: some Integer`, `$T: Integer`), its `where`, its extension's `where`.
    pub(super) fn has_fact(&mut self, pred: EntityId, t: TypeId) -> Result<bool, Visit> {
        if self.walk.facts.is_none() {
            let mut facts = SmallVec::new();
            let type_ty = self.s.types.type_type();
            for (i, p) in self.header.params.iter().enumerate() {
                if let Some(b) = p.bound {
                    let bound_ty = if matches!(p.kind, crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake)
                        && p.ty == type_ty
                    {
                        self.s.types.intern(Type::Param { owner: self.me, index: i as u16 })
                    } else {
                        p.variadic.map_or(p.ty, crate::types::header::Variadic::elem)
                    };
                    facts.push((b, bound_ty));
                }
            }
            for &(idx, pred, _) in &self.header.nested_bounds {
                let bound_ty = self.s.types.intern(Type::Param { owner: self.me, index: idx });
                facts.push((pred, bound_ty));
            }
            let owner_file = self.s.entities.get(self.me).file;
            for &w in &self.header.where_ {
                self.facts_in(owner_file, w, &mut facts)?;
            }
            if let Some(ext) = self.extension
                && let Header::Extension { where_: Some(w), .. } = self.header(ext)?
            {
                let ext_file = self.s.entities.get(ext).file;
                self.facts_in(ext_file, *w, &mut facts)?;
            }
            self.walk.facts = Some(facts);
        }
        Ok(self.walk.facts.as_ref().is_some_and(|f| f.contains(&(pred, t))))
    }

    /// Reports the names a `where` of this body (or of its `extend`) uses that nothing declares. A clause is only
    /// asked whether it holds, so a predicate that isn't there would otherwise just never hold, or bound nothing.
    pub(super) fn check_where_names(&mut self) -> Result<(), Visit> {
        let owner_file = self.s.entities.get(self.me).file;
        let mut roots: SmallVec<[(crate::ids::FileId, NodeId); 2]> =
            self.header.where_.iter().map(|&w| (owner_file, w)).collect();
        if let Some(ext) = self.extension
            && let Header::Extension { where_: Some(w), .. } = self.header(ext)?
        {
            roots.push((self.s.entities.get(ext).file, *w));
        }
        // (a report is placed in the file being checked: a clause written elsewhere is reported where it is written)
        let walked = self.walk.file;
        for (file, root) in roots.into_iter().filter(|&(file, _)| file == walked) {
            let tree = self.s.sources.tree(file);
            let tokens = self.s.sources.lexed(file);
            let mut pending: SmallVec<[NodeId; 8]> = smallvec::smallvec![root];
            while let Some(n) = pending.pop() {
                match tree.kind(n) {
                    // (an operator given as a value, `hasOp(T, +)`, is no name to look up)
                    K::Name if tree.token(n).is_some_and(|at| !tokens.get_token_text(at).starts_with(|c: char| c.is_alphabetic() || c == '_')) => {}
                    K::Paren | K::Prefix | K::Binary | K::Call => pending.extend(tree.nodes(n)),
                    K::Name => {
                        let mut env = self.env();
                        env.file = file;
                        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                        folder.generic = true;
                        folder.in_where = true;
                        if let Err(Stop::Wait(k)) = folder.fold(&env, n) {
                            return Err(Visit::Wait(k));
                        }
                        let unknown = folder
                            .problems
                            .drain(..)
                            .find(|p| matches!(p.problem, crate::comptime::fold::Problem::UnknownName { .. }));
                        if let Some(p) = unknown {
                            self.report(n, super::Problem::Fold(p.problem));
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The `P(T)` calls a `where` states, joined by `&&`.
    fn facts_in(
        &mut self,
        file: crate::ids::FileId,
        n: NodeId,
        out: &mut SmallVec<[(EntityId, TypeId); 4]>,
    ) -> Result<(), Visit> {
        let t = self.s.sources.tree(file);
        let tokens = self.s.sources.lexed(file);
        match t.kind(n) {
            K::Paren => self.facts_in(file, t.child(n, 0), out),
            K::Binary if t.token(n).is_some_and(|at| tokens.get_identifier(at) == self.s.common.and_and) => {
                self.facts_in(file, t.child(n, 0), out)?;
                self.facts_in(file, t.child(n, 1), out)
            }
            // `T.Info.flags.copy` implies `Copy(T)` so generic bodies with `where T.Info.flags.copy`
            // treat `T` as `Copy` in mode checking just like `where Copy(T)`.
            K::Member => {
                if let Some(copy_tr) = self.s.well_known.copy_trait
                    && let Some(tok) = t.token(n)
                    && tokens.get_kind(tok).is_identifier()
                    && tokens.get_identifier(tok) == self.s.common.copy
                {
                    let flags_n = t.child(n, 0);
                    if t.kind(flags_n) == K::Member
                        && t.token(flags_n).is_some_and(|tk| {
                            tokens.get_kind(tk).is_identifier() && tokens.get_identifier(tk) == self.s.common.flags
                        })
                    {
                        let info_n = t.child(flags_n, 0);
                        if t.kind(info_n) == K::Member
                            && t.token(info_n).is_some_and(|tk| tokens.get_token_text(tk) == "Info")
                        {
                            let root = t.child(info_n, 0);
                            let ty_opt = if file == self.walk.file {
                                self.fold_type_quiet(root)?
                            } else {
                                let mut env = self.env();
                                env.file = file;
                                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                                folder.generic = true;
                                match folder.ty(&env, root) {
                                    Ok(ty) => Some(ty),
                                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                    Err(_) => None,
                                }
                            };
                            if let Some(ty) = ty_opt
                                && !out.contains(&(copy_tr, ty))
                            {
                                out.push((copy_tr, ty));
                            }
                        }
                    }
                }
                Ok(())
            }
            K::Call => {
                let callee = t.child(n, 0);
                let args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
                if t.kind(callee) != K::Name || args.len() != 1 {
                    return Ok(());
                }
                let id = tokens.get_identifier(t.token(callee).expect("a name"));
                let pred = match crate::names::scope::lookup(&self.s.sources, &self.s.entities, file, id) {
                    Lookup::Found(ids) if ids.len() == 1 => ids[0],
                    Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                    _ => return Ok(()),
                };
                let kind = self.s.entities.get(pred).kind;
                if !matches!(kind, EntityKind::Function(_) | EntityKind::Trait) {
                    return Ok(());
                }
                let ty_opt = if file == self.walk.file {
                    self.fold_type_quiet(args[0])?
                } else {
                    let mut env = self.env();
                    env.file = file;
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = true;
                    match folder.ty(&env, args[0]) {
                        Ok(ty) => Some(ty),
                        Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(_) => None,
                    }
                };
                if let Some(ty) = ty_opt {
                    out.push((pred, ty));
                    // a trait's bound gives the bounds of the traits it refines (`Ord(T)` gives `Eq(T)`)
                    if crate::types::traits::is_trait(kind) {
                        let mut pending: SmallVec<[EntityId; 4]> = SmallVec::from_elem(pred, 1);
                        while let Some(tr) = pending.pop() {
                            if let Header::Trait(h) = self.header(tr)? {
                                for &sup in &h.supers {
                                    if !out.contains(&(sup, ty)) {
                                        out.push((sup, ty));
                                        pending.push(sup);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// `expected` with the binders a `where T == X` clause pins to one concrete type put in (`where T == f32` makes a
    /// `T` field take an `f32`): such a function is made for that type alone, so its generic body reads `T` as `X`.
    /// `None` when no clause pins a binder `expected` holds. A choice (`T == str | char`) pins nothing.
    pub(super) fn where_pinned(&mut self, expected: TypeId) -> Result<Option<TypeId>, Visit> {
        if self.instance.is_some() || !self.s.types.has_param(expected) {
            return Ok(None);
        }
        let mut roots: SmallVec<[NodeId; 2]> = self.header.where_.iter().copied().collect();
        let mut ext_binders: Vec<dark_lang_common::value_store::IdentifierId> = Vec::new();
        if let Some(ext) = self.extension
            && let Header::Extension { where_, binders, .. } = self.header(ext)?
        {
            ext_binders = binders.clone();
            if let Some(w) = where_
                && self.s.entities.get(ext).file == self.walk.file
            {
                roots.push(*w);
            }
        }
        if roots.is_empty() {
            return Ok(None);
        }
        let mut ext_args: Option<Vec<CtValue>> = None;
        let mut fn_args: Option<Vec<CtValue>> = None;
        let t = self.tree;
        let mut stack = roots;
        while let Some(n) = stack.pop() {
            if t.kind(n) == K::Paren {
                stack.push(t.child(n, 0));
                continue;
            }
            if t.kind(n) != K::Binary {
                continue;
            }
            let op = t.token(n).map(|at| self.tokens.get_identifier(at));
            if op == Some(self.s.common.and_and) {
                stack.push(t.child(n, 0));
                stack.push(t.child(n, 1));
                continue;
            }
            if op != Some(self.s.common.eq_eq) {
                continue;
            }
            let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
            let Some(id) = (t.kind(lhs) == K::Name).then(|| t.token(lhs)).flatten().map(|at| self.tokens.get_identifier(at))
            else {
                continue;
            };
            // a choice of types pins nothing
            if t.kind(rhs) == K::Binary {
                continue;
            }
            let Some(pinned) = self.fold_type_quiet(rhs)? else { continue };
            if self.s.types.has_param(pinned) || matches!(self.s.types.get(pinned), Type::Error | Type::Deferred) {
                continue;
            }
            if let Some(ext) = self.extension
                && let Some(i) = ext_binders.iter().position(|&b| b == id)
            {
                let args = ext_args.get_or_insert_with(|| {
                    (0..ext_binders.len())
                        .map(|k| CtValue::Type(self.s.types.intern(Type::Param { owner: ext, index: k as u16 })))
                        .collect()
                });
                args[i] = CtValue::Type(pinned);
            } else if let Some(i) = self.header.params.iter().position(|p| p.binder == Some(id)) {
                let me = self.me;
                let len = self.header.params.len();
                let args = fn_args.get_or_insert_with(|| {
                    (0..len).map(|k| CtValue::Type(self.s.types.intern(Type::Param { owner: me, index: k as u16 }))).collect()
                });
                args[i] = CtValue::Type(pinned);
            }
        }
        let mut out = expected;
        if let (Some(ext), Some(args)) = (self.extension, &ext_args) {
            out = crate::types::subst::subst(self.s, out, ext, args);
        }
        if let Some(args) = &fn_args {
            out = crate::types::subst::subst(self.s, out, self.me, args);
        }
        Ok((out != expected).then_some(out))
    }
}
