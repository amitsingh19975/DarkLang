//! Generic bodies (frontend-syntax.md section 19): what a body's bounds say of its binders (`a: Integer`,
//! `where Integer(T)`), checked once; what they don't say is `Deferred`, known and checked per instance.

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

    /// `pattern` (a candidate's parameter type with its binders in it, `Tag(T)`) against an argument's type, binding
    /// the binders of `owner` it holds. False when they differ where the pattern is concrete.
    pub(super) fn bind_structural(
        &self,
        pattern: TypeId,
        ty: TypeId,
        owner: EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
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
                pa.iter().zip(ta.iter()).all(|(p, t)| match (p, t) {
                    (CtValue::Type(p), CtValue::Type(t)) => self.bind_structural(*p, *t, owner, binders),
                    (p, t) => p == t,
                })
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => self.bind_structural(*p, *t, owner, binders),
            (Type::MemRef { elem: p }, Type::MemRef { elem: t }) => self.bind_structural(*p, *t, owner, binders),
            (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) if a == b => {
                self.bind_structural(*p, *t, owner, binders)
            }
            (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: te, names: tn }) if pn == tn && pe.len() == te.len() => {
                pe.iter().zip(te.iter()).all(|(&p, &t)| self.bind_structural(p, t, owner, binders))
            }
            (Type::Fn { params: pp, result: pr }, Type::Fn { params: tp, result: tr } | Type::SomeFn { params: tp, result: tr, .. })
                if pp.len() == tp.len() =>
            {
                pp.iter().zip(tp.iter()).all(|(&p, &t)| self.bind_structural(p, t, owner, binders))
                    && self.bind_structural(*pr, *tr, owner, binders)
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
                    self.bind_structural(*pr, *tr, owner, binders)
                } else {
                    false
                }
            }
            // `KeyPath(Root, Value)` coerces to `fn(Root) -> Value` in generic calls (`map(users, kp)`)
            (Type::Fn { params: pp, result: pr }, Type::Nominal { entity, args })
                if pp.len() == 1 && Some(*entity) == self.s.well_known.key_path && args.len() == 2 =>
            {
                if let (CtValue::Type(r), CtValue::Type(v)) = (&args[0], &args[1]) {
                    self.bind_structural(pp[0], *r, owner, binders)
                        && self.bind_structural(*pr, *v, owner, binders)
                } else {
                    false
                }
            }
            _ => {
                // Generalized `View(Target)` coercion in generic calls (e.g. `sum :: fn(xs: []$T)` called with `[3]i32` or `[..]i32`).
                if self.holds_param_of(pattern, owner) && !self.is_open(ty) {
                    if let Some(views) = self.caches.view_coercions.get(&(self.walk.file, ty, false)) {
                        for &(target_ty, _) in views {
                            let mut trial = binders.clone();
                            if self.bind_structural(pattern, target_ty, owner, &mut trial) {
                                *binders = trial;
                                return true;
                            }
                        }
                    } else {
                        let mut folder = Folder::new(self.s, self.stages);
                        if let Ok(views) = crate::types::traits::view_coercions_of(&mut folder, self.walk.file, ty, false) {
                            for (target_ty, _) in views {
                                let mut trial = binders.clone();
                                if self.bind_structural(pattern, target_ty, owner, &mut trial) {
                                    *binders = trial;
                                    return true;
                                }
                            }
                        }
                    }
                }
                !self.holds_param_of(pattern, owner) && pattern == ty
            }
        }
    }

    /// A `where` clause at a call: a trait applied to a type (`Ord(T)`) is the structural check, the rest folds; `&&` of
    /// both. `Err(Generic)` when a binder of this body decides it.
    pub(super) fn where_holds(&mut self, folder: &mut Folder<'_>, env: &crate::comptime::fold::Env, w: NodeId) -> Result<Result<bool, Stop>, Visit> {
        let file = env.file;
        let tree = self.s.sources.tree(file);
        let tokens = self.s.sources.lexed(file);
        match tree.kind(w) {
            K::Paren => return self.where_holds(folder, env, tree.child(w, 0)),
            K::Prefix if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.bang) => {
                return match self.where_holds(folder, env, tree.child(w, 0))? {
                    Ok(b) => Ok(Ok(!b)),
                    other => Ok(other),
                };
            }
            K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.and_and) => {
                return match self.where_holds(folder, env, tree.child(w, 0))? {
                    Ok(true) => self.where_holds(folder, env, tree.child(w, 1)),
                    other => Ok(other),
                };
            }
            K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == self.s.common.or_or) => {
                return match self.where_holds(folder, env, tree.child(w, 0))? {
                    Ok(true) => Ok(Ok(true)),
                    Ok(false) => self.where_holds(folder, env, tree.child(w, 1)),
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
                        match crate::names::scope::lookup_fast(&self.s.sources, &self.s.entities, file, id) {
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
                        let mut trait_args: SmallVec<[CtValue; 2]> = SmallVec::new();
                        for &a in &args[1..] {
                            match folder.fold(env, a) {
                                Ok(v) => trait_args.push(v),
                                Err(e) => return Ok(Err(e)),
                            }
                        }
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
        let folded = folder.fold(env, w);
        folder.call_site_file = prev_cs;
        Ok(match folded {
            Ok(CtValue::Bool(b)) => Ok(b),
            Ok(_) => Ok(false),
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
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        match crate::types::traits::satisfies_trait_args(&mut folder, self.walk.file, tr, trait_args, t) {
            Ok(b) => Ok(Some(b)),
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
            return Ok(Some(known));
        }
        if let Some(known) = self.s.trait_cache.satisfies.get(&(self.walk.file, tr, t)).map(|v| *v) {
            self.caches.satisfies.insert((self.walk.file, tr, t), known);
            return Ok(Some(known));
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
        Ok(Some(ok))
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
        let env = self.env();
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        folder.generic = true;
        folder.allow_infer = allow_infer;
        match folder.ty(&env, n) {
            Ok(t) => Ok(Some(t)),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(Stop::Generic) => Ok(Some(self.s.types.deferred())),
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
            K::Call => {
                let callee = t.child(n, 0);
                let args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
                if t.kind(callee) != K::Name || args.len() != 1 {
                    return Ok(());
                }
                let id = tokens.get_identifier(t.token(callee).expect("a name"));
                let pred = match crate::names::scope::lookup_fast(&self.s.sources, &self.s.entities, file, id) {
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
}
