//! Overload resolution, named/default argument arrangement, and generic candidate instantiation/caching.

use smallvec::SmallVec;

use super::side::Resolution;
use super::{CalleeDesc, Checker, DefaultType, Fit, Method, Problem, Val, Visit};
use crate::comptime::fold::{Env, Folder, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Header, ParamKind};
use crate::types::ty::Type;

/// Arguments arranged in parameter order: borrowed without copying in the common positional case.
enum Arranged<'b> {
    Borrowed(&'b [(NodeId, Val)]),
    Owned(SmallVec<[(NodeId, Val); 4]>),
}

impl<'b> Arranged<'b> {
    #[inline(always)]
    fn as_slice(&self) -> &[(NodeId, Val)] {
        match self {
            Arranged::Borrowed(s) => s,
            Arranged::Owned(v) => v.as_slice(),
        }
    }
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

    /// An argument's value: a `name = v` argument's is `v`'s (the `NamedArg` node stays its key).
    #[inline]
    pub(super) fn arg_value(&mut self, a: NodeId) -> Result<Val, Visit> {
        if self.tree.kind(a) == K::NamedArg {
            return self.value(self.tree.child(a, 1));
        }
        self.value(a)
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
        if !has_named {
            if vals.len() == h.params.len() {
                return Ok(Some((Arranged::Borrowed(vals), h)));
            }
            if vals.len() > h.params.len() || !h.params[vals.len()..].iter().all(|p| p.default.is_some()) {
                return Ok(None);
            }
            let mut out = SmallVec::from_slice(vals);
            for p in &h.params[vals.len()..] {
                let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                out.push((n, Val::Typed(ty)));
            }
            return Ok(Some((Arranged::Owned(out), h)));
        }
        let t = self.tree;
        let positional: SmallVec<[(NodeId, Val); 4]> = vals.iter().copied().filter(|&(a, _)| t.kind(a) != K::NamedArg).collect();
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
        let mut out = positional;
        for p in &h.params[out.len()..] {
            if let Some(&(a, v)) = vals.iter().find(|&&(a, _)| t.kind(a) == K::NamedArg && named_id(self, a) == p.name) {
                out.push((t.child(a, 1), v));
            } else if p.default.is_some() {
                let ty = if self.is_open(p.ty) { self.s.types.deferred() } else { p.ty };
                out.push((n, Val::Typed(ty)));
            } else {
                return Ok(None);
            }
        }
        Ok(Some((Arranged::Owned(out), h)))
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
            let args_open = match &arranged {
                Arranged::Borrowed(_) => open,
                Arranged::Owned(v) => open || v.iter().any(|&(_, val)| matches!(val, Val::Typed(t) if self.is_open(t))),
            };
            let mut matched_sig = false;
            let res = self.try_candidate(f, h, arranged.as_slice(), args_open, track_int_sig.then_some(&mut matched_sig))?;
            if matched_sig {
                sig_matches += 1;
            }
            if let Some(fit) = res {
                fits.push((f, fit, arranged));
            }
        }
        // in a generic body, what its binders decide and its bounds don't is the instance's (section 19)
        if fits.is_empty() && open {
            return Ok((self.s.types.deferred(), None));
        }
        if fits.len() > 1 && fits.iter().any(|(_, fit, _)| !fit.sure) {
            let first = fits[0].1.result;
            let ty = if fits.iter().all(|(_, fit, _)| fit.result == first) { first } else { self.s.types.deferred() };
            return Ok((ty, None));
        }
        match fits.len() {
            1 => {
                let (f, fit, arranged) = fits.pop().expect("one");
                self.side.resolve(n, Resolution::Entity(f));
                for (&(node, v), &ty) in arranged.as_slice().iter().zip(&fit.params) {
                    if !matches!(v, Val::Typed(_)) {
                        self.fit(node, v, ty)?;
                    }
                }
                let unique_sig = fit.sure && (!track_int_sig || sig_matches == 1);
                Ok((fit.result, Some((f, fit.params, unique_sig))))
            }
            0 => {
                let what_str = self.format_callee(what);
                let found: Vec<String> = vals
                    .iter()
                    .map(|&(_, v)| match v {
                        Val::Typed(t) => self.ty_name(t),
                        Val::Int(_) => "an integer literal".into(),
                        Val::Member(m) => format!(".{}", self.s.stores.identifiers().get(m)),
                        Val::Struct(_) => "a struct literal".into(),
                        Val::Variant(_) => "a variant".into(),
                        Val::Closure(_) => "a closure".into(),
                        Val::Real(_) => "a float literal".into(),
                        Val::Tuple(_) => "a tuple".into(),
                        Val::Array(_) => "an array literal".into(),
                        Val::Interp(_) => "an interpolated string".into(),
                        Val::Opaque(_) => "a compiler value".into(),
                    })
                    .collect();
                let p = Problem::NoOverload { what: what_str.clone(), args: found.join(" and ") };
                let shown: Vec<String> = candidates.iter().take(6).map(|&f| format!("    {}", self.signature(f))).collect();
                let p = if shown.is_empty() {
                    p.help(format!("no function {what_str} is in scope: declare one, or import it with `use`"))
                } else {
                    let more = if candidates.len() > shown.len() { "\n    …" } else { "" };
                    p.help(format!("none of these fits (their parameters, bounds and `where` are tried):\n{}{more}", shown.join("\n")))
                };
                self.problem(n, p)
            }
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

    /// Whether `f` takes `args`, and the types it gives them and its result.
    ///
    /// Separates binder-dependent signature instantiation (bounds, dependent parameter types, `where`, result — cached
    /// per `(f, binders)`) from argument fitting (`fits(v, ty)`), so repeated calls/operators on the same types avoid
    /// re-folding predicates, dependent types, and `where` clauses.
    fn try_candidate(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        any_open: bool,
        mut sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        if h.params.len() != args.len() || h.params.iter().any(|p| p.kind == ParamKind::Pack) {
            return Ok(None);
        }
        // `.allocates` against `f: Fact`: the enum's variants are read from its header, which may not be made yet
        for (p, &(_, v)) in h.params.iter().zip(args) {
            if matches!(v, Val::Member(_) | Val::Variant(_) | Val::Struct(_))
                && let Type::Nominal { entity, .. } = self.s.types.get(p.ty)
            {
                self.header(*entity)?;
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
                && h.params.iter().zip(args).all(|(p, &(_, v))| self.fits_ignoring_int_range(v, p.ty))
            {
                *flag = true;
            }
            if !h.params.iter().zip(args).all(|(p, &(_, v))| self.fits(v, p.ty)) {
                return Ok(None);
            }
            let params: SmallVec<[TypeId; 4]> = h.params.iter().map(|p| p.ty).collect();
            return Ok(Some(Fit {
                params,
                result: h.result.unwrap_or_else(|| self.unit()),
                sure: true,
            }));
        }

        // Phase 1: bind generic parameters from typed arguments; a binder only literals reach is left for phase 2.
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
        let mut literal_only: SmallVec<[usize; 2]> = SmallVec::new();
        // `$U: type`: the argument is the type itself (`x.wrapTo(u8)`)
        let type_ty = self.s.types.type_type();
        for (i, (p, &(node, _))) in h.params.iter().zip(args).enumerate() {
            if p.kind != ParamKind::Run && p.ty == type_ty {
                match self.fold_type_quiet(node)? {
                    Some(t) => binders[i] = Some(t),
                    None => return Ok(None),
                }
            }
        }
        // `t: Tag($T)`: the binders in a parameter's type, from the argument's type
        for (p, &(_, v)) in h.params.iter().zip(args) {
            if !matches!(self.s.types.get(p.ty), Type::Param { .. })
                && self.holds_param_of(p.ty, f)
                && let Val::Typed(t) = v
                && !self.bind_structural(p.ty, t, f, &mut binders)
            {
                return Ok(None);
            }
        }
        for literals in [false, true] {
            for (p, &(_, v)) in h.params.iter().zip(args) {
                if p.kind != ParamKind::Run {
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
                    (Val::Int(_), true) if binders[index].is_none() && !literal_only.contains(&index) => {
                        literal_only.push(index)
                    }
                    _ => {}
                }
            }
        }
        if literal_only.is_empty() {
            return self.fit_with(f, h, args, binders, inst_idx, any_open, sig_match);
        }

        // Phase 2: a literal's binder takes the type of another typed argument that fits (`0..k` with `k: u8` counts
        // in `u8`), else the library's default.
        let mut tries: SmallVec<[TypeId; 4]> = SmallVec::new();
        for &(_, v) in args {
            if let Val::Typed(t) = v
                && !tries.contains(&t)
            {
                tries.push(t);
            }
        }
        let default = self.default_type(DefaultType::Int)?;
        if !tries.contains(&default) {
            tries.push(default);
        }
        for t in tries {
            let mut b = binders.clone();
            for &i in &literal_only {
                b[i] = Some(t);
            }
            if let Some(fit) = self.fit_with(f, h, args, b, inst_idx, any_open, sig_match.as_deref_mut())? {
                return Ok(Some(fit));
            }
        }
        Ok(None)
    }

    /// Phases 3 and 4 of a candidate: its signature for `binders` (cached when not a generic extension method), then
    /// every argument value (literal ranges too) against it.
    #[allow(clippy::too_many_arguments)]
    fn fit_with(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        binders: SmallVec<[Option<TypeId>; 4]>,
        inst_idx: Option<usize>,
        any_open: bool,
        mut sig_match: Option<&mut bool>,
    ) -> Result<Option<Fit>, Visit> {
        let fit = if let Some(idx) = inst_idx {
            let (_, ext, ref ext_args) = self.instances[idx];
            let key = (f, ext, ext_args.iter().cloned().collect(), binders);
            if let Some(cached) = self.caches.inst_candidates.get(&key) {
                match cached {
                    Some(fit) => {
                        if let Some(flag) = sig_match.as_deref_mut()
                            && args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits_ignoring_int_range(v, ty))
                        {
                            *flag = true;
                        }
                        if !args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits(v, ty)) {
                            return Ok(None);
                        }
                        let mut fit = fit.clone();
                        if any_open {
                            fit.sure = false;
                        }
                        return Ok(Some(fit));
                    }
                    None => return Ok(None),
                }
            }
            let (solved, clean) = self.instantiate_candidate(f, h, &key.3, Some(idx))?;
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
                        if let Some(flag) = sig_match.as_deref_mut()
                            && args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits_ignoring_int_range(v, ty))
                        {
                            *flag = true;
                        }
                        if !args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits(v, ty)) {
                            return Ok(None);
                        }
                        let mut fit = fit.clone();
                        if any_open {
                            fit.sure = false;
                        }
                        return Ok(Some(fit));
                    }
                    None => return Ok(None),
                }
            }
            let (solved, clean) = self.instantiate_candidate(f, h, &key.1, None)?;
            if clean && solved.as_ref().is_none_or(|fit| fit.sure) {
                self.caches.candidates.insert(key, solved.clone());
            }
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        };

        if let Some(flag) = sig_match.as_deref_mut()
            && args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits_ignoring_int_range(v, ty))
        {
            *flag = true;
        }
        if !args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits(v, ty)) {
            return Ok(None);
        }
        let mut fit = fit;
        // an argument this generic body doesn't know yet decides nothing now
        if any_open {
            fit.sure = false;
        }
        Ok(Some(fit))
    }

    /// Evaluates bounds, parameter types, `where` clause, and result type for `(f, binders)`.
    /// Returns `(Option<Fit>, cacheable)` where `cacheable` is true when no folder problems were emitted. In a generic
    /// body, what a binder of the body decides and its bounds don't makes the fit unsure (section 19).
    fn instantiate_candidate(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        binders: &[Option<TypeId>],
        inst_idx: Option<usize>,
    ) -> Result<(Option<Fit>, bool), Visit> {
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        let mut sure = true;

        // Check predicate bounds (`a: Integer`, `a: Signed`, ...) for each bound generic parameter.
        for p in &h.params {
            let Some(pred) = p.bound else { continue };
            let Type::Param { owner, index } = *self.s.types.get(p.ty) else { continue };
            if owner != f {
                continue;
            }
            let Some(t) = binders.get(index as usize).copied().flatten() else {
                return Ok((None, true));
            };
            // a trait: satisfied structurally (section 20)
            if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                match self.satisfies(pred, t)? {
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
        let mut folder = Folder::new(self.s, self.stages);
        folder.generic = true;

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
            let ty = match self.solve(&mut folder, &env, f, p.ty, binders, &mut sure)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            };
            let index = params.len();
            if p.kind != ParamKind::Run && ty == self.s.types.type_type() {
                // `$U: type`: the type the call gives (`x.wrapTo(u8)`), for the rest of the signature
                let given = binders.get(index).copied().flatten().unwrap_or(self.s.types.deferred());
                env.bind(p.name, CtValue::Type(given));
            } else {
                env.bind(p.name, CtValue::Typed(ty));
            }
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(ty));
            }
            params.push(ty);
        }

        if let Some(w) = h.where_ {
            match self.where_holds(&mut folder, &env, w)? {
                Ok(true) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(Stop::Generic) => sure = false,
                _ => return Ok((None, folder.problems.is_empty())),
            }
        }

        let result = match h.result {
            Some(r) => match self.solve(&mut folder, &env, f, r, binders, &mut sure)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            },
            None => self.unit(),
        };

        let clean = folder.problems.is_empty();
        if !clean {
            self.walk.foreign.append(&mut folder.problems);
        }
        Ok((Some(Fit { params, result, sure }), clean))
    }

    /// A signature's type for one call: a binder's value, a dependent type folded, a type holding binders with them
    /// put in (`Tag(T)`), or itself. What a binder of the calling body decides is `Deferred` (and `sure` is cleared).
    #[inline]
    fn solve(
        &self,
        folder: &mut Folder<'_>,
        env: &Env,
        f: EntityId,
        ty: TypeId,
        binders: &[Option<TypeId>],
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
                Ok(Some(self.subst(ty, f, &args)))
            }
            _ => Ok(Some(ty)),
        }
    }
}
