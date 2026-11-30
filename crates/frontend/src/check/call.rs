//! Calls, methods, extension lookup, unification, operator resolution, overloads, and iterators.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::Resolution;
use super::{CalleeDesc, Checker, DefaultType, Fit, Method, Problem, Val, Visit};
use crate::comptime::fold::{Env, Folder, Problem as FoldProblem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, suggest};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{FnHeader, Header, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

impl<'a> Checker<'a> {
    /// `f(a, b = 1)`: a function with plain parameters, its arguments by position then by name, then the defaults.
    pub(super) fn call(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let callee = t.child(n, 0);
        if t.kind(callee) == K::Member {
            return self.member_call(n, callee);
        }
        if t.kind(callee) != K::Name {
            return self.value_call(n, callee);
        }
        let at = t.token(callee).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if t.local(id, callee).is_some() {
            return self.value_call(n, callee);
        }
        let f = match self.lookup_module(id, true) {
            Lookup::Found(ids) if ids.len() == 1 => ids[0],
            Lookup::Found(ids) => {
                let candidates: SmallVec<[EntityId; 4]> = ids
                    .into_iter()
                    .filter(|&e| matches!(self.s.entities.get(e).kind, EntityKind::Function(_)))
                    .collect();
                return self.overloaded_call(n, &candidates);
            }
            Lookup::Wait(file) => return Visit::Wait(self.declared_key(file)),
            Lookup::Ambiguous(_) => {
                let name = self.text(callee);
                return self.report(callee, Problem::Fold(FoldProblem::AmbiguousName { name }));
            }
            Lookup::Missing { suggestion } => {
                let name = self.text(callee);
                return self.report(callee, Problem::Fold(FoldProblem::UnknownName { name, suggestion }));
            }
        };
        self.side.resolve(callee, Resolution::Entity(f));
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            let name = self.text(callee);
            return self.report(callee, Problem::NotCallable(name));
        }
        let h = match self.header(f) {
            Ok(Header::Function(h)) => h,
            Ok(_) => return Visit::Error,
            Err(v) => return v,
        };
        // a generic function is solved as an overload set of one
        if h.params.iter().any(|p| {
            p.kind != ParamKind::Run
                || p.bound.is_some()
                || p.binder.is_some()
                || matches!(self.s.types.get(p.ty), Type::Dependent { .. })
        }) {
            return self.overloaded_call(n, &[f]);
        }
        // every argument's value first: a wait comes before any report, so a resume reports nothing twice
        let mut positional = SmallVec::<[(NodeId, Val); 4]>::new();
        let mut named = SmallVec::<[(NodeId, NodeId, Val); 2]>::new();
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                let v = t.child(a, 1);
                match self.value(v) {
                    Ok(val) => named.push((t.child(a, 0), v, val)),
                    Err(visit) => return visit,
                }
            } else {
                match self.value(a) {
                    Ok(val) => positional.push((a, val)),
                    Err(visit) => return visit,
                }
            }
        }
        if positional.len() > h.params.len() {
            let what = format!("at most {} argument(s), not {}", h.params.len(), positional.len());
            return self.report(n, Problem::Arguments(what).help(self.signature_help(f)));
        }
        let mut failed = false;
        for (i, p) in h.params.iter().enumerate() {
            let arg = positional.get(i).copied().or_else(|| {
                named
                    .iter()
                    .find(|(name, ..)| self.tokens.get_identifier(t.token(*name).expect("a name")) == p.name)
                    .map(|&(_, v, val)| (v, val))
            });
            match arg {
                Some((node, val)) => failed |= self.fit(node, val, p.ty).is_err(),
                None if p.default.is_some() => {}
                None => {
                    let what = format!("an argument for `{}`", self.s.stores.identifiers().get(p.name));
                    return self.report(n, Problem::Arguments(what).help(self.signature_help(f)));
                }
            }
        }
        for &(name, ..) in &named {
            let id = self.tokens.get_identifier(t.token(name).expect("a name"));
            if !h.params.iter().any(|p| p.name == id) {
                let ids = self.s.stores.identifiers();
                let wrong = ids.get(id);
                let what = format!("no parameter `{wrong}`");
                let p = Problem::Arguments(what).help(self.signature_help(f));
                let p = match suggest(wrong, h.params.iter().map(|p| ids.get(p.name))) {
                    Some(n) => {
                        let at = t.token(name).expect("a name");
                        p.fixed(crate::report::replace(self.tokens, at, &n, format!("did you mean `{n}`?")))
                    }
                    None => p,
                };
                return self.report(name, p);
            }
        }
        if failed {
            return Visit::Error;
        }
        Visit::Done(h.result.unwrap_or_else(|| self.unit()))
    }

    /// `Shape.circle(r)`: a variant with its payload. `a.f(x)`: a method call, the module's `f` with `a` first.
    fn member_call(&mut self, n: NodeId, callee: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = (t.child(callee, 0), t.child(callee, 1));
        let Some(at) = t.token(field) else { return Visit::Error };
        let name = self.tokens.get_identifier(at);
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match self.lookup_module(base_id, false) {
                    Lookup::Found(ids)
                        if ids.len() == 1
                            && matches!(s.entities.get(ids[0]).kind, EntityKind::Enum | EntityKind::Struct | EntityKind::Union) =>
                    {
                        let e = ids[0];
                        let ty = s.types.intern(Type::Nominal { entity: e, args: Box::new([]) });
                        // a static member: `Point.origin()`
                        let statics = match self.methods(ty, name) {
                            Ok(m) => m,
                            Err(v) => return v,
                        };
                        if !statics.is_empty() {
                            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                            return self.overload_methods(n, CalleeDesc::Static(base, name), &statics, &args);
                        }
                        if s.entities.get(e).kind != EntityKind::Enum {
                            let p = self.no_field_problem(ty, name);
                            return self.report(field, p);
                        }
                        if matches!(self.header(e), Ok(Header::Enum(h)) if !h.params.is_empty()) {
                            return self.unchecked(n, "a variant of a generic enum named without its arguments");
                        }
                        return match self.payload_call(n, ty, field, name) {
                            Ok(()) => Visit::Done(ty),
                            Err(v) => v,
                        };
                    }
                    Lookup::Found(ids) if ids.len() == 1 => match s.entities.get(ids[0]).kind {
                        EntityKind::Import(Import::Module(_)) | EntityKind::Trait => {
                            return self.unchecked(n, "a call of a module's or a trait's member");
                        }
                        _ => {}
                    },
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => {}
                }
            }
        }
        // a method: its type's extensions' members of that name, else the functions of that name in scope; the receiver
        // first
        let s = self.s;
        let receiver = match self.value(base) {
            Ok(Val::Typed(t)) => Some(t),
            Ok(_) => None,
            Err(v) => return v,
        };
        let mut methods = match receiver.map(|t| self.methods(t, name)) {
            Some(Ok(m)) => m,
            Some(Err(v)) => return v,
            None => SmallVec::new(),
        };
        // through a pointer (section 27): a pointer's own methods first, then the pointee's
        if methods.is_empty()
            && let Some(ptr) = receiver
            && self.pointee(ptr).is_some()
        {
            let pointee = match self.auto_deref(n, ptr) {
                Ok(t) => t,
                Err(v) => return v,
            };
            methods = match self.methods(pointee, name) {
                Ok(m) => m,
                Err(v) => return v,
            };
            let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
            vals.push((base, Val::Typed(pointee)));
            for a in t.nodes(n).skip(1) {
                if t.kind(a) == K::NamedArg {
                    return self.unchecked(n, "a named argument to a method call");
                }
                match self.value(a) {
                    Ok(v) => vals.push((a, v)),
                    Err(v) => return v,
                }
            }
            let r = if methods.is_empty() {
                let candidates: SmallVec<[EntityId; 4]> = match self.lookup_module(name, false) {
                    Lookup::Found(ids) => ids
                        .into_iter()
                        .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                        .collect(),
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => SmallVec::new(),
                };
                self.resolve_vals(n, CalleeDesc::Method(name), &candidates, &vals)
            } else {
                self.resolve_methods(n, CalleeDesc::Method(name), &methods, &vals)
            };
            return match r {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            };
        }
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        args.push(base);
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                return self.unchecked(n, "a named argument to a method call");
            }
            args.push(a);
        }
        if !methods.is_empty() {
            return self.overload_methods(n, CalleeDesc::Method(name), &methods, &args);
        }
        let candidates: SmallVec<[EntityId; 4]> = match self.lookup_module(name, false) {
            Lookup::Found(ids) => ids
                .into_iter()
                .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                .collect(),
            Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
            _ => SmallVec::new(),
        };
        self.overload(n, CalleeDesc::Method(name), &candidates, &args)
    }

    /// The members named `name` of the extensions of `ty` this module sees: its own, its globs', and the type's own
    /// module's (an extension's members are visible where its module is, frontend-syntax.md section 20).
    /// Cached per `(file, ty, name)` (frontend-arch.md section 9).
    pub(super) fn methods(&mut self, ty: TypeId, name: IdentifierId) -> Result<SmallVec<[Method; 4]>, Visit> {
        let key = (self.walk.file, ty, name);
        if let Some(hit) = self.caches.methods.get(&key) {
            return Ok(hit.clone());
        }
        let s = self.s;
        let mut files: SmallVec<[FileId; 4]> = SmallVec::new();
        files.push(self.walk.file);
        if let Some(scope) = s.sources.get(self.walk.file).scope.get() {
            files.extend(scope.globs().iter().copied());
        }
        if let Type::Nominal { entity, .. } = s.types.get(ty) {
            files.push(s.entities.get(*entity).file);
        }
        let mut found = SmallVec::new();
        let mut seen: SmallVec<[FileId; 4]> = SmallVec::new();
        for f in files {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Some(scope) = s.sources.get(f).scope.get() else {
                return Err(Visit::Wait(self.declared_key(f)));
            };
            for (ext, members) in scope.extensions() {
                if !members.iter().any(|&(n, _)| n == name) {
                    continue;
                }
                let Header::Extension { target, binders, where_ } = self.header(*ext)? else { continue };
                // the target against the type: its binders get the type's parts (`Pair($T)` and `Pair(u8)`: `T = u8`)
                let mut binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, binders.len());
                if !self.unify(*target, ty, *ext, &mut binds) {
                    continue;
                }
                let Some(args) = binds.into_iter().collect::<Option<SmallVec<[CtValue; 2]>>>() else {
                    continue;
                };
                // its `where`, with them (`extend $T where Integer(T)`)
                if let Some(w) = where_ {
                    let mut env = Env::new(s.entities.get(*ext).file);
                    for (&b, a) in binders.iter().zip(args.iter()) {
                        env.bind(b, a.clone());
                    }
                    let mut folder = Folder::new(s, self.stages);
                    match folder.fold(&env, *w) {
                        Ok(CtValue::Bool(true)) => {}
                        Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        _ => continue,
                    }
                }
                let inst = (!binders.is_empty()).then(|| (*ext, args));
                found.extend(
                    members
                        .iter()
                        .filter(|&&(n, _)| n == name)
                        .map(|&(_, e)| Method { f: e, inst: inst.clone() }),
                );
            }
        }
        self.caches.methods.insert(key, found.clone());
        Ok(found)
    }

    /// Whether the type `pattern` (an extension's target, with its parameters in it) is `ty`, binding the parameters
    /// of `owner` it holds to `ty`'s parts.
    fn unify(&self, pattern: TypeId, ty: TypeId, owner: EntityId, binds: &mut [Option<CtValue>]) -> bool {
        if pattern == ty {
            return true;
        }
        let types = &self.s.types;
        match (types.get(pattern), types.get(ty)) {
            (Type::Param { owner: o, index }, _) if *o == owner => self.bind(*index, CtValue::Type(ty), binds),
            (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: ta })
                if a == b && pa.len() == ta.len() =>
            {
                pa.iter().zip(ta.iter()).all(|(p, t)| match (p, t) {
                    (CtValue::Type(p), CtValue::Type(t)) => self.unify(*p, *t, owner, binds),
                    // a value parameter (`FixedArray($T, $N)` and `FixedArray(u8, 3)`: `N = 3`)
                    (CtValue::Type(p), t) => match types.get(*p) {
                        Type::Param { owner: o, index } if *o == owner => self.bind(*index, t.clone(), binds),
                        _ => false,
                    },
                    (CtValue::Param { owner: o, index }, t) if *o == owner => self.bind(*index, t.clone(), binds),
                    (p, t) => p == t,
                })
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => self.unify(*p, *t, owner, binds),
            (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) => {
                let len = match a {
                    CtValue::Param { owner: o, index } if *o == owner => self.bind(*index, b.clone(), binds),
                    _ => a == b,
                };
                len && self.unify(*p, *t, owner, binds)
            }
            (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: te, names: tn })
                if pn == tn && pe.len() == te.len() =>
            {
                pe.iter().zip(te.iter()).all(|(&p, &t)| self.unify(p, t, owner, binds))
            }
            _ => false,
        }
    }

    /// A binder of the extension gets `v`, or has it already.
    fn bind(&self, index: u16, v: CtValue, binds: &mut [Option<CtValue>]) -> bool {
        match binds.get_mut(index as usize) {
            Some(Some(b)) => *b == v,
            Some(slot) => {
                *slot = Some(v);
                true
            }
            None => false,
        }
    }

    /// Resolves a call of extension methods: their signatures given the arguments their extensions' binders got.
    fn overload_methods(&mut self, n: NodeId, what: CalleeDesc, methods: &[Method], args: &[NodeId]) -> Visit {
        self.instances.clear();
        self.instances.extend(
            methods
                .iter()
                .filter_map(|m| m.inst.as_ref().map(|(ext, a)| (m.f, *ext, a.clone()))),
        );
        let candidates: SmallVec<[EntityId; 4]> = methods.iter().map(|m| m.f).collect();
        let visit = self.overload(n, what, &candidates, args);
        self.instances.clear();
        visit
    }

    /// What iterating a value of type `ty` gives (frontend-syntax.md section 38): `iter(self)` (`iterMut` for an
    /// `inout` binder, `intoIter` for a `move` one) gives an iterator, or the value iterates itself; the iterator's
    /// `next(inout self)` gives `Option(E)`, and `E` is the element.
    pub(super) fn element_type(&mut self, root: NodeId, subject: NodeId, ty: TypeId) -> Result<TypeId, Visit> {
        let t = self.tree;
        let c = &self.s.common;
        let mode_id = (t.kind(root) == K::PatBind && t.kind(t.child(root, 0)) == K::Mode)
            .then(|| t.token(t.child(root, 0)).map(|tok| self.tokens.get_identifier(tok)))
            .flatten();
        let iter_id = if mode_id == Some(c.inout) {
            c.iter_mut
        } else if mode_id == Some(c.move_) {
            c.into_iter
        } else {
            c.iter
        };
        let iters = self.methods(ty, iter_id)?;
        let iterator = if iters.is_empty() {
            ty
        } else {
            self.resolve_methods(root, CalleeDesc::Method(iter_id), &iters, &[(subject, Val::Typed(ty))])?
        };
        let nexts = self.methods(iterator, c.next)?;
        if nexts.is_empty() {
            let iter_name = self.s.stores.identifiers().get(iter_id);
            let ty = self.ty_name(ty);
            let help = format!(
                "a type iterates through `{iter_name}(self)` giving an iterator, or through `next(inout self) -> Option(T)` of its own"
            );
            return self.problem(subject, Problem::NotIterable(ty).help(help));
        }
        let next = self.resolve_methods(root, CalleeDesc::Literal("`.next`"), &nexts, &[(subject, Val::Typed(iterator))])?;
        let option = self.s.well_known.option;
        match self.s.types.get(next) {
            Type::Nominal { entity, args } if Some(*entity) == option && args.len() == 1 => match &args[0] {
                CtValue::Type(e) => Ok(*e),
                _ => Err(Visit::Error),
            },
            _ => {
                let (ty, gives) = (self.ty_name(ty), self.ty_name(next));
                self.problem(subject, Problem::NotIterable(ty).help(format!("its `next` gives `{gives}`, not an `Option`")))
            }
        }
    }

    /// Resolves extension methods for values already known (a receiver that is no node of its own: an iterator).
    pub(super) fn resolve_methods(&mut self, n: NodeId, what: CalleeDesc, methods: &[Method], vals: &[(NodeId, Val)]) -> Result<TypeId, Visit> {
        self.instances.clear();
        self.instances.extend(
            methods
                .iter()
                .filter_map(|m| m.inst.as_ref().map(|(ext, a)| (m.f, *ext, a.clone()))),
        );
        let candidates: SmallVec<[EntityId; 4]> = methods.iter().map(|m| m.f).collect();
        let r = self.resolve_vals(n, what, &candidates, vals);
        self.instances.clear();
        r
    }

    // MARK: Overloads

    /// `a + b`, `-a`: the module's functions of the operator's spelling (`fn.op`) for its operands.
    pub(super) fn operator(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let at = t.token(n).expect("an operator");
        let raw_id = self.tokens.get_identifier(at);
        let op_str = self.s.stores.identifiers().get(raw_id);
        let own = match self.op_functions(raw_id) {
            Ok(c) => c,
            Err(v) => return v,
        };
        // `a += b`: `a = a + b`, with `+` resolved for the operands and its result the place's type; an operator spelled
        // with a last `=` that has overloads of its own (`==`, `..=`) is itself
        let compound = own.is_empty()
            && op_str.ends_with('=')
            && !matches!(op_str, "==" | "!=" | "<=" | ">=" | ".==" | ".!=" | ".<=" | ".>=");
        let (id, candidates) = if compound {
            let id = self.s.stores.identifiers().intern(&op_str[..op_str.len() - 1]);
            match self.op_functions(id) {
                Ok(c) => (id, c),
                Err(v) => return v,
            }
        } else {
            (raw_id, own)
        };
        let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        if !compound {
            return self.overload(n, CalleeDesc::Op(id), &candidates, &operands);
        }
        let result = match self.resolve(n, CalleeDesc::Op(id), &candidates, &operands) {
            Ok(r) => r,
            Err(v) => return v,
        };
        let place = match self.place(operands[0]) {
            Ok(p) => p,
            Err(v) => return v,
        };
        match self.fit(n, Val::Typed(result), place) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// The module's functions spelled `id` (an operator's overloads).
    pub(super) fn op_functions(&mut self, id: IdentifierId) -> Result<SmallVec<[EntityId; 4]>, Visit> {
        let is_fn = |c: &Self, e: EntityId| matches!(c.s.entities.get(e).kind, EntityKind::Function(_));
        if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
            return Ok(hit.iter().copied().filter(|&e| is_fn(self, e)).collect());
        }
        match self.lookup_module(id, false) {
            Lookup::Found(ids) => Ok(ids.into_iter().filter(|&e| is_fn(self, e)).collect()),
            Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
            _ => Ok(SmallVec::new()),
        }
    }

    /// A call whose callee is several functions, or a generic one: its arguments by position.
    fn overloaded_call(&mut self, n: NodeId, candidates: &[EntityId]) -> Visit {
        let t = self.tree;
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        if args.iter().any(|&a| t.kind(a) == K::NamedArg) {
            return self.unchecked(n, "a named argument to an overloaded or generic call");
        }
        self.overload(n, CalleeDesc::Name(t.child(n, 0)), candidates, &args)
    }

    /// The one candidate whose parameters `args` fit: its binders bound by the arguments' types (and their bounds
    /// hold), its dependent parameter types and `where` folded with them. A literal takes its parameter's type, or
    /// the default when nothing else binds it (literals default late).
    fn overload(&mut self, n: NodeId, what: CalleeDesc, candidates: &[EntityId], args: &[NodeId]) -> Visit {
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
            vals.push((a, self.value(a)?));
        }
        self.resolve_vals(n, what, candidates, &vals)
    }

    /// `resolve` for arguments already read.
    fn resolve_vals(&mut self, n: NodeId, what: CalleeDesc, candidates: &[EntityId], vals: &[(NodeId, Val)]) -> Result<TypeId, Visit> {
        let mut fits = SmallVec::<[(EntityId, Fit); 2]>::new();
        for &f in candidates {
            if let Some(fit) = self.try_candidate(f, vals)? {
                fits.push((f, fit));
            }
        }
        match fits.len() {
            1 => {
                let (f, fit) = fits.pop().expect("one");
                self.side.resolve(n, Resolution::Entity(f));
                for (&(node, v), &ty) in vals.iter().zip(&fit.params) {
                    if !matches!(v, Val::Typed(_)) {
                        self.fit(node, v, ty)?;
                    }
                }
                Ok(fit.result)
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
                let what_str = self.format_callee(what);
                self.problem(n, Problem::Ambiguous(what_str))
            }
        }
    }

    /// Whether `f` takes `args`, and the types it gives them and its result.
    ///
    /// Separates binder-dependent signature instantiation (bounds, dependent parameter types, `where`, result — cached
    /// per `(f, binders)`) from argument fitting (`fits(v, ty)`), so repeated calls/operators on the same types avoid
    /// re-folding predicates, dependent types, and `where` clauses.
    fn try_candidate(&mut self, f: EntityId, args: &[(NodeId, Val)]) -> Result<Option<Fit>, Visit> {
        let Header::Function(h) = self.header(f)? else {
            return Ok(None);
        };
        if h.params.len() != args.len() || h.params.iter().any(|p| p.kind != ParamKind::Run) {
            return Ok(None);
        }
        let inst_idx = self.instances.iter().position(|(m, ..)| *m == f);

        // Fast path: plain non-generic, non-dependent, no-`where` candidate (e.g. `pick(i32)`, `p.sum()`).
        if inst_idx.is_none()
            && h.where_.is_none()
            && !h.params.iter().any(|p| {
                p.bound.is_some()
                    || matches!(self.s.types.get(p.ty), Type::Param { .. } | Type::Dependent { .. })
            })
            && !h.result.is_some_and(|r| matches!(self.s.types.get(r), Type::Param { .. } | Type::Dependent { .. }))
        {
            if !h.params.iter().zip(args).all(|(p, &(_, v))| self.fits(v, p.ty)) {
                return Ok(None);
            }
            let params: SmallVec<[TypeId; 4]> = h.params.iter().map(|p| p.ty).collect();
            return Ok(Some(Fit {
                params,
                result: h.result.unwrap_or_else(|| self.unit()),
            }));
        }

        // Phase 1: bind generic parameters from typed arguments; a binder only literals reach is left for phase 2.
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
        let mut literal_only: SmallVec<[usize; 2]> = SmallVec::new();
        for literals in [false, true] {
            for (p, &(_, v)) in h.params.iter().zip(args) {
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
            return self.fit_with(f, h, args, binders, inst_idx);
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
            if let Some(fit) = self.fit_with(f, h, args, b, inst_idx)? {
                return Ok(Some(fit));
            }
        }
        Ok(None)
    }

    /// Phases 3 and 4 of a candidate: its signature for `binders` (cached when not a generic extension method), then
    /// every argument value (literal ranges too) against it.
    fn fit_with(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        args: &[(NodeId, Val)],
        binders: SmallVec<[Option<TypeId>; 4]>,
        inst_idx: Option<usize>,
    ) -> Result<Option<Fit>, Visit> {
        let fit = if inst_idx.is_none() {
            let key = (f, binders);
            if let Some(cached) = self.caches.candidates.get(&key) {
                match cached {
                    Some(fit) => {
                        if !args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits(v, ty)) {
                            return Ok(None);
                        }
                        return Ok(Some(fit.clone()));
                    }
                    None => return Ok(None),
                }
            }
            let (solved, clean) = self.instantiate_candidate(f, h, &key.1, None)?;
            if clean {
                self.caches.candidates.insert(key, solved.clone());
            }
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        } else {
            let (solved, _) = self.instantiate_candidate(f, h, &binders, inst_idx)?;
            match solved {
                Some(fit) => fit,
                None => return Ok(None),
            }
        };

        if !args.iter().zip(&fit.params).all(|(&(_, v), &ty)| self.fits(v, ty)) {
            return Ok(None);
        }
        Ok(Some(fit))
    }

    /// Evaluates bounds, parameter types, `where` clause, and result type for `(f, binders)`.
    /// Returns `(Option<Fit>, cacheable)` where `cacheable` is true when no folder problems were emitted.
    fn instantiate_candidate(
        &mut self,
        f: EntityId,
        h: &'a FnHeader,
        binders: &[Option<TypeId>],
        inst_idx: Option<usize>,
    ) -> Result<(Option<Fit>, bool), Visit> {
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        let mut folder = Folder::new(self.s, self.stages);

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
            match folder.apply(&env, entity.node, pred, &[CtValue::Type(t)]) {
                Ok(CtValue::Bool(true)) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                _ => return Ok((None, folder.problems.is_empty())),
            }
        }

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
            let ty = match self.solve(&mut folder, &env, f, p.ty, binders)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            };
            env.bind(p.name, CtValue::Typed(ty));
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(ty));
            }
            params.push(ty);
        }

        if let Some(w) = h.where_ {
            match folder.fold(&env, w) {
                Ok(CtValue::Bool(true)) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                _ => return Ok((None, folder.problems.is_empty())),
            }
        }

        let result = match h.result {
            Some(r) => match self.solve(&mut folder, &env, f, r, binders)? {
                Some(t) => subst_inst(self, t),
                None => return Ok((None, folder.problems.is_empty())),
            },
            None => self.unit(),
        };

        let clean = folder.problems.is_empty();
        if !clean {
            self.walk.foreign.append(&mut folder.problems);
        }
        Ok((Some(Fit { params, result }), clean))
    }

    /// A signature's type for one call: a binder's value, a dependent type folded, or itself.
    #[inline]
    fn solve(&self, folder: &mut Folder<'_>, env: &Env, f: EntityId, ty: TypeId, binders: &[Option<TypeId>]) -> Result<Option<TypeId>, Visit> {
        match *self.s.types.get(ty) {
            Type::Param { owner, index } if owner == f => Ok(binders.get(index as usize).copied().flatten()),
            Type::Dependent { node, .. } => match folder.ty(env, node) {
                Ok(t) => Ok(Some(t)),
                Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
                Err(_) => Ok(None),
            },
            _ => Ok(Some(ty)),
        }
    }
}
