//! Calls, methods, extension lookup, operator resolution, and iterators.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::{NodeState, Resolution};
use super::{CalleeDesc, Checker, DefaultType, Method, OpKey, Problem, ResolvedOp, Val, Visit};
use crate::comptime::fold::{Env, Folder, Problem as FoldProblem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, offered, suggest, suggest_offered};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

impl<'a> Checker<'a> {
    /// `f(a, b = 1)`: a function with plain parameters, its arguments by position then by name, then the defaults.
    pub(super) fn call(&mut self, n: NodeId) -> Visit {
        if !self.walk.curried_exprs.is_empty() && !self.walk.curried_exprs.contains(&n) {
            let t = self.tree;
            let mut curried_args = SmallVec::<[NodeId; 4]>::new();
            for raw in t.nodes(n).skip(1) {
                let arg = if t.kind(raw) == K::NamedArg { t.child(raw, 1) } else { raw };
                if self.walk.curried_exprs.contains(&arg)
                    && t.kind(arg) != K::Block
                    && self.side.state(arg) != NodeState::Poison
                    && !(t.kind(arg) == K::Call && t.nodes(arg).skip(1).any(|c| t.kind(c) == K::Rest))
                {
                    curried_args.push(arg);
                }
            }
            if !curried_args.is_empty() {
                let problems_before = self.walk.problems.len();
                let poisoned_before: SmallVec<[(NodeId, bool); 4]> = curried_args
                    .iter()
                    .map(|&a| (a, self.walk.shorthand_blocks.get(&a).is_some_and(|sc| sc.poisoned)))
                    .collect();
                let res = self.call_inner(n);
                let unseeded_deferred = matches!(res, Visit::Done(ty) if ty == self.s.types.deferred())
                    && curried_args.iter().any(|&a| self.side.state(a) == NodeState::Soft);
                if matches!(res, Visit::Error) || unseeded_deferred {
                    let callee_bad = self.walk.problems[problems_before..].iter().any(|(_, p)| {
                        matches!(
                            p,
                            Problem::Fold(FoldProblem::UnknownName { .. } | FoldProblem::AmbiguousName { .. })
                                | Problem::NotCallable(_)
                        )
                    });
                    if !callee_bad {
                        self.walk.problems.truncate(problems_before);
                        for (a, was_poisoned) in poisoned_before {
                            if let Some(sc) = self.walk.shorthand_blocks.get_mut(&a) {
                                sc.poisoned = was_poisoned;
                            }
                        }
                        return self.lift_curried_call(n, &curried_args);
                    }
                }
                return res;
            }
        }
        self.call_inner(n)
    }

    fn call_inner(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let callee = t.child(n, 0);
        // `builtin.integer.spec(T)`: the compiler's, typed by where it goes; `builtin.assert` / `builtin.panic`
        // have fixed runtime signatures checked directly here.
        if self.has_builtin {
            match self.is_builtin_path(callee) {
                Ok(true) => {
                    if t.kind(callee) == K::Member && t.kind(t.child(callee, 0)) == K::Name {
                        let member = t.child(callee, 1);
                        if let Some(at) = t.token(member) {
                            let name = self.s.stores.identifiers().get(self.tokens.get_identifier(at));
                            if name == "assert" || name == "panic" {
                                return self.check_builtin_trap(n, name == "assert");
                            }
                            if name == "unreachable" {
                                if t.nodes(n).skip(1).next().is_some() {
                                    return self.report(n, Problem::Arguments("`builtin.unreachable` takes no arguments".into()));
                                }
                                return Visit::Done(self.never());
                            }
                        }
                    }
                    if let Some(v) = self.check_builtin_integer(n, callee) {
                        return v;
                    }
                    return Visit::Soft;
                }
                Ok(false) => {}
                Err(v) => return v,
            }
        }
        if t.kind(callee) == K::Member {
            let checked = self.member_call(n, callee);
            return match checked {
                Visit::Done(ty) if self.reads_reflected_field(callee) => self.fold_reflected_field(n, ty),
                other => other,
            };
        }
        if t.kind(callee) == K::HashName
            && t.tokens(callee).any(|tok| {
                self.tokens.get_kind(tok) == crate::syntax::Tok::Identifier
                    && self.s.stores.identifiers().get(self.tokens.get_identifier(tok)) == "known"
            })
        {
            return self.check_hash_known(n, callee);
        }
        if t.kind(callee) != K::Name {
            return self.value_call(n, callee);
        }
        let at = t.token(callee).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if t.local(id, callee).is_some() {
            return self.value_call(n, callee);
        }
        // `old(e)` is a word only inside a `post`, as `post` is one only before a body
        if id == self.s.common.old && self.enclosing_post(n).is_some() {
            return self.old_value(n);
        }
        let f = if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
            if hit.len() == 1 {
                hit[0]
            } else {
                let candidates: SmallVec<[EntityId; 4]> = hit
                    .iter()
                    .copied()
                    .filter(|&e| matches!(self.s.entities.get(e).kind, EntityKind::Function(_)))
                    .collect();
                return self.overloaded_call(n, &candidates);
            }
        } else {
            match self.lookup_module(id) {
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
                Lookup::Missing => {
                    let suggestion = self.suggest_module(id);
                    let name = self.text(callee);
                    return self.report(callee, Problem::Fold(FoldProblem::UnknownName { name, suggestion }));
                }
            }
        };
        self.call_entity(n, callee, f)
    }

    /// Checks `#known(p)` (frontend-syntax.md section 19): compile-time `bool` that is `true`
    /// when `p` is a baked `$$` parameter, a `$` comptime parameter, or a constant/literal, and
    /// `false` for runtime parameters/locals (or unbaked `$$` parameters in the runtime version).
    fn check_hash_known(&mut self, n: NodeId, callee: NodeId) -> Visit {
        use crate::types::header::ParamKind;
        let t = self.tree;
        self.side.set(callee, NodeState::Skipped, None);
        let args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
        if args.len() != 1 {
            return self.report(n, Problem::Arguments("`#known` takes 1 argument".into()));
        }
        let bool_ty = match self.default_type(DefaultType::Bool) {
            Ok(b) => b,
            Err(v) => return v,
        };
        let mut arg = args[0];
        while t.kind(arg) == K::Paren {
            arg = t.child(arg, 0);
        }
        let decided: Option<bool> = match t.kind(arg) {
            K::Int | K::Real | K::Bool | K::Char | K::Str | K::Unit => Some(true),
            K::Name => {
                let id = self.tokens.get_identifier(t.token(arg).expect("a name"));
                if let Some(decl) = t.local(id, arg) {
                    if matches!(t.kind(decl), K::Param | K::VariadicParam) {
                        if let Some(index) = self.param_nodes.iter().position(|&p| p == decl)
                            && let Some(p) = self.header.params.get(index)
                        {
                            self.side.resolve(arg, super::side::Resolution::Param(index as u16));
                            match p.kind {
                                ParamKind::Const => Some(true),
                                ParamKind::Bake => self
                                    .instance
                                    .as_ref()
                                    .map(|inst| inst.const_binders.iter().any(|&(k, _)| k as usize == index)),
                                ParamKind::Run | ParamKind::Pack => Some(false),
                            }
                        } else {
                            Some(false)
                        }
                    } else if t.kind(decl) == K::Const {
                        Some(true)
                    } else {
                        Some(false)
                    }
                } else {
                    match self.lookup_module(id) {
                        Lookup::Found(ids) => Some(ids.iter().any(|&e| {
                            matches!(
                                self.s.entities.get(e).kind,
                                EntityKind::Constant
                                    | EntityKind::Struct
                                    | EntityKind::Enum
                                    | EntityKind::Union
                                    | EntityKind::Trait
                            )
                        })),
                        Lookup::Wait(file) => return Visit::Wait(self.declared_key(file)),
                        _ => Some(false),
                    }
                }
            }
            _ => Some(false),
        };
        if let Some(v) = decided {
            self.side.set_known(n, v);
        }
        Visit::Done(bool_ty)
    }

    /// Whether `callee` is `m.tag`, `m.defaultValue` or `m.doc` of a compile-time `m`: a member of a reflected struct,
    /// which the run time knows nothing about.
    fn reads_reflected_field(&self, callee: NodeId) -> bool {
        let t = self.tree;
        let (base, method) = (t.child(callee, 0), t.child(callee, 1));
        let (Some(base), Some(method)) = (t.token(base).filter(|_| t.kind(base) == K::Name), t.token(method)) else {
            return false;
        };
        let base = self.tokens.get_identifier(base);
        matches!(self.tokens.get_token_text(method).as_ref(), "tag" | "defaultValue" | "doc")
            && self.ct_locals.iter().any(|&(id, _, _)| id == base)
    }

    /// The call `n` of one of those, of type `ty`, as the constant it is.
    fn fold_reflected_field(&mut self, n: NodeId, ty: crate::ids::TypeId) -> Visit {
        let env = self.env();
        let folded = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.fold_expected(&env, n, Some(ty))
        };
        match folded {
            Ok(value) => {
                self.side.set_expansion(n, super::side::ExpandedCode::Const(value));
                Visit::Done(ty)
            }
            Err(Stop::Wait(k)) => Visit::Wait(k),
            Err(_) => Visit::Done(ty),
        }
    }

    /// Checks a direct call `n` whose callee resolved to entity `f` (used by both unqualified `f(...)`
    /// and module-qualified `mod.f(...)` calls).
    /// A `$x` parameter given a `:=` local or an ordinary parameter: neither has a value while compiling (E307). A `$$x`
    /// takes them, and is passed at run time.
    fn run_time_const_arg(&mut self, n: NodeId, h: &crate::types::header::FnHeader) -> Option<Visit> {
        use crate::types::header::ParamKind;
        let t = self.tree;
        let type_ty = self.s.types.type_type();
        let mut position = 0;
        for a in t.nodes(n).skip(1) {
            let (param, value) = if t.kind(a) == K::NamedArg {
                let name = t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok));
                (h.params.iter().find(|p| Some(p.name) == name), t.child(a, 1))
            } else {
                position += 1;
                (h.params.get(position - 1), a)
            };
            let Some(param) = param else { continue };
            if param.kind != ParamKind::Const || param.ty == type_ty || param.value_match.is_some() || t.kind(value) != K::Name {
                continue;
            }
            let run_time = match self.side.res(value) {
                Resolution::Local(decl) => t.kind(decl) == K::Var,
                Resolution::Param(i) => self.header.params.get(i as usize).is_some_and(|p| p.kind == ParamKind::Run),
                _ => false,
            };
            if run_time {
                let name = self.text(value);
                return Some(self.report(value, Problem::NotCompileTime(name)));
            }
        }
        None
    }

    pub(super) fn call_entity(&mut self, n: NodeId, callee: NodeId, f: EntityId) -> Visit {
        let t = self.tree;
        self.side.resolve(callee, Resolution::Entity(f));
        // `Declared(K)`, `Pair(i32)`: a type, as a value of `type`; a trait applied to `(Subject, Args...)`
        // (`1 + params.len()` arguments, e.g. `From(U, T)`, `TryFrom(U, T)`, `Iterator(T)`) is a comptime `bool`.
        if crate::types::traits::is_trait(self.s.entities.get(f).kind) {
            let arg_count = t.nodes(n).skip(1).count();
            let th = match self.header(f) {
                Ok(Header::Trait(th)) => th,
                Err(v) => return v,
                Ok(_) => return Visit::Done(self.s.types.type_type()),
            };
            let required = th.params.iter().filter(|p| p.default.is_none()).count();
            let first_arg = t.nodes(n).nth(1);
            let first_is_subject = first_arg.is_some_and(|a| {
                !matches!(t.kind(a), K::NamedArg | K::ImplicitMember | K::Wildcard | K::Hole)
                    && !(t.kind(a) == K::Name
                        && t.token(a).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.wildcard))
            });
            if arg_count == th.params.len() + 1
                || (arg_count >= 1 + required && arg_count <= 1 + th.params.len() && first_is_subject)
            {
                return Visit::Done(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
            }
            return Visit::Done(self.s.types.type_type());
        }
        if matches!(self.s.entities.get(f).kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
            return Visit::Done(self.s.types.type_type());
        }
        // a constant of function type (`ADD5 :: makeAdder(5)`) is a value to call, like a local;
        // a partially-applied type constructor (`Vec3 :: Vec(_, 3)`) evaluates to `type`.
        if self.s.entities.get(f).kind == EntityKind::Constant {
            if matches!(self.header(f), Ok(Header::Constant(CtValue::Partial(_)))) {
                return Visit::Done(self.s.types.type_type());
            }
            match self.value(callee) {
                Ok(Val::Typed(ty)) => return self.call_of_type(n, callee, ty),
                // a literal (`n :: 3`) is no function: reported below
                Ok(_) => {}
                Err(v) => return v,
            }
        }
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            let name = self.text(callee);
            return self.report(callee, Problem::NotCallable(name));
        }
        let h = match self.header(f) {
            Ok(Header::Function(h)) => h,
            Ok(_) => return Visit::Error,
            Err(v) => return v,
        };
        // Fast O(1) check for compile-time `Code` macro calls (`assert`, user macros).
        if h.has_code_params && h.returns_code
            && let Some(v) = self.try_code_macro_call(n, f, h)
        {
            return v;
        }
        if Some(f) == self.s.well_known.target_stripped && self.header.semantics.check.as_deref() != Some("safety") {
            return self.report(n, Problem::NotInCheck);
        }
        // Compile-time `hasOp(T, +, Rhs = T, fixity = .auto) -> bool`: folds directly without typechecking the raw operator token.
        if Some(f) == self.s.well_known.has_op {
            let bool_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
            let env = self.env();
            let (folded, mut problems) = {
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                let res = folder.fold_expected(&env, n, Some(bool_ty));
                (res, folder.problems)
            };
            return match folded {
                Ok(value) => {
                    self.side.set_expansion(n, super::side::ExpandedCode::Const(value));
                    Visit::Done(bool_ty)
                }
                Err(Stop::Wait(k)) => Visit::Wait(k),
                Err(Stop::Generic) => Visit::Done(bool_ty),
                Err(_) => {
                    self.walk.foreign.append(&mut problems);
                    Visit::Error
                }
            };
        }
        // a generic, variadic, value-matched, or spread/splice call is solved as an overload set of one
        let has_spread = t.nodes(n).skip(1).any(|a| matches!(t.kind(a), K::Spread | K::ArgSplice));
        if h.has_generic_params || h.has_variadic() || has_spread || h.params.iter().any(|p| p.value_match.is_some()) {
            let visit = self.overloaded_call(n, &[f]);
            if matches!(visit, Visit::Done(_))
                && !h.has_variadic()
                && !has_spread
                && let Some(failed) = self.run_time_const_arg(n, h)
            {
                return failed;
            }
            return visit;
        }
        // every argument's value first: a wait comes before any report, so a resume reports nothing twice
        let raw_args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        let has_named = raw_args.iter().any(|&a| t.kind(a) == K::NamedArg);
        let trailing_last_block = raw_args.last().is_some_and(|&a| {
            matches!(t.kind(a), K::Block | K::Closure | K::MoveClosure)
        }) && h.params.len() >= 2
            && !raw_args.iter().any(|&a| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).map(|tok| self.tokens.get_identifier(tok))
                        == Some(h.params.last().unwrap().name)
            })
            && (has_named
                || (raw_args.len() < h.params.len()
                    && h.params.last().is_some_and(|p| p.default.is_none() && p.default_val.is_none())));
        let main_raw = if trailing_last_block { &raw_args[..raw_args.len() - 1] } else { raw_args.as_slice() };
        let mut positional = SmallVec::<[(NodeId, Val); 4]>::new();
        let mut named = SmallVec::<[(NodeId, NodeId, Val); 2]>::new();
        for &a in main_raw {
            if t.kind(a) == K::NamedArg {
                let v = t.child(a, 1);
                match self.arg_value(a) {
                    Ok(val) => named.push((t.child(a, 0), v, val)),
                    Err(visit) => return visit,
                }
            } else {
                match self.arg_value(a) {
                    Ok(val) => positional.push((a, val)),
                    Err(visit) => return visit,
                }
            }
        }
        let trailing_arg = if trailing_last_block {
            let a = *raw_args.last().unwrap();
            match self.arg_value(a) {
                Ok(val) => Some((a, val)),
                Err(visit) => return visit,
            }
        } else {
            None
        };
        for &(node, _) in &positional {
            if t.kind(node) == K::Spread {
                return self.report(
                    node,
                    Problem::Arguments("cannot spread `...` into a non-variadic function".into())
                        .help(self.signature_help(f)),
                );
            }
        }
        if positional.len() > h.params.len() {
            let what = format!("at most {} argument(s), not {}", h.params.len(), positional.len());
            return self.report(n, Problem::Arguments(what).help(self.signature_help(f)));
        }
        let mut failed = false;
        for (i, p) in h.params.iter().enumerate() {
            let arg = if trailing_arg.is_some() && i + 1 == h.params.len() {
                trailing_arg
            } else {
                positional.get(i).copied().or_else(|| {
                    named
                        .iter()
                        .find(|(name, ..)| self.tokens.get_identifier(t.token(*name).expect("a name")) == p.name)
                        .map(|&(_, v, val)| (v, val))
                })
            };
            match arg {
                Some((node, val)) => {
                    if self.s.well_known.gpu_launch.contains(&f)
                        && matches!(self.s.types.get(p.ty), Type::Fn { .. } | Type::SomeFn { .. })
                    {
                        let inner = self.unwrap_closure(node);
                        self.walk.gpu_closures.insert(inner);
                    }
                    match self.fit_call_arg_with_mode(node, val, p.ty, p.mode) {
                    Ok(()) => {
                        if let Err(v) = self.check_call_arg_mode(n, node, p.mode, p.ty, false) {
                            match v {
                                Visit::Wait(_) | Visit::Blocked => return v,
                                _ => failed = true,
                            }
                        }
                    }
                    // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                    Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return v,
                    Err(_) => failed = true,
                    }
                }
                None if p.default.is_some() || p.default_val.is_some() => {}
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
        if let Err(v) = self.check_callee(n, f) {
            return v;
        }
        if h.result_bound.is_some() {
            if let Some(ty) = self.s.opaque_returns.get(&f).map(|r| *r) {
                return Visit::Done(ty);
            }
            let key = self.stages.key(crate::units::UnitId::Entity(f), crate::units::EntityStage::Body);
            let (done, failed) = self.stages.status(key);
            if !done && !failed {
                return Visit::Wait(key);
            }
            return Visit::Done(
                self.s.opaque_returns.get(&f).map(|r| *r).unwrap_or_else(|| self.s.types.error()),
            );
        }
        Visit::Done(h.result.unwrap_or_else(|| self.unit()))
    }

    /// `Tr.m(a, b)`: `m`, which the trait `tr` requires or provides, of `a`'s type, with every argument as written (the
    /// first is the receiver). It names which trait's `m` is meant when two traits use one name.
    fn trait_call(&mut self, n: NodeId, tr: EntityId, base: NodeId, field: NodeId, name: IdentifierId) -> Visit {
        let t = self.tree;
        let h = match self.header(tr) {
            Ok(Header::Trait(h)) => h,
            Ok(_) => return Visit::Error,
            Err(v) => return v,
        };
        if !h.required.iter().any(|r| r.name == name) && !h.provided.contains(&name) {
            let ty = self.s.entities.nominal_type(tr, &self.s.types);
            let p = self.no_field_problem(ty, name);
            return self.report(field, p);
        }
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        let Some(&first) = args.first() else {
            let what = format!("its receiver first: `{}.{}(x, ...)`", self.text(base), self.s.stores.identifiers().get(name));
            return self.report(n, Problem::Arguments(what));
        };
        let recv = match self.value(first).and_then(|v| self.settle(first, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let methods = match self.methods(recv, name) {
            Ok(m) => m,
            Err(v) => return v,
        };
        self.overload_methods(n, CalleeDesc::Static(base, name), &methods, &args)
    }

    /// Flattens a dot-separated identifier chain (`a.b.c`) into `(root_node, [a, b, c])`.
    fn flatten_member_path(&self, mut node: NodeId) -> Option<(NodeId, SmallVec<[IdentifierId; 4]>)> {
        let t = self.tree;
        let mut segs = SmallVec::<[IdentifierId; 4]>::new();
        loop {
            match t.kind(node) {
                K::Name => {
                    let tok = t.token(node)?;
                    segs.push(self.tokens.get_identifier(tok));
                    segs.reverse();
                    return Some((node, segs));
                }
                K::Member => {
                    let (base, field) = t.children2(node);
                    let tok = t.token(field)?;
                    segs.push(self.tokens.get_identifier(tok));
                    node = base;
                }
                _ => return None,
            }
        }
    }

    /// Resolves a fully-qualified package module path (`std.core.simd`) directly against workspace
    /// packages when the root identifier (`std`) is not shadowed by a local or imported name.
    fn resolve_package_module_path(&mut self, node: NodeId) -> Result<Option<FileId>, Visit> {
        let Some((root, segs)) = self.flatten_member_path(node) else {
            return Ok(None);
        };
        let root_id = segs[0];
        if self.tree.local(root_id, root).is_some() {
            return Ok(None);
        }
        match self.lookup_module(root_id) {
            Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
            Lookup::Found(_) | Lookup::Ambiguous(_) => return Ok(None),
            Lookup::Missing => {}
        }
        let ids = self.s.stores.identifiers();
        let Some(pkg) = self.s.sources.package_named(ids.get(root_id)) else {
            return Ok(None);
        };
        if segs.len() == 1 {
            let m = self
                .s
                .sources
                .module(pkg, "module")
                .or_else(|| self.s.sources.module(pkg, "lib"))
                .or_else(|| self.s.sources.module(pkg, self.s.sources.package_name(pkg)));
            return Ok(m);
        }
        let mut full = String::new();
        for (i, &seg) in segs[1..].iter().enumerate() {
            if i > 0 {
                full.push('.');
            }
            full.push_str(ids.get(seg));
        }
        Ok(self.s.sources.module(pkg, &full))
    }

    /// True when `node` (`std.core` or `std.core.simd`) is an intermediate module/directory prefix
    /// inside an outer `K::Member` (`std.core.simd.zeroVec`).
    pub(super) fn is_package_module_prefix(&mut self, node: NodeId) -> Result<bool, Visit> {
        let Some(parent) = self.parent(node) else {
            return Ok(false);
        };
        let t = self.tree;
        if t.kind(parent) != K::Member || t.child(parent, 0) != node {
            return Ok(false);
        }
        let Some((root, segs)) = self.flatten_member_path(node) else {
            return Ok(false);
        };
        let root_id = segs[0];
        if t.local(root_id, root).is_some() {
            return Ok(false);
        }
        match self.lookup_module(root_id) {
            Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
            Lookup::Found(_) | Lookup::Ambiguous(_) => return Ok(false),
            Lookup::Missing => {}
        }
        let ids = self.s.stores.identifiers();
        let Some(pkg) = self.s.sources.package_named(ids.get(root_id)) else {
            return Ok(false);
        };
        if segs.len() == 1 {
            return Ok(true);
        }
        let mut prefix = String::new();
        for (i, &seg) in segs[1..].iter().enumerate() {
            if i > 0 {
                prefix.push('.');
            }
            prefix.push_str(ids.get(seg));
        }
        Ok(self.s.sources.has_module_prefix(pkg, &prefix))
    }

    /// Resolves a module path expression (`m`, nested `a.b`, or full package path `std.core.simd`)
    /// to its target [`FileId`].
    pub(super) fn resolve_module_path(&mut self, node: NodeId) -> Result<Option<FileId>, Visit> {
        let t = self.tree;
        let direct = match t.kind(node) {
            K::Name => {
                let Some(tok) = t.token(node) else { return Ok(None) };
                let id = self.tokens.get_identifier(tok);
                if t.local(id, node).is_some() {
                    return Ok(None);
                }
                match self.lookup_module(id) {
                    Lookup::Found(ids) if ids.len() == 1 => match self.s.entities.get(ids[0]).kind {
                        EntityKind::Import(Import::Module(m)) => Ok(Some(m)),
                        _ => Ok(None),
                    },
                    Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
                    _ => Ok(None),
                }
            }
            K::Member => {
                let (base, field) = t.children2(node);
                let Some(parent_mod) = self.resolve_module_path(base)? else {
                    return self.resolve_package_module_path(node);
                };
                let Some(at) = t.token(field) else { return Ok(None) };
                let name = self.tokens.get_identifier(at);
                match offered(&self.s.sources, &self.s.entities, parent_mod, name, self.walk.file) {
                    Offered::Found(ids) if ids.len() == 1 => match self.s.entities.get(ids[0]).kind {
                        EntityKind::Import(Import::Module(m)) => Ok(Some(m)),
                        _ => Ok(None),
                    },
                    Offered::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }?;
        if direct.is_some() {
            return Ok(direct);
        }
        self.resolve_package_module_path(node)
    }

    /// `m.f(a, b)`: calls a function, overloaded function set, type constructor, or trait exported by module `m`.
    fn module_call(&mut self, n: NodeId, callee: NodeId, field: NodeId, m: FileId, name: IdentifierId) -> Visit {
        let s = self.s;
        match offered(&s.sources, &s.entities, m, name, self.walk.file) {
            Offered::Found(ids) if ids.len() == 1 => self.call_entity(n, callee, ids[0]),
            Offered::Found(ids) => {
                let candidates: SmallVec<[EntityId; 4]> = ids
                    .into_iter()
                    .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                    .collect();
                if candidates.is_empty() {
                    let text = self.text(callee);
                    return self.report(callee, Problem::NotCallable(text));
                }
                self.overloaded_call(n, &candidates)
            }
            Offered::Wait(w) => Visit::Wait(self.declared_key(w)),
            Offered::Private(vis) => {
                let fname = s.stores.identifiers().get(name).to_string();
                let scope = match vis {
                    crate::units::entity::Visibility::File => "file",
                    _ => "package",
                };
                self.report(field, Problem::PrivateField(format!("`{fname}` is private to its {scope}")))
            }
            Offered::Missing => {
                let suggestion = suggest_offered(&s.sources, &s.entities, m, name, self.walk.file);
                let fname = s.stores.identifiers().get(name).to_string();
                self.report(field, Problem::Fold(FoldProblem::UnknownName { name: fname, suggestion }))
            }
        }
    }

    /// `Shape.circle(r)`: a variant with its payload. `a.f(x)`: a method call, the module's `f` with `a` first.
    fn member_call(&mut self, n: NodeId, callee: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = t.children2(callee);
        let Some(at) = t.token(field) else { return Visit::Error };
        let name = self.tokens.get_identifier(at);
        match self.resolve_module_path(base) {
            Ok(Some(m)) => return self.module_call(n, callee, field, m, name),
            Err(v) => return v,
            Ok(None) => {}
        }
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match self.lookup_module(base_id) {
                    Lookup::Found(ids)
                        if ids.len() == 1
                            && matches!(s.entities.get(ids[0]).kind, EntityKind::Enum | EntityKind::Struct | EntityKind::Union) =>
                    {
                        let e = ids[0];
                        let ty = s.entities.nominal_type(e, &s.types);
                        // a generic whose parameters all have defaults, written bare, is its default instance:
                        // `Vec2.zero()` is `Vec2(f32).zero()`
                        if crate::types::header::param_defaults(s, e).is_some() {
                            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                            let inst = match folder.with_defaults(ty) {
                                Ok(t) => t,
                                Err(Stop::Wait(k)) => return Visit::Wait(k),
                                Err(_) => return Visit::Error,
                            };
                            let statics = match self.methods(inst, name) {
                                Ok(m) => m,
                                Err(v) => return v,
                            };
                            if !statics.is_empty() {
                                let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                                return self.overload_methods(n, CalleeDesc::Static(base, name), &statics, &args);
                            }
                        }
                        // a static member: `Point.origin()`
                        let statics = match self.methods(ty, name) {
                            Ok(m) => m,
                            Err(v) => return v,
                        };
                        if !statics.is_empty() {
                            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                            return self.overload_methods(n, CalleeDesc::Static(base, name), &statics, &args);
                        }
                        // Static member on a generic extension (`Box.empty()` where `extend Box($T) { empty :: fn() -> Self }`):
                        // defer type parameter binding to the expected return type (or report NeedsType at statement boundary).
                        let generic_statics = match self.static_generic_methods(e, name) {
                            Ok(m) => m,
                            Err(v) => return v,
                        };
                        if !generic_statics.is_empty() {
                            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                            let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
                            for &a in &args {
                                match self.arg_value(a) {
                                    Ok(v) => vals.push((a, v)),
                                    Err(v) => return v,
                                }
                            }
                            // Eagerly resolve when concrete argument types already determine every extension binder
                            // (e.g. `Ptr.of(pt)`, `Slice.fromRaw(p, n)`), while keeping `Visit::Soft` for
                            // return-type-driven calls like `Box.empty()` or untyped literals like `Box.new(42)`.
                            let has_named = args.iter().any(|&a| t.kind(a) == K::NamedArg);
                            let all_typed = !vals.is_empty()
                                && !has_named
                                && vals.iter().all(|&(_, v)| matches!(v, Val::Typed(_)));
                            if all_typed {
                                let mut eager: SmallVec<[super::Method; 4]> = SmallVec::new();
                                let mut all_bound = true;
                                for &(f, ext, _, nb) in &generic_statics {
                                    let h = match self.header(f) {
                                        Ok(Header::Function(h)) => h,
                                        Ok(_) => {
                                            all_bound = false;
                                            break;
                                        }
                                        Err(v) => return v,
                                    };
                                    let mut ext_binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, nb);
                                    for (p, &(_, v)) in h.params.iter().zip(vals.iter()) {
                                        if let Val::Typed(at) = v {
                                            crate::types::subst::unify(self.s, p.ty, at, ext, &mut ext_binds);
                                        }
                                    }
                                    if let Some(ext_args) =
                                        ext_binds.into_iter().collect::<Option<SmallVec<[CtValue; 2]>>>()
                                    {
                                        eager.push(super::Method { f, inst: Some((ext, ext_args)) });
                                    } else {
                                        all_bound = false;
                                        break;
                                    }
                                }
                                if all_bound && !eager.is_empty() {
                                    return self.overload_methods(n, CalleeDesc::Static(base, name), &eager, &args);
                                }
                            }
                            let candidates = generic_statics
                                .into_iter()
                                .map(|(f, ext, target, nb)| {
                                    (f, Some(super::DeferredExt::Unbound { ext, target, nb }))
                                })
                                .collect();
                            self.walk.deferred_calls.insert(
                                n,
                                super::DeferredCall { what: CalleeDesc::Static(base, name), candidates, args: vals },
                            );
                            return Visit::Soft;
                        }
                        if s.entities.get(e).kind != EntityKind::Enum {
                            let p = self.no_field_problem(ty, name);
                            return self.report(field, p);
                        }
                        if let Ok(Header::Enum(h)) = self.header(e)
                            && !h.params.is_empty()
                        {
                            let Some(variant) = h.variants.iter().find(|v| v.name == name) else {
                                let (vname, suggestion) = self.no_variant(e, name);
                                let tname = self.ty_name(ty);
                                return self.report(field, Problem::NoVariant { name: vname, ty: tname, suggestion });
                            };
                            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                            let mut vals: SmallVec<[Val; 4]> = SmallVec::new();
                            for &a in &args {
                                match self.arg_value(a) {
                                    Ok(v) => vals.push(v),
                                    Err(v) => return v,
                                }
                            }
                            let mut binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, h.params.len());
                            for (&p_ty, &val) in variant.payload.iter().zip(&vals) {
                                if let Val::Typed(at) = val {
                                    crate::types::subst::unify(self.s, p_ty, at, e, &mut binds);
                                }
                            }
                            if let Some(bound_args) =
                                binds.into_iter().collect::<Option<SmallVec<[CtValue; 4]>>>()
                            {
                                let inst_ty = s.types.intern(Type::Nominal {
                                    entity: e,
                                    args: bound_args.into_vec().into_boxed_slice(),
                                });
                                self.side.set(base, NodeState::Done, Some(s.types.type_type()));
                                return match self.payload_call(n, inst_ty, field, name) {
                                    Ok(()) => Visit::Done(inst_ty),
                                    Err(v) => v,
                                };
                            }
                            return self.unchecked(n, "a variant of a generic enum named without its arguments");
                        }
                        self.side.set(base, NodeState::Done, Some(s.types.type_type()));
                        return match self.payload_call(n, ty, field, name) {
                            Ok(()) => Visit::Done(ty),
                            Err(v) => v,
                        };
                    }
                    // `Add.add(a, b)`: the member the trait names, of the first argument's type (Rust's `Add::add(a, b)`)
                    Lookup::Found(ids) if ids.len() == 1 && crate::types::traits::is_trait(s.entities.get(ids[0]).kind) => {
                        return self.trait_call(n, ids[0], base, field, name);
                    }
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => {}
                }
            }
        }
        // Explicit generic type / type-alias / `within` / `Self` static call or enum variant constructor:
        // `Box(i32).empty()`, `Option(i32).some(42)`, `NonZero(u32).newUnchecked(5)`, `NZ.newUnchecked(5)`,
        // `(u32 within 1..=10).holds(x)`, `Self.holds(x)`.
        // Exclude runtime local/parameter names whose value happens to have type `type` (e.g. `self.show()` in `extend type`),
        // while still treating compile-time `$U: type` parameters (`K::Binder`/`K::BakeBinder`) as static type receivers (`U.from(self)`).
        let is_runtime_local_name = t.kind(base) == K::Name
            && t.token(base).is_some_and(|at| {
                let Some(decl) = t.local(self.tokens.get_identifier(at), base) else {
                    return false;
                };
                !(t.kind(decl) == K::Const
                    || (t.kind(decl) == K::Param && matches!(t.kind(t.child(decl, 2)), K::Binder | K::BakeBinder)))
            });
        if !is_runtime_local_name
            && let Ok(Val::Typed(base_v)) = self.value(base)
            && base_v == self.s.types.type_type()
        {
            let target_ty = match self.fold_type(base) {
                Ok(ty) => ty,
                Err(v) => return v,
            };
            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
            if self.is_open(target_ty) {
                for &a in &args {
                    let arg = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                    match self.arg_value(arg) {
                        Ok(_) => {}
                        Err(v) => return v,
                    }
                }
                return Visit::Done(self.s.types.deferred());
            }
            // Collect defining files of nominal argument types (e.g. `UserId` in `i64.from(user_id)`) so
            // extensions on foreign/primitive destination types written in the source type's module are visible.
            let mut extra_files: SmallVec<[FileId; 2]> = SmallVec::new();
            for &a in &args {
                let arg = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                if let Ok(Val::Typed(aty)) = self.arg_value(arg)
                    && let Type::Nominal { entity, .. } = self.s.types.get(aty)
                {
                    let af = self.s.entities.get(*entity).file;
                    if !extra_files.contains(&af) {
                        extra_files.push(af);
                    }
                }
            }
            let statics = match self.methods_with_extra_files(target_ty, name, &extra_files) {
                Ok(m) => m,
                Err(v) => return v,
            };
            if !statics.is_empty() {
                // Compile-time range check when constructing a concrete `T within lo..=hi` via `newUnchecked`
                // with a compile-time known constant (e.g. `NonZero(u32).newUnchecked(0)`).
                if let Some((_, range, signed)) = crate::types::ty::within_range(self.s, target_ty)
                    && self.s.stores.identifiers().get(name) == "newUnchecked"
                    && args.len() == 1
                {
                    let arg0 = if t.kind(args[0]) == K::NamedArg { t.child(args[0], 1) } else { args[0] };
                    // Resolve the argument first so named constants (`ZERO :: 0`) have their entity resolution.
                    let _ = self.value(arg0);
                    if let Some(k) = self.const_int_expr(arg0)
                        && !crate::types::ty::i128_to_pattern(k, range.bits, signed).is_some_and(|p| range.holds(p))
                    {
                        let ty_str = self.ty_name(target_ty);
                        let p = Problem::DoesntFit { value: k.to_string(), ty: ty_str };
                        let p = match self.range_help(target_ty) {
                            Some(h) => p.help(h),
                            None => p,
                        };
                        return self.report(arg0, p);
                    }
                }
                return self.overload_methods(n, CalleeDesc::Static(base, name), &statics, &args);
            }
            if let Type::Nominal { entity, .. } = *self.s.types.get(target_ty)
                && self.s.entities.get(entity).kind == EntityKind::Enum
            {
                return match self.payload_call(n, target_ty, field, name) {
                    Ok(()) => Visit::Done(target_ty),
                    Err(v) => v,
                };
            }
            let p = self.no_field_problem(target_ty, name);
            return self.report(field, p);
        }
        // a method: its type's extensions' members of that name, else the functions of that name in scope; the receiver
        // first
        let s = self.s;
        let receiver = match self.value(base) {
            Ok(Val::Typed(t)) => Some(t),
            Ok(v @ (Val::DeferredCall(_) | Val::Char(_) | Val::Int(_) | Val::BigInt(_) | Val::Real(_))) => {
                match self.settle(base, v) {
                    Ok(t) => Some(t),
                    Err(v) => return v,
                }
            }
            Ok(_) => None,
            Err(v) => return v,
        };
        // `x.asDyn(Trait)` / `x.asDyn(Container)` / `x.asDyn()`: explicit dynamic coercion (section 20)
        if let Some(recv) = receiver
            && s.stores.identifiers().get(name) == "asDyn"
        {
            let call_args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
            if call_args.len() <= 1 {
                return self.as_dyn_call(n, recv, call_args.first().copied());
            }
        }
        // `w.method(\.write)` / `w.fieldOffset(\.name)` on compile-time `Witness(T, Tr)`
        if let Some(recv) = receiver {
            let call_args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
            match self.witness_method_call(n, recv, name, &call_args) {
                Ok(Some(res_ty)) => return Visit::Done(res_ty),
                Ok(None) => {}
                Err(v) => return v,
            }
        }
        // `self.writeFn(self, bytes)`: a field that holds a function is called with the arguments as written.
        // Skip the field scan in O(1) for the ~99% of types/structs that have no function or `using` fields.
        if let Some(recv) = receiver {
            let may_have_fn_field = match self.record_of(recv) {
                Ok(Some((_, h, _))) => h.has_fn_field,
                Ok(None) => false,
                Err(v) => return v,
            };
            if may_have_fn_field {
                match self.field_type(recv, name) {
                    Ok(Some(fty)) if matches!(self.s.types.get(fty), Type::Fn { .. } | Type::SomeFn { .. }) => {
                        self.side.set(callee, NodeState::Done, Some(fty));
                        return self.call_of_type(n, field, fty);
                    }
                    Err(v) => return v,
                    _ => {}
                }
            }
            // Fast path: cached single non-generic plain method call with positional args (e.g. `q.sum()`),
            // skipping `SmallVec<Method>` clone and full overload/Fit resolution.
            if let Some(hit) = self.caches.methods.get(&(self.walk.file, recv, name))
                && hit.len() == 1
                && hit[0].inst.is_none()
            {
                let f = hit[0].f;
                if let Ok(Header::Function(h)) = self.header(f)
                    && h.is_plain
                    && !h.params.is_empty()
                {
                    let mut arg_vals = SmallVec::<[(NodeId, Val); 4]>::new();
                    let mut fast_ok = self.fits(Val::Typed(recv), h.params[0].ty);
                    if fast_ok {
                        for a in t.nodes(n).skip(1) {
                            if t.kind(a) == K::NamedArg {
                                fast_ok = false;
                                break;
                            }
                            match self.arg_value(a) {
                                Ok(v) => arg_vals.push((a, v)),
                                Err(v) => return v,
                            }
                        }
                    }
                    if fast_ok
                        && arg_vals.len() + 1 == h.params.len()
                        && arg_vals.iter().zip(&h.params[1..]).all(|(&(_, v), p)| self.fits_for_mode(v, p.ty, p.mode))
                    {
                        self.side.resolve(n, Resolution::Entity(f));
                        if let Err(v) = self.check_call_arg_mode(n, base, h.params[0].mode, h.params[0].ty, true) {
                            return v;
                        }
                        for (&(node, v), p) in arg_vals.iter().zip(&h.params[1..]) {
                            if !matches!(v, Val::Typed(t) if t == p.ty)
                                && let Err(v) = self.fit_call_arg_with_mode(node, v, p.ty, p.mode)
                            {
                                return v;
                            }
                            if let Err(v) = self.check_call_arg_mode(n, node, p.mode, p.ty, false) {
                                return v;
                            }
                        }
                        if let Err(v) = self.check_callee(n, f) {
                            return v;
                        }
                        return Visit::Done(h.result.unwrap_or_else(|| self.unit()));
                    }
                }
            }
        }
        let methods = match receiver.map(|t| self.methods(t, name)) {
            Some(Ok(m)) => m,
            Some(Err(v)) => return v,
            None => SmallVec::new(),
        };
        // a generic body's binder (`self: A` in `extend $A where Allocator(A)`) answered only by blanket extensions: its
        // bound's own requirement of that name is not among them, so the instance, which sees both, picks (by result too)
        if self.instance.is_none()
            && receiver.is_some_and(|r| matches!(s.types.get(r), Type::Param { .. }))
            && !methods.is_empty()
            && methods.iter().all(|m| {
                s.entities.get(m.f).owner.is_some_and(|x| {
                    matches!(s.entities.header(x), Some(Header::Extension { target, .. }) if matches!(s.types.get(*target), Type::Param { .. }))
                })
            })
        {
            return Visit::Done(s.types.deferred());
        }
        // Auto-deref through `Deref` / `UnsafeDeref` (own methods win first, then step through target's methods).
        if methods.is_empty()
            && let Some(recv_ty) = receiver
        {
            let first_step = match self.deref_step(recv_ty) {
                Ok(s) => s,
                Err(v) => return v,
            };
            if first_step.is_some() {
                let mut cur_ty = recv_ty;
                let mut raw_steps = SmallVec::<[(TypeId, crate::types::traits::DerefStep); 2]>::new();
                let mut found_methods = SmallVec::<[super::Method; 4]>::new();
                for _ in 0..super::DEREF_STEPS {
                    let step = match self.deref_step(cur_ty) {
                        Ok(Some(st)) => st,
                        Ok(None) => break,
                        Err(v) => return v,
                    };
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "calling a method through an `@unsafe` `Deref` type accesses memory the compiler can't check";
                        return match self.needs_unsafe::<TypeId>(n, "reading through a pointer", help) {
                            Ok(t) => Visit::Done(t),
                            Err(v) => v,
                        };
                    }
                    raw_steps.push((cur_ty, step));
                    cur_ty = step.target;
                    let ms = match self.methods(cur_ty, name) {
                        Ok(m) => m,
                        Err(v) => return v,
                    };
                    if !ms.is_empty() {
                        found_methods = ms;
                        break;
                    }
                }
                let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
                vals.push((base, Val::Typed(cur_ty)));
                for a in t.nodes(n).skip(1) {
                    match self.arg_value(a) {
                        Ok(v) => vals.push((a, v)),
                        Err(v) => return v,
                    }
                }
                let r = if found_methods.is_empty() {
                    let candidates: SmallVec<[EntityId; 4]> = match self.lookup_module(name) {
                        Lookup::Found(ids) => ids
                            .into_iter()
                            .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                            .collect(),
                        Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                        _ => SmallVec::new(),
                    };
                    self.resolve_vals(n, CalleeDesc::Method(name), &candidates, &vals)
                } else {
                    self.resolve_methods(n, CalleeDesc::Method(name), &found_methods, &vals)
                };
                let ret_ty = match r {
                    Ok(t) => t,
                    Err(v) => return v,
                };
                // Choose `Read`, `Mut`, or `Move` deref steps based on the resolved method's `self` mode.
                let self_mode = match self.side.res(n) {
                    Resolution::Entity(f) => match self.header(f) {
                        Ok(Header::Function(h)) => h.params.first().map_or(crate::types::header::Mode::In, |p| p.mode),
                        _ => crate::types::header::Mode::In,
                    },
                    _ => crate::types::header::Mode::In,
                };
                let mut plan_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
                match self_mode {
                    crate::types::header::Mode::Inout => {
                        for (i, (src_ty, step)) in raw_steps.iter().enumerate() {
                            if !step.can_mut {
                                let tname = self.ty_name(*src_ty);
                                let help = format!("`{tname}` only supports read-only `Deref`, not `.inout` mutable deref");
                                return self.report(n, Problem::NotAssignable(self.text(base)).help(help));
                            }
                            if step.is_unsafe && !self.in_unsafe(n) {
                                let help = "calling a mutating method through an `@unsafe` `Deref` type requires `unsafe`";
                                return match self.needs_unsafe::<TypeId>(n, "mutating through a pointer", help) {
                                    Ok(t) => Visit::Done(t),
                                    Err(v) => v,
                                };
                            }
                            if i == 0
                                && step.mut_requires_inout_self
                                && let Err(v) = self.place_in(base, super::record::PlaceCtx::Assign)
                            {
                                return v;
                            }
                            plan_steps.push(step.action(super::side::DerefUseMode::Mut));
                        }
                    }
                    crate::types::header::Mode::Move => {
                        let target_copy = cur_ty != self.s.types.deferred()
                            && crate::types::header::is_copy(self.s, cur_ty);
                        if !target_copy {
                            for (src_ty, step) in &raw_steps {
                                if !step.can_move {
                                    let tname = self.ty_name(*src_ty);
                                    return self.report(
                                        n,
                                        Problem::BadArgMode(format!(
                                            "cannot call `move self` method through `{tname}`"
                                        ))
                                        .help(format!(
                                            "allow `.move` in `{tname}`'s `Deref.deref` (`fn($m self) -> m T`) to consume it via auto-deref"
                                        )),
                                    );
                                }
                                plan_steps.push(step.action(super::side::DerefUseMode::Move));
                            }
                        } else {
                            for (_, step) in &raw_steps {
                                plan_steps.push(step.action(super::side::DerefUseMode::Read));
                            }
                        }
                    }
                    _ => {
                        for (_, step) in &raw_steps {
                            plan_steps.push(step.action(super::side::DerefUseMode::Read));
                        }
                    }
                }
                self.side.set_deref_plan(n, super::side::DerefPlan { steps: plan_steps });
                return Visit::Done(ret_ty);
            }
        }
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        args.push(base);
        for a in t.nodes(n).skip(1) {
            args.push(a);
        }
        if !methods.is_empty() {
            // Explicit `extend` methods take precedence when one fits `args`; if none fits on a
            // `DynDispatch(Tr)` receiver (e.g. `extend Dyn(Allocator)` adds typed `alloc`/`free`
            // overloads alongside `Allocator`'s vtable methods), fall through to virtual dispatch.
            if let Some(recv) = receiver {
                let is_dyn = match self.dyn_container_info_cached(recv) {
                    Ok(Some(i)) => i.dyn_data.is_some() && i.dyn_vtable.is_some(),
                    Ok(None) => false,
                    Err(v) => return v,
                };
                if is_dyn {
                    // Explicit container extensions (`extend Dyn(Tr)`) take precedence over vtable dispatch,
                    // whereas blanket extensions (`extend $T where Tr(T)`) provide defaults for concrete types
                    // and must NOT shadow virtual dispatch on `Dyn(Tr)`!
                    let container_methods: SmallVec<[Method; 4]> = methods
                        .iter()
                        .filter(|m| {
                            let is_blanket = s.entities.get(m.f).owner.is_some_and(|ext| {
                                matches!(
                                    s.entities.header(ext),
                                    Some(crate::types::header::Header::Extension { target, .. })
                                        if matches!(s.types.get(*target), Type::Param { .. })
                                )
                            });
                            !is_blanket
                        })
                        .cloned()
                        .collect();
                    let container_fits = if container_methods.is_empty() {
                        false
                    } else {
                        match self.any_method_fits(n, &container_methods, &args) {
                            Ok(b) => b,
                            Err(v) => return v,
                        }
                    };
                    if !container_fits {
                        match self.dyn_method_call(n, base, recv, field, name, &args[1..]) {
                            Ok(Some(ret_ty)) => return Visit::Done(ret_ty),
                            Ok(None) => {}
                            Err(v) => return v,
                        }
                    }
                }
            }
            return self.overload_methods(n, CalleeDesc::Method(name), &methods, &args);
        }
        // Virtual dispatch through `DynDispatch(Tr)` when no explicit method on the container matched
        if let Some(recv) = receiver {
            match self.dyn_method_call(n, base, recv, field, name, &args[1..]) {
                Ok(Some(ret_ty)) => return Visit::Done(ret_ty),
                Ok(None) => {}
                Err(v) => return v,
            }
        }
        let candidates: SmallVec<[EntityId; 4]> = match self.lookup_module(name) {
            Lookup::Found(ids) => ids
                .into_iter()
                .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                .collect(),
            Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
            _ => SmallVec::new(),
        };
        self.overload(n, CalleeDesc::Method(name), &candidates, &args)
    }

    /// Whether `n` is a path into the compiler's builtins (`builtin.integer.spec`): its first name is a
    /// `use @compiler(builtin)`.
    pub(super) fn is_builtin_path(&mut self, n: NodeId) -> Result<bool, Visit> {
        let t = self.tree;
        let mut root = n;
        while t.kind(root) == K::Member {
            root = t.child(root, 0);
        }
        if root == n || t.kind(root) != K::Name {
            return Ok(false);
        }
        let id = self.tokens.get_identifier(t.token(root).expect("a name"));
        if t.local(id, root).is_some() {
            return Ok(false);
        }
        match self.lookup_module(id) {
            Lookup::Found(ids) => Ok(ids.len() == 1
                && self.s.entities.get(ids[0]).kind == EntityKind::Import(Import::Compiler)),
            Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
            _ => Ok(false),
        }
    }

    /// Checks `builtin.integer.{assume, baseValue, holds}` and compile-time `builtin.{integer,float,mask,index,array,ptr,memref,never}.*`
    /// calls so their arguments are visited and resolved in the side table for desugaring and VM lowering.
    fn check_builtin_integer(&mut self, n: NodeId, callee: NodeId) -> Option<Visit> {
        let t = self.tree;
        if t.kind(callee) != K::Member {
            return None;
        }
        let parent = t.child(callee, 0);
        if t.kind(parent) != K::Member || t.kind(t.child(parent, 0)) != K::Name {
            return None;
        }
        let c = &self.s.common;
        let ns = self.tokens.get_identifier(t.token(t.child(parent, 1))?);
        let op = self.tokens.get_identifier(t.token(t.child(callee, 1))?);
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        if ns == c.integer {
            if op == c.assume || op == c.holds {
                let &[_, val_node] = args.as_slice() else {
                    return Some(Visit::Soft);
                };
                // the range it states is taken without a check when safety checks are off, like `newUnchecked`, which is this
                if op == c.assume && !self.in_unsafe(n) {
                    let help = "a value outside the range is undefined behaviour; `.to(T)` converts with a check";
                    if let Err(v) = self.needs_unsafe::<()>(n, "`builtin.integer.assume`", help) {
                        return Some(v);
                    }
                }
                if let Err(v) = self.value(val_node) {
                    return Some(v);
                }
                if op == c.holds {
                    return Some(match self.default_type(super::DefaultType::Bool) {
                        Ok(b) => Visit::Done(b),
                        Err(v) => v,
                    });
                }
                return Some(Visit::Soft);
            }
            if op == c.base_value {
                let &[val_node] = args.as_slice() else {
                    return Some(Visit::Soft);
                };
                if let Err(v) = self.value(val_node) {
                    return Some(v);
                }
                return Some(Visit::Soft);
            }
        }
        let is_type_builtin = (ns == c.integer && (op == c.is || op == c.base || op == c.spec || op == c.make))
            || (ns == c.float && (op == c.is || op == c.spec || op == c.make))
            || (ns == c.mask && (op == c.is || op == c.lanes || op == c.scalable || op == c.make))
            || (ns == c.index && op == c.make)
            || ((ns == c.array || ns == c.ptr || ns == c.memref || ns == c.never) && op == c.make);
        if !is_type_builtin {
            return None;
        }
        let usize_ty = self.s.types.intern(Type::Index { signed: false });
        let bool_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
        for &a in &args {
            if t.kind(a) == K::ImplicitMember {
                continue;
            }
            if t.kind(a) == K::Int {
                if let Err(v) = self.expect(a, usize_ty) {
                    return Some(v);
                }
            } else if let Err(v) = self.value(a) {
                return Some(v);
            }
        }
        if op == c.is || (ns == c.mask && op == c.scalable) {
            return Some(Visit::Done(bool_ty));
        }
        if ns == c.mask && op == c.lanes {
            return Some(Visit::Done(usize_ty));
        }
        if op == c.make || (ns == c.integer && op == c.base) {
            return Some(Visit::Done(self.s.types.type_type()));
        }
        Some(Visit::Soft)
    }

    /// Checks `builtin.assert(cond, msg?, ...)` (returns `()`) and `builtin.panic(msg?, ...)` (returns `never`).
    /// `pre c`: a `bool` the caller owes.
    pub(super) fn pre(&mut self, n: NodeId) -> Visit {
        let bool_ty = match self.default_type(super::DefaultType::Bool) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        match self.expect(self.tree.child(n, 0), bool_ty) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// `decreases e` or `increases e to n`: unsigned integers. One that goes down has a least value, one that goes up is given a
    /// most, so neither can go on for ever.
    pub(super) fn measure(&mut self, n: NodeId) -> Visit {
        let parts: SmallVec<[NodeId; 2]> = self.tree.nodes(n).collect();
        self.measured(&parts)
    }

    pub(super) fn measured(&mut self, parts: &[NodeId]) -> Visit {
        let Some(&e) = parts.first() else { return Visit::Error };
        let value = match self.value(e) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let ty = match self.settle(e, value) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        use crate::types::ty::Type;
        if !matches!(self.s.types.get(ty), Type::Int { signed: false, lanes: 1, .. } | Type::Index { signed: false }) {
            let shown = self.ty_name(ty);
            return self.report(e, Problem::Measure(shown));
        }
        if let Some(&bound) = parts.get(1)
            && self.tree.kind(bound) != K::None
            && let Err(v) = self.expect(bound, ty)
        {
            return v;
        }
        Visit::Done(self.unit())
    }

    /// `post c`: a `bool` the function owes. It is checked after the body has run, so it cannot name a parameter the body was given
    /// by `move` (it may be gone by then).
    pub(super) fn post(&mut self, n: NodeId) -> Visit {
        let bool_ty = match self.default_type(super::DefaultType::Bool) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let cond = self.tree.child(n, 1);
        if let Err(v) = self.expect(cond, bool_ty) {
            return v;
        }
        use dark_lang_common::index::Index as _;
        for i in crate::check::first(self.tree, cond).index()..=cond.index() {
            let node = NodeId::new(i as i32);
            if self.tree.kind(node) == K::Name
                && let super::side::Resolution::Param(p) = self.side.res(node)
                && self.header.params.get(p as usize).is_some_and(|p| p.mode == crate::types::header::Mode::Move)
            {
                let name = self.s.stores.identifiers().get(self.header.params[p as usize].name).to_owned();
                return self.report(node, Problem::PostNamesMoved(name));
            }
        }
        Visit::Done(self.unit())
    }

    /// The `post` clause `n` is written in.
    fn enclosing_post(&mut self, n: NodeId) -> Option<NodeId> {
        let mut at = n;
        while let Some(p) = self.parent(at) {
            if self.tree.kind(p) == K::Post {
                return Some(p);
            }
            at = p;
        }
        None
    }

    /// `old(e)` in a `post`: the value `e` had on entry. It is kept in a local there, so it has to be a plain value: a copy of a view or
    /// of an owner would still read what the body changed.
    fn old_value(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
        let [arg] = args[..] else {
            return self.report(n, Problem::Old("takes one value"));
        };
        use dark_lang_common::index::Index as _;
        for i in crate::check::first(t, arg).index()..=arg.index() {
            let node = NodeId::new(i as i32);
            if t.kind(node) != K::Name {
                continue;
            }
            let Some(at) = t.token(node) else { continue };
            let name = self.tokens.get_identifier(at);
            if name == self.s.common.old {
                return self.report(node, Problem::Old("cannot be nested"));
            }
            if self.s.stores.identifiers().get(name) == "result" && !matches!(self.side.res(node), super::side::Resolution::Param(_)) {
                return self.report(node, Problem::Old("cannot name `result`, which there is none of on entry"));
            }
        }
        let value = match self.value(arg) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let ty = match self.settle(arg, value) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if !crate::types::header::is_copy(self.s, ty) || crate::types::header::is_view_type(self.s, ty) {
            return self.report(arg, Problem::Old("keeps a copy of a plain value, not of a view or an owner"));
        }
        Visit::Done(ty)
    }

    fn check_builtin_trap(&mut self, n: NodeId, is_assert: bool) -> Visit {
        let t = self.tree;
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        let mut positional = SmallVec::<[NodeId; 3]>::new();
        for &a in &args {
            if t.kind(a) == K::NamedArg {
                // Evaluate optional metadata args (`loc = ...`, `labels = ...`) so no child is left unvisited.
                if let Err(v) = self.arg_value(a) {
                    return v;
                }
            } else {
                positional.push(a);
            }
        }
        let bool_ty = match self.default_type(super::DefaultType::Bool) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let str_ty = match self.default_type(super::DefaultType::String) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if is_assert {
            let Some(&cond) = positional.first() else {
                return self.report(n, Problem::Arguments("`builtin.assert` expects a `bool` condition".into()));
            };
            if let Err(v) = self.expect(cond, bool_ty) {
                return v;
            }
            if let Some(&msg) = positional.get(1)
                && let Err(v) = self.expect(msg, str_ty)
            {
                return v;
            }
            Visit::Done(self.unit())
        } else {
            if let Some(&msg) = positional.first()
                && let Err(v) = self.expect(msg, str_ty)
            {
                return v;
            }
            Visit::Done(self.never())
        }
    }

    /// Finds static methods named `name` on generic extensions of nominal type entity `ty_entity`
    /// (`extend Box($T) { empty :: fn() -> Self }`), returning `(fn_entity, ext_entity, ext_target, ext_binder_count)`.
    fn static_generic_methods(
        &mut self,
        ty_entity: EntityId,
        name: IdentifierId,
    ) -> Result<SmallVec<[(EntityId, EntityId, TypeId, usize); 2]>, Visit> {
        let s = self.s;
        let mut files = crate::names::scope::visible_modules(&s.sources, self.walk.file);
        files.push(s.entities.get(ty_entity).file);
        let mut out = SmallVec::new();
        let mut seen: SmallVec<[FileId; 4]> = SmallVec::new();
        for f in files {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Some(scope) = s.sources.get(f).lookup_scope() else {
                return Err(Visit::Wait(self.declared_key(f)));
            };
            if !scope.may_have_ext_member(name) {
                continue;
            }
            for &(ext, ref members) in scope.extensions() {
                if !members.iter().any(|&(m, _)| m == name) {
                    continue;
                }
                let Header::Extension { target, binders, .. } = self.header(ext)? else { continue };
                if binders.is_empty() {
                    continue;
                }
                let Type::Nominal { entity: te, .. } = *s.types.get(*target) else { continue };
                if te != ty_entity {
                    continue;
                }
                for &(m, e) in members.iter() {
                    if m == name && matches!(s.entities.get(e).kind, EntityKind::Function(_)) {
                        out.push((e, ext, *target, binders.len()));
                    }
                }
            }
        }
        Ok(out)
    }

    /// The members named `name` of the extensions of `ty` this module sees: its own, its globs', its item/module
    /// imports', and the type's own module's (an extension's members are visible where its module is,
    /// frontend-syntax.md section 20). Cached per `(file, ty, name)` (frontend-arch.md section 9).
    pub(super) fn methods(&mut self, ty: TypeId, name: IdentifierId) -> Result<SmallVec<[Method; 4]>, Visit> {
        if let Some(cs) = self.instance_call_site() {
            let cs_files = crate::names::scope::visible_modules(&self.s.sources, cs);
            self.methods_with_extra_files(ty, name, &cs_files)
        } else {
            self.methods_with_extra_files(ty, name, &[])
        }
    }

    pub(super) fn methods_with_extra_files(
        &mut self,
        ty: TypeId,
        name: IdentifierId,
        extra_files: &[FileId],
    ) -> Result<SmallVec<[Method; 4]>, Visit> {
        let key = (self.walk.file, ty, name);
        if extra_files.is_empty()
            && let Some(hit) = self.caches.methods.get(&key)
        {
            return Ok(hit.clone());
        }
        let s = self.s;
        let mut files = crate::names::scope::visible_modules(&s.sources, self.walk.file);
        if let Type::Nominal { entity, .. } = s.types.get(ty) {
            files.push(s.entities.get(*entity).file);
        }
        for &ef in extra_files {
            files.push(ef);
        }
        let mut found = SmallVec::new();
        let mut seen: SmallVec<[FileId; 4]> = SmallVec::new();
        let mut all_final = true;
        for f in files {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Some(scope) = s.sources.get(f).lookup_scope() else {
                return Err(Visit::Wait(self.declared_key(f)));
            };
            if !scope.is_final() {
                all_final = false;
            }
            if !scope.may_have_ext_member(name) {
                continue;
            }
            if scope.is_final()
                && let Some(mod_hit) = self.caches.module_methods.get(&(f, ty, name))
            {
                found.extend(mod_hit.iter().cloned());
                continue;
            }
            let mut mod_found: SmallVec<[Method; 2]> = SmallVec::new();
            for (ext, members) in scope.extensions() {
                if !members.iter().any(|&(n, _)| n == name) {
                    continue;
                }
                let Header::Extension { target, binders, where_, traits } = self.header(*ext)? else { continue };
                let target_ty = *target;
                let binders_vec = binders.clone();
                let w_opt = *where_;
                let ext_traits = traits.clone();
                if !ext_traits.is_empty()
                    && let Type::Nominal { entity: recv_e, .. } = *s.types.get(ty)
                {
                    let opted_out = match self.header(recv_e)? {
                        Header::Record(rh) => ext_traits.iter().any(|&tr_ty| {
                            matches!(*s.types.get(tr_ty), Type::Nominal { entity: tr, .. } if rh.opted_out_traits.contains(&tr))
                        }),
                        Header::Enum(eh) => ext_traits.iter().any(|&tr_ty| {
                            matches!(*s.types.get(tr_ty), Type::Nominal { entity: tr, .. } if eh.opted_out_traits.contains(&tr))
                        }),
                        _ => false,
                    };
                    if opted_out {
                        continue;
                    }
                }
                let has_binders = !binders_vec.is_empty();
                // the target against the type: its binders get the type's parts (`Pair($T)` and `Pair(u8)`: `T = u8`)
                let args = {
                    let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                    match crate::types::traits::match_extension_target(&mut folder, *ext, target_ty, ty, &binders_vec) {
                        Ok(Some(a)) => a,
                        Ok(None) => continue,
                        Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(_) => continue,
                    }
                };
                // its `where`, with them (`extend $T where Integer(T)` or `extend $T where IndexedIterator(T)`)
                if let Some(w) = w_opt {
                    let concrete_ty = !self.is_open(ty);
                    let cached_where = if concrete_ty {
                        self.caches.ext_where.get(&(self.walk.file, *ext, ty)).copied().or_else(|| {
                            s.trait_cache.ext_where.get(&(self.walk.file, *ext, ty)).map(|v| {
                                let b = *v;
                                self.caches.ext_where.insert((self.walk.file, *ext, ty), b);
                                b
                            })
                        })
                    } else {
                        None
                    };
                    match cached_where {
                        Some(true) => {}
                        Some(false) => continue,
                        None => {
                            let mut env = Env::new(s.entities.get(*ext).file);
                            for (&b, a) in binders.iter().zip(args.iter()) {
                                env.bind(b, a.clone());
                            }
                            let mut folder = Folder::new(s, self.stages);
                            match self.where_holds(&mut folder, &env, w, None)? {
                                Ok(true) => {
                                    if concrete_ty {
                                        s.trait_cache.ext_where.insert((self.walk.file, *ext, ty), true);
                                        self.caches.ext_where.insert((self.walk.file, *ext, ty), true);
                                    }
                                }
                                Ok(false) => {
                                    if concrete_ty {
                                        s.trait_cache.ext_where.insert((self.walk.file, *ext, ty), false);
                                        self.caches.ext_where.insert((self.walk.file, *ext, ty), false);
                                    }
                                    continue;
                                }
                                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                _ => continue,
                            }
                        }
                    }
                }
                let inst = has_binders.then(|| (*ext, args));
                mod_found.extend(
                    members
                        .iter()
                        .filter(|&&(n, _)| n == name)
                        .map(|&(_, e)| Method { f: e, inst: inst.clone() }),
                );
            }
            found.extend(mod_found.iter().cloned());
            if scope.is_final() {
                self.caches.module_methods.insert((f, ty, name), mod_found);
            }
        }
        if extra_files.is_empty() && all_final {
            self.caches.methods.insert(key, found.clone());
        }
        Ok(found)
    }

    /// What iterating a value of type `ty` gives (frontend-syntax.md section 38): `iter(self)` (`iterMut` for an
    /// `inout` binder, `intoIter` for a `move` one) gives an iterator, or the value iterates itself; the iterator's
    /// `next(inout self)` gives `Option(E)`, and `E` is the element.
    pub(super) fn element_type(&mut self, root: NodeId, subject: NodeId, ty: TypeId) -> Result<TypeId, Visit> {
        if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Param { .. }) {
            return Ok(self.s.types.deferred());
        }
        let t = self.tree;
        let c = &self.s.common;
        let mode_id = (t.kind(root) == K::PatBind && t.kind(t.child(root, 0)) == K::Mode)
            .then(|| t.token(t.child(root, 0)).map(|tok| self.tokens.get_identifier(tok)))
            .flatten();
        let is_mut = mode_id == Some(c.inout) || mode_id == Some(c.amp);
        let iter_access: u8 = if is_mut {
            1
        } else if mode_id == Some(c.move_) {
            2
        } else {
            0
        };
        let iter_cache_tag = if is_mut {
            c.inout
        } else if iter_access == 2 {
            c.move_
        } else {
            c.in_
        };
        let iter_cache_key = (!self.is_open(ty)).then_some((self.walk.file, ty, iter_cache_tag));
        if let Some(k) = iter_cache_key
            && let Some(&(iteration, elem)) = self.caches.iterations.get(&k)
        {
            if is_mut {
                self.place_in(subject, super::record::PlaceCtx::MutIter { root })?;
            }
            self.side.set_iteration(subject, iteration);
            return Ok(elem);
        }
        if is_mut {
            self.place_in(subject, super::record::PlaceCtx::MutIter { root })?;
        }
        // Filter `iter` methods by required `Access` (`0 = .in`, `1 = .inout`, `2 = .move`).
        let raw_iters = self.methods(ty, c.iter)?;
        let mut iters = SmallVec::<[super::Method; 4]>::new();
        for m in raw_iters {
            let Header::Function(h) = self.header(m.f)? else { continue };
            let self_mode = h.params.first().map_or(crate::types::header::Mode::In, |p| p.mode);
            let self_mb = h.params.first().and_then(|p| p.mode_binder);
            let mode_ok = if !h.mode_binders.is_empty() {
                let binder_ok = iter_access == 0 || self_mb.is_some();
                if binder_ok
                    && let Some(ext) = m.inst.as_ref().map(|(e, _)| *e).or_else(|| self.s.entities.get(m.f).owner)
                {
                    let ext_args: &[CtValue] = m.inst.as_ref().map_or(&[], |(_, a)| a.as_slice());
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    match crate::types::traits::witness_mode_where_holds(&mut folder, m.f, ty, ext, ext_args, iter_access) {
                        Ok(b) => b,
                        Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(_) => false,
                    }
                } else {
                    binder_ok
                }
            } else {
                match iter_access {
                    0 => matches!(self_mode, crate::types::header::Mode::In | crate::types::header::Mode::Default),
                    1 => self_mode == crate::types::header::Mode::Inout,
                    2 => self_mode == crate::types::header::Mode::Move,
                    _ => false,
                }
            };
            if mode_ok {
                iters.push(m);
            }
        }
        let before = self.side.res(root);
        let (iterator, iter_fn, iter_mode_binder) = if iters.is_empty() {
            (ty, None, None)
        } else {
            let it = self.resolve_methods(root, CalleeDesc::Method(c.iter), &iters, &[(subject, Val::Typed(ty))])?;
            let f = match self.side.res(root) {
                crate::check::side::Resolution::Entity(f) => Some(f),
                _ => None,
            };
            let mb = f.and_then(|fe| match self.s.entities.header(fe) {
                Some(Header::Function(h)) if !h.mode_binders.is_empty() => Some(crate::types::header::MODE_BINDERS),
                _ => None,
            });
            (it, f, mb)
        };
        // Helper to filter `index` methods for `for inout` (requires `.inout` support on mode-polymorphic or `inout` `index`).
        let filter_mut_index = |this: &mut Self, ms: SmallVec<[super::Method; 4]>| -> Result<SmallVec<[super::Method; 4]>, Visit> {
            let mut out = SmallVec::new();
            for m in ms {
                let Header::Function(h) = this.header(m.f)? else { continue };
                let ok = if !h.mode_binders.is_empty() {
                    let has_mb = h.result_mode_binder.is_some();
                    if has_mb
                        && let Some(ext) = m.inst.as_ref().map(|(e, _)| *e).or_else(|| this.s.entities.get(m.f).owner)
                    {
                        let ext_args: &[CtValue] = m.inst.as_ref().map_or(&[], |(_, a)| a.as_slice());
                        let mut folder = Folder::with_caches(this.s, this.stages, this.caches);
                        match crate::types::traits::witness_mode_where_holds(&mut folder, m.f, iterator, ext, ext_args, 1) {
                            Ok(b) => b,
                            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                            Err(_) => false,
                        }
                    } else {
                        has_mb
                    }
                } else {
                    h.result_mode == crate::types::header::Mode::Inout
                };
                if ok {
                    out.push(m);
                }
            }
            Ok(out)
        };
        // 1. Rank-N `shape() -> FixedArray(usize, R)` + `index` (`.inout` for `for inout`, `.in` or `at` for `for`):
        //    lifts to R-deep nested counted `affine.for` loops!
        let shapes = self.methods(iterator, c.shape)?;
        if !shapes.is_empty() {
            let shape_ty = self.resolve_methods(root, CalleeDesc::Method(c.shape), &shapes, &[(subject, Val::Typed(iterator))])?;
            let shape_fn = match self.side.res(root) {
                crate::check::side::Resolution::Entity(f) => Some(f),
                _ => None,
            };
            let rank_opt = match self.s.types.get(shape_ty) {
                Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.fixed_array => match &args[..] {
                    [_, CtValue::Int(r)] if *r >= 1 => u32::try_from(*r).ok(),
                    _ => None,
                },
                Type::Array { len: CtValue::Int(r), .. } if *r >= 1 => u32::try_from(*r).ok(),
                _ => None,
            };
            if let (Some(shape_fn), Some(rank)) = (shape_fn, rank_opt) {
                let (idx_id, ats) = if is_mut {
                    let idxs = self.methods(iterator, c.index)?;
                    (c.index, filter_mut_index(self, idxs)?)
                } else {
                    let idxs = self.methods(iterator, c.index)?;
                    if !idxs.is_empty() {
                        (c.index, idxs)
                    } else {
                        (c.at, self.methods(iterator, c.at)?)
                    }
                };
                if !ats.is_empty() {
                    let usize_ty = self.s.types.intern(Type::Index { signed: false });
                    let mut vals = SmallVec::<[(NodeId, Val); 4]>::with_capacity(1 + rank as usize);
                    vals.push((subject, Val::Typed(iterator)));
                    for _ in 0..rank {
                        vals.push((subject, Val::Typed(usize_ty)));
                    }
                    let elem = self.resolve_methods(root, CalleeDesc::Method(idx_id), &ats, &vals)?;
                    if let crate::check::side::Resolution::Entity(at) = self.side.res(root) {
                        let at_mode_binder = match self.s.entities.header(at) {
                            Some(Header::Function(h)) if !h.mode_binders.is_empty() => {
                                Some(crate::types::header::MODE_BINDERS)
                            }
                            _ => None,
                        };
                        let iteration = crate::check::side::Iteration::IndexedNd {
                            iter: iter_fn,
                            iter_mode_binder,
                            iter_access,
                            shape: shape_fn,
                            at,
                            at_mode_binder,
                            rank,
                            by_ref: is_mut,
                        };
                        self.side.set_iteration(subject, iteration);
                        if let Some(k) = iter_cache_key {
                            self.caches.iterations.insert(k, (iteration, elem));
                        }
                        self.side.resolve(root, before);
                        return Ok(elem);
                    }
                }
            }
        }
        // 2. 1D `len` + `index` / `at` fallback (types providing `len()` without `shape()`).
        let lens = self.methods(iterator, c.len_field)?;
        let (idx_id, ats) = if is_mut {
            let idxs = self.methods(iterator, c.index)?;
            (c.index, filter_mut_index(self, idxs)?)
        } else {
            let idxs = self.methods(iterator, c.index)?;
            if !idxs.is_empty() {
                (c.index, idxs)
            } else {
                (c.at, self.methods(iterator, c.at)?)
            }
        };
        if let ([len], [_, ..]) = (lens.as_slice(), ats.as_slice()) {
            let index = match self.header(ats[0].f)? {
                Header::Function(h) if h.params.len() == 2 => match h.params[1].variadic {
                    Some(crate::types::header::Variadic::Fixed { elem, count: Some(1), .. }) if !self.is_open(elem) => Some(elem),
                    None if !self.is_open(h.params[1].ty) => Some(h.params[1].ty),
                    _ => None,
                },
                _ => None,
            };
            if let Some(index) = index {
                let elem = self.resolve_methods(root, CalleeDesc::Method(idx_id), &ats, &[(subject, Val::Typed(iterator)), (subject, Val::Typed(index))])?;
                if let crate::check::side::Resolution::Entity(at) = self.side.res(root) {
                    let at_mode_binder = match self.s.entities.header(at) {
                        Some(Header::Function(h)) if !h.mode_binders.is_empty() => {
                            Some(crate::types::header::MODE_BINDERS)
                        }
                        _ => None,
                    };
                    let iteration = crate::check::side::Iteration::Indexed {
                        iter: iter_fn,
                        iter_mode_binder,
                        iter_access,
                        len: len.f,
                        at,
                        at_mode_binder,
                        by_ref: is_mut,
                    };
                    self.side.set_iteration(subject, iteration);
                    if let Some(k) = iter_cache_key {
                        self.caches.iterations.insert(k, (iteration, elem));
                    }
                    self.side.resolve(root, before);
                    return Ok(elem);
                }
            }
        }
        let nexts = self.methods(iterator, c.next)?;
        if nexts.is_empty() {
            let ty = self.ty_name(ty);
            let help = "a type iterates through `iter(self)` giving an iterator, or through `next(inout self) -> Option(T)` of its own";
            return self.problem(subject, Problem::NotIterable(ty).help(help));
        }
        let next = self.resolve_methods(root, CalleeDesc::Literal("`.next`"), &nexts, &[(subject, Val::Typed(iterator))])?;
        let next_iteration = if let crate::check::side::Resolution::Entity(f) = self.side.res(root) {
            let iteration = crate::check::side::Iteration::Next {
                iter: iter_fn,
                iter_mode_binder,
                iter_access,
                next: f,
            };
            self.side.set_iteration(subject, iteration);
            Some(iteration)
        } else {
            None
        };
        self.side.resolve(root, before);
        let option = self.s.well_known.option;
        match self.s.types.get(next) {
            Type::Nominal { entity, args } if Some(*entity) == option && args.len() == 1 => match &args[0] {
                CtValue::Type(e) => {
                    if let (Some(k), Some(iteration)) = (iter_cache_key, next_iteration) {
                        self.caches.iterations.insert(k, (iteration, *e));
                    }
                    Ok(*e)
                }
                _ => Err(Visit::Error),
            },
            // a `next` whose result a generic body's binders decide (`IterRef(T)` under `where Iterator(T)`): the element
            // is each instance's
            _ if next == self.s.types.deferred() || matches!(self.s.types.get(next), Type::Param { .. }) => {
                Ok(self.s.types.deferred())
            }
            _ => {
                let (ty, gives) = (self.ty_name(ty), self.ty_name(next));
                self.problem(subject, Problem::NotIterable(ty).help(format!("its `next` gives `{gives}`, not an `Option`")))
            }
        }
    }

    // MARK: Operators

    /// What `??` takes `ty` apart as: `None` if it is no `Option` or `Result`. Which of their variants is which is read
    /// from their declaration, so it is asked for first (a program may name a `Result` before anything else needs one).
    pub(super) fn fallible(&mut self, ty: TypeId) -> Result<Option<crate::types::header::Fallible>, Visit> {
        if let crate::types::ty::Type::Nominal { entity, .. } = self.s.types.get(ty)
            && (Some(*entity) == self.s.well_known.option || Some(*entity) == self.s.well_known.result)
        {
            self.header(*entity)?;
        }
        Ok(crate::types::header::Fallible::of(self.s, ty))
    }

    /// `$err` on the right of a `??`: the error of its left side.
    pub(super) fn error_name(&mut self, n: NodeId) -> Visit {
        let Some(&lhs) = self.walk.error_names.get(&n) else {
            return self.report(n, Problem::ErrorName("there is no `??` it is on the right of".into()));
        };
        let ty = match self.value(lhs).and_then(|v| self.settle(lhs, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let fallible = match self.fallible(ty) {
            Ok(fallible) => fallible,
            Err(v) => return v,
        };
        match fallible {
            Some(f) => match f.error {
                Some(error) => Visit::Done(error),
                None => self.report(n, Problem::ErrorName("an `Option` has no error".into())),
            },
            // (not something `??` takes at all: the `??` says so)
            None => Visit::Error,
        }
    }

    /// `a ?? b`: the value of the `Option` or `Result` `a`, else `b`, which is read only then. `b` is a value of that
    /// type or leaves (`return`, `break`); braces after `??` are a block, with a name for the error in `{ |err| ... }`.
    fn coalesce(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
        let ty = match self.value(lhs).and_then(|v| self.settle(lhs, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if ty == self.s.types.error() {
            return Visit::Error;
        }
        let fallible = match self.fallible(ty) {
            Ok(fallible) => fallible,
            Err(v) => return v,
        };
        let Some(fallible) = fallible else {
            let name = self.ty_name(ty);
            return self.report(lhs, Problem::NoFallback(name));
        };
        let checked = if t.kind(rhs) == K::Handler {
            let params = t.child(rhs, 1);
            let mut names = t.nodes(params);
            if let Some(first) = names.next() {
                if names.next().is_some() {
                    return self.report(params, Problem::HandlerName("write one name".into()));
                }
                if t.kind(t.child(first, 1)) != K::None {
                    return self.report(first, Problem::HandlerName("its type is the `Result`'s, so write none".into()));
                }
            }
            self.eager_block(t.child(rhs, 3), fallible.value)
        } else if self.walk.shorthand_blocks.contains_key(&rhs) {
            // (braces after `??` are a block: it has no parameters to number)
            return self.report(rhs, Problem::HandlerName("`$0` is not one: write `{ |err| ... }`".into()));
        } else {
            self.expect(rhs, fallible.value)
        };
        match checked {
            Ok(()) => Visit::Done(fallible.value),
            Err(v) => v,
        }
    }

    /// `a + b`, `-a`: the module's functions of the operator's spelling (`fn.op`) for its operands.
    pub(super) fn operator(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let at = t.token(n).expect("an operator");
        let raw_id = if self.tokens.get_token_text(at).as_ref() == ":" {
            self.s.stores.identifiers().intern("step")
        } else {
            self.tokens.get_identifier(at)
        };
        if t.kind(n) == K::Binary && raw_id == self.s.common.coalesce {
            return self.coalesce(n);
        }
        let mut vals = SmallVec::<[(NodeId, Val); 2]>::new();
        let mut types = SmallVec::<[TypeId; 2]>::new();
        for o in t.nodes(n) {
            match self.value(o) {
                Ok(v) => {
                    if let Val::Typed(ty) = v {
                        types.push(ty);
                    }
                    vals.push((o, v));
                }
                Err(v) => return v,
            }
        }
        // `#if v == .wrap` of a parameter whose choice lists `.wrap` (`v: i32 | .wrap`): the instance answers, and `v`
        // has no value to compare
        if let [(lhs, _), (rhs, Val::Member(id))] = vals.as_slice()
            && (raw_id == self.s.common.eq_eq || raw_id == self.s.common.not_eq)
            && t.kind(*lhs) == K::Name
            && let Some(name) = t.token(*lhs)
        {
            let name = self.tokens.get_identifier(name);
            let key = Folder::new(self.s, self.stages).choice_name(name);
            self.ensure_base_env();
            if let Some(CtValue::Tuple(entry)) = self.walk.base_env.as_ref().and_then(|env| env.get(key))
                && entry[1..].contains(&CtValue::Member(*id))
            {
                let rhs = *rhs;
                self.side.set(rhs, NodeState::Done, Some(self.unit()));
                return Visit::Done(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
            }
        }
        // `T == i32`: types compared, a `bool` known at compile time (section 19; an instance's `if T == i32` picks its arm)
        let type_ty = self.s.types.type_type();
        // `?T` -> `Option(T)`, `*T` -> `Ptr(T)`, compound `**T`/`?*T`/`*?T`/`??T`, and `T ! E` -> `Result(T, E)` in expression position.
        let is_type_prefix = t.kind(n) == K::Prefix && vals.len() == 1 && {
            let txt = self.tokens.get_token_text(at);
            !txt.is_empty() && txt.bytes().all(|b| b == b'?' || b == b'*')
        };
        if (is_type_prefix || (t.kind(n) == K::Binary && raw_id == self.s.common.bang && vals.len() == 2))
            && vals.iter().all(|(_, v)| matches!(v, Val::Typed(ty) if *ty == type_ty))
        {
            return match self.fold_type(n) {
                Ok(_) => Visit::Done(type_ty),
                Err(v) => v,
            };
        }
        if (raw_id == self.s.common.eq_eq || raw_id == self.s.common.not_eq)
            && vals.len() == 2
            && vals.iter().all(|(_, v)| matches!(v, Val::Typed(t) if *t == type_ty))
        {
            return match self.default_type(DefaultType::Bool) {
                Ok(b) => Visit::Done(b),
                Err(v) => v,
            };
        }
        // Payload-less enum equality (`target().os == .linux`, `a == b`): compared directly by tag.
        if (raw_id == self.s.common.eq_eq || raw_id == self.s.common.not_eq)
            && let [(o0, v0), (o1, v1)] = vals.as_slice()
        {
            let enum_ty = match (v0, v1) {
                (Val::Typed(t0), Val::Typed(t1)) if t0 == t1 => Some((*t0, None)),
                (Val::Typed(t0), Val::Member(m)) => Some((*t0, Some((*o1, *m)))),
                (Val::Member(m), Val::Typed(t1)) => Some((*t1, Some((*o0, *m)))),
                _ => None,
            };
            if let Some((ety, member)) = enum_ty
                && let Type::Nominal { entity, .. } = *self.s.types.get(ety)
                && self.s.entities.get(entity).kind == EntityKind::Enum
            {
                let h = match self.header(entity) {
                    Ok(Header::Enum(h)) => h,
                    Ok(_) => return Visit::Error,
                    Err(v) => return v,
                };
                if h.variants.iter().all(|v| v.payload.is_empty()) {
                    if let Some((m_node, m_name)) = member
                        && let Err(v) = self.fit(m_node, Val::Member(m_name), ety)
                    {
                        return v;
                    }
                    return match self.default_type(DefaultType::Bool) {
                        Ok(b) => Visit::Done(b),
                        Err(v) => v,
                    };
                }
            }
        }
        // Direct monomorphic operator cache: skips overload set cloning, candidate iteration, and Fit construction
        // for concrete scalar/nominal operands (including `x + 1`, `w > 0`, `a += b`).
        // Pure untyped literal expressions (`1 + 2`, `1 ** 2`) skip this cache so `resolve_vals_inner` can defer
        // their generic `$T` to any expected return type uniformly with normal generic function calls.
        let is_concrete = |t: TypeId| {
            !self.is_open(t) && t != type_ty && t != self.s.types.error() && t != self.s.types.never()
        };
        // Skip monomorphic `OpKey` cache for `K::Postfix` (e.g. `?` with `@caller` depends on caller's return type).
        let op_key = if t.kind(n) == K::Postfix {
            None
        } else {
            match vals.as_slice() {
                [(_, Val::Typed(t0)), (_, Val::Typed(t1))] if is_concrete(*t0) && is_concrete(*t1) => Some(OpKey {
                    file: self.walk.file,
                    op: raw_id,
                    t0: *t0,
                    t1: *t1,
                    shape: 0,
                }),
                [(_, Val::Typed(t0)), (_, Val::Int(_))] if is_concrete(*t0) => Some(OpKey {
                    file: self.walk.file,
                    op: raw_id,
                    t0: *t0,
                    t1: TypeId::INVALID,
                    shape: 1,
                }),
                [(_, Val::Int(_)), (_, Val::Typed(t1))] if is_concrete(*t1) => Some(OpKey {
                    file: self.walk.file,
                    op: raw_id,
                    t0: TypeId::INVALID,
                    t1: *t1,
                    shape: 2,
                }),
                [(_, Val::Typed(t0))] if is_concrete(*t0) => Some(OpKey {
                    file: self.walk.file,
                    op: raw_id,
                    t0: *t0,
                    t1: TypeId::INVALID,
                    shape: 3,
                }),
                _ => None,
            }
        };
        if let Some(key) = op_key
            && let Some(&hit) = self.caches.resolved_ops.get(&key)
        {
            let int_ok = match (key.shape, vals.as_slice()) {
                (1, [_, (rhs_node, Val::Int(v))]) => {
                    if self.literal_fits(*v, hit.param_ty) == Some(true) {
                        self.side.set(*rhs_node, NodeState::Done, Some(hit.param_ty));
                        true
                    } else {
                        false
                    }
                }
                (2, [(lhs_node, Val::Int(v)), _]) => {
                    if self.literal_fits(*v, hit.param_ty) == Some(true) {
                        self.side.set(*lhs_node, NodeState::Done, Some(hit.param_ty));
                        true
                    } else {
                        false
                    }
                }
                _ => true,
            };
            if int_ok {
                self.side.resolve(n, Resolution::Entity(hit.f));
                if let Err(v) = self.check_callee(n, hit.f) {
                    return v;
                }
                if !hit.compound {
                    return Visit::Done(hit.result);
                }
                let place = match self.place(vals[0].0) {
                    Ok(p) => p,
                    Err(v) => return v,
                };
                return match self.fit(n, Val::Typed(hit.result), place) {
                    Ok(()) => Visit::Done(self.unit()),
                    Err(v) => v,
                };
            }
        }
        let mut own = match self.overloads_of(raw_id, &types) {
            Ok(c) => c,
            Err(v) => return v,
        };
        // Disambiguate operators that have both `fn.op.prefix` and `fn.op.postfix` overloads (e.g. `..X` vs `X..`).
        if own.len() > 1 && matches!(t.kind(n), K::Prefix | K::Postfix) {
            let want = if t.kind(n) == K::Prefix { "prefix" } else { "postfix" };
            let mut filtered = SmallVec::<[_; 4]>::new();
            for m in &own {
                let ent = self.s.entities.get(m.f);
                let et = self.s.sources.tree(ent.file);
                let toks = self.s.sources.lexed(ent.file);
                let fn_node = if et.kind(ent.node) == K::Const { et.child(ent.node, 3) } else { ent.node };
                if et.kind(fn_node) == K::Fn {
                    let var = et.child(fn_node, 0);
                    let mut sub: Option<&str> = None;
                    for c in et.nodes(var) {
                        if let Some(tok) = et.token(c) {
                            let txt = toks.get_token_text(tok);
                            match txt.as_ref() {
                                "prefix" => sub = Some("prefix"),
                                "postfix" => sub = Some("postfix"),
                                "infix" => sub = Some("infix"),
                                _ => {}
                            }
                        }
                    }
                    if sub.is_some_and(|s| s != want) {
                        continue;
                    }
                }
                filtered.push(m.clone());
            }
            if !filtered.is_empty() {
                own = filtered;
            }
        }
        // `a += b`: `a = a + b`, with `+` resolved for the operands and its result the place's type; an operator spelled
        // with a last `=` that has overloads of its own (`==`, `..=`) is itself
        let compound = own.is_empty() && {
            let op_str = self.s.stores.identifiers().get(raw_id);
            op_str.ends_with('=') && !matches!(op_str, "==" | "!=" | "<=" | ">=" | ".==" | ".!=" | ".<=" | ".>=")
        };
        let track_int_sig = op_key.is_some_and(|k| matches!(k.shape, 1 | 2));
        if !compound {
            return match self.resolve_methods_detailed(n, CalleeDesc::Op(raw_id), &own, &vals, track_int_sig) {
                Ok((t, resolved)) => {
                    if self.side.caller_call(n).is_none()
                        && let (Some(key), Some((f, params, true))) = (op_key, resolved)
                    {
                        let cache_param_ty = match key.shape {
                            1 => Some(params.get(1).copied().unwrap_or(TypeId::INVALID)),
                            2 => Some(params.first().copied().unwrap_or(TypeId::INVALID)),
                            _ => Some(TypeId::INVALID),
                        };
                        if let Some(param_ty) = cache_param_ty {
                            self.caches.resolved_ops.insert(key, ResolvedOp { f, param_ty, result: t, compound: false });
                        }
                    }
                    Visit::Done(t)
                }
                Err(v) => v,
            };
        }
        let op_str = self.s.stores.identifiers().get(raw_id);
        let id = self.s.stores.identifiers().intern(&op_str[..op_str.len() - 1]);
        let candidates = match self.overloads_of(id, &types) {
            Ok(c) => c,
            Err(v) => return v,
        };
        let (result, resolved) = match self.resolve_methods_detailed(n, CalleeDesc::Op(id), &candidates, &vals, track_int_sig) {
            Ok(r) => r,
            Err(v) => return v,
        };
        if let (Some(key), Some((f, params, true))) = (op_key, resolved) {
            let param_ty = match key.shape {
                1 => params.get(1).copied().unwrap_or(TypeId::INVALID),
                2 => params.first().copied().unwrap_or(TypeId::INVALID),
                _ => TypeId::INVALID,
            };
            self.caches.resolved_ops.insert(key, ResolvedOp { f, param_ty, result, compound: true });
        }
        let place = match self.place(vals[0].0) {
            Ok(p) => p,
            Err(v) => return v,
        };
        match self.fit(n, Val::Typed(result), place) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// An operator's overloads (section 22): the module's functions spelled `id`, and the operand types' — their
    /// extensions' members and their own modules' functions. Cached per `(file, id, t0, t1)`.
    pub(super) fn overloads_of(&mut self, id: IdentifierId, types: &[TypeId]) -> Result<SmallVec<[Method; 4]>, Visit> {
        let cache_key = match types {
            [] => Some((self.walk.file, id, TypeId::INVALID, TypeId::INVALID)),
            [a] => Some((self.walk.file, id, *a, TypeId::INVALID)),
            [a, b] if a == b => Some((self.walk.file, id, *a, TypeId::INVALID)),
            [a, b] => Some((self.walk.file, id, *a, *b)),
            _ => None,
        };
        if let Some(key) = cache_key
            && let Some(hit) = self.caches.op_overloads.get(&key)
        {
            return Ok(hit.clone());
        }
        let mut uniq = SmallVec::<[TypeId; 2]>::new();
        for &ty in types {
            if !uniq.contains(&ty) {
                uniq.push(ty);
            }
        }
        let mut overloads = SmallVec::<[Method; 4]>::new();
        for &ty in &uniq {
            for m in self.methods(ty, id)? {
                if !overloads.iter().any(|o| o.f == m.f) {
                    overloads.push(m);
                }
            }
        }
        let mut functions = self.op_functions(id)?;
        for &ty in &uniq {
            if let Type::Nominal { entity, .. } = self.s.types.get(ty) {
                let home = self.s.entities.get(*entity).file;
                if home != self.walk.file
                    && let Lookup::Found(ids) =
                        crate::names::scope::lookup_overloads(&self.s.sources, &self.s.entities, home, id)
                {
                    functions.extend(
                        ids.into_iter()
                            .filter(|e| matches!(self.s.entities.get(*e).kind, EntityKind::Function(_))),
                    );
                }
            }
        }
        for f in functions {
            if !overloads.iter().any(|o| o.f == f) {
                overloads.push(Method { f, inst: None });
            }
        }
        if let Some(key) = cache_key {
            self.caches.op_overloads.insert(key, overloads.clone());
        }
        Ok(overloads)
    }

    /// The module's functions spelled `id` (an operator's overloads).
    pub(super) fn op_functions(&mut self, id: IdentifierId) -> Result<SmallVec<[EntityId; 4]>, Visit> {
        let is_fn = |c: &Self, e: EntityId| matches!(c.s.entities.get(e).kind, EntityKind::Function(_));
        // an operator's overloads add up across the file and its imports (section 22)
        match crate::names::scope::lookup_overloads(&self.s.sources, &self.s.entities, self.walk.file, id) {
            Lookup::Found(ids) => Ok(ids.into_iter().filter(|&e| is_fn(self, e)).collect()),
            Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
            _ => Ok(SmallVec::new()),
        }
    }
}
