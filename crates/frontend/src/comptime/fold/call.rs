//! Compile-time call resolution, argument binding, VM/AST dispatch, and memoized execution.

use super::*;

impl<'a> Folder<'a> {
    // MARK: Calls

    pub(super) fn call(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let callee_node = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        if tree.kind(callee_node) == K::HashName
            && tree.tokens(callee_node).any(|tok| {
                let lex = self.s.sources.lexed(env.file);
                lex.get_kind(tok) == Tok::Identifier
                    && self.s.stores.identifiers().get(lex.get_identifier(tok)) == "known"
            })
        {
            if args.len() != 1 {
                return self.fail(env, n, Problem::NeedsVm);
            }
            let mut arg = args[0];
            while tree.kind(arg) == K::Paren {
                arg = tree.child(arg, 0);
            }
            if tree.kind(arg) == K::Name {
                let (id, _) = self.ident(env.file, arg);
                if let Some((_, val)) = env.vars.iter().rev().find(|&&(k, _)| k == id) {
                    if let CtValue::Param { owner, index } = val {
                        let is_bake = matches!(
                            self.s.entities.header(*owner),
                            Some(Header::Function(h))
                                if h.params
                                    .get(*index as usize)
                                    .is_some_and(|p| p.kind == crate::types::header::ParamKind::Bake)
                        );
                        if is_bake && self.generic {
                            return Err(Stop::Generic);
                        }
                        return Ok(CtValue::Bool(!is_bake));
                    }
                    return Ok(CtValue::Bool(true));
                }
            }
            let saved_problems = self.problems.len();
            let res = self.fold(env, arg);
            return match res {
                Ok(CtValue::Param { .. }) if self.generic => Err(Stop::Generic),
                Ok(_) => Ok(CtValue::Bool(true)),
                Err(Stop::Generic) => Err(Stop::Generic),
                Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
                Err(_) => {
                    self.problems.truncate(saved_problems);
                    Ok(CtValue::Bool(false))
                }
            };
        }
        if tree.kind(callee_node) == K::Member {
            let base_node = tree.child(callee_node, 0);
            let (method_name, _) = self.ident(env.file, tree.child(callee_node, 1));
            if args.is_empty()
                && let Some(val) = self.try_type_info_method(env, base_node, method_name)?
            {
                return Ok(val);
            }
            let base = if let Some(m) = self.resolve_package_module_path(env, base_node)? {
                self.last_expr_ty = None;
                CtValue::Module(m)
            } else {
                self.fold(env, base_node)?
            };
            let recv_ty = self.last_expr_ty;
            if let CtValue::Schema(sc) = &base {
                if let Some(v) = self.eval_schema_method(env, n, sc, method_name, &args)? {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if let CtValue::FieldSpec(fs) = &base {
                if let Some(v) = self.eval_field_spec_method(env, n, fs, method_name, &args)? {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if let CtValue::Default(def) = &base {
                if let Some(v) = self.eval_default_method(def, method_name) {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if matches!(base, CtValue::Param { .. }) {
                return Err(Stop::Generic);
            }
            if let CtValue::Type(t) = base {
                if let Some(v) = self.eval_schema_type_method(env, n, t, method_name, &args)? {
                    return Ok(v);
                }
                if let Some(v) = self.eval_ext_method(env, n, t, None, method_name, &args)? {
                    return Ok(v);
                }
            }
            let is_value_recv = match &base {
                CtValue::Record(fields) => !fields.iter().any(|(k, _)| *k == method_name),
                CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::KeyPath(_)
                | CtValue::Bytes(_)
                | CtValue::Array(_)
                | CtValue::Code(_)
                | CtValue::Token(_)
                | CtValue::TokenStream(_) => true,
                _ => false,
            };
            if is_value_recv {
                if method_name == self.s.common.ident
                    && args.is_empty()
                    && let Some(id) = crate::lower::typeinfo::ident_from_named_record(self.s, &base)
                {
                    return Ok(CtValue::Member(id));
                }
                if let CtValue::KeyPath(kp) = &base {
                    let mut values = SmallVec::<[CtValue; 2]>::new();
                    for &a in &args {
                        values.push(self.fold(env, a)?);
                    }
                    self.generic_stop(&values)?;
                    if let Some(v) = self.eval_keypath_method(env, n, kp, method_name, &values)? {
                        return Ok(v);
                    }
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut values = SmallVec::<[CtValue; 4]>::new();
                for &a in &args {
                    values.push(self.fold(env, a)?);
                }
                self.generic_stop(&values)?;
                self.last_expr_ty = None;
                if let Some(v) = self.eval_value_method(env, n, &base, method_name, &values)? {
                    return Ok(v);
                }
                let ext_ty = match recv_ty {
                    Some(t) => Some(t),
                    None => match &base {
                        CtValue::Bytes(_) => match self.s.well_known.default_string {
                            Some(wk) => match self.header(wk)? {
                                Header::Constant(CtValue::Type(t)) => Some(*t),
                                _ => None,
                            },
                            None => None,
                        },
                        CtValue::Array(items) => self.s.well_known.slice.map(|slice_e| {
                            let elem = items
                                .first()
                                .and_then(|v| self.default_scalar_ty(v))
                                .unwrap_or_else(|| {
                                    self.s.types.intern(Type::Int {
                                        bits: 8,
                                        lanes: 1,
                                        signed: false,
                                        scalable: false,
                                    })
                                });
                            self.s.types.intern(Type::Nominal {
                                entity: slice_e,
                                args: Box::new([CtValue::Type(elem)]),
                            })
                        }),
                        CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. } => {
                            Some(self.s.entities.nominal_type(*ty, &self.s.types))
                        }
                        _ => None,
                    },
                };
                if let Some(ty) = ext_ty
                    && let Some(v) =
                        self.eval_ext_method(env, n, ty, Some(base), method_name, &args)?
                {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if matches!(
                base,
                CtValue::Int(_) | CtValue::WideInt(_) | CtValue::Float(_) | CtValue::Float128(_) | CtValue::Bool(_)
            ) {
                let Some(ty) = recv_ty.or_else(|| self.default_scalar_ty(&base)) else {
                    return self.fail(env, n, Problem::NeedsVm);
                };
                if let Some(v) =
                    self.eval_ext_method(env, n, ty, Some(base), method_name, &args)?
                {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            let callee = self.member(env, callee_node, base, method_name)?;
            return self.call_callee(env, n, callee, &args);
        }
        // Overloaded free function calls at compile time (`f(a, 3)` vs `f(a, "hello")`).
        if tree.kind(callee_node) == K::Name {
            let (name, _) = self.ident(env.file, callee_node);
            if env.get(name).is_none()
                && let Lookup::Found(ids) = lookup(&self.s.sources, &self.s.entities, env.file, name)
                && ids.len() > 1
            {
                let mut matched: SmallVec<[EntityId; 2]> = SmallVec::new();
                let mut best_vm = 0usize;
                for f in ids {
                    if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
                        continue;
                    }
                    let Header::Function(h) = self.header(f)? else {
                        continue;
                    };
                    if let Some(vm_count) = self.ct_match_params(env, &h.params, 0, &args)? {
                        if vm_count > best_vm {
                            matched.clear();
                            best_vm = vm_count;
                        }
                        if vm_count == best_vm {
                            matched.push(f);
                        }
                    }
                }
                if matched.len() == 1 {
                    return self.call_fn(env, n, matched[0], &args);
                }
            }
        }
        let callee = self.fold(env, callee_node)?;
        self.call_callee(env, n, callee, &args)
    }

    pub(super) fn call_callee(
        &mut self,
        env: &Env,
        n: NodeId,
        callee: CtValue,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        match callee {
            CtValue::Builtin(path) => {
                let mut values = SmallVec::<[CtValue; 4]>::new();
                for &a in args {
                    values.push(self.fold(env, a)?);
                }
                self.builtin(env, n, &path, &values)
            }
            CtValue::Partial(partial) => {
                let target = partial.target;
                let (specs, is_fn, is_trait): (SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]>, bool, bool) =
                    match self.header(target)? {
                        Header::Record(r) => (r.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, false),
                        Header::Enum(e) => (e.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, false),
                        Header::Trait(t) => (t.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, true),
                        Header::Function(fh) => {
                            (fh.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), true, false)
                        }
                        _ => return self.fail(env, n, Problem::NeedsVm),
                    };
                match self.resolve_generic_slots(
                    env,
                    n,
                    target,
                    &specs,
                    Some(&partial.slots),
                    args,
                    !self.allow_infer,
                )? {
                    GenericSlotResult::Partial(next) => Ok(CtValue::Partial(Box::new(next))),
                    GenericSlotResult::Complete(values) => {
                        if is_fn {
                            self.apply(env, n, target, &values)
                        } else if is_trait {
                            let ty = self.s.types.intern(Type::Nominal {
                                entity: target,
                                args: values.into(),
                            });
                            Ok(CtValue::Type(ty))
                        } else {
                            self.instantiate_nominal(env, n, target, values)
                        }
                    }
                }
            }
            CtValue::Function(f) if crate::types::traits::is_trait(self.s.entities.get(f).kind) => {
                self.fold_trait_call(env, n, f, args)
            }
            CtValue::Function(f) => {
                if !self.allow_infer && self.has_partial_arg(env.file, args) {
                    if let Header::Function(fh) = self.header(f)? {
                        let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                            fh.params.iter().map(|p| (p.name, p.ty, p.default)).collect();
                        return match self.resolve_generic_slots(env, n, f, &specs, None, args, true)? {
                            GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                            GenericSlotResult::Complete(values) => self.apply(env, n, f, &values),
                        };
                    }
                }
                self.call_fn(env, n, f, args)
            }
            CtValue::Variant { ty, index } => self.call_variant(env, n, ty, &[], index, args),
            CtValue::Type(t) => match self.s.types.get(t) {
                // a generic type applied to its arguments: `Pair(i32)` or trait call `From(Dst, Src)` / `Deref(P, .inout)`
                Type::Nominal { entity, args: none } if none.is_empty() => {
                    let entity = *entity;
                    if crate::types::traits::is_trait(self.s.entities.get(entity).kind) {
                        return self.fold_trait_call(env, n, entity, args);
                    }
                    let tree = self.tree(env.file);
                    let use_slots = (!self.allow_infer && self.has_partial_arg(env.file, args))
                        || args.iter().any(|&a| tree.kind(a) == K::NamedArg);
                    if use_slots {
                        let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                            match self.header(entity)? {
                                Header::Record(r) => r.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                Header::Enum(e) => e.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                Header::Trait(t) => t.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                _ => SmallVec::new(),
                            };
                        return match self.resolve_generic_slots(
                            env,
                            n,
                            entity,
                            &specs,
                            None,
                            args,
                            !self.allow_infer,
                        )? {
                            GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                            GenericSlotResult::Complete(values) => {
                                self.instantiate_nominal(env, n, entity, values)
                            }
                        };
                    }
                    let mut values = Vec::with_capacity(args.len());
                    for &a in args {
                        values.push(self.fold_or_vm(env, a)?);
                    }
                    self.instantiate_nominal(env, n, entity, values)
                }
                _ => self.fail(env, n, Problem::NeedsVm),
            },
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// A call of the function `f`: its arguments bound to its parameters by position, then by name (the rest take
    /// their defaults), and its one-expression body folded with them.
    pub(super) fn call_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        self.call_fn_with_ext(env, n, f, args, None, &[], &[], None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_fn_with_ext(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
        recv: Option<(CtValue, TypeId)>,
        ext_bindings: &[(IdentifierId, CtValue)],
        ext_args: &[CtValue],
        ext_owner: Option<EntityId>,
    ) -> Result<CtValue, Stop> {
        if recv.is_none() {
            if let Some(v) = self.eval_schema_fn(env, n, f, args)? {
                return Ok(v);
            }
        }
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let tree = self.tree(env.file);
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        let mut named = SmallVec::<[(IdentifierId, NodeId); 2]>::new();
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                named.push((self.ident(env.file, tree.child(a, 0)).0, tree.child(a, 1)));
            } else {
                positional.push(a);
            }
        }
        let self_offset = usize::from(recv.is_some());
        let variadic_idx = h
            .params
            .iter()
            .enumerate()
            .skip(self_offset)
            .find_map(|(i, p)| p.variadic.map(|_| i));
        if variadic_idx.is_none() && self_offset + positional.len() > h.params.len() {
            let what = format!(
                "at most {} argument(s), not {}",
                h.params.len() - self_offset,
                positional.len()
            );
            return self.fail(env, n, Problem::BadArguments { what });
        }
        if let Some(&(name, _)) = named
            .iter()
            .find(|(name, _)| !h.params[self_offset..].iter().any(|p| p.name == *name))
        {
            let what = format!("no parameter `{}`", self.text(name));
            return self.fail(env, n, Problem::BadArguments { what });
        }
        let mut given: SmallVec<[Option<CtValue>; 4]> = SmallVec::with_capacity(h.params.len());
        let mut given_tys: SmallVec<[Option<TypeId>; 4]> = SmallVec::with_capacity(h.params.len());
        if let Some((base, recv_ty)) = recv {
            given.push(Some(base));
            given_tys.push(Some(recv_ty));
        }
        for (i, p) in h.params.iter().enumerate().skip(self_offset) {
            let pos_idx = i - self_offset;
            if Some(i) == variadic_idx {
                if let Some(&(_, a)) = named.iter().find(|(name, _)| *name == p.name) {
                    let v = self.fold(env, a)?;
                    given.push(Some(v));
                    given_tys.push(Some(p.ty));
                } else {
                    let mut packed = Vec::new();
                    for &a in positional.get(pos_idx..).unwrap_or(&[]) {
                        if tree.kind(a) == K::Spread {
                            let inner = tree.child(a, 0);
                            match self.fold(env, inner)? {
                                CtValue::Array(items) | CtValue::Tuple(items) => {
                                    packed.extend(items.iter().cloned());
                                }
                                other => packed.push(other),
                            }
                        } else {
                            packed.push(self.fold(env, a)?);
                        }
                    }
                    given.push(Some(CtValue::Array(packed.into())));
                    given_tys.push(Some(p.ty));
                }
                continue;
            }
            let node = if variadic_idx.is_some_and(|vi| i > vi) {
                named
                    .iter()
                    .find(|(name, _)| *name == p.name)
                    .map(|&(_, a)| a)
            } else {
                positional.get(pos_idx).copied().or_else(|| {
                    named
                        .iter()
                        .find(|(name, _)| *name == p.name)
                        .map(|&(_, a)| a)
                })
            };
            let (value, arg_ty) = match node {
                Some(a) if self.is_code_type(p.ty) => {
                    let v = match tree.kind(a) {
                        K::Quote => self.fold_quote(env, a)?,
                        K::Name
                            if matches!(
                                env.get(self.ident(env.file, a).0),
                                Some(CtValue::Code(_))
                            ) =>
                        {
                            env.get(self.ident(env.file, a).0).expect("checked").clone()
                        }
                        K::Call => {
                            let saved_problems = self.problems.len();
                            match self.fold(env, a) {
                                Ok(v @ CtValue::Code(_)) => v,
                                Ok(_) | Err(Stop::Failed) => {
                                    self.problems.truncate(saved_problems);
                                    CtValue::Code(Box::new(CtCode::Node {
                                        file: env.file,
                                        node: a,
                                    }))
                                }
                                Err(stop) => return Err(stop),
                            }
                        }
                        _ => CtValue::Code(Box::new(CtCode::Node {
                            file: env.file,
                            node: a,
                        })),
                    };
                    (Some(v), None)
                }
                Some(a) if p.value_match.is_some() => {
                    let _ = a;
                    (Some(CtValue::Tuple(std::sync::Arc::from([]))), Some(self.s.types.unit()))
                }
                Some(a) => {
                    let expected =
                        matches!(self.s.types.get(p.ty), Type::Nominal { .. }).then_some(p.ty);
                    let v = self.fold_expected(env, a, expected)?;
                    (Some(v), self.last_expr_ty)
                }
                None => (None, None),
            };
            given.push(value);
            given_tys.push(arg_ty);
        }
        self.run_with_ext_full(
            env,
            n,
            f,
            &given,
            &given_tys,
            ext_bindings,
            ext_owner,
            ext_args,
        )
    }

    pub fn apply(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        if args.len() > h.params.len() {
            return Err(Stop::Failed);
        }
        let mut given: SmallVec<[Option<CtValue>; 4]> = SmallVec::with_capacity(h.params.len());
        for a in args {
            given.push(Some(a.clone()));
        }
        given.resize(h.params.len(), None);
        self.run(env, n, f, &given)
    }

    /// Runs `f`'s body (expression or compile-time block) with its parameters bound: the values given, the defaults
    /// for the rest. Pure non-`Code` functions are memoized per function and arguments.
    pub(crate) fn run_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
    ) -> Result<CtValue, Stop> {
        self.run(env, n, f, given)
    }

    fn run(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
    ) -> Result<CtValue, Stop> {
        let empty_tys: SmallVec<[Option<TypeId>; 4]> = smallvec::smallvec![None; given.len()];
        self.run_with_ext_full(env, n, f, given, &empty_tys, &[], None, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_ext_full(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
        given_tys: &[Option<TypeId>],
        ext_bindings: &[(IdentifierId, CtValue)],
        ext_owner: Option<EntityId>,
        ext_args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let memoize = !h.is_code_fn();
        // Fast memo lookup BEFORE setting up `Env`, resolving every parameter type, or re-folding `where` clauses!
        // Only hits for concrete, previously-validated calls with all arguments supplied (covers `SInt(32)`, `UInt(8)`,
        // `Integer(T)`, scalar ext methods, etc.).
        if memoize
            && given.len() == h.params.len()
            && given.iter().all(Option::is_some)
            && Some(f) != self.s.well_known.loc_of
            && Some(f) != self.s.well_known.has_op
            && !crate::comptime::target::is_target_binding(self.s, f)
            && h.result.is_none_or(|rt| {
                !self.s.types.has_param(rt)
                    && !matches!(self.s.types.get(rt), Type::Dependent { .. })
            })
        {
            let mut fast_vals: SmallVec<[CtValue; 4]> =
                SmallVec::with_capacity(ext_bindings.len() + given.len());
            for (_, val) in ext_bindings {
                fast_vals.push(val.clone());
            }
            for g in given {
                fast_vals.push(g.as_ref().unwrap().clone());
            }
            let fast_has_symbolic_array = fast_vals.iter().any(|v| {
                matches!(v, CtValue::Array(items) if items.iter().any(|x| self.is_generic(x)))
            });
            if !fast_has_symbolic_array {
                self.generic_stop(&fast_vals)?;
            }
            let key = (f, fast_vals);
            if let Some(v) = self.lookup_memo(&key) {
                if let Some(ret_ty) = h.result {
                    self.last_expr_ty = Some(ret_ty);
                }
                return Ok(v);
            }
        }
        let fn_entity = self.s.entities.get(f);
        let mut inner = Env::new(fn_entity.file);
        let mut memo_vals: SmallVec<[CtValue; 4]> =
            SmallVec::with_capacity(ext_bindings.len() + h.params.len());
        for (name, val) in ext_bindings {
            inner.bind(*name, val.clone());
            memo_vals.push(val.clone());
        }
        let mut values: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(h.params.len());
        let mut param_tys: SmallVec<[Option<TypeId>; 4]> = SmallVec::with_capacity(h.params.len());
        for (idx, (p, value)) in h.params.iter().zip(given).enumerate() {
            let value = match (value, p.default) {
                (Some(v), _) => v.clone(),
                (None, Some(d)) => {
                    let expected = if p.ty == self.s.types.type_type() {
                        None
                    } else {
                        self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, p.ty)?
                            .or_else(|| {
                                matches!(self.s.types.get(p.ty), Type::Nominal { .. })
                                    .then_some(p.ty)
                            })
                    };
                    self.fold_expected(&inner, d, expected)?
                }
                (None, None) => {
                    let what = format!("an argument for `{}`", self.text(p.name));
                    return self.fail(env, n, Problem::BadArguments { what });
                }
            };
            let resolved_ty = if p.ty == self.s.types.type_type() {
                inner.bind(p.name, value.clone());
                Some(p.ty)
            } else {
                let resolved_ty = if let Some(crate::types::header::Variadic::Inferred {
                    elem,
                    count_name,
                    ..
                }) = p.variadic
                    && let CtValue::Array(items) = &value
                {
                    let count_val = CtValue::Int(items.len() as i128);
                    if let Some(cn) = count_name {
                        inner.bind(cn, count_val.clone());
                    }
                    self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, elem)?
                        .map(|elem_ty| {
                            self.s.types.intern(Type::Array {
                                elem: elem_ty,
                                len: count_val,
                            })
                        })
                } else {
                    match self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, p.ty)? {
                        Some(t) => Some(t),
                        None => given_tys.get(idx).copied().flatten(),
                    }
                };
                if let Some(ty) = resolved_ty {
                    inner.bind_typed(p.name, value.clone(), ty);
                } else {
                    inner.bind(p.name, value.clone());
                }
                resolved_ty
            };
            param_tys.push(resolved_ty);
            memo_vals.push(value.clone());
            values.push(value);
        }
        // a generic signature computes it at each call, whatever the body — except a slice with
        // symbolic elements (e.g. `[$D0]`), whose length-only methods can still run on the DIL VM.
        let has_symbolic_array = memo_vals.iter().any(|v| {
            matches!(v, CtValue::Array(items) if items.iter().any(|x| self.is_generic(x)))
        });
        if !has_symbolic_array {
            self.generic_stop(&memo_vals)?;
        }
        // Enforce any `where` constraints on the function / extension method once all binders are bound.
        for &w in &h.where_ {
            let saved_problems = self.problems.len();
            match self.fold_where(&inner, w) {
                Ok(CtValue::Bool(true)) => {}
                Ok(CtValue::Bool(false)) => {
                    let why = crate::types::why::why_false(self, env.file, &inner, w);
                    return self.fail(env, n, Problem::WhereFalse { of: "call".to_owned(), why });
                }
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                _ => {
                    self.problems.truncate(saved_problems);
                }
            }
        }
        if let Some(raw_ret) = h.result
            && let Some(ret_ty) =
                self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, raw_ret)?
        {
            inner.expected_ret_ty = Some(ret_ty);
        }
        if Some(f) == self.s.well_known.loc_of {
            return self.eval_loc_of(env, n, &values);
        }
        if Some(f) == self.s.well_known.has_op {
            return self.eval_has_op(env, n, &values);
        }
        // before the VM bindings: the build answers it (the checker refuses it outside a marked function)
        if Some(f) == self.s.well_known.target_stripped {
            if let Some(ret_ty) = inner.expected_ret_ty {
                self.last_expr_ty = Some(ret_ty);
            }
            return Ok(CtValue::Bool(!self.s.build.safety_checks));
        }
        if crate::comptime::host::is_vm_compiler_binding(self.s, f) {
            let call_at = self.tree(env.file).span(n).start_index();
            let res = crate::comptime::host::dispatch_compiler_binding(
                self.s,
                self.stages,
                f,
                &values,
                &[],
                &[],
                env.file,
                call_at,
            );
            self.emitted_diags.extend(crate::comptime::host::take_emitted_diags());
            return match res {
                Ok(v) => {
                    if let Some(ret_ty) = inner.expected_ret_ty {
                        self.last_expr_ty = Some(ret_ty);
                    }
                    Ok(v)
                }
                Err(_) => {
                    if let Some(k) = crate::comptime::host::take_wait_key() {
                        Err(Stop::Wait(k))
                    } else {
                        self.fail(env, n, Problem::NeedsVm)
                    }
                }
            };
        }
        if crate::comptime::target::is_target_binding(self.s, f)
            && let Some(v) =
                crate::comptime::target::eval_target_binding(self.s, self.stages, f, &values, true)?
        {
            if let Some(ret_ty) = inner.expected_ret_ty {
                self.last_expr_ty = Some(ret_ty);
            }
            return Ok(v);
        }
        let (block_body, is_ir_body) =
            if h.body.is_none() && matches!(fn_entity.kind, EntityKind::Function(_)) {
                let fn_tree = self.tree(fn_entity.file);
                let b = fn_tree.child(fn_tree.child(fn_entity.node, 3), 4);
                ((fn_tree.kind(b) == K::Block).then_some(b), fn_tree.kind(b) == K::IrBody)
            } else {
                (None, false)
            };
        if h.body.is_none() && block_body.is_none() && !is_ir_body {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let memoize = !h.is_code_fn();
        let key = if memoize {
            (f, memo_vals)
        } else {
            (f, SmallVec::new())
        };
        if memoize && let Some(v) = self.lookup_memo(&key) {
            if let Some(ret_ty) = inner.expected_ret_ty {
                self.last_expr_ty = Some(ret_ty);
            }
            return Ok(v);
        }
        if self.depth >= MAX_DEPTH {
            return self.fail(env, n, Problem::TooDeep);
        }
        let vm_ret_ty = inner
            .expected_ret_ty
            .or_else(|| h.result.is_none().then(|| self.s.types.unit()));
        if let Some(ret_ty) = vm_ret_ty
            && let Some((v, pure)) =
                self.try_run_on_vm(env, n, f, h, &param_tys, &values, ext_args, ret_ty)?
        {
            self.last_expr_ty = Some(ret_ty);
            if !pure {
                self.impure = true;
            }
            if memoize && pure {
                self.store_memo(key, &v);
            }
            return Ok(v);
        }
        if has_symbolic_array && self.generic {
            return Err(Stop::Generic);
        }
        if is_ir_body {
            return self.fail(env, n, Problem::NeedsVm);
        }
        // For non-`core`, non-type-level, runtime-typed functions with an imperative block body
        // (including `Code`-returning macro functions), route to the DIL VM rather than falling
        // back to the AST block interpreter.
        if block_body.is_some()
            && !self.generic
            && env.vars.is_empty()
            && vm_ret_ty.is_some_and(|rt| {
                rt != self.s.types.type_type() && self.is_vm_runtime_type(rt).unwrap_or(false)
            })
            && param_tys.iter().all(|pt| {
                pt.is_some_and(|t| {
                    t != self.s.types.type_type() && self.is_vm_runtime_type(t).unwrap_or(false)
                })
            })
        {
            let in_core = self.s.workspace.core == Some(self.s.sources.get(fn_entity.file).package);
            if !in_core {
                return self.fail(env, n, Problem::NeedsVm);
            }
        }
        let prev_diags = self.emitted_diags.len();
        self.depth += 1;
        let result = if let Some(body) = h.body {
            self.fold_expected(&inner, body, inner.expected_ret_ty)
        } else {
            let exp = inner.expected_ret_ty;
            match self.fold_block_flow_expected(&mut inner, block_body.expect("checked"), exp) {
                Ok(BlockFlow::Value(v) | BlockFlow::Return(v)) => Ok(v),
                Err(e) => Err(e),
            }
        };
        self.depth -= 1;
        let v = result?;
        if let Some(ret_ty) = inner.expected_ret_ty {
            self.last_expr_ty = Some(ret_ty);
        }
        if memoize && self.emitted_diags.len() == prev_diags {
            self.store_memo(key, &v);
        }
        Ok(v)
    }


}
