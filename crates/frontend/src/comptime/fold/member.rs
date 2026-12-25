//! Compile-time name lookup, entity/module/package path resolution, member/field/variant projection.

use super::*;

impl<'a> Folder<'a> {
    // MARK: Names

    pub(super) fn name(&mut self, env: &Env, n: NodeId, name: IdentifierId) -> Result<CtValue, Stop> {
        if self.allow_infer && name == self.s.common.wildcard {
            return Ok(CtValue::Type(self.s.types.deferred()));
        }
        if let Some(v) = env.get(name) {
            return Ok(v.clone());
        }
        let s = self.s;
        let cached = match self.caches.as_deref() {
            Some(c) => c
                .lookups
                .get(&(env.file, name))
                .map(|v| (v.len(), v.first().copied())),
            None => s
                .check_caches
                .lookups
                .get(&(env.file, name))
                .map(|v| (v.len(), v.first().copied())),
        };
        if let Some((len, first)) = cached {
            return if len == 1 {
                self.entity(env, n, first.expect("one"))
            } else {
                self.fail(env, n, Problem::NeedsVm)
            };
        }
        // Fast-path lookup without computing Levenshtein did-you-mean suggestions; only compute a suggestion
        // if both scope lookup and `fn.ident` resolvers fail (avoids O(|scope|) edit distance on `f32x4`/`i24`/etc.).
        match lookup(&s.sources, &s.entities, env.file, name) {
            Lookup::Found(ids) => {
                let len = ids.len();
                let first = ids.first().copied();
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches
                        .lookups
                        .insert((env.file, name), SmallVec::from_slice(&ids));
                }
                if len == 1 {
                    self.entity(env, n, first.expect("one"))
                } else {
                    // an overload set is a call's to pick, which needs argument types
                    self.fail(env, n, Problem::NeedsVm)
                }
            }
            Lookup::Ambiguous(_) => {
                let name = self.text(name).to_string();
                self.fail(env, n, Problem::AmbiguousName { name })
            }
            Lookup::Wait(f) => Err(self.wait_declared(f)),
            Lookup::Missing => {
                // the compiler's own word for the type of types
                if name == s.common.type_kw {
                    return Ok(CtValue::Type(s.types.type_type()));
                }
                if let Some(v) = self.try_ident_resolver(env, n, name)? {
                    return Ok(v);
                }
                let suggestion = if self.silent {
                    None
                } else {
                    suggest_in_scope(&s.sources, &s.entities, env.file, name)
                };
                let text = self.text(name).to_string();
                self.fail(
                    env,
                    n,
                    Problem::UnknownName {
                        name: text,
                        suggestion,
                    },
                )
            }
        }
    }

    /// Tries every visible `fn.ident(...)` patterned identifier resolver in `env.file` against `name`.
    ///
    /// Returns `Ok(Some(value))` on the first matching resolver whose `where` clauses all hold,
    /// `Ok(None)` if no resolver matches, or `Err(Stop::Wait(k))` if a resolver's declaration/header isn't ready.
    pub fn try_ident_resolver(
        &mut self,
        env: &Env,
        n: NodeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let resolvers = if let Some(cached) = self.caches.as_deref().and_then(|c| c.ident_resolvers.get(&env.file)) {
            if cached.is_empty() {
                return Ok(None);
            }
            cached.clone()
        } else {
            let r = match crate::names::scope::visible_ident_resolvers(
                &self.s.sources,
                &self.s.entities,
                env.file,
            ) {
                Ok(r) => r,
                Err(file) => return Err(self.wait_declared(file)),
            };
            if let Some(c) = self.caches.as_deref_mut() {
                c.ident_resolvers.insert(env.file, r.clone());
            }
            r
        };
        if resolvers.is_empty() {
            return Ok(None);
        }
        let text = self.text(name).to_owned();
        for e in resolvers {
            // Fast AST prefix pre-check before touching the resolver's header (avoids unnecessary waits and cycles).
            let entity = *self.s.entities.get(e);
            let et = self.tree(entity.file);
            let fn_node = et.child(entity.node, 3);
            let params_node = et.child(fn_node, 1);
            if let Some(first) = et.nodes(params_node).next()
                && et.kind(first) == K::Str
                && let Some(tok) = et.token(first)
                && self.tokens(entity.file).get_kind(tok) == Tok::StringLiteral
            {
                let prefix = self
                    .s
                    .stores
                    .string_literals()
                    .get(self.tokens(entity.file).get_string_literal(tok));
                if !text.starts_with(prefix) {
                    continue;
                }
            }
            let Header::Function(h) = self.header(e)? else {
                continue;
            };
            if h.ident_pattern.is_empty() {
                continue;
            }
            let Some(args) = match_ident_pattern(&text, &h.ident_pattern) else {
                continue;
            };
            let param_names: SmallVec<[IdentifierId; 4]> =
                h.params.iter().map(|p| p.name).collect();
            let wheres: SmallVec<[NodeId; 2]> = h.where_.iter().copied().collect();
            if !wheres.is_empty() {
                let mut w_env = Env::new(entity.file);
                for (&p_name, arg) in param_names.iter().zip(&args) {
                    w_env.bind(p_name, arg.clone());
                }
                let saved_problems = self.problems.len();
                let mut ok = true;
                for w in wheres {
                    match self.fold(&w_env, w) {
                        Ok(CtValue::Bool(true)) => {}
                        Ok(CtValue::Bool(false)) => {
                            ok = false;
                            break;
                        }
                        Err(Stop::Wait(k)) => {
                            self.problems.truncate(saved_problems);
                            return Err(Stop::Wait(k));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                self.problems.truncate(saved_problems);
                if !ok {
                    continue;
                }
            }
            let val = self.apply(env, n, e, &args)?;
            return Ok(Some(val));
        }
        Ok(None)
    }

    /// What naming the entity `e` gives.
    pub(super) fn entity(&mut self, env: &Env, n: NodeId, e: EntityId) -> Result<CtValue, Stop> {
        let entity = self.s.entities.get(e);
        match entity.kind {
            EntityKind::Constant => match self.header(e)? {
                Header::Constant(v) => {
                    let v = v.clone();
                    if let Some(ty) = self.s.entities.const_type(e) {
                        self.last_expr_ty = Some(ty);
                    }
                    Ok(v)
                }
                _ => Err(Stop::Failed),
            },
            EntityKind::Struct
            | EntityKind::Enum
            | EntityKind::Union
            | EntityKind::Trait
            | EntityKind::Function(crate::units::entity::Flavour::Trait) => Ok(
                CtValue::Type(self.s.entities.nominal_type(e, &self.s.types)),
            ),
            EntityKind::Function(_) | EntityKind::Instance => Ok(CtValue::Function(e)),
            EntityKind::Import(Import::Compiler) => Ok(CtValue::Builtin(Box::new([]))),
            EntityKind::Import(Import::Module(f)) => Ok(CtValue::Module(f)),
            EntityKind::Import(_) => Err(Stop::Failed),
            EntityKind::Variable
            | EntityKind::Operator
            | EntityKind::Extension
            | EntityKind::Library
            | EntityKind::Comptime => {
                let name = entity
                    .name
                    .map(|n| self.text(n).to_string())
                    .unwrap_or_default();
                self.fail(env, n, Problem::NotCompileTime { name })
            }
        }
    }

    /// Handles trait-qualified associated type/constant projection (`Trait(Subject, Args...).Assoc`,
    /// e.g. `TryFrom(Dst, Src).Error`, `Iterator(T).Item`, `Index(T).Rank`).
    /// Returns `Ok(None)` when `base_node` is not a trait application.
    pub(super) fn try_trait_assoc_projection(
        &mut self,
        env: &Env,
        n: NodeId,
        mut base_node: NodeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let tree = self.tree(env.file);
        while tree.kind(base_node) == K::Paren {
            base_node = tree.child(base_node, 0);
        }
        if tree.kind(base_node) != K::Call {
            return Ok(None);
        }
        let callee_node = tree.child(base_node, 0);
        if !matches!(tree.kind(callee_node), K::Name | K::Member) {
            return Ok(None);
        }
        let saved_probs = self.problems.len();
        let callee = match self.fold(env, callee_node) {
            Ok(v) => v,
            Err(Stop::Wait(k)) => {
                self.problems.truncate(saved_probs);
                return Err(Stop::Wait(k));
            }
            Err(_) => {
                self.problems.truncate(saved_probs);
                return Ok(None);
            }
        };
        // the trait as a type (`Nominal`), or as the `fn.trait` a `trait { }` declaration is (`Deref(P).Target`)
        let tr = match callee {
            CtValue::Type(ct_ty) => match self.s.types.get(ct_ty) {
                Type::Nominal { entity, args } if args.is_empty() => *entity,
                _ => return Ok(None),
            },
            CtValue::Function(f) => f,
            _ => return Ok(None),
        };
        if !crate::types::traits::is_trait(self.s.entities.get(tr).kind) {
            return Ok(None);
        }
        let Header::Trait(th) = self.header(tr)? else {
            return Ok(None);
        };
        let th_params = th.params.clone();
        let arg_nodes: SmallVec<[NodeId; 4]> = tree.nodes(base_node).skip(1).collect();
        if arg_nodes.is_empty() || arg_nodes.len() > 1 + th_params.len() {
            return Ok(None);
        }
        let subject_val = self.fold(env, arg_nodes[0])?;
        self.generic_stop(std::slice::from_ref(&subject_val))?;
        let CtValue::Type(subject) = subject_val else {
            return self.fail(env, arg_nodes[0], Problem::NotAType);
        };
        let trait_args = self.resolve_trait_call_args(env, base_node, tr, &th_params, &arg_nodes[1..])?;
        self.generic_stop(&trait_args)?;
        let from = self.call_site_file.unwrap_or(env.file);
        match crate::types::traits::assoc_of_trait(
            self,
            from,
            tr,
            &trait_args,
            subject,
            name,
        )? {
            Some(val) => Ok(Some(val)),
            None => {
                let tr_name = self
                    .s
                    .entities
                    .get(tr)
                    .name
                    .map(|id| self.text(id))
                    .unwrap_or("Trait");
                let subj_name = crate::types::display::name(self.s, subject);
                let mem_name = self.text(name);
                self.fail(
                    env,
                    n,
                    Problem::BadArguments {
                        what: format!(
                            "a conformance of `{subj_name}` to `{tr_name}` defining `{mem_name}`"
                        ),
                    },
                )
            }
        }
    }

    /// Looks up field `name` on a compile-time `CtValue::Record`, searching direct fields first and
    /// recursively through `using` promoted fields when `base_ty` is known.
    pub(super) fn lookup_record_field(
        &mut self,
        fields: &[(IdentifierId, CtValue)],
        base_ty: Option<TypeId>,
        name: IdentifierId,
        depth: u8,
    ) -> Result<Option<(CtValue, Option<TypeId>)>, Stop> {
        if depth >= 16 {
            return Ok(None);
        }
        let rec_header = if let Some(bt) = base_ty
            && let Type::Nominal { entity, args } = self.s.types.get(bt).clone()
        {
            match self.header(entity)? {
                Header::Record(h) => Some((entity, args, h)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((_, v)) = fields.iter().find(|(f, _)| *f == name) {
            let fty = rec_header.as_ref().and_then(|(entity, args, h)| {
                h.fields
                    .iter()
                    .find(|f| f.name == name)
                    .map(|f| crate::types::subst::subst(self.s, f.ty, *entity, args))
            });
            return Ok(Some((v.clone(), fty)));
        }
        if let Some((entity, args, h)) = rec_header {
            let using_fields: SmallVec<[(IdentifierId, TypeId); 4]> = h
                .fields
                .iter()
                .filter(|f| f.using)
                .map(|f| (f.name, crate::types::subst::subst(self.s, f.ty, entity, &args)))
                .collect();
            for (uname, uty) in using_fields {
                if let Some((_, CtValue::Record(sub_fields))) = fields.iter().find(|(f, _)| *f == uname)
                    && let Some(hit) = self.lookup_record_field(sub_fields, Some(uty), name, depth + 1)?
                {
                    return Ok(Some(hit));
                }
            }
        }
        Ok(None)
    }

    /// `base.name`: a path in `builtin`, a module's name, an enum's variant.
    pub(super) fn member(
        &mut self,
        env: &Env,
        n: NodeId,
        base: CtValue,
        name: IdentifierId,
    ) -> Result<CtValue, Stop> {
        self.member_with_ty(env, n, base, None, name)
    }

    pub(super) fn member_with_ty(
        &mut self,
        env: &Env,
        n: NodeId,
        base: CtValue,
        base_ty: Option<TypeId>,
        name: IdentifierId,
    ) -> Result<CtValue, Stop> {
        // `.Type`: the compiler's member of every value, its type (frontend-syntax.md section 19)
        if let CtValue::Typed(t) = base {
            if name == self.s.common.type_field {
                return Ok(CtValue::Type(t));
            }
            if let Some(fty) = self.field_type_of(env, t, name)? {
                return Ok(CtValue::Typed(fty));
            }
            return self.fail(env, n, Problem::NeedsVm);
        }
        if name == self.s.common.type_field
            && let Some(bt) = base_ty
        {
            return Ok(CtValue::Type(bt));
        }
        if let Some(v) = self.eval_value_member(&base, name) {
            return Ok(v);
        }
        if let CtValue::Record(fields) = &base {
            if let Some((val, fty)) = self.lookup_record_field(fields, base_ty, name, 0)? {
                self.last_expr_ty = fty;
                return Ok(val);
            }
            let name = self.text(name);
            return self.fail(
                env,
                n,
                Problem::UnknownName {
                    name: format!(".{name}"),
                    suggestion: None,
                },
            );
        }
        match base {
            CtValue::Builtin(path) => {
                let mut path = path.into_vec();
                path.push(name);
                Ok(CtValue::Builtin(path.into()))
            }
            CtValue::Module(m) => {
                let s = self.s;
                match offered(&s.sources, &s.entities, m, name, env.file) {
                    Offered::Found(ids) if ids.len() == 1 => self.entity(env, n, ids[0]),
                    Offered::Found(_) => self.fail(env, n, Problem::NeedsVm),
                    Offered::Wait(w) => Err(self.wait_declared(w)),
                    Offered::Private(_) | Offered::Missing => {
                        let name = self.text(name).to_string();
                        self.fail(
                            env,
                            n,
                            Problem::UnknownName {
                                name,
                                suggestion: None,
                            },
                        )
                    }
                }
            }
            CtValue::FieldSpec(fs) => match self.eval_field_spec_member(&fs, name) {
                Some(v) => Ok(v),
                None => self.fail(env, n, Problem::NeedsVm),
            },
            CtValue::Type(t) => {
                self.generic_stop(&[CtValue::Type(t)])?;
                if let Type::Nominal { entity, .. } = *self.s.types.get(t)
                    && Some(entity) == self.s.well_known.schema.default
                    && self.s.stores.identifiers().get(name) == "none"
                {
                    return Ok(CtValue::Default(Box::new(crate::comptime::value::CtDefault::None)));
                }
                if let Some((_, _, v)) = self
                    .assoc_overrides
                    .iter()
                    .rev()
                    .find(|&&(ot, on, _)| ot == t && on == name)
                {
                    return Ok(v.clone());
                }
                // a name that is no variant may still be a member of the enum's extensions (`T.Output`)
                let enum_entity = match self.s.types.get(t) {
                    Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Enum => Some(*entity),
                    _ => None,
                };
                if let Some(entity) = enum_entity
                    && let Header::Enum(h) = self.header(entity)?
                    && h.variants.iter().any(|v| v.name == name)
                    && let Some(v) = self.variant(env, n, entity, name)?
                {
                    return Ok(v);
                }
                let from = self.call_site_file.unwrap_or(env.file);
                let members = crate::types::traits::members_of(self, from, t, Some(name))?;
                if !members.is_empty() {
                    let mut agreed: Option<CtValue> = None;
                    let mut conflict = false;
                    for (m, ext_args) in &members {
                        let m_ent = *self.s.entities.get(*m);
                        let owner = m_ent.owner;
                        let resolved = if Some(*m) == self.s.well_known.type_fn_params {
                            match self.s.types.get(t).clone() {
                                Type::Fn { params, .. } | Type::SomeFn { params, .. } => {
                                    CtValue::Type(self.s.types.intern(Type::Tuple {
                                        elems: params,
                                        names: Box::new([]),
                                    }))
                                }
                                _ => return self.fail(env, n, Problem::NeedsVm),
                            }
                        } else if Some(*m) == self.s.well_known.type_fn_result {
                            match self.s.types.get(t).clone() {
                                Type::Fn { result, .. } | Type::SomeFn { result, .. } => {
                                    CtValue::Type(result)
                                }
                                _ => return self.fail(env, n, Problem::NeedsVm),
                            }
                        } else if m_ent.kind == EntityKind::Constant
                            && let Some(ext) = owner
                            && !ext_args.is_empty()
                        {
                            self.eval_ext_constant(*m, ext, t, ext_args)?
                        } else {
                            let val = self.entity(env, n, *m)?;
                            match (val, owner) {
                                (CtValue::Param { owner: po, index }, Some(ext)) if po == ext => {
                                    ext_args
                                        .get(index as usize)
                                        .cloned()
                                        .unwrap_or(CtValue::Param { owner: po, index })
                                }
                                (CtValue::Type(mt), Some(ext)) if !ext_args.is_empty() => {
                                    if let Type::Param { owner: po, index } = *self.s.types.get(mt)
                                        && po == ext
                                        && let Some(arg) = ext_args.get(index as usize)
                                    {
                                        arg.clone()
                                    } else {
                                        CtValue::Type(crate::types::subst::subst(
                                            self.s, mt, ext, ext_args,
                                        ))
                                    }
                                }
                                (v, _) => v,
                            }
                        };
                        match &agreed {
                            None => agreed = Some(resolved),
                            Some(prev) if *prev == resolved => {}
                            Some(_) => {
                                conflict = true;
                                break;
                            }
                        }
                    }
                    if conflict {
                        let ty_name = crate::types::display::name(self.s, t);
                        let mem_name = self.text(name);
                        return self.fail(
                            env,
                            n,
                            Problem::BadArguments {
                                what: format!(
                                    "an unambiguous `{mem_name}` on `{ty_name}` — qualify with `Trait({ty_name}, ...).{mem_name}`"
                                ),
                            },
                        );
                    }
                    if let Some(v) = agreed {
                        return Ok(v);
                    }
                }
                if members.is_empty()
                    && let Some(inferred) =
                        crate::types::traits::inferred_assoc_of(self, env.file, t, name)?
                {
                    return Ok(inferred);
                }
                if let Some(fty) = self.field_type_of(env, t, name)? {
                    return Ok(CtValue::Typed(fty));
                }
                // reports the variant the enum lacks
                if let Some(entity) = enum_entity {
                    self.variant(env, n, entity, name)?;
                }
                self.fail(env, n, Problem::NeedsVm)
            }
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// Resolves the static type of field `name` on record or named-tuple type `t` (following `using` fields
    /// and respecting field visibility from `env.file`). Used for compile-time `.Type` field queries such as
    /// `self.data.Type`, `Self.data.Type`, and `Outer.inner.x.Type`.
    pub(super) fn field_type_of(&self, env: &Env, t: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Stop> {
        match self.s.types.get(t).clone() {
            Type::Nominal { entity, args }
                if matches!(self.s.entities.get(entity).kind, EntityKind::Struct | EntityKind::Union) =>
            {
                let Header::Record(rh) = self.header(entity)? else {
                    return Ok(None);
                };
                let fields = self.s.resolve_record_fields_cached(self.stages, entity, &args, rh)?;
                let visible = |vis: crate::comptime::value::CtVisibility| match vis {
                    crate::comptime::value::CtVisibility::Public => true,
                    crate::comptime::value::CtVisibility::Package => {
                        let owner_file = self.s.entities.get(entity).file;
                        self.s.sources.get(owner_file).package == self.s.sources.get(env.file).package
                    }
                    crate::comptime::value::CtVisibility::File => {
                        self.s.entities.get(entity).file == env.file
                    }
                };
                if let Some(f) = fields.iter().find(|f| f.name == name) {
                    return Ok(visible(f.visibility)
                        .then(|| crate::types::subst::subst(self.s, f.ty, entity, &args)));
                }
                for f in fields.iter().filter(|f| f.using && visible(f.visibility)) {
                    let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                    if let Some(found) = self.field_type_of(env, fty, name)? {
                        return Ok(Some(found));
                    }
                }
                Ok(None)
            }
            Type::Tuple { elems, names } => {
                if let Some(i) = names.iter().position(|&m| m == name) {
                    return Ok(elems.get(i).copied());
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// The payload-less variant `name` of the enum `e`, if it is an enum and has one.
    pub(crate) fn variant(
        &mut self,
        env: &Env,
        n: NodeId,
        e: EntityId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        if self.s.entities.get(e).kind != EntityKind::Enum {
            return Ok(None);
        }
        let Header::Enum(h) = self.header(e)? else {
            return Err(Stop::Failed);
        };
        match h.variants.iter().position(|v| v.name == name) {
            Some(i) => Ok(Some(CtValue::Variant {
                ty: e,
                index: i as u32,
            })),
            None => {
                let text = self.text(name);
                let suggestion = crate::names::scope::suggest(
                    text,
                    h.variants.iter().map(|v| self.text(v.name)),
                );
                self.fail(
                    env,
                    n,
                    Problem::UnknownName {
                        name: format!(".{text}"),
                        suggestion,
                    },
                )
            }
        }
    }

    /// Resolves a fully-qualified package module path (`std.core.simd`) directly against workspace
    /// packages when the root identifier (`std`) is not shadowed by `env` or file scope.
    pub(super) fn resolve_package_module_path(&self, env: &Env, mut node: NodeId) -> Result<Option<FileId>, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let mut segs = SmallVec::<[IdentifierId; 4]>::new();
        loop {
            match tree.kind(node) {
                K::Name => {
                    let Some(tok) = tree.token(node) else { return Ok(None) };
                    segs.push(tokens.get_identifier(tok));
                    segs.reverse();
                    break;
                }
                K::Member => {
                    let (base, field) = tree.children2(node);
                    let Some(tok) = tree.token(field) else { return Ok(None) };
                    segs.push(tokens.get_identifier(tok));
                    node = base;
                }
                _ => return Ok(None),
            }
        }
        let root_id = segs[0];
        if env.get(root_id).is_some() {
            return Ok(None);
        }
        match lookup(&self.s.sources, &self.s.entities, env.file, root_id) {
            Lookup::Wait(f) => return Err(self.wait_declared(f)),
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

}
