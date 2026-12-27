//! Compile-time operators, `fn.op` VM dispatch, and type constructors.

use super::*;

impl<'a> Folder<'a> {
    // MARK: Operators

    /// [`Self::fold`] of a `where` clause or a part of one.
    pub(super) fn fold_where(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let outer = std::mem::replace(&mut self.in_where, true);
        let value = self.fold(env, n);
        self.in_where = outer;
        value
    }

    /// The clause a parameter `v: A | B` stands for: whether the type given for `v` is one of them, or the argument is
    /// one of the literals and variants among them (`i32 | .wrap | 3`).
    pub(super) fn param_choice(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let Some((name, choice)) = self.param_alternatives(env.file, n) else { return Err(Stop::Failed) };
        if let Some(CtValue::Tuple(entry)) = env.get(self.choice_name(name))
            && entry.first().is_some_and(|given| entry[1..].contains(given))
        {
            return Ok(CtValue::Bool(true));
        }
        let type_name = self.s.stores.identifiers().intern(&format!("{}.Type", self.text(name)));
        let Some(CtValue::Type(given)) = env.get(type_name).cloned() else { return Err(Stop::Generic) };
        self.generic_stop(&[CtValue::Type(given)])?;
        let mut any = false;
        for alternative in choice {
            if self.literal_value(env.file, alternative).is_none() {
                any |= self.ty(env, alternative)? == given;
            }
        }
        Ok(CtValue::Bool(any))
    }

    /// The name `v.choice` is bound under: a tuple of what the call gave `v`, when that is one of the literals or
    /// variants of its choice (else an empty tuple), and then those literals and variants.
    pub(crate) fn choice_name(&self, param: IdentifierId) -> IdentifierId {
        self.s.stores.identifiers().intern(&format!("{}.choice", self.text(param)))
    }

    /// Binds `v.choice` ([`Self::choice_name`]) for each parameter of `h` whose choice lists a literal or a variant.
    /// `given` is what the instance got for parameter `i`; `generic` in a body that isn't an instance yet.
    pub(crate) fn bind_choices(
        &mut self,
        env: &mut Env,
        file: FileId,
        h: &crate::types::header::FnHeader,
        given: impl Fn(u16) -> Option<CtValue>,
        generic: Option<EntityId>,
    ) {
        if h.where_.is_empty() {
            return;
        }
        for (i, p) in h.params.iter().enumerate() {
            let members = self.choice_members(file, &h.where_, p.name);
            if members.is_empty() {
                continue;
            }
            let got = match generic {
                Some(owner) => CtValue::Param { owner, index: i as u16 },
                None => given(i as u16).unwrap_or_else(|| CtValue::Tuple(std::sync::Arc::from([]))),
            };
            let entry: Vec<CtValue> = std::iter::once(got).chain(members).collect();
            env.bind(self.choice_name(p.name), CtValue::Tuple(entry.into()));
        }
    }

    /// The value of `n` when it is written as a literal or a variant: `3`, `"a"`, `'c'`, `true`, `.wrap`.
    pub(crate) fn literal_value(&mut self, file: FileId, n: NodeId) -> Option<CtValue> {
        let tree = self.tree(file);
        match tree.kind(n) {
            K::ImplicitMember => {
                let tokens = self.tokens(file);
                tree.tokens(n)
                    .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
                    .map(|t| CtValue::Member(tokens.get_identifier(t)))
            }
            K::Int | K::Prefix | K::Suffixed | K::Str | K::Char | K::Bool => {
                self.fold(&Env::new(file), n).ok().filter(|v| !matches!(v, CtValue::Type(_)))
            }
            _ => None,
        }
    }

    /// The literals and variants of the parameter `name`'s choice that none of its types already takes.
    pub(crate) fn choice_members(&mut self, file: FileId, clauses: &[NodeId], name: IdentifierId) -> SmallVec<[CtValue; 4]> {
        let mut members: SmallVec<[(CtValue, Option<TypeId>); 4]> = SmallVec::new();
        let mut types: SmallVec<[TypeId; 4]> = SmallVec::new();
        for &w in clauses {
            let Some((of, choice)) = self.param_alternatives(file, w) else { continue };
            if of != name {
                continue;
            }
            for alternative in choice {
                if let Some(v) = self.literal_value(file, alternative) {
                    let ty = if matches!(v, CtValue::Member(_)) { None } else { self.last_expr_ty };
                    members.push((v, ty));
                } else if let Ok(t) = self.ty(&Env::new(file), alternative) {
                    types.push(t);
                }
            }
        }
        // a literal of a listed type is just a value of it
        let number = types.iter().any(|&t| matches!(self.s.types.get(t), Type::Int { .. } | Type::Index { .. }));
        members.retain(|(v, ty)| match v {
            CtValue::Int(_) => !number,
            _ => ty.is_none_or(|t| !types.contains(&t)),
        });
        members.into_iter().map(|(v, _)| v).collect()
    }

    /// The name and the types of a parameter written `name: A | B`.
    pub(crate) fn param_alternatives(&self, file: FileId, param: NodeId) -> Option<(IdentifierId, SmallVec<[NodeId; 4]>)> {
        let tree = self.tree(file);
        if tree.kind(param) != K::Param {
            return None;
        }
        let mut ty = tree.child(param, 3);
        while tree.kind(ty) == K::WithMode {
            ty = tree.child(ty, 0);
        }
        let choice = self.alternatives(file, ty)?;
        Some((self.ident(file, tree.child(param, 2)).0, choice))
    }

    /// The sides of `a | b | …` as written (not in brackets); None for anything else.
    pub(crate) fn alternatives(&self, file: FileId, n: NodeId) -> Option<SmallVec<[NodeId; 4]>> {
        let tree = self.tree(file);
        let or = |n: NodeId| {
            tree.kind(n) == K::Binary
                && tree
                    .token(n)
                    .is_some_and(|at| self.tokens(file).get_identifier(at) == self.s.common.pipe)
        };
        if !or(n) {
            return None;
        }
        let mut found = SmallVec::new();
        let mut pending: SmallVec<[NodeId; 4]> = smallvec::smallvec![n];
        while let Some(n) = pending.pop() {
            if or(n) {
                pending.push(tree.child(n, 1));
                pending.push(tree.child(n, 0));
            } else {
                found.push(n);
            }
        }
        Some(found)
    }

    /// Evaluates `lhs ?? rhs` at compile time.
    ///
    /// - When `lhs` is `.some(v)` or `.ok(v)`, yields `v` without evaluating `rhs`.
    /// - When `lhs` is `.none` or `.err(e)`:
    ///   - Evaluates `rhs` (binding `|e|` for `K::Handler`) if it is a pure comptime expression.
    ///   - When `allow_ct_escape` is set and `rhs` is a diverging block/handler (e.g. `{ return ... }`,
    ///     `{ #continue }`, `{ #break }`, or a runtime block), records `self.ct_escape` and unwinds.
    pub(super) fn fold_coalesce(
        &mut self,
        env: &Env,
        n: NodeId,
        lhs_node: NodeId,
        rhs_node: NodeId,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let a = self.fold(env, lhs_node)?;
        let a_ty = self.last_expr_ty;
        self.generic_stop(std::slice::from_ref(&a))?;
        let (ty, index, payload) = match &a {
            CtValue::Variant { ty, index } => (*ty, *index, None),
            CtValue::VariantOf { ty, index, payload } => (*ty, *index, payload.first().cloned()),
            _ => return self.bad(env, n, "`??` of an `Option` or a `Result`"),
        };
        let Header::Enum(h) = self.header(ty)? else {
            return Err(Stop::Failed);
        };
        let name = h.variants.get(index as usize).map(|v| v.name);
        if name == Some(self.s.common.some) || name == Some(self.s.common.ok) {
            self.last_expr_ty = a_ty.and_then(|t| match self.s.types.get(t) {
                Type::Nominal { args, .. } => match args.first() {
                    Some(CtValue::Type(inner_ty)) => Some(*inner_ty),
                    _ => None,
                },
                _ => None,
            });
            return payload.ok_or(Stop::Failed);
        }
        let is_none_or_err =
            name == Some(self.s.common.none) || name == Some(self.s.common.err);
        if !is_none_or_err {
            return self.bad(env, n, "`??` of an `Option` or a `Result`");
        }
        if tree.kind(rhs_node) == K::Handler {
            let params = tree.child(rhs_node, 1);
            let fallback_body = tree.child(rhs_node, 3);
            let mut bindings: SmallVec<[(IdentifierId, CtValue); 2]> = SmallVec::new();
            if let Some(err_val) = payload
                && let Some(param) = tree.nodes(params).next()
            {
                let root = tree.child(param, 0);
                let bind_tok = if tree.kind(root) == K::PatBind {
                    tree.token(tree.child(root, 1))
                } else {
                    tree.token(root)
                };
                if let Some(tok) = bind_tok {
                    let id = self.tokens(env.file).get_identifier(tok);
                    if id != self.s.common.wildcard {
                        bindings.push((id, err_val));
                    }
                }
            }
            if self.allow_ct_escape && block_has_escape(tree, fallback_body) {
                self.ct_escape = Some(CtEscape {
                    body: fallback_body,
                    bindings,
                });
                return Err(Stop::Failed);
            }
            let mut local = env.clone();
            for (id, val) in &bindings {
                local.vars.push((*id, val.clone()));
            }
            let prob_mark = self.problems.len();
            match self.fold(&local, fallback_body) {
                Ok(v) => return Ok(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                Err(Stop::Failed) => {
                    if self.ct_escape.is_some() {
                        return Err(Stop::Failed);
                    }
                    if self.allow_ct_escape {
                        self.problems.truncate(prob_mark);
                        self.ct_escape = Some(CtEscape {
                            body: fallback_body,
                            bindings,
                        });
                    }
                    return Err(Stop::Failed);
                }
            }
        }
        if tree.kind(rhs_node) == K::Block {
            if self.allow_ct_escape && block_has_escape(tree, rhs_node) {
                self.ct_escape = Some(CtEscape {
                    body: rhs_node,
                    bindings: SmallVec::new(),
                });
                return Err(Stop::Failed);
            }
            let prob_mark = self.problems.len();
            match self.fold(env, rhs_node) {
                Ok(v) => return Ok(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                Err(Stop::Failed) => {
                    if self.ct_escape.is_some() {
                        return Err(Stop::Failed);
                    }
                    if self.allow_ct_escape {
                        self.problems.truncate(prob_mark);
                        self.ct_escape = Some(CtEscape {
                            body: rhs_node,
                            bindings: SmallVec::new(),
                        });
                    }
                    return Err(Stop::Failed);
                }
            }
        }
        if self.allow_ct_escape
            && matches!(
                tree.kind(rhs_node),
                K::Return | K::Break | K::Continue
            )
            || (self.allow_ct_escape
                && tree.kind(rhs_node) == K::Form
                && matches!(
                    tree.builtin_form(rhs_node),
                    Some(BuiltinForm::CtContinue | BuiltinForm::CtBreak)
                ))
        {
            self.ct_escape = Some(CtEscape {
                body: rhs_node,
                bindings: SmallVec::new(),
            });
            return Err(Stop::Failed);
        }
        self.fold(env, rhs_node)
    }

    /// Resolves a `fn.op` overload for `op_id` with concrete operand types and executes its
    /// cached VM body via [`Self::try_run_on_vm`]. Respects user-defined and shadowed `fn.op`
    /// overloads (non-core candidates are checked before `core`).
    ///
    /// Returns `Ok(None)` when operands are untyped comptime literals (e.g. `1 + 2` in a type
    /// expression), inside `where` clauses, or when no concrete `fn.op` matches.
    pub(super) fn try_eval_fn_op(
        &mut self,
        env: &Env,
        n: NodeId,
        op_id: IdentifierId,
        operand_vals: &[CtValue],
        operand_tys: &[Option<TypeId>],
        expected: Option<TypeId>,
    ) -> Result<Option<(CtValue, TypeId)>, Stop> {
        use crate::names::scope::{Lookup, lookup_overloads};
        use crate::types::header::ParamKind;
        use crate::units::entity::Flavour;

        if self.in_where {
            return Ok(None);
        }
        let in_core_file = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
        // Determine concrete operand types; untyped integer literals inherit their peer's or expected type.
        let mut eff_tys: SmallVec<[Option<TypeId>; 2]> = SmallVec::from_slice(operand_tys);
        let peer_ty = eff_tys.iter().copied().flatten().next().or(expected);
        for (ty_slot, val) in eff_tys.iter_mut().zip(operand_vals) {
            if ty_slot.is_none() {
                match val {
                    CtValue::Int(_) => {
                        if let Some(pt) = peer_ty
                            && matches!(
                                self.s.types.get(pt),
                                Type::Int { lanes: 1, scalable: false, .. }
                                    | Type::Float { lanes: 1, scalable: false, .. }
                            )
                        {
                            *ty_slot = Some(pt);
                        }
                    }
                    CtValue::Bool(_) => {
                        *ty_slot = Some(self.s.types.intern(Type::Mask {
                            lanes: 1,
                            scalable: false,
                        }));
                    }
                    CtValue::Float(_) => {
                        *ty_slot = Some(expected.unwrap_or_else(|| {
                            self.s.types.intern(Type::Float {
                                format: FloatFormat::F64,
                                lanes: 1,
                                scalable: false,
                            })
                        }));
                    }
                    _ => {}
                }
            }
        }
        if eff_tys.iter().any(|t| t.is_none()) {
            return Ok(None);
        }
        let concrete_tys: SmallVec<[TypeId; 2]> = eff_tys.into_iter().map(Option::unwrap).collect();
        let type_ty = self.s.types.type_type();
        if concrete_tys
            .iter()
            .any(|&t| t == type_ty || self.s.types.is_open(t))
        {
            return Ok(None);
        }

        let candidates = match lookup_overloads(&self.s.sources, &self.s.entities, env.file, op_id) {
            Lookup::Found(ids) => ids,
            Lookup::Wait(_) | Lookup::Missing | Lookup::Ambiguous(_) => return Ok(None),
        };
        let want_flavour = if operand_vals.len() == 1 {
            Flavour::Prefix
        } else {
            Flavour::Op
        };
        let mut local_cands: SmallVec<[EntityId; 4]> = SmallVec::new();
        let mut core_cands: SmallVec<[EntityId; 8]> = SmallVec::new();
        for cand in candidates {
            let ent = self.s.entities.get(cand);
            if ent.kind != EntityKind::Function(want_flavour) {
                continue;
            }
            if self.s.workspace.core == Some(self.s.sources.get(ent.file).package) {
                core_cands.push(cand);
            } else {
                local_cands.push(cand);
            }
        }
        // During `core` bootstrap, skip `core` `fn.op` VM calls on pure ints/bools to avoid
        // header-check cycles; non-core files and float ops always go through cached `fn.op` VM bodies.
        let is_plain_int_or_bool = concrete_tys.iter().all(|&t| {
            matches!(
                self.s.types.get(t),
                Type::Int { lanes: 1, scalable: false, .. }
                    | Type::Mask { lanes: 1, scalable: false }
            )
        });
        let try_core = !(in_core_file && is_plain_int_or_bool);

        let ordered = local_cands
            .into_iter()
            .chain(if try_core { core_cands.into_iter() } else { SmallVec::new().into_iter() });

        for cand in ordered {
            let h = match self.header(cand) {
                Ok(Header::Function(h)) => h,
                Ok(_) => continue,
                Err(Stop::Wait(_)) if in_core_file => continue,
                Err(e) => return Err(e),
            };
            let run_indices: SmallVec<[usize; 2]> = h
                .params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| matches!(p.kind, ParamKind::Run).then_some(i))
                .collect();
            if run_indices.len() != operand_vals.len() {
                continue;
            }
            // Match:
            // (a) inline param binder `a: in $T` (`p.binder == Some(T)` as in `std.core.arith`),
            // (b) explicit `$T: type` param in `h.params`,
            // (c) monomorphic `fn.op(a: Vec2, b: Vec2) -> Vec2`.
            enum GenericKind {
                None,
                InlineBinder(usize, IdentifierId),
                Param(usize, IdentifierId),
            }
            if !h.nested_binders.is_empty() {
                continue;
            }
            let generic_kind = {
                let mut found_param = None;
                let mut found_inline = None;
                let mut ok = true;
                for (i, p) in h.params.iter().enumerate() {
                    match p.kind {
                        ParamKind::Run => {
                            if let Some(bname) = p.binder {
                                if found_inline.is_none() && found_param.is_none() {
                                    found_inline = Some((i, bname));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        ParamKind::Const | ParamKind::Bake if p.ty == type_ty && found_param.is_none() && found_inline.is_none() => {
                            found_param = Some((i, p.name));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                match (found_inline, found_param) {
                    (Some((i, name)), None) => GenericKind::InlineBinder(i, name),
                    (None, Some((i, name))) => GenericKind::Param(i, name),
                    _ => GenericKind::None,
                }
            };

            let (inferred_param, ret_ty) = match generic_kind {
                GenericKind::Param(ti, t_name) | GenericKind::InlineBinder(ti, t_name) => {
                    let is_inline = matches!(generic_kind, GenericKind::InlineBinder(_, _));
                    let mut bound_t: Option<TypeId> = None;
                    let mut matched = true;
                    for (&pi, &ct) in run_indices.iter().zip(&concrete_tys) {
                        let pty = h.params[pi].ty;
                        match *self.s.types.get(pty) {
                            Type::Param { owner, index } if owner == cand && index as usize == ti => {
                                if let Some(prev) = bound_t {
                                    if prev != ct {
                                        matched = false;
                                        break;
                                    }
                                } else {
                                    bound_t = Some(ct);
                                }
                            }
                            _ if pty == ct => {}
                            _ => {
                                matched = false;
                                break;
                            }
                        }
                    }
                    let Some(t_val) = bound_t else { continue };
                    if !matched {
                        continue;
                    }
                    let decl_file = self.s.entities.get(cand).file;
                    let p = &h.params[ti];
                    if let Some(pred) = p.bound {
                        let ok = if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                            let from = self.call_site_file.unwrap_or(env.file);
                            match crate::types::traits::satisfies_trait(self, from, pred, t_val) {
                                Ok(b) => b,
                                Err(Stop::Wait(_)) if in_core_file => false,
                                Err(e) => return Err(e),
                            }
                        } else {
                            let decl_env = Env::new(decl_file);
                            match self.apply(&decl_env, n, pred, &[CtValue::Type(t_val)]) {
                                Ok(CtValue::Bool(b)) => b,
                                Ok(_) => false,
                                Err(Stop::Wait(_)) if in_core_file => false,
                                Err(e) => return Err(e),
                            }
                        };
                        if !ok {
                            continue;
                        }
                    }
                    if !h.where_.is_empty() {
                        let mut inner = Env::new(decl_file);
                        inner.bind(t_name, CtValue::Type(t_val));
                        let mut where_ok = true;
                        for &w in &h.where_ {
                            let res = if self.has_trait_question(&inner, w).unwrap_or(false) {
                                self.fold_question(&inner, w)
                            } else {
                                self.fold_where(&inner, w)
                            };
                            match res {
                                Ok(CtValue::Bool(true)) => {}
                                Ok(_) => {
                                    where_ok = false;
                                    break;
                                }
                                Err(Stop::Wait(_)) if in_core_file => {
                                    where_ok = false;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        if !where_ok {
                            continue;
                        }
                    }
                    let Some(raw_ret) = h.result else { continue };
                    let ret_ty = match *self.s.types.get(raw_ret) {
                        Type::Param { owner, index } if owner == cand && index as usize == ti => t_val,
                        _ if !self.s.types.is_open(raw_ret) => raw_ret,
                        _ => {
                            let mut inner = Env::new(decl_file);
                            inner.bind(t_name, CtValue::Type(t_val));
                            let mut sig_args: SmallVec<[CtValue; 3]> = SmallVec::with_capacity(h.params.len());
                            let mut oi = 0;
                            for k in 0..h.params.len() {
                                if k == ti {
                                    sig_args.push(CtValue::Type(t_val));
                                    if is_inline {
                                        oi += 1;
                                    }
                                } else {
                                    sig_args.push(operand_vals[oi].clone());
                                    oi += 1;
                                }
                            }
                            match self.resolve_sig_type(&inner, cand, None, &[], &sig_args, raw_ret) {
                                Ok(Some(rt)) if !self.s.types.is_open(rt) => rt,
                                Ok(_) => {
                                    // Resolve trait associated return types such as `T.Output` via `inferred_assoc_of`.
                                    let assoc_rt = if let Type::Dependent { node, .. } = *self.s.types.get(raw_ret) {
                                        let dtree = self.tree(decl_file);
                                        if dtree.kind(node) == K::Member && dtree.arity(node) >= 2 {
                                            let member_id = self.ident(decl_file, dtree.child(node, 1)).0;
                                            match crate::types::traits::inferred_assoc_of(self, decl_file, t_val, member_id) {
                                                Ok(Some(CtValue::Type(rt))) if !self.s.types.is_open(rt) => Some(rt),
                                                Err(Stop::Wait(_)) if in_core_file => None,
                                                Err(e) => return Err(e),
                                                _ => None,
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    let Some(rt) = assoc_rt.or_else(|| expected.filter(|&e| e == t_val)) else {
                                        continue;
                                    };
                                    rt
                                }
                                Err(Stop::Wait(_)) if in_core_file => continue,
                                Err(e) => return Err(e),
                            }
                        }
                    };
                    if is_inline {
                        (None, ret_ty)
                    } else {
                        (Some((ti, t_val)), ret_ty)
                    }
                }
                GenericKind::None => {
                    if !run_indices
                        .iter()
                        .zip(&concrete_tys)
                        .all(|(&pi, &ct)| h.params[pi].ty == ct)
                    {
                        continue;
                    }
                    let Some(raw_ret) = h.result else { continue };
                    if self.s.types.is_open(raw_ret) {
                        continue;
                    }
                    (None, raw_ret)
                }
            };

            let mut full_vals: SmallVec<[CtValue; 3]> = SmallVec::with_capacity(h.params.len());
            let mut param_tys: SmallVec<[Option<TypeId>; 3]> = SmallVec::with_capacity(h.params.len());
            let mut op_i = 0;
            for i in 0..h.params.len() {
                if let Some((ti, t_val)) = inferred_param
                    && i == ti
                {
                    full_vals.push(CtValue::Type(t_val));
                    param_tys.push(Some(type_ty));
                } else {
                    let mut v = operand_vals[op_i].clone();
                    let ct = concrete_tys[op_i];
                    if let (CtValue::Int(k), Type::Float { format, lanes: 1, scalable: false }) =
                        (&v, self.s.types.get(ct))
                    {
                        v = if *format == FloatFormat::F128 {
                            CtValue::Float128(int_to_quad_bits(*k))
                        } else {
                            CtValue::float(*k as f64)
                        };
                    }
                    full_vals.push(v);
                    param_tys.push(Some(ct));
                    op_i += 1;
                }
            }

            match self.try_run_on_vm(env, n, cand, h, &param_tys, &full_vals, &[], ret_ty) {
                Ok(Some((val, _))) => return Ok(Some((val, ret_ty))),
                Ok(None) => continue,
                Err(Stop::Wait(_)) if in_core_file => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    pub(super) fn binary(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.binary_expected(env, n, None)
    }

    pub(super) fn binary_expected(&mut self, env: &Env, n: NodeId, expected: Option<TypeId>) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tok = tree.token(n).expect("an operator");
        let op_id = self.tokens(env.file).get_identifier(tok);
        // `T ! E` -> `Result(T, E)` (do not hit `generic_stop` on type parameters so generic signatures fold cleanly).
        if op_id == self.s.common.bang {
            self.ensure_trusted_declared()?;
            let ok_ty = self.ty(env, tree.child(n, 0))?;
            let err_ty = self.ty(env, tree.child(n, 1))?;
            let Some(entity) = self.s.well_known.result else {
                return self.bad(env, n, "`Result` in `core`");
            };
            return Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
                entity,
                args: Box::new([CtValue::Type(ok_ty), CtValue::Type(err_ty)]),
            })));
        }
        let lhs_node = tree.child(n, 0);
        let rhs_node = tree.child(n, 1);
        // `a ?? b`: route non-core, env-free runtime coalesce directly to the DIL VM;
        // keep `fold_coalesce` for `core` bootstrap and compile-time macro/escape blocks.
        if op_id == self.s.common.coalesce {
            if self.should_defer_to_vm(env) {
                return self.fail(env, n, Problem::NeedsVm);
            }
            return self.fold_coalesce(env, n, lhs_node, rhs_node);
        }
        let is_eq = op_id == self.s.common.eq_eq || op_id == self.s.common.not_eq;
        let operand_exp = if expected.is_some_and(|t| {
            matches!(self.s.types.get(t), Type::Float { lanes: 1, scalable: false, .. })
        }) {
            expected
        } else {
            None
        };
        let (a, a_ty, b, b_ty) = if is_eq
            && self.is_implicit_enum_node(env.file, lhs_node)
            && !self.is_implicit_enum_node(env.file, rhs_node)
        {
            let b = self.fold(env, rhs_node)?;
            let b_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&b))?;
            let exp = self.enum_type_of_val(&b, b_ty);
            let a = self.fold_expected(env, lhs_node, exp)?;
            let a_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&a))?;
            (a, a_ty, b, b_ty)
        } else {
            let a = self.fold_expected(env, lhs_node, operand_exp)?;
            let a_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&a))?;
            // `#if v == .wrap` of a parameter whose choice lists `.wrap`: whether that is what the call gave
            if is_eq
                && tree.kind(lhs_node) == K::Name
                && let Some(at) = tree.token(lhs_node)
                && let Some(CtValue::Tuple(entry)) =
                    env.get(self.choice_name(self.tokens(env.file).get_identifier(at))).cloned()
            {
                let written = self.alternatives(env.file, rhs_node).unwrap_or_else(|| smallvec::smallvec![rhs_node]);
                let asked: Option<SmallVec<[CtValue; 4]>> =
                    written.iter().map(|&n| self.literal_value(env.file, n)).collect();
                if let Some(asked) = asked
                    && asked.iter().all(|v| entry[1..].contains(v))
                {
                    self.generic_stop(&entry[..1])?;
                    let given = asked.contains(&entry[0]);
                    self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                    return Ok(CtValue::Bool(given == (op_id == self.s.common.eq_eq)));
                }
            }
            // `x == a | b` in a `where`: whether `x` is one of them (types, literals, variants, constants). In brackets,
            // `(a | b)` is the operator.
            if is_eq
                && self.in_where
                && let Some(alternatives) = self.alternatives(env.file, rhs_node)
            {
                // no value yet, only its type: as `==` does
                if matches!(a, CtValue::Typed(_) | CtValue::Param { .. }) {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut any = false;
                for alternative in alternatives {
                    let other = match a {
                        CtValue::Type(_) => CtValue::Type(self.ty(env, alternative)?),
                        _ => self.fold_expected(env, alternative, a_ty)?,
                    };
                    self.generic_stop(std::slice::from_ref(&other))?;
                    any |= other == a;
                }
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(CtValue::Bool(any == (op_id == self.s.common.eq_eq)));
            }
            // `&&` and `||` look at their right side only when they must
            if op_id == self.s.common.and_and && matches!(a, CtValue::Bool(false)) {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
                    lanes: 1,
                    scalable: false,
                }));
                return Ok(a);
            }
            if op_id == self.s.common.or_or && matches!(a, CtValue::Bool(true)) {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
                    lanes: 1,
                    scalable: false,
                }));
                return Ok(a);
            }
            let exp = if is_eq {
                self.enum_type_of_val(&a, a_ty)
            } else {
                operand_exp
            };
            let b = self.fold_expected(env, rhs_node, exp)?;
            let b_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&b))?;
            (a, a_ty, b, b_ty)
        };
        let bool_ty = || {
            Some(self.s.types.intern(Type::Mask {
                lanes: 1,
                scalable: false,
            }))
        };
        // Short-circuit booleans and symbolic/header-time comparisons (`Type`, `Variant`, `Member`).
        if (op_id == self.s.common.and_and || op_id == self.s.common.or_or)
            && let CtValue::Bool(bv) = b
        {
            self.last_expr_ty = bool_ty();
            return Ok(CtValue::Bool(bv));
        }
        if is_eq {
            match (&a, &b) {
                (CtValue::Variant { ty, index }, CtValue::Member(name))
                | (CtValue::Member(name), CtValue::Variant { ty, index }) => {
                    let resolved = self.variant(env, n, *ty, *name)?;
                    let eq = resolved == Some(CtValue::Variant { ty: *ty, index: *index });
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(if op_id == self.s.common.eq_eq { eq } else { !eq }));
                }
                (CtValue::VariantOf { ty, .. }, CtValue::Member(name))
                | (CtValue::Member(name), CtValue::VariantOf { ty, .. }) => {
                    let _ = self.variant(env, n, *ty, *name)?;
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(op_id != self.s.common.eq_eq));
                }
                (a_v, b_v)
                    if matches!(a_v, CtValue::Typed(_) | CtValue::Param { .. })
                        || matches!(b_v, CtValue::Typed(_) | CtValue::Param { .. }) =>
                {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                (CtValue::Type(_), CtValue::Type(_)) => {
                    let eq = a == b;
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(if op_id == self.s.common.eq_eq { eq } else { !eq }));
                }
                _ => {}
            }
        }
        // Dispatch concrete runtime operators through resolved `fn.op` cached VM bodies so user
        // operators (`Vec2 + Vec2`), shadowed operators, and float ops all share one semantic path.
        if let Some((val, res_ty)) = self.try_eval_fn_op(
            env,
            n,
            op_id,
            &[a.clone(), b.clone()],
            &[a_ty, b_ty],
            expected,
        )? {
            self.last_expr_ty = Some(res_ty);
            return Ok(val);
        }
        let c = &self.s.common;
        let (v, res_ty) = if op_id == c.eq_eq {
            (CtValue::Bool(a == b), bool_ty())
        } else if op_id == c.not_eq {
            (CtValue::Bool(a != b), bool_ty())
        } else if let (CtValue::Int(a), CtValue::Int(b)) = (a, b) {
            let is_u128 = |ty: Option<TypeId>| {
                ty.is_some_and(|t| {
                    matches!(
                        self.s.types.get(t),
                        Type::Int { bits: 128, lanes: 1, signed: false, scalable: false }
                    )
                })
            };
            let u128_mode = is_u128(a_ty) || is_u128(b_ty);
            let (ua, ub) = (a as u128, b as u128);
            let arith = if op_id == c.plus {
                Some(if u128_mode { ua.checked_add(ub).map(|v| v as i128) } else { a.checked_add(b) })
            } else if op_id == c.minus {
                Some(if u128_mode { ua.checked_sub(ub).map(|v| v as i128) } else { a.checked_sub(b) })
            } else if op_id == c.star {
                Some(if u128_mode { ua.checked_mul(ub).map(|v| v as i128) } else { a.checked_mul(b) })
            } else if op_id == c.slash {
                Some(if u128_mode { ua.checked_div(ub).map(|v| v as i128) } else { a.checked_div(b) })
            } else if op_id == c.percent {
                Some(if u128_mode { ua.checked_rem(ub).map(|v| v as i128) } else { a.checked_rem(b) })
            } else if op_id == c.amp {
                Some(Some(a & b))
            } else if op_id == c.pipe {
                Some(Some(a | b))
            } else if op_id == c.caret {
                Some(Some(a ^ b))
            } else if op_id == c.shl {
                Some(u32::try_from(b).ok().and_then(|s| {
                    if u128_mode { ua.checked_shl(s).map(|v| v as i128) } else { a.checked_shl(s) }
                }))
            } else if op_id == c.shr {
                Some(u32::try_from(b).ok().and_then(|s| {
                    if u128_mode { ua.checked_shr(s).map(|v| v as i128) } else { a.checked_shr(s) }
                }))
            } else {
                None
            };
            match arith {
                Some(Some(v)) => (CtValue::Int(v), a_ty.or(b_ty)),
                Some(None) => {
                    return self.bad(
                        env,
                        n,
                        "a result that fits in 128 bits (or a divisor that isn't 0)",
                    );
                }
                None if op_id == c.lt => (CtValue::Bool(if u128_mode { ua < ub } else { a < b }), bool_ty()),
                None if op_id == c.le => (CtValue::Bool(if u128_mode { ua <= ub } else { a <= b }), bool_ty()),
                None if op_id == c.gt => (CtValue::Bool(if u128_mode { ua > ub } else { a > b }), bool_ty()),
                None if op_id == c.ge => (CtValue::Bool(if u128_mode { ua >= ub } else { a >= b }), bool_ty()),
                None => return self.fail(env, n, Problem::NeedsVm),
            }
        } else {
            return self.fail(env, n, Problem::NeedsVm);
        };
        self.last_expr_ty = res_ty;
        Ok(v)
    }

    /// `(A, B)`, `(x: A, y: B)` as a type, or `("x", i32)` as a compile-time value tuple.
    pub(super) fn tuple_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let items: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        if items.iter().any(|&e| tree.kind(e) == K::TupleField) {
            let (mut elems, mut names) = (
                Vec::with_capacity(items.len()),
                Vec::with_capacity(items.len()),
            );
            for e in items {
                let ty = if tree.kind(e) == K::TupleField {
                    names.push(self.ident(env.file, tree.child(e, 0)).0);
                    tree.child(e, 1)
                } else {
                    e
                };
                elems.push(self.ty(env, ty)?);
            }
            if !names.is_empty() && names.len() != elems.len() {
                return self.bad(
                    env,
                    n,
                    "names for every element of a tuple type, or for none",
                );
            }
            let ty = Type::Tuple {
                elems: elems.into(),
                names: names.into(),
            };
            return Ok(CtValue::Type(self.s.types.intern(ty)));
        }
        let mut vals = Vec::with_capacity(items.len());
        let mut all_types = !items.is_empty();
        for e in items {
            // `(x = 1)`: a named element is its value (the names are the tuple type's)
            let e = if tree.kind(e) == K::NamedArg { tree.child(e, 1) } else { e };
            let v = self.fold(env, e)?;
            if !matches!(v, CtValue::Type(_)) {
                all_types = false;
            }
            vals.push(v);
        }
        if all_types {
            let elems: Box<[TypeId]> = vals
                .into_iter()
                .map(|v| match v {
                    CtValue::Type(t) => t,
                    _ => unreachable!(),
                })
                .collect();
            let ty = Type::Tuple {
                elems,
                names: Box::new([]),
            };
            Ok(CtValue::Type(self.s.types.intern(ty)))
        } else {
            Ok(CtValue::Tuple(vals.into()))
        }
    }

    /// `fn(A, B) -> R` / `fn.thin(A, B) -> R`: (`Params`, result | None); a parameter is its type, named or not (`fn(x: i32)`, `fn(i32)`).
    pub(super) fn fn_type(
        &mut self,
        env: &Env,
        n: NodeId,
        params_slot: usize,
        result_slot: usize,
        thin: bool,
        contextless: bool,
        once: bool,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let mut params = Vec::new();
        let mut modes = crate::types::ty::FnModes::default();
        for p in tree.nodes(tree.child(n, params_slot)) {
            if tree.kind(p) != K::Param {
                return self.fail(env, p, Problem::NotAType);
            }
            let Some(ty) = tree.nodes(p).nth(3) else {
                return self.fail(env, p, Problem::NotAType);
            };
            let ty = if tree.kind(ty) != K::None {
                ty
            } else {
                // In `K::Fn` parsed as an expression (`fn(Writer, i32)`), an unnamed param type sits in slot 2 (`name`).
                let name = tree.child(p, 2);
                if tree.kind(name) == K::None {
                    return self.fail(env, p, Problem::NotAType);
                }
                name
            };
            // (written before the name, or before the type: `self: inout T`)
            let written = if tree.kind(tree.child(p, 1)) == K::None { ty } else { tree.child(p, 1) };
            if let crate::types::header::ModeSpec::Fixed(mode) = crate::types::header::mode_spec(self, env.file, written) {
                modes.set(params.len(), mode);
            }
            params.push(self.ty(env, ty)?);
        }
        let result = tree.child(n, result_slot);
        let result = if tree.kind(result) == K::None {
            self.s.types.unit()
        } else {
            self.ty(env, result)?
        };
        if params.len() <= 1
            && modes.is_plain()
            && !contextless
            && !once
            && let Some(caches) = self.caches.as_deref_mut()
        {
            let p0 = params.first().copied().unwrap_or(TypeId::INVALID);
            let ty = *caches.fn1_types.entry((p0, result, thin)).or_insert_with(|| {
                self.s.types.intern(Type::Fn {
                    params: params.into(),
                    result,
                    modes: Default::default(),
                    thin,
                    contextless: false,
                    once: false,
                })
            });
            return Ok(CtValue::Type(ty));
        }
        Ok(CtValue::Type(self.s.types.intern(Type::Fn {
            params: params.into(),
            result,
            modes,
            thin,
            contextless,
            once,
        })))
    }

    pub(super) fn fold_within(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let c = &self.s.common;
        let base_node = tree.child(n, 0);
        let range_node = tree.child(n, 1);
        if tree.kind(range_node) != K::Binary {
            return self.bad(env, range_node, "a range (`lo..=hi` or `lo..hi`)");
        }
        let op_tok = tree.token(range_node).expect("a range operator");
        let op_id = tokens.get_identifier(op_tok);
        let exclusive = if op_id == c.dot_dot_eq {
            false
        } else if op_id == c.dot_dot {
            true
        } else {
            return self.bad(env, range_node, "a range (`lo..=hi` or `lo..hi`)");
        };
        let base_ty = self.ty(env, base_node)?;
        let lo_val = self.fold_or_vm(env, tree.child(range_node, 0))?;
        let hi_val = self.fold_or_vm(env, tree.child(range_node, 1))?;
        let norm_bound = |v: CtValue| -> CtValue {
            match v {
                CtValue::Type(p) if matches!(self.s.types.get(p), Type::Param { .. }) => {
                    let Type::Param { owner, index } = *self.s.types.get(p) else {
                        unreachable!()
                    };
                    CtValue::Param { owner, index }
                }
                other => other,
            }
        };
        let lo_val = norm_bound(lo_val);
        let hi_val = norm_bound(hi_val);
        if self.binders.is_none() {
            self.generic_stop(&[CtValue::Type(base_ty), lo_val.clone(), hi_val.clone()])?;
        } else if self.s.types.is_open(base_ty)
            || matches!(lo_val, CtValue::Param { .. })
            || matches!(hi_val, CtValue::Param { .. })
        {
            if exclusive {
                return self.bad(
                    env,
                    range_node,
                    "an inclusive range (`$Lo..=$Hi`) when bounds are generic",
                );
            }
            return Ok(CtValue::Type(self.s.types.intern(Type::Within {
                base: base_ty,
                lo: lo_val,
                hi: hi_val,
            })));
        }
        let (CtValue::Int(lo), CtValue::Int(hi)) = (lo_val, hi_val) else {
            return self.bad(
                env,
                range_node,
                "integer range bounds (`lo..=hi` or `lo..hi`)",
            );
        };
        match crate::types::ty::make_within(self.s, base_ty, lo, hi, exclusive) {
            Ok(ty) => Ok(CtValue::Type(ty)),
            Err(e) => self.bad(env, n, &e.to_string()),
        }
    }

    /// Folds `n`, falling back to an implicit DIL VM `Comptime` entity when `Folder` hits `Problem::NeedsVm`
    /// in a concrete, env-free position (e.g. `[{ for ... }]f32` or `FixedArray(i32, 1.5.to(usize, .clamp))`).
    pub(crate) fn fold_or_vm(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.fold_expected_or_vm(env, n, None)
    }

    /// Folds `n` with an optional expected type, falling back to an implicit DIL VM `Comptime` entity when
    /// `Folder` hits `Problem::NeedsVm` in a concrete, env-free position.
    pub(crate) fn fold_expected_or_vm(
        &mut self,
        env: &Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        let saved_problems = self.problems.len();
        let res = match expected {
            Some(ty) => self.fold_expected(env, n, Some(ty)),
            None => self.fold(env, n),
        };
        match res {
            Ok(v) => Ok(v),
            Err(Stop::Failed)
                if !self.generic
                    && env.vars.is_empty()
                    && self.s.workspace.core != Some(self.s.sources.get(env.file).package)
                    && self.problems.len() > saved_problems
                    && self.problems[saved_problems..]
                        .iter()
                        .all(|p| matches!(p.problem, Problem::NeedsVm)) =>
            {
                let cid = self
                    .s
                    .entities
                    .get_or_create_implicit_comptime(self.stages, env.file, n);
                match self.computed(cid) {
                    Ok(Some(v)) => {
                        self.problems.truncate(saved_problems);
                        if let Some(ty) = self.s.sides.get(&env.file).and_then(|s| s.ty(n)) {
                            self.last_expr_ty = Some(ty);
                        }
                        Ok(v.clone())
                    }
                    Err(Stop::Wait(k)) => {
                        self.problems.truncate(saved_problems);
                        Err(Stop::Wait(k))
                    }
                    Ok(None) | Err(Stop::Failed) | Err(Stop::Generic) => Err(Stop::Failed),
                }
            }
            Err(e) => Err(e),
        }
    }

    /// `[N]T` -> `FixedArray(T, N)`.
    pub(super) fn fold_array_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let len_node = tree.child(n, 0);
        let elem_node = tree.child(n, 1);
        let len_v = match self.fold_or_vm(env, len_node) {
            Ok(v) => v,
            Err(Stop::Generic) if self.allow_infer => CtValue::Param {
                owner: EntityId::INVALID,
                index: u16::MAX,
            },
            Err(e) => return Err(e),
        };
        let len_v = match len_v {
            CtValue::Type(p) if matches!(self.s.types.get(p), Type::Param { .. }) => {
                let Type::Param { owner, index } = *self.s.types.get(p) else {
                    unreachable!()
                };
                CtValue::Param { owner, index }
            }
            other => other,
        };
        match &len_v {
            CtValue::Int(k) if *k >= 0 => {}
            CtValue::Int(_) => return self.bad(env, len_node, "a non-negative array length"),
            CtValue::Param { .. } => {}
            CtValue::Type(t) if self.allow_infer && *t == self.s.types.deferred() => {}
            _ => return self.bad(env, len_node, "a compile-time integer array length"),
        }
        let elem_ty = self.ty(env, elem_node)?;
        let Some(entity) = self.s.well_known.fixed_array else {
            return self.bad(env, n, "`FixedArray` in `core`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty), len_v]),
        })))
    }

    /// `[]T` -> `Slice(T)`.
    pub(super) fn fold_slice_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let elem_ty = self.ty(env, tree.child(n, 0))?;
        let Some(entity) = self.s.well_known.slice else {
            return self.bad(env, n, "`Slice` in `core`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty)]),
        })))
    }

    /// `[..]T` -> `Vec(T)`.
    pub(super) fn fold_vec_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let elem_ty = self.ty(env, tree.child(n, 0))?;
        let Some(entity) = self.resolve_vec_entity()? else {
            return self.bad(env, n, "`Vec` in `std`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty)]),
        })))
    }

    fn resolve_std_type_entity(&self, module: &str, sym: IdentifierId) -> Result<Option<EntityId>, Stop> {
        let Some(std_pkg) = self.s.sources.package_named("std") else {
            return Ok(None);
        };
        let Some(file) = self.s.sources.module(std_pkg, module) else {
            return Ok(None);
        };
        let Some(scope) = self.s.sources.get(file).scope.get() else {
            return Err(self.wait_declared(file));
        };
        let ids = scope.get(sym);
        Ok((ids.len() == 1).then(|| ids[0]))
    }

    pub(super) fn resolve_vec_entity(&self) -> Result<Option<EntityId>, Stop> {
        if let Some(e) = self.s.well_known.vec {
            return Ok(Some(e));
        }
        self.resolve_std_type_entity("vec", self.s.common.vec_type)
    }

    /// `[d0, d1, ...]T` / `[?]T` -> `Tensor(T, [d0, d1, ...])` (`?` maps to `-1`).
    pub(super) fn fold_tensor_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let children: SmallVec<[NodeId; 8]> = self.tree(env.file).nodes(n).collect();
        if children.len() < 2 {
            return self.bad(env, n, "tensor dimensions and element type");
        }
        let elem_ty = self.ty(env, *children.last().unwrap())?;
        let mut dims: Vec<CtValue> = Vec::with_capacity(children.len() - 1);
        for &dim_node in &children[..children.len() - 1] {
            if self.tree(env.file).kind(dim_node) == K::DynDim {
                dims.push(CtValue::Int(-1));
            } else {
                match self.fold_or_vm(env, dim_node)? {
                    CtValue::Int(d) if d >= -1 => dims.push(CtValue::Int(d)),
                    v @ CtValue::Param { .. } => dims.push(v),
                    CtValue::Type(t) if matches!(self.s.types.get(t), Type::Param { .. }) => {
                        if let Type::Param { owner, index } = *self.s.types.get(t) {
                            dims.push(CtValue::Param { owner, index });
                        }
                    }
                    _ => return self.bad(env, dim_node, "a dimension size >= 0 or `?`"),
                }
            }
        }
        let Some(entity) = self.resolve_tensor_entity()? else {
            return self.bad(env, n, "`Tensor` in `std.core.tensor`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty), CtValue::Array(std::sync::Arc::from(dims))]),
        })))
    }

    pub(super) fn resolve_tensor_entity(&self) -> Result<Option<EntityId>, Stop> {
        let sym = self.s.stores.identifiers().intern("Tensor");
        self.resolve_std_type_entity("tensor", sym)
    }

    /// `[K: V]` -> `Dict(K, V)`.
    pub(super) fn fold_dict_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let mut entries = tree.nodes(n);
        let Some(entry) = entries.next() else {
            return self.bad(env, n, "a dictionary type `[K: V]`");
        };
        if entries.next().is_some() || tree.kind(entry) != K::Entry {
            return self.bad(env, n, "a dictionary type `[K: V]`");
        }
        let key_ty = self.ty(env, tree.child(entry, 0))?;
        let val_ty = self.ty(env, tree.child(entry, 1))?;
        let Some(entity) = self.resolve_dict_entity()? else {
            return self.bad(env, n, "`Dict` in `std`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(key_ty), CtValue::Type(val_ty)]),
        })))
    }

    pub(super) fn resolve_dict_entity(&self) -> Result<Option<EntityId>, Stop> {
        if let Some(e) = self.s.dict_entity() {
            return Ok(Some(e));
        }
        let Some(std_pkg) = self.s.sources.package_named("std") else {
            return Ok(None);
        };
        let Some(dict_file) = self.s.sources.module(std_pkg, "dict") else {
            return Ok(None);
        };
        if self.s.sources.get(dict_file).scope.get().is_none() {
            return Err(self.wait_declared(dict_file));
        }
        Ok(self.s.dict_entity())
    }

    pub(super) fn prefix(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        // `..` alone is the full range: a prefix with no operand, which no operator here applies to
        if tree.arity(n) == 0 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let op = self
            .tokens(env.file)
            .get_token_text(tree.token(n).expect("an operator"));
        // `?T` -> `Option(T)`, `*T` -> `Ptr(T)`, and compound runs like `**T`, `?*T`, `*?T`, `??T`
        // (do not hit `generic_stop` on type parameters so generic signatures fold cleanly).
        if !op.is_empty() && op.bytes().all(|b| b == b'?' || b == b'*') {
            self.ensure_trusted_declared()?;
            let mut ty = self.ty(env, tree.child(n, 0))?;
            for b in op.bytes().rev() {
                let (entity, what) = match b {
                    b'?' => (self.s.well_known.option, "`Option` in `core`"),
                    b'*' => (self.s.well_known.ptr, "`Ptr` in `core`"),
                    _ => unreachable!(),
                };
                let Some(entity) = entity else {
                    return self.bad(env, n, what);
                };
                ty = self.s.types.intern(Type::Nominal {
                    entity,
                    args: Box::new([CtValue::Type(ty)]),
                });
            }
            return Ok(CtValue::Type(ty));
        }
        let tok = tree.token(n).expect("an operator");
        let op_id = self.tokens(env.file).get_identifier(tok);
        let v = self.fold(env, tree.child(n, 0))?;
        let op_ty = self.last_expr_ty;
        self.generic_stop(std::slice::from_ref(&v))?;
        if let Some((val, res_ty)) = self.try_eval_fn_op(
            env,
            n,
            op_id,
            std::slice::from_ref(&v),
            std::slice::from_ref(&op_ty),
            None,
        )? {
            self.last_expr_ty = Some(res_ty);
            return Ok(val);
        }
        let c = &self.s.common;
        let out = match v {
            CtValue::Bool(b) if op_id == c.bang => CtValue::Bool(!b),
            CtValue::Int(i) if op_id == c.minus => CtValue::Int(-i),
            CtValue::Float(bits) if op_id == c.minus => CtValue::float(-f64::from_bits(bits)),
            CtValue::Int(i) if op_id == c.tilde => CtValue::Int(!i),
            _ => return self.fail(env, n, Problem::NeedsVm),
        };
        self.last_expr_ty = op_ty;
        Ok(out)
    }

    pub(super) fn int(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tokens = self.tokens(env.file);
        let at = self.tree(env.file).token(n).expect("a literal's token");
        let value = tokens
            .value_store
            .get_int(&tokens.get_int_literal(at))
            .to_i128();
        match value {
            Some(i) => Ok(CtValue::Int(i)),
            None => self.bad(env, n, "an integer that fits in 128 bits"),
        }
    }

    pub(super) fn real(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tokens = self.tokens(env.file);
        let at = self.tree(env.file).token(n).expect("a literal's token");
        let r = tokens.value_store.get_real(&tokens.get_real_literal(at));
        match dark_lang_dil::vm::num::literal(
            dark_lang_dil::parser::ir::types::FloatKind::F64,
            &r.mantissa,
            &r.exponent,
            r.is_decimal,
        )
        .and_then(|v| v.float())
        {
            Ok(f) => {
                self.last_expr_ty = Some(self.s.types.intern(Type::Float {
                    format: FloatFormat::F64,
                    lanes: 1,
                    scalable: false,
                }));
                Ok(CtValue::float(f))
            }
            Err(_) => self.bad(env, n, "a finite floating-point literal"),
        }
    }
}
