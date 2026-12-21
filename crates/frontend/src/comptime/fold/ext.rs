//! Extension associated constants, method overload matching, `where` filtering, and dispatch.

use super::*;

impl<'a> Folder<'a> {
    /// Evaluates an associated constant on a generic extension (`extend $T where ... { MIN :: lowOf(Self) }`)
    /// with `Self = target_ty` and the extension's binders bound to `ext_args`, memoized per `(m, ext_vals)`.
    pub(super) fn eval_ext_constant(
        &mut self,
        m: EntityId,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let (val, ty) = self.eval_ext_constant_typed(m, ext, target_ty, ext_args)?;
        self.last_expr_ty = ty;
        Ok(val)
    }

    /// Evaluates an associated constant on a (generic or concrete) extension, returning both its [`CtValue`] and
    /// its inferred [`TypeId`] (when known).
    pub(crate) fn eval_ext_constant_typed(
        &mut self,
        m: EntityId,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<(CtValue, Option<TypeId>), Stop> {
        let ext_bindings = self.ext_bindings_for(ext, target_ty, ext_args)?;
        let mut key_vals: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(ext_bindings.len());
        for (_, v) in &ext_bindings {
            key_vals.push(v.clone());
        }
        self.generic_stop(&key_vals)?;
        let key = (m, key_vals);
        if let Some(v) = self.lookup_memo(&key) {
            let ty = self.s.memo.const_tys.get(&key).map(|r| *r);
            return Ok((v, ty));
        }
        let m_ent = *self.s.entities.get(m);
        let rhs = self.tree(m_ent.file).child(m_ent.node, 3);
        let mut inner = Env::new(m_ent.file);
        for (name, val) in ext_bindings {
            inner.bind(name, val);
        }
        let ty_node = self.tree(m_ent.file).child(m_ent.node, 2);
        let v = self.fold(&inner, rhs)?;
        let ty = if self.tree(m_ent.file).kind(ty_node) != K::None {
            self.ty(&inner, ty_node).ok().or(self.last_expr_ty)
        } else if matches!(v, CtValue::Record(_))
            && self.tree(m_ent.file).kind(rhs) == K::StructLit
            && self.tree(m_ent.file).kind(self.tree(m_ent.file).child(rhs, 0)) != K::None
        {
            self.ty(&inner, self.tree(m_ent.file).child(rhs, 0)).ok().or(self.last_expr_ty)
        } else {
            self.s.entities.const_type(m).or(self.last_expr_ty)
        };
        if let Some(ty) = ty {
            self.s.memo.const_tys.insert(key.clone(), ty);
        }
        self.store_memo(key, &v);
        Ok((v, ty))
    }

    /// Folds `node` speculatively, rolling back any problems on failure (propagating `Stop::Wait`).
    #[inline]
    fn fold_speculative(&mut self, env: &Env, node: NodeId) -> Result<Option<CtValue>, Stop> {
        let saved = self.problems.len();
        match self.fold(env, node) {
            Ok(v) => Ok(Some(v)),
            Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
            _ => {
                self.problems.truncate(saved);
                Ok(None)
            }
        }
    }

    /// Checks whether `args` match `params[self_offset..]` by arity and compile-time `ParamMatch` patterns.
    /// Returns `Ok(Some(value_match_count))` on match, `Ok(None)` on mismatch.
    pub(super) fn ct_match_params(
        &mut self,
        env: &Env,
        params: &[crate::types::header::Param],
        self_offset: usize,
        args: &[NodeId],
    ) -> Result<Option<usize>, Stop> {
        use crate::types::header::ParamMatch;
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let tail = &params[self_offset..];
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        for &a in args {
            if tree.kind(a) != K::NamedArg {
                positional.push(a);
            }
        }
        if positional.len() > tail.len() {
            return Ok(None);
        }
        // Every remaining parameter after positional args must have a default or be passed by name.
        for (i, p) in tail.iter().enumerate() {
            if i < positional.len() {
                continue;
            }
            let by_name = args.iter().any(|&a| {
                tree.kind(a) == K::NamedArg && self.ident(env.file, tree.child(a, 0)).0 == p.name
            });
            if !by_name && p.default.is_none() && p.default_val.is_none() {
                return Ok(None);
            }
        }
        let mut vm_count = 0usize;
        for (i, p) in tail.iter().enumerate() {
            let Some(ref vm) = p.value_match else {
                continue;
            };
            let Some(&a) = positional.get(i) else {
                return Ok(None);
            };
            let ok = match vm {
                ParamMatch::Tag(expected) => {
                    tree.kind(a) == K::ImplicitMember
                        && tree
                            .tokens(a)
                            .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
                            .is_some_and(|t| tokens.get_identifier(t) == *expected)
                }
                ParamMatch::Char(expected)
                    if tree.kind(a) == K::Char
                        && tree
                            .token(a)
                            .is_some_and(|at| tokens.get_kind(at) == Tok::CharLiteral) =>
                {
                    tokens.get_char_literal(tree.token(a).unwrap()) == *expected
                }
                _ => match self.fold_speculative(env, a)? {
                    Some(CtValue::Int(v)) => match vm {
                        ParamMatch::Int(expected) => v == *expected,
                        ParamMatch::Char(expected) => v == i128::from(*expected as u32),
                        _ => false,
                    },
                    Some(CtValue::Bytes(b)) => matches!(vm, ParamMatch::Str(expected) if b.as_ref() == expected.as_bytes()),
                    Some(CtValue::Bool(b)) => matches!(vm, ParamMatch::Bool(expected) if b == *expected),
                    _ => false,
                },
            };
            if !ok {
                return Ok(None);
            }
            vm_count += 1;
        }
        Ok(Some(vm_count))
    }

    /// Checks whether all `where` clauses of extension method `m` hold for `target_ty` and `args`.
    fn ct_ext_where_holds(
        &mut self,
        env: &Env,
        target_ty: TypeId,
        m: EntityId,
        ext_args: &[CtValue],
        self_offset: usize,
        args: &[NodeId],
    ) -> Result<bool, Stop> {
        let Header::Function(h) = self.header(m)? else {
            return Ok(false);
        };
        if h.where_.is_empty() {
            return Ok(true);
        }
        let wheres: SmallVec<[NodeId; 2]> = h.where_.iter().copied().collect();
        let params: SmallVec<[(IdentifierId, bool); 4]> = h
            .params
            .iter()
            .skip(self_offset)
            .map(|p| (p.name, p.value_match.is_some()))
            .collect();
        let m_ent = *self.s.entities.get(m);
        let mut w_env = Env::new(m_ent.file);
        if let Some(ext) = m_ent.owner {
            let ext_bindings = self.ext_bindings_for(ext, target_ty, ext_args)?;
            for (b, val) in ext_bindings {
                w_env.bind(b, val);
            }
        }
        let tree = self.tree(env.file);
        let mut pos = 0usize;
        for &a in args {
            let (pname, val_node) = if tree.kind(a) == K::NamedArg {
                (self.ident(env.file, tree.child(a, 0)).0, tree.child(a, 1))
            } else {
                let Some(&(pname, is_vm)) = params.get(pos) else {
                    break;
                };
                pos += 1;
                if is_vm {
                    continue;
                }
                (pname, a)
            };
            let Some(v) = self.fold_speculative(env, val_node)? else {
                return Ok(false);
            };
            w_env.bind(pname, v);
        }
        let prev_call_file = self.call_site_file;
        self.call_site_file = Some(env.file);
        for w in wheres {
            let ok = match self.fold_speculative(&w_env, w) {
                Ok(Some(CtValue::Bool(true))) => true,
                Err(Stop::Wait(k)) => {
                    self.call_site_file = prev_call_file;
                    return Err(Stop::Wait(k));
                }
                _ => false,
            };
            if !ok {
                self.call_site_file = prev_call_file;
                return Ok(false);
            }
        }
        self.call_site_file = prev_call_file;
        Ok(true)
    }

    /// Evaluates a static (`receiver = None`) or instance (`receiver = Some(base)`) extension method
    /// call at compile time with `Self = recv_ty` and the extension's matched binders bound in `Env`.
    pub(super) fn eval_ext_method(
        &mut self,
        env: &Env,
        n: NodeId,
        recv_ty: TypeId,
        receiver: Option<CtValue>,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        self.generic_stop(&[CtValue::Type(recv_ty)])?;
        if let Some(ref base) = receiver
            && !matches!(base, CtValue::Array(_))
        {
            self.generic_stop(std::slice::from_ref(base))?;
        }
        let is_instance = receiver.is_some();
        let self_offset = usize::from(is_instance);
        let members = crate::types::traits::members_of(self, env.file, recv_ty, Some(method_name))?;
        let mut candidates: SmallVec<[(EntityId, Vec<CtValue>); 2]> = SmallVec::new();
        let mut best_vm = 0usize;
        for (m, ext_args) in members {
            if !matches!(self.s.entities.get(m).kind, EntityKind::Function(_)) {
                continue;
            }
            let Header::Function(h) = self.header(m)? else {
                continue;
            };
            let has_self = h
                .params
                .first()
                .is_some_and(|p| p.name == self.s.common.self_);
            if has_self != is_instance {
                continue;
            }
            if let Some(vm_count) = self.ct_match_params(env, &h.params, self_offset, args)? {
                if vm_count > best_vm {
                    candidates.clear();
                    best_vm = vm_count;
                }
                if vm_count == best_vm {
                    candidates.push((m, ext_args));
                }
            }
        }
        if candidates.len() > 1 {
            let mut filtered = SmallVec::<[(EntityId, Vec<CtValue>); 2]>::new();
            for (m, ext_args) in candidates {
                if self.ct_ext_where_holds(env, recv_ty, m, &ext_args, self_offset, args)? {
                    filtered.push((m, ext_args));
                }
            }
            candidates = filtered;
        }
        if candidates.len() != 1 {
            return Ok(None);
        }
        let (m, ext_args) = candidates.pop().expect("one");
        let ext_owner = self.s.entities.get(m).owner;
        let ext_bindings = if let Some(ext) = ext_owner {
            self.ext_bindings_for(ext, recv_ty, &ext_args)?
        } else {
            SmallVec::new()
        };
        let v = self.call_fn_with_ext(
            env,
            n,
            m,
            args,
            receiver.map(|base| (base, recv_ty)),
            &ext_bindings,
            &ext_args,
            ext_owner,
        )?;
        Ok(Some(v))
    }

    /// Collects `(Self, target_ty)` plus `(binder_i, ext_args[i])` for an extension `ext`.
    pub(super) fn ext_bindings_for(
        &mut self,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<SmallVec<[(IdentifierId, CtValue); 4]>, Stop> {
        let mut out: SmallVec<[(IdentifierId, CtValue); 4]> = SmallVec::new();
        out.push((self.s.common.self_type, CtValue::Type(target_ty)));
        if let Header::Extension { binders, .. } = self.header(ext)? {
            let binders = binders.clone();
            for (b, val) in binders.into_iter().zip(ext_args.iter()) {
                out.push((b, val.clone()));
            }
        }
        Ok(out)
    }
}
