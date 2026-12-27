//! KeyPath & `#hasOp` compile-time folding.

use super::*;

impl<'a> Folder<'a> {
    // MARK: KeyPaths

    /// Folds an explicit-root key path (`\Point.y`, `\User.address.city`, `\Option(i32).some`, `\(i32, str).0`).
    pub(super) fn fold_keypath(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.fold_keypath_with_root(env, n, None)
    }

    /// Folds a key path (`\Root.member` or root-inferred `\.member` when `inferred_root` is supplied).
    pub(in crate::comptime) fn fold_keypath_with_root(
        &mut self,
        env: &Env,
        n: NodeId,
        inferred_root: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let children: SmallVec<[NodeId; 6]> = tree.nodes(n).collect();
        if children.len() < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let (root, idx) = if tree.kind(children[0]) == K::None {
            let Some(root) = inferred_root else {
                return self.fail(env, n, Problem::NeedsVm);
            };
            (root, 1usize)
        } else {
            // Resolve root type (including module-qualified paths like `\core.syntax.Span.line`)
            let mut root_val = self.fold(env, children[0])?;
            let mut idx = 1usize;
            while let CtValue::Module(m) = root_val {
                if idx >= children.len() {
                    return self.fail(env, n, Problem::NotAType);
                }
                let step = children[idx];
                match tree.kind(step) {
                    K::Name => {
                        let (name, _) = self.ident(env.file, step);
                        root_val = self.member(env, step, CtValue::Module(m), name)?;
                        idx += 1;
                    }
                    K::Call => {
                        let callee_n = tree.child(step, 0);
                        let (name, _) = self.ident(env.file, callee_n);
                        let callee = self.member(env, callee_n, CtValue::Module(m), name)?;
                        let cargs: SmallVec<[NodeId; 4]> = tree.nodes(step).skip(1).collect();
                        root_val = self.call_callee(env, step, callee, &cargs)?;
                        idx += 1;
                    }
                    _ => return self.fail(env, step, Problem::NotAType),
                }
            }
            let CtValue::Type(root) = root_val else {
                return self.fail(env, children[0], Problem::NotAType);
            };
            (root, idx)
        };
        let step_nodes = &children[idx..];
        if step_nodes.is_empty() {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let tokens = self.tokens(env.file);
        let mut raw: SmallVec<[Result<IdentifierId, u32>; 4]> = SmallVec::new();
        for &sn in step_nodes {
            match tree.kind(sn) {
                K::Name => {
                    let at = tree.token(sn).ok_or(Stop::Failed)?;
                    if tokens.get_kind(at) == Tok::IntLiteral {
                        let i = tokens
                            .value_store
                            .get_int(&tokens.get_int_literal(at))
                            .to_i128()
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or(Stop::Failed)?;
                        raw.push(Err(i));
                    } else {
                        raw.push(Ok(tokens.get_identifier(at)));
                    }
                }
                K::Real => {
                    let span = tree.span(sn);
                    let text =
                        crate::report::source_text(tokens, span.start_index(), span.end_index());
                    for part in text.split('.') {
                        let i = part.parse::<u32>().map_err(|_| Stop::Failed)?;
                        raw.push(Err(i));
                    }
                }
                _ => return self.fail(env, sn, Problem::NeedsVm),
            }
        }
        if raw.len() == 1 && raw[0] == Ok(self.s.common.self_) {
            return Ok(CtValue::KeyPath(Box::new(CtKeyPath::Field {
                root,
                value: root,
                steps: Box::new([]),
            })));
        }
        // Enum variant case path
        if raw.len() == 1
            && let Ok(name) = raw[0]
            && let Type::Nominal { entity, args } = self.s.types.get(root)
            && self.s.entities.get(*entity).kind == EntityKind::Enum
        {
            let (entity, args) = (*entity, args.clone());
            if let Header::Enum(eh) = self.header(entity)?
                && let Some((vidx, v)) =
                    eh.variants.iter().enumerate().find(|(_, v)| v.name == name)
            {
                let payload = match v.payload.len() {
                    0 => self.s.types.unit(),
                    1 => crate::types::subst::subst(self.s, v.payload[0], entity, &args),
                    _ => {
                        let elems: Box<[TypeId]> = v
                            .payload
                            .iter()
                            .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                            .collect();
                        self.s.types.intern(Type::Tuple {
                            elems,
                            names: Box::new([]),
                        })
                    }
                };
                return Ok(CtValue::KeyPath(Box::new(CtKeyPath::Case {
                    root,
                    payload,
                    variant: name,
                    index: vidx as u32,
                })));
            }
        }
        // Single-step method fallback (`\Tx.rollback` / `\.rollback` -> `MemberPath(Root, Sig)`):
        // check before record field failure when `raw.len() == 1`.
        if raw.len() == 1
            && let Ok(name) = raw[0]
        {
            let is_record_field = if let Type::Nominal { entity, .. } = self.s.types.get(root) {
                let entity = *entity;
                matches!(self.header(entity).ok(), Some(Header::Record(h)) if h.fields.iter().any(|f| f.name == name))
            } else if let Type::Tuple { names, .. } = self.s.types.get(root) {
                names.contains(&name)
            } else {
                false
            };
            if !is_record_field
                && let Some(m_ct) = self.fold_member_path_method(env, root, name)?
            {
                return Ok(m_ct);
            }
        }
        // Field / tuple chain
        let mut cur = root;
        let mut steps = Vec::with_capacity(raw.len());
        for r in raw {
            match r {
                Err(tidx) => {
                    let Type::Tuple { elems, .. } = self.s.types.get(cur) else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let &ety = elems.get(tidx as usize).ok_or(Stop::Failed)?;
                    steps.push(KeyPathStep::TupleIndex(tidx));
                    cur = ety;
                }
                Ok(name) => {
                    if let Type::Tuple { elems, names } = self.s.types.get(cur) {
                        let pos = names
                            .iter()
                            .position(|&id| id == name)
                            .ok_or(Stop::Failed)?;
                        steps.push(KeyPathStep::TupleIndex(pos as u32));
                        cur = elems[pos];
                        continue;
                    }
                    let Type::Nominal { entity, args } = self.s.types.get(cur) else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let (entity, args) = (*entity, args.clone());
                    let Header::Record(h) = self.header(entity)? else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let f = h
                        .fields
                        .iter()
                        .find(|f| f.name == name)
                        .ok_or(Stop::Failed)?;
                    let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                    steps.push(KeyPathStep::Field(f.name));
                    cur = fty;
                }
            }
        }
        Ok(CtValue::KeyPath(Box::new(CtKeyPath::Field {
            root,
            value: cur,
            steps: steps.into_boxed_slice(),
        })))
    }

    /// Resolves a single-step method keypath (`\Tx.rollback` / `\.rollback`) into `CtKeyPath::Member`.
    pub(super) fn fold_member_path_method(
        &mut self,
        env: &Env,
        root: TypeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        // `\Trait.member`: the member is the trait's, and each type that has it has its own signature
        if let Type::Nominal { entity, .. } = self.s.types.get(root)
            && let Header::Trait(h) = self.header(*entity)?
            && h.required.iter().chain(&h.provided_methods).any(|r| r.name == name)
        {
            let sig = self.s.types.deferred();
            return Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Member { root, sig, name, entity: None }))));
        }
        let members = crate::types::traits::members_of(self, env.file, root, Some(name))?;
        let Some((m, ext_args)) = members
            .into_iter()
            .find(|&(m, _)| matches!(self.s.entities.get(m).kind, EntityKind::Function(_)))
        else {
            return Ok(None);
        };
        let Header::Function(fh) = self.header(m)? else {
            return Ok(None);
        };
        let ext_owner = self.s.entities.get(m).owner;
        let sub_ty = |t: TypeId| {
            if let Some(ext) = ext_owner {
                crate::types::subst::subst(self.s, t, ext, &ext_args)
            } else {
                t
            }
        };
        let params: Box<[TypeId]> = fh
            .params
            .iter()
            .filter(|p| p.kind == crate::types::header::ParamKind::Run)
            .map(|p| sub_ty(p.ty))
            .collect();
        let result = sub_ty(fh.result.unwrap_or_else(|| self.s.types.unit()));
        let sig = self.s.types.intern(Type::Fn { params, result, modes: Default::default(), thin: false, contextless: false, once: false });
        Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Member {
            root,
            sig,
            name,
            entity: Some(m),
        }))))
    }

    /// Evaluates compile-time methods on a [`CtKeyPath`] (`offset`, `name`, `path`, `index`, `then`).
    pub(super) fn eval_keypath_method(
        &mut self,
        env: &Env,
        n: NodeId,
        kp: &CtKeyPath,
        method: IdentifierId,
        args: &[CtValue],
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.text(method);
        match (kp, mname) {
            (CtKeyPath::Field { root, steps, .. }, "offset") if args.is_empty() => {
                let sizer = crate::types::layout::Sizer::eager(self.s, self.stages);
                match sizer.keypath_byte_offset(*root, steps) {
                    Ok(off) => Ok(Some(CtValue::Int(i128::from(off)))),
                    Err(crate::types::layout::KeyPathOffsetErr::Size(
                        crate::types::layout::SizeStop::Wait(k),
                    )) => Err(Stop::Wait(k)),
                    Err(_) => self.fail(env, n, Problem::NeedsVm),
                }
            }
            (CtKeyPath::Field { steps, .. }, "name") if args.is_empty() => {
                let ids = self.s.stores.identifiers();
                let leaf = match steps.last() {
                    Some(KeyPathStep::Field(id)) => ids.get(*id).to_string(),
                    Some(KeyPathStep::TupleIndex(i)) => i.to_string(),
                    None => "self".to_string(),
                };
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(leaf.as_bytes()))))
            }
            (CtKeyPath::Field { steps, .. }, "path") if args.is_empty() => {
                let ids = self.s.stores.identifiers();
                let full = if steps.is_empty() {
                    "self".to_string()
                } else {
                    steps
                        .iter()
                        .map(|s| match s {
                            KeyPathStep::Field(id) => ids.get(*id).to_string(),
                            KeyPathStep::TupleIndex(i) => i.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(".")
                };
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(full.as_bytes()))))
            }
            (CtKeyPath::Field { .. }, "info") if args.is_empty() => {
                match crate::lower::typeinfo::build_keypath_member_ct(self.s, self.stages, kp, |child_ty| {
                    Ok(CtValue::Ptr(crate::comptime::value::CtPtr::Value(std::sync::Arc::new(
                        CtValue::Type(child_ty),
                    ))))
                }) {
                    Ok(Some(v)) => Ok(Some(v)),
                    Ok(None) => self.fail(env, n, Problem::NeedsVm),
                    Err(crate::types::layout::SizeStop::Wait(k)) => Err(Stop::Wait(k)),
                    Err(_) => Err(Stop::Failed),
                }
            }
            (CtKeyPath::Field { root, steps, .. }, "then") if args.len() == 1 => {
                if let CtValue::KeyPath(other) = &args[0]
                    && let CtKeyPath::Field {
                        value, steps: s2, ..
                    } = other.as_ref()
                {
                    let mut combined = Vec::with_capacity(steps.len() + s2.len());
                    combined.extend_from_slice(steps);
                    combined.extend_from_slice(s2);
                    return Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Field {
                        root: *root,
                        value: *value,
                        steps: combined.into_boxed_slice(),
                    }))));
                }
                Ok(None)
            }
            (CtKeyPath::Member { name, .. }, "name") if args.is_empty() => {
                let text = self.s.stores.identifiers().get(*name);
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(text.as_bytes()))))
            }
            (CtKeyPath::Member { root, name, .. }, "sourceCode") if args.len() == 1 => {
                let CtValue::Type(t) = args[0] else { return Ok(None) };
                let source = crate::types::traits::member_source(self, env.file, *root, *name, t)?;
                Ok(Some(CtValue::Int(source)))
            }
            (CtKeyPath::Case { index, .. }, "index") if args.is_empty() => {
                Ok(Some(CtValue::Int(i128::from(*index))))
            }
            (CtKeyPath::Case { variant, .. }, "name") if args.is_empty() => {
                let text = self.s.stores.identifiers().get(*variant);
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(text.as_bytes()))))
            }
            _ => Ok(None),
        }
    }

    /// `f` applied to `args` by position (the rest take their defaults): how the checker tests a bound (`Integer(T)`).
    /// Evaluates `@compiler(Ops.hasOp) hasOp($T: type, $op: Code, $Rhs: type = T, $fixity: OpFixity = .auto) -> bool`.
    pub(super) fn eval_has_op(&mut self, env: &Env, n: NodeId, args: &[CtValue]) -> Result<CtValue, Stop> {
        // Only check genericness on type/fixity args (skip arg 1 which is raw `Code`).
        for (idx, a) in args.iter().enumerate() {
            if idx != 1 && self.is_generic(a) {
                return Err(Stop::Generic);
            }
        }
        let Some(CtValue::Type(lhs)) = args.first() else {
            return self.fail(env, n, Problem::NotAType);
        };
        let Some((op_id, is_subscript)) = args.get(1).and_then(|v| self.extract_op_from_code(v)) else {
            return self.fail(env, n, Problem::BadArguments { what: "an operator (e.g. `+` or `(+)`)".into() });
        };
        let rhs = match args.get(2) {
            Some(CtValue::Type(r)) => *r,
            _ => *lhs,
        };
        let fixity_idx = match args.get(3) {
            Some(CtValue::Variant { index, .. }) => *index,
            Some(CtValue::Int(i)) => *i as u32,
            _ => 0,
        };
        use crate::types::traits::OpFixity as F;
        let from = self.call_site_file.unwrap_or(env.file);
        let ok = match fixity_idx {
            1 => crate::types::traits::has_operator(self, from, op_id, F::Infix, &[*lhs, rhs])?,
            2 => crate::types::traits::has_operator(self, from, op_id, F::Prefix, &[*lhs])?,
            3 => crate::types::traits::has_operator(self, from, op_id, F::Postfix, &[*lhs])?,
            4 => crate::types::traits::has_operator(self, from, op_id, F::Subscript, &[*lhs, rhs])?,
            _ => {
                if is_subscript {
                    crate::types::traits::has_operator(self, from, op_id, F::Subscript, &[*lhs, rhs])?
                } else {
                    let info = self.s.ops.get(op_id);
                    let op_text = self.s.stores.identifiers().get(op_id);
                    if op_text == "!" || (info.infix.is_none() && info.prefix) {
                        crate::types::traits::has_operator(self, from, op_id, F::Prefix, &[*lhs])?
                    } else if info.infix.is_none() && info.postfix {
                        crate::types::traits::has_operator(self, from, op_id, F::Postfix, &[*lhs])?
                    } else {
                        crate::types::traits::has_operator(self, from, op_id, F::Infix, &[*lhs, rhs])?
                    }
                }
            }
        };
        self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
        Ok(CtValue::Bool(ok))
    }

    /// Extracts an operator spelling (`+`, `(+)`, `-`, `**`, `..`, `[]`, ...) from a `$op: Code` argument.
    /// Returns `(op_id, is_subscript)`.
    pub(super) fn extract_op_from_code(&self, val: &CtValue) -> Option<(IdentifierId, bool)> {
        let CtValue::Code(code) = val else {
            return None;
        };
        match code.as_ref() {
            crate::comptime::value::CtCode::Node { file, node } => {
                let t = self.tree(*file);
                let tokens = self.tokens(*file);
                let mut cur = *node;
                while t.kind(cur) == K::Paren {
                    let Some(inner) = t.nodes(cur).next() else {
                        return None;
                    };
                    cur = inner;
                }
                match t.kind(cur) {
                    K::Name => {
                        let tok = t.token(cur)?;
                        Some((tokens.get_identifier(tok), false))
                    }
                    K::Prefix if t.nodes(cur).next().is_none() => {
                        let tok = t.token(cur)?;
                        Some((tokens.get_identifier(tok), false))
                    }
                    K::Array if t.nodes(cur).next().is_none() => {
                        Some((self.s.stores.identifiers().intern("[]"), true))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}
