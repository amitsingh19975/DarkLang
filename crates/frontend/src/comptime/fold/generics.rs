//! Generic constructor instantiation, partial application (`_`/`..`), and trait predicate/call folding.

use super::*;

impl<'a> Folder<'a> {
    /// Resolves positional, named (`safety = .unsafe`), wildcard (`_`), and defaulted trait parameters for a call to trait `tr`.
    pub(crate) fn resolve_trait_call_args(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        params: &[crate::types::header::Generic],
        arg_nodes: &[NodeId],
    ) -> Result<SmallVec<[CtValue; 4]>, Stop> {
        let tree = self.tree(env.file);
        let type_ty = self.s.types.type_type();
        let access_e = self.s.well_known.access_ty;
        let is_access_ty = |ty: TypeId| {
            access_e.is_some_and(|ae| matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if *entity == ae))
        };
        let mut slots: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, params.len());
        let mut wildcard_slots: SmallVec<[bool; 4]> = SmallVec::from_elem(false, params.len());
        let mut pos_idx = 0usize;
        for &a in arg_nodes {
            let (idx, val_node) = if tree.kind(a) == K::NamedArg {
                let name_id = self.ident(env.file, tree.child(a, 0)).0;
                let Some(idx) = params.iter().position(|p| p.name == name_id) else {
                    let pname = self.text(name_id).to_owned();
                    return self.fail(env, a, Problem::BadArguments { what: format!("unknown trait parameter `{pname}`") });
                };
                (idx, tree.child(a, 1))
            } else {
                if pos_idx >= params.len() {
                    let what = format!("at most {} trait argument(s), not {}", params.len(), arg_nodes.len());
                    return self.fail(env, n, Problem::BadArguments { what });
                }
                let idx = pos_idx;
                pos_idx += 1;
                (idx, a)
            };
            if self.is_ct_hole_node(env.file, val_node) {
                wildcard_slots[idx] = true;
                if is_access_ty(params[idx].ty)
                    && let Some(acc) = self.inferred_access
                {
                    slots[idx] = crate::types::header::access_ct_value(self.s, acc);
                }
            } else {
                let exp = (params[idx].ty != type_ty).then_some(params[idx].ty);
                let val = self.fold_expected(env, val_node, exp)?;
                slots[idx] = Some(val);
            }
        }
        let tr_file = self.s.entities.get(tr).file;
        let mut def_env = Env::new(tr_file);
        let self_type = self.s.common.self_type;
        if let Some((_, subject)) = env.vars.iter().rev().find(|(name, _)| *name == self_type) {
            def_env.bind(self_type, subject.clone());
        }
        let mut out = SmallVec::<[CtValue; 4]>::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let val = if let Some(v) = slots[i].take() {
                v
            } else if let Some(def) = p.default {
                let exp = (p.ty != type_ty).then_some(p.ty);
                self.fold_expected(&def_env, def, exp)?
            } else if wildcard_slots[i] && p.ty == type_ty {
                CtValue::Type(self.s.types.deferred())
            } else {
                let what = format!("{} trait argument(s), not {}", params.len(), arg_nodes.len());
                return self.fail(env, n, Problem::BadArguments { what });
            };
            def_env.bind(p.name, val.clone());
            out.push(val);
        }
        Ok(out)
    }

    /// Folds a call to a trait (`fn.trait` or `trait` sugar), supporting positional, named, wildcard, and defaulted args:
    /// - Predicate form (`Tr(Subject, args...)` -> `CtValue::Bool`): when arg 0 is a subject `Type`
    /// - Parameterized trait type form (`Tr(args...)` -> `CtValue::Type(Nominal(Tr, args))`): e.g. `some Deref(.inout)`
    pub(super) fn fold_trait_call(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        let params: Vec<crate::types::header::Generic> = match self.header(tr)? {
            Header::Trait(th) => th.params.clone(),
            _ => Vec::new(),
        };
        let tree = self.tree(env.file);
        let type_ty = self.s.types.type_type();
        let first_is_named_or_wild = args.first().is_some_and(|&a| {
            tree.kind(a) == K::NamedArg || self.is_ct_hole_node(env.file, a)
        });
        let is_predicate = if args.is_empty() || first_is_named_or_wild {
            false
        } else if args.len() == params.len() + 1 {
            true
        } else if params.is_empty() {
            args.len() == 1
        } else if params[0].ty != type_ty {
            match self.fold(env, args[0]) {
                Ok(CtValue::Type(_)) => true,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                _ => false,
            }
        } else {
            false
        };
        if is_predicate {
            return self.trait_predicate(env, n, tr, &params, args);
        }
        if !self.allow_infer && args.iter().any(|&a| tree.kind(a) == K::Rest) {
            let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                params.iter().map(|p| (p.name, p.ty, p.default)).collect();
            return match self.resolve_generic_slots(env, n, tr, &specs, None, args, true)? {
                GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                GenericSlotResult::Complete(values) => {
                    let ty = self.s.types.intern(Type::Nominal {
                        entity: tr,
                        args: values.into(),
                    });
                    Ok(CtValue::Type(ty))
                }
            };
        }
        let trait_args = self.resolve_trait_call_args(env, n, tr, &params, args)?;
        let ty = self.s.types.intern(Type::Nominal {
            entity: tr,
            args: trait_args.into_boxed_slice(),
        });
        Ok(CtValue::Type(ty))
    }

    /// A constant's value, and any value a `bool` is wanted of: it means what the same expression means in a body, so
    /// `PartialEq(T)` asks about `T`, alone or under `!`, `&&` and `||`. Anywhere else a trait applied is a type.
    pub fn fold_constant(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        if self.has_trait_question(env, n)? {
            return self.fold_question(env, n);
        }
        let v = self.fold(env, n)?;
        if matches!(v, CtValue::Typed(_)) {
            return self.fail(env, n, Problem::NeedsVm);
        }
        Ok(v)
    }

    /// The operator of `n` when it is one that makes a `bool` of `bool`s, or none for brackets.
    fn logic_operator(&self, env: &Env, n: NodeId) -> Option<Option<&'static str>> {
        let tree = self.tree(env.file);
        match tree.kind(n) {
            K::Paren => Some(None),
            K::Prefix | K::Binary => {
                let text = self.tokens(env.file).get_token_text(tree.token(n)?);
                ["!", "&&", "||"]
                    .into_iter()
                    .find(|&op| op == text.as_ref() && (op == "!") == (tree.kind(n) == K::Prefix))
                    .map(Some)
            }
            _ => None,
        }
    }

    pub(super) fn has_trait_question(&mut self, env: &Env, n: NodeId) -> Result<bool, Stop> {
        if self.logic_operator(env, n).is_none() {
            return self.is_trait_question(env, n);
        }
        let operands: SmallVec<[NodeId; 2]> = self.tree(env.file).nodes(n).collect();
        for operand in operands {
            if self.has_trait_question(env, operand)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn fold_question(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let Some(operator) = self.logic_operator(env, n) else {
            return if self.is_trait_question(env, n)? {
                self.trait_holds(env, n)
            } else {
                self.fold(env, n)
            };
        };
        let first = self.tree(env.file).child(n, 0);
        let value = self.fold_question(env, first)?;
        let Some(operator) = operator else { return Ok(value) };
        let CtValue::Bool(value) = value else { return self.fold(env, n) };
        Ok(CtValue::Bool(match operator {
            "!" => !value,
            "&&" if !value => false,
            "||" if value => true,
            _ => {
                let second = self.tree(env.file).child(n, 1);
                match self.fold_question(env, second)? {
                    CtValue::Bool(second) => second,
                    _ => return self.fold(env, n),
                }
            }
        }))
    }

    /// Whether `n` is a trait asked about a type: a call of a trait whose first argument is a type and which leaves out
    /// none of the trait's required arguments (the checker's reading of such a call as a `bool`).
    fn is_trait_question(&mut self, env: &Env, n: NodeId) -> Result<bool, Stop> {
        let tree = self.tree(env.file);
        if tree.kind(n) != K::Call {
            return Ok(false);
        }
        let callee = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        let Some(&first) = args.first() else { return Ok(false) };
        if !matches!(tree.kind(callee), K::Name | K::Member)
            || matches!(tree.kind(first), K::NamedArg | K::Wildcard | K::Hole)
        {
            return Ok(false);
        }
        // looking is not evaluating: a throwaway folder, so that a call that is no question leaves no trace here
        let mut probe = Folder::new(self.s, self.stages);
        let tr = match probe.fold(env, callee) {
            Ok(CtValue::Function(f)) => f,
            Ok(CtValue::Type(t)) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return Ok(false),
            },
            Err(Stop::Wait(key)) => return Err(Stop::Wait(key)),
            _ => return Ok(false),
        };
        if !crate::types::traits::is_trait(self.s.entities.get(tr).kind) {
            return Ok(false);
        }
        let Header::Trait(th) = self.header(tr)? else { return Ok(false) };
        let required = th.params.iter().filter(|p| p.default.is_none()).count();
        if args.len() < 1 + required || args.len() > 1 + th.params.len() {
            return Ok(false);
        }
        match probe.fold(env, first) {
            Err(Stop::Wait(key)) => Err(Stop::Wait(key)),
            subject => Ok(matches!(subject, Ok(CtValue::Type(_)))),
        }
    }

    /// `Tr(Subject, args...)` as the question it asks. Where a trait has a parameter with a default, `Tr(X)` is also
    /// the trait with that argument (a type): only whoever wants a `bool` can tell, and asks this.
    pub fn trait_holds(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let callee = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        let tr = match self.fold(env, callee)? {
            CtValue::Function(f) => f,
            CtValue::Type(t) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
            },
            _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
        };
        let params = match self.header(tr)? {
            Header::Trait(th) => th.params.clone(),
            _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
        };
        if args.is_empty() {
            return self.fail(
                env,
                n,
                Problem::BadArguments { what: "a type as trait subject".to_owned() },
            );
        }
        self.trait_predicate(env, n, tr, &params, &args)
    }

    /// Whether the subject `args[0]` satisfies `tr` applied to the arguments after it.
    fn trait_predicate(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        params: &[crate::types::header::Generic],
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        let subj_val = self.fold(env, args[0])?;
        let CtValue::Type(subject) = subj_val else {
            return self.generic_stop(std::slice::from_ref(&subj_val)).and_then(|_| {
                self.fail(
                    env,
                    n,
                    Problem::BadArguments { what: "a type as trait subject".to_owned() },
                )
            });
        };
        // a parameter's default may name `Self`, which here is the subject
        let mut with_self = env.clone();
        with_self.bind(self.s.common.self_type, CtValue::Type(subject));
        let trait_args = self.resolve_trait_call_args(&with_self, n, tr, params, &args[1..])?;
        if self.s.types.is_open(subject)
            || trait_args.iter().any(|v| match v {
                CtValue::Type(ty) => self.s.types.is_open(*ty),
                CtValue::Param { .. } => true,
                CtValue::Array(items) | CtValue::Tuple(items) => {
                    items.iter().any(|x| self.is_generic(x))
                }
                _ => false,
            })
        {
            return Err(Stop::Generic);
        }
        let from = self.call_site_file.unwrap_or(env.file);
        let ok = crate::types::traits::satisfies_trait_args(self, from, tr, &trait_args, subject)?;
        Ok(CtValue::Bool(ok))
    }

    pub(super) fn is_ct_hole_node(&self, file: FileId, a: NodeId) -> bool {
        let tree = self.tree(file);
        let tokens = self.tokens(file);
        matches!(tree.kind(a), K::Hole | K::Wildcard)
            || (tree.kind(a) == K::Name
                && tree
                    .token(a)
                    .is_some_and(|tok| tokens.get_identifier(tok) == self.s.common.wildcard))
    }

    pub(super) fn has_partial_arg(&self, file: FileId, args: &[NodeId]) -> bool {
        let tree = self.tree(file);
        args.iter().any(|&a| match tree.kind(a) {
            K::Rest => true,
            K::NamedArg => self.is_ct_hole_node(file, tree.child(a, 1)),
            _ => self.is_ct_hole_node(file, a),
        })
    }

    /// Resolves positional, named (`N = 3`, `T = _`), hole (`_`), rest (`..`), and defaulted
    /// arguments for a generic compile-time constructor (`struct`, `enum`, `union`, `trait`, or
    /// compile-time `fn`), either fresh (`prior = None`) or continuing a `CtPartial`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_generic_slots(
        &mut self,
        env: &Env,
        n: NodeId,
        target: EntityId,
        specs: &[(IdentifierId, TypeId, Option<NodeId>)],
        prior: Option<&[crate::comptime::value::CtPartialSlot]>,
        args: &[NodeId],
        allow_partial: bool,
    ) -> Result<GenericSlotResult, Stop> {
        use crate::comptime::value::{CtPartial, CtPartialSlot};
        let tree = self.tree(env.file);
        let total = specs.len();
        let mut cur_slots: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; total];
        let mut open_order: SmallVec<[usize; 4]> = SmallVec::new();
        if let Some(ps) = prior {
            let mut holes: SmallVec<[(u16, usize); 4]> = SmallVec::new();
            for (i, slot) in ps.iter().enumerate() {
                match slot {
                    CtPartialSlot::Bound(v) => cur_slots[i] = Some(v.clone()),
                    CtPartialSlot::Hole(ord) => holes.push((*ord, i)),
                }
            }
            holes.sort_unstable_by_key(|&(ord, _)| ord);
            open_order.extend(holes.into_iter().map(|(_, idx)| idx));
        } else {
            open_order.extend(0..total);
        }

        let mut new_holes: SmallVec<[Option<u16>; 4]> = smallvec::smallvec![None; total];
        let mut next_hole_ord: u16 = 0;
        let mut pos_cursor: usize = 0;
        let mut seen_named = false;
        let mut seen_rest = false;

        for &a in args {
            match tree.kind(a) {
                K::Rest => {
                    if !allow_partial {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "`..` is only allowed in partial application".to_owned(),
                            },
                        );
                    }
                    if seen_rest {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "at most one `..` rest placeholder".to_owned(),
                            },
                        );
                    }
                    seen_rest = true;
                }
                K::NamedArg => {
                    seen_named = true;
                    let (name_id, _) = self.ident(env.file, tree.child(a, 0));
                    let val_node = tree.child(a, 1);
                    let Some(&slot) = open_order.iter().find(|&&idx| specs[idx].0 == name_id) else {
                        let pname = self.text(name_id).to_owned();
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: format!("unknown or already-bound parameter `{pname}`"),
                            },
                        );
                    };
                    if cur_slots[slot].is_some() || new_holes[slot].is_some() {
                        let pname = self.text(name_id).to_owned();
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: format!("duplicate argument for `{pname}`"),
                            },
                        );
                    }
                    if allow_partial && self.is_ct_hole_node(env.file, val_node) {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let v = self.fold_or_vm(env, val_node)?;
                        cur_slots[slot] = Some(v);
                    }
                }
                _ => {
                    if seen_named {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "positional argument after named argument".to_owned(),
                            },
                        );
                    }
                    if pos_cursor >= open_order.len() {
                        let what = format!("at most {} argument(s), not {}", open_order.len(), args.len());
                        return self.fail(env, n, Problem::BadArguments { what });
                    }
                    let slot = open_order[pos_cursor];
                    pos_cursor += 1;
                    if allow_partial && self.is_ct_hole_node(env.file, a) {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let v = self.fold_or_vm(env, a)?;
                        cur_slots[slot] = Some(v);
                    }
                }
            }
        }

        if seen_rest {
            for &slot in &open_order {
                if cur_slots[slot].is_none() && new_holes[slot].is_none() {
                    new_holes[slot] = Some(next_hole_ord);
                    next_hole_ord += 1;
                }
            }
        }

        if next_hole_ord > 0 {
            // Leave any unmentioned defaulted parameters as trailing holes so callers of the
            // partial constructor can either omit them (taking their default) or override them.
            for &slot in &open_order {
                if cur_slots[slot].is_none() && new_holes[slot].is_none() {
                    if specs[slot].2.is_some() {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let pname = self.text(specs[slot].0).to_owned();
                        return self.fail(
                            env,
                            n,
                            Problem::BadArguments {
                                what: format!("missing argument for `{pname}` (pass `_` to leave it open)"),
                            },
                        );
                    }
                }
            }
            let mut out_slots = Vec::with_capacity(total);
            for i in 0..total {
                if let Some(v) = cur_slots[i].take() {
                    out_slots.push(CtPartialSlot::Bound(v));
                } else if let Some(ord) = new_holes[i] {
                    out_slots.push(CtPartialSlot::Hole(ord));
                } else {
                    return self.fail(
                        env,
                        n,
                        Problem::BadArguments {
                            what: format!("{} argument(s)", open_order.len()),
                        },
                    );
                }
            }
            return Ok(GenericSlotResult::Partial(CtPartial {
                target,
                slots: out_slots.into_boxed_slice(),
            }));
        }

        // Complete call: fold defaults for any remaining unbound parameters that have defaults.
        if cur_slots.iter().any(|s| s.is_none()) {
            let mut inner = Env::new(self.s.entities.get(target).file);
            for (i, (pname, _, def)) in specs.iter().enumerate() {
                if let Some(v) = &cur_slots[i] {
                    inner.bind(*pname, v.clone());
                } else if let Some(def_node) = *def {
                    let v = self.fold(&inner, def_node)?;
                    inner.bind(*pname, v.clone());
                    cur_slots[i] = Some(v);
                }
            }
        }
        let mut values = Vec::with_capacity(total);
        for slot in cur_slots {
            let Some(v) = slot else {
                let what = format!("{} argument(s), not {}", open_order.len(), args.len());
                return self.fail(env, n, Problem::BadArguments { what });
            };
            values.push(v);
        }
        Ok(GenericSlotResult::Complete(values))
    }

    pub(super) fn instantiate_nominal(
        &mut self,
        env: &Env,
        n: NodeId,
        entity: EntityId,
        mut values: Vec<CtValue>,
    ) -> Result<CtValue, Stop> {
        let params: &[crate::types::header::Generic] = match self.header(entity) {
            Ok(Header::Record(r)) => &r.params,
            Ok(Header::Enum(e)) => &e.params,
            Ok(Header::Trait(t)) => &t.params,
            Ok(_) => &[],
            // Self-referential generic type inside its own header (e.g. `Node :: struct($T) { next: ?*Node(T) }`):
            // its own `Self` nominal type is already bound in `env`, so avoid waiting on its own `Header` stage.
            Err(Stop::Wait(_))
                if env.get(self.s.common.self_type).is_some_and(|v| {
                    matches!(
                        v,
                        CtValue::Type(t)
                            if matches!(
                                self.s.types.get(*t),
                                Type::Nominal { entity: se, args: sa }
                                    if *se == entity && sa.len() == values.len()
                            )
                    )
                }) =>
            {
                return Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
                    entity,
                    args: values.into_boxed_slice(),
                })));
            }
            Err(e) => return Err(e),
        };
        // A `fn.trait` passed to a `$Tr: type` generic argument (e.g. `Dyn(Identified)`) is its nominal trait type
        let type_ty = self.s.types.type_type();
        for (p, v) in params.iter().zip(values.iter_mut()) {
            if p.ty == type_ty
                && let CtValue::Function(f) = *v
                && crate::types::traits::is_trait(self.s.entities.get(f).kind)
            {
                *v = CtValue::Type(self.s.entities.nominal_type(f, &self.s.types));
            }
            // a bare generic given as a type argument is its default instance (`Option(Rect)`)
            if p.ty == type_ty
                && let CtValue::Type(t) = *v
            {
                *v = CtValue::Type(self.with_defaults(t)?);
            }
        }
        // the parameters left out take their defaults, folded where the type is declared
        if values.len() < params.len()
            && params[values.len()..].iter().all(|p| p.default.is_some())
        {
            let mut inner = Env::new(self.s.entities.get(entity).file);
            for (p, v) in params.iter().zip(&values) {
                inner.bind(p.name, v.clone());
            }
            for p in &params[values.len()..] {
                let v = self.fold(&inner, p.default.expect("a default"))?;
                inner.bind(p.name, v.clone());
                values.push(v);
            }
        }
        if params.len() != values.len() {
            let what = format!("{} argument(s), not {}", params.len(), values.len());
            return self.fail(env, n, Problem::BadArguments { what });
        }
        // Fast path: if `(entity, values)` was already validated & interned, skip re-checking trait/`where` bounds!
        let inst_key: Option<(EntityId, SmallVec<[CtValue; 2]>)> =
            if let Some(caches) = self.caches.as_deref() {
                let key: (EntityId, SmallVec<[CtValue; 2]>) =
                    (entity, values.iter().cloned().collect());
                if let Some(&ty) = caches.nominal_inst.get(&key) {
                    return Ok(CtValue::Type(ty));
                }
                Some(key)
            } else {
                None
            };
        // Enforce generic parameter bounds (`$T: Trait` / `$T: Predicate`) and inline `where` constraints
        // when all arguments are concrete (no open `Type::Param` / `CtValue::Param` / `Deferred`).
        let all_concrete = values.iter().all(|v| match v {
            CtValue::Type(t) => {
                !matches!(
                    self.s.types.get(*t),
                    Type::Param { .. } | Type::Deferred | Type::Error
                ) && !self.s.types.has_param(*t)
            }
            CtValue::Param { .. } => false,
            _ => true,
        });
        if all_concrete
            && params
                .iter()
                .any(|p| p.bound.is_some() || p.where_.is_some())
        {
            let decl_file = self.s.entities.get(entity).file;
            let decl_env = Env::new(decl_file);
            for (p, v) in params.iter().zip(&values) {
                let Some(pred) = p.bound else { continue };
                let CtValue::Type(arg_ty) = *v else {
                    let what = format!(
                        "a type satisfying `{}`",
                        self.text(self.s.entities.get(pred).name.unwrap_or(p.name))
                    );
                    return self.fail(env, n, Problem::BadArguments { what });
                };
                let ok = if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                    crate::types::traits::satisfies_trait(self, decl_file, pred, arg_ty)?
                } else {
                    matches!(
                        self.apply(&decl_env, n, pred, &[CtValue::Type(arg_ty)])?,
                        CtValue::Bool(true)
                    )
                };
                if !ok {
                    let pname = self
                        .s
                        .entities
                        .get(pred)
                        .name
                        .map(|id| self.text(id).to_string())
                        .unwrap_or_else(|| "bound".to_string());
                    let what = format!(
                        "`{}` does not satisfy `{pname}`",
                        crate::types::display::name(self.s, arg_ty)
                    );
                    return self.fail(env, n, Problem::BadArguments { what });
                }
            }
            if params.iter().any(|p| p.where_.is_some()) {
                let mut inner = Env::new(decl_file);
                for (p, v) in params.iter().zip(&values) {
                    inner.bind(p.name, v.clone());
                }
                for p in params {
                    let Some(w) = p.where_ else { continue };
                    match self.fold_where(&inner, w) {
                        Ok(CtValue::Bool(true)) => {}
                        Ok(CtValue::Bool(false)) => {
                            let why = crate::types::why::why_false(self, env.file, &inner, w);
                            let of = format!("generic argument for `{}`", self.text(p.name));
                            return self.fail(env, n, Problem::WhereFalse { of, why });
                        }
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {}
                    }
                }
            }
        }
        let ty = self.s.types.intern(Type::Nominal {
            entity,
            args: values.into(),
        });
        if let (Some(caches), Some(key)) = (self.caches.as_deref_mut(), inst_key) {
            caches.nominal_inst.insert(key, ty);
        }
        Ok(CtValue::Type(ty))
    }
}
