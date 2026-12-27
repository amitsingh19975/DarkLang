//! Universal bidirectional type-placeholder (`_`) inference for local annotations and ascriptions.
//!
//! Any type expression inside a function body (`x: Option(_) = .some(42)`, `p: Pair(_, i64) = .{ first = true, second = 2 }`,
//! `a: FixedArray(i64, _) = [1, 2, 3]`, `kp: KeyPath(Point, _) = \.x`, `d: Dyn(_) = r.asDyn(Shape)`,
//! `d: CustomDyn(_) = r.asDyn(Shape)`, `e.(Option(_))`) may contain `_` (`Type::Deferred`) holes,
//! which are filled bidirectionally from the RHS expression before fitting.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, Problem, Val, Visit};
use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;

impl<'a> Checker<'a> {
    /// True if `ty` contains any inference placeholder `_` (`Type::Deferred`).
    /// O(1) fast-path false for all concrete closed types via `FLAG_IS_OPEN`.
    #[inline]
    pub(super) fn has_placeholder(&self, ty: TypeId) -> bool {
        if !self.is_open(ty) {
            return false;
        }
        self.has_placeholder_slow(ty)
    }

    fn has_placeholder_slow(&self, ty: TypeId) -> bool {
        let def = self.s.types.deferred();
        if ty == def {
            return true;
        }
        match self.s.types.get(ty) {
            Type::Deferred => true,
            Type::Nominal { args, .. } => args.iter().any(|a| match a {
                CtValue::Type(t) => self.has_placeholder(*t),
                _ => false,
            }),
            Type::Ptr { pointee } => self.has_placeholder(*pointee),
            Type::MemRef { elem, dims } => {
                self.has_placeholder(*elem)
                    || matches!(dims, Some(CtValue::Type(t)) if self.has_placeholder(*t))
            }
            Type::Array { elem, len } => {
                self.has_placeholder(*elem) || matches!(len, CtValue::Type(t) if self.has_placeholder(*t))
            }
            Type::Tuple { elems, .. } => elems.iter().any(|&e| self.has_placeholder(e)),
            Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
                params.iter().any(|&p| self.has_placeholder(p)) || self.has_placeholder(*result)
            }
            _ => false,
        }
    }

    /// Structurally fills `_` (`Type::Deferred`) placeholders in `pattern` using concrete `actual`.
    /// Returns `None` if their non-placeholder structure differs.
    fn fill_placeholders(&self, pattern: TypeId, actual: TypeId) -> Option<TypeId> {
        let def = self.s.types.deferred();
        if pattern == def {
            return Some(actual);
        }
        if !self.has_placeholder(pattern) {
            return (pattern == actual).then_some(pattern);
        }
        let types = &self.s.types;
        match (types.get(pattern).clone(), types.get(actual).clone()) {
            (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: aa })
                if a == b && pa.len() == aa.len() =>
            {
                let mut out = Vec::with_capacity(pa.len());
                for (p, act) in pa.iter().zip(aa.iter()) {
                    match (p, act) {
                        (CtValue::Type(pt), _) if *pt == def => out.push(act.clone()),
                        (CtValue::Type(pt), CtValue::Type(at)) => {
                            out.push(CtValue::Type(self.fill_placeholders(*pt, *at)?));
                        }
                        _ if p == act => out.push(act.clone()),
                        _ => return None,
                    }
                }
                Some(types.intern(Type::Nominal { entity: a, args: out.into_boxed_slice() }))
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: a }) => {
                let filled = self.fill_placeholders(p, a)?;
                Some(types.intern(Type::Ptr { pointee: filled }))
            }
            (Type::MemRef { elem: p, dims: dp }, Type::MemRef { elem: a, dims: da }) => {
                let filled = self.fill_placeholders(p, a)?;
                let dims = match (&dp, &da) {
                    (None, None) => None,
                    (Some(CtValue::Type(pt)), Some(_)) if *pt == def => da,
                    (Some(p), Some(act)) if p == act => da,
                    _ => return None,
                };
                Some(types.intern(Type::MemRef { elem: filled, dims }))
            }
            (Type::Array { elem: pe, len: pl }, Type::Array { elem: ae, len: al }) => {
                let elem = self.fill_placeholders(pe, ae)?;
                let len = match (&pl, &al) {
                    (CtValue::Type(pt), _) if *pt == def => al,
                    _ if pl == al => al,
                    _ => return None,
                };
                Some(types.intern(Type::Array { elem, len }))
            }
            (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: ae, names: an })
                if pe.len() == ae.len() && pn == an =>
            {
                let mut out = Vec::with_capacity(pe.len());
                for (&p, &a) in pe.iter().zip(ae.iter()) {
                    out.push(self.fill_placeholders(p, a)?);
                }
                Some(types.intern(Type::Tuple { elems: out.into_boxed_slice(), names: pn }))
            }
            (Type::Fn { params: pp, result: pr, modes: pm, thin: pt, contextless: pc, once: po }, Type::Fn { params: ap, result: ar, modes: am, thin: at, once: ao, .. })
                if pm == am && (pt == at || (po && !ao)) && (po || !ao) && pp.len() == ap.len() =>
            {
                let mut out = Vec::with_capacity(pp.len());
                for (&p, &a) in pp.iter().zip(ap.iter()) {
                    out.push(self.fill_placeholders(p, a)?);
                }
                let result = self.fill_placeholders(pr, ar)?;
                Some(types.intern(Type::Fn { params: out.into_boxed_slice(), result, modes: pm, thin: pt, contextless: pc, once: po }))
            }
            (Type::Fn { params: pp, result: pr, modes: pm, thin: false, contextless: false, once: po }, Type::SomeFn { params: ap, result: ar, modes: am, .. })
                if pm == am && pp.len() == ap.len() =>
            {
                let mut out = Vec::with_capacity(pp.len());
                for (&p, &a) in pp.iter().zip(ap.iter()) {
                    out.push(self.fill_placeholders(p, a)?);
                }
                let result = self.fill_placeholders(pr, ar)?;
                Some(types.intern(Type::Fn { params: out.into_boxed_slice(), result, modes: pm, thin: false, contextless: false, once: po }))
            }
            _ => None,
        }
    }

    /// Resolves any `_` placeholders in `expected` bidirectionally against `v` at `value_node`,
    /// fits `value_node` to the resolved concrete type, and returns that concrete type.
    pub(super) fn resolve_expected(&mut self, value_node: NodeId, v: Val, expected: TypeId) -> Result<TypeId, Visit> {
        if !self.has_placeholder(expected) {
            self.fit(value_node, v, expected)?;
            return Ok(expected);
        }
        let def = self.s.types.deferred();
        if expected == def {
            return self.settle(value_node, v);
        }
        match v {
            Val::Typed(actual) => {
                if let Some(resolved) = self.fill_placeholders(expected, actual)
                    && !self.has_placeholder(resolved)
                {
                    self.fit(value_node, v, resolved)?;
                    return Ok(resolved);
                }
                if let Err(v) = self.emit_mismatch(value_node, expected, Some(actual), None, None) {
                    return Err(v);
                }
                Err(Visit::Error)
            }
            Val::Variant(call) => self.resolve_variant_expected(value_node, call, expected),
            Val::Struct(lit) => self.resolve_struct_expected(value_node, lit, expected),
            Val::Tuple(tuple) => self.resolve_tuple_expected(value_node, tuple, expected),
            Val::Array(array) => self.resolve_array_expected(value_node, array, expected),
            Val::Dict(dict) => self.resolve_dict_expected(value_node, dict, expected),
            Val::DynCast(cast) => self.resolve_dyn_cast_expected(value_node, cast, expected),
            Val::KeyPath(kp) => self.resolve_keypath_expected(value_node, kp, expected),
            Val::Branch(br) => self.resolve_branch_expected(value_node, br, expected),
            Val::DeferredCall(call) => {
                // `b: Box(_) = wrap(42)` or `p: Pair(_, i64) = makePair(1, 2)`:
                // settle the deferred call, then fill `_` placeholders in `expected` from the settled type.
                let actual = self.settle_deferred_call(value_node, call)?;
                if let Some(resolved) = self.fill_placeholders(expected, actual)
                    && !self.has_placeholder(resolved)
                {
                    return Ok(resolved);
                }
                if let Err(v) = self.emit_mismatch(value_node, expected, Some(actual), None, None) {
                    return Err(v);
                }
                Err(Visit::Error)
            }
            _ => {
                let exp_name = self.ty_name(expected);
                self.problem(value_node, Problem::NeedsType(exp_name))
            }
        }
    }

    /// `o: Option(_) = .some(42)` or `r: Result(_, str) = .ok(10)`.
    fn resolve_variant_expected(&mut self, value_node: NodeId, call: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let Type::Nominal { entity, args } = self.s.types.get(expected).clone() else {
            self.emit_mismatch(value_node, expected, None, Some("a variant".into()), None)?;
            return Err(Visit::Error);
        };
        let Header::Enum(h) = self.header(entity)? else {
            self.emit_mismatch(value_node, expected, None, Some("a variant".into()), None)?;
            return Err(Visit::Error);
        };
        let callee = self.tree.child(call, 0);
        let Some(name) = self.implicit_name(callee) else { return Err(Visit::Error) };
        let Some(var) = h.variants.iter().find(|v| v.name == name) else {
            let (name, suggestion) = self.no_variant(entity, name);
            let ty = self.ty_name(expected);
            return self.problem(callee, Problem::NoVariant { name, ty, suggestion });
        };
        let given: SmallVec<[NodeId; 4]> = self.tree.nodes(call).skip(1).collect();
        let mut vals = SmallVec::<[Val; 4]>::new();
        for &a in &given {
            vals.push(self.value(a)?);
        }
        let mut binds: SmallVec<[Option<CtValue>; 4]> = args
            .iter()
            .map(|a| match a {
                CtValue::Type(t) if self.has_placeholder(*t) => None,
                other => Some(other.clone()),
            })
            .collect();
        for ((&a, &val), &p_ty) in given.iter().zip(&vals).zip(&var.payload) {
            let partial = crate::types::subst::subst(self.s, p_ty, entity, &args);
            if self.has_placeholder(partial) || crate::types::subst::holds_param_of(self.s, partial, entity) {
                // Convert remaining `Param(entity, _)` into `Deferred` so nested partial hints work recursively!
                let hint = self.params_to_deferred(partial, entity);
                let resolved_arg = self.resolve_expected(a, val, hint)?;
                crate::types::subst::unify(self.s, p_ty, resolved_arg, entity, &mut binds);
            }
        }
        let Some(resolved_args) = binds.into_iter().collect::<Option<Box<[CtValue]>>>() else {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        };
        let resolved = self.s.types.intern(Type::Nominal { entity, args: resolved_args });
        self.fit(value_node, Val::Variant(call), resolved)?;
        Ok(resolved)
    }

    /// Infers any `_` placeholder arguments in `expected` from struct literal field initializers `inits`.
    pub(super) fn infer_struct_inits(
        &mut self,
        value_node: NodeId,
        expected: TypeId,
        inits: &[NodeId],
    ) -> Result<TypeId, Visit> {
        let Some((entity, h, args)) = self.record_of(expected)? else {
            self.emit_mismatch(value_node, expected, None, Some("a struct literal".into()), None)?;
            return Err(Visit::Error);
        };
        let args = args.to_vec();
        let mut binds: SmallVec<[Option<CtValue>; 4]> = args
            .iter()
            .map(|a| match a {
                CtValue::Type(t) if self.has_placeholder(*t) => None,
                other => Some(other.clone()),
            })
            .collect();
        let t = self.tree;
        for &init in inits {
            if t.kind(init) == K::StructBase {
                let bnode = t.child(init, 0);
                if let Val::Typed(bty) = self.value(bnode)?
                    && let Some(filled) = self.fill_placeholders(expected, bty)
                    && let Type::Nominal { args: fa, .. } = self.s.types.get(filled)
                {
                    for (slot, val) in binds.iter_mut().zip(fa.iter()) {
                        if slot.is_none() {
                            *slot = Some(val.clone());
                        }
                    }
                }
                continue;
            }
            let name_node = t.child(init, 0);
            let Some(at) = t.token(name_node) else { continue };
            let fname: IdentifierId = self.tokens.get_identifier(at);
            let fval_node = t.child(init, 1);
            let fval_node = if t.kind(fval_node) == K::None { name_node } else { fval_node };
            let fval = self.value(fval_node)?;
            if let Some(f) = h.fields.iter().find(|f| f.name == fname) {
                let partial = crate::types::subst::subst(self.s, f.ty, entity, &args);
                if self.has_placeholder(partial) || crate::types::subst::holds_param_of(self.s, partial, entity) {
                    let hint = self.params_to_deferred(partial, entity);
                    let resolved_field = self.resolve_expected(fval_node, fval, hint)?;
                    crate::types::subst::unify(self.s, f.ty, resolved_field, entity, &mut binds);
                }
            }
        }
        let Some(resolved_args) = binds.into_iter().collect::<Option<Box<[CtValue]>>>() else {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        };
        Ok(self.s.types.intern(Type::Nominal { entity, args: resolved_args }))
    }

    /// `p: Pair(_, i64) = .{ first = true, second = 42 }`.
    fn resolve_struct_expected(&mut self, value_node: NodeId, lit: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(lit).collect();
        let resolved = self.infer_struct_inits(value_node, expected, &inits)?;
        self.fit(value_node, Val::Struct(lit), resolved)?;
        Ok(resolved)
    }

    /// `t: (_, i64) = (true, 42)`.
    fn resolve_tuple_expected(&mut self, value_node: NodeId, tuple: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let Type::Tuple { elems: exp_elems, names } = self.s.types.get(expected).clone() else {
            self.emit_mismatch(value_node, expected, None, Some("a tuple".into()), None)?;
            return Err(Visit::Error);
        };
        let items: SmallVec<[NodeId; 4]> = self.tree.nodes(tuple).collect();
        if items.len() != exp_elems.len() {
            let found = format!("a tuple of {} element(s)", items.len());
            self.emit_mismatch(value_node, expected, None, Some(found), None)?;
            return Err(Visit::Error);
        }
        let mut resolved_elems = Vec::with_capacity(items.len());
        for (&item, &exp_e) in items.iter().zip(exp_elems.iter()) {
            let elem_node = if self.tree.kind(item) == K::NamedArg { self.tree.child(item, 1) } else { item };
            let val = self.value(elem_node)?;
            resolved_elems.push(self.resolve_expected(elem_node, val, exp_e)?);
        }
        let resolved = self.s.types.intern(Type::Tuple { elems: resolved_elems.into_boxed_slice(), names });
        self.side.set(tuple, NodeState::Done, Some(resolved));
        Ok(resolved)
    }

    /// `a: FixedArray(_, 3) = [1, 2, 3]`, `a: FixedArray(i64, _) = [1, 2, 3]`, `a: FixedArray(_, _) = [1, 2, 3]`.
    fn resolve_array_expected(&mut self, value_node: NodeId, array: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let def = self.s.types.deferred();
        let elems: SmallVec<[NodeId; 8]> = self.tree.nodes(array).collect();
        let mut vals = SmallVec::<[Val; 8]>::new();
        for &e in &elems {
            vals.push(self.value(e)?);
        }
        match self.s.types.get(expected).clone() {
            Type::Nominal { entity, args }
                if Some(entity) == self.s.well_known.fixed_array && args.len() == 2 =>
            {
                let elem_exp = match args[0] {
                    CtValue::Type(t) => t,
                    _ => def,
                };
                let len_val = match &args[1] {
                    CtValue::Type(t) if *t == def => CtValue::Int(elems.len() as i128),
                    other => other.clone(),
                };
                let elem_ty = if self.has_placeholder(elem_exp) {
                    if elems.is_empty() {
                        let exp_name = self.ty_name(expected);
                        return self.problem(value_node, Problem::NeedsType(exp_name));
                    }
                    self.resolve_expected(elems[0], vals[0], elem_exp)?
                } else {
                    elem_exp
                };
                let resolved = self.s.types.intern(Type::Nominal {
                    entity,
                    args: Box::new([CtValue::Type(elem_ty), len_val]),
                });
                self.fit(value_node, Val::Array(array), resolved)?;
                Ok(resolved)
            }
            Type::Array { elem: elem_exp, len: len_exp } => {
                let len_val = match &len_exp {
                    CtValue::Type(t) if *t == def => CtValue::Int(elems.len() as i128),
                    other => other.clone(),
                };
                let elem_ty = if self.has_placeholder(elem_exp) {
                    if elems.is_empty() {
                        let exp_name = self.ty_name(expected);
                        return self.problem(value_node, Problem::NeedsType(exp_name));
                    }
                    self.resolve_expected(elems[0], vals[0], elem_exp)?
                } else {
                    elem_exp
                };
                let resolved = self.s.types.intern(Type::Array { elem: elem_ty, len: len_val });
                self.fit(value_node, Val::Array(array), resolved)?;
                Ok(resolved)
            }
            Type::Nominal { entity, args }
                if (Some(entity) == self.s.well_known.slice || Some(entity) == self.s.vec_entity())
                    && args.len() == 1 =>
            {
                let elem_exp = match args[0] {
                    CtValue::Type(t) => t,
                    _ => def,
                };
                let elem_ty = if self.has_placeholder(elem_exp) {
                    if elems.is_empty() {
                        let exp_name = self.ty_name(expected);
                        return self.problem(value_node, Problem::NeedsType(exp_name));
                    }
                    self.resolve_expected(elems[0], vals[0], elem_exp)?
                } else {
                    elem_exp
                };
                let resolved = self.s.types.intern(Type::Nominal {
                    entity,
                    args: Box::new([CtValue::Type(elem_ty)]),
                });
                self.fit(value_node, Val::Array(array), resolved)?;
                Ok(resolved)
            }
            _ => {
                self.emit_mismatch(
                    value_node,
                    expected,
                    None,
                    Some(format!("an array literal of {} element(s)", elems.len())),
                    None,
                )?;
                Err(Visit::Error)
            }
        }
    }

    /// `m: [_: _] = ["a": 1]` or `m: Dict(str, _) = ["a": 1]`.
    fn resolve_dict_expected(&mut self, value_node: NodeId, dict: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let def = self.s.types.deferred();
        let entries: SmallVec<[NodeId; 8]> = self.tree.nodes(dict).collect();
        match self.s.types.get(expected).clone() {
            Type::Nominal { entity, args }
                if Some(entity) == self.s.dict_entity() && args.len() == 2 =>
            {
                let key_exp = match args[0] {
                    CtValue::Type(t) => t,
                    _ => def,
                };
                let val_exp = match args[1] {
                    CtValue::Type(t) => t,
                    _ => def,
                };
                let key_ty = if self.has_placeholder(key_exp) {
                    let Some(&e0) = entries.first() else {
                        let exp_name = self.ty_name(expected);
                        return self.problem(value_node, Problem::NeedsType(exp_name));
                    };
                    let k0 = self.tree.child(e0, 0);
                    let kv = self.value(k0)?;
                    self.resolve_expected(k0, kv, key_exp)?
                } else {
                    key_exp
                };
                let val_ty = if self.has_placeholder(val_exp) {
                    let Some(&e0) = entries.first() else {
                        let exp_name = self.ty_name(expected);
                        return self.problem(value_node, Problem::NeedsType(exp_name));
                    };
                    let v0 = self.tree.child(e0, 1);
                    let vv = self.value(v0)?;
                    self.resolve_expected(v0, vv, val_exp)?
                } else {
                    val_exp
                };
                let resolved = self.s.types.intern(Type::Nominal {
                    entity,
                    args: Box::new([CtValue::Type(key_ty), CtValue::Type(val_ty)]),
                });
                self.fit(value_node, Val::Dict(dict), resolved)?;
                Ok(resolved)
            }
            _ => {
                self.emit_mismatch(value_node, expected, None, Some("a dictionary literal".into()), None)?;
                Err(Visit::Error)
            }
        }
    }

    /// `d: Dyn(_) = r.asDyn(Shape)` or `d: CustomDyn(_) = r.asDyn(Shape)`.
    fn resolve_dyn_cast_expected(&mut self, value_node: NodeId, cast: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let def = self.s.types.deferred();
        let Type::Nominal { entity, args } = self.s.types.get(expected).clone() else {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        };
        let Some(tr_arg) = self.tree.nodes(cast).nth(1) else {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        };
        let tr_ty = self.fold_type(tr_arg)?;
        let mut out = Vec::with_capacity(args.len());
        let mut filled = false;
        for a in args.iter() {
            if !filled && matches!(a, CtValue::Type(t) if *t == def) {
                out.push(CtValue::Type(tr_ty));
                filled = true;
            } else {
                out.push(a.clone());
            }
        }
        let resolved = self.s.types.intern(Type::Nominal { entity, args: out.into_boxed_slice() });
        if self.has_placeholder(resolved) {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        }
        self.fit(value_node, Val::DynCast(cast), resolved)?;
        Ok(resolved)
    }

    /// `kp: KeyPath(Point, _) = \.x` or `kp: KeyPath(_, i32) = \Point.x`.
    fn resolve_keypath_expected(&mut self, value_node: NodeId, kp: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let def = self.s.types.deferred();
        let hint = match self.s.types.get(expected) {
            Type::Nominal { args, .. } => match args.first() {
                Some(CtValue::Type(r)) if !self.has_placeholder(*r) => Some(*r),
                _ => None,
            },
            Type::Fn { params, .. } => params.first().copied().filter(|&r| !self.has_placeholder(r)),
            _ => None,
        };
        let (kp_ty, ct) = self.resolve_keypath(kp, hint)?;
        // If `expected` was `fn(_, _) -> _`, keep the resolved `Type::Fn` coercion; otherwise unify `expected` against `kp_ty`.
        let resolved = if matches!(self.s.types.get(expected), Type::Fn { .. }) {
            let (root, val) = match &ct {
                crate::comptime::value::CtKeyPath::Field { root, value, .. } => (*root, *value),
                _ => {
                    let exp_name = self.ty_name(expected);
                    let found = self.ty_name(kp_ty);
                    return self.problem(value_node, Problem::Mismatch { expected: exp_name, found });
                }
            };
            let fn_ty = self.s.types.intern(Type::Fn { params: Box::new([root]), result: val, modes: Default::default(), thin: false, contextless: false, once: false });
            match self.fill_placeholders(expected, fn_ty) {
                Some(r) if !self.has_placeholder(r) => r,
                _ => {
                    let exp_name = self.ty_name(expected);
                    let found = self.ty_name(fn_ty);
                    return self.problem(value_node, Problem::Mismatch { expected: exp_name, found });
                }
            }
        } else {
            let Some(r) = self.fill_placeholders(expected, kp_ty) else {
                let exp_name = self.ty_name(expected);
                let found = self.ty_name(kp_ty);
                return self.problem(value_node, Problem::Mismatch { expected: exp_name, found });
            };
            if r == def || self.has_placeholder(r) {
                let exp_name = self.ty_name(expected);
                return self.problem(value_node, Problem::NeedsType(exp_name));
            }
            r
        };
        self.side.set_keypath(kp, ct);
        self.side.set(kp, NodeState::Done, Some(resolved));
        Ok(resolved)
    }

    /// `o: Option(_) = if c { .some(42) } else { .none }`, `d: CustomDyn(_) = if c { r.asDyn(Shape) } else { sq.asDyn(Shape) }`.
    fn resolve_branch_expected(&mut self, value_node: NodeId, br: NodeId, expected: TypeId) -> Result<TypeId, Visit> {
        let never = self.never();
        let bodies = self.branch_bodies(br);
        let mut live: SmallVec<[(NodeId, Val); 4]> = SmallVec::new();
        for b in bodies {
            let Some(v) = self.branch_value(b)? else {
                let exp_name = self.ty_name(expected);
                return self.problem(b, Problem::Mismatch { expected: exp_name, found: "()".into() });
            };
            if matches!(v, Val::Typed(t) if t == never) {
                continue;
            }
            let tail = if self.tree.kind(b) == K::Block { self.tree.nodes(b).last().unwrap_or(b) } else { b };
            live.push((tail, v));
        }
        // Pick the first live branch that can resolve the `_` placeholders (skipping bare `.none`-style `Val::Member`).
        let mut resolved: Option<TypeId> = None;
        for &(tail, v) in &live {
            if matches!(v, Val::Member(_)) {
                continue;
            }
            resolved = Some(self.resolve_expected(tail, v, expected)?);
            break;
        }
        let Some(ty) = resolved else {
            let exp_name = self.ty_name(expected);
            return self.problem(value_node, Problem::NeedsType(exp_name));
        };
        self.fit_branch(value_node, br, ty)?;
        Ok(ty)
    }

    /// Replaces any remaining `Type::Param { owner, .. }` in `ty` with `Type::Deferred` (`_`) for recursive inference.
    fn params_to_deferred(&self, ty: TypeId, owner: crate::ids::EntityId) -> TypeId {
        if !crate::types::subst::holds_param_of(self.s, ty, owner) {
            return ty;
        }
        let def = self.s.types.deferred();
        let types = &self.s.types;
        match types.get(ty).clone() {
            Type::Param { owner: o, .. } if o == owner => def,
            Type::Nominal { entity, args } => {
                let out: Box<[CtValue]> = args
                    .iter()
                    .map(|a| match a {
                        CtValue::Type(t) => CtValue::Type(self.params_to_deferred(*t, owner)),
                        CtValue::Param { owner: o, .. } if *o == owner => CtValue::Type(def),
                        other => other.clone(),
                    })
                    .collect();
                types.intern(Type::Nominal { entity, args: out })
            }
            Type::Ptr { pointee } => {
                let p = self.params_to_deferred(pointee, owner);
                types.intern(Type::Ptr { pointee: p })
            }
            Type::MemRef { elem, dims } => {
                let e = self.params_to_deferred(elem, owner);
                let d = dims.map(|v| match v {
                    CtValue::Param { owner: o, .. } if o == owner => CtValue::Type(def),
                    other => other,
                });
                types.intern(Type::MemRef { elem: e, dims: d })
            }
            Type::Array { elem, len } => {
                let e = self.params_to_deferred(elem, owner);
                let l = match len {
                    CtValue::Param { owner: o, .. } if o == owner => CtValue::Type(def),
                    other => other,
                };
                types.intern(Type::Array { elem: e, len: l })
            }
            Type::Tuple { elems, names } => {
                let out: Box<[TypeId]> = elems.iter().map(|&e| self.params_to_deferred(e, owner)).collect();
                types.intern(Type::Tuple { elems: out, names })
            }
            Type::Fn { params, result, modes, thin, contextless, once } => {
                let out: Box<[TypeId]> = params.iter().map(|&p| self.params_to_deferred(p, owner)).collect();
                let r = self.params_to_deferred(result, owner);
                types.intern(Type::Fn { params: out, result: r, modes, thin, contextless, once })
            }
            Type::SomeFn { owner: sf_owner, args, closure, quote_id, params, result, modes } => {
                let out: Box<[TypeId]> = params.iter().map(|&p| self.params_to_deferred(p, owner)).collect();
                let r = self.params_to_deferred(result, owner);
                types.intern(Type::SomeFn { owner: sf_owner, args, closure, quote_id, params: out, result: r, modes })
            }
            _ => ty,
        }
    }
}
