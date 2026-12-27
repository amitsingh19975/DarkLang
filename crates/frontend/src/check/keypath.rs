//! Key paths (`\Root.member`, `\.member`, section 47): resolution, visibility checks, indexing (`x[kp]`),
//! and `KeyPath(R, V)` -> `fn(R) -> V` coercion.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, Problem, Val, Visit};
use crate::comptime::fold::{Env, Folder, Problem as FoldProblem, Stop};
use crate::comptime::value::{CtKeyPath, CtValue, KeyPathStep};
use crate::ids::{EntityId, TypeId};
use crate::names::scope::{Lookup, Offered, offered, suggest};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, ParamKind, RecordHeader};
use crate::types::layout::{KeyPathOffsetErr, Sizer};
use crate::types::traits::{ReqKind, is_trait};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

enum RawStep {
    Name(IdentifierId, NodeId),
    Index(u32, NodeId),
}

impl<'a> Checker<'a> {
    /// Extracts `(Root, Value)` if `ty` is `KeyPath(Root, Value)`.
    pub(super) fn keypath_parts(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        let kp = self.s.well_known.key_path?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == kp => match &args[..] {
                [CtValue::Type(r), CtValue::Type(v)] => Some((*r, *v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Extracts `Root` if `ty` is `FieldPath(Root)`.
    pub(super) fn field_path_parts(&self, ty: TypeId) -> Option<TypeId> {
        let fp = self.s.well_known.field_path?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == fp => match &args[..] {
                [CtValue::Type(r)] => Some(*r),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `kp_ty` (`KeyPath(Root, Value)`) coerces to `expected` (`FieldPath(Root)`).
    pub(super) fn keypath_coerces_to_field_path(&self, kp_ty: TypeId, expected: TypeId) -> bool {
        let Some((root, _)) = self.keypath_parts(kp_ty) else { return false };
        let Some(exp_root) = self.field_path_parts(expected) else { return false };
        root == exp_root || exp_root == self.s.types.deferred()
    }

    /// Extracts `(Root, Sig)` if `ty` is `MemberPath(Root, Sig)`.
    pub(super) fn member_path_parts(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        let mp = self.s.well_known.member_path?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == mp => match &args[..] {
                [CtValue::Type(r), CtValue::Type(s)] => Some((*r, *s)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Extracts `(Root, Payload)` if `ty` is `CasePath(Root, Payload)`.
    pub(super) fn case_path_parts(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        let cp = self.s.well_known.case_path?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == cp => match &args[..] {
                [CtValue::Type(r), CtValue::Type(p)] => Some((*r, *p)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `kp_ty` (`KeyPath(Root, Value)`) coerces to `expected` (`fn(Root) -> Value`).
    pub(super) fn keypath_coerces_to_fn(&self, kp_ty: TypeId, expected: TypeId) -> bool {
        let Some((root, value)) = self.keypath_parts(kp_ty) else { return false };
        match self.s.types.get(expected) {
            Type::Fn { params, result, thin: false, contextless: false, .. } if params.len() == 1 => {
                (params[0] == root || params[0] == self.s.types.deferred())
                    && (*result == value || *result == self.s.types.deferred())
            }
            _ => false,
        }
    }

    /// A key path written where a function of its root is wanted is that function: the node takes the function's type,
    /// which is what desugaring builds the closure from.
    pub(super) fn keypath_as_fn(&mut self, n: NodeId, kp_ty: TypeId) {
        let Some((root, result)) = self.keypath_parts(kp_ty) else { return };
        if self.tree.kind(n) != K::KeyPath {
            return;
        }
        let params = Box::new([root]);
        let ty = self.s.types.intern(Type::Fn { params, result, modes: Default::default(), thin: false, contextless: false, once: false });
        self.side.set(n, NodeState::Done, Some(ty));
    }

    /// Whether a soft root-inferred key path (`\.name`) can fit `expected`.
    pub(super) fn keypath_fits(&self, _n: NodeId, expected: TypeId) -> bool {
        if expected == self.s.types.deferred() || expected == self.s.types.error() {
            return true;
        }
        self.keypath_parts(expected).is_some()
            || self.field_path_parts(expected).is_some()
            || self.member_path_parts(expected).is_some()
            || self.case_path_parts(expected).is_some()
            || matches!(self.s.types.get(expected), Type::Fn { params, .. } if params.len() == 1)
    }

    fn make_keypath_ty(&mut self, at: NodeId, root: TypeId, value: TypeId) -> Result<TypeId, Visit> {
        let Some(e) = self.s.well_known.key_path else {
            return self.problem(at, Problem::NoDefault("KeyPath"));
        };
        Ok(self.s.types.intern(Type::Nominal {
            entity: e,
            args: Box::new([CtValue::Type(root), CtValue::Type(value)]),
        }))
    }

    fn make_member_path_ty(&mut self, at: NodeId, root: TypeId, sig: TypeId) -> Result<TypeId, Visit> {
        let Some(e) = self.s.well_known.member_path else {
            return self.problem(at, Problem::NoDefault("MemberPath"));
        };
        Ok(self.s.types.intern(Type::Nominal {
            entity: e,
            args: Box::new([CtValue::Type(root), CtValue::Type(sig)]),
        }))
    }

    fn make_case_path_ty(&mut self, at: NodeId, root: TypeId, payload: TypeId) -> Result<TypeId, Visit> {
        let Some(e) = self.s.well_known.case_path else {
            return self.problem(at, Problem::NoDefault("CasePath"));
        };
        Ok(self.s.types.intern(Type::Nominal {
            entity: e,
            args: Box::new([CtValue::Type(root), CtValue::Type(payload)]),
        }))
    }

    /// True if `K::KeyPath` node `n` has an inferred root: either `\.member` (`K::None`), or
    /// `\Self` / `\Self.member` when `Self` is not bound in the current lexical scope.
    fn is_inferred_keypath_root(&self, n: NodeId) -> bool {
        let first = self.tree.child(n, 0);
        if self.tree.kind(first) == K::None {
            return true;
        }
        if self.tree.kind(first) == K::Name
            && let Some(at) = self.tree.token(first)
            && self.tokens.get_identifier(at) == self.s.common.self_type
        {
            return self.env().get(self.s.common.self_type).is_none();
        }
        false
    }

    /// Visits a `K::KeyPath` node: inferred-root (`\.name`, `\Self`, `\Self.name`) stays soft until
    /// its parent supplies `Root`; explicit-root (`\Point.x`) resolves immediately.
    pub(super) fn keypath_visit(&mut self, n: NodeId) -> Visit {
        if self.is_inferred_keypath_root(n) {
            return Visit::Soft;
        }
        match self.resolve_keypath(n, None) {
            Ok((ty, ct)) => {
                // Reject runtime byte-offset KeyPath into `@repr(packed)` unless used directly in `x[\Packed.f]`.
                if let CtKeyPath::Field { root, ref steps, .. } = ct
                    && !steps.is_empty()
                    && !self.is_direct_index_keypath(n)
                    && let Err(v) = self.check_keypath_not_packed(n, root, steps)
                {
                    return v;
                }
                self.side.set_keypath(n, ct);
                Visit::Done(ty)
            }
            Err(v) => v,
        }
    }

    /// True if `n` is directly the keypath argument of `base[n]` (where static field access avoids byte offsets).
    fn is_direct_index_keypath(&mut self, n: NodeId) -> bool {
        self.parent(n).is_some_and(|p| self.tree.kind(p) == K::Index && self.tree.child(p, 1) == n)
    }

    /// Fits a soft root-inferred key path (`\.name`) against `expected`.
    pub(super) fn fit_keypath(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        let err_ty = self.s.types.error();
        if expected == err_ty {
            self.side.set(n, NodeState::Done, Some(err_ty));
            return Ok(());
        }
        if expected == self.s.types.deferred() || matches!(self.s.types.get(expected), Type::Param { .. } | Type::Dependent { .. }) {
            self.side.set(n, NodeState::Done, Some(expected));
            return Ok(());
        }
        let inferred_root = if let Some((r, _)) = self.keypath_parts(expected) {
            r
        } else if let Some(r) = self.field_path_parts(expected) {
            r
        } else if let Some((r, _)) = self.member_path_parts(expected) {
            r
        } else if let Some((r, _)) = self.case_path_parts(expected) {
            r
        } else if let Type::Fn { params, .. } = self.s.types.get(expected)
            && params.len() == 1
        {
            params[0]
        } else {
            let expected = self.ty_name(expected);
            return self.problem(at, Problem::Mismatch { expected, found: "a key path".into() });
        };

        let (kp_ty, ct) = self.resolve_keypath(n, Some(inferred_root))?;
        if let CtKeyPath::Field { root, ref steps, .. } = ct
            && !steps.is_empty()
            && !self.is_direct_index_keypath(n)
        {
            self.check_keypath_not_packed(n, root, steps)?;
        }
        self.side.set_keypath(n, ct);
        if self.keypath_coerces_to_field_path(kp_ty, expected) {
            self.side.set(n, NodeState::Done, Some(expected));
            return Ok(());
        }
        self.side.set(n, NodeState::Done, Some(kp_ty));

        if self.keypath_coerces_to_fn(kp_ty, expected) {
            self.keypath_as_fn(n, kp_ty);
            return Ok(());
        }
        if kp_ty == expected {
            Ok(())
        } else {
            let (expected, found) = (self.ty_name(expected), self.ty_name(kp_ty));
            self.problem(at, Problem::Mismatch { expected, found })
        }
    }

    /// Handles `base[kp]` indexing when `idx_node` is a `KeyPath(Root, Value)` or soft `\.field`.
    pub(super) fn index_keypath(&mut self, n: NodeId, base_ty: TypeId, idx_node: NodeId) -> Result<Option<TypeId>, Visit> {
        let val = self.value(idx_node)?;
        match val {
            Val::KeyPath(kp_node) => {
                let (kp_ty, ct) = self.resolve_keypath(kp_node, Some(base_ty))?;
                let CtKeyPath::Field { value, .. } = ct else {
                    let expected = format!("KeyPath({}, _)", self.ty_name(base_ty));
                    let found = self.ty_name(kp_ty);
                    return self.problem(kp_node, Problem::Mismatch { expected, found });
                };
                self.side.set_keypath(kp_node, ct);
                self.side.set(kp_node, NodeState::Done, Some(kp_ty));
                Ok(Some(value))
            }
            Val::Typed(idx_ty) => {
                let Some((root, value)) = self.keypath_parts(idx_ty) else {
                    return Ok(None);
                };
                if root != base_ty && root != self.s.types.error() && root != self.s.types.deferred() {
                    let expected = format!("KeyPath({}, _)", self.ty_name(base_ty));
                    let found = self.ty_name(idx_ty);
                    return self.problem(idx_node, Problem::Mismatch { expected, found });
                }
                let _ = n;
                Ok(Some(value))
            }
            _ => Ok(None),
        }
    }

    /// Resolves `K::KeyPath` node `n` (with optional `inferred_root` for `\.member` / `\Self`),
    /// checking visibility and returning `(KeyPath/MemberPath/CasePath TypeId, CtKeyPath)`.
    pub(super) fn resolve_keypath(&mut self, n: NodeId, inferred_root: Option<TypeId>) -> Result<(TypeId, CtKeyPath), Visit> {
        let children: SmallVec<[NodeId; 6]> = self.tree.nodes(n).collect();
        if children.is_empty() {
            return Err(Visit::Error);
        }
        let (root, step_nodes) = if self.is_inferred_keypath_root(n) {
            let Some(r) = inferred_root else {
                return self.problem(n, Problem::NeedsType(self.text(n)));
            };
            (r, &children[1..])
        } else {
            self.resolve_keypath_root(n, &children)?
        };
        if root == self.s.types.error() {
            return Err(Visit::Error);
        }
        // Bare `\Self` with no trailing steps is the identity key path `KeyPath(root, root)`.
        if step_nodes.is_empty() {
            let ty = self.make_keypath_ty(n, root, root)?;
            return Ok((ty, CtKeyPath::Field { root, value: root, steps: Box::new([]) }));
        }
        self.resolve_keypath_steps(n, root, step_nodes)
    }

    /// Resolves the root prefix of an explicit key path (`\Point.x`, `\core.syntax.Span.line`, `\Option(i32).some`,
    /// `\(i32, str).0`), returning `(root_type, remaining_step_nodes)`.
    fn resolve_keypath_root<'c>(&mut self, kp_node: NodeId, children: &'c [NodeId]) -> Result<(TypeId, &'c [NodeId]), Visit> {
        let first = children[0];
        // `\(i32, str).0` or `\Option(i32).some`
        if self.tree.kind(first) != K::Name {
            let root = self.fold_type(first)?;
            return Ok((root, &children[1..]));
        }
        let at = self.tree.token(first).expect("a name");
        let id = self.tokens.get_identifier(at);
        // Check `Self`, binders, or type in env first
        let env = self.env();
        if let Some(CtValue::Type(t)) = env.get(id) {
            return Ok((*t, &children[1..]));
        }
        // Look up in current module: might be a module alias (`\core.syntax.Span.line`) or a type (`\Point.x`)
        let mod_file = match self.lookup_module(id) {
            Lookup::Found(ids) if ids.len() == 1 => match self.s.entities.get(ids[0]).kind {
                EntityKind::Import(Import::Module(m)) => Some(m),
                _ => None,
            },
            Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
            _ => None,
        };
        let Some(mut cur_mod) = mod_file else {
            let root = self.fold_type(first)?;
            return Ok((root, &children[1..]));
        };
        // Walk module chain until we resolve a type
        let mut idx = 1usize;
        while idx < children.len() {
            let step = children[idx];
            match self.tree.kind(step) {
                K::Name => {
                    let s_at = self.tree.token(step).expect("step name");
                    let s_id = self.tokens.get_identifier(s_at);
                    match offered(&self.s.sources, &self.s.entities, cur_mod, s_id, self.walk.file) {
                        Offered::Wait(w) => return Err(Visit::Wait(self.declared_key(w))),
                        Offered::Found(ids) if ids.len() == 1 => {
                            let e = ids[0];
                            match self.s.entities.get(e).kind {
                                EntityKind::Import(Import::Module(next_m)) => {
                                    cur_mod = next_m;
                                    idx += 1;
                                    continue;
                                }
                                EntityKind::Struct | EntityKind::Union | EntityKind::Enum | EntityKind::Trait => {
                                    let ty = self.s.entities.nominal_type(e, &self.s.types);
                                    return Ok((ty, &children[idx + 1..]));
                                }
                                EntityKind::Constant => {
                                    let Header::Constant(CtValue::Type(ty)) = self.header(e)? else {
                                        return self.problem(step, Problem::Fold(FoldProblem::NotAType));
                                    };
                                    return Ok((*ty, &children[idx + 1..]));
                                }
                                _ => return self.problem(step, Problem::Fold(FoldProblem::NotAType)),
                            }
                        }
                        _ => {
                            let name = self.s.stores.identifiers().get(s_id).to_string();
                            return self.problem(step, Problem::Fold(FoldProblem::UnknownName { name, suggestion: None }));
                        }
                    }
                }
                K::Call => {
                    // e.g. `\core.option.Option(i32).some`
                    let callee = self.tree.child(step, 0);
                    let c_id = self.tokens.get_identifier(self.tree.token(callee).expect("callee name"));
                    let e = match offered(&self.s.sources, &self.s.entities, cur_mod, c_id, self.walk.file) {
                        Offered::Wait(w) => return Err(Visit::Wait(self.declared_key(w))),
                        Offered::Found(ids) if ids.len() == 1 => ids[0],
                        _ => {
                            let name = self.s.stores.identifiers().get(c_id).to_string();
                            return self.problem(callee, Problem::Fold(FoldProblem::UnknownName { name, suggestion: None }));
                        }
                    };
                    let arg_nodes: SmallVec<[NodeId; 4]> = self.tree.nodes(step).skip(1).collect();
                    let mut args = Vec::with_capacity(arg_nodes.len());
                    for &a in &arg_nodes {
                        let a_ty = self.fold_type(a)?;
                        args.push(CtValue::Type(a_ty));
                    }
                    let ty = self.s.types.intern(Type::Nominal { entity: e, args: args.into_boxed_slice() });
                    return Ok((ty, &children[idx + 1..]));
                }
                _ => return self.problem(kp_node, Problem::Fold(FoldProblem::NotAType)),
            }
        }
        self.problem(kp_node, Problem::Fold(FoldProblem::NotAType))
    }

    fn expand_steps(&mut self, step_nodes: &[NodeId]) -> Result<SmallVec<[RawStep; 4]>, Visit> {
        let mut out = SmallVec::new();
        for &sn in step_nodes {
            match self.tree.kind(sn) {
                K::Name => {
                    let at = self.tree.token(sn).expect("step token");
                    if self.tokens.get_kind(at) == Tok::IntLiteral {
                        let idx = self
                            .tokens
                            .value_store
                            .get_int(&self.tokens.get_int_literal(at))
                            .to_i128()
                            .and_then(|v| u32::try_from(v).ok());
                        match idx {
                            Some(i) => out.push(RawStep::Index(i, sn)),
                            None => return self.problem(sn, Problem::NotAValue(self.text(sn))),
                        }
                    } else {
                        out.push(RawStep::Name(self.tokens.get_identifier(at), sn));
                    }
                }
                K::Real => {
                    // `\.0.1` lexes `0.1` as a real literal; split into consecutive tuple index steps.
                    let text = self.text(sn);
                    for part in text.split('.') {
                        match part.parse::<u32>() {
                            Ok(i) => out.push(RawStep::Index(i, sn)),
                            Err(_) => return self.problem(sn, Problem::NotAValue(text)),
                        }
                    }
                }
                _ => return self.problem(sn, Problem::NotAValue(self.text(sn))),
            }
        }
        Ok(out)
    }

    fn resolve_keypath_steps(
        &mut self,
        kp_node: NodeId,
        root: TypeId,
        step_nodes: &[NodeId],
    ) -> Result<(TypeId, CtKeyPath), Visit> {
        let raw = self.expand_steps(step_nodes)?;
        if raw.is_empty() {
            return Err(Visit::Error);
        }

        // Identity key path: `\Point.self` or `\.self`
        if raw.len() == 1
            && let RawStep::Name(id, _) = raw[0]
            && id == self.s.common.self_
        {
            let ty = self.make_keypath_ty(kp_node, root, root)?;
            return Ok((ty, CtKeyPath::Field { root, value: root, steps: Box::new([]) }));
        }

        // Trait root: `\Writer.write` (MemberPath) or `\Named.name` (KeyPath)
        if let Type::Nominal { entity, .. } = *self.s.types.get(root)
            && is_trait(self.s.entities.get(entity).kind)
        {
            if raw.len() != 1 {
                let p = Problem::NoField { name: self.text(step_nodes[1]), ty: self.ty_name(root), suggestion: None };
                return self.problem(step_nodes[1], p.help("a trait key path names a single trait field or method"));
            }
            let RawStep::Name(name, step_node) = raw[0] else {
                let p = Problem::NoField { name: self.text(step_nodes[0]), ty: self.ty_name(root), suggestion: None };
                return self.problem(step_nodes[0], p);
            };
            let Header::Trait(th) = self.header(entity)? else {
                return Err(Visit::Error);
            };
            // Check trait field (`r.field`)
            if let Some(&(_, fty_node, owner)) = th.fields.iter().find(|&&(fn_, _, _)| fn_ == name) {
                let mut f_env = Env::new(self.s.entities.get(owner).file);
                f_env.bind(self.s.common.self_type, CtValue::Type(root));
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let fty = match folder.ty(&f_env, fty_node) {
                    Ok(t) => t,
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    Err(_) => self.s.types.deferred(),
                };
                let ty = self.make_keypath_ty(kp_node, root, fty)?;
                return Ok((ty, CtKeyPath::Field { root, value: fty, steps: Box::new([KeyPathStep::Field(name)]) }));
            }
            // Check trait method (`r.method` or `r.provide`)
            let has_method = th.required.iter().any(|r| r.name == name && r.kind == ReqKind::Method)
                || th.provided.contains(&name);
            if has_method {
                let sig = self.trait_method_sig(entity, name)?;
                let ty = self.make_member_path_ty(kp_node, root, sig)?;
                return Ok((ty, CtKeyPath::Member { root, sig, name, entity: None }));
            }
            let ids = self.s.stores.identifiers();
            let candidates = th
                .required
                .iter()
                .map(|r| ids.get(r.name))
                .chain(th.provided.iter().map(|&n| ids.get(n)))
                .chain(th.fields.iter().map(|&(n, _, _)| ids.get(n)));
            let suggestion = suggest(ids.get(name), candidates);
            let p = Problem::NoField { name: ids.get(name).to_string(), ty: self.ty_name(root), suggestion };
            return self.problem(step_node, p);
        }

        // Enum variant case path: `\Option(i32).some`, `\Color.red`, `\.ok`
        if raw.len() == 1
            && let RawStep::Name(name, step_node) = raw[0]
            && let Type::Nominal { entity, args } = self.s.types.get(root)
            && self.s.entities.get(*entity).kind == EntityKind::Enum
        {
            let (entity, args): (EntityId, &'a [CtValue]) = (*entity, args);
            let Header::Enum(eh) = self.header(entity)? else {
                return Err(Visit::Error);
            };
            if let Some((idx, v)) = eh.variants.iter().enumerate().find(|(_, v)| v.name == name) {
                let payload = match v.payload.len() {
                    0 => self.unit(),
                    1 => self.subst(v.payload[0], entity, args),
                    _ => {
                        let elems: Box<[TypeId]> = v.payload.iter().map(|&p| self.subst(p, entity, args)).collect();
                        self.s.types.intern(Type::Tuple { elems, names: Box::new([]) })
                    }
                };
                let ty = self.make_case_path_ty(kp_node, root, payload)?;
                return Ok((ty, CtKeyPath::Case { root, payload, variant: name, index: idx as u32 }));
            }
            // Fall through to method lookup on the enum before reporting NoVariant
            if let Some((sig, f_entity)) = self.concrete_method_sig(root, name)? {
                let ty = self.make_member_path_ty(kp_node, root, sig)?;
                return Ok((ty, CtKeyPath::Member { root, sig, name, entity: Some(f_entity) }));
            }
            let (vname, suggestion) = self.no_variant(entity, name);
            let ty = self.ty_name(root);
            return self.problem(step_node, Problem::NoVariant { name: vname, ty, suggestion });
        }

        // Field / tuple chain (and single-step method fallback on concrete types)
        let mut cur = root;
        let mut steps = Vec::with_capacity(raw.len());
        for (step_i, step) in raw.iter().enumerate() {
            match *step {
                RawStep::Index(idx, sn) => {
                    let Type::Tuple { elems, .. } = self.s.types.get(cur) else {
                        let p = Problem::NoField { name: idx.to_string(), ty: self.ty_name(cur), suggestion: None };
                        return self.problem(sn, p.help("a numbered step (`.0`) indexes a tuple"));
                    };
                    let Some(&elem_ty) = elems.get(idx as usize) else {
                        let p = Problem::NoField { name: idx.to_string(), ty: self.ty_name(cur), suggestion: None };
                        let help = format!("its elements are `.0` to `.{}`", elems.len().saturating_sub(1));
                        return self.problem(sn, p.help(help));
                    };
                    steps.push(KeyPathStep::TupleIndex(idx));
                    cur = elem_ty;
                }
                RawStep::Name(name, sn) => {
                    // Named tuple element
                    if let Type::Tuple { elems, names } = self.s.types.get(cur) {
                        if let Some(pos) = names.iter().position(|&n| n == name) {
                            steps.push(KeyPathStep::TupleIndex(pos as u32));
                            cur = elems[pos];
                            continue;
                        }
                        let ids = self.s.stores.identifiers();
                        let p = Problem::NoField { name: ids.get(name).to_string(), ty: self.ty_name(cur), suggestion: None };
                        return self.problem(sn, p);
                    }
                    // Struct/union field (including `using` promoted fields + `@private` visibility check)
                    if let Some((owner, h, args)) = self.record_of(cur)? {
                        if let Some((path, fty)) = self.find_record_field(owner, h, args, name, sn)? {
                            steps.extend(path);
                            cur = fty;
                            continue;
                        }
                    }
                    // Single-step method fallback: `\Point.len` / `\String.view` -> `MemberPath(Root, Sig)`
                    if step_i == 0 && raw.len() == 1
                        && let Some((sig, f_entity)) = self.concrete_method_sig(root, name)?
                    {
                        let ty = self.make_member_path_ty(kp_node, root, sig)?;
                        return Ok((ty, CtKeyPath::Member { root, sig, name, entity: Some(f_entity) }));
                    }
                    let p = self.no_field_problem(cur, name);
                    return self.problem(sn, p);
                }
            }
        }

        let ty = self.make_keypath_ty(kp_node, root, cur)?;
        Ok((ty, CtKeyPath::Field { root, value: cur, steps: steps.into_boxed_slice() }))
    }

    /// Finds field `name` on struct `owner` (directly or through `using` fields), checking `@private` / `@private(file)`.
    fn find_record_field(
        &mut self,
        owner: EntityId,
        h: &'a RecordHeader,
        args: &'a [CtValue],
        name: IdentifierId,
        at: NodeId,
    ) -> Result<Option<(SmallVec<[KeyPathStep; 2]>, TypeId)>, Visit> {
        let fields = self.record_fields_of(owner, h, args)?;
        if let Some(f) = fields.iter().find(|f| f.name == name) {
            if !self.field_visible(owner, f.visibility) {
                let ty = self.s.types.intern(Type::Nominal { entity: owner, args: args.into() });
                return self.problem(at, self.private_field_problem(ty, name, f.visibility));
            }
            let fty = self.subst(f.ty, owner, args);
            let mut path = SmallVec::new();
            path.push(KeyPathStep::Field(f.name));
            return Ok(Some((path, fty)));
        }
        for f in fields.iter().filter(|f| f.using) {
            if !self.field_visible(owner, f.visibility) {
                continue;
            }
            let sub_ty = self.subst(f.ty, owner, args);
            if let Some((sub_owner, sub_h, sub_args)) = self.record_of(sub_ty)?
                && let Some((mut sub_path, fty)) = self.find_record_field(sub_owner, sub_h, sub_args, name, at)?
            {
                sub_path.insert(0, KeyPathStep::Field(f.name));
                return Ok(Some((sub_path, fty)));
            }
        }
        Ok(None)
    }

    /// Resolves a method's `Type::Fn` signature on concrete type `root` (for `\Point.len` -> `MemberPath`).
    fn concrete_method_sig(&mut self, root: TypeId, name: IdentifierId) -> Result<Option<(TypeId, EntityId)>, Visit> {
        let methods = self.overloads_of(name, &[root])?;
        if methods.is_empty() {
            return Ok(None);
        }
        let m = &methods[0];
        let Header::Function(fh) = self.header(m.f)? else {
            return Ok(None);
        };
        let params: Box<[TypeId]> = fh
            .params
            .iter()
            .filter(|p| p.kind == ParamKind::Run)
            .map(|p| {
                if let Some((ext, ext_args)) = &m.inst {
                    self.subst(p.ty, *ext, ext_args)
                } else {
                    p.ty
                }
            })
            .collect();
        let result = fh.result.unwrap_or_else(|| self.unit());
        let result = if let Some((ext, ext_args)) = &m.inst {
            self.subst(result, *ext, ext_args)
        } else {
            result
        };
        let sig = self.s.types.intern(Type::Fn { params, result, modes: Default::default(), thin: false, contextless: false, once: false });
        Ok(Some((sig, m.f)))
    }

    /// Signature of a method declared on trait `tr` (for `\Writer.write`).
    fn trait_method_sig(&mut self, tr: EntityId, name: IdentifierId) -> Result<TypeId, Visit> {
        let Header::Trait(th) = self.header(tr)? else {
            return Ok(self.unit());
        };
        if let Some(req) = th.required.iter().find(|r| r.name == name && r.kind == ReqKind::Method) {
            let of_file = self.s.entities.get(req.of).file;
            let tree = self.s.sources.tree(of_file);
            if tree.kind(req.node) == K::Const {
                let fn_node = tree.child(req.node, 3);
                if tree.kind(fn_node) == K::Fn {
                    let params_node = tree.child(fn_node, 1);
                    let ret_node = tree.child(fn_node, 2);
                    let mut env = Env::new(of_file);
                    let self_ty = self.s.entities.nominal_type(tr, &self.s.types);
                    env.bind(self.s.common.self_type, CtValue::Type(self_ty));
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = true;
                    let mut params = Vec::new();
                    for p in tree.nodes(params_node) {
                        if tree.kind(p) != K::Param {
                            continue;
                        }
                        let ty_node = tree.child(p, 3);
                        let pty = if tree.kind(ty_node) == K::None {
                            self_ty
                        } else {
                            match folder.ty(&env, ty_node) {
                                Ok(t) => t,
                                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                Err(_) => self.s.types.deferred(),
                            }
                        };
                        params.push(pty);
                    }
                    let result = if tree.kind(ret_node) == K::None {
                        self.unit()
                    } else {
                        match folder.ty(&env, ret_node) {
                            Ok(t) => t,
                            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                            Err(_) => self.s.types.deferred(),
                        }
                    };
                    return Ok(self.s.types.intern(Type::Fn {
                        params: params.into_boxed_slice(),
                        result,
                        modes: Default::default(),
                        thin: false,
                        contextless: false,
                        once: false,
                    }));
                }
            }
        }
        Ok(self.s.types.intern(Type::Fn { params: Box::new([]), result: self.unit(), modes: Default::default(), thin: false, contextless: false, once: false }))
    }

    /// Checks that a runtime `KeyPath(Root, Value)` doesn't cross a `@repr(packed)` bitfield.
    pub(super) fn check_keypath_not_packed(&mut self, at: NodeId, root: TypeId, steps: &[KeyPathStep]) -> Result<(), Visit> {
        let sizer = Sizer::eager(self.s, self.stages);
        match sizer.keypath_byte_offset(root, steps) {
            Ok(_) | Err(KeyPathOffsetErr::Invalid) => Ok(()),
            Err(KeyPathOffsetErr::Size(crate::types::layout::SizeStop::Wait(k))) => Err(Visit::Wait(k)),
            Err(KeyPathOffsetErr::Size(_)) => Ok(()),
            Err(KeyPathOffsetErr::Packed { ty, field }) => {
                let fname = self.s.stores.identifiers().get(field).to_string();
                let tname = self.ty_name(ty);
                let help = format!(
                    "field `{fname}` lives at a bit offset inside `@repr(packed)` struct `{tname}`, not a byte offset; use a compile-time `$kp` or direct `x[\\{tname}.{fname}]` instead"
                );
                self.problem(at, Problem::NotAValue(self.text(at)).help(help))
            }
        }
    }
}
