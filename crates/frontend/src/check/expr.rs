//! Expressions, values, soft-literal fitting, locals, `var`, `return`, and type folding in bodies.

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::errors::diganostic_error::{NotAValue, ValueTypeMismatch};
use smallvec::SmallVec;

use super::report::CheckLoc;
use super::side::{NodeState, Resolution};
use super::{Checker, DefaultType, Problem, Val, Visit};
use crate::comptime::fold::{Env, Folder, Problem as FoldProblem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::names::scope::Lookup;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, ParamKind};
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::EntityKind;

/// Explicit call-site argument mode marker (`&x`, `inout x`, `out x`, `in x`, `move x`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CallArgMarker {
    Amp,
    Inout,
    Out,
    In,
    Move,
}

impl CallArgMarker {
    pub(super) fn spelling(self) -> &'static str {
        match self {
            CallArgMarker::Amp => "&",
            CallArgMarker::Inout => "inout",
            CallArgMarker::Out => "out",
            CallArgMarker::In => "in",
            CallArgMarker::Move => "move",
        }
    }
}

impl<'a> Checker<'a> {
    /// `n` as a value: what a parent reads of a child.
    pub(super) fn value(&mut self, n: NodeId) -> Result<Val, Visit> {
        // a call its expected type decides: what reads it gives the type
        if !self.walk.by_result.is_empty() && self.walk.by_result.contains_key(&n) {
            return Ok(Val::Opaque(n));
        }
        if !self.walk.curried_exprs.is_empty() {
            if self.walk.curried_exprs.contains(&n) && self.side.state(n) == NodeState::Soft {
                return Ok(Val::Closure(n));
            }
            if self.walk.pos_owners.contains_key(&n) && matches!(self.tree.kind(n), K::Name | K::Hole) {
                return match self.positional_param(n) {
                    Visit::Done(ty) => {
                        self.side.set(n, NodeState::Done, Some(ty));
                        Ok(Val::Typed(ty))
                    }
                    v => Err(v),
                };
            }
        }
        match self.tree.kind(n) {
            K::Name => self.name(n),
            K::Int => self.int(n),
            K::Real => Ok(Val::Real(n)),
            K::Char => {
                let at = self.tree.token(n).expect("a char literal's token");
                // `b'a'` is a `u8` whatever its context; `'a'` is a literal its context types
                if crate::syntax::is_byte_literal(self.tokens, at) {
                    let u8_ty = self.u8_type();
                    self.side.set(n, NodeState::Done, Some(u8_ty));
                    return Ok(Val::Typed(u8_ty));
                }
                Ok(Val::Char(self.tokens.get_char_literal(at)))
            }
            K::Paren | K::Capture => self.value(self.tree.child(n, 0)),
            K::Attributed => self.value(self.tree.child(n, 1)),
            K::Tuple if self.side.state(n) == NodeState::Soft => Ok(Val::Tuple(n)),
            K::Array if self.side.state(n) == NodeState::Soft => Ok(Val::Array(n)),
            K::Dict if self.side.state(n) == NodeState::Soft => Ok(Val::Dict(n)),
            K::Interp if self.side.state(n) == NodeState::Soft => Ok(Val::Interp(n)),
            // `.some(x)`: a variant, its payload checked against the variant's (before any other soft call)
            K::Call if self.tree.kind(self.tree.child(n, 0)) == K::ImplicitMember => Ok(Val::Variant(n)),
            K::Call if self.side.state(n) == NodeState::Soft && self.is_as_dyn_call(n) => Ok(Val::DynCast(n)),
            K::Call if self.side.state(n) == NodeState::Soft && self.walk.deferred_calls.contains_key(&n) => {
                Ok(Val::DeferredCall(n))
            }
            K::Form if self.side.state(n) == NodeState::Soft && self.is_branch_form(n) => Ok(Val::Branch(n)),
            K::Call | K::Form if self.side.state(n) == NodeState::Soft => Ok(Val::Opaque(n)),
            K::Prefix => {
                if let Some((marker, _)) = self.arg_mode_marker(n) {
                    return self.report_mode_outside_call(n, marker);
                }
                if let Some(v) = self.negative_literal_val(n) {
                    return Ok(v);
                }
                match self.side.state(n) {
                    NodeState::Done => Ok(Val::Typed(self.side.ty(n).expect("a done node's type"))),
                    NodeState::Soft if self.walk.deferred_calls.contains_key(&n) => Ok(Val::DeferredCall(n)),
                    NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                    _ => Err(Visit::Error),
                }
            }
            K::WithMode => {
                if let Some((marker, inner)) = self.arg_mode_marker(n) {
                    if matches!(marker, CallArgMarker::In | CallArgMarker::Inout) && self.in_closure_body(n) {
                        return self.value(inner);
                    }
                    return self.report_mode_outside_call(n, marker);
                }
                Err(Visit::Error)
            }
            K::Binary | K::Postfix if self.side.state(n) == NodeState::Soft && self.walk.deferred_calls.contains_key(&n) => {
                Ok(Val::DeferredCall(n))
            }
            K::Insert if self.side.state(n) == NodeState::Soft => match self.side.expansion(n) {
                Some(super::side::ExpandedCode::Const(CtValue::Int(i))) => Ok(Val::Int(*i)),
                _ => Err(Visit::Error),
            },
            K::ImplicitMember => match self.implicit_name(n) {
                Some(id) => Ok(Val::Member(id)),
                None => Err(Visit::Error),
            },
            K::Member if self.side.state(n) == NodeState::Soft => {
                if let Resolution::Entity(e) = self.side.res(n) {
                    self.entity_value(n, e)
                } else {
                    Err(Visit::Error)
                }
            }
            K::ImplicitStruct if self.side.state(n) == NodeState::Soft => Ok(Val::Struct(n)),
            K::KeyPath if self.side.state(n) == NodeState::Soft => Ok(Val::KeyPath(n)),
            K::Closure | K::MoveClosure | K::Fn if self.side.state(n) == NodeState::Soft => Ok(Val::Closure(n)),
            K::Labeled
                if self.side.state(n) == NodeState::Soft
                    && matches!(self.tree.kind(self.unwrap_closure(n)), K::Closure | K::MoveClosure | K::Fn) =>
            {
                Ok(Val::Closure(n))
            }
            K::Block if self.side.state(n) == NodeState::Soft => {
                if self.walk.shorthand_blocks.contains_key(&n) {
                    Ok(Val::Closure(n))
                } else {
                    Ok(Val::Block(n))
                }
            }
            K::Unsafe | K::Scoped if self.side.state(n) == NodeState::Soft => Ok(Val::Block(n)),
            _ => match self.side.state(n) {
                NodeState::Done => Ok(Val::Typed(self.side.ty(n).expect("a done node's type"))),
                // not reached yet: a loop's pattern reads its iterable, which comes after it
                NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                _ => Err(Visit::Error),
            },
        }
    }

    /// A name read as a value: a local, a parameter, or a module's constant or global.
    fn name(&mut self, n: NodeId) -> Result<Val, Visit> {
        let at = self.tree.token(n).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if let Some((_, cval, cty)) = self.ct_locals.iter().rev().find(|&&(cid, _, _)| cid == id) {
            let (cval, cty) = (cval.clone(), *cty);
            self.side.set_expansion(n, super::side::ExpandedCode::Const(cval.clone()));
            if let CtValue::Int(v) = cval
                && cty != self.s.types.type_type()
            {
                if self.side.state(n) == NodeState::Done
                    && let Some(fitted) = self.side.ty(n)
                    && fitted != self.unit()
                {
                    return Ok(Val::Typed(fitted));
                }
                self.side.set(n, NodeState::Soft, None);
                return Ok(Val::Int(v));
            }
            self.side.set(n, NodeState::Done, Some(cty));
            return Ok(Val::Typed(cty));
        }
        if let Some(decl) = self.tree.local(id, n) {
            return self.local(n, decl);
        }
        // a field of an unnamed `..schema` parameter
        if let Some((i, ty)) = self.header.spread.iter().find_map(|&i| self.header.params.get(i as usize).filter(|p| p.name == id).map(|p| (i, p.ty))) {
            self.side.resolve(n, Resolution::Param(i));
            self.side.set(n, NodeState::Done, Some(ty));
            return Ok(Val::Typed(ty));
        }
        // Synthetic `Code.parse` / `TokenStream.toCode` fragments can refer to caller locals and parameters.
        if let Some(cs) = self.callsite_scope
            && let Some(decl) = cs.tree.local(id, cs.call_node)
        {
            if let Some(index) = cs.param_nodes.iter().position(|&p| p == decl) {
                self.side.resolve(n, Resolution::Param(index as u16));
                return match self.header.params.get(index) {
                    Some(p) => {
                        self.side.set(n, NodeState::Done, Some(p.ty));
                        Ok(Val::Typed(p.ty))
                    }
                    None => Err(Visit::Error),
                };
            }
            if cs.side.state(decl) == NodeState::Done
                && let Some(ty) = cs.side.ty(decl)
            {
                self.side.set_expansion(n, super::side::ExpandedCode::CallerLocal(decl));
                self.side.set(n, NodeState::Done, Some(ty));
                return Ok(Val::Typed(ty));
            }
        }
        // a binder (`T` of `x: $T`, `$N: usize`, an extension's `$T`, or an instance's bound `T`): a compile-time value
        if (self.header.has_generic_params || self.extension.is_some() || self.instance.is_some())
            && let Some(t) = self.binder_value(id)?
        {
            self.side.set(n, NodeState::Done, Some(t));
            return Ok(Val::Typed(t));
        }
        if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
            if hit.len() == 1 {
                let e = hit[0];
                self.side.resolve(n, Resolution::Entity(e));
                return self.entity_value(n, e);
            }
            let first_ent = hit.first().copied();
            let count = hit.len();
            return self.emit_not_a_value(n, first_ent, count, None);
        }
        match self.lookup_module(id) {
            Lookup::Found(ids) if ids.len() == 1 => {
                let e = ids[0];
                self.side.resolve(n, Resolution::Entity(e));
                self.entity_value(n, e)
            }
            Lookup::Found(ids) => {
                let first_ent = ids.first().copied();
                let count = ids.len();
                self.emit_not_a_value(n, first_ent, count, None)
            }
            Lookup::Ambiguous(_) => {
                let name = self.text(n);
                self.problem(n, Problem::Fold(FoldProblem::AmbiguousName { name }))
            }
            Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
            Lookup::Missing => {
                if let Some(val) = self.try_ident_resolver_value(n, id)? {
                    return Ok(val);
                }
                let suggestion = self.suggest_module(id);
                let name = self.text(n);
                self.problem(n, Problem::Fold(FoldProblem::UnknownName { name, suggestion }))
            }
        }
    }

    /// The type of `context`, when `e` is its declaration, after noting on `n` that it names the current context: a
    /// variable, not the module's item.
    pub(super) fn current_context(&mut self, n: NodeId, e: EntityId) -> Option<TypeId> {
        if self.s.well_known.context_variable != Some(e) {
            return None;
        }
        let (ty, _) = self.s.context_types()?;
        self.side.resolve(n, Resolution::Param(crate::check::side::CONTEXT_PARAM));
        self.side.set(n, NodeState::Done, Some(ty));
        Some(ty)
    }

    /// The type of a binder named `id` as a value: `type` for a type binder, the parameter's type for a value one
    /// (`$N: usize`). None when `id` names no binder of this function or its extension.
    fn binder_value(&self, id: IdentifierId) -> Result<Option<TypeId>, Visit> {
        let type_ty = self.s.types.type_type();
        for p in &self.header.params {
            if p.binder == Some(id) {
                return Ok(Some(type_ty));
            }
            if p.name == id && matches!(p.kind, ParamKind::Const | ParamKind::Bake) {
                return Ok(Some(p.ty));
            }
            if let Some(crate::types::header::Variadic::Inferred { count_name: Some(count_name), .. }) = p.variadic
                && count_name == id
            {
                return Ok(Some(self.s.types.intern(Type::Index { signed: false })));
            }
        }
        if self.header.nested_binders.contains(&id) {
            return Ok(Some(type_ty));
        }
        let has_mode_binder = id != self.s.common.wildcard
            && (self.header.mode_binders.contains(&id)
                || self.instance.as_ref().is_some_and(|of| {
                    matches!(self.s.entities.header(of.f), Some(Header::Function(gh)) if gh.mode_binders.contains(&id))
                }));
        if has_mode_binder {
            let access_ty = self
                .s
                .well_known
                .access_ty
                .map(|e| self.s.types.intern(Type::Nominal { entity: e, args: Box::new([]) }))
                .unwrap_or_else(|| self.s.types.error());
            return Ok(Some(access_ty));
        }
        let Some(ext) = self.extension else { return Ok(None) };
        if id == self.s.common.self_type {
            return Ok(Some(type_ty));
        }
        let Header::Extension { target, binders, .. } = self.header(ext)? else { return Ok(None) };
        let Some(i) = binders.iter().position(|&b| b == id) else {
            return Ok(self.is_trait_param(id).then_some(type_ty));
        };
        // a value parameter of the extended type (`N` of `extend FixedArray($T, $N)`, or `$D0` of `extend TensorView($T, [$D0, $D1])`)
        let me = self.s.types.intern(Type::Param { owner: ext, index: i as u16 });
        let me_param = CtValue::Param { owner: ext, index: i as u16 };
        if let Type::Nominal { entity, args } = self.s.types.get(*target).clone()
            && let Header::Record(h) = self.header(entity)?
        {
            if let Some(j) = args.iter().position(|a| *a == CtValue::Type(me) || *a == me_param)
                && let Some(p) = h.params.get(j)
            {
                return Ok(Some(p.ty));
            }
            if let Some(j) = args.iter().position(|a| {
                matches!(a, CtValue::Array(elems) if elems.iter().any(|el| *el == CtValue::Type(me) || *el == me_param))
            }) && let Some(p) = h.params.get(j)
            {
                match self.s.types.get(p.ty) {
                    Type::Nominal { entity: pe, args: pargs } if Some(*pe) == self.s.well_known.slice => {
                        if let Some(CtValue::Type(elem_ty)) = pargs.first() {
                            return Ok(Some(*elem_ty));
                        }
                    }
                    Type::Array { elem, .. } => return Ok(Some(*elem)),
                    _ => {}
                }
            }
        }
        if let Type::Dependent { owner, node } = *self.s.types.get(*target)
            && owner == ext
        {
            let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
            match crate::types::traits::ext_dependent_binder_type(&mut folder, ext, node, id) {
                Ok(Some(t)) => return Ok(Some(t)),
                Ok(None) => {}
                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => {}
            }
        }
        Ok(Some(type_ty))
    }

    /// Whether `id` names a parameter of a trait the surrounding `extend` conforms to (`Rhs` of `PartialEq`): bound per
    /// extension, so never a name the file resolves once.
    fn is_trait_param(&self, id: IdentifierId) -> bool {
        let Some(ext) = self.extension else { return false };
        let Some(Header::Extension { traits, .. }) = self.s.entities.header(ext) else { return false };
        traits.iter().any(|&written| {
            matches!(self.s.types.get(written), Type::Nominal { entity, .. }
                if matches!(self.s.entities.header(*entity), Some(Header::Trait(of)) if of.params.iter().any(|p| p.name == id)))
        })
    }

    /// A scalar constant of the enclosing function read by a compile-time expression: its initializer, folded, written
    /// where it is read. An integer with no written type stays a literal, so it takes the type its reader wants. Other
    /// kinds of constant, and ones made from other local constants, are not visible here yet (E307).
    fn outer_const(&mut self, n: NodeId, decl: NodeId) -> Result<Val, Visit> {
        let t = self.tree;
        let (_, _, ty_node, value) = t.children4(decl);
        let written = if t.kind(ty_node) == K::None {
            None
        } else {
            match self.fold_type_with_infer(ty_node) {
                Ok(ty) => Some(ty),
                Err(v) => return Err(v),
            }
        };
        let env = self.env();
        let folded = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.fold_expected(&env, value, written)
        };
        let val = match folded {
            Ok(val @ (CtValue::Int(_) | CtValue::Bool(_) | CtValue::Float(_))) => val,
            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
            _ => {
                let name = self.text(n);
                let at = t.token(decl).unwrap_or(self.tokens_at(decl));
                let p = Problem::RunReadsLocal(name.clone())
                    .help("only a number or `bool` constant made from literals and top-level constants can be read here; move others to the top level")
                    .note(at, format!("`{name}` is declared here"));
                return self.problem(n, p);
            }
        };
        self.side.set_expansion(n, super::side::ExpandedCode::Const(val.clone()));
        match (written, &val) {
            (Some(ty), _) => Ok(Val::Typed(ty)),
            (None, CtValue::Int(i)) => Ok(Val::Int(*i)),
            (None, _) => self.ct_value_type(&val).map(Val::Typed),
        }
    }

    /// A local read: its declaration's type (a parameter's from the header).
    fn local(&mut self, n: NodeId, decl: NodeId) -> Result<Val, Visit> {
        let t = self.tree;
        // Comptime pattern/unwrap bindings (`#if expr is pat`, `pat :: expr else {}`, `r :: expr ?? {}`):
        // expand every read directly to its folded compile-time constant value.
        if self.walk.ct_const_decls.contains(&decl)
            && let Some(at) = self.tree.token(n)
            && let id = self.tokens.get_identifier(at)
            && let Some((_, cval, cty)) = self.walk.local_consts.iter().rev().find(|c| c.0 == id)
        {
            let (cval, cty) = (cval.clone(), *cty);
            self.side.resolve(n, Resolution::Local(decl));
            self.side.set_expansion(n, super::side::ExpandedCode::Const(cval.clone()));
            if let CtValue::Int(v) = cval
                && cty != self.s.types.type_type()
            {
                if self.side.state(n) == NodeState::Done
                    && let Some(fitted) = self.side.ty(n)
                    && fitted != self.unit()
                {
                    return Ok(Val::Typed(fitted));
                }
                self.side.set(n, NodeState::Soft, None);
                return Ok(Val::Int(v));
            }
            self.side.set(n, NodeState::Done, Some(cty));
            return Ok(Val::Typed(cty));
        }
        // a constant of this body that is a type (`F :: m.ty()`): its uses carry the type, which desugaring passes on as
        // a type argument without reading the name again (by then the body is one instance's and one `#for` turn's)
        if t.kind(decl) == K::Const
            && let Some(at) = self.tree.token(n)
            && let id = self.tokens.get_identifier(at)
            && let Some(&(_, CtValue::Type(ty), _)) = self.walk.local_consts.iter().rev().find(|c| c.0 == id)
            && ty != self.s.types.deferred()
        {
            self.side.set_expansion(n, super::side::ExpandedCode::Const(CtValue::Type(ty)));
        }
        // a compile-time expression may read a constant of the function around it (`k :: 21`): its value is known
        let computed = self.params == NodeId::INVALID || self.instance.as_ref().is_some_and(|of| of.run.is_some());
        if computed && t.kind(decl) == K::Const && !(self.walk.start..=self.walk.end).contains(&decl.index()) {
            return self.outer_const(n, decl);
        }
        // a compile-time expression (`#run e`, a computed argument) sees only what it declares: the function around it
        // runs later
        if self.params == NodeId::INVALID && !(self.walk.start..=self.walk.end).contains(&decl.index()) {
            let name = self.text(n);
            let at = self.tree.token(decl).unwrap_or(self.tokens_at(decl));
            let p = Problem::RunReadsLocal(name.clone())
                .help("it can use literals, constants and `$` parameters; to use this value, make it a constant (`x :: 3`)")
                .note(at, format!("`{name}` is declared here"));
            return self.problem(n, p);
        }
        if t.kind(decl) == K::Capture {
            self.side.resolve(n, Resolution::Local(decl));
            let loc_ty = match self.s.well_known.loc {
                Some(loc_e) => self.s.entities.nominal_type(loc_e, &self.s.types),
                None => self.s.types.error(),
            };
            self.side.set(n, NodeState::Done, Some(loc_ty));
            return Ok(Val::Typed(loc_ty));
        }
        if t.kind(decl) == K::ParamSplice {
            self.side.resolve(n, Resolution::Local(decl));
            if let Some(pack) = self.header.packs.iter().find(|pk| pk.decl == decl) {
                let start = pack.start as usize;
                let end = start + pack.len as usize;
                let slice = &self.header.params[start..end.min(self.header.params.len())];
                let elems: Box<[TypeId]> = slice.iter().map(|p| p.ty).collect();
                let names: Box<[dark_lang_common::value_store::IdentifierId]> = slice.iter().map(|p| p.name).collect();
                let ty = self.s.types.intern(Type::Tuple { elems, names });
                return Ok(Val::Typed(ty));
            }
            return Err(Visit::Error);
        }
        if matches!(t.kind(decl), K::Param | K::VariadicParam) {
            if let Some(index) = self.param_nodes.iter().position(|&p| p == decl) {
                let is_run_inst = self.instance.as_ref().is_some_and(|of| of.run.is_some());
                let is_run_param = self
                    .header
                    .params
                    .get(index)
                    .is_none_or(|p| matches!(p.kind, crate::types::header::ParamKind::Run));
                if !(is_run_inst && is_run_param) {
                    if !is_run_inst {
                        self.side.resolve(n, Resolution::Param(index as u16));
                    }
                    return match self.header.params.get(index) {
                        Some(p) => {
                            self.side.set(n, NodeState::Done, Some(p.ty));
                            Ok(Val::Typed(p.ty))
                        }
                        None => Err(Visit::Error),
                    };
                }
            }
            // a `#run` instance reads the function's `$` parameters only: this is a run-time one
            if self.instance.as_ref().is_some_and(|of| of.run.is_some())
                && !(self.walk.start..=self.walk.end).contains(&decl.index())
            {
                if let Some(p) = self
                    .param_nodes
                    .iter()
                    .position(|&p| p == decl)
                    .and_then(|i| self.header.params.get(i))
                    && !matches!(p.kind, crate::types::header::ParamKind::Run)
                {
                    self.side.set(n, NodeState::Done, Some(p.ty));
                    return Ok(Val::Typed(p.ty));
                }
                let name = self.text(n);
                let at = self.tree.token(decl).unwrap_or(self.tokens_at(decl));
                let p = Problem::RunReadsLocal(name.clone())
                    .help("it can use literals, constants and `$` parameters; to use this value, make it a constant (`x :: 3`)")
                    .note(at, format!("`{name}` is declared here"));
                return self.problem(n, p);
            }
            // Parameter of an inline `fn(...)` expression inside this body.
            self.side.resolve(n, Resolution::Local(decl));
            return match self.side.state(decl) {
                NodeState::Done => Ok(Val::Typed(self.side.ty(decl).expect("a parameter's type"))),
                NodeState::Soft | NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                _ => Err(Visit::Error),
            };
        }
        self.side.resolve(n, Resolution::Local(decl));
        // a guard that leaves by a call: whether it does is known once the call is checked
        if let Some((_, _, Some((_, Some(call))))) = self.walk.is_scopes.get(&decl)
            && matches!(self.side.state(*call), NodeState::Unvisited | NodeState::Deferred | NodeState::Soft)
        {
            return Err(Visit::Blocked);
        }
        // a binding of `x is p` is read only where the test is known to hold (frontend-syntax.md section 31)
        if !self.walk.is_scopes.is_empty()
            && let Some((ranges, negated, guard)) = self.walk.is_scopes.get(&decl)
            && !ranges.iter().any(|&(a, b)| a as usize <= n.index() && n.index() <= b as usize)
            && !guard.is_some_and(|((a, b), call)| {
                a as usize <= n.index()
                    && n.index() <= b as usize
                    && call.is_none_or(|call| self.side.ty(call) == Some(self.never()))
            })
        {
            let negated = *negated;
            let name = self.text(n);
            let (where_, help) = if negated {
                ("in the `else` branch of its test", "a binding of `x !is p` is read in its `if`'s `else` branch, to the right of `||`, and after an `if` whose block \
                 leaves (`return`, `break`, `continue`, `panic`)")
            } else {
                ("where its test is true", "a binding of `x is p` is read in the block its test guards, and to the right of `&&`")
            };
            let at = self.tree.token(decl).unwrap_or(self.tokens_at(decl));
            let p = Problem::IsBindingHere { name: name.clone(), where_ }.help(help).note(at, format!("`{name}` is bound here"));
            return self.problem(n, p);
        }
        let (decl_state, decl_ty) = if self.side.contains(decl) {
            (self.side.state(decl), self.side.ty(decl))
        } else if let Some(outer) = self.outer_sides.iter().rev().find(|s| s.contains(decl)) {
            (outer.state(decl), outer.ty(decl))
        } else {
            (NodeState::Unvisited, None)
        };
        match decl_state {
            NodeState::Done => Ok(Val::Typed(decl_ty.expect("a local's type"))),
            NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
            // a pattern's binding: its pattern is checked at its root, which may still wait
            NodeState::Skipped if self.is_binding(decl) => Err(Visit::Blocked),
            _ => Err(Visit::Error),
        }
    }

    /// What a module's entity is as a value: a constant's value, a global's type.
    pub(super) fn entity_value(&mut self, n: NodeId, e: EntityId) -> Result<Val, Visit> {
        if let Some(ty) = self.current_context(n, e) {
            return Ok(Val::Typed(ty));
        }
        let entity = self.s.entities.get(e);
        match entity.kind {
            // a type, as a value of `type` (`typeInfo(Point)`, `sizeOf(u8)`)
            EntityKind::Struct
            | EntityKind::Enum
            | EntityKind::Union
            | EntityKind::Trait
            | EntityKind::Function(crate::units::entity::Flavour::Trait) => {
                let ty = self.s.types.type_type();
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Val::Typed(ty))
            }
            EntityKind::Constant | EntityKind::Variable => match self.header(e)? {
                Header::Constant(CtValue::Int(i)) => {
                    if let Some(ty) = self.s.entities.const_type(e) {
                        self.side.set(n, NodeState::Done, Some(ty));
                        return Ok(Val::Typed(ty));
                    }
                    Ok(Val::Int(*i))
                }
                Header::Constant(CtValue::Type(_) | CtValue::Partial(_)) => {
                    let ty = self.s.types.type_type();
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Constant(CtValue::Bool(_)) => {
                    let ty = self.default_type(DefaultType::Bool)?;
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Constant(CtValue::WideInt(_)) if self.s.entities.const_type(e).is_some() => {
                    let ty = self.s.entities.const_type(e).expect("checked");
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Constant(CtValue::Float(_) | CtValue::Float128(_)) => {
                    let ty = match self.s.entities.const_type(e) {
                        Some(t) => t,
                        None => self.default_type(DefaultType::Float)?,
                    };
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Constant(CtValue::Bytes(_)) => {
                    let ty = self.default_type(DefaultType::String)?;
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                // a constant struct, tuple or array is a value of its type at run time too
                Header::Constant(CtValue::Record(_) | CtValue::Tuple(_) | CtValue::Array(_)) if self.s.entities.const_type(e).is_some() => {
                    let ty = self.s.entities.const_type(e).expect("checked");
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Constant(CtValue::Union { ty, .. } | CtValue::SomeFn { ty, .. }) => {
                    self.side.set(n, NodeState::Done, Some(*ty));
                    Ok(Val::Typed(*ty))
                }
                Header::Constant(CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. }) => {
                    let enum_entity = *ty;
                    let has_params = match self.header(enum_entity)? {
                        Header::Enum(eh) => !eh.params.is_empty(),
                        _ => false,
                    };
                    let ty = if has_params {
                        let decl_tree = self.s.sources.tree(entity.file);
                        let rhs = decl_tree.child(entity.node, 3);
                        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                        let env = Env::new(entity.file);
                        // `Option(i64).some(2)` and `Option(i64).none` say the type before the variant
                        let callee = if decl_tree.kind(rhs) == K::Call { decl_tree.child(rhs, 0) } else { rhs };
                        let written = (decl_tree.kind(callee) == K::Member)
                            .then(|| folder.ty(&env, decl_tree.child(callee, 0)).ok())
                            .flatten()
                            .filter(|&ty| matches!(self.s.types.get(ty), Type::Nominal { entity, args } if *entity == enum_entity && !args.is_empty()));
                        written.unwrap_or_else(|| {
                            let _ = folder.fold(&env, rhs);
                            folder
                                .last_expr_ty
                                .unwrap_or_else(|| self.s.entities.nominal_type(enum_entity, &self.s.types))
                        })
                    } else {
                        self.s.entities.nominal_type(enum_entity, &self.s.types)
                    };
                    self.side.set(n, NodeState::Done, Some(ty));
                    Ok(Val::Typed(ty))
                }
                Header::Variable(vh) => {
                    let t = vh.ty;
                    self.side.set(n, NodeState::Done, Some(t));
                    Ok(Val::Typed(t))
                }
                // A top-level constant initialized by `#run e`: its type is the `#run` expression's checked type.
                Header::Constant(_) => {
                    if let Some(ty) = self.s.entities.const_type(e) {
                        self.side.set(n, NodeState::Done, Some(ty));
                        return Ok(Val::Typed(ty));
                    }
                    let decl_tree = self.s.sources.tree(entity.file);
                    let rhs = decl_tree.child(entity.node, 3);
                    if decl_tree.kind(rhs) == K::Run {
                        let inner = decl_tree.child(rhs, 0);
                        let ty = if entity.file == self.walk.file {
                            self.side
                                .ty(inner)
                                .or_else(|| self.s.sides.get(&entity.file).and_then(|side| side.ty(inner)))
                        } else {
                            self.s.sides.get(&entity.file).and_then(|side| side.ty(inner))
                        };
                        if let Some(ty) = ty {
                            self.side.set(n, NodeState::Done, Some(ty));
                            return Ok(Val::Typed(ty));
                        }
                    }
                    self.emit_not_a_value(n, Some(e), 0, None)
                }
                _ => self.emit_not_a_value(n, Some(e), 0, None),
            },
            // a function where a function is expected: its type
            EntityKind::Function(_) => match self.fn_value_type(e)? {
                Some(t) => {
                    self.side.set(n, NodeState::Done, Some(t));
                    Ok(Val::Typed(t))
                }
                None => self.unchecked_val(n, "a generic function as a value"),
            },
            _ => self.emit_not_a_value(n, Some(e), 0, None),
        }
    }

    pub(super) fn int(&mut self, n: NodeId) -> Result<Val, Visit> {
        let at = self.tree.token(n).expect("a literal's token");
        match self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128() {
            Some(i) => Ok(Val::Int(i)),
            None => Ok(Val::BigInt(n)),
        }
    }

    /// Reads `n` and gives it the type `expected`: a literal takes it if it fits, a typed value must have it.
    pub(super) fn expect(&mut self, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        let v = self.value(n)?;
        self.fit(n, v, expected)
    }

    pub(super) fn fit(&mut self, n: NodeId, v: Val, expected: TypeId) -> Result<(), Visit> {
        // `where T == f32`: the body reads `T` as `f32`
        if self.instance.is_none()
            && self.s.types.has_param(expected)
            && let Some(pinned) = self.where_pinned(expected)?
        {
            return self.fit(n, v, pinned);
        }
        let err_ty = self.s.types.error();
        match v {
            // `never` (a `return`, a `break`) is any type; what a generic body defers is checked per instance
            Val::Typed(t)
                if t == expected
                    || t == err_ty
                    || expected == err_ty
                    || t == self.never()
                    || t == self.s.types.deferred()
                    || expected == self.s.types.deferred() =>
            {
                Ok(())
            }
            // a literal, or any value, where an error, generic body's binder, dependent, or deferred type goes: the instance checks it
            _ if expected == err_ty
                || expected == self.s.types.deferred()
                || matches!(self.s.types.get(expected), Type::Dependent { .. }) =>
            {
                self.side.set(n, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::Int(_) | Val::BigInt(_) | Val::Real(_) | Val::Char(_)
                if matches!(self.s.types.get(expected), Type::Param { .. }) =>
            {
                self.side.set(n, NodeState::Done, Some(expected));
                Ok(())
            }
            // only a key path written here is a function: one held in a value stays a key path
            Val::Typed(t) if self.keypath_coerces_to_fn(t, expected) => {
                self.keypath_as_fn(n, t);
                Ok(())
            }
            Val::Typed(t) if self.keypath_coerces_to_field_path(t, expected) => Ok(()),
            Val::Typed(t) if self.some_fn_coerces_to_fn(t, expected) => Ok(()),
            Val::Typed(t) if self.fn_coerces_to_once(t, expected) => {
                self.walk.once_fits.insert(n);
                Ok(())
            }
            Val::Typed(t)
                if self.closure_fits_some_fn(n, t, expected) || self.fn_or_closure_fits_thin_fn(n, t, expected) || self.contextless_fn_fits(n, t, expected) || self.closure_fits_contextless(n, t, expected) =>
            {
                let inner = self.unwrap_closure(n);
                self.side.set(inner, NodeState::Done, Some(expected));
                if inner != n {
                    self.side.set(n, NodeState::Done, Some(expected));
                }
                Ok(())
            }
            Val::Typed(t) if self.tree.kind(n) == K::Array => {
                if self.tensor_parts(expected).is_some()
                    || self.simd_fixed_parts(expected).is_some()
                    || self.array_parts(expected).is_some_and(|(e, _)| self.simd_fixed_parts(e).is_some())
                    || matches!(self.s.types.get(expected), Type::Param { .. })
                {
                    return self.fit_array(n, n, expected);
                }
                if let Some((elem, _)) = self.array_parts(t)
                    && (self.vec_elem(expected) == Some(elem) || self.slice_elem(expected) == Some(elem))
                {
                    if self.vec_elem(expected).is_some()
                        && let Some(from_slice) = self.s.vec_from_slice_entity()
                    {
                        self.header(from_slice)?;
                    }
                    self.side.set(n, NodeState::Done, Some(expected));
                    return Ok(());
                }
                if self.fit_view(n, t, expected, false)? {
                    return Ok(());
                }
                if self.fit_dyn(n, t, expected)? {
                    return Ok(());
                }
                self.emit_mismatch(n, expected, Some(t), None, None)
            }
            Val::Typed(_) if self.tree.kind(n) == K::Bool && matches!(self.s.types.get(expected), Type::Mask { .. }) => {
                self.side.set(n, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::Typed(t) => {
                if matches!(
                    (self.s.types.get(t), self.s.types.get(expected)),
                    (
                        Type::Tuple { elems: fe, names: fn_ },
                        Type::Tuple { elems: ee, names: en },
                    ) if fe.len() == ee.len()
                        && fn_ == en
                        && fe.iter().zip(ee.iter()).all(|(&a, &b)| self.fits(Val::Typed(a), b))
                ) {
                    self.side.set(n, NodeState::Done, Some(expected));
                    return Ok(());
                }
                if self.fit_view(n, t, expected, false)? {
                    return Ok(());
                }
                if self.fit_dyn(n, t, expected)? {
                    return Ok(());
                }
                // `Ptr(?)` where a `Ptr(T)` goes, the `?` a type each instance knows (a field of a local type of a
                // generic body): as a bare one is, it is left for the instance to check
                if self.instance.is_none() && self.unknown_within(t, expected) {
                    self.side.set(n, NodeState::Done, Some(expected));
                    return Ok(());
                }
                self.emit_mismatch(n, expected, Some(t), None, None)
            }
            Val::Member(name) => match self.variant_of(expected, name)? {
                Some(Ok(())) => {
                    self.side.set(n, NodeState::Done, Some(expected));
                    Ok(())
                }
                Some(Err(e)) => {
                    let (name, suggestion) = self.no_variant(e, name);
                    let ty = self.ty_name(expected);
                    self.problem(n, Problem::NoVariant { name, ty, suggestion })
                }
                None => {
                    let found = format!(".{}", self.s.stores.identifiers().get(name));
                    self.emit_mismatch(n, expected, None, Some(found), None)
                }
            },
            Val::Struct(lit) => {
                let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(lit).collect();
                self.fields(lit, expected, &inits)?;
                self.side.set(lit, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::KeyPath(kp) => self.fit_keypath(n, kp, expected),
            Val::Closure(c) => self.finish_closure(n, c, expected),
            Val::Block(b) => self.fit_block(n, b, expected),
            Val::Real(r) => match self.s.types.get(expected) {
                Type::Float { .. } | Type::Error => {
                    self.side.set(r, NodeState::Done, Some(expected));
                    let mut cur = n;
                    while cur != r && self.tree.kind(cur) == K::Paren {
                        self.side.set(cur, NodeState::Done, Some(expected));
                        cur = self.tree.child(cur, 0);
                    }
                    if cur != r {
                        self.side.set(cur, NodeState::Done, Some(expected));
                    }
                    Ok(())
                }
                _ => self.emit_mismatch(n, expected, None, Some("a float literal".into()), None),
            },
            Val::Char(ch) => match self.char_fits(ch, expected) {
                Some(true) => {
                    self.side.set(n, NodeState::Done, Some(expected));
                    Ok(())
                }
                Some(false) => {
                    let ty = self.ty_name(expected);
                    let p = Problem::DoesntFit { value: format!("'{}'", ch.escape_default()), ty }
                        .help("only ASCII characters (U+0000..=U+007F) fit in `u8`; use `char` for Unicode scalars");
                    self.problem(n, p)
                }
                None => self.emit_mismatch(n, expected, None, Some("a character literal".into()), None),
            },
            Val::Tuple(tuple) => self.fit_tuple(n, tuple, expected),
            Val::Array(array) => self.fit_array(n, array, expected),
            Val::Dict(dict) => self.fit_dict(n, dict, expected),
            Val::Interp(s) => self.fit_interp(n, s, expected),
            Val::DynCast(c) => self.fit_dyn_cast(n, c, expected),
            Val::Branch(br) => self.fit_branch(n, br, expected),
            Val::DeferredCall(c) => self.fit_deferred_call(n, c, expected),
            Val::Opaque(o) if !self.walk.by_result.is_empty() && self.walk.by_result.contains_key(&o) => {
                self.decide_by_result(o, expected)
            }
            Val::Opaque(o) => {
                self.side.set(o, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::Variant(call) => {
                let callee = self.tree.child(call, 0);
                let Some(name) = self.implicit_name(callee) else { return Err(Visit::Error) };
                self.payload_call(call, expected, callee, name)?;
                self.side.set(call, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::Int(i) => match self.literal_fits(i, expected) {
                Some(true) => {
                    self.side.set(n, NodeState::Done, Some(expected));
                    Ok(())
                }
                Some(false) => {
                    let ty = self.ty_name(expected);
                    let p = Problem::DoesntFit { value: i.to_string(), ty };
                    let p = match self.range_help(expected) {
                        Some(h) => p.help(h),
                        None => p,
                    };
                    self.problem(n, p)
                }
                None => self.emit_mismatch(n, expected, None, Some("an integer literal".into()), None),
            },
            Val::BigInt(lit) => match self.big_literal_fits(lit, expected) {
                Some(true) => {
                    self.side.set(n, NodeState::Done, Some(expected));
                    Ok(())
                }
                Some(false) => {
                    let ty = self.ty_name(expected);
                    let value = self.big_literal_text(lit);
                    let p = Problem::DoesntFit { value, ty };
                    let p = match self.range_help(expected) {
                        Some(h) => p.help(h),
                        None => p,
                    };
                    self.problem(n, p)
                }
                None => self.emit_mismatch(n, expected, None, Some("an integer literal".into()), None),
            },
        }
    }

    /// The candidate of the call `o` whose result is `expected` (return-type overloading): its resolution, its arguments
    /// fitted to its parameters.
    fn decide_by_result(&mut self, o: NodeId, expected: TypeId) -> Result<(), Visit> {
        let pending = self.walk.by_result.remove(&o).expect("checked");
        let Some((f, params, result)) = pending.fits.iter().find(|&&(_, _, r)| r == expected).cloned() else {
            let results: Vec<String> = pending.fits.iter().map(|&(_, _, r)| format!("`{}`", self.ty_name(r))).collect();
            let help = format!("it gives {}; none is `{}`", results.join(" or "), self.ty_name(expected));
            let what_str = self.format_callee(pending.what);
            self.side.set(o, NodeState::Poison, None);
            return self.problem(o, Problem::Mismatch { expected: self.ty_name(expected), found: format!("a call of {what_str}") }.help(help));
        };
        self.side.resolve(o, super::side::Resolution::Entity(f));
        self.check_callee(o, f)?;
        for (&(node, v), &ty) in pending.args.iter().zip(&params) {
            if !matches!(v, Val::Typed(t) if t == ty) {
                self.fit(node, v, ty)?;
            }
        }
        self.side.set(o, NodeState::Done, Some(result));
        Ok(())
    }

    /// True if `ty` is the core `char` Unicode scalar type.
    #[inline]
    /// The type of a byte literal (`b'a'`): `u8`.
    pub(super) fn u8_type(&self) -> TypeId {
        self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false })
    }

    /// Whether a byte literal's value `b` fits `ty`: a `u8`, or a refinement of one whose range holds it.
    pub(super) fn byte_fits(&self, b: u8, ty: TypeId) -> Option<bool> {
        match self.s.types.get(ty) {
            Type::Int { bits: 8, lanes: 1, signed: false, scalable: false } => Some(true),
            Type::Within { .. } => match crate::types::ty::within_range(self.s, ty) {
                Some((_, range, false)) if range.bits == 8 => Some(range.holds(u128::from(b))),
                _ => None,
            },
            Type::Error => Some(true),
            _ => None,
        }
    }

    pub(super) fn is_char_ty(&self, ty: TypeId) -> bool {
        matches!(
            self.s.types.get(ty),
            Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.char_type && args.is_empty()
        )
    }

    /// Whether the character literal `ch` fits `ty`: `Some(true)` for `char` or ASCII in `u8`,
    /// `Some(false)` for non-ASCII in `u8`, and `None` when `ty` takes no character literal.
    pub(super) fn char_fits(&self, ch: char, ty: TypeId) -> Option<bool> {
        if self.is_char_ty(ty) {
            return Some(true);
        }
        match self.s.types.get(ty) {
            Type::Int { bits: 8, lanes: 1, signed: false, scalable: false } => Some(ch.is_ascii()),
            Type::Within { .. } => match crate::types::ty::within_range(self.s, ty) {
                Some((_, range, false)) if range.bits == 8 => {
                    Some(ch.is_ascii() && range.holds(ch as u32 as u128))
                }
                _ => None,
            },
            Type::Error => Some(true),
            _ => None,
        }
    }

    /// Whether the integer literal `i` fits `ty`: none when `ty` takes no integer literal.
    pub(super) fn literal_fits(&self, i: i128, ty: TypeId) -> Option<bool> {
        match self.s.types.get(ty) {
            Type::Int { bits, signed, .. } => {
                let bits = u32::from(*bits);
                if bits >= 128 {
                    return Some(*signed || i >= 0);
                }
                let (lo, hi) = if *signed {
                    (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                } else {
                    (0, if bits == 127 { i128::MAX } else { (1i128 << bits) - 1 })
                };
                Some(lo <= i && i <= hi)
            }
            Type::Index { signed } => {
                let bits = self.s.rules.pointer_width.min(127);
                Some(if *signed {
                    -(1i128 << (bits - 1)) <= i && i < 1i128 << (bits - 1)
                } else {
                    0 <= i && i < 1i128 << bits
                })
            }
            Type::Within { .. } => match crate::types::ty::within_range(self.s, ty) {
                Some((_, range, signed)) => {
                    Some(crate::types::ty::i128_to_pattern(i, range.bits, signed).is_some_and(|p| range.holds(p)))
                }
                None => Some(true),
            },
            // a whole number fits a float when the float holds it exactly (`x: f32 = 3`; `16777217` is not an `f32`)
            Type::Float { format, .. } => {
                // significand digits, and the largest power of two the format reaches
                let (digits, max_exp) = match format {
                    FloatFormat::F16 => (11, 15),
                    FloatFormat::BF16 => (8, 127),
                    FloatFormat::F32 => (24, 127),
                    FloatFormat::F64 => (53, 1023),
                    FloatFormat::F128 => (113, 16383),
                };
                let m = i.unsigned_abs();
                Some(m == 0 || (m.ilog2() <= max_exp && (m >> m.trailing_zeros()).ilog2() < digits))
            }
            Type::Error => Some(true),
            _ => None,
        }
    }

    /// Extracts `(is_negative, literal_token)` from a `K::Int` or negated `K::Prefix` `-K::Int` / `-K::Suffixed(K::Int, _)`.
    pub(super) fn big_literal_parts(&self, lit: NodeId) -> Option<(bool, dark_lang_common::lexer::token_buffer::TokenIndex)> {
        let t = self.tree;
        match t.kind(lit) {
            K::Int => Some((false, t.token(lit)?)),
            K::Prefix => {
                let operand = t.nodes(lit).next()?;
                let int_node = if t.kind(operand) == K::Suffixed { t.child(operand, 0) } else { operand };
                (t.kind(int_node) == K::Int).then(|| (true, t.token(int_node))).and_then(|(neg, tok)| Some((neg, tok?)))
            }
            _ => None,
        }
    }

    /// Whether an arbitrary-precision integer literal (`> i128`) fits `ty`.
    pub(super) fn big_literal_fits(&self, lit: NodeId, ty: TypeId) -> Option<bool> {
        let (neg, at) = self.big_literal_parts(lit)?;
        let mag = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at));
        let mag_bits = mag.significant_bits();
        let is_pow2 = mag.count_ones() == Some(1);
        match self.s.types.get(ty) {
            Type::Int { bits, signed, .. } => {
                Some(crate::types::ty::big_int_fits(mag_bits, is_pow2, neg, u32::from(*bits), *signed))
            }
            Type::Index { signed } => {
                Some(crate::types::ty::big_int_fits(mag_bits, is_pow2, neg, self.s.rules.pointer_width, *signed))
            }
            Type::Within { .. } => match crate::types::ty::within_range(self.s, ty) {
                Some((_, range, signed)) => {
                    if !neg && !signed && range.bits == 128 && let Some(u) = mag.to_u128() {
                        Some(range.holds(u))
                    } else {
                        Some(false)
                    }
                }
                None => Some(true),
            },
            Type::Error => Some(true),
            _ => None,
        }
    }

    /// Decimal text of a `Val::BigInt` literal (including leading `-` if negated) for diagnostics.
    pub(super) fn big_literal_text(&self, lit: NodeId) -> String {
        let Some((neg, at)) = self.big_literal_parts(lit) else {
            return self.text(lit);
        };
        let mag = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at));
        if neg { format!("-{mag}") } else { mag.to_string() }
    }

    /// True when `found` is `Type::SomeFn` and `expected` is fat `Type::Fn` (or `fn.once`) with matching signature
    /// (concrete value closure coercing to a non-escaping 16-byte borrowed `fn(...)` view).
    pub(super) fn some_fn_coerces_to_fn(&self, found: TypeId, expected: TypeId) -> bool {
        match (self.s.types.get(found), self.s.types.get(expected)) {
            (Type::SomeFn { params: fp, result: fr, .. }, Type::Fn { params: ep, result: er, thin: false, contextless: false, .. }) => {
                fp == ep && fr == er
            }
            _ => false,
        }
    }

    /// True when `found` is a multi-call `fn(...)` or `fn.thin(...)` and `expected` is `fn.once(...)`
    /// with matching signature and context mode (one-way coercion: `fn.thin` -> `fn` -> `fn.once`).
    pub(super) fn fn_coerces_to_once(&self, found: TypeId, expected: TypeId) -> bool {
        match (self.s.types.get(found), self.s.types.get(expected)) {
            (
                Type::Fn { params: fp, result: fr, modes: fm, contextless: fc, once: false, .. },
                Type::Fn { params: ep, result: er, modes: em, thin: false, contextless: ec, once: true },
            ) => fp == ep && fr == er && fm == em && fc == ec,
            _ => false,
        }
    }

    /// True when `n` is a plain named function or a closure expression already typed as `fn(...)`
    /// that can narrow to a thin function pointer `fn.thin(...)` with matching signature
    /// (capturing closures are subsequently rejected in `modes.rs`).
    pub(super) fn fn_or_closure_fits_thin_fn(&self, n: NodeId, found: TypeId, expected: TypeId) -> bool {
        let is_plain_fn = matches!(
            self.side.res(n),
            Resolution::Entity(e) if matches!(self.s.entities.get(e).kind, EntityKind::Function(_))
        );
        let is_closure_lit = matches!(self.tree.kind(n), K::Closure | K::MoveClosure | K::Fn | K::Block);
        if !is_plain_fn && !is_closure_lit {
            return false;
        }
        match (self.s.types.get(found), self.s.types.get(expected)) {
            (
                Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: a, once: false },
                Type::Fn { params: ep, result: er, modes: em, thin: true, contextless: b, once: false },
            ) => fp == ep && fr == er && fm == em && a == b,
            _ => false,
        }
    }

    /// True when `n` is a closure literal with its types written, wanted as a `@contextless fn(...)` (or `fn.thin` / `fn.once`): what
    /// it does is the same, so it is given that type, and whether it may do it without a context is checked as for a
    /// contextless function.
    pub(super) fn closure_fits_contextless(&self, n: NodeId, found: TypeId, expected: TypeId) -> bool {
        matches!(self.tree.kind(n), K::Closure | K::MoveClosure | K::Fn | K::Block)
            && match (self.s.types.get(found), self.s.types.get(expected)) {
                (
                    Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: false, once: fo },
                    Type::Fn { params: ep, result: er, modes: em, contextless: true, once: eo, .. },
                ) => fp == ep && fr == er && fm == em && (*eo || !*fo),
                _ => false,
            }
    }

    /// True when `n` names a `@contextless` function and a `fn(...)` (or `fn.once(...)`) with the context is wanted: it is wrapped in one
    /// that takes the context and drops it. A value of the contextless type has no such wrapper, and nor has a
    /// `fn.thin`, which is the function's own address.
    pub(super) fn contextless_fn_fits(&self, n: NodeId, found: TypeId, expected: TypeId) -> bool {
        let is_named = matches!(
            self.side.res(n),
            Resolution::Entity(e) if matches!(self.s.entities.get(e).kind, EntityKind::Function(_))
        );
        is_named
            && match (self.s.types.get(found), self.s.types.get(expected)) {
                (
                    Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: true, once: false },
                    Type::Fn { params: ep, result: er, modes: em, thin: false, contextless: false, .. },
                ) => fp == ep && fr == er && fm == em,
                _ => false,
            }
    }

    /// True when `n` is a closure expression already typed as `Type::Fn` (e.g. with explicit parameter types)
    /// being returned from the function `owner` whose opaque return type is `Type::SomeFn { owner, .. }`.
    pub(super) fn closure_fits_some_fn(&self, n: NodeId, found: TypeId, expected: TypeId) -> bool {
        if !matches!(self.tree.kind(n), K::Closure | K::MoveClosure | K::Fn | K::Block) {
            return false;
        }
        match (self.s.types.get(found), self.s.types.get(expected)) {
            (
                Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: false, .. },
                Type::SomeFn { owner, params: ep, result: er, modes: em, .. },
            ) => *owner == self.me && fp == ep && fr == er && fm == em,
            _ => false,
        }
    }

    /// Maximum number of transitive `View` hops (e.g. `Vec -> Slice -> TensorView`).
    pub(super) const MAX_VIEW_STEPS: usize = 5;

    /// Fast candidate check: can `concrete` coerce to `expected` via transitive `View`/`ViewMut`
    /// (up to [`Self::MAX_VIEW_STEPS`] hops), safe `Deref`/`DerefMut`, or a safe `Deref` chain
    /// followed by transitive `View`/`ViewMut`?
    pub(super) fn view_coerces_candidate(&self, concrete: TypeId, expected: TypeId, mutable: bool) -> bool {
        if concrete == expected || self.is_open(expected) || self.is_open(concrete) {
            return false;
        }
        let has_view_chain = |start: TypeId| -> bool {
            let mut visited = SmallVec::<[TypeId; 8]>::new();
            visited.push(start);
            let mut frontier = SmallVec::<[TypeId; 8]>::new();
            frontier.push(start);
            for _ in 0..Self::MAX_VIEW_STEPS {
                let mut next = SmallVec::<[TypeId; 8]>::new();
                for cur_ty in frontier {
                    let direct: SmallVec<[(TypeId, EntityId, Option<u16>); 4]> =
                        if let Some(views) = self.caches.view_coercions.get(&(self.walk.file, cur_ty, mutable)) {
                            views.iter().copied().collect()
                        } else {
                            let mut folder = Folder::new(self.s, self.stages);
                            match crate::types::traits::view_coercions_of(&mut folder, self.walk.file, cur_ty, mutable) {
                                Ok(views) => views.into_iter().collect(),
                                Err(_) => continue,
                            }
                        };
                    for (target, _, _) in direct {
                        if target == expected {
                            return true;
                        }
                        if !visited.contains(&target) {
                            visited.push(target);
                            next.push(target);
                        }
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
            false
        };
        if has_view_chain(concrete) {
            return true;
        }
        // Walk safe `Deref` / `DerefMut` chain (never `UnsafeDeref`!).
        let mut cur = concrete;
        for _ in 0..super::DEREF_STEPS {
            let step = if let Some(&cached) = self.caches.deref_steps.get(&(self.walk.file, cur)) {
                cached
            } else {
                let mut folder = Folder::new(self.s, self.stages);
                crate::types::traits::deref_step_of(&mut folder, self.walk.file, cur).ok().flatten()
            };
            let Some(step) = step else { break };
            if step.is_unsafe || (mutable && !step.can_mut) {
                break;
            }
            cur = step.target;
            if cur == expected || has_view_chain(cur) {
                return true;
            }
        }
        false
    }

    /// Ensures any transitive `View` / `ViewMut` (up to [`Self::MAX_VIEW_STEPS`] hops) and safe
    /// `Deref` / `DerefMut` extension headers matching `ty` are ready and cached before overload matching.
    pub(super) fn prewarm_view_headers(&mut self, ty: TypeId, mutable: bool) -> Result<(), Visit> {
        if self.is_open(ty)
            || ty == self.s.types.error()
            || ty == self.s.types.never()
            || ty == self.s.types.type_type()
        {
            return Ok(());
        }
        let mut cur = ty;
        for step_idx in 0..=super::DEREF_STEPS {
            if self.s.well_known.view.is_some() {
                let mut visited = SmallVec::<[TypeId; 8]>::new();
                visited.push(cur);
                let mut frontier = SmallVec::<[TypeId; 8]>::new();
                frontier.push(cur);
                for _ in 0..Self::MAX_VIEW_STEPS {
                    let mut next = SmallVec::<[TypeId; 8]>::new();
                    for vty in frontier {
                        let key = (self.walk.file, vty, mutable);
                        if !self.caches.view_coercions.contains_key(&key) {
                            let res = {
                                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                                crate::types::traits::view_coercions_of(&mut folder, self.walk.file, vty, mutable)
                            };
                            match res {
                                Ok(views) => {
                                    self.caches.view_coercions.insert(key, views);
                                }
                                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                Err(_) => {}
                            }
                        }
                        if let Some(views) = self.caches.view_coercions.get(&key) {
                            for &(target, _, _) in views {
                                if !visited.contains(&target) {
                                    visited.push(target);
                                    next.push(target);
                                }
                            }
                        }
                    }
                    if next.is_empty() {
                        break;
                    }
                    frontier = next;
                }
            }
            if step_idx == super::DEREF_STEPS {
                break;
            }
            let Some(step) = self.deref_step(cur)? else { break };
            if step.is_unsafe || (mutable && !step.can_mut) {
                break;
            }
            cur = step.target;
        }
        Ok(())
    }

    fn direct_views_of(
        &mut self,
        concrete: TypeId,
        mutable: bool,
    ) -> Result<SmallVec<[(TypeId, EntityId, Option<u16>); 4]>, Visit> {
        if self.s.well_known.view.is_none() {
            return Ok(SmallVec::new());
        }
        let key = (self.walk.file, concrete, mutable);
        if let Some(views) = self.caches.view_coercions.get(&key) {
            return Ok(views.iter().copied().collect());
        }
        let res = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            crate::types::traits::view_coercions_of(&mut folder, self.walk.file, concrete, mutable)
        };
        match res {
            Ok(views) => {
                let out: SmallVec<[(TypeId, EntityId, Option<u16>); 4]> = views.iter().copied().collect();
                self.caches.view_coercions.insert(key, views);
                Ok(out)
            }
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(SmallVec::new()),
        }
    }

    /// Shortest-path BFS over `View` / `ViewMut` edges from `concrete` to `expected` (up to [`Self::MAX_VIEW_STEPS`] hops).
    fn lookup_view_chain(
        &mut self,
        concrete: TypeId,
        expected: TypeId,
        mutable: bool,
    ) -> Result<Option<SmallVec<[super::side::ViewStep; 2]>>, Visit> {
        if self.s.well_known.view.is_none() {
            return Ok(None);
        }
        let mut visited = SmallVec::<[TypeId; 8]>::new();
        visited.push(concrete);
        let mut frontier: Vec<(TypeId, SmallVec<[super::side::ViewStep; 2]>)> =
            vec![(concrete, SmallVec::new())];
        for _ in 0..Self::MAX_VIEW_STEPS {
            let mut next = Vec::new();
            for (cur_ty, path) in frontier {
                let views = self.direct_views_of(cur_ty, mutable)?;
                for (target, method, mode_binder) in views {
                    let mut next_path = path.clone();
                    next_path.push(super::side::ViewStep {
                        method,
                        mode_binder,
                        target_ty: target,
                    });
                    if target == expected {
                        return Ok(Some(next_path));
                    }
                    if !visited.contains(&target) {
                        visited.push(target);
                        next.push((target, next_path));
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        Ok(None)
    }

    /// Attempts to coerce `concrete` at CST node `record_at` to `expected` via transitive `View`,
    /// safe `Deref`, or a safe `Deref` chain followed by transitive `View`.
    pub(super) fn fit_view(
        &mut self,
        record_at: NodeId,
        concrete: TypeId,
        expected: TypeId,
        mutable: bool,
    ) -> Result<bool, Visit> {
        if concrete == expected || self.is_open(expected) || self.is_open(concrete) {
            return Ok(false);
        }
        if let Some(view_steps) = self.lookup_view_chain(concrete, expected, mutable)? {
            for step in &view_steps {
                self.header(step.method)?;
            }
            self.side.set_view_coerce(
                record_at,
                super::side::ViewCoerce {
                    deref_steps: SmallVec::new(),
                    view_steps,
                    target_ty: expected,
                    mutable,
                },
            );
            return Ok(true);
        }
        // Try safe `Deref` chain (and optional trailing transitive `View`).
        // `@unsafe deref` (`Ptr(T)`) never coerces implicitly at call sites.
        let mut cur = concrete;
        let mut deref_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
        for _ in 0..super::DEREF_STEPS {
            let Some(step) = self.deref_step(cur)? else { break };
            if step.is_unsafe || (mutable && !step.can_mut) {
                break;
            }
            deref_steps.push(step.action(if mutable {
                super::side::DerefUseMode::Mut
            } else {
                super::side::DerefUseMode::Read
            }));
            cur = step.target;
            if cur == expected {
                self.side.set_view_coerce(
                    record_at,
                    super::side::ViewCoerce {
                        deref_steps,
                        view_steps: SmallVec::new(),
                        target_ty: expected,
                        mutable,
                    },
                );
                return Ok(true);
            }
            if let Some(view_steps) = self.lookup_view_chain(cur, expected, mutable)? {
                for step in &view_steps {
                    self.header(step.method)?;
                }
                self.side.set_view_coerce(
                    record_at,
                    super::side::ViewCoerce {
                        deref_steps,
                        view_steps,
                        target_ty: expected,
                        mutable,
                    },
                );
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Returns `true` when `ty` is `Slice(E)` (or raw `MemRef`).
    pub(crate) fn is_slice_ty(s: &crate::session::Session, ty: TypeId) -> bool {
        matches!(s.types.get(ty), Type::MemRef { .. })
            || matches!(s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == s.well_known.slice)
    }

    /// Whether `ty` is a fixed array.
    pub(crate) fn is_array_ty(s: &crate::session::Session, ty: TypeId) -> bool {
        matches!(s.types.get(ty), Type::Array { .. })
            || matches!(s.types.get(ty), Type::Nominal { entity, .. } if Some(*entity) == s.well_known.fixed_array)
    }

    /// Returns `true` when `found` is `Slice(Uninit(E))` and `expected` is `Slice(E)`.
    pub(crate) fn is_uninit_slice_of(s: &crate::session::Session, found: TypeId, expected: TypeId) -> bool {
        let Some(slice_ent) = s.well_known.slice else { return false };
        let Some(uninit_ent) = s.well_known.uninit else { return false };
        let Type::Nominal { entity: ee, args: ea } = s.types.get(expected) else { return false };
        if *ee != slice_ent {
            return false;
        }
        let Some(CtValue::Type(exp_elem)) = ea.first() else { return false };
        let Type::Nominal { entity: fe, args: fa } = s.types.get(found) else { return false };
        if *fe != slice_ent {
            return false;
        }
        let Some(CtValue::Type(found_elem)) = fa.first() else { return false };
        matches!(
            s.types.get(*found_elem),
            Type::Nominal { entity: ue, args: ua }
                if *ue == uninit_ent && matches!(ua.first(), Some(CtValue::Type(inner)) if *inner == *exp_elem)
        )
    }

    /// Mode-aware version of `fits`: allows `ViewMut(ty)` for `Mode::Inout` (and `Mode::Out` slices),
    /// `Slice(Uninit(T)) -> out []T`, and `View(ty)` for `Mode::Default | Mode::In`.
    pub(super) fn fits_for_mode(&self, v: Val, ty: TypeId, mode: crate::types::header::Mode) -> bool {
        if self.fits(v, ty) {
            return true;
        }
        if let Val::Typed(t) = v {
            if mode == crate::types::header::Mode::Out && Self::is_slice_ty(self.s, ty) {
                return Self::is_uninit_slice_of(self.s, t, ty) || self.view_coerces_candidate(t, ty, true);
            }
            let mutable = mode == crate::types::header::Mode::Inout;
            if matches!(mode, crate::types::header::Mode::Default | crate::types::header::Mode::In | crate::types::header::Mode::Inout) {
                return self.view_coerces_candidate(t, ty, mutable);
            }
        }
        false
    }

    /// Mode-aware version of `fits_ignoring_int_range`.
    pub(super) fn fits_ignoring_int_range_for_mode(&self, v: Val, ty: TypeId, mode: crate::types::header::Mode) -> bool {
        if self.fits_ignoring_int_range(v, ty) {
            return true;
        }
        if let Val::Typed(t) = v {
            if mode == crate::types::header::Mode::Out && Self::is_slice_ty(self.s, ty) {
                return Self::is_uninit_slice_of(self.s, t, ty) || self.view_coerces_candidate(t, ty, true);
            }
            let mutable = mode == crate::types::header::Mode::Inout;
            if matches!(mode, crate::types::header::Mode::Default | crate::types::header::Mode::In | crate::types::header::Mode::Inout) {
                return self.view_coerces_candidate(t, ty, mutable);
            }
        }
        false
    }

    /// Whether `v` fits `ty`, with nothing recorded: how an overload is tried.
    pub(super) fn fits(&self, v: Val, ty: TypeId) -> bool {
        let err_ty = self.s.types.error();
        match v {
            _ if ty == self.s.types.deferred() => true,
            Val::Typed(t) => {
                t == ty
                    || t == err_ty
                    || ty == err_ty
                    || t == self.never()
                    || t == self.s.types.deferred()
                    || self.keypath_coerces_to_fn(t, ty)
                    || self.keypath_coerces_to_field_path(t, ty)
                    || self.some_fn_coerces_to_fn(t, ty)
                    || self.fn_coerces_to_once(t, ty)
                    || matches!(
                        (self.s.types.get(t), self.s.types.get(ty)),
                        (
                            Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: false, .. },
                            Type::SomeFn { owner, params: ep, result: er, modes: em, .. },
                        ) if *owner == self.me && fp == ep && fr == er && fm == em
                    )
                    || matches!(
                        (self.s.types.get(t), self.s.types.get(ty)),
                        (
                            Type::Fn { params: fp, result: fr, modes: fm, thin: false, contextless: a, once: false },
                            Type::Fn { params: ep, result: er, modes: em, thin: true, contextless: b, once: false },
                        ) if fp == ep && fr == er && a == b
                    )
                    || matches!(
                        (self.s.types.get(t), self.s.types.get(ty)),
                        (
                            Type::Tuple { elems: fe, names: fn_ },
                            Type::Tuple { elems: ee, names: en },
                        ) if fe.len() == ee.len()
                            && fn_ == en
                            && fe.iter().zip(ee.iter()).all(|(&a, &b)| self.fits(Val::Typed(a), b))
                    )
                    || self.dyn_coerces_candidate(t, ty)
            }
            Val::Int(_) | Val::BigInt(_) | Val::Real(_) | Val::Char(_)
                if matches!(self.s.types.get(ty), Type::Param { .. }) =>
            {
                true
            }
            Val::Real(_) => matches!(self.s.types.get(ty), Type::Float { .. }),
            Val::Char(ch) => self.char_fits(ch, ty) == Some(true),
            Val::Tuple(n) => self.tuple_shape_fits(n, ty),
            Val::Array(n) => {
                self.array_parts(ty).or_else(|| self.simd_fixed_parts(ty)).is_some_and(|(_, len)| len as usize == self.tree.nodes(n).count())
                    || self.vec_elem(ty).is_some()
                    || self.slice_elem(ty).is_some()
            }
            Val::Dict(_) => self.dict_parts(ty).is_some(),
            Val::Interp(_) => self.interp_target(ty),
            Val::Opaque(_) => true,
            Val::Int(i) => self.literal_fits(i, ty) == Some(true),
            Val::BigInt(lit) => self.big_literal_fits(lit, ty) == Some(true),
            Val::Member(name) => match self.s.types.get(ty) {
                Type::Nominal { entity, .. } => matches!(
                    self.s.entities.header(*entity),
                    Some(Header::Enum(h)) if h.variants.iter().any(|v| v.name == name && v.payload.is_empty())
                ),
                _ => false,
            },
            Val::Struct(_) => matches!(
                self.s.types.get(ty),
                Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Struct
            ),
            Val::KeyPath(kp) => self.keypath_fits(kp, ty),
            Val::DynCast(c) => self.dyn_cast_fits(c, ty),
            Val::Branch(br) => self.branch_fits(br, ty),
            Val::DeferredCall(c) => self.deferred_call_fits(c, ty),
            Val::Closure(c) => match self.s.types.get(ty) {
                Type::Fn { params, .. } | Type::SomeFn { params, .. } => self.closure_arity_fits(c, params.len()),
                _ => false,
            },
            Val::Block(b) => self.block_fits(b, ty),
            Val::Variant(call) => {
                let Some(name) = self.implicit_name(self.tree.child(call, 0)) else { return false };
                let args = self.tree.nodes(call).count() - 1;
                match self.s.types.get(ty) {
                    Type::Nominal { entity, .. } => matches!(
                        self.s.entities.header(*entity),
                        Some(Header::Enum(h)) if h.variants.iter().any(|v| v.name == name && v.payload.len() == args)
                    ),
                    _ => false,
                }
            }
        }
    }

    /// Whether `v` fits `ty` if any `Val::Int` were replaced by an arbitrary in-range integer (used to verify
    /// monomorphic int-literal operator cache soundness).
    #[inline]
    pub(super) fn fits_ignoring_int_range(&self, v: Val, ty: TypeId) -> bool {
        match v {
            Val::Int(_) | Val::BigInt(_) => {
                ty == self.s.types.deferred()
                    || matches!(self.s.types.get(ty), Type::Param { .. })
                    || self.literal_fits(0, ty).is_some()
            }
            Val::DeferredCall(c) => {
                ty == self.s.types.deferred()
                    || matches!(self.s.types.get(ty), Type::Param { .. })
                    || self.deferred_call_fits_ignoring_range(c, ty)
            }
            _ => self.fits(v, ty),
        }
    }

    /// A value with no type to take: a literal takes the library's default.
    pub(super) fn settle(&mut self, n: NodeId, v: Val) -> Result<TypeId, Visit> {
        match v {
            Val::Typed(t) => Ok(t),
            Val::Int(_) | Val::BigInt(_) => {
                let t = self.default_int_for(v)?;
                self.fit(n, v, t)?;
                Ok(t)
            }
            Val::Member(name) => {
                let name = format!(".{}", self.s.stores.identifiers().get(name));
                self.problem(n, Problem::NeedsType(name))
            }
            Val::Struct(lit) => {
                // a base that is no struct, with nothing else to say what the literal is: say that, not that it has no type
                let tree = self.tree;
                if let Some(base) = tree.nodes(lit).find(|&i| tree.kind(i) == K::StructBase).map(|i| tree.child(i, 0))
                    && let Ok(Val::Typed(found)) = self.value(base)
                {
                    let found = self.ty_name(found);
                    return self.problem(base, Problem::Mismatch { expected: "a struct".into(), found });
                }
                self.problem(n, Problem::NeedsType(".{ }".into()))
            }
            Val::KeyPath(kp) => self.problem(n, Problem::NeedsType(self.text(kp))),
            Val::DynCast(c) => self.settle_dyn_cast(n, c),
            Val::Branch(br) => self.settle_branch(n, br),
            Val::DeferredCall(c) => self.settle_deferred_call(n, c),
            Val::Variant(call) => {
                let callee = self.tree.child(call, 0);
                let shown = match self.implicit_name(callee) {
                    Some(id) => format!(".{}(...)", self.s.stores.identifiers().get(id)),
                    None => ".(...)".into(),
                };
                self.problem(n, Problem::NeedsType(shown))
            }
            Val::Real(_) => {
                let t = self.default_type(DefaultType::Float)?;
                self.fit(n, v, t)?;
                Ok(t)
            }
            Val::Char(_) => {
                let t = self.default_type(DefaultType::Char)?;
                self.fit(n, v, t)?;
                Ok(t)
            }
            Val::Tuple(tuple) => self.settle_tuple(tuple),
            Val::Opaque(o) if !self.walk.by_result.is_empty() && self.walk.by_result.contains_key(&o) => {
                let pending = self.walk.by_result.remove(&o).expect("checked");
                let what_str = self.format_callee(pending.what);
                let results: Vec<String> = pending.fits.iter().map(|&(_, _, r)| format!("`{}`", self.ty_name(r))).collect();
                let shown: Vec<String> = pending.fits.iter().map(|&(f, ..)| format!("    {}", self.signature(f))).collect();
                let help = format!(
                    "say which: `{}.({})`, or `x: {} = ...`; the overloads are\n{}",
                    what_str.trim_matches('`'),
                    self.ty_name(pending.fits[0].2),
                    self.ty_name(pending.fits[0].2),
                    shown.join("\n")
                );
                self.side.set(o, NodeState::Poison, None);
                self.problem(o, Problem::AmbiguousResult(what_str, results.join(" or ")).help(help))
            }
            Val::Opaque(_) => {
                let help = "the compiler says nothing of its type here: write it, `x: T = ...`";
                self.problem(n, Problem::NeedsType("this value".into()).help(help))
            }
            Val::Array(array) => self.settle_array(n, array),
            Val::Dict(dict) => self.settle_dict(n, dict),
            Val::Interp(_) => {
                let default_kind = if self.is_comptime_interp_ctx() && self.s.well_known.default_string.is_some() {
                    DefaultType::String
                } else {
                    DefaultType::Interp
                };
                let t = self.default_type(default_kind)?;
                self.fit(n, v, t)?;
                Ok(t)
            }
            Val::Closure(c) => self.settle_closure(n, c),
            Val::Block(b) => self.settle_block(b),
        }
    }

    // MARK: Statements

    /// True if `n` refers to an already-established memory place (local, parameter, global, field, index, deref)
    /// rather than a fresh in-place construction expression (`Type.{ ... }`, `.{ ... }`, constructor call).
    pub(super) fn is_existing_place(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        match t.kind(n) {
            K::Name | K::Member | K::Index => true,
            K::Postfix => t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.dot_star),
            _ => false,
        }
    }

    /// Rejects moving or copying an already-initialized `Pinned` value (`b := p`, `b = p`, `Outer.{ f = p }`,
    /// `return p`, or passing `p` to a `move` parameter). In-place construction (`p := Pinned.{ ... }`,
    /// `Outer.{ f = .{ ... } }`) and passing by `in` / `inout` reference remain allowed.
    pub(super) fn check_not_pinned_move(&mut self, value_node: NodeId, ty: TypeId) -> Result<(), Visit> {
        if crate::types::header::is_pinned(self.s, ty) && self.is_existing_place(value_node) {
            let name = self.ty_name(ty);
            return self.problem(value_node, Problem::PinnedMove(name));
        }
        Ok(())
    }

    /// True if `n` names a `move` parameter of the current function (forwarding an unaddressed `move` parameter
    /// to another `move` parameter or `Ptr.write` is valid in-place forwarding for `~Move` prvalues).
    fn is_own_move_param(&self, n: NodeId) -> bool {
        if self.tree.kind(n) != K::Name {
            return false;
        }
        match self.side.res(n) {
            Resolution::Param(idx) => self
                .header
                .params
                .get(idx as usize)
                .is_some_and(|p| p.mode == crate::types::header::Mode::Move),
            Resolution::Local(decl) if self.tree.kind(decl) == K::Param => {
                let Some(tok) = self.tree.token(n) else { return false };
                let id = self.tokens.get_identifier(tok);
                self.header.params.iter().any(|p| p.mode == crate::types::header::Mode::Move && p.name == id)
            }
            _ => false,
        }
    }

    /// Rejects passing an existing `~Move` place to a `move` parameter; fresh prvalues (e.g. `Arc.new(Mutex.new(0))`)
    /// and forwarded `move` parameters are auto-promoted to in-place initialization without moving any previously
    /// addressed object.
    pub(super) fn check_param_not_pinned_move(
        &mut self,
        arg_node: NodeId,
        mode: crate::types::header::Mode,
        ty: TypeId,
    ) -> Result<(), Visit> {
        if mode == crate::types::header::Mode::Move && crate::types::header::is_pinned(self.s, ty) {
            let mut inner = arg_node;
            if self.tree.kind(inner) == K::NamedArg {
                inner = self.tree.child(inner, 1);
            }
            if let Some((_, unwrapped)) = self.arg_mode_marker(inner) {
                inner = unwrapped;
            }
            if self.is_existing_place(inner) && !self.is_own_move_param(inner) {
                let name = self.ty_name(ty);
                return self.problem(arg_node, Problem::PinnedMove(name));
            }
        }
        Ok(())
    }

    /// Identifies a call-site mode marker (`&x`, `inout x`, `out x`, `in x`, `move x`) and returns `(marker, inner)`.
    pub(super) fn arg_mode_marker(&self, n: NodeId) -> Option<(CallArgMarker, NodeId)> {
        let t = self.tree;
        match t.kind(n) {
            K::Prefix if t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.amp) => {
                Some((CallArgMarker::Amp, t.child(n, 0)))
            }
            K::WithMode => {
                let id = self.tokens.get_identifier(t.token(n)?);
                let c = &self.s.common;
                let marker = if id == c.inout {
                    CallArgMarker::Inout
                } else if id == c.out {
                    CallArgMarker::Out
                } else if id == c.in_ {
                    CallArgMarker::In
                } else if id == c.move_ {
                    CallArgMarker::Move
                } else {
                    return None;
                };
                Some((marker, t.child(n, 0)))
            }
            _ => None,
        }
    }

    fn report_mode_outside_call<T>(&mut self, n: NodeId, marker: CallArgMarker) -> Result<T, Visit> {
        use dark_lang_diagnostics::basic::{Applicability, Confidence};
        let spelling = marker.spelling();
        let inner = self.tree.child(n, 0);
        let len = self.node_marker_len(n);
        let mut p = Problem::BadArgMode(format!("`{spelling}` can only be used on a call argument")).marker_len(len);
        let marker_tok = self.tree.token(n);
        let inner_span = self.tree.span(inner);
        let inner_start = inner_span.is_valid().then(|| inner_span.start_index());
        if marker == CallArgMarker::Amp {
            let place_like = matches!(self.tree.kind(inner), K::Name | K::Member | K::Index | K::Paren);
            if place_like {
                p = p.help(
                    "`&x` is a call-site argument marker, never a standalone value; use `Ptr.of(x)` for a `Ptr(T)` or remove `&` to read the value",
                );
                let n_span = self.tree.span(n);
                if n_span.is_valid() && inner_span.is_valid() {
                    let inner_src = crate::report::source_text(
                        self.tokens,
                        inner_span.start_index(),
                        inner_span.end_index(),
                    );
                    if !inner_src.contains('\n') && inner_src.len() <= 40 {
                        p = p.fixed(
                            crate::report::replace_span(
                                self.tokens,
                                n_span.start_index(),
                                n_span.end_index(),
                                &format!("Ptr.of({inner_src})"),
                                format!("take a pointer with `Ptr.of({inner_src})`"),
                            )
                            .with_confidence(Confidence::Medium)
                            .with_applicability(Applicability::MaybeIncorrect),
                        );
                    }
                }
                if let (Some(mt), Some(it)) = (marker_tok, inner_start)
                    && let Some(del) = crate::report::delete_prefix(self.tokens, mt, it, "remove `&`".into())
                {
                    p = p.fixed(
                        del.with_confidence(Confidence::Medium)
                            .with_applicability(Applicability::MaybeIncorrect),
                    );
                }
            } else {
                p = p.help(
                    "`&value` binds a temporary only on `in` call arguments, never as a standalone value; remove `&` to use the value directly, or bind to a local and use `Ptr.of(x)` for a `Ptr(T)`",
                );
                if let (Some(mt), Some(it)) = (marker_tok, inner_start)
                    && let Some(del) = crate::report::delete_prefix(self.tokens, mt, it, "remove `&`".into())
                {
                    p = p.fixed(
                        del.with_confidence(Confidence::High)
                            .with_applicability(Applicability::MachineApplicable),
                    );
                }
            }
        } else {
            p = p.help(format!(
                "`{spelling}` is a call-site argument mode marker and cannot be used as a value; remove `{spelling}`"
            ));
            if let (Some(mt), Some(it)) = (marker_tok, inner_start)
                && let Some(del) =
                    crate::report::delete_prefix(self.tokens, mt, it, format!("remove `{spelling}`"))
            {
                p = p.fixed(
                    del.with_confidence(Confidence::High)
                        .with_applicability(Applicability::MachineApplicable),
                );
            }
        }
        self.problem(n, p)
    }

    /// True if `n` is already an `inout` place (an `inout` parameter, an `inout` loop binder,
    /// an `-> inout T` projection call, a pointer dereference `p.*`, or a field/index projection
    /// of one), allowing Rust-like relaxed forwarding without repeating `&` / `inout`.
    fn is_relaxed_inout_place(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        loop {
            match t.kind(n) {
                K::Paren | K::Member | K::Index => n = t.child(n, 0),
                K::Postfix => {
                    return t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.dot_star);
                }
                K::Call => {
                    let res = match self.side.res(n) {
                        Resolution::None => self.side.res(t.child(n, 0)),
                        r => r,
                    };
                    if let Resolution::Entity(f) = res
                        && let Some(Header::Function(h)) = self.s.entities.header(f)
                    {
                        return h.result_mode == crate::types::header::Mode::Inout;
                    }
                    return false;
                }
                K::Name => {
                    let Some(at) = t.token(n) else { return false };
                    let id = self.tokens.get_identifier(at);
                    let Some(decl) = t.local(id, n) else { return false };
                    return match t.kind(decl) {
                        K::Param | K::VariadicParam => {
                            if let Some(idx) = self.param_nodes.iter().position(|&p| p == decl) {
                                self.header
                                    .params
                                    .get(idx)
                                    .is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                            } else {
                                t.kind(t.child(decl, 1)) == K::Mode
                                    && t.token(t.child(decl, 1))
                                        .is_some_and(|m| self.tokens.get_identifier(m) == self.s.common.inout)
                            }
                        }
                        K::PatBind => {
                            t.kind(t.child(decl, 0)) == K::Mode
                                && t.token(t.child(decl, 0)).is_some_and(|m| {
                                    let id = self.tokens.get_identifier(m);
                                    id == self.s.common.inout || id == self.s.common.amp
                                })
                        }
                        K::CaptureItem => {
                            let mode_node = t.child(decl, 0);
                            t.kind(mode_node) == K::Mode
                                && t.token(mode_node)
                                    .is_some_and(|m| matches!(self.tokens.get_token_text(m).as_ref(), "inout" | "&"))
                        }
                        _ => false,
                    };
                }
                _ => return false,
            }
        }
    }

    /// True if `n` lies inside the body of an enclosing closure (not just the outer function).
    pub(super) fn in_closure_body(&mut self, n: NodeId) -> bool {
        let mut cur = n;
        while let Some(p) = self.parent(cur) {
            if p.index() >= self.walk.end {
                break;
            }
            if self.is_inline_closure_expr(p) {
                return true;
            }
            cur = p;
        }
        false
    }

    /// True if `n` is an inline closure literal (`{ ... }`, `{ |x| ... }`, `move { ... }`, `fn(x) = ...`).
    pub(super) fn is_inline_closure_expr(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        match t.kind(n) {
            K::Closure | K::MoveClosure => true,
            K::Fn => t.kind(t.child(n, 4)) != K::None,
            K::Block => {
                self.walk.shorthand_blocks.contains_key(&n)
                    || self.walk.closure_ret.contains_key(&n)
                    || self.side.ty(n).is_some_and(|ty| matches!(self.s.types.get(ty), Type::Fn { .. } | Type::SomeFn { .. }))
            }
            _ => self.walk.curried_exprs.contains(&n),
        }
    }

    /// True if `n` is an `out` parameter (allowing relaxed forwarding `out` -> `out`).
    fn is_relaxed_out_place(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        if t.kind(n) == K::Name
            && let Some(at) = t.token(n)
            && let Some(decl) = t.local(self.tokens.get_identifier(at), n)
            && matches!(t.kind(decl), K::Param | K::VariadicParam)
        {
            if let Some(idx) = self.param_nodes.iter().position(|&p| p == decl) {
                return self
                    .header
                    .params
                    .get(idx)
                    .is_some_and(|p| p.mode == crate::types::header::Mode::Out);
            }
            return t.kind(t.child(decl, 1)) == K::Mode
                && t.token(t.child(decl, 1))
                    .is_some_and(|m| self.tokens.get_identifier(m) == self.s.common.out);
        }
        false
    }

    /// Fits a call argument `arg_node` against `expected`, unwrapping `in`/`move`/`&` call-site markers so
    /// soft literals (`in 42`, `&42`, `move .{ ... }`) record their concrete type on the inner expression too.
    pub(super) fn fit_call_arg(&mut self, arg_node: NodeId, v: Val, expected: TypeId) -> Result<(), Visit> {
        self.fit_call_arg_with_mode(arg_node, v, expected, crate::types::header::Mode::Default)
    }

    /// Mode-aware version of [`fit_call_arg`], enabling `ViewMut` coercion on `Mode::Inout` parameters.
    pub(super) fn fit_call_arg_with_mode(
        &mut self,
        arg_node: NodeId,
        v: Val,
        expected: TypeId,
        mode: crate::types::header::Mode,
    ) -> Result<(), Visit> {
        let expr = if self.tree.kind(arg_node) == K::NamedArg {
            self.tree.child(arg_node, 1)
        } else {
            arg_node
        };
        if self.tree.kind(expr) == K::ArgSplice {
            if self.fits_for_mode(v, expected, mode) {
                return Ok(());
            }
            let found = match v {
                Val::Typed(t) => self.ty_name(t),
                _ => "a spliced argument".into(),
            };
            return self.problem(expr, Problem::Mismatch { expected: self.ty_name(expected), found });
        }
        let is_out_slice = mode == crate::types::header::Mode::Out && Self::is_slice_ty(self.s, expected);
        if (mode == crate::types::header::Mode::Inout || is_out_slice)
            && let Val::Typed(t) = v
            && t != expected
        {
            if t == self.s.types.error()
                || expected == self.s.types.error()
                || t == self.never()
                || t == self.s.types.deferred()
                || expected == self.s.types.deferred()
                || matches!(self.s.types.get(expected), Type::Dependent { .. })
                || self.keypath_coerces_to_fn(t, expected)
                || self.keypath_coerces_to_field_path(t, expected)
                || self.some_fn_coerces_to_fn(t, expected)
                || self.fn_coerces_to_once(t, expected)
            {
                return Ok(());
            }
            if is_out_slice && Self::is_uninit_slice_of(self.s, t, expected) {
                if let Some(helper) = self.s.well_known.uninit_as_out_slice {
                    self.header(helper)?;
                }
                if let Some((CallArgMarker::Amp | CallArgMarker::Out, _)) = self.arg_mode_marker(expr) {
                    self.side.set(expr, NodeState::Done, Some(t));
                }
                return Ok(());
            }
            if self.fit_view(expr, t, expected, true)? {
                if let Some((CallArgMarker::Amp | CallArgMarker::Inout | CallArgMarker::Out, _)) = self.arg_mode_marker(expr) {
                    self.side.set(expr, NodeState::Done, Some(t));
                }
                return Ok(());
            }
            if mode == crate::types::header::Mode::Inout && self.fit_dyn_mut(expr, t, expected)? {
                return Ok(());
            }
            let (exp_name, found_name) = (self.ty_name(expected), self.ty_name(t));
            let help = self.view_coerces_candidate(t, expected, false).then(|| {
                let is_deref = self.deref_step(t).ok().flatten().is_some_and(|st| !st.is_unsafe && st.target == expected);
                if is_deref {
                    diag_msg!(
                        code(&found_name) " only supports read-only " code("Deref")
                        ", not " code("Deref(.inout)") " required for " code("inout")
                    )
                } else {
                    diag_msg!(
                        code(&found_name) " implements " code(format!("View({exp_name})"))
                        " (read-only), not " code(format!("View({exp_name}, .inout)")) " required for " code("inout")
                    )
                }
            });
            return self.emit_mismatch(expr, expected, Some(t), None, help);
        }
        // Upgrade `b.*` passed to a `move` parameter to `DerefUseMode::Move` when `b`'s `Deref` allows `.move`.
        if mode == crate::types::header::Mode::Move {
            let mut inner_node = expr;
            if let Some((CallArgMarker::Move, inner)) = self.arg_mode_marker(expr) {
                inner_node = inner;
            }
            while self.tree.kind(inner_node) == K::Paren {
                inner_node = self.tree.child(inner_node, 0);
            }
            if self.tree.kind(inner_node) == K::Postfix
                && self.tree.token(inner_node).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.dot_star)
                && let Some(op) = self.tree.nodes(inner_node).next()
                && let Ok(Val::Typed(op_ty)) = self.value(op)
                && let Ok(Some(step)) = self.deref_step(op_ty)
                && step.can_move
            {
                self.side.set_deref_plan(
                    inner_node,
                    super::side::DerefPlan {
                        steps: smallvec::smallvec![step.action(super::side::DerefUseMode::Move)],
                    },
                );
            }
        }
        if let Some((CallArgMarker::In | CallArgMarker::Move | CallArgMarker::Amp, inner)) = self.arg_mode_marker(expr) {
            self.fit(inner, v, expected)?;
            self.side.set(expr, NodeState::Done, Some(expected));
            return Ok(());
        }
        self.fit(expr, v, expected)
    }

    /// Enforces Hylo-style call-site mode markers with Rust-like relaxed forwarding:
    /// - `inout`: requires `&x` or `inout x` (on a mutable place), OR relaxed forwarding when `x` is already an `inout` place.
    /// - `out`: requires `&x` or `out x` (on a mutable place), OR relaxed forwarding when `x` is already an `out` parameter.
    /// - `in` / `Default`: accepts bare `x`, `in x`, or `&x` (including temporary rvalues like `&4`); rejects `inout x` / `out x` / `move x`.
    /// - `move`: accepts `move x` or bare `x`; rejects `&x` / `inout x` / `out x` / `in x`.
    /// Method receivers (`is_receiver = true`) remain implicit.
    pub(super) fn check_call_arg_mode(
        &mut self,
        call_node: NodeId,
        arg_node: NodeId,
        mode: crate::types::header::Mode,
        ty: TypeId,
        is_receiver: bool,
    ) -> Result<(), Visit> {
        use crate::types::header::Mode;
        use dark_lang_diagnostics::basic::{Applicability, Confidence};
        self.check_param_not_pinned_move(arg_node, mode, ty)?;
        // Defaulted parameter sentinel (`arg_node == call_node`), spliced pack (`..args`), or implicit method receiver (`a.push(1)`).
        if arg_node == call_node || self.tree.kind(arg_node) == K::ArgSplice {
            return Ok(());
        }
        if is_receiver {
            // If an `inout self` method is called on a call result (`m.index(0, 1).bump()`, `m.index(0).x.bump()`) or
            // through a `.*` (`h.ptr.*.bump()`), upgrade mode-polymorphic or mode-overloaded projections to `.inout`
            // (skipping synthetic `for`-loop checks where `call_node` is not a `K::Call`, and non-projection temporary
            // receivers).
            if mode == Mode::Inout
                && self.tree.kind(call_node) == K::Call
                && self.side.deref_plan(call_node).is_none()
            {
                let mut cur = arg_node;
                let mut elements = SmallVec::<[NodeId; 2]>::new();
                while matches!(self.tree.kind(cur), K::Paren | K::Member | K::Index) {
                    if self.tree.kind(cur) == K::Index {
                        elements.push(cur);
                    }
                    cur = self.tree.child(cur, 0);
                }
                // `v[i].items.push(x)` writes through `v[i]`: it takes the `[]` that returns `inout`
                // an element of a variable is written the way `v[i].x = y` writes it: the variable has to be writable
                let element_of_variable = !elements.is_empty() && self.tree.kind(cur) == K::Name;
                if element_of_variable || (!elements.is_empty() && self.is_relaxed_inout_place(arg_node)) {
                    for &n in elements.iter().rev() {
                        self.take_element_inout(n)?;
                    }
                }
                let derefs = self.tree.kind(cur) == K::Postfix && self.side.deref_plan(cur).is_some();
                if element_of_variable
                    || derefs
                    || (self.tree.kind(cur) == K::Call && self.call_can_upgrade_to_inout(cur)?)
                {
                    self.place_in(arg_node, super::record::PlaceCtx::Assign)?;
                }
            }
            return Ok(());
        }
        let expr = if self.tree.kind(arg_node) == K::NamedArg {
            self.tree.child(arg_node, 1)
        } else {
            arg_node
        };
        let marker = self.arg_mode_marker(expr);
        let arg_desc = |n: NodeId| -> (String, String) {
            if self.tree.kind(n) == K::Name {
                let s = self.text(n);
                (format!("`{s}`"), s)
            } else if let Some(s) = self.short_expr_text(n) {
                (format!("`{s}`"), s)
            } else {
                ("this argument".to_owned(), "x".to_owned())
            }
        };
        let param_loc = self.callee_param_span(call_node, arg_node);
        let param_check_loc = self.callee_param_loc(call_node, arg_node);
        let with_param_expected = |p: Problem, msg: &str| -> Problem {
            if let Some((ptok, plen)) = param_loc {
                p.expected_at(ptok, plen, msg)
            } else {
                p
            }
        };
        let expr_len = self.node_marker_len(expr);
        match (mode, marker) {
            (Mode::Inout, Some((CallArgMarker::Amp, inner))) => self
                .place_in(
                    inner,
                    super::record::PlaceCtx::AmpArg {
                        expr,
                        mode: Mode::Inout,
                        param_loc: param_check_loc,
                    },
                )
                .map(|_| ()),
            (Mode::Inout, Some((CallArgMarker::Inout, _))) => Ok(()),
            (Mode::Inout, None) => {
                if self.is_relaxed_inout_place(expr) {
                    self.place(expr)?;
                    return Ok(());
                }
                // Inline closure literals (`arr.forEach { sum = sum + $0 }`) are rvalue temporaries
                // that don't require `&` at the call site (named closure variables still require `&cb`).
                if self.is_inline_closure_expr(expr) {
                    return Ok(());
                }
                let (desc, sample) = arg_desc(expr);
                let mut p = Problem::BadArgMode(format!(
                    "`inout` argument {desc} must be marked with `&` or `inout`"
                ))
                .marker_len(expr_len);
                p = with_param_expected(p, "parameter declared `inout` here");
                if self.is_obvious_rvalue(expr) {
                    p = p
                        .plain_note("`inout` parameters require a mutable place; temporary values cannot be mutated")
                        .help(format!(
                            "bind `{sample}` to a local variable first (e.g. `tmp := {sample}`) and pass `&tmp`"
                        ));
                } else {
                    p = p.help(format!("write `&{sample}` or `inout {sample}` at the call site"));
                    let span = self.tree.span(expr);
                    if span.is_valid() {
                        let tok = span.start_index();
                        p = p
                            .fixed(
                                crate::report::insert_before(
                                    self.tokens,
                                    tok,
                                    "&",
                                    format!("mark {desc} with `&`"),
                                )
                                .with_confidence(Confidence::High)
                                .with_applicability(Applicability::MachineApplicable),
                            )
                            .fixed(
                                crate::report::insert_before(
                                    self.tokens,
                                    tok,
                                    "inout ",
                                    format!("mark {desc} with `inout`"),
                                )
                                .with_confidence(Confidence::Medium)
                                .with_applicability(Applicability::MachineApplicable),
                            );
                    }
                }
                self.problem(expr, p)
            }
            (Mode::Inout, Some((other, inner))) => {
                let (_, sample) = arg_desc(inner);
                let mut p = Problem::BadArgMode(format!(
                    "`inout` parameter expects `&` or `inout`, found `{}`",
                    other.spelling()
                ))
                .marker_len(expr_len)
                .help(format!("replace `{}` with `&` or `inout` (e.g. `&{sample}` or `inout {sample}`)", other.spelling()));
                p = with_param_expected(p, "parameter declared `inout` here");
                if let Some(mt) = self.tree.token(expr) {
                    let ispan = self.tree.span(inner);
                    if ispan.is_valid()
                        && let Some(fix) = crate::report::replace_prefix(
                            self.tokens,
                            mt,
                            ispan.start_index(),
                            "&",
                            format!("replace `{}` with `&`", other.spelling()),
                        )
                    {
                        p = p.fixed(
                            fix.with_confidence(Confidence::High)
                                .with_applicability(Applicability::MachineApplicable),
                        );
                    }
                    p = p.fixed(
                        crate::report::replace(
                            self.tokens,
                            mt,
                            "inout",
                            format!("replace `{}` with `inout`", other.spelling()),
                        )
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MachineApplicable),
                    );
                }
                self.problem(expr, p)
            }
            (Mode::Out, Some((CallArgMarker::Amp, inner))) => self
                .place_in(
                    inner,
                    super::record::PlaceCtx::AmpArg {
                        expr,
                        mode: Mode::Out,
                        param_loc: param_check_loc,
                    },
                )
                .map(|_| ()),
            (Mode::Out, Some((CallArgMarker::Out, _))) => Ok(()),
            (Mode::Out, None) => {
                if self.is_relaxed_out_place(expr) {
                    self.place(expr)?;
                    return Ok(());
                }
                let (desc, sample) = arg_desc(expr);
                let mut p = Problem::BadArgMode(format!(
                    "`out` argument {desc} must be marked with `&` or `out`"
                ))
                .marker_len(expr_len);
                p = with_param_expected(p, "parameter declared `out` here");
                if self.is_obvious_rvalue(expr) {
                    p = p
                        .plain_note("`out` parameters require an assignable place to initialize")
                        .help(format!(
                            "declare a local variable first (e.g. `dst: ...`) and pass `&dst`"
                        ));
                } else {
                    p = p.help(format!("write `&{sample}` or `out {sample}` at the call site"));
                    let span = self.tree.span(expr);
                    if span.is_valid() {
                        let tok = span.start_index();
                        p = p
                            .fixed(
                                crate::report::insert_before(
                                    self.tokens,
                                    tok,
                                    "&",
                                    format!("mark {desc} with `&`"),
                                )
                                .with_confidence(Confidence::High)
                                .with_applicability(Applicability::MachineApplicable),
                            )
                            .fixed(
                                crate::report::insert_before(
                                    self.tokens,
                                    tok,
                                    "out ",
                                    format!("mark {desc} with `out`"),
                                )
                                .with_confidence(Confidence::Medium)
                                .with_applicability(Applicability::MachineApplicable),
                            );
                    }
                }
                self.problem(expr, p)
            }
            (Mode::Out, Some((other, inner))) => {
                let (_, sample) = arg_desc(inner);
                let mut p = Problem::BadArgMode(format!(
                    "`out` parameter expects `&` or `out`, found `{}`",
                    other.spelling()
                ))
                .marker_len(expr_len)
                .help(format!("replace `{}` with `&` or `out` (e.g. `&{sample}` or `out {sample}`)", other.spelling()));
                p = with_param_expected(p, "parameter declared `out` here");
                if let Some(mt) = self.tree.token(expr) {
                    let ispan = self.tree.span(inner);
                    if ispan.is_valid()
                        && let Some(fix) = crate::report::replace_prefix(
                            self.tokens,
                            mt,
                            ispan.start_index(),
                            "&",
                            format!("replace `{}` with `&`", other.spelling()),
                        )
                    {
                        p = p.fixed(
                            fix.with_confidence(Confidence::High)
                                .with_applicability(Applicability::MachineApplicable),
                        );
                    }
                    p = p.fixed(
                        crate::report::replace(
                            self.tokens,
                            mt,
                            "out",
                            format!("replace `{}` with `out`", other.spelling()),
                        )
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MachineApplicable),
                    );
                }
                self.problem(expr, p)
            }
            (Mode::In | Mode::Default, None | Some((CallArgMarker::In | CallArgMarker::Amp, _))) => Ok(()),
            (Mode::In | Mode::Default, Some((other, inner))) => {
                let (_, sample) = arg_desc(inner);
                let mut p = Problem::BadArgMode(format!(
                    "read-only parameter does not accept `{}` marker",
                    other.spelling()
                ))
                .marker_len(expr_len)
                .help(format!(
                    "remove `{}` to pass `{sample}` by read-only borrow, or use `in {sample}` / `&{sample}`",
                    other.spelling()
                ));
                p = with_param_expected(p, "parameter is read-only (`in`) here");
                if let Some(mt) = self.tree.token(expr) {
                    let ispan = self.tree.span(inner);
                    if ispan.is_valid()
                        && let Some(fix) = crate::report::delete_prefix(
                            self.tokens,
                            mt,
                            ispan.start_index(),
                            format!("remove `{}`", other.spelling()),
                        )
                    {
                        p = p.fixed(
                            fix.with_confidence(Confidence::High)
                                .with_applicability(Applicability::MachineApplicable),
                        );
                    }
                    p = p.fixed(
                        crate::report::replace(
                            self.tokens,
                            mt,
                            "in",
                            format!("replace `{}` with `in`", other.spelling()),
                        )
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MaybeIncorrect),
                    );
                }
                self.problem(expr, p)
            }
            (Mode::Move, None | Some((CallArgMarker::Move, _))) => Ok(()),
            (Mode::Move, Some((other, inner))) => {
                let (_, sample) = arg_desc(inner);
                let mut p = Problem::BadArgMode(format!(
                    "`move` parameter does not accept `{}` marker",
                    other.spelling()
                ))
                .marker_len(expr_len)
                .help(format!(
                    "replace `{}` with `move`, or omit it to pass `{sample}`",
                    other.spelling()
                ));
                p = with_param_expected(p, "parameter declared `move` here");
                if let Some(mt) = self.tree.token(expr) {
                    let ispan = self.tree.span(inner);
                    if other == CallArgMarker::Amp {
                        if ispan.is_valid()
                            && let Some(fix) = crate::report::replace_prefix(
                                self.tokens,
                                mt,
                                ispan.start_index(),
                                "move ",
                                "replace `&` with `move`".into(),
                            )
                        {
                            p = p.fixed(
                                fix.with_confidence(Confidence::High)
                                    .with_applicability(Applicability::MachineApplicable),
                            );
                        }
                    } else {
                        p = p.fixed(
                            crate::report::replace(
                                self.tokens,
                                mt,
                                "move",
                                format!("replace `{}` with `move`", other.spelling()),
                            )
                            .with_confidence(Confidence::High)
                            .with_applicability(Applicability::MachineApplicable),
                        );
                    }
                    if ispan.is_valid()
                        && let Some(fix) = crate::report::delete_prefix(
                            self.tokens,
                            mt,
                            ispan.start_index(),
                            format!("remove `{}`", other.spelling()),
                        )
                    {
                        p = p.fixed(
                            fix.with_confidence(Confidence::Medium)
                                .with_applicability(Applicability::MachineApplicable),
                        );
                    }
                }
                self.problem(expr, p)
            }
        }
    }

    /// Resolves the callee's parameter CST node as a [`CheckLoc`] (including cross-file callees).
    fn callee_param_loc(&self, call_node: NodeId, arg_node: NodeId) -> Option<super::report::CheckLoc> {
        let t = self.tree;
        let res = match self.side.res(call_node) {
            Resolution::None => self.side.res(t.child(call_node, 0)),
            r => r,
        };
        let Resolution::Entity(f) = res else { return None };
        let entity = self.s.entities.get(f);
        let Header::Function(h) = self.s.entities.header(f)? else { return None };
        let ft = if entity.file == self.walk.file {
            t
        } else {
            self.s.sources.tree(entity.file)
        };
        let decl = entity.node;
        let func = if ft.kind(decl) == K::Const { ft.child(decl, 3) } else { decl };
        if ft.kind(func) != K::Fn {
            return None;
        }
        let params_list = ft.child(func, 1);
        if ft.kind(params_list) != K::Params {
            return None;
        }
        let param_nodes: SmallVec<[NodeId; 8]> = ft
            .nodes(params_list)
            .filter(|&p| matches!(ft.kind(p), K::Param | K::VariadicParam))
            .collect();
        if param_nodes.len() != h.params.len() {
            return None;
        }
        let param_idx = if t.kind(arg_node) == K::NamedArg {
            let name_tok = t.token(t.child(arg_node, 0))?;
            let id = self.tokens.get_identifier(name_tok);
            h.params.iter().position(|p| p.name == id)?
        } else {
            let callee_child = t.child(call_node, 0);
            let is_method = t.kind(callee_child) == K::Member
                && matches!(self.side.res(call_node), Resolution::Entity(e) if e == f)
                && !matches!(self.side.res(callee_child), Resolution::Entity(e) if e == f);
            let mut arg_pos = t.nodes(call_node).skip(1).position(|a| a == arg_node)?;
            if is_method {
                arg_pos += 1;
            }
            let mut seen = 0usize;
            let mut found = None;
            for (idx, p) in h.params.iter().enumerate() {
                if matches!(
                    p.kind,
                    crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake
                ) {
                    continue;
                }
                if seen == arg_pos || p.variadic.is_some() {
                    found = Some(idx);
                    break;
                }
                seen += 1;
            }
            found?
        };
        let node = *param_nodes.get(param_idx)?;
        if entity.file == self.walk.file {
            Some(super::report::CheckLoc::Node(node))
        } else {
            Some(super::report::CheckLoc::InFile { file: entity.file, node })
        }
    }

    /// Single-line byte length of `n`'s token span for widening primary/secondary diagnostic underlines.
    pub(super) fn node_marker_len(&self, n: NodeId) -> usize {
        let span = self.tree.span(n);
        if span.is_valid() {
            crate::report::single_line_len(self.tokens, span.start_index(), span.end_index())
        } else {
            0
        }
    }

    /// Compact source text of `n` (single-line, <= 32 chars) for human-readable help messages.
    pub(super) fn short_expr_text(&self, n: NodeId) -> Option<String> {
        let span = self.tree.span(n);
        if !span.is_valid() {
            return None;
        }
        let s = crate::report::source_text(self.tokens, span.start_index(), span.end_index());
        if !s.is_empty() && !s.contains('\n') && s.len() <= 32 {
            Some(s)
        } else {
            None
        }
    }

    /// True if `n` is obviously a non-assignable rvalue literal/temporary (so suggesting `insert "&"`
    /// on an `inout`/`out` argument would only produce an invalid `&4`).
    pub(super) fn is_obvious_rvalue(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        matches!(
            t.kind(n),
            K::Int
                | K::Real
                | K::Str
                | K::Char
                | K::Interp
                | K::Bool
                | K::Binary
                | K::Prefix
                | K::Tuple
                | K::Array
                | K::StructLit
                | K::ImplicitStruct
        )
    }

    /// Resolves the callee's parameter CST span when the callee is declared in the same file,
    /// enabling `expected_at_loc` (`═`) secondary labels on call-site mode errors.
    fn callee_param_span(
        &self,
        call_node: NodeId,
        arg_node: NodeId,
    ) -> Option<(dark_lang_common::lexer::token_buffer::TokenIndex, usize)> {
        let t = self.tree;
        let res = match self.side.res(call_node) {
            Resolution::None => self.side.res(t.child(call_node, 0)),
            r => r,
        };
        let Resolution::Entity(f) = res else { return None };
        let entity = self.s.entities.get(f);
        if entity.file != self.walk.file {
            return None;
        }
        let Header::Function(h) = self.s.entities.header(f)? else { return None };
        let decl = entity.node;
        let func = if t.kind(decl) == K::Const { t.child(decl, 3) } else { decl };
        if t.kind(func) != K::Fn {
            return None;
        }
        let params_list = t.child(func, 1);
        if t.kind(params_list) != K::Params {
            return None;
        }
        let param_nodes: SmallVec<[NodeId; 8]> = t
            .nodes(params_list)
            .filter(|&p| matches!(t.kind(p), K::Param | K::VariadicParam))
            .collect();
        if param_nodes.len() != h.params.len() {
            return None;
        }
        let param_idx = if t.kind(arg_node) == K::NamedArg {
            let name_tok = t.token(t.child(arg_node, 0))?;
            let id = self.tokens.get_identifier(name_tok);
            h.params.iter().position(|p| p.name == id)?
        } else {
            let callee_child = t.child(call_node, 0);
            let is_method = t.kind(callee_child) == K::Member
                && matches!(self.side.res(call_node), Resolution::Entity(e) if e == f)
                && !matches!(self.side.res(callee_child), Resolution::Entity(e) if e == f);
            let mut arg_pos = t.nodes(call_node).skip(1).position(|a| a == arg_node)?;
            if is_method {
                arg_pos += 1;
            }
            let mut seen = 0usize;
            let mut found = None;
            for (idx, p) in h.params.iter().enumerate() {
                if matches!(
                    p.kind,
                    crate::types::header::ParamKind::Const | crate::types::header::ParamKind::Bake
                ) {
                    continue;
                }
                if seen == arg_pos || p.variadic.is_some() {
                    found = Some(idx);
                    break;
                }
                seen += 1;
            }
            found?
        };
        let pnode = *param_nodes.get(param_idx)?;
        let span = t.span(pnode);
        if !span.is_valid() {
            return None;
        }
        let len = crate::report::single_line_len(self.tokens, span.start_index(), span.end_index());
        Some((span.start_index(), len))
    }

    /// `x := v`, `x: T = v`, `x: T`, `x: Container(_) = v`.
    pub(super) fn var(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (_, name_node, ty_node, value) = t.children4(n);
        let is_wildcard = t.kind(name_node) == K::Name
            && t.token(name_node)
                .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard);
        let ty = if t.kind(ty_node) == K::None {
            None
        } else {
            match self.fold_type_with_infer(ty_node) {
                Ok(ty) => Some(ty),
                Err(Visit::Error) => Some(self.s.types.error()),
                Err(v) => return v,
            }
        };
        let is_uninit_val = t.kind(value) == K::None
            || t.kind(value) == K::Hole
            || (t.kind(value) == K::Name
                && t.token(value).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard));
        let attrs = t.child(n, 0);
        let is_thread_local = t.kind(attrs) == K::Attrs
            && t.attr(self.tokens, attrs, self.s.common.thread_local).is_some();
        let is_static = is_thread_local
            || (t.kind(attrs) == K::Attrs
                && t.attr(self.tokens, attrs, self.s.common.static_).is_some());
        if is_uninit_val {
            if ty.is_none() && t.kind(value) != K::None {
                return self.report(
                    value,
                    Problem::NeedsType("`_`".into())
                        .help("write an explicit type for an uninitialized variable, e.g. `buf: [64]u8 = _`"),
                );
            }
            let is_type_hole = t.kind(ty_node) == K::Hole
                || (t.kind(ty_node) == K::Name
                    && t.token(ty_node)
                        .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard));
            if is_type_hole
                && let Some(ty) = ty
            {
                let name = self.ty_name(ty);
                return self.report(ty_node, Problem::NeedsType(name));
            }
            let resolved = ty.unwrap_or_else(|| self.s.types.error());
            if t.kind(value) != K::None {
                self.side.set(value, NodeState::Done, Some(resolved));
            }
            if is_static {
                self.side.set_static_local(
                    n,
                    crate::check::side::StaticLocalInfo {
                        ty: resolved,
                        init: None,
                        thread_local: is_thread_local,
                    },
                );
            }
            return Visit::Done(resolved);
        }
        let v = match self.value(value) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let is_top_hole = t.kind(ty_node) == K::Hole
            || (t.kind(ty_node) == K::Name
                && t.token(ty_node)
                    .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard));
        let resolved = match ty {
            Some(ty) if ty == self.s.types.deferred() && !is_top_hole => {
                if let Err(v) = self.fit(value, v, ty) {
                    return v;
                }
                ty
            }
            Some(ty) => match self.resolve_expected(value, v, ty) {
                Ok(resolved) => resolved,
                Err(v) => return v,
            },
            None => match self.settle(value, v) {
                Ok(t) => t,
                Err(v) => return v,
            },
        };
        if is_static {
            return self.check_static_local(n, value, resolved, is_thread_local);
        }
        if !is_wildcard
            && let Err(v) = self.check_not_pinned_move(value, resolved)
        {
            return v;
        }
        Visit::Done(resolved)
    }

    #[inline(never)]
    fn check_static_local(
        &mut self,
        n: NodeId,
        value: NodeId,
        resolved: TypeId,
        is_thread_local: bool,
    ) -> Visit {
        let mut folder = crate::comptime::fold::Folder::new(self.s, self.stages);
        let env = crate::comptime::fold::Env::new(self.walk.file);
        let folded = match folder.fold_or_vm(&env, value) {
            Ok(v) => {
                let v = if matches!(v, CtValue::Record(_)) && resolved != self.s.types.error() {
                    crate::types::tags::completed(&mut folder, v.clone(), resolved, 0).unwrap_or(v)
                } else {
                    v
                };
                Some(v)
            }
            Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
            Err(_) => {
                return self.report(
                    value,
                    Problem::BadArgMode(
                        "`@static` / `@threadLocal` initializer must be a compile-time constant".into(),
                    ),
                );
            }
        };
        self.side.set_static_local(
            n,
            crate::check::side::StaticLocalInfo {
                ty: resolved,
                init: folded,
                thread_local: is_thread_local,
            },
        );
        Visit::Done(resolved)
    }

    /// Local constant declaration inside a block (`_ :: expr` or `X :: expr`).
    pub(super) fn local_const(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (_, name_node, ty_node, value) = t.children4(n);
        let ty = if t.kind(ty_node) == K::None {
            None
        } else {
            match self.fold_type_with_infer(ty_node) {
                Ok(ty) => Some(ty),
                Err(Visit::Error) => Some(self.s.types.error()),
                Err(v) => return v,
            }
        };
        if t.kind(value) == K::None {
            return Visit::Done(self.unit());
        }
        if super::is_ct_const_rhs(t, value) {
            return self.check_ct_const(n, name_node, ty, value);
        }
        let v = match self.value(value) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let resolved = match ty {
            Some(ty) => match self.resolve_expected(value, v, ty) {
                Ok(t) => t,
                Err(v) => return v,
            },
            None => match self.settle(value, v) {
                Ok(t) => t,
                Err(v) => return v,
            },
        };
        if t.kind(name_node) == K::Name
            && let Some(tok) = t.token(name_node)
        {
            let name_id = self.tokens.get_identifier(tok);
            if name_id != self.s.common.wildcard {
                let env = self.env();
                let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = true;
                let expected = (resolved != self.s.types.type_type()).then_some(resolved);
                match folder.fold_expected(&env, value, expected) {
                    Ok(ct_val) => self.walk.local_consts.push((name_id, ct_val, resolved)),
                    Err(Stop::Wait(k)) => return Visit::Wait(k),
                    // a type made from a type parameter (`U :: BitsOf(T)`) is each instance's to compute: until
                    // then the name is a type that is not known yet
                    Err(Stop::Generic) if resolved == self.s.types.type_type() => {
                        let deferred = self.s.types.intern(Type::Deferred);
                        self.walk.local_consts.push((name_id, CtValue::Type(deferred), resolved));
                    }
                    // a value made from a type parameter (`K :: limbsForBits(T.Info.bits, W)`) is also each
                    // instance's to compute: bind it as a generic comptime placeholder so dependent types
                    // like `[2 * K]W` defer cleanly instead of reporting E259.
                    Err(Stop::Generic) => {
                        self.walk.local_consts.push((
                            name_id,
                            CtValue::Param { owner: EntityId::INVALID, index: u16::MAX },
                            resolved,
                        ));
                    }
                    Err(_) if resolved == self.s.types.type_type() => {
                        if let Some(ty) = self.checked_type_field(value) {
                            self.walk.local_consts.push((name_id, CtValue::Type(ty), resolved));
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        Visit::Done(resolved)
    }

    /// `return`, `return v`, `return@label v`: the value has the enclosing function's or closure's result type.
    pub(super) fn ret(&mut self, n: NodeId) -> Visit {
        let (label_node, value) = self.tree.return_parts(n);
        let mut owner = self.walk.return_owner.get(&n).copied();
        while let Some(b) = owner {
            if self.walk.eager_blocks.contains(&b) {
                owner = self.walk.value_block_outer_owner.get(&b).copied().flatten();
            } else {
                break;
            }
        }
        if self.return_escapes_defer(n, owner) {
            let help = "the enclosing scope is already exiting; `return` cannot leave a `defer` (handle errors in place inside `defer`)";
            return self.report(n, Problem::DeferEscape("return").help(help));
        }
        // `return@ret v` targeting a `@caller ret: Return(R)` parameter on this function.
        if owner.is_none()
            && let Some(lbl) = label_node
            && let Some(tok) = self.tree.token(lbl)
        {
            let label_id = self.tokens.get_identifier(tok);
            if let Some(pidx) = self.header.params.iter().position(|p| p.caller && p.name == label_id) {
                let Some(caller_ret_ty) = self.header.caller_return_ty(self.s, pidx) else {
                    let help = "`@caller` parameter must have type `Return(R)` (e.g. `@caller ret: Return(Result($U, $E))`)";
                    return self.report(lbl, Problem::UnknownLabel { name: self.text(lbl), suggestion: None }.help(help));
                };
                self.side.set_caller_return(n, pidx as u16);
                if self.tree.kind(value) == K::None {
                    if caller_ret_ty == self.unit() {
                        return Visit::Done(self.never());
                    }
                    return match self.emit_mismatch(n, caller_ret_ty, None, Some("no value".into()), None) {
                        Ok(()) => Visit::Done(self.never()),
                        Err(v) => v,
                    };
                }
                return match self.expect(value, caller_ret_ty) {
                    Ok(()) => {
                        if let Err(v) = self.check_not_pinned_move(value, caller_ret_ty) {
                            return v;
                        }
                        Visit::Done(self.never())
                    }
                    Err(v) => v,
                };
            }
        }
        if let Some(lbl) = label_node
            && let Some(err) = self.check_return_label(n, lbl, owner)
        {
            return err;
        }
        let (result, allow_pinned_return) = match owner {
            Some(c) => match self.walk.closure_ret.get(&c).copied() {
                Some(r) => (r, false),
                None => return Visit::Blocked,
            },
            None => (
                self.result(),
                matches!(self.header.result_mode, crate::types::header::Mode::In | crate::types::header::Mode::Inout),
            ),
        };
        if self.tree.kind(value) == K::None {
            if result == self.unit() || (owner.is_none() && self.generator_yield_ty().is_some()) {
                return Visit::Done(self.never());
            }
            return match self.emit_mismatch(n, result, None, Some("no value".into()), None) {
                Ok(()) => Visit::Done(self.never()),
                Err(v) => v,
            };
        }
        if owner.is_none() && self.header.result_bound.is_some() && self.tree.kind(value) != K::None {
            return match self.check_opaque_return(value) {
                Ok(res_ty) => {
                    if !allow_pinned_return
                        && let Err(v) = self.check_not_pinned_move(value, res_ty)
                    {
                        return v;
                    }
                    Visit::Done(self.never())
                }
                Err(v) => v,
            };
        }
        match self.expect(value, result) {
            Ok(()) => {
                if !allow_pinned_return
                    && let Err(v) = self.check_not_pinned_move(value, result)
                {
                    return v;
                }
                Visit::Done(self.never())
            }
            Err(v) => v,
        }
    }

    /// If this function's return type is `@compiler(Coroutine)` (`Coroutine(Y, ...)`), returns `Y`.
    pub(super) fn generator_yield_ty(&self) -> Option<TypeId> {
        let coro_entity = self.s.well_known.coroutine?;
        match self.s.types.get(self.result()) {
            crate::types::ty::Type::Nominal { entity, args } if *entity == coro_entity => {
                match args.first() {
                    Some(crate::comptime::value::CtValue::Type(y)) => Some(*y),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `yield`, `yield v`: yields a value of type `Y` from a `-> Coroutine(Y, ...)` function.
    pub(super) fn yield_expr(&mut self, n: NodeId) -> Visit {
        let Some(y_ty) = self.generator_yield_ty() else {
            return self.report(
                n,
                Problem::Custom(Box::new(crate::comptime::value::CtDiag {
                    level: crate::comptime::value::CtDiagLevel::Error,
                    message: "`yield` is only allowed inside a function returning `Coroutine(T)`".into(),
                    code: None,
                    primary: None,
                    labels: Vec::new(),
                    notes: Vec::new(),
                    helps: vec!["change the function return type to `-> Coroutine(T)`".into()],
                    fixes: Vec::new(),
                })),
            );
        };
        let value = self.tree.yield_value(n);
        if self.tree.kind(value) == K::None {
            if y_ty == self.unit() {
                return Visit::Done(self.unit());
            }
            return match self.emit_mismatch(n, y_ty, None, Some("no value".into()), None) {
                Ok(()) => Visit::Done(self.unit()),
                Err(v) => v,
            };
        }
        match self.expect(value, y_ty) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// `-1`: a negative integer literal (fits `i128`, or `Val::BigInt` if wider).
    #[inline]
    pub(super) fn negative_literal_val(&self, n: NodeId) -> Option<Val> {
        let t = self.tree;
        let operand = t.nodes(n).next()?;
        if t.kind(operand) != K::Int {
            return None;
        }
        let op_tok = t.token(n)?;
        if self.tokens.get_kind(op_tok) != Tok::Operator
            || self.tokens.get_identifier(op_tok) != self.s.common.minus
        {
            return None;
        }
        let at = t.token(operand)?;
        match self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().and_then(i128::checked_neg) {
            Some(v) => Some(Val::Int(v)),
            None => Some(Val::BigInt(n)),
        }
    }

    /// `-1`: a negative integer literal fitting in `i128`.
    #[inline]
    pub(super) fn negative_literal(&self, n: NodeId) -> Option<i128> {
        match self.negative_literal_val(n) {
            Some(Val::Int(v)) => Some(v),
            _ => None,
        }
    }

    /// A type written in this body, folded.
    pub(super) fn fold_type(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        self.fold_type_inner(n, false)
    }

    /// A local annotation type written in this body, allowing `_` inference placeholders (`Option(_)`, `Dyn(_)`, etc.).
    pub(super) fn fold_type_with_infer(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        self.fold_type_inner(n, true)
    }

    fn fold_type_inner(&mut self, n: NodeId, allow_infer: bool) -> Result<TypeId, Visit> {
        let ty = self.fold_type_written(n, allow_infer)?;
        // a bare generic (`a: Vec2`) is its default instance; `Vec2(_)` is what infers
        if !matches!(self.s.types.get(ty), Type::Nominal { args, .. } if args.is_empty()) {
            return Ok(ty);
        }
        let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
        let ty = match folder.with_defaults(ty) {
            Ok(t) => t,
            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
            Err(_) => ty,
        };
        // still bare: a generic with a parameter that has no default needs its arguments (`Pair(i32)`, or `Pair(_)`)
        if let Type::Nominal { entity, args } = self.s.types.get(ty)
            && args.is_empty()
            && matches!(self.s.entities.get(*entity).kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
        {
            let entity = *entity;
            let params = match self.header(entity)? {
                Header::Record(r) => r.params.len(),
                Header::Enum(e) => e.params.len(),
                _ => 0,
            };
            if params > 0 {
                let name = self.ty_name(ty);
                let holes = vec!["_"; params].join(", ");
                let what = format!("`{name}` takes {params} argument(s): write them, or `{name}({holes})` to infer them");
                return Err(self.report(n, Problem::Fold(FoldProblem::BadArguments { what })));
            }
        }
        Ok(ty)
    }

    /// If `n` is `expr.Type` and `expr` has already been typechecked, returns its static type.
    /// Handles local variables (`p.x.Type`) and arbitrary runtime expressions (`(a + b).Type`).
    pub(super) fn checked_type_field(&self, n: NodeId) -> Option<TypeId> {
        let t = self.tree;
        if t.kind(n) != K::Member {
            return None;
        }
        let (base, field) = t.children2(n);
        if t.kind(field) != K::Name {
            return None;
        }
        let tok = t.token(field)?;
        if self.tokens.get_identifier(tok) != self.s.common.type_field {
            return None;
        }
        // (a fact of another body's clause is written outside the nodes this one has checked)
        if self.side.contains(base)
            && self.side.state(base) == NodeState::Done
            && let Some(ty) = self.side.ty(base)
            && ty != TypeId::INVALID
            && ty != self.s.types.error()
        {
            return Some(ty);
        }
        None
    }

    fn fold_type_written(&mut self, n: NodeId, allow_infer: bool) -> Result<TypeId, Visit> {
        if allow_infer && self.tree.kind(n) == K::Hole {
            return Ok(self.s.types.deferred());
        }
        if let Some(ty) = self.checked_type_field(n) {
            return Ok(ty);
        }
        // Fast path for plain file-level type names (`Point`, `i32`, `Shape`, `type`, `_`) when not shadowed by a binder or `Self`:
        // avoids allocating `Env`, constructing `Folder`, uncached lookup, and `TypeTable::intern`.
        let t = self.tree;
        if t.kind(n) == K::Name
            && let Some(tok) = t.token(n)
        {
            let id = self.tokens.get_identifier(tok);
            if let Some(decl) = t.local(id, n)
                && t.kind(decl) == K::Const
            {
                match self.side.state(decl) {
                    NodeState::Deferred | NodeState::Unvisited => return Err(Visit::Blocked),
                    _ => {}
                }
                if let Some(&(_, CtValue::Type(ty), _)) = self.walk.local_consts.iter().rev().find(|(k, _, _)| *k == id) {
                    return Ok(ty);
                }
            }
        }
        if !self.walk.deferred.is_empty() {
            for idx in super::first(t, n).index()..=n.index() {
                let sub = NodeId::new(idx as i32);
                if t.kind(sub) == K::Name
                    && let Some(tok) = t.token(sub)
                    && let Some(decl) = t.local(self.tokens.get_identifier(tok), sub)
                    && t.kind(decl) == K::Const
                    && matches!(self.side.state(decl), NodeState::Deferred | NodeState::Unvisited)
                {
                    return Err(Visit::Blocked);
                }
            }
        }
        let mut cache_ident: Option<IdentifierId> = None;
        if self.tree.kind(n) == K::Name
            && let Some(at) = self.tree.token(n)
        {
            let id = self.tokens.get_identifier(at);
            if allow_infer && id == self.s.common.wildcard {
                return Ok(self.s.types.deferred());
            }
            let shadowed = (self.extension.is_some() && id == self.s.common.self_type)
                || self.header.params.iter().any(|p| p.binder == Some(id) || p.name == id)
                || self.header.nested_binders.contains(&id)
                || (id != self.s.common.wildcard
                    && (self.header.mode_binders.contains(&id)
                        || self.instance.as_ref().is_some_and(|of| {
                            matches!(self.s.entities.header(of.f), Some(Header::Function(gh)) if gh.mode_binders.contains(&id))
                        })))
                || self.extension.is_some_and(|ext| {
                    matches!(self.s.entities.header(ext), Some(Header::Extension { binders, .. }) if binders.contains(&id))
                })
                || self.is_trait_param(id);
            if !shadowed {
                if let Some(&ty) = self.caches.type_names.get(&(self.walk.file, id)) {
                    return Ok(ty);
                }
                cache_ident = Some(id);
                let found_entity = if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
                    (hit.len() == 1).then_some(hit[0])
                } else {
                    match self.lookup_module(id) {
                        Lookup::Found(ids) if ids.len() == 1 => Some(ids[0]),
                        Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                        _ => None,
                    }
                };
                if let Some(e) = found_entity {
                    match self.s.entities.get(e).kind {
                        EntityKind::Struct
            | EntityKind::Enum
            | EntityKind::Union
            | EntityKind::Trait
            | EntityKind::Function(crate::units::entity::Flavour::Trait) => {
                            let ty = self.s.entities.nominal_type(e, &self.s.types);
                            self.caches.type_names.insert((self.walk.file, id), ty);
                            return Ok(ty);
                        }
                        EntityKind::Constant => {
                            if let Header::Constant(CtValue::Type(ty)) = self.header(e)? {
                                self.caches.type_names.insert((self.walk.file, id), *ty);
                                return Ok(*ty);
                            }
                        }
                        _ => {}
                    }
                } else if id == self.s.common.type_kw {
                    let ty = self.s.types.type_type();
                    self.caches.type_names.insert((self.walk.file, id), ty);
                    return Ok(ty);
                }
            }
        }
        let mut env = self.env();
        self.bind_local_vars_for_type_query(&mut env, n)?;
        let (folded, problems, emitted) = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            // a generic function's types hold its parameters (`Base(a.Type)` with `a: Integer`): what needs them waits for
            // an instance, quietly
            folder.generic = true;
            folder.allow_infer = allow_infer;
            let folded = match folder.ty(&env, n) {
                Err(Stop::Generic) => Ok(self.s.types.deferred()),
                Err(Stop::Failed) => Ok(self.s.types.error()),
                other => other,
            };
            (folded, folder.problems, folder.emitted_diags)
        };
        if !matches!(folded, Err(Stop::Wait(_))) {
            self.drain_emitted_diags(n, emitted);
        }
        for p in problems {
            let prob = match p.node {
                Some(pn) if p.file == self.walk.file => self.with_node_len(pn, Problem::Fold(p.problem)),
                _ => Problem::Fold(p.problem),
            };
            self.walk.problems.push((p.at, prob));
        }
        match folded {
            Ok(t) => {
                if let Some(id) = cache_ident
                    && t != self.s.types.error()
                {
                    self.caches.type_names.insert((self.walk.file, id), t);
                }
                Ok(t)
            }
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Err(Visit::Error),
        }
    }

    /// Tries resolving an unresolved identifier expression `n` via visible `fn.ident(...)` resolvers.
    fn try_ident_resolver_value(&mut self, n: NodeId, id: IdentifierId) -> Result<Option<Val>, Visit> {
        let env = self.env();
        let res = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.try_ident_resolver(&env, n, id)
        };
        match res {
            Ok(Some(CtValue::Type(_))) => {
                let ty = self.s.types.type_type();
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Some(Val::Typed(ty)))
            }
            Ok(Some(CtValue::Int(i))) => Ok(Some(Val::Int(i))),
            Ok(Some(CtValue::Bool(_))) => {
                let ty = self.default_type(DefaultType::Bool)?;
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Some(Val::Typed(ty)))
            }
            Ok(Some(CtValue::Float(_))) => {
                let ty = self.default_type(DefaultType::Float)?;
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Some(Val::Typed(ty)))
            }
            Ok(Some(CtValue::Bytes(_))) => {
                let ty = self.default_type(DefaultType::String)?;
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Some(Val::Typed(ty)))
            }
            Ok(Some(CtValue::Union { ty, .. })) => {
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(Some(Val::Typed(ty)))
            }
            Ok(Some(_)) | Ok(None) => Ok(None),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(None),
        }
    }

    /// Where this body's types are folded: its file, `Self` in an extension's member, and the function's parameters
    /// Builds the body-invariant base `Env` (extension, params, nested/mode binders) once.
    fn build_base_env(&self) -> Env {
        let mut env = Env::new(self.walk.file);
        if let Some(ext) = self.extension
            && let Some(Header::Extension { target, binders, .. }) = self.s.entities.header(ext)
        {
            let folder = Folder::new(self.s, self.stages);
            crate::types::header::extension_env(&folder, &mut env, ext, *target, binders);
            // an instance's: the extension's arguments, and `Self` the type they make
            if let Some(of) = self.instance.as_ref().filter(|of| !of.ext.is_empty()) {
                for (i, &b) in binders.iter().enumerate() {
                    if let Some(v) = of.ext.get(i) {
                        env.bind(b, v.clone());
                    }
                }
                let target = crate::types::subst::subst(self.s, *target, ext, &of.ext);
                env.bind(self.s.common.self_type, CtValue::Type(target));
                crate::types::header::bind_trait_params(&folder, &mut env, ext);
            }
        }
        for (i, p) in self.header.params.iter().enumerate() {
            if let Some(b) = p.binder {
                let bound_ty = p.variadic.map_or(p.ty, crate::types::header::Variadic::elem);
                env.bind(b, CtValue::Type(bound_ty));
            }
            if let Some(crate::types::header::Variadic::Inferred { count_name: Some(count_name), count_binder, .. }) = p.variadic {
                let v = self
                    .instance
                    .as_ref()
                    .and_then(|of| of.const_binders.iter().find(|&&(idx, _)| idx == count_binder).map(|(_, v)| v.clone()))
                    .unwrap_or(CtValue::Param { owner: self.me, index: count_binder });
                env.bind(count_name, v);
            }
            match p.kind {
                ParamKind::Run | ParamKind::Pack => env.bind(p.name, CtValue::Typed(p.ty)),
                // `$U: type` is a type the call gives, `$N: usize` a value
                _ if p.ty == self.s.types.type_type() => {
                    let t = match self.instance.as_ref().and_then(|of| of.binders.get(i).copied().flatten()) {
                        Some(t) => t,
                        None => self.s.types.intern(Type::Param { owner: self.me, index: i as u16 }),
                    };
                    env.bind(p.name, CtValue::Type(t))
                }
                _ => {
                    if let Some((_, v)) = self
                        .instance
                        .as_ref()
                        .and_then(|of| of.const_binders.iter().find(|&&(idx, _)| idx == i as u16))
                    {
                        env.bind_typed(p.name, v.clone(), p.ty);
                    } else {
                        env.bind(p.name, CtValue::Param { owner: self.me, index: i as u16 });
                    }
                }
            }
        }
        {
            let instance = self.instance.as_ref();
            let generic = (instance.is_none() && self.header.has_generic_params).then_some(self.me);
            // (an instance's own header is concrete: the choice is written in the generic function's)
            let written = match instance.and_then(|of| self.s.entities.header(of.f)) {
                Some(Header::Function(h)) => h,
                _ => &self.header,
            };
            crate::comptime::fold::Folder::new(self.s, self.stages).bind_choices(
                &mut env,
                self.s.entities.get(instance.map_or(self.me, |of| of.f)).file,
                written,
                |i| instance.and_then(|of| of.const_binders.iter().find(|&&(at, _)| at == i).map(|(_, v)| v.clone())),
                generic,
            );
        }
        for (k, &b) in self.header.nested_binders.iter().enumerate() {
            let idx = crate::types::header::NESTED_BINDERS + k as u16;
            if let Some(val) = self
                .instance
                .as_ref()
                .and_then(|of| of.const_binders.iter().find(|&&(i, _)| i == idx).map(|(_, v)| v.clone()))
            {
                env.bind(b, val);
                continue;
            }
            let t = match self
                .instance
                .as_ref()
                .and_then(|of| of.binders.get(idx as usize).copied().flatten())
            {
                Some(t) => t,
                None => self.s.types.intern(Type::Param { owner: self.me, index: idx }),
            };
            env.bind(b, CtValue::Type(t));
        }
        // Bind comptime mode binders (`$m` -> concrete `Access` on instances, or `CtValue::Param` on generic bodies).
        let mode_binders_src: &[IdentifierId] = match self.instance.as_ref() {
            Some(of) => match self.s.entities.header(of.f) {
                Some(Header::Function(gh)) => &gh.mode_binders,
                _ => &self.header.mode_binders,
            },
            None => &self.header.mode_binders,
        };
        let acc_ty_opt = if mode_binders_src.is_empty() {
            None
        } else {
            self.s.well_known.access_ty.map(|e| {
                self.s.types.intern(Type::Nominal { entity: e, args: Box::new([]) })
            })
        };
        for (k, &mname) in mode_binders_src.iter().enumerate() {
            let idx = crate::types::header::MODE_BINDERS + k as u16;
            let val = self
                .instance
                .as_ref()
                .and_then(|of| of.const_binders.iter().find(|&&(i, _)| i == idx).map(|(_, v)| v.clone()))
                .unwrap_or(CtValue::Param { owner: self.me, index: idx });
            if let Some(acc_ty) = acc_ty_opt {
                env.bind_typed(mname, val, acc_ty);
            } else {
                env.bind(mname, val);
            }
        }
        env
    }

    /// Ensures `self.walk.base_env` is populated once for this body/instance.
    #[inline]
    pub(super) fn ensure_base_env(&mut self) {
        if self.walk.base_env.is_none() {
            self.walk.base_env = Some(self.build_base_env());
        }
    }

    /// Binds any already-checked local `K::Var` variables referenced in `root` as `CtValue::Typed(var_ty)`
    /// so compile-time `.Type` queries like `p.Type` and `p.x.Type` can resolve their static types.
    /// Returns `Err(Visit::Blocked)` if a referenced local `K::Var` has not finished typechecking yet.
    pub(super) fn bind_local_vars_for_type_query(&self, env: &mut Env, root: NodeId) -> Result<(), Visit> {
        let t = self.tree;
        for idx in super::first(t, root).index()..=root.index() {
            let sub = NodeId::new(idx as i32);
            if t.kind(sub) == K::Name
                && let Some(tok) = t.token(sub)
            {
                let id = self.tokens.get_identifier(tok);
                if let Some(decl) = t.local(id, sub)
                    && t.kind(decl) == K::Var
                {
                    match self.side.state(decl) {
                        NodeState::Deferred | NodeState::Unvisited => return Err(Visit::Blocked),
                        NodeState::Done => {
                            if let Some(vty) = self.side.ty(decl)
                                && vty != TypeId::INVALID
                                && vty != self.s.types.error()
                            {
                                env.bind(id, CtValue::Typed(vty));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }

    /// (`a.Type`, a binder `T`).
    pub(super) fn env(&self) -> Env {
        let mut env = match &self.walk.base_env {
            Some(base) => base.clone(),
            None => self.build_base_env(),
        };
        for &(cname, ref cval, cty) in &self.walk.local_consts {
            if cty == self.s.types.type_type() {
                env.bind(cname, cval.clone());
            } else {
                env.bind_typed(cname, cval.clone(), cty);
            }
        }
        for &(cname, ref cval, cty) in self.ct_locals {
            if cty == self.s.types.type_type() {
                env.bind(cname, cval.clone());
            } else {
                env.bind_typed(cname, cval.clone(), cty);
            }
        }
        env
    }

    // MARK: Formatting helpers (cold paths)

    /// The declaration of `f` as written, up to its body: `add :: fn(a: i32, b: i32) -> i32`.
    pub(super) fn signature(&self, f: EntityId) -> String {
        let entity = self.s.entities.get(f);
        let tree = self.s.sources.tree(entity.file);
        let tokens = self.s.sources.lexed(entity.file);
        let func = tree.child(entity.node, 3);
        if tree.kind(func) != K::Fn {
            return String::new();
        }
        let result = tree.child(func, 2);
        let last = if tree.kind(result) == K::None { tree.child(func, 1) } else { result };
        let first = tree.span(tree.child(entity.node, 1)).start_index();
        let end = tree.span(last).end_index();
        crate::report::source_text(tokens, first, end)
    }

    /// The help a call with the wrong arguments gets: the callee as it is declared.
    pub(super) fn signature_help(&self, f: EntityId) -> String {
        format!("it is declared `{}`", self.signature(f))
    }

    /// The values an integer type holds, for a literal that doesn't fit it.
    pub(super) fn range_help(&self, ty: TypeId) -> Option<String> {
        if let Some((_, range, signed)) = crate::types::ty::within_range(self.s, ty) {
            let lo = crate::types::ty::pattern_to_i128(range.lo, range.bits, signed);
            let hi = crate::types::ty::pattern_to_i128(range.hi, range.bits, signed);
            let wraps = if lo > hi { " (wrapping)" } else { "" };
            return Some(format!("`{}` holds {lo} to {hi}{wraps}", self.ty_name(ty)));
        }
        match self.s.types.get(ty) {
            Type::Int { bits, signed, .. } => {
                let bits = u32::from(*bits);
                if bits < 128 && (*signed || bits < 127) {
                    let (lo, hi) = if *signed {
                        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                    } else {
                        (0, (1i128 << bits) - 1)
                    };
                    Some(format!("`{}` holds {lo} to {hi}", self.ty_name(ty)))
                } else if bits == 128 {
                    if *signed {
                        Some(format!("`{}` holds {} to {}", self.ty_name(ty), i128::MIN, i128::MAX))
                    } else {
                        Some(format!("`{}` holds 0 to {}", self.ty_name(ty), u128::MAX))
                    }
                } else if *signed {
                    Some(format!("`{}` holds -2^{} to 2^{} - 1", self.ty_name(ty), bits - 1, bits - 1))
                } else {
                    Some(format!("`{}` holds 0 to 2^{bits} - 1", self.ty_name(ty)))
                }
            }
            Type::Float { format, .. } => {
                let digits = match format {
                    FloatFormat::F16 => 11,
                    FloatFormat::BF16 => 8,
                    FloatFormat::F32 => 24,
                    FloatFormat::F64 => 53,
                    FloatFormat::F128 => 113,
                };
                Some(format!(
                    "`{}` holds every whole number up to 2^{digits} exactly; write it as a float (`.0`) to round it",
                    self.ty_name(ty)
                ))
            }
            Type::Index { signed } => {
                let bits = self.s.rules.pointer_width.min(127);
                let (lo, hi) = if *signed {
                    (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                } else {
                    (0, (1i128 << bits) - 1)
                };
                Some(format!("`{}` holds {lo} to {hi}", self.ty_name(ty)))
            }
            _ => None,
        }
    }

    /// Evaluates a compile-time known scalar integer expression (`5`, `-1`, `IDX :: 5`, `(1 + 2)`),
    /// returning `None` for any runtime expression.
    pub(super) fn const_int_expr(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.const_int_expr(t.child(n, 0)),
            K::Int => {
                let at = t.token(n)?;
                self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()
            }
            K::Prefix => {
                let op = self.tokens.get_token_text(t.token(n)?);
                let inner = self.const_int_expr(t.nodes(n).next()?)?;
                match op.as_ref() {
                    "-" => inner.checked_neg(),
                    "~" => Some(!inner),
                    _ => None,
                }
            }
            K::Name => {
                let at = t.token(n)?;
                let id = self.tokens.get_identifier(at);
                if let Some(decl) = t.local(id, n) {
                    if t.kind(decl) == K::Const {
                        return self.const_int_expr(t.child(decl, 3));
                    }
                    return None;
                }
                if let super::side::Resolution::Entity(e) = self.side.res(n)
                    && let Some(Header::Constant(CtValue::Int(k))) = self.s.entities.header(e)
                {
                    return Some(*k);
                }
                None
            }
            K::Binary => {
                let op = self.tokens.get_token_text(t.token(n)?);
                let a = self.const_int_expr(t.child(n, 0))?;
                let b = self.const_int_expr(t.child(n, 1))?;
                match op.as_ref() {
                    "+" => a.checked_add(b),
                    "-" => a.checked_sub(b),
                    "*" => a.checked_mul(b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// A variant as it is written with its payload: `.circle(i32)`.
    pub(super) fn variant_shape(&self, v: &crate::types::header::Variant, owner: EntityId, args: &[CtValue]) -> String {
        let payload: Vec<String> = v.payload.iter().map(|&p| self.ty_name(self.subst(p, owner, args))).collect();
        let name = self.s.stores.identifiers().get(v.name);
        if payload.is_empty() { format!(".{name}") } else { format!(".{name}({})", payload.join(", ")) }
    }

    // --- Rich E270 (ValueTypeMismatch) and E275 (NotAValue) diagnostics ---

    /// Returns the return-type CST node of the enclosing function `self.me` if declared in this file.
    fn fn_return_type_node(&self) -> Option<NodeId> {
        let ent = self.s.entities.get(self.me);
        if ent.file != self.walk.file {
            return None;
        }
        let decl = ent.node;
        if self.tree.kind(decl) != K::Const {
            return None;
        }
        let func = self.tree.child(decl, 3);
        if self.tree.kind(func) != K::Fn {
            return None;
        }
        let ret = self.tree.child(func, 2);
        (self.tree.kind(ret) != K::None && self.tree.span(ret).is_valid()).then_some(ret)
    }

    /// Returns the explicit type annotation CST node of the enclosing `K::Var` / `K::Const`, if any.
    pub(super) fn enclosing_type_annotation(&mut self, n: NodeId) -> Option<NodeId> {
        let mut cur = n;
        while let Some(p) = self.parent(cur) {
            match self.tree.kind(p) {
                K::Paren => cur = p,
                K::Var | K::Const => {
                    let ty_node = self.tree.child(p, 2);
                    if self.tree.kind(ty_node) != K::None && self.tree.span(ty_node).is_valid() {
                        return Some(ty_node);
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// Finds the CST location (and reason) that established `expected` for expression `n`, if available.
    pub(super) fn expected_origin_loc(&mut self, n: NodeId, exp_name: &str) -> Option<(CheckLoc, AnnotatedString)> {
        // Direct expression body of `f :: fn(...) -> R = <n>`
        if n.index() == self.walk.end {
            if let Some(ret) = self.fn_return_type_node() {
                return Some((
                    CheckLoc::Node(ret),
                    diag_msg!("expected " expected(exp_name) " because of return type"),
                ));
            }
        }
        let mut cur = n;
        // Walk up through parentheses to find the enclosing expectation site.
        while let Some(p) = self.parent(cur) {
            match self.tree.kind(p) {
                K::Paren => cur = p,
                K::Return => {
                    if let Some(ret) = self.fn_return_type_node() {
                        return Some((
                            CheckLoc::Node(ret),
                            diag_msg!("expected " expected(exp_name) " because of return type"),
                        ));
                    }
                    return None;
                }
                K::Var | K::Const => {
                    let ty_node = self.tree.child(p, 2);
                    if self.tree.kind(ty_node) != K::None && self.tree.span(ty_node).is_valid() {
                        return Some((
                            CheckLoc::Node(ty_node),
                            diag_msg!("expected " expected(exp_name) " because of this type annotation"),
                        ));
                    }
                    return None;
                }
                K::Assign => {
                    let lhs = self.tree.child(p, 0);
                    if lhs != cur && self.tree.span(lhs).is_valid() {
                        return Some((
                            CheckLoc::Node(lhs),
                            diag_msg!("expected " expected(exp_name) " because of this target's type"),
                        ));
                    }
                    return None;
                }
                K::FieldInit => {
                    let field_name = self.tree.child(p, 0);
                    if self.tree.span(field_name).is_valid() {
                        return Some((
                            CheckLoc::Node(field_name),
                            diag_msg!("field expects " expected(exp_name)),
                        ));
                    }
                    return None;
                }
                K::ExprBody => {
                    if let Some(ret) = self.fn_return_type_node() {
                        return Some((
                            CheckLoc::Node(ret),
                            diag_msg!("expected " expected(exp_name) " because of return type"),
                        ));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// Formats a short field preview like `a = ..., b = ...` for a struct type.
    /// Falls back to inspecting the struct's CST fields if its header has not been finalized yet.
    fn struct_fields_preview(&self, entity: EntityId) -> Option<String> {
        if let Some(Header::Record(h)) = self.s.entities.header(entity) {
            let ids = self.s.stores.identifiers();
            let runtime_count = h.fields.iter().filter(|fl| !fl.compile_time).count();
            let runtime_fields: Vec<String> = h
                .fields
                .iter()
                .filter(|fl| !fl.compile_time)
                .take(4)
                .map(|fl| format!("{} = ...", ids.get(fl.name)))
                .collect();
            return Some(if runtime_fields.is_empty() {
                String::new()
            } else if runtime_count > 4 {
                format!("{}, ...", runtime_fields.join(", "))
            } else {
                runtime_fields.join(", ")
            });
        }
        // Fallback: read field names straight from the struct's CST declaration.
        let ent = self.s.entities.get(entity);
        let tree = self.s.sources.tree(ent.file);
        let tokens = self.s.sources.lexed(ent.file);
        if tree.kind(ent.node) != K::Const {
            return None;
        }
        let rec = tree.child(ent.node, 3);
        if !matches!(tree.kind(rec), K::Struct | K::Union) {
            return None;
        }
        let mut names = Vec::new();
        let mut total = 0usize;
        for field in tree.nodes(rec).skip(3) {
            if !matches!(tree.kind(field), K::Field | K::UsingField) {
                continue;
            }
            let name_node = tree.child(field, 1);
            let name_leaf = if tree.kind(name_node) == K::Binder {
                tree.child(name_node, 0)
            } else {
                name_node
            };
            if let Some(tok) = tree.token(name_leaf) {
                total += 1;
                if names.len() < 4 {
                    names.push(format!("{} = ...", tokens.get_token_text(tok)));
                }
            }
        }
        if total == 0 {
            Some(String::new())
        } else if total > 4 {
            Some(format!("{}, ...", names.join(", ")))
        } else {
            Some(names.join(", "))
        }
    }

    /// Emits a rich `E270` (`ValueTypeMismatch`) diagnostic with full node span, primary `found`
    /// label, secondary `expected` origin label, type declaration notes, and tailored help.
    pub(super) fn emit_mismatch(
        &mut self,
        n: NodeId,
        expected: TypeId,
        found_ty: Option<TypeId>,
        found_desc: Option<String>,
        extra_help: Option<AnnotatedString>,
    ) -> Result<(), Visit> {
        let exp_name = self.ty_name(expected);
        let found_name = found_desc.unwrap_or_else(|| {
            found_ty.map(|t| self.ty_name(t)).unwrap_or_else(|| "unknown".into())
        });
        let at = self.tokens_at(n);
        let expected_origin = self.expected_origin_loc(n, &exp_name);

        let type_ty = self.s.types.type_type();
        let is_found_type = found_ty == Some(type_ty) || found_name == "type";

        // Determine tailored primary label, optional declaration note, contextual help, and fix-it.
        let mut primary_label = diag_msg!("expected " expected(&exp_name) ", found " found(&found_name));
        let mut decl_note: Option<(CheckLoc, AnnotatedString)> = None;
        let mut help: Option<AnnotatedString> = extra_help;
        let mut fix: Option<dark_lang_diagnostics::basic::Fix> = None;

        // Helper: attach declaration note for nominal expected types (struct/enum/union) when relevant.
        let expected_nominal_info = match self.s.types.get(expected) {
            Type::Nominal { entity, .. } => {
                let kind = self.s.entities.get(*entity).kind;
                let loc = self.entity_decl_loc(*entity);
                Some((*entity, kind, loc))
            }
            _ => None,
        };

        if is_found_type {
            let exp_nominal = match self.s.types.get(expected) {
                Type::Nominal { entity, .. } => Some(*entity),
                _ => None,
            };
            let is_call = self.tree.kind(n) == K::Call;
            if let Some(exp_ent) = exp_nominal {
                let kind = self.s.entities.get(exp_ent).kind;
                if let Some(loc) = self.entity_decl_loc(exp_ent) {
                    let kind_word = match kind {
                        EntityKind::Struct => "struct",
                        EntityKind::Enum => "enum",
                        EntityKind::Union => "union",
                        EntityKind::Trait => "trait",
                        _ => "type",
                    };
                    decl_note = Some((
                        loc,
                        diag_msg!(code(&exp_name) " is a " code(kind_word) " declared here"),
                    ));
                }
                if is_call && kind == EntityKind::Struct {
                    primary_label = diag_msg!(
                        "evaluates to a " found("type") ", not a value of " expected(&exp_name)
                    );
                    if help.is_none() {
                        let example = match self.struct_fields_preview(exp_ent) {
                            Some(preview) if preview.is_empty() => format!("{exp_name}.{{}}"),
                            Some(preview) => format!("{exp_name}.{{ {preview} }}"),
                            None => format!("{exp_name}.{{ ... }}"),
                        };
                        help = Some(diag_msg!(
                            "structs are constructed with brace syntax, not call syntax: write "
                            code(example)
                        ));
                    }
                } else if self.tree.kind(n) == K::Name {
                    let src = self.text(n);
                    primary_label = diag_msg!(
                        code(&src) " names a " found("type") ", not a value of " expected(&exp_name)
                    );
                    if help.is_none() {
                        help = Some(match kind {
                            EntityKind::Struct => {
                                let example = match self.struct_fields_preview(exp_ent) {
                                    Some(preview) if preview.is_empty() => format!("{exp_name}.{{}}"),
                                    Some(preview) => format!("{exp_name}.{{ {preview} }}"),
                                    None => format!("{exp_name}.{{ ... }}"),
                                };
                                diag_msg!("construct a value of " code(&exp_name) " with " code(example))
                            }
                            EntityKind::Enum => diag_msg!(
                                "construct a variant of " code(&exp_name) " (e.g. "
                                code(format!("{exp_name}.variant")) " or " code(".variant") ")"
                            ),
                            _ => diag_msg!(
                                "provide a value of type " expected(&exp_name) " instead of the type itself"
                            ),
                        });
                    }
                } else {
                    primary_label = diag_msg!(
                        "evaluates to a " found("type") ", not a value of " expected(&exp_name)
                    );
                    if help.is_none() {
                        help = Some(diag_msg!(
                            "a type expression cannot be used where a runtime value of "
                            expected(&exp_name) " is expected"
                        ));
                    }
                }
            } else {
                primary_label = diag_msg!(
                    "evaluates to a " found("type") ", not a value of " expected(&exp_name)
                );
                if help.is_none() {
                    help = Some(diag_msg!(
                        "provide a value of type " expected(&exp_name) " instead of a type expression"
                    ));
                }
            }
        } else if found_name == "no value" || found_name == "()" {
            primary_label = diag_msg!("produces " found(&found_name) ", expected " expected(&exp_name));
            if help.is_none() {
                help = Some(diag_msg!(
                    "return or produce a value of type " expected(&exp_name) " here"
                ));
            }
        } else if found_name.starts_with('.') || found_name == "a variant" {
            let is_call = found_name.ends_with("(...)");
            primary_label = if is_call {
                diag_msg!(
                    "no static method " found(&found_name) " on " expected(&exp_name)
                )
            } else {
                diag_msg!(
                    "implicit variant " found(&found_name) " cannot be used for non-enum type " expected(&exp_name)
                )
            };
            if let Some((_, kind, Some(loc))) = expected_nominal_info {
                let kind_word = match kind {
                    EntityKind::Struct => "struct",
                    EntityKind::Union => "union",
                    EntityKind::Trait => "trait",
                    _ => "type",
                };
                decl_note = Some((loc, diag_msg!(code(&exp_name) " is a " code(kind_word) " declared here")));
            }
            if help.is_none() {
                help = Some(if is_call {
                    diag_msg!(
                        code(&exp_name) " has no static method matching " code(&found_name) " and is not an enum"
                    )
                } else {
                    diag_msg!(
                        code(&exp_name) " is not an enum, so implicit " code(".variant") " shorthand does not apply"
                    )
                });
            }
        } else if found_ty.is_none()
            && (found_name.starts_with("an array literal")
                || found_name.starts_with("a tuple")
                || found_name == "a dictionary literal"
                || found_name == "a struct literal"
                || found_name == "a closure"
                || found_name == "an interpolated string")
        {
            let is_array_lit = found_name.starts_with("an array literal");
            let is_tuple_lit = found_name.starts_with("a tuple");
            let is_dict_lit = found_name == "a dictionary literal";
            let is_struct_lit = found_name == "a struct literal";
            let is_closure_lit = found_name == "a closure";

            let is_array_like_expected = self.array_parts(expected).is_some()
                || self.vec_elem(expected).is_some()
                || self.slice_elem(expected).is_some()
                || self.tensor_parts(expected).is_some();
            let is_simd_expected = matches!(
                self.s.types.get(expected),
                Type::Int { lanes, .. } | Type::Float { lanes, .. } | Type::Mask { lanes, .. } if *lanes > 1
            );
            let is_dict_expected = self.dict_parts(expected).is_some();

            if let Some((exp_ent, kind, loc)) = expected_nominal_info {
                if let Some(loc) = loc
                    && !is_array_like_expected
                    && !is_dict_expected
                    && matches!(kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
                {
                    let kind_word = match kind {
                        EntityKind::Struct => "struct",
                        EntityKind::Enum => "enum",
                        EntityKind::Union => "union",
                        _ => "type",
                    };
                    decl_note = Some((loc, diag_msg!(code(&exp_name) " is a " code(kind_word) " declared here")));
                }
                if help.is_none() {
                    if is_array_like_expected {
                        if is_tuple_lit {
                            help = Some(diag_msg!(
                                "arrays and slices use square brackets, not parentheses: write " code("[...]")
                            ));
                            let sp = self.tree.span(n);
                            if sp.is_valid() {
                                fix = crate::report::replace_delimiters(
                                    self.tokens,
                                    sp.start_index(),
                                    sp.end_index(),
                                    "[",
                                    "]",
                                    "use square brackets for an array literal".into(),
                                );
                            }
                        } else if is_dict_lit {
                            help = Some(diag_msg!(
                                "array literals do not use " code("key: value") " entries: write " code("[v1, v2, ...]")
                            ));
                        } else if is_struct_lit {
                            help = Some(diag_msg!(
                                "initialize " expected(&exp_name) " with an array literal " code("[...]")
                                " or " code(".{}") " for default initialization"
                            ));
                        }
                    } else if is_dict_expected {
                        help = Some(diag_msg!(
                            "dictionaries use " code("key: value") " entries inside brackets: write " code("[key: value, ...]")
                        ));
                    } else {
                        help = Some(match kind {
                            EntityKind::Struct => {
                                let example = match self.struct_fields_preview(exp_ent) {
                                    Some(preview) if preview.is_empty() => ".{}".to_string(),
                                    Some(preview) => format!(".{{ {preview} }}"),
                                    None => ".{ ... }".to_string(),
                                };
                                if is_closure_lit {
                                    diag_msg!(
                                        "structs use " code(".{ ... }") " syntax, not a bare block/closure " code("{ ... }")
                                        ": write " code(example)
                                    )
                                } else {
                                    diag_msg!(
                                        "construct a value of " code(&exp_name) " with " code(example)
                                    )
                                }
                            }
                            EntityKind::Enum => diag_msg!(
                                "construct a variant of " code(&exp_name) " (e.g. "
                                code(format!("{exp_name}.variant")) " or " code(".variant") ")"
                            ),
                            EntityKind::Union => diag_msg!(
                                "construct a value of union " code(&exp_name) " with " code(".{ field = ... }")
                            ),
                            _ => diag_msg!(
                                "provide a value of type " expected(&exp_name) " instead of " found(&found_name)
                            ),
                        });
                    }
                }
            } else if matches!(self.s.types.get(expected), Type::Tuple { .. }) {
                if help.is_none() {
                    if is_array_lit {
                        help = Some(diag_msg!(
                            "tuples use parentheses, not square brackets: write " code("(...)")
                        ));
                        let sp = self.tree.span(n);
                        if sp.is_valid() {
                            fix = crate::report::replace_delimiters(
                                self.tokens,
                                sp.start_index(),
                                sp.end_index(),
                                "(",
                                ")",
                                "use parentheses for a tuple literal".into(),
                            );
                        }
                    } else {
                        help = Some(diag_msg!(
                            "construct a tuple of type " expected(&exp_name) " with parentheses " code("(...)")
                        ));
                    }
                }
            } else if is_simd_expected {
                if help.is_none() {
                    let scalable = matches!(
                        self.s.types.get(expected),
                        Type::Int { scalable: true, .. }
                            | Type::Float { scalable: true, .. }
                            | Type::Mask { scalable: true, .. }
                    );
                    help = Some(if scalable {
                        diag_msg!(
                            "scalable SIMD vectors cannot be initialized with " found(&found_name)
                            "; assign a scalar literal to splat, or use " code(".splat(...)") " / " code(".load(...)")
                        )
                    } else {
                        diag_msg!(
                            "initialize " expected(&exp_name) " with a scalar literal to splat, an element list "
                            code("[v0, v1, ...]") ", " code(".splat(...)") ", or " code(".load(...)")
                        )
                    });
                }
            } else if is_array_like_expected && is_tuple_lit {
                if help.is_none() {
                    help = Some(diag_msg!(
                        "arrays use square brackets, not parentheses: write " code("[...]")
                    ));
                    let sp = self.tree.span(n);
                    if sp.is_valid() {
                        fix = crate::report::replace_delimiters(
                            self.tokens,
                            sp.start_index(),
                            sp.end_index(),
                            "[",
                            "]",
                            "use square brackets for an array literal".into(),
                        );
                    }
                }
            } else if help.is_none() {
                if is_struct_lit {
                    help = Some(diag_msg!(
                        code(&exp_name) " is not a struct and cannot be constructed with " code(".{ ... }")
                    ));
                } else if is_closure_lit {
                    help = Some(diag_msg!(
                        code(&exp_name) " is not a function type; provide a value of type " expected(&exp_name)
                    ));
                } else {
                    help = Some(diag_msg!(
                        "provide a value of type " expected(&exp_name) " instead of " found(&found_name)
                    ));
                }
            }
        } else if let Some(ft) = found_ty {
            let is_num = |t: TypeId| {
                matches!(
                    self.s.types.get(t),
                    Type::Int { .. } | Type::Float { .. } | Type::Within { .. }
                )
            };
            let is_opt = |t: TypeId| match self.s.types.get(t) {
                Type::Nominal { entity, args }
                    if Some(*entity) == self.s.well_known.option && args.len() == 1 =>
                {
                    match args[0] {
                        CtValue::Type(inner) => Some(inner),
                        _ => None,
                    }
                }
                _ => None,
            };
            let is_res = |t: TypeId| match self.s.types.get(t) {
                Type::Nominal { entity, args }
                    if Some(*entity) == self.s.well_known.result && args.len() == 2 =>
                {
                    match args[0] {
                        CtValue::Type(inner) => Some(inner),
                        _ => None,
                    }
                }
                _ => None,
            };

            if help.is_none() {
                if is_opt(ft) == Some(expected) {
                    primary_label = diag_msg!(
                        "found " found(&found_name) ", expected unwrapped " expected(&exp_name)
                    );
                    help = Some(diag_msg!(
                        "unwrap the " code("Option") " with " code("?? ...")
                        " or handle " code(".some(v)") " / " code(".none") " with " code("match")
                    ));
                } else if is_res(ft) == Some(expected) {
                    primary_label = diag_msg!(
                        "found " found(&found_name) ", expected unwrapped " expected(&exp_name)
                    );
                    help = Some(diag_msg!(
                        "propagate errors with " code("?") " or handle them with " code("?? { |e| ... }")
                    ));
                } else if is_opt(expected) == Some(ft) {
                    help = Some(diag_msg!("wrap the value in " code(".some(...)")));
                } else if is_res(expected) == Some(ft) {
                    help = Some(diag_msg!("wrap the value in " code(".ok(...)")));
                } else if is_num(expected) && is_num(ft) {
                    help = Some(diag_msg!(
                        "Dark does not implicitly convert between numeric types; convert explicitly with "
                        code(".to()") " (lossless), " code(".to(.try)") " (fallible), or "
                        code(format!(".to({exp_name})"))
                    ));
                }
            }
        }

        self.emit_error(at, |e| {
            let mut b = e
                .error(n.into(), ValueTypeMismatch::diag(&exp_name, &found_name))
                .found_at_loc(n.into(), primary_label);
            if let Some((exp_loc, exp_msg)) = expected_origin {
                b = b.expected_at_loc(exp_loc, exp_msg);
            }
            if let Some((dloc, dmsg)) = decl_note {
                b = b.note_at_loc(dloc, dmsg);
            }
            if let Some(h) = help {
                b = b.help(h);
            }
            if let Some(fx) = fix {
                b = b.fix(fx);
            }
            b.emit()
        })
    }

    /// Emits a rich `E275` (`NotAValue`) diagnostic explaining what `n` actually refers to,
    /// pointing to its declaration, and providing accurate tailored help instead of generic text.
    pub(super) fn emit_not_a_value<T>(
        &mut self,
        n: NodeId,
        entity: Option<EntityId>,
        overload_count: usize,
        extra_help: Option<AnnotatedString>,
    ) -> Result<T, Visit> {
        let name = self.text(n);
        let at = self.tokens_at(n);
        let mut diag = NotAValue::diag(&name);
        diag.help = None;

        if overload_count > 1 {
            let decl_loc = entity.and_then(|e| self.entity_decl_loc(e));
            return self.emit_error(at, |e| {
                let mut b = e.error(n.into(), diag).found_at_loc(
                    n.into(),
                    diag_msg!(
                        found(&name) " refers to " code(overload_count) " overloaded functions, not a single value"
                    ),
                );
                if let Some(loc) = decl_loc {
                    b = b.note_at_loc(loc, diag_msg!("an overload of " code(&name) " is declared here"));
                }
                b.help(extra_help.unwrap_or_else(|| {
                    diag_msg!(
                        "call " code(format!("{name}(...)"))
                        " with arguments, or add an explicit function type annotation to select one overload"
                    )
                }))
                .emit()
            });
        }

        let Some(id) = entity else {
            return self.emit_error(at, |e| {
                let mut b = e
                    .error(n.into(), diag)
                    .found_at_loc(n.into(), diag_msg!(found(&name) " does not evaluate to a runtime value here"));
                b = b.help(extra_help.unwrap_or_else(|| {
                    diag_msg!("expected a runtime value expression here")
                }));
                b.emit()
            });
        };

        let kind = self.s.entities.get(id).kind;
        let decl_loc = self.entity_decl_loc(id);
        let (label, decl_msg, default_help) = match kind {
            EntityKind::Constant => match self.s.entities.header(id) {
                None | Some(Header::None) => (
                    diag_msg!("constant " found(&name) " has no valid compile-time value"),
                    diag_msg!(
                        code(&name) " is declared here (its compile-time initializer failed to evaluate)"
                    ),
                    diag_msg!(
                        "fix the compile-time error in " code(&name) "'s initializer, or evaluate it with "
                        code("#run ...")
                    ),
                ),
                Some(Header::Constant(CtValue::Module(_))) => (
                    diag_msg!(found(&name) " is a module alias, not a value"),
                    diag_msg!("module alias " code(&name) " is declared here"),
                    diag_msg!("access an item inside the module (e.g. " code(format!("{name}.item")) ")"),
                ),
                Some(Header::Constant(CtValue::Builtin(_))) => (
                    diag_msg!(found(&name) " is a compiler builtin namespace, not a runtime value"),
                    diag_msg!("builtin alias " code(&name) " is declared here"),
                    diag_msg!("call a specific compiler builtin member on " code(&name)),
                ),
                Some(Header::Constant(ct)) => {
                    let ct_desc = match ct {
                        CtValue::Record(_) => "a compile-time struct value",
                        CtValue::Tuple(_) => "a compile-time tuple value",
                        CtValue::Array(_) => "a compile-time array value",
                        CtValue::Schema(_) => "a compile-time Schema",
                        CtValue::FieldSpec(_) => "a compile-time FieldSpec",
                        CtValue::Code(_) => "a compile-time Code fragment",
                        CtValue::TokenStream(_) => "a compile-time TokenStream",
                        CtValue::Function(_) => "a compile-time function reference",
                        CtValue::Member(_) => "an untyped implicit member",
                        _ => "a compile-time-only value",
                    };
                    (
                        diag_msg!(found(&name) " holds " val(ct_desc) " without a runtime type here"),
                        diag_msg!("constant " code(&name) " is declared here"),
                        diag_msg!(
                            "use " code(&name) " at compile time, or initialize it with " code("#run ...")
                            " / an explicit runtime type"
                        ),
                    )
                }
                _ => (
                    diag_msg!(found(&name) " is not a runtime value"),
                    diag_msg!(code(&name) " is declared here"),
                    diag_msg!("use a runtime variable or typed constant here"),
                ),
            },
            EntityKind::Import(_) => (
                diag_msg!(found(&name) " is an imported module, not a value"),
                diag_msg!("module " code(&name) " is imported here"),
                diag_msg!("access a declaration from this module (e.g. " code(format!("{name}.item")) ")"),
            ),
            EntityKind::Library => (
                diag_msg!(found(&name) " is a foreign " code("@library") ", not a value"),
                diag_msg!("library " code(&name) " is declared here"),
                diag_msg!("pass " code(&name) " to " code(format!("@import({name}, ...)"))),
            ),
            EntityKind::Struct => (
                diag_msg!(found(&name) " is a struct type, not a value"),
                diag_msg!("struct " code(&name) " is declared here"),
                diag_msg!("construct an instance with " code(format!("{name}.{{ ... }}"))),
            ),
            EntityKind::Enum => (
                diag_msg!(found(&name) " is an enum type, not a value"),
                diag_msg!("enum " code(&name) " is declared here"),
                diag_msg!("choose a variant of " code(&name) " (e.g. " code(format!("{name}.variant")) ")"),
            ),
            EntityKind::Union => (
                diag_msg!(found(&name) " is a union type, not a value"),
                diag_msg!("union " code(&name) " is declared here"),
                diag_msg!("construct a value with " code(format!("{name}.{{ field = ... }}"))),
            ),
            EntityKind::Trait => (
                diag_msg!(found(&name) " is a trait, not a value"),
                diag_msg!("trait " code(&name) " is declared here"),
                diag_msg!("traits constrain generic parameters (" code(format!("some {name}")) ") or " code(format!("Dyn({name})"))),
            ),
            _ => (
                diag_msg!(found(&name) " cannot be used as a value here"),
                diag_msg!(code(&name) " is declared here"),
                diag_msg!("use a value expression here"),
            ),
        };

        self.emit_error(at, |e| {
            let mut b = e.error(n.into(), diag).found_at_loc(n.into(), label);
            if let Some(loc) = decl_loc {
                b = b.note_at_loc(loc, decl_msg);
            }
            b.help(extra_help.unwrap_or(default_help)).emit()
        })
    }
}
