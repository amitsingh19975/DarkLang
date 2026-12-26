//! Pattern, `is` / `!is`, and `match` desugaring for [`Desugarer`].

use crate::check::place::Places;
use crate::comptime::value::CtKeyPath;
use crate::types::header::Header;
use crate::check::side::Resolution;
use smallvec::SmallVec;

use super::core::{Cmp, CoreId, CoreRange, DropTarget, Kind, Place, Root};
use super::{Desugarer, Tests, strip_parens};
use crate::ids::TypeId;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::ty::Type;
use crate::types::header::Mode;

impl<'a> Desugarer<'a> {
    /// Whether `v` is an addressable projection rooted in a local or parameter so `Kind::AddrOf(v)`
    /// yields a mutable pointer into the matched scrutinee.
    fn is_addressable_pattern_value(&self, mut v: CoreId) -> bool {
        loop {
            match &self.nodes[v.0 as usize].kind {
                Kind::Local(_) | Kind::Param(_) => return true,
                Kind::Field { base, .. }
                | Kind::Element { base, .. }
                | Kind::ArrayIndex { base, .. }
                | Kind::ArrayElem { base, .. } => v = *base,
                _ => return false,
            }
        }
    }

    /// What matching `p` against `value` (a value of `ty`, read again for each test: a local or a part of one) tests and
    /// binds.
    pub(super) fn pattern(&mut self, p: NodeId, value: CoreId, ty: TypeId, out: &mut Tests) -> Result<(), String> {
        let t = self.tree;
        let bool_ty = self.bool_ty();
        match t.kind(p) {
            K::Wildcard => Ok(()),
            K::PatBind => {
                let mode_node = t.child(p, 0);
                let bty = self.side.ty(p).unwrap_or(ty);
                if t.kind(mode_node) != K::None {
                    let is_inout = t
                        .token(mode_node)
                        .is_some_and(|at| self.tokens.get_token_text(at).as_ref() == "inout");
                    if is_inout && self.is_addressable_pattern_value(value) {
                        let ptr_ty = self.s.types.intern(Type::Ptr { pointee: bty });
                        let addr = self.node(Kind::AddrOf(value), ptr_ty, p);
                        let ptr_local = self.hidden(p, ptr_ty, false);
                        out.binds.push((ptr_local, addr));
                        self.ref_locals.push((self.current_scope, p, ptr_local, bty));
                        return Ok(());
                    }
                    let local = self.local(p, bty);
                    if is_inout {
                        self.locals[local.0 as usize].assigned = true;
                    }
                    out.binds.push((local, value));
                    return Ok(());
                }
                let local = self.local(p, bty);
                out.binds.push((local, value));
                Ok(())
            }
            K::PatVariant => {
                let parts: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let path = parts[0];
                let name = match t.kind(path) {
                    K::ImplicitMember => t
                        .tokens(path)
                        .find(|&at| matches!(self.tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier))
                        .map(|at| self.tokens.get_identifier(at)),
                    K::Member => self.ident(t.child(path, 1)),
                    _ => self.ident(path),
                };
                let index = name.and_then(|n| self.variant_index(ty, n)).ok_or_else(|| self.not_yet(p, "a variant pattern of no variant"))?;
                out.conds.push(self.node(Kind::Is { value, index }, bool_ty, p));
                for (field, &sub) in parts[1..].iter().enumerate() {
                    let pty = self.payload_type(ty, index, field as u32).ok_or_else(|| self.not_yet(sub, "a payload pattern beyond the payload"))?;
                    let v = self.node(Kind::Payload { value, index, field: field as u32 }, pty, sub);
                    self.pattern(sub, v, pty, out)?;
                }
                Ok(())
            }
            K::PatTuple => {
                let elems: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let Type::Tuple { elems: tys, .. } = self.s.types.get(ty) else {
                    return Err(self.not_yet(p, "a tuple pattern of a value that is no tuple"));
                };
                let tys: &'a [TypeId] = tys;
                for (i, &e) in elems.iter().enumerate() {
                    let (sub, ety) = (if t.kind(e) == K::PatField { t.child(e, 1) } else { e }, tys[i]);
                    let sub = if t.kind(e) == K::PatField && t.kind(sub) == K::None { e } else { sub };
                    let v = self.node(Kind::Element { base: value, index: i as u32 }, ety, e);
                    if t.kind(sub) == K::PatField {
                        // `(x)` in a named tuple: binds the element
                        let local = self.local(sub, ety);
                        out.binds.push((local, v));
                    } else {
                        self.pattern(sub, v, ety, out)?;
                    }
                }
                Ok(())
            }
            K::PatArray => {
                let elems: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let elem_ty = match self.s.types.get(ty) {
                    Type::Array { elem, .. } => *elem,
                    Type::Nominal { entity, args }
                        if Some(*entity) == self.s.well_known.fixed_array
                            && let Some(crate::desugar::CtValue::Type(elem)) = args.first() =>
                    {
                        *elem
                    }
                    _ => return Err(self.not_yet(p, "an array pattern of a value that is no fixed array")),
                };
                for (i, &sub) in elems.iter().enumerate() {
                    let v = self.node(Kind::ArrayElem { base: value, index: i as u64 }, elem_ty, sub);
                    self.pattern(sub, v, elem_ty, out)?;
                }
                Ok(())
            }
            K::PatStruct => {
                for f in t.nodes(p).skip(1).collect::<SmallVec<[NodeId; 4]>>() {
                    let name = self.ident(t.child(f, 0)).ok_or_else(|| self.not_yet(f, "a field pattern with no name"))?;
                    let path = self
                        .resolve_field_path(ty, name)
                        .ok_or_else(|| self.not_yet(f, "a field pattern of no field"))?;
                    let mut v = value;
                    let mut fty = ty;
                    for (step_name, step_ty) in path {
                        v = self.node(Kind::Field { base: v, name: step_name }, step_ty, f);
                        fty = step_ty;
                    }
                    let sub = t.child(f, 1);
                    if t.kind(sub) == K::None {
                        let local = self.local(f, fty);
                        out.binds.push((local, v));
                    } else {
                        self.pattern(sub, v, fty, out)?;
                    }
                }
                Ok(())
            }
            K::PatOr => {
                let alt_nodes: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let mut alt_conds: SmallVec<[CoreId; 4]> = SmallVec::with_capacity(alt_nodes.len());
                let mut alt_binds: SmallVec<[SmallVec<[(super::core::LocalId, CoreId); 4]>; 4]> =
                    SmallVec::with_capacity(alt_nodes.len());
                let mut has_binds = false;
                for &alt in &alt_nodes {
                    let mut tests = Tests::default();
                    self.pattern(alt, value, ty, &mut tests)?;
                    if !tests.binds.is_empty() {
                        has_binds = true;
                    }
                    alt_conds.push(self.all(&tests.conds, alt));
                    alt_binds.push(tests.binds);
                }
                if has_binds {
                    // Canonicalize bindings across alternatives by identifier name: alias every alternative's
                    // `PatBind` CST node in `self.local_of` to the first alternative's `LocalId`, and build
                    // an `if cond_0 { v_0 } else if cond_1 { v_1 } else { v_last }` value for each binding.
                    let first_binds = alt_binds[0].clone();
                    for &(shared_local, _) in &first_binds {
                        let Some(name) = self.locals[shared_local.0 as usize].name else {
                            return Err(self.not_yet(p, "an unnamed binding in an or-pattern"));
                        };
                        let bty = self.locals[shared_local.0 as usize].ty;
                        let mut per_alt: SmallVec<[(CoreId, CoreId); 4]> =
                            SmallVec::with_capacity(alt_nodes.len());
                        for (i, binds) in alt_binds.iter().enumerate() {
                            let Some(&(alt_local, alt_val)) = binds
                                .iter()
                                .find(|&&(l, _)| self.locals[l.0 as usize].name == Some(name))
                            else {
                                return Err(self.not_yet(
                                    alt_nodes[i],
                                    "an or-pattern whose alternatives don't bind the same names",
                                ));
                            };
                            if alt_local != shared_local {
                                for (_, _, mapped) in self.local_of.iter_mut() {
                                    if *mapped == alt_local {
                                        *mapped = shared_local;
                                    }
                                }
                            }
                            per_alt.push((alt_conds[i], alt_val));
                        }
                        let mut combined = per_alt.last().expect("non-empty or-pattern").1;
                        for &(cond, val) in per_alt[..per_alt.len() - 1].iter().rev() {
                            combined = self.node(
                                Kind::If { cond, then: val, otherwise: Some(combined) },
                                bty,
                                p,
                            );
                        }
                        out.binds.push((shared_local, combined));
                    }
                }
                // `a | b`: any of them
                let mut any: Option<CoreId> = None;
                for c in alt_conds.into_iter().rev() {
                    any = Some(match any {
                        None => c,
                        Some(rest) => {
                            let yes = self.node(Kind::Bool(true), bool_ty, p);
                            self.node(Kind::If { cond: c, then: yes, otherwise: Some(rest) }, bool_ty, p)
                        }
                    });
                }
                if let Some(c) = any {
                    out.conds.push(c);
                }
                Ok(())
            }
            K::PatValue => {
                let e = strip_parens(t, t.child(p, 0));
                // `lo..=hi`, `lo..hi`: within the range
                if t.kind(e) == K::Binary
                    && let Some(op) = self.ident(e)
                    && (op == self.s.common.dot_dot || op == self.s.common.dot_dot_eq)
                {
                    let operands: SmallVec<[NodeId; 2]> = t.nodes(e).collect();
                    let (lo, hi) = (self.literal(operands[0], ty)?, self.literal(operands[1], ty)?);
                    out.conds.push(self.node(Kind::Compare { op: Cmp::Ge, a: value, b: lo }, bool_ty, p));
                    if op == self.s.common.dot_dot_eq {
                        out.conds.push(self.node(Kind::Compare { op: Cmp::Le, a: value, b: hi }, bool_ty, p));
                    } else {
                        let le = self.node(Kind::Compare { op: Cmp::Ge, a: value, b: hi }, bool_ty, p);
                        out.conds.push(self.node(Kind::Not(le), bool_ty, p));
                    }
                    return Ok(());
                }
                let lit = self.literal(e, ty)?;
                out.conds.push(self.node(Kind::Compare { op: Cmp::Eq, a: value, b: lit }, bool_ty, p));
                Ok(())
            }
            kind => Err(self.not_yet(p, &format!("a `{}` pattern", kind.name()))),
        }
    }

    /// A literal in a pattern, of the matched type.
    fn literal(&mut self, n: NodeId, ty: TypeId) -> Result<CoreId, String> {
        let t = self.tree;
        let n = strip_parens(t, n);
        match t.kind(n) {
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                match self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128() {
                    Some(v) => Ok(self.node(Kind::Int(v), ty, n)),
                    None => Ok(self.node(Kind::BigInt(n), ty, n)),
                }
            }
            K::Suffixed => self.literal(t.child(n, 0), ty),
            K::Real => Ok(self.node(Kind::Real(n), ty, n)),
            K::Prefix => match self.negative(n) {
                Some(v) => Ok(self.node(Kind::Int(v), ty, n)),
                None if t.nodes(n).next().is_some_and(|op| {
                    let inner = if t.kind(op) == K::Suffixed { t.child(op, 0) } else { op };
                    t.kind(inner) == K::Int
                }) && t.token(n).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.minus) =>
                {
                    Ok(self.node(Kind::BigInt(n), ty, n))
                }
                None if t.nodes(n).next().is_some_and(|op| {
                    let inner = if t.kind(op) == K::Suffixed { t.child(op, 0) } else { op };
                    t.kind(inner) == K::Real
                }) && t.token(n).is_some_and(|tok| self.tokens.get_identifier(tok) == self.s.common.minus) =>
                {
                    let op = t.nodes(n).next().unwrap();
                    let op = if t.kind(op) == K::Suffixed { t.child(op, 0) } else { op };
                    let at = t.token(op).expect("a real literal's token");
                    let r = self.tokens.value_store.get_real(&self.tokens.get_real_literal(at));
                    let f = dark_lang_dil::vm::num::literal(
                        dark_lang_dil::parser::ir::types::FloatKind::F64,
                        &r.mantissa,
                        &r.exponent,
                        r.is_decimal,
                    )
                    .and_then(|v| v.float())
                    .map_err(|_| self.not_yet(n, "a float literal that does not fit in f64"))?;
                    Ok(self.node(Kind::Const(crate::comptime::value::CtValue::float(-f)), ty, n))
                }
                None => Err(self.not_yet(n, "a pattern value that is no integer, float, or `bool` literal")),
            },
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                Ok(self.node(Kind::Bool(self.tokens.get_kind(at) == Tok::TrueLiteral), ty, n))
            }
            K::Char => {
                let at = t.token(n).expect("a char literal's token");
                let code = i128::from(self.tokens.get_char_literal(at) as u32);
                Ok(self.node(Kind::Int(code), ty, n))
            }
            K::Str => {
                let at = t.token(n).expect("a literal's token");
                let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(at));
                Ok(self.node(Kind::Bytes(std::sync::Arc::from(text.as_bytes())), ty, n))
            }
            K::Name => Ok(self.node(Kind::Fold { file: self.file, node: n }, ty, n)),
            _ => Err(self.not_yet(n, "a pattern value that is no integer, float, `bool`, `char`, `str`, or constant")),
        }
    }

    /// The local a subject is read from: a local or a parameter as it is, anything else bound once.
    /// `written is pattern` as `path.extract(root) is .some(inner)` of a case path known here, whose variant holds one
    /// value: the root, the variant's place and `inner`.
    fn extracted(&self, written: NodeId, pattern: NodeId) -> Option<(NodeId, u32, NodeId)> {
        let t = self.tree;
        let call = self.unwrap_parens(written);
        if t.kind(call) != K::Call || t.kind(pattern) != K::PatVariant {
            return None;
        }
        let callee = t.child(call, 0);
        let is_extract = [callee, call].iter().any(|&at| {
            matches!(self.side.res(at), Resolution::Entity(f) if Some(f) == self.s.well_known.case_path_extract)
        });
        if !is_extract || t.kind(callee) != K::Member {
            return None;
        }
        let root = t.nodes(call).nth(1)?;
        let Some(CtKeyPath::Case { root: of, index, .. }) = self.side.keypath(self.unwrap_parens(t.child(callee, 0))) else {
            return None;
        };
        let Type::Nominal { entity, .. } = self.s.types.get(*of) else { return None };
        let Some(Header::Enum(h)) = self.s.entities.header(*entity) else { return None };
        if h.variants.get(*index as usize)?.payload.len() != 1 {
            return None;
        }
        let mut parts = t.nodes(pattern);
        let path = parts.next()?;
        let named_some = t
            .tokens(path)
            .any(|at| matches!(self.tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier)
                && self.tokens.get_identifier(at) == self.s.common.some);
        let (inner, more) = (parts.next()?, parts.next());
        (named_some && more.is_none()).then_some((root, *index, inner))
    }

    fn subject(&mut self, n: NodeId, stmts: &mut Vec<CoreId>) -> Result<(CoreId, TypeId), String> {
        let ty = self.ty(n)?;
        let v = self.expr(n)?;
        if matches!(self.nodes[v.0 as usize].kind, Kind::Local(_) | Kind::Param(_)) {
            return Ok((v, ty));
        }
        let local = self.hidden(n, ty, false);
        stmts.push(self.node(Kind::Let { local, value: v }, self.unit(), n));
        Ok((self.node(Kind::Local(local), ty, n), ty))
    }

    /// Whether the value matched at `n` stays with whatever it is part of: what is bound out of it is only a view. A
    /// linear one is moved into the `match`.
    fn is_lent(&self, n: NodeId, ty: TypeId) -> bool {
        let places = Places { s: self.s, tree: self.tree, tokens: self.tokens, side: self.side, header: self.h };
        places.is_part(n)
            && !matches!(crate::types::layout::explicit_drop_info_of_ty(self.s, self.stages, ty), Ok(Some(_)))
    }

    /// What a payload bound out of `subject` takes ownership from. A borrowed parameter keeps its payload.
    fn taken_from(&self, subject: CoreId, ty: TypeId) -> Option<DropTarget> {
        let target = match self.nodes[subject.0 as usize].kind {
            // (a copy of a global or of a captured value is bound to a hidden local, which owns nothing)
            Kind::Local(l) if self.locals[l.0 as usize].name.is_none() => {
                Some(DropTarget::Local(l)).filter(|&t| self.owned_targets.iter().any(|&(owned, _)| owned == t))?
            }
            Kind::Local(l) => DropTarget::Local(l),
            Kind::Param(p) if self.owned_targets.iter().any(|&(t, _)| t == DropTarget::Param(p)) => DropTarget::Param(p),
            _ => return None,
        };
        (!self.is_primitive_no_drop(ty)).then_some(target)
    }

    /// Whether `id` is what a call gave as a value of its own, `unsafe` blocks around it aside.
    fn is_call_result(&self, mut id: CoreId) -> bool {
        while let Kind::Block { value: Some(v), .. } = self.nodes[id.0 as usize].kind {
            id = v;
        }
        let Kind::Call { f, .. } = self.nodes[id.0 as usize].kind else { return false };
        matches!(self.s.entities.header(f), Some(Header::Function(h))
            if h.result_mode_binder.is_none() && !matches!(h.result_mode, Mode::In | Mode::Inout))
    }

    /// Whether the value a `match`'s subject is bound to is owned by nothing yet. An `@unsafe` call's result is taken to
    /// be: it may copy what something else owns, which is the caller's to know.
    fn is_new_subject(&self, subject: CoreId) -> bool {
        let Kind::Local(local) = self.nodes[subject.0 as usize].kind else { return false };
        let value = self.nodes.iter().rev().find_map(|node| match node.kind {
            Kind::Let { local: l, value } if l == local => Some(value),
            _ => None,
        });
        value.is_some_and(|v| {
            let owned = &self.owned_targets;
            let core = super::temporaries::Values {
                s: self.s,
                nodes: &self.nodes,
                items: &self.items,
                closures: &self.closures,
                owned: &|l| owned.iter().any(|&(t, _)| t == DropTarget::Local(l)),
                moved_into: &|l| {
                self.drop_facts.moved.iter().any(|&(into, from)| {
                    into == l
                        && matches!(from, super::DropTarget::Local(f) if self.locals[f.0 as usize].name.is_none())
                })
            },
            };
            core.is_new(self.stages, v) || self.is_call_result(v)
        })
    }

    /// A value made only to be matched has no other owner: it is dropped here, or, where a name takes a part of it
    /// that needs dropping, that name owns it. Gives what to add where the pattern matched.
    fn own_temporary(
        &mut self,
        written: NodeId,
        subject: CoreId,
        ty: TypeId,
        binds: &[(super::LocalId, CoreId)],
        at: NodeId,
    ) -> Option<CoreId> {
        if !self.is_new_subject(subject) || self.is_primitive_no_drop(ty) || self.is_lent(written, ty) {
            return None;
        }
        let Kind::Local(l) = self.nodes[subject.0 as usize].kind else { return None };
        let target = DropTarget::Local(l);
        self.register_owned(target, ty);
        let mut taken = SmallVec::<[super::LocalId; 4]>::new();
        for &(local, _) in binds {
            let held = self.locals[local.0 as usize].ty;
            if !self.is_primitive_no_drop(held) {
                self.register_owned(DropTarget::Local(local), held);
                self.drop_facts.moved.push((local, target));
                taken.push(local);
            }
        }
        if taken.is_empty() {
            return None;
        }
        let mark = self.node(Kind::MarkMoved(target), self.unit(), at);
        if self.is_named(target) {
            self.views.push(super::View { mark, from: target, binds: taken });
        }
        Some(mark)
    }

    /// `x is p`, `x !is p`: whether it matches; the bindings are set where it does.
    pub(super) fn is(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let bool_ty = self.ty(n)?;
        let mut stmts = Vec::new();
        let mut tests = Tests::default();
        // `path.extract(x) is .some(p)` is `x` being that variant and `p` its payload: no `Option` is made, which for a
        // payload that is a view (a `str`) would be a borrowed buffer stored where it may not be
        let (subject, subject_ty) = match self.extracted(t.child(n, 0), t.child(n, 1)) {
            Some((root, index, inner)) => {
                let (subject, ty) = self.subject(root, &mut stmts)?;
                tests.conds.push(self.node(Kind::Is { value: subject, index }, bool_ty, n));
                let held = self.payload_type(ty, index, 0).ok_or_else(|| self.not_yet(n, "a payload pattern beyond the payload"))?;
                let value = self.node(Kind::Payload { value: subject, index, field: 0 }, held, inner);
                self.pattern(inner, value, held, &mut tests)?;
                (subject, ty)
            }
            None => {
                let (subject, ty) = self.subject(t.child(n, 0), &mut stmts)?;
                self.pattern(t.child(n, 1), subject, ty, &mut tests)?;
                (subject, ty)
            }
        };
        let moved = self.own_temporary(t.child(n, 0), subject, subject_ty, &tests.binds, n);
        // Fast path: when `x is p` / `x !is p` introduces no bindings, emit the predicate directly
        // without a redundant 3-block `if cond { true } else { false }` branch.
        if tests.binds.is_empty() {
            let cond = self.all(&tests.conds, n);
            let test = if t.kind(n) == K::Is {
                cond
            } else {
                self.node(Kind::Not(cond), bool_ty, n)
            };
            if stmts.is_empty() {
                return Ok(test);
            }
            let stmts = self.push_items(&stmts);
            return Ok(self.node(Kind::Block { stmts, value: Some(test) }, bool_ty, n));
        }
        // the names are new at each test, matched or not: none is what a turn before moved out of it
        if self.lenient {
            for &(local, _) in &tests.binds {
                let unit = self.node(Kind::Unit, self.unit(), n);
                stmts.push(self.node(Kind::Let { local, value: unit }, self.unit(), n));
            }
        }
        // the bindings are set when it matches: they live in slots read where the test holds
        let mut then = SmallVec::<[CoreId; 4]>::new();
        for &(local, v) in &tests.binds {
            self.locals[local.0 as usize].assigned = true;
            let ty = self.locals[local.0 as usize].ty;
            then.push(self.node(
                Kind::Assign { place: Place { root: Root::Local(local), fields: CoreRange::EMPTY, ty }, value: v },
                self.unit(),
                n,
            ));
        }
        then.extend(moved);
        let matched = self.node(Kind::Bool(t.kind(n) == K::Is), bool_ty, n);
        let then_stmts = self.push_items(&then);
        let then = self.node(Kind::Block { stmts: then_stmts, value: Some(matched) }, bool_ty, n);
        let missed = self.node(Kind::Bool(t.kind(n) != K::Is), bool_ty, n);
        let cond = self.all(&tests.conds, n);
        let test = self.node(Kind::If { cond, then, otherwise: Some(missed) }, bool_ty, n);
        if stmts.is_empty() {
            return Ok(test);
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: Some(test) }, bool_ty, n))
    }

    /// `.some(x) := value else { ... }`: the names are set where the value matches, and the block runs where it does not.
    pub(super) fn let_else(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        let mut stmts = Vec::new();
        let mut tests = Tests::default();
        let (subject, ty) = self.subject(t.child(n, 1), &mut stmts)?;
        self.pattern(t.child(n, 0), subject, ty, &mut tests)?;
        let mut then = SmallVec::<[CoreId; 4]>::new();
        for &(local, v) in &tests.binds {
            self.locals[local.0 as usize].assigned = true;
            let ty = self.locals[local.0 as usize].ty;
            let place = Place { root: Root::Local(local), fields: CoreRange::EMPTY, ty };
            then.push(self.node(Kind::Assign { place, value: v }, unit, n));
        }
        then.extend(self.own_temporary(t.child(n, 1), subject, ty, &tests.binds, n));
        let then = self.push_items(&then);
        let then = self.node(Kind::Block { stmts: then, value: None }, unit, n);
        let otherwise = self.expr(t.child(n, 2))?;
        let cond = self.all(&tests.conds, n);
        stmts.push(self.node(Kind::If { cond, then, otherwise: Some(otherwise) }, unit, n));
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
    }

    /// `a ?? b`: `if a holds a value { it } else { b }`, so `b` runs only without one (for `{ |err| ... }`, with the error
    /// bound). Payloads move and drop as in a `match`.
    pub(super) fn coalesce(&mut self, n: NodeId, lhs: NodeId, rhs: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let ty = self.ty(n)?;
        let mut stmts = Vec::new();
        let (subject, subject_ty) = self.subject(lhs, &mut stmts)?;
        let fallible = crate::types::header::Fallible::of(self.s, subject_ty).ok_or_else(|| self.not_yet(n, "`??` of this type"))?;
        let lent = self.is_lent(lhs, subject_ty);
        if !lent
            && !stmts.is_empty()
            && self.is_new_subject(subject)
            && !self.is_primitive_no_drop(subject_ty)
            && let Kind::Local(l) = self.nodes[subject.0 as usize].kind
        {
            self.register_owned(DropTarget::Local(l), subject_ty);
        }
        let subject_target = self.taken_from(subject, subject_ty).filter(|_| !lent);
        // a payload that needs dropping takes the subject's place
        let moves = |this: &mut Self, held: TypeId| subject_target.filter(|_| !this.is_primitive_no_drop(held));
        let first_local = self.locals.len();
        // `if subject holds a value { it } else { what to do without one }`
        let found = {
            let bool_ty = self.bool_ty();
            let never = self.s.types.never();
            let unit = self.unit();
            // the value
            let mut taken = SmallVec::<[CoreId; 4]>::new();
            let value = (ty != unit).then(|| {
                let held = self.node(Kind::Payload { value: subject, index: fallible.value_variant, field: 0 }, ty, n);
                let Some(st) = moves(self, fallible.value) else { return held };
                let local = self.hidden(n, ty, false);
                taken.push(self.node(Kind::Let { local, value: held }, unit, n));
                taken.push(self.node(Kind::MarkMoved(st), unit, n));
                self.drop_facts.moved.push((local, st));
                self.node(Kind::Local(local), ty, n)
            });
            let taken = self.push_items(&taken);
            let taken = self.node(Kind::Block { stmts: taken, value }, ty, n);
            let cond = self.node(Kind::Is { value: subject, index: fallible.value_variant }, bool_ty, n);
            // what to do without one
            let mut rest = SmallVec::<[CoreId; 4]>::new();
            // `$err` is a name too: the error is held for it as for a `|...|`
            let mentions = t.error_names(self.tokens, rhs).len();
            if mentions > 0 {
                let held = fallible.error.ok_or_else(|| self.not_yet(rhs, "`$err` of an `Option`"))?;
                let error = self.node(Kind::Payload { value: subject, index: fallible.other_variant, field: 0 }, held, rhs);
                let local = self.hidden(rhs, held, false);
                rest.push(self.node(Kind::Let { local, value: error }, unit, rhs));
                if let Some(st) = moves(self, held) {
                    rest.push(self.node(Kind::MarkMoved(st), unit, n));
                    self.register_owned(DropTarget::Local(local), held);
                    self.drop_facts.moved.push((local, st));
                }
                self.errors.push(local);
            }
            let body = if t.kind(rhs) == K::Handler {
                if let Some(param) = t.nodes(t.child(rhs, 1)).next() {
                    let held = fallible.error.ok_or_else(|| self.not_yet(rhs, "an error name for an `Option`"))?;
                    let error = self.node(Kind::Payload { value: subject, index: fallible.other_variant, field: 0 }, held, rhs);
                    let mut tests = Tests::default();
                    self.pattern(t.child(param, 0), error, held, &mut tests)?;
                    for &(local, v) in &tests.binds {
                        rest.push(self.node(Kind::Let { local, value: v }, unit, rhs));
                    }
                    if !tests.binds.is_empty()
                        && let Some(st) = moves(self, held)
                    {
                        rest.push(self.node(Kind::MarkMoved(st), unit, n));
                        for &(local, _) in &tests.binds {
                            let bty = self.locals[local.0 as usize].ty;
                            self.register_owned(DropTarget::Local(local), bty);
                            self.drop_facts.moved.push((local, st));
                        }
                    }
                }
                self.expr(t.child(rhs, 3))?
            } else {
                self.expr(rhs)?
            };
            if mentions > 0 {
                self.errors.pop();
            }
            let diverges = self.ty_of(body) == never;
            let value = if !diverges && ty != unit {
                Some(self.arm_value(body, first_local, rhs))
            } else {
                rest.push(self.discard(body, rhs));
                None
            };
            let rest = self.push_items(&rest);
            let rest = self.node(Kind::Block { stmts: rest, value }, if diverges { never } else { ty }, rhs);
            self.node(Kind::If { cond, then: taken, otherwise: Some(rest) }, ty, n)
        };
        if stmts.is_empty() {
            return Ok(found);
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: Some(found) }, ty, n))
    }

    /// `match x { p if g => e, ... }`: a scope each arm leaves with its value when its pattern and guard hold.
    pub(super) fn match_(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        let ty = self.side.ty(n).unwrap_or(self.unit());
        let mut stmts = Vec::new();
        let (subject, subject_ty) = self.subject(captures[0], &mut stmts)?;
        let lent = self.is_lent(captures[0], subject_ty);
        // If `subject` created a fresh hidden temporary (not an outer local/param), register it as owned so
        // `drops::insert_last_use_drops` drops it on any arm that does not consume its payload.
        if !lent
            && !stmts.is_empty()
            && self.is_new_subject(subject)
            && !self.is_primitive_no_drop(subject_ty)
            && let Kind::Local(l) = self.nodes[subject.0 as usize].kind
        {
            self.register_owned(DropTarget::Local(l), subject_ty);
        }
        let subject_target = self.taken_from(subject, subject_ty).filter(|_| !lent);
        let is_open_enum = matches!(
            *self.s.types.get(subject_ty),
            Type::Nominal { entity, .. }
                if self.s.entities.get(entity).kind == crate::units::entity::EntityKind::Enum
                    && matches!(
                        self.s.entities.header(entity),
                        Some(crate::types::header::Header::Enum(h)) if h.repr.contains(&self.s.common.open)
                    )
        );
        let id = self.enter_loop(false, false, Some(self.s.common.match_), None);
        let result = (|| {
            let mut arms = SmallVec::<[CoreId; 8]>::new();
            let arm_nodes: SmallVec<[NodeId; 4]> = t.nodes(captures[1]).collect();
            let mut unconditional_last = false;
            for (idx, &arm) in arm_nodes.iter().enumerate() {
                let parts: SmallVec<[NodeId; 3]> = t.nodes(arm).collect();
                let (p, guard, body) = (parts[0], parts[1], parts[2]);
                let is_last = idx + 1 == arm_nodes.len();
                let unguarded = t.kind(guard) == K::None;
                let first_local = self.locals.len();
                let mut tests = Tests::default();
                self.pattern(p, subject, subject_ty, &mut tests)?;
                let mut inner = SmallVec::<[CoreId; 4]>::new();
                for &(local, v) in &tests.binds {
                    inner.push(self.node(Kind::Let { local, value: v }, self.unit(), arm));
                }
                // a guard only looks at the bindings: the next arm has the whole subject if it fails
                let guard = if unguarded { None } else { Some(self.expr(guard)?) };
                let mut arm_body_stmts = SmallVec::<[CoreId; 6]>::new();
                if let Some(st) = subject_target
                    && tests.binds.iter().any(|&(local, _)| !self.is_primitive_no_drop(self.locals[local.0 as usize].ty))
                {
                    let mut held = SmallVec::<[super::LocalId; 4]>::new();
                    for &(local, _) in &tests.binds {
                        let bty = self.locals[local.0 as usize].ty;
                        let mut owned = local;
                        if !unguarded && !self.is_primitive_no_drop(bty) {
                            // past the guard, the name is a local of its own that owns the value
                            owned = self.hidden(arm, bty, false);
                            let seen = self.node(Kind::Local(local), bty, arm);
                            arm_body_stmts.push(self.node(Kind::Let { local: owned, value: seen }, self.unit(), arm));
                            if let Some(&(scope, decl, _)) = self.local_of.iter().rev().find(|l| l.2 == local) {
                                self.local_of.push((scope, decl, owned));
                            }
                        }
                        self.register_owned(DropTarget::Local(owned), bty);
                        self.drop_facts.moved.push((owned, st));
                        held.push(owned);
                    }
                    let mark = self.node(Kind::MarkMoved(st), self.unit(), arm);
                    if self.is_named(st) {
                        self.views.push(super::View { mark, from: st, binds: held });
                    }
                    arm_body_stmts.push(mark);
                }
                let raw_value = self.expr(body)?;
                let value = if ty != self.unit() && self.ty_of(raw_value) != self.s.types.never() {
                    self.arm_value(raw_value, first_local, arm)
                } else {
                    raw_value
                };
                let leave = if ty != self.unit() && self.ty_of(value) != self.s.types.never() {
                    if !arm_body_stmts.is_empty() {
                        arm_body_stmts.push(self.node(Kind::Break { to: id, value: Some(value) }, self.unit(), arm));
                        let st = self.push_items(&arm_body_stmts);
                        self.node(Kind::Block { stmts: st, value: None }, self.unit(), arm)
                    } else {
                        self.node(Kind::Break { to: id, value: Some(value) }, self.unit(), arm)
                    }
                } else {
                    arm_body_stmts.push(if ty == self.unit() { self.discard(value, arm) } else { value });
                    arm_body_stmts.push(self.node(Kind::Break { to: id, value: None }, self.unit(), arm));
                    let pair = self.push_items(&arm_body_stmts);
                    self.node(Kind::Block { stmts: pair, value: None }, self.unit(), arm)
                };
                let leave = match guard {
                    Some(g) => self.node(Kind::If { cond: g, then: leave, otherwise: None }, self.unit(), arm),
                    None => leave,
                };
                inner.push(leave);
                let inner_stmts = self.push_items(&inner);
                let inner = self.node(Kind::Block { stmts: inner_stmts, value: None }, self.unit(), arm);
                // The checker already proved `match` exhaustive: if execution reaches the final
                // unguarded arm (on a closed type), its pattern is guaranteed to hold, so skip the
                // redundant branch + `llvm.unreachable` (which otherwise turns into `@llvm.assume`).
                let skip_test = tests.conds.is_empty()
                    || (is_last
                        && unguarded
                        && !is_open_enum
                        && !matches!(*self.s.types.get(subject_ty), Type::Error | Type::Deferred));
                let arm_node = if skip_test {
                    if is_last && unguarded {
                        unconditional_last = true;
                    }
                    inner
                } else {
                    let cond = self.all(&tests.conds, arm);
                    self.node(Kind::If { cond, then: inner, otherwise: None }, self.unit(), arm)
                };
                arms.push(arm_node);
            }
            if !unconditional_last {
                // every case is an arm's (the checker said it is exhaustive)
                arms.push(self.node(Kind::Unreachable, self.unit(), n));
            }
            let arms_stmts = self.push_items(&arms);
            Ok::<_, String>(self.node(Kind::Block { stmts: arms_stmts, value: None }, self.unit(), n))
        })();
        self.leave();
        let body = result?;
        let scope = self.node(Kind::Scope { id, body }, ty, n);
        if stmts.is_empty() {
            return Ok(scope);
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: Some(scope) }, ty, n))
    }
}
