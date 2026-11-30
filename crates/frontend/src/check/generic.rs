//! Generic bodies (frontend-syntax.md section 19): what a body's bounds say of its binders (`a: Integer`,
//! `where Integer(T)`), checked once; what they don't say is `Deferred`, known and checked per instance.

use smallvec::SmallVec;

use super::{Checker, Visit};
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::names::scope::Lookup;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Checker<'a> {
    /// Whether `t` holds something a generic body doesn't know yet: a binder, a dependent type, a deferred one.
    pub(super) fn is_open(&self, t: TypeId) -> bool {
        match self.s.types.get(t) {
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred => true,
            Type::Nominal { args, .. } => args.iter().any(|a| match a {
                CtValue::Type(t) => self.is_open(*t),
                CtValue::Param { .. } => true,
                _ => false,
            }),
            Type::Ptr { pointee } => self.is_open(*pointee),
            Type::Array { elem, len } => self.is_open(*elem) || matches!(len, CtValue::Param { .. }),
            Type::Tuple { elems, .. } => elems.iter().any(|&e| self.is_open(e)),
            Type::Fn { params, result } => params.iter().any(|&p| self.is_open(p)) || self.is_open(*result),
            _ => false,
        }
    }

    /// `pattern` (a candidate's parameter type with its binders in it, `Tag(T)`) against an argument's type, binding
    /// the binders of `owner` it holds. False when they differ where the pattern is concrete.
    pub(super) fn bind_structural(
        &self,
        pattern: TypeId,
        ty: TypeId,
        owner: EntityId,
        binders: &mut SmallVec<[Option<TypeId>; 4]>,
    ) -> bool {
        if pattern == ty || ty == self.s.types.deferred() {
            return true;
        }
        let types = &self.s.types;
        match (types.get(pattern), types.get(ty)) {
            (Type::Param { owner: o, index }, _) if *o == owner => {
                let i = *index as usize;
                if binders.len() <= i {
                    binders.resize(i + 1, None);
                }
                match binders[i] {
                    Some(b) => b == ty,
                    None => {
                        binders[i] = Some(ty);
                        true
                    }
                }
            }
            (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: ta }) if a == b && pa.len() == ta.len() => {
                pa.iter().zip(ta.iter()).all(|(p, t)| match (p, t) {
                    (CtValue::Type(p), CtValue::Type(t)) => self.bind_structural(*p, *t, owner, binders),
                    (p, t) => p == t,
                })
            }
            (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => self.bind_structural(*p, *t, owner, binders),
            (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) if a == b => {
                self.bind_structural(*p, *t, owner, binders)
            }
            (Type::Tuple { elems: pe, names: pn }, Type::Tuple { elems: te, names: tn }) if pn == tn && pe.len() == te.len() => {
                pe.iter().zip(te.iter()).all(|(&p, &t)| self.bind_structural(p, t, owner, binders))
            }
            (Type::Fn { params: pp, result: pr }, Type::Fn { params: tp, result: tr }) if pp.len() == tp.len() => {
                pp.iter().zip(tp.iter()).all(|(&p, &t)| self.bind_structural(p, t, owner, binders))
                    && self.bind_structural(*pr, *tr, owner, binders)
            }
            _ => !self.holds_param_of(pattern, owner) && pattern == ty,
        }
    }

    /// Whether `t` holds a binder of `owner`.
    pub(super) fn holds_param_of(&self, t: TypeId, owner: EntityId) -> bool {
        match self.s.types.get(t) {
            Type::Param { owner: o, .. } => *o == owner,
            Type::Nominal { args, .. } => args.iter().any(|a| match a {
                CtValue::Type(t) => self.holds_param_of(*t, owner),
                CtValue::Param { owner: o, .. } => *o == owner,
                _ => false,
            }),
            Type::Ptr { pointee } => self.holds_param_of(*pointee, owner),
            Type::Array { elem, .. } => self.holds_param_of(*elem, owner),
            Type::Tuple { elems, .. } => elems.iter().any(|&e| self.holds_param_of(e, owner)),
            Type::Fn { params, result } => {
                params.iter().any(|&p| self.holds_param_of(p, owner)) || self.holds_param_of(*result, owner)
            }
            _ => false,
        }
    }

    /// A type written at `n`, folded with nothing reported: none when it can't be one (an overload's argument).
    pub(super) fn fold_type_quiet(&mut self, n: NodeId) -> Result<Option<TypeId>, Visit> {
        let mut folder = Folder::new(self.s, self.stages);
        folder.generic = true;
        match folder.ty(&self.env(), n) {
            Ok(t) => Ok(Some(t)),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(Stop::Generic) => Ok(Some(self.s.types.deferred())),
            Err(_) => Ok(None),
        }
    }

    /// Whether this body's bounds say `pred(t)`: a parameter's (`a: Integer`), its `where`, its extension's `where`.
    pub(super) fn has_fact(&mut self, pred: EntityId, t: TypeId) -> Result<bool, Visit> {
        if self.walk.facts.is_none() {
            let mut facts = SmallVec::new();
            for p in &self.header.params {
                if let Some(b) = p.bound {
                    facts.push((b, p.ty));
                }
            }
            if let Some(w) = self.header.where_ {
                self.facts_in(w, &mut facts)?;
            }
            if let Some(ext) = self.extension
                && let Header::Extension { where_: Some(w), .. } = self.header(ext)?
            {
                self.facts_in(*w, &mut facts)?;
            }
            self.walk.facts = Some(facts);
        }
        Ok(self.walk.facts.as_ref().is_some_and(|f| f.contains(&(pred, t))))
    }

    /// The `P(T)` calls a `where` states, joined by `&&`.
    fn facts_in(&mut self, n: NodeId, out: &mut SmallVec<[(EntityId, TypeId); 4]>) -> Result<(), Visit> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.facts_in(t.child(n, 0), out),
            K::Binary if self.text(n) == "&&" => {
                self.facts_in(t.child(n, 0), out)?;
                self.facts_in(t.child(n, 1), out)
            }
            K::Call => {
                let callee = t.child(n, 0);
                let args: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
                if t.kind(callee) != K::Name || args.len() != 1 {
                    return Ok(());
                }
                let id = self.tokens.get_identifier(t.token(callee).expect("a name"));
                let pred = match self.lookup_module(id, false) {
                    Lookup::Found(ids) if ids.len() == 1 => ids[0],
                    Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                    _ => return Ok(()),
                };
                if !matches!(self.s.entities.get(pred).kind, EntityKind::Function(_)) {
                    return Ok(());
                }
                if let Some(ty) = self.fold_type_quiet(args[0])? {
                    out.push((pred, ty));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
