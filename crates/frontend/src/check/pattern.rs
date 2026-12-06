//! Patterns, `match` exhaustiveness, branch joining, and built-in form checking (`if`, `while`, `match`, `for`).

use dark_lang_common::index::Index;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, DefaultType, Problem, SubjectKind, Val, Visit, first};
use crate::comptime::value::CtValue;
use dark_lang_common::value_store::IdentifierId;
use crate::ids::{EntityId, TypeId};
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, Variant};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Checker<'a> {
    /// A `match` arm's, loop clause's, or `is` test's pattern, at its root: the scrutinee's type, then the whole pattern
    /// against it, top-down, so its bindings have types before the body reads them.
    pub(super) fn pattern_root(&mut self, root: NodeId, subject: NodeId, kind: SubjectKind) -> Visit {
        let ty = match self.value(subject).and_then(|v| self.settle(subject, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if ty == self.s.types.error() {
            return Visit::Error;
        }
        // a loop clause matches what the iterable gives
        let ty = if kind == SubjectKind::Loop {
            match self.element_type(root, subject, ty) {
                Ok(e) => e,
                Err(v) => return v,
            }
        } else {
            ty
        };
        if ty == self.s.types.error() {
            return Visit::Error;
        }
        match self.pattern(root, ty) {
            Ok(()) => {
                if kind == SubjectKind::Is {
                    self.is_scopes(root);
                }
                Visit::Done(ty)
            }
            Err(Visit::Error) => {
                // its bindings have no type: what reads them is poisoned too, quietly
                for i in first(self.tree, root).index()..root.index() {
                    let n = NodeId::new(i as i32);
                    if self.is_binding(n) {
                        self.side.set(n, NodeState::Poison, None);
                    }
                }
                Visit::Error
            }
            Err(v) => v,
        }
    }

    /// The pattern `p` against a value of type `ty`: `_`, a binding, a literal, a variant with its payload's patterns,
    /// an or-pattern.
    pub(super) fn pattern(&mut self, p: NodeId, ty: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        // against what a generic body doesn't know yet: its bindings are the instance's too
        if ty == self.s.types.deferred() {
            for i in first(t, p).index()..=p.index() {
                let n = NodeId::new(i as i32);
                if self.is_binding(n) || n == p {
                    self.side.set(n, NodeState::Done, Some(ty));
                }
            }
            return Ok(());
        }
        match t.kind(p) {
            K::Wildcard | K::PatBind => {}
            K::PatValue => {
                let lit = t.child(p, 0);
                let fits = match t.kind(lit) {
                    K::Int => match self.int(lit)? {
                        Val::Int(i) => self.literal_fits(i, ty) == Some(true),
                        Val::BigInt(b) => self.big_literal_fits(b, ty) == Some(true),
                        _ => false,
                    },
                    K::Prefix => match self.negative_literal_val(lit) {
                        Some(Val::Int(i)) => self.literal_fits(i, ty) == Some(true),
                        Some(Val::BigInt(b)) => self.big_literal_fits(b, ty) == Some(true),
                        _ => return Err(self.unchecked(p, "this pattern")),
                    },
                    K::Bool => self.default_type(DefaultType::Bool)? == ty,
                    K::Str => self.default_type(DefaultType::String)? == ty,
                    _ => return Err(self.unchecked(p, "this pattern")),
                };
                if !fits {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                }
            }
            K::PatVariant => {
                let path = t.child(p, 0);
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                let Some(name) = name else { return Err(Visit::Error) };
                let Type::Nominal { entity, args } = self.s.types.get(ty) else {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                };
                let (entity, args): (EntityId, &'a [CtValue]) = (*entity, args);
                let Header::Enum(h) = self.header(entity)? else {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                };
                let Some(v) = h.variants.iter().find(|v| v.name == name) else {
                    let (name, suggestion) = self.no_variant(entity, name);
                    let ty = self.ty_name(ty);
                    return self.problem(path, Problem::NoVariant { name, ty, suggestion });
                };
                let subs: SmallVec<[NodeId; 4]> = t.nodes(p).skip(1).collect();
                if subs.len() != v.payload.len() {
                    let variant = format!(".{}", self.s.stores.identifiers().get(name));
                    let shape = self.variant_shape(v, entity, args);
                    let problem = Problem::PayloadCount { variant, expected: v.payload.len(), found: subs.len() };
                    return self.problem(p, problem.help(format!("it is `{shape}`: a pattern for each value, `_` for one it ignores")));
                }
                for (&sub, &pt) in subs.iter().zip(&v.payload) {
                    let pt = self.subst(pt, entity, args);
                    self.pattern(sub, pt)?;
                }
            }
            K::PatOr => {
                for alt in t.nodes(p) {
                    self.pattern(alt, ty)?;
                }
            }
            K::PatTuple => self.tuple_pattern(p, ty)?,
            K::PatStruct => self.struct_pattern(p, ty)?,
            _ => return Err(self.unchecked(p, "this pattern")),
        }
        self.side.set(p, NodeState::Done, Some(ty));
        Ok(())
    }

    /// Whether `n` binds a name: `x`, `inout x`, a struct pattern's shorthand field (`Point{ x }`).
    pub(super) fn is_binding(&self, n: NodeId) -> bool {
        let t = self.tree;
        match t.kind(n) {
            K::PatBind => true,
            K::PatField => t.kind(t.child(n, 1)) == K::None,
            _ => false,
        }
    }

    /// Whether `p` matches every value: `_`, a binding, or a tuple or struct pattern of such.
    fn irrefutable(&self, p: NodeId) -> bool {
        let t = self.tree;
        match t.kind(p) {
            K::Wildcard | K::PatBind => true,
            K::PatTuple => t.nodes(p).all(|e| self.irrefutable(e)),
            K::PatStruct => t.nodes(p).skip(1).all(|f| self.irrefutable(f)),
            K::PatField => {
                let sub = t.child(p, 1);
                t.kind(sub) == K::None || self.irrefutable(sub)
            }
            _ => false,
        }
    }

    /// `(a, b)`, `(x = a, y = b)` against a tuple type: a pattern for each element.
    fn tuple_pattern(&mut self, p: NodeId, ty: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        let subs: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
        let (elems, names): (&'a [TypeId], &'a [IdentifierId]) = match self.s.types.get(ty) {
            Type::Tuple { elems, names } => (elems, names),
            _ => {
                let ty = self.ty_name(ty);
                return self.problem(p, Problem::PatternMismatch(ty));
            }
        };
        if subs.len() != elems.len() {
            let shape = self.ty_name(ty);
            let found = format!("{} element(s)", subs.len());
            let help = format!("it is `{shape}`: a pattern for each element, `_` for one it ignores");
            return self.problem(p, Problem::Mismatch { expected: shape, found }.help(help));
        }
        for (i, &sub) in subs.iter().enumerate() {
            let (pat, elem) = if t.kind(sub) == K::PatField {
                let name = self.tokens.get_identifier(t.token(t.child(sub, 0)).expect("a name"));
                match names.iter().position(|&n| n == name) {
                    Some(at) => (t.child(sub, 1), elems[at]),
                    None => {
                        let p = Problem::NoField { name: self.text(t.child(sub, 0)), ty: self.ty_name(ty), suggestion: None };
                        return self.problem(sub, p);
                    }
                }
            } else {
                (sub, elems[i])
            };
            self.pattern(pat, elem)?;
        }
        Ok(())
    }

    /// `Point.{ x = 0, y }` or `.{ x = 0, y }` against a struct: the named fields' patterns (a bare name binds the field).
    fn struct_pattern(&mut self, p: NodeId, ty: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        let written_node = t.child(p, 0);
        if t.kind(written_node) != K::None {
            let written = self.fold_type(written_node)?;
            if written != ty {
                let (expected, found) = (self.ty_name(ty), self.ty_name(written));
                return self.problem(written_node, Problem::Mismatch { expected, found });
            }
        } else {
            let is_record = matches!(
                self.s.types.get(ty),
                Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Struct
            );
            if !is_record {
                let ty_name = self.ty_name(ty);
                return self.problem(p, Problem::PatternMismatch(ty_name));
            }
        }
        for field in t.nodes(p).skip(1) {
            let name_node = t.child(field, 0);
            let name = self.tokens.get_identifier(t.token(name_node).expect("a name"));
            let fty = match self.field_lookup(ty, name)? {
                super::record::FieldLookup::Found(fty) => fty,
                super::record::FieldLookup::Private { vis } => {
                    return self.problem(name_node, self.private_field_problem(ty, name, vis));
                }
                super::record::FieldLookup::Missing => {
                    let problem = self.no_field_problem(ty, name);
                    return self.problem(name_node, problem);
                }
            };
            let sub = t.child(field, 1);
            if t.kind(sub) != K::None {
                self.pattern(sub, fty)?;
            }
            self.side.set(field, NodeState::Done, Some(fty));
        }
        Ok(())
    }

    /// What a pattern covers of an enum's variants (by index), when it matches whatever its payload holds: all of them
    /// for `_` or a binding.
    fn covers(&self, p: NodeId, variants: &[Variant], out: &mut [bool]) {
        let t = self.tree;
        let irrefutable = |n: NodeId| self.irrefutable(n);
        if irrefutable(p) {
            out.fill(true);
            return;
        }
        match t.kind(p) {
            K::PatVariant => {
                let path = t.child(p, 0);
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                if t.nodes(p).skip(1).all(irrefutable)
                    && let Some(i) = variants.iter().position(|v| Some(v.name) == name)
                {
                    out[i] = true;
                }
            }
            K::PatOr => t.nodes(p).for_each(|alt| self.covers(alt, variants, out)),
            _ => {}
        }
    }

    /// Fast bitmask variant of `covers` for enums with `<= 64` variants.
    fn covers_mask(&self, p: NodeId, variants: &[Variant], mask: &mut u64) {
        let t = self.tree;
        if self.irrefutable(p) {
            *mask = if variants.len() == 64 { u64::MAX } else { (1u64 << variants.len()) - 1 };
            return;
        }
        match t.kind(p) {
            K::PatVariant => {
                let mut nodes = t.nodes(p);
                let Some(path) = nodes.next() else { return };
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                if nodes.all(|n| self.irrefutable(n))
                    && let Some(i) = variants.iter().position(|v| Some(v.name) == name)
                {
                    *mask |= 1u64 << i;
                }
            }
            K::PatOr => t.nodes(p).for_each(|alt| self.covers_mask(alt, variants, mask)),
            _ => {}
        }
    }

    /// `match s { arms }`: every arm's guard a `bool`; the arms' values joined; every value of the scrutinee covered.
    fn match_(&mut self, n: NodeId, subject: NodeId, arms: NodeId) -> Visit {
        let t = self.tree;
        let ty = match self.value(subject).and_then(|v| self.settle(subject, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        // Single pass over each arm extracting `(pat, unguarded, body)` in one CST scan instead of three.
        let mut arm_parts = SmallVec::<[(NodeId, bool, NodeId); 4]>::new();
        let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
        for arm in t.nodes(arms) {
            match self.side.state(arm) {
                NodeState::Deferred => return Visit::Blocked,
                NodeState::Poison => return Visit::Error,
                _ => {}
            }
            let (pat, guard, body) = t.children3(arm);
            arm_parts.push((pat, t.kind(guard) == K::None, body));
            match self.branch_value(body) {
                Ok(v) => values.push((body, v)),
                Err(v) => return v,
            }
        }
        // exhaustive: an enum's variants, a `bool`'s two values, or a catch-all
        let missing: Vec<String> = match *self.s.types.get(ty) {
            Type::Deferred | Type::Error | Type::Dependent { .. } => Vec::new(),
            Type::Nominal { entity, .. } if self.s.entities.get(entity).kind == EntityKind::Enum => {
                let Some(Header::Enum(h)) = self.s.entities.header(entity) else { return Visit::Error };
                if h.variants.len() <= 64 {
                    let all = if h.variants.len() == 64 { u64::MAX } else { (1u64 << h.variants.len()) - 1 };
                    let mut mask = 0u64;
                    for &(pat, unguarded, _) in &arm_parts {
                        if unguarded {
                            self.covers_mask(pat, &h.variants, &mut mask);
                            if mask == all {
                                break;
                            }
                        }
                    }
                    if mask == all {
                        Vec::new()
                    } else {
                        let ids = self.s.stores.identifiers();
                        h.variants
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| mask & (1u64 << i) == 0)
                            .map(|(_, v)| {
                                let blanks = vec!["_"; v.payload.len()].join(", ");
                                let name = ids.get(v.name);
                                if v.payload.is_empty() { format!(".{name}") } else { format!(".{name}({blanks})") }
                            })
                            .collect()
                    }
                } else {
                    let mut covered: SmallVec<[bool; 8]> = SmallVec::from_elem(false, h.variants.len());
                    for &(pat, unguarded, _) in &arm_parts {
                        if unguarded {
                            self.covers(pat, &h.variants, &mut covered);
                        }
                    }
                    if covered.iter().all(|&c| c) {
                        Vec::new()
                    } else {
                        let ids = self.s.stores.identifiers();
                        h.variants
                            .iter()
                            .zip(&covered)
                            .filter(|(_, c)| !**c)
                            .map(|(v, _)| {
                                let blanks = vec!["_"; v.payload.len()].join(", ");
                                let name = ids.get(v.name);
                                if v.payload.is_empty() { format!(".{name}") } else { format!(".{name}({blanks})") }
                            })
                            .collect()
                    }
                }
            }
            _ => {
                let catch_all = arm_parts.iter().any(|&(pat, unguarded, _)| unguarded && self.irrefutable(pat));
                if catch_all {
                    Vec::new()
                } else {
                    let bool_ty = match self.default_type(DefaultType::Bool) {
                        Ok(b) => b,
                        Err(v) => return v,
                    };
                    let both = ty == bool_ty && {
                        let (mut seen_true, mut seen_false) = (false, false);
                        for &(p, unguarded, _) in &arm_parts {
                            if unguarded && t.kind(p) == K::PatValue {
                                let lit = t.child(p, 0);
                                if t.kind(lit) == K::Bool
                                    && let Some(tok) = t.token(lit)
                                {
                                    if self.tokens.get_kind(tok) == Tok::TrueLiteral {
                                        seen_true = true;
                                    } else {
                                        seen_false = true;
                                    }
                                }
                            }
                        }
                        seen_true && seen_false
                    };
                    if both { Vec::new() } else { vec!["_".to_string()] }
                }
            }
        };
        if !missing.is_empty() {
            let names: Vec<String> = missing.iter().map(|m| format!("`{}`", m.split('(').next().unwrap_or(m))).collect();
            let arms: Vec<String> = missing.iter().map(|m| format!("    {m} => …,")).collect();
            let help = format!("add an arm for each, or `_` for the rest:\n{}", arms.join("\n"));
            return self.report(n, Problem::NotExhaustive(names.join(", ")).help(help));
        }
        match self.join_or_soft(&values) {
            Ok(Some(t)) => Visit::Done(t),
            Ok(None) => Visit::Soft,
            Err(v) => v,
        }
    }

    /// A branch's value: a block's last expression (none when it ends in a statement or a `;`), or the expression.
    pub(super) fn branch_value(&mut self, n: NodeId) -> Result<Option<Val>, Visit> {
        let t = self.tree;
        if t.kind(n) != K::Block {
            return self.value(n).map(Some);
        }
        let Some(last) = t.nodes(n).last() else { return Ok(None) };
        match t.kind(last) {
            K::Discard | K::Var | K::Const | K::Assign | K::Use | K::UseSyntax | K::UseExport | K::Extend => Ok(None),
            _ => self.value(last).map(Some),
        }
    }

    /// True if `n` is an `if`/`#if` (with `else`) or `match` form whose branches may be fitted bidirectionally.
    pub(super) fn is_branch_form(&self, n: NodeId) -> bool {
        let Some(form) = self.tree.form(n) else { return false };
        match form.builtin {
            Some(BuiltinForm::Match) => true,
            Some(BuiltinForm::If | BuiltinForm::CtIf) => {
                let mut caps = self.tree.nodes(n);
                let cond = caps.next();
                let _then = caps.next();
                let _elifs = caps.next();
                let else_ = caps.next();
                let has_else = else_.is_some_and(|e| self.tree.kind(e) != K::None);
                // `#if` with unknown condition stays `Val::Opaque`, not `Val::Branch`.
                if form.builtin == Some(BuiltinForm::CtIf) && cond.is_some_and(|c| self.side.known(c).is_none()) {
                    return false;
                }
                has_else
            }
            _ => false,
        }
    }

    /// Active branch body nodes of an `if`/`#if` or `match` form.
    pub(super) fn branch_bodies(&self, form: NodeId) -> SmallVec<[NodeId; 4]> {
        let t = self.tree;
        let Some(f) = t.form(form) else { return SmallVec::new() };
        let captures: SmallVec<[NodeId; 4]> = t.nodes(form).collect();
        match f.builtin {
            Some(BuiltinForm::If | BuiltinForm::CtIf) if captures.len() >= 4 && t.kind(captures[3]) != K::None => {
                let mut branches = SmallVec::new();
                let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                arms.push((captures[0], captures[1]));
                for arm in t.nodes(captures[2]) {
                    let mut parts = t.nodes(arm);
                    if let (Some(c), Some(body)) = (parts.next(), parts.next()) {
                        arms.push((c, body));
                    }
                }
                let mut decided = false;
                for (c, body) in arms {
                    match self.side.known(c) {
                        Some(false) => continue,
                        Some(true) => {
                            branches.push(body);
                            decided = true;
                            break;
                        }
                        None => branches.push(body),
                    }
                }
                if !decided {
                    branches.push(captures[3]);
                }
                branches
            }
            Some(BuiltinForm::Match) if captures.len() >= 2 => {
                t.nodes(captures[1]).map(|arm| t.child(arm, 2)).collect()
            }
            _ => SmallVec::new(),
        }
    }

    /// Joins branches eagerly if a single concrete type fits all live branches; returns `Ok(None)` (`Visit::Soft`)
    /// when all live branches are soft or concrete branches need an outer expected type (e.g. `Dyn(Shape)`).
    fn join_or_soft(&mut self, values: &[(NodeId, Option<Val>)]) -> Result<Option<TypeId>, Visit> {
        let never = self.never();
        let live: SmallVec<[(NodeId, Option<Val>); 4]> = values
            .iter()
            .copied()
            .filter(|(_, v)| !matches!(v, Some(Val::Typed(t)) if *t == never))
            .collect();
        if live.is_empty() {
            return Ok(Some(never));
        }
        if live.iter().any(|(_, v)| v.is_none()) {
            return Ok(Some(self.unit()));
        }
        let typed = live.iter().find_map(|(_, v)| match v {
            Some(Val::Typed(t)) => Some(*t),
            _ => None,
        });
        match typed {
            Some(t) if live.iter().all(|&(_, v)| self.fits(v.expect("a value"), t)) => {
                for &(n, v) in &live {
                    let v = v.expect("a value");
                    if !matches!(v, Val::Typed(vt) if vt == t) {
                        let at = if self.tree.kind(n) == K::Block { self.tree.nodes(n).last().unwrap_or(n) } else { n };
                        self.fit(at, v, t)?;
                    }
                }
                Ok(Some(t))
            }
            // Either all branches are soft (`if c { 1 } else { 2 }`, `if c { .some(1) } else { .none }`),
            // or concrete branches disagree (could coerce to `Dyn(Tr)` if expected, else settles to `()`).
            _ => Ok(None),
        }
    }

    /// Fast candidate check: can every live branch of `br` fit `ty`?
    pub(super) fn branch_fits(&self, br: NodeId, ty: TypeId) -> bool {
        let never = self.never();
        let bodies = self.branch_bodies(br);
        if bodies.is_empty() {
            return false;
        }
        for b in bodies {
            let tail = if self.tree.kind(b) == K::Block {
                match self.tree.nodes(b).last() {
                    Some(last) if !matches!(self.tree.kind(last), K::Discard | K::Var | K::Const | K::Assign | K::Use | K::UseSyntax | K::UseExport | K::Extend) => last,
                    _ => return ty == self.unit(),
                }
            } else {
                b
            };
            if self.side.ty(tail) == Some(never) {
                continue;
            }
            if let Some(t) = self.side.ty(tail) {
                if !self.fits(Val::Typed(t), ty) {
                    return false;
                }
            }
        }
        true
    }

    /// Fits every live branch of a soft `if`/`match` form `br` directly to `expected`.
    pub(super) fn fit_branch(&mut self, _at: NodeId, br: NodeId, expected: TypeId) -> Result<(), Visit> {
        let never = self.never();
        let bodies = self.branch_bodies(br);
        let mut failed = false;
        for b in bodies {
            let Some(v) = self.branch_value(b)? else {
                if expected != self.unit() && expected != self.s.types.error() {
                    let exp_name = self.ty_name(expected);
                    self.report(b, Problem::Mismatch { expected: exp_name, found: "()".into() });
                    failed = true;
                }
                continue;
            };
            if matches!(v, Val::Typed(t) if t == never) {
                continue;
            }
            let tail = if self.tree.kind(b) == K::Block { self.tree.nodes(b).last().unwrap_or(b) } else { b };
            match self.fit(tail, v, expected) {
                Ok(()) => {}
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err(Visit::Error);
        }
        self.side.set(br, NodeState::Done, Some(expected));
        Ok(())
    }

    /// Settles an unconstrained soft `if`/`match` form `br` using within-expression sibling coalescing.
    pub(super) fn settle_branch(&mut self, at: NodeId, br: NodeId) -> Result<TypeId, Visit> {
        let never = self.never();
        let bodies = self.branch_bodies(br);
        let mut live: SmallVec<[(NodeId, Val); 4]> = SmallVec::new();
        for b in bodies {
            let Some(v) = self.branch_value(b)? else {
                self.side.set(br, NodeState::Done, Some(self.unit()));
                return Ok(self.unit());
            };
            if matches!(v, Val::Typed(t) if t == never) {
                continue;
            }
            let tail = if self.tree.kind(b) == K::Block { self.tree.nodes(b).last().unwrap_or(b) } else { b };
            live.push((tail, v));
        }
        if live.is_empty() {
            self.side.set(br, NodeState::Done, Some(never));
            return Ok(never);
        }
        // If concrete branches disagreed (e.g. `if c { a() } else { b() }` as a statement), settle to `()`.
        if live.iter().any(|(_, v)| matches!(v, Val::Typed(_))) {
            self.side.set(br, NodeState::Done, Some(self.unit()));
            return Ok(self.unit());
        }
        // Within-expression sibling coalescing for soft branches:
        let (settled, target) = if live.iter().all(|&(_, v)| matches!(v, Val::Int(_) | Val::BigInt(_))) {
            let max_bits = live
                .iter()
                .filter_map(|&(_, v)| self.int_val_bits(v, true))
                .max()
                .unwrap_or(1);
            (None, Some(self.default_int_type(max_bits, true)?))
        } else if live.iter().all(|&(_, v)| matches!(v, Val::Real(_))) {
            (None, Some(self.default_type(DefaultType::Float)?))
        } else if let Some(&(tail, v)) = live.iter().find(|&&(_, v)| {
            matches!(v, Val::DeferredCall(_) | Val::Tuple(_) | Val::Array(_) | Val::DynCast(_) | Val::Interp(_))
        }) {
            (Some(tail), Some(self.settle(tail, v)?))
        } else {
            (None, None)
        };
        match target {
            Some(ty) if live.iter().all(|&(t, v)| Some(t) == settled || self.fits(v, ty)) => {
                self.fit_branch(at, br, ty)?;
                Ok(ty)
            }
            _ => {
                self.side.set(br, NodeState::Done, Some(self.unit()));
                Ok(self.unit())
            }
        }
    }

    /// The type of branches' values together: a `never` branch (a `return`) is left out; the others are one type,
    /// which a literal takes, or the default when all are literals. Branches that disagree give `()`: whoever reads
    /// the value reports the mismatch, and a statement that doesn't read it is fine.
    pub(super) fn join(&mut self, values: &[(NodeId, Option<Val>)]) -> Result<TypeId, Visit> {
        let never = self.never();
        let live: SmallVec<[(NodeId, Option<Val>); 4]> = values
            .iter()
            .copied()
            .filter(|(_, v)| !matches!(v, Some(Val::Typed(t)) if *t == never))
            .collect();
        if live.is_empty() {
            return Ok(never);
        }
        if live.iter().any(|(_, v)| v.is_none()) {
            return Ok(self.unit());
        }
        let typed = live.iter().find_map(|(_, v)| match v {
            Some(Val::Typed(t)) => Some(*t),
            _ => None,
        });
        let ty = match typed {
            Some(t) => t,
            None if live.iter().all(|(_, v)| matches!(v, Some(Val::Int(_) | Val::BigInt(_)))) => {
                let max_bits = live
                    .iter()
                    .filter_map(|(_, v)| v.and_then(|val| self.int_val_bits(val, true)))
                    .max()
                    .unwrap_or(1);
                self.default_int_type(max_bits, true)?
            }
            None => return Ok(self.unit()),
        };
        if !live.iter().all(|&(_, v)| self.fits(v.expect("a value"), ty)) {
            return Ok(self.unit());
        }
        for &(n, v) in &live {
            let v = v.expect("a value");
            if !matches!(v, Val::Typed(_)) {
                // a block's value is its last expression: that is what takes the type
                let at = if self.tree.kind(n) == K::Block { self.tree.nodes(n).last().unwrap_or(n) } else { n };
                self.fit(at, v, ty)?;
            }
        }
        Ok(ty)
    }

    // MARK: Forms

    /// A form, by the node its library body builds (`builtin.node.if`): `if`, `else if`, `while`, `for { }`, `match`.
    pub(super) fn form(&mut self, n: NodeId) -> Visit {
        let Some(form) = self.tree.form(n) else { return Visit::Error };
        let Some(builtin) = form.builtin else {
            return self.unchecked(n, "this form");
        };
        let captures: SmallVec<[NodeId; 4]> = self.tree.nodes(n).collect();
        match builtin {
            // (condition, ...): the condition is a boolean
            // `#if` waiting for its instance: no arm checked yet
            BuiltinForm::CtIf if self.side.known(captures[0]).is_none() => Visit::Soft,
            BuiltinForm::If | BuiltinForm::CtIf | BuiltinForm::ElseIf | BuiltinForm::While => {
                let bool_ty = match self.default_type(DefaultType::Bool) {
                    Ok(b) => b,
                    Err(v) => return v,
                };
                if let Err(v) = self.expect(captures[0], bool_ty) {
                    return v;
                }
                // `if` with an `else`: its value is its branches' (frontend-syntax.md section 31)
                if matches!(builtin, BuiltinForm::If | BuiltinForm::CtIf) && self.tree.kind(captures[3]) != K::None {
                    // the arms a known condition rules out are not checked (an instance's `if T == i32`)
                    let mut branches = SmallVec::<[NodeId; 4]>::new();
                    let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                    arms.push((captures[0], captures[1]));
                    for arm in self.tree.nodes(captures[2]) {
                        let mut parts = self.tree.nodes(arm);
                        let (c, body) = (parts.next().expect("a condition"), parts.next().expect("an else-if's body"));
                        arms.push((c, body));
                    }
                    let mut decided = false;
                    for (c, body) in arms {
                        match self.side.known(c) {
                            Some(false) => continue,
                            Some(true) => {
                                branches.push(body);
                                decided = true;
                                break;
                            }
                            None => branches.push(body),
                        }
                    }
                    if !decided {
                        branches.push(captures[3]);
                    }
                    let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
                    for b in branches {
                        match self.branch_value(b) {
                            Ok(v) => values.push((b, v)),
                            Err(v) => return v,
                        }
                    }
                    return match self.join_or_soft(&values) {
                        Ok(Some(t)) => Visit::Done(t),
                        Ok(None) => Visit::Soft,
                        Err(v) => v,
                    };
                }
                if builtin == BuiltinForm::While {
                    return self.loop_value(n, builtin);
                }
                Visit::Done(self.unit())
            }
            // an arm of a `match`: its guard is a `bool` (its value is the `match`'s to join)
            BuiltinForm::Arm => {
                // its pattern first: the `match` reads the arm once its bindings have types
                match self.side.state(captures[0]) {
                    NodeState::Deferred | NodeState::Unvisited | NodeState::Skipped => return Visit::Blocked,
                    NodeState::Poison => return Visit::Error,
                    _ => {}
                }
                let guard = captures[1];
                if self.tree.kind(guard) != K::None {
                    let bool_ty = match self.default_type(DefaultType::Bool) {
                        Ok(b) => b,
                        Err(v) => return v,
                    };
                    if let Err(v) = self.expect(guard, bool_ty) {
                        return v;
                    }
                }
                Visit::Done(self.unit())
            }
            BuiltinForm::Match => self.match_(n, captures[0], captures[1]),
            // its clauses' patterns are checked at their roots; its value is its `break`s'
            BuiltinForm::Loop | BuiltinForm::For => self.loop_value(n, builtin),
            BuiltinForm::LoopClause => Visit::Done(self.unit()),
            // its value is the chosen branch's, known per instance
            BuiltinForm::CompileTime => Visit::Soft,
            // `!T = type`: folded with the parameters (`Base(a.Type)`)
            BuiltinForm::IrTypeBind => match self.fold_type(captures[1]) {
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            },
            // `%x = value`: a value the IR gets
            BuiltinForm::IrBind => match self.value(captures[1]).and_then(|v| self.settle(captures[1], v)) {
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            },
            // `#ir(binds) -> T { IR }`: a `T`; with no `-> T`, the type of where it goes (the IR is DIL's to check)
            BuiltinForm::IrSnippet => {
                if self.tree.kind(captures[0]) != K::None {
                    for b in self.tree.nodes(captures[0]).collect::<SmallVec<[NodeId; 4]>>() {
                        match self.side.state(b) {
                            NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                            NodeState::Poison => return Visit::Error,
                            _ => {}
                        }
                    }
                }
                if self.tree.kind(captures[1]) == K::None {
                    return Visit::Soft;
                }
                match self.fold_type(captures[1]) {
                    Ok(t) => Visit::Done(t),
                    Err(v) => v,
                }
            }
            BuiltinForm::Other => {
                let name = match &form.builds {
                    crate::syntax::forms::Builds::Node { name, .. } => name.as_str(),
                    _ => "this form",
                };
                self.unchecked(n, &format!("`{name}`"))
            }
        }
    }
}
