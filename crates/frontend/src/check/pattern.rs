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
        // `a ?? { |err| ... }`: the name is for the error
        let ty = if kind == SubjectKind::Failure {
            let fallible = match self.fallible(ty) {
                Ok(fallible) => fallible,
                Err(v) => return v,
            };
            match fallible {
                Some(f) => match f.error {
                    Some(e) => e,
                    None => return self.report(root, Problem::HandlerName("an `Option` has no error to name".into())),
                },
                // (not something `??` takes at all: the `??` says so)
                None => self.s.types.error(),
            }
        } else if kind == SubjectKind::Loop {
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
                if matches!(kind, SubjectKind::Is | SubjectKind::Match)
                    && self.is_stored(subject)
                    && let Some(binder) = self.inout_binder(root, self.is_variable(subject))
                {
                    let help = "match it, change the binding, then assign the whole value back".to_string();
                    return self.report(binder, Problem::InoutBinder.help(help));
                }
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
            K::Wildcard | K::PatBind | K::Insert => {}
            K::PatValue => {
                let lit = t.child(p, 0);
                let fits = self.pat_value_fits(p, lit, ty)?;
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
            K::PatArray => self.array_pattern(p, ty)?,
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

    /// Whether the value of `n` stays somewhere after the pattern is done with it: a name, a field, an element or a
    /// dereference, and not a temporary. Writing through to a payload of it is not built, so a binder there can't be
    /// `inout`.
    fn is_stored(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        matches!(t.kind(n), K::Name | K::Member | K::Index)
            || (t.kind(n) == K::Postfix && t.nodes(n).last().is_some_and(|op| self.text(op) == ".*"))
    }

    fn is_variable(&self, mut n: NodeId) -> bool {
        let t = self.tree;
        while t.kind(n) == K::Paren {
            n = t.child(n, 0);
        }
        t.kind(n) == K::Name
    }

    /// The first `inout x` binder of the pattern `root` whose writes are lost. Over a whole `variable`, a struct or
    /// tuple pattern's binder is a place in it and writes through, and only one in a variant's payload is a copy.
    fn inout_binder(&self, root: NodeId, variable: bool) -> Option<NodeId> {
        let t = self.tree;
        let range = |n: NodeId| (first(t, n).index()..=n.index()).map(|i| NodeId::new(i as i32));
        range(root).filter(|&v| !variable || t.kind(v) == K::PatVariant).flat_map(range).find(|&n| {
            t.kind(n) == K::PatBind && t.kind(t.child(n, 0)) == K::Mode && self.text(t.child(n, 0)) == "inout"
        })
    }

    /// Whether `p` matches every value: `_`, a binding, or a tuple or struct pattern of such.
    fn pat_value_fits(&mut self, pat: NodeId, mut lit: NodeId, ty: TypeId) -> Result<bool, Visit> {
        let t = self.tree;
        while t.kind(lit) == K::Paren {
            lit = t.child(lit, 0);
        }
        match t.kind(lit) {
            K::Int => Ok(match self.int(lit)? {
                Val::Int(i) => self.literal_fits(i, ty) == Some(true),
                Val::BigInt(b) => self.big_literal_fits(b, ty) == Some(true),
                _ => false,
            }),
            K::Real => Ok(matches!(self.s.types.get(ty), Type::Float { lanes: 1, scalable: false, .. })),
            K::Suffixed => {
                let inner = t.child(lit, 0);
                let name = t.child(lit, 1);
                match self.resolve_suffix_target(name)? {
                    super::SuffixTarget::Type(suffix_ty) => {
                        if suffix_ty != ty {
                            return Ok(false);
                        }
                        let ok = self.pat_value_fits(pat, inner, ty)?;
                        if ok {
                            self.side.set(lit, NodeState::Done, Some(ty));
                        }
                        Ok(ok)
                    }
                    super::SuffixTarget::Fns(_) | super::SuffixTarget::Unknown => {
                        Err(self.unchecked(pat, "this pattern"))
                    }
                }
            }
            K::Prefix => {
                if t.token(lit).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.minus)
                    && let Some(suffixed) = t.nodes(lit).next()
                    && t.kind(suffixed) == K::Suffixed
                    && t.kind(t.child(suffixed, 0)) == K::Int
                {
                    let int_node = t.child(suffixed, 0);
                    let name = t.child(suffixed, 1);
                    match self.resolve_suffix_target(name)? {
                        super::SuffixTarget::Type(suffix_ty) if suffix_ty != ty => return Ok(false),
                        super::SuffixTarget::Type(_) => {
                            let at = t.token(int_node).expect("an integer literal's token");
                            let ok = match self
                                .tokens
                                .value_store
                                .get_int(&self.tokens.get_int_literal(at))
                                .to_i128()
                                .and_then(i128::checked_neg)
                            {
                                Some(v) => self.literal_fits(v, ty) == Some(true),
                                None => self.big_literal_fits(lit, ty) == Some(true),
                            };
                            if ok {
                                self.side.set(suffixed, NodeState::Done, Some(ty));
                            }
                            return Ok(ok);
                        }
                        super::SuffixTarget::Fns(_) | super::SuffixTarget::Unknown => {
                            return Err(self.unchecked(pat, "this pattern"));
                        }
                    }
                }
                match self.negative_literal_val(lit) {
                    Some(Val::Int(i)) => Ok(self.literal_fits(i, ty) == Some(true)),
                    Some(Val::BigInt(b)) => Ok(self.big_literal_fits(b, ty) == Some(true)),
                    _ if t.nodes(lit).next().is_some_and(|op| {
                        let inner = if t.kind(op) == K::Suffixed { t.child(op, 0) } else { op };
                        t.kind(inner) == K::Real
                    }) && t
                        .token(lit)
                        .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.minus) =>
                    {
                        if let Some(op) = t.nodes(lit).next()
                            && t.kind(op) == K::Suffixed
                        {
                            match self.resolve_suffix_target(t.child(op, 1))? {
                                super::SuffixTarget::Type(suffix_ty) if suffix_ty != ty => return Ok(false),
                                super::SuffixTarget::Type(_) => {}
                                super::SuffixTarget::Fns(_) | super::SuffixTarget::Unknown => {
                                    return Err(self.unchecked(pat, "this pattern"));
                                }
                            }
                        }
                        Ok(matches!(self.s.types.get(ty), Type::Float { lanes: 1, scalable: false, .. }))
                    }
                    _ => Err(self.unchecked(pat, "this pattern")),
                }
            }
            K::Char => {
                let at = t.token(lit).expect("a char literal's token");
                let ch = self.tokens.get_char_literal(at);
                if crate::syntax::is_byte_literal(self.tokens, at) {
                    return Ok(self.byte_fits(ch as u32 as u8, ty) == Some(true));
                }
                Ok(self.char_fits(ch, ty) == Some(true))
            }
            K::Bool => Ok(self.default_type(DefaultType::Bool)? == ty),
            K::Str => Ok(self.default_type(DefaultType::String)? == ty),
            K::Name => {
                let env = self.env();
                let folded = {
                    let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = self.instance.is_none();
                    folder.fold_expected(&env, lit, Some(ty))
                };
                match folded {
                    Ok(CtValue::Int(i)) => Ok(self.literal_fits(i, ty) == Some(true)),
                    Ok(CtValue::Bool(_)) => Ok(self.default_type(DefaultType::Bool)? == ty),
                    Ok(CtValue::Float(_) | CtValue::Float128(_)) => {
                        Ok(matches!(self.s.types.get(ty), Type::Float { lanes: 1, scalable: false, .. }))
                    }
                    Ok(CtValue::Bytes(_)) => Ok(self.default_type(DefaultType::String)? == ty),
                    Ok(CtValue::Param { .. }) | Err(crate::comptime::fold::Stop::Generic) => Ok(true),
                    Err(crate::comptime::fold::Stop::Wait(k)) => Err(Visit::Wait(k)),
                    _ => Err(self.unchecked(pat, "this pattern")),
                }
            }
            K::Binary
                if t.token(lit).is_some_and(|at| {
                    let id = self.tokens.get_identifier(at);
                    id == self.s.common.dot_dot || id == self.s.common.dot_dot_eq
                }) =>
            {
                let lo = t.child(lit, 0);
                let hi = t.child(lit, 1);
                let is_range_bound = |mut n: NodeId| {
                    while t.kind(n) == K::Paren {
                        n = t.child(n, 0);
                    }
                    matches!(t.kind(n), K::Int | K::Real | K::Suffixed | K::Prefix | K::Char | K::Name)
                };
                if !is_range_bound(lo) || !is_range_bound(hi) {
                    return Err(self.unchecked(pat, "this range pattern"));
                }
                Ok(self.pat_value_fits(pat, lo, ty)? && self.pat_value_fits(pat, hi, ty)?)
            }
            _ => Err(self.unchecked(pat, "this pattern")),
        }
    }

    fn irrefutable(&self, p: NodeId) -> bool {
        let t = self.tree;
        match t.kind(p) {
            K::Wildcard | K::PatBind | K::Insert => true,
            K::PatTuple | K::PatArray => t.nodes(p).all(|e| self.irrefutable(e)),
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

    /// `[a, b, c]` against a fixed-size array (`[N]T` / `FixedArray(T, N)`): a pattern for each element.
    fn array_pattern(&mut self, p: NodeId, ty: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        let subs: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
        let Some((elem_ty, len)) = fixed_array_elem_and_len(self.s, ty) else {
            let ty = self.ty_name(ty);
            return self.problem(p, Problem::PatternMismatch(ty));
        };
        if subs.len() != len {
            let shape = self.ty_name(ty);
            let found = format!("{} element(s)", subs.len());
            let help = format!("it is `{shape}`: a pattern for each element, `_` for one it ignores");
            return self.problem(p, Problem::Mismatch { expected: shape, found }.help(help));
        }
        for &sub in &subs {
            self.pattern(sub, elem_ty)?;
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

    /// Fast bitmask check for flat enums with `<= 64` variants.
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
        // Exhaustiveness check: fast path for irrefutable catch-all or flat <=64-variant enums,
        // falling back to recursive Maranget witness search for nested enums, bools, tuples, structs, and or-patterns.
        let missing: Vec<String> = match *self.s.types.get(ty) {
            Type::Deferred | Type::Error | Type::Dependent { .. } => Vec::new(),
            _ if arm_parts.iter().any(|&(pat, unguarded, _)| unguarded && self.irrefutable(pat)) => Vec::new(),
            Type::Nominal { entity, .. }
                if self.s.entities.get(entity).kind == EntityKind::Enum
                    && self
                        .s
                        .entities
                        .header(entity)
                        .is_some_and(|h| matches!(h, Header::Enum(eh) if eh.variants.len() <= 64)) =>
            {
                let Some(Header::Enum(h)) = self.s.entities.header(entity) else { return Visit::Error };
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
                    self.find_missing_top_level(ty, &arm_parts)
                }
            }
            _ => self.find_missing_top_level(ty, &arm_parts),
        };
        if !missing.is_empty() {
            let names: Vec<String> = missing
                .iter()
                .map(|m| {
                    if m.starts_with('.') {
                        format!("`{}`", m.split('(').next().unwrap_or(m))
                    } else {
                        format!("`{m}`")
                    }
                })
                .collect();
            let arms: Vec<String> = missing.iter().map(|m| format!("    {m} => …,")).collect();
            let help = format!("add an arm for each, or `_` for the rest:\n{}", arms.join("\n"));
            return self.report(n, Problem::NotExhaustive(names.join(", ")).help(help));
        }
        match self.break_values(n) {
            Ok(bvs) => values.extend(bvs),
            Err(v) => return v,
        }
        match self.join_or_soft(&values) {
            Ok(Some(t)) => Visit::Done(t),
            Ok(None) => Visit::Soft,
            Err(v) => v,
        }
    }

    /// Converts a CST pattern node `p` of type `ty` into a normalized recursive pattern for exhaustiveness checking.
    fn lower_ex_pat(&self, p: NodeId, ty: TypeId) -> ExPat {
        let t = self.tree;
        if self.irrefutable(p) {
            return ExPat::Wild;
        }
        match t.kind(p) {
            K::Paren => self.lower_ex_pat(t.child(p, 0), ty),
            K::PatOr => {
                let alts: Vec<ExPat> = t.nodes(p).map(|a| self.lower_ex_pat(a, ty)).collect();
                ExPat::Or(alts)
            }
            K::PatValue => {
                let lit = t.child(p, 0);
                if t.kind(lit) == K::Bool
                    && let Some(tok) = t.token(lit)
                {
                    return ExPat::Bool(self.tokens.get_kind(tok) == Tok::TrueLiteral);
                }
                ExPat::Other
            }
            K::PatVariant => {
                let mut nodes = t.nodes(p);
                let Some(path) = nodes.next() else { return ExPat::Other };
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                let Type::Nominal { entity, args } = self.s.types.get(ty) else { return ExPat::Other };
                let Some(Header::Enum(h)) = self.s.entities.header(*entity) else { return ExPat::Other };
                let Some(idx) = h.variants.iter().position(|v| Some(v.name) == name) else { return ExPat::Other };
                let var = &h.variants[idx];
                let sub_nodes: SmallVec<[NodeId; 4]> = nodes.collect();
                let mut fields = Vec::with_capacity(var.payload.len());
                for (i, &pty) in var.payload.iter().enumerate() {
                    let concrete_pty = if args.is_empty() {
                        pty
                    } else {
                        crate::types::subst::subst(self.s, pty, *entity, args)
                    };
                    if let Some(&sub) = sub_nodes.get(i) {
                        fields.push(self.lower_ex_pat(sub, concrete_pty));
                    } else {
                        fields.push(ExPat::Wild);
                    }
                }
                ExPat::Variant { index: idx as u32, fields }
            }
            K::PatTuple => {
                let Type::Tuple { elems, .. } = self.s.types.get(ty) else { return ExPat::Other };
                let sub_nodes: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let mut fields = Vec::with_capacity(elems.len());
                for (i, &ety) in elems.iter().enumerate() {
                    if let Some(&e) = sub_nodes.get(i) {
                        let sub = if t.kind(e) == K::PatField { t.child(e, 1) } else { e };
                        if t.kind(e) == K::PatField && t.kind(sub) == K::None {
                            fields.push(ExPat::Wild);
                        } else {
                            fields.push(self.lower_ex_pat(sub, ety));
                        }
                    } else {
                        fields.push(ExPat::Wild);
                    }
                }
                ExPat::Tuple(fields)
            }
            K::PatArray => {
                let Some((elem_ty, len)) = fixed_array_elem_and_len(self.s, ty) else {
                    return ExPat::Other;
                };
                let sub_nodes: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                let mut fields = Vec::with_capacity(len);
                for i in 0..len {
                    if let Some(&sub) = sub_nodes.get(i) {
                        fields.push(self.lower_ex_pat(sub, elem_ty));
                    } else {
                        fields.push(ExPat::Wild);
                    }
                }
                ExPat::Tuple(fields)
            }
            K::PatStruct => {
                let Type::Nominal { entity, args } = self.s.types.get(ty) else { return ExPat::Other };
                if self.s.entities.get(*entity).kind != EntityKind::Struct {
                    return ExPat::Other;
                }
                let Some(Header::Record(h)) = self.s.entities.header(*entity) else { return ExPat::Other };
                let rt_fields: SmallVec<[(dark_lang_common::value_store::IdentifierId, TypeId); 4]> = h
                    .fields
                    .iter()
                    .filter(|f| !f.compile_time)
                    .map(|f| {
                        let fty = if args.is_empty() {
                            f.ty
                        } else {
                            crate::types::subst::subst(self.s, f.ty, *entity, args)
                        };
                        (f.name, fty)
                    })
                    .collect();
                let mut fields = vec![ExPat::Wild; rt_fields.len()];
                for fnode in t.nodes(p).skip(1) {
                    let Some(tok) = t.token(t.child(fnode, 0)) else { continue };
                    let fname = self.tokens.get_identifier(tok);
                    if let Some(pos) = rt_fields.iter().position(|&(n, _)| n == fname) {
                        let sub = t.child(fnode, 1);
                        if t.kind(sub) != K::None {
                            fields[pos] = self.lower_ex_pat(sub, rt_fields[pos].1);
                        }
                    }
                }
                ExPat::Struct(fields)
            }
            _ => ExPat::Other,
        }
    }

    /// Computes formatted missing pattern witnesses at the top level of a `match` on `ty`.
    fn find_missing_top_level(&self, ty: TypeId, arm_parts: &[(NodeId, bool, NodeId)]) -> Vec<String> {
        let mut rows: Vec<SmallVec<[ExPat; 4]>> = Vec::new();
        for &(pat, unguarded, _) in arm_parts {
            if unguarded {
                let mut r = SmallVec::new();
                r.push(self.lower_ex_pat(pat, ty));
                rows.push(r);
            }
        }
        // For top-level enums, collect every missing variant (up to 8) so diagnostics list all uncovered cases.
        if let Type::Nominal { entity, args } = self.s.types.get(ty)
            && self.s.entities.get(*entity).kind == EntityKind::Enum
            && let Some(Header::Enum(h)) = self.s.entities.header(*entity)
        {
            let expanded = expand_or_col0(&rows);
            let ids = self.s.stores.identifiers();
            let mut missing = Vec::new();
            for (vi, var) in h.variants.iter().enumerate() {
                let p_tys: SmallVec<[TypeId; 4]> = var
                    .payload
                    .iter()
                    .map(|&pty| {
                        if args.is_empty() {
                            pty
                        } else {
                            crate::types::subst::subst(self.s, pty, *entity, args)
                        }
                    })
                    .collect();
                let spec = specialize_variant(&expanded, vi as u32, p_tys.len());
                if let Some(w_fields) = self.find_missing_matrix(&spec, &p_tys, 0) {
                    let vname = ids.get(var.name);
                    if w_fields.is_empty() {
                        missing.push(format!(".{vname}"));
                    } else {
                        let rendered: Vec<String> = w_fields.iter().map(|w| w.render()).collect();
                        missing.push(format!(".{vname}({})", rendered.join(", ")));
                    }
                    if missing.len() >= 8 {
                        break;
                    }
                }
            }
            return missing;
        }
        match self.find_missing_matrix(&rows, &[ty], 0) {
            Some(mut ws) if !ws.is_empty() => vec![ws.remove(0).render()],
            _ => Vec::new(),
        }
    }

    /// Recursive Maranget witness search: returns `Some(witness_row)` if there is a value of `tys` not covered by `rows`.
    fn find_missing_matrix(
        &self,
        rows: &[SmallVec<[ExPat; 4]>],
        tys: &[TypeId],
        depth: usize,
    ) -> Option<SmallVec<[ExWitness; 4]>> {
        if tys.is_empty() {
            return if rows.is_empty() { Some(SmallVec::new()) } else { None };
        }
        if depth > 16 {
            return None;
        }
        let expanded = expand_or_col0(rows);
        let head_ty = tys[0];
        let rest_tys = &tys[1..];
        match self.s.types.get(head_ty) {
            Type::Mask { lanes: 1, scalable: false } => {
                for b in [true, false] {
                    let spec = specialize_bool(&expanded, b);
                    if let Some(mut rest) = self.find_missing_matrix(&spec, rest_tys, depth + 1) {
                        rest.insert(0, ExWitness::Bool(b));
                        return Some(rest);
                    }
                }
                None
            }
            Type::Tuple { elems, .. } => {
                let n = elems.len();
                let mut next_tys: SmallVec<[TypeId; 4]> = elems.iter().copied().collect();
                next_tys.extend_from_slice(rest_tys);
                let spec = specialize_tuple(&expanded, n);
                let mut w = self.find_missing_matrix(&spec, &next_tys, depth + 1)?;
                let tuple_fields: Vec<ExWitness> = w.drain(..n).collect();
                let head = if tuple_fields.iter().all(|f| matches!(f, ExWitness::Wild)) {
                    ExWitness::Wild
                } else {
                    ExWitness::Tuple(tuple_fields)
                };
                w.insert(0, head);
                Some(w)
            }
            Type::Nominal { entity, args } if self.s.entities.get(*entity).kind == EntityKind::Enum => {
                let Some(Header::Enum(h)) = self.s.entities.header(*entity) else {
                    let def = specialize_default(&expanded);
                    let mut rest = self.find_missing_matrix(&def, rest_tys, depth + 1)?;
                    rest.insert(0, ExWitness::Wild);
                    return Some(rest);
                };
                let ids = self.s.stores.identifiers();
                for (vi, var) in h.variants.iter().enumerate() {
                    let p_tys: SmallVec<[TypeId; 4]> = var
                        .payload
                        .iter()
                        .map(|&pty| {
                            if args.is_empty() {
                                pty
                            } else {
                                crate::types::subst::subst(self.s, pty, *entity, args)
                            }
                        })
                        .collect();
                    let arity = p_tys.len();
                    let mut next_tys = p_tys;
                    next_tys.extend_from_slice(rest_tys);
                    let spec = specialize_variant(&expanded, vi as u32, arity);
                    if let Some(mut w) = self.find_missing_matrix(&spec, &next_tys, depth + 1) {
                        let fields: Vec<ExWitness> = w.drain(..arity).collect();
                        w.insert(0, ExWitness::Variant { name: ids.get(var.name).to_string(), fields });
                        return Some(w);
                    }
                }
                None
            }
            Type::Nominal { entity, args } if self.s.entities.get(*entity).kind == EntityKind::Struct => {
                let Some(Header::Record(h)) = self.s.entities.header(*entity) else {
                    let def = specialize_default(&expanded);
                    let mut rest = self.find_missing_matrix(&def, rest_tys, depth + 1)?;
                    rest.insert(0, ExWitness::Wild);
                    return Some(rest);
                };
                let ids = self.s.stores.identifiers();
                let rt_fields: SmallVec<[(String, TypeId); 4]> = h
                    .fields
                    .iter()
                    .filter(|f| !f.compile_time)
                    .map(|f| {
                        let fty = if args.is_empty() {
                            f.ty
                        } else {
                            crate::types::subst::subst(self.s, f.ty, *entity, args)
                        };
                        (ids.get(f.name).to_string(), fty)
                    })
                    .collect();
                let n = rt_fields.len();
                let mut next_tys: SmallVec<[TypeId; 4]> = rt_fields.iter().map(|(_, t)| *t).collect();
                next_tys.extend_from_slice(rest_tys);
                let spec = specialize_struct(&expanded, n);
                let mut w = self.find_missing_matrix(&spec, &next_tys, depth + 1)?;
                let field_ws: SmallVec<[ExWitness; 4]> = w.drain(..n).collect();
                let head = if field_ws.iter().all(|f| matches!(f, ExWitness::Wild)) {
                    ExWitness::Wild
                } else {
                    let named = rt_fields
                        .into_iter()
                        .zip(field_ws)
                        .filter(|(_, fw)| !matches!(fw, ExWitness::Wild))
                        .map(|((name, _), fw)| (name, fw))
                        .collect();
                    ExWitness::Struct(named)
                };
                w.insert(0, head);
                Some(w)
            }
            _ => {
                let def = specialize_default(&expanded);
                let mut rest = self.find_missing_matrix(&def, rest_tys, depth + 1)?;
                rest.insert(0, ExWitness::Wild);
                Some(rest)
            }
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
        // a `.variant` or a struct literal fits a declared type by reading its declaration: wait for it, since `fits`
        // answers "no" for one not made yet, and the join would then settle to `()` for a reason of task order
        if let Some(t) = typed
            && let Type::Nominal { entity, .. } = self.s.types.get(t)
        {
            self.header(*entity)?;
        }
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
        } else if live.iter().all(|&(_, v)| matches!(v, Val::Char(_))) {
            (None, Some(self.default_type(DefaultType::Char)?))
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
                for &(tail, v) in &live {
                    if !matches!(v, Val::Typed(_))
                        && !matches!(v, Val::Opaque(o) if !self.walk.by_result.contains_key(&o))
                    {
                        self.settle(tail, v)?;
                    }
                }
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
            if let (Some(src_file), Some(body_node)) = (form.source_file, form.body_node) {
                return self.expand_user_form(n, form, src_file, body_node);
            }
            return self.unchecked(n, "this form");
        };
        let captures: SmallVec<[NodeId; 4]> = self.tree.nodes(n).collect();
        match builtin {
            // (condition, ...): the condition is a boolean
            // `#if` waiting for its instance: no arm checked yet
            BuiltinForm::CtIf if self.side.known(captures[0]).is_none() => Visit::Soft,
            BuiltinForm::LoopCheck => {
                if self.tokens.get_token_text(self.tree.token(n).expect("a clause's word")) != "invariant" {
                    return self.measured(&captures);
                }
                let bool_ty = match self.default_type(DefaultType::Bool) {
                    Ok(b) => b,
                    Err(v) => return v,
                };
                match self.expect(captures[0], bool_ty) {
                    Ok(()) => Visit::Done(self.unit()),
                    Err(v) => v,
                }
            }
            BuiltinForm::If | BuiltinForm::CtIf | BuiltinForm::ElseIf | BuiltinForm::While => {
                let bool_ty = match self.default_type(DefaultType::Bool) {
                    Ok(b) => b,
                    Err(v) => return v,
                };
                if let Err(v) = self.expect(captures[0], bool_ty) {
                    return v;
                }
                if builtin == BuiltinForm::While
                    && let Some(&opts) = captures.get(1)
                    && self.tree.kind(opts) != K::None
                    && let Some(lo_e) = self.s.well_known.loop_options
                {
                    let lo_ty = self.s.entities.nominal_type(lo_e, &self.s.types);
                    if let Err(v) = self.expect(opts, lo_ty) {
                        return v;
                    }
                }
                // `if` with an `else`: its value is its branches' (frontend-syntax.md section 31)
                if matches!(builtin, BuiltinForm::If | BuiltinForm::CtIf)
                    && captures.get(3).is_some_and(|&en| self.tree.kind(en) != K::None)
                {
                    // the arms a known condition rules out are not checked (an instance's `if T == i32`)
                    let mut branches = SmallVec::<[NodeId; 4]>::new();
                    let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                    arms.push((captures[0], captures[1]));
                    if let Some(&el) = captures.get(2) {
                        for arm in self.tree.nodes(el) {
                            let mut parts = self.tree.nodes(arm);
                            let (c, body) = (parts.next().expect("a condition"), parts.next().expect("an else-if's body"));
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
                    let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
                    for b in branches {
                        match self.branch_value(b) {
                            Ok(v) => values.push((b, v)),
                            Err(v) => return v,
                        }
                    }
                    match self.break_values(n) {
                        Ok(bvs) => values.extend(bvs),
                        Err(v) => return v,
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
                // `if` without `else` in value position: implicit `else => .none`, yielding `Option(T)` when its branches/breaks yield a value!
                if builtin == BuiltinForm::If && self.is_value_position(n) && self.s.well_known.option.is_some() {
                    let mut branches = SmallVec::<[NodeId; 4]>::new();
                    let mut arms: SmallVec<[(NodeId, NodeId); 4]> = SmallVec::new();
                    arms.push((captures[0], captures[1]));
                    if let Some(&el) = captures.get(2) {
                        for arm in self.tree.nodes(el) {
                            let mut parts = self.tree.nodes(arm);
                            let (c, body) = (parts.next().expect("a condition"), parts.next().expect("an else-if's body"));
                            arms.push((c, body));
                        }
                    }
                    for (c, body) in arms {
                        match self.side.known(c) {
                            Some(false) => continue,
                            Some(true) => {
                                branches.push(body);
                                break;
                            }
                            None => branches.push(body),
                        }
                    }
                    let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
                    for b in branches {
                        match self.branch_value(b) {
                            Ok(v) => values.push((b, v)),
                            Err(v) => return v,
                        }
                    }
                    match self.break_values(n) {
                        Ok(bvs) => values.extend(bvs),
                        Err(v) => return v,
                    }
                    let has_value = values.iter().any(|(_, v)| {
                        matches!(v, Some(val) if !matches!(val, Val::Typed(t) if *t == self.unit() || *t == self.never()))
                    });
                    if has_value {
                        let t = match self.join(&values) {
                            Ok(t) => t,
                            Err(v) => return v,
                        };
                        return match self.option_of(n, t) {
                            Ok(opt) => Visit::Done(opt),
                            Err(v) => v,
                        };
                    }
                }
                // Statement-only `if` / `#if` (no `else`) or `else if`: settle any trailing soft expression in its body.
                if matches!(builtin, BuiltinForm::If | BuiltinForm::CtIf | BuiltinForm::ElseIf)
                    && self.side.known(captures[0]) != Some(false)
                {
                    if builtin == BuiltinForm::If {
                        match self.break_values(n) {
                            Ok(bvs) => {
                                if let Some(&(at_val, Some(_))) = bvs.iter().find(|(_, v)| v.is_some()) {
                                    let help = "add an `else` branch for `if` to return a value, or drop the value from `break@if`";
                                    return self.report(
                                        at_val,
                                        Problem::Mismatch { expected: "()".into(), found: "a value".into() }.help(help),
                                    );
                                }
                            }
                            Err(v) => return v,
                        }
                    }
                    let body = captures[1];
                    if self.tree.kind(body) == K::Block {
                        if let Err(v) = self.settle_block_statements(body, true) {
                            return v;
                        }
                    } else if self.side.state(body) == NodeState::Soft
                        && let Ok(v) = self.value(body)
                        && !matches!(v, Val::Opaque(o) if !self.walk.by_result.contains_key(&o))
                        && let Err(visit) = self.settle(body, v)
                    {
                        return visit;
                    }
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
            BuiltinForm::Loop | BuiltinForm::For => {
                if builtin == BuiltinForm::For
                    && let Some(&opts) = captures.get(1)
                    && self.tree.kind(opts) != K::None
                    && let Some(lo_e) = self.s.well_known.loop_options
                {
                    let lo_ty = self.s.entities.nominal_type(lo_e, &self.s.types);
                    if let Err(v) = self.expect(opts, lo_ty) {
                        return v;
                    }
                }
                self.loop_value(n, builtin)
            }
            BuiltinForm::LoopClause => Visit::Done(self.unit()),
            BuiltinForm::CtMatch => self.check_ct_match(n, captures[0], captures[1]),
            BuiltinForm::CtFor => self.check_ct_for(n, captures[0], captures[1]),
            BuiltinForm::CtContinue => self.check_ct_loop_exit(n, super::CtLoopExit::Continue),
            BuiltinForm::CtBreak => self.check_ct_loop_exit(n, super::CtLoopExit::Break),
            BuiltinForm::ForParallel => {
                if let Some(&opts) = captures.get(1)
                    && self.tree.kind(opts) != K::None
                    && let Some(po_e) = self.s.well_known.parallel_options
                {
                    let po_ty = self.s.entities.nominal_type(po_e, &self.s.types);
                    if let Err(v) = self.expect(opts, po_ty) {
                        return v;
                    }
                }
                if let Some(&body) = captures.get(2)
                    && self.tree.kind(body) == K::Block
                    && let Err(v) = self.settle_block_statements(body, true)
                {
                    return v;
                }
                Visit::Done(self.unit())
            }
            BuiltinForm::ForReduce => {
                if let Some(&body) = captures.first() {
                    if self.tree.kind(body) == K::Block {
                        if let Err(v) = self.settle_block_statements(body, true) {
                            return v;
                        }
                    } else if self.side.state(body) == NodeState::Soft
                        && let Ok(v) = self.value(body)
                        && let Err(vis) = self.settle(body, v)
                    {
                        return vis;
                    }
                }
                Visit::Done(self.unit())
            }
            // `!T = type`: folded with the parameters (`Base(a.Type)`)
            BuiltinForm::IrTypeBind => match self.fold_type(captures[1]) {
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            },
            // `#a = constant`: an attribute of the IR
            BuiltinForm::IrAttrBind => match self.value(captures[1]).and_then(|v| self.settle(captures[1], v)) {
                Ok(ty) => self.ir_attribute(captures[0], captures[1], ty),
                Err(v) => v,
            },
            // `..set`: attributes for the ops that take them
            BuiltinForm::IrSpread => match self.value(captures[0]).and_then(|v| self.settle(captures[0], v)) {
                Ok(ty) => self.ir_spread(captures[0], ty),
                Err(v) => v,
            },
            // `%x = value`: a value the IR gets
            BuiltinForm::IrBind => match self.value(captures[1]).and_then(|v| self.settle(captures[1], v)) {
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            },
            // `#ir(binds) -> T { IR }`: a `T`; with no `-> T`, the type of where it goes (the IR is DIL's to check)
            BuiltinForm::IrSnippet => {
                if let Some(word) = captures.get(2).and_then(|&body| crate::check::data::assuming_word(self.tree, self.tokens, body))
                    && !self.in_unsafe(n)
                {
                    let help = format!("`{word}` lets the optimizer assume something: if it is false the behaviour is undefined");
                    if let Err(v) = self.needs_unsafe::<()>(n, "`#ir` with an assuming op", &help) {
                        return v;
                    }
                }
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

#[derive(Clone)]
enum ExPat {
    Wild,
    Bool(bool),
    Variant { index: u32, fields: Vec<ExPat> },
    Tuple(Vec<ExPat>),
    Struct(Vec<ExPat>),
    Or(Vec<ExPat>),
    Other,
}

enum ExWitness {
    Wild,
    Bool(bool),
    Variant { name: String, fields: Vec<ExWitness> },
    Tuple(Vec<ExWitness>),
    Struct(Vec<(String, ExWitness)>),
}

impl ExWitness {
    fn render(&self) -> String {
        match self {
            ExWitness::Wild => "_".into(),
            ExWitness::Bool(true) => "true".into(),
            ExWitness::Bool(false) => "false".into(),
            ExWitness::Variant { name, fields } => {
                if fields.is_empty() {
                    format!(".{name}")
                } else {
                    let parts: Vec<String> = fields.iter().map(ExWitness::render).collect();
                    format!(".{name}({})", parts.join(", "))
                }
            }
            ExWitness::Tuple(fields) => {
                let parts: Vec<String> = fields.iter().map(ExWitness::render).collect();
                format!("({})", parts.join(", "))
            }
            ExWitness::Struct(fields) => {
                let parts: Vec<String> = fields.iter().map(|(n, w)| format!("{n} = {}", w.render())).collect();
                format!(".{{ {}, .. }}", parts.join(", "))
            }
        }
    }
}

fn expand_or_col0(rows: &[SmallVec<[ExPat; 4]>]) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(ExPat::Or(alts)) = row.first() {
            let mut stack: SmallVec<[ExPat; 4]> = alts.iter().rev().cloned().collect();
            while let Some(alt) = stack.pop() {
                if let ExPat::Or(inner) = alt {
                    for sub in inner.into_iter().rev() {
                        stack.push(sub);
                    }
                } else {
                    let mut r = SmallVec::with_capacity(row.len());
                    r.push(alt);
                    r.extend(row[1..].iter().cloned());
                    out.push(r);
                }
            }
        } else {
            out.push(row.clone());
        }
    }
    out
}

fn specialize_bool(rows: &[SmallVec<[ExPat; 4]>], target: bool) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::new();
    for row in rows {
        match row.first() {
            Some(ExPat::Bool(b)) if *b == target => out.push(row[1..].iter().cloned().collect()),
            Some(ExPat::Wild) => out.push(row[1..].iter().cloned().collect()),
            _ => {}
        }
    }
    out
}

fn specialize_variant(rows: &[SmallVec<[ExPat; 4]>], target: u32, arity: usize) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::new();
    for row in rows {
        match row.first() {
            Some(ExPat::Variant { index, fields }) if *index == target => {
                let mut r: SmallVec<[ExPat; 4]> = fields.iter().cloned().collect();
                r.resize(arity, ExPat::Wild);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            Some(ExPat::Wild) => {
                let mut r: SmallVec<[ExPat; 4]> = SmallVec::from_elem(ExPat::Wild, arity);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            _ => {}
        }
    }
    out
}

fn fixed_array_elem_and_len(s: &crate::session::Session, ty: TypeId) -> Option<(TypeId, usize)> {
    match s.types.get(ty) {
        Type::Array { elem, len: CtValue::Int(n) } if *n >= 0 => Some((*elem, *n as usize)),
        Type::Nominal { entity, args }
            if Some(*entity) == s.well_known.fixed_array
                && let [CtValue::Type(elem), CtValue::Int(n)] = args.as_ref()
                && *n >= 0 =>
        {
            Some((*elem, *n as usize))
        }
        _ => None,
    }
}

fn specialize_tuple(rows: &[SmallVec<[ExPat; 4]>], arity: usize) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::new();
    for row in rows {
        match row.first() {
            Some(ExPat::Tuple(fields)) => {
                let mut r: SmallVec<[ExPat; 4]> = fields.iter().cloned().collect();
                r.resize(arity, ExPat::Wild);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            Some(ExPat::Wild) => {
                let mut r: SmallVec<[ExPat; 4]> = SmallVec::from_elem(ExPat::Wild, arity);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            _ => {}
        }
    }
    out
}

fn specialize_struct(rows: &[SmallVec<[ExPat; 4]>], arity: usize) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::new();
    for row in rows {
        match row.first() {
            Some(ExPat::Struct(fields)) => {
                let mut r: SmallVec<[ExPat; 4]> = fields.iter().cloned().collect();
                r.resize(arity, ExPat::Wild);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            Some(ExPat::Wild) => {
                let mut r: SmallVec<[ExPat; 4]> = SmallVec::from_elem(ExPat::Wild, arity);
                r.extend(row[1..].iter().cloned());
                out.push(r);
            }
            _ => {}
        }
    }
    out
}

fn specialize_default(rows: &[SmallVec<[ExPat; 4]>]) -> Vec<SmallVec<[ExPat; 4]>> {
    let mut out = Vec::new();
    for row in rows {
        if matches!(row.first(), Some(ExPat::Wild)) {
            out.push(row[1..].iter().cloned().collect());
        }
    }
    out
}
