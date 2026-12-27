//! Records, fields, struct literals, enum variants, places, and assignment.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::basic::{Applicability, Confidence, DiagnosticBuilder};
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::errors::diganostic_error::NotAssignable;
use super::side::SpliceValue;
use smallvec::SmallVec;

use super::report::CheckLoc;
use super::side::{NodeState, Resolution};
use super::{CalleeDesc, Checker, Problem, SubjectKind, Val, Visit, first};
use crate::comptime::fold::Problem as FoldProblem;
use crate::comptime::value::{CtValue, CtVisibility};
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, offered, suggest, suggest_offered};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, InvariantTerm, Mode, RecordHeader};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

/// Why a place check is being performed, so `E281` diagnostics include exact caller context
/// directly at emission time without pop-and-patch buffering.
#[derive(Clone, Copy)]
pub(super) enum PlaceCtx {
    /// Direct assignment (`lhs = rhs`) or relaxed place forwarding.
    Assign,
    /// `&inner` passed to an `inout` or `out` parameter at a call site.
    AmpArg { expr: NodeId, mode: Mode, param_loc: Option<CheckLoc> },
    /// Mutable `for &e in subject` / `for inout e in subject` iteration.
    MutIter { root: NodeId },
}

fn attach_place_ctx<'e>(
    b: DiagnosticBuilder<'e, CheckLoc>,
    ctx: PlaceCtx,
) -> DiagnosticBuilder<'e, CheckLoc> {
    match ctx {
        PlaceCtx::Assign => b,
        PlaceCtx::AmpArg { mode, param_loc: Some(loc), .. } => {
            let mode_name = if mode == Mode::Out { "out" } else { "inout" };
            b.expected_at_loc(
                loc,
                format!("parameter requires a mutable place because it is `{mode_name}`"),
            )
        }
        PlaceCtx::AmpArg { param_loc: None, .. } => b,
        PlaceCtx::MutIter { root } => {
            b.expected_at_loc(root.into(), "mutable iteration requires a mutable iterable")
        }
    }
}

/// Result of looking up a named field on a struct/union (including `using` fields) with visibility checking.
pub(super) enum FieldLookup {
    Found(TypeId),
    Private { vis: CtVisibility },
    Missing,
}

impl<'a> Checker<'a> {
    /// `.name` as written: its name.
    #[inline]
    pub(super) fn implicit_name(&self, n: NodeId) -> Option<IdentifierId> {
        let at = self
            .tree
            .tokens(n)
            .find(|&t| matches!(self.tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))?;
        Some(self.tokens.get_identifier(at))
    }

    /// `Shape.circle(r)`, `.circle(r)` given a `Shape`: the variant `name` of the enum `ty` with a payload, the call's
    /// arguments fitting it (a generic enum's with its arguments given: `Opt(i32)`).
    pub(super) fn payload_call(&mut self, call: NodeId, ty: TypeId, name_node: NodeId, name: IdentifierId) -> Result<(), Visit> {
        if ty == self.s.types.deferred()
            || matches!(self.s.types.get(ty), Type::Param { .. } | Type::Dependent { .. })
        {
            return Ok(());
        }
        // `.name(...)` where the type has no such enum variant: resolve as a static method (`a: String = .new()`,
        // `v: f32x4 = .splat(0)`, `x: f32 = .fromBits(0)`), for both nominal and non-nominal (SIMD/primitive) types.
        let is_variant = match self.s.types.get(ty) {
            Type::Nominal { entity, .. } => {
                let entity = *entity;
                matches!(self.header(entity)?, Header::Enum(h) if h.variants.iter().any(|v| v.name == name))
            }
            _ => false,
        };
        if !is_variant {
            let statics = self.methods(ty, name)?;
            if !statics.is_empty() {
                let given: SmallVec<[NodeId; 4]> = self.tree.nodes(call).skip(1).collect();
                return match self.overload_methods(call, CalleeDesc::Static(name_node, name), &statics, &given) {
                    Visit::Done(found) => self.fit(call, Val::Typed(found), ty),
                    other => Err(other),
                };
            }
        }
        let Type::Nominal { entity, args } = self.s.types.get(ty) else {
            let found = format!(".{}(...)", self.s.stores.identifiers().get(name));
            return self.emit_mismatch(call, ty, None, Some(found), None);
        };
        let (entity, args): (EntityId, &'a [CtValue]) = (*entity, args);
        let Header::Enum(h) = self.header(entity)? else {
            let found = format!(".{}(...)", self.s.stores.identifiers().get(name));
            return self.emit_mismatch(call, ty, None, Some(found), None);
        };
        let Some(v) = h.variants.iter().find(|v| v.name == name) else {
            let (name, suggestion) = self.no_variant(entity, name);
            let ty = self.ty_name(ty);
            return self.problem(name_node, Problem::NoVariant { name, ty, suggestion });
        };
        let given: SmallVec<[NodeId; 4]> = self.tree.nodes(call).skip(1).collect();
        // every value first: a wait comes before any report
        let mut vals = SmallVec::<[Val; 4]>::new();
        for &a in &given {
            vals.push(self.value(a)?);
        }
        if given.len() != v.payload.len() {
            let variant = format!(".{}", self.s.stores.identifiers().get(name));
            let shape = self.variant_shape(v, entity, args);
            let p = Problem::PayloadCount { variant, expected: v.payload.len(), found: given.len() };
            return self.problem(call, p.help(format!("it is `{shape}`")));
        }
        let mut failed = false;
        for ((&a, &val), &p) in given.iter().zip(&vals).zip(&v.payload) {
            match self.fit(a, val, self.subst(p, entity, args)) {
                Ok(()) => {}
                // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
        }
        if failed { Err(Visit::Error) } else { Ok(()) }
    }

    /// The struct or union `t` is: its entity, its fields and its borrowed arguments; none when it isn't one.
    #[inline]
    pub(super) fn record_of(&self, t: TypeId) -> Result<Option<(EntityId, &'a RecordHeader, &'a [CtValue])>, Visit> {
        let Type::Nominal { entity, args } = self.s.types.get(t) else { return Ok(None) };
        if !matches!(self.s.entities.get(*entity).kind, EntityKind::Struct | EntityKind::Union) {
            return Ok(None);
        }
        match self.header(*entity)? {
            Header::Record(h) => Ok(Some((*entity, h, args))),
            _ => Ok(None),
        }
    }

    /// Whether the enum `t` has a payload-less variant `name`: none when `t` isn't an enum, the enum when it hasn't.
    pub(super) fn variant_of(&self, t: TypeId, name: IdentifierId) -> Result<Option<Result<(), EntityId>>, Visit> {
        let Type::Nominal { entity, .. } = self.s.types.get(t) else { return Ok(None) };
        if self.s.entities.get(*entity).kind != EntityKind::Enum {
            return Ok(None);
        }
        let Header::Enum(h) = self.header(*entity)? else { return Ok(None) };
        let has = h.variants.iter().any(|v| v.name == name && v.payload.is_empty());
        Ok(Some(if has { Ok(()) } else { Err(*entity) }))
    }

    /// The name of a variant the enum `e` lacks, and the closest one it has.
    pub(super) fn no_variant(&self, e: EntityId, name: IdentifierId) -> (String, Option<String>) {
        let ids = self.s.stores.identifiers();
        let text = ids.get(name);
        let suggestion = match self.s.entities.header(e) {
            Some(Header::Enum(h)) => suggest(text, h.variants.iter().map(|v| ids.get(v.name)))
                .map(|n| format!(".{n}")),
            _ => None,
        };
        (format!(".{text}"), suggestion)
    }

    /// `ty` with the generic declaration `owner`'s parameters given `args`: a field of `Pair(i32)` is an `i32`.
    #[inline]
    pub(super) fn subst(&self, ty: TypeId, owner: EntityId, args: &[CtValue]) -> TypeId {
        crate::types::subst::subst(self.s, ty, owner, args)
    }

    /// Concrete fields of record `owner` instantiated with `args` (expanding any deferred generic `..Schema` splices).
    pub(super) fn record_fields_of(
        &self,
        owner: EntityId,
        h: &'a RecordHeader,
        args: &[CtValue],
    ) -> Result<std::borrow::Cow<'a, [crate::types::header::Field]>, Visit> {
        match self.s.resolve_record_fields_cached(self.stages, owner, args, h) {
            Ok(fields) => Ok(fields),
            Err(crate::comptime::fold::Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(std::borrow::Cow::Borrowed(&h.fields)),
        }
    }

    /// Whether a field on record `owner` with visibility `vis` is accessible from `self.walk.file`.
    #[inline]
    pub(super) fn field_visible(&self, owner: EntityId, vis: CtVisibility) -> bool {
        match vis {
            CtVisibility::Public => true,
            CtVisibility::Package => {
                let owner_file = self.s.entities.get(owner).file;
                self.s.sources.get(owner_file).package == self.s.sources.get(self.walk.file).package
            }
            CtVisibility::File => self.s.entities.get(owner).file == self.walk.file,
        }
    }

    #[inline]
    pub(super) fn private_field_scope(vis: CtVisibility) -> &'static str {
        match vis {
            CtVisibility::File => "file",
            CtVisibility::Package | CtVisibility::Public => "package",
        }
    }

    pub(super) fn private_field_problem(&self, ty: TypeId, name: IdentifierId, vis: CtVisibility) -> Problem {
        let fname = self.s.stores.identifiers().get(name).to_string();
        let ty_name = self.ty_name(ty);
        let scope = Self::private_field_scope(vis);
        let attr = match vis {
            CtVisibility::File => "`@private(file)`",
            _ => "`@private`",
        };
        Problem::PrivateField(format!("field `{fname}` of `{ty_name}` is private to its {scope}"))
            .help(format!("{attr} keeps this field inaccessible outside its declaring {scope}"))
    }

    /// Ensures splicing a struct value (`..val` in a call or struct literal) does not read inaccessible private fields.
    pub(super) fn check_splice_source_visible(&mut self, at: NodeId, ty: TypeId) -> Result<(), Visit> {
        let Some((owner, h, args)) = self.record_of(ty)? else {
            return Ok(());
        };
        let fields = self.record_fields_of(owner, h, args)?;
        if let Some(f) = fields.iter().find(|f| !f.compile_time && !self.field_visible(owner, f.visibility)) {
            let fname = self.s.stores.identifiers().get(f.name).to_string();
            let ty_name = self.ty_name(ty);
            let scope = Self::private_field_scope(f.visibility);
            return self.problem(
                at,
                Problem::PrivateField(format!(
                    "cannot splice `{ty_name}`: field `{fname}` is private to its {scope}"
                )),
            );
        }
        Ok(())
    }

    /// Looks up the field `name` on `t` (directly or through `using` fields), enforcing `@private` / `@private(file)`.
    pub(super) fn field_lookup(&self, t: TypeId, name: IdentifierId) -> Result<FieldLookup, Visit> {
        let Some((owner, h, args)) = self.record_of(t)? else { return Ok(FieldLookup::Missing) };
        let fields = self.record_fields_of(owner, h, args)?;
        if let Some(f) = fields.iter().find(|f| f.name == name) {
            return if self.field_visible(owner, f.visibility) {
                Ok(FieldLookup::Found(self.subst(f.ty, owner, args)))
            } else {
                Ok(FieldLookup::Private { vis: f.visibility })
            };
        }
        // a `using` field's names are this struct's too (Jai's `using`): the field stays nested
        let mut private_hit: Option<CtVisibility> = None;
        for f in fields.iter().filter(|f| f.using) {
            match self.field_lookup(self.subst(f.ty, owner, args), name)? {
                FieldLookup::Found(ty) => {
                    if self.field_visible(owner, f.visibility) {
                        return Ok(FieldLookup::Found(ty));
                    }
                    private_hit.get_or_insert(f.visibility);
                }
                FieldLookup::Private { vis } => {
                    private_hit.get_or_insert(vis);
                }
                FieldLookup::Missing => {}
            }
        }
        Ok(match private_hit {
            Some(vis) => FieldLookup::Private { vis },
            None => FieldLookup::Missing,
        })
    }

    /// Whether reading `name` from `t` traverses a `union` that is NOT `AllBitsValid`
    /// (so reading it requires an `unsafe` block). Concrete `AllBitsValid` unions (every field
    /// is `AllBitsValid` and covers the full union size, e.g. `f32x4` / `{ x, y, z, w }`) are safe to read.
    fn union_read_needs_unsafe(&self, t: TypeId, name: IdentifierId) -> Result<bool, Visit> {
        let Some((owner, h, args)) = self.record_of(t)? else { return Ok(false) };
        let is_union = self.s.entities.get(owner).kind == EntityKind::Union;
        let union_unsafe = if is_union && !self.s.types.is_open(t) {
            let sizer = crate::types::layout::Sizer::new(self.s, self.stages);
            match sizer.all_bits_valid(t) {
                Ok(valid) => !valid,
                Err(crate::types::layout::SizeStop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => false,
            }
        } else {
            false
        };
        let fields = self.record_fields_of(owner, h, args)?;
        if fields.iter().any(|f| f.name == name) {
            return Ok(union_unsafe);
        }
        for f in fields.iter().filter(|f| f.using) {
            let fty = self.subst(f.ty, owner, args);
            if matches!(self.field_lookup(fty, name)?, FieldLookup::Found(_)) {
                return Ok(union_unsafe || self.union_read_needs_unsafe(fty, name)?);
            }
        }
        Ok(false)
    }

    /// The type of the visible field `name` of a value of type `t`: none when `t` has no such visible field.
    pub(super) fn field_type(&self, t: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Visit> {
        match self.field_lookup(t, name)? {
            FieldLookup::Found(ty) => Ok(Some(ty)),
            FieldLookup::Private { .. } | FieldLookup::Missing => Ok(None),
        }
    }

    /// The visible field of the struct `t` closest to `name`.
    fn no_field(&self, t: TypeId, name: IdentifierId) -> Option<String> {
        let ids = self.s.stores.identifiers();
        match self.record_of(t) {
            Ok(Some((owner, h, args))) => {
                let fields = self.record_fields_of(owner, h, args).ok()?;
                suggest(
                    ids.get(name),
                    fields
                        .iter()
                        .filter(|f| self.field_visible(owner, f.visibility))
                        .map(|f| ids.get(f.name)),
                )
            }
            _ => None,
        }
    }

    pub(super) fn no_field_problem(&self, t: TypeId, name: IdentifierId) -> Problem {
        let suggestion = self.no_field(t, name);
        let field = self.s.stores.identifiers().get(name).to_string();
        Problem::NoField { name: field, ty: self.ty_name(t), suggestion }
    }

    /// Whether `n` is the base (or an intermediate field projection) of a `.Type` query,
    /// e.g. `Self.data` in `Self.data.Type`, or `Outer.inner` / `Outer.inner.x` in `Outer.inner.x.Type`.
    fn is_in_type_field_chain(&mut self, n: NodeId) -> bool {
        let t = self.tree;
        let mut cur = n;
        while let Some(p) = self.parent(cur) {
            if t.kind(p) != K::Member || t.child(p, 0) != cur {
                return false;
            }
            let field = t.child(p, 1);
            if t.kind(field) == K::Name
                && let Some(tok) = t.token(field)
                && self.tokens.get_identifier(tok) == self.s.common.type_field
            {
                return true;
            }
            cur = p;
        }
        false
    }

    /// `a.b`: a variant of an enum the base names (`Color.red`), a declaration of a module it names, or a field of
    /// the value it is.
    pub(super) fn member_read(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = t.children2(n);
        // `x.#insert(ident_expr)`: compile-time spliced member/field name (e.g. `x.#insert(m.ident())`).
        if t.kind(field) == K::Insert {
            let expr = t.child(field, 0);
            let env = self.env();
            let folded = if let Some(qs) = self.quote_splices
                && let Some((_, super::side::SpliceValue::Const { value, .. })) =
                    qs.iter().find(|(sn, _)| *sn == field)
            {
                Ok(value.clone())
            } else {
                let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = self.instance.is_none();
                folder.fold(&env, expr)
            };
            // `x.#insert(m.index)`: a tuple's element by a position known at compile time, as `x.0` is
            if let Ok(CtValue::Int(i)) = &folded {
                let i = *i;
                self.side.set_expansion(field, super::side::ExpandedCode::Const(CtValue::Int(i)));
                let ty = match self.value(base) {
                    Ok(Val::Typed(ty)) => ty,
                    Ok(v @ Val::DeferredCall(_)) => match self.settle(base, v) {
                        Ok(ty) => ty,
                        Err(v) => return v,
                    },
                    Ok(_) => return self.unchecked(n, "a member of a literal"),
                    Err(v) => return v,
                };
                let (ty, plan) = match self.auto_deref_read(n, ty) {
                    Ok(t) => t,
                    Err(v) => return v,
                };
                if ty == self.s.types.deferred()
                || matches!(self.s.types.get(ty), Type::Param { .. } | Type::Dependent { .. })
            {
                    return Visit::Done(self.s.types.deferred());
                }
                let elem = match self.s.types.get(ty) {
                    Type::Tuple { elems, .. } => usize::try_from(i).ok().and_then(|i| elems.get(i).copied()),
                    _ => None,
                };
                return match elem {
                    Some(e) => {
                        if !plan.steps.is_empty() {
                            self.side.set_deref_plan(n, plan);
                        }
                        Visit::Done(e)
                    }
                    None if ty == self.s.types.error() => Visit::Error,
                    None => {
                        let name = self.ty_name(ty);
                        let p = Problem::NoField { name: i.to_string(), ty: name, suggestion: None };
                        self.report(field, p.help("a position is a tuple's element"))
                    }
                };
            }
            let name = match folded {
                Ok(CtValue::Member(id) | CtValue::Ident(id)) => id,
                Ok(CtValue::Bytes(raw)) => match std::str::from_utf8(&raw) {
                    Ok(s) if !s.is_empty() => self.s.stores.identifiers().intern(s),
                    _ => return self.report(field, Problem::Arguments("`#insert(...)` member name must be a non-empty identifier".into())),
                },
                Ok(CtValue::Token(tok)) => self.s.stores.identifiers().intern(&tok.text),
                Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
                Err(crate::comptime::fold::Stop::Generic | crate::comptime::fold::Stop::Failed)
                    if self.instance.is_none() =>
                {
                    return Visit::Done(self.s.types.deferred());
                }
                _ => {
                    return self.report(
                        field,
                        Problem::Arguments("`x.#insert(...)` expects a compile-time `Ident`".into()),
                    );
                }
            };
            self.side.set_expansion(field, super::side::ExpandedCode::Const(CtValue::Member(name)));
            let ty = match self.value(base) {
                Ok(Val::Typed(ty)) => ty,
                Ok(v @ Val::DeferredCall(_)) => match self.settle(base, v) {
                    Ok(ty) => ty,
                    Err(v) => return v,
                },
                Ok(_) => return self.unchecked(n, "a member of a literal"),
                Err(v) => return v,
            };
            if ty == self.s.types.error() {
                return Visit::Error;
            }
            if ty == self.s.types.deferred()
                || matches!(self.s.types.get(ty), Type::Param { .. } | Type::Dependent { .. })
            {
                return Visit::Done(self.s.types.deferred());
            }
            if ty == self.s.types.type_type() {
                let enum_ty = if t.kind(base) == K::Insert {
                    match self.side.expansion(base) {
                        Some(super::side::ExpandedCode::Const(CtValue::Type(et))) => Some(*et),
                        Some(super::side::ExpandedCode::Quote(q)) => {
                            let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                            folder.generic = self.instance.is_none();
                            let qenv = crate::comptime::fold::Env::new(q.file);
                            match folder.fold(&qenv, q.body) {
                                Ok(CtValue::Type(et)) => Some(et),
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                } else {
                    let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                    folder.generic = self.instance.is_none();
                    match folder.fold(&env, base) {
                        Ok(CtValue::Type(et)) => Some(et),
                        _ => None,
                    }
                };
                if let Some(et) = enum_ty
                    && let Type::Nominal { entity, .. } = *self.s.types.get(et)
                    && self.s.entities.get(entity).kind == EntityKind::Enum
                {
                    return self.enum_member(entity, field, name);
                }
            }
            match self.field_lookup(ty, name) {
                Ok(FieldLookup::Found(f)) => return Visit::Done(f),
                Ok(FieldLookup::Private { vis }) => {
                    return self.report(field, self.private_field_problem(ty, name, vis));
                }
                Ok(FieldLookup::Missing) => {}
                Err(v) => return v,
            }
            let (derefed, plan) = match self.auto_deref_read(n, ty) {
                Ok(t) => t,
                Err(v) => return v,
            };
            if derefed != ty {
                match self.field_lookup(derefed, name) {
                    Ok(FieldLookup::Found(f)) => {
                        self.side.set_deref_plan(n, plan);
                        return Visit::Done(f);
                    }
                    Ok(FieldLookup::Private { vis }) => {
                        return self.report(field, self.private_field_problem(derefed, name, vis));
                    }
                    Ok(FieldLookup::Missing) => {}
                    Err(v) => return v,
                }
            }
            let p = self.no_field_problem(derefed, name);
            return self.report(field, p);
        }
        let Some(at) = t.token(field) else { return Visit::Error };
        // `t.0`: a tuple's element
        if self.tokens.get_kind(at) == Tok::IntLiteral {
            let ty = match self.value(base) {
                Ok(Val::Typed(ty)) => ty,
                Ok(v @ Val::DeferredCall(_)) => match self.settle(base, v) {
                    Ok(ty) => ty,
                    Err(v) => return v,
                },
                Ok(_) => return self.unchecked(n, "a member of a literal"),
                Err(v) => return v,
            };
            let (ty, plan) = match self.auto_deref_read(n, ty) {
                Ok(t) => t,
                Err(v) => return v,
            };
            if ty == self.s.types.deferred()
                || matches!(self.s.types.get(ty), Type::Param { .. } | Type::Dependent { .. })
            {
                if !plan.steps.is_empty() {
                    self.side.set_deref_plan(n, plan);
                }
                return Visit::Done(self.s.types.deferred());
            }
            return match self.tuple_field(ty, field) {
                Some(Ok(t)) => {
                    if !plan.steps.is_empty() {
                        self.side.set_deref_plan(n, plan);
                    }
                    Visit::Done(t)
                }
                Some(Err(v)) => v,
                None if ty == self.s.types.error() => Visit::Error,
                None => {
                    let name = self.ty_name(ty);
                    let p = Problem::NoField { name: self.text(field), ty: name, suggestion: None };
                    self.report(field, p.help("a numbered member (`.0`) is a tuple's element"))
                }
            };
        }
        if !matches!(self.tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier) {
            let what = format!("the member `.{}`", self.tokens.get_token_text(at));
            return self.unchecked(n, &what);
        }
        let name = self.tokens.get_identifier(at);
        // `builtin.integer`: a step of a path the call reads (skipped in O(1) when the file has no builtin import)
        if self.has_builtin {
            match self.is_builtin_path(n) {
                Ok(true) => return Visit::Done(self.unit()),
                Ok(false) => {}
                Err(v) => return v,
            }
        }
        match self.is_package_module_prefix(n) {
            Ok(true) => return Visit::Soft,
            Ok(false) => {}
            Err(v) => return v,
        }
        match self.resolve_module_path(base) {
            Ok(Some(m)) => return self.module_member(n, field, m, name),
            Err(v) => return v,
            Ok(None) => {}
        }
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match self.lookup_module(base_id) {
                    Lookup::Found(ids) if ids.len() == 1 => match s.entities.get(ids[0]).kind {
                        EntityKind::Enum if name != s.common.info => return self.enum_member(ids[0], field, name),
                        _ => {}
                    },
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => {}
                }
            }
        }
        // Trait-qualified associated type/constant projection (`TryFrom(Dst, Src).Error`, `Iterator(T).Item`, `Index(T).Rank`).
        {
            let mut call_node = base;
            while t.kind(call_node) == K::Paren {
                call_node = t.child(call_node, 0);
            }
            if t.kind(call_node) == K::Call {
                let callee = t.child(call_node, 0);
                let trait_ent = if t.kind(callee) == K::Name
                    && let Some(ctok) = t.token(callee)
                    && matches!(self.tokens.get_kind(ctok), Tok::Identifier | Tok::RawIdentifier)
                {
                    let cid = self.tokens.get_identifier(ctok);
                    if t.local(cid, callee).is_none() {
                        match self.lookup_module(cid) {
                            Lookup::Found(ids)
                                if ids.len() == 1
                                    && crate::types::traits::is_trait(self.s.entities.get(ids[0]).kind) =>
                            {
                                Some(ids[0])
                            }
                            Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(tr) = trait_ent {
                    let th = match self.header(tr) {
                        Ok(Header::Trait(th)) => th,
                        Ok(_) => return Visit::Error,
                        Err(v) => return v,
                    };
                    let arg_count = t.nodes(call_node).skip(1).count();
                    if arg_count == 1 + th.params.len() {
                        if let Some(req) = th
                            .required
                            .iter()
                            .find(|r| r.kind == crate::types::traits::ReqKind::AssocType && r.name == name)
                        {
                            let req_file = self.s.entities.get(req.of).file;
                            let req_tree = self.s.sources.tree(req_file);
                            let assoc_ty = if req_tree.kind(req.node) == K::Var {
                                let ty_node = req_tree.child(req.node, 2);
                                if req_tree.kind(ty_node) != K::None {
                                    let mut folder = crate::comptime::fold::Folder::with_caches(
                                        self.s,
                                        self.stages,
                                        self.caches,
                                    );
                                    let req_env = crate::comptime::fold::Env::new(req_file);
                                    match folder.ty(&req_env, ty_node) {
                                        Ok(ty) => ty,
                                        Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
                                        Err(_) => self.s.types.type_type(),
                                    }
                                } else {
                                    self.s.types.type_type()
                                }
                            } else {
                                self.s.types.type_type()
                            };
                            return Visit::Done(assoc_ty);
                        }
                    }
                }
            }
        }
        let ty = match self.value(base) {
            Ok(Val::Typed(ty)) => ty,
            Ok(v @ Val::DeferredCall(_)) => match self.settle(base, v) {
                Ok(ty) => ty,
                Err(v) => return v,
            },
            Ok(_) => return self.unchecked(n, "a member of a literal"),
            Err(v) => return v,
        };
        if ty == self.s.types.error() {
            return Visit::Error;
        }
        // Static type members: generic enum payload-less variants (`Option(i32).none`, `(?i32).none`),
        // extension associated constants (`i32.MIN`, `u8.BITS`, `Self.MAX`, `Point.ORIGIN`), and
        // field-type projections inside a `.Type` chain (`Self.data.Type`, `Outer.inner.x.Type`).
        let is_local_var = t.kind(base) == K::Name
            && t.token(base)
                .and_then(|at| t.local(self.tokens.get_identifier(at), base))
                .is_some_and(|decl| t.kind(decl) == K::Var);
        let in_type_chain = name != self.s.common.type_field && self.is_in_type_field_chain(n);
        if ty == self.s.types.type_type()
            && !is_local_var
            && name != self.s.common.info
            && name != self.s.common.type_field
            && (matches!(t.kind(base), K::Call | K::Paren | K::Prefix | K::Binary | K::Name)
                || (t.kind(base) == K::Member && in_type_chain))
        {
            let target_ty = match self.fold_type(base) {
                Ok(t) => t,
                Err(v) => return v,
            };
            if target_ty == self.s.types.deferred()
                || matches!(self.s.types.get(target_ty), Type::Param { .. } | Type::Dependent { .. })
            {
                return Visit::Done(self.s.types.deferred());
            }
            if let Type::Nominal { entity, .. } = *self.s.types.get(target_ty)
                && self.s.entities.get(entity).kind == EntityKind::Enum
            {
                return self.enum_member_ty(target_ty, field, name);
            }
            let members = {
                let call_site = self.instance_call_site();
                let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                match crate::types::traits::members_of(&mut folder, self.walk.file, target_ty, Some(name)) {
                    Ok(m) if m.is_empty() && call_site.is_some() => {
                        crate::types::traits::members_of(&mut folder, call_site.unwrap(), target_ty, Some(name))
                    }
                    other => other,
                }
            };
            let members = match members {
                Ok(m) => m,
                Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
                Err(_) => Vec::new(),
            };
            if let Some((m, ext_args)) = members
                .into_iter()
                .find(|&(m, _)| self.s.entities.get(m).kind == EntityKind::Constant)
                && let Some(ext) = self.s.entities.get(m).owner
            {
                let res = {
                    let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                    folder.eval_ext_constant_typed(m, ext, target_ty, &ext_args)
                };
                match res {
                    Ok((_val, Some(const_ty))) => return Visit::Done(const_ty),
                    Ok((val, None)) => {
                        let inferred = match val {
                            CtValue::Type(_) => Ok(self.s.types.type_type()),
                            CtValue::Bool(_) => self.default_type(super::DefaultType::Bool),
                            CtValue::Float(_) | CtValue::Float128(_) => self.default_type(super::DefaultType::Float),
                            CtValue::Int(_) => Ok(self.s.types.intern(Type::Int { bits: 64, lanes: 1, signed: true, scalable: false })),
                            CtValue::Bytes(_) => self.default_type(super::DefaultType::String),
                            CtValue::Union { ty, .. } => Ok(ty),
                            _ => Ok(self.s.types.deferred()),
                        };
                        return match inferred {
                            Ok(t) => Visit::Done(t),
                            Err(v) => v,
                        };
                    }
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
                    Err(_) => return Visit::Error,
                }
            }
            if self.s.types.is_open(target_ty) {
                return Visit::Done(self.s.types.deferred());
            }
            if in_type_chain {
                match self.field_lookup(target_ty, name) {
                    Ok(FieldLookup::Found(f)) => return Visit::Done(f),
                    Ok(FieldLookup::Private { vis }) => {
                        return self.report(n, self.private_field_problem(target_ty, name, vis));
                    }
                    Ok(FieldLookup::Missing) => {
                        if let Some(f) = self.tuple_field(target_ty, field) {
                            return match f {
                                Ok(t) => Visit::Done(t),
                                Err(v) => v,
                            };
                        }
                        return self.report(n, self.no_field_problem(target_ty, name));
                    }
                    Err(v) => return v,
                }
            }
        }
        // `a.Type`: the value's own type (never auto-derefs, never needs `unsafe`).
        if name == self.s.common.type_field {
            return Visit::Done(self.s.types.type_type());
        }
        // Dependent types (`Simd(T, .fixed(2))`) are unresolved in generic bodies; defer member lookup to instances.
        if matches!(self.s.types.get(ty), Type::Dependent { .. }) {
            return Visit::Done(self.s.types.deferred());
        }
        // Own fields come first (`p.x`, or `self.raw` in `Ptr`'s methods): return immediately on hit (no deref).
        // If an own field exists but is private (e.g. `Ptr.raw`, `Box.ptr`), transparently step through `Deref` /
        // `UnsafeDeref` if a dereferenced target exposes a visible field of that name.
        let mut own_private: Option<(TypeId, CtVisibility)> = None;
        match self.field_lookup(ty, name) {
            Ok(FieldLookup::Found(f)) => {
                if !self.in_unsafe(n) && !in_type_chain {
                    match self.union_read_needs_unsafe(ty, name) {
                        Ok(true) => {
                            let help = "reading a union whose fields are not all-bits-valid can observe an invalid bit pattern; wrap it in `unsafe { ... }`";
                            return match self.needs_unsafe::<TypeId>(n, "reading a union field", help) {
                                Ok(t) => Visit::Done(t),
                                Err(v) => v,
                            };
                        }
                        Ok(false) => {}
                        Err(v) => return v,
                    }
                }
                return Visit::Done(f);
            }
            Ok(FieldLookup::Private { vis }) => {
                own_private = Some((ty, vis));
            }
            Ok(FieldLookup::Missing) => {}
            Err(v) => return v,
        }
        // Step through `Deref` / `UnsafeDeref` one step at a time, stopping at the first target exposing `field`.
        let mut cur_ty = ty;
        let mut deref_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
        for _ in 0..super::DEREF_STEPS {
            let step = match self.deref_step(cur_ty) {
                Ok(Some(s)) => s,
                Ok(None) => break,
                Err(v) => return v,
            };
            // If an outer wrapper had a private field with the same name, check whether any further deref target
            // actually exposes a visible field before triggering `E294` (`unsafe` required) so `p: Ptr(i64); p.raw`
            // still reports `E331` (private field).
            if let Some((pty, vis)) = own_private {
                let mut probe = step.target;
                let mut found_visible = false;
                for _ in 0..super::DEREF_STEPS {
                    if self.tuple_field(probe, field).is_some() {
                        found_visible = true;
                        break;
                    }
                    match self.field_lookup(probe, name) {
                        Ok(FieldLookup::Found(_)) => {
                            found_visible = true;
                            break;
                        }
                        Ok(_) => {}
                        Err(v) => return v,
                    }
                    match self.deref_step(probe) {
                        Ok(Some(ns)) => probe = ns.target,
                        Ok(None) => break,
                        Err(v) => return v,
                    }
                }
                if !found_visible {
                    return self.report(field, self.private_field_problem(pty, name, vis));
                }
            }
            if step.is_unsafe && !self.in_unsafe(n) {
                let help = "reading through an `@unsafe` `Deref` type accesses memory the compiler can't check";
                return match self.needs_unsafe::<TypeId>(n, "reading through a pointer", help) {
                    Ok(t) => Visit::Done(t),
                    Err(v) => v,
                };
            }
            deref_steps.push(step.action(super::side::DerefUseMode::Read));
            cur_ty = step.target;
            if let Some(r) = self.tuple_field(cur_ty, field) {
                return match r {
                    Ok(t) => {
                        self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                        Visit::Done(t)
                    }
                    Err(v) => v,
                };
            }
            if cur_ty == self.s.types.deferred() || matches!(self.s.types.get(cur_ty), Type::Param { .. }) {
                self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                return Visit::Done(self.s.types.deferred());
            }
            match self.field_lookup(cur_ty, name) {
                Ok(FieldLookup::Found(f)) => {
                    if !self.in_unsafe(n) {
                        match self.union_read_needs_unsafe(cur_ty, name) {
                            Ok(true) => {
                                let help = "reading a union whose fields are not all-bits-valid can observe an invalid bit pattern; wrap it in `unsafe { ... }`";
                                return match self.needs_unsafe::<TypeId>(n, "reading a union field", help) {
                                    Ok(t) => Visit::Done(t),
                                    Err(v) => v,
                                };
                            }
                            Ok(false) => {}
                            Err(v) => return v,
                        }
                    }
                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                    return Visit::Done(f);
                }
                Ok(FieldLookup::Private { vis }) => {
                    if own_private.is_none() {
                        own_private = Some((cur_ty, vis));
                    }
                }
                Ok(FieldLookup::Missing) => {}
                Err(v) => return v,
            }
        }
        if let Some((pty, vis)) = own_private {
            return self.report(field, self.private_field_problem(pty, name, vis));
        }
        let derefed = cur_ty;
        if let Some(r) = self.tuple_field(derefed, field) {
            return match r {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            };
        }
        // a member of what a generic body doesn't know yet is the instance's
        if derefed == self.s.types.deferred() || matches!(self.s.types.get(derefed), Type::Param { .. }) {
            return Visit::Done(self.s.types.deferred());
        }
        // `T.Info`: a type's record (`@compiler(Type.info)`)
        if name == self.s.common.info {
            if derefed == self.s.types.type_type() {
                return match self.type_info() {
                    Ok(Some(t)) => Visit::Done(t),
                    Ok(None) => self.report(field, Problem::NoDefault("Type.info")),
                    Err(v) => v,
                };
            }
            // `a.Info` of a value: the record is a type's, so the type is named first
            let base = crate::report::source_text(self.tokens, t.span(base).start_index(), t.span(base).end_index());
            let why = format!("`.Info` is a type's record: name the type first, `{base}.Type.Info`");
            let fix = crate::report::insert_before(self.tokens, at, "Type.", why);
            let p = self.no_field_problem(derefed, name);
            return self.report(field, p.fixed(fix));
        }
        // Virtual field read (`r.field`) through `DynDispatch(Tr)`
        match self.dyn_field_read(n, derefed, name) {
            Ok(Some(fty)) => {
                if !deref_steps.is_empty() {
                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                }
                return Visit::Done(fty);
            }
            Ok(None) => {}
            Err(v) => return v,
        }
        // an associated type read at compile time: through a trait's application (`Deref(P).Target`, the application
        // being a `bool`) or of a type (`T.Target`); in a generic body, each instance's
        if derefed == self.s.types.type_type() || derefed == self.s.types.intern(Type::Mask { lanes: 1, scalable: false }) {
            let env = self.env();
            let folded = {
                let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                folder.generic = self.instance.is_none();
                folder.fold(&env, n)
            };
            match folded {
                Ok(CtValue::Type(ty)) => {
                    self.side.set_expansion(n, super::side::ExpandedCode::Const(CtValue::Type(ty)));
                    return Visit::Done(self.s.types.type_type());
                }
                Err(crate::comptime::fold::Stop::Wait(k)) => return Visit::Wait(k),
                Err(crate::comptime::fold::Stop::Generic) if self.instance.is_none() => {
                    return Visit::Done(self.s.types.type_type());
                }
                _ => {}
            }
        }
        // Compile-time dynamic member read (`x.foo` -> `x.getMember("foo")`) for types conforming to `DynamicMember`.
        match self.dynamic_member_read(n, derefed, name) {
            Ok(Some(ret_ty)) => {
                if !deref_steps.is_empty() {
                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                }
                return Visit::Done(ret_ty);
            }
            Ok(None) => {}
            Err(v) => return v,
        }
        let p = self.no_field_problem(derefed, name);
        self.report(field, p)
    }

    /// Resolves `x.foo` via `getMember :: fn(in self, $name: str) -> ...` when `ty` conforms to
    /// `@compiler(DynamicMember)`. Returns `Ok(None)` when `ty` does not conform or no `getMember`
    /// overload satisfies its `where` clause for `name`.
    fn dynamic_member_read(&mut self, n: NodeId, ty: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Visit> {
        use crate::comptime::fold::{Env, Folder, Stop};
        use crate::types::header::ParamKind;
        let Some(dm_tr) = self.s.well_known.dynamic_member else {
            return Ok(None);
        };
        if ty == self.s.types.error()
            || ty == self.s.types.type_type()
            || ty == self.s.types.deferred()
            || matches!(self.s.types.get(ty), Type::Param { .. })
        {
            return Ok(None);
        }
        let conforms = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait(&mut folder, self.walk.file, dm_tr, ty) {
                Ok(h) => h,
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => false,
            }
        };
        if !conforms {
            return Ok(None);
        }
        let ms = self.methods(ty, self.s.common.get_member)?;
        if ms.is_empty() {
            return Ok(None);
        }
        let name_text = self.s.stores.identifiers().get(name).to_owned();
        let name_val = CtValue::Bytes(std::sync::Arc::from(name_text.as_bytes()));
        let str_ty = self.s.well_known.default_string.and_then(|e| match self.s.entities.header(e) {
            Some(Header::Constant(CtValue::Type(t))) => Some(*t),
            _ => Some(self.s.entities.nominal_type(e, &self.s.types)),
        });
        for m in ms {
            let Header::Function(h) = self.header(m.f)? else { continue };
            if h.params.len() != 2 || h.params[1].kind == ParamKind::Run {
                continue;
            }
            let f_ent = self.s.entities.get(m.f);
            let mut env = Env::new(f_ent.file);
            if let Some((ext, ref ext_args)) = m.inst {
                if let Header::Extension { target, binders, .. } = self.header(ext)? {
                    let target_ty = self.subst(*target, ext, ext_args);
                    env.bind(self.s.common.self_type, CtValue::Type(target_ty));
                    for (i, &b) in binders.iter().enumerate() {
                        if let Some(v) = ext_args.get(i) {
                            env.bind(b, v.clone());
                        }
                    }
                }
            }
            env.bind(h.params[0].name, CtValue::Typed(ty));
            if let Some(st) = str_ty {
                env.bind_typed(h.params[1].name, name_val.clone(), st);
            } else {
                env.bind(h.params[1].name, name_val.clone());
            }
            let mut folder = Folder::new(self.s, self.stages);
            folder.silent = true;
            let mut where_ok = true;
            for &w in &h.where_ {
                match self.where_holds(&mut folder, &env, w, Some(&h.params))? {
                    Ok(true) => {}
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    _ => {
                        where_ok = false;
                        break;
                    }
                }
            }
            if !where_ok {
                continue;
            }
            drop(folder);
            let ret_ty = match h.result {
                Some(r) => {
                    let sub = match &m.inst {
                        Some((ext, ext_args)) => self.subst(r, *ext, ext_args),
                        None => r,
                    };
                    if let Type::Dependent { node, .. } = *self.s.types.get(sub) {
                        let mut f2 = Folder::with_caches(self.s, self.stages, self.caches);
                        f2.silent = true;
                        match f2.ty(&env, node) {
                            Ok(t) => t,
                            Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                            Err(_) => continue,
                        }
                    } else {
                        sub
                    }
                }
                None => self.unit(),
            };
            self.side.resolve(n, Resolution::Entity(m.f));
            return Ok(Some(ret_ty));
        }
        Ok(None)
    }

    /// Resolves `x.foo = val` via `setMember :: fn(inout self, $name: str, value: V)` when `x.Type`
    /// conforms to `@compiler(DynamicMember)` and `foo` is not a real field.
    fn dynamic_member_assign(
        &mut self,
        n: NodeId,
        lhs: NodeId,
        rhs: NodeId,
        rhs_val: Val,
    ) -> Result<Option<Visit>, Visit> {
        use crate::comptime::fold::{Env, Folder, Stop};
        use crate::types::header::ParamKind;
        let Some(dm_tr) = self.s.well_known.dynamic_member else {
            return Ok(None);
        };
        if self.tree.kind(lhs) != K::Member {
            return Ok(None);
        }
        let base = self.tree.child(lhs, 0);
        let field = self.tree.child(lhs, 1);
        let Some(at) = self.tree.token(field) else { return Ok(None) };
        let name = self.tokens.get_identifier(at);
        let mut base_ty = match self.value(base) {
            Ok(Val::Typed(t)) => t,
            Ok(_) => return Ok(None),
            Err(v) => return Err(v),
        };
        while let Type::Ptr { pointee } = *self.s.types.get(base_ty) {
            base_ty = pointee;
        }
        if base_ty == self.s.types.error()
            || base_ty == self.s.types.type_type()
            || base_ty == self.s.types.deferred()
            || matches!(self.s.types.get(base_ty), Type::Param { .. })
        {
            return Ok(None);
        }
        // Real fields always take precedence over `DynamicMember`.
        if !matches!(self.field_lookup(base_ty, name)?, FieldLookup::Missing) {
            return Ok(None);
        }
        let conforms = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait(&mut folder, self.walk.file, dm_tr, base_ty) {
                Ok(h) => h,
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => false,
            }
        };
        if !conforms {
            return Ok(None);
        }
        let ms = self.methods(base_ty, self.s.common.set_member)?;
        if ms.is_empty() {
            return Ok(None);
        }
        // Ensure `base` is a writable place before dispatching `setMember(inout self, ...)`.
        let _ = self.place(base)?;
        let name_text = self.s.stores.identifiers().get(name).to_owned();
        let name_val = CtValue::Bytes(std::sync::Arc::from(name_text.as_bytes()));
        let str_ty = self.s.well_known.default_string.and_then(|e| match self.s.entities.header(e) {
            Some(Header::Constant(CtValue::Type(t))) => Some(*t),
            _ => Some(self.s.entities.nominal_type(e, &self.s.types)),
        });
        for m in ms {
            let Header::Function(h) = self.header(m.f)? else { continue };
            if h.params.len() != 3 || h.params[1].kind == ParamKind::Run {
                continue;
            }
            let f_ent = self.s.entities.get(m.f);
            let mut env = Env::new(f_ent.file);
            if let Some((ext, ref ext_args)) = m.inst {
                if let Header::Extension { target, binders, .. } = self.header(ext)? {
                    let target_ty = self.subst(*target, ext, ext_args);
                    env.bind(self.s.common.self_type, CtValue::Type(target_ty));
                    for (i, &b) in binders.iter().enumerate() {
                        if let Some(v) = ext_args.get(i) {
                            env.bind(b, v.clone());
                        }
                    }
                }
            }
            env.bind(h.params[0].name, CtValue::Typed(base_ty));
            if let Some(st) = str_ty {
                env.bind_typed(h.params[1].name, name_val.clone(), st);
            } else {
                env.bind(h.params[1].name, name_val.clone());
            }
            let mut folder = Folder::new(self.s, self.stages);
            folder.silent = true;
            let mut where_ok = true;
            for &w in &h.where_ {
                match self.where_holds(&mut folder, &env, w, Some(&h.params))? {
                    Ok(true) => {}
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    _ => {
                        where_ok = false;
                        break;
                    }
                }
            }
            if !where_ok {
                continue;
            }
            drop(folder);
            let sub_val_ty = match &m.inst {
                Some((ext, ext_args)) => self.subst(h.params[2].ty, *ext, ext_args),
                None => h.params[2].ty,
            };
            let val_ty = if let Type::Dependent { node, .. } = *self.s.types.get(sub_val_ty) {
                let mut f2 = Folder::with_caches(self.s, self.stages, self.caches);
                f2.silent = true;
                match f2.ty(&env, node) {
                    Ok(t) => t,
                    Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    Err(_) => continue,
                }
            } else {
                sub_val_ty
            };
            self.fit(rhs, rhs_val, val_ty)?;
            self.check_not_pinned_move(rhs, val_ty)?;
            self.side.resolve(n, Resolution::Entity(m.f));
            return Ok(Some(Visit::Done(self.unit())));
        }
        Ok(None)
    }

    /// The type `T.Info` gives: the result of the library's `@compiler(Type.info)` function.
    fn type_info(&self) -> Result<Option<TypeId>, Visit> {
        let Some(e) = self.s.well_known.type_info else { return Ok(None) };
        match self.header(e)? {
            Header::Function(h) => Ok(h.result),
            _ => Ok(None),
        }
    }

    /// `Color.red`: a payload-less variant of the enum `e`.
    fn enum_member(&mut self, e: EntityId, field: NodeId, name: IdentifierId) -> Visit {
        let ty = self.s.entities.nominal_type(e, &self.s.types);
        self.enum_member_ty(ty, field, name)
    }

    fn enum_member_ty(&mut self, ty: TypeId, field: NodeId, name: IdentifierId) -> Visit {
        match self.variant_of(ty, name) {
            Ok(Some(Ok(()))) => Visit::Done(ty),
            Ok(Some(Err(e))) => {
                let (name, suggestion) = self.no_variant(e, name);
                let ty = self.ty_name(ty);
                self.report(field, Problem::NoVariant { name, ty, suggestion })
            }
            Ok(None) => Visit::Error,
            Err(v) => v,
        }
    }

    /// `m.x` through a module alias (`m :: use .m`): the module's declaration, as a value.
    fn module_member(&mut self, n: NodeId, field: NodeId, m: FileId, name: IdentifierId) -> Visit {
        let s = self.s;
        match offered(&s.sources, &s.entities, m, name, self.walk.file) {
            Offered::Found(ids) if ids.len() == 1 => {
                self.side.resolve(n, Resolution::Entity(ids[0]));
                if matches!(s.entities.get(ids[0]).kind, EntityKind::Import(Import::Module(_))) {
                    return Visit::Soft;
                }
                match self.entity_value(n, ids[0]) {
                    Ok(Val::Int(_)) => Visit::Soft,
                    Ok(v) => match self.settle(n, v) {
                        Ok(ty) => Visit::Done(ty),
                        Err(v) => v,
                    },
                    Err(v) => v,
                }
            }
            Offered::Wait(w) => Visit::Wait(self.declared_key(w)),
            Offered::Private(vis) => {
                let fname = s.stores.identifiers().get(name).to_string();
                let scope = match vis {
                    crate::units::entity::Visibility::File => "file",
                    _ => "package",
                };
                self.report(field, Problem::PrivateField(format!("`{fname}` is private to its {scope}")))
            }
            _ => {
                let suggestion = suggest_offered(&s.sources, &s.entities, m, name, self.walk.file);
                let name = s.stores.identifiers().get(name).to_string();
                self.report(field, Problem::Fold(FoldProblem::UnknownName { name, suggestion }))
            }
        }
    }

    /// `P { x = 1, y }`: the type it names, and its fields.
    pub(super) fn struct_lit(&mut self, n: NodeId) -> Visit {
        let raw_ty = match self.fold_type_with_infer(self.tree.child(n, 0)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(n).skip(1).collect();
        let ty = if self.has_placeholder(raw_ty) {
            match self.infer_struct_inits(n, raw_ty, &inits) {
                Ok(resolved) => resolved,
                Err(v) => return v,
            }
        } else {
            raw_ty
        };
        match self.fields(n, ty, &inits) {
            Ok(()) => Visit::Done(ty),
            Err(v) => v,
        }
    }

    /// `.{ ... }` takes the type it is given. With a struct as its base (`..a`) there is only one it can be, `a`'s, so it
    /// is that at once, whatever it is passed to. Another base (a named tuple) fills a struct the literal is given.
    pub(super) fn implicit_struct(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let Some(base) = t.nodes(n).find(|&i| t.kind(i) == K::StructBase).map(|i| t.child(i, 0)) else {
            return Visit::Soft;
        };
        if t.kind(base) == K::None {
            return Visit::Soft;
        }
        match self.value(base) {
            Ok(Val::Typed(ty)) => {
                match self.record_of(ty) {
                    Ok(Some(_)) => {}
                    Ok(None) => return Visit::Soft,
                    Err(v) => return v,
                }
                let inits: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
                match self.fields(n, ty, &inits) {
                    Ok(()) => Visit::Done(ty),
                    Err(v) => v,
                }
            }
            // the base waits for a type itself: so does this
            Ok(_) => Visit::Soft,
            Err(v) => v,
        }
    }

    /// Resolves `ty.default()` via the `Default` trait and records the winner at `at`.
    /// Returns `Ok(true)` if `ty` satisfies `Default`, `Ok(false)` otherwise.
    fn try_resolve_default(&mut self, at: NodeId, ty: TypeId) -> Result<bool, Visit> {
        use crate::comptime::fold::{Folder, Stop};
        let Some(def_tr) = self.s.well_known.default_trait else {
            return Ok(false);
        };
        if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Param { .. }) {
            return Ok(true);
        }
        let holds = {
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait(&mut folder, self.walk.file, def_tr, ty) {
                Ok(h) => h,
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => false,
            }
        };
        if !holds {
            return Ok(false);
        }
        let default_id = self.s.stores.identifiers().intern("default");
        let ms = self.methods(ty, default_id)?;
        if ms.is_empty() {
            return Ok(false);
        }
        let _ = self.resolve_methods(at, super::CalleeDesc::Method(default_id), &ms, &[])?;
        Ok(true)
    }

    /// A struct value's fields (`FieldInit`s: `x = 1`, or `y` for `y = y`): each one the struct has, of its type, and
    /// every field with no default given, unless a base (`..base` or `..` for `Default`, last) gives the rest.
    pub(super) fn fields(&mut self, n: NodeId, ty: TypeId, inits: &[NodeId]) -> Result<(), Visit> {
        use crate::comptime::fold::{Folder, Stop};
        if ty == self.s.types.error() {
            return Err(Visit::Error);
        }
        // Empty literal `A.{}` / `.{}`: dispatch to `A.default()` when `A: Default` (unless `A` is a concrete struct
        // with no custom `Default` override whose visible fields all have explicit `= expr` defaults).
        if inits.is_empty() {
            let mut use_default_trait = false;
            if ty == self.s.types.deferred()
                || matches!(self.s.types.get(ty), Type::Param { .. } | Type::Dependent { .. })
            {
                use_default_trait = true;
            } else if let Some((owner, h, args)) = self.record_of(ty)? {
                let rec_fields = self.record_fields_of(owner, h, args)?;
                let has_custom_default = if let Some(def_tr) = self.s.well_known.default_trait {
                    let tr_ty = self.s.entities.nominal_type(def_tr, &self.s.types);
                    let default_id = self.s.stores.identifiers().intern("default");
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    match crate::types::traits::member_source(&mut folder, self.walk.file, tr_ty, default_id, ty) {
                        Ok(src) => src == 2,
                        Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(_) => false,
                    }
                } else {
                    false
                };
                let all_explicit_and_visible = rec_fields.iter().all(|f| {
                    f.compile_time
                        || (self.field_visible(owner, f.visibility)
                            && (f.default.is_some() || f.default_val.is_some()))
                });
                let in_own_default = self.extension.is_some()
                    && self
                        .s
                        .entities
                        .get(self.me)
                        .name
                        .is_some_and(|nm| self.s.stores.identifiers().get(nm) == "default");
                if (has_custom_default && !in_own_default) || !all_explicit_and_visible {
                    use_default_trait = true;
                }
            } else {
                use_default_trait = true;
            }
            if use_default_trait && self.try_resolve_default(n, ty)? {
                return Ok(());
            }
        }
        let Some((owner, h, args)) = self.record_of(ty)? else {
            return self.emit_mismatch(n, ty, None, Some("a struct literal".into()), None);
        };
        let rec_fields = self.record_fields_of(owner, h, args)?;
        // every value first: a wait comes before any report
        let t = self.tree;
        let mut given = SmallVec::<[(IdentifierId, NodeId, NodeId, Val); 4]>::new();
        let mut base = None;
        let mut default_base_node: Option<NodeId> = None;
        for &init in inits {
            if t.kind(init) == K::StructBase {
                let value = t.child(init, 0);
                if t.kind(value) == K::None {
                    default_base_node = Some(init);
                } else {
                    base = Some((value, self.value(value)?));
                }
                continue;
            }
            if t.kind(init) != K::FieldInit {
                continue;
            }
            let name_node = t.child(init, 0);
            let Some(at) = t.token(name_node) else { continue };
            if !dark_lang_common::lexer::token_buffer::TokenKind::is_identifier(&self.tokens.get_kind(at)) {
                continue;
            }
            let value = t.child(init, 1);
            // `y` alone: the local `y`
            let value = if t.kind(value) == K::None { name_node } else { value };
            given.push((self.tokens.get_identifier(at), name_node, value, self.value(value)?));
        }
        let mut failed = false;
        let mut reported_private = false;
        for &(name, name_node, value, v) in &given {
            match rec_fields.iter().find(|f| f.name == name) {
                Some(f) => {
                    if !self.field_visible(owner, f.visibility) {
                        self.report(name_node, self.private_field_problem(ty, name, f.visibility));
                        failed = true;
                        reported_private = true;
                        continue;
                    }
                    let fty = self.subst(f.ty, owner, args);
                    match self.fit(value, v, fty) {
                        Ok(()) => {
                            if !matches!(f.mode, crate::types::header::Mode::In | crate::types::header::Mode::Inout)
                                && let Err(v) = self.check_not_pinned_move(value, fty)
                            {
                                match v {
                                    Visit::Wait(_) | Visit::Blocked => return Err(v),
                                    _ => failed = true,
                                }
                            }
                        }
                        // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                        Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                        Err(_) => failed = true,
                    }
                }
                None => {
                    let p = self.no_field_problem(ty, name);
                    self.report(name_node, p);
                    failed = true;
                }
            }
        }
        // Strict Rust-style privacy: if the struct has any inaccessible runtime field (even with a default),
        // external struct literals and `..base` updates are forbidden — use a constructor in its declaring scope.
        if !reported_private
            && let Some(priv_f) = rec_fields
                .iter()
                .find(|f| !f.compile_time && !self.field_visible(owner, f.visibility))
        {
            let fname = self.s.stores.identifiers().get(priv_f.name).to_string();
            let ty_name = self.ty_name(ty);
            let scope = Self::private_field_scope(priv_f.visibility);
            let p = Problem::PrivateField(format!(
                "cannot construct `{ty_name}` directly: field `{fname}` is private to its {scope}"
            ))
            .help(format!(
                "construct `{ty_name}` via a public constructor in its declaring {scope}"
            ));
            self.report(n, p);
            failed = true;
        }
        let mut base_covered: SmallVec<[IdentifierId; 8]> = SmallVec::new();
        let mut same_type_base = false;
        if let Some(def_node) = default_base_node {
            if self.try_resolve_default(def_node, ty)? {
                same_type_base = true;
            } else {
                let ty_name = self.ty_name(ty);
                self.report(
                    def_node,
                    Problem::Mismatch {
                        expected: "a type implementing `Default`".into(),
                        found: ty_name,
                    },
                );
                failed = true;
            }
        }
        if let Some((value, v)) = base {
            // Cross-type by-name splice (`..pack` from `..pub: Public(Self)`, named tuple, or another struct):
            let cross_fields: Option<SmallVec<[(IdentifierId, TypeId); 8]>> = match v {
                Val::Typed(bty) if bty != ty && bty != self.s.types.error() && bty != self.s.types.deferred() => {
                    match self.s.types.get(bty).clone() {
                        Type::Tuple { elems, names } if names.len() == elems.len() && !names.is_empty() => {
                            Some(names.iter().copied().zip(elems.iter().copied()).collect())
                        }
                        Type::Nominal { .. } => {
                            if let Some((b_owner, b_h, b_args)) = self.record_of(bty)? {
                                let bf = self.record_fields_of(b_owner, b_h, b_args)?;
                                if let Some(pf) = bf
                                    .iter()
                                    .find(|f| !f.compile_time && !self.field_visible(b_owner, f.visibility))
                                {
                                    let fname = self.s.stores.identifiers().get(pf.name).to_string();
                                    let bty_name = self.ty_name(bty);
                                    let scope = Self::private_field_scope(pf.visibility);
                                    self.report(
                                        value,
                                        Problem::PrivateField(format!(
                                            "cannot splice `{bty_name}`: field `{fname}` is private to its {scope}"
                                        )),
                                    );
                                    failed = true;
                                }
                                Some(
                                    bf.iter()
                                        .filter(|f| !f.compile_time)
                                        .map(|f| (f.name, self.subst(f.ty, b_owner, b_args)))
                                        .collect(),
                                )
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(spliced) = cross_fields {
                for (sname, sty) in spliced {
                    match rec_fields.iter().find(|f| f.name == sname) {
                        Some(f) => {
                            if !given.iter().any(|g| g.0 == sname) {
                                let expected_fty = self.subst(f.ty, owner, args);
                                if !self.fits(Val::Typed(sty), expected_fty) {
                                    let (expected, found) = (self.ty_name(expected_fty), self.ty_name(sty));
                                    self.report(value, Problem::Mismatch { expected, found });
                                    failed = true;
                                }
                            }
                            base_covered.push(sname);
                        }
                        None => {
                            // No silent drops: every spliced field must exist on the target struct.
                            let p = self.no_field_problem(ty, sname);
                            self.report(value, p);
                            failed = true;
                        }
                    }
                }
            } else {
                same_type_base = true;
                match self.fit(value, v, ty) {
                    Ok(()) => {
                        if let Err(v) = self.check_not_pinned_move(value, ty) {
                            match v {
                                Visit::Wait(_) | Visit::Blocked => return Err(v),
                                _ => failed = true,
                            }
                        }
                    }
                    // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                    Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                    Err(_) => failed = true,
                }
            }
        }
        if self.s.entities.get(owner).kind == EntityKind::Union {
            if !same_type_base && given.len() != 1 {
                self.report(n, Problem::Arguments("a union literal must initialize exactly one field".into()));
                failed = true;
            }
        } else if !same_type_base {
            for f in rec_fields.iter() {
                if f.compile_time || !self.field_visible(owner, f.visibility) {
                    continue;
                }
                let has_default = f.default.is_some() || f.default_val.is_some();
                if !has_default
                    && !given.iter().any(|g| g.0 == f.name)
                    && !base_covered.contains(&f.name)
                {
                    let field = self.s.stores.identifiers().get(f.name).to_string();
                    let ty = self.ty_name(ty);
                    let help = format!(
                        "a field with no default is given a value: `{field} = …`, or the literal ends with `..base` to take the rest from a value"
                    );
                    self.report(n, Problem::MissingField { name: field, ty }.help(help));
                    failed = true;
                }
            }
        }
        if failed { Err(Visit::Error) } else { Ok(()) }
    }

    /// True if `call_node` (`K::Call`) currently resolves to a mode-polymorphic projection call (`result_mode_binder`)
    /// or has a sibling `-> inout` overload on the same receiver type that `place_in` can upgrade it to.
    pub(super) fn call_can_upgrade_to_inout(&mut self, call_node: NodeId) -> Result<bool, Visit> {
        let t = self.tree;
        let res = match self.side.res(call_node) {
            Resolution::None => self.side.res(t.child(call_node, 0)),
            r => r,
        };
        let Resolution::Entity(f) = res else { return Ok(false) };
        match self.header(f)? {
            Header::Function(h) if h.result_mode == Mode::Inout => Ok(false),
            Header::Function(h) if h.result_mode_binder.is_some() => Ok(true),
            Header::Function(_) => {
                let callee = t.child(call_node, 0);
                if t.kind(callee) == K::Member
                    && let Some(mtok) = t.token(t.child(callee, 1))
                    && let recv_node = t.child(callee, 0)
                    && let Ok(Val::Typed(rty)) = self.value(recv_node)
                {
                    let mname = self.tokens.get_identifier(mtok);
                    let ms = self.methods(rty, mname)?;
                    for m in ms {
                        if m.f != f
                            && let Header::Function(mh) = self.header(m.f)?
                            && mh.result_mode == Mode::Inout
                        {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// What can be written: a local, a global, an `inout` or `out` parameter, or a field of one of them.
    pub(super) fn place(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        self.place_in(n, PlaceCtx::Assign)
    }

    /// Place check with explicit caller context (`Assign`, `AmpArg`, or `MutIter`), emitting rich
    /// `E281` diagnostics directly through `Emitter<'_, CheckLoc>`.
    pub(super) fn place_in(&mut self, n: NodeId, ctx: PlaceCtx) -> Result<TypeId, Visit> {
        let ty = self.place_rec(n, ctx)?;
        self.writes_invariant_field(n)?;
        Ok(ty)
    }

    /// A field an `@invariant` names is written only by the package of its type (`verification.md`, section 6). `n` is the
    /// place written; a field only stepped through on the way to it is not.
    fn writes_invariant_field(&mut self, mut n: NodeId) -> Result<(), Visit> {
        let t = self.tree;
        while matches!(t.kind(n), K::Paren | K::WithMode) {
            n = t.child(n, 0);
        }
        if t.kind(n) != K::Member {
            return Ok(());
        }
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        let (Some(at), Val::Typed(mut ty)) = (t.token(field), self.value(base)?) else {
            return Ok(());
        };
        for _ in 0..self.side.deref_plan(n).map_or(0, |plan| plan.steps.len()) {
            let Some(step) = self.deref_step(ty)? else { break };
            ty = step.target;
        }
        let Type::Nominal { entity, .. } = *self.s.types.get(ty) else {
            return Ok(());
        };
        let Some(Header::Record(h)) = self.s.entities.header(entity) else {
            return Ok(());
        };
        if h.invariants.is_empty() || self.field_visible(entity, CtVisibility::Package) {
            return Ok(());
        }
        let name = self.tokens.get_identifier(at);
        let named = |term: &InvariantTerm| matches!(term, InvariantTerm::Field(f) | InvariantTerm::FieldLen(f) if *f == name);
        if !h.invariants.iter().any(|i| named(&i.lhs) || named(&i.rhs)) {
            return Ok(());
        }
        let field_name = self.s.stores.identifiers().get(name).to_owned();
        let ty_name = self.ty_name(ty);
        Err(self.report(field, Problem::InvariantFieldWrite(field_name, ty_name)))
    }

    /// The place check itself, down to the root.
    fn place_rec(&mut self, n: NodeId, ctx: PlaceCtx) -> Result<TypeId, Visit> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.place_rec(t.child(n, 0), ctx),
            // `$0` is a place where the closure's type says it is changed
            K::PositionalParam if let Some(&super::PosOwner::Block { owner, index }) = self.walk.pos_owners.get(&n)
                && matches!(self.walk.closure_modes.get(&owner).map(|m| m.get(index)), Some(Mode::Inout | Mode::Out)) =>
            {
                match self.value(n)? {
                    Val::Typed(ty) => Ok(ty),
                    _ => Err(Visit::Error),
                }
            }
            K::WithMode
                if self
                    .arg_mode_marker(n)
                    .is_some_and(|(m, _)| matches!(m, super::expr::CallArgMarker::Inout))
                    && self.in_closure_body(n) =>
            {
                self.place_rec(t.child(n, 0), ctx)
            }
            K::Name => {
                let id = self.tokens.get_identifier(t.token(n).expect("a name"));
                if let Some(decl) = t.local(id, n) {
                    return match t.kind(decl) {
                        K::Var => match self.value(n)? {
                            Val::Typed(ty) => Ok(ty),
                            _ => Err(Visit::Error),
                        },
                        K::CaptureItem => {
                            let (mode_node, _, init_node) = t.children3(decl);
                            let mode_txt = (t.kind(mode_node) != K::None)
                                .then(|| t.token(mode_node).map(|tok| self.tokens.get_token_text(tok)))
                                .flatten();
                            let writable = t.kind(init_node) != K::None
                                || matches!(mode_txt.as_deref(), Some("inout" | "&" | "move"));
                            if writable {
                                match self.value(n)? {
                                    Val::Typed(ty) => Ok(ty),
                                    _ => Err(Visit::Error),
                                }
                            } else {
                                let text = self.text(n);
                                return self.problem(
                                    n,
                                    Problem::ClosureModeViolation(format!(
                                        "cannot mutate read-only captured variable `{text}`"
                                    ))
                                    .help(format!("capture `{text}` as `&{text}` / `inout {text}` (to mutate the outer variable) or `move {text}` (to mutate a private copy)")),
                                );
                            }
                        }
                        K::PatBind
                            if matches!(self.expected_param_mode(decl), Mode::Inout | Mode::Out)
                                || t.kind(t.child(decl, 0)) == K::Mode
                                    && t.token(t.child(decl, 0)).is_some_and(|at| {
                                        let id = self.tokens.get_identifier(at);
                                        id == self.s.common.inout || id == self.s.common.amp || id == self.s.common.out
                                    }) =>
                        {
                            match self.value(n)? {
                                Val::Typed(ty) => Ok(ty),
                                _ => Err(Visit::Error),
                            }
                        }
                        K::PatBind => self.not_assignable_pat_bind(n, decl, ctx),
                        K::Const => self.not_assignable_const(n, decl, ctx),
                        K::Param | K::VariadicParam => {
                            let index = self.param_nodes.iter().position(|&p| p == decl);
                            match index.and_then(|i| self.header.params.get(i).map(|p| (i, p))) {
                                Some((i, p)) if matches!(p.mode, Mode::Inout | Mode::Out) => {
                                    self.side.resolve(n, Resolution::Param(i as u16));
                                    Ok(p.ty)
                                }
                                Some((_, p)) => self.not_assignable_param(n, decl, p.mode, ctx),
                                None => {
                                    let mode = self.param_decl_mode(decl);
                                    if matches!(mode, Mode::Inout | Mode::Out) {
                                        match self.value(n)? {
                                            Val::Typed(ty) => Ok(ty),
                                            _ => Err(Visit::Error),
                                        }
                                    } else {
                                        self.not_assignable_param(n, decl, mode, ctx)
                                    }
                                }
                            }
                        }
                        _ => self.problem(n, Problem::NotAssignable(self.text(n))),
                    };
                }
                let s = self.s;
                match self.lookup_module(id) {
                    Lookup::Found(ids) if ids.len() == 1 && s.entities.get(ids[0]).kind == EntityKind::Variable => {
                        if let Some(ty) = self.current_context(n, ids[0]) {
                            return Ok(ty);
                        }
                        match self.header(ids[0])? {
                            Header::Variable(vh) => {
                                let ty = vh.ty;
                                self.side.resolve(n, Resolution::Entity(ids[0]));
                                self.side.set(n, NodeState::Done, Some(ty));
                                Ok(ty)
                            }
                            _ => self.unchecked_val(n, "a global whose type its value gives"),
                        }
                    }
                    Lookup::Found(ids) if !ids.is_empty() => self.not_assignable_module_item(n, Some(ids[0]), ctx),
                    Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
                    _ => self.not_assignable_module_item(n, None, ctx),
                }
            }
            // `inout #insert(a)`: whether `a` can be written is asked of the caller, once the quote is checked
            K::Insert
                if let Some(splices) = self.quote_splices
                    && let Ok(at) = splices.binary_search_by_key(&n, |&(k, _)| k)
                    && let SpliceValue::CallerNode { node, ty } = splices[at].1 =>
            {
                self.walk.written_inserts.push(node);
                self.side.set(n, NodeState::Done, Some(ty));
                Ok(ty)
            }
            // `&x.#insert(m.ident())`: the spliced name is read as it is elsewhere, and the base must be writable
            K::Member if t.kind(t.child(n, 1)) == K::Insert => {
                self.place_rec(t.child(n, 0), ctx)?;
                match self.value(n)? {
                    Val::Typed(ty) => Ok(ty),
                    _ => Err(Visit::Error),
                }
            }
            K::Member => {
                // `args.x` where `args` is a `K::ParamSplice` pack and `x` is an `inout`/`out` parameter in that pack
                let base_node = t.child(n, 0);
                let field = t.child(n, 1);
                if t.kind(base_node) == K::Name
                    && let Some(bat) = t.token(base_node)
                    && let Some(decl) = t.local(self.tokens.get_identifier(bat), base_node)
                    && t.kind(decl) == K::ParamSplice
                    && let Some(pack) = self.header.packs.iter().find(|pk| pk.decl == decl)
                    && let Some(fat) = t.token(field)
                {
                    let fname = self.tokens.get_identifier(fat);
                    let start = pack.start as usize;
                    let end = (start + pack.len as usize).min(self.header.params.len());
                    if let Some(p) = self.header.params[start..end].iter().find(|p| p.name == fname) {
                        if matches!(p.mode, Mode::Inout | Mode::Out) {
                            return Ok(p.ty);
                        }
                        let base_name = self.text(base_node);
                        let field_name = self.text(field);
                        let nat = self.tokens_at(n);
                        let what = format!("{base_name}.{field_name}");
                        let mut diag = NotAssignable::diag(&what);
                        diag.help = None;
                        return self.emit_error(nat, |e| {
                            let b = attach_place_ctx(e.error(n.into(), diag), ctx);
                            let b = if t.span(decl).is_valid() {
                                b.note_at_loc(
                                    decl.into(),
                                    diag_msg!(
                                        "parameter " code(&field_name) " in pack " code(&base_name) " is read-only here"
                                    ),
                                )
                            } else {
                                b.found_at_loc(
                                    n.into(),
                                    diag_msg!(
                                        "parameter " code(&field_name) " in " code(&base_name) " is read-only"
                                    ),
                                )
                            };
                            b.help(diag_msg!(
                                "mark " code(&field_name) " as " code("inout") " in " code(&base_name) " to mutate it"
                            ))
                            .emit()
                        });
                    }
                }
                // Own fields write directly into `base_node`'s place; otherwise step through `DerefMut` / `UnsafeDerefMut`.
                let mut own_private: Option<(TypeId, CtVisibility)> = None;
                let base_val = self.value(base_node)?;
                if let Val::Typed(ty) = base_val {
                    let own = t
                        .token(field)
                        .map(|at| self.field_lookup(ty, self.tokens.get_identifier(at)))
                        .transpose()?;
                    let direct_tuple = self.tuple_field(ty, field).is_some();
                    if matches!(own, Some(FieldLookup::Found(_))) || direct_tuple {
                        let base = self.place_rec(base_node, ctx)?;
                        if let Some(r) = self.tuple_field(base, field) {
                            return r;
                        }
                        let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                        return match self.field_lookup(base, name)? {
                            FieldLookup::Found(fty) => Ok(fty),
                            FieldLookup::Private { vis } => self.problem(field, self.private_field_problem(base, name, vis)),
                            FieldLookup::Missing => {
                                let p = self.no_field_problem(base, name);
                                self.problem(field, p)
                            }
                        };
                    }
                    if let Some(FieldLookup::Private { vis }) = own {
                        own_private = Some((ty, vis));
                    }
                    if self.deref_step(ty)?.is_some() {
                        let mut cur_ty = ty;
                        let mut deref_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
                        for i in 0..super::DEREF_STEPS {
                            let Some(step) = self.deref_step(cur_ty)? else { break };
                            if !step.can_mut {
                                let tname = self.ty_name(cur_ty);
                                let help = format!("`{tname}` only supports read-only `Deref`, not `.inout` mutable deref");
                                return self.problem(n, Problem::NotAssignable(self.text(n)).help(help));
                            }
                            if step.is_unsafe && !self.in_unsafe(n) {
                                let help = "mutating through an `@unsafe` `Deref` type accesses memory the compiler can't check";
                                return self.needs_unsafe(n, "mutating through a pointer", help);
                            }
                            if i == 0 && step.mut_requires_inout_self {
                                self.place_rec(base_node, ctx)?;
                            }
                            deref_steps.push(step.action(super::side::DerefUseMode::Mut));
                            cur_ty = step.target;
                            if let Some(r) = self.tuple_field(cur_ty, field) {
                                let fty = r?;
                                self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                                return Ok(fty);
                            }
                            if cur_ty == self.s.types.deferred() || matches!(self.s.types.get(cur_ty), Type::Param { .. }) {
                                self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                                return Ok(self.s.types.deferred());
                            }
                            let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                            match self.field_lookup(cur_ty, name)? {
                                FieldLookup::Found(fty) => {
                                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                                    return Ok(fty);
                                }
                                FieldLookup::Private { vis } => {
                                    if own_private.is_none() {
                                        own_private = Some((cur_ty, vis));
                                    }
                                }
                                FieldLookup::Missing => {}
                            }
                        }
                        if let Some((pty, vis)) = own_private {
                            let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                            return self.problem(field, self.private_field_problem(pty, name, vis));
                        }
                        let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                        let p = self.no_field_problem(cur_ty, name);
                        return self.problem(field, p);
                    }
                }
                let base = self.place_rec(base_node, ctx)?;
                if let Some(r) = self.tuple_field(base, field) {
                    return r;
                }
                // a member of what a generic body doesn't know yet is the instance's (as in `member_read`):
                // `v := Self.new()` is `Deferred` until an instance fixes `Self`, and `v.len = n` is checked then
                if base == self.s.types.deferred() || matches!(self.s.types.get(base), Type::Param { .. }) {
                    return Ok(self.s.types.deferred());
                }
                let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                match self.field_lookup(base, name)? {
                    FieldLookup::Found(ty) => Ok(ty),
                    FieldLookup::Private { vis } => {
                        self.problem(field, self.private_field_problem(base, name, vis))
                    }
                    FieldLookup::Missing => {
                        if let Some((pty, vis)) = own_private {
                            return self.problem(field, self.private_field_problem(pty, name, vis));
                        }
                        let p = self.no_field_problem(base, name);
                        self.problem(field, p)
                    }
                }
            }
            // `a[i] = v` writes the array/container's element; auto-deref indexing (`b[i] = v`) checks `DerefMut` step 0.
            K::Index => {
                let base = t.child(n, 0);
                if let Val::Typed(ty) = self.value(base)? {
                    if let Some(plan) = self.side.deref_plan(n).cloned()
                        && !plan.steps.is_empty()
                    {
                        if let Some(step0) = self.deref_step(ty)?
                            && step0.mut_requires_inout_self
                        {
                            self.place_rec(base, ctx)?;
                        }
                    } else {
                        self.place_rec(base, ctx)?;
                    }
                }
                match self.side.state(n) {
                    NodeState::Done => Ok(self.side.ty(n).expect("a done node's type")),
                    NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                    _ => Err(Visit::Error),
                }
            }
            // `&s.writer()`: a call whose result is an `inout` projection is a place
            K::Call => {
                if matches!(self.side.state(n), NodeState::Deferred | NodeState::Unvisited) {
                    return Err(Visit::Blocked);
                }
                let res = match self.side.res(n) {
                    Resolution::None => self.side.res(t.child(n, 0)),
                    r => r,
                };
                let inout = match res {
                    Resolution::Entity(f) => match self.header(f)? {
                        Header::Function(h) if h.result_mode == Mode::Inout => {
                            if h.params.first().is_some_and(|p| p.mode == Mode::Inout) {
                                let callee = t.child(n, 0);
                                let recv_node = if t.kind(callee) == K::Member {
                                    Some(t.child(callee, 0))
                                } else {
                                    t.nodes(n).nth(1)
                                };
                                if let Some(rn) = recv_node {
                                    self.place_rec(rn, ctx)?;
                                }
                            }
                            true
                        }
                        Header::Function(h) if h.result_mode_binder.is_some() => {
                            let self_has_mb = h.params.first().is_some_and(|p| p.mode_binder.is_some());
                            let callee = t.child(n, 0);
                            let recv_node = if t.kind(callee) == K::Member {
                                Some(t.child(callee, 0))
                            } else {
                                t.nodes(n).nth(1)
                            };
                            let mut ok = true;
                            if let Some(ext) = self.s.entities.get(f).owner
                                && let Some(rn) = recv_node
                                && let Ok(Val::Typed(rty)) = self.value(rn)
                                && let Header::Extension { target, binders, .. } = self.header(ext)?
                            {
                                let (target, nb) = (*target, binders.len());
                                let mut binds: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, nb);
                                if crate::types::subst::unify(self.s, target, rty, ext, &mut binds)
                                    && let Some(ext_args) =
                                        binds.into_iter().collect::<Option<SmallVec<[CtValue; 2]>>>()
                                {
                                    let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                                    ok = match crate::types::traits::witness_mode_where_holds(
                                        &mut folder,
                                        f,
                                        rty,
                                        ext,
                                        &ext_args,
                                        1,
                                    ) {
                                        Ok(b) => b,
                                        Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                        Err(_) => false,
                                    };
                                }
                            }
                            if ok {
                                if self_has_mb
                                    && let Some(rn) = recv_node
                                {
                                    self.place_rec(rn, ctx)?;
                                }
                                self.side.set_call_mode(
                                    n,
                                    (crate::types::header::MODE_BINDERS, super::side::ModeSource::Const(1)),
                                );
                            }
                            ok
                        }
                        Header::Function(_) => {
                            // If a method call (`a.index(r, c).bump()`) initially resolved to a read-only overload
                            // before its enclosing call demanded a mutable place, try upgrading to a sibling `-> inout` overload.
                            let callee = t.child(n, 0);
                            if t.kind(callee) == K::Member
                                && let Some(mtok) = t.token(t.child(callee, 1))
                                && let recv_node = t.child(callee, 0)
                                && let Ok(Val::Typed(rty)) = self.value(recv_node)
                            {
                                let mname = self.tokens.get_identifier(mtok);
                                let ms = self.methods(rty, mname)?;
                                let mut mut_ms: SmallVec<[super::Method; 4]> = SmallVec::new();
                                for m in ms {
                                    if m.f != f
                                        && let Header::Function(mh) = self.header(m.f)?
                                        && mh.result_mode == Mode::Inout
                                    {
                                        mut_ms.push(m);
                                    }
                                }
                                if !mut_ms.is_empty() {
                                    let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
                                    vals.push((recv_node, Val::Typed(rty)));
                                    let mut args_ok = true;
                                    for a in t.nodes(n).skip(1) {
                                        match self.arg_value(a) {
                                            Ok(v) => vals.push((a, v)),
                                            Err(_) => {
                                                args_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if args_ok && self.any_method_fits_vals(n, &mut_ms, &vals)? {
                                        self.place_rec(recv_node, ctx)?;
                                        let _ = self.resolve_methods(n, super::CalleeDesc::Method(mname), &mut_ms, &vals)?;
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                };
                match (inout, self.side.state(n)) {
                    (true, NodeState::Done) => Ok(self.side.ty(n).expect("a done node's type")),
                    (true, _) => Err(Visit::Error),
                    (false, _) => {
                        if let PlaceCtx::AmpArg { expr, mode, param_loc } = ctx {
                            return self.not_assignable_amp_temp(expr, n, mode, param_loc);
                        }
                        let what = self.short_expr_text(n).unwrap_or_else(|| "this call's result".into());
                        let nat = self.tokens_at(n);
                        let mut diag = NotAssignable::diag(&what);
                        diag.help = None;
                        self.emit_error(nat, |e| {
                            attach_place_ctx(e.error(n.into(), diag), ctx)
                                .found_at_loc(n.into(), "call returns a temporary value, not a mutable place")
                                .help(diag_msg!(
                                    "only calls returning " code("-> inout T") " can be assigned to; bind the result to a local variable first"
                                ))
                                .emit()
                        })
                    }
                }
            }
            K::Postfix => {
                let op = t.token(n).map(|at| self.tokens.get_identifier(at));
                if op == Some(self.s.common.dot_star) {
                    let operand = t.nodes(n).next().expect("an operand");
                    let op_ty = match self.value(operand)? {
                        Val::Typed(ty) => ty,
                        v @ Val::DeferredCall(_) => self.settle(operand, v)?,
                        _ => return Err(Visit::Error),
                    };
                    if let Some(step) = self.deref_step(op_ty)? {
                        if !step.can_mut {
                            let tname = self.ty_name(op_ty);
                            let help = format!("`{tname}` only supports read-only `Deref`, not `.inout` mutable deref");
                            return self.problem(n, Problem::NotAssignable(self.text(n)).help(help));
                        }
                        if step.is_unsafe && !self.in_unsafe(n) {
                            let help = "mutating through an `@unsafe` `Deref` type accesses memory the compiler can't check";
                            return self.needs_unsafe(n, "mutating through a pointer", help);
                        }
                        if step.mut_requires_inout_self {
                            self.place_rec(operand, ctx)?;
                        }
                        self.side.set_deref_plan(
                            n,
                            super::side::DerefPlan {
                                steps: smallvec::smallvec![step.action(super::side::DerefUseMode::Mut)],
                            },
                        );
                    }
                }
                match self.side.state(n) {
                    NodeState::Done => Ok(self.side.ty(n).expect("a done node's type")),
                    NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                    _ => Err(Visit::Error),
                }
            }
            _ => {
                if let PlaceCtx::AmpArg { expr, mode, param_loc } = ctx {
                    return self.not_assignable_amp_temp(expr, n, mode, param_loc);
                }
                let what = self.short_expr_text(n).unwrap_or_else(|| "this".into());
                let nat = self.tokens_at(n);
                let mut diag = NotAssignable::diag(&what);
                diag.help = None;
                self.emit_error(nat, |e| {
                    attach_place_ctx(e.error(n.into(), diag), ctx)
                        .found_at_loc(n.into(), "temporary value cannot be assigned to")
                        .help(diag_msg!(
                            "assign to a local variable, a global, an " code("inout") "/" code("out") " parameter, or a field/element of one"
                        ))
                        .emit()
                })
            }
        }
    }

    // --- Rich E281 (NotAssignable) diagnostics (emitted directly via Emitter<CheckLoc>) ---

    /// Rich `E281` for `&rvalue` / `&call()` passed to an `inout` or `out` parameter.
    fn not_assignable_amp_temp(
        &mut self,
        expr: NodeId,
        inner: NodeId,
        mode: Mode,
        param_loc: Option<CheckLoc>,
    ) -> Result<TypeId, Visit> {
        let mode_name = if mode == Mode::Out { "out" } else { "inout" };
        let sample = self.short_expr_text(inner).unwrap_or_else(|| "value".into());
        let eat = self.tokens_at(expr);
        let mut diag = NotAssignable::diag(&sample);
        diag.help = None;
        self.emit_error(eat, |e| {
            let mut b = e
                .error(expr.into(), diag)
                .found_at_loc(
                    expr.into(),
                    format!("cannot bind temporary with `&` for `{mode_name}` parameter"),
                )
                .note("temporary binding (`&value`) is only allowed for `in` parameters, not `inout` or `out`")
                .help(format!(
                    "bind `{sample}` to a local variable first (e.g. `tmp := {sample}`) and pass `&tmp`"
                ));
            if let Some(loc) = param_loc {
                b = b.expected_at_loc(
                    loc,
                    format!("parameter requires a mutable place because it is `{mode_name}`"),
                );
            }
            b.emit()
        })
    }

    /// Finds the innermost pattern root (`for`, `match`, or `is`) whose subtree contains `decl`.
    pub(super) fn pattern_subject_of(&self, decl: NodeId) -> Option<(NodeId, NodeId, SubjectKind)> {
        let mut best: Option<(NodeId, NodeId, SubjectKind)> = None;
        for (&root, &(subject, kind)) in &self.walk.subjects {
            if decl.index() <= root.index() && decl.index() >= first(self.tree, root).index() {
                if best.is_none_or(|(b, _, _)| root.index() < b.index()) {
                    best = Some((root, subject, kind));
                }
            }
        }
        best
    }

    /// True if `subject` is a range expression (`a..b`, `a..=b`) or has type `Range` / `RangeInclusive`.
    fn is_range_iterable(&self, mut subject: NodeId) -> bool {
        let t = self.tree;
        while t.kind(subject) == K::Paren {
            subject = t.child(subject, 0);
        }
        if let Some(ty) = self.side.ty(subject)
            && let Type::Nominal { entity, .. } = self.s.types.get(ty)
            && (Some(*entity) == self.s.well_known.range || Some(*entity) == self.s.well_known.range_inclusive)
        {
            return true;
        }
        if t.kind(subject) == K::Binary
            && let Some(op_tok) = t.token(subject)
        {
            let op = self.tokens.get_token_text(op_tok);
            if op == ".." || op == "..=" {
                return true;
            }
        }
        false
    }

    /// The mode the function type a closure literal is written for gives the parameter `decl`, or the one it binds.
    pub(super) fn expected_param_mode(&self, decl: NodeId) -> Mode {
        let t = self.tree;
        let is = |p: NodeId| p == decl || t.nodes(p).any(|c| c == decl);
        self.walk
            .closure_modes
            .iter()
            // (a `{ $0 .. }` block has no list of parameters: its own are found by their position)
            .filter(|&(&closure, _)| matches!(t.kind(closure), K::Closure | K::Fn))
            .find_map(|(&closure, modes)| Some(modes.get(t.nodes(t.child(closure, 1)).position(is)?)))
            .unwrap_or_default()
    }

    /// Mode written on a `K::Param` or `K::VariadicParam` CST node (used for nested `fn(...)` literals).
    fn param_decl_mode(&self, decl: NodeId) -> Mode {
        let t = self.tree;
        let is_variadic = t.kind(decl) == K::VariadicParam;
        let (mode_node, ty_node) = if is_variadic {
            (t.child(decl, 1), t.child(decl, 4))
        } else {
            (t.child(decl, 1), t.child(decl, 3))
        };
        let tok = if t.kind(ty_node) == K::WithMode {
            t.token(ty_node)
        } else if t.kind(mode_node) == K::Mode {
            t.token(mode_node)
        } else {
            None
        };
        let Some(tok) = tok else { return self.expected_param_mode(decl) };
        let id = self.tokens.get_identifier(tok);
        let c = &self.s.common;
        if id == c.inout || id == c.amp {
            Mode::Inout
        } else if id == c.out {
            Mode::Out
        } else if id == c.in_ {
            Mode::In
        } else if id == c.move_ {
            Mode::Move
        } else {
            Mode::Default
        }
    }

    /// Extracts `(explicit_in_tok, name_tok)` for a `K::Param` or `K::VariadicParam`.
    fn param_decl_tokens(&self, decl: NodeId, mode: Mode) -> (Option<TokenIndex>, TokenIndex) {
        let t = self.tree;
        let is_variadic = t.kind(decl) == K::VariadicParam;
        let (mode_node, name_node, ty_node) = if is_variadic {
            (t.child(decl, 1), t.child(decl, 3), t.child(decl, 4))
        } else {
            (t.child(decl, 1), t.child(decl, 2), t.child(decl, 3))
        };
        let name_tok = t.token(name_node).unwrap_or_else(|| t.span(name_node).start_index());
        let explicit_in_tok = if mode == Mode::In {
            if t.kind(ty_node) == K::WithMode {
                t.token(ty_node)
            } else if t.kind(mode_node) == K::Mode {
                t.token(mode_node)
            } else {
                None
            }
        } else {
            None
        };
        (explicit_in_tok, name_tok)
    }

    /// If `expr` is a direct read-only parameter (`in` or default mode), returns its `(name, decl, mode)`.
    fn readonly_param_of(&self, mut expr: NodeId) -> Option<(String, NodeId, Mode)> {
        let t = self.tree;
        while t.kind(expr) == K::Paren {
            expr = t.child(expr, 0);
        }
        if t.kind(expr) != K::Name {
            return None;
        }
        let id = self.tokens.get_identifier(t.token(expr)?);
        let decl = t.local(id, expr)?;
        if !matches!(t.kind(decl), K::Param | K::VariadicParam) {
            return None;
        }
        let mode = self
            .param_nodes
            .iter()
            .position(|&p| p == decl)
            .and_then(|i| self.header.params.get(i).map(|p| p.mode))
            .unwrap_or_else(|| self.param_decl_mode(decl));
        matches!(mode, Mode::Default | Mode::In).then(|| (self.text(expr), decl, mode))
    }

    /// Rich `E281` for assigning to a read-only pattern binding (`for`, `match`, or `is`).
    fn not_assignable_pat_bind(&mut self, n: NodeId, decl: NodeId, ctx: PlaceCtx) -> Result<TypeId, Visit> {
        let t = self.tree;
        let name = self.text(n);
        let local_copy = if name == "v" { "tmp" } else { "v" };
        let nat = self.tokens_at(n);
        let (mode_node, name_node) = (t.child(decl, 0), t.child(decl, 1));
        let name_tok = t.token(name_node).unwrap_or_else(|| t.span(name_node).start_index());
        let mode_tok = (t.kind(mode_node) == K::Mode).then(|| t.token(mode_node)).flatten();
        let mode_word = mode_tok.map(|tok| self.tokens.get_token_text(tok).into_owned());
        let mut diag = NotAssignable::diag(&name);
        diag.help = None;

        match self.pattern_subject_of(decl) {
            Some((root, subject, SubjectKind::Loop)) if root == decl => {
                if self.is_range_iterable(subject) {
                    return self.emit_error(nat, |e| {
                        attach_place_ctx(e.error(n.into(), diag), ctx)
                            .note_at_loc(
                                decl.into(),
                                diag_msg!(code(&name) " iterates over a range and is bound read-only here"),
                            )
                            .help(diag_msg!(
                                "range loop variables cannot be mutated in place; copy "
                                code(&name)
                                " into a local variable (e.g. "
                                code(format!("{local_copy} := {name}"))
                                ") to modify it"
                            ))
                            .emit()
                    });
                }

                let iter_sample = self.short_expr_text(subject).unwrap_or_else(|| "xs".into());
                let decl_note = match mode_word.as_deref() {
                    Some("in") => diag_msg!(
                        code(&name) " is explicitly bound " code("in") " (read-only) in this " code("for") " loop"
                    ),
                    Some("move") => diag_msg!(
                        code(&name) " is bound by " code("move") " (read-only) in this " code("for") " loop"
                    ),
                    _ => diag_msg!(
                        code(&name) " is bound read-only by this " code("for") " loop"
                    ),
                };

                if let Some((pname, pdecl, pmode)) = self.readonly_param_of(subject) {
                    let pnote = if pmode == Mode::In {
                        diag_msg!(code(&pname) " is declared " code("in") " (read-only) here")
                    } else {
                        diag_msg!(code(&pname) " is a read-only parameter here")
                    };
                    return self.emit_error(nat, |e| {
                        attach_place_ctx(e.error(n.into(), diag), ctx)
                            .note_at_loc(pdecl.into(), pnote)
                            .note_at_loc(decl.into(), decl_note)
                            .help(diag_msg!(
                                "make " code(&pname) " an " code("inout")
                                " parameter and borrow elements mutably with "
                                code(format!("for &{name} in {iter_sample}"))
                                " (or " code(format!("for inout {name} in {iter_sample}")) ")"
                            ))
                            .emit()
                    });
                }

                let fixes = match (mode_tok, mode_word.as_deref()) {
                    (None, _) => vec![
                        crate::report::replace(
                            self.tokens,
                            name_tok,
                            &format!("&{name}"),
                            format!("borrow `{name}` mutably with `&`"),
                        )
                        .with_confidence(Confidence::High)
                        .with_applicability(Applicability::MaybeIncorrect),
                        crate::report::replace(
                            self.tokens,
                            name_tok,
                            &format!("inout {name}"),
                            format!("borrow `{name}` mutably with `inout`"),
                        )
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MaybeIncorrect),
                    ],
                    (Some(mt), Some("in")) => vec![
                        crate::report::replace_span(
                            self.tokens,
                            mt,
                            name_tok,
                            &format!("&{name}"),
                            format!("borrow `{name}` mutably with `&`"),
                        )
                        .with_confidence(Confidence::High)
                        .with_applicability(Applicability::MaybeIncorrect),
                        crate::report::replace(
                            self.tokens,
                            mt,
                            "inout",
                            format!("borrow `{name}` mutably with `inout`"),
                        )
                        .with_confidence(Confidence::Medium)
                        .with_applicability(Applicability::MaybeIncorrect),
                    ],
                    _ => Vec::new(),
                };
                self.emit_error(nat, |e| {
                    attach_place_ctx(e.error(n.into(), diag), ctx)
                        .note_at_loc(decl.into(), decl_note)
                        .fixes(fixes)
                        .help(diag_msg!(
                            "borrow each element mutably with "
                            code(format!("for &{name} in {iter_sample}"))
                            " (or " code(format!("for inout {name} in {iter_sample}")) ")"
                        ))
                        .emit()
                })
            }
            Some((_, _, SubjectKind::Loop)) => self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .note_at_loc(
                        decl.into(),
                        diag_msg!(code(&name) " is bound read-only inside this " code("for") " pattern"),
                    )
                    .help(diag_msg!(
                        "destructured loop bindings are read-only; borrow the element with "
                        code("for &item in ...")
                        " or copy " code(&name) " into a mutable local variable (e.g. "
                        code(format!("{local_copy} := {name}")) ")"
                    ))
                    .emit()
            }),
            Some((_, _, SubjectKind::Match)) => self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .note_at_loc(
                        decl.into(),
                        diag_msg!(code(&name) " is bound read-only by this " code("match") " pattern"),
                    )
                    .help(diag_msg!(
                        "pattern bindings are read-only; copy " code(&name)
                        " into a mutable local variable (e.g. " code(format!("{local_copy} := {name}")) ") to modify it"
                    ))
                    .emit()
            }),
            Some((_, _, SubjectKind::Is)) => self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .note_at_loc(
                        decl.into(),
                        diag_msg!(code(&name) " is bound read-only by this " code("is") " pattern"),
                    )
                    .help(diag_msg!(
                        "pattern bindings are read-only; copy " code(&name)
                        " into a mutable local variable (e.g. " code(format!("{local_copy} := {name}")) ") to modify it"
                    ))
                    .emit()
            }),
            Some((_, _, SubjectKind::Failure)) | None => self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .note_at_loc(decl.into(), diag_msg!(code(&name) " is bound read-only here"))
                    .help(diag_msg!(
                        "copy " code(&name) " into a mutable local variable (e.g. "
                        code(format!("{local_copy} := {name}")) ") to modify it"
                    ))
                    .emit()
            }),
        }
    }

    /// Rich `E281` for assigning to a local `K::Const` (`X :: 10`).
    fn not_assignable_const(&mut self, n: NodeId, decl: NodeId, ctx: PlaceCtx) -> Result<TypeId, Visit> {
        let t = self.tree;
        let name = self.text(n);
        let nat = self.tokens_at(n);
        let dspan = t.span(decl);
        let mut diag = NotAssignable::diag(&name);
        diag.help = None;
        let fix = if dspan.is_valid() {
            let name_end = t.span(t.child(decl, 1)).end_index().index();
            let search_end = (name_end + 4).min(dspan.end_index().index() + 1).min(self.tokens.size());
            (name_end + 1..search_end).find_map(|idx| {
                let tok = TokenIndex::new(idx as i32);
                (self.tokens.get_kind(tok) == Tok::ColonColon).then(|| {
                    crate::report::replace(
                        self.tokens,
                        tok,
                        ":=",
                        format!("declare `{name}` as a mutable variable with `:=`"),
                    )
                    .with_confidence(Confidence::Medium)
                    .with_applicability(Applicability::MaybeIncorrect)
                })
            })
        } else {
            None
        };
        self.emit_error(nat, |e| {
            let mut b = attach_place_ctx(e.error(n.into(), diag), ctx);
            if dspan.is_valid() {
                b = b.note_at_loc(
                    decl.into(),
                    diag_msg!(code(&name) " is declared as a constant (" code("::") ") here"),
                );
            } else {
                b = b.found_at_loc(n.into(), "cannot reassign compile-time constant");
            }
            if let Some(fix) = fix {
                b = b.fix(fix);
            }
            b.help(diag_msg!(
                "constants declared with " code("::") " are immutable; declare "
                code(&name) " with " code(":=") " to make it mutable"
            ))
            .emit()
        })
    }

    /// Rich `E281` for assigning to or mutably borrowing a read-only (`in`, default, or `move`) parameter.
    fn not_assignable_param(
        &mut self,
        n: NodeId,
        decl: NodeId,
        mode: Mode,
        ctx: PlaceCtx,
    ) -> Result<TypeId, Visit> {
        let text = self.text(n);
        let local_copy = if text == "v" { "tmp" } else { "v" };
        let nat = self.tokens_at(n);
        let (explicit_in_tok, name_tok) = self.param_decl_tokens(decl, mode);
        let mut diag = NotAssignable::diag(&text);
        diag.help = None;

        if mode == Mode::Move {
            return self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .note_at_loc(decl.into(), diag_msg!(code(&text) " is declared " code("move") " here"))
                    .help(diag_msg!(
                        "mark " code(&text) " as " code("inout")
                        " to mutate it in place, or move it into a mutable local variable (e.g. "
                        code(format!("{local_copy} := move {text}")) ")"
                    ))
                    .emit()
            });
        }

        let (note_loc, note_msg, fix) = if let Some(mode_tok) = explicit_in_tok {
            let fix = crate::report::replace(
                self.tokens,
                mode_tok,
                "inout",
                format!("change `{text}` from `in` to `inout`"),
            )
            .with_confidence(Confidence::Medium)
            .with_applicability(Applicability::MaybeIncorrect);
            (
                CheckLoc::Token(mode_tok),
                format!("`{text}` is declared `in` (read-only) here"),
                fix,
            )
        } else {
            let fix = crate::report::insert_before(
                self.tokens,
                name_tok,
                "inout ",
                format!("make `{text}` an `inout` parameter"),
            )
            .with_confidence(Confidence::Medium)
            .with_applicability(Applicability::MaybeIncorrect);
            (
                CheckLoc::Node(decl),
                format!("`{text}` is a parameter with no mode: the function reads it"),
                fix,
            )
        };
        self.emit_error(nat, |e| {
            attach_place_ctx(e.error(n.into(), diag), ctx)
                .note_at_loc(note_loc, note_msg)
                .fix(fix)
                .help(diag_msg!(
                    "mark " code(&text) " as " code("inout")
                    " to mutate it, or copy it into a mutable local variable (e.g. "
                    code(format!("{local_copy} := {text}")) ")"
                ))
                .emit()
        })
    }

    /// Rich `E281` for assigning to a non-variable module item (constant, function, type, etc.).
    fn not_assignable_module_item(
        &mut self,
        n: NodeId,
        entity: Option<EntityId>,
        ctx: PlaceCtx,
    ) -> Result<TypeId, Visit> {
        let name = self.text(n);
        let nat = self.tokens_at(n);
        let Some(id) = entity else {
            return self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), NotAssignable::diag(&name)), ctx).emit()
            });
        };
        let ent = self.s.entities.get(id);
        let kind = ent.kind;
        let ent_file = ent.file;
        let same_file = ent_file == self.walk.file;
        let ent_node = ent.node;
        let decl_loc = if same_file {
            self.tree.span(ent_node).is_valid().then_some(CheckLoc::Node(ent_node))
        } else {
            self.s.sources.tree(ent_file).span(ent_node).is_valid().then_some(CheckLoc::InFile {
                file: ent_file,
                node: ent_node,
            })
        };
        let mut diag = NotAssignable::diag(&name);
        diag.help = None;
        match kind {
            EntityKind::Constant => {
                let fix = same_file
                    .then(|| self.tree.span(ent_node))
                    .filter(|s| s.is_valid())
                    .and_then(|dspan| {
                        let name_end = self.tree.span(self.tree.child(ent_node, 1)).end_index().index();
                        let search_end = (name_end + 4).min(dspan.end_index().index() + 1).min(self.tokens.size());
                        (name_end + 1..search_end).find_map(|idx| {
                            let tok = TokenIndex::new(idx as i32);
                            (self.tokens.get_kind(tok) == Tok::ColonColon).then(|| {
                                crate::report::replace(
                                    self.tokens,
                                    tok,
                                    ":=",
                                    format!("declare `{name}` as a mutable global with `:=`"),
                                )
                                .with_confidence(Confidence::Low)
                                .with_applicability(Applicability::MaybeIncorrect)
                            })
                        })
                    });
                self.emit_error(nat, |e| {
                    let mut b = attach_place_ctx(e.error(n.into(), diag), ctx);
                    if let Some(loc) = decl_loc {
                        b = b.note_at_loc(
                            loc,
                            diag_msg!(code(&name) " is declared as a constant (" code("::") ") here"),
                        );
                    } else {
                        b = b
                            .found_at_loc(n.into(), "cannot reassign compile-time constant")
                            .note(diag_msg!(code(&name) " is a module-level constant (" code("::") ")"));
                    }
                    if let Some(fix) = fix {
                        b = b.fix(fix);
                    }
                    b.help(diag_msg!(
                        "constants declared with " code("::") " cannot be reassigned; use "
                        code(":=") " to declare " code(&name) " as a mutable global variable"
                    ))
                    .emit()
                })
            }
            EntityKind::Function(_) => self.emit_error(nat, |e| {
                let mut b = attach_place_ctx(e.error(n.into(), diag), ctx);
                if let Some(loc) = decl_loc {
                    b = b.note_at_loc(loc, diag_msg!("function " code(&name) " is declared here"));
                } else {
                    b = b.found_at_loc(n.into(), "cannot assign to a function");
                }
                b.help(diag_msg!(code(&name) " is a function, not a mutable variable")).emit()
            }),
            _ => self.emit_error(nat, |e| {
                attach_place_ctx(e.error(n.into(), diag), ctx)
                    .found_at_loc(n.into(), "not a mutable variable")
                    .help(diag_msg!(code(&name) " is not a mutable variable"))
                    .emit()
            }),
        }
    }

    /// `a = b`: `b` has the type of the place `a`; `_ = b` discards `b`'s value.
    pub(super) fn assign(&mut self, n: NodeId) -> Visit {
        let (lhs, rhs) = (self.tree.child(n, 0), self.tree.child(n, 1));
        if self.tree.kind(lhs) == K::Name
            && self.tree.token(lhs).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.wildcard)
        {
            let v = match self.value(rhs) {
                Ok(v) => v,
                Err(v) => return v,
            };
            return match self.settle(rhs, v) {
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            };
        }
        let v = match self.value(rhs) {
            Ok(v) => v,
            Err(v) => return v,
        };
        match self.dynamic_member_assign(n, lhs, rhs, v) {
            Ok(Some(done)) => return done,
            Ok(None) => {}
            Err(err) => return err,
        }
        let ty = match self.place(lhs) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        match self.fit(rhs, v, ty) {
            Ok(()) => {
                if let Err(v) = self.check_not_pinned_move(rhs, ty) {
                    return v;
                }
                Visit::Done(self.unit())
            }
            Err(v) => v,
        }
    }
}
