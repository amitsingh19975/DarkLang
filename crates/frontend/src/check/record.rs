//! Records, fields, struct literals, enum variants, places, and assignment.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::{NodeState, Resolution};
use super::{Checker, Problem, Val, Visit};
use crate::comptime::fold::Problem as FoldProblem;
use crate::comptime::value::{CtValue, CtVisibility};
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, offered_fast, suggest};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, Mode, RecordHeader};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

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
            .find(|&t| self.tokens.get_kind(t) == Tok::Identifier)?;
        Some(self.tokens.get_identifier(at))
    }

    /// `Shape.circle(r)`, `.circle(r)` given a `Shape`: the variant `name` of the enum `ty` with a payload, the call's
    /// arguments fitting it (a generic enum's with its arguments given: `Opt(i32)`).
    pub(super) fn payload_call(&mut self, call: NodeId, ty: TypeId, name_node: NodeId, name: IdentifierId) -> Result<(), Visit> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else {
            let expected = self.ty_name(ty);
            let found = format!(".{}(...)", self.s.stores.identifiers().get(name));
            return self.problem(call, Problem::Mismatch { expected, found });
        };
        let (entity, args): (EntityId, &'a [CtValue]) = (*entity, args);
        let Header::Enum(h) = self.header(entity)? else {
            let expected = self.ty_name(ty);
            return self.problem(call, Problem::Mismatch { expected, found: "a variant".into() });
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

    /// `a.b`: a variant of an enum the base names (`Color.red`), a declaration of a module it names, or a field of
    /// the value it is.
    pub(super) fn member_read(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = t.children2(n);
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
            let ty = match self.auto_deref(n, ty) {
                Ok(t) => t,
                Err(v) => return v,
            };
            if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Param { .. }) {
                return Visit::Done(self.s.types.deferred());
            }
            return match self.tuple_field(ty, field) {
                Some(Ok(t)) => Visit::Done(t),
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
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match self.lookup_module(base_id, false) {
                    Lookup::Found(ids) if ids.len() == 1 => match s.entities.get(ids[0]).kind {
                        EntityKind::Enum => return self.enum_member(ids[0], field, name),
                        EntityKind::Import(Import::Module(m)) => return self.module_member(n, field, m, name),
                        _ => {}
                    },
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => {}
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
        // Static type members: generic enum payload-less variants (`Option(i32).none`, `(?i32).none`) and
        // extension associated constants (`i32.MIN`, `u8.BITS`, `Self.MAX`, `Point.ORIGIN`).
        let is_local_var = t.kind(base) == K::Name
            && t.token(base)
                .and_then(|at| t.local(self.tokens.get_identifier(at), base))
                .is_some_and(|decl| t.kind(decl) == K::Var);
        if ty == self.s.types.type_type()
            && !is_local_var
            && name != self.s.common.info
            && name != self.s.common.type_field
            && matches!(t.kind(base), K::Call | K::Paren | K::Prefix | K::Binary | K::Name)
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
                let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                crate::types::traits::members_of(&mut folder, self.walk.file, target_ty, Some(name))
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
                            CtValue::Int(_) => Ok(self.s.types.intern(Type::Int { bits: 64, lanes: 1, signed: true })),
                            CtValue::Bytes(_) => self.default_type(super::DefaultType::String),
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
        }
        // Own fields come first (`p.x`, or `self.raw` in `Ptr`'s methods): return immediately on hit (one lookup, no auto_deref).
        // If an own field exists but is private (e.g. `Ptr.raw`), only step through `auto_deref` when the pointee
        // actually exposes a field of that name (so `p: Ptr(i64); p.raw` reports `E331` instead of `E294`).
        match self.field_lookup(ty, name) {
            Ok(FieldLookup::Found(f)) => return Visit::Done(f),
            Ok(FieldLookup::Private { vis }) => {
                let pointee_has_field = match self.pointee(ty) {
                    Some(pt) => match self.field_lookup(pt, name) {
                        Ok(FieldLookup::Found(_)) => true,
                        Ok(_) => false,
                        Err(v) => return v,
                    },
                    None => false,
                };
                if !pointee_has_field {
                    return self.report(field, self.private_field_problem(ty, name, vis));
                }
            }
            Ok(FieldLookup::Missing) => {}
            Err(v) => return v,
        }
        let derefed = match self.auto_deref(n, ty) {
            Ok(t) => t,
            Err(v) => return v,
        };
        if let Some(r) = self.tuple_field(derefed, field) {
            return match r {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            };
        }
        // a member of what a generic body doesn't know yet is the instance's
        if (derefed == self.s.types.deferred() || matches!(self.s.types.get(derefed), Type::Param { .. }))
            && name != self.s.common.type_field
        {
            return Visit::Done(self.s.types.deferred());
        }
        // Only re-check `field_lookup` if `auto_deref` actually stepped through a pointer.
        if derefed != ty {
            match self.field_lookup(derefed, name) {
                Ok(FieldLookup::Found(f)) => return Visit::Done(f),
                Ok(FieldLookup::Private { vis }) => {
                    return self.report(field, self.private_field_problem(derefed, name, vis));
                }
                Ok(FieldLookup::Missing) => {}
                Err(v) => return v,
            }
        }
        // `a.Type`: the value's type, as a value of `type`
        if name == self.s.common.type_field {
            return Visit::Done(self.s.types.type_type());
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
            Ok(Some(fty)) => return Visit::Done(fty),
            Ok(None) => {}
            Err(v) => return v,
        }
        let p = self.no_field_problem(derefed, name);
        self.report(field, p)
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
        match offered_fast(&s.sources, &s.entities, m, name, self.walk.file) {
            Offered::Found(ids) if ids.len() == 1 => match self.entity_value(n, ids[0]).and_then(|v| self.settle(n, v)) {
                Ok(ty) => Visit::Done(ty),
                Err(v) => v,
            },
            Offered::Wait(w) => Visit::Wait(self.declared_key(w)),
            _ => {
                let name = s.stores.identifiers().get(name).to_string();
                self.report(field, Problem::Fold(FoldProblem::UnknownName { name, suggestion: None }))
            }
        }
    }

    /// `P { x = 1, y }`: the type it names, and its fields.
    pub(super) fn struct_lit(&mut self, n: NodeId) -> Visit {
        let ty = match self.fold_type(self.tree.child(n, 0)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(n).skip(1).collect();
        match self.fields(n, ty, &inits) {
            Ok(()) => Visit::Done(ty),
            Err(v) => v,
        }
    }

    /// A struct value's fields (`FieldInit`s: `x = 1`, or `y` for `y = y`): each one the struct has, of its type, and
    /// every field with no default given, unless a base (`..base`, last) gives the rest: a value of the same type.
    pub(super) fn fields(&mut self, n: NodeId, ty: TypeId, inits: &[NodeId]) -> Result<(), Visit> {
        if ty == self.s.types.error() {
            return Err(Visit::Error);
        }
        let Some((owner, h, args)) = self.record_of(ty)? else {
            let found = self.ty_name(ty);
            return self.problem(n, Problem::Mismatch { expected: "a struct".into(), found });
        };
        let rec_fields = self.record_fields_of(owner, h, args)?;
        // every value first: a wait comes before any report
        let t = self.tree;
        let mut given = SmallVec::<[(IdentifierId, NodeId, NodeId, Val); 4]>::new();
        let mut base = None;
        for &init in inits {
            if t.kind(init) == K::StructBase {
                let value = t.child(init, 0);
                base = Some((value, self.value(value)?));
                continue;
            }
            let name_node = t.child(init, 0);
            let Some(at) = t.token(name_node) else { continue };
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
        if !same_type_base {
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

    /// What can be written: a local, a global, an `inout` or `out` parameter, or a field of one of them.
    pub(super) fn place(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.place(t.child(n, 0)),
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
                            if t.kind(t.child(decl, 0)) == K::Mode
                                && t.token(t.child(decl, 0)).is_some_and(|at| {
                                    let id = self.tokens.get_identifier(at);
                                    id == self.s.common.inout || id == self.s.common.amp
                                }) =>
                        {
                            match self.value(n)? {
                                Val::Typed(ty) => Ok(ty),
                                _ => Err(Visit::Error),
                            }
                        }
                        K::Param | K::VariadicParam => {
                            let index = self.param_nodes.iter().position(|&p| p == decl);
                            match index.and_then(|i| self.header.params.get(i).map(|p| (i, p))) {
                                Some((i, p)) if matches!(p.mode, Mode::Inout | Mode::Out) => {
                                    self.side.resolve(n, Resolution::Param(i as u16));
                                    Ok(p.ty)
                                }
                                // a parameter with no mode (or explicit `in`): `inout` lets the function write it, and the caller sees it
                                Some((_, p)) if matches!(p.mode, Mode::Default | Mode::In) => {
                                    use dark_lang_diagnostics::basic::{Applicability, Confidence};
                                    let text = self.text(n);
                                    let is_variadic = t.kind(decl) == K::VariadicParam;
                                    let (mode_node, name_node, ty_node) = if is_variadic {
                                        (t.child(decl, 1), t.child(decl, 3), t.child(decl, 4))
                                    } else {
                                        (t.child(decl, 1), t.child(decl, 2), t.child(decl, 3))
                                    };
                                    let name_tok = t.token(name_node).unwrap_or_else(|| t.span(name_node).start_index());
                                    let explicit_in_tok = if p.mode == Mode::In {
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
                                    let (note_tok, note_msg, fix) = if let Some(mode_tok) = explicit_in_tok {
                                        let fix = crate::report::replace(
                                            self.tokens,
                                            mode_tok,
                                            "inout",
                                            format!("change `{text}` from `in` to `inout`"),
                                        )
                                        .with_confidence(Confidence::Medium)
                                        .with_applicability(Applicability::MaybeIncorrect);
                                        (
                                            mode_tok,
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
                                            name_tok,
                                            format!("`{text}` is a parameter with no mode: the function reads it"),
                                            fix,
                                        )
                                    };
                                    let p = Problem::NotAssignable(text.clone())
                                        .note(note_tok, note_msg)
                                        .fixed(fix);
                                    self.problem(n, p)
                                }
                                None if t.kind(t.child(decl, 1)) == K::Mode
                                    && t.token(t.child(decl, 1)).is_some_and(|m| {
                                        let id = self.tokens.get_identifier(m);
                                        id == self.s.common.inout || id == self.s.common.out
                                    }) =>
                                {
                                    match self.value(n)? {
                                        Val::Typed(ty) => Ok(ty),
                                        _ => Err(Visit::Error),
                                    }
                                }
                                _ => self.problem(n, Problem::NotAssignable(self.text(n))),
                            }
                        }
                        _ => self.problem(n, Problem::NotAssignable(self.text(n))),
                    };
                }
                let s = self.s;
                match self.lookup_module(id, false) {
                    Lookup::Found(ids) if ids.len() == 1 && s.entities.get(ids[0]).kind == EntityKind::Variable => {
                        match self.header(ids[0])? {
                            Header::Variable(Some(ty)) => Ok(*ty),
                            _ => self.unchecked_val(n, "a global whose type its value gives"),
                        }
                    }
                    Lookup::Wait(f) => Err(Visit::Wait(self.declared_key(f))),
                    _ => self.problem(n, Problem::NotAssignable(self.text(n))),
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
                        return self.problem(n, Problem::NotAssignable(self.text(n)));
                    }
                }
                // through a pointer the pointee is written, whatever holds the pointer
                let mut own_private: Option<(TypeId, CtVisibility)> = None;
                let base = match self.value(base_node)? {
                    Val::Typed(ty) if self.pointee(ty).is_some() => {
                        let own = t
                            .token(field)
                            .map(|at| self.field_lookup(ty, self.tokens.get_identifier(at)))
                            .transpose()?;
                        match own {
                            Some(FieldLookup::Found(_)) => self.place(base_node)?,
                            Some(FieldLookup::Private { vis }) => {
                                own_private = Some((ty, vis));
                                self.auto_deref(n, ty)?
                            }
                            _ => self.auto_deref(n, ty)?,
                        }
                    }
                    _ => self.place(base_node)?,
                };
                if let Some(r) = self.tuple_field(base, field) {
                    return r;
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
            // `a[i] = v` writes the array's element (the array is the place); `p[i]`, `p.* = v` the pointee
            K::Index => {
                let base = t.child(n, 0);
                if let Val::Typed(ty) = self.value(base)?
                    && self.pointee(ty).is_none()
                {
                    self.place(base)?;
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
                    Resolution::Entity(f) => matches!(self.header(f)?, Header::Function(h) if h.result_mode == Mode::Inout),
                    _ => false,
                };
                match (inout, self.side.state(n)) {
                    (true, NodeState::Done) => Ok(self.side.ty(n).expect("a done node's type")),
                    (true, _) => Err(Visit::Error),
                    (false, _) => self.problem(n, Problem::NotAssignable("this call's result".into())),
                }
            }
            K::Postfix => match self.side.state(n) {
                NodeState::Done => Ok(self.side.ty(n).expect("a done node's type")),
                NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
                _ => Err(Visit::Error),
            },
            _ => self.problem(n, Problem::NotAssignable("this".into())),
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
