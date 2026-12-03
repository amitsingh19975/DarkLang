//! Records, fields, struct literals, enum variants, places, and assignment.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::{NodeState, Resolution};
use super::{Checker, Problem, Val, Visit};
use crate::comptime::fold::Problem as FoldProblem;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, offered_fast, suggest};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, Mode, RecordHeader};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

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

    /// The type of the field `name` of a value of type `t`: none when `t` has no such field.
    pub(super) fn field_type(&self, t: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Visit> {
        let Some((owner, h, args)) = self.record_of(t)? else { return Ok(None) };
        if let Some(f) = h.fields.iter().find(|f| f.name == name) {
            return Ok(Some(self.subst(f.ty, owner, args)));
        }
        // a `using` field's names are this struct's too (Jai's `using`): the field stays nested
        for f in h.fields.iter().filter(|f| f.using) {
            if let Some(ty) = self.field_type(self.subst(f.ty, owner, args), name)? {
                return Ok(Some(ty));
            }
        }
        Ok(None)
    }

    /// The field of the struct `t` closest to `name`.
    fn no_field(&self, t: TypeId, name: IdentifierId) -> Option<String> {
        let ids = self.s.stores.identifiers();
        match self.record_of(t) {
            Ok(Some((_, h, _))) => suggest(ids.get(name), h.fields.iter().map(|f| ids.get(f.name))),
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
                        EntityKind::Struct | EntityKind::Union | EntityKind::Trait => {
                            return self.unchecked(n, "a member of a type");
                        }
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
        // Generic enum payload-less variant with explicit type arguments (`Option(i32).none`)
        if ty == self.s.types.type_type() && t.kind(base) == K::Call {
            let target_ty = match self.fold_type(base) {
                Ok(t) => t,
                Err(v) => return v,
            };
            if let Type::Nominal { entity, .. } = *self.s.types.get(target_ty)
                && self.s.entities.get(entity).kind == EntityKind::Enum
            {
                return self.enum_member_ty(target_ty, field, name);
            }
        }
        // Own fields come first (`p.x`, or `self.raw` in `Ptr`'s methods): return immediately on hit (one lookup, no auto_deref).
        match self.field_type(ty, name) {
            Ok(Some(f)) => return Visit::Done(f),
            Ok(None) => {}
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
        // Only re-check `field_type` if `auto_deref` actually stepped through a pointer.
        if derefed != ty {
            match self.field_type(derefed, name) {
                Ok(Some(f)) => return Visit::Done(f),
                Ok(None) => {}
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
            Offered::Wait => Visit::Wait(self.declared_key(m)),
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
        for &(name, name_node, value, v) in &given {
            match h.fields.iter().find(|f| f.name == name) {
                Some(f) => {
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
        if let Some((value, v)) = base {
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
        if base.is_none() {
            for f in &h.fields {
                if f.default.is_none() && !given.iter().any(|g| g.0 == f.name) {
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
                        K::PatBind
                            if t.kind(t.child(decl, 0)) == K::Mode
                                && t.token(t.child(decl, 0))
                                    .is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.inout) =>
                        {
                            match self.value(n)? {
                                Val::Typed(ty) => Ok(ty),
                                _ => Err(Visit::Error),
                            }
                        }
                        K::Param | K::VariadicParam => {
                            let index = self.param_nodes.iter().position(|&p| p == decl);
                            match index.and_then(|i| self.header.params.get(i)) {
                                Some(p) if matches!(p.mode, Mode::Inout | Mode::Out) => {
                                    self.side.resolve(n, Resolution::Local(decl));
                                    Ok(p.ty)
                                }
                                // a parameter with no mode: `inout` lets the function write it, and the caller sees it
                                Some(p) if p.mode == Mode::Default => {
                                    let name = t.token(t.child(decl, 2)).expect("a parameter's name");
                                    let text = self.text(n);
                                    let fix = crate::report::insert_before(
                                        self.tokens,
                                        name,
                                        "inout ",
                                        format!("make `{text}` an `inout` parameter"),
                                    );
                                    let p = Problem::NotAssignable(text.clone())
                                        .note(name, format!("`{text}` is a parameter with no mode: the function reads it"))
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
                // through a pointer the pointee is written, whatever holds the pointer
                let field = t.child(n, 1);
                let base = match self.value(t.child(n, 0))? {
                    Val::Typed(ty)
                        if self.pointee(ty).is_some()
                            && t.token(field).is_some_and(|at| {
                                !matches!(self.field_type(ty, self.tokens.get_identifier(at)), Ok(Some(_)))
                            }) =>
                    {
                        self.auto_deref(n, ty)?
                    }
                    _ => self.place(t.child(n, 0))?,
                };
                if let Some(r) = self.tuple_field(base, field) {
                    return r;
                }
                let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                match self.field_type(base, name)? {
                    Some(ty) => Ok(ty),
                    None => {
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
