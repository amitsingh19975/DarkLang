//! Compile-time evaluation of `core.schema` (`Schema`, `FieldSpec`, `Default`, `fieldsOf`, `paramsOf`,
//! `Omit`, `Pick`, `Public`, `Partial`, `Required`, `Params`, and `..` schema resolution).

use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::code::BlockFlow;
use super::fold::{Env, Folder, Problem, Stop};
use super::value::{CtCode, CtDefault, CtFieldSpec, CtKeyPath, CtSchema, CtValue, CtVisibility, KeyPathStep};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{Header, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Folder<'a> {
    /// Folds any `..expr` schema expression into a concrete [`CtSchema`].
    /// Accepts a `Schema($Root)` value, or a `struct` / named tuple `type` as shorthand for `fieldsOf(T)`.
    pub fn fold_schema(&mut self, env: &Env, expr: NodeId) -> Result<CtSchema, Stop> {
        let val = self.fold(env, expr)?;
        self.generic_stop(std::slice::from_ref(&val))?;
        match val {
            CtValue::Schema(sc) => Ok(*sc),
            CtValue::Type(ty) => self.schema_from_type(env, expr, ty),
            _ => self.fail(
                env,
                expr,
                Problem::BadArguments {
                    what: "a `Schema`, `struct`, or named tuple type after `..`".into(),
                },
            ),
        }
    }

    /// Extracts a [`CtSchema`] from a `struct` or named tuple type `ty`.
    pub fn schema_from_type(&mut self, env: &Env, at: NodeId, ty: TypeId) -> Result<CtSchema, Stop> {
        if self.s.types.is_open(ty) {
            return Err(Stop::Generic);
        }
        match self.s.types.get(ty).clone() {
            Type::Nominal { entity, args } => {
                let kind = self.s.entities.get(entity).kind;
                if kind != EntityKind::Struct {
                    return self.fail(
                        env,
                        at,
                        Problem::BadArguments {
                            what: format!("a `struct` or named tuple type, not `{}`", crate::types::display::name(self.s, ty)),
                        },
                    );
                }
                let entity_file = self.s.entities.get(entity).file;
                let Header::Record(rh) = self.header(entity)? else {
                    return Err(Stop::Failed);
                };
                // Collect regular fields plus any deferred generic splices instantiated with `args`.
                let concrete_fields = self.resolve_record_fields(entity, &args, entity_file, rh)?;
                let mut out = Vec::with_capacity(concrete_fields.len());
                for fl in concrete_fields {
                    if fl.compile_time {
                        continue;
                    }
                    let fty = if args.is_empty() {
                        fl.ty
                    } else {
                        crate::types::subst::subst(self.s, fl.ty, entity, &args)
                    };
                    let default = if let Some(dv) = fl.default_val {
                        dv
                    } else if let Some(dnode) = fl.default {
                        CtDefault::Node { file: fl.default_file.unwrap_or(entity_file), node: dnode }
                    } else {
                        CtDefault::None
                    };
                    out.push(CtFieldSpec {
                        name: fl.name,
                        ty: fty,
                        mode: mode_to_u8(fl.mode),
                        visibility: fl.visibility,
                        default,
                    });
                }
                Ok(CtSchema { root: Some(ty), fields: Arc::from(out) })
            }
            Type::Tuple { elems, names } => {
                if names.len() != elems.len() {
                    return self.fail(
                        env,
                        at,
                        Problem::BadArguments {
                            what: "a named tuple (positional tuples have no field names)".into(),
                        },
                    );
                }
                let out: Vec<CtFieldSpec> = names
                    .iter()
                    .zip(elems.iter())
                    .map(|(&name, &fty)| CtFieldSpec {
                        name,
                        ty: fty,
                        mode: 0,
                        visibility: CtVisibility::Public,
                        default: CtDefault::None,
                    })
                    .collect();
                Ok(CtSchema { root: Some(ty), fields: Arc::from(out) })
            }
            Type::Error => Err(Stop::Failed),
            _ => self.fail(
                env,
                at,
                Problem::BadArguments {
                    what: format!("a `struct` or named tuple type, not `{}`", crate::types::display::name(self.s, ty)),
                },
            ),
        }
    }

    /// Instantiates a record's fields (expanding any deferred generic `K::FieldSplice` nodes with `args`).
    pub fn resolve_record_fields(
        &mut self,
        entity: EntityId,
        args: &[CtValue],
        entity_file: FileId,
        rh: &crate::types::header::RecordHeader,
    ) -> Result<Vec<crate::types::header::Field>, Stop> {
        if rh.splices.is_empty() {
            return Ok(rh.fields.clone());
        }
        let mut out = Vec::with_capacity(rh.fields.len() + rh.splices.len() * 4);
        let mut inner = Env::new(entity_file);
        for (p, v) in rh.params.iter().zip(args.iter()) {
            inner.bind(p.name, v.clone());
        }
        let saved_generic = self.generic;
        self.generic = args.is_empty() && !rh.params.is_empty();
        // Rebuild in source declaration order: emit fields and expand splices in place.
        let mut field_i = 0usize;
        let mut splice_i = 0usize;
        let tree = self.tree(entity_file);
        let rec = tree.child(self.s.entities.get(entity).node, 3);
        let children: SmallVec<[NodeId; 8]> = tree.nodes(rec).skip(2).collect();
        for ch in children {
            match tree.kind(ch) {
                K::FieldSplice => {
                    if splice_i < rh.splices.len() && rh.splices[splice_i] == ch {
                        splice_i += 1;
                        let expr = tree.child(ch, 1);
                        let sc = match self.fold_schema(&inner, expr) {
                            Ok(sc) => sc,
                            Err(e) => {
                                self.generic = saved_generic;
                                return Err(e);
                            }
                        };
                        for fs in sc.fields.iter() {
                            if out.iter().any(|existing: &crate::types::header::Field| existing.name == fs.name) {
                                let name = self.text(fs.name).to_string();
                                self.generic = saved_generic;
                                return self.fail(
                                    &inner,
                                    ch,
                                    Problem::BadArguments {
                                        what: format!("duplicate spliced field `{name}`"),
                                    },
                                );
                            }
                            out.push(field_from_spec(fs));
                        }
                    }
                }
                K::Field | K::CtField | K::UsingField => {
                    if field_i < rh.fields.len() {
                        out.push(rh.fields[field_i].clone());
                        field_i += 1;
                    }
                }
                _ => {}
            }
        }
        self.generic = saved_generic;
        // Append any remaining non-splice fields (e.g. eagerly-expanded fields recorded in `rh.fields`).
        while field_i < rh.fields.len() {
            out.push(rh.fields[field_i].clone());
            field_i += 1;
        }
        Ok(out)
    }

    /// Extracts a [`CtSchema`] from a function entity's runtime parameters.
    pub fn schema_from_fn(&mut self, env: &Env, at: NodeId, f: EntityId) -> Result<CtSchema, Stop> {
        let fn_file = self.s.entities.get(f).file;
        let Header::Function(h) = self.header(f)? else {
            return self.fail(
                env,
                at,
                Problem::BadArguments { what: "a function for `paramsOf`".into() },
            );
        };
        let mut out = Vec::with_capacity(h.params.len());
        for p in &h.params {
            if !matches!(p.kind, ParamKind::Run) {
                continue;
            }
            let default = if let Some(dv) = &p.default_val {
                dv.clone()
            } else if let Some(dnode) = p.default {
                CtDefault::Node { file: p.default_file.unwrap_or(fn_file), node: dnode }
            } else {
                CtDefault::None
            };
            out.push(CtFieldSpec {
                name: p.name,
                ty: p.ty,
                mode: mode_to_u8(p.mode),
                visibility: CtVisibility::Public,
                default,
            });
        }
        Ok(CtSchema { root: None, fields: Arc::from(out) })
    }

    /// `partsSatisfy(T, Trait)` of `core.base`: whether every part of the struct, tuple or enum `T` (each field, each
    /// element, each variant's payload values) satisfies `Trait`. A type with no parts to look at (a scalar, a pointer, a
    /// union) answers `false`. The compile-time folder has no loop over a type's parts and can't ask a trait of a type
    /// inside a function body, so this one query is the compiler's; what it is used for is library code.
    pub(super) fn eval_parts_satisfy(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        if Some(f) != self.s.well_known.parts_satisfy {
            return Ok(None);
        }
        let [a_ty, a_tr] = args else {
            return self.fail(env, n, Problem::BadArguments { what: "a type and a trait for `partsSatisfy`".into() });
        };
        let CtValue::Type(ty) = self.fold(env, *a_ty)? else {
            return self.fail(env, *a_ty, Problem::NotAType);
        };
        let tr = match self.fold(env, *a_tr)? {
            CtValue::Function(e) => e,
            CtValue::Type(t) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return self.fail(env, *a_tr, Problem::BadArguments { what: "a trait".into() }),
            },
            _ => return self.fail(env, *a_tr, Problem::BadArguments { what: "a trait".into() }),
        };
        if self.s.types.is_open(ty) {
            return Err(Stop::Generic);
        }
        let parts: Vec<TypeId> = match self.s.types.get(ty).clone() {
            Type::Tuple { elems, .. } => elems.to_vec(),
            Type::Nominal { entity, args } => {
                let kind = self.s.entities.get(entity).kind;
                match (kind, self.header(entity)?) {
                    (EntityKind::Struct, Header::Record(h)) => {
                        let fields = self.s.resolve_record_fields_cached(self.stages, entity, &args, h)?;
                        fields
                            .iter()
                            .filter(|fl| !fl.compile_time)
                            .map(|fl| crate::types::subst::subst(self.s, fl.ty, entity, &args))
                            .collect()
                    }
                    (EntityKind::Enum, Header::Enum(h)) => h
                        .variants
                        .iter()
                        .flat_map(|v| v.payload.iter())
                        .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                        .collect(),
                    _ => return Ok(Some(CtValue::Bool(false))),
                }
            }
            _ => return Ok(Some(CtValue::Bool(false))),
        };
        for p in parts {
            if !crate::types::traits::satisfies_trait(self, env.file, tr, p)? {
                return Ok(Some(CtValue::Bool(false)));
            }
        }
        Ok(Some(CtValue::Bool(true)))
    }

    /// Intercepts free function calls to `core.schema` (`fieldsOf`, `paramsOf`, `Public`, `Pick`, `Omit`, `Partial`, `Required`, `Params`, `Default.of`).
    pub(super) fn eval_schema_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let sk = &self.s.well_known.schema;
        if Some(f) == sk.fields_of {
            let Some(&a0) = args.first() else {
                return self.fail(env, n, Problem::BadArguments { what: "1 type argument for `fieldsOf`".into() });
            };
            let CtValue::Type(ty) = self.fold(env, a0)? else {
                return self.fail(env, a0, Problem::NotAType);
            };
            return Ok(Some(CtValue::Schema(Box::new(self.schema_from_type(env, a0, ty)?))));
        }
        if Some(f) == sk.params_of {
            let Some(&a0) = args.first() else {
                return self.fail(env, n, Problem::BadArguments { what: "1 function argument for `paramsOf`".into() });
            };
            let CtValue::Function(target) = self.fold(env, a0)? else {
                return self.fail(env, a0, Problem::BadArguments { what: "a function for `paramsOf`".into() });
            };
            return Ok(Some(CtValue::Schema(Box::new(self.schema_from_fn(env, a0, target)?))));
        }
        if Some(f) == sk.default_of {
            let Some(&a0) = args.first() else {
                return self.fail(env, n, Problem::BadArguments { what: "1 value argument for `Default.of`".into() });
            };
            let val = self.fold(env, a0)?;
            self.generic_stop(std::slice::from_ref(&val))?;
            return Ok(Some(CtValue::Default(Box::new(CtDefault::Value(Box::new(val))))));
        }
        if Some(f) == sk.empty {
            return Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from([]) }))));
        }
        // Top-level convenience functions in `core.schema`: `Public`, `Pick`, `Omit`, `Partial`, `Required`, `Params`.
        // Handle `Pick` and `Omit` directly so variadic root-inferred `\.field` args fold with `Root = args[0]`.
        if let Some(schema_ent) = sk.schema
            && self.s.entities.get(f).file == self.s.entities.get(schema_ent).file
            && let Some(fname_id) = self.s.entities.get(f).name
        {
            match self.s.stores.identifiers().get(fname_id) {
                "Omit" | "Pick" => {
                    let is_omit = self.s.stores.identifiers().get(fname_id) == "Omit";
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "a type or schema argument".into() });
                    };
                    let base = self.fold_schema(env, a0)?;
                    let keys = self.fold_schema_key_names(env, &args[1..], base.root)?;
                    let filtered = filter_by_keys(&base, &keys, is_omit);
                    return Ok(Some(CtValue::Schema(Box::new(filtered))));
                }
                "Public" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "a type or schema argument".into() });
                    };
                    let base = self.fold_schema(env, a0)?;
                    let fields: Vec<CtFieldSpec> = base
                        .fields
                        .iter()
                        .filter(|fs| fs.visibility == CtVisibility::Public)
                        .cloned()
                        .collect();
                    return Ok(Some(CtValue::Schema(Box::new(CtSchema { root: base.root, fields: Arc::from(fields) }))));
                }
                "Partial" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "a type or schema argument".into() });
                    };
                    let base = self.fold_schema(env, a0)?;
                    let partial = self.make_partial_schema(env, n, &base)?;
                    return Ok(Some(CtValue::Schema(Box::new(partial))));
                }
                "Required" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "a type or schema argument".into() });
                    };
                    let base = self.fold_schema(env, a0)?;
                    let fields: Vec<CtFieldSpec> = base
                        .fields
                        .iter()
                        .map(|fs| {
                            let mut c = fs.clone();
                            c.default = CtDefault::None;
                            c
                        })
                        .collect();
                    return Ok(Some(CtValue::Schema(Box::new(CtSchema { root: base.root, fields: Arc::from(fields) }))));
                }
                "Params" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "a function argument".into() });
                    };
                    let CtValue::Function(target) = self.fold(env, a0)? else {
                        return self.fail(env, a0, Problem::BadArguments { what: "a function for `Params`".into() });
                    };
                    return Ok(Some(CtValue::Schema(Box::new(self.schema_from_fn(env, a0, target)?))));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// Evaluates static calls on `Schema` / `Default` (`Schema.empty()`, `Schema.from(...)`, `Default.of(v)`, `Default.code(c)`).
    pub(super) fn eval_schema_type_method(
        &mut self,
        env: &Env,
        n: NodeId,
        ty: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let sk = &self.s.well_known.schema;
        let Type::Nominal { entity, .. } = *self.s.types.get(ty) else {
            return Ok(None);
        };
        if Some(entity) != sk.schema && Some(entity) != sk.default {
            return Ok(None);
        }
        let mname = self.s.stores.identifiers().get(method_name).to_owned();
        if Some(entity) == sk.schema {
            match mname.as_str() {
                "empty" => {
                    return Ok(Some(CtValue::Schema(Box::new(CtSchema {
                        root: None,
                        fields: Arc::from([]),
                    }))));
                }
                "from" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "1 argument for `Schema.from`".into() });
                    };
                    let val = self.fold(env, a0)?;
                    self.generic_stop(std::slice::from_ref(&val))?;
                    let CtValue::Array(items) = val else {
                        return self.fail(env, a0, Problem::BadArguments { what: "an array or slice of specs for `Schema.from`".into() });
                    };
                    let mut fields = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        match item {
                            CtValue::FieldSpec(fs) => fields.push((**fs).clone()),
                            CtValue::Tuple(parts) if parts.len() == 2 => {
                                let (CtValue::Bytes(name_b), CtValue::Type(fty)) = (&parts[0], &parts[1]) else {
                                    return self.fail(env, a0, Problem::BadArguments { what: "`(str, type)` pair in `Schema.from`".into() });
                                };
                                let name = self.s.stores.identifiers().intern(&String::from_utf8_lossy(name_b));
                                fields.push(CtFieldSpec {
                                    name,
                                    ty: *fty,
                                    mode: 0,
                                    visibility: CtVisibility::Public,
                                    default: CtDefault::None,
                                });
                            }
                            CtValue::Tuple(parts) if parts.len() == 3 => {
                                let (CtValue::Bytes(name_b), CtValue::Type(fty), dv) = (&parts[0], &parts[1], &parts[2]) else {
                                    return self.fail(env, a0, Problem::BadArguments { what: "`(str, type, default)` triple in `Schema.from`".into() });
                                };
                                let name = self.s.stores.identifiers().intern(&String::from_utf8_lossy(name_b));
                                let default = match dv {
                                    CtValue::Code(c) => CtDefault::Code(c.clone()),
                                    CtValue::Default(d) => (**d).clone(),
                                    other => CtDefault::Value(Box::new(other.clone())),
                                };
                                fields.push(CtFieldSpec {
                                    name,
                                    ty: *fty,
                                    mode: 0,
                                    visibility: CtVisibility::Public,
                                    default,
                                });
                            }
                            _ => {
                                return self.fail(env, a0, Problem::BadArguments { what: "`FieldSpec`, `(str, type)`, or `(str, type, default)` in `Schema.from`".into() });
                            }
                        }
                    }
                    return Ok(Some(CtValue::Schema(Box::new(CtSchema {
                        root: None,
                        fields: Arc::from(fields),
                    }))));
                }
                _ => {}
            }
        }
        if Some(entity) == sk.default {
            match mname.as_str() {
                "of" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "1 argument for `Default.of`".into() });
                    };
                    let val = self.fold(env, a0)?;
                    self.generic_stop(std::slice::from_ref(&val))?;
                    return Ok(Some(CtValue::Default(Box::new(CtDefault::Value(Box::new(val))))));
                }
                "code" => {
                    let Some(&a0) = args.first() else {
                        return self.fail(env, n, Problem::BadArguments { what: "1 `Code` argument for `Default.code`".into() });
                    };
                    let val = self.fold(env, a0)?;
                    let code = match val {
                        CtValue::Code(c) => c,
                        _ => Box::new(CtCode::Node { file: env.file, node: a0 }),
                    };
                    return Ok(Some(CtValue::Default(Box::new(CtDefault::Code(code)))));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// Evaluates instance methods on `CtValue::Schema`.
    pub(super) fn eval_schema_method(
        &mut self,
        env: &Env,
        n: NodeId,
        recv: &CtSchema,
        method_name: IdentifierId,
        raw_args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.s.stores.identifiers().get(method_name).to_owned();
        let tree = self.tree(env.file);
        match mname.as_str() {
            "field" => {
                // `.field(name, T[, default = v | defaultCode = c, mode = .in])`
                let mut pos = SmallVec::<[NodeId; 4]>::new();
                let mut default = CtDefault::None;
                let mut mode = 0u8;
                for &a in raw_args {
                    if tree.kind(a) == K::NamedArg {
                        let aname_id = self.ident(env.file, tree.child(a, 0)).0;
                        let aname = self.s.stores.identifiers().get(aname_id).to_owned();
                        let val_n = tree.child(a, 1);
                        match aname.as_str() {
                            "default" => {
                                let v = self.fold(env, val_n)?;
                                self.generic_stop(std::slice::from_ref(&v))?;
                                default = CtDefault::Value(Box::new(v));
                            }
                            "defaultCode" => {
                                let v = self.fold(env, val_n)?;
                                default = match v {
                                    CtValue::Code(c) => CtDefault::Code(c),
                                    _ => CtDefault::Code(Box::new(CtCode::Node { file: env.file, node: val_n })),
                                };
                            }
                            "mode" => {
                                let v = self.fold(env, val_n)?;
                                mode = self.ct_value_to_mode(&v);
                            }
                            _ => {
                                return self.fail(
                                    env,
                                    a,
                                    Problem::BadArguments { what: format!("unknown named argument `{aname}` on `Schema.field`") },
                                );
                            }
                        }
                    } else {
                        pos.push(a);
                    }
                }
                if pos.len() < 2 {
                    return self.fail(env, n, Problem::BadArguments { what: "`name: str` and `T: type` for `Schema.field`".into() });
                }
                let CtValue::Bytes(name_b) = self.fold(env, pos[0])? else {
                    return self.fail(env, pos[0], Problem::BadArguments { what: "a string field name".into() });
                };
                let CtValue::Type(fty) = self.fold(env, pos[1])? else {
                    return self.fail(env, pos[1], Problem::NotAType);
                };
                self.generic_stop(&[CtValue::Type(fty)])?;
                if let Some(&p2) = pos.get(2)
                    && matches!(default, CtDefault::None)
                {
                    let v = self.fold(env, p2)?;
                    self.generic_stop(std::slice::from_ref(&v))?;
                    default = match v {
                        CtValue::Code(c) => CtDefault::Code(c),
                        CtValue::Default(d) => *d,
                        other => CtDefault::Value(Box::new(other)),
                    };
                }
                let name = self.s.stores.identifiers().intern(&String::from_utf8_lossy(&name_b));
                let mut fields = recv.fields.to_vec();
                fields.push(CtFieldSpec {
                    name,
                    ty: fty,
                    mode,
                    visibility: CtVisibility::Public,
                    default,
                });
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) }))))
            }
            "omit" | "pick" => {
                let is_omit = mname == "omit";
                let keys = self.fold_schema_key_names(env, raw_args, recv.root)?;
                let filtered = filter_by_keys(recv, &keys, is_omit);
                Ok(Some(CtValue::Schema(Box::new(filtered))))
            }
            "omitNamed" | "pickNamed" => {
                let is_omit = mname == "omitNamed";
                let mut keys = SmallVec::<[IdentifierId; 4]>::new();
                for &a in raw_args {
                    let CtValue::Bytes(b) = self.fold(env, a)? else {
                        return self.fail(env, a, Problem::BadArguments { what: "a string field name".into() });
                    };
                    keys.push(self.s.stores.identifiers().intern(&String::from_utf8_lossy(&b)));
                }
                let filtered = filter_by_keys(recv, &keys, is_omit);
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: filtered.fields }))))
            }
            "rename" => {
                if raw_args.len() != 2 {
                    return self.fail(env, n, Problem::BadArguments { what: "2 arguments (`key`, `to`) for `Schema.rename`".into() });
                }
                let keys = self.fold_schema_key_names(env, &raw_args[..1], recv.root)?;
                let target = keys[0];
                let to_node = if tree.kind(raw_args[1]) == K::NamedArg {
                    tree.child(raw_args[1], 1)
                } else {
                    raw_args[1]
                };
                let CtValue::Bytes(to_b) = self.fold(env, to_node)? else {
                    return self.fail(env, to_node, Problem::BadArguments { what: "a string name for `Schema.rename`".into() });
                };
                let to_id = self.s.stores.identifiers().intern(&String::from_utf8_lossy(&to_b));
                let fields: Vec<CtFieldSpec> = recv
                    .fields
                    .iter()
                    .map(|fs| {
                        let mut c = fs.clone();
                        if c.name == target {
                            c.name = to_id;
                        }
                        c
                    })
                    .collect();
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) }))))
            }
            "update" => {
                if raw_args.len() != 2 {
                    return self.fail(env, n, Problem::BadArguments { what: "2 arguments (`key`, `f`) for `Schema.update`".into() });
                }
                let keys = self.fold_schema_key_names(env, &raw_args[..1], recv.root)?;
                let target = keys[0];
                let closure = raw_args[1];
                let mut fields = Vec::with_capacity(recv.fields.len());
                for fs in recv.fields.iter() {
                    if fs.name == target {
                        let updated = self.eval_comptime_closure(env, closure, CtValue::FieldSpec(Box::new(fs.clone())))?;
                        let CtValue::FieldSpec(new_fs) = updated else {
                            return self.fail(env, closure, Problem::BadArguments { what: "a `FieldSpec` from `Schema.update` closure".into() });
                        };
                        fields.push(*new_fs);
                    } else {
                        fields.push(fs.clone());
                    }
                }
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) }))))
            }
            "filter" => {
                let Some(&closure) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "a predicate closure for `Schema.filter`".into() });
                };
                let mut fields = Vec::with_capacity(recv.fields.len());
                for fs in recv.fields.iter() {
                    let res = self.eval_comptime_closure(env, closure, CtValue::FieldSpec(Box::new(fs.clone())))?;
                    if matches!(res, CtValue::Bool(true)) {
                        fields.push(fs.clone());
                    }
                }
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) }))))
            }
            "map" => {
                let Some(&closure) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "a transform closure for `Schema.map`".into() });
                };
                let mut fields = Vec::with_capacity(recv.fields.len());
                let mut names_same = true;
                for fs in recv.fields.iter() {
                    let res = self.eval_comptime_closure(env, closure, CtValue::FieldSpec(Box::new(fs.clone())))?;
                    let CtValue::FieldSpec(new_fs) = res else {
                        return self.fail(env, closure, Problem::BadArguments { what: "a `FieldSpec` from `Schema.map` closure".into() });
                    };
                    if new_fs.name != fs.name {
                        names_same = false;
                    }
                    fields.push(*new_fs);
                }
                let root = if names_same { recv.root } else { None };
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root, fields: Arc::from(fields) }))))
            }
            "concat" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "another `Schema` for `Schema.concat`".into() });
                };
                let other = self.fold_schema(env, a0)?;
                let mut fields = recv.fields.to_vec();
                fields.extend(other.fields.iter().cloned());
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) }))))
            }
            "append" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "a `FieldSpec` for `Schema.append`".into() });
                };
                let CtValue::FieldSpec(fs) = self.fold(env, a0)? else {
                    return self.fail(env, a0, Problem::BadArguments { what: "a `FieldSpec` for `Schema.append`".into() });
                };
                let mut fields = recv.fields.to_vec();
                fields.push(*fs);
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) }))))
            }
            "publicOnly" => {
                let fields: Vec<CtFieldSpec> = recv
                    .fields
                    .iter()
                    .filter(|fs| fs.visibility == CtVisibility::Public)
                    .cloned()
                    .collect();
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) }))))
            }
            "partial" => {
                let partial = self.make_partial_schema(env, n, recv)?;
                Ok(Some(CtValue::Schema(Box::new(partial))))
            }
            "required" => {
                let fields: Vec<CtFieldSpec> = recv
                    .fields
                    .iter()
                    .map(|fs| {
                        let mut c = fs.clone();
                        c.default = CtDefault::None;
                        c
                    })
                    .collect();
                Ok(Some(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) }))))
            }
            "len" => Ok(Some(CtValue::Int(recv.fields.len() as i128))),
            "fields" => {
                let arr: Box<[CtValue]> = recv
                    .fields
                    .iter()
                    .map(|fs| CtValue::FieldSpec(Box::new(fs.clone())))
                    .collect();
                Ok(Some(CtValue::Array(arr)))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates field accesses on `CtValue::FieldSpec`.
    pub(super) fn eval_field_spec_member(&self, fs: &CtFieldSpec, name: IdentifierId) -> Option<CtValue> {
        let ids = self.s.stores.identifiers();
        match ids.get(name) {
            "name" => Some(CtValue::Bytes(Arc::from(ids.get(fs.name).as_bytes()))),
            "type" => Some(CtValue::Type(fs.ty)),
            "mode" => {
                let m = match fs.mode {
                    1 => "inout",
                    2 => "out",
                    3 => "move",
                    _ => "in",
                };
                Some(CtValue::Member(ids.intern(m)))
            }
            "visibility" => {
                let v = match fs.visibility {
                    CtVisibility::Public => "public",
                    CtVisibility::Package => "package",
                    CtVisibility::File => "file",
                };
                Some(CtValue::Member(ids.intern(v)))
            }
            "default" => Some(CtValue::Default(Box::new(fs.default.clone()))),
            _ => None,
        }
    }

    /// Evaluates methods on `CtValue::FieldSpec`.
    pub(super) fn eval_field_spec_method(
        &mut self,
        env: &Env,
        n: NodeId,
        fs: &CtFieldSpec,
        method_name: IdentifierId,
        raw_args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.s.stores.identifiers().get(method_name).to_owned();
        match mname.as_str() {
            "isPublic" => Ok(Some(CtValue::Bool(fs.visibility == CtVisibility::Public))),
            "hasDefault" => Ok(Some(CtValue::Bool(!matches!(fs.default, CtDefault::None)))),
            "withName" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 string argument for `withName`".into() });
                };
                let CtValue::Bytes(b) = self.fold(env, a0)? else {
                    return self.fail(env, a0, Problem::BadArguments { what: "a string for `withName`".into() });
                };
                let mut c = fs.clone();
                c.name = self.s.stores.identifiers().intern(&String::from_utf8_lossy(&b));
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withType" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 type argument for `withType`".into() });
                };
                let CtValue::Type(ty) = self.fold(env, a0)? else {
                    return self.fail(env, a0, Problem::NotAType);
                };
                let mut c = fs.clone();
                c.ty = ty;
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withMode" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 mode argument for `withMode`".into() });
                };
                let v = self.fold(env, a0)?;
                let mut c = fs.clone();
                c.mode = self.ct_value_to_mode(&v);
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withVisibility" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 visibility argument for `withVisibility`".into() });
                };
                let v = self.fold(env, a0)?;
                let mut c = fs.clone();
                c.visibility = self.ct_value_to_visibility(&v);
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withDefault" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 value argument for `withDefault`".into() });
                };
                let v = self.fold(env, a0)?;
                self.generic_stop(std::slice::from_ref(&v))?;
                let mut c = fs.clone();
                c.default = CtDefault::Value(Box::new(v));
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withDefaultCode" => {
                let Some(&a0) = raw_args.first() else {
                    return self.fail(env, n, Problem::BadArguments { what: "1 `Code` argument for `withDefaultCode`".into() });
                };
                let v = self.fold(env, a0)?;
                let mut c = fs.clone();
                c.default = match v {
                    CtValue::Code(code) => CtDefault::Code(code),
                    _ => CtDefault::Code(Box::new(CtCode::Node { file: env.file, node: a0 })),
                };
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            "withoutDefault" => {
                let mut c = fs.clone();
                c.default = CtDefault::None;
                Ok(Some(CtValue::FieldSpec(Box::new(c))))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates methods on `CtValue::Default`.
    pub(super) fn eval_default_method(&self, def: &CtDefault, method_name: IdentifierId) -> Option<CtValue> {
        match self.s.stores.identifiers().get(method_name) {
            "isNone" => Some(CtValue::Bool(matches!(def, CtDefault::None))),
            _ => None,
        }
    }

    /// Evaluates a compile-time closure (`{ $0.isPublic() }`, `{ |f| ... }`, `fn(f) = ...`) with 1 argument.
    fn eval_comptime_closure(&mut self, env: &Env, mut node: NodeId, arg: CtValue) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        while matches!(tree.kind(node), K::Paren | K::MoveClosure) {
            node = tree.child(node, 0);
        }
        let mut cenv = env.clone();
        match tree.kind(node) {
            K::Block => {
                cenv.pos_args.clear();
                cenv.pos_args.push(arg);
                match self.fold_block_flow(&mut cenv, node)? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                }
            }
            K::Closure => {
                let params_node = tree.child(node, 1);
                let body = tree.child(node, 3);
                if tree.kind(params_node) != K::None {
                    if let Some(p0) = tree.nodes(params_node).next() {
                        let pat = tree.child(p0, 0);
                        if tree.kind(pat) == K::Name {
                            let pname = self.ident(env.file, pat).0;
                            cenv.bind(pname, arg);
                        }
                    }
                } else {
                    cenv.pos_args.clear();
                    cenv.pos_args.push(arg);
                }
                if tree.kind(body) == K::Block {
                    match self.fold_block_flow(&mut cenv, body)? {
                        BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                    }
                } else {
                    self.fold(&cenv, body)
                }
            }
            K::Fn => {
                let params_node = tree.child(node, 1);
                let body = tree.child(node, 4);
                if let Some(p0) = tree.nodes(params_node).find(|&p| matches!(tree.kind(p), K::Param | K::VariadicParam)) {
                    let pname_node = tree.child(p0, 2);
                    if tree.kind(pname_node) == K::Name {
                        let pname = self.ident(env.file, pname_node).0;
                        cenv.bind(pname, arg);
                    }
                }
                match tree.kind(body) {
                    K::ExprBody => self.fold(&cenv, tree.child(body, 0)),
                    K::Block => match self.fold_block_flow(&mut cenv, body)? {
                        BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                    },
                    _ => self.fail(env, node, Problem::NeedsVm),
                }
            }
            _ => {
                // Function reference (e.g. `isPublic`)
                let callee = self.fold(env, node)?;
                match callee {
                    CtValue::Function(f) => self.apply(env, node, f, &[arg]),
                    _ => self.fail(env, node, Problem::NeedsVm),
                }
            }
        }
    }

    fn fold_schema_key_names(
        &mut self,
        env: &Env,
        raw_args: &[NodeId],
        root: Option<TypeId>,
    ) -> Result<SmallVec<[IdentifierId; 4]>, Stop> {
        let tree = self.tree(env.file);
        let mut keys = SmallVec::<[IdentifierId; 4]>::with_capacity(raw_args.len());
        for &a in raw_args {
            let mut cur = a;
            while tree.kind(cur) == K::Paren {
                cur = tree.child(cur, 0);
            }
            let kp_val = if tree.kind(cur) == K::KeyPath {
                self.fold_keypath_with_root(env, cur, root)?
            } else {
                self.fold(env, cur)?
            };
            match kp_val {
                CtValue::KeyPath(kp) => match &*kp {
                    CtKeyPath::Field { steps, .. } => match steps.last() {
                        Some(KeyPathStep::Field(id)) => keys.push(*id),
                        _ => {
                            return self.fail(env, cur, Problem::BadArguments { what: "a field key path (`\\.field`)".into() });
                        }
                    },
                    _ => {
                        return self.fail(env, cur, Problem::BadArguments { what: "a field key path (`\\.field`)".into() });
                    }
                },
                _ => {
                    return self.fail(env, cur, Problem::BadArguments { what: "a `FieldPath` (`\\.field`)".into() });
                }
            }
        }
        Ok(keys)
    }

    fn make_partial_schema(&mut self, env: &Env, at: NodeId, base: &CtSchema) -> Result<CtSchema, Stop> {
        let Some(opt_e) = self.s.well_known.option else {
            return self.fail(env, at, Problem::BadArguments { what: "`core.option.Option` in scope for `Partial`".into() });
        };
        let Header::Enum(eh) = self.header(opt_e)? else {
            return Err(Stop::Failed);
        };
        let none_idx = eh
            .variants
            .iter()
            .position(|v| self.s.stores.identifiers().get(v.name) == "none")
            .unwrap_or(0) as u32;
        let none_val = CtValue::Variant { ty: opt_e, index: none_idx };
        let fields: Vec<CtFieldSpec> = base
            .fields
            .iter()
            .map(|fs| {
                let opt_ty = self.s.types.intern(Type::Nominal {
                    entity: opt_e,
                    args: Box::new([CtValue::Type(fs.ty)]),
                });
                CtFieldSpec {
                    name: fs.name,
                    ty: opt_ty,
                    mode: fs.mode,
                    visibility: fs.visibility,
                    default: CtDefault::Value(Box::new(none_val.clone())),
                }
            })
            .collect();
        Ok(CtSchema { root: base.root, fields: Arc::from(fields) })
    }

    fn ct_value_to_mode(&self, v: &CtValue) -> u8 {
        let name = match v {
            CtValue::Member(id) => Some(self.s.stores.identifiers().get(*id)),
            CtValue::Variant { index, .. } => return (*index).min(3) as u8,
            _ => None,
        };
        match name {
            Some("inout") => 1,
            Some("out") => 2,
            Some("move") => 3,
            _ => 0,
        }
    }

    fn ct_value_to_visibility(&self, v: &CtValue) -> CtVisibility {
        let name = match v {
            CtValue::Member(id) => Some(self.s.stores.identifiers().get(*id)),
            CtValue::Variant { index, .. } => {
                return match index {
                    1 => CtVisibility::Package,
                    2 => CtVisibility::File,
                    _ => CtVisibility::Public,
                };
            }
            _ => None,
        };
        match name {
            Some("package") => CtVisibility::Package,
            Some("file") => CtVisibility::File,
            _ => CtVisibility::Public,
        }
    }
}

fn filter_by_keys(base: &CtSchema, keys: &[IdentifierId], is_omit: bool) -> CtSchema {
    let fields: Vec<CtFieldSpec> = base
        .fields
        .iter()
        .filter(|fs| {
            let hit = keys.contains(&fs.name);
            if is_omit { !hit } else { hit }
        })
        .cloned()
        .collect();
    CtSchema { root: base.root, fields: Arc::from(fields) }
}

pub fn mode_to_u8(mode: Mode) -> u8 {
    match mode {
        Mode::Default | Mode::In => 0,
        Mode::Inout => 1,
        Mode::Out => 2,
        Mode::Move => 3,
    }
}

pub fn u8_to_mode(mode: u8) -> Mode {
    match mode {
        1 => Mode::Inout,
        2 => Mode::Out,
        3 => Mode::Move,
        _ => Mode::In,
    }
}

pub fn field_from_spec(fs: &CtFieldSpec) -> crate::types::header::Field {
    let (default, default_file, default_val) = match &fs.default {
        CtDefault::None => (None, None, None),
        CtDefault::Node { file, node } => (Some(*node), Some(*file), None),
        other => (None, None, Some(other.clone())),
    };
    crate::types::header::Field {
        name: fs.name,
        ty: fs.ty,
        default,
        default_file,
        default_val,
        compile_time: false,
        using: false,
        private: fs.visibility != CtVisibility::Public,
        visibility: fs.visibility,
        mode: u8_to_mode(fs.mode),
        binding: None,
    }
}
