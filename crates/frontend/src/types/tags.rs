//! Checks the `#[...]` marks on a declaration: each names a **tag** (`route :: tag(Route)`) or a meta function, and its
//! arguments are those of what it was declared with.
//!
//! A tag takes what its declaration says: nothing (`tag()`), the fields of a struct (`tag(Route)`), a `Schema`'s or a
//! struct's fields spread (`tag(..fieldsOf(Route))`), or one value of another type (`tag(str)`). A meta function takes its
//! parameters after the event. Arguments are compile-time values, matched by position and then by name.

use smallvec::SmallVec;

use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::{CtDefault, CtValue};
use dark_lang_common::index::Index as _;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, lookup};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};

/// One thing a mark can be given: a field of its schema, or a parameter.
struct Slot {
    /// None for the value of a tag of a type that is no struct.
    name: Option<dark_lang_common::value_store::IdentifierId>,
    ty: TypeId,
    required: bool,
}

/// Checks every mark inside the declaration at `n` of `env.file`, those on its fields, variants and parameters included
/// (not those in its body, or on the members of an `extend`, which are declarations of their own).
pub(crate) fn check(f: &mut Folder<'_>, env: &Env, n: NodeId, entity: EntityId) -> Result<(), Stop> {
    // a tag's own declaration: what it says it takes must make sense too (one that doesn't is told where it is used)
    if let Err(stop @ Stop::Wait(_)) = tag_slots(f, entity) {
        return Err(stop);
    }
    let tree = f.tree(env.file);
    let mut pending: SmallVec<[NodeId; 16]> = SmallVec::new();
    pending.push(n);
    let mut marks: SmallVec<[NodeId; 4]> = SmallVec::new();
    while let Some(node) = pending.pop() {
        match tree.kind(node) {
            K::MetaAttrs => marks.extend(tree.nodes(node)),
            K::Block | K::ExprBody => {}
            K::Const if node != n => {}
            _ => pending.extend(tree.nodes(node)),
        }
    }
    let mut wrong: Vec<(NodeId, String)> = Vec::new();
    for mark in marks.into_iter().rev() {
        check_mark(f, env, mark, &mut wrong)?;
    }
    // (said once all of it is known: a wait starts over)
    for (node, what) in wrong {
        let at = f.tree(env.file).span(node).start_index();
        f.problems.push(Located { file: env.file, at, node: Some(node), problem: Problem::Tag { what } });
    }
    Ok(())
}

/// The declaration a name or a `module.name` path means, seen from `env.file`. Looked up only: nothing is folded, so
/// asking about a constant that turns out to be no tag changes nothing about it.
fn named(f: &mut Folder<'_>, env: &Env, path: NodeId) -> Result<Option<EntityId>, Stop> {
    let tree = f.tree(env.file);
    let (file, name): (FileId, NodeId) = match tree.kind(path) {
        K::Name => (env.file, path),
        K::Member => match named(f, env, tree.child(path, 0))? {
            Some(module) => match f.s.entities.get(module).kind {
                EntityKind::Import(Import::Module(file)) => (file, tree.child(path, 1)),
                _ => return Ok(None),
            },
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let Some(at) = tree.token(name) else { return Ok(None) };
    let id = f.tokens(env.file).get_identifier(at);
    match lookup(&f.s.sources, &f.s.entities, file, id) {
        Lookup::Found(ids) if ids.len() == 1 => Ok(Some(ids[0])),
        Lookup::Wait(file) => Err(f.wait_declared(file)),
        _ => Ok(None),
    }
}

/// The text of the name or path `n` as written.
fn written(f: &Folder<'_>, file: FileId, n: NodeId) -> String {
    let tree = f.tree(file);
    let text = |n: NodeId| tree.token(n).map(|t| f.tokens(file).get_token_text(t).to_string()).unwrap_or_default();
    match tree.kind(n) {
        K::Member => format!("{}.{}", written(f, file, tree.child(n, 0)), text(tree.child(n, 1))),
        _ => text(n),
    }
}

/// Whether the constant `entity` declares a tag (`x :: tag(...)`), after checking what it says the tag takes. Such a
/// constant has no value of its own to compute.
pub(crate) fn declares_tag(f: &mut Folder<'_>, entity: EntityId) -> Result<bool, Stop> {
    Ok(tag_slots(f, entity)?.is_some())
}

/// The key a reflected member carries the struct it is a field of by. Only the members of a struct with something to say
/// of its fields ([`fields_have_notes`]) carry it: look-alike structs otherwise share one description of their members.
pub(crate) const OWNER: &str = "@owner";
/// The key a tag's value carries its declaration by.
const DECLARATION: &str = "@tag";

/// Whether a field of the struct `entity` is marked, has a default or has a `///` comment.
pub(crate) fn fields_have_notes(s: &crate::session::Session, entity: EntityId) -> bool {
    let decl = *s.entities.get(entity);
    let tree = s.sources.tree(decl.file);
    let tokens = s.sources.lexed(decl.file);
    let mut pending: SmallVec<[NodeId; 16]> = smallvec::smallvec![decl.node];
    while let Some(node) = pending.pop() {
        if !matches!(tree.kind(node), K::Field | K::UsingField) {
            pending.extend(tree.nodes(node));
            continue;
        }
        let attrs = tree.child(node, 0);
        if tree.kind(tree.child(node, 3)) != K::None
            || (tree.kind(attrs) == K::Attrs && tree.nodes(attrs).any(|a| tree.kind(a) == K::MetaAttrs))
            || crate::doc::extract::extract_node_doc(tokens, tree, &s.common, None, node).is_some()
        {
            return true;
        }
    }
    false
}

/// The header of the tag constant `entity`: a value of type `Tag(T)` that says which tag it is, so `member.tag(x)` can
/// look for it.
pub(crate) fn tag_constant(f: &mut Folder<'_>, entity: EntityId) -> Result<Header, Stop> {
    let payload = payload_type(f, entity)?.unwrap_or_else(|| f.s.types.unit());
    if let Some(tag) = f.s.well_known.meta.tag_type {
        let args = [CtValue::Type(payload)];
        let ty = f.s.types.intern(Type::Nominal { entity: tag, args: args.into_iter().collect() });
        f.s.entities.set_const_type(entity, ty);
    }
    let key = f.s.stores.identifiers().intern(DECLARATION);
    let value = [(key, CtValue::Int(entity.index() as i128))];
    Ok(Header::Constant(CtValue::Record(std::sync::Arc::from(value))))
}

/// The one type a tag's arguments make: `T` of `tag(T)` and of `tag(..fieldsOf(T))`; none for `tag()` and for a spread of
/// a schema that is no struct's.
fn payload_type(f: &mut Folder<'_>, entity: EntityId) -> Result<Option<TypeId>, Stop> {
    let decl = *f.s.entities.get(entity);
    let env = Env::new(decl.file);
    let tree = f.tree(decl.file);
    let value = tree.child(decl.node, 3);
    let Some(payload) = tree.nodes(value).nth(1) else { return Ok(None) };
    if tree.kind(payload) == K::ArgSplice {
        return Ok(f.fold_schema(&env, tree.child(payload, 0))?.root);
    }
    Ok(Some(f.ty(&env, payload)?))
}

/// The compile-time methods of a reflected struct field (`Member.tag`, `Member.defaultValue`, `Member.doc`). None when
/// `record` is no such member, or `method` is another's.
/// Session-level cache key for `Member.doc()`, `Member.defaultValue(T)`, and `Member.tag(Tag)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemberMetaKey {
    Doc(EntityId, dark_lang_common::value_store::IdentifierId),
    DefaultValue(EntityId, dark_lang_common::value_store::IdentifierId, TypeId),
    Tag(EntityId, dark_lang_common::value_store::IdentifierId, EntityId),
}

/// Evaluates `m.tag(t)`, `m.defaultValue(T)`, or `m.doc()` on a compile-time `Member` record.
pub(crate) fn member_method(
    f: &mut Folder<'_>,
    record: &[(dark_lang_common::value_store::IdentifierId, CtValue)],
    method: &str,
    args: &[CtValue],
) -> Result<Option<CtValue>, Stop> {
    let get = |f: &Folder<'_>, key: &str| record.iter().find(|(k, _)| f.text(*k) == key).map(|(_, v)| v);
    let (Some(CtValue::Bytes(name)), Some(CtValue::Int(_))) = (get(f, "name"), get(f, "offset")) else {
        return Ok(None);
    };
    let Some(CtValue::Int(owner_raw)) = get(f, OWNER) else {
        // a member with nothing said of it: no mark, default or comment to find
        let Some(option) = f.s.well_known.option else { return Err(Stop::Failed) };
        return Ok(match method {
            "doc" => Some(CtValue::Bytes(std::sync::Arc::from(&b""[..]))),
            "tag" | "defaultValue" => Some(CtValue::Variant { ty: option, index: 0 }),
            _ => None,
        });
    };
    let owner_id = EntityId::new(*owner_raw as i32);
    let Ok(name_str) = std::str::from_utf8(name) else {
        return Ok(None);
    };
    let field_ident = f.s.stores.identifiers().intern(name_str);

    // Check O(1) session cache before touching the CST or folding anything.
    let cache_key = match (method, args) {
        ("doc", []) => Some(MemberMetaKey::Doc(owner_id, field_ident)),
        ("defaultValue", [CtValue::Type(ty)]) => {
            Some(MemberMetaKey::DefaultValue(owner_id, field_ident, *ty))
        }
        ("tag", [CtValue::Record(tag)]) => tag
            .iter()
            .find(|(k, _)| f.text(*k) == DECLARATION)
            .and_then(|(_, v)| match v {
                CtValue::Int(id) => Some(MemberMetaKey::Tag(owner_id, field_ident, EntityId::new(*id as i32))),
                _ => None,
            }),
        _ => None,
    };
    if let Some(key) = cache_key
        && let Some(cached) = f.s.member_meta_ct.get(&key)
    {
        return Ok(Some(cached.value().clone()));
    }

    let owner = *f.s.entities.get(owner_id);
    let tree = f.tree(owner.file);
    // O(1) cached `field_ident -> CST NodeId` map per struct (built once in O(N) instead of O(N^2) DFS).
    let field_map = if let Some(existing) = f.s.member_field_nodes.get(&owner_id) {
        std::sync::Arc::clone(existing.value())
    } else {
        let mut map = dark_lang_adt::map::FastMap::default();
        let mut pending: SmallVec<[NodeId; 16]> = smallvec::smallvec![owner.node];
        let tokens = f.tokens(owner.file);
        while let Some(node) = pending.pop() {
            if matches!(tree.kind(node), K::Field | K::UsingField) {
                if let Some(tok) = tree.token(tree.child(node, 1)) {
                    map.insert(tokens.get_identifier(tok), node);
                }
            } else {
                pending.extend(tree.nodes(node));
            }
        }
        let arc = std::sync::Arc::new(map);
        f.s.member_field_nodes.insert(owner_id, std::sync::Arc::clone(&arc));
        arc
    };
    let Some(&field) = field_map.get(&field_ident) else {
        return Ok(None);
    };
    let env = Env::new(owner.file);
    let Some(option) = f.s.well_known.option else { return Err(Stop::Failed) };
    let some = |value: CtValue| CtValue::VariantOf { ty: option, index: 1, payload: std::sync::Arc::from([value]) };
    let none = CtValue::Variant { ty: option, index: 0 };
    let result = match (method, args) {
        ("doc", []) => {
            let text = crate::doc::extract::extract_node_doc(f.tokens(owner.file), tree, &f.s.common, None, field)
                .map(|block| block.raw_markdown.trim().to_owned())
                .unwrap_or_default();
            Some(CtValue::Bytes(std::sync::Arc::from(text.as_bytes())))
        }
        ("defaultValue", [CtValue::Type(ty)]) => {
            let written = tree.child(field, 3);
            if tree.kind(written) == K::None {
                Some(none)
            } else {
                Some(some(value_of(f, &env, written, *ty)?))
            }
        }
        ("tag", [CtValue::Record(tag)]) => {
            let Some((_, CtValue::Int(tag))) = tag.iter().find(|(k, _)| f.text(*k) == DECLARATION) else {
                return Ok(None);
            };
            let tag = EntityId::new(*tag as i32);
            let attrs = tree.child(field, 0);
            if tree.kind(attrs) != K::Attrs {
                Some(none)
            } else {
                let mut found = None;
                'outer: for group in tree.nodes(attrs).filter(|&g| tree.kind(g) == K::MetaAttrs) {
                    for mark in tree.nodes(group) {
                        let path = if tree.kind(mark) == K::Call { tree.child(mark, 0) } else { mark };
                        if named(f, &env, path)? == Some(tag) {
                            found = payload(f, &env, tag, mark)?.map(some);
                            break 'outer;
                        }
                    }
                }
                Some(found.unwrap_or(none))
            }
        }
        _ => None,
    };
    if let (Some(key), Some(val)) = (cache_key, &result) {
        f.s.member_meta_ct.insert(key, val.clone());
    }
    Ok(result)
}

/// `written` computed as a value of type `ty`: a `T` written for an `Option(T)` is its `.some`, as it is in code.
fn value_of(f: &mut Folder<'_>, env: &Env, written: NodeId, ty: TypeId) -> Result<CtValue, Stop> {
    let option = f.s.well_known.option;
    let inner = match f.s.types.get(ty) {
        Type::Nominal { entity, args } if Some(*entity) == option => match args.first() {
            Some(CtValue::Type(inner)) => Some(*inner),
            _ => None,
        },
        _ => None,
    };
    let value = f.fold_expected(env, written, Some(ty))?;
    if inner.is_none() {
        return completed(f, value, ty, 0);
    }
    let (Some(option), Some(_)) = (option, inner) else { return Ok(value) };
    Ok(match value {
        CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. } if ty == option => value,
        // `.none` and `.some(x)` written by name
        CtValue::Member(_) => value,
        other => CtValue::VariantOf { ty: option, index: 1, payload: std::sync::Arc::from([other]) },
    })
}

/// `value` as a whole value of type `ty`: a record with every field of its struct, those left out at their defaults, and
/// a `T` where an `Option(T)` goes wrapped, however deep. What a field has no default for, or a generic struct, is left.
pub(crate) fn completed(f: &mut Folder<'_>, value: CtValue, ty: TypeId, depth: u32) -> Result<CtValue, Stop> {
    let Type::Nominal { entity, args } = f.s.types.get(ty) else { return Ok(value) };
    let (entity, args) = (*entity, args.clone());
    if depth > 16 {
        return Ok(value);
    }
    if Some(entity) == f.s.well_known.option {
        let Some(CtValue::Type(inner)) = args.first() else { return Ok(value) };
        return Ok(match value {
            CtValue::Variant { .. } | CtValue::Member(_) => value,
            CtValue::VariantOf { ty, index, payload } => {
                let payload: Vec<CtValue> =
                    payload.iter().map(|v| completed(f, v.clone(), *inner, depth + 1)).collect::<Result<_, _>>()?;
                CtValue::VariantOf { ty, index, payload: payload.into() }
            }
            other => {
                let other = completed(f, other, *inner, depth + 1)?;
                CtValue::VariantOf { ty: entity, index: 1, payload: std::sync::Arc::from([other]) }
            }
        });
    }
    let CtValue::Record(given) = value else { return Ok(value) };
    let keep = CtValue::Record(given.clone());
    if !args.is_empty() || f.s.entities.get(entity).kind != EntityKind::Struct {
        return Ok(keep);
    }
    let file = f.s.entities.get(entity).file;
    let Header::Record(header) = f.header(entity)? else { return Ok(keep) };
    let mut fields = Vec::with_capacity(header.fields.len());
    for field in header.fields.iter().filter(|field| !field.compile_time) {
        let value = match given.iter().find(|(name, _)| *name == field.name) {
            Some((_, value)) => value.clone(),
            None => match (field.default, &field.default_val) {
                (Some(written), _) => {
                    let env = Env::new(field.default_file.unwrap_or(file));
                    f.fold_expected(&env, written, Some(field.ty))?
                }
                (None, Some(CtDefault::Value(value))) => (**value).clone(),
                _ => return Ok(keep),
            },
        };
        fields.push((field.name, completed(f, value, field.ty, depth + 1)?));
    }
    Ok(CtValue::Record(fields.into()))
}

/// What the mark `mark` of the tag `tag` says: the tag's struct with the arguments in their fields and its defaults in
/// the rest, or the one value of a tag of another type; none where it has no such type.
fn payload(f: &mut Folder<'_>, env: &Env, tag: EntityId, mark: NodeId) -> Result<Option<CtValue>, Stop> {
    let Some(ty) = payload_type(f, tag)? else { return Ok(None) };
    let tree = f.tree(env.file);
    let args: SmallVec<[NodeId; 8]> =
        if tree.kind(mark) == K::Call { tree.nodes(mark).skip(1).collect() } else { SmallVec::new() };
    let is_struct = matches!(f.s.types.get(ty), Type::Nominal { entity, .. } if f.s.entities.get(*entity).kind == EntityKind::Struct)
        && Some(ty) != default_of(f, f.s.well_known.default_string)?;
    if !is_struct {
        return match args.first() {
            Some(&value) => Ok(Some(value_of(f, env, value, ty)?)),
            None => Ok(None),
        };
    }
    let at = f.tree(f.s.entities.get(tag).file).child(f.s.entities.get(tag).node, 3);
    let decl_env = Env::new(f.s.entities.get(tag).file);
    let schema = f.schema_from_type(&decl_env, at, ty)?;
    let mut values = Vec::with_capacity(schema.fields.len());
    for (i, field) in schema.fields.iter().enumerate() {
        let named_arg = args.iter().copied().find(|&a| {
            tree.kind(a) == K::NamedArg
                && tree.token(tree.child(a, 0)).is_some_and(|t| f.tokens(env.file).get_identifier(t) == field.name)
        });
        let by_position = args.get(i).copied().filter(|&a| tree.kind(a) != K::NamedArg);
        let value = match (named_arg, by_position) {
            (Some(a), _) => value_of(f, env, tree.child(a, 1), field.ty)?,
            (None, Some(a)) => value_of(f, env, a, field.ty)?,
            (None, None) => match &field.default {
                CtDefault::Node { file, node } => {
                    let written = Env::new(*file);
                    value_of(f, &written, *node, field.ty)?
                }
                CtDefault::None => return Ok(None),
                CtDefault::Value(value) => (**value).clone(),
                CtDefault::Code(_) => return Ok(None),
            },
        };
        values.push((field.name, value));
    }
    Ok(Some(completed(f, CtValue::Record(values.into()), ty, 0)?))
}

/// What the tag declared by the constant `entity` takes: `None` when it is no tag.
fn tag_slots(f: &mut Folder<'_>, entity: EntityId) -> Result<Option<SmallVec<[Slot; 8]>>, Stop> {
    let decl = *f.s.entities.get(entity);
    if decl.kind != EntityKind::Constant {
        return Ok(None);
    }
    let env = Env::new(decl.file);
    let tree = f.tree(decl.file);
    let value = tree.child(decl.node, 3);
    // (with no `tag` bound, a callee that resolves to nothing would otherwise match it)
    let Some(tag) = f.s.well_known.meta.tag else { return Ok(None) };
    if tree.kind(value) != K::Call || named(f, &env, tree.child(value, 0))? != Some(tag) {
        return Ok(None);
    }
    let Some(payload) = tree.nodes(value).nth(1) else { return Ok(Some(SmallVec::new())) };
    let spread = tree.kind(payload) == K::ArgSplice;
    let schema = if spread {
        f.fold_schema(&env, tree.child(payload, 0))?
    } else {
        let ty = f.ty(&env, payload)?;
        let is_struct = matches!(f.s.types.get(ty), Type::Nominal { entity, .. } if f.s.entities.get(*entity).kind == EntityKind::Struct);
        // a struct's fields are what is written; `str` and the like are one value
        if !is_struct || Some(ty) == default_of(f, f.s.well_known.default_string)? {
            return Ok(Some(std::iter::once(Slot { name: None, ty, required: true }).collect()));
        }
        f.schema_from_type(&env, payload, ty)?
    };
    Ok(Some(
        schema
            .fields
            .iter()
            .map(|field| Slot { name: Some(field.name), ty: field.ty, required: matches!(field.default, CtDefault::None) })
            .collect(),
    ))
}

/// The type a library binding for a literal's default names.
fn default_of(f: &mut Folder<'_>, binding: Option<EntityId>) -> Result<Option<TypeId>, Stop> {
    let Some(entity) = binding else { return Ok(None) };
    Ok(match f.header(entity)? {
        Header::Constant(CtValue::Type(ty)) => Some(*ty),
        _ => None,
    })
}

fn check_mark(f: &mut Folder<'_>, env: &Env, mark: NodeId, wrong: &mut Vec<(NodeId, String)>) -> Result<(), Stop> {
    let tree = f.tree(env.file);
    let call = tree.kind(mark) == K::Call;
    let path = if call { tree.child(mark, 0) } else { mark };
    let name = written(f, env.file, path);
    let Some(entity) = named(f, env, path)? else {
        wrong.push((mark, format!("no tag is named `{name}`")));
        return Ok(());
    };
    let slots = match f.s.entities.get(entity).kind {
        EntityKind::Function(_) => match f.header(entity)? {
            // a meta function: its parameters after the event
            Header::Function(h) => Some(
                h.params
                    .iter()
                    .skip(1)
                    .map(|p| Slot { name: Some(p.name), ty: p.ty, required: p.default.is_none() && p.default_val.is_none() })
                    .collect(),
            ),
            _ => None,
        },
        _ => match tag_slots(f, entity) {
            Ok(slots) => slots,
            Err(Stop::Failed) => {
                wrong.push((mark, format!("what `{name}` takes can't be worked out from its declaration")));
                return Ok(());
            }
            Err(stop) => return Err(stop),
        },
    };
    let Some(slots) = slots else {
        wrong.push((mark, format!("`{name}` is no tag: declare one with `{name} :: tag()`")));
        return Ok(());
    };
    let mut given: SmallVec<[bool; 8]> = smallvec::smallvec![false; slots.len()];
    let mut position = 0;
    for arg in tree.nodes(mark).skip(usize::from(call)).take(if call { usize::MAX } else { 0 }) {
        let (slot, value) = if tree.kind(arg) == K::NamedArg {
            let key = tree.child(arg, 0);
            let Some(at) = tree.token(key) else { continue };
            let id = f.tokens(env.file).get_identifier(at);
            let Some(slot) = slots.iter().position(|s| s.name == Some(id)) else {
                wrong.push((arg, format!("`{name}` takes no `{}`", written(f, env.file, key))));
                continue;
            };
            (slot, tree.child(arg, 1))
        } else {
            position += 1;
            if position > slots.len() {
                wrong.push((arg, format!("`{name}` takes {} argument(s)", slots.len())));
                continue;
            }
            (position - 1, arg)
        };
        if std::mem::replace(&mut given[slot], true) {
            wrong.push((arg, format!("this argument of `{name}` is given twice")));
            continue;
        }
        let expected = slots[slot].ty;
        let before = f.problems.len();
        match f.fold_expected(env, value, Some(expected)) {
            Ok(found) => {
                if !fits(f, &found, expected)? {
                    let ty = crate::types::display::name(f.s, expected);
                    wrong.push((value, format!("`{name}` takes a `{ty}` here")));
                }
            }
            // what folding it said stands
            Err(Stop::Failed) if f.problems.len() > before => {}
            Err(Stop::Failed) => wrong.push((value, format!("an argument of `{name}` is computed at compile time"))),
            Err(stop) => return Err(stop),
        }
    }
    for (slot, given) in slots.iter().zip(&given) {
        if slot.required && !given {
            let what = match slot.name {
                Some(id) => format!("`{}`", f.s.stores.identifiers().get(id)),
                None => "a value".to_owned(),
            };
            wrong.push((mark, format!("`{name}` needs {what}")));
        }
    }
    Ok(())
}

/// Whether a literal's kind suits the type wanted: only what is plainly wrong is refused (a string for a number), and the
/// rest is left to where the value is used.
fn fits(f: &mut Folder<'_>, value: &CtValue, ty: TypeId) -> Result<bool, Stop> {
    let string = default_of(f, f.s.well_known.default_string)?;
    let boolean = default_of(f, f.s.well_known.default_bool)?;
    let integer = matches!(f.s.types.get(ty), Type::Int { .. } | Type::Index { .. } | Type::Within { .. });
    let float = matches!(f.s.types.get(ty), Type::Float { .. });
    let (is_string, is_bool) = (Some(ty) == string, Some(ty) == boolean);
    Ok(match value {
        CtValue::Int(_) | CtValue::WideInt(_) => !is_string && !is_bool,
        CtValue::Bool(_) => !is_string && !integer && !float,
        CtValue::Bytes(_) => !is_bool && !integer && !float,
        CtValue::Float(_) | CtValue::Float128(_) => !is_string && !is_bool && !integer,
        _ => true,
    })
}
