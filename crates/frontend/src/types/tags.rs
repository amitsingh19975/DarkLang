//! Checks the `#[...]` marks on a declaration: each names a **tag** (`route :: tag(Route)`) or a meta function, and its
//! arguments are those of what it was declared with.
//!
//! A tag takes what its declaration says: nothing (`tag()`), the fields of a struct (`tag(Route)`), a `Schema`'s or a
//! struct's fields spread (`tag(..fieldsOf(Route))`), or one value of another type (`tag(str)`). A meta function takes its
//! parameters after the event. Arguments are compile-time values, matched by position and then by name.

use smallvec::SmallVec;

use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::{CtDefault, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, lookup_fast};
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
    match lookup_fast(&f.s.sources, &f.s.entities, file, id) {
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
        CtValue::Int(_) => !is_string && !is_bool,
        CtValue::Bool(_) => !is_string && !integer && !float,
        CtValue::Bytes(_) => !is_bool && !integer && !float,
        CtValue::Float(_) | CtValue::Float128(_) => !is_string && !is_bool && !integer,
        _ => true,
    })
}
