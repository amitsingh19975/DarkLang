//! Traits (frontend-syntax.md section 20): what a trait asks of a type, as a list of registrations.
//!
//! A trait is a compile-time function of the flavour `fn.trait` that registers requirements in its context `Requires($T)`
//! (`core/trait.dk`): `r.method("bark", fn() -> str)`, `r.field("name", str)`, `r.extends(Named)`,
//! `r.require(intSpec(T).bits >= 8, "why")`, `r.provide("describe", ...)`. `Name :: trait: A, B { ... }` is sugar for one:
//! a member with no body is `r.method` (with `self`) or `r.function`, one with a body `r.provide`, `Wide: type`
//! `r.assocType`, each trait after `:` `r.extends`. Both forms are read into the same registrations ([`Reg`]), and one
//! function ([`assemble`]) makes the trait's header from them, flattened through the traits it refines.
//!
//! The registrations are run in two modes. *Collect* (here, once per trait): each call is recorded; a statement that needs a
//! concrete subject (a loop over its fields) stops collection, and the trait is not `complete`. *Check* (per type: the
//! checker's `satisfies`, and an `extend T: Tr` declaration's [`conforms`]): each requirement is asked of the type, each
//! `require` folded with the subject bound to it.

use dark_lang_common::value_store::IdentifierId;

use super::header::{Header, string_of};
use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Flavour};

/// A trait's header: the traits it refines and, flattened through them, what a satisfying type must have.
#[derive(Debug)]
pub struct TraitHeader {
    pub supers: Vec<EntityId>,
    /// Members it must have (each once, from the trait that first asks), minus what is provided.
    pub required: Vec<Requirement>,
    /// Members every satisfier gets (a body in the sugar, `r.provide`).
    pub provided: Vec<IdentifierId>,
    /// `r.field(name, T)`: a field it must have, with its type as written (folded with the subject bound).
    pub fields: Vec<(IdentifierId, NodeId, EntityId)>,
    /// `r.op(+, sig)`: operators it must have an overload of, by spelling.
    pub ops: Vec<IdentifierId>,
    /// `r.require(c, why)`: conditions the subject must meet.
    pub conditions: Vec<Condition>,
    /// Collection went to the end of the body (no step needed a concrete subject): only then can a generic body rely on
    /// the list being all there is.
    pub complete: bool,
}

/// A member a trait asks for: its name, what it is, the trait that declares it, and its declaration there (for a stub).
#[derive(Debug, Clone, Copy)]
pub struct Requirement {
    pub name: IdentifierId,
    pub kind: ReqKind,
    pub of: EntityId,
    pub node: NodeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReqKind {
    /// A function with a receiver (`r.method`, `fn(self, ...)` in the sugar).
    Method,
    /// A function with none (`r.function`).
    Function,
    /// An associated type (`r.assocType`, `Wide: type`): not checked yet.
    AssocType,
}

/// `r.require(c, why)`: the condition as written, the subject's name in it (`T`, `Self`), the trait that declares it.
#[derive(Debug, Clone)]
pub struct Condition {
    pub node: NodeId,
    pub subject: IdentifierId,
    pub why: String,
    pub of: EntityId,
}

/// One registration: what a `Requires` call (or a member of the sugar) records.
enum Reg {
    Required(Requirement),
    Provide(IdentifierId),
    Field(IdentifierId, NodeId),
    Op(IdentifierId),
    Extends(EntityId),
    Require(NodeId, String),
    /// A step that needs a concrete subject: collection stops there.
    Stop,
}

/// Whether `e` is a trait: the sugar's, or an `fn.trait`.
pub fn is_trait(kind: EntityKind) -> bool {
    matches!(kind, EntityKind::Trait | EntityKind::Function(Flavour::Trait))
}

/// The trait a folded value names: a `trait { }` (a type) or an `fn.trait` (a function).
fn trait_named(f: &Folder<'_>, v: &CtValue) -> Option<EntityId> {
    let e = match v {
        CtValue::Type(t) => match f.s.types.get(*t) {
            Type::Nominal { entity, .. } => *entity,
            _ => return None,
        },
        CtValue::Function(e) => *e,
        _ => return None,
    };
    is_trait(f.s.entities.get(e).kind).then_some(e)
}

/// The traits listed after `:` (`trait: Eq, Hash`, `extend T: Eq`); a name that is no trait is reported (E309) and left
/// out.
pub(super) fn supers(f: &mut Folder<'_>, env: &Env, list: NodeId) -> Result<Vec<EntityId>, Stop> {
    let tree = f.tree(env.file);
    if tree.kind(list) != K::Supers {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in tree.nodes(list) {
        let at = tree.span(item).start_index();
        let named = match f.fold(env, item) {
            Ok(v) => trait_named(f, &v),
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => None,
        };
        match named {
            Some(t) if !out.contains(&t) => out.push(t),
            Some(_) => {}
            None => {
                let text = crate::report::source_text(f.tokens(env.file), at, tree.span(item).end_index());
                f.problems.push(Located { file: env.file, at, problem: Problem::NotATrait(text) });
            }
        }
    }
    Ok(out)
}

/// `Ord :: trait: Eq, Hash where c { members }`: the sugar, read into the registrations an `fn.trait` would make.
pub(super) fn sugar(f: &mut Folder<'_>, e: EntityId, env: &Env, value: NodeId) -> Result<Header, Stop> {
    let tree = f.tree(env.file);
    if tree.kind(value) != K::Trait {
        return Ok(Header::None);
    }
    let mut regs: Vec<Reg> = supers(f, env, tree.child(value, 2))?.into_iter().map(Reg::Extends).collect();
    for m in tree.nodes(value).skip(4) {
        match tree.kind(m) {
            // `area :: fn(self) -> f64` (`r.method`), `zero :: fn() -> Self` (`r.function`), a body (`r.provide`)
            K::Const => {
                let name = tree.child(m, 1);
                if tree.kind(name) != K::Name {
                    continue;
                }
                let name = f.ident(env.file, name).0;
                let v = tree.child(m, 3);
                if tree.kind(v) != K::Fn || tree.kind(tree.child(v, 4)) != K::None {
                    regs.push(Reg::Provide(name));
                    continue;
                }
                let receiver = tree
                    .nodes(tree.child(v, 1))
                    .next()
                    .is_some_and(|p| tree.kind(p) == K::Param && f.ident(env.file, tree.child(p, 2)).0 == f.s.common.self_);
                let kind = if receiver { ReqKind::Method } else { ReqKind::Function };
                regs.push(Reg::Required(Requirement { name, kind, of: e, node: m }));
            }
            // `Wide: type` (`r.assocType`)
            K::Var if tree.kind(tree.child(m, 3)) == K::None => {
                let name = tree.child(m, 1);
                if tree.kind(name) == K::Name {
                    let name = f.ident(env.file, name).0;
                    regs.push(Reg::Required(Requirement { name, kind: ReqKind::AssocType, of: e, node: m }));
                }
            }
            _ => {}
        }
    }
    assemble(f, e, regs, f.s.common.self_type)
}

/// `Bark :: fn.trait(r: Requires($T)) { r.method("bark", fn() -> str) ... }`: its body run in collect mode, each `r.x(...)`
/// call a registration. A statement of any other kind (a loop over the subject's fields) needs a concrete subject: what was
/// registered before it is kept and the trait is not `complete`.
pub(super) fn builder(f: &mut Folder<'_>, e: EntityId, env: &Env, func: NodeId) -> Result<Header, Stop> {
    let tree = f.tree(env.file);
    let c = &f.s.common;
    // `r: Requires($T)`: the context's name, and the subject's
    let Some(first) = tree.nodes(tree.child(func, 1)).next() else { return Ok(Header::None) };
    let r = f.ident(env.file, tree.child(first, 2)).0;
    let subject = binder_in(tree, tree.child(first, 3)).map_or(c.self_type, |b| f.ident(env.file, b).0);
    let body = tree.child(func, 4);
    if tree.kind(body) != K::Block {
        return Ok(Header::None);
    }
    let mut regs = Vec::new();
    for st in tree.nodes(body) {
        let call = if tree.kind(st) == K::Discard { tree.child(st, 0) } else { st };
        // a function written in the body (what `r.provide` names): not a registration
        if matches!(tree.kind(st), K::Const) {
            continue;
        }
        let callee = tree.child(call, 0);
        let registration = tree.kind(call) == K::Call
            && tree.kind(callee) == K::Member
            && tree.kind(tree.child(callee, 0)) == K::Name
            && f.ident(env.file, tree.child(callee, 0)).0 == r;
        if !registration {
            regs.push(Reg::Stop);
            break;
        }
        let what = f.s.stores.identifiers().get(f.ident(env.file, tree.child(callee, 1)).0).to_string();
        let args: Vec<NodeId> = tree.nodes(call).skip(1).map(|a| if tree.kind(a) == K::NamedArg { tree.child(a, 1) } else { a }).collect();
        let name = |f: &Folder<'_>, i: usize| -> Result<Option<IdentifierId>, Stop> {
            match args.get(i) {
                Some(&a) => Ok(string_of(f, env, a)?.map(|s| f.s.stores.identifiers().intern(&s))),
                None => Ok(None),
            }
        };
        let reg = match what.as_str() {
            "method" | "function" => name(f, 0)?.map(|n| {
                let kind = if what == "method" { ReqKind::Method } else { ReqKind::Function };
                Reg::Required(Requirement { name: n, kind, of: e, node: call })
            }),
            "assocType" => name(f, 0)?.map(|n| Reg::Required(Requirement { name: n, kind: ReqKind::AssocType, of: e, node: call })),
            "field" => match (name(f, 0)?, args.get(1)) {
                (Some(n), Some(&ty)) => Some(Reg::Field(n, ty)),
                _ => None,
            },
            "op" => args.first().map(|&a| {
                let span = tree.span(a);
                let text = crate::report::source_text(f.tokens(env.file), span.start_index(), span.end_index());
                Reg::Op(f.s.stores.identifiers().intern(text.trim_matches('"')))
            }),
            "extends" => match args.first() {
                Some(&a) => match f.fold(env, a) {
                    Ok(v) => trait_named(f, &v).map(Reg::Extends),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => None,
                },
                None => None,
            },
            "require" => match (args.first(), args.get(1)) {
                (Some(&cond), Some(&why)) => Some(Reg::Require(cond, string_of(f, env, why)?.unwrap_or_default())),
                (Some(&cond), None) => Some(Reg::Require(cond, String::new())),
                _ => None,
            },
            "provide" => name(f, 0)?.map(Reg::Provide),
            // `r.hasDrop()`: what satisfies it is a `@drop` function (section 26), not checked yet
            "hasDrop" => None,
            _ => Some(Reg::Stop),
        };
        match reg {
            Some(Reg::Stop) => {
                regs.push(Reg::Stop);
                break;
            }
            Some(reg) => regs.push(reg),
            None => {
                let at = tree.span(call).start_index();
                let p = Problem::NotBuiltYet("a `Requires` call with arguments it doesn't take");
                f.problems.push(Located { file: env.file, at, problem: p });
            }
        }
    }
    assemble(f, e, regs, subject)
}

/// The `$T` written in a parameter's type (`Requires($T)`).
fn binder_in(tree: &crate::syntax::Tree, n: NodeId) -> Option<NodeId> {
    if tree.kind(n) == K::Binder {
        return Some(tree.child(n, 0));
    }
    tree.nodes(n).find_map(|c| binder_in(tree, c))
}

/// A trait's header from its registrations, with what the traits it refines register merged in (each once). A trait that
/// refines itself, through others or not, waits on its own header: the cycle is reported as such (E264).
fn assemble(f: &mut Folder<'_>, e: EntityId, regs: Vec<Reg>, subject: IdentifierId) -> Result<Header, Stop> {
    let mut h = TraitHeader {
        supers: Vec::new(),
        required: Vec::new(),
        provided: Vec::new(),
        fields: Vec::new(),
        ops: Vec::new(),
        conditions: Vec::new(),
        complete: true,
    };
    for reg in regs {
        match reg {
            Reg::Required(r) if !h.required.iter().any(|q| q.name == r.name) => h.required.push(r),
            Reg::Required(_) => {}
            Reg::Provide(n) if !h.provided.contains(&n) => h.provided.push(n),
            Reg::Provide(_) => {}
            Reg::Field(n, ty) => h.fields.push((n, ty, e)),
            Reg::Op(op) if !h.ops.contains(&op) => h.ops.push(op),
            Reg::Op(_) => {}
            Reg::Extends(t) if !h.supers.contains(&t) => h.supers.push(t),
            Reg::Extends(_) => {}
            Reg::Require(node, why) => h.conditions.push(Condition { node, subject, why, of: e }),
            Reg::Stop => h.complete = false,
        }
    }
    for &s in &h.supers.clone() {
        let Header::Trait(sh) = f.header(s)? else { continue };
        for r in &sh.required {
            if !h.required.iter().any(|q| q.name == r.name) {
                h.required.push(*r);
            }
        }
        for &p in &sh.provided {
            if !h.provided.contains(&p) {
                h.provided.push(p);
            }
        }
        h.fields.extend(sh.fields.iter().copied());
        for &op in &sh.ops {
            if !h.ops.contains(&op) {
                h.ops.push(op);
            }
        }
        h.conditions.extend(sh.conditions.iter().cloned());
        h.complete &= sh.complete;
    }
    // what a refining trait provides answers what a trait it refines requires
    h.required.retain(|r| !h.provided.contains(&r.name));
    Ok(Header::Trait(h))
}

/// The name a trait calls its subject: `T` of `fn.trait(r: Requires($T))`, `Self` in the sugar.
pub fn subject_of(f: &Folder<'_>, tr: EntityId) -> IdentifierId {
    let entity = f.s.entities.get(tr);
    if entity.kind != EntityKind::Function(Flavour::Trait) {
        return f.s.common.self_type;
    }
    let tree = f.s.sources.tree(entity.file);
    let func = tree.child(entity.node, 3);
    tree.nodes(tree.child(func, 1))
        .next()
        .and_then(|p| binder_in(tree, tree.child(p, 3)))
        .map_or(f.s.common.self_type, |b| f.ident(entity.file, b).0)
}

/// `require` conditions of `h` that `t` doesn't meet: each one's reason. Folded with the subject's name bound to `t`, in
/// the trait's file; one that can't be folded counts as met (its trait's check reports it).
pub fn failed_conditions(f: &mut Folder<'_>, h: &TraitHeader, t: TypeId) -> Result<Vec<String>, Stop> {
    let mut out = Vec::new();
    for c in &h.conditions {
        let file = f.s.entities.get(c.of).file;
        let mut env = Env::new(file);
        env.bind(c.subject, CtValue::Type(t));
        match f.fold(&env, c.node) {
            Ok(CtValue::Bool(false)) => out.push(if c.why.is_empty() { "a `require` condition".to_owned() } else { c.why.clone() }),
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(out)
}

/// Whether the struct `t` has a field `name` of the type written at `ty` (folded with the subject bound to `t`).
pub fn has_field(f: &mut Folder<'_>, t: TypeId, name: IdentifierId, ty: NodeId, subject: IdentifierId, file: crate::ids::FileId) -> Result<bool, Stop> {
    let Type::Nominal { entity, args } = f.s.types.get(t).clone() else { return Ok(false) };
    let Header::Record(rec) = f.header(entity)? else { return Ok(false) };
    let Some(field) = rec.fields.iter().find(|fl| fl.name == name) else { return Ok(false) };
    let mut env = Env::new(file);
    env.bind(subject, CtValue::Type(t));
    let want = match f.ty(&env, ty) {
        Ok(w) => w,
        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
        Err(_) => return Ok(true),
    };
    Ok(crate::types::subst::subst(f.s, field.ty, entity, &args) == want)
}

/// A required member as the declaration to write: the sugar's as the trait writes it (`area :: fn(self) -> f64`), a
/// registration's from its name and signature (`r.method("bark", fn() -> i32)` is `bark :: fn(self) -> i32`).
fn stub(f: &Folder<'_>, r: &Requirement) -> String {
    let s = f.s;
    let file = s.entities.get(r.of).file;
    let (t, toks) = (s.sources.tree(file), s.sources.lexed(file));
    let text = |n: NodeId| {
        let span = t.span(n);
        crate::report::source_text(toks, span.start_index(), span.end_index())
    };
    let name = s.stores.identifiers().get(r.name);
    if t.kind(r.node) != K::Call {
        return text(r.node);
    }
    if r.kind == ReqKind::AssocType {
        return format!("{name} :: <a type>");
    }
    let sig = t.nodes(r.node).nth(2).map(|n| text(n)).unwrap_or_else(|| "fn()".to_owned());
    if r.kind != ReqKind::Method {
        return format!("{name} :: {sig}");
    }
    // the receiver first: `fn() -> R` is `fn(self) -> R`, `fn(x: A)` is `fn(self, x: A)`
    let sig = match sig.strip_prefix("fn(") {
        Some(rest) if rest.starts_with(')') => format!("fn(self{rest}"),
        Some(rest) => format!("fn(self, {rest}"),
        None => sig,
    };
    format!("{name} :: {sig}")
}

/// `extend T: A, B { members }`: each member the traits (and the traits they refine) require and don't provide is written in
/// the block, each field they ask for is the type's, and each `require` holds for it; what is missing is reported at the
/// block, with a stub for each (E310).
pub(super) fn conforms(f: &mut Folder<'_>, env: &Env, ext: NodeId, target: TypeId, traits: &[EntityId]) -> Result<(), Stop> {
    let tree = f.tree(env.file);
    let written: Vec<IdentifierId> = tree
        .nodes(ext)
        .skip(3)
        .filter(|&m| matches!(tree.kind(m), K::Const | K::Var) && tree.kind(tree.child(m, 1)) == K::Name)
        .map(|m| f.ident(env.file, tree.child(m, 1)).0)
        .collect();
    for &tr in traits {
        let Header::Trait(h) = f.header(tr)? else { continue };
        let s = f.s;
        let missing: Vec<Requirement> = h.required.iter().filter(|r| !written.contains(&r.name)).copied().collect();
        let names: Vec<String> = missing.iter().map(|r| s.stores.identifiers().get(r.name).to_string()).collect();
        let stubs: Vec<String> = missing.iter().map(|r| stub(f, r)).collect();
        let mut fields = Vec::new();
        for &(name, ty, owner) in &h.fields {
            let file = s.entities.get(owner).file;
            let subject = subject_of(f, owner);
            if !has_field(f, target, name, ty, subject, file)? {
                let field = s.stores.identifiers().get(name).to_string();
                let (t, toks) = (s.sources.tree(file), s.sources.lexed(file));
                let span = t.span(ty);
                fields.push(format!("{field}: {}", crate::report::source_text(toks, span.start_index(), span.end_index())));
            }
        }
        let unmet = failed_conditions(f, h, target)?;
        if names.is_empty() && fields.is_empty() && unmet.is_empty() {
            continue;
        }
        let tr_name = s.entities.get(tr).name.map(|n| s.stores.identifiers().get(n).to_string()).unwrap_or_default();
        let ty = crate::types::display::name(s, target);
        let at = tree.span(ext).start_index();
        f.problems.push(Located { file: env.file, at, problem: Problem::MissingMembers { ty, tr: tr_name, names, stubs, fields, unmet } });
    }
    Ok(())
}
