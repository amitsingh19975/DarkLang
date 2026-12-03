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

use super::header::{Generic, Header, Mode, string_of};
use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Flavour};

/// A trait's header: the traits it refines and, flattened through them, what a satisfying type must have.
#[derive(Debug)]
pub struct TraitHeader {
    /// Generic parameters of `Name :: trait($Tr: type) { ... }`.
    pub params: Vec<Generic>,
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
    /// `r.hasDrop()`: the type has a function marked `@drop` (section 26).
    pub has_drop: bool,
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
    HasDrop,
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
    let mut inner = env.clone();
    let (params, _) = super::header::generic_params(f, e, &mut inner, value)?;
    let mut regs: Vec<Reg> = supers(f, &inner, tree.child(value, 2))?.into_iter().map(Reg::Extends).collect();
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
    assemble(f, e, params, regs, f.s.common.self_type)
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
        let what_id = f.ident(env.file, tree.child(callee, 1)).0;
        let args: smallvec::SmallVec<[NodeId; 4]> = tree
            .nodes(call)
            .skip(1)
            .map(|a| if tree.kind(a) == K::NamedArg { tree.child(a, 1) } else { a })
            .collect();
        let name = |f: &Folder<'_>, i: usize| -> Result<Option<IdentifierId>, Stop> {
            match args.get(i) {
                Some(&a) => Ok(string_of(f, env, a)?.map(|s| f.s.stores.identifiers().intern(&s))),
                None => Ok(None),
            }
        };
        enum What {
            Method,
            Function,
            AssocType,
            Field,
            Op,
            Extends,
            Require,
            Provide,
            HasDrop,
            Stop,
        }
        let what = match f.s.stores.identifiers().get(what_id) {
            "method" => What::Method,
            "function" => What::Function,
            "assocType" => What::AssocType,
            "field" => What::Field,
            "op" => What::Op,
            "extends" => What::Extends,
            "require" => What::Require,
            "provide" => What::Provide,
            "hasDrop" => What::HasDrop,
            _ => What::Stop,
        };
        let reg = match what {
            What::Method | What::Function => name(f, 0)?.map(|n| {
                let kind = if matches!(what, What::Method) { ReqKind::Method } else { ReqKind::Function };
                Reg::Required(Requirement { name: n, kind, of: e, node: call })
            }),
            What::AssocType => name(f, 0)?.map(|n| Reg::Required(Requirement { name: n, kind: ReqKind::AssocType, of: e, node: call })),
            What::Field => match (name(f, 0)?, args.get(1)) {
                (Some(n), Some(&ty)) => Some(Reg::Field(n, ty)),
                _ => None,
            },
            What::Op => args.first().map(|&a| {
                let span = tree.span(a);
                let text = crate::report::source_text(f.tokens(env.file), span.start_index(), span.end_index());
                Reg::Op(f.s.stores.identifiers().intern(text.trim_matches('"')))
            }),
            What::Extends => match args.first() {
                Some(&a) => match f.fold(env, a) {
                    Ok(v) => trait_named(f, &v).map(Reg::Extends),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => None,
                },
                None => None,
            },
            What::Require => match (args.first(), args.get(1)) {
                (Some(&cond), Some(&why)) => Some(Reg::Require(cond, string_of(f, env, why)?.unwrap_or_default())),
                (Some(&cond), None) => Some(Reg::Require(cond, String::new())),
                _ => None,
            },
            What::Provide => name(f, 0)?.map(Reg::Provide),
            What::HasDrop => Some(Reg::HasDrop),
            What::Stop => Some(Reg::Stop),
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
    assemble(f, e, Vec::new(), regs, subject)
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
fn assemble(f: &mut Folder<'_>, e: EntityId, params: Vec<Generic>, regs: Vec<Reg>, subject: IdentifierId) -> Result<Header, Stop> {
    let mut h = TraitHeader {
        params,
        supers: Vec::new(),
        required: Vec::new(),
        provided: Vec::new(),
        fields: Vec::new(),
        ops: Vec::new(),
        conditions: Vec::new(),
        has_drop: false,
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
            Reg::HasDrop => h.has_drop = true,
            Reg::Stop => h.complete = false,
        }
    }
    for i in 0..h.supers.len() {
        let s = h.supers[i];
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
        h.has_drop |= sh.has_drop;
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
    let entity = match f.s.types.get(t) {
        Type::Nominal { entity, .. } => *entity,
        _ => return Ok(false),
    };
    let Header::Record(rec) = f.header(entity)? else { return Ok(false) };
    let Some(field) = rec.fields.iter().find(|fl| fl.name == name) else { return Ok(false) };
    let field_ty = field.ty;
    let mut env = Env::new(file);
    env.bind(subject, CtValue::Type(t));
    let want = match f.ty(&env, ty) {
        Ok(w) => w,
        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
        Err(_) => return Ok(true),
    };
    let actual = match f.s.types.get(t) {
        Type::Nominal { args, .. } if !args.is_empty() => crate::types::subst::subst(f.s, field_ty, entity, args),
        _ => field_ty,
    };
    Ok(actual == want)
}

/// A required member as the declaration to write: the sugar's as the trait writes it (`area :: fn(self) -> f64`), a
/// registration's from its name and signature (`r.method("bark", fn() -> i32)` is `bark :: fn(self) -> i32`).
fn stub(s: &crate::session::Session, r: &Requirement) -> String {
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
    let sig = t.nodes(r.node).nth(2).map(text).unwrap_or_else(|| "fn()".to_owned());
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

/// What a type lacks of a trait: empty when it satisfies it.
#[derive(Default)]
pub struct Lacks {
    /// Members it doesn't have, each as the declaration to write.
    pub members: Vec<(IdentifierId, String)>,
    /// Members it has with another signature: the name, what the trait asks, what it has.
    pub signatures: Vec<(IdentifierId, String, String)>,
    /// Fields it doesn't have: `name: T`.
    pub fields: Vec<String>,
    /// Operators with no overload for it.
    pub ops: Vec<String>,
    /// `require` reasons it fails.
    pub unmet: Vec<String>,
    /// It has no function marked `@drop`.
    pub drop: bool,
}

impl Lacks {
    pub fn is_empty(&self) -> bool {
        self.members.is_empty() && self.signatures.is_empty() && self.fields.is_empty() && self.ops.is_empty() && self.unmet.is_empty() && !self.drop
    }
}

/// Gathers every extension of `ty` visible from `from` whose members are relevant to `h` (with its unified
/// generic arguments and borrowed member slice), avoiding repeated import-graph scans, irrelevant extension
/// header builds, and redundant unifications across a trait's requirements.
fn matching_extensions<'a>(
    f: &mut Folder<'a>,
    from: crate::ids::FileId,
    ty: TypeId,
    h: &TraitHeader,
) -> Result<smallvec::SmallVec<[(smallvec::SmallVec<[CtValue; 2]>, &'a [(IdentifierId, EntityId)]); 4]>, Stop> {
    let s = f.s;
    let mut files: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::smallvec![from];
    if let Some(scope) = s.sources.get(from).scope.get() {
        files.extend(scope.globs().iter().copied());
        files.extend(scope.imported_modules().iter().copied());
    }
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    let mut out = smallvec::SmallVec::new();
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).scope.get() else { continue };
        for (ext, members) in scope.extensions() {
            if members.is_empty() {
                continue;
            }
            let relevant = members
                .iter()
                .any(|&(m, _)| h.required.iter().any(|r| r.name == m) || h.ops.contains(&m))
                || (h.has_drop
                    && members.iter().any(|&(_, e)| {
                        let entity = s.entities.get(e);
                        let tree = s.sources.tree(entity.file);
                        tree.attr(s.sources.lexed(entity.file), tree.child(entity.node, 0), s.common.drop)
                            .is_some()
                    }));
            if !relevant {
                continue;
            }
            let Header::Extension { target, binders, .. } = f.header(*ext)? else { continue };
            let mut binds: smallvec::SmallVec<[Option<CtValue>; 4]> = smallvec::SmallVec::from_elem(None, binders.len());
            if !crate::types::subst::unify(s, *target, ty, *ext, &mut binds) {
                continue;
            }
            let Some(args) = binds.into_iter().collect::<Option<smallvec::SmallVec<[CtValue; 2]>>>() else { continue };
            out.push((args, members.as_slice()));
        }
    }
    Ok(out)
}

/// The members named `name` that `from` sees on `ty`, from the extensions of `ty` (its own file's, `from`'s and what
/// `from` imports): each entity, with its extension's arguments for a generic extension. What the checker's method lookup
/// finds, read through a folder (waiting on headers).
pub fn members_of(f: &mut Folder<'_>, from: crate::ids::FileId, ty: TypeId, name: Option<IdentifierId>) -> Result<Vec<(EntityId, Vec<CtValue>)>, Stop> {
    let s = f.s;
    let mut files: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::smallvec![from];
    if let Some(scope) = s.sources.get(from).scope.get() {
        files.extend(scope.globs().iter().copied());
        files.extend(scope.imported_modules().iter().copied());
    }
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    let mut out = Vec::new();
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).scope.get() else { continue };
        for (ext, members) in scope.extensions() {
            if name.is_some_and(|n| !members.iter().any(|&(m, _)| m == n)) {
                continue;
            }
            let Header::Extension { target, binders, .. } = f.header(*ext)? else { continue };
            let mut binds: smallvec::SmallVec<[Option<CtValue>; 4]> = smallvec::SmallVec::from_elem(None, binders.len());
            if !crate::types::subst::unify(s, *target, ty, *ext, &mut binds) {
                continue;
            }
            let Some(args) = binds.into_iter().collect::<Option<Vec<CtValue>>>() else { continue };
            for &(m, e) in members.iter() {
                if name.is_none_or(|n| n == m) {
                    out.push((e, args.clone()));
                }
            }
        }
    }
    Ok(out)
}

/// The parameter types (after the receiver) and result a requirement asks for, with the subject bound to `t`; none when
/// they can't be folded (then any signature is taken).
fn required_sig(f: &mut Folder<'_>, r: &Requirement, t: TypeId) -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
    let s = f.s;
    let file = s.entities.get(r.of).file;
    let tree = s.sources.tree(file);
    let mut env = Env::new(file);
    env.bind(subject_of(f, r.of), CtValue::Type(t));
    env.bind(s.common.self_type, CtValue::Type(t));
    let fold = |f: &mut Folder<'_>, n: NodeId| -> Result<Option<TypeId>, Stop> {
        match f.ty(&env, n) {
            Ok(t) => Ok(Some(t)),
            Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
            Err(_) => Ok(None),
        }
    };
    let fold_fn_node = |f: &mut Folder<'_>, func: NodeId| -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
        let mut params = smallvec::SmallVec::new();
        for p in tree.nodes(tree.child(func, 1)) {
            if tree.kind(p) != K::Param {
                return Ok(None);
            }
            let name_node = tree.child(p, 2);
            if tree.kind(name_node) == K::Name && f.ident(file, name_node).0 == s.common.self_ {
                continue;
            }
            let ty = tree.child(p, 3);
            let ty = if tree.kind(ty) == K::WithMode { tree.child(ty, 0) } else { ty };
            match fold(f, ty)? {
                Some(t) => params.push(t),
                None => return Ok(None),
            }
        }
        let result = tree.child(func, 2);
        let result = if tree.kind(result) == K::None {
            s.types.unit()
        } else {
            match fold(f, result)? {
                Some(t) => t,
                None => return Ok(None),
            }
        };
        Ok(Some((params, result)))
    };
    match tree.kind(r.node) {
        // the sugar: `name :: fn(self, b: Self) -> Self`
        K::Const => fold_fn_node(f, tree.child(r.node, 3)),
        // a registration: `r.method("bark", fn() -> i32)`
        K::Call => {
            let Some(sig) = tree.nodes(r.node).nth(2) else { return Ok(None) };
            if tree.kind(sig) == K::Fn {
                return fold_fn_node(f, sig);
            }
            match fold(f, sig)? {
                Some(ft) => match s.types.get(ft) {
                    Type::Fn { params, result } => Ok(Some((params.iter().copied().collect(), *result))),
                    _ => Ok(None),
                },
                None => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// The parameter types (after the receiver, when `method`) and result of the member `m` (of an extension with `args`),
/// and whether it has a receiver. None when it is no function or its signature is open.
fn member_sig(f: &mut Folder<'_>, m: EntityId, args: &[CtValue]) -> Result<Option<(bool, smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
    let s = f.s;
    let Header::Function(h) = f.header(m)? else { return Ok(None) };
    let ext = s.entities.get(m).owner;
    let concrete = |t: TypeId| match ext {
        Some(x) if !args.is_empty() => crate::types::subst::subst(s, t, x, args),
        _ => t,
    };
    let receiver = h.params.first().is_some_and(|p| p.name == s.common.self_);
    let params: smallvec::SmallVec<[TypeId; 4]> = h.params.iter().skip(usize::from(receiver)).map(|p| concrete(p.ty)).collect();
    let result = h.result.map_or(s.types.unit(), concrete);
    if params.iter().chain(std::iter::once(&result)).any(|&t| s.types.is_open(t)) {
        return Ok(None);
    }
    Ok(Some((receiver, params, result)))
}

/// Fast short-circuit structural satisfaction check (`lacks(f, from, tr, t)?.is_empty()`) with zero diagnostic
/// `String` or stub allocations and a single extension-graph scan.
pub fn satisfies_trait(f: &mut Folder<'_>, from: crate::ids::FileId, tr: EntityId, t: TypeId) -> Result<bool, Stop> {
    let s = f.s;
    let Header::Trait(h) = f.header(tr)? else { return Ok(true) };
    let need_exts = !h.required.is_empty() || !h.ops.is_empty() || h.has_drop;
    let exts = if need_exts { matching_extensions(f, from, t, h)? } else { smallvec::SmallVec::new() };

    for r in &h.required {
        let mut any_named = false;
        if r.kind == ReqKind::AssocType {
            for (_, members) in &exts {
                if members.iter().any(|&(m, _)| m == r.name) {
                    any_named = true;
                    break;
                }
            }
            if !any_named {
                return Ok(false);
            }
            continue;
        }
        let mut want_sig = None;
        let mut fits = false;
        'outer: for (args, members) in &exts {
            for &(m_name, m) in *members {
                if m_name != r.name {
                    continue;
                }
                if !any_named {
                    any_named = true;
                    want_sig = required_sig(f, r, t)?;
                    if want_sig.is_none() {
                        fits = true;
                        break 'outer;
                    }
                }
                let (want, want_result) = want_sig.as_ref().expect("checked");
                match member_sig(f, m, args)? {
                    None => {
                        fits = true;
                        break 'outer;
                    }
                    Some((receiver, params, result)) => {
                        if receiver == (r.kind == ReqKind::Method) && &params == want && result == *want_result {
                            fits = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !any_named || !fits {
            return Ok(false);
        }
    }

    for &(name, ty, owner) in &h.fields {
        let file = s.entities.get(owner).file;
        let subject = subject_of(f, owner);
        if !has_field(f, t, name, ty, subject, file)? {
            return Ok(false);
        }
    }

    for &op in &h.ops {
        let has_member = exts.iter().any(|(_, members)| members.iter().any(|&(m, _)| m == op));
        if has_member {
            continue;
        }
        let has_function = match crate::names::scope::lookup_overloads(&s.sources, &s.entities, from, op) {
            crate::names::scope::Lookup::Found(ids) => {
                let mut any = false;
                for e in ids {
                    if let Header::Function(fh) = f.header(e)? {
                        if fh.params.first().is_some_and(|p| p.ty == t || s.types.is_open(p.ty)) {
                            any = true;
                            break;
                        }
                    }
                }
                any
            }
            _ => false,
        };
        if !has_function {
            return Ok(false);
        }
    }

    for c in &h.conditions {
        let file = s.entities.get(c.of).file;
        let mut env = Env::new(file);
        env.bind(c.subject, CtValue::Type(t));
        match f.fold(&env, c.node) {
            Ok(CtValue::Bool(false)) => return Ok(false),
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }

    if h.has_drop {
        let mut has = false;
        'drop_scan: for (_, members) in &exts {
            for &(_, m) in *members {
                let entity = s.entities.get(m);
                let tree = s.sources.tree(entity.file);
                if tree.attr(s.sources.lexed(entity.file), tree.child(entity.node, 0), s.common.drop).is_some() {
                    has = true;
                    break 'drop_scan;
                }
            }
        }
        if !has {
            return Ok(false);
        }
    }

    Ok(true)
}

/// What `t` lacks of the trait `tr`, as `from` sees it (section 20's check mode): each required member (by name, then
/// signature: the receiver, the parameters after it and the result, with the subject bound to `t`), associated type (a
/// member of that name), field (name and type), operator overload, `require` condition and `@drop` function.
pub fn lacks(f: &mut Folder<'_>, from: crate::ids::FileId, tr: EntityId, t: TypeId) -> Result<Lacks, Stop> {
    let s = f.s;
    let mut out = Lacks::default();
    let Header::Trait(h) = f.header(tr)? else { return Ok(out) };
    let need_exts = !h.required.is_empty() || !h.ops.is_empty() || h.has_drop;
    let exts = if need_exts { matching_extensions(f, from, t, h)? } else { smallvec::SmallVec::new() };

    for r in &h.required {
        let mut found: smallvec::SmallVec<[(EntityId, usize); 4]> = smallvec::SmallVec::new();
        for (ext_idx, (_, members)) in exts.iter().enumerate() {
            for &(m_name, m) in *members {
                if m_name == r.name {
                    found.push((m, ext_idx));
                }
            }
        }
        if found.is_empty() {
            out.members.push((r.name, stub(s, r)));
            continue;
        }
        if r.kind == ReqKind::AssocType {
            continue;
        }
        let Some((want, want_result)) = required_sig(f, r, t)? else { continue };
        let mut fits = false;
        let mut seen_entity: Option<EntityId> = None;
        for &(m, ext_idx) in &found {
            match member_sig(f, m, &exts[ext_idx].0)? {
                None => {
                    fits = true;
                    break;
                }
                Some((receiver, params, result)) => {
                    if receiver == (r.kind == ReqKind::Method) && params == want && result == want_result {
                        fits = true;
                        break;
                    } else if seen_entity.is_none() {
                        seen_entity = Some(m);
                    }
                }
            }
        }
        if !fits {
            let has = match seen_entity {
                Some(m) => {
                    let entity = s.entities.get(m);
                    let (tree, toks) = (s.sources.tree(entity.file), s.sources.lexed(entity.file));
                    let span = tree.span(entity.node);
                    let text = crate::report::source_text(toks, span.start_index(), span.end_index());
                    text.split(['{', '=']).next().unwrap_or(&text).trim().to_owned()
                }
                None => String::new(),
            };
            out.signatures.push((r.name, stub(s, r), has));
        }
    }
    for &(name, ty, owner) in &h.fields {
        let file = s.entities.get(owner).file;
        let subject = subject_of(f, owner);
        if !has_field(f, t, name, ty, subject, file)? {
            let (tree, toks) = (s.sources.tree(file), s.sources.lexed(file));
            let span = tree.span(ty);
            let field = s.stores.identifiers().get(name);
            out.fields.push(format!("{field}: {}", crate::report::source_text(toks, span.start_index(), span.end_index())));
        }
    }
    for &op in &h.ops {
        let has_member = exts.iter().any(|(_, members)| members.iter().any(|&(m, _)| m == op));
        let has_function = if has_member {
            false
        } else {
            match crate::names::scope::lookup_overloads(&s.sources, &s.entities, from, op) {
                crate::names::scope::Lookup::Found(ids) => {
                    let mut any = false;
                    for e in ids {
                        if let Header::Function(fh) = f.header(e)? {
                            if fh.params.first().is_some_and(|p| p.ty == t || s.types.is_open(p.ty)) {
                                any = true;
                                break;
                            }
                        }
                    }
                    any
                }
                _ => false,
            }
        };
        if !has_member && !has_function {
            out.ops.push(s.stores.identifiers().get(op).to_string());
        }
    }
    out.unmet = failed_conditions(f, h, t)?;
    if h.has_drop {
        let mut has = false;
        'drop_scan: for (_, members) in &exts {
            for &(_, m) in *members {
                let entity = s.entities.get(m);
                let tree = s.sources.tree(entity.file);
                if tree.attr(s.sources.lexed(entity.file), tree.child(entity.node, 0), s.common.drop).is_some() {
                    has = true;
                    break 'drop_scan;
                }
            }
        }
        out.drop = !has;
    }
    Ok(out)
}

/// `extend T: A, B { members }` (checked once every header can be read): what `T` lacks of each trait, wherever its
/// members are written, is reported at the block (E310) with the declarations to write.
pub fn conforms(f: &mut Folder<'_>, ext: EntityId) -> Result<(), Stop> {
    let s = f.s;
    let entity = *s.entities.get(ext);
    let tree = s.sources.tree(entity.file);
    let Header::Extension { target, binders, .. } = f.header(ext)? else { return Ok(()) };
    let target = *target;
    let binders = binders.clone();
    let mut env = Env::new(entity.file);
    super::header::extension_env(f, &mut env, ext, target, &binders);
    let traits = supers(f, &env, tree.child(entity.node, 1))?;
    // Generic extensions (`extend Dyn($Tr): FromDyn(Tr)`) are checked on concrete types; avoid spurious mismatches on open params.
    if s.types.is_open(target) {
        return Ok(());
    }
    let wk = &s.well_known;
    for tr in traits {
        // Generic `FromDyn($Tr)` / `FromDynOwned($Tr)` / `DynDispatch($Tr)` have generic `$T` / `Tr` params checked on use.
        if Some(tr) == wk.dyn_from_borrowed || Some(tr) == wk.dyn_from_owned || Some(tr) == wk.dyn_dispatch {
            let l = lacks(f, entity.file, tr, target)?;
            if l.members.is_empty() && l.fields.is_empty() && l.ops.is_empty() && l.unmet.is_empty() && !l.drop {
                continue;
            }
        }
        let l = lacks(f, entity.file, tr, target)?;
        if l.is_empty() {
            continue;
        }
        let tr_name = s.entities.get(tr).name.map(|n| s.stores.identifiers().get(n).to_string()).unwrap_or_default();
        let ty = crate::types::display::name(s, target);
        let at = tree.span(entity.node).start_index();
        let mut names: Vec<String> = l.members.iter().map(|(n, _)| s.stores.identifiers().get(*n).to_string()).collect();
        let mut stubs: Vec<String> = l.members.iter().map(|(_, st)| st.clone()).collect();
        for (n, want, has) in &l.signatures {
            names.push(format!("{} (another signature)", s.stores.identifiers().get(*n)));
            stubs.push(format!("{want}    (it has `{has}`)"));
        }
        for op in &l.ops {
            names.push(format!("an overload of {op}"));
        }
        if l.drop {
            names.push("a `@drop` function".to_owned());
            stubs.push("@drop drop :: fn(move self) { ... }".to_owned());
        }
        f.problems.push(Located {
            file: entity.file,
            at,
            problem: Problem::MissingMembers { ty, tr: tr_name, names, stubs, fields: l.fields, unmet: l.unmet },
        });
    }
    Ok(())
}

// MARK: VTable layout & extensible Dyn container resolution

/// One method slot in a trait's vtable (words starting at `VTABLE_HEADER_WORDS`).
#[derive(Clone, Debug)]
pub struct VTableMethod {
    pub name: IdentifierId,
    pub slot: u32,
    pub receiver_mode: Mode,
    /// Non-receiver runtime parameter types (with `self` erased to `!llvm.ptr`).
    pub params: Box<[TypeId]>,
    /// Parameter modes corresponding 1:1 to `params`.
    pub param_modes: Box<[Mode]>,
    pub result: TypeId,
}

/// One field-offset slot in a trait's vtable (after method slots; each holds a `usize` byte offset).
#[derive(Clone, Debug)]
pub struct VTableField {
    pub name: IdentifierId,
    pub slot: u32,
    pub ty: TypeId,
}

/// Fixed word header at the start of every vtable: `[size: usize, align: usize]`.
pub const VTABLE_HEADER_WORDS: u32 = 2;

/// Deterministic vtable layout for an object-safe trait `Tr`.
#[derive(Clone, Debug)]
pub struct VTableLayout {
    pub trait_entity: EntityId,
    pub methods: Vec<VTableMethod>,
    pub fields: Vec<VTableField>,
}

impl VTableLayout {
    /// Total number of pointer-sized words in this vtable (`2 + methods + fields`).
    pub fn word_count(&self) -> u32 {
        VTABLE_HEADER_WORDS + self.methods.len() as u32 + self.fields.len() as u32
    }
}

/// Why a trait cannot be used with dynamic dispatch (`Dyn(Tr)` / `FromDyn(Tr)`).
#[derive(Clone, Debug)]
pub enum ObjectSafetyError {
    /// Collection stopped early (e.g. trait body loops over `fieldsOf(T)`).
    Incomplete,
    /// Associated function without a `self` receiver (`r.function`).
    StaticMethod(IdentifierId),
    /// Method has generic `$` parameters.
    GenericMethod(IdentifierId),
    /// Method mentions `Self` in a non-receiver parameter or its return type.
    SelfInSignature(IdentifierId),
}

/// Builds the deterministic [`VTableLayout`] for trait `tr`, verifying object safety.
pub fn vtable_layout(f: &mut Folder<'_>, tr: EntityId) -> Result<Result<VTableLayout, ObjectSafetyError>, Stop> {
    let Header::Trait(th) = f.header(tr)? else {
        return Ok(Err(ObjectSafetyError::Incomplete));
    };
    if !th.complete {
        return Ok(Err(ObjectSafetyError::Incomplete));
    }
    let required = th.required.clone();
    let fields = th.fields.clone();
    let s = f.s;
    let c = &s.common;
    let self_marker = s.entities.nominal_type(tr, &s.types);

    let mut methods = Vec::new();
    for req in &required {
        match req.kind {
            ReqKind::Function => return Ok(Err(ObjectSafetyError::StaticMethod(req.name))),
            ReqKind::AssocType => continue,
            ReqKind::Method => {}
        }
        let of_file = s.entities.get(req.of).file;
        let tree = s.sources.tree(of_file);
        let mut env = Env::new(of_file);
        env.bind(c.self_type, CtValue::Type(self_marker));

        let (receiver_mode, params, param_modes, result) = if tree.kind(req.node) == K::Const {
            let fn_node = tree.child(req.node, 3);
            if tree.kind(fn_node) != K::Fn {
                continue;
            }
            let params_node = tree.child(fn_node, 1);
            let ret_node = tree.child(fn_node, 2);
            let mut rmode = Mode::In;
            let mut p_tys = Vec::new();
            let mut p_modes = Vec::new();
            for (pi, p) in tree.nodes(params_node).enumerate() {
                if tree.kind(p) != K::Param {
                    continue;
                }
                let (_, mode_node, name_node, mut ty_node) = tree.children4(p);
                if matches!(tree.kind(name_node), K::Binder | K::BakeBinder) {
                    return Ok(Err(ObjectSafetyError::GenericMethod(req.name)));
                }
                let mut m = super::header::mode(f, of_file, mode_node);
                if tree.kind(ty_node) == K::WithMode {
                    if m == Mode::Default {
                        m = super::header::mode(f, of_file, ty_node);
                    }
                    ty_node = tree.child(ty_node, 0);
                }
                if pi == 0 {
                    rmode = if m == Mode::Inout { Mode::Inout } else { Mode::In };
                    continue;
                }
                if tree.kind(ty_node) == K::Binder {
                    return Ok(Err(ObjectSafetyError::GenericMethod(req.name)));
                }
                let pty = f.ty(&env, ty_node)?;
                if mentions_type(s, pty, self_marker) {
                    return Ok(Err(ObjectSafetyError::SelfInSignature(req.name)));
                }
                p_tys.push(pty);
                p_modes.push(m);
            }
            let ret_ty = if tree.kind(ret_node) == K::None {
                s.types.unit()
            } else {
                let r = f.ty(&env, ret_node)?;
                if mentions_type(s, r, self_marker) {
                    return Ok(Err(ObjectSafetyError::SelfInSignature(req.name)));
                }
                r
            };
            (rmode, p_tys.into_boxed_slice(), p_modes.into_boxed_slice(), ret_ty)
        } else {
            // `r.method("name", fn(...) -> R)` in `fn.trait`
            let sig_arg = tree.nodes(req.node).nth(2);
            match sig_arg {
                Some(sig_node) => {
                    let sig_ty = f.ty(&env, sig_node)?;
                    match s.types.get(sig_ty) {
                        Type::Fn { params, result } => {
                            if params.iter().any(|&p| mentions_type(s, p, self_marker))
                                || mentions_type(s, *result, self_marker)
                            {
                                return Ok(Err(ObjectSafetyError::SelfInSignature(req.name)));
                            }
                            let p_modes = vec![Mode::Default; params.len()].into_boxed_slice();
                            (Mode::In, params.clone(), p_modes, *result)
                        }
                        _ => (Mode::In, Box::<[TypeId]>::default(), Box::<[Mode]>::default(), s.types.unit()),
                    }
                }
                None => (Mode::In, Box::<[TypeId]>::default(), Box::<[Mode]>::default(), s.types.unit()),
            }
        };
        let slot = VTABLE_HEADER_WORDS + methods.len() as u32;
        methods.push(VTableMethod { name: req.name, slot, receiver_mode, params, param_modes, result });
    }

    let mut vt_fields = Vec::new();
    for &(fname, fty_node, owner) in &fields {
        let of_file = s.entities.get(owner).file;
        let mut env = Env::new(of_file);
        env.bind(c.self_type, CtValue::Type(self_marker));
        let fty = f.ty(&env, fty_node)?;
        let slot = VTABLE_HEADER_WORDS + methods.len() as u32 + vt_fields.len() as u32;
        vt_fields.push(VTableField { name: fname, slot, ty: fty });
    }

    Ok(Ok(VTableLayout { trait_entity: tr, methods, fields: vt_fields }))
}

fn mentions_type(s: &crate::session::Session, ty: TypeId, needle: TypeId) -> bool {
    if ty == needle {
        return true;
    }
    match s.types.get(ty) {
        Type::Ptr { pointee } => mentions_type(s, *pointee, needle),
        Type::Array { elem, .. } => mentions_type(s, *elem, needle),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| mentions_type(s, e, needle)),
        Type::Fn { params, result } => {
            params.iter().any(|&p| mentions_type(s, p, needle)) || mentions_type(s, *result, needle)
        }
        Type::Nominal { args, .. } => args.iter().any(|a| match a {
            CtValue::Type(t) => mentions_type(s, *t, needle),
            _ => false,
        }),
        _ => false,
    }
}

/// Resolved dynamic container hooks for a type `D` conforming to `FromDyn(Tr)` / `FromDynOwned(Tr)` / `DynDispatch(Tr)`.
#[derive(Clone, Debug)]
pub struct DynContainerInfo {
    pub trait_entity: EntityId,
    pub trait_ty: TypeId,
    /// `(fromDyn fn entity, optional (extension, ext_args))`
    pub from_borrowed: Option<(EntityId, Option<(EntityId, smallvec::SmallVec<[CtValue; 2]>)>)>,
    /// `(fromDynOwned fn entity, optional (extension, ext_args))`
    pub from_owned: Option<(EntityId, Option<(EntityId, smallvec::SmallVec<[CtValue; 2]>)>)>,
    /// `(dynData fn entity, optional (extension, ext_args))`
    pub dyn_data: Option<(EntityId, Option<(EntityId, smallvec::SmallVec<[CtValue; 2]>)>)>,
    /// `(dynVTable fn entity, optional (extension, ext_args))`
    pub dyn_vtable: Option<(EntityId, Option<(EntityId, smallvec::SmallVec<[CtValue; 2]>)>)>,
}

/// Inspects `ty`'s extensions (in `from_file` and `ty`'s defining file) for `FromDyn(Tr)` / `FromDynOwned(Tr)` / `DynDispatch(Tr)`.
pub fn dyn_container_info(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    from_file: crate::ids::FileId,
    ty: TypeId,
) -> Result<Option<DynContainerInfo>, crate::units::Key> {
    let wk = &s.well_known;
    if wk.dyn_from_borrowed.is_none() && wk.dyn_from_owned.is_none() && wk.dyn_dispatch.is_none() {
        return Ok(None);
    }
    let Type::Nominal { entity: ty_entity, args: ty_args } = s.types.get(ty) else {
        return Ok(None);
    };
    let (ty_entity, ty_args) = (*ty_entity, ty_args.clone());
    let mut files: smallvec::SmallVec<[crate::ids::FileId; 4]> = smallvec::smallvec![from_file];
    if let Some(scope) = s.sources.get(from_file).scope.get() {
        for &g in scope.globs() {
            if !files.contains(&g) {
                files.push(g);
            }
        }
        for &m in scope.imported_modules() {
            if !files.contains(&m) {
                files.push(m);
            }
        }
    }
    let def_file = s.entities.get(ty_entity).file;
    if !files.contains(&def_file) {
        files.push(def_file);
    }

    let ids = s.stores.identifiers();
    let mut info: Option<DynContainerInfo> = None;

    for file in files {
        let Some(scope) = s.sources.get(file).scope.get() else { continue };
        for &(ext, ref members) in scope.extensions() {
            let has_dyn_member = members.iter().any(|&(m, _)| {
                matches!(ids.get(m), "fromDyn" | "fromDynOwned" | "dynData" | "dynVTable")
            });
            if !has_dyn_member {
                continue;
            }
            let key = stages.key(crate::units::UnitId::Entity(ext), crate::units::EntityStage::Header);
            let Some(Header::Extension { target, binders, traits, .. }) = s.entities.header(ext) else {
                if !stages.failed(key) {
                    return Err(key);
                }
                continue;
            };
            if traits.is_empty() {
                continue;
            }
            // Match `target` against `ty` (binding any extension binders from `ty_args`)
            let ext_args: Option<smallvec::SmallVec<[CtValue; 2]>> = if binders.is_empty() {
                if *target != ty {
                    continue;
                }
                None
            } else {
                let Type::Nominal { entity: te, args: ta } = s.types.get(*target) else { continue };
                if *te != ty_entity || ta.len() != ty_args.len() {
                    continue;
                }
                let mut bound: smallvec::SmallVec<[CtValue; 2]> = smallvec::smallvec![CtValue::Int(0); binders.len()];
                let mut matched = true;
                for (pat, act) in ta.iter().zip(ty_args.iter()) {
                    match pat {
                        CtValue::Type(pt) => match s.types.get(*pt) {
                            Type::Param { owner, index } if *owner == ext => {
                                bound[*index as usize] = act.clone();
                            }
                            _ if pat != act => {
                                matched = false;
                                break;
                            }
                            _ => {}
                        },
                        CtValue::Param { owner, index } if *owner == ext => {
                            bound[*index as usize] = act.clone();
                        }
                        _ if pat != act => {
                            matched = false;
                            break;
                        }
                        _ => {}
                    }
                }
                if !matched {
                    continue;
                }
                Some(bound)
            };

            let inst = ext_args.as_ref().map(|a| (ext, a.clone()));
            let find_member = |want: &str| -> Option<EntityId> {
                members.iter().find(|&&(n, _)| ids.get(n) == want).map(|&(_, e)| e)
            };

            for &tr_ty in traits {
                let sub_tr = match &ext_args {
                    Some(a) => crate::types::subst::subst(s, tr_ty, ext, a),
                    None => tr_ty,
                };
                let Type::Nominal { entity: tr_e, args: tr_args } = s.types.get(sub_tr) else { continue };
                let Some(&CtValue::Type(inner_tr_ty)) = tr_args.first() else { continue };
                let Type::Nominal { entity: inner_tr_entity, .. } = *s.types.get(inner_tr_ty) else { continue };
                if !is_trait(s.entities.get(inner_tr_entity).kind) {
                    continue;
                }

                let is_fb = Some(*tr_e) == wk.dyn_from_borrowed;
                let is_fo = Some(*tr_e) == wk.dyn_from_owned;
                let is_dd = Some(*tr_e) == wk.dyn_dispatch;
                if !is_fb && !is_fo && !is_dd {
                    continue;
                }

                let entry = info.get_or_insert_with(|| DynContainerInfo {
                    trait_entity: inner_tr_entity,
                    trait_ty: inner_tr_ty,
                    from_borrowed: None,
                    from_owned: None,
                    dyn_data: None,
                    dyn_vtable: None,
                });
                if entry.trait_entity != inner_tr_entity {
                    continue;
                }
                if is_fb && entry.from_borrowed.is_none() {
                    if let Some(m) = find_member("fromDyn") {
                        entry.from_borrowed = Some((m, inst.clone()));
                    }
                }
                if is_fo && entry.from_owned.is_none() {
                    if let Some(m) = find_member("fromDynOwned") {
                        entry.from_owned = Some((m, inst.clone()));
                    }
                }
                if is_dd {
                    if entry.dyn_data.is_none()
                        && let Some(m) = find_member("dynData")
                    {
                        entry.dyn_data = Some((m, inst.clone()));
                    }
                    if entry.dyn_vtable.is_none()
                        && let Some(m) = find_member("dynVTable")
                    {
                        entry.dyn_vtable = Some((m, inst.clone()));
                    }
                }
            }
        }
    }

    Ok(info)
}
