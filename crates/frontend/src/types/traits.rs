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
    /// Defaulted trait methods (`foo :: fn(self, ...) { ... }`) eligible for vtable dispatch.
    pub provided_methods: Vec<Requirement>,
    /// `r.field(name, T)`: a field it must have, with its type as written (folded with the subject bound).
    pub fields: Vec<(IdentifierId, NodeId, EntityId)>,
    /// `r.op(+, sig)`: operators it must have an overload of, by spelling.
    pub ops: Vec<IdentifierId>,
    /// `r.require(c, why)`: conditions the subject must meet.
    pub conditions: Vec<Condition>,
    /// `r.hasDrop()`: the type has a function marked `@drop` (section 26).
    pub has_drop: bool,
    /// `@explicit`: satisfaction requires an explicit `extend T: Trait` declaration (not merely structural members).
    pub explicit: bool,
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
    ProvideMethod(Requirement),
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
        let saved_problems = f.problems.len();
        let named = match f.fold(env, item) {
            Ok(v) => trait_named(f, &v),
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => None,
        };
        let named = match named {
            Some(t) => Some(t),
            None if tree.kind(item) == K::Call => {
                f.problems.truncate(saved_problems);
                let callee = tree.child(item, 0);
                match f.fold(env, callee) {
                    Ok(v) => trait_named(f, &v),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => None,
                }
            }
            None => None,
        };
        match named {
            Some(t) if !out.contains(&t) => out.push(t),
            Some(_) => {}
            None => {
                let text = crate::report::source_text(f.tokens(env.file), at, tree.span(item).end_index());
                f.problems.push(Located { file: env.file, at, node: Some(item), problem: Problem::NotATrait(text) });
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
                if tree.kind(v) != K::Fn {
                    regs.push(Reg::Provide(name));
                    continue;
                }
                // `+ :: fn.op(...)`: operator requirement inside a declarative trait.
                let flav = tree.child(v, 0);
                let is_op_fn = tree.kind(flav) == K::Member
                    && tree
                        .nodes(flav)
                        .nth(1)
                        .is_some_and(|ch| f.tokens(env.file).get_token_text(tree.token(ch).unwrap_or_default()) == "op");
                if is_op_fn && tree.kind(tree.child(v, 4)) == K::None {
                    regs.push(Reg::Op(name));
                    continue;
                }
                let receiver = tree
                    .nodes(tree.child(v, 1))
                    .next()
                    .is_some_and(|p| tree.kind(p) == K::Param && f.ident(env.file, tree.child(p, 2)).0 == f.s.common.self_);
                let kind = if receiver { ReqKind::Method } else { ReqKind::Function };
                if tree.kind(tree.child(v, 4)) != K::None {
                    regs.push(Reg::Provide(name));
                    if receiver {
                        regs.push(Reg::ProvideMethod(Requirement { name, kind, of: e, node: m }));
                    }
                    continue;
                }
                regs.push(Reg::Required(Requirement { name, kind, of: e, node: m }));
            }
            // `Elem: type`, `Rank: usize` (`r.assocType` / associated constant requirement)
            K::Var if tree.kind(tree.child(m, 2)) != K::None && tree.kind(tree.child(m, 3)) == K::None => {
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
    // `r: Requires($T)`: the context's name, and the subject's; any further parameters (`$U: type`) are trait params
    let mut param_nodes = tree.nodes(tree.child(func, 1));
    let Some(first) = param_nodes.next() else { return Ok(Header::None) };
    let r = f.ident(env.file, tree.child(first, 2)).0;
    let subject = binder_in(tree, tree.child(first, 3)).map_or(c.self_type, |b| f.ident(env.file, b).0);
    let mut extra_params = Vec::new();
    for p in param_nodes {
        if tree.kind(p) != K::Param {
            continue;
        }
        let pname_node = tree.child(p, 2);
        let pname = match tree.kind(pname_node) {
            K::Name => f.ident(env.file, pname_node).0,
            K::Binder | K::BakeBinder => f.ident(env.file, tree.child(pname_node, 0)).0,
            _ => continue,
        };
        let ty_node = tree.child(p, 3);
        let pty = if tree.kind(ty_node) == K::None {
            f.s.types.type_type()
        } else {
            match f.ty(env, ty_node) {
                Ok(t) => t,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => f.s.types.type_type(),
            }
        };
        let def = tree.child(p, 4);
        let default = (tree.kind(def) != K::None).then_some(def);
        extra_params.push(Generic { name: pname, ty: pty, bound: None, where_: None, default });
    }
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
                f.problems.push(Located { file: env.file, at, node: Some(call), problem: p });
            }
        }
    }
    assemble(f, e, extra_params, regs, subject)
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
    let entity = f.s.entities.get(e);
    let tree = f.s.sources.tree(entity.file);
    let explicit = tree
        .attr(f.s.sources.lexed(entity.file), tree.child(entity.node, 0), f.s.common.explicit)
        .is_some();
    let mut h = TraitHeader {
        params,
        supers: Vec::new(),
        required: Vec::new(),
        provided: Vec::new(),
        provided_methods: Vec::new(),
        fields: Vec::new(),
        ops: Vec::new(),
        conditions: Vec::new(),
        has_drop: false,
        explicit,
        complete: true,
    };
    for reg in regs {
        match reg {
            Reg::Required(r) if !h.required.iter().any(|q| q.name == r.name) => h.required.push(r),
            Reg::Required(_) => {}
            Reg::Provide(n) if !h.provided.contains(&n) => h.provided.push(n),
            Reg::Provide(_) => {}
            Reg::ProvideMethod(r) if !h.provided_methods.iter().any(|q| q.name == r.name) => h.provided_methods.push(r),
            Reg::ProvideMethod(_) => {}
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
        for r in &sh.provided_methods {
            if !h.provided_methods.iter().any(|q| q.name == r.name) {
                h.provided_methods.push(*r);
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
    for r in &h.required {
        if matches!(r.kind, ReqKind::Method | ReqKind::Function) {
            let file = f.s.entities.get(r.of).file;
            crate::types::header::check_requirement_clauses(f, file, r.node);
        }
    }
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

/// Binds `h.params` into `env` using `trait_args` (falling back to parameter defaults). Returns `false` if a
/// required parameter has neither an argument nor a default.
fn bind_trait_params(f: &mut Folder<'_>, h: &TraitHeader, trait_args: &[CtValue], env: &mut Env) -> Result<bool, Stop> {
    if h.params.is_empty() {
        return Ok(true);
    }
    let type_ty = f.s.types.type_type();
    let params: smallvec::SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 2]> =
        h.params.iter().map(|p| (p.name, p.ty, p.default)).collect();
    for (i, (pname, pty, pdefault)) in params.into_iter().enumerate() {
        if let Some(arg) = trait_args.get(i) {
            env.bind(pname, arg.clone());
        } else if let Some(def) = pdefault {
            let exp = (pty != type_ty).then_some(pty);
            match f.fold_expected(env, def, exp) {
                Ok(v) => env.bind(pname, v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => return Ok(false),
            }
        } else {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `require` conditions of `h` that `t` doesn't meet: each one's reason. Folded with the subject's name bound to `t`, in
/// the trait's file; one that can't be folded counts as met (its trait's check reports it).
pub fn failed_conditions(f: &mut Folder<'_>, h: &TraitHeader, t: TypeId, trait_args: &[CtValue]) -> Result<Vec<String>, Stop> {
    let mut out = Vec::new();
    for c in &h.conditions {
        let file = f.s.entities.get(c.of).file;
        let mut env = Env::new(file);
        env.bind(c.subject, CtValue::Type(t));
        env.bind(f.s.common.self_type, CtValue::Type(t));
        if let Header::Trait(ch) = f.header(c.of)? {
            let _ = bind_trait_params(f, ch, trait_args, &mut env)?;
        }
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
pub fn stub(s: &crate::session::Session, r: &Requirement) -> String {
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
/// Evaluates an extension's `where` clause (`&&`, parens, `Trait(T)`, and ordinary comptime bools)
/// with cycle protection on `(ext, ty)` so blanket extensions cannot circularly satisfy themselves.
/// Resolved single-step place indirection metadata for a concrete type (or raw `Type::Ptr`)
/// derived from the single mode-polymorphic `core.deref.Deref` trait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerefStep {
    pub target: TypeId,
    /// Read (`Access.in`) `deref` witness (or unified `$m` witness).
    /// `None` only for the internal raw `Type::Ptr` primitive or generic `Type::Param`.
    pub deref_method: Option<EntityId>,
    /// Synthetic `MODE_BINDERS + slot` index when `deref_method` is mode-polymorphic (`$m`), else `None`.
    pub mode_binder: Option<u16>,
    /// Optional separate mutable (`Access.inout`) `deref` witness when distinct from `deref_method`.
    pub mut_method: Option<EntityId>,
    /// Synthetic `MODE_BINDERS + slot` index when `mut_method` is mode-polymorphic (`$m`), else `None`.
    pub mut_mode_binder: Option<u16>,
    /// Optional separate move (`Access.move`) `deref` witness when distinct from `deref_method`.
    pub move_method: Option<EntityId>,
    /// Synthetic `MODE_BINDERS + slot` index when `move_method` is mode-polymorphic (`$m`), else `None`.
    pub move_mode_binder: Option<u16>,
    /// Whether mutable deref (`Access.inout`) is supported.
    pub can_mut: bool,
    /// Whether owning move-out deref (`Access.move`) is supported.
    pub can_move: bool,
    /// Whether dereferencing requires an `unsafe` context (`@unsafe deref`).
    pub is_unsafe: bool,
    /// Whether mutating through `deref` requires a mutable handle (`inout self`); `false` when `self` is fixed `in` (e.g. `Ptr`).
    pub mut_requires_inout_self: bool,
    /// True only for the compiler-internal raw `Type::Ptr { pointee }` primitive (`Ptr.raw`).
    pub is_raw_ptr: bool,
}

impl DerefStep {
    /// Returns `(method, mode_binder)` to invoke for the requested `DerefUseMode`.
    #[inline]
    pub fn method_for(&self, mode: crate::check::side::DerefUseMode) -> (Option<EntityId>, Option<u16>) {
        match mode {
            crate::check::side::DerefUseMode::Read => (self.deref_method, self.mode_binder),
            crate::check::side::DerefUseMode::Mut => {
                if self.mut_method.is_some() {
                    (self.mut_method, self.mut_mode_binder)
                } else {
                    (self.deref_method, self.mode_binder)
                }
            }
            crate::check::side::DerefUseMode::Move => {
                if self.move_method.is_some() {
                    (self.move_method, self.move_mode_binder)
                } else {
                    (self.deref_method, self.mode_binder)
                }
            }
        }
    }

    /// Builds a [`DerefAction`] for `mode` using the appropriate overload and mode binder.
    #[inline]
    pub fn action(&self, mode: crate::check::side::DerefUseMode) -> crate::check::side::DerefAction {
        let (method, mode_binder) = self.method_for(mode);
        crate::check::side::DerefAction { method, mode_binder, target_ty: self.target, mode }
    }
}

/// Cross-thread shared L2 caches for trait satisfaction, extension `where` clauses, inferred associated
/// types/constants, and concrete extension members. Shared across parallel workers and hit by `Lowerer` (`Folder::new`).
#[derive(Default)]
pub struct TraitCache {
    pub satisfies: dark_lang_adt::map::ConcurrentMap<(crate::ids::FileId, EntityId, TypeId), bool>,
    /// File-independent trait satisfaction cache: `Send`/`Sync` auto-traits (both `true` and `false`)
    /// and `core` traits on primitive types proved `true` inside `core`.
    pub satisfies_global: dark_lang_adt::map::ConcurrentMap<(EntityId, TypeId), bool>,
    pub satisfies_args: dark_lang_adt::map::ConcurrentMap<
        (crate::ids::FileId, EntityId, TypeId, smallvec::SmallVec<[CtValue; 2]>),
        bool,
    >,
    pub has_op: dark_lang_adt::map::ConcurrentMap<
        (crate::ids::FileId, IdentifierId, OpFixity, smallvec::SmallVec<[TypeId; 2]>),
        bool,
    >,
    pub ext_where: dark_lang_adt::map::ConcurrentMap<(crate::ids::FileId, EntityId, TypeId), bool>,
    pub inferred_assocs: dark_lang_adt::map::ConcurrentMap<(crate::ids::FileId, TypeId, IdentifierId), Option<CtValue>>,
    pub ext_members: dark_lang_adt::map::ConcurrentMap<
        (crate::ids::FileId, TypeId, Option<IdentifierId>),
        std::sync::Arc<[(EntityId, Vec<CtValue>)]>,
    >,
    pub deref_steps: dark_lang_adt::map::ConcurrentMap<(crate::ids::FileId, TypeId), Option<DerefStep>>,
}

fn extension_where_holds(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    ext: EntityId,
    ty: TypeId,
    binders: &[IdentifierId],
    args: &[CtValue],
    w: NodeId,
) -> Result<bool, Stop> {
    let cacheable = !f.s.types.is_open(ty) && f.assoc_overrides.is_empty();
    if cacheable {
        if let Some(caches) = f.caches.as_deref()
            && let Some(&known) = caches.ext_where.get(&(from, ext, ty))
        {
            return Ok(known);
        }
        if let Some(known) = f.s.trait_cache.ext_where.get(&(from, ext, ty)).map(|v| *v) {
            if let Some(caches) = f.caches.as_deref_mut() {
                caches.ext_where.insert((from, ext, ty), known);
            }
            return Ok(known);
        }
    }
    if f.checking_exts.contains(&(ext, ty)) {
        f.cycle_hit = true;
        return Ok(false);
    }
    let prev_cycle_hit = f.cycle_hit;
    f.cycle_hit = false;
    f.checking_exts.push((ext, ty));
    let mut env = Env::new(f.s.entities.get(ext).file);
    for (&b, a) in binders.iter().zip(args.iter()) {
        env.bind(b, a.clone());
    }
    let res = eval_where_node(f, from, &env, w);
    f.checking_exts.pop();
    let hit = f.cycle_hit;
    f.cycle_hit |= prev_cycle_hit;
    if cacheable
        && let Ok(val) = res
        && (val || !hit)
    {
        f.s.trait_cache.ext_where.insert((from, ext, ty), val);
        if let Some(caches) = f.caches.as_deref_mut() {
            caches.ext_where.insert((from, ext, ty), val);
        }
    }
    res
}

pub(crate) fn eval_where_node(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    env: &Env,
    w: NodeId,
) -> Result<bool, Stop> {
    let outer = std::mem::replace(&mut f.in_where, true);
    let holds = eval_where_part(f, from, env, w);
    f.in_where = outer;
    holds
}

fn eval_where_part(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    env: &Env,
    w: NodeId,
) -> Result<bool, Stop> {
    let s = f.s;
    let file = env.file;
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    match tree.kind(w) {
        K::Paren => return eval_where_node(f, from, env, tree.child(w, 0)),
        K::Prefix if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == s.common.bang) => {
            return Ok(!eval_where_node(f, from, env, tree.child(w, 0))?);
        }
        K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == s.common.and_and) => {
            if !eval_where_node(f, from, env, tree.child(w, 0))? {
                return Ok(false);
            }
            return eval_where_node(f, from, env, tree.child(w, 1));
        }
        K::Binary if tree.token(w).is_some_and(|at| tokens.get_identifier(at) == s.common.or_or) => {
            if eval_where_node(f, from, env, tree.child(w, 0))? {
                return Ok(true);
            }
            return eval_where_node(f, from, env, tree.child(w, 1));
        }
        K::Call => {
            let callee = tree.child(w, 0);
            let args: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(w).skip(1).collect();
            if tree.kind(callee) == K::Name && !args.is_empty() {
                let id = tokens.get_identifier(tree.token(callee).expect("a name"));
                match crate::names::scope::lookup(&s.sources, &s.entities, file, id) {
                    crate::names::scope::Lookup::Found(ids)
                        if ids.len() == 1 && is_trait(s.entities.get(ids[0]).kind) =>
                    {
                        let tr = ids[0];
                        let arg_ty = match f.ty(env, args[0]) {
                            Ok(t) => t,
                            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                            Err(_) => return Ok(false),
                        };
                        let mut trait_args: smallvec::SmallVec<[CtValue; 2]> = smallvec::SmallVec::new();
                        for &a in &args[1..] {
                            match f.fold(env, a) {
                                Ok(v) => trait_args.push(v),
                                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                                Err(_) => return Ok(false),
                            }
                        }
                        return satisfies_trait_args(f, from, tr, &trait_args, arg_ty);
                    }
                    crate::names::scope::Lookup::Wait(dep) => {
                        return Err(f.wait_declared(dep));
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    let prev_cs = f.call_site_file;
    f.call_site_file = Some(from);
    let saved_problems = f.problems.len();
    let res = match f.fold(env, w) {
        Ok(CtValue::Bool(b)) => Ok(b),
        Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
        // a clause the folder can't answer here (one only the compile-time VM runs, asked inside the core library)
        // doesn't hold: what it reported on the way is no error of the code that asked
        _ => {
            f.problems.truncate(saved_problems);
            Ok(false)
        }
    };
    f.call_site_file = prev_cs;
    res
}

/// Builds a concrete `Env` for member `m` belonging to extension `ext` instantiated with `args`.
fn member_ext_env(f: &mut Folder<'_>, m: EntityId, args: &[CtValue]) -> Result<Option<Env>, Stop> {
    let s = f.s;
    let Some(ext) = s.entities.get(m).owner else {
        return Ok(None);
    };
    let Header::Extension { target, binders, .. } = f.header(ext)? else {
        return Ok(None);
    };
    let target = *target;
    let binders = binders.clone();
    let mut env = Env::new(s.entities.get(m).file);
    let self_ty = if args.is_empty() {
        target
    } else {
        crate::types::subst::subst(s, target, ext, args)
    };
    env.bind(s.common.self_type, CtValue::Type(self_ty));
    for (i, &b) in binders.iter().enumerate() {
        if let Some(v) = args.get(i) {
            env.bind(b, v.clone());
        }
    }
    Ok(Some(env))
}

/// Resolves a member's type (handling both `subst` for extension binders and re-folding `Type::Dependent`).
fn resolve_member_ty(f: &mut Folder<'_>, m: EntityId, args: &[CtValue], ty: TypeId) -> Result<TypeId, Stop> {
    let s = f.s;
    let ext = s.entities.get(m).owner;
    let t = match ext {
        Some(x) if !args.is_empty() => crate::types::subst::subst(s, ty, x, args),
        _ => ty,
    };
    if let Type::Dependent { node, .. } = *s.types.get(t)
        && let Some(env) = member_ext_env(f, m, args)?
    {
        let saved = f.problems.len();
        return match f.ty(&env, node) {
            Ok(resolved) => Ok(resolved),
            Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
            Err(_) => {
                f.problems.truncate(saved);
                Ok(t)
            }
        };
    }
    Ok(t)
}

/// Resolves the concrete count of a `Variadic::Fixed` parameter on an extension member.
fn resolve_variadic_count(
    f: &mut Folder<'_>,
    m: EntityId,
    args: &[CtValue],
    count: Option<u64>,
    concrete_ty: TypeId,
    count_node: NodeId,
) -> Result<Option<u64>, Stop> {
    if let Some(n) = count {
        return Ok(Some(n));
    }
    let s = f.s;
    if let Type::Nominal { entity, args: fa_args } = s.types.get(concrete_ty)
        && Some(*entity) == s.well_known.fixed_array
        && let Some(CtValue::Int(v)) = fa_args.get(1)
        && *v >= 0
    {
        return Ok(Some(*v as u64));
    }
    if let Some(env) = member_ext_env(f, m, args)? {
        let saved = f.problems.len();
        return match f.fold(&env, count_node) {
            Ok(CtValue::Int(v)) if v >= 0 => Ok(Some(v as u64)),
            Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
            _ => {
                f.problems.truncate(saved);
                Ok(None)
            }
        };
    }
    Ok(None)
}

/// Extensions matching `ty` (and, when `tr` is `Some`, scoped to conformances compatible with `(tr, trait_args)`).
fn matching_extensions<'a>(
    f: &mut Folder<'a>,
    from: crate::ids::FileId,
    tr: Option<EntityId>,
    ty: TypeId,
    trait_args: &[CtValue],
    h: &TraitHeader,
) -> Result<smallvec::SmallVec<[(smallvec::SmallVec<[CtValue; 2]>, std::borrow::Cow<'a, [(IdentifierId, EntityId)]>); 4]>, Stop> {
    let s = f.s;
    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    for arg in trait_args {
        if let CtValue::Type(at) = arg
            && let Type::Nominal { entity, .. } = s.types.get(*at)
        {
            files.push(s.entities.get(*entity).file);
        }
    }
    if let Some(tr_id) = tr {
        files.push(s.entities.get(tr_id).file);
    }
    let deferred = s.types.deferred();
    let mut out = smallvec::SmallVec::new();
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).lookup_scope() else {
            return Err(Stop::Wait(f.stages.key(crate::units::UnitId::File(file), crate::units::FileStage::Declared)));
        };
        if !h.has_drop
            && !h.required.iter().any(|r| scope.may_have_ext_member(r.name))
            && !h.ops.iter().any(|&op| scope.may_have_ext_member(op))
        {
            continue;
        }
        for (ext_idx, (ext, members)) in scope.extensions().iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let relevant = members
                .iter()
                .any(|&(m, _)| h.required.iter().any(|r| r.name == m) || h.ops.contains(&m))
                || (h.has_drop && scope.drop_members().iter().any(|&(dext, _, _, _)| dext == *ext));
            if !relevant {
                continue;
            }
            let Header::Extension { target, binders, where_, traits } = f.header(*ext)? else { continue };
            let target = *target;
            let binders = binders.clone();
            let where_ = *where_;
            let traits = traits.clone();
            if tr.is_some() && traits.is_empty() && h.explicit {
                continue;
            }
            let Some(args) = match_extension_target(f, *ext, target, ty, &binders)? else {
                continue;
            };
            if let Some(tr_id) = tr
                && !traits.is_empty()
            {
                let mut compat = false;
                for &tr_ty in &traits {
                    let Type::Nominal { entity: tr_e, args: ext_tr_args } = s.types.get(tr_ty) else { continue };
                    if trait_refines(f, *tr_e, tr_id)? {
                        if trait_args.is_empty() || ext_tr_args.is_empty() {
                            compat = true;
                            break;
                        }
                        if ext_tr_args.len() == trait_args.len()
                            && ext_tr_args.iter().zip(trait_args.iter()).all(|(ea, wa)| {
                                if super::header::access_variant_of(s, ea).is_some()
                                    && super::header::access_variant_of(s, wa).is_some()
                                {
                                    return true;
                                }
                                if super::header::safety_variant_of(s, ea).is_some()
                                    && super::header::safety_variant_of(s, wa).is_some()
                                {
                                    return true;
                                }
                                match ea {
                                    CtValue::Type(et) => {
                                        let sub = crate::types::subst::subst(s, *et, *ext, &args);
                                        sub == deferred || CtValue::Type(sub) == *wa
                                    }
                                    other => other == wa,
                                }
                            })
                        {
                            compat = true;
                            break;
                        }
                    } else if *tr_e != tr_id && trait_refines(f, tr_id, *tr_e)? {
                        // Supertrait conformance block (e.g. `extend Point: Eq` while checking `Ord`).
                        compat = true;
                        break;
                    }
                }
                if !compat {
                    continue;
                }
            }
            if let Some(w) = where_
                && !extension_where_holds(f, from, *ext, ty, &binders, &args, w)?
            {
                continue;
            }
            let borrowed = match &scope {
                crate::source::ScopeRef::Final(sc) => std::borrow::Cow::Borrowed(sc.extensions()[ext_idx].1.as_slice()),
                crate::source::ScopeRef::Staging(_) => std::borrow::Cow::Owned(members.to_vec()),
            };
            out.push((args, borrowed));
        }
    }
    Ok(out)
}

/// The members named `name` that `from` sees on `ty`, from the extensions of `ty` (its own file's, `from`'s and what
/// `from` imports): each entity, with its extension's arguments for a generic extension. What the checker's method lookup
/// finds, read through a folder (waiting on headers). With no `name`, every member (for editor tools): an extension that
/// can't be decided yet is then left out, not waited for.
pub fn members_of(f: &mut Folder<'_>, from: crate::ids::FileId, ty: TypeId, name: Option<IdentifierId>) -> Result<Vec<(EntityId, Vec<CtValue>)>, Stop> {
    let s = f.s;
    // (not the whole list: what was left out may be decided later)
    let cacheable = name.is_some() && !s.types.is_open(ty) && f.assoc_overrides.is_empty();
    if cacheable {
        if let Some(caches) = f.caches.as_deref()
            && let Some(hit) = caches.ext_members.get(&(from, ty, name))
        {
            return Ok(hit.clone());
        }
        if let Some(hit) = s.trait_cache.ext_members.get(&(from, ty, name)).map(|v| v.to_vec()) {
            if let Some(caches) = f.caches.as_deref_mut() {
                caches.ext_members.insert((from, ty, name), hit.clone());
            }
            return Ok(hit);
        }
    }
    let prev_cycle_hit = f.cycle_hit;
    f.cycle_hit = false;
    let res = (|| -> Result<Vec<(EntityId, Vec<CtValue>)>, Stop> {
        let mut files = crate::names::scope::visible_modules(&s.sources, from);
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
            let Some(scope) = s.sources.get(file).lookup_scope() else {
                return Err(Stop::Wait(f.stages.key(crate::units::UnitId::File(file), crate::units::FileStage::Declared)));
            };
            let exts = scope.extensions();
            let mut indexed_storage: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
            let use_index = if let Some(n) = name {
                let idxs = scope.ext_indices_for_member(n);
                if idxs.is_empty() {
                    continue;
                }
                indexed_storage.extend(idxs.iter().map(|&i| i as usize));
                true
            } else {
                false
            };
            let count = if use_index { indexed_storage.len() } else { exts.len() };
            for pos in 0..count {
                let (ext, members) = &exts[if use_index { indexed_storage[pos] } else { pos }];
                let header = match f.header(*ext) {
                    Ok(h) => h,
                    Err(_) if name.is_none() => continue,
                    Err(stop) => return Err(stop),
                };
                let Header::Extension { target, binders, where_, traits } = header else { continue };
                let target = *target;
                let binders = binders.clone();
                let where_ = *where_;
                let traits = traits.clone();
                let mut opted_out = false;
                for &tr_ty in &traits {
                    if let Type::Nominal { entity: tr, .. } = *s.types.get(tr_ty) {
                        match is_trait_opted_out(f, ty, tr) {
                            Ok(true) => {
                                opted_out = true;
                                break;
                            }
                            Ok(false) => {}
                            Err(_) if name.is_none() => {
                                opted_out = true;
                                break;
                            }
                            Err(stop) => return Err(stop),
                        }
                    }
                }
                if opted_out {
                    continue;
                }
                let Some(args) = (match match_extension_target(f, *ext, target, ty, &binders) {
                    Ok(a) => a.map(|v| v.to_vec()),
                    Err(_) if name.is_none() => continue,
                    Err(stop) => return Err(stop),
                }) else {
                    continue;
                };
                if let Some(w) = where_ {
                    match extension_where_holds(f, from, *ext, ty, &binders, &args, w) {
                        Ok(true) => {}
                        Ok(false) => continue,
                        Err(_) if name.is_none() => continue,
                        Err(stop) => return Err(stop),
                    }
                }
                for &(m, e) in members.iter() {
                    if name.is_none_or(|n| n == m) {
                        out.push((e, args.clone()));
                    }
                }
            }
        }
        Ok(out)
    })();
    let hit = f.cycle_hit;
    f.cycle_hit |= prev_cycle_hit;
    if cacheable
        && !hit
        && let Ok(ref out) = res
    {
        s.trait_cache
            .ext_members
            .insert((from, ty, name), std::sync::Arc::from(out.as_slice()));
        if let Some(caches) = f.caches.as_deref_mut() {
            caches.ext_members.insert((from, ty, name), out.clone());
        }
    }
    res
}

/// Whether a parameter written `param` could take a value of `ty`, going by shape: what is generic or only known per
/// call (`$T`, `Ptr($T)`, a computed type) takes anything there.
fn shape_takes(s: &crate::session::Session, param: TypeId, ty: TypeId) -> bool {
    if param == ty {
        return true;
    }
    match (s.types.get(param), s.types.get(ty)) {
        (Type::Param { .. } | Type::Deferred | Type::Dependent { .. }, _) => true,
        (Type::Ptr { pointee: a }, Type::Ptr { pointee: b }) => shape_takes(s, *a, *b),
        (Type::MemRef { elem: a, dims: da }, Type::MemRef { elem: b, dims: db }) => {
            (da.is_none() == db.is_none()) && shape_takes(s, *a, *b)
        }
        (Type::Array { elem: a, .. }, Type::Array { elem: b, .. }) => shape_takes(s, *a, *b),
        (Type::Nominal { entity: a, args: given }, Type::Nominal { entity: b, args }) => {
            a == b
                && given.iter().zip(args.iter()).all(|(x, y)| match (x, y) {
                    (CtValue::Type(x), CtValue::Type(y)) => shape_takes(s, *x, *y),
                    _ => true,
                })
        }
        _ => false,
    }
}

/// The free functions `from` can call as `x.f(...)` on a value of type `ty` (universal call syntax, section 21): those a
/// plain call would find, and those of `ty`'s own module, whose first parameter takes it. For editor tools: a function
/// whose header isn't computed is left out, and of its conditions only the first parameter's bound is asked.
pub fn callable_as_method(f: &mut Folder<'_>, from: crate::ids::FileId, ty: TypeId) -> Vec<EntityId> {
    use dark_lang_common::index::Index;
    use crate::types::header::ParamKind;
    use crate::units::entity::{Flavour, Import};
    let s = f.s;
    let mut candidates: Vec<EntityId> = Vec::new();
    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    for file in files {
        let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
        candidates.extend(scope.entities());
        for &(module, name) in scope.imported_items() {
            if let Some(theirs) = s.sources.get(module).lookup_scope() {
                candidates.extend_from_slice(theirs.get(name));
            }
        }
    }
    candidates.sort_unstable_by_key(|e| e.index());
    candidates.dedup();
    let type_ty = s.types.type_type();
    candidates.retain(|&e| {
        let entity = s.entities.get(e);
        if matches!(entity.kind, EntityKind::Import(Import::Module(_)))
            || !matches!(entity.kind, EntityKind::Function(Flavour::Plain | Flavour::Gpu | Flavour::Ir))
            || entity.owner.is_some()
        {
            return false;
        }
        let Ok(Header::Function(h)) = f.header(e) else { return false };
        // Skip leading type parameters (`$T: type`) to find the first value parameter that receives `x` in `x.f(...)`.
        let Some(first) = h.params.iter().find(|p| p.ty != type_ty) else { return false };
        if !matches!(first.kind, ParamKind::Run | ParamKind::Bake | ParamKind::Const) {
            return false;
        }
        let param_ty = first.ty;
        let bound = first.bound.or_else(|| match s.types.get(param_ty) {
            Type::Param { index, .. } => h.params.get(*index as usize).and_then(|p| p.bound),
            _ => None,
        });
        if !shape_takes(s, param_ty, ty) {
            return false;
        }
        match bound {
            Some(tr) => satisfies_trait(f, from, tr, ty).unwrap_or(false),
            None => true,
        }
    });
    candidates
}

/// Associated types and constants inferred from an extension's witness methods for a trait.
#[derive(Default)]
struct InferredAssocs {
    values: smallvec::SmallVec<[(IdentifierId, CtValue); 4]>,
    conflicts: smallvec::SmallVec<[(IdentifierId, CtValue, CtValue); 2]>,
}

impl InferredAssocs {
    fn record(&mut self, name: IdentifierId, val: CtValue) {
        if let Some((_, prev)) = self.values.iter().find(|(n, _)| *n == name) {
            if prev != &val && !self.conflicts.iter().any(|(n, _, _)| *n == name) {
                self.conflicts.push((name, prev.clone(), val));
            }
        } else {
            self.values.push((name, val));
        }
    }

    fn get(&self, name: IdentifierId) -> Option<&CtValue> {
        if self.conflicts.iter().any(|(n, _, _)| *n == name) {
            return None;
        }
        self.values.iter().find(|(n, _)| *n == name).map(|(_, v)| v)
    }
}

/// If `n` is `Self.Name` or `<subject>.Name` (unwrapping parens/modes), returns `Name`.
fn assoc_member_name(
    f: &Folder<'_>,
    file: crate::ids::FileId,
    subject: IdentifierId,
    mut n: NodeId,
) -> Option<IdentifierId> {
    let tree = f.s.sources.tree(file);
    loop {
        match tree.kind(n) {
            K::Paren | K::WithMode => n = tree.child(n, 0),
            _ => break,
        }
    }
    if tree.kind(n) != K::Member {
        return None;
    }
    let base = tree.child(n, 0);
    let field = tree.child(n, 1);
    if tree.kind(base) != K::Name || tree.kind(field) != K::Name {
        return None;
    }
    let base_id = f.ident(file, base).0;
    if base_id == f.s.common.self_type || base_id == subject {
        Some(f.ident(file, field).0)
    } else {
        None
    }
}

/// Structurally matches a trait requirement type pattern (`Self.Elem`, `Option(Self.Item)`, `(Self.A, Self.B)`,
/// `FixedArray(Self.Elem, Self.Rank)`) against a concrete impl type to infer missing associated types/constants.
#[allow(clippy::too_many_arguments)]
fn unify_req_type(
    f: &mut Folder<'_>,
    file: crate::ids::FileId,
    env: &Env,
    subject: IdentifierId,
    missing: &[IdentifierId],
    mut pat_node: NodeId,
    actual_ty: TypeId,
    out: &mut InferredAssocs,
) -> Result<(), Stop> {
    let s = f.s;
    if s.types.is_open(actual_ty) {
        return Ok(());
    }
    let tree = s.sources.tree(file);
    loop {
        match tree.kind(pat_node) {
            K::Paren | K::WithMode => pat_node = tree.child(pat_node, 0),
            _ => break,
        }
    }
    if let Some(assoc) = assoc_member_name(f, file, subject, pat_node)
        && missing.contains(&assoc)
    {
        out.record(assoc, CtValue::Type(actual_ty));
        return Ok(());
    }
    match tree.kind(pat_node) {
        K::Call => {
            let callee = tree.child(pat_node, 0);
            let base = match f.fold(env, callee) {
                Ok(CtValue::Type(bt)) => bt,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                _ => return Ok(()),
            };
            let Type::Nominal { entity: want_ent, .. } = *s.types.get(base) else {
                return Ok(());
            };
            let Type::Nominal { entity: act_ent, args: act_args } = s.types.get(actual_ty).clone() else {
                return Ok(());
            };
            if want_ent != act_ent {
                return Ok(());
            }
            let pat_args: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(pat_node).skip(1).collect();
            if pat_args.len() != act_args.len() {
                return Ok(());
            }
            for (&pa, aa) in pat_args.iter().zip(act_args.iter()) {
                match aa {
                    CtValue::Type(at) => unify_req_type(f, file, env, subject, missing, pa, *at, out)?,
                    _ => {
                        if let Some(assoc) = assoc_member_name(f, file, subject, pa)
                            && missing.contains(&assoc)
                        {
                            out.record(assoc, aa.clone());
                        }
                    }
                }
            }
        }
        K::Tuple => {
            let Type::Tuple { elems: act_elems, .. } = s.types.get(actual_ty).clone() else {
                return Ok(());
            };
            let pat_elems: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(pat_node).collect();
            if pat_elems.len() != act_elems.len() {
                return Ok(());
            }
            for (&pe, &ae) in pat_elems.iter().zip(act_elems.iter()) {
                unify_req_type(f, file, env, subject, missing, pe, ae, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Infers any omitted associated types (`Elem`, `Item`, `Error`, `Output`) and associated constants
/// (`Rank` from `...[Self.Rank]`) of trait `h` (applied to `trait_args`) for concrete type `t` by
/// structurally matching `h`'s required method signatures against `exts`.
fn infer_assoc(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    h: &TraitHeader,
    trait_args: &[CtValue],
    t: TypeId,
    exts: &[(smallvec::SmallVec<[CtValue; 2]>, std::borrow::Cow<'_, [(IdentifierId, EntityId)]>)],
) -> Result<InferredAssocs, Stop> {
    let s = f.s;
    let deferred = s.types.deferred();
    let mut missing = smallvec::SmallVec::<[IdentifierId; 4]>::new();
    for r in &h.required {
        if r.kind == ReqKind::AssocType
            && !exts.iter().any(|(_, members)| members.iter().any(|&(m, _)| m == r.name))
            && !missing.contains(&r.name)
        {
            missing.push(r.name);
        }
    }
    let mut out = InferredAssocs::default();
    if missing.is_empty() {
        return Ok(out);
    }

    for r in &h.required {
        if r.kind == ReqKind::AssocType {
            continue;
        }
        let file = s.entities.get(r.of).file;
        let tree = s.sources.tree(file);
        let (params_node, res_pat) = match tree.kind(r.node) {
            K::Const => {
                let func = tree.child(r.node, 3);
                if tree.kind(func) != K::Fn {
                    continue;
                }
                (tree.child(func, 1), tree.child(func, 2))
            }
            K::Call => match tree.nodes(r.node).nth(2) {
                Some(sig) if tree.kind(sig) == K::Fn => (tree.child(sig, 1), tree.child(sig, 2)),
                Some(sig) if tree.kind(sig) == K::FnType => (tree.child(sig, 0), tree.child(sig, 1)),
                _ => continue,
            },
            _ => continue,
        };
        let subject = subject_of(f, r.of);
        let mut env = Env::new(file);
        env.bind(subject, CtValue::Type(t));
        env.bind(s.common.self_type, CtValue::Type(t));
        if let Header::Trait(rth) = f.header(r.of)?
            && !rth.params.is_empty()
        {
            let type_ty = s.types.type_type();
            let params: smallvec::SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 2]> =
                rth.params.iter().map(|p| (p.name, p.ty, p.default)).collect();
            for (i, (pname, pty, pdefault)) in params.into_iter().enumerate() {
                if let Some(arg) = trait_args.get(i) {
                    env.bind(pname, arg.clone());
                } else if let Some(def) = pdefault {
                    let exp = (pty != type_ty).then_some(pty);
                    match f.fold_expected(&env, def, exp) {
                        Ok(v) => env.bind(pname, v),
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        Err(_) => {}
                    }
                }
            }
        }

        // Collect required non-receiver params.
        let mut req_params = smallvec::SmallVec::<[NodeId; 4]>::new();
        let mut req_v_idx: Option<usize> = None;
        for p in tree.nodes(params_node) {
            match tree.kind(p) {
                K::Param => {
                    let name_node = tree.child(p, 2);
                    if tree.kind(name_node) == K::Name && f.ident(file, name_node).0 == s.common.self_ {
                        continue;
                    }
                    req_params.push(p);
                }
                K::VariadicParam => {
                    req_v_idx = Some(req_params.len());
                    req_params.push(p);
                }
                _ => {}
            }
        }

        // Pre-fold any concrete required parameter types (those not mentioning missing assoc types)
        // so parameterized traits like `TryFrom(Src)` / `Add(Rhs)` filter to the matching overload
        // and can instantiate generic witness methods (`fn(value: move $Src) -> ... where ...`).
        let mut want_params = smallvec::SmallVec::<[TypeId; 4]>::new();
        if req_v_idx.is_none() {
            for &rp in &req_params {
                let mut ty_node = tree.child(rp, 3);
                while tree.kind(ty_node) == K::WithMode {
                    ty_node = tree.child(ty_node, 0);
                }
                if matches!(tree.kind(ty_node), K::Binder | K::Wildcard | K::SomeType)
                    || f.alternatives(file, ty_node).is_some()
                    || assoc_member_name(f, file, subject, ty_node).is_some_and(|a| missing.contains(&a))
                {
                    want_params.push(deferred);
                    continue;
                }
                let prev_infer = f.allow_infer;
                let saved_probs = f.problems.len();
                f.allow_infer = true;
                let folded = f.ty(&env, ty_node);
                f.allow_infer = prev_infer;
                match folded {
                    Ok(pt) => want_params.push(pt),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => {
                        f.problems.truncate(saved_probs);
                        want_params.push(deferred);
                    }
                }
            }
        }

        // Find matching impl member(s) named `r.name` with the right receiver kind.
        let mut candidates = smallvec::SmallVec::<[(EntityId, usize); 2]>::new();
        for (ext_idx, (_, members)) in exts.iter().enumerate() {
            for &(m_name, m) in members.iter() {
                if m_name == r.name {
                    candidates.push((m, ext_idx));
                }
            }
        }
        for &(m, ext_idx) in &candidates {
            let Header::Function(mh) = f.header(m)? else { continue };
            let receiver = mh.params.first().is_some_and(|p| p.name == s.common.self_);
            if receiver != (r.kind == ReqKind::Method) {
                continue;
            }
            let ext = s.entities.get(m).owner;
            let ext_args = &exts[ext_idx].0;
            let concrete = |ty: TypeId| match ext {
                Some(x) if !ext_args.is_empty() => crate::types::subst::subst(s, ty, x, ext_args),
                _ => ty,
            };
            let impl_params = &mh.params[usize::from(receiver)..];

            if let Some(vi) = req_v_idx {
                let pre = vi;
                let post = req_params.len() - 1 - vi;
                let vp = req_params[vi];
                let count_node = tree.child(vp, 2);
                let elem_pat = tree.child(vp, 4);

                let impl_vi = impl_params.iter().position(|p| p.variadic.is_some());
                match impl_vi {
                    Some(ivi) if ivi == pre && impl_params.len() == req_params.len() => {
                        for k in 0..pre {
                            unify_req_type(f, file, &env, subject, &missing, tree.child(req_params[k], 3), concrete(impl_params[k].ty), &mut out)?;
                        }
                        match impl_params[ivi].variadic {
                            Some(super::header::Variadic::Fixed { elem, count, count_node: impl_count_node }) => {
                                let n = resolve_variadic_count(
                                    f,
                                    m,
                                    ext_args,
                                    count,
                                    concrete(impl_params[ivi].ty),
                                    impl_count_node,
                                )?;
                                if let Some(n) = n
                                    && let Some(assoc) = assoc_member_name(f, file, subject, count_node)
                                    && missing.contains(&assoc)
                                {
                                    out.record(assoc, CtValue::Int(i128::from(n)));
                                }
                                let resolved_elem = resolve_member_ty(f, m, ext_args, elem)?;
                                unify_req_type(f, file, &env, subject, &missing, elem_pat, resolved_elem, &mut out)?;
                            }
                            Some(super::header::Variadic::Slice { elem }) if tree.kind(count_node) == K::None => {
                                unify_req_type(f, file, &env, subject, &missing, elem_pat, concrete(elem), &mut out)?;
                            }
                            _ => {}
                        }
                        for k in 0..post {
                            unify_req_type(
                                f,
                                file,
                                &env,
                                subject,
                                &missing,
                                tree.child(req_params[vi + 1 + k], 3),
                                concrete(impl_params[ivi + 1 + k].ty),
                                &mut out,
                            )?;
                        }
                    }
                    None if tree.kind(count_node) != K::None && impl_params.len() >= pre + post => {
                        // Impl uses `n` scalar parameters matching `...[Self.Rank] i: T`!
                        let n = (impl_params.len() - pre - post) as u64;
                        if let Some(assoc) = assoc_member_name(f, file, subject, count_node)
                            && missing.contains(&assoc)
                        {
                            out.record(assoc, CtValue::Int(i128::from(n)));
                        }
                        for k in 0..pre {
                            unify_req_type(f, file, &env, subject, &missing, tree.child(req_params[k], 3), concrete(impl_params[k].ty), &mut out)?;
                        }
                        for k in 0..n as usize {
                            unify_req_type(f, file, &env, subject, &missing, elem_pat, concrete(impl_params[pre + k].ty), &mut out)?;
                        }
                        for k in 0..post {
                            unify_req_type(
                                f,
                                file,
                                &env,
                                subject,
                                &missing,
                                tree.child(req_params[vi + 1 + k], 3),
                                concrete(impl_params[pre + n as usize + k].ty),
                                &mut out,
                            )?;
                        }
                    }
                    _ => continue,
                }
                if tree.kind(res_pat) != K::None {
                    let actual_res = match mh.result {
                        Some(r) => resolve_member_ty(f, m, ext_args, r)?,
                        None => s.types.unit(),
                    };
                    unify_req_type(f, file, &env, subject, &missing, res_pat, actual_res, &mut out)?;
                }
            } else if let Some((_, MemberParams::Fixed(impl_flat), actual_res)) = member_sig(f, m, ext_args)? {
                if impl_flat.len() != req_params.len() {
                    continue;
                }
                if !impl_flat
                    .iter()
                    .zip(&want_params)
                    .all(|(&a, &w)| w == deferred || ty_matches_pattern(s, a, w))
                {
                    continue;
                }
                for (&rp, &at) in req_params.iter().zip(impl_flat.iter()) {
                    unify_req_type(f, file, &env, subject, &missing, tree.child(rp, 3), at, &mut out)?;
                }
                if tree.kind(res_pat) != K::None {
                    unify_req_type(f, file, &env, subject, &missing, res_pat, actual_res, &mut out)?;
                }
            } else if let Some((inst_params, inst_res)) =
                instantiate_generic_member_sig(f, from, m, ext_args, r.kind == ReqKind::Method, &want_params, deferred)?
            {
                for (&rp, &at) in req_params.iter().zip(inst_params.iter()) {
                    unify_req_type(f, file, &env, subject, &missing, tree.child(rp, 3), at, &mut out)?;
                }
                if tree.kind(res_pat) != K::None {
                    unify_req_type(f, file, &env, subject, &missing, res_pat, inst_res, &mut out)?;
                }
            }
        }
    }
    Ok(out)
}

/// Resolves all implicit view coercions `(target_ty, method_entity, mode_binder)` available on concrete type `ty`
/// via `extend ...: View(Target)` (checking `.in` when `!mutable` and `.inout` when `mutable`).
pub fn view_coercions_of(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    ty: TypeId,
    mutable: bool,
) -> Result<smallvec::SmallVec<[(TypeId, EntityId, Option<u16>); 2]>, Stop> {
    let s = f.s;
    let mut out = smallvec::SmallVec::new();
    if s.types.is_open(ty) || ty == s.types.error() || ty == s.types.never() || ty == s.types.type_type() {
        return Ok(out);
    }
    let Some(view_trait) = s.well_known.view else {
        return Ok(out);
    };
    let want_method = s.common.as_view;

    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).lookup_scope() else {
            continue;
        };
        if !scope.may_have_ext_member(want_method) {
            continue;
        }
        for (ext, members) in scope.extensions() {
            let ext_entity = *s.entities.get(*ext);
            let ext_tree = s.sources.tree(ext_entity.file);
            let supers_node = ext_tree.child(ext_entity.node, 1);
            if ext_tree.kind(supers_node) == K::None {
                continue;
            }
            let has_want = members.iter().any(|&(m_name, _)| m_name == want_method);
            if !has_want {
                continue;
            }
            let Header::Extension { target, binders, where_, traits } = f.header(*ext)? else {
                continue;
            };
            let (target, binders, where_, traits) = (*target, binders.clone(), *where_, traits.clone());
            let mut matched_view_targets: smallvec::SmallVec<[TypeId; 2]> = smallvec::SmallVec::new();
            for &tr_ty in &traits {
                if let Type::Nominal { entity: tr_e, args } = s.types.get(tr_ty)
                    && *tr_e == view_trait
                    && let Some(CtValue::Type(vt)) = args.first()
                {
                    matched_view_targets.push(*vt);
                }
            }
            if matched_view_targets.is_empty() {
                continue;
            }
            let Some(ext_args) = match_extension_target(f, *ext, target, ty, &binders)? else {
                continue;
            };
            if let Some(w) = where_
                && !extension_where_holds(f, from, *ext, ty, &binders, &ext_args, w)?
            {
                continue;
            }
            for &(m_name, method_id) in members.iter() {
                if m_name != want_method {
                    continue;
                }
                let Header::Function(mh) = f.header(method_id)? else {
                    continue;
                };
                let has_mode_poly = !mh.mode_binders.is_empty();
                let self_mode = mh.params.first().map_or(Mode::In, |p| p.mode);
                let self_mode_binder = mh.params.first().and_then(|p| p.mode_binder);
                let mode_ok = if mutable {
                    if has_mode_poly {
                        self_mode_binder.is_some()
                            && witness_mode_where_holds(f, method_id, ty, *ext, &ext_args, 1)?
                    } else {
                        self_mode == Mode::Inout
                    }
                } else if has_mode_poly {
                    witness_mode_where_holds(f, method_id, ty, *ext, &ext_args, 0)?
                } else {
                    matches!(self_mode, Mode::In | Mode::Default)
                };
                if !mode_ok {
                    continue;
                }
                let mode_binder = has_mode_poly.then_some(super::header::MODE_BINDERS);
                for &vt in &matched_view_targets {
                    let concrete_target = crate::types::subst::subst(s, vt, *ext, &ext_args);
                    if concrete_target != ty && !out.iter().any(|&(t, _, _)| t == concrete_target) {
                        out.push((concrete_target, method_id, mode_binder));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Evaluates a witness function `m`'s `where_` clauses when its first mode binder `$m` is bound to `access`
/// (`0 = .in`, `1 = .inout`, `2 = .move`). Returns `true` if all `where_` clauses hold.
pub(crate) fn witness_mode_where_holds(
    f: &mut Folder<'_>,
    m: EntityId,
    ty: TypeId,
    ext: EntityId,
    ext_args: &[CtValue],
    access: u8,
) -> Result<bool, Stop> {
    let s = f.s;
    let Header::Function(fh) = f.header(m)? else {
        return Ok(false);
    };
    if fh.where_.is_empty() {
        return Ok(true);
    }
    let where_nodes = fh.where_.clone();
    let mode_name = fh.mode_binders.first().copied();
    let m_file = s.entities.get(m).file;
    let mut env = Env::new(m_file);
    env.bind(s.common.self_type, CtValue::Type(ty));
    if let Header::Extension { binders, .. } = f.header(ext)? {
        let binders = binders.clone();
        for (b, v) in binders.iter().zip(ext_args.iter()) {
            env.bind(*b, v.clone());
        }
    }
    if let Some(mn) = mode_name
        && let Some(acc_val) = super::header::access_ct_value(s, access)
    {
        if let Some(acc_e) = s.well_known.access_ty {
            let acc_ty = s.types.intern(Type::Nominal { entity: acc_e, args: Box::new([]) });
            env.bind_typed(mn, acc_val, acc_ty);
        } else {
            env.bind(mn, acc_val);
        }
    }
    for w in where_nodes {
        match f.fold(&env, w) {
            Ok(CtValue::Bool(true)) => {}
            Ok(CtValue::Bool(false)) => return Ok(false),
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Resolves single-step place indirection (`core.deref.Deref`) for concrete type `ty` (or the internal `Type::Ptr` primitive).
pub fn deref_step_of(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    ty: TypeId,
) -> Result<Option<DerefStep>, Stop> {
    let s = f.s;
    if let Type::Ptr { pointee } = *s.types.get(ty) {
        return Ok(Some(DerefStep {
            target: pointee,
            deref_method: None,
            mode_binder: None,
            mut_method: None,
            mut_mode_binder: None,
            move_method: None,
            move_mode_binder: None,
            can_mut: true,
            can_move: false,
            is_unsafe: true,
            mut_requires_inout_self: false,
            is_raw_ptr: true,
        }));
    }
    if matches!(s.types.get(ty), Type::Param { .. } | Type::Deferred | Type::Dependent { .. })
        || ty == s.types.error()
        || ty == s.types.never()
        || ty == s.types.type_type()
    {
        return Ok(None);
    }
    let Some(deref_trait) = s.well_known.deref else {
        return Ok(None);
    };
    let cacheable = !s.types.is_open(ty) && f.assoc_overrides.is_empty();
    if cacheable {
        if let Some(caches) = f.caches.as_deref()
            && let Some(&cached) = caches.deref_steps.get(&(from, ty))
        {
            return Ok(cached);
        }
        if let Some(cached) = s.trait_cache.deref_steps.get(&(from, ty)).map(|v| *v) {
            if let Some(caches) = f.caches.as_deref_mut() {
                caches.deref_steps.insert((from, ty), cached);
            }
            return Ok(cached);
        }
    }

    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    if let Type::Nominal { entity, .. } = s.types.get(ty) {
        files.push(s.entities.get(*entity).file);
    }
    files.push(s.entities.get(deref_trait).file);
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    let mut has_deref = false;
    let mut deref_ms: smallvec::SmallVec<[(EntityId, EntityId, smallvec::SmallVec<[CtValue; 2]>); 3]> =
        smallvec::SmallVec::new();

    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).lookup_scope() else {
            continue;
        };
        if !scope.may_have_ext_member(s.common.deref) {
            continue;
        }
        for (ext, members) in scope.extensions() {
            let ext_entity = *s.entities.get(*ext);
            let ext_tree = s.sources.tree(ext_entity.file);
            if ext_tree.kind(ext_tree.child(ext_entity.node, 1)) == K::None {
                continue;
            }
            let Header::Extension { target, binders, where_, traits } = f.header(*ext)? else {
                continue;
            };
            let (target, binders, where_, traits) = (*target, binders.clone(), *where_, traits.clone());
            if traits.is_empty() {
                continue;
            }
            let mut ext_has_deref = false;
            for &tr_ty in &traits {
                if let Type::Nominal { entity: tr_e, .. } = s.types.get(tr_ty)
                    && trait_refines(f, *tr_e, deref_trait)?
                {
                    ext_has_deref = true;
                    break;
                }
            }
            if !ext_has_deref {
                continue;
            }
            let Some(ext_args) = match_extension_target(f, *ext, target, ty, &binders)? else {
                continue;
            };
            if let Some(w) = where_
                && !extension_where_holds(f, from, *ext, ty, &binders, &ext_args, w)?
            {
                continue;
            }
            has_deref = true;
            for &(m_name, m_id) in members.iter() {
                if m_name == s.common.deref && !deref_ms.iter().any(|&(id, _, _)| id == m_id) {
                    deref_ms.push((m_id, *ext, ext_args.clone()));
                }
            }
        }
    }

    let step = if has_deref {
        if deref_ms.is_empty() {
            let ms = members_of(f, from, ty, Some(s.common.deref))?;
            for (m_id, args) in ms {
                if let Some(ext) = s.entities.get(m_id).owner {
                    deref_ms.push((m_id, ext, args.into_iter().collect()));
                }
            }
        }
        let mut target_opt: Option<TypeId> = None;
        let mut read_m: Option<(EntityId, Option<u16>)> = None;
        let mut mut_m: Option<(EntityId, Option<u16>, bool)> = None;
        let mut move_m: Option<(EntityId, Option<u16>)> = None;
        let mut any_unsafe = false;
        for (dm, dm_ext, dm_args) in &deref_ms {
            let Header::Function(fh) = f.header(*dm)? else {
                continue;
            };
            let raw_target = fh.result.unwrap_or_else(|| s.types.unit());
            let target = crate::types::subst::subst(s, raw_target, *dm_ext, dm_args);
            if target_opt.is_none() {
                target_opt = Some(target);
            }
            any_unsafe |= fh.is_unsafe;
            let has_mode_poly = !fh.mode_binders.is_empty();
            let self_mode = fh.params.first().map_or(Mode::In, |p| p.mode);
            let self_mode_binder = fh.params.first().and_then(|p| p.mode_binder);
            let res_mode = fh.result_mode;
            let res_mode_binder = fh.result_mode_binder;
            if has_mode_poly {
                let mb = Some(super::header::MODE_BINDERS);
                if read_m.is_none() && witness_mode_where_holds(f, *dm, ty, *dm_ext, dm_args, 0)? {
                    read_m = Some((*dm, mb));
                }
                if mut_m.is_none()
                    && res_mode_binder.is_some()
                    && witness_mode_where_holds(f, *dm, ty, *dm_ext, dm_args, 1)?
                {
                    let req_inout = self_mode_binder.is_some() || self_mode == Mode::Inout;
                    mut_m = Some((*dm, mb, req_inout));
                }
                if move_m.is_none()
                    && self_mode_binder.is_some()
                    && res_mode_binder.is_some()
                    && witness_mode_where_holds(f, *dm, ty, *dm_ext, dm_args, 2)?
                {
                    move_m = Some((*dm, mb));
                }
            } else {
                if read_m.is_none()
                    && matches!(self_mode, Mode::In | Mode::Default)
                    && matches!(res_mode, Mode::In | Mode::Default)
                {
                    read_m = Some((*dm, None));
                }
                if mut_m.is_none() && res_mode == Mode::Inout {
                    mut_m = Some((*dm, None, self_mode == Mode::Inout));
                }
                if move_m.is_none() && self_mode == Mode::Move {
                    move_m = Some((*dm, None));
                }
            }
        }
        if let Some(target) = target_opt {
            let fallback = deref_ms.first().map(|&(dm, _, _)| (dm, None));
            let (deref_method, mode_binder) = match read_m.or(fallback) {
                Some((m, mb)) => (Some(m), mb),
                None => (None, None),
            };
            let (mut_method, mut_mode_binder, can_mut, mut_requires_inout_self) = match mut_m {
                Some((m, mb, req_inout)) => (Some(m), mb, true, req_inout),
                None => (None, None, false, false),
            };
            let (move_method, move_mode_binder, can_move) = match move_m {
                Some((m, mb)) => (Some(m), mb, true),
                None => (None, None, false),
            };
            Some(DerefStep {
                target,
                deref_method,
                mode_binder,
                mut_method,
                mut_mode_binder,
                move_method,
                move_mode_binder,
                can_mut,
                can_move,
                is_unsafe: any_unsafe,
                mut_requires_inout_self,
                is_raw_ptr: false,
            })
        } else {
            None
        }
    } else {
        None
    };

    if cacheable {
        s.trait_cache.deref_steps.insert((from, ty), step);
        if let Some(caches) = f.caches.as_deref_mut() {
            caches.deref_steps.insert((from, ty), step);
        }
    }
    Ok(step)
}

/// Resolves an associated type or constant `name` on concrete type `ty` by inferring it from witness methods of
/// any trait that an extension of `ty` conforms to (`extend T: Tr { ... }`). Returns `None` if no conformance
/// uniquely determines `name`.
pub fn inferred_assoc_of(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    ty: TypeId,
    name: IdentifierId,
) -> Result<Option<CtValue>, Stop> {
    let s = f.s;
    if s.types.is_open(ty) {
        return Ok(None);
    }
    if f.inferring_assocs.contains(&(ty, name)) {
        f.cycle_hit = true;
        return Ok(None);
    }
    let cacheable = f.assoc_overrides.is_empty();
    if cacheable {
        if let Some(caches) = f.caches.as_deref()
            && let Some(cached) = caches.inferred_assocs.get(&(from, ty, name))
        {
            return Ok(cached.clone());
        }
        if let Some(cached) = s.trait_cache.inferred_assocs.get(&(from, ty, name)).map(|v| v.clone()) {
            if let Some(caches) = f.caches.as_deref_mut() {
                caches.inferred_assocs.insert((from, ty, name), cached.clone());
            }
            return Ok(cached);
        }
    }
    let prev_cycle_hit = f.cycle_hit;
    f.cycle_hit = false;
    f.inferring_assocs.push((ty, name));
    let result = (|| -> Result<Option<CtValue>, Stop> {
        let mut files = crate::names::scope::visible_modules(&s.sources, from);
        if let Type::Nominal { entity, .. } = s.types.get(ty) {
            files.push(s.entities.get(*entity).file);
        }
        let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
        let mut seen_traits: smallvec::SmallVec<[EntityId; 4]> = smallvec::SmallVec::new();
        let mut found: Option<CtValue> = None;

        for file in files {
            if seen.contains(&file) {
                continue;
            }
            seen.push(file);
            let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
            for (ext, _) in scope.extensions() {
                let ext_entity = *s.entities.get(*ext);
                let ext_tree = s.sources.tree(ext_entity.file);
                let supers_node = ext_tree.child(ext_entity.node, 1);
                if ext_tree.kind(supers_node) == K::None {
                    continue;
                }
                let Header::Extension { target, binders, where_, .. } = f.header(*ext)? else { continue };
                let target = *target;
                let binders = binders.clone();
                let where_ = *where_;
                let mut binds: smallvec::SmallVec<[Option<CtValue>; 4]> = smallvec::SmallVec::from_elem(None, binders.len());
                if !crate::types::subst::unify(s, target, ty, *ext, &mut binds) {
                    continue;
                }
                let Some(ext_args) = binds.into_iter().collect::<Option<smallvec::SmallVec<[CtValue; 2]>>>() else {
                    continue;
                };
                if let Some(w) = where_
                    && !extension_where_holds(f, from, *ext, ty, &binders, &ext_args, w)?
                {
                    continue;
                }
                let mut ext_env = Env::new(ext_entity.file);
                super::header::extension_env(f, &mut ext_env, *ext, target, &binders);
                let traits = supers(f, &ext_env, supers_node)?;
                for tr in traits {
                    if seen_traits.contains(&tr) {
                        continue;
                    }
                    seen_traits.push(tr);
                    let Header::Trait(th) = f.header(tr)? else { continue };
                    if !th.required.iter().any(|r| r.kind == ReqKind::AssocType && r.name == name) {
                        continue;
                    }
                    let exts = matching_extensions(f, from, Some(tr), ty, &[], th)?;
                    let inferred = infer_assoc(f, from, th, &[], ty, &exts)?;
                    if let Some(val) = inferred.get(name) {
                        match &found {
                            None => found = Some(val.clone()),
                            Some(prev) if prev == val => {}
                            Some(_) => return Ok(None),
                        }
                    }
                }
            }
        }
        Ok(found)
    })();
    f.inferring_assocs.pop();
    let hit = f.cycle_hit;
    f.cycle_hit |= prev_cycle_hit;
    if cacheable
        && !hit
        && let Ok(ref val) = result
    {
        s.trait_cache.inferred_assocs.insert((from, ty, name), val.clone());
        if let Some(caches) = f.caches.as_deref_mut() {
            caches.inferred_assocs.insert((from, ty, name), val.clone());
        }
    }
    result
}

/// The parameter types (after the receiver) and result a requirement asks for, with the subject bound to `t`; none when
/// they can't be folded (then any signature is taken).
fn required_sig(
    f: &mut Folder<'_>,
    r: &Requirement,
    t: TypeId,
    inferred: &InferredAssocs,
    trait_args: &[CtValue],
) -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
    let saved_len = f.assoc_overrides.len();
    for (name, val) in &inferred.values {
        if !inferred.conflicts.iter().any(|(cn, _, _)| cn == name) {
            f.assoc_overrides.push((t, *name, val.clone()));
        }
    }
    let out = required_sig_inner(f, r, t, trait_args);
    f.assoc_overrides.truncate(saved_len);
    out
}

fn required_sig_inner(
    f: &mut Folder<'_>,
    r: &Requirement,
    t: TypeId,
    trait_args: &[CtValue],
) -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
    let s = f.s;
    let file = s.entities.get(r.of).file;
    let tree = s.sources.tree(file);
    let mut env = Env::new(file);
    env.bind(subject_of(f, r.of), CtValue::Type(t));
    env.bind(s.common.self_type, CtValue::Type(t));
    if let Header::Trait(th) = f.header(r.of)?
        && !th.params.is_empty()
    {
        let params: smallvec::SmallVec<[(IdentifierId, Option<NodeId>); 2]> =
            th.params.iter().map(|p| (p.name, p.default)).collect();
        for (i, (pname, pdefault)) in params.into_iter().enumerate() {
            if let Some(arg) = trait_args.get(i) {
                env.bind(pname, arg.clone());
            } else if let Some(def) = pdefault {
                match f.fold(&env, def) {
                    Ok(v) => env.bind(pname, v),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => return Ok(None),
                }
            } else {
                return Ok(None);
            }
        }
    }
    let fold = |f: &mut Folder<'_>, n: NodeId| -> Result<Option<TypeId>, Stop> {
        let prev_infer = f.allow_infer;
        f.allow_infer = true;
        let res = match f.ty(&env, n) {
            Ok(t) => Ok(Some(t)),
            Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
            Err(_) => Ok(None),
        };
        f.allow_infer = prev_infer;
        res
    };
    let fold_fn_parts = |f: &mut Folder<'_>, params_node: NodeId, result_node: NodeId| -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
        let mut params = smallvec::SmallVec::new();
        for p in tree.nodes(params_node) {
            match tree.kind(p) {
                K::Param => {
                    let name_node = tree.child(p, 2);
                    if tree.kind(name_node) == K::Name && f.ident(file, name_node).0 == s.common.self_ {
                        continue;
                    }
                    let mut ty = tree.child(p, 3);
                    while tree.kind(ty) == K::WithMode {
                        ty = tree.child(ty, 0);
                    }
                    if matches!(tree.kind(ty), K::Binder | K::Wildcard | K::SomeType) {
                        return Ok(None);
                    }
                    match fold(f, ty)? {
                        Some(t) => params.push(t),
                        None => return Ok(None),
                    }
                }
                K::VariadicParam => {
                    let count_node = tree.child(p, 2);
                    let mut ty = tree.child(p, 4);
                    while tree.kind(ty) == K::WithMode {
                        ty = tree.child(ty, 0);
                    }
                    let Some(elem) = fold(f, ty)? else { return Ok(None) };
                    match tree.kind(count_node) {
                        K::None => params.push(super::header::slice_type(s, elem)),
                        K::Binder | K::Wildcard => return Ok(None),
                        _ => match f.fold(&env, count_node) {
                            Ok(CtValue::Int(n)) if n >= 0 => {
                                for _ in 0..n as usize {
                                    params.push(elem);
                                }
                            }
                            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                            _ => return Ok(None),
                        },
                    }
                }
                _ => return Ok(None),
            }
        }
        let result = if tree.kind(result_node) == K::None {
            s.types.unit()
        } else {
            let mut result = result_node;
            while tree.kind(result) == K::WithMode {
                result = tree.child(result, 0);
            }
            match fold(f, result)? {
                Some(t) => t,
                None => return Ok(None),
            }
        };
        Ok(Some((params, result)))
    };
    match tree.kind(r.node) {
        // the sugar: `name :: fn(self, b: Self) -> Self`
        K::Const => {
            let func = tree.child(r.node, 3);
            fold_fn_parts(f, tree.child(func, 1), tree.child(func, 2))
        }
        // a registration: `r.method("bark", fn() -> i32)` or `r.method("deref", fn(mode self) -> mode T.Target, ...)`
        K::Call => {
            let Some(sig) = tree.nodes(r.node).nth(2) else { return Ok(None) };
            if tree.kind(sig) == K::Fn {
                return fold_fn_parts(f, tree.child(sig, 1), tree.child(sig, 2));
            }
            if tree.kind(sig) == K::FnType {
                return fold_fn_parts(f, tree.child(sig, 0), tree.child(sig, 1));
            }
            match fold(f, sig)? {
                Some(ft) => match s.types.get(ft) {
                    Type::Fn { params, result, .. } => Ok(Some((params.iter().copied().collect(), *result))),
                    _ => Ok(None),
                },
                None => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Flattened parameter shape of an extension member for trait signature matching.
/// Fixed-arity variadics (`...[N] xs: T`) flatten to `N` copies of `T` so `...[2] i: usize` and `r: usize, c: usize`
/// satisfy each other symmetrically.
enum MemberParams {
    Fixed(smallvec::SmallVec<[TypeId; 4]>),
    Inferred {
        before: smallvec::SmallVec<[TypeId; 4]>,
        elem: TypeId,
        after: smallvec::SmallVec<[TypeId; 2]>,
    },
}

impl MemberParams {
    fn matches(&self, want: &[TypeId]) -> bool {
        match self {
            MemberParams::Fixed(params) => params.as_slice() == want,
            MemberParams::Inferred { before, elem, after } => {
                want.len() >= before.len() + after.len()
                    && &want[..before.len()] == before.as_slice()
                    && &want[want.len() - after.len()..] == after.as_slice()
                    && want[before.len()..want.len() - after.len()].iter().all(|&t| t == *elem)
            }
        }
    }
}

/// The parameter types (after the receiver, when `method`) and result of the member `m` (of an extension with `args`),
/// and whether it has a receiver. None when it is no function or its signature is open.
fn member_sig(f: &mut Folder<'_>, m: EntityId, args: &[CtValue]) -> Result<Option<(bool, MemberParams, TypeId)>, Stop> {
    let s = f.s;
    let Header::Function(h) = f.header(m)? else { return Ok(None) };
    let ext = s.entities.get(m).owner;
    let concrete = |t: TypeId| match ext {
        Some(x) if !args.is_empty() => crate::types::subst::subst(s, t, x, args),
        _ => t,
    };
    let receiver = h.params.first().is_some_and(|p| p.name == s.common.self_);
    let result = match h.result {
        Some(r) => resolve_member_ty(f, m, args, r)?,
        None => s.types.unit(),
    };
    if s.types.is_open(result) {
        return Ok(None);
    }
    let mut fixed = smallvec::SmallVec::<[TypeId; 4]>::new();
    let mut inferred: Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId, smallvec::SmallVec<[TypeId; 2]>)> = None;
    for p in h.params.iter().skip(usize::from(receiver)) {
        match p.variadic {
            Some(super::header::Variadic::Fixed { elem, count, count_node }) => {
                let elem = resolve_member_ty(f, m, args, elem)?;
                if s.types.is_open(elem) {
                    return Ok(None);
                }
                let Some(n) = resolve_variadic_count(f, m, args, count, concrete(p.ty), count_node)? else {
                    return Ok(None);
                };
                for _ in 0..n as usize {
                    if let Some((_, _, ref mut after)) = inferred {
                        after.push(elem);
                    } else {
                        fixed.push(elem);
                    }
                }
            }
            Some(super::header::Variadic::Inferred { elem, .. }) => {
                let elem = concrete(elem);
                if s.types.is_open(elem) {
                    return Ok(None);
                }
                inferred = Some((std::mem::take(&mut fixed), elem, smallvec::SmallVec::new()));
            }
            Some(super::header::Variadic::Slice { .. }) | None => {
                let pt = resolve_member_ty(f, m, args, p.ty)?;
                if s.types.is_open(pt) {
                    return Ok(None);
                }
                if let Some((_, _, ref mut after)) = inferred {
                    after.push(pt);
                } else {
                    fixed.push(pt);
                }
            }
        }
    }
    let params = match inferred {
        Some((before, elem, after)) => MemberParams::Inferred { before, elem, after },
        None => MemberParams::Fixed(fixed),
    };
    Ok(Some((receiver, params, result)))
}

/// Checks whether an associated item's compile-time value `val` matches the type declared on requirement `r`
/// (e.g. `Elem: type` expects `CtValue::Type`, `Rank: usize` expects non-negative `CtValue::Int`, `Flag: bool` expects `CtValue::Bool`).
fn assoc_matches_type(f: &mut Folder<'_>, r: &Requirement, t: TypeId, val: &CtValue) -> Result<bool, Stop> {
    let s = f.s;
    let file = s.entities.get(r.of).file;
    let tree = s.sources.tree(file);
    if tree.kind(r.node) != K::Var {
        return Ok(matches!(val, CtValue::Type(_)));
    }
    let ty_node = tree.child(r.node, 2);
    if tree.kind(ty_node) == K::None {
        return Ok(true);
    }
    let mut env = Env::new(file);
    env.bind(subject_of(f, r.of), CtValue::Type(t));
    env.bind(s.common.self_type, CtValue::Type(t));
    let want_ty = match f.ty(&env, ty_node) {
        Ok(ty) => ty,
        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
        Err(_) => return Ok(true),
    };
    Ok(match s.types.get(want_ty) {
        Type::Type => matches!(val, CtValue::Type(_)),
        Type::Int { signed, lanes: 1, scalable: false, .. } | Type::Index { signed } => match val {
            CtValue::Int(v) => *signed || *v >= 0,
            CtValue::WideInt(v) => *signed || !v.as_integer().is_negative(),
            _ => false,
        },
        Type::Within { .. } => match (val, crate::types::ty::within_range(s, want_ty)) {
            (CtValue::Int(v), Some((_, range, signed))) => {
                crate::types::ty::i128_to_pattern(*v, range.bits, signed).is_some_and(|p| range.holds(p))
            }
            _ => false,
        },
        Type::Mask { lanes: 1, scalable: false } => matches!(val, CtValue::Bool(_)),
        Type::Float { lanes: 1, scalable: false, .. } => matches!(val, CtValue::Float(_) | CtValue::Float128(_)),
        _ => !matches!(val, CtValue::Type(_)),
    })
}

/// Evaluates an explicit associated member `m` (with extension arguments `args`) to its `CtValue`, if it is a constant/type.
fn explicit_assoc_value(
    f: &mut Folder<'_>,
    m: EntityId,
    t: TypeId,
    args: &[CtValue],
) -> Result<Option<CtValue>, Stop> {
    let s = f.s;
    let ext = s.entities.get(m).owner;
    match f.header(m)? {
        Header::Constant(CtValue::Type(mt)) if *mt == s.types.deferred() => {
            if let Some(x) = ext && !args.is_empty() {
                return match f.eval_ext_constant_typed(m, x, t, args) {
                    Ok((val, _)) => Ok(Some(val)),
                    Err(Stop::Generic | Stop::Failed) => Ok(None),
                    Err(wait) => Err(wait),
                };
            }
            Ok(None)
        }
        Header::Constant(v) => {
            let v = v.clone();
            Ok(Some(match (v, ext) {
                (CtValue::Param { owner, index }, Some(x)) if owner == x => {
                    args.get(index as usize).cloned().unwrap_or(CtValue::Param { owner, index })
                }
                (CtValue::Type(mt), Some(x)) if !args.is_empty() => {
                    if let Type::Param { owner, index } = *s.types.get(mt)
                        && owner == x
                        && let Some(arg) = args.get(index as usize)
                    {
                        arg.clone()
                    } else {
                        CtValue::Type(crate::types::subst::subst(s, mt, x, args))
                    }
                }
                (other, _) => other,
            }))
        }
        Header::None => {
            if let Some(x) = ext
                && matches!(s.entities.get(m).kind, EntityKind::Constant)
                && !args.is_empty()
            {
                return match f.eval_ext_constant_typed(m, x, t, args) {
                    Ok((val, _)) => Ok(Some(val)),
                    Err(Stop::Generic | Stop::Failed) => Ok(None),
                    Err(wait) => Err(wait),
                };
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Returns `true` if `sub` is `want` or refines `want` via its `supers` chain.
fn trait_refines(f: &mut Folder<'_>, sub: EntityId, want: EntityId) -> Result<bool, Stop> {
    if sub == want {
        return Ok(true);
    }
    let Header::Trait(h) = f.header(sub)? else {
        return Ok(false);
    };
    for &up in &h.supers {
        if trait_refines(f, up, want)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks whether a visible `extend` block on `t` explicitly declares conformance to `(tr, trait_args)`
/// (required when `tr` is marked `@explicit`). Wildcard trait args (`extend $Dst: From(_)`) are represented as
/// `Type::Deferred` and match any concrete trait argument (leaving member-signature and `where` checking to enforce
/// the exact pairs).
fn has_explicit_conformance(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    trait_args: &[CtValue],
    t: TypeId,
) -> Result<bool, Stop> {
    let s = f.s;
    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    if let Type::Nominal { entity, .. } = s.types.get(t) {
        files.push(s.entities.get(*entity).file);
    }
    for arg in trait_args {
        if let CtValue::Type(at) = arg
            && let Type::Nominal { entity, .. } = s.types.get(*at)
        {
            files.push(s.entities.get(*entity).file);
        }
    }
    files.push(s.entities.get(tr).file);
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    let deferred = s.types.deferred();
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
        for (ext, _) in scope.extensions() {
            let ext_entity = *s.entities.get(*ext);
            let ext_tree = s.sources.tree(ext_entity.file);
            if ext_tree.kind(ext_tree.child(ext_entity.node, 1)) == K::None {
                continue;
            }
            let Header::Extension { target, binders, where_, traits } = f.header(*ext)? else {
                continue;
            };
            let (target, binders, where_, traits) = (*target, binders.clone(), *where_, traits.clone());
            if traits.is_empty() {
                continue;
            }
            let mut matching_traits: smallvec::SmallVec<[smallvec::SmallVec<[CtValue; 2]>; 2]> =
                smallvec::SmallVec::new();
            for &tr_ty in &traits {
                if let Type::Nominal { entity: tr_e, args: ext_tr_args } = s.types.get(tr_ty)
                    && trait_refines(f, *tr_e, tr)?
                {
                    matching_traits.push(ext_tr_args.iter().cloned().collect());
                }
            }
            if matching_traits.is_empty() {
                continue;
            }
            let Some(ext_args) = match_extension_target(f, *ext, target, t, &binders)? else {
                continue;
            };
            if let Some(w) = where_
                && !extension_where_holds(f, from, *ext, t, &binders, &ext_args, w)?
            {
                continue;
            }
            for ext_tr_args in matching_traits {
                if trait_args.is_empty() || ext_tr_args.is_empty() {
                    return Ok(true);
                }
                if ext_tr_args.len() != trait_args.len() {
                    continue;
                }
                let args_match = ext_tr_args.iter().zip(trait_args.iter()).all(|(ea, wa)| {
                    if super::header::access_variant_of(s, ea).is_some()
                        && super::header::access_variant_of(s, wa).is_some()
                    {
                        return true;
                    }
                    if super::header::safety_variant_of(s, ea).is_some()
                        && super::header::safety_variant_of(s, wa).is_some()
                    {
                        return true;
                    }
                    match ea {
                        CtValue::Type(et) => {
                            let sub = crate::types::subst::subst(s, *et, *ext, &ext_args);
                            sub == deferred || CtValue::Type(sub) == *wa
                        }
                        other => other == wa,
                    }
                });
                if args_match {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Structural type pattern match where `Type::Deferred` (`_`) matches any concrete type
/// (used for wildcard trait signatures like `tryFrom :: fn(value: move Src) -> Result(Self, _)`).
fn ty_matches_pattern(s: &crate::session::Session, actual: TypeId, pattern: TypeId) -> bool {
    let deferred = s.types.deferred();
    if pattern == deferred || actual == pattern {
        return true;
    }
    match (s.types.get(actual), s.types.get(pattern)) {
        (Type::Nominal { entity: ea, args: aa }, Type::Nominal { entity: ep, args: ap })
            if ea == ep && aa.len() == ap.len() =>
        {
            aa.iter().zip(ap.iter()).all(|(a, p)| match (a, p) {
                (CtValue::Type(at), CtValue::Type(pt)) => ty_matches_pattern(s, *at, *pt),
                _ => a == p,
            })
        }
        (Type::Tuple { elems: ae, names: an }, Type::Tuple { elems: pe, names: pn })
            if an == pn && ae.len() == pe.len() =>
        {
            ae.iter().zip(pe.iter()).all(|(&a, &p)| ty_matches_pattern(s, a, p))
        }
        (Type::Ptr { pointee: a }, Type::Ptr { pointee: p })
        | (Type::MemRef { elem: a, .. }, Type::MemRef { elem: p, .. }) => ty_matches_pattern(s, *a, *p),
        _ => false,
    }
}

/// Instantiates a function-generic extension member `m` against `want_params` (and optional `want_result`),
/// checking its parameter bounds and `where` clauses, and returns its concrete `(params, result)` types on success.
fn instantiate_generic_member_sig(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    m: EntityId,
    ext_args: &[CtValue],
    want_receiver: bool,
    want_params: &[TypeId],
    want_result: TypeId,
) -> Result<Option<(smallvec::SmallVec<[TypeId; 4]>, TypeId)>, Stop> {
    let s = f.s;
    let deferred = s.types.deferred();
    let Header::Function(h) = f.header(m)? else {
        return Ok(None);
    };
    let receiver = h.params.first().is_some_and(|p| p.name == s.common.self_);
    if receiver != want_receiver {
        return Ok(None);
    }
    if h.params.iter().skip(usize::from(receiver)).any(|p| p.variadic.is_some()) {
        return Ok(None);
    }
    let non_recv_params = &h.params[usize::from(receiver)..];
    if non_recv_params.len() != want_params.len() {
        return Ok(None);
    }
    let ext = s.entities.get(m).owner;
    let concrete_ext = |t: TypeId| match ext {
        Some(x) if !ext_args.is_empty() => crate::types::subst::subst(s, t, x, ext_args),
        _ => t,
    };
    let bind_len = if h.nested_binders.is_empty() {
        h.params.len()
    } else {
        crate::types::header::NESTED_BINDERS as usize + h.nested_binders.len()
    };
    let mut fn_binds: smallvec::SmallVec<[Option<CtValue>; 8]> = smallvec::SmallVec::from_elem(None, bind_len);
    for (p, &want_ty) in non_recv_params.iter().zip(want_params.iter()) {
        if want_ty == deferred {
            continue;
        }
        let pt = concrete_ext(p.ty);
        if !crate::types::subst::unify(s, pt, want_ty, m, &mut fn_binds) {
            return Ok(None);
        }
    }
    let res_pat = h.result.map(&concrete_ext).unwrap_or_else(|| s.types.unit());
    if want_result != deferred && !s.types.is_open(want_result) && !matches!(s.types.get(res_pat), Type::Dependent { .. }) {
        if !crate::types::subst::unify(s, res_pat, want_result, m, &mut fn_binds) {
            return Ok(None);
        }
    }
    let m_file = s.entities.get(m).file;
    let mut env = member_ext_env(f, m, ext_args)?.unwrap_or_else(|| Env::new(m_file));
    let type_ty = s.types.type_type();
    for (i, p) in h.params.iter().enumerate() {
        if let Some(Some(val)) = fn_binds.get(i) {
            if let Some(b) = p.binder {
                env.bind(b, val.clone());
            }
            if p.ty == type_ty {
                env.bind(p.name, val.clone());
            }
        }
    }
    for (k, &b) in h.nested_binders.iter().enumerate() {
        if let Some(Some(val)) = fn_binds.get(crate::types::header::NESTED_BINDERS as usize + k) {
            env.bind(b, val.clone());
        }
    }
    for (i, p) in h.params.iter().enumerate() {
        let Some(pred) = p.bound else { continue };
        let Some(Some(CtValue::Type(bt))) = fn_binds.get(i) else { continue };
        let bt = *bt;
        if s.types.is_open(bt) {
            continue;
        }
        let ok = if is_trait(s.entities.get(pred).kind) {
            satisfies_trait(f, from, pred, bt)?
        } else {
            let pred_env = Env::new(m_file);
            matches!(f.apply(&pred_env, s.entities.get(m).node, pred, &[CtValue::Type(bt)])?, CtValue::Bool(true))
        };
        if !ok {
            return Ok(None);
        }
    }
    if !want_params.contains(&deferred) {
        let wheres = h.where_.clone();
        for w in wheres {
            if !eval_where_node(f, from, &env, w)? {
                return Ok(None);
            }
        }
    }
    let fn_args = fn_binds.iter().cloned().collect::<Option<smallvec::SmallVec<[CtValue; 4]>>>();
    let inst_params: smallvec::SmallVec<[TypeId; 4]> = non_recv_params
        .iter()
        .map(|p| {
            let pt = concrete_ext(p.ty);
            if let Some(ref fa) = fn_args {
                crate::types::subst::subst(s, pt, m, fa)
            } else {
                pt
            }
        })
        .collect();
    let actual_res = if let Type::Dependent { node, .. } = *s.types.get(res_pat) {
        match f.ty(&env, node) {
            Ok(t) => t,
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            Err(_) => return Ok(None),
        }
    } else if let Some(ref fa) = fn_args {
        crate::types::subst::subst(s, res_pat, m, fa)
    } else {
        res_pat
    };
    if want_result != deferred && !s.types.is_open(actual_res) && !ty_matches_pattern(s, actual_res, want_result) {
        return Ok(None);
    }
    Ok(Some((inst_params, actual_res)))
}

/// Checks `@unsafe` safety and receiver/result mode compatibility between a trait requirement `r`
/// (with `trait_args` bound for `r.of`'s parameters) and a candidate witness function `m`:
/// - A safe requirement (`!req_unsafe`) rejects `@unsafe` witnesses; an `@unsafe` requirement accepts both.
/// - Supports both `trait` sugar (`K::Const`) and `fn.trait` registrations (`r.method(..., unsafe = ...)`).
/// - Supports mode-polymorphic witnesses (`fn($m self) -> m T where ...` / `fn(in self) -> $m T where ...`),
///   evaluating `m`'s `where_` clauses with the required `Access` bound.
/// - Receiver mode is contravariant: an `in self` witness satisfies an `inout self` requirement (e.g. `Ptr.deref`).
fn member_matches_req_attrs(
    f: &mut Folder<'_>,
    r: &Requirement,
    m: EntityId,
    t: TypeId,
    ext_args: &[CtValue],
    trait_args: &[CtValue],
) -> Result<bool, Stop> {
    let s = f.s;
    let Header::Function(mh) = f.header(m)? else {
        return Ok(true);
    };
    let m_is_unsafe = mh.is_unsafe;
    let m_has_mode_poly = !mh.mode_binders.is_empty();
    let m_self_mode = mh.params.first().map_or(Mode::In, |p| p.mode);
    let m_self_mode_binder = mh.params.first().and_then(|p| p.mode_binder);
    let m_ret_mode = mh.result_mode;
    let m_ret_mode_binder = mh.result_mode_binder;

    let of_file = s.entities.get(r.of).file;
    let tree = s.sources.tree(of_file);
    let lexed = s.sources.lexed(of_file);
    let mut env = Env::new(of_file);
    env.bind(subject_of(f, r.of), CtValue::Type(t));
    env.bind(s.common.self_type, CtValue::Type(t));
    if let Header::Trait(rth) = f.header(r.of)? {
        let _ = bind_trait_params(f, rth, trait_args, &mut env)?;
    }

    let (req_unsafe, params_node, ret_node) = match tree.kind(r.node) {
        K::Const => {
            let u = match tree.attr(lexed, tree.child(r.node, 0), s.common.unsafe_) {
                Some(None) => true,
                Some(Some(cond)) => match f.fold(&env, cond) {
                    Ok(CtValue::Bool(b)) => b,
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => false,
                },
                None => false,
            };
            let func = tree.child(r.node, 3);
            if tree.kind(func) != K::Fn {
                return Ok(u || !m_is_unsafe);
            }
            (u, Some(tree.child(func, 1)), Some(tree.child(func, 2)))
        }
        K::Call => {
            // Check optional `unsafe = <expr>` named arg (or 4th positional arg) on `r.method(...)`.
            let call_args: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(r.node).skip(1).collect();
            let mut unsafe_expr: Option<NodeId> = None;
            let mut pos = 0usize;
            for &a in &call_args {
                if tree.kind(a) == K::NamedArg {
                    let aname = f.ident(of_file, tree.child(a, 0)).0;
                    if aname == s.common.unsafe_ {
                        unsafe_expr = Some(tree.child(a, 1));
                    }
                } else {
                    if pos == 3 {
                        unsafe_expr = Some(a);
                    }
                    pos += 1;
                }
            }
            let u = match unsafe_expr {
                Some(un) => match f.fold(&env, un) {
                    Ok(CtValue::Bool(b)) => b,
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => false,
                },
                None => false,
            };
            let sig = call_args.get(1).copied().map(|a| {
                if tree.kind(a) == K::NamedArg { tree.child(a, 1) } else { a }
            });
            match sig {
                Some(sn) if tree.kind(sn) == K::Fn => (u, Some(tree.child(sn, 1)), Some(tree.child(sn, 2))),
                Some(sn) if tree.kind(sn) == K::FnType => (u, Some(tree.child(sn, 0)), Some(tree.child(sn, 1))),
                _ => (u, None, None),
            }
        }
        _ => (false, None, None),
    };

    if !req_unsafe && m_is_unsafe {
        return Ok(false);
    }

    let resolve_req_mode = |n: NodeId, is_result: bool| -> Mode {
        match super::header::mode_spec(f, of_file, n) {
            super::header::ModeSpec::Fixed(m) => m,
            super::header::ModeSpec::Ref(id) => env
                .get(id)
                .and_then(|v| super::header::access_variant_of(s, v))
                .map_or(Mode::Default, |acc| {
                    if is_result {
                        super::header::access_to_result_mode(acc)
                    } else {
                        super::header::access_to_param_mode(acc)
                    }
                }),
            super::header::ModeSpec::Binder(_) => Mode::Default,
        }
    };

    let mut req_self_mode = Mode::Default;
    if r.kind == ReqKind::Method
        && let Some(pn) = params_node
        && let Some(first_p) = tree.nodes(pn).next()
        && tree.kind(first_p) == K::Param
    {
        let name_node = tree.child(first_p, 2);
        if tree.kind(name_node) == K::Name && f.ident(of_file, name_node).0 == s.common.self_ {
            let mut rm = resolve_req_mode(tree.child(first_p, 1), false);
            let ty_node = tree.child(first_p, 3);
            if rm == Mode::Default && tree.kind(ty_node) == K::WithMode {
                rm = resolve_req_mode(ty_node, false);
            }
            req_self_mode = rm;
        }
    }
    let req_ret_mode = match ret_node {
        Some(rn) if tree.kind(rn) != K::None => resolve_req_mode(rn, true),
        _ => Mode::Default,
    };

    let (eff_self_mode, eff_ret_mode) = if m_has_mode_poly {
        let req_acc: u8 = match (req_self_mode, req_ret_mode) {
            (Mode::Move, _) => 2,
            (_, Mode::Inout) | (Mode::Inout, _) => 1,
            _ => 0,
        };
        if let Some(ext) = s.entities.get(m).owner
            && !witness_mode_where_holds(f, m, t, ext, ext_args, req_acc)?
        {
            return Ok(false);
        }
        let sm = if m_self_mode_binder.is_some() {
            super::header::access_to_param_mode(req_acc)
        } else {
            m_self_mode
        };
        let rm = if m_ret_mode_binder.is_some() {
            super::header::access_to_result_mode(req_acc)
        } else {
            m_ret_mode
        };
        (sm, rm)
    } else {
        (m_self_mode, m_ret_mode)
    };

    if r.kind == ReqKind::Method && req_self_mode != Mode::Default {
        let mode_ok = match req_self_mode {
            Mode::In => matches!(eff_self_mode, Mode::In | Mode::Default),
            Mode::Inout => {
                if req_ret_mode == Mode::Inout {
                    matches!(eff_self_mode, Mode::Inout | Mode::In | Mode::Default)
                } else {
                    matches!(eff_self_mode, Mode::Inout)
                }
            }
            Mode::Move => matches!(eff_self_mode, Mode::Move),
            Mode::Out => matches!(eff_self_mode, Mode::Out),
            Mode::Default => true,
        };
        if !mode_ok {
            return Ok(false);
        }
    }
    if req_ret_mode == Mode::Inout && eff_ret_mode != Mode::Inout {
        return Ok(false);
    }
    Ok(true)
}

/// Checks whether member `m` (of an extension instantiated with `ext_args`) satisfies a trait requirement with
/// `(want_receiver, want_params, want_result)`. Handles both concrete members and function-generic members
/// (e.g. `from :: fn(value: move $Src) -> Dst where LosslessNumeric(Src, Dst)`), unifying the member's generic
/// parameters against the required signature and evaluating its parameter bounds and `where` clauses.
fn member_matches_sig(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    m: EntityId,
    ext_args: &[CtValue],
    want_receiver: bool,
    want_params: &[TypeId],
    want_result: TypeId,
) -> Result<bool, Stop> {
    let s = f.s;
    if let Some((receiver, params, result)) = member_sig(f, m, ext_args)? {
        if receiver != want_receiver {
            return Ok(false);
        }
        if !ty_matches_pattern(s, result, want_result) {
            return Ok(false);
        }
        if want_params.iter().any(|&w| s.types.is_open(w)) {
            return Ok(match params {
                MemberParams::Fixed(ref ps) => {
                    ps.len() == want_params.len()
                        && ps.iter().zip(want_params).all(|(&p, &w)| ty_matches_pattern(s, p, w))
                }
                MemberParams::Inferred { ref before, elem, ref after } => {
                    want_params.len() >= before.len() + after.len()
                        && before.iter().zip(want_params).all(|(&p, &w)| ty_matches_pattern(s, p, w))
                        && after
                            .iter()
                            .zip(&want_params[want_params.len() - after.len()..])
                            .all(|(&p, &w)| ty_matches_pattern(s, p, w))
                        && want_params[before.len()..want_params.len() - after.len()]
                            .iter()
                            .all(|&w| ty_matches_pattern(s, elem, w))
                }
            });
        }
        return Ok(params.matches(want_params));
    }
    let Header::Function(h) = f.header(m)? else {
        return Ok(true);
    };
    let receiver = h.params.first().is_some_and(|p| p.name == s.common.self_);
    if receiver == want_receiver && h.params.iter().skip(usize::from(receiver)).any(|p| p.variadic.is_some()) {
        return Ok(true);
    }
    Ok(instantiate_generic_member_sig(f, from, m, ext_args, want_receiver, want_params, want_result)?.is_some())
}

/// Resolves associated type/constant `name` for the trait-qualified projection `Tr(t, trait_args...).Name`
/// (e.g. `TryFrom(Dst, Src).Error`, `Iterator(T).Item`, `Index(T).Elem`).
/// Checks explicit associated members scoped to `(tr, trait_args)` first, then falls back to witness inference.
pub fn assoc_of_trait(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    trait_args: &[CtValue],
    t: TypeId,
    name: IdentifierId,
) -> Result<Option<CtValue>, Stop> {
    let s = f.s;
    if s.types.is_open(t) || t == s.types.error() || t == s.types.never() {
        return Ok(None);
    }
    if f.inferring_assocs.contains(&(t, name)) {
        f.cycle_hit = true;
        return Ok(None);
    }
    let Header::Trait(h) = f.header(tr)? else {
        return Ok(None);
    };
    let Some(req) = h.required.iter().find(|r| r.kind == ReqKind::AssocType && r.name == name) else {
        return Ok(None);
    };
    if h.explicit && !has_explicit_conformance(f, from, tr, trait_args, t)? {
        return Ok(None);
    }
    f.inferring_assocs.push((t, name));
    let res = (|| -> Result<Option<CtValue>, Stop> {
        let exts = matching_extensions(f, from, Some(tr), t, trait_args, h)?;
        let mut explicit: Option<CtValue> = None;
        for (args, members) in &exts {
            for &(m_name, m) in members.iter() {
                if m_name != name {
                    continue;
                }
                if let Some(val) = explicit_assoc_value(f, m, t, args)?
                    && assoc_matches_type(f, req, t, &val)?
                {
                    match &explicit {
                        None => explicit = Some(val),
                        Some(prev) if *prev == val => {}
                        Some(_) => return Ok(None),
                    }
                }
            }
        }
        if explicit.is_some() {
            return Ok(explicit);
        }
        let inferred = infer_assoc(f, from, h, trait_args, t, &exts)?;
        if inferred.conflicts.iter().any(|(cn, _, _)| *cn == name) {
            return Ok(None);
        }
        Ok(inferred.get(name).cloned())
    })();
    f.inferring_assocs.pop();
    res
}

/// Fast short-circuit trait satisfaction check with zero trait arguments.
pub fn satisfies_trait(f: &mut Folder<'_>, from: crate::ids::FileId, tr: EntityId, t: TypeId) -> Result<bool, Stop> {
    satisfies_trait_args(f, from, tr, &[], t)
}

thread_local! {
    /// Thread-local active `(tr, t, trait_args)` trait-satisfaction stack. Survives `Folder` <-> comptime VM
    /// re-entry (`host::dispatch_compiler_binding` creates a fresh `Folder` for `satisfies(...)`).
    static ACTIVE_TRAIT_CHECKS: std::cell::RefCell<Vec<(EntityId, TypeId, smallvec::SmallVec<[CtValue; 2]>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether nominal type `ty` explicitly opted out of trait `tr` via `: ~Trait` (e.g. `: ~Display`).
fn is_trait_opted_out(f: &Folder<'_>, ty: TypeId, tr: EntityId) -> Result<bool, Stop> {
    let Type::Nominal { entity, .. } = *f.s.types.get(ty) else {
        return Ok(false);
    };
    match f.header(entity)? {
        Header::Record(h) => Ok(h.opted_out_traits.contains(&tr)),
        Header::Enum(h) => Ok(h.opted_out_traits.contains(&tr)),
        _ => Ok(false),
    }
}

/// Fast short-circuit trait satisfaction check for `tr(t, trait_args...)` with zero diagnostic
/// `String` or stub allocations and a single extension-graph scan.
pub fn satisfies_trait_args(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    trait_args: &[CtValue],
    t: TypeId,
) -> Result<bool, Stop> {
    if is_trait_opted_out(f, t, tr)? {
        return Ok(false);
    }
    let is_auto_thread = Some(tr) == f.s.well_known.send_trait || Some(tr) == f.s.well_known.sync_trait;
    let is_core_prim = !is_auto_thread
        && trait_args.is_empty()
        && f.s.workspace.core == Some(f.s.sources.get(f.s.entities.get(tr).file).package)
        && matches!(
            f.s.types.get(t),
            Type::Int { .. } | Type::Index { .. } | Type::Mask { .. } | Type::Float { .. } | Type::Unit | Type::Never
        );
    let args_closed = trait_args.iter().all(|a| !matches!(a, CtValue::Type(ty) if f.s.types.is_open(*ty)));
    let cacheable = !f.s.types.is_open(t) && args_closed && f.assoc_overrides.is_empty();
    let args_key: Option<smallvec::SmallVec<[CtValue; 2]>> =
        if !trait_args.is_empty() { Some(trait_args.iter().cloned().collect()) } else { None };
    if cacheable {
        if let Some(ref ak) = args_key {
            if let Some(known) = f.s.trait_cache.satisfies_args.get(&(from, tr, t, ak.clone())).map(|v| *v) {
                return Ok(known);
            }
        } else {
            if let Some(caches) = f.caches.as_deref()
                && let Some(&known) = caches.satisfies.get(&(from, tr, t))
            {
                return Ok(known);
            }
            if (is_auto_thread
                || (is_core_prim && f.s.workspace.core != Some(f.s.sources.get(from).package)))
                && let Some(known) = f.s.trait_cache.satisfies_global.get(&(tr, t)).map(|v| *v)
            {
                if let Some(caches) = f.caches.as_deref_mut() {
                    caches.satisfies.insert((from, tr, t), known);
                }
                return Ok(known);
            }
            if let Some(known) = f.s.trait_cache.satisfies.get(&(from, tr, t)).map(|v| *v) {
                if let Some(caches) = f.caches.as_deref_mut() {
                    caches.satisfies.insert((from, tr, t), known);
                }
                return Ok(known);
            }
        }
    }
    let cycle_key = (tr, t, args_key.clone().unwrap_or_default());
    let cyclic = ACTIVE_TRAIT_CHECKS.with(|stack| stack.borrow().contains(&cycle_key));
    if cyclic {
        f.cycle_hit = true;
        return Ok(is_auto_thread);
    }
    ACTIVE_TRAIT_CHECKS.with(|stack| stack.borrow_mut().push(cycle_key));
    let prev_cycle_hit = f.cycle_hit;
    f.cycle_hit = false;
    let res = satisfies_trait_inner(f, from, tr, trait_args, t);
    ACTIVE_TRAIT_CHECKS.with(|stack| {
        stack.borrow_mut().pop();
    });
    let hit = f.cycle_hit;
    f.cycle_hit |= prev_cycle_hit;
    if cacheable
        && let Ok(val) = res
        && (val || !hit)
    {
        if let Some(ak) = args_key {
            f.s.trait_cache.satisfies_args.insert((from, tr, t, ak), val);
        } else {
            f.s.trait_cache.satisfies.insert((from, tr, t), val);
            if is_auto_thread
                || (is_core_prim
                    && val
                    && f.s.workspace.core == Some(f.s.sources.get(from).package))
            {
                f.s.trait_cache.satisfies_global.insert((tr, t), val);
            }
            if let Some(caches) = f.caches.as_deref_mut() {
                caches.satisfies.insert((from, tr, t), val);
            }
        }
    }
    res
}

/// Where `t` gets the member `name` of `root` (a trait, or the type itself) from: 2 an `extend` of `t` writes it, 1 a
/// blanket `extend $T` gives it, 0 `t` has none.
pub fn member_source(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    root: TypeId,
    name: IdentifierId,
    t: TypeId,
) -> Result<i128, Stop> {
    let s = f.s;
    let nominal = |ty: TypeId| match s.types.get(ty) {
        Type::Nominal { entity, .. } => Some(*entity),
        _ => None,
    };
    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    files.extend([root, t].into_iter().filter_map(nominal).map(|e| s.entities.get(e).file));
    for file in files {
        let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
        for (ext, members) in scope.extensions() {
            if !members.iter().any(|&(m, _)| m == name) {
                continue;
            }
            let Header::Extension { target, binders, .. } = f.header(*ext)? else { continue };
            let target = *target;
            let binders = binders.clone();
            if matches!(s.types.get(target), Type::Param { .. }) {
                continue;
            }
            if match_extension_target(f, *ext, target, t, &binders)?.is_some() {
                return Ok(2);
            }
        }
    }
    // a blanket's `where` decides whether it gives the member: a trait's member is there when the type satisfies it
    let given = match nominal(root) {
        Some(tr) if matches!(f.header(tr)?, Header::Trait(_)) => satisfies_trait(f, from, tr, t)?,
        _ => root == t,
    };
    Ok(i128::from(given))
}

/// Result of scanning visible `extend` blocks for an explicit conformance to an auto-trait (`Send` / `Sync`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum AutoExplicitConformance {
    /// No `extend` block for `t`'s nominal type declares conformance to `tr`.
    None,
    /// At least one `extend` block for `t`'s nominal type declares conformance to `tr`, and one matched with its `where` satisfied.
    Satisfied,
    /// At least one `extend` block for `t`'s nominal type declares conformance to `tr`, but none had its `where` satisfied.
    DeclaredButUnsatisfied,
}

/// Scans visible `extend` blocks for an explicit conformance to `tr` (`Send` or `Sync`) on `t`.
/// Distinguishes "no explicit `extend` exists" (fall back to structural auto-derivation) from
/// "an explicit conditional `extend` exists, but its `where` clause failed" (do NOT fall back).
fn auto_explicit_conformance(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    t: TypeId,
) -> Result<AutoExplicitConformance, Stop> {
    let s = f.s;
    let target_ent = match s.types.get(t) {
        Type::Nominal { entity, .. } => *entity,
        _ => return Ok(AutoExplicitConformance::None),
    };
    let mut files = crate::names::scope::visible_modules(&s.sources, from);
    files.push(s.entities.get(target_ent).file);
    files.push(s.entities.get(tr).file);
    let mut seen: smallvec::SmallVec<[crate::ids::FileId; 8]> = smallvec::SmallVec::new();
    let mut declared = false;
    for file in files {
        if seen.contains(&file) {
            continue;
        }
        seen.push(file);
        let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
        for (ext, _) in scope.extensions() {
            let ext_entity = *s.entities.get(*ext);
            let ext_tree = s.sources.tree(ext_entity.file);
            if ext_tree.kind(ext_tree.child(ext_entity.node, 1)) == K::None {
                continue;
            }
            let Header::Extension { target, binders, where_, traits } = f.header(*ext)? else {
                continue;
            };
            let (target, binders, where_, traits) = (*target, binders.clone(), *where_, traits.clone());
            if traits.is_empty() {
                continue;
            }
            let mut mentions_tr = false;
            for &tr_ty in &traits {
                if let Type::Nominal { entity: tr_e, .. } = s.types.get(tr_ty)
                    && trait_refines(f, *tr_e, tr)?
                {
                    mentions_tr = true;
                    break;
                }
            }
            if !mentions_tr {
                continue;
            }
            let Some(ext_args) = match_extension_target(f, *ext, target, t, &binders)? else {
                continue;
            };
            // Only treat nominal-targeted extensions (`extend Foo($T): Send`) as disabling auto-derivation.
            if matches!(s.types.get(target), Type::Nominal { entity, .. } if *entity == target_ent) {
                declared = true;
            }
            if let Some(w) = where_
                && !extension_where_holds(f, from, *ext, t, &binders, &ext_args, w)?
            {
                continue;
            }
            return Ok(AutoExplicitConformance::Satisfied);
        }
    }
    if declared {
        Ok(AutoExplicitConformance::DeclaredButUnsatisfied)
    } else {
        Ok(AutoExplicitConformance::None)
    }
}

/// Evaluates whether `t` satisfies the built-in thread-safety auto-trait `tr` (`Send` or `Sync`).
///
/// Rules:
/// - Primitives (`int`, `float`, `bool`, `char`, `str`, `()`, `never`, `fn.thin`, `KeyPath`) are `Send + Sync`.
/// - Raw pointers (`Ptr(T)`), raw `MemRef`, and fat capturing closures (`fn(...)`) are `!Send` and `!Sync`.
/// - Explicit `: ~Send` / `: ~Sync` on a `struct` or `enum` always opts out.
/// - Explicit `extend T: Send where ... {}` / `extend T: Sync where ... {}` overrides structural derivation for `T`.
/// - Otherwise, structs, enums, tuples, and arrays are structurally `Send`/`Sync` iff all their fields/payloads/elements are.
fn satisfies_auto_thread_trait(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    t: TypeId,
) -> Result<bool, Stop> {
    let s = f.s;
    let is_send = Some(tr) == s.well_known.send_trait;
    let is_sync = Some(tr) == s.well_known.sync_trait;
    if !is_send && !is_sync {
        return Ok(false);
    }

    match s.types.get(t).clone() {
        Type::Error
        | Type::Type
        | Type::Unit
        | Type::Never
        | Type::Deferred
        | Type::Int { .. }
        | Type::Index { .. }
        | Type::Within { .. }
        | Type::Mask { .. }
        | Type::Float { .. }
        | Type::Param { .. }
        | Type::Dependent { .. } => Ok(true),
        Type::Ptr { .. } | Type::MemRef { .. } => Ok(false),
        Type::SomeFn { owner, closure, .. } => {
            // Check recorded closure capture metadata (populated by `check::modes`).
            // If not yet recorded (inline closure being type-checked in the same body before `modes.rs` runs),
            // defer to `modes.rs` which enforces exact capture `Send`/`Sync` and view provenance.
            let Some(caps) = s.closure_captures.get(&(owner, closure)) else {
                return Ok(true);
            };
            let caps = caps.clone();
            for cap in caps.iter() {
                if is_send {
                    if !cap.by_val || !satisfies_trait(f, from, tr, cap.ty)? {
                        return Ok(false);
                    }
                } else {
                    // `Sync`: no `inout` borrows; every `in` borrow or `by_val` capture must be `Sync`.
                    if cap.is_mut || !satisfies_trait(f, from, tr, cap.ty)? {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        }
        Type::Fn { thin, .. } => Ok(thin),
        Type::Array { elem, .. } => satisfies_trait(f, from, tr, elem),
        Type::Tuple { elems, .. } => {
            for &e in elems.iter() {
                if !satisfies_trait(f, from, tr, e)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Type::Nominal { entity, args } => {
            if Some(entity) == s.well_known.ptr {
                return Ok(false);
            }
            if Some(entity) == s.well_known.default_string
                || Some(entity) == s.well_known.key_path
                || Some(entity) == s.well_known.field_path
                || Some(entity) == s.well_known.case_path
            {
                return Ok(true);
            }
            if Some(entity) == s.well_known.fixed_array {
                if let Some(CtValue::Type(elem)) = args.first() {
                    return satisfies_trait(f, from, tr, *elem);
                }
                return Ok(true);
            }
            if Some(entity) == s.well_known.dyn_ty {
                if let Some(CtValue::Type(tr_ty)) = args.first()
                    && let Type::Nominal { entity: dyn_tr, .. } = s.types.get(*tr_ty)
                {
                    return trait_refines(f, *dyn_tr, tr);
                }
                return Ok(false);
            }

            // Check explicit `: ~Send` / `: ~Sync` opt-out before any explicit `extend`.
            let hdr = f.header(entity)?;
            let opted_out = match hdr {
                Header::Record(h) => (is_send && h.no_send) || (is_sync && h.no_sync),
                Header::Enum(h) => (is_send && h.no_send) || (is_sync && h.no_sync),
                _ => false,
            };
            if opted_out {
                return Ok(false);
            }

            // Check explicit `extend T: Send` / `extend T: Sync` conformances.
            match auto_explicit_conformance(f, from, tr, t)? {
                AutoExplicitConformance::Satisfied => return Ok(true),
                AutoExplicitConformance::DeclaredButUnsatisfied => return Ok(false),
                AutoExplicitConformance::None => {}
            }

            // Coinductive cycle guard for recursive structs/enums.
            if f.checking_auto_traits.contains(&(tr, t)) {
                f.cycle_hit = true;
                return Ok(true);
            }
            f.checking_auto_traits.push((tr, t));
            let res = (|| -> Result<bool, Stop> {
                match f.header(entity)? {
                    Header::Record(h) => {
                        if h.variant == Some(s.common.opaque) {
                            return Ok(false);
                        }
                        let fields: smallvec::SmallVec<[(TypeId, super::header::Mode, bool); 8]> =
                            h.fields.iter().map(|fl| (fl.ty, fl.mode, fl.compile_time)).collect();
                        for (fty, mode, comptime) in fields {
                            if comptime {
                                continue;
                            }
                            let sub_ty = crate::types::subst::subst(s, fty, entity, &args);
                            // Borrowed `in` field (`&T`) requires `T: Sync` for both `Send` and `Sync`.
                            let check_tr = if mode == super::header::Mode::In {
                                s.well_known.sync_trait.unwrap_or(tr)
                            } else {
                                tr
                            };
                            if !satisfies_trait(f, from, check_tr, sub_ty)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Header::Enum(h) => {
                        let payloads: smallvec::SmallVec<[TypeId; 8]> =
                            h.variants.iter().flat_map(|v| v.payload.iter().copied()).collect();
                        for pt in payloads {
                            let sub_ty = crate::types::subst::subst(s, pt, entity, &args);
                            if !satisfies_trait(f, from, tr, sub_ty)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    _ => Ok(true),
                }
            })();
            f.checking_auto_traits.pop();
            res
        }
    }
}

fn satisfies_trait_inner(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    trait_args: &[CtValue],
    t: TypeId,
) -> Result<bool, Stop> {
    let s = f.s;
    if Some(tr) == s.well_known.send_trait || Some(tr) == s.well_known.sync_trait {
        return satisfies_auto_thread_trait(f, from, tr, t);
    }
    let Header::Trait(h) = f.header(tr)? else { return Ok(true) };
    if (h.explicit || Some(tr) == s.well_known.dynamic_member)
        && !has_explicit_conformance(f, from, tr, trait_args, t)?
    {
        return Ok(false);
    }
    let need_exts = !h.required.is_empty() || !h.ops.is_empty() || h.has_drop;
    let exts = if need_exts { matching_extensions(f, from, Some(tr), t, trait_args, h)? } else { smallvec::SmallVec::new() };

    let mut inferred = if need_exts { infer_assoc(f, from, h, trait_args, t, &exts)? } else { InferredAssocs::default() };

    for r in &h.required {
        let mut any_named = false;
        if r.kind == ReqKind::AssocType {
            let mut explicit_ok = false;
            for (args, members) in &exts {
                for &(m_name, m) in members.iter() {
                    if m_name == r.name {
                        any_named = true;
                        match explicit_assoc_value(f, m, t, args)? {
                            Some(val) if assoc_matches_type(f, r, t, &val)? => {
                                explicit_ok = true;
                                inferred.record(r.name, val);
                            }
                            None => {
                                explicit_ok = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            if any_named {
                if !explicit_ok {
                    return Ok(false);
                }
                continue;
            }
            match inferred.get(r.name) {
                Some(val) if assoc_matches_type(f, r, t, val)? => {}
                _ => return Ok(false),
            }
            continue;
        }
        let mut want_sig = None;
        let mut fits = false;
        'outer: for (args, members) in &exts {
            for &(m_name, m) in members.iter() {
                if m_name != r.name {
                    continue;
                }
                if !any_named {
                    any_named = true;
                    want_sig = required_sig(f, r, t, &inferred, trait_args)?;
                    if want_sig.is_none() {
                        fits = true;
                        break 'outer;
                    }
                }
                let (want, want_result) = want_sig.as_ref().expect("checked");
                if member_matches_req_attrs(f, r, m, t, args, trait_args)?
                    && member_matches_sig(f, from, m, args, r.kind == ReqKind::Method, want, *want_result)?
                {
                    fits = true;
                    break 'outer;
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
        let has_binary = has_operator(f, from, op, OpFixity::Infix, &[t, t])?;
        let has_unary = !has_binary
            && (has_operator(f, from, op, OpFixity::Prefix, &[t])?
                || has_operator(f, from, op, OpFixity::Postfix, &[t])?);
        if !has_binary && !has_unary {
            return Ok(false);
        }
    }

    if !h.conditions.is_empty() {
        let saved_len = f.assoc_overrides.len();
        let prev_cs = f.call_site_file;
        f.call_site_file = Some(from);
        for (name, val) in &inferred.values {
            if !inferred.conflicts.iter().any(|(cn, _, _)| cn == name) {
                f.assoc_overrides.push((t, *name, val.clone()));
            }
        }
        let cond_ok = (|| -> Result<bool, Stop> {
            for c in &h.conditions {
                let file = s.entities.get(c.of).file;
                let mut env = Env::new(file);
                env.bind(c.subject, CtValue::Type(t));
                env.bind(s.common.self_type, CtValue::Type(t));
                if let Header::Trait(ch) = f.header(c.of)?
                    && !bind_trait_params(f, ch, trait_args, &mut env)?
                {
                    return Ok(false);
                }
                match f.fold(&env, c.node) {
                    Ok(CtValue::Bool(true)) => {}
                    Ok(CtValue::Bool(false)) => return Ok(false),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => return Ok(false),
                }
            }
            Ok(true)
        })();
        f.call_site_file = prev_cs;
        f.assoc_overrides.truncate(saved_len);
        if !cond_ok? {
            return Ok(false);
        }
    }

    if h.has_drop {
        let mut has = false;
        'drop_scan: for (_, members) in &exts {
            for &(_, m) in members.iter() {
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
pub fn lacks(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    tr: EntityId,
    trait_args: &[CtValue],
    t: TypeId,
) -> Result<Lacks, Stop> {
    let s = f.s;
    let mut out = Lacks::default();
    if Some(tr) == s.well_known.send_trait || Some(tr) == s.well_known.sync_trait {
        if !satisfies_auto_thread_trait(f, from, tr, t)? {
            let msg = if Some(tr) == s.well_known.send_trait {
                "type cannot be safely sent across threads (opted out via `: ~Send`, holds a raw pointer, or contains a non-`Send` field)"
            } else {
                "type cannot be safely shared across threads (opted out via `: ~Sync`, holds a raw pointer, or contains a non-`Sync` field)"
            };
            out.unmet.push(msg.to_owned());
        }
        return Ok(out);
    }
    let Header::Trait(h) = f.header(tr)? else { return Ok(out) };
    let need_exts = !h.required.is_empty() || !h.ops.is_empty() || h.has_drop;
    let exts = if need_exts { matching_extensions(f, from, Some(tr), t, trait_args, h)? } else { smallvec::SmallVec::new() };

    let mut inferred = if need_exts { infer_assoc(f, from, h, trait_args, t, &exts)? } else { InferredAssocs::default() };

    for r in &h.required {
        let mut found: smallvec::SmallVec<[(EntityId, usize); 4]> = smallvec::SmallVec::new();
        for (ext_idx, (_, members)) in exts.iter().enumerate() {
            for &(m_name, m) in members.iter() {
                if m_name == r.name {
                    found.push((m, ext_idx));
                }
            }
        }
        if r.kind == ReqKind::AssocType {
            if !found.is_empty() {
                let mut ok = false;
                let mut bad_entity: Option<EntityId> = None;
                for &(m, ext_idx) in &found {
                    match explicit_assoc_value(f, m, t, &exts[ext_idx].0)? {
                        Some(val) if assoc_matches_type(f, r, t, &val)? => {
                            ok = true;
                            inferred.record(r.name, val);
                            break;
                        }
                        None => {
                            ok = true;
                            break;
                        }
                        _ => {
                            if bad_entity.is_none() {
                                bad_entity = Some(m);
                            }
                        }
                    }
                }
                if !ok {
                    let has = match bad_entity {
                        Some(m) => {
                            let entity = s.entities.get(m);
                            let (tree, toks) = (s.sources.tree(entity.file), s.sources.lexed(entity.file));
                            let span = tree.span(entity.node);
                            crate::report::source_text(toks, span.start_index(), span.end_index()).trim().to_owned()
                        }
                        None => String::new(),
                    };
                    out.signatures.push((r.name, stub(s, r), has));
                }
                continue;
            }
            if let Some((_, a, b)) = inferred.conflicts.iter().find(|(n, _, _)| *n == r.name) {
                let fmt_val = |v: &CtValue| match v {
                    CtValue::Type(ty) => crate::types::display::name(s, *ty),
                    CtValue::Int(n) => n.to_string(),
                    other => format!("{other:?}"),
                };
                out.signatures.push((
                    r.name,
                    stub(s, r),
                    format!("conflicting inferred values `{}` and `{}`", fmt_val(a), fmt_val(b)),
                ));
            } else if let Some(val) = inferred.get(r.name) {
                if !assoc_matches_type(f, r, t, val)? {
                    let has = match val {
                        CtValue::Type(ty) => crate::types::display::name(s, *ty),
                        CtValue::Int(n) => n.to_string(),
                        other => format!("{other:?}"),
                    };
                    out.signatures.push((r.name, stub(s, r), format!("inferred `{has}`")));
                }
            } else {
                out.members.push((r.name, stub(s, r)));
            }
            continue;
        }
        if found.is_empty() {
            out.members.push((r.name, stub(s, r)));
            continue;
        }
        let Some((want, want_result)) = required_sig(f, r, t, &inferred, trait_args)? else { continue };
        let mut fits = false;
        let mut seen_entity: Option<EntityId> = None;
        for &(m, ext_idx) in &found {
            if member_matches_req_attrs(f, r, m, t, &exts[ext_idx].0, trait_args)?
                && member_matches_sig(f, from, m, &exts[ext_idx].0, r.kind == ReqKind::Method, &want, want_result)?
            {
                fits = true;
                break;
            } else if seen_entity.is_none() {
                seen_entity = Some(m);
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
        let has_binary = has_operator(f, from, op, OpFixity::Infix, &[t, t])?;
        let has_unary = !has_binary
            && (has_operator(f, from, op, OpFixity::Prefix, &[t])?
                || has_operator(f, from, op, OpFixity::Postfix, &[t])?);
        if !has_binary && !has_unary {
            out.ops.push(s.stores.identifiers().get(op).to_string());
        }
    }
    if !h.conditions.is_empty() {
        let saved_len = f.assoc_overrides.len();
        for (name, val) in &inferred.values {
            if !inferred.conflicts.iter().any(|(cn, _, _)| cn == name) {
                f.assoc_overrides.push((t, *name, val.clone()));
            }
        }
        let prev_cs = f.call_site_file;
        f.call_site_file = Some(from);
        let unmet = failed_conditions(f, h, t, trait_args);
        f.call_site_file = prev_cs;
        f.assoc_overrides.truncate(saved_len);
        out.unmet = unmet?;
    }
    if h.has_drop {
        let mut has = false;
        'drop_scan: for (_, members) in &exts {
            for &(_, m) in members.iter() {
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

/// `extend T: A, B { members }` (checked once every header can be read): every item written in the block must be
/// required or provided by one of the traits (E335), and what `T` lacks of each trait, wherever its members are
/// written, is reported at the block (E310) with the declarations to write.
pub fn conforms(f: &mut Folder<'_>, ext: EntityId) -> Result<(), Stop> {
    let s = f.s;
    let entity = *s.entities.get(ext);
    let tree = s.sources.tree(entity.file);
    let Header::Extension { target, binders, traits: ext_traits, .. } = f.header(ext)? else { return Ok(()) };
    let target = *target;
    let binders = binders.clone();
    let ext_traits = ext_traits.clone();
    let mut env = Env::new(entity.file);
    super::header::extension_env(f, &mut env, ext, target, &binders);
    let before_supers = f.problems.len();
    let traits = supers(f, &env, tree.child(entity.node, 1))?;
    let had_bad_trait = f.problems.len() > before_supers;
    // Constrain trait `extend` blocks to only members required/provided by the listed traits (even on generic targets).
    if !traits.is_empty() && !had_bad_trait {
        check_trait_extension_members(f, ext, target, &traits)?;
    }
    // Generic extensions (`extend Dyn($Tr): FromDyn(Tr)`) are checked on concrete types; avoid spurious mismatches on open params.
    if s.types.is_open(target) {
        return Ok(());
    }
    let wk = &s.well_known;
    for tr in traits {
        let trait_args: &[CtValue] = ext_traits
            .iter()
            .find_map(|&ty| match s.types.get(ty) {
                Type::Nominal { entity: e, args } if *e == tr => Some(&args[..]),
                _ => None,
            })
            .unwrap_or(&[]);
        // Generic `FromDyn($Tr)` / `FromDynOwned($Tr)` / `DynDispatch($Tr)` have generic `$T` / `Tr` params checked on use.
        if Some(tr) == wk.dyn_from_borrowed || Some(tr) == wk.dyn_from_owned || Some(tr) == wk.dyn_dispatch {
            // For `extend T: Deref` (0 trait args), `@unsafe deref` is valid (it makes `T` satisfy `Deref(T, safety = .unsafe)`
        // while still failing `where Deref(P)` where `safety = .safe`).
        let mut deref_unsafe_args: smallvec::SmallVec<[CtValue; 2]> = smallvec::SmallVec::new();
        let eff_trait_args: &[CtValue] = if Some(tr) == wk.deref
            && trait_args.is_empty()
            && let Some(acc_v) = super::header::access_ct_value(s, 0)
            && let Some(safe_e) = wk.safety_ty
        {
            deref_unsafe_args.push(acc_v);
            deref_unsafe_args.push(CtValue::Variant { ty: safe_e, index: 1 });
            &deref_unsafe_args
        } else {
            trait_args
        };
        let l = lacks(f, entity.file, tr, eff_trait_args, target)?;
            if l.members.is_empty() && l.fields.is_empty() && l.ops.is_empty() && l.unmet.is_empty() && !l.drop {
                continue;
            }
        }
        // For `extend T: Deref` (0 trait args), `@unsafe deref` is valid (it makes `T` satisfy `Deref(T, safety = .unsafe)`
        // while still failing `where Deref(P)` where `safety = .safe`).
        let mut deref_unsafe_args: smallvec::SmallVec<[CtValue; 2]> = smallvec::SmallVec::new();
        let eff_trait_args: &[CtValue] = if Some(tr) == wk.deref
            && trait_args.is_empty()
            && let Some(acc_v) = super::header::access_ct_value(s, 0)
            && let Some(safe_e) = wk.safety_ty
        {
            deref_unsafe_args.push(acc_v);
            deref_unsafe_args.push(CtValue::Variant { ty: safe_e, index: 1 });
            &deref_unsafe_args
        } else {
            trait_args
        };
        let l = lacks(f, entity.file, tr, eff_trait_args, target)?;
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
            node: Some(entity.node),
            problem: Problem::MissingMembers { ty, tr: tr_name, names, stubs, fields: l.fields, unmet: l.unmet },
        });
    }
    Ok(())
}

/// Checks that every item written inside a trait conformance block (`extend T: A, B { ... }`) is
/// required or provided by at least one of the listed traits (or their supertraits).
///
/// Inherent extensions (`extend T { ... }`) are unconstrained. Trait extensions cannot mix in extra
/// methods, functions, operators, associated types, associated values, variables, or rewrites that
/// none of the listed traits declare (E335).
fn check_trait_extension_members(
    f: &mut Folder<'_>,
    ext: EntityId,
    target: TypeId,
    traits: &[EntityId],
) -> Result<(), Stop> {
    if traits.is_empty() {
        return Ok(());
    }
    let s = f.s;
    let entity = *s.entities.get(ext);
    let tree = s.sources.tree(entity.file);
    let lexed = s.sources.lexed(entity.file);
    let ids = s.stores.identifiers();

    let mut required: smallvec::SmallVec<[Requirement; 8]> = smallvec::SmallVec::new();
    let mut provided: smallvec::SmallVec<[IdentifierId; 4]> = smallvec::SmallVec::new();
    let mut ops: smallvec::SmallVec<[IdentifierId; 4]> = smallvec::SmallVec::new();
    let mut has_drop = false;

    for &tr in traits {
        let Header::Trait(h) = f.header(tr)? else { continue };
        if !h.complete {
            return Ok(());
        }
        for &r in &h.required {
            if !required.iter().any(|q| q.name == r.name && q.of == r.of) {
                required.push(r);
            }
        }
        for &p in &h.provided {
            if !provided.contains(&p) {
                provided.push(p);
            }
        }
        if Some(tr) == s.well_known.dynamic_member {
            for id in [s.common.get_member, s.common.set_member] {
                if !provided.contains(&id) {
                    provided.push(id);
                }
            }
        }
        for &op in &h.ops {
            if !ops.contains(&op) {
                ops.push(op);
            }
        }
        has_drop |= h.has_drop;
    }

    let fmt_traits = || -> String {
        let names: Vec<String> = traits
            .iter()
            .map(|&tr| {
                let n = s.entities.get(tr).name.map(|id| ids.get(id)).unwrap_or("<trait>");
                format!("`{n}`")
            })
            .collect();
        match names.len() {
            0 => String::new(),
            1 => names[0].clone(),
            n => format!("{} or {}", names[..n - 1].join(", "), names[n - 1]),
        }
    };
    let target_text = || -> String {
        let span = tree.span(tree.child(entity.node, 0));
        let src = crate::report::source_text(lexed, span.start_index(), span.end_index()).trim().to_owned();
        if src.is_empty() { crate::types::display::name(s, target) } else { src }
    };

    let ext_members = s
        .sources
        .get(entity.file)
        .scope
        .get()
        .and_then(|sc| sc.extensions().iter().find(|(e, _)| *e == ext).map(|(_, ms)| ms.as_slice()))
        .unwrap_or(&[]);

    let mut seen_counts: smallvec::SmallVec<[(IdentifierId, usize); 8]> = smallvec::SmallVec::new();
    let mut seen_modes: smallvec::SmallVec<[(IdentifierId, u8); 4]> = smallvec::SmallVec::new();
    let mut seen_drop = false;

    for m in tree.nodes(entity.node).skip(3) {
        match tree.kind(m) {
            K::Error | K::None => continue,
            K::Const => {
                let attrs = tree.child(m, 0);
                let name_node = tree.child(m, 1);
                let val_node = tree.child(m, 3);
                let at = tree.token(name_node).unwrap_or_else(|| tree.span(m).start_index());
                let name_id = tree.token(name_node).and_then(|tok| {
                    matches!(
                        lexed.get_kind(tok),
                        crate::syntax::Tok::Identifier
                            | crate::syntax::Tok::RawIdentifier
                            | crate::syntax::Tok::Operator
                    )
                    .then(|| lexed.get_identifier(tok))
                });
                let name_str = match name_id {
                    Some(id) => ids.get(id).to_owned(),
                    None => {
                        let sp = tree.span(name_node);
                        crate::report::source_text(lexed, sp.start_index(), sp.end_index()).trim().to_owned()
                    }
                };

                if tree.kind(val_node) == K::Rewrite {
                    let trs = fmt_traits();
                    let tgt = target_text();
                    f.problems.push(Located {
                        file: entity.file,
                        at,
                        node: Some(name_node),
                        problem: Problem::UnexpectedTraitMember {
                            detail: format!("rewrite `{name_str}` is not a member of {trs}"),
                            help: format!(
                                "trait `extend` blocks may only implement what the trait requires or provides; move `{name_str}` to a separate `extend {tgt} {{ ... }}` block"
                            ),
                        },
                    });
                    continue;
                }

                let is_drop = has_drop && tree.attr(lexed, attrs, s.common.drop).is_some();
                if is_drop {
                    if seen_drop {
                        let trs = fmt_traits();
                        let tgt = target_text();
                        f.problems.push(Located {
                            file: entity.file,
                            at,
                            node: Some(name_node),
                            problem: Problem::UnexpectedTraitMember {
                                detail: format!("duplicate `@drop` member `{name_str}` in conformance to {trs}"),
                                help: format!(
                                    "keep a single `@drop` implementation for {trs}, and move extra helpers to a separate `extend {tgt} {{ ... }}` block"
                                ),
                            },
                        });
                    } else {
                        seen_drop = true;
                    }
                    continue;
                }

                let Some(name_id) = name_id.filter(|&id| id != s.common.wildcard) else {
                    let trs = fmt_traits();
                    let tgt = target_text();
                    f.problems.push(Located {
                        file: entity.file,
                        at,
                        node: Some(name_node),
                        problem: Problem::UnexpectedTraitMember {
                            detail: format!("member `{name_str}` is not a member of {trs}"),
                            help: format!(
                                "trait `extend` blocks may only implement what the trait requires or provides; move it to a separate `extend {tgt} {{ ... }}` block"
                            ),
                        },
                    });
                    continue;
                };

                let is_op = ops.contains(&name_id);
                let is_provided = provided.contains(&name_id);
                let matching_reqs: smallvec::SmallVec<[ReqKind; 4]> =
                    required.iter().filter(|r| r.name == name_id).map(|r| r.kind).collect();

                if !is_op && !is_provided && matching_reqs.is_empty() {
                    let kind = classify_const_member(s, tree, lexed, m, val_node, ext_members);
                    let trs = fmt_traits();
                    let tgt = target_text();
                    f.problems.push(Located {
                        file: entity.file,
                        at,
                        node: Some(name_node),
                        problem: Problem::UnexpectedTraitMember {
                            detail: format!("{kind} `{name_str}` is not a member of {trs}"),
                            help: format!(
                                "trait `extend` blocks may only implement what the trait requires or provides; move `{name_str}` to a separate `extend {tgt} {{ ... }}` block"
                            ),
                        },
                    });
                    continue;
                }

                // Kind compatibility check when matched solely against `required` (not `ops` or `provided`).
                if !is_op && !is_provided {
                    let allows_fn = matching_reqs.iter().any(|k| matches!(k, ReqKind::Method | ReqKind::Function));
                    let allows_assoc = matching_reqs.iter().any(|k| *k == ReqKind::AssocType);
                    let is_fn_node = tree.kind(val_node) == K::Fn;
                    let is_fn_with_body = is_fn_node && tree.kind(tree.child(val_node, 4)) != K::None;
                    if is_fn_with_body && !allows_fn {
                        let trs = fmt_traits();
                        let kind = classify_const_member(s, tree, lexed, m, val_node, ext_members);
                        f.problems.push(Located {
                            file: entity.file,
                            at,
                            node: Some(name_node),
                            problem: Problem::UnexpectedTraitMember {
                                detail: format!(
                                    "{kind} `{name_str}` cannot implement an associated type or value of {trs}"
                                ),
                                help: format!(
                                    "`{name_str}` is declared as an associated type or value in {trs}; write `{name_str} :: <TypeOrValue>` instead of a function"
                                ),
                            },
                        });
                        continue;
                    }
                    if !is_fn_node && !allows_assoc {
                        let trs = fmt_traits();
                        let kind = classify_const_member(s, tree, lexed, m, val_node, ext_members);
                        f.problems.push(Located {
                            file: entity.file,
                            at,
                            node: Some(name_node),
                            problem: Problem::UnexpectedTraitMember {
                                detail: format!("{kind} `{name_str}` cannot implement a method or function of {trs}"),
                                help: format!(
                                    "`{name_str}` is declared as a method or function in {trs}; write `{name_str} :: fn(...) ...`"
                                ),
                            },
                        });
                        continue;
                    }
                    // Safety check (runs even on generic extensions): an `@unsafe` witness cannot satisfy an
                    // unconditionally safe trait method (traits with `r.method(..., unsafe = ...)` allow `@unsafe`).
                    if is_fn_node && tree.attr(lexed, tree.child(m, 0), s.common.unsafe_).is_some() {
                        let requires_safe = required.iter().any(|r| {
                            if r.name != name_id || !matches!(r.kind, ReqKind::Method | ReqKind::Function) {
                                return false;
                            }
                            let of_file = s.entities.get(r.of).file;
                            let rtree = s.sources.tree(of_file);
                            let rlex = s.sources.lexed(of_file);
                            match rtree.kind(r.node) {
                                K::Const => rtree.attr(rlex, rtree.child(r.node, 0), s.common.unsafe_).is_none(),
                                K::Call => {
                                    // `r.method(..., unsafe = expr)` allows `@unsafe` when `unsafe` arg is present.
                                    let has_unsafe_arg = rtree.nodes(r.node).skip(1).enumerate().any(|(i, a)| {
                                        i == 3
                                            || (rtree.kind(a) == K::NamedArg
                                                && f.ident(of_file, rtree.child(a, 0)).0 == s.common.unsafe_)
                                    });
                                    !has_unsafe_arg
                                }
                                _ => true,
                            }
                        });
                        if requires_safe {
                            let trs = fmt_traits();
                            f.problems.push(Located {
                                file: entity.file,
                                at,
                                node: Some(name_node),
                                problem: Problem::UnexpectedTraitMember {
                                    detail: format!(
                                        "`@unsafe` method `{name_str}` cannot implement safe requirement of {trs}"
                                    ),
                                    help: format!(
                                        "remove `@unsafe` from `{name_str}`, or conform to an unsafe trait variant instead"
                                    ),
                                },
                            });
                            continue;
                        }
                    }
                }

                // Duplicate / extra overload check inside the same trait conformance block.
                // Mode-parameterized trait methods (e.g. `Index`, `View`, `Deref`, `Iterable`) may be
                // implemented either once with `$m self` or as separate overloads per distinct receiver mode
                // (`in self`, `inout self`, `move self`).
                if !is_op {
                    let is_mode_trait_method = matching_reqs.iter().any(|k| matches!(k, ReqKind::Method | ReqKind::Function))
                        && s.well_known.access_ty.is_some_and(|access_e| {
                            let access_ty = s.types.intern(Type::Nominal { entity: access_e, args: Box::new([]) });
                            required.iter().any(|r| {
                                r.name == name_id
                                    && matches!(r.kind, ReqKind::Method | ReqKind::Function)
                                    && matches!(
                                        s.entities.header(r.of),
                                        Some(Header::Trait(th)) if th.params.iter().any(|p| p.ty == access_ty)
                                    )
                            })
                        });
                    let is_dup = if is_mode_trait_method && tree.kind(val_node) == K::Fn {
                        let mode_bits = ext_members
                            .iter()
                            .find_map(|&(mn, me)| {
                                (mn == name_id && s.entities.get(me).node == m).then_some(me)
                            })
                            .and_then(|me| match f.header(me) {
                                Ok(Header::Function(fh)) => {
                                    let p0 = fh.params.first()?;
                                    if p0.mode_binder.is_some() {
                                        let mut mask = 0u8;
                                        for acc in 0u8..3 {
                                            if witness_mode_where_holds(f, me, target, ext, &[], acc).unwrap_or(true) {
                                                mask |= 1 << acc;
                                            }
                                        }
                                        Some(if mask == 0 { 0b111 } else { mask })
                                    } else {
                                        let bit = match p0.mode {
                                            Mode::In | Mode::Default => 1 << 0,
                                            Mode::Inout => 1 << 1,
                                            Mode::Move => 1 << 2,
                                            Mode::Out => 1 << 3,
                                        };
                                        Some(bit)
                                    }
                                }
                                _ => None,
                            })
                            .unwrap_or(1 << 0);
                        if let Some((_, mask)) = seen_modes.iter_mut().find(|(id, _)| *id == name_id) {
                            let overlap = (*mask & mode_bits) != 0;
                            *mask |= mode_bits;
                            overlap
                        } else {
                            seen_modes.push((name_id, mode_bits));
                            false
                        }
                    } else {
                        let max_allowed = matching_reqs.len() + usize::from(is_provided);
                        let count = if let Some((_, c)) = seen_counts.iter_mut().find(|(id, _)| *id == name_id) {
                            *c += 1;
                            *c
                        } else {
                            seen_counts.push((name_id, 1));
                            1
                        };
                        count > max_allowed
                    };
                    if is_dup {
                        let trs = fmt_traits();
                        let tgt = target_text();
                        f.problems.push(Located {
                            file: entity.file,
                            at,
                            node: Some(name_node),
                            problem: Problem::UnexpectedTraitMember {
                                detail: format!("duplicate member `{name_str}` in conformance to {trs}"),
                                help: format!(
                                    "implement `{name_str}` once per receiver mode here, and move any extra overloads or helpers to a separate `extend {tgt} {{ ... }}` block"
                                ),
                            },
                        });
                    }
                }
            }
            K::Var => {
                let name_node = tree.child(m, 1);
                let at = tree.token(name_node).unwrap_or_else(|| tree.span(m).start_index());
                let name_id = tree.token(name_node).and_then(|tok| {
                    matches!(
                        lexed.get_kind(tok),
                        crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier
                    )
                    .then(|| lexed.get_identifier(tok))
                });
                let name_str = match name_id {
                    Some(id) => ids.get(id).to_owned(),
                    None => {
                        let sp = tree.span(name_node);
                        crate::report::source_text(lexed, sp.start_index(), sp.end_index()).trim().to_owned()
                    }
                };
                let trs = fmt_traits();
                let tgt = target_text();
                let is_trait_assoc = name_id.is_some_and(|id| {
                    provided.contains(&id) || required.iter().any(|r| r.name == id && r.kind == ReqKind::AssocType)
                });
                let help = if is_trait_assoc {
                    format!(
                        "implement associated member `{name_str}` with `::` (`{name_str} :: ...`), not `:` or `:=`"
                    )
                } else {
                    format!(
                        "trait `extend` blocks may only implement what the trait requires or provides; move `{name_str}` to a separate `extend {tgt} {{ ... }}` block"
                    )
                };
                f.problems.push(Located {
                    file: entity.file,
                    at,
                    node: Some(name_node),
                    problem: Problem::UnexpectedTraitMember {
                        detail: format!("associated value `{name_str}` is not allowed in conformance to {trs}"),
                        help,
                    },
                });
            }
            K::Rewrite => {
                let at = tree.span(m).start_index();
                let trs = fmt_traits();
                let tgt = target_text();
                f.problems.push(Located {
                    file: entity.file,
                    at,
                    node: Some(m),
                    problem: Problem::UnexpectedTraitMember {
                        detail: format!("rewrite rule is not allowed in conformance to {trs}"),
                        help: format!("move rewrite rules to a separate `extend {tgt} {{ ... }}` block"),
                    },
                });
            }
            _ => {
                let at = tree.span(m).start_index();
                let trs = fmt_traits();
                let tgt = target_text();
                f.problems.push(Located {
                    file: entity.file,
                    at,
                    node: Some(m),
                    problem: Problem::UnexpectedTraitMember {
                        detail: format!("unexpected declaration in conformance to {trs}"),
                        help: format!(
                            "trait `extend` blocks may only implement what the trait requires or provides; move extra items to a separate `extend {tgt} {{ ... }}` block"
                        ),
                    },
                });
            }
        }
    }
    Ok(())
}

/// Human-readable kind label for a `K::Const` member inside an `extend` block (for E335 diagnostics).
fn classify_const_member(
    s: &crate::session::Session,
    tree: &crate::syntax::Tree,
    lexed: &crate::syntax::Tokens,
    m: NodeId,
    val_node: NodeId,
    ext_members: &[(IdentifierId, EntityId)],
) -> &'static str {
    let member_entity = ext_members.iter().find(|&&(_, e)| s.entities.get(e).node == m).map(|&(_, e)| e);
    match tree.kind(val_node) {
        K::Fn => {
            if let Some(me) = member_entity
                && matches!(s.entities.get(me).kind, EntityKind::Function(Flavour::Op))
            {
                return "operator";
            }
            let has_self = tree.nodes(tree.child(val_node, 1)).next().is_some_and(|p| {
                tree.kind(p) == K::Param
                    && tree.token(tree.child(p, 2)).is_some_and(|t| {
                        matches!(
                            lexed.get_kind(t),
                            crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier
                        ) && lexed.get_identifier(t) == s.common.self_
                    })
            });
            if has_self { "method" } else { "function" }
        }
        K::Struct | K::Enum | K::Union | K::Trait => "associated type",
        _ => {
            if let Some(me) = member_entity {
                if let Some(Header::Constant(CtValue::Type(_))) = s.entities.header(me) {
                    return "associated type";
                }
                if let Some(Header::Constant(_)) = s.entities.header(me) {
                    return "associated value";
                }
            }
            match tree.kind(val_node) {
                K::Int
                | K::Real
                | K::Str
                | K::Char
                | K::Bool
                | K::Array
                | K::Dict
                | K::StructLit
                | K::ImplicitStruct
                | K::Tuple => "associated value",
                _ => "associated member",
            }
        }
    }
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

/// Fixed word header at the start of every vtable: `[size: usize, align: usize, info: Ptr(TypeInfo)]`.
pub const VTABLE_HEADER_WORDS: u32 = 3;

/// One supertrait vtable pointer slot in a subtrait's vtable (enabling O(1) covariant upcasting
/// `Dyn(Sub) -> Dyn(Super)` for single, multiple, and transitive trait refinement `C : B : A`).
#[derive(Clone, Copy, Debug)]
pub struct VTableSuper {
    pub trait_entity: EntityId,
    pub slot: u32,
}

/// Deterministic vtable layout for an object-safe trait `Tr`.
#[derive(Clone, Debug)]
pub struct VTableLayout {
    pub trait_entity: EntityId,
    pub methods: Vec<VTableMethod>,
    pub fields: Vec<VTableField>,
    pub supers: Vec<VTableSuper>,
}

impl VTableLayout {
    /// Total number of pointer-sized words in this vtable (`header + methods + fields + supers`).
    pub fn word_count(&self) -> u32 {
        VTABLE_HEADER_WORDS + self.methods.len() as u32 + self.fields.len() as u32 + self.supers.len() as u32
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
    let provided_methods = th.provided_methods.clone();
    let fields = th.fields.clone();
    let s = f.s;
    let c = &s.common;
    // Dedicated sentinel for `Self` so mentioning `Dyn(Tr)` (which references `nominal_type(tr)`)
    // is never confused with mentioning concrete `Self` in a trait method signature.
    let self_marker = s.types.intern(Type::Param { owner: tr, index: u16::MAX });

    let mut methods = Vec::new();
    let all_reqs = required
        .iter()
        .map(|r| (*r, false))
        .chain(provided_methods.iter().map(|r| (*r, true)));
    'req_loop: for (req, is_provided) in all_reqs {
        match req.kind {
            ReqKind::Function => {
                if is_provided {
                    continue;
                }
                return Ok(Err(ObjectSafetyError::StaticMethod(req.name)));
            }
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
                    if is_provided {
                        continue 'req_loop;
                    }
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
                    rmode = if matches!(m, Mode::Inout | Mode::Move) { m } else { Mode::In };
                    continue;
                }
                // `some Tr` makes the method generic as `$T` does: there is no type to read here
                if matches!(tree.kind(ty_node), K::Binder | K::SomeType) || f.alternatives(env.file, ty_node).is_some() {
                    if is_provided {
                        continue 'req_loop;
                    }
                    return Ok(Err(ObjectSafetyError::GenericMethod(req.name)));
                }
                let pty = f.ty(&env, ty_node)?;
                if mentions_type(s, pty, self_marker) {
                    if is_provided {
                        continue 'req_loop;
                    }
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
                    if is_provided {
                        continue 'req_loop;
                    }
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
                        Type::Fn { params, result, .. } => {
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

    // Collect all transitive object-safe supertraits for covariant `Dyn(Sub) -> Dyn(Super)` upcasting.
    let mut super_queue: Vec<EntityId> = match f.header(tr)? {
        Header::Trait(th) => th.supers.clone(),
        _ => Vec::new(),
    };
    let mut seen_supers: Vec<EntityId> = vec![tr];
    let mut vt_supers = Vec::new();
    let mut qi = 0usize;
    while qi < super_queue.len() {
        let sup = super_queue[qi];
        qi += 1;
        if seen_supers.contains(&sup) {
            continue;
        }
        seen_supers.push(sup);
        if let Header::Trait(sh) = f.header(sup)? {
            for &next_sup in &sh.supers {
                if !seen_supers.contains(&next_sup) && !super_queue.contains(&next_sup) {
                    super_queue.push(next_sup);
                }
            }
            if matches!(vtable_layout(f, sup)?, Ok(_)) {
                let slot = VTABLE_HEADER_WORDS
                    + methods.len() as u32
                    + vt_fields.len() as u32
                    + vt_supers.len() as u32;
                vt_supers.push(VTableSuper { trait_entity: sup, slot });
            }
        }
    }

    Ok(Ok(VTableLayout { trait_entity: tr, methods, fields: vt_fields, supers: vt_supers }))
}

fn mentions_type(s: &crate::session::Session, ty: TypeId, needle: TypeId) -> bool {
    if ty == needle {
        return true;
    }
    match s.types.get(ty) {
        Type::Ptr { pointee } => mentions_type(s, *pointee, needle),
        Type::MemRef { elem, .. } => mentions_type(s, *elem, needle),
        Type::Array { elem, .. } => mentions_type(s, *elem, needle),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| mentions_type(s, e, needle)),
        Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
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
    let mut files = crate::names::scope::visible_modules(&s.sources, from_file);
    let def_file = s.entities.get(ty_entity).file;
    if !files.contains(&def_file) {
        files.push(def_file);
    }

    let c = &s.common;
    let mut info: Option<DynContainerInfo> = None;

    for file in files {
        let Some(scope) = s.sources.get(file).lookup_scope() else { continue };
        if !(scope.may_have_ext_member(c.from_dyn)
            || scope.may_have_ext_member(c.from_dyn_owned)
            || scope.may_have_ext_member(c.dyn_data)
            || scope.may_have_ext_member(c.dyn_vtable))
        {
            continue;
        }
        for &(ext, ref members) in scope.extensions() {
            let has_dyn_member = members.iter().any(|&(m, _)| {
                m == c.from_dyn || m == c.from_dyn_owned || m == c.dyn_data || m == c.dyn_vtable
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
            let find_member = |want: IdentifierId| -> Option<EntityId> {
                members.iter().find(|&&(n, _)| n == want).map(|&(_, e)| e)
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
                    if let Some(m) = find_member(c.from_dyn) {
                        entry.from_borrowed = Some((m, inst.clone()));
                    }
                }
                if is_fo && entry.from_owned.is_none() {
                    if let Some(m) = find_member(c.from_dyn_owned) {
                        entry.from_owned = Some((m, inst.clone()));
                    }
                }
                if is_dd {
                    if entry.dyn_data.is_none()
                        && let Some(m) = find_member(c.dyn_data)
                    {
                        entry.dyn_data = Some((m, inst.clone()));
                    }
                    if entry.dyn_vtable.is_none()
                        && let Some(m) = find_member(c.dyn_vtable)
                    {
                        entry.dyn_vtable = Some((m, inst.clone()));
                    }
                }
            }
        }
    }

    Ok(info)
}

// MARK: Reverse-Memo Type-Function Matching for `extend F($A, $B)`

/// Resolves the callee of a `K::Call` type-function pattern (`Simd($T, $D)`, `m.MyType($T)`) to its `EntityId`.
fn resolve_type_fn_callee(
    f: &mut Folder<'_>,
    file: crate::ids::FileId,
    call_node: NodeId,
) -> Result<Option<EntityId>, Stop> {
    let tree = f.tree(file);
    if tree.kind(call_node) != K::Call {
        return Ok(None);
    }
    let callee = tree.child(call_node, 0);
    let tokens = f.tokens(file);
    match tree.kind(callee) {
        K::Name => {
            let Some(tok) = tree.token(callee) else { return Ok(None) };
            let id = tokens.get_identifier(tok);
            match crate::names::scope::lookup(&f.s.sources, &f.s.entities, file, id) {
                crate::names::scope::Lookup::Found(ids) => {
                    Ok(ids.into_iter().find(|&e| matches!(f.s.entities.get(e).kind, EntityKind::Function(_))))
                }
                crate::names::scope::Lookup::Wait(wf) => {
                    Err(Stop::Wait(f.stages.key(crate::units::UnitId::File(wf), crate::units::FileStage::Declared)))
                }
                _ => Ok(None),
            }
        }
        K::Member => {
            let base = tree.child(callee, 0);
            let field = tree.child(callee, 1);
            let Some(ftok) = tree.token(field) else { return Ok(None) };
            let fname = tokens.get_identifier(ftok);
            let saved = f.silent;
            f.silent = true;
            let base_val = f.fold(&Env::new(file), base);
            f.silent = saved;
            match base_val {
                Ok(CtValue::Module(mfile)) => {
                    match crate::names::scope::lookup(&f.s.sources, &f.s.entities, mfile, fname) {
                        crate::names::scope::Lookup::Found(ids) => {
                            Ok(ids.into_iter().find(|&e| matches!(f.s.entities.get(e).kind, EntityKind::Function(_))))
                        }
                        crate::names::scope::Lookup::Wait(wf) => {
                            Err(Stop::Wait(f.stages.key(crate::units::UnitId::File(wf), crate::units::FileStage::Declared)))
                        }
                        _ => Ok(None),
                    }
                }
                Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Returns `true` when `call_node` is a call to a type-returning function (`fn(...) -> type`).
pub fn is_extractable_type_fn_call(
    f: &mut Folder<'_>,
    file: crate::ids::FileId,
    call_node: NodeId,
) -> Result<bool, Stop> {
    let Some(callee_ent) = resolve_type_fn_callee(f, file, call_node)? else {
        return Ok(false);
    };
    if let Header::Function(fh) = f.header(callee_ent)? {
        return Ok(fh.result == Some(f.s.types.type_type()));
    }
    Ok(false)
}

/// Recursively matches one pattern node (`$T`, `_`, `.fixed($D)`, `f32`, `4`) against an extracted `CtValue`.
fn match_ct_pattern(
    f: &mut Folder<'_>,
    file: crate::ids::FileId,
    pat: NodeId,
    val: &CtValue,
    expected_ty: Option<TypeId>,
    binders: &[IdentifierId],
    binds: &mut [Option<CtValue>],
) -> Result<bool, Stop> {
    let tree = f.tree(file);
    let tokens = f.tokens(file);
    match tree.kind(pat) {
        K::Paren => match_ct_pattern(f, file, tree.child(pat, 0), val, expected_ty, binders, binds),
        K::Binder | K::BakeBinder => {
            let name_node = tree.child(pat, 0);
            let Some(tok) = tree.token(name_node) else { return Ok(false) };
            let name = tokens.get_identifier(tok);
            let Some(idx) = binders.iter().position(|&b| b == name) else { return Ok(false) };
            match &binds[idx] {
                None => {
                    binds[idx] = Some(val.clone());
                    Ok(true)
                }
                Some(prev) => Ok(prev == val),
            }
        }
        K::Name if tree.token(pat).is_some_and(|tok| tokens.get_identifier(tok) == f.s.common.wildcard) => {
            Ok(true)
        }
        K::ImplicitMember => {
            let Some(tok) = tree.tokens(pat).find(|&t| matches!(tokens.get_kind(t), crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier)) else {
                return Ok(false);
            };
            let vname = tokens.get_identifier(tok);
            match val {
                CtValue::Variant { ty, index } => Ok(variant_matches_name(f.s, *ty, *index, vname)),
                CtValue::VariantOf { ty, index, payload } if payload.is_empty() => {
                    Ok(variant_matches_name(f.s, *ty, *index, vname))
                }
                _ => Ok(false),
            }
        }
        K::Call if tree.kind(tree.child(pat, 0)) == K::ImplicitMember => {
            let CtValue::VariantOf { ty, index, payload } = val else { return Ok(false) };
            let callee = tree.child(pat, 0);
            let Some(tok) = tree.tokens(callee).find(|&t| matches!(tokens.get_kind(t), crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier)) else {
                return Ok(false);
            };
            let vname = tokens.get_identifier(tok);
            if !variant_matches_name(f.s, *ty, *index, vname) {
                return Ok(false);
            }
            let sub_pats: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(pat).skip(1).collect();
            if sub_pats.len() != payload.len() {
                return Ok(false);
            }
            let payload_tys = variant_payload_types(f.s, expected_ty, *ty, *index);
            for (i, (&sp, pv)) in sub_pats.iter().zip(payload.iter()).enumerate() {
                let pty = payload_tys.as_ref().and_then(|ts| ts.get(i).copied());
                if !match_ct_pattern(f, file, sp, pv, pty, binders, binds)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => {
            // Concrete value or type expression (`f32`, `4`, `true`, `Vec(f32, 4)`): fold and compare.
            let mut env = Env::new(file);
            for (&bname, bval) in binders.iter().zip(binds.iter()) {
                if let Some(v) = bval {
                    env.bind(bname, v.clone());
                }
            }
            let saved = f.silent;
            f.silent = true;
            let folded = f.fold_expected(&env, pat, expected_ty);
            f.silent = saved;
            match folded {
                Ok(expected_val) => Ok(&expected_val == val),
                Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
                Err(_) => Ok(false),
            }
        }
    }
}

fn variant_matches_name(s: &crate::session::Session, enum_ent: EntityId, index: u32, want: IdentifierId) -> bool {
    if let Some(Header::Enum(eh)) = s.entities.header(enum_ent)
        && let Some(v) = eh.variants.get(index as usize)
    {
        return v.name == want;
    }
    false
}

fn variant_payload_types(
    s: &crate::session::Session,
    expected_ty: Option<TypeId>,
    enum_ent: EntityId,
    index: u32,
) -> Option<Vec<TypeId>> {
    let Some(Header::Enum(eh)) = s.entities.header(enum_ent) else { return None };
    let v = eh.variants.get(index as usize)?;
    if let Some(ty) = expected_ty
        && let Type::Nominal { entity, args } = s.types.get(ty).clone()
        && entity == enum_ent
    {
        return Some(v.payload.iter().map(|&pt| crate::types::subst::subst(s, pt, entity, &args)).collect());
    }
    Some(v.payload.clone())
}

/// Matches an extension's `target` against concrete type `ty`, returning its bound `ext_args` on match.
///
/// Handles both structural unification (`Vec($T, $D)`, `Pair($T, $T)`) and `@extractor(fn)` type functions.
pub fn match_extension_target(
    f: &mut Folder<'_>,
    ext: EntityId,
    target: TypeId,
    ty: TypeId,
    binders: &[IdentifierId],
) -> Result<Option<smallvec::SmallVec<[CtValue; 2]>>, Stop> {
    let s = f.s;
    if let Type::Dependent { owner, node } = *s.types.get(target)
        && owner == ext
    {
        if s.types.is_open(ty) || ty == s.types.error() || ty == s.types.deferred() {
            return Ok(None);
        }
        let ext_file = s.entities.get(ext).file;
        let tree = s.sources.tree(ext_file);
        if tree.kind(node) != K::Call {
            return Ok(None);
        }
        let pat_args: smallvec::SmallVec<[NodeId; 4]> = tree.nodes(node).skip(1).collect();
        let Some(callee_ent) = resolve_type_fn_callee(f, ext_file, node)? else {
            return Ok(None);
        };
        let Some(memo_args) = s.memo.type_reverse.get(&(callee_ent, ty)).map(|r| r.clone()) else {
            return Ok(None);
        };
        if memo_args.len() < pat_args.len() {
            return Ok(None);
        }
        let extracted = &memo_args[..pat_args.len()];
        let param_tys: smallvec::SmallVec<[Option<TypeId>; 4]> = match s.entities.header(callee_ent) {
            Some(Header::Function(fh)) => fh.params.iter().map(|p| Some(p.ty)).collect(),
            _ => smallvec::SmallVec::new(),
        };
        let mut binds: smallvec::SmallVec<[Option<CtValue>; 4]> = smallvec::SmallVec::from_elem(None, binders.len());
        for (i, (&pat, val)) in pat_args.iter().zip(extracted.iter()).enumerate() {
            let pty = param_tys.get(i).copied().flatten();
            if !match_ct_pattern(f, ext_file, pat, val, pty, binders, &mut binds)? {
                return Ok(None);
            }
        }
        return Ok(binds.into_iter().collect());
    }
    let mut binds: smallvec::SmallVec<[Option<CtValue>; 4]> = smallvec::SmallVec::from_elem(None, binders.len());
    if !crate::types::subst::unify(s, target, ty, ext, &mut binds) {
        return Ok(None);
    }
    Ok(binds.into_iter().collect())
}

/// Returns the declared type of binder `want` inside a `Type::Dependent` extension target
/// (e.g. `D` in `extend Simd($T, .fixed($D))` -> `u30`, `Bits` in `extend SInt($Bits)` -> `usize`).
pub fn ext_dependent_binder_type(
    f: &mut Folder<'_>,
    ext: EntityId,
    node: NodeId,
    want: IdentifierId,
) -> Result<Option<TypeId>, Stop> {
    fn find_in_pat(
        s: &crate::session::Session,
        file: crate::ids::FileId,
        pat: NodeId,
        expected_ty: Option<TypeId>,
        want: IdentifierId,
    ) -> Option<TypeId> {
        let tree = s.sources.tree(file);
        let tokens = s.sources.lexed(file);
        match tree.kind(pat) {
            K::Paren => find_in_pat(s, file, tree.child(pat, 0), expected_ty, want),
            K::Binder | K::BakeBinder => {
                let name_node = tree.child(pat, 0);
                let tok = tree.token(name_node)?;
                if tokens.get_identifier(tok) == want {
                    expected_ty
                } else {
                    None
                }
            }
            K::Call if tree.kind(tree.child(pat, 0)) == K::ImplicitMember => {
                let callee = tree.child(pat, 0);
                let tok = tree.tokens(callee).find(|&t| matches!(tokens.get_kind(t), crate::syntax::Tok::Identifier | crate::syntax::Tok::RawIdentifier))?;
                let vname = tokens.get_identifier(tok);
                let enum_ty = expected_ty?;
                let Type::Nominal { entity, args } = s.types.get(enum_ty).clone() else { return None };
                let Some(Header::Enum(eh)) = s.entities.header(entity) else { return None };
                let v = eh.variants.iter().find(|v| v.name == vname)?;
                for (i, sp) in tree.nodes(pat).skip(1).enumerate() {
                    let pty = v.payload.get(i).map(|&pt| crate::types::subst::subst(s, pt, entity, &args));
                    if let Some(found) = find_in_pat(s, file, sp, pty, want) {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }

    let ext_file = f.s.entities.get(ext).file;
    let tree = f.s.sources.tree(ext_file);
    if tree.kind(node) != K::Call {
        return Ok(None);
    }
    let Some(callee_ent) = resolve_type_fn_callee(f, ext_file, node)? else {
        return Ok(None);
    };
    let Header::Function(fh) = f.header(callee_ent)? else {
        return Ok(None);
    };
    for (i, pat) in tree.nodes(node).skip(1).enumerate() {
        let pty = fh.params.get(i).map(|p| p.ty);
        if let Some(found) = find_in_pat(f.s, ext_file, pat, pty, want) {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// Evaluates an extension's concrete `Self` target type given bound `ext_args`
/// (handles both structural `subst` and `Type::Dependent` type-function targets like `Simd($T, .fixed($D))`).
pub fn concrete_ext_target(
    s: &crate::session::Session,
    stages: &crate::units::Stages,
    ext: EntityId,
    target: TypeId,
    binders: &[IdentifierId],
    ext_args: &[CtValue],
) -> Option<TypeId> {
    if let Type::Dependent { owner, node } = *s.types.get(target)
        && owner == ext
    {
        let ext_file = s.entities.get(ext).file;
        let mut env = Env::new(ext_file);
        for (&b, a) in binders.iter().zip(ext_args.iter()) {
            env.bind(b, a.clone());
        }
        let mut folder = Folder::new(s, stages);
        folder.silent = true;
        return folder.ty(&env, node).ok();
    }
    Some(crate::types::subst::subst(s, target, ext, ext_args))
}

/// Fixity of an operator queried by `hasOp` or a trait operator requirement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OpFixity {
    Infix,
    Prefix,
    Postfix,
    Subscript,
}

/// Determines the explicitly declared fixity of an `EntityKind::Function(Flavour::Op)` from its AST flavour
/// (`fn.op.prefix`, `fn.op.postfix`, `fn.op.subscript`), or `None` for bare `fn.op` (which matches infix for
/// binary ops and prefix/postfix for unary ops like `?`, matching `check/call.rs`).
fn fn_op_fixity(s: &crate::session::Session, e: EntityId) -> Option<OpFixity> {
    let ent = s.entities.get(e);
    let tree = s.sources.tree(ent.file);
    let lexed = s.sources.lexed(ent.file);
    let func = if tree.kind(ent.node) == K::Const { tree.child(ent.node, 3) } else { ent.node };
    if tree.kind(func) != K::Fn {
        return Some(OpFixity::Infix);
    }
    let flav = tree.child(func, 0);
    for c in tree.nodes(flav) {
        if let Some(tok) = tree.token(c) {
            match lexed.get_token_text(tok).as_ref() {
                "prefix" => return Some(OpFixity::Prefix),
                "postfix" => return Some(OpFixity::Postfix),
                "subscript" => return Some(OpFixity::Subscript),
                _ => {}
            }
        }
    }
    None
}

/// Checks whether operator `op_name` with `fixity` is implemented for `operands` (searching both extension
/// `fn.op` members on the operand types and free `fn.op` overloads visible from `from`, verifying parameter
/// types, trait/predicate bounds, and `where` clauses).
pub fn has_operator(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    op_name: IdentifierId,
    fixity: OpFixity,
    operands: &[TypeId],
) -> Result<bool, Stop> {
    if operands.is_empty() {
        return Ok(false);
    }
    let cacheable = f.assoc_overrides.is_empty() && operands.iter().all(|&ty| !f.s.types.is_open(ty));
    let cache_key = if cacheable {
        let key = (from, op_name, fixity, operands.iter().copied().collect::<smallvec::SmallVec<[TypeId; 2]>>());
        if let Some(known) = f.s.trait_cache.has_op.get(&key).map(|v| *v) {
            return Ok(known);
        }
        Some(key)
    } else {
        None
    };
    let prev_cs = f.call_site_file;
    f.call_site_file = Some(from);
    let res = has_operator_inner(f, from, op_name, fixity, operands);
    f.call_site_file = prev_cs;
    let res = res?;
    if let Some(key) = cache_key {
        f.s.trait_cache.has_op.insert(key, res);
    }
    Ok(res)
}

fn has_operator_inner(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    op_name: IdentifierId,
    fixity: OpFixity,
    operands: &[TypeId],
) -> Result<bool, Stop> {
    let s = f.s;
    let mut checked: smallvec::SmallVec<[EntityId; 8]> = smallvec::SmallVec::new();

    // 1. Extension operators on `operands[0]` (and `operands[1]` if distinct, e.g. `k * vec` in `extend Vec`).
    for (idx, &op_ty) in operands.iter().enumerate() {
        if idx > 0 && operands[..idx].contains(&op_ty) {
            continue;
        }
        let members = members_of(f, from, op_ty, Some(op_name))?;
        for (m, ext_args) in members {
            if checked.contains(&m) {
                continue;
            }
            checked.push(m);
            if op_candidate_matches(f, from, m, &ext_args, fixity, operands)? {
                return Ok(true);
            }
        }
    }

    // 2. Free `fn.op` overloads visible from `from` (plus operand declaring files and core operator modules).
    let mut search_files: smallvec::SmallVec<[crate::ids::FileId; 4]> = smallvec::smallvec![from];
    for &op_ty in operands {
        if let Type::Nominal { entity, .. } = *s.types.get(op_ty) {
            let ef = s.entities.get(entity).file;
            if !search_files.contains(&ef) {
                search_files.push(ef);
            }
        }
    }
    for file in search_files {
        match crate::names::scope::lookup_overloads(&s.sources, &s.entities, file, op_name) {
            crate::names::scope::Lookup::Found(ids) => {
                for e in ids {
                    if checked.contains(&e) {
                        continue;
                    }
                    checked.push(e);
                    if op_candidate_matches(f, from, e, &[], fixity, operands)? {
                        return Ok(true);
                    }
                }
            }
            crate::names::scope::Lookup::Wait(w) => return Err(f.wait_declared(w)),
            _ => {}
        }
    }
    Ok(false)
}

fn op_candidate_matches(
    f: &mut Folder<'_>,
    from: crate::ids::FileId,
    e: EntityId,
    ext_args: &[CtValue],
    fixity: OpFixity,
    operands: &[TypeId],
) -> Result<bool, Stop> {
    let s = f.s;
    if !matches!(s.entities.get(e).kind, EntityKind::Function(crate::units::entity::Flavour::Op)) {
        return Ok(false);
    }
    let fixity_ok = match fn_op_fixity(s, e) {
        Some(decl) => decl == fixity,
        None => match fixity {
            OpFixity::Infix => operands.len() == 2,
            OpFixity::Prefix | OpFixity::Postfix => operands.len() == 1,
            OpFixity::Subscript => false,
        },
    };
    if !fixity_ok {
        return Ok(false);
    }
    let Header::Function(h) = f.header(e)? else {
        return Ok(false);
    };
    let has_variadic = h.params.iter().any(|p| p.variadic.is_some());
    if !has_variadic && h.params.len() != operands.len() {
        return Ok(false);
    }
    if has_variadic && operands.len() < h.params.len().saturating_sub(1) {
        return Ok(false);
    }
    let h_params: smallvec::SmallVec<
        [(
            IdentifierId,
            TypeId,
            Option<super::header::Variadic>,
            Option<IdentifierId>,
            Option<EntityId>,
            Box<[CtValue]>,
        ); 4],
    > = h
        .params
        .iter()
        .map(|p| (p.name, p.ty, p.variadic, p.binder, p.bound, p.bound_args.clone()))
        .collect();
    let h_nested: smallvec::SmallVec<[(u16, IdentifierId); 4]> = h
        .nested_binders
        .iter()
        .enumerate()
        .map(|(k, b)| (super::header::NESTED_BINDERS + k as u16, *b))
        .collect();
    let h_where = h.where_.clone();
    let ext = s.entities.get(e).owner;

    let decl_file = s.entities.get(e).file;
    let mut env = match ext {
        Some(_) if !ext_args.is_empty() => member_ext_env(f, e, ext_args)?.unwrap_or_else(|| Env::new(decl_file)),
        _ => Env::new(decl_file),
    };
    let mut binders: smallvec::SmallVec<[Option<TypeId>; 4]> = smallvec::smallvec![None; h_params.len()];
    let mut const_binders: smallvec::SmallVec<[(u16, CtValue); 2]> = smallvec::SmallVec::new();

    for (i, &(p_name, p_ty, p_variadic, p_binder, p_bound, ref p_bound_args)) in h_params.iter().enumerate() {
        if let Some(variadic) = p_variadic {
            // Variadic subscript `[]` (e.g. `...[item.Type.Rank] i: item.Type.Idx`):
            let elem_ty = match *s.types.get(variadic.elem()) {
                Type::Dependent { node, .. } => {
                    let saved = f.problems.len();
                    match f.ty(&env, node) {
                        Ok(t) => t,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        Err(_) => {
                            f.problems.truncate(saved);
                            return Ok(false);
                        }
                    }
                }
                _ => match ext {
                    Some(x) if !ext_args.is_empty() => crate::types::subst::subst(s, variadic.elem(), x, ext_args),
                    _ => variadic.elem(),
                },
            };
            let rest = &operands[i..];
            if let super::header::Variadic::Fixed { count, count_node, .. } = variadic {
                let expected = match count {
                    Some(n) => n as usize,
                    None => match f.fold(&env, count_node) {
                        Ok(CtValue::Int(v)) if v >= 0 => v as usize,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => return Ok(false),
                    },
                };
                if rest.len() != expected {
                    return Ok(false);
                }
            }
            for &op_ty in rest {
                if op_ty != elem_ty {
                    return Ok(false);
                }
            }
            break;
        }
        let op_ty = operands[i];
        let mut pty = match ext {
            Some(x) if !ext_args.is_empty() => crate::types::subst::subst(s, p_ty, x, ext_args),
            _ => p_ty,
        };
        if let Type::Dependent { node, .. } = *s.types.get(pty) {
            let saved = f.problems.len();
            match f.ty(&env, node) {
                Ok(t) => pty = t,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => {
                    f.problems.truncate(saved);
                    return Ok(false);
                }
            }
        }
        match *s.types.get(pty) {
            Type::Param { owner, index } if owner == e => {
                let idx = index as usize;
                if let Some(prev) = binders.get(idx).copied().flatten() {
                    if prev != op_ty {
                        return Ok(false);
                    }
                } else if idx < binders.len() {
                    binders[idx] = Some(op_ty);
                }
            }
            _ if s.types.has_param(pty) => {
                // Unify structural generic param (e.g. `Mat(T, C, $K)` with nested binders >= NESTED_BINDERS).
                let need_len = if h_nested.is_empty() {
                    binders.len()
                } else {
                    (super::header::NESTED_BINDERS as usize) + h_nested.len()
                };
                let mut ubinds: Vec<Option<CtValue>> = vec![None; need_len];
                for (j, b) in binders.iter().enumerate() {
                    if let Some(t) = *b {
                        ubinds[j] = Some(CtValue::Type(t));
                    }
                }
                for &(ci, ref cv) in &const_binders {
                    if (ci as usize) < ubinds.len() {
                        ubinds[ci as usize] = Some(cv.clone());
                    }
                }
                if !crate::types::subst::unify(s, pty, op_ty, e, &mut ubinds) {
                    return Ok(false);
                }
                for (j, slot) in ubinds.into_iter().enumerate() {
                    if let Some(CtValue::Type(t)) = slot
                        && j < binders.len()
                    {
                        binders[j] = Some(t);
                    } else if let Some(v) = slot {
                        if let Some(existing) = const_binders.iter_mut().find(|(ci, _)| *ci == j as u16) {
                            existing.1 = v.clone();
                        } else {
                            const_binders.push((j as u16, v.clone()));
                        }
                        if let Some(&(_, nb_name)) = h_nested.iter().find(|&&(ni, _)| ni as usize == j) {
                            env.bind(nb_name, v);
                        }
                    }
                }
            }
            _ => {
                if pty != op_ty {
                    return Ok(false);
                }
            }
        }
        env.bind(p_name, CtValue::Typed(op_ty));
        if let Some(b) = p_binder {
            env.bind(b, CtValue::Type(op_ty));
        }
        // Check parameter trait/predicate bound (`a: some Signed`, `a: some Floating`, `item: in some Index`).
        if let Some(pred) = p_bound {
            let ok = if is_trait(s.entities.get(pred).kind) {
                satisfies_trait_args(f, from, pred, p_bound_args, op_ty)?
            } else {
                let pred_env = Env::new(decl_file);
                let saved = f.problems.len();
                match f.apply(&pred_env, s.entities.get(e).node, pred, &[CtValue::Type(op_ty)]) {
                    Ok(CtValue::Bool(b)) => b,
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => {
                        f.problems.truncate(saved);
                        false
                    }
                }
            };
            if !ok {
                return Ok(false);
            }
        }
    }

    // Check `where` clauses (e.g. `where PartialEq(T) && !primitiveEq(T)` or `T == A | B`).
    if !h_where.is_empty() {
        let prev_cs = f.call_site_file;
        f.call_site_file = Some(from);
        let saved = f.problems.len();
        let mut all_ok = true;
        for w in h_where {
            match eval_where_node(f, from, &env, w) {
                Ok(true) => {}
                Ok(false) => {
                    all_ok = false;
                    break;
                }
                Err(Stop::Wait(k)) => {
                    f.call_site_file = prev_cs;
                    return Err(Stop::Wait(k));
                }
                _ => {
                    f.problems.truncate(saved);
                    all_ok = false;
                    break;
                }
            }
        }
        f.call_site_file = prev_cs;
        if !all_ok {
            return Ok(false);
        }
    }
    Ok(true)
}
