//! The folder: compile-time expressions computed from the tree, before lowering and the VM can run code (the "pure"
//! tier of the compile-time model). It computes what headers need: constants (`i32 :: SInt(32)`), the types of
//! parameters, fields and results, and the arguments of generic types.
//!
//! It knows names, literals, `.member`s, a function's parameters, integer and boolean operators, the compiler's type
//! builders (`builtin.integer.make`, ...), generic types applied to arguments (`Pair(i32)`), and calls to functions
//! whose body is one expression (`SInt :: fn($N: usize, ...) -> type = builtin.integer.make(...)`), memoized per
//! function and arguments. Anything else (a block body, `#if`, a loop) needs the VM and is reported as such.
//!
//! What it needs from other units it asks for by key: a name's module at `Declared`, a constant's or a function's
//! `Header`. A key not reached yet stops the fold (`Stop::Wait`); the task waits for it and folds again.

use dark_lang_adt::map::ConcurrentMap;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, lookup, offered};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::types::header::Header;
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::{EntityKind, Import};
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// How deep calls may nest: deeper is an error, not a stack overflow.
const MAX_DEPTH: u32 = 64;

/// Why a fold stopped without a value.
#[derive(Debug, PartialEq, Eq)]
pub enum Stop {
    /// It needs this key: wait for it and fold again.
    Wait(Key),
    /// It can't be computed: the reason is in the folder's problems, or a unit it needs failed (and reported).
    Failed,
    /// In a signature (`Folder::generic`): it needs the binders' values, so it is computed at each call.
    Generic,
}

/// What went wrong, for the task to report once its header is done (a fold that waits is run again, so nothing is
/// reported while it may still be).
#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    UnknownName { name: String, suggestion: Option<String> },
    AmbiguousName { name: String },
    NotCompileTime { name: String },
    NotAType,
    NeedsVm,
    UnknownBuilder { path: String },
    BadArguments { what: String },
    TooDeep,
}

/// A problem and where it is.
#[derive(Debug)]
pub struct Located {
    pub file: FileId,
    pub at: TokenIndex,
    pub problem: Problem,
}

/// Where an expression is folded: its file, the declaration it belongs to, and the names bound there (a function's
/// parameters, a generic type's `$` parameters).
#[derive(Clone)]
pub struct Env {
    pub file: FileId,
    pub vars: SmallVec<[(IdentifierId, CtValue); 4]>,
}

impl Env {
    pub fn new(file: FileId) -> Self {
        Env {
            file,
            vars: SmallVec::new(),
        }
    }

    pub fn bind(&mut self, name: IdentifierId, value: CtValue) {
        self.vars.push((name, value));
    }

    fn get(&self, name: IdentifierId) -> Option<&CtValue> {
        self.vars.iter().rev().find(|(n, _)| *n == name).map(|(_, v)| v)
    }
}

/// A type function's results, by (function, arguments): one application is computed once (`TypeFnMemo`).
#[derive(Default)]
pub struct CallMemo {
    results: ConcurrentMap<(EntityId, Box<[CtValue]>), CtValue>,
}

pub struct Folder<'a> {
    pub s: &'a Session,
    stages: &'a Stages,
    pub problems: Vec<Located>,
    depth: u32,
    /// Folding a signature: what needs a binder's value stops with `Stop::Generic` rather than an error.
    pub generic: bool,
}

impl<'a> Folder<'a> {
    pub fn new(s: &'a Session, stages: &'a Stages) -> Self {
        Folder {
            s,
            stages,
            problems: Vec::new(),
            depth: 0,
            generic: false,
        }
    }

    /// `n` as a type: a value that isn't one is a problem.
    pub fn ty(&mut self, env: &Env, n: NodeId) -> Result<TypeId, Stop> {
        match self.fold(env, n)? {
            CtValue::Type(t) => Ok(t),
            _ => self.fail(env, n, Problem::NotAType),
        }
    }

    /// `n` as a type, or the error type when it can't be one (reported): what a header keeps going with.
    pub fn ty_or_error(&mut self, env: &Env, n: NodeId) -> Result<TypeId, Stop> {
        match self.ty(env, n) {
            Err(Stop::Failed | Stop::Generic) => Ok(self.s.types.error()),
            other => other,
        }
    }

    /// Whether a value is (or holds) a binder not known yet: what a signature can't compute.
    fn is_generic(&self, v: &CtValue) -> bool {
        match v {
            CtValue::Param { .. } => true,
            CtValue::Type(t) | CtValue::Typed(t) => {
                matches!(self.s.types.get(*t), Type::Param { .. } | Type::Dependent { .. })
            }
            _ => false,
        }
    }

    /// In a signature, a value that needs a binder stops the fold there: the expression is computed at each call.
    fn generic_stop(&self, values: &[CtValue]) -> Result<(), Stop> {
        if self.generic && values.iter().any(|v| self.is_generic(v)) {
            return Err(Stop::Generic);
        }
        Ok(())
    }

    pub fn fold(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        match tree.kind(n) {
            K::Int => self.int(env, n),
            K::Bool => {
                let at = tree.token(n).expect("a literal's token");
                Ok(CtValue::Bool(self.tokens(env.file).get_kind(at) == Tok::TrueLiteral))
            }
            K::Name => {
                let (name, _) = self.ident(env.file, n);
                self.name(env, n, name)
            }
            K::ImplicitMember => {
                let at = tree
                    .tokens(n)
                    .find(|&t| self.tokens(env.file).get_kind(t) == Tok::Identifier);
                match at {
                    Some(at) => Ok(CtValue::Member(self.tokens(env.file).get_identifier(at))),
                    None => self.fail(env, n, Problem::NeedsVm),
                }
            }
            K::Member => {
                let base = self.fold(env, tree.child(n, 0))?;
                let (name, _) = self.ident(env.file, tree.child(n, 1));
                self.member(env, n, base, name)
            }
            K::Call => self.call(env, n),
            K::FnType => self.fn_type(env, n),
            K::Binary => self.binary(env, n),
            K::Prefix => self.prefix(env, n),
            K::Paren => self.fold(env, tree.child(n, 0)),
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    // MARK: Names

    fn name(&mut self, env: &Env, n: NodeId, name: IdentifierId) -> Result<CtValue, Stop> {
        if let Some(v) = env.get(name) {
            return Ok(v.clone());
        }
        let s = self.s;
        match lookup(&s.sources, &s.entities, env.file, name) {
            Lookup::Found(ids) if ids.len() == 1 => self.entity(env, n, ids[0]),
            // an overload set is a call's to pick, which needs argument types
            Lookup::Found(_) => self.fail(env, n, Problem::NeedsVm),
            Lookup::Ambiguous(_) => {
                let name = self.text(name);
                self.fail(env, n, Problem::AmbiguousName { name })
            }
            Lookup::Wait(f) => Err(self.wait_declared(f)),
            Lookup::Missing { suggestion } => {
                let text = self.text(name);
                // the compiler's own word for the type of types
                if text == "type" {
                    return Ok(CtValue::Type(s.types.type_type()));
                }
                self.fail(env, n, Problem::UnknownName { name: text, suggestion })
            }
        }
    }

    /// What naming the entity `e` gives.
    fn entity(&mut self, env: &Env, n: NodeId, e: EntityId) -> Result<CtValue, Stop> {
        let entity = self.s.entities.get(e);
        match entity.kind {
            EntityKind::Constant => match self.header(e)? {
                Header::Constant(v) => Ok(v.clone()),
                _ => Err(Stop::Failed),
            },
            EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait => {
                Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
                    entity: e,
                    args: Box::new([]),
                })))
            }
            EntityKind::Function(_) => Ok(CtValue::Function(e)),
            EntityKind::Import(Import::Compiler) => Ok(CtValue::Builtin(Box::new([]))),
            EntityKind::Import(Import::Module(f)) => Ok(CtValue::Module(f)),
            EntityKind::Import(_) => Err(Stop::Failed),
            EntityKind::Variable | EntityKind::Operator | EntityKind::Extension => {
                let name = entity.name.map(|n| self.text(n)).unwrap_or_default();
                self.fail(env, n, Problem::NotCompileTime { name })
            }
        }
    }

    /// `base.name`: a path in `builtin`, a module's name, an enum's variant.
    fn member(&mut self, env: &Env, n: NodeId, base: CtValue, name: IdentifierId) -> Result<CtValue, Stop> {
        // `.Type`: the compiler's member of every value, its type (frontend-syntax.md section 19)
        if let CtValue::Typed(t) = base {
            if self.text(name) == "Type" {
                return Ok(CtValue::Type(t));
            }
            return self.fail(env, n, Problem::NeedsVm);
        }
        if let CtValue::Record(fields) = &base {
            return match fields.iter().find(|(f, _)| *f == name) {
                Some((_, v)) => Ok(v.clone()),
                None => {
                    let name = self.text(name);
                    self.fail(env, n, Problem::UnknownName { name: format!(".{name}"), suggestion: None })
                }
            };
        }
        match base {
            CtValue::Builtin(path) => {
                let mut path = path.into_vec();
                path.push(name);
                Ok(CtValue::Builtin(path.into()))
            }
            CtValue::Module(m) => {
                let s = self.s;
                match offered(&s.sources, &s.entities, m, name, env.file) {
                    Offered::Found(ids) if ids.len() == 1 => self.entity(env, n, ids[0]),
                    Offered::Found(_) => self.fail(env, n, Problem::NeedsVm),
                    Offered::Wait => Err(self.wait_declared(m)),
                    Offered::Private(_) | Offered::Missing { .. } => {
                        let name = self.text(name);
                        self.fail(env, n, Problem::UnknownName { name, suggestion: None })
                    }
                }
            }
            CtValue::Type(t) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => {
                    let entity = *entity;
                    match self.variant(env, n, entity, name)? {
                        Some(v) => Ok(v),
                        None => self.fail(env, n, Problem::NeedsVm),
                    }
                }
                _ => self.fail(env, n, Problem::NeedsVm),
            },
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// The payload-less variant `name` of the enum `e`, if it is an enum and has one.
    fn variant(&mut self, env: &Env, n: NodeId, e: EntityId, name: IdentifierId) -> Result<Option<CtValue>, Stop> {
        if self.s.entities.get(e).kind != EntityKind::Enum {
            return Ok(None);
        }
        let Header::Enum(h) = self.header(e)? else {
            return Err(Stop::Failed);
        };
        match h.variants.iter().position(|v| v.name == name) {
            Some(i) => Ok(Some(CtValue::Variant { ty: e, index: i as u32 })),
            None => {
                let text = self.text(name);
                let names: Vec<String> = h.variants.iter().map(|v| self.text(v.name)).collect();
                let suggestion =
                    crate::names::scope::suggest(&text, names.iter().map(String::as_str));
                self.fail(env, n, Problem::UnknownName { name: format!(".{text}"), suggestion })
            }
        }
    }

    // MARK: Calls

    fn call(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let callee = self.fold(env, tree.child(n, 0))?;
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        match callee {
            CtValue::Builtin(path) => {
                let mut values = SmallVec::<[CtValue; 4]>::new();
                for &a in &args {
                    values.push(self.fold(env, a)?);
                }
                self.builtin(env, n, &path, &values)
            }
            CtValue::Function(f) => self.call_fn(env, n, f, &args),
            CtValue::Type(t) => match self.s.types.get(t).clone() {
                // a generic type applied to its arguments: `Pair(i32)`
                Type::Nominal { entity, args: none } if none.is_empty() => {
                    let mut values = Vec::with_capacity(args.len());
                    for &a in &args {
                        values.push(self.fold(env, a)?);
                    }
                    let params = match self.header(entity)? {
                        Header::Record(r) => r.params.len(),
                        Header::Enum(e) => e.params.len(),
                        _ => 0,
                    };
                    if params != values.len() {
                        let what = format!("{params} argument(s), not {}", values.len());
                        return self.fail(env, n, Problem::BadArguments { what });
                    }
                    Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
                        entity,
                        args: values.into(),
                    })))
                }
                _ => self.fail(env, n, Problem::NeedsVm),
            },
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// A call of the function `f`: its arguments bound to its parameters by position, then by name (the rest take
    /// their defaults), and its one-expression body folded with them.
    fn call_fn(&mut self, env: &Env, n: NodeId, f: EntityId, args: &[NodeId]) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let tree = self.tree(env.file);
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        let mut named = SmallVec::<[(IdentifierId, NodeId); 2]>::new();
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                named.push((self.ident(env.file, tree.child(a, 0)).0, tree.child(a, 1)));
            } else {
                positional.push(a);
            }
        }
        if positional.len() > h.params.len() {
            let what = format!("at most {} argument(s), not {}", h.params.len(), positional.len());
            return self.fail(env, n, Problem::BadArguments { what });
        }
        if let Some(&(name, _)) = named.iter().find(|(name, _)| !h.params.iter().any(|p| p.name == *name)) {
            let what = format!("no parameter `{}`", self.text(name));
            return self.fail(env, n, Problem::BadArguments { what });
        }
        let mut given = Vec::with_capacity(h.params.len());
        for (i, p) in h.params.iter().enumerate() {
            let node = positional
                .get(i)
                .copied()
                .or_else(|| named.iter().find(|(name, _)| *name == p.name).map(|&(_, a)| a));
            let value = match node {
                Some(a) => Some(self.fold(env, a)?),
                None => None,
            };
            // `.signed` for a parameter of an enum type is that enum's variant
            let value = match (value, self.s.types.get(p.ty)) {
                (Some(CtValue::Member(name)), Type::Nominal { entity, .. }) => {
                    let entity = *entity;
                    Some(self.variant(env, n, entity, name)?.unwrap_or(CtValue::Member(name)))
                }
                (v, _) => v,
            };
            given.push(value);
        }
        self.run(env, n, f, given)
    }

    /// `f` applied to `args` by position (the rest take their defaults): how the checker tests a bound (`Integer(T)`).
    pub fn apply(&mut self, env: &Env, n: NodeId, f: EntityId, args: Vec<CtValue>) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        if args.len() > h.params.len() {
            return Err(Stop::Failed);
        }
        let mut given: Vec<Option<CtValue>> = args.into_iter().map(Some).collect();
        given.resize(h.params.len(), None);
        self.run(env, n, f, given)
    }

    /// Runs `f`'s one-expression body with its parameters bound: the values given, the defaults for the rest.
    /// Memoized per function and arguments.
    fn run(&mut self, env: &Env, n: NodeId, f: EntityId, given: Vec<Option<CtValue>>) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let Some(body) = h.body else {
            return self.fail(env, n, Problem::NeedsVm);
        };
        let mut inner = Env::new(self.s.entities.get(f).file);
        let mut values = Vec::with_capacity(h.params.len());
        for (p, value) in h.params.iter().zip(given) {
            let value = match (value, p.default) {
                (Some(v), _) => v,
                (None, Some(d)) => self.fold(&inner, d)?,
                (None, None) => {
                    let what = format!("an argument for `{}`", self.text(p.name));
                    return self.fail(env, n, Problem::BadArguments { what });
                }
            };
            inner.bind(p.name, value.clone());
            values.push(value);
        }
        self.generic_stop(&values)?;
        let key = (f, values.into_boxed_slice());
        if let Some(v) = self.s.memo.results.get(&key) {
            return Ok(v.clone());
        }
        if self.depth >= MAX_DEPTH {
            return self.fail(env, n, Problem::TooDeep);
        }
        self.depth += 1;
        let result = self.fold(&inner, body);
        self.depth -= 1;
        let v = result?;
        self.s.memo.results.insert(key, v.clone());
        Ok(v)
    }

    /// The compiler's type builders: `builtin.integer.make(bits, lanes, sign)`, `builtin.index.make(sign)`,
    /// `builtin.mask.make(lanes)`, `builtin.float.make(format, lanes)`. A sign or a format is an enum variant whose
    /// `@compiler(...)` binding names it (`Integer.signed`, `Float.f32`), or a bare `.member`.
    fn builtin(&mut self, env: &Env, n: NodeId, path: &[IdentifierId], args: &[CtValue]) -> Result<CtValue, Stop> {
        let names: Vec<String> = path.iter().map(|&p| self.text(p)).collect();
        let path: Vec<&str> = names.iter().map(String::as_str).collect();
        self.generic_stop(args)?;
        let int = |v: &CtValue| match v {
            CtValue::Int(i) => Some(*i),
            _ => None,
        };
        let of = |v: &CtValue| match v {
            CtValue::Type(t) => Some(self.s.types.get(*t).clone()),
            _ => None,
        };
        let field = |name: &str, v: CtValue| (self.s.stores.identifiers().intern(name), v);
        // the queries: what a type is, and its description
        match (path.as_slice(), args) {
            (["integer", "is"], [t]) => {
                return Ok(CtValue::Bool(matches!(of(t), Some(Type::Int { .. } | Type::Index { .. }))));
            }
            (["mask", "is"], [t]) => return Ok(CtValue::Bool(matches!(of(t), Some(Type::Mask { .. })))),
            (["float", "is"], [t]) => return Ok(CtValue::Bool(matches!(of(t), Some(Type::Float { .. })))),
            // with no ranges yet, an integer type is its own base
            (["integer", "base"], [t]) => match of(t) {
                Some(Type::Int { .. } | Type::Index { .. }) => return Ok(t.clone()),
                _ => return self.bad(env, n, "integer.base(an integer type)"),
            },
            (["integer", "spec"], [t]) => {
                let (signed, bits, lanes) = match of(t) {
                    Some(Type::Int { bits, lanes, signed }) => (signed, u32::from(bits), lanes),
                    Some(Type::Index { signed }) => (signed, self.s.rules.pointer_width, 1),
                    _ => return self.bad(env, n, "integer.spec(an integer type)"),
                };
                return Ok(CtValue::Record(Box::new([
                    field("signed", CtValue::Bool(signed)),
                    field("bits", CtValue::Int(i128::from(bits))),
                    field("lanes", CtValue::Int(i128::from(lanes))),
                ])));
            }
            (["float", "spec"], [t]) => {
                let Some(Type::Float { format, lanes }) = of(t) else {
                    return self.bad(env, n, "float.spec(a float type)");
                };
                let format = match format {
                    FloatFormat::F16 => "f16",
                    FloatFormat::BF16 => "bf16",
                    FloatFormat::F32 => "f32",
                    FloatFormat::F64 => "f64",
                    FloatFormat::F128 => "f128",
                };
                return Ok(CtValue::Record(Box::new([
                    field("format", CtValue::Member(self.s.stores.identifiers().intern(format))),
                    field("lanes", CtValue::Int(i128::from(lanes))),
                ])));
            }
            _ => {}
        }
        let ty = match (path.as_slice(), args) {
            (["integer", "make"], [bits, lanes, sign]) => {
                let (Some(bits), Some(lanes), Some(sign)) = (int(bits), int(lanes), self.word(sign)) else {
                    return self.bad(env, n, "integer.make(bits, lanes, .signed or .unsigned)");
                };
                let signed = match sign.as_str() {
                    "signed" => true,
                    "unsigned" => false,
                    _ => return self.bad(env, n, "a sign: .signed or .unsigned"),
                };
                match (u16::try_from(bits), u32::try_from(lanes)) {
                    (Ok(bits @ 1..), Ok(lanes @ 1..)) => Type::Int { bits, lanes, signed },
                    _ => return self.bad(env, n, "at least 1 bit and 1 lane"),
                }
            }
            (["index", "make"], [sign]) => match self.word(sign).as_deref() {
                Some("signed") => Type::Index { signed: true },
                Some("unsigned") => Type::Index { signed: false },
                _ => return self.bad(env, n, "index.make(.signed or .unsigned)"),
            },
            (["mask", "make"], [lanes]) => match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                Some(lanes @ 1..) => Type::Mask { lanes },
                _ => return self.bad(env, n, "mask.make(lanes), at least 1 lane"),
            },
            (["float", "make"], [format, lanes]) => {
                let format = match self.word(format).as_deref() {
                    Some("f16") => FloatFormat::F16,
                    Some("bf16") => FloatFormat::BF16,
                    Some("f32") => FloatFormat::F32,
                    Some("f64") => FloatFormat::F64,
                    Some("f128") => FloatFormat::F128,
                    _ => return self.bad(env, n, "float.make(a format, lanes)"),
                };
                match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                    Some(lanes @ 1..) => Type::Float { format, lanes },
                    _ => return self.bad(env, n, "at least 1 lane"),
                }
            }
            _ => {
                let path = format!("builtin.{}", path.join("."));
                return self.fail(env, n, Problem::UnknownBuilder { path });
            }
        };
        Ok(CtValue::Type(self.s.types.intern(ty)))
    }

    /// The word a builder reads from a variant (the last segment of its binding, or its name) or a `.member`.
    fn word(&self, v: &CtValue) -> Option<String> {
        match v {
            CtValue::Member(name) => Some(self.text(*name)),
            CtValue::Variant { ty, index } => {
                let Some(Header::Enum(h)) = self.s.entities.header(*ty) else {
                    return None;
                };
                let v = h.variants.get(*index as usize)?;
                Some(match &v.binding {
                    Some(b) => b.rsplit('.').next().unwrap_or(b).to_string(),
                    None => self.text(v.name),
                })
            }
            _ => None,
        }
    }

    fn bad<T>(&mut self, env: &Env, n: NodeId, what: &str) -> Result<T, Stop> {
        self.fail(env, n, Problem::BadArguments { what: what.to_string() })
    }

    // MARK: Operators

    fn binary(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let op = self.tokens(env.file).get_token_text(tree.token(n).expect("an operator"));
        let a = self.fold(env, tree.child(n, 0))?;
        self.generic_stop(std::slice::from_ref(&a))?;
        // `&&` and `||` look at their right side only when they must
        match (op.as_ref(), &a) {
            ("&&", CtValue::Bool(false)) => return Ok(a),
            ("||", CtValue::Bool(true)) => return Ok(a),
            _ => {}
        }
        let b = self.fold(env, tree.child(n, 1))?;
        self.generic_stop(std::slice::from_ref(&b))?;
        let v = match (op.as_ref(), a, b) {
            ("&&" | "||", _, CtValue::Bool(b)) => CtValue::Bool(b),
            ("==", a, b) => CtValue::Bool(a == b),
            ("!=", a, b) => CtValue::Bool(a != b),
            (op, CtValue::Int(a), CtValue::Int(b)) => {
                let arith = match op {
                    "+" => Some(a.checked_add(b)),
                    "-" => Some(a.checked_sub(b)),
                    "*" => Some(a.checked_mul(b)),
                    "/" => Some(a.checked_div(b)),
                    "%" => Some(a.checked_rem(b)),
                    _ => None,
                };
                match (arith, op) {
                    (Some(Some(v)), _) => CtValue::Int(v),
                    (Some(None), _) => return self.bad(env, n, "a result that fits in 128 bits (or a divisor that isn't 0)"),
                    (None, "<") => CtValue::Bool(a < b),
                    (None, "<=") => CtValue::Bool(a <= b),
                    (None, ">") => CtValue::Bool(a > b),
                    (None, ">=") => CtValue::Bool(a >= b),
                    _ => return self.fail(env, n, Problem::NeedsVm),
                }
            }
            _ => return self.fail(env, n, Problem::NeedsVm),
        };
        Ok(v)
    }

    /// `fn(A, B) -> R`: (`Params`, result | None); a parameter is its type, named or not (`fn(x: i32)`, `fn(i32)`).
    fn fn_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let mut params = Vec::new();
        for p in tree.nodes(tree.child(n, 0)) {
            let ty = tree.child(p, 3);
            if tree.kind(ty) == K::None {
                return self.fail(env, p, Problem::NotAType);
            }
            params.push(self.ty(env, ty)?);
        }
        let result = tree.child(n, 1);
        let result = if tree.kind(result) == K::None { self.s.types.intern(Type::Unit) } else { self.ty(env, result)? };
        Ok(CtValue::Type(self.s.types.intern(Type::Fn { params: params.into(), result })))
    }

    fn prefix(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let op = self.tokens(env.file).get_token_text(tree.token(n).expect("an operator"));
        let v = self.fold(env, tree.child(n, 0))?;
        self.generic_stop(std::slice::from_ref(&v))?;
        match (op.as_ref(), v) {
            ("!", CtValue::Bool(b)) => Ok(CtValue::Bool(!b)),
            ("-", CtValue::Int(i)) => Ok(CtValue::Int(-i)),
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    fn int(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tokens = self.tokens(env.file);
        let at = self.tree(env.file).token(n).expect("a literal's token");
        let value = tokens.value_store.get_int(&tokens.get_int_literal(at)).to_i128();
        match value {
            Some(i) => Ok(CtValue::Int(i)),
            None => self.bad(env, n, "an integer that fits in 128 bits"),
        }
    }

    // MARK: Units

    /// The header of `e`, or a stop: wait for it, or it failed.
    pub fn header(&self, e: EntityId) -> Result<&'a Header, Stop> {
        let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
        if self.stages.reached(key) {
            return self.s.entities.header(e).ok_or(Stop::Failed);
        }
        if self.stages.failed(key) {
            return Err(Stop::Failed);
        }
        Err(Stop::Wait(key))
    }

    fn wait_declared(&self, f: FileId) -> Stop {
        let key = self.stages.key(UnitId::File(f), FileStage::Declared);
        if self.stages.failed(key) {
            Stop::Failed
        } else {
            Stop::Wait(key)
        }
    }

    fn fail<T>(&mut self, env: &Env, n: NodeId, problem: Problem) -> Result<T, Stop> {
        let at = self.tree(env.file).span(n).start_index();
        self.problems.push(Located {
            file: env.file,
            at,
            problem,
        });
        Err(Stop::Failed)
    }

    pub fn tree(&self, f: FileId) -> &'a Tree {
        self.s.sources.tree(f)
    }

    pub fn tokens(&self, f: FileId) -> &'a Tokens {
        self.s.sources.lexed(f)
    }

    /// A name leaf's identifier and token.
    pub fn ident(&self, f: FileId, n: NodeId) -> (IdentifierId, TokenIndex) {
        let at = self.tree(f).token(n).expect("a name's token");
        (self.tokens(f).get_identifier(at), at)
    }

    pub fn text(&self, name: IdentifierId) -> String {
        self.s.stores.identifiers().get(name).to_string()
    }
}
