//! The checker (frontend-arch.md section 5): a function's body walked once in node order (post-order, so a node's
//! children come before it) with a cursor, its answers in the file's side tables. A node that needs another unit's
//! stage is deferred on that key, and its parent on it in turn; the task waits, and a resume revisits only the
//! deferred nodes, in id order. Nothing recurses.
//!
//! An untyped literal is soft: its parent gives it the type it expects (a parameter's, a local's written type, the
//! result's), or the library's default (`@compiler(Literal.default.int)`). A name is resolved by the node that reads
//! it: a local by its scope (decided by the parser, `Tree::local`), else the module's names.
//!
//! Checked so far: locals, names, literals, calls of a function with plain parameters, `return`, and the `if`,
//! `while` and `for { }` forms. The rest is reported as not checked yet.

pub mod side;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use self::side::{NodeState, Resolution, Side};
use crate::comptime::fold::{Env, Folder, Problem as FoldProblem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, lookup, offered, suggest};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header, Mode, ParamKind, RecordHeader};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Import};
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// What visiting a node gives.
#[derive(Debug)]
pub enum Visit {
    Done(TypeId),
    Soft,
    Wait(Key),
    /// A child, or a local it reads, is deferred: deferred too, with no key of its own.
    Blocked,
    /// Reported (or something it reads was): poisoned.
    Error,
}

/// A value as its reader sees it: a type, or a literal to finish (the type it is given decides it).
#[derive(Clone, Copy, Debug)]
pub enum Val {
    Typed(TypeId),
    Int(i128),
    /// `.red`: a variant of the enum it is given.
    Member(IdentifierId),
    /// `.{ x = 1 }`: a value of the struct it is given (the `ImplicitStruct` node).
    Struct(NodeId),
}

/// What an overload makes of a call: its parameters' types and its result.
pub struct Fit {
    params: SmallVec<[TypeId; 4]>,
    result: TypeId,
}

/// What the checker reports, by node; emitted in source order once the body is done.
#[derive(Debug)]
pub enum Problem {
    NeedsType(String),
    MissingField { name: String, ty: String },
    NoField { name: String, ty: String, suggestion: Option<String> },
    NotAssignable(String),
    NoVariant { name: String, ty: String, suggestion: Option<String> },
    NoOverload { what: String, args: String },
    Ambiguous(String),
    Mismatch { expected: String, found: String },
    NotCallable(String),
    NotCheckedYet(String),
    DoesntFit { value: i128, ty: String },
    NoDefault(&'static str),
    NotAValue(String),
    Arguments(String),
    Fold(FoldProblem),
}

/// The walk of one body: where the cursor is, what waits, what was found.
pub struct Walk {
    pub file: FileId,
    cursor: usize,
    end: usize,
    deferred: Vec<NodeId>,
    pub problems: Vec<(TokenIndex, Problem)>,
    /// What the folder found in other files' code (a library's signature): reported where it is.
    pub foreign: Vec<crate::comptime::fold::Located>,
    /// Something not checked yet was reported: the rest of its kind in this body is poisoned quietly.
    reported_unchecked: bool,
}

/// What a visit reads: the session, the stages, this body's file and its side tables, the function's header.
pub struct Checker<'a> {
    pub s: &'a Session,
    pub stages: &'a Stages,
    pub side: &'a mut Side,
    pub tree: &'a Tree,
    pub tokens: &'a Tokens,
    pub header: &'a FnHeader,
    /// The function's `Params` node: a parameter's place in it is its place in the header.
    pub params: NodeId,
    pub walk: &'a mut Walk,
}

impl Walk {
    /// The walk of `body` (a `Block` or an `ExprBody`): its subtree's ids, from its first descendant to itself. A
    /// type written in it (a local's `x: T`, a struct literal's `P { }`) is not a value: its nodes are skipped (the node
    /// that writes it folds it).
    pub fn new(file: FileId, tree: &Tree, side: &mut Side, body: NodeId) -> Self {
        let start = first(tree, body);
        for i in start.index()..=body.index() {
            let n = NodeId::new(i as i32);
            // a local's written type, a struct literal's type: folded by their node, not read as values
            let ty = match tree.kind(n) {
                K::Var => Some(tree.child(n, 2)),
                K::StructLit => Some(tree.child(n, 0)),
                _ => None,
            };
            if let Some(ty) = ty
                && tree.kind(ty) != K::None
            {
                for j in first(tree, ty).index()..=ty.index() {
                    side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                }
            }
        }
        Walk {
            file,
            cursor: start.index(),
            end: body.index(),
            deferred: Vec::new(),
            problems: Vec::new(),
            foreign: Vec::new(),
            reported_unchecked: false,
        }
    }

    /// Visits the deferred nodes (in id order), then goes on from the cursor. The keys still waited on; none when the
    /// body is done.
    pub fn resume(c: &mut Checker<'_>) -> SmallVec<[Key; 4]> {
        let mut keys = SmallVec::new();
        let deferred = std::mem::take(&mut c.walk.deferred);
        for n in deferred {
            c.one(n, &mut keys);
        }
        while c.walk.cursor <= c.walk.end {
            let n = NodeId::new(c.walk.cursor as i32);
            c.walk.cursor += 1;
            if c.side.state(n) == NodeState::Unvisited {
                c.one(n, &mut keys);
            }
        }
        keys
    }

    pub fn is_done(&self) -> bool {
        self.deferred.is_empty() && self.cursor > self.end
    }
}

/// The first node of `n`'s subtree: post-order puts it first.
fn first(tree: &Tree, mut n: NodeId) -> NodeId {
    while let Some(c) = tree.nodes(n).next() {
        n = c;
    }
    n
}

impl<'a> Checker<'a> {
    fn one(&mut self, n: NodeId, keys: &mut SmallVec<[Key; 4]>) {
        match self.visit(n) {
            Visit::Done(t) => self.side.set(n, NodeState::Done, Some(t)),
            Visit::Soft => self.side.set(n, NodeState::Soft, None),
            Visit::Error => self.side.set(n, NodeState::Poison, None),
            Visit::Wait(k) => {
                self.side.set(n, NodeState::Deferred, None);
                self.walk.deferred.push(n);
                if !keys.contains(&k) {
                    keys.push(k);
                }
            }
            Visit::Blocked => {
                self.side.set(n, NodeState::Deferred, None);
                self.walk.deferred.push(n);
            }
        }
    }

    fn visit(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        match t.kind(n) {
            // read by the node that reads them
            K::Name | K::None => {
                self.side.set(n, NodeState::Skipped, None);
                Visit::Done(self.unit())
            }
            K::Int => Visit::Soft,
            K::Bool => match self.default_type("Literal.default.bool") {
                Ok(b) => Visit::Done(b),
                Err(v) => v,
            },
            K::Str => match self.default_type("Literal.default.string") {
                Ok(s) => Visit::Done(s),
                Err(v) => v,
            },
            K::Paren => match self.value(t.child(n, 0)) {
                Ok(Val::Typed(ty)) => Visit::Done(ty),
                Ok(Val::Int(_) | Val::Member(_) | Val::Struct(_)) => Visit::Soft,
                Err(v) => v,
            },
            K::Var => self.var(n),
            K::Call => self.call(n),
            K::Binary => self.operator(n),
            // `-1` is a literal of its own: it takes the type it is given, as `1` does
            K::Prefix if self.negative_literal(n).is_some() => Visit::Soft,
            K::Prefix => self.operator(n),
            K::Return => self.ret(n),
            K::ExprBody => {
                let result = self.result();
                match self.expect(t.child(n, 0), result) {
                    Ok(()) => Visit::Done(self.unit()),
                    Err(v) => v,
                }
            }
            K::Form => self.form(n),
            K::Block | K::List | K::NamedArg | K::FieldInit | K::StructBase => Visit::Done(self.unit()),
            K::ImplicitMember | K::ImplicitStruct => Visit::Soft,
            K::Member => self.member_read(n),
            K::StructLit => self.struct_lit(n),
            K::Assign => self.assign(n),
            kind => self.unchecked(n, kind.name()),
        }
    }

    // MARK: Values

    /// `n` as a value: what a parent reads of a child.
    fn value(&mut self, n: NodeId) -> Result<Val, Visit> {
        match self.tree.kind(n) {
            K::Name => self.name(n),
            K::Int => self.int(n),
            K::Paren => self.value(self.tree.child(n, 0)),
            K::Prefix if self.negative_literal(n).is_some() => {
                Ok(Val::Int(self.negative_literal(n).expect("a literal")))
            }
            K::ImplicitMember => {
                let at = self
                    .tree
                    .tokens(n)
                    .find(|&t| self.tokens.get_kind(t) == crate::syntax::Tok::Identifier);
                match at {
                    Some(at) => Ok(Val::Member(self.tokens.get_identifier(at))),
                    None => Err(Visit::Error),
                }
            }
            K::ImplicitStruct => Ok(Val::Struct(n)),
            _ => match self.side.state(n) {
                NodeState::Done => Ok(Val::Typed(self.side.ty(n).expect("a done node's type"))),
                NodeState::Deferred => Err(Visit::Blocked),
                _ => Err(Visit::Error),
            },
        }
    }

    /// A name read as a value: a local, a parameter, or a module's constant or global.
    fn name(&mut self, n: NodeId) -> Result<Val, Visit> {
        let at = self.tree.token(n).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if let Some(decl) = self.tree.local(id, n) {
            return self.local(n, decl);
        }
        let s = self.s;
        match lookup(&s.sources, &s.entities, self.walk.file, id) {
            Lookup::Found(ids) if ids.len() == 1 => {
                let e = ids[0];
                self.side.resolve(n, Resolution::Entity(e));
                self.entity_value(n, e)
            }
            Lookup::Found(_) => self.problem(n, Problem::NotAValue(self.text(n))),
            Lookup::Ambiguous(_) => {
                let name = self.text(n);
                self.problem(n, Problem::Fold(FoldProblem::AmbiguousName { name }))
            }
            Lookup::Wait(f) => Err(Visit::Wait(self.stages.key(UnitId::File(f), crate::units::FileStage::Declared))),
            Lookup::Missing { suggestion } => {
                let name = self.text(n);
                self.problem(n, Problem::Fold(FoldProblem::UnknownName { name, suggestion }))
            }
        }
    }

    /// A local read: its declaration's type (a parameter's from the header).
    fn local(&mut self, n: NodeId, decl: NodeId) -> Result<Val, Visit> {
        let t = self.tree;
        if matches!(t.kind(decl), K::Param | K::VariadicParam) {
            // a parameter of this function; one of a function inside the body comes with local functions
            let Some(index) = t.nodes(self.params).position(|p| p == decl) else {
                return self.unchecked_val(n, "a parameter of a local function");
            };
            self.side.resolve(n, Resolution::Param(index as u16));
            return match self.header.params.get(index) {
                Some(p) => Ok(Val::Typed(p.ty)),
                None => Err(Visit::Error),
            };
        }
        self.side.resolve(n, Resolution::Local(decl));
        match self.side.state(decl) {
            NodeState::Done => Ok(Val::Typed(self.side.ty(decl).expect("a local's type"))),
            NodeState::Deferred | NodeState::Unvisited => Err(Visit::Blocked),
            _ => Err(Visit::Error),
        }
    }

    /// What a module's entity is as a value: a constant's value, a global's type.
    fn entity_value(&mut self, n: NodeId, e: EntityId) -> Result<Val, Visit> {
        let entity = self.s.entities.get(e);
        match entity.kind {
            EntityKind::Constant | EntityKind::Variable => match self.header(e)? {
                Header::Constant(CtValue::Int(i)) => Ok(Val::Int(*i)),
                Header::Constant(CtValue::Bool(_)) => self.default_type("Literal.default.bool").map(Val::Typed),
                Header::Variable(Some(t)) => Ok(Val::Typed(*t)),
                Header::Variable(None) => self.unchecked_val(n, "a global whose type its value gives"),
                _ => self.problem(n, Problem::NotAValue(self.text(n))),
            },
            _ => self.problem(n, Problem::NotAValue(self.text(n))),
        }
    }

    fn int(&mut self, n: NodeId) -> Result<Val, Visit> {
        let at = self.tree.token(n).expect("a literal's token");
        match self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128() {
            Some(i) => Ok(Val::Int(i)),
            None => self.problem(n, Problem::DoesntFit { value: i128::MAX, ty: "128 bits".into() }),
        }
    }

    /// Reads `n` and gives it the type `expected`: a literal takes it if it fits, a typed value must have it.
    fn expect(&mut self, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        let v = self.value(n)?;
        self.fit(n, v, expected)
    }

    fn fit(&mut self, n: NodeId, v: Val, expected: TypeId) -> Result<(), Visit> {
        let types = &self.s.types;
        match v {
            Val::Typed(t) if t == expected || *types.get(t) == Type::Error || *types.get(expected) == Type::Error => Ok(()),
            Val::Typed(t) => {
                let (expected, found) = (self.ty_name(expected), self.ty_name(t));
                self.problem(n, Problem::Mismatch { expected, found })
            }
            Val::Member(name) => match self.variant_of(expected, name)? {
                Some(Ok(())) => {
                    self.side.set(n, NodeState::Done, Some(expected));
                    Ok(())
                }
                Some(Err(e)) => {
                    let (name, suggestion) = self.no_variant(e, name);
                    let ty = self.ty_name(expected);
                    self.problem(n, Problem::NoVariant { name, ty, suggestion })
                }
                None => {
                    let expected = self.ty_name(expected);
                    let found = format!(".{}", self.s.stores.identifiers().get(name));
                    self.problem(n, Problem::Mismatch { expected, found })
                }
            },
            Val::Struct(lit) => {
                let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(lit).collect();
                self.fields(lit, expected, &inits)?;
                self.side.set(lit, NodeState::Done, Some(expected));
                Ok(())
            }
            Val::Int(i) => {
                match self.literal_fits(i, expected) {
                    Some(true) => {
                        self.side.set(n, NodeState::Done, Some(expected));
                        Ok(())
                    }
                    Some(false) => {
                        let ty = self.ty_name(expected);
                        self.problem(n, Problem::DoesntFit { value: i, ty })
                    }
                    None => {
                        let expected = self.ty_name(expected);
                        self.problem(n, Problem::Mismatch { expected, found: "an integer literal".into() })
                    }
                }
            }
        }
    }

    /// Whether the integer literal `i` fits `ty`: none when `ty` takes no integer literal.
    fn literal_fits(&self, i: i128, ty: TypeId) -> Option<bool> {
        match self.s.types.get(ty) {
            Type::Int { bits, lanes: 1, signed } => {
                let bits = u32::from(*bits);
                let (lo, hi) = if *signed {
                    (-(1i128 << (bits - 1).min(127)), (1i128 << (bits - 1).min(127)) - 1)
                } else {
                    (0, if bits >= 127 { i128::MAX } else { (1i128 << bits) - 1 })
                };
                Some(lo <= i && i <= hi)
            }
            Type::Index { signed } => {
                let bits = self.s.rules.pointer_width.min(127);
                Some(if *signed {
                    -(1i128 << (bits - 1)) <= i && i < 1i128 << (bits - 1)
                } else {
                    0 <= i && i < 1i128 << bits
                })
            }
            Type::Error => Some(true),
            _ => None,
        }
    }

    /// Whether `v` fits `ty`, with nothing recorded: how an overload is tried.
    fn fits(&self, v: Val, ty: TypeId) -> bool {
        match v {
            Val::Typed(t) => t == ty || *self.s.types.get(t) == Type::Error || *self.s.types.get(ty) == Type::Error,
            Val::Int(i) => self.literal_fits(i, ty) == Some(true),
            Val::Member(name) => match self.s.types.get(ty) {
                Type::Nominal { entity, .. } => matches!(
                    self.s.entities.header(*entity),
                    Some(Header::Enum(h)) if h.variants.iter().any(|v| v.name == name && v.payload.is_empty())
                ),
                _ => false,
            },
            Val::Struct(_) => matches!(
                self.s.types.get(ty),
                Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Struct
            ),
        }
    }

    /// A value with no type to take: a literal takes the library's default.
    fn settle(&mut self, n: NodeId, v: Val) -> Result<TypeId, Visit> {
        match v {
            Val::Typed(t) => Ok(t),
            Val::Int(_) => {
                let t = self.default_type("Literal.default.int")?;
                self.fit(n, v, t)?;
                Ok(t)
            }
            Val::Member(name) => {
                let name = format!(".{}", self.s.stores.identifiers().get(name));
                self.problem(n, Problem::NeedsType(name))
            }
            Val::Struct(_) => self.problem(n, Problem::NeedsType(".{ }".into())),
        }
    }

    // MARK: Records and places

    /// The struct or union `t` is: its entity, its fields and its arguments; none when it isn't one.
    fn record_of(&self, t: TypeId) -> Result<Option<(EntityId, &'a RecordHeader, Box<[CtValue]>)>, Visit> {
        let Type::Nominal { entity, args } = self.s.types.get(t) else { return Ok(None) };
        if !matches!(self.s.entities.get(*entity).kind, EntityKind::Struct | EntityKind::Union) {
            return Ok(None);
        }
        match self.header(*entity)? {
            Header::Record(h) => Ok(Some((*entity, h, args.clone()))),
            _ => Ok(None),
        }
    }

    /// Whether the enum `t` has a payload-less variant `name`: none when `t` isn't an enum, the enum when it hasn't.
    fn variant_of(&self, t: TypeId, name: IdentifierId) -> Result<Option<Result<(), EntityId>>, Visit> {
        let Type::Nominal { entity, .. } = self.s.types.get(t) else { return Ok(None) };
        if self.s.entities.get(*entity).kind != EntityKind::Enum {
            return Ok(None);
        }
        let Header::Enum(h) = self.header(*entity)? else { return Ok(None) };
        let has = h.variants.iter().any(|v| v.name == name && v.payload.is_empty());
        Ok(Some(if has { Ok(()) } else { Err(*entity) }))
    }

    /// The name of a variant the enum `e` lacks, and the closest one it has.
    fn no_variant(&self, e: EntityId, name: IdentifierId) -> (String, Option<String>) {
        let ids = self.s.stores.identifiers();
        let names: Vec<String> = match self.s.entities.header(e) {
            Some(Header::Enum(h)) => h.variants.iter().map(|v| ids.get(v.name).to_string()).collect(),
            _ => Vec::new(),
        };
        let text = ids.get(name).to_string();
        let suggestion = suggest(&text, names.iter().map(String::as_str)).map(|n| format!(".{n}"));
        (format!(".{text}"), suggestion)
    }

    /// `ty` with the generic declaration `owner`'s parameters given `args`: a field of `Pair(i32)` is an `i32`.
    fn subst(&self, ty: TypeId, owner: EntityId, args: &[CtValue]) -> TypeId {
        let types = &self.s.types;
        match types.get(ty) {
            Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
                Some(CtValue::Type(t)) => *t,
                _ => ty,
            },
            Type::Nominal { entity, args: inner } if !inner.is_empty() => {
                let inner: Box<[CtValue]> = inner
                    .iter()
                    .map(|a| match a {
                        CtValue::Type(t) => CtValue::Type(self.subst(*t, owner, args)),
                        other => other.clone(),
                    })
                    .collect();
                types.intern(Type::Nominal { entity: *entity, args: inner })
            }
            _ => ty,
        }
    }

    /// The type of the field `name` of a value of type `t`: none when `t` has no such field.
    fn field_type(&self, t: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Visit> {
        let Some((owner, h, args)) = self.record_of(t)? else { return Ok(None) };
        Ok(h.fields.iter().find(|f| f.name == name).map(|f| self.subst(f.ty, owner, &args)))
    }

    /// The field of the struct `t` closest to `name`.
    fn no_field(&self, t: TypeId, name: IdentifierId) -> Option<String> {
        let ids = self.s.stores.identifiers();
        let names: Vec<String> = match self.record_of(t) {
            Ok(Some((_, h, _))) => h.fields.iter().map(|f| ids.get(f.name).to_string()).collect(),
            _ => Vec::new(),
        };
        suggest(ids.get(name), names.iter().map(String::as_str))
    }

    fn no_field_problem(&self, t: TypeId, name: IdentifierId) -> Problem {
        let suggestion = self.no_field(t, name);
        let field = self.s.stores.identifiers().get(name).to_string();
        Problem::NoField { name: field, ty: self.ty_name(t), suggestion }
    }

    fn declared_key(&self, f: FileId) -> Key {
        self.stages.key(UnitId::File(f), FileStage::Declared)
    }

    /// `a.b`: a variant of an enum the base names (`Color.red`), a declaration of a module it names, or a field of
    /// the value it is.
    fn member_read(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        let Some(at) = t.token(field) else { return Visit::Error };
        let name = self.tokens.get_identifier(at);
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match lookup(&s.sources, &s.entities, self.walk.file, base_id) {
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
            Ok(_) => return self.unchecked(n, "a member of a literal"),
            Err(v) => return v,
        };
        if *self.s.types.get(ty) == Type::Error {
            return Visit::Error;
        }
        match self.field_type(ty, name) {
            Ok(Some(f)) => Visit::Done(f),
            Ok(None) => {
                let p = self.no_field_problem(ty, name);
                self.report(field, p)
            }
            Err(v) => v,
        }
    }

    /// `Color.red`: a payload-less variant of the enum `e`.
    fn enum_member(&mut self, e: EntityId, field: NodeId, name: IdentifierId) -> Visit {
        let ty = self.s.types.intern(Type::Nominal { entity: e, args: Box::new([]) });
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
    fn struct_lit(&mut self, n: NodeId) -> Visit {
        let ty_node = self.tree.child(n, 0);
        let mut folder = Folder::new(self.s, self.stages);
        let folded = folder.ty_or_error(&Env::new(self.walk.file), ty_node);
        for p in folder.problems {
            self.walk.problems.push((p.at, Problem::Fold(p.problem)));
        }
        let ty = match folded {
            Ok(ty) => ty,
            Err(Stop::Wait(k)) => return Visit::Wait(k),
            Err(_) => return Visit::Error,
        };
        let inits: SmallVec<[NodeId; 4]> = self.tree.nodes(n).skip(1).collect();
        match self.fields(n, ty, &inits) {
            Ok(()) => Visit::Done(ty),
            Err(v) => v,
        }
    }

    /// A struct value's fields (`FieldInit`s: `x = 1`, or `y` for `y = y`): each one the struct has, of its type, and
    /// every field with no default given, unless a base (`..base`, last) gives the rest: a value of the same type.
    fn fields(&mut self, n: NodeId, ty: TypeId, inits: &[NodeId]) -> Result<(), Visit> {
        if *self.s.types.get(ty) == Type::Error {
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
                Some(f) => failed |= self.fit(value, v, self.subst(f.ty, owner, &args)).is_err(),
                None => {
                    let p = self.no_field_problem(ty, name);
                    self.report(name_node, p);
                    failed = true;
                }
            }
        }
        if let Some((value, v)) = base {
            failed |= self.fit(value, v, ty).is_err();
        }
        for f in h.fields.iter().filter(|_| base.is_none()) {
            if f.default.is_none() && !given.iter().any(|g| g.0 == f.name) {
                let field = self.s.stores.identifiers().get(f.name).to_string();
                let ty = self.ty_name(ty);
                self.report(n, Problem::MissingField { name: field, ty });
                failed = true;
            }
        }
        if failed { Err(Visit::Error) } else { Ok(()) }
    }

    /// What can be written: a local, a global, an `inout` or `out` parameter, or a field of one of them.
    fn place(&mut self, n: NodeId) -> Result<TypeId, Visit> {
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
                        K::Param | K::VariadicParam => {
                            let index = t.nodes(self.params).position(|p| p == decl);
                            match index.and_then(|i| self.header.params.get(i)) {
                                Some(p) if matches!(p.mode, Mode::Inout | Mode::Out) => {
                                    self.side.resolve(n, Resolution::Local(decl));
                                    Ok(p.ty)
                                }
                                _ => self.problem(n, Problem::NotAssignable(self.text(n))),
                            }
                        }
                        _ => self.problem(n, Problem::NotAssignable(self.text(n))),
                    };
                }
                let s = self.s;
                match lookup(&s.sources, &s.entities, self.walk.file, id) {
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
                let base = self.place(t.child(n, 0))?;
                let field = t.child(n, 1);
                let name = self.tokens.get_identifier(t.token(field).expect("a name"));
                match self.field_type(base, name)? {
                    Some(ty) => Ok(ty),
                    None => {
                        let p = self.no_field_problem(base, name);
                        self.problem(field, p)
                    }
                }
            }
            _ => self.problem(n, Problem::NotAssignable("this".into())),
        }
    }

    /// `a = b`: `b` has the type of the place `a`.
    fn assign(&mut self, n: NodeId) -> Visit {
        let (lhs, rhs) = (self.tree.child(n, 0), self.tree.child(n, 1));
        let v = match self.value(rhs) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let ty = match self.place(lhs) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        match self.fit(rhs, v, ty) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    // MARK: Statements

    /// `x := v`, `x: T = v`, `x: T`.
    fn var(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (ty_node, value) = (t.child(n, 2), t.child(n, 3));
        let ty = if t.kind(ty_node) == K::None {
            None
        } else {
            let mut folder = Folder::new(self.s, self.stages);
            let folded = folder.ty_or_error(&Env::new(self.walk.file), ty_node);
            for p in folder.problems {
                self.walk.problems.push((p.at, Problem::Fold(p.problem)));
            }
            match folded {
                Ok(ty) => Some(ty),
                Err(Stop::Wait(k)) => return Visit::Wait(k),
                Err(Stop::Failed | Stop::Generic) => Some(self.s.types.error()),
            }
        };
        if t.kind(value) == K::None {
            return Visit::Done(ty.unwrap_or_else(|| self.s.types.error()));
        }
        let v = match self.value(value) {
            Ok(v) => v,
            Err(v) => return v,
        };
        match ty {
            Some(ty) => match self.fit(value, v, ty) {
                Ok(()) => Visit::Done(ty),
                Err(v) => v,
            },
            None => match self.settle(value, v) {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            },
        }
    }

    /// `return`, `return v`: the value has the function's result type.
    fn ret(&mut self, n: NodeId) -> Visit {
        let value = self.tree.child(n, 0);
        let result = self.result();
        if self.tree.kind(value) == K::None {
            if result == self.unit() {
                return Visit::Done(self.never());
            }
            let expected = self.ty_name(result);
            return match self.problem::<()>(n, Problem::Mismatch { expected, found: "no value".into() }) {
                Ok(()) | Err(_) => Visit::Error,
            };
        }
        match self.expect(value, result) {
            Ok(()) => Visit::Done(self.never()),
            Err(v) => v,
        }
    }

    // MARK: Calls

    /// `f(a, b = 1)`: a function with plain parameters, its arguments by position then by name, then the defaults.
    fn call(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let callee = t.child(n, 0);
        if t.kind(callee) != K::Name {
            return self.unchecked(n, "a call of this callee");
        }
        let at = t.token(callee).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if t.local(id, callee).is_some() {
            return self.unchecked(n, "a call of a local");
        }
        let s = self.s;
        let f = match lookup(&s.sources, &s.entities, self.walk.file, id) {
            Lookup::Found(ids) if ids.len() == 1 => ids[0],
            Lookup::Found(ids) => {
                let candidates: SmallVec<[EntityId; 4]> = ids
                    .into_iter()
                    .filter(|&e| matches!(self.s.entities.get(e).kind, EntityKind::Function(_)))
                    .collect();
                return self.overloaded_call(n, &candidates);
            }
            Lookup::Wait(file) => return Visit::Wait(self.stages.key(UnitId::File(file), crate::units::FileStage::Declared)),
            Lookup::Ambiguous(_) => {
                let name = self.text(callee);
                return self.report(callee, Problem::Fold(FoldProblem::AmbiguousName { name }));
            }
            Lookup::Missing { suggestion } => {
                let name = self.text(callee);
                return self.report(callee, Problem::Fold(FoldProblem::UnknownName { name, suggestion }));
            }
        };
        self.side.resolve(callee, Resolution::Entity(f));
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            let name = self.text(callee);
            return self.report(callee, Problem::NotCallable(name));
        }
        let h = match self.header(f) {
            Ok(Header::Function(h)) => h,
            Ok(_) => return Visit::Error,
            Err(v) => return v,
        };
        // a generic function is solved as an overload set of one
        if h.params.iter().any(|p| p.kind != ParamKind::Run || p.bound.is_some() || p.binder.is_some())
            || h.params.iter().any(|p| matches!(self.s.types.get(p.ty), Type::Dependent { .. }))
        {
            return self.overloaded_call(n, &[f]);
        }
        // every argument's value first: a wait comes before any report, so a resume reports nothing twice
        let mut positional = SmallVec::<[(NodeId, Val); 4]>::new();
        let mut named = SmallVec::<[(crate::syntax::NodeId, NodeId, Val); 2]>::new();
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                let v = t.child(a, 1);
                match self.value(v) {
                    Ok(val) => named.push((t.child(a, 0), v, val)),
                    Err(visit) => return visit,
                }
            } else {
                match self.value(a) {
                    Ok(val) => positional.push((a, val)),
                    Err(visit) => return visit,
                }
            }
        }
        if positional.len() > h.params.len() {
            let what = format!("at most {} argument(s), not {}", h.params.len(), positional.len());
            return self.report(n, Problem::Arguments(what));
        }
        let mut failed = false;
        for (i, p) in h.params.iter().enumerate() {
            let arg = positional.get(i).copied().or_else(|| {
                named
                    .iter()
                    .find(|(name, ..)| self.tokens.get_identifier(t.token(*name).expect("a name")) == p.name)
                    .map(|&(_, v, val)| (v, val))
            });
            match arg {
                Some((node, val)) => failed |= self.fit(node, val, p.ty).is_err(),
                None if p.default.is_some() => {}
                None => {
                    let what = format!("an argument for `{}`", self.s.stores.identifiers().get(p.name));
                    return self.report(n, Problem::Arguments(what));
                }
            }
        }
        for &(name, ..) in &named {
            let id = self.tokens.get_identifier(t.token(name).expect("a name"));
            if !h.params.iter().any(|p| p.name == id) {
                let what = format!("no parameter `{}`", self.s.stores.identifiers().get(id));
                return self.report(name, Problem::Arguments(what));
            }
        }
        if failed {
            return Visit::Error;
        }
        Visit::Done(h.result.unwrap_or_else(|| self.unit()))
    }

    // MARK: Overloads

    /// `a + b`, `-a`: the module's functions of the operator's spelling (`fn.op`) for its operands.
    fn operator(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let at = t.token(n).expect("an operator");
        let op = self.tokens.get_token_text(at).into_owned();
        // `a += b`: `a = a + b`, with `+` resolved for the operands and its result the place's type
        let compound = op.ends_with('=') && !matches!(op.as_str(), "==" | "!=" | "<=" | ">=" | ".==" | ".!=" | ".<=" | ".>=");
        let id = if compound {
            self.s.stores.identifiers().intern(&op[..op.len() - 1])
        } else {
            self.tokens.get_identifier(at)
        };
        let s = self.s;
        let candidates: SmallVec<[EntityId; 4]> = match lookup(&s.sources, &s.entities, self.walk.file, id) {
            Lookup::Found(ids) => ids
                .into_iter()
                .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                .collect(),
            Lookup::Wait(f) => return Visit::Wait(self.stages.key(UnitId::File(f), crate::units::FileStage::Declared)),
            _ => SmallVec::new(),
        };
        let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        if !compound {
            return self.overload(n, &format!("`{op}`"), &candidates, &operands);
        }
        let base_op = format!("`{}`", &op[..op.len() - 1]);
        let result = match self.resolve(n, &base_op, &candidates, &operands) {
            Ok(r) => r,
            Err(v) => return v,
        };
        let place = match self.place(operands[0]) {
            Ok(p) => p,
            Err(v) => return v,
        };
        match self.fit(n, Val::Typed(result), place) {
            Ok(()) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// A call whose callee is several functions, or a generic one: its arguments by position.
    fn overloaded_call(&mut self, n: NodeId, candidates: &[EntityId]) -> Visit {
        let t = self.tree;
        let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
        if args.iter().any(|&a| t.kind(a) == K::NamedArg) {
            return self.unchecked(n, "a named argument to an overloaded or generic call");
        }
        let callee = self.text(t.child(n, 0));
        self.overload(n, &format!("`{callee}`"), candidates, &args)
    }

    /// The one candidate whose parameters `args` fit: its binders bound by the arguments' types (and their bounds
    /// hold), its dependent parameter types and `where` folded with them. A literal takes its parameter's type, or
    /// the default when nothing else binds it (literals default late).
    fn overload(&mut self, n: NodeId, what: &str, candidates: &[EntityId], args: &[NodeId]) -> Visit {
        match self.resolve(n, what, candidates, args) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// `overload`'s work: the result type of the one candidate that fits.
    fn resolve(&mut self, n: NodeId, what: &str, candidates: &[EntityId], args: &[NodeId]) -> Result<TypeId, Visit> {
        // every argument first: a wait comes before any report
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for &a in args {
            vals.push((a, self.value(a)?));
        }
        let mut fits = SmallVec::<[(EntityId, Fit); 2]>::new();
        for &f in candidates {
            if let Some(fit) = self.try_candidate(f, &vals)? {
                fits.push((f, fit));
            }
        }
        match fits.len() {
            1 => {
                let (f, fit) = fits.pop().expect("one");
                self.side.resolve(n, Resolution::Entity(f));
                for (&(node, v), &ty) in vals.iter().zip(&fit.params) {
                    if !matches!(v, Val::Typed(_)) {
                        self.fit(node, v, ty)?;
                    }
                }
                Ok(fit.result)
            }
            0 => {
                let found: Vec<String> = vals
                    .iter()
                    .map(|&(_, v)| match v {
                        Val::Typed(t) => self.ty_name(t),
                        Val::Int(_) => "an integer literal".into(),
                        Val::Member(m) => format!(".{}", self.s.stores.identifiers().get(m)),
                        Val::Struct(_) => "a struct literal".into(),
                    })
                    .collect();
                self.problem(n, Problem::NoOverload { what: what.to_string(), args: found.join(" and ") })
            }
            _ => self.problem(n, Problem::Ambiguous(what.to_string())),
        }
    }

    /// Whether `f` takes `args`, and the types it gives them and its result.
    fn try_candidate(&mut self, f: EntityId, args: &[(NodeId, Val)]) -> Result<Option<Fit>, Visit> {
        let Header::Function(h) = self.header(f)? else {
            return Ok(None);
        };
        if h.params.len() != args.len() || h.params.iter().any(|p| p.kind != ParamKind::Run) {
            return Ok(None);
        }
        let entity = self.s.entities.get(f);
        let mut env = Env::new(entity.file);
        let mut folder = Folder::new(self.s, self.stages);
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, args.len());
        // the typed arguments bind first; a literal binds only what nothing else does, to the default
        for literals in [false, true] {
            for (p, &(_, v)) in h.params.iter().zip(args) {
                let Type::Param { owner, index } = *self.s.types.get(p.ty) else { continue };
                let index = index as usize;
                if owner != f || index >= binders.len() {
                    continue;
                }
                let t = match (v, literals) {
                    (Val::Typed(t), false) => t,
                    (Val::Int(_), true) if binders[index].is_none() => self.default_type("Literal.default.int")?,
                    _ => continue,
                };
                match binders[index] {
                    Some(b) if b != t => return Ok(None),
                    Some(_) => {}
                    None => {
                        if let Some(pred) = p.bound {
                            match folder.apply(&env, entity.node, pred, vec![CtValue::Type(t)]) {
                                Ok(CtValue::Bool(true)) => {}
                                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                                _ => return Ok(None),
                            }
                        }
                        binders[index] = Some(t);
                    }
                }
            }
        }
        // each parameter's type, in order: a dependent one folded with what is bound before it
        let mut params = SmallVec::<[TypeId; 4]>::new();
        for (p, &(_, v)) in h.params.iter().zip(args) {
            let ty = match self.solve(&mut folder, &env, f, p.ty, &binders)? {
                Some(t) => t,
                None => return Ok(None),
            };
            env.bind(p.name, CtValue::Typed(ty));
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(ty));
            }
            if !self.fits(v, ty) {
                return Ok(None);
            }
            params.push(ty);
        }
        if let Some(w) = h.where_ {
            match folder.fold(&env, w) {
                Ok(CtValue::Bool(true)) => {}
                Err(Stop::Wait(k)) => return Err(Visit::Wait(k)),
                _ => return Ok(None),
            }
        }
        let result = match h.result {
            Some(r) => match self.solve(&mut folder, &env, f, r, &binders)? {
                Some(t) => t,
                None => return Ok(None),
            },
            None => self.unit(),
        };
        // what went wrong in the library's own code is reported there
        self.walk.foreign.append(&mut folder.problems);
        Ok(Some(Fit { params, result }))
    }

    /// A signature's type for one call: a binder's value, a dependent type folded, or itself.
    fn solve(&mut self, folder: &mut Folder<'_>, env: &Env, f: EntityId, ty: TypeId, binders: &[Option<TypeId>]) -> Result<Option<TypeId>, Visit> {
        match self.s.types.get(ty).clone() {
            Type::Param { owner, index } if owner == f => Ok(binders.get(index as usize).copied().flatten()),
            Type::Dependent { node, .. } => match folder.ty(env, node) {
                Ok(t) => Ok(Some(t)),
                Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
                Err(_) => Ok(None),
            },
            _ => Ok(Some(ty)),
        }
    }

    /// `-1`: a negative integer literal.
    fn negative_literal(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        let operand = t.nodes(n).next()?;
        if t.kind(operand) != K::Int || self.tokens.get_token_text(t.token(n)?) != "-" {
            return None;
        }
        let at = t.token(operand)?;
        let v = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()?;
        Some(-v)
    }

    // MARK: Forms

    /// A form, by the node its library body builds (`builtin.node.if`): `if`, `else if`, `while`, `for { }`.
    fn form(&mut self, n: NodeId) -> Visit {
        let Some(form) = self.tree.form(n) else { return Visit::Error };
        let builds = match &form.builds {
            crate::syntax::forms::Builds::Node { name, .. } => name.clone(),
            _ => return self.unchecked(n, "this form"),
        };
        let captures: SmallVec<[NodeId; 4]> = self.tree.nodes(n).collect();
        match builds.as_str() {
            // (condition, ...): the condition is a boolean
            "if" | "elseIf" | "while" => {
                let bool_ty = match self.default_type("Literal.default.bool") {
                    Ok(b) => b,
                    Err(v) => return v,
                };
                match self.expect(captures[0], bool_ty) {
                    Ok(()) => Visit::Done(self.unit()),
                    Err(v) => v,
                }
            }
            "loop" => Visit::Done(self.unit()),
            other => self.unchecked(n, &format!("`{other}`")),
        }
    }

    // MARK: Units and types

    fn header(&self, e: EntityId) -> Result<&'a Header, Visit> {
        let key = self.stages.key(UnitId::Entity(e), EntityStage::Header);
        if self.stages.reached(key) {
            let s: &'a Session = self.s;
            return s.entities.header(e).ok_or(Visit::Error);
        }
        if self.stages.failed(key) {
            return Err(Visit::Error);
        }
        Err(Visit::Wait(key))
    }

    /// The type the library binds to `path` (`Literal.default.int`): a type alias with that `@compiler` binding.
    fn default_type(&mut self, path: &'static str) -> Result<TypeId, Visit> {
        let Some(&e) = self.s.bindings.get(path) else {
            let at = self.tokens_at(NodeId::new(self.walk.cursor.saturating_sub(1) as i32));
            self.walk.problems.push((at, Problem::NoDefault(path)));
            return Err(Visit::Error);
        };
        match self.header(e)? {
            Header::Constant(CtValue::Type(t)) => Ok(*t),
            _ => Err(Visit::Error),
        }
    }

    fn result(&self) -> TypeId {
        self.header.result.unwrap_or_else(|| self.unit())
    }

    fn unit(&self) -> TypeId {
        self.s.types.intern(Type::Unit)
    }

    fn never(&self) -> TypeId {
        self.s.types.intern(Type::Never)
    }

    fn ty_name(&self, t: TypeId) -> String {
        crate::types::display::name(self.s, t)
    }

    fn text(&self, n: NodeId) -> String {
        self.tree
            .token(n)
            .map(|t| self.tokens.get_token_text(t).into_owned())
            .unwrap_or_default()
    }

    fn tokens_at(&self, n: NodeId) -> TokenIndex {
        self.tree.span(n).start_index()
    }

    // MARK: Problems

    fn problem<T>(&mut self, n: NodeId, p: Problem) -> Result<T, Visit> {
        let at = self.tokens_at(n);
        self.walk.problems.push((at, p));
        Err(Visit::Error)
    }

    fn report(&mut self, n: NodeId, p: Problem) -> Visit {
        match self.problem::<()>(n, p) {
            Ok(()) | Err(_) => Visit::Error,
        }
    }

    /// What isn't checked yet: reported once per body, the rest of it poisoned quietly.
    fn unchecked(&mut self, n: NodeId, what: &str) -> Visit {
        if !self.walk.reported_unchecked {
            self.walk.reported_unchecked = true;
            return self.report(n, Problem::NotCheckedYet(what.to_string()));
        }
        Visit::Error
    }

    fn unchecked_val<T>(&mut self, n: NodeId, what: &str) -> Result<T, Visit> {
        Err(self.unchecked(n, what))
    }
}
