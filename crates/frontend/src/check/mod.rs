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
    /// `.circle(r)`: a variant with its payload, of the enum it is given (the `Call` node).
    Variant(NodeId),
    /// `{ |a, b| ... }` with a parameter of no written type: the function type it is given types them (the `Closure`).
    Closure(NodeId),
}

/// What an overload makes of a call: its parameters' types and its result.
pub struct Fit {
    params: SmallVec<[TypeId; 4]>,
    result: TypeId,
}

/// What the checker reports, by node; emitted in source order once the body is done.
#[derive(Debug)]
pub enum Problem {
    ClosureNeedsTypes,
    /// A problem with syntax help: how to write it right.
    Help(Box<Problem>, String),
    /// A problem with a fix-it that writes the change in.
    Fixed(Box<Problem>, dark_lang_diagnostics::basic::Fix),
    /// A problem with a note at another place (where what it is about is declared).
    Note(Box<Problem>, TokenIndex, String),
    NotExhaustive(String),
    PatternMismatch(String),
    PayloadCount { variant: String, expected: usize, found: usize },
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

impl Problem {
    fn help(self, help: impl Into<String>) -> Problem {
        Problem::Help(Box::new(self), help.into())
    }

    fn fixed(self, fix: dark_lang_diagnostics::basic::Fix) -> Problem {
        Problem::Fixed(Box::new(self), fix)
    }

    fn note(self, at: TokenIndex, note: impl Into<String>) -> Problem {
        Problem::Note(Box::new(self), at, note.into())
    }
}

/// The walk of one body: where the cursor is, what waits, what was found.
pub struct Walk {
    pub file: FileId,
    /// The body's first node.
    start: usize,
    cursor: usize,
    end: usize,
    deferred: Vec<NodeId>,
    pub problems: Vec<(TokenIndex, Problem)>,
    /// What the folder found in other files' code (a library's signature): reported where it is.
    pub foreign: Vec<crate::comptime::fold::Located>,
    /// Something not checked yet was reported: the rest of its kind in this body is poisoned quietly.
    reported_unchecked: bool,
    /// Each `match` arm's pattern root, and the scrutinee it matches.
    subjects: Vec<(NodeId, NodeId)>,
    /// The closures whose reader gave them a function type: the closure, and the result its body must have.
    finished: Vec<(NodeId, TypeId)>,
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
    /// In an extension's member: the type it extends (`Self`).
    pub self_type: Option<TypeId>,
    pub walk: &'a mut Walk,
}

impl Walk {
    /// The walk of `body` (a `Block` or an `ExprBody`): its subtree's ids, from its first descendant to itself. A
    /// type written in it (a local's `x: T`, a struct literal's `P { }`) is not a value: its nodes are skipped (the node
    /// that writes it folds it).
    pub fn new(file: FileId, tree: &Tree, side: &mut Side, body: NodeId) -> Self {
        let start = first(tree, body);
        let mut subjects = Vec::new();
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
            // a closure's parameter: its written type is folded, its binding typed by it or by the closure's reader
            if tree.kind(n) == K::ClosureParam {
                let (pat, ty) = (tree.child(n, 0), tree.child(n, 1));
                for j in first(tree, pat).index()..=pat.index() {
                    side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                }
                if tree.kind(ty) != K::None {
                    for j in first(tree, ty).index()..=ty.index() {
                        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                    }
                }
            }
            if tree.kind(n) == K::Closure {
                let result = tree.child(n, 1);
                if tree.kind(result) != K::None {
                    for j in first(tree, result).index()..=result.index() {
                        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                    }
                }
            }
            // a call's member callee (`Shape.circle(r)`, `a.f(x)`) is read by the call, not as a value (its base is one)
            if tree.kind(n) == K::Call {
                let callee = tree.child(n, 0);
                if tree.kind(callee) == K::Member {
                    side.set(callee, NodeState::Skipped, None);
                }
            }
            // a `match` arm's pattern is checked whole at its root, against the scrutinee: its other nodes wait for it
            if builds(tree, n).as_deref() == Some("match") {
                let mut captures = tree.nodes(n);
                let (Some(subject), Some(arms)) = (captures.next(), captures.next()) else { continue };
                for arm in tree.nodes(arms) {
                    let Some(root) = tree.nodes(arm).next() else { continue };
                    subjects.push((root, subject));
                    for j in first(tree, root).index()..root.index() {
                        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                    }
                }
            }
        }
        Walk {
            file,
            start: start.index(),
            cursor: start.index(),
            end: body.index(),
            deferred: Vec::new(),
            problems: Vec::new(),
            foreign: Vec::new(),
            reported_unchecked: false,
            subjects,
            finished: Vec::new(),
        }
    }

    /// Visits the deferred nodes (in id order), then goes on from the cursor. The keys still waited on; none when the
    /// body is done.
    pub fn resume(c: &mut Checker<'_>) -> SmallVec<[Key; 4]> {
        loop {
            let mut keys = SmallVec::new();
            let before = c.walk.deferred.len();
            let deferred = std::mem::take(&mut c.walk.deferred);
            for n in deferred {
                c.one(n, &mut keys);
            }
            let mut progressed = c.walk.deferred.len() < before;
            while c.walk.cursor <= c.walk.end {
                let n = NodeId::new(c.walk.cursor as i32);
                c.walk.cursor += 1;
                progressed = true;
                if c.side.state(n) == NodeState::Unvisited {
                    c.one(n, &mut keys);
                }
            }
            // a node waits on another of this body (a closure's body on the type its reader gives its parameters):
            // what moved may let it go on now
            if c.walk.deferred.is_empty() || (!progressed && !keys.is_empty()) {
                return keys;
            }
            if !progressed && !c.unstick() {
                return keys;
            }
        }
    }

    pub fn is_done(&self) -> bool {
        self.deferred.is_empty() && self.cursor > self.end
    }
}

/// What a form node's library body builds (`builtin.node.match`), if it is a form that names one.
fn builds(tree: &Tree, n: NodeId) -> Option<String> {
    match &tree.form(n)?.builds {
        crate::syntax::forms::Builds::Node { name, .. } => Some(name.clone()),
        _ => None,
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
        if let Some(&(_, subject)) = self.walk.subjects.iter().find(|(root, _)| *root == n) {
            return self.pattern_root(n, subject);
        }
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
                Ok(Val::Int(_) | Val::Member(_) | Val::Struct(_) | Val::Variant(_) | Val::Closure(_)) => Visit::Soft,
                Err(v) => v,
            },
            K::Var => self.var(n),
            // a call of `.circle(r)`: the enum it is given decides it
            K::Call if t.kind(t.child(n, 0)) == K::ImplicitMember => Visit::Soft,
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
            K::Block | K::List | K::NamedArg | K::FieldInit | K::StructBase | K::Discard => Visit::Done(self.unit()),
            K::ImplicitMember | K::ImplicitStruct => Visit::Soft,
            K::Member => self.member_read(n),
            K::ClosureParam => self.closure_param(n),
            K::Closure => self.closure(n),
            K::ClosureParams => Visit::Done(self.unit()),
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
            K::Closure if self.side.state(n) == NodeState::Soft => Ok(Val::Closure(n)),
            K::Call if self.tree.kind(self.tree.child(n, 0)) == K::ImplicitMember => Ok(Val::Variant(n)),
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
            // a pattern's binding: its pattern is checked at its root, which may still wait
            NodeState::Skipped if t.kind(decl) == K::PatBind => Err(Visit::Blocked),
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
            // a function where a function is expected: its type
            EntityKind::Function(_) => match self.fn_value_type(e)? {
                Some(t) => Ok(Val::Typed(t)),
                None => self.unchecked_val(n, "a generic function as a value"),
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
            Val::Closure(c) => self.finish_closure(n, c, expected),
            Val::Variant(call) => {
                let callee = self.tree.child(call, 0);
                let Some(name) = self.implicit_name(callee) else { return Err(Visit::Error) };
                self.payload_call(call, expected, callee, name)?;
                self.side.set(call, NodeState::Done, Some(expected));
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
                        let p = Problem::DoesntFit { value: i, ty };
                        let p = match self.range_help(expected) {
                            Some(h) => p.help(h),
                            None => p,
                        };
                        self.problem(n, p)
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
            Val::Closure(c) => match self.s.types.get(ty) {
                Type::Fn { params, .. } => params.len() == self.tree.nodes(self.tree.child(c, 0)).count(),
                _ => false,
            },
            Val::Variant(call) => {
                let Some(name) = self.implicit_name(self.tree.child(call, 0)) else { return false };
                let args = self.tree.nodes(call).count() - 1;
                match self.s.types.get(ty) {
                    Type::Nominal { entity, .. } => matches!(
                        self.s.entities.header(*entity),
                        Some(Header::Enum(h)) if h.variants.iter().any(|v| v.name == name && v.payload.len() == args)
                    ),
                    _ => false,
                }
            }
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
            Val::Variant(call) => {
                let name = self.text(self.tree.child(call, 0));
                self.problem(n, Problem::NeedsType(format!(".{name}(...)")))
            }
            Val::Closure(c) => {
                self.poison_closure(c);
                let help = "write their types: `{ |x: i32| x + 1 }`, or pass it where a function type is expected";
                self.problem(n, Problem::ClosureNeedsTypes.help(help))
            }
        }
    }

    // MARK: Closures and function values

    /// A closure's parameter: typed by its written type, or (when it has none) by the closure's reader.
    fn closure_param(&mut self, n: NodeId) -> Visit {
        let (pat, ty_node) = (self.tree.child(n, 0), self.tree.child(n, 1));
        if self.tree.kind(ty_node) == K::None {
            return Visit::Soft;
        }
        let ty = match self.fold_type(ty_node) {
            Ok(t) => t,
            Err(v) => return v,
        };
        self.bind_pattern(pat, ty);
        Visit::Done(ty)
    }

    /// A closure's parameter's pattern gets its type: its binding (or `_`) is done.
    fn bind_pattern(&mut self, pat: NodeId, ty: TypeId) {
        for i in first(self.tree, pat).index()..=pat.index() {
            self.side.set(NodeId::new(i as i32), NodeState::Done, Some(ty));
        }
    }

    /// `{ |a: A| -> R body }`: a function of its parameters' types giving its body's value (its result's type when
    /// written). A parameter with no type makes it soft: its reader's function type gives them, and the body is
    /// checked once they have them.
    fn closure(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (params, result_node, body) = (t.child(n, 0), t.child(n, 1), t.child(n, 2));
        let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        for p in t.nodes(params) {
            match self.side.state(p) {
                NodeState::Done => tys.push(self.side.ty(p).expect("a parameter's type")),
                NodeState::Soft if given.is_none() => return Visit::Soft,
                NodeState::Soft | NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                _ => return Visit::Error,
            }
        }
        let written = if t.kind(result_node) == K::None {
            None
        } else {
            match self.fold_type(result_node) {
                Ok(r) => Some(r),
                Err(v) => return v,
            }
        };
        let value = match self.branch_value(body) {
            Ok(v) => v,
            Err(v) => return v,
        };
        // the result: written, or what its reader gives, or its body's value
        let result = match (written.or(given), value) {
            (Some(r), Some(v)) => match self.fit(body, v, r) {
                Ok(()) => r,
                Err(v) => return v,
            },
            (Some(r), None) => {
                if r != self.unit() {
                    let expected = self.ty_name(r);
                    return self.report(body, Problem::Mismatch { expected, found: "no value".into() });
                }
                r
            }
            (None, Some(v)) => match self.settle(body, v) {
                Ok(r) => r,
                Err(v) => return v,
            },
            (None, None) => self.unit(),
        };
        Visit::Done(self.s.types.intern(Type::Fn { params: tys.into_iter().collect(), result }))
    }

    /// A soft closure given the function type `expected`: its parameters take their types, and it is checked again
    /// (its body, then itself) once they have them.
    fn finish_closure(&mut self, at: NodeId, c: NodeId, expected: TypeId) -> Result<(), Visit> {
        let Type::Fn { params, result } = self.s.types.get(expected).clone() else {
            self.poison_closure(c);
            let expected = self.ty_name(expected);
            return self.problem(at, Problem::Mismatch { expected, found: "a closure".into() });
        };
        let mine: SmallVec<[NodeId; 4]> = self.tree.nodes(self.tree.child(c, 0)).collect();
        if mine.len() != params.len() {
            self.poison_closure(c);
            let expected = self.ty_name(expected);
            let found = format!("a closure of {} parameter(s)", mine.len());
            return self.problem(at, Problem::Mismatch { expected, found });
        }
        for (&p, &ty) in mine.iter().zip(params.iter()) {
            match self.side.state(p) {
                NodeState::Done if self.side.ty(p) != Some(ty) => {
                    let (expected, found) = (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                    return self.problem(p, Problem::Mismatch { expected, found });
                }
                NodeState::Done => {}
                _ => {
                    self.bind_pattern(self.tree.child(p, 0), ty);
                    self.side.set(p, NodeState::Done, Some(ty));
                }
            }
        }
        self.walk.finished.push((c, result));
        // checked again once its body has run with its parameters' types
        self.side.set(c, NodeState::Deferred, None);
        self.walk.deferred.push(c);
        Ok(())
    }

    /// A closure that will get no types: its parameters' bindings are poisoned, so its body stops waiting on them.
    fn poison_closure(&mut self, c: NodeId) {
        for p in self.tree.nodes(self.tree.child(c, 0)) {
            let pat = self.tree.child(p, 0);
            for i in first(self.tree, pat).index()..=pat.index() {
                if self.side.state(NodeId::new(i as i32)) != NodeState::Done {
                    self.side.set(NodeId::new(i as i32), NodeState::Poison, None);
                }
            }
            if self.side.state(p) != NodeState::Done {
                self.side.set(p, NodeState::Poison, None);
            }
        }
    }

    /// The body waits on itself with nothing left to come: what can't get a type is reported (a closure nothing
    /// gives a function type), so what waits on it goes on. False when there is nothing to do.
    fn unstick(&mut self) -> bool {
        let soft: Vec<NodeId> = (self.walk.start..=self.walk.end)
            .map(|i| NodeId::new(i as i32))
            .filter(|&n| self.tree.kind(n) == K::Closure && self.side.state(n) == NodeState::Soft)
            .collect();
        if soft.is_empty() {
            // nothing of this body can move: what waits is poisoned quietly (its cause was reported)
            for n in std::mem::take(&mut self.walk.deferred) {
                self.side.set(n, NodeState::Poison, None);
            }
            return true;
        }
        for c in soft {
            self.poison_closure(c);
            self.side.set(c, NodeState::Poison, None);
            let help = "write their types: `{ |x: i32| x + 1 }`, or pass it where a function type is expected";
            let at = self.tokens_at(c);
            self.walk.problems.push((at, Problem::ClosureNeedsTypes.help(help)));
        }
        true
    }

    /// A type written in this body, folded.
    fn fold_type(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        let mut folder = Folder::new(self.s, self.stages);
        let folded = folder.ty_or_error(&self.env(), n);
        for p in folder.problems {
            self.walk.problems.push((p.at, Problem::Fold(p.problem)));
        }
        match folded {
            Ok(t) => Ok(t),
            Err(Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Err(Visit::Error),
        }
    }

    /// Where this body's types are folded: its file, and `Self` in an extension's member.
    fn env(&self) -> Env {
        let mut env = Env::new(self.walk.file);
        if let Some(target) = self.self_type {
            env.bind(self.s.stores.identifiers().intern("Self"), CtValue::Type(target));
        }
        env
    }

    /// A function's type as a value: its parameters' and its result's (a generic one has none).
    fn fn_value_type(&self, f: EntityId) -> Result<Option<TypeId>, Visit> {
        let Header::Function(h) = self.header(f)? else { return Ok(None) };
        let generic = h.params.iter().any(|p| {
            p.kind != ParamKind::Run
                || p.bound.is_some()
                || p.binder.is_some()
                || matches!(self.s.types.get(p.ty), Type::Dependent { .. } | Type::Param { .. })
        });
        if generic {
            return Ok(None);
        }
        let params: Box<[TypeId]> = h.params.iter().map(|p| p.ty).collect();
        let result = h.result.unwrap_or_else(|| self.unit());
        Ok(Some(self.s.types.intern(Type::Fn { params, result })))
    }

    /// A call of a value of function type (a local, a parameter, a call's result): its arguments by position.
    fn value_call(&mut self, n: NodeId, callee: NodeId) -> Visit {
        let ty = match self.value(callee) {
            Ok(Val::Typed(t)) => t,
            Ok(_) => return self.unchecked(n, "a call of a literal"),
            Err(v) => return v,
        };
        let Type::Fn { params, result } = self.s.types.get(ty).clone() else {
            if *self.s.types.get(ty) == Type::Error {
                return Visit::Error;
            }
            let found = self.ty_name(ty);
            return self.report(callee, Problem::NotCallable(found));
        };
        let t = self.tree;
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                return self.unchecked(n, "a named argument to a function value");
            }
            match self.value(a) {
                Ok(v) => vals.push((a, v)),
                Err(v) => return v,
            }
        }
        if vals.len() != params.len() {
            let what = format!("{} argument(s), not {}", params.len(), vals.len());
            let help = format!("it is `{}`", self.ty_name(ty));
            return self.report(n, Problem::Arguments(what).help(help));
        }
        let mut failed = false;
        for (&(a, v), &p) in vals.iter().zip(params.iter()) {
            failed |= self.fit(a, v, p).is_err();
        }
        if failed { Visit::Error } else { Visit::Done(result) }
    }

    /// `.name` as written: its name.
    fn implicit_name(&self, n: NodeId) -> Option<IdentifierId> {
        let at = self
            .tree
            .tokens(n)
            .find(|&t| self.tokens.get_kind(t) == crate::syntax::Tok::Identifier)?;
        Some(self.tokens.get_identifier(at))
    }

    /// `Shape.circle(r)`, `.circle(r)` given a `Shape`: the variant `name` of the enum `ty` with a payload, the call's
    /// arguments fitting it (a generic enum's with its arguments given: `Opt(i32)`).
    fn payload_call(&mut self, call: NodeId, ty: TypeId, name_node: NodeId, name: IdentifierId) -> Result<(), Visit> {
        let Type::Nominal { entity, args } = self.s.types.get(ty).clone() else {
            let expected = self.ty_name(ty);
            let found = format!(".{}(...)", self.s.stores.identifiers().get(name));
            return self.problem(call, Problem::Mismatch { expected, found });
        };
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
            let shape = self.variant_shape(v, entity, &args);
            let p = Problem::PayloadCount { variant, expected: v.payload.len(), found: given.len() };
            return self.problem(call, p.help(format!("it is `{shape}`")));
        }
        let mut failed = false;
        for ((&a, &val), &p) in given.iter().zip(&vals).zip(&v.payload) {
            failed |= self.fit(a, val, self.subst(p, entity, &args)).is_err();
        }
        if failed { Err(Visit::Error) } else { Ok(()) }
    }

    /// The declaration of `f` as written, up to its body: `add :: fn(a: i32, b: i32) -> i32`.
    fn signature(&self, f: EntityId) -> String {
        let entity = self.s.entities.get(f);
        let tree = self.s.sources.tree(entity.file);
        let tokens = self.s.sources.lexed(entity.file);
        let func = tree.child(entity.node, 3);
        if tree.kind(func) != K::Fn {
            return String::new();
        }
        let result = tree.child(func, 2);
        let last = if tree.kind(result) == K::None { tree.child(func, 1) } else { result };
        let first = tree.span(tree.child(entity.node, 1)).start_index();
        let end = tree.span(last).end_index();
        crate::report::source_text(tokens, first, end)
    }

    /// The help a call with the wrong arguments gets: the callee as it is declared.
    fn signature_help(&self, f: EntityId) -> String {
        format!("it is declared `{}`", self.signature(f))
    }

    /// The values an integer type holds, for a literal that doesn't fit it.
    fn range_help(&self, ty: TypeId) -> Option<String> {
        let (lo, hi) = match self.s.types.get(ty) {
            Type::Int { bits, lanes: 1, signed } => {
                let bits = u32::from(*bits).min(127);
                if *signed {
                    (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                } else {
                    (0, (1i128 << bits) - 1)
                }
            }
            _ => return None,
        };
        Some(format!("`{}` holds {lo} to {hi}", self.ty_name(ty)))
    }

    /// A variant as it is written with its payload: `.circle(i32)`.
    fn variant_shape(&self, v: &crate::types::header::Variant, owner: EntityId, args: &[CtValue]) -> String {
        let payload: Vec<String> = v.payload.iter().map(|&p| self.ty_name(self.subst(p, owner, args))).collect();
        let name = self.s.stores.identifiers().get(v.name);
        if payload.is_empty() { format!(".{name}") } else { format!(".{name}({})", payload.join(", ")) }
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
        if let Some(f) = h.fields.iter().find(|f| f.name == name) {
            return Ok(Some(self.subst(f.ty, owner, &args)));
        }
        // a `using` field's names are this struct's too (Jai's `using`): the field stays nested
        for f in h.fields.iter().filter(|f| f.using) {
            if let Some(ty) = self.field_type(self.subst(f.ty, owner, &args), name)? {
                return Ok(Some(ty));
            }
        }
        Ok(None)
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
                let help = format!("a field with no default is given a value: `{field} = …`, or the literal ends with `..base` to take the rest from a value");
                self.report(n, Problem::MissingField { name: field, ty }.help(help));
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
            match self.fold_type(ty_node) {
                Ok(ty) => Some(ty),
                Err(Visit::Error) => Some(self.s.types.error()),
                Err(v) => return v,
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
        if t.kind(callee) == K::Member {
            return self.member_call(n, callee);
        }
        if t.kind(callee) != K::Name {
            return self.value_call(n, callee);
        }
        let at = t.token(callee).expect("a name's token");
        let id = self.tokens.get_identifier(at);
        if t.local(id, callee).is_some() {
            return self.value_call(n, callee);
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
            return self.report(n, Problem::Arguments(what).help(self.signature_help(f)));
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
                    return self.report(n, Problem::Arguments(what).help(self.signature_help(f)));
                }
            }
        }
        for &(name, ..) in &named {
            let id = self.tokens.get_identifier(t.token(name).expect("a name"));
            if !h.params.iter().any(|p| p.name == id) {
                let what = format!("no parameter `{}`", self.s.stores.identifiers().get(id));
                let names: Vec<&str> = h.params.iter().map(|p| self.s.stores.identifiers().get(p.name)).collect();
                let wrong = self.s.stores.identifiers().get(id).to_string();
                let p = Problem::Arguments(what).help(self.signature_help(f));
                let p = match suggest(&wrong, names.into_iter()) {
                    Some(n) => {
                        let at = t.token(name).expect("a name");
                        p.fixed(crate::report::replace(self.tokens, at, &n, format!("did you mean `{n}`?")))
                    }
                    None => p,
                };
                return self.report(name, p);
            }
        }
        if failed {
            return Visit::Error;
        }
        Visit::Done(h.result.unwrap_or_else(|| self.unit()))
    }

    /// `Shape.circle(r)`: a variant with its payload. `a.f(x)`: a method call, the module's `f` with `a` first.
    fn member_call(&mut self, n: NodeId, callee: NodeId) -> Visit {
        let t = self.tree;
        let (base, field) = (t.child(callee, 0), t.child(callee, 1));
        let Some(at) = t.token(field) else { return Visit::Error };
        let name = self.tokens.get_identifier(at);
        if t.kind(base) == K::Name {
            let base_id = self.tokens.get_identifier(t.token(base).expect("a name"));
            if t.local(base_id, base).is_none() {
                let s = self.s;
                match lookup(&s.sources, &s.entities, self.walk.file, base_id) {
                    Lookup::Found(ids)
                        if ids.len() == 1
                            && matches!(s.entities.get(ids[0]).kind, EntityKind::Enum | EntityKind::Struct | EntityKind::Union) =>
                    {
                        let e = ids[0];
                        let ty = s.types.intern(Type::Nominal { entity: e, args: Box::new([]) });
                        // a static member: `Point.origin()`
                        let statics = match self.methods(ty, name) {
                            Ok(m) => m,
                            Err(v) => return v,
                        };
                        if !statics.is_empty() {
                            let args: SmallVec<[NodeId; 4]> = t.nodes(n).skip(1).collect();
                            let what = format!("`{}.{}`", self.text(base), s.stores.identifiers().get(name));
                            return self.overload(n, &what, &statics, &args);
                        }
                        if s.entities.get(e).kind != EntityKind::Enum {
                            let p = self.no_field_problem(ty, name);
                            return self.report(field, p);
                        }
                        if matches!(self.header(e), Ok(Header::Enum(h)) if !h.params.is_empty()) {
                            return self.unchecked(n, "a variant of a generic enum named without its arguments");
                        }
                        return match self.payload_call(n, ty, field, name) {
                            Ok(()) => Visit::Done(ty),
                            Err(v) => v,
                        };
                    }
                    Lookup::Found(ids) if ids.len() == 1 => match s.entities.get(ids[0]).kind {
                        EntityKind::Import(Import::Module(_)) | EntityKind::Trait => {
                            return self.unchecked(n, "a call of a module's or a trait's member");
                        }
                        _ => {}
                    },
                    Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                    _ => {}
                }
            }
        }
        // a method: its type's extensions' members of that name, else the functions of that name in scope; the receiver
        // first
        let s = self.s;
        let receiver = match self.value(base) {
            Ok(Val::Typed(t)) => Some(t),
            Ok(_) => None,
            Err(v) => return v,
        };
        let methods = match receiver.map(|t| self.methods(t, name)) {
            Some(Ok(m)) => m,
            Some(Err(v)) => return v,
            None => SmallVec::new(),
        };
        let candidates: SmallVec<[EntityId; 4]> = if !methods.is_empty() {
            methods
        } else {
            match lookup(&s.sources, &s.entities, self.walk.file, name) {
            Lookup::Found(ids) => ids
                .into_iter()
                .filter(|&e| matches!(s.entities.get(e).kind, EntityKind::Function(_)))
                .collect(),
                Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
                _ => SmallVec::new(),
            }
        };
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        args.push(base);
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                return self.unchecked(n, "a named argument to a method call");
            }
            args.push(a);
        }
        let what = format!("`.{}`", s.stores.identifiers().get(name));
        self.overload(n, &what, &candidates, &args)
    }

    /// The members named `name` of the extensions of `ty` this module sees: its own, its globs', and the type's own
    /// module's (an extension's members are visible where its module is, frontend-syntax.md section 20).
    fn methods(&self, ty: TypeId, name: IdentifierId) -> Result<SmallVec<[EntityId; 4]>, Visit> {
        let s = self.s;
        let mut files: SmallVec<[FileId; 4]> = SmallVec::new();
        files.push(self.walk.file);
        if let Some(scope) = s.sources.get(self.walk.file).scope.get() {
            files.extend(scope.globs().iter().copied());
        }
        if let Type::Nominal { entity, .. } = s.types.get(ty) {
            files.push(s.entities.get(*entity).file);
        }
        let mut found = SmallVec::new();
        let mut seen: SmallVec<[FileId; 4]> = SmallVec::new();
        for f in files {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Some(scope) = s.sources.get(f).scope.get() else {
                return Err(Visit::Wait(self.declared_key(f)));
            };
            for (ext, members) in scope.extensions() {
                if !members.iter().any(|&(n, _)| n == name) {
                    continue;
                }
                match self.header(*ext)? {
                    Header::Extension(target) if *target == ty => {
                        found.extend(members.iter().filter(|&&(n, _)| n == name).map(|&(_, e)| e));
                    }
                    _ => {}
                }
            }
        }
        Ok(found)
    }

    // MARK: Patterns and match

    /// A `match` arm's pattern, at its root: the scrutinee's type, then the whole pattern against it, top-down, so
    /// its bindings have types before the arm's body reads them.
    fn pattern_root(&mut self, root: NodeId, subject: NodeId) -> Visit {
        let ty = match self.value(subject).and_then(|v| self.settle(subject, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if *self.s.types.get(ty) == Type::Error {
            return Visit::Error;
        }
        match self.pattern(root, ty) {
            Ok(()) => Visit::Done(ty),
            Err(Visit::Error) => {
                // its bindings have no type: what reads them is poisoned too, quietly
                for i in first(self.tree, root).index()..root.index() {
                    let n = NodeId::new(i as i32);
                    if self.tree.kind(n) == K::PatBind {
                        self.side.set(n, NodeState::Poison, None);
                    }
                }
                Visit::Error
            }
            Err(v) => v,
        }
    }

    /// The pattern `p` against a value of type `ty`: `_`, a binding, a literal, a variant with its payload's patterns,
    /// an or-pattern.
    fn pattern(&mut self, p: NodeId, ty: TypeId) -> Result<(), Visit> {
        let t = self.tree;
        match t.kind(p) {
            K::Wildcard => {}
            // a binding: the local the arm's body reads
            K::PatBind => {}
            K::PatValue => {
                let lit = t.child(p, 0);
                let fits = match t.kind(lit) {
                    K::Int => match self.int(lit)? {
                        Val::Int(i) => self.literal_fits(i, ty) == Some(true),
                        _ => false,
                    },
                    K::Prefix => match self.negative_literal(lit) {
                        Some(i) => self.literal_fits(i, ty) == Some(true),
                        None => return Err(self.unchecked(p, "this pattern")),
                    },
                    K::Bool => self.default_type("Literal.default.bool")? == ty,
                    _ => return Err(self.unchecked(p, "this pattern")),
                };
                if !fits {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                }
            }
            K::PatVariant => {
                let path = t.child(p, 0);
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                let Some(name) = name else { return Err(Visit::Error) };
                let Type::Nominal { entity, args } = self.s.types.get(ty).clone() else {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                };
                let Header::Enum(h) = self.header(entity)? else {
                    let ty = self.ty_name(ty);
                    return self.problem(p, Problem::PatternMismatch(ty));
                };
                let Some(v) = h.variants.iter().find(|v| v.name == name) else {
                    let (name, suggestion) = self.no_variant(entity, name);
                    let ty = self.ty_name(ty);
                    return self.problem(path, Problem::NoVariant { name, ty, suggestion });
                };
                let subs: SmallVec<[NodeId; 4]> = t.nodes(p).skip(1).collect();
                if subs.len() != v.payload.len() {
                    let variant = format!(".{}", self.s.stores.identifiers().get(name));
                    let shape = self.variant_shape(v, entity, &args);
                    let problem = Problem::PayloadCount { variant, expected: v.payload.len(), found: subs.len() };
                    return self.problem(p, problem.help(format!("it is `{shape}`: a pattern for each value, `_` for one it ignores")));
                }
                for (&sub, &pt) in subs.iter().zip(&v.payload) {
                    let pt = self.subst(pt, entity, &args);
                    self.pattern(sub, pt)?;
                }
            }
            K::PatOr => {
                for alt in t.nodes(p) {
                    self.pattern(alt, ty)?;
                }
            }
            _ => return Err(self.unchecked(p, "this pattern")),
        }
        self.side.set(p, NodeState::Done, Some(ty));
        Ok(())
    }

    /// What a pattern covers of an enum's variants (by index), when it matches whatever its payload holds: all of them
    /// for `_` or a binding.
    fn covers(&self, p: NodeId, variants: &[crate::types::header::Variant], out: &mut Vec<bool>) {
        let t = self.tree;
        let irrefutable = |n: NodeId| matches!(t.kind(n), K::Wildcard | K::PatBind);
        match t.kind(p) {
            K::Wildcard | K::PatBind => out.iter_mut().for_each(|c| *c = true),
            K::PatVariant => {
                let path = t.child(p, 0);
                let name = match t.kind(path) {
                    K::ImplicitMember => self.implicit_name(path),
                    K::Member => t.token(t.child(path, 1)).map(|at| self.tokens.get_identifier(at)),
                    _ => None,
                };
                if t.nodes(p).skip(1).all(irrefutable)
                    && let Some(i) = variants.iter().position(|v| Some(v.name) == name)
                {
                    out[i] = true;
                }
            }
            K::PatOr => t.nodes(p).for_each(|alt| self.covers(alt, variants, out)),
            _ => {}
        }
    }

    /// `match s { arms }`: every arm's guard a `bool`; the arms' values joined; every value of the scrutinee covered.
    fn match_(&mut self, n: NodeId, subject: NodeId, arms: NodeId) -> Visit {
        let t = self.tree;
        let ty = match self.value(subject).and_then(|v| self.settle(subject, v)) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        let arms: SmallVec<[NodeId; 4]> = t.nodes(arms).collect();
        let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
        for &arm in &arms {
            match self.side.state(arm) {
                NodeState::Deferred => return Visit::Blocked,
                NodeState::Poison => return Visit::Error,
                _ => {}
            }
            let body = t.nodes(arm).nth(2).expect("an arm's body");
            match self.branch_value(body) {
                Ok(v) => values.push((body, v)),
                Err(v) => return v,
            }
        }
        // exhaustive: an enum's variants, a `bool`'s two values, or a catch-all
        let bool_ty = match self.default_type("Literal.default.bool") {
            Ok(b) => b,
            Err(v) => return v,
        };
        let unguarded = |arm: NodeId| t.kind(t.nodes(arm).nth(1).expect("a guard slot")) == K::None;
        let missing: Vec<String> = match self.s.types.get(ty).clone() {
            Type::Nominal { entity, .. } if self.s.entities.get(entity).kind == EntityKind::Enum => {
                let Some(Header::Enum(h)) = self.s.entities.header(entity) else { return Visit::Error };
                let mut covered = vec![false; h.variants.len()];
                for &arm in arms.iter().filter(|&&a| unguarded(a)) {
                    self.covers(t.nodes(arm).next().expect("a pattern"), &h.variants, &mut covered);
                }
                let ids = self.s.stores.identifiers();
                h.variants
                    .iter()
                    .zip(&covered)
                    .filter(|(_, c)| !**c)
                    .map(|(v, _)| {
                        let blanks = vec!["_"; v.payload.len()].join(", ");
                        let name = ids.get(v.name);
                        if v.payload.is_empty() { format!(".{name}") } else { format!(".{name}({blanks})") }
                    })
                    .collect()
            }
            _ => {
                let catch_all = arms.iter().filter(|&&a| unguarded(a)).any(|&a| {
                    matches!(t.kind(t.nodes(a).next().expect("a pattern")), K::Wildcard | K::PatBind)
                });
                let both = ty == bool_ty && {
                    let lits: Vec<bool> = arms
                        .iter()
                        .filter(|&&a| unguarded(a))
                        .filter_map(|&a| {
                            let p = t.nodes(a).next()?;
                            let lit = t.child(p, 0);
                            if t.kind(p) != K::PatValue || t.kind(lit) != K::Bool {
                                return None;
                            }
                            Some(self.tokens.get_kind(t.token(lit)?) == crate::syntax::Tok::TrueLiteral)
                        })
                        .collect();
                    lits.contains(&true) && lits.contains(&false)
                };
                if catch_all || both { Vec::new() } else { vec!["_".to_string()] }
            }
        };
        if !missing.is_empty() {
            let names: Vec<String> = missing.iter().map(|m| format!("`{}`", m.split('(').next().unwrap_or(m))).collect();
            let arms: Vec<String> = missing.iter().map(|m| format!("    {m} => …,")).collect();
            let help = format!("add an arm for each, or `_` for the rest:\n{}", arms.join("\n"));
            return self.report(n, Problem::NotExhaustive(names.join(", ")).help(help));
        }
        match self.join(&values) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// A branch's value: a block's last expression (none when it ends in a statement or a `;`), or the expression.
    fn branch_value(&mut self, n: NodeId) -> Result<Option<Val>, Visit> {
        let t = self.tree;
        if t.kind(n) != K::Block {
            return self.value(n).map(Some);
        }
        let Some(last) = t.nodes(n).last() else { return Ok(None) };
        match t.kind(last) {
            K::Discard | K::Var | K::Const | K::Assign | K::Use | K::UseSyntax | K::Extend => Ok(None),
            _ => self.value(last).map(Some),
        }
    }

    /// The type of branches' values together: a `never` branch (a `return`) is left out; the others are one type,
    /// which a literal takes, or the default when all are literals. Branches that disagree give `()`: whoever reads
    /// the value reports the mismatch, and a statement that doesn't read it is fine.
    fn join(&mut self, values: &[(NodeId, Option<Val>)]) -> Result<TypeId, Visit> {
        let never = self.never();
        let live: SmallVec<[(NodeId, Option<Val>); 4]> = values
            .iter()
            .copied()
            .filter(|(_, v)| !matches!(v, Some(Val::Typed(t)) if *t == never))
            .collect();
        if live.is_empty() {
            return Ok(never);
        }
        if live.iter().any(|(_, v)| v.is_none()) {
            return Ok(self.unit());
        }
        let typed = live.iter().find_map(|(_, v)| match v {
            Some(Val::Typed(t)) => Some(*t),
            _ => None,
        });
        let ty = match typed {
            Some(t) => t,
            None if live.iter().all(|(_, v)| matches!(v, Some(Val::Int(_)))) => self.default_type("Literal.default.int")?,
            None => return Ok(self.unit()),
        };
        if !live.iter().all(|&(_, v)| self.fits(v.expect("a value"), ty)) {
            return Ok(self.unit());
        }
        for &(n, v) in &live {
            let v = v.expect("a value");
            if !matches!(v, Val::Typed(_)) {
                self.fit(n, v, ty)?;
            }
        }
        Ok(ty)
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
                        Val::Variant(_) => "a variant".into(),
                        Val::Closure(_) => "a closure".into(),
                    })
                    .collect();
                let p = Problem::NoOverload { what: what.to_string(), args: found.join(" and ") };
                let shown: Vec<String> = candidates.iter().take(6).map(|&f| format!("    {}", self.signature(f))).collect();
                let p = if shown.is_empty() {
                    p.help(format!("no function {what} is in scope: declare one, or import it with `use`"))
                } else {
                    let more = if candidates.len() > shown.len() { "\n    …" } else { "" };
                    p.help(format!("none of these fits (their parameters, bounds and `where` are tried):\n{}{more}", shown.join("\n")))
                };
                self.problem(n, p)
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
                if let Err(v) = self.expect(captures[0], bool_ty) {
                    return v;
                }
                // `if` with an `else`: its value is its branches' (frontend-syntax.md section 31)
                if builds == "if" && self.tree.kind(captures[3]) != K::None {
                    let mut branches = SmallVec::<[NodeId; 4]>::new();
                    branches.push(captures[1]);
                    for arm in self.tree.nodes(captures[2]) {
                        branches.push(self.tree.nodes(arm).nth(1).expect("an else-if's body"));
                    }
                    branches.push(captures[3]);
                    let mut values = SmallVec::<[(NodeId, Option<Val>); 4]>::new();
                    for b in branches {
                        match self.branch_value(b) {
                            Ok(v) => values.push((b, v)),
                            Err(v) => return v,
                        }
                    }
                    return match self.join(&values) {
                        Ok(t) => Visit::Done(t),
                        Err(v) => v,
                    };
                }
                Visit::Done(self.unit())
            }
            // an arm of a `match`: its guard is a `bool` (its value is the `match`'s to join)
            "arm" => {
                // its pattern first: the `match` reads the arm once its bindings have types
                match self.side.state(captures[0]) {
                    NodeState::Deferred | NodeState::Unvisited | NodeState::Skipped => return Visit::Blocked,
                    NodeState::Poison => return Visit::Error,
                    _ => {}
                }
                let guard = captures[1];
                if self.tree.kind(guard) != K::None {
                    let bool_ty = match self.default_type("Literal.default.bool") {
                        Ok(b) => b,
                        Err(v) => return v,
                    };
                    if let Err(v) = self.expect(guard, bool_ty) {
                        return v;
                    }
                }
                Visit::Done(self.unit())
            }
            "match" => self.match_(n, captures[0], captures[1]),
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
