//! Desugaring (frontend-arch.md section 10): a checked body to its core (`core::Body`), the stage between checking (`Body`)
//! and lowering (`Desugared`). It reads the tree and the checker's side table once; lowering then reads only the core.
//!
//! What it decides that lowering shouldn't: which function a call or an operator is (the checker's resolution, arguments in
//! the parameters' order), what a `for` iterates. A `for` over a range (`a..b`, `a..=b`, or a `Range`/`RangeInclusive`
//! value) is a `Counted` loop with its bounds, which lowering makes `affine.for` or `scf.for`; other iterators go through
//! `next` (not lowered yet: it needs enum payloads). Each loop says whether control leaves it other than by its condition
//! (`exits`): only a loop that doesn't can be a structured one.

pub mod core;

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use self::core::{Arg, Body, CoreId, Kind, Local, LocalId, LoopId, Node};
use crate::check::side::{NodeState, Resolution, Side};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::types::header::{FnHeader, Header, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

/// The core of the function (or computed expression) `e`, whose body is checked. An error says what isn't desugared yet,
/// and where.
pub fn desugar(s: &Session, e: EntityId) -> Result<Body, String> {
    let entity = s.entities.get(e);
    let file = entity.file;
    let tree = s.sources.tree(file);
    let Some(Header::Function(h)) = s.entities.header(e) else {
        return Err("not a function".to_owned());
    };
    let side = s.sides.get(&file).ok_or("no side table")?;
    let comptime = entity.kind == EntityKind::Comptime;
    let mut d = Desugarer {
        s,
        file,
        tree,
        tokens: s.sources.lexed(file),
        side,
        h,
        nodes: Vec::new(),
        locals: Vec::new(),
        local_of: FastMap::default(),
        loops: Vec::new(),
        next_loop: 0,
        label: None,
    };
    let root = if comptime {
        let v = d.expr(entity.node)?;
        d.node(Kind::Return(Some(v)), s.types.unit(), entity.node)
    } else {
        let body = tree.child(tree.child(entity.node, 3), 4);
        match tree.kind(body) {
            K::ExprBody => {
                let v = d.expr(tree.child(body, 0))?;
                d.node(Kind::Return(Some(v)), s.types.unit(), body)
            }
            K::Block => d.block(body)?,
            _ => return Err(d.not_yet(body, "a function with no body")),
        }
    };
    Ok(Body { file, nodes: d.nodes, locals: d.locals, root })
}

/// A loop being desugared: what `break` and `continue` find.
struct Frame {
    id: LoopId,
    label: Option<IdentifierId>,
    exits: bool,
}

struct Desugarer<'a> {
    s: &'a Session,
    file: FileId,
    tree: &'a Tree,
    tokens: &'a Tokens,
    side: &'a Side,
    h: &'a FnHeader,
    nodes: Vec<Node>,
    locals: Vec<Local>,
    /// Each declaration (`Var`, a pattern's `PatBind`) -> its local.
    local_of: FastMap<NodeId, LocalId>,
    loops: Vec<Frame>,
    next_loop: u32,
    /// The label of the loop desugared next (`outer@ for ...`).
    label: Option<IdentifierId>,
}

impl<'a> Desugarer<'a> {
    fn not_yet(&self, n: NodeId, what: &str) -> String {
        let at = self.tree.span(n).start_index();
        format!("{what} isn't lowered yet ({})", crate::lower::place(self.s, self.file, at))
    }

    fn node(&mut self, kind: Kind, ty: TypeId, at: NodeId) -> CoreId {
        self.nodes.push(Node { kind, ty, at });
        CoreId(self.nodes.len() as u32 - 1)
    }

    fn local(&mut self, decl: NodeId, ty: TypeId) -> LocalId {
        self.locals.push(Local { ty, assigned: false, at: decl });
        let id = LocalId(self.locals.len() as u32 - 1);
        self.local_of.insert(decl, id);
        id
    }

    fn unit(&self) -> TypeId {
        self.s.types.unit()
    }

    /// The type of the value `n` is: a name's is its declaration's.
    fn ty(&self, n: NodeId) -> Result<TypeId, String> {
        let t = match self.tree.kind(n) {
            K::Paren => return self.ty(self.tree.child(n, 0)),
            K::Name => match self.side.res(n) {
                Resolution::Local(decl) => self.side.ty(decl),
                Resolution::Param(i) => self.h.params.get(i as usize).map(|p| p.ty),
                _ => self.side.ty(n),
            },
            _ => self.side.ty(n),
        };
        t.ok_or_else(|| self.not_yet(n, "a value with no type"))
    }

    fn ident(&self, n: NodeId) -> Option<IdentifierId> {
        self.tree.token(n).map(|at| self.tokens.get_identifier(at))
    }

    // MARK: Statements

    /// A block: its statements, and its last expression as its value.
    fn block(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let stmts: SmallVec<[NodeId; 8]> = t.nodes(n).collect();
        let mut out = Vec::with_capacity(stmts.len());
        let mut value = None;
        for (i, &st) in stmts.iter().enumerate() {
            let c = self.stmt(st)?;
            let last = i + 1 == stmts.len();
            if last && is_expression(t.kind(st)) && self.ty(st).is_ok_and(|ty| ty != self.unit()) {
                value = Some(c);
            } else {
                out.push(c);
            }
        }
        let ty = value.map_or(self.unit(), |v| self.nodes[v.0 as usize].ty);
        Ok(self.node(Kind::Block { stmts: out.into(), value }, ty, n))
    }

    fn stmt(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        match t.kind(n) {
            K::Var => {
                let value = t.child(n, 3);
                if t.kind(value) == K::None {
                    return Err(self.not_yet(n, "a local with no value"));
                }
                let v = self.expr(value)?;
                let ty = self.side.ty(n).ok_or_else(|| self.not_yet(n, "a local of no type"))?;
                let local = self.local(n, ty);
                Ok(self.node(Kind::Let { local, value: v }, unit, n))
            }
            K::Discard => self.expr(t.child(n, 0)),
            K::Return => {
                let value = t.child(n, 0);
                let v = if t.kind(value) == K::None { None } else { Some(self.expr(value)?) };
                // a `return` leaves every loop it is in
                for f in &mut self.loops {
                    f.exits = true;
                }
                Ok(self.node(Kind::Return(v), unit, n))
            }
            K::Break | K::Continue => {
                let label = t.child(n, 0);
                let label = (t.kind(label) != K::None).then(|| self.ident(label)).flatten();
                if t.kind(n) == K::Break && t.kind(t.child(n, 1)) != K::None {
                    return Err(self.not_yet(n, "a `break` with a value"));
                }
                let at = match label {
                    Some(l) => self.loops.iter().rposition(|f| f.label == Some(l)),
                    None => self.loops.len().checked_sub(1),
                };
                let at = at.ok_or_else(|| self.not_yet(n, "a `break` or `continue` out of a block"))?;
                // it leaves its loop, and every loop inside that one
                for f in &mut self.loops[at..] {
                    f.exits = true;
                }
                let id = self.loops[at].id;
                let kind = if t.kind(n) == K::Break { Kind::Break(id) } else { Kind::Continue(id) };
                Ok(self.node(kind, unit, n))
            }
            K::Labeled => {
                let inner = t.child(n, 1);
                if !matches!(t.builtin_form(inner), Some(BuiltinForm::While | BuiltinForm::For | BuiltinForm::Loop)) {
                    return Err(self.not_yet(n, "a labeled block"));
                }
                self.label = self.ident(t.child(n, 0));
                self.expr(inner)
            }
            K::Assign => {
                let (lhs, rhs) = (t.child(n, 0), t.child(n, 1));
                let local = self.place(lhs)?;
                let v = self.expr(rhs)?;
                Ok(self.node(Kind::Assign { local, value: v }, unit, n))
            }
            _ => self.expr(n),
        }
    }

    /// The local `n` names, as a place assigned to.
    fn place(&mut self, n: NodeId) -> Result<LocalId, String> {
        if self.tree.kind(n) == K::Name
            && let Resolution::Local(decl) = self.side.res(n)
            && let Some(&local) = self.local_of.get(&decl)
        {
            self.locals[local.0 as usize].assigned = true;
            return Ok(local);
        }
        Err(self.not_yet(n, "an assignment to a place that is no local (a field, a parameter, through a pointer)"))
    }

    // MARK: Expressions

    fn expr(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.expr(t.child(n, 0)),
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                let value = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().unwrap_or(0);
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Int(value), ty, n))
            }
            K::Prefix => {
                if let Some(value) = self.negative(n) {
                    let ty = self.ty(n)?;
                    return Ok(self.node(Kind::Int(value), ty, n));
                }
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(n, n, &operands)
            }
            K::Real => {
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Real(n), ty, n))
            }
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Bool(self.tokens.get_kind(at) == Tok::TrueLiteral), ty, n))
            }
            K::Unit => Ok(self.node(Kind::Unit, self.unit(), n)),
            K::Name => self.name(n),
            K::Run => {
                let inner = t.child(n, 0);
                let e = self.s.entities.computed(self.file, inner).ok_or_else(|| self.not_yet(n, "`#run` in a quote"))?;
                let v = self.s.comptime.get(&e).ok_or_else(|| self.not_yet(n, "a `#run` that didn't run"))?.clone();
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Const(v), ty, n))
            }
            K::Tuple => {
                let mut elems = Vec::new();
                for e in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                    elems.push(self.expr(e)?);
                }
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Tuple(elems.into()), ty, n))
            }
            // `.blue`: a variant with no payload, of the enum it was given
            K::ImplicitMember => {
                let ty = self.ty(n)?;
                let name = t.tokens(n).find(|&at| self.tokens.get_kind(at) == Tok::Identifier).map(|at| self.tokens.get_identifier(at));
                let variant = match (self.s.types.get(ty), name) {
                    (Type::Nominal { entity, .. }, Some(name)) => match self.s.entities.header(*entity) {
                        Some(Header::Enum(h)) => h
                            .variants
                            .iter()
                            .position(|v| v.name == name && v.payload.is_empty())
                            .map(|index| CtValue::Variant { ty: *entity, index: index as u32 }),
                        _ => None,
                    },
                    _ => None,
                };
                let variant = variant.ok_or_else(|| self.not_yet(n, "a `.name` that is no variant without a payload"))?;
                Ok(self.node(Kind::Const(variant), ty, n))
            }
            K::Block => self.block(n),
            K::Unsafe => self.block(t.child(n, 0)),
            K::Binary => self.binary(n),
            K::Call => self.call(n),
            K::Str => self.string(n),
            K::StructLit | K::ImplicitStruct => self.struct_value(n),
            K::Member => self.member(n),
            K::Form => match t.builtin_form(n) {
                Some(BuiltinForm::IrSnippet) => self.ir_snippet(n),
                Some(BuiltinForm::If) => self.if_chain(n),
                Some(BuiltinForm::While) => {
                    let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                    self.while_loop(n, Some(captures[0]), captures[2])
                }
                Some(BuiltinForm::Loop) => {
                    let body = t.nodes(n).last().expect("a loop's body");
                    self.while_loop(n, None, body)
                }
                Some(BuiltinForm::For) => self.for_loop(n),
                _ => Err(self.not_yet(n, "this form")),
            },
            K::Var | K::Discard | K::Return | K::Break | K::Continue | K::Labeled | K::Assign => self.stmt(n),
            kind => Err(self.not_yet(n, &format!("`{}`", kind.name()))),
        }
    }

    /// `-1`: the literal's value.
    fn negative(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        let operand = t.nodes(n).next()?;
        if t.kind(operand) != K::Int || self.tokens.get_identifier(t.token(n)?) != self.s.common.minus {
            return None;
        }
        let at = t.token(operand)?;
        Some(-self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()?)
    }

    /// A name read: a local, a parameter, or a constant's value.
    fn name(&mut self, n: NodeId) -> Result<CoreId, String> {
        let ty = self.ty(n)?;
        match self.side.res(n) {
            Resolution::Local(decl) => match self.local_of.get(&decl) {
                Some(&l) => Ok(self.node(Kind::Local(l), ty, n)),
                None if ty == self.unit() => Ok(self.node(Kind::Unit, ty, n)),
                None => Err(self.not_yet(n, "a local a pattern binds")),
            },
            Resolution::Param(i) => Ok(self.node(Kind::Param(i), ty, n)),
            Resolution::Entity(e) => match self.s.entities.header(e) {
                Some(Header::Constant(v)) if !matches!(v, CtValue::Type(_) | CtValue::Function(_) | CtValue::Module(_)) => {
                    Ok(self.node(Kind::Const(v.clone()), ty, n))
                }
                _ => Err(self.not_yet(n, "a global, or a constant that isn't a value, read as a value")),
            },
            Resolution::None => Err(self.not_yet(n, "a name the checker left unresolved")),
        }
    }

    /// `a + b`; `a += b` is `a = a + b`, with `+` the function the checker chose.
    fn binary(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        let spelled = self.ident(n).map(|id| self.s.stores.identifiers().get(id).to_string()).unwrap_or_default();
        let compound = match self.side.res(n) {
            Resolution::Entity(f) => {
                let name = self.s.entities.get(f).name.map(|id| self.s.stores.identifiers().get(id).to_string());
                spelled.ends_with('=') && name.as_deref() != Some(spelled.as_str())
            }
            _ => false,
        };
        // `a && b`, `a || b`: the right side only when it decides (`lazy = .rhs`)
        let id = self.ident(n);
        let c = &self.s.common;
        if (id == Some(c.and_and) || id == Some(c.or_or)) && operands.len() == 2 {
            let ty = self.ty(n)?;
            let (a, b) = (self.expr(operands[0])?, self.expr(operands[1])?);
            let and = id == Some(c.and_and);
            let fixed = self.node(Kind::Bool(!and), ty, n);
            let (then, otherwise) = if and { (b, fixed) } else { (fixed, b) };
            return Ok(self.node(Kind::If { cond: a, then, otherwise: Some(otherwise) }, ty, n));
        }
        if !compound {
            return self.call_resolved(n, n, &operands);
        }
        let local = self.place(operands[0])?;
        let local_ty = self.locals[local.0 as usize].ty;
        let read = self.node(Kind::Local(local), local_ty, operands[0]);
        let Resolution::Entity(f) = self.side.res(n) else { unreachable!("a compound operator resolves") };
        let rhs = self.expr(operands[1])?;
        let value = self.node(Kind::Call { f, args: Box::new([Arg::Value(read), Arg::Value(rhs)]) }, local_ty, n);
        Ok(self.node(Kind::Assign { local, value }, self.unit(), n))
    }

    /// `f(a, b)`, `a.f(b)`: the function the checker chose, with the receiver first for a method.
    fn call(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let callee = t.child(n, 0);
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            // a method: the receiver first (a static member `T.f()` has none)
            if matches!(self.side.state(base), NodeState::Done) && self.side.ty(base) != Some(self.s.types.type_type()) {
                args.push(base);
            }
        }
        args.extend(t.nodes(n).skip(1));
        let res_at = if matches!(self.side.res(n), Resolution::Entity(_)) { n } else { callee };
        self.call_resolved(n, res_at, &args)
    }

    /// A call of the function the checker resolved at `res_at`, with `args` (by position, then by name).
    fn call_resolved(&mut self, n: NodeId, res_at: NodeId, args: &[NodeId]) -> Result<CoreId, String> {
        let t = self.tree;
        let Resolution::Entity(f) = self.side.res(res_at) else {
            return Err(self.not_yet(n, "a call the checker deferred to its instance, or of a function value"));
        };
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return Err(self.not_yet(n, "a call of something that is no function"));
        };
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            return Err(self.not_yet(n, "a call of a type"));
        }
        let positional: SmallVec<[NodeId; 4]> = args.iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect();
        let mut out = Vec::with_capacity(h.params.len());
        for (i, p) in h.params.iter().enumerate() {
            let a = match positional.get(i) {
                Some(&a) => a,
                None => {
                    let named = args
                        .iter()
                        .copied()
                        .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name));
                    match named {
                        Some(a) => t.child(a, 1),
                        None => return Err(self.not_yet(n, "a call that leaves a parameter to its default")),
                    }
                }
            };
            if p.kind != ParamKind::Run {
                if p.ty != self.s.types.type_type() {
                    return Err(self.not_yet(a, &format!("a compile-time value argument (parameter {i})")));
                }
                out.push(Arg::Type(a));
            } else {
                out.push(Arg::Value(self.expr(a)?));
            }
        }
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Call { f, args: out.into() }, ty, n))
    }

    /// `"abc"`: the type's `fromString` hook (the checker found it) given the bytes as a `Slice(u8)`.
    fn string(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Resolution::Entity(hook) = self.side.res(n) else {
            return Err(self.not_yet(n, "a string of a type with no `fromString`"));
        };
        let at = self.tree.token(n).expect("a literal's token");
        let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(at));
        let slice = self.s.well_known.slice.ok_or_else(|| self.not_yet(n, "a string without the library's `Slice`"))?;
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false });
        let slice_ty = self.s.types.intern(Type::Nominal { entity: slice, args: Box::new([CtValue::Type(u8_ty)]) });
        let bytes = self.node(Kind::Bytes(Arc::from(text.as_bytes())), slice_ty, n);
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Call { f: hook, args: Box::new([Arg::Value(bytes)]) }, ty, n))
    }

    /// `T { a = 1, b }`, `.{ a = 1 }`, `T { a = 1, ..base }`: its fields in declaration order; the base is read once.
    fn struct_value(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let ty = self.ty(n)?;
        let h = match self.s.types.get(ty) {
            Type::Nominal { entity, .. } => match self.s.entities.header(*entity) {
                Some(Header::Record(h)) if self.s.entities.get(*entity).kind == EntityKind::Struct => h,
                _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
            },
            _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
        };
        let inits: SmallVec<[NodeId; 4]> = t.nodes(n).filter(|&c| matches!(t.kind(c), K::FieldInit | K::StructBase)).collect();
        let mut stmts = Vec::new();
        let mut base = None;
        if let Some(&b) = inits.iter().find(|&&i| t.kind(i) == K::StructBase) {
            let v = self.expr(t.child(b, 0))?;
            let local = self.local(b, ty);
            stmts.push(self.node(Kind::Let { local, value: v }, self.unit(), b));
            base = Some((local, b));
        }
        let mut fields = Vec::new();
        for f in h.fields.iter().filter(|f| !f.compile_time) {
            let init = inits.iter().copied().find(|&i| t.kind(i) == K::FieldInit && self.ident(t.child(i, 0)) == Some(f.name));
            let v = match (init, base) {
                (Some(i), _) => {
                    let value = t.child(i, 1);
                    // `b` alone: the local `b`
                    self.expr(if t.kind(value) == K::None { t.child(i, 0) } else { value })?
                }
                (None, Some((local, at))) => {
                    let read = self.node(Kind::Local(local), ty, at);
                    let fty = crate::types::subst::subst(self.s, f.ty, self.record_entity(ty), self.record_args(ty));
                    self.node(Kind::Field { base: read, name: f.name }, fty, at)
                }
                (None, None) => {
                    let name = self.s.stores.identifiers().get(f.name);
                    return Err(self.not_yet(n, &format!("a field left to its default (`{name}`)")));
                }
            };
            fields.push(v);
        }
        let value = self.node(Kind::Struct(fields.into()), ty, n);
        if stmts.is_empty() {
            return Ok(value);
        }
        Ok(self.node(Kind::Block { stmts: stmts.into(), value: Some(value) }, ty, n))
    }

    fn record_entity(&self, ty: TypeId) -> EntityId {
        match self.s.types.get(ty) {
            Type::Nominal { entity, .. } => *entity,
            _ => EntityId::INVALID,
        }
    }

    fn record_args(&self, ty: TypeId) -> &'a [CtValue] {
        let s: &'a Session = self.s;
        match s.types.get(ty) {
            Type::Nominal { args, .. } => args,
            _ => &[],
        }
    }

    /// `s.field`: a run-time field of a struct.
    fn member(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        let bty = self.ty(base)?;
        let h = match self.s.types.get(bty) {
            Type::Nominal { entity, .. } => match self.s.entities.header(*entity) {
                Some(Header::Record(h)) if self.s.entities.get(*entity).kind == EntityKind::Struct => Some(h),
                _ => None,
            },
            _ => None,
        };
        // a member of a compile-time value (`intSpec(a.Type).bits`): folded per instance
        let Some(h) = h else {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::Fold(n), ty, n));
        };
        let name = self.ident(field).ok_or_else(|| self.not_yet(n, "a member with no name"))?;
        if !h.fields.iter().any(|f| f.name == name && !f.compile_time) {
            return Err(self.not_yet(n, "a member that is no run-time field (a `using` field's, `.Type`)"));
        }
        let b = self.expr(base)?;
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Field { base: b, name }, ty, n))
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`.
    fn ir_snippet(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let binds = t.child(n, 0);
        let mut values = Vec::new();
        let mut types = Vec::new();
        if t.kind(binds) != K::None {
            for bind in t.nodes(binds).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(bind).collect();
                match t.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let Some(name) = t.tokens(parts[0]).find(|&at| self.tokens.get_kind(at) == Tok::Identifier) else { continue };
                        let v = self.expr(parts[1])?;
                        values.push((self.tokens.get_identifier(name), v));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let name = self.ident(parts[0]).ok_or_else(|| self.not_yet(bind, "a type binding with no name"))?;
                        types.push((name, parts[1]));
                    }
                    _ => {}
                }
            }
        }
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Ir { form: n, values: values.into(), types: types.into() }, ty, n))
    }

    // MARK: Control

    /// `if c { } else if d { } else { }`: nested `If`s, each `else if` the `else` of the one before.
    fn if_chain(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
        let ty = self.side.ty(n).unwrap_or(self.unit());
        let mut arms: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
        arms.push((n, captures[0], captures[1]));
        for arm in t.nodes(captures[2]) {
            let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
            arms.push((arm, parts[0], parts[1]));
        }
        let mut otherwise = if t.kind(captures[3]) == K::None { None } else { Some(self.expr(captures[3])?) };
        // built from the last arm out, so each `else if` is the `else` of the arm before it
        let mut built = Vec::with_capacity(arms.len());
        for &(at, c, body) in &arms {
            built.push((at, self.expr(c)?, self.expr(body)?));
        }
        for (at, cond, then) in built.into_iter().rev() {
            otherwise = Some(self.node(Kind::If { cond, then, otherwise }, ty, at));
        }
        Ok(otherwise.expect("an `if` has an arm"))
    }

    fn enter(&mut self) -> LoopId {
        let id = LoopId(self.next_loop);
        self.next_loop += 1;
        let label = self.label.take();
        self.loops.push(Frame { id, label, exits: false });
        id
    }

    fn leave(&mut self) -> bool {
        self.loops.pop().is_some_and(|f| f.exits)
    }

    /// `while c { }`, `for { }`.
    fn while_loop(&mut self, n: NodeId, cond: Option<NodeId>, body: NodeId) -> Result<CoreId, String> {
        let cond = match cond {
            Some(c) => Some(self.expr(c)?),
            None => None,
        };
        let id = self.enter();
        let body = self.block(body);
        let exits = self.leave();
        let body = body?;
        Ok(self.node(Kind::While { id, cond, body, exits }, self.unit(), n))
    }

    /// `for p in it { }`: a range counts (`Counted`); other iterators go through `next`.
    fn for_loop(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (clauses, body) = (captures[0], captures[2]);
        let clauses: SmallVec<[NodeId; 2]> = t.nodes(clauses).collect();
        let [clause] = clauses.as_slice() else {
            return Err(self.not_yet(n, "a `for` of several clauses"));
        };
        let parts: SmallVec<[NodeId; 2]> = t.nodes(*clause).collect();
        let (pattern, iterable) = (parts[0], parts[1]);
        let range = self.range(iterable)?;
        let Some((inclusive, start, end, stmts)) = range else {
            return Err(self.not_yet(iterable, "a `for` over an iterator that is no range (through `next`, which needs enum payloads)"));
        };
        // the counter: the pattern's binding, or a hidden one for `_`
        let elem = self.side.ty(pattern).ok_or_else(|| self.not_yet(pattern, "a loop pattern of no type"))?;
        let var = match t.kind(pattern) {
            K::PatBind if t.kind(t.child(pattern, 0)) == K::None => self.local(pattern, elem),
            K::Wildcard => self.local(pattern, elem),
            _ => return Err(self.not_yet(pattern, "a `for` pattern other than a name")),
        };
        let id = self.enter();
        let body = self.block(body);
        let exits = self.leave();
        let body = body?;
        let counted = self.node(Kind::Counted { id, var, start, end, step: 1, inclusive, body, exits }, self.unit(), n);
        if stmts.is_empty() {
            return Ok(counted);
        }
        let mut stmts = stmts;
        stmts.push(counted);
        Ok(self.node(Kind::Block { stmts: stmts.into(), value: None }, self.unit(), n))
    }

    /// What iterating `it` counts, when it is a range: `a..b` (`..=`) by its operands, or a `Range`/`RangeInclusive` value
    /// by its fields (read once). The flag is `inclusive`; the statements bind the value first.
    #[allow(clippy::type_complexity)]
    fn range(&mut self, it: NodeId) -> Result<Option<(bool, CoreId, CoreId, Vec<CoreId>)>, String> {
        let t = self.tree;
        let ty = self.ty(it)?;
        let (entity, args) = match self.s.types.get(ty) {
            Type::Nominal { entity, args } => (*entity, args.clone()),
            _ => return Ok(None),
        };
        let inclusive = if Some(entity) == self.s.well_known.range {
            false
        } else if Some(entity) == self.s.well_known.range_inclusive {
            true
        } else {
            return Ok(None);
        };
        let Some(CtValue::Type(elem)) = args.first().cloned() else { return Ok(None) };
        let it = strip_parens(t, it);
        // `a..b` written here: its operands are the bounds
        if t.kind(it) == K::Binary {
            let operands: SmallVec<[NodeId; 2]> = t.nodes(it).collect();
            let (start, end) = (self.expr(operands[0])?, self.expr(operands[1])?);
            return Ok(Some((inclusive, start, end, Vec::new())));
        }
        let v = self.expr(it)?;
        let local = self.local(it, ty);
        let bind = self.node(Kind::Let { local, value: v }, self.unit(), it);
        let c = &self.s.common;
        let (start_name, end_name) = (c.start, c.end);
        let read = self.node(Kind::Local(local), ty, it);
        let start = self.node(Kind::Field { base: read, name: start_name }, elem, it);
        let read = self.node(Kind::Local(local), ty, it);
        let end = self.node(Kind::Field { base: read, name: end_name }, elem, it);
        Ok(Some((inclusive, start, end, vec![bind])))
    }
}

/// Whether a statement of this kind is an expression (its value may be its block's).
fn is_expression(kind: K) -> bool {
    !matches!(kind, K::Var | K::Discard | K::Return | K::Break | K::Continue | K::Assign | K::Labeled)
}

fn strip_parens(t: &Tree, mut n: NodeId) -> NodeId {
    while t.kind(n) == K::Paren {
        n = t.child(n, 0);
    }
    n
}
