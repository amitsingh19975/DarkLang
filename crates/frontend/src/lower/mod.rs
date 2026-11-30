//! Lowering (frontend-arch.md section 10): checked bodies to DIL, through the builder, as IR (never text). A function is
//! lowered once per instance: its binders' types (`+` for `u8`), found from the arguments of each call that reaches it,
//! starting at the roots. Each instance's body is checked first (`Body`), so every node has its type and resolution in the
//! file's side table. An `#ir` snippet's IR was parsed with the file (`Tree::ir`); here it is converted where it is
//! (`Builder::ir_section`), its ops located in the `.dk` file.
//!
//! What is lowered so far: literals, locals, parameters, constants, calls and operators (overloads and instances), method
//! calls, `return`, `unsafe { }` and `#ir`. The rest says it isn't lowered yet, where it is.

use std::collections::VecDeque;
use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::convert::Section;
use dark_lang_dil::parser::ir::source::SourceRegistry;
use smallvec::SmallVec;

use crate::check::side::{NodeState, Resolution, Side};
use crate::comptime::fold::{Env, Folder};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::sched::Outcome;
use crate::session::{Frontend, Session};
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::types::header::{FnHeader, Header, ParamKind};
use crate::types::layout::Sizer;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Stages, UnitId};

/// What lowering made: the module, and the name each root got in it.
pub struct Program {
    pub built: Built,
    pub roots: Vec<(EntityId, String)>,
}

/// One instance of a function: its binders' types, and its extension's arguments for a member of a generic extension.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Instance {
    f: EntityId,
    binders: Box<[Option<TypeId>]>,
    ext: Box<[CtValue]>,
}

/// Lowers the functions `roots` (none of them generic) and everything they call. An error is a sentence with the place it
/// is about (`file:line:col`): checking errors are reported as they always are, and lowering stops at them.
pub fn lower(fe: &mut Frontend, roots: &[EntityId]) -> Result<Program, String> {
    let ctx = fe.session.vm.context().clone();
    let mut b = Builder::with_context(ctx.clone());
    let mut lw = Lowerer { names: FastMap::default(), queue: VecDeque::new(), sources: FastMap::default() };
    let mut named_roots = Vec::new();
    for &r in roots {
        let inst = Instance { f: r, binders: Box::new([]), ext: Box::new([]) };
        named_roots.push((r, lw.name(&fe.session, inst)));
    }
    while let Some(inst) = lw.queue.pop_front() {
        // its body checked: every node typed and resolved
        let key = fe.key(UnitId::Entity(inst.f), EntityStage::Body);
        if !matches!(fe.run(&[key]), Outcome::Done) || fe.sched.stages().status(key) != (true, false) {
            let (at, name) = fe.session.name_of(inst.f);
            let file = fe.session.entities.get(inst.f).file;
            return Err(format!("`{name}` can't be lowered: its body didn't check ({})", place(&fe.session, file, at)));
        }
        let name = lw.names[&inst].clone();
        lw.function(&fe.session, fe.sched.stages(), &mut b, &inst, &name)?;
    }
    let built = b.finish().map_err(|e| format!("the lowered IR is wrong (a lowering bug):\n{e}"))?;
    Ok(Program { built, roots: named_roots })
}

/// `file:line:col` of a token.
fn place(s: &Session, file: FileId, at: TokenIndex) -> String {
    let tokens = s.sources.lexed(file);
    let name = tokens.source().id().to_owned();
    if !at.is_valid() {
        return name;
    }
    format!("{name}:{}:{}", tokens.get_line_number_from_token_index(at) + 1, tokens.get_column_number(at))
}

struct Lowerer {
    /// Each instance and its symbol.
    names: FastMap<Instance, String>,
    /// The instances named and not lowered yet.
    queue: VecDeque<Instance>,
    /// Each file's buffer in the IR context's `SourceRegistry`.
    sources: FastMap<FileId, u32>,
}

impl Lowerer {
    /// The symbol of `inst`, queued for lowering the first time it is asked for.
    fn name(&mut self, s: &Session, inst: Instance) -> String {
        if let Some(n) = self.names.get(&inst) {
            return n.clone();
        }
        let entity = s.entities.get(inst.f);
        let base: String = entity
            .name
            .map(|n| s.stores.identifiers().get(n).to_string())
            .unwrap_or_default()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let generic = !inst.binders.is_empty() || !inst.ext.is_empty();
        let name = if generic {
            format!("{base}${}${}", inst.f.index(), self.names.len())
        } else {
            format!("{base}${}", inst.f.index())
        };
        self.names.insert(inst.clone(), name.clone());
        self.queue.push_back(inst);
        name
    }

    fn source(&mut self, s: &Session, file: FileId) -> u32 {
        *self.sources.entry(file).or_insert_with(|| {
            let tokens: Arc<Tokens> = s.sources.lexed_arc(file).clone();
            s.vm.context().extension::<SourceRegistry>().add(tokens)
        })
    }

    /// Defines the function `inst` is, called `name`.
    fn function(&mut self, s: &Session, stages: &Stages, b: &mut Builder, inst: &Instance, name: &str) -> Result<(), String> {
        let entity = s.entities.get(inst.f);
        let file = entity.file;
        let tree = s.sources.tree(file);
        let Some(Header::Function(h)) = s.entities.header(inst.f) else {
            return Err(format!("`{name}` is not a function"));
        };
        let side = s.sides.get(&file).ok_or_else(|| format!("`{name}` has no side table"))?;
        let mut fx = FnCx {
            s,
            stages,
            file,
            tree,
            tokens: s.sources.lexed(file),
            side,
            h,
            inst,
            me: inst.f,
            ext: entity.owner,
            locals: FastMap::default(),
            params: Vec::new(),
            done: false,
        };
        let params = fx.param_types()?;
        let result = fx.result_type(&params)?;
        let func = tree.child(entity.node, 3);
        let body = tree.child(func, 4);
        if !matches!(tree.kind(body), K::Block | K::ExprBody) {
            // a declaration (a compiler binding, `fn.ir`): called, not lowered here
            return Err(fx.not_yet(func, "a function with no body (a compiler binding or `fn.ir`)"));
        }
        let ids = s.stores.identifiers();
        let named: Vec<(String, Ty)> = h.params.iter().zip(&params).map(|(p, &t)| (ids.get(p.name).to_string(), t)).collect();
        let args: Vec<(&str, Ty)> = named.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let source = self.source(s, file);
        let mut failed = None;
        let returns: Vec<Ty> = result.into_iter().collect();
        // the function op points at its declaration
        fx.locate(b, source, func);
        let mut f = b.func(name);
        f.args(&args).returns(&returns);
        // a body that is only IR (`= #ir { … }`, the library's operators) is that IR where it is called: always inlined
        if fx.is_ir_only(body) {
            f.attr("inline", Attr::unit());
        }
        f.define(|b, values| {
            fx.params = values.iter().copied().collect();
            let out = match tree.kind(body) {
                K::ExprBody => fx.expr(self, b, source, tree.child(body, 0)),
                _ => fx.block(self, b, source, body).map(|_| None),
            };
            match out {
                Ok(v) if fx.done => {
                    let _ = v;
                    Values::new()
                }
                Ok(Some(v)) => [v].into_iter().collect(),
                Ok(None) => Values::new(),
                Err(e) => {
                    failed = Some(e);
                    Values::new()
                }
            }
        });
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// One function's lowering.
struct FnCx<'a> {
    s: &'a Session,
    stages: &'a Stages,
    file: FileId,
    tree: &'a Tree,
    tokens: &'a Tokens,
    side: &'a Side,
    h: &'a FnHeader,
    inst: &'a Instance,
    me: EntityId,
    ext: Option<EntityId>,
    /// Each local's value, by its declaration.
    locals: FastMap<NodeId, Value>,
    params: Vec<Value>,
    /// The function ended (a `return`): what follows in the block is not reached.
    done: bool,
}

impl<'a> FnCx<'a> {
    fn not_yet(&self, n: NodeId, what: &str) -> String {
        let at = self.tree.span(n).start_index();
        format!("{what} isn't lowered yet ({})", place(self.s, self.file, at))
    }

    // MARK: Types

    /// `ty` in this instance: its binders and its extension's put in.
    fn concrete(&self, ty: TypeId) -> TypeId {
        let mut args: SmallVec<[CtValue; 4]> = SmallVec::new();
        for (i, b) in self.inst.binders.iter().enumerate() {
            args.push(match b {
                Some(t) => CtValue::Type(*t),
                None => CtValue::Type(self.s.types.intern(Type::Param { owner: self.me, index: i as u16 })),
            });
        }
        let t = subst(self.s, ty, self.me, &args);
        match self.ext {
            Some(ext) if !self.inst.ext.is_empty() => subst(self.s, t, ext, &self.inst.ext),
            _ => t,
        }
    }

    /// The IR type of `ty` in this instance; none for `()` and `never` (no value).
    fn ir(&self, n: NodeId, ty: TypeId) -> Result<Option<Ty>, String> {
        let ty = match self.s.types.get(ty) {
            Type::Dependent { owner, .. } if *owner == self.me => self.solve(ty, self.h.params.len())?,
            _ => self.concrete(ty),
        };
        match self.s.types.get(ty) {
            Type::Unit | Type::Never => return Ok(None),
            Type::Deferred | Type::Param { .. } | Type::Dependent { .. } => {
                return Err(self.not_yet(n, "a generic body that needs its instance checked"));
            }
            _ => {}
        }
        let sizer = Sizer::new(self.s, self.stages);
        match sizer.ir(ty) {
            Ok(ir) => Ok(Some(Ty::from_ir(ir))),
            Err(_) => Err(self.not_yet(n, &format!("a value of `{}`", crate::types::display::name(self.s, ty)))),
        }
    }

    /// The type of the value `n` is: a name's is its declaration's (a name's own node is the reader's to type).
    fn value_ty(&self, n: NodeId) -> Option<TypeId> {
        match self.tree.kind(n) {
            K::Paren => self.value_ty(self.tree.child(n, 0)),
            K::Name => match self.side.res(n) {
                Resolution::Local(decl) => self.side.ty(decl),
                Resolution::Param(i) => self.h.params.get(i as usize).map(|p| p.ty),
                _ => self.side.ty(n),
            },
            _ => self.side.ty(n),
        }
    }

    /// The node's type (from the side table), as IR.
    fn node_ty(&self, n: NodeId) -> Result<Option<Ty>, String> {
        match self.value_ty(n) {
            Some(t) => self.ir(n, t),
            None => Err(self.not_yet(n, "a value with no type")),
        }
    }

    /// The parameters' IR types, in this instance.
    fn param_types(&self) -> Result<Vec<Ty>, String> {
        let mut out = Vec::new();
        for (i, p) in self.h.params.iter().enumerate() {
            let ty = self.param_type(i)?;
            match ty {
                Some(t) => out.push(t),
                None => {
                    let at = self.tree.child(self.s.entities.get(self.me).node, 3);
                    let name = self.s.stores.identifiers().get(p.name);
                    let ty = crate::types::display::name(self.s, self.solve(p.ty, i).unwrap_or(p.ty));
                    return Err(self.not_yet(at, &format!("a parameter of no run-time value (`{name}: {ty}`)")));
                }
            }
        }
        Ok(out)
    }

    /// Parameter `i`'s type: a binder's, a dependent type folded with the parameters before it, or as written.
    fn param_type(&self, i: usize) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        let ty = self.solve(self.h.params[i].ty, i)?;
        self.ir(at, ty)
    }

    /// A signature type in this instance: `Dependent` ones folded with the parameters (the first `upto` of them) bound.
    fn solve(&self, ty: TypeId, upto: usize) -> Result<TypeId, String> {
        let Type::Dependent { owner, node } = *self.s.types.get(ty) else {
            return Ok(self.concrete(ty));
        };
        let mut env = Env::new(self.s.entities.get(owner).file);
        if let Some(ext) = self.ext
            && let Some(Header::Extension { target, binders, .. }) = self.s.entities.header(ext)
        {
            let folder = Folder::new(self.s, self.stages);
            crate::types::header::extension_env(&folder, &mut env, ext, *target, binders);
            for (i, &b) in binders.iter().enumerate() {
                if let Some(v) = self.inst.ext.get(i) {
                    env.bind(b, v.clone());
                }
            }
            env.bind(self.s.common.self_type, CtValue::Type(self.concrete(*target)));
        }
        for (i, p) in self.h.params.iter().enumerate().take(upto.max(self.h.params.len())) {
            let pt = match self.s.types.get(p.ty) {
                Type::Dependent { .. } if i >= upto => continue,
                Type::Dependent { .. } => self.solve(p.ty, i)?,
                _ => self.concrete(p.ty),
            };
            if p.kind == ParamKind::Run {
                env.bind(p.name, CtValue::Typed(pt));
            } else if let Some(Some(t)) = self.inst.binders.get(i) {
                env.bind(p.name, CtValue::Type(*t));
            }
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(pt));
            }
        }
        let mut folder = Folder::new(self.s, self.stages);
        folder.ty(&env, node).map_err(|_| {
            let at = self.tree.child(self.s.entities.get(self.me).node, 3);
            self.not_yet(at, "a signature type its instance can't fold")
        })
    }

    /// The result's IR type (none for `()`).
    fn result_type(&self, _params: &[Ty]) -> Result<Option<Ty>, String> {
        let at = self.tree.child(self.s.entities.get(self.me).node, 3);
        match self.h.result {
            Some(r) => {
                let ty = self.solve(r, self.h.params.len())?;
                self.ir(at, ty)
            }
            None => Ok(None),
        }
    }

    /// Whether a function's body is one `#ir` snippet: `= #ir { … }` or `{ return #ir { … } }`.
    fn is_ir_only(&self, body: NodeId) -> bool {
        let t = self.tree;
        let ir = |n: NodeId| t.kind(n) == K::Form && t.builtin_form(n) == Some(BuiltinForm::IrSnippet);
        match t.kind(body) {
            K::ExprBody => ir(t.child(body, 0)),
            K::Block => {
                let stmts: SmallVec<[NodeId; 2]> = t.nodes(body).collect();
                match stmts.as_slice() {
                    [one] if t.kind(*one) == K::Return => ir(t.child(*one, 0)),
                    [one] => ir(*one),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    // MARK: Statements

    fn block(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let stmts: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        let mut last = None;
        for (i, &st) in stmts.iter().enumerate() {
            if self.done {
                break;
            }
            let v = self.stmt(lw, b, source, st)?;
            if i + 1 == stmts.len() {
                last = v;
            }
        }
        Ok(last)
    }

    fn stmt(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        match t.kind(n) {
            K::Var => {
                let value = t.child(n, 3);
                if t.kind(value) == K::None {
                    return Err(self.not_yet(n, "a local with no value"));
                }
                let v = self.expr(lw, b, source, value)?;
                if let Some(v) = v {
                    self.locals.insert(n, v);
                }
                Ok(None)
            }
            K::Discard => {
                self.expr(lw, b, source, t.child(n, 0))?;
                Ok(None)
            }
            K::Return => {
                let value = t.child(n, 0);
                let values: SmallVec<[Value; 1]> = if t.kind(value) == K::None {
                    SmallVec::new()
                } else {
                    self.expr(lw, b, source, value)?.into_iter().collect()
                };
                b.ret(&values);
                self.done = true;
                Ok(None)
            }
            _ => self.expr(lw, b, source, n),
        }
    }

    // MARK: Expressions

    /// A value of `n`; none for one of no run-time value (`()`).
    fn expr(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        self.locate(b, source, n);
        match t.kind(n) {
            K::Paren => self.expr(lw, b, source, t.child(n, 0)),
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                let value = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().unwrap_or(0);
                let ty = self.node_ty(n)?.ok_or_else(|| self.not_yet(n, "an integer of no type"))?;
                Ok(Some(b.const_int(ty, value)))
            }
            K::Prefix if self.negative(n).is_some() => {
                let value = self.negative(n).expect("a literal");
                let ty = self.node_ty(n)?.ok_or_else(|| self.not_yet(n, "an integer of no type"))?;
                Ok(Some(b.const_int(ty, value)))
            }
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                Ok(Some(b.const_bool(self.tokens.get_kind(at) == Tok::TrueLiteral)))
            }
            K::Name => self.name(n),
            K::Block => self.block(lw, b, source, n),
            K::Unsafe => self.block(lw, b, source, t.child(n, 0)),
            K::Binary | K::Prefix => {
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(lw, b, source, n, n, &operands)
            }
            K::Call => self.call(lw, b, source, n),
            K::Form if t.builtin_form(n) == Some(BuiltinForm::IrSnippet) => self.ir_snippet(lw, b, source, n),
            kind => Err(self.not_yet(n, &format!("`{}`", kind.name()))),
        }
    }

    /// The ops made from here on point at `n` in the source.
    fn locate(&self, b: &mut Builder, source: u32, n: NodeId) {
        let span = self.tree.span(n);
        let loc = b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32);
        b.set_loc(Some(loc));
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

    /// A name read: a local, a parameter, or a constant.
    fn name(&mut self, n: NodeId) -> Result<Option<Value>, String> {
        match self.side.res(n) {
            Resolution::Local(decl) => match self.locals.get(&decl) {
                Some(&v) => Ok(Some(v)),
                None => Err(self.not_yet(n, "a local of no run-time value, or one a pattern binds")),
            },
            Resolution::Param(i) => Ok(self.params.get(i as usize).copied()),
            Resolution::Entity(_) => Err(self.not_yet(n, "a global or a constant read as a value")),
            Resolution::None => Err(self.not_yet(n, "a name the checker left unresolved")),
        }
    }

    /// `f(a, b)`, `a.f(b)`: the function the checker chose, with the receiver first for a method.
    fn call(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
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
        self.call_resolved(lw, b, source, n, res_at, &args)
    }

    /// A call of the function the checker resolved at `res_at`, with `args` (by position, then by name).
    fn call_resolved(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        n: NodeId,
        res_at: NodeId,
        args: &[NodeId],
    ) -> Result<Option<Value>, String> {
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
        // the arguments in the parameters' order
        let positional: SmallVec<[NodeId; 4]> = args.iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect();
        let mut ordered: SmallVec<[NodeId; 4]> = SmallVec::new();
        for (i, p) in h.params.iter().enumerate() {
            if let Some(&a) = positional.get(i) {
                ordered.push(a);
                continue;
            }
            let named = args.iter().copied().find(|&a| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).is_some_and(|at| self.tokens.get_identifier(at) == p.name)
            });
            match named {
                Some(a) => ordered.push(t.child(a, 1)),
                None => return Err(self.not_yet(n, "a call that leaves a parameter to its default")),
            }
        }
        // the instance: each binder's type from its argument, the extension's from the receiver
        let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
        for (i, (p, &a)) in h.params.iter().zip(&ordered).enumerate() {
            if let Type::Param { owner, index } = *self.s.types.get(p.ty)
                && owner == f
                && let Some(at) = self.value_ty(a)
            {
                let slot = index as usize;
                if slot < binders.len() {
                    binders[slot] = Some(self.concrete(at));
                }
            }
            if p.kind != ParamKind::Run {
                return Err(self.not_yet(a, &format!("a compile-time argument (parameter {i})")));
            }
        }
        let mut ext_args: Box<[CtValue]> = Box::new([]);
        if let Some(ext) = self.s.entities.get(f).owner
            && let Some(Header::Extension { target, binders: eb, .. }) = self.s.entities.header(ext)
            && !eb.is_empty()
        {
            let receiver = ordered.first().and_then(|&r| self.value_ty(r)).map(|t| self.concrete(t));
            let mut binds: SmallVec<[Option<CtValue>; 2]> = SmallVec::from_elem(None, eb.len());
            if let Some(r) = receiver {
                unify(self.s, *target, r, ext, &mut binds);
            }
            match binds.into_iter().collect::<Option<Box<[CtValue]>>>() {
                Some(a) => ext_args = a,
                None => return Err(self.not_yet(n, "a call of a generic extension's member whose receiver doesn't say its arguments")),
            }
        }
        let generic = binders.iter().any(Option::is_some);
        let inst = Instance { f, binders: if generic { binders.into_iter().collect() } else { Box::new([]) }, ext: ext_args };
        let name = lw.name(self.s, inst);
        let mut values: SmallVec<[Value; 4]> = SmallVec::new();
        for &a in &ordered {
            match self.expr(lw, b, source, a)? {
                Some(v) => values.push(v),
                None => return Err(self.not_yet(a, "an argument of no run-time value")),
            }
        }
        self.locate(b, source, n);
        let result: SmallVec<[Ty; 1]> = self.node_ty(n)?.into_iter().collect();
        let out = b.op("func.call").operands(&values).results(&result).attr("callee", Attr::sym(name)).build();
        Ok(out.iter().next().copied())
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`: the IR converted where it is, with the parameters, the bindings' values and
    /// the bound types named as it names them.
    fn ir_snippet(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (binds, body) = (captures[0], captures[2]);
        let ids = self.s.stores.identifiers();
        let mut values: Vec<(dark_lang_common::value_store::IdentifierId, Value)> =
            self.h.params.iter().map(|p| p.name).zip(self.params.iter().copied()).collect();
        let mut types: Vec<(String, Ty)> = Vec::new();
        if t.kind(binds) != K::None {
            for bind in t.nodes(binds).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(bind).collect();
                match t.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let name = t.tokens(parts[0]).find(|&at| self.tokens.get_kind(at) == Tok::Identifier);
                        let Some(name) = name else { continue };
                        let v = self.expr(lw, b, source, parts[1])?.ok_or_else(|| self.not_yet(parts[1], "a binding of no run-time value"))?;
                        values.push((self.tokens.get_identifier(name), v));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let name = ids.get(self.tokens.get_identifier(t.token(parts[0]).expect("a name"))).to_string();
                        let ty = self.fold_type(parts[1])?;
                        let ir = self.ir(parts[1], ty)?.ok_or_else(|| self.not_yet(parts[1], "a type of no run-time value"))?;
                        types.push((name, ir));
                    }
                    _ => {}
                }
            }
        }
        let results: SmallVec<[Ty; 1]> = self.node_ty(n)?.into_iter().collect();
        let tokens = self.s.sources.lexed_arc(self.file).clone();
        let open = TokenIndex::new(t.span(body).start_index().value() + 1);
        // parsed with the file; one that didn't parse was reported then, and its body never checked
        let cst = t.ir_section(body).ok_or_else(|| format!("the IR at {} didn't parse", place(self.s, self.file, open)))?;
        let consumer = self.s.consumer.clone();
        let types: Vec<(&str, Ty)> = types.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        let section = Section { buf: tokens, cst, source };
        self.locate(b, source, n);
        let out = b
            .ir_section(section, &values, &types, &results, &consumer, self.s.codes.clone())
            .ok_or_else(|| format!("the IR at {} doesn't convert", place(self.s, self.file, open)))?;
        Ok(out.iter().next().copied())
    }

    /// A type written in the body, folded in this instance (`Base(a.Type)` with `a` the instance's).
    fn fold_type(&self, n: NodeId) -> Result<TypeId, String> {
        let mut env = Env::new(self.file);
        for (i, p) in self.h.params.iter().enumerate() {
            let pt = self.solve(p.ty, i).unwrap_or(p.ty);
            match p.kind {
                ParamKind::Run | ParamKind::Pack => env.bind(p.name, CtValue::Typed(pt)),
                _ => {
                    if let Some(Some(t)) = self.inst.binders.get(i) {
                        env.bind(p.name, CtValue::Type(*t));
                    }
                }
            }
            if let Some(b) = p.binder {
                env.bind(b, CtValue::Type(pt));
            }
        }
        if let Some(ext) = self.ext
            && let Some(Header::Extension { target, binders, .. }) = self.s.entities.header(ext)
        {
            env.bind(self.s.common.self_type, CtValue::Type(self.concrete(*target)));
            for (i, &bname) in binders.iter().enumerate() {
                if let Some(v) = self.inst.ext.get(i) {
                    env.bind(bname, v.clone());
                }
            }
        }
        let mut folder = Folder::new(self.s, self.stages);
        folder.ty(&env, n).map_err(|_| self.not_yet(n, "a type its instance can't fold"))
    }
}

/// `ty` with `owner`'s parameters given `args` (what the checker's `subst` does, for a lowered instance).
fn subst(s: &Session, ty: TypeId, owner: EntityId, args: &[CtValue]) -> TypeId {
    if args.is_empty() {
        return ty;
    }
    let types = &s.types;
    let arg = |c: &CtValue| match c {
        CtValue::Type(t) => CtValue::Type(subst(s, *t, owner, args)),
        CtValue::Param { owner: o, index } if *o == owner => args.get(*index as usize).cloned().unwrap_or_else(|| c.clone()),
        other => other.clone(),
    };
    match types.get(ty) {
        Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
            Some(CtValue::Type(t)) => *t,
            _ => ty,
        },
        Type::Nominal { entity, args: inner } if !inner.is_empty() => {
            let inner: Box<[CtValue]> = inner
                .iter()
                .map(|a| match a {
                    CtValue::Type(t) => match types.get(*t) {
                        Type::Param { owner: o, index } if *o == owner => match args.get(*index as usize) {
                            Some(v @ (CtValue::Int(_) | CtValue::Bool(_) | CtValue::Variant { .. })) => v.clone(),
                            _ => arg(a),
                        },
                        _ => arg(a),
                    },
                    other => arg(other),
                })
                .collect();
            types.intern(Type::Nominal { entity: *entity, args: inner })
        }
        Type::Ptr { pointee } => types.intern(Type::Ptr { pointee: subst(s, *pointee, owner, args) }),
        Type::Array { elem, len } => types.intern(Type::Array { elem: subst(s, *elem, owner, args), len: arg(len) }),
        Type::Tuple { elems, names } => {
            let elems = elems.iter().map(|&e| subst(s, e, owner, args)).collect();
            types.intern(Type::Tuple { elems, names: names.clone() })
        }
        Type::Fn { params, result } => {
            let params = params.iter().map(|&p| subst(s, p, owner, args)).collect();
            types.intern(Type::Fn { params, result: subst(s, *result, owner, args) })
        }
        _ => ty,
    }
}

/// `pattern` (an extension's target) against `ty`, binding the extension's parameters it holds.
fn unify(s: &Session, pattern: TypeId, ty: TypeId, owner: EntityId, binds: &mut [Option<CtValue>]) -> bool {
    if pattern == ty {
        return true;
    }
    let types = &s.types;
    let bind = |i: u16, v: CtValue, binds: &mut [Option<CtValue>]| match binds.get_mut(i as usize) {
        Some(Some(b)) => *b == v,
        Some(slot) => {
            *slot = Some(v);
            true
        }
        None => false,
    };
    match (types.get(pattern), types.get(ty)) {
        (Type::Param { owner: o, index }, _) if *o == owner => bind(*index, CtValue::Type(ty), binds),
        (Type::Nominal { entity: a, args: pa }, Type::Nominal { entity: b, args: ta }) if a == b && pa.len() == ta.len() => {
            pa.iter().zip(ta.iter()).all(|(p, t)| match (p, t) {
                (CtValue::Type(p), CtValue::Type(t)) => unify(s, *p, *t, owner, binds),
                (CtValue::Type(p), t) => match types.get(*p) {
                    Type::Param { owner: o, index } if *o == owner => bind(*index, t.clone(), binds),
                    _ => false,
                },
                (CtValue::Param { owner: o, index }, t) if *o == owner => bind(*index, t.clone(), binds),
                (p, t) => p == t,
            })
        }
        (Type::Ptr { pointee: p }, Type::Ptr { pointee: t }) => unify(s, *p, *t, owner, binds),
        (Type::Array { elem: p, len: a }, Type::Array { elem: t, len: b }) => {
            let len = match a {
                CtValue::Param { owner: o, index } if *o == owner => bind(*index, b.clone(), binds),
                _ => a == b,
            };
            len && unify(s, *p, *t, owner, binds)
        }
        _ => false,
    }
}
