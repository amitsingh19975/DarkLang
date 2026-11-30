//! Lowering (frontend-arch.md section 10): checked bodies to DIL, through the builder, as IR (never text). A function is
//! lowered once per instance: its binders' types (`+` for `u8`), found from the arguments of each call that reaches it,
//! starting at the roots. Each instance's body is checked first (`Body`), so every node has its type and resolution in the
//! file's side table. An `#ir` snippet's IR was parsed with the file (`Tree::ir`); here it is converted where it is
//! (`Builder::ir_section`), its ops located in the `.dk` file.
//!
//! What is lowered so far: literals, locals, parameters, constants, calls and operators (overloads and instances), method
//! calls, `return`, `unsafe { }` and `#ir`. The rest says it isn't lowered yet, where it is.

mod expr;
mod types;

use std::collections::VecDeque;
use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::source::SourceRegistry;

use crate::check::side::Side;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::sched::Outcome;
use crate::session::{Frontend, Session};
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Key, Stages, UnitId};

/// What lowering made: the module, and the name each root got in it.
pub struct Program {
    pub built: Built,
    pub roots: Vec<(EntityId, String)>,
}

/// One instance of a function: its binders' types, and its extension's arguments for a member of a generic extension.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(super) struct Instance {
    pub(super) f: EntityId,
    pub(super) binders: Box<[Option<TypeId>]>,
    pub(super) ext: Box<[CtValue]>,
}

/// An instance as the session numbers it (`Loaded::instances`): its function, binders and extension arguments.
pub(crate) type InstanceKey = (EntityId, Box<[Option<TypeId>]>, Box<[CtValue]>);

/// Why lowering stopped: a stage it needs isn't reached yet (the keys to run, then lower again), or a mistake.
pub enum LowerStop {
    Need(Vec<Key>),
    Fail(String),
}

impl From<String> for LowerStop {
    fn from(e: String) -> Self {
        LowerStop::Fail(e)
    }
}

/// Lowers the functions `roots` (none of them generic) and everything they call, running the stages it needs. An error is a
/// sentence with the place it is about (`file:line:col`): checking errors are reported as they always are, and lowering
/// stops at them.
pub fn lower(fe: &mut Frontend, roots: &[EntityId]) -> Result<Program, String> {
    loop {
        match lower_in(&fe.session, fe.sched.stages(), roots, false) {
            Ok(p) => return Ok(p),
            Err(LowerStop::Fail(e)) => return Err(e),
            Err(LowerStop::Need(keys)) => {
                if !matches!(fe.run(&keys), Outcome::Done) {
                    return Err("lowering waits on a stage that can't be reached".to_owned());
                }
            }
        }
    }
}

/// Whether `key` is reached: none when it is, the keys to run when it isn't yet, a failure when it failed (`what` says what
/// failed, at `e`).
fn reached(s: &Session, stages: &Stages, key: Key, e: EntityId, what: &str) -> Result<(), LowerStop> {
    match stages.status(key) {
        (true, _) => Ok(()),
        (false, false) => Err(LowerStop::Need(vec![key])),
        (false, true) => {
            let (at, name) = s.name_of(e);
            Err(LowerStop::Fail(format!("`{name}` can't be lowered: {what} ({})", place(s, s.entities.get(e).file, at))))
        }
    }
}

/// `lower` without running anything: what it needs and isn't reached comes back as `LowerStop::Need` (a task waits on
/// those keys and lowers again; lowering is deterministic, so starting over makes the same module). The roots are
/// functions, or computed arguments (`Comptime` entities: a function of no parameters, named `comptime$<id>`).
///
/// `into_session_vm`: the module is for the session's VM (`Session::vm`), which may hold some of what it calls already: those
/// are declared, not defined again.
pub fn lower_in(s: &Session, stages: &Stages, roots: &[EntityId], into_session_vm: bool) -> Result<Program, LowerStop> {
    let ctx = s.vm.context().clone();
    let mut b = Builder::with_context(ctx);
    let module = {
        let mut loaded = s.vm.loaded();
        loaded.modules += 1;
        loaded.modules
    };
    let mut lw = Lowerer {
        reuse: into_session_vm,
        module,
        names: FastMap::default(),
        exported: FastMap::default(),
        externs: FastMap::default(),
        strings: FastMap::default(),
        queue: VecDeque::new(),
        sources: FastMap::default(),
        ir_types: FastMap::default(),
        need: Vec::new(),
    };
    // the roots' headers first: an `@export` there names them
    let mut need = Vec::new();
    for &r in roots {
        match reached(s, stages, stages.key(UnitId::Entity(r), EntityStage::Header), r, "its signature didn't check") {
            Err(LowerStop::Need(k)) => need.extend(k),
            other => other?,
        }
    }
    if !need.is_empty() {
        return Err(LowerStop::Need(need));
    }
    let mut named_roots = Vec::with_capacity(roots.len());
    for &r in roots {
        let inst = Instance { f: r, binders: Box::new([]), ext: Box::new([]) };
        let name = if s.entities.get(r).kind == EntityKind::Comptime {
            let name = format!("comptime${}", r.index());
            lw.names.insert(inst.clone(), name.clone());
            lw.queue.push_back(inst);
            name
        } else {
            lw.name(s, inst)?
        };
        named_roots.push((r, name));
    }
    while let Some(inst) = lw.queue.pop_front() {
        // its body checked: every node typed and resolved
        reached(s, stages, stages.key(UnitId::Entity(inst.f), EntityStage::Body), inst.f, "its body didn't check")?;
        // a function of another library: its library's name too
        if let Some(Header::Function(FnHeader { extern_: Some(ext), .. })) = s.entities.header(inst.f) {
            reached(s, stages, stages.key(UnitId::Entity(ext.library), EntityStage::Header), ext.library, "its library didn't check")?;
        }
        let name = lw.names[&inst].clone();
        if let Err(e) = lw.function(s, stages, &mut b, &inst, &name) {
            // what it was waiting on is not a mistake
            if !lw.need.is_empty() {
                return Err(LowerStop::Need(std::mem::take(&mut lw.need)));
            }
            return Err(LowerStop::Fail(e));
        }
    }
    // the string literals' bytes: read-only globals at the module's level
    let mut strings: Vec<(Vec<u8>, String)> = lw.strings.into_iter().collect();
    strings.sort_by(|a, b| a.1.cmp(&b.1));
    let i8 = b.i8();
    for (bytes, name) in strings {
        let n = bytes.len().max(1);
        let ctx = s.vm.context();
        let array = Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Array {
            elem: i8.ir(),
            len: dark_lang_dil::parser::ir::types::Dim::Fixed(n as u64),
        }));
        let tensor = b.tensor(&[n as i64], i8);
        let mut data: Vec<i64> = bytes.iter().map(|&c| i64::from(c as i8)).collect();
        data.resize(n, 0);
        b.op("llvm.mlir.global")
            .symbol(&name)
            .attr("global_type", Attr::ty(array))
            .attr("constant", Attr::unit())
            .attr("value", Attr::DenseInts(tensor, data))
            .build();
    }
    let built = b.finish().map_err(|e| LowerStop::Fail(format!("the lowered IR is wrong (a lowering bug):\n{e}")))?;
    Ok(Program { built, roots: named_roots })
}

/// `file:line:col` of a token.
pub(super) fn place(s: &Session, file: FileId, at: TokenIndex) -> String {
    let tokens = s.sources.lexed(file);
    let name = tokens.source().id().to_owned();
    if !at.is_valid() {
        return name;
    }
    format!("{name}:{}:{}", tokens.get_line_number_from_token_index(at) + 1, tokens.get_column_number(at))
}

pub(super) struct Lowerer {
    /// The module is for the session's VM: what it holds is declared, not defined.
    pub(super) reuse: bool,
    /// This module's number (its string globals' prefix: names unique in the session's VM).
    pub(super) module: u32,
    /// Each instance and its symbol.
    pub(super) names: FastMap<Instance, String>,
    /// The `@export` symbols given so far, and whose: two functions can't have one.
    pub(super) exported: FastMap<String, EntityId>,
    /// The `@extern` symbols declared so far: the declaration that made it, and its library.
    pub(super) externs: FastMap<String, (EntityId, String)>,
    /// The string literals' bytes, each a constant global (made at the end, at the module's level), by their bytes.
    pub(super) strings: FastMap<Vec<u8>, String>,
    /// The instances named and not lowered yet.
    pub(super) queue: VecDeque<Instance>,
    /// Each file's buffer in the IR context's `SourceRegistry`.
    pub(super) sources: FastMap<FileId, u32>,
    /// Cached concrete frontend `TypeId` -> DIL `Option<Ty>` (`None` for `()` / `never`), avoiding repeated eager sizing.
    pub(super) ir_types: FastMap<TypeId, Option<Ty>>,
    /// Stages lowering found unreached on the way (a type's header): it stops, they are run, and it starts over.
    pub(super) need: Vec<Key>,
}

impl Lowerer {
    /// The symbol of `inst`, queued for lowering the first time it is asked for: its `@export` name, or one made from its
    /// name and entity (an instance's numbered too).
    pub(super) fn name(&mut self, s: &Session, inst: Instance) -> Result<String, String> {
        if let Some(n) = self.names.get(&inst) {
            return Ok(n.clone());
        }
        // a function of another library is its symbol there; two declarations of it from one library are one
        if let Some(Header::Function(FnHeader { extern_: Some(ext), .. })) = s.entities.header(inst.f) {
            let lib = match s.entities.header(ext.library) {
                Some(Header::Library(l)) => l.clone(),
                _ => String::new(),
            };
            if let Some((other, other_lib)) = self.externs.get(&ext.symbol) {
                if *other_lib != lib {
                    let (tok, _) = s.name_of(inst.f);
                    return Err(format!(
                        "`{}` is declared from `{other_lib}` and from `{lib}` ({})",
                        ext.symbol,
                        place(s, s.entities.get(inst.f).file, tok)
                    ));
                }
                let name = self.names[&Instance { f: *other, binders: Box::new([]), ext: Box::new([]) }].clone();
                self.names.insert(inst, name.clone());
                return Ok(name);
            }
            self.externs.insert(ext.symbol.clone(), (inst.f, lib));
            self.names.insert(inst.clone(), ext.symbol.clone());
            self.queue.push_back(inst);
            return Ok(ext.symbol.clone());
        }
        if let Some(Header::Function(FnHeader { export: Some(symbol), .. })) = s.entities.header(inst.f) {
            if let Some(&other) = self.exported.get(symbol)
                && other != inst.f
            {
                let at = |e: EntityId| {
                    let (tok, _) = s.name_of(e);
                    place(s, s.entities.get(e).file, tok)
                };
                return Err(format!("two functions are exported as `@{symbol}` ({} and {})", at(other), at(inst.f)));
            }
            self.exported.insert(symbol.clone(), inst.f);
            self.names.insert(inst.clone(), symbol.clone());
            self.queue.push_back(inst);
            return Ok(symbol.clone());
        }
        let entity = s.entities.get(inst.f);
        let base: String = entity
            .name
            .map(|n| s.stores.identifiers().get(n))
            .unwrap_or_default()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let generic = !inst.binders.is_empty() || !inst.ext.is_empty();
        let name = if generic {
            // numbered for the session: the same name in every module is the same instance
            let mut loaded = s.vm.loaded();
            let next = loaded.instances.len() as u32;
            let key = (inst.f, inst.binders.clone(), inst.ext.clone());
            let n = *loaded.instances.entry(key).or_insert(next);
            format!("{base}${}${n}", inst.f.index())
        } else {
            format!("{base}${}", inst.f.index())
        };
        self.names.insert(inst.clone(), name.clone());
        self.queue.push_back(inst);
        Ok(name)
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
        // a computed argument (section 3) is a function of no parameters whose body is its expression
        let comptime = entity.kind == EntityKind::Comptime;
        let params = fx.param_types(self)?;
        let result = if comptime { fx.node_ty(self, entity.node)? } else { fx.result_type(self)? };
        let func = if comptime { entity.node } else { tree.child(entity.node, 3) };
        let body = if comptime { entity.node } else { tree.child(func, 4) };
        // the session's VM holds it already (an earlier run loaded it): declared, called by name
        if self.reuse && s.vm.made().is_some_and(|vm| vm.has_function(name)) {
            let ids = s.stores.identifiers();
            let args: Vec<(&str, Ty)> =
                h.params.iter().zip(&params).filter_map(|(p, &t)| Some((ids.get(p.name), t?))).collect();
            let returns: Vec<Ty> = result.into_iter().collect();
            b.func(name).args(&args).returns(&returns).declare();
            return Ok(());
        }
        // `@extern`: a declaration the VM (or the linker) finds in the library, called by the convention it says
        if let Some(ext) = &h.extern_ {
            let ids = s.stores.identifiers();
            let args: Vec<(&str, Ty)> = h
                .params
                .iter()
                .zip(&params)
                .filter_map(|(p, &t)| Some((ids.get(p.name), t?)))
                .collect();
            let lib = match s.entities.header(ext.library) {
                Some(Header::Library(l)) if !l.is_empty() => l.as_str(),
                // reported where the library is declared
                _ => return Err(format!("`{name}`'s library has no name")),
            };
            let source = self.source(s, file);
            fx.locate(b, source, func);
            let returns: Vec<Ty> = result.into_iter().collect();
            b.func(name)
                .args(&args)
                .returns(&returns)
                .attr("lib", Attr::str(lib))
                .attr("cc", Attr::str(ext.cc.as_str()))
                .attr("symbol", Attr::str(ext.symbol.as_str()))
                .declare();
            return Ok(());
        }
        if !comptime && !matches!(tree.kind(body), K::Block | K::ExprBody) {
            // a declaration (a compiler binding, `fn.ir`): called, not lowered here
            return Err(fx.not_yet(func, "a function with no body (a compiler binding or `fn.ir`)"));
        }
        let ids = s.stores.identifiers();
        let args: Vec<(&str, Ty)> = h
            .params
            .iter()
            .zip(&params)
            .filter_map(|(p, &t)| Some((ids.get(p.name), t?)))
            .collect();
        let source = self.source(s, file);
        let mut failed = None;
        let returns: Vec<Ty> = result.into_iter().collect();
        // the function op points at its declaration
        fx.locate(b, source, func);
        let mut f = b.func(name);
        f.args(&args).returns(&returns);
        // a body that is only IR (`= #ir { … }`, the library's operators) is that IR where it is called: always inlined
        if !comptime && fx.is_ir_only(body) {
            f.attr("inline", Attr::unit());
        }
        f.define(|b, values| {
            // each run-time parameter's value, by its place in the signature
            let mut given = values.iter().copied();
            fx.params = params.iter().map(|t| t.and_then(|_| given.next())).collect();
            let out = match tree.kind(body) {
                _ if comptime => fx.expr(self, b, source, body),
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
pub(super) struct FnCx<'a> {
    pub(super) s: &'a Session,
    pub(super) stages: &'a Stages,
    pub(super) file: FileId,
    pub(super) tree: &'a Tree,
    pub(super) tokens: &'a Tokens,
    pub(super) side: &'a Side,
    pub(super) h: &'a FnHeader,
    pub(super) inst: &'a Instance,
    pub(super) me: EntityId,
    pub(super) ext: Option<EntityId>,
    /// Each local's value, by its declaration.
    pub(super) locals: FastMap<NodeId, Value>,
    pub(super) params: Vec<Option<Value>>,
    /// The function ended (a `return`): what follows in the block is not reached.
    pub(super) done: bool,
}

impl<'a> FnCx<'a> {
    pub(super) fn not_yet(&self, n: NodeId, what: &str) -> String {
        let at = self.tree.span(n).start_index();
        format!("{what} isn't lowered yet ({})", place(self.s, self.file, at))
    }
}
