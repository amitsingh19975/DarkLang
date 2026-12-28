//! Lowering (frontend-arch.md section 10): checked bodies to DIL, through the builder, as IR (never text). A function is
//! lowered once per instance: its binders' types (`+` for `u8`), found from the arguments of each call that reaches it,
//! starting at the roots. Each instance's body is checked first (`Body`), so every node has its type and resolution in the
//! file's side table. An `#ir` snippet's IR was parsed with the file (`Tree::ir`); here it is converted where it is
//! (`Builder::ir_section`), its ops located in the `.dk` file.
//!
//! What is lowered so far: literals, locals, parameters, constants, calls and operators (overloads and instances), method
//! calls, `return`, `unsafe { }` and `#ir`. The rest says it isn't lowered yet, where it is.

mod constant;
mod control;
pub(crate) mod diagnostics;
mod dyn_;
mod expr;
mod generic;
mod invariant;
mod rewrite;
pub(crate) mod types;
pub(crate) mod typeinfo;
mod variant;
mod loc;

pub use generic::FrontendSpecializeHook;

use std::collections::VecDeque;
use std::sync::Arc;

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::source::SourceRegistry;
use dark_lang_dil::parser::passes::CLAIMS_UNREACHABLE;
use dark_lang_dil::parser::pass::PassManager;
use dark_lang_diagnostics::consumer::Consumer;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::sched::Outcome;
use crate::workspace::{CheckElim, Unproven, Verify};
use crate::session::{Frontend, Session};
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Key, Stages, UnitId};

/// What lowering made: the module, the name each root got in it, and the lowered symbol names
/// belonging purely to `std` (used by AOT 2-CGU incremental object caching).
pub struct Program {
    pub built: Built,
    pub roots: Vec<(EntityId, String)>,
    pub std_symbols: Vec<String>,
}

/// One instance of a function: its binders' types, and its extension's arguments for a member of a generic extension.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(super) struct Instance {
    pub(super) f: EntityId,
    pub(super) binders: Box<[Option<TypeId>]>,
    pub(super) const_binders: Box<[(u16, CtValue)]>,
    pub(super) ext: Box<[CtValue]>,
}

/// An instance as the session numbers it (`Loaded::instances`): its function, binders, value binders, and extension arguments.
pub(crate) type InstanceKey = (EntityId, Box<[Option<TypeId>]>, Box<[(u16, CtValue)]>, Box<[CtValue]>);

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
///
/// Uses a resumable [`LowerSession`] so already-lowered functions in the DIL [`Builder`] are preserved across
/// `LowerStop::Need` pauses rather than discarded and re-lowered.
pub fn lower(fe: &mut Frontend, roots: &[EntityId]) -> Result<Program, String> {
    let mut waves = 0usize;
    let mut session = LowerSession::new(roots, false);
    loop {
        let res = session.step(&fe.session, fe.sched.stages());
        match res {
            Ok(p) => {
                if crate::profile::is_enabled() {
                    crate::profile::record(
                        "fe.lower.fn",
                        session.fn_time,
                        vec![
                            ("fns", session.fns_lowered as u64),
                            ("resets", session.resets as u64),
                            ("waves", waves as u64),
                        ],
                    );
                    if !session.finish_time.is_zero() {
                        crate::profile::record("fe.lower.finish", session.finish_time, Vec::new());
                    }
                    if !session.ctx_time.is_zero() {
                        crate::profile::record("fe.lower.thread_context", session.ctx_time, Vec::new());
                    }
                }
                return Ok(p);
            }
            Err(LowerStop::Fail(e)) => return Err(e),
            Err(LowerStop::Need(keys)) => {
                waves += 1;
                let out = fe.run(&keys);
                if !matches!(out, Outcome::Done) {
                    return Err("lowering waits on a stage that can't be reached".to_owned());
                }
            }
        }
    }
}

/// The functions of `files` that are proved whether or not anything calls them (none unless `verify_unused`): they are lowered
/// with the roots.
pub fn proof_roots(fe: &Frontend, files: &[FileId]) -> Vec<EntityId> {
    let (verify, unused) = (fe.session.build.verify, fe.session.build.verify_unused);
    functions_of(fe, files)
        .filter(|&e| {
            unused && matches!(fe.session.entities.header(e), Some(Header::Function(h)) if match verify {
                Verify::Contracts => h.has_contract,
                Verify::All => h.is_plain && !h.is_test,
                Verify::Off => false,
            })
        })
        .collect()
}

fn functions_of<'a>(fe: &'a Frontend, files: &'a [FileId]) -> impl Iterator<Item = EntityId> + 'a {
    (0..fe.session.entities.len()).map(|i| EntityId::new(i as i32)).filter(move |&e| {
        let entity = fe.session.entities.get(e);
        files.contains(&entity.file) && matches!(entity.kind, EntityKind::Function(_))
    })
}

/// The proofs of a check, which builds nothing: what `main` and the exported functions of `program` reach is lowered and proved,
/// where there is anything to prove.
pub fn prove(fe: &mut Frontend, program: FileId, files: &[FileId]) -> Result<(), String> {
    if fe.session.build.verify == Verify::Off || (fe.session.build.verify == Verify::Contracts && !fe.has_proofs()) {
        return Ok(());
    }
    let mut roots = proof_roots(fe, files);
    let reached: Vec<EntityId> = functions_of(fe, &[program])
        .filter(|&e| {
            let name = fe.session.entities.get(e).name;
            name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
                || matches!(fe.session.entities.header(e), Some(Header::Function(h)) if h.export.is_some())
        })
        .filter(|e| !roots.contains(e))
        .collect();
    roots.extend(reached);
    if roots.is_empty() {
        return Ok(());
    }
    lower(fe, &roots).map(|_| ())
}

/// Reports (E357) every use of the context, in a contextless function written in `file`, where there is none. That is
/// found on the lowered code, so a check that builds nothing calls this: it lowers those functions and what they call, and
/// does nothing for a file with none. The program must have checked cleanly.
pub fn check_context_use(fe: &mut Frontend, file: FileId) -> Result<(), String> {
    let contextless: Vec<EntityId> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && matches!(
                    fe.session.entities.header(e),
                    Some(Header::Function(h))
                        if !h.has_generic_params && (h.contextless || h.export.as_ref().is_some_and(|x| x.cc != "dark"))
                )
        })
        .collect();
    if contextless.is_empty() {
        return Ok(());
    }
    lower(fe, &contextless).map(|_| ())
}

/// Whether `stage` of `unit` is reached: none when it is, the keys to run when it isn't yet, a failure when it failed
/// (`what` says what failed, at `e`). Uses a single atomic load via `Stages::check_stage`.
fn reached(s: &Session, stages: &Stages, e: EntityId, stage: EntityStage, what: &str) -> Result<(), LowerStop> {
    match stages.check_stage(UnitId::Entity(e), stage) {
        Ok(()) => Ok(()),
        Err(Some(key)) => Err(LowerStop::Need(vec![key])),
        Err(None) => {
            let (at, name) = s.name_of(e);
            Err(LowerStop::Fail(format!("`{name}` can't be lowered: {what} ({})", place(s, s.entities.get(e).file, at))))
        }
    }
}

#[inline]
fn push_unique(dst: &mut Vec<Key>, keys: impl IntoIterator<Item = Key>) {
    for k in keys {
        if !dst.contains(&k) {
            dst.push(k);
        }
    }
}

/// Resumable lowering session: preserves the DIL [`Builder`] and [`Lowerer`] across `LowerStop::Need` waits so
/// functions already lowered are never discarded, and batches all missing callee/type keys per wave.
pub struct LowerSession {
    roots: Vec<EntityId>,
    reuse: bool,
    started: bool,
    /// Snapshot of `s.comptime_runs` when `reuse` is true; if another `RunTask` loads into `s.vm` while parked,
    /// reset so newly-loaded functions are declared rather than re-defined.
    vm_epoch: u64,
    named_roots: Vec<(EntityId, String)>,
    builder: Option<Builder>,
    lw: Option<Box<Lowerer>>,
    deferred: VecDeque<usize>,
    fns_lowered: usize,
    resets: usize,
    fn_time: std::time::Duration,
    finish_time: std::time::Duration,
    ctx_time: std::time::Duration,
}

impl LowerSession {
    pub fn new(roots: &[EntityId], into_session_vm: bool) -> Self {
        LowerSession {
            roots: roots.to_vec(),
            reuse: into_session_vm,
            started: false,
            vm_epoch: 0,
            named_roots: Vec::new(),
            builder: None,
            lw: None,
            deferred: VecDeque::new(),
            fns_lowered: 0,
            resets: 0,
            fn_time: std::time::Duration::ZERO,
            finish_time: std::time::Duration::ZERO,
            ctx_time: std::time::Duration::ZERO,
        }
    }

    fn reset(&mut self) {
        self.started = false;
        self.named_roots.clear();
        self.builder = None;
        self.lw = None;
        self.deferred.clear();
    }

    /// Advances lowering until complete, failed, or waiting on a batch of unreached stages.
    pub fn step(&mut self, s: &Session, stages: &Stages) -> Result<Program, LowerStop> {
        if self.started && self.reuse && self.vm_epoch != s.vm_epoch {
            self.reset();
        }
        if !self.started {
            // the roots' headers first: an `@export` there names them
            let mut need = Vec::new();
            for &r in &self.roots {
                match reached(s, stages, r, EntityStage::Header, "its signature didn't check") {
                    Err(LowerStop::Need(k)) => push_unique(&mut need, k),
                    other => other?,
                }
            }
            if !need.is_empty() {
                return Err(LowerStop::Need(need));
            }
            let ctx = s.vm.context().clone();
            let b = Builder::with_context(ctx);
            // only modules of the compile-time VM share a namespace; a module built for output stands alone
            let module = if self.reuse { s.vm.loaded().modules.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 } else { 0 };
            let mut lw = Box::new(Lowerer {
                reuse: self.reuse,
                module,
                instances: Vec::new(),
                instance_callers: Vec::new(),
                current_caller_file: None,
                names: FastMap::default(),
                ordinals: FastMap::default(),
                fn_sigs: FastMap::default(),
                exported: FastMap::default(),
                externs: FastMap::default(),
                strings: FastMap::default(),
                locs: loc::Locs::default(),
                globals: Vec::new(),
                static_globals: FastMap::default(),
                runtime_globals: FastSet::default(),
                const_globals: FastMap::default(),
                outlined_helpers: FastMap::default(),
                arenas: FastMap::default(),
                vtables: FastMap::default(),
                type_infos: FastMap::default(),
                next_type_info: 0,
                type_details: FastMap::default(),
                drop_thunks: FastMap::default(),
                drop_glues: FastMap::default(),
                value_drops: FastMap::default(),
                pending_drop_glues: Vec::new(),
                next_drop_glue: 0,
                dyn_thunks: FastMap::default(),
                pending_thunks: Vec::new(),
                fn_wrappers: FastMap::default(),
                pending_fn_wrappers: Vec::new(),
                c_wrappers: FastMap::default(),
                pending_c_wrappers: Vec::new(),
                ct_host_decls: FastSet::default(),
                pending_ct_hosts: Vec::new(),
                private_fns: FastSet::default(),
                gpu_run_closures: FastSet::default(),
                gpu_rt_demanded: false,
                has_dil_generics: false,
                root_entities: self.roots.iter().copied().collect(),
                queue: VecDeque::new(),
                sources: FastMap::default(),
                ir_types: FastMap::default(),
                enum_layouts: FastMap::default(),
                some_fn_layouts: FastMap::default(),
                empty_ty: None,
                next_capture: 0,
                need: Vec::new(),
                unchecked: Vec::new(),
            });
            let mut named_roots = Vec::with_capacity(self.roots.len());
            for &r in &self.roots {
                let inst = if s.entities.get(r).kind == EntityKind::Instance
                    && let Some(of) = s.entities.instance_of(r)
                {
                    Instance {
                        // a `#run` instance is lowered as its own function, with its function instance's binders
                        f: if of.run.is_some() { r } else { of.f },
                        binders: of.binders.clone(),
                        const_binders: of.const_binders.clone(),
                        ext: of.ext.clone(),
                    }
                } else {
                    Instance { f: r, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) }
                };
                let name = if s.entities.is_computed(r) {
                    let name = format!("comptime${}", r.index());
                    lw.push_instance(inst, name.clone());
                    name
                } else {
                    lw.name(s, inst)?
                };
                named_roots.push((r, name));
            }
            self.named_roots = named_roots;
            self.builder = Some(b);
            self.lw = Some(lw);
            self.vm_epoch = s.vm_epoch;
            self.started = true;
        }

        let b = self.builder.as_mut().expect("started builder");
        let lw = self.lw.as_mut().expect("started lowerer");
        // Re-enqueue instances deferred from an earlier wave.
        while let Some(id) = self.deferred.pop_front() {
            lw.queue.push_back(id);
        }
        let mut missing = Vec::new();
        loop {
            // Instances are lowered strictly in queue order: the order they are emitted in (and the numbers their strings and vtables get)
            // is then the same whichever parallel task finished first. One that is not ready stops the queue, and everything behind it
            // waits with it.
            'queue: while let Some(id) = lw.queue.pop_front() {
                let (inst, name) = lw.instances[id].clone();
                // its body checked (an instance's with its arguments) and desugared: every node typed and resolved
                let body = body_of(s, stages, &inst, lw.instance_callers[id]);
                match reached(s, stages, body, EntityStage::Desugared, "its body didn't check") {
                    Ok(()) => {}
                    Err(LowerStop::Need(k)) => {
                        push_unique(&mut missing, k);
                        self.deferred.push_back(id);
                        break 'queue;
                    }
                    Err(e) => return Err(e),
                }
                // Pre-discover non-generic direct callees from the desugared body so missing callees
                // batch into the same `fe.run` wave even if `lw.function` defers on a type size wait.
                if let Some(Ok(core)) = s.cores.get(&body) {
                    for node in &core.nodes {
                        if let crate::desugar::core::Kind::Call { f, .. } = node.kind {
                            let is_plain_fn = match s.entities.get(f).kind {
                                EntityKind::Instance => true,
                                EntityKind::Function(_) => matches!(
                                    s.entities.header(f),
                                    Some(Header::Function(h)) if !h.has_generic_params && h.extern_.is_none()
                                ),
                                _ => false,
                            };
                            if is_plain_fn {
                                if let Err(Some(k)) = stages.check_stage(UnitId::Entity(f), EntityStage::Desugared) {
                                    push_unique(&mut missing, [k]);
                                }
                            }
                        }
                    }
                }
                // a function of another library: its library's name too
                if let Some(Header::Function(FnHeader { extern_: Some(crate::types::header::Extern { library: Some(library), .. }), .. })) = s.entities.header(inst.f) {
                    match reached(s, stages, *library, EntityStage::Header, "its library didn't check") {
                        Ok(()) => {}
                        Err(LowerStop::Need(k)) => {
                            push_unique(&mut missing, k);
                            self.deferred.push_back(id);
                            break 'queue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if s.has_any_explicit_drop.load(std::sync::atomic::Ordering::Relaxed)
                    && (!inst.binders.is_empty() || !inst.ext.is_empty())
                    && s.well_known.mem_forget != Some(inst.f)
                {
                    let has_linear = inst
                        .binders
                        .iter()
                        .flatten()
                        .copied()
                        .chain(inst.ext.iter().filter_map(|v| match v {
                            CtValue::Type(t) => Some(*t),
                            _ => None,
                        }))
                        .any(|ty| crate::types::layout::has_explicit_drop_ty(s, stages, ty).unwrap_or(false));
                    if has_linear {
                        let ext_owner = s.entities.get(inst.f).owner;
                        let sub = crate::check::modes::LinearSubst {
                            fn_owner: (!inst.binders.is_empty()).then_some(inst.f),
                            fn_args: inst
                                .binders
                                .iter()
                                .map(|b| CtValue::Type(b.unwrap_or_else(|| s.types.error())))
                                .collect(),
                            ext_owner: (!inst.ext.is_empty()).then_some(ext_owner).flatten(),
                            ext_args: inst.ext.iter().cloned().collect(),
                        };
                        let mut visited = FastSet::default();
                        match crate::check::modes::check_linear_instance(s, stages, inst.f, &sub, None, &mut visited) {
                            Ok(errs) if !errs.is_empty() => {
                                let e = &errs[0];
                                let who = e
                                    .target
                                    .as_deref()
                                    .map(|t| format!("`{t}` "))
                                    .unwrap_or_default();
                                return Err(LowerStop::Fail(format!(
                                    "linear value {who}of type `{}` {} without being explicitly consumed (in generic instantiation `{name}`): {}",
                                    e.ty_str,
                                    e.reason,
                                    e.help.to_plain_string()
                                )));
                            }
                            Ok(_) => {}
                            Err(ks) => {
                                push_unique(&mut missing, ks);
                                self.deferred.push_back(id);
                                break 'queue;
                            }
                        }
                    }
                }
                let tf = std::time::Instant::now();
                let prev_cf = lw.current_caller_file;
                lw.current_caller_file = Some(s.entities.instance_call_site(body).unwrap_or(s.entities.get(body).file));
                let fn_res = lw.function(s, stages, b, &inst, body, &name);
                lw.current_caller_file = prev_cf;
                self.fn_time += tf.elapsed();
                match fn_res {
                    Ok(()) => {
                        self.fns_lowered += 1;
                    }
                    Err(FnFail::NeedBeforeEmit) => {
                        push_unique(&mut missing, lw.need.drain(..));
                        self.deferred.push_back(id);
                        break 'queue;
                    }
                    Err(FnFail::NeedDuringEmit) => {
                        // Rare fallback (e.g. an `#ir` type binding waiting on a header): discard partial IR cleanly.
                        push_unique(&mut missing, lw.need.drain(..));
                        self.resets += 1;
                        self.reset();
                        return Err(LowerStop::Need(missing));
                    }
                    Err(FnFail::Fail(e)) => return Err(LowerStop::Fail(e)),
                }
            }
            if !missing.is_empty() {
                // what waits behind the one that stopped the queue: asked for now, so that one wave builds them all
                while let Some(id) = lw.queue.pop_front() {
                    let body = body_of(s, stages, &lw.instances[id].0, lw.instance_callers[id]);
                    match stages.check_stage(UnitId::Entity(body), EntityStage::Desugared) {
                        Err(Some(k)) => push_unique(&mut missing, [k]),
                        Ok(()) => {
                            if let Some(Ok(core)) = s.cores.get(&body) {
                                for node in &core.nodes {
                                    if let crate::desugar::core::Kind::Call { f, .. } = node.kind {
                                        let is_plain_fn = match s.entities.get(f).kind {
                                            EntityKind::Instance => true,
                                            EntityKind::Function(_) => matches!(
                                                s.entities.header(f),
                                                Some(Header::Function(h))
                                                    if !h.has_generic_params && h.extern_.is_none()
                                            ),
                                            _ => false,
                                        };
                                        if is_plain_fn
                                            && let Err(Some(k)) = stages
                                                .check_stage(UnitId::Entity(f), EntityStage::Desugared)
                                        {
                                            push_unique(&mut missing, [k]);
                                        }
                                    }
                                }
                            }
                        }
                        Err(None) => {}
                    }
                    self.deferred.push_back(id);
                }
                return Err(LowerStop::Need(missing));
            }
            // Demand-lower RHS target callees (e.g. `binarySearch`, `mapInPlace`, `sincos`) for active `rewrite` rules.
            if !rewrite::demand_rhs_callees(s, stages, lw)?
                && !lw.demand_default_context(s, self.reuse)?
                && !lw.demand_gpu_rt(s, b, self.reuse)?
            {
                break;
            }
        }
        // the library symbols named before their library was known: check all headers before mutating `unchecked`
        for &e in &lw.unchecked {
            if let Some(Header::Function(FnHeader { extern_: Some(crate::types::header::Extern { library: Some(library), .. }), .. })) = s.entities.header(e) {
                match reached(s, stages, *library, EntityStage::Header, "its library didn't check") {
                    Ok(()) => {}
                    Err(LowerStop::Need(k)) => push_unique(&mut missing, k),
                    Err(e) => return Err(e),
                }
            }
        }
        if !missing.is_empty() {
            return Err(LowerStop::Need(missing));
        }
        for e in std::mem::take(&mut lw.unchecked) {
            lw.agrees(s, e)?;
        }
        let mut b = self.builder.take().expect("builder");
        let mut lw = self.lw.take().expect("lowerer");
        let named_roots = std::mem::take(&mut self.named_roots);
        self.started = false;
        // Recursive drop-glue functions (`(!llvm.ptr) -> ()`) for structs, enums, tuples, arrays, and `@drop`
        let drop_glues = std::mem::take(&mut lw.pending_drop_glues);
        for plan in &drop_glues {
            typeinfo::emit_drop_glue(s, stages, &mut lw, &mut b, plan).map_err(LowerStop::Fail)?;
        }
        let mut value_drops: Vec<(String, (String, Ty))> = std::mem::take(&mut lw.value_drops).into_iter().collect();
        value_drops.sort_by(|a, b| a.0.cmp(&b.0));
        for (glue, (sym, ty)) in &value_drops {
            typeinfo::emit_value_drop(&mut b, sym, glue, *ty);
        }
        // Erased dynamic-dispatch thunks referenced by vtable relocations or `Witness.method`
        for thunk in &lw.pending_thunks {
            thunk.emit(&mut b);
        }
        // Closure-ABI wrappers for plain functions / witness methods taking a leading `%env: !llvm.ptr`
        for w in &lw.pending_fn_wrappers {
            w.emit(&mut b);
        }
        // Thin C (`cc = "c"`) callback trampolines with no `%env` argument
        for w in &lw.pending_c_wrappers {
            w.emit(&mut b);
        }
        // Zero-FFI compile-time VM host intrinsic declarations (`@__ct_*`)
        for (sym, inputs, ret) in &lw.pending_ct_hosts {
            let names: smallvec::SmallVec<[String; 4]> = (0..inputs.len()).map(|i| format!("a{i}")).collect();
            let args: smallvec::SmallVec<[(&str, Ty); 4]> =
                names.iter().zip(inputs.iter()).map(|(n, &t)| (n.as_str(), t)).collect();
            let rets: smallvec::SmallVec<[Ty; 1]> = (*ret).into_iter().collect();
            let mut f = b.func(sym.as_ref());
            f.private().args(&args).returns(&rets);
            f.declare();
        }
        // High-level algebraic rewrite rules & `@fact` declarations for `hl-egraph`
        rewrite::emit_rewrites(s, &lw, &mut b);
        // the places `Loc`s name, for what the program reads of them (their file names are strings, added next)
        loc::emit(s, &mut lw).map_err(LowerStop::Fail)?;
        // what the context needs, read before the lowerer's tables are taken apart
        // at compile time a module is added to those before it, which may read the context though it does not
        if self.reuse && lw.current_context_is_read(s) {
            s.context_read_at_compile_time.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let context = lw.context_is_needed(s, self.reuse).then(|| lw.default_context_name(s));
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
            let mut op = b
                .op("llvm.mlir.global")
                .symbol(&name)
                .attr("global_type", Attr::ty(array))
                .attr("constant", Attr::unit())
                .attr("value", Attr::DenseInts(tensor, data));
            if !lw.reuse {
                op = op.attr("linkage", Attr::str("private"));
            }
            op.build();
        }
        // relocatable compile-time constant blobs (snapshotted `#run` pointer arenas and non-byte slices)
        let i64_ty = b.i64();
        for g in lw.globals {
            let n = g.bytes.len().max(g.align as usize).max(1);
            let ctx = s.vm.context();
            let array = Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Array {
                elem: i8.ir(),
                len: dark_lang_dil::parser::ir::types::Dim::Fixed(n as u64),
            }));
            let tensor = b.tensor(&[n as i64], i8);
            let mut data: Vec<i64> = g.bytes.iter().map(|&c| i64::from(c as i8)).collect();
            data.resize(n, 0);
            let mut op = b
                .op("llvm.mlir.global")
                .symbol(&g.name)
                .attr("global_type", Attr::ty(array))
                .attr("value", Attr::DenseInts(tensor, data));
            if g.constant {
                op = op.attr("constant", Attr::unit());
            }
            if g.thread_local {
                op = op.attr("thread_local", Attr::unit());
            }
            // the standard library's own: what it keeps there it takes out again, so it is not held to what outlives a local
            if lw.runtime_globals.contains(&g.name) {
                op = op.attr("runtime", Attr::unit());
            }
            if g.align > 1 {
                op = op.attr("alignment", Attr::TypedInt(i64::from(g.align).into(), i64_ty));
            }
            if let Some(marks) = &g.thread {
                op = op.attr("thread", Attr::str(marks));
            }
            if let Some(tr) = &g.vtable_trait {
                op = op
                    .attr("linkage", Attr::str("private"))
                    .attr("vtable_trait", Attr::str(tr));
            } else if !lw.reuse {
                op = op.attr("linkage", Attr::str("private"));
            }
            if !g.relocs.is_empty() {
                let relocs: Vec<Attr> = g
                    .relocs
                    .into_iter()
                    .map(|(offset, sym, addend)| {
                        Attr::Dict(vec![
                            ("offset".to_owned(), Attr::TypedInt(i64::from(offset).into(), i64_ty)),
                            ("symbol".to_owned(), Attr::sym(sym)),
                            ("addend".to_owned(), Attr::TypedInt(addend.into(), i64_ty)),
                        ])
                    })
                    .collect();
                op = op.attr("relocs", Attr::List(relocs));
            }
            op.build();
        }
        let gpu_rt_file = s.well_known.gpu_rt.first().map(|&(rt, _)| s.entities.get(rt).file);
        if lw.gpu_rt_demanded
            || gpu_rt_file.is_some_and(|f| lw.names.keys().any(|i| s.entities.get(i.f).file == f))
        {
            let state_arr = Ty::from_ir(s.vm.context().intern_type(
                dark_lang_dil::parser::ir::types::Type::Array {
                    elem: i8.ir(),
                    len: dark_lang_dil::parser::ir::types::Dim::Fixed(8),
                },
            ));
            let state_tensor = b.tensor(&[8], i8);
            b.op("llvm.mlir.global")
                .symbol("__dark_gpu_rt_state")
                .attr("global_type", Attr::ty(state_arr))
                .attr("value", Attr::DenseInts(state_tensor, vec![0; 8]))
                .attr("alignment", Attr::TypedInt(8i64.into(), i64_ty))
                .attr("linkage", Attr::str("internal"))
                .build();
        }
        // a program that reads the context has it passed along; the entry points start with the default one
        if context.is_some() {
            let ptr = b.ptr();
            let mut f = b.func(dil_context::CURRENT);
            f.private().returns(&[ptr]);
            f.declare();
            let mut f = b.func(dil_context::SET);
            f.private().args(&[("ctx", ptr)]);
            f.declare();
            if self.reuse {
                let mut f = b.func(dil_context::GET_CELL);
                f.private().returns(&[ptr]);
                f.declare();
                let mut f = b.func(dil_context::SET_CELL);
                f.private().args(&[("ctx", ptr)]);
                f.declare();
                let mut f = b.func(dil_context::CELL_OR);
                f.private().args(&[("own", ptr)]).returns(&[ptr]);
                f.declare();
            }
        }
        let tfin = std::time::Instant::now();
        let mut built = b.finish().map_err(|e| {
            // what an instance's check refused leaves a hole in the IR: the report above is the error, not the hole
            LowerStop::Fail(if s.errors.seen_error() {
                "stopped at the errors above".to_owned()
            } else {
                format!("the lowered IR is wrong (a lowering bug):\n{e}")
            })
        })?;
        self.finish_time += tfin.elapsed();
        if let Some(default) = &context {
            let roots = named_roots.iter().map(|(_, name)| name.clone()).collect();
            let pass = dil_context::ThreadContextPass { roots, default: default.clone(), ambient: self.reuse };
            built.module.ownership_checked = check_before_split(&built, pass, &s.consumer).map_err(LowerStop::Fail)?;
        }
        // on the lowered code as written: before anything is added to it or optimized
        if s.build.verify != Verify::Off {
            let all = s.build.verify == Verify::All;
            let functions = {
                lw.names
                    .iter()
                    .filter(|(inst, _)| {
                        let package = s.sources.get(s.entities.get(inst.f).file).package;
                        Some(package) != s.workspace.std
                            && Some(package) != s.workspace.core
                            && matches!(s.entities.header(inst.f), Some(Header::Function(h)) if if all { !h.is_test } else { h.has_contract })
                    })
                    .map(|(_, symbol)| symbol.clone())
                    .collect()
            };
            verify_contracts(&mut built, functions, s.build.proof_cache.clone(), s.build.verify_report, &s.consumer).map_err(LowerStop::Fail)?;
        }
        // every check is written into the IR; the ones this build leaves out go now, after any proofs of them
        if !s.build.safety_checks || !s.build.keeps_debug_checks() || !s.build.contracts {
            let pass = dark_lang_dil::parser::passes::StripChecksPass {
                safety: !s.build.safety_checks,
                keep_debug: s.build.keeps_debug_checks(),
                contracts: !s.build.contracts,
            };
            strip_checks(&mut built, pass, &s.consumer).map_err(LowerStop::Fail)?;
        }
        // of the checks that stay, the ones that cannot fail (after stripping: a check left out says nothing)
        if s.build.check_elim != CheckElim::Off || s.build.unproven != Unproven::Ignore {
            // (the backend does it, after it has checked ownership: the code is not as written any more)
            built.module.check_elim = Some(s.build.check_elim == CheckElim::Trap);
            built.module.unproven = (s.build.unproven != Unproven::Ignore).then_some(s.build.unproven == Unproven::Error);
        }
        coro_split(&mut built, &s.consumer).map_err(LowerStop::Fail)?;
        if let Some(default) = context {
            let tctx = std::time::Instant::now();
            let roots = named_roots.iter().map(|(_, name)| name.clone()).collect();
            let pass = dil_context::ThreadContextPass { roots, default, ambient: self.reuse };
            thread_context(&mut built, pass, &s.consumer).map_err(LowerStop::Fail)?;
            self.ctx_time += tctx.elapsed();
        }
        if !lw.gpu_run_closures.is_empty() {
            gpu_schedule(&mut built, &s.consumer).map_err(LowerStop::Fail)?;
        }
        if lw.has_dil_generics {
            dark_lang_dil::parser::dialects::generic::register_specialize_hook(
                &built.ctx,
                Arc::new(generic::FrontendSpecializeHook::new()),
            );
        }
        let std_symbols: Vec<String> = if let Some(std_pkg) = s.workspace.std {
            let mut syms = Vec::new();
            for (inst, sym) in &lw.names {
                let file = s.entities.get(inst.f).file;
                let pkg = s.sources.get(file).package;
                if pkg != std_pkg && Some(pkg) != s.workspace.core {
                    continue;
                }
                // Exclude `std` generics instantiated with non-`std` nominal types (e.g. `runApp(AppState)`)
                // so editing app types does not invalidate the cached `std` CGU.
                let has_non_std_arg = inst.binders.iter().flatten().any(|&ty| {
                    matches!(s.types.get(ty), crate::types::ty::Type::Nominal { entity, .. }
                        if {
                            let ep = s.sources.get(s.entities.get(*entity).file).package;
                            ep != std_pkg && Some(ep) != s.workspace.core
                        })
                });
                if !has_non_std_arg {
                    syms.push(sym.clone());
                }
            }
            syms.sort();
            syms
        } else {
            Vec::new()
        };
        Ok(Program { built, roots: named_roots, std_symbols })
    }
}

/// One-shot lowering without running the scheduler; prefer [`LowerSession`] when resuming across `Need` waits.
pub fn lower_in(s: &Session, stages: &Stages, roots: &[EntityId], into_session_vm: bool) -> Result<Program, LowerStop> {
    LowerSession::new(roots, into_session_vm).step(s, stages)
}

enum FnFail {
    /// A type header was unreached before emitting any DIL ops into the builder; safe to defer without restarting.
    NeedBeforeEmit,
    /// A type header was unreached mid-body after ops were emitted; caller must restart cleanly.
    NeedDuringEmit,
    Fail(String),
}

/// The pass that hands the context along, and what it names.
mod dil_context {
    pub(super) use dark_lang_dil::parser::passes::ThreadContextPass;
    pub(super) use dark_lang_dil::parser::passes::{CELL_OR, GET_CELL, SET_CELL};

    /// The call that reads the context (see the pass).
    pub(super) const CURRENT: &str = "dark_context";
    /// The call that makes another context the current one.
    pub(super) const SET: &str = "dark_context_set";
}

/// Runs `shaped-schedule` (with `inline` + `sroa` + `mem2reg` + `loop-raise` ahead of it)
/// whenever a module contains `gpu.run { ... }` (`schedule = "gpu"`) scopes, so normal `for`,
/// `IndexIterator`, `for.parallel`, and chained helper calls fuse and offload to `gpu.launch`.
fn gpu_schedule(built: &mut Built, consumer: &Arc<dyn Consumer>) -> Result<(), String> {
    use dark_lang_dil::parser::ir::attr::AttrValue;
    // Mark helpers directly called from `schedule = "gpu"` closures as `alwaysinline` so
    // chained procedural calls (e.g. `scale(&xs, 3.0); addBias(&xs, 1.0)`) inline into the
    // `gpu.run` closure and expose their `affine.for` loops for fusion and GPU offload.
    {
        let root = built.module.root;
        if let Some(&reg) = built.module.op(root).regions.first()
            && let Some(&blk) = built.module.region(reg).blocks.first()
        {
            let mut gpu_callees: FastSet<String> = FastSet::default();
            let mut func_ops: FastMap<String, dark_lang_dil::parser::ir::ids::OpId> = FastMap::default();
            let sk = built.module.attr_key("schedule");
            let symk = built.module.attr_key("sym_name");
            let calleek = built.module.attr_key("callee");
            for fop in built.module.block_ops(blk) {
                if built.module.get_string(built.module.op(fop).name) != "func.func" {
                    continue;
                }
                if let Some(AttrValue::Dict(items, _)) = built.ctx.get_attr(built.module.op(fop).attrs) {
                    if let Some((_, av)) = items.iter().find(|(k, _)| *k == symk)
                        && let Some(AttrValue::Str(sid, _)) = built.ctx.get_attr(*av)
                    {
                        func_ops.insert(built.module.get_string(*sid).to_owned(), fop);
                    }
                    let is_gpu = items.iter().find(|(k, _)| *k == sk).is_some_and(|(_, av)| {
                        matches!(built.ctx.get_attr(*av), Some(AttrValue::Str(s, _)) if built.module.get_string(*s) == "gpu")
                    });
                    if is_gpu {
                        for op in dark_lang_dil::parser::ir::walk::ops_under(&built.module, fop) {
                            if built.module.get_string(built.module.op(op).name) == "func.call"
                                && let Some(AttrValue::Dict(citems, _)) = built.ctx.get_attr(built.module.op(op).attrs)
                                && let Some((_, cav)) = citems.iter().find(|(k, _)| *k == calleek)
                                && let Some(AttrValue::SymbolRef(path, _)) = built.ctx.get_attr(*cav)
                                && let Some(id) = path.last()
                            {
                                gpu_callees.insert(built.module.get_ident(*id).to_owned());
                            }
                        }
                    }
                }
            }
            let ai_key = built.module.attr_key("alwaysinline");
            let ni_key = built.module.attr_key("noinline");
            let unit_attr = built.ctx.intern_attr(AttrValue::Unit(
                dark_lang_dil::parser::ir::loc::TokenSpanIndex::INVALID,
            ));
            for name in gpu_callees {
                if let Some(&fop) = func_ops.get(&name)
                    && !built.module.op(fop).regions.is_empty()
                {
                    if let Some(AttrValue::Dict(items, span)) = built.ctx.get_attr(built.module.op(fop).attrs) {
                        if items.iter().any(|(k, _)| *k == ai_key || *k == ni_key) {
                            continue;
                        }
                        let mut new_items = items.clone();
                        new_items.push((ai_key, unit_attr));
                        let new_dict = built.ctx.intern_attr(AttrValue::Dict(new_items, *span));
                        built.module.op_mut(fop).attrs = new_dict;
                    }
                }
            }
        }
    }

    let codes = dark_lang_diagnostics::code_registry();
    let mut reg = dark_lang_dil::parser::pass::PassRegistry::new();
    dark_lang_dil::parser::passes::register_standard(&mut reg);
    let pipeline = dark_lang_dil::parser::pass::Pipeline::parse(
        "inline, simplify-cfg, simplify, sroa, mem2reg, licm-early, speculate-guards, vrp, simplify-cfg, simplify, loop-raise, shaped-schedule",
        &reg,
    )
    .map_err(|e| format!("gpu_schedule pipeline: {e:?}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline);
    manager
        .run(&built.ctx, &mut built.module, consumer, &codes)
        .map_err(|_| "gpu_schedule pass failed".to_string())?;
    Ok(())
}

/// Checks ownership, loans and regions while coroutines are whole: split, a coroutine's values and its context live in its frame,
/// which the checker does not follow. Done on a copy, threaded as the program itself will be.
fn check_before_split(built: &Built, pass: dil_context::ThreadContextPass, consumer: &Arc<dyn Consumer>) -> Result<bool, String> {
    // the async runtime's hooks are there when functions may be split to suspend; a generator says `coro.yield`
    let suspends = built.module.ops.iter().any(|(_, op)| {
        let name = built.module.get_string(op.name);
        name == "coro.yield" || (name == "func.func" && built.module.get_ident(op.sym_name) == "dark_async_push_frame")
    });
    if !suspends || pass.ambient {
        return Ok(false);
    }
    let mut module = built.module.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(pass);
    manager.add(dark_lang_dil::parser::passes::OwnershipVerifyPass::default());
    manager
        .run(&built.ctx, &mut module, consumer, &codes)
        .map(|_| true)
        .map_err(|_| "a thread or task is started with a context it may not be given".to_owned())
}

/// Proves the functions named.
fn verify_contracts(built: &mut Built, functions: Vec<String>, cache: Option<std::path::PathBuf>, report: bool, consumer: &Arc<dyn Consumer>) -> Result<(), String> {
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(dark_lang_dil::parser::passes::VerifyContractsPass { functions: Some(functions), cache, report });
    manager
        .run(&built.ctx, &mut built.module, consumer, &codes)
        .map(|_| ())
        .map_err(|_| "the proofs failed".to_owned())
}

/// Takes out the checks that were emitted only to be proved.
fn strip_checks(built: &mut Built, pass: dark_lang_dil::parser::passes::StripChecksPass, consumer: &Arc<dyn Consumer>) -> Result<(), String> {
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(pass);
    manager
        .run(&built.ctx, &mut built.module, consumer, &codes)
        .map(|_| ())
        .map_err(|_| "failed to take the proved checks out".to_owned())
}

/// Splits any stackless coroutine/generator functions (`coro.yield`) into `cf.switch` state
/// machines before context threading and VM/MLIR lowering. Fast-path no-op when no coroutines exist.
fn coro_split(built: &mut Built, consumer: &Arc<dyn Consumer>) -> Result<(), String> {
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(dark_lang_dil::parser::passes::CoroSplitPass {
        annotate_effects: true,
        split_async: true,
    });
    manager
        .run(&built.ctx, &mut built.module, consumer, &codes)
        .map(|_| ())
        .map_err(|_| "failed to lower coroutine state machine".to_owned())
}

/// Hands the context along. What it reports, a use of the context where there is none, is the program's mistake and goes
/// where the program's other diagnostics go.
fn thread_context(built: &mut Built, pass: dil_context::ThreadContextPass, consumer: &Arc<dyn Consumer>) -> Result<(), String> {
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = PassManager::new();
    manager.add(pass);
    manager
        .run(&built.ctx, &mut built.module, consumer, &codes)
        .map(|_| ())
        .map_err(|_| "the context is used where there is none".to_owned())
}

impl Lowerer {
    fn current_context_is_read(&self, s: &Session) -> bool {
        s.well_known.context_current.is_some_and(|f| self.names.keys().any(|i| i.f == f))
    }

    fn context_is_needed(&self, s: &Session, comptime: bool) -> bool {
        self.current_context_is_read(s) || (comptime && s.context_read_at_compile_time.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn default_context_instance(s: &Session) -> Option<Instance> {
        let f = s.well_known.context_default?;
        Some(Instance { f, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) })
    }

    /// Has `Context.default` lowered too, once something reads the context. Whether it was queued now.
    fn demand_default_context(&mut self, s: &Session, comptime: bool) -> Result<bool, String> {
        match Self::default_context_instance(s) {
            Some(inst) if self.context_is_needed(s, comptime) && !self.names.contains_key(&inst) => {
                self.name(s, inst)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Lazily enqueues the stdlib GPU runtime hooks (`std/gpu/rt.dk`) only when the lowered module
    /// actually emits `gpu.*` or `linalg.*` operations (avoiding compiling the GPU runtime for CPU-only programs).
    fn demand_gpu_rt(&mut self, s: &Session, b: &Builder, comptime: bool) -> Result<bool, String> {
        if comptime || self.gpu_rt_demanded || s.well_known.gpu_rt.is_empty() {
            return Ok(false);
        }
        let m = b.module();
        let gpu_rt_file = s.well_known.gpu_rt.first().map(|&(rt, _)| s.entities.get(rt).file);
        let needs_gpu = !self.gpu_run_closures.is_empty()
            || gpu_rt_file.is_some_and(|f| self.names.keys().any(|i| s.entities.get(i.f).file == f))
            || m.ops.iter().any(|(id, _)| {
                let name = m.op_name(id);
                name.starts_with("gpu.") || name.starts_with("linalg.")
            });
        if !needs_gpu {
            return Ok(false);
        }
        self.gpu_rt_demanded = true;
        let mut added = false;
        for &(rt, _) in &s.well_known.gpu_rt {
            let inst = Instance {
                f: rt,
                binders: Box::new([]),
                const_binders: Box::new([]),
                ext: Box::new([]),
            };
            if !self.names.contains_key(&inst) {
                self.name(s, inst)?;
                added = true;
            }
        }
        Ok(added)
    }

    fn default_context_name(&self, s: &Session) -> Option<String> {
        Self::default_context_instance(s).and_then(|i| self.names.get(&i).cloned())
    }

    /// The `@import` declaration `e` (its library known) says the same of its symbol as the session's first declaration of it.
    fn agrees(&self, s: &Session, e: EntityId) -> Result<(), String> {
        let Some(Header::Function(FnHeader { extern_: Some(ext), .. })) = s.entities.header(e) else { return Ok(()) };
        let first = *s.vm.loaded().externs.entry(ext.symbol.clone()).or_insert(e);
        agree(s, &ext.symbol, first, e)
    }
}

/// Two declarations of one library symbol, `a` and `b`, say the same of it: its library and whether it is `@pure`.
fn agree(s: &Session, symbol: &str, a: EntityId, b: EntityId) -> Result<(), String> {
    if a == b {
        return Ok(());
    }
    let of = |e: EntityId| match s.entities.header(e) {
        Some(Header::Function(FnHeader { extern_: Some(ext), .. })) => {
            let lib = match ext.library.and_then(|l| s.entities.header(l)) {
                Some(Header::Library(l)) => l.clone(),
                _ => String::new(),
            };
            (lib, ext.pure)
        }
        _ => (String::new(), false),
    };
    let at = |e: EntityId| {
        let (tok, _) = s.name_of(e);
        place(s, s.entities.get(e).file, tok)
    };
    let ((lib_a, pure_a), (lib_b, pure_b)) = (of(a), of(b));
    if lib_a != lib_b {
        return Err(format!("`{symbol}` is declared from `{lib_a}` ({}) and from `{lib_b}` ({})", at(a), at(b)));
    }
    if pure_a != pure_b {
        let (pure, plain) = if pure_a { (a, b) } else { (b, a) };
        return Err(format!(
            "`{symbol}` is declared `@pure` ({}) and without `@pure` ({}): declare it the same way in both",
            at(pure),
            at(plain)
        ));
    }
    Ok(())
}

/// The entity whose core is lowered for `inst`: the instance of a generic function made for its arguments (its body
/// checked with them, nothing left open), made the first time; or the function itself (a plain one, a computed one).
fn body_of(s: &Session, stages: &Stages, inst: &Instance, caller_file: Option<FileId>) -> EntityId {
    if inst.binders.is_empty() && generic::dil_gen_unsigned_mask(&inst.const_binders).is_some() && inst.ext.is_empty() {
        return inst.f;
    }
    let entity = *s.entities.get(inst.f);
    if !matches!(entity.kind, EntityKind::Function(_)) {
        return inst.f;
    }
    let tree = s.sources.tree(entity.file);
    let body = tree.child(tree.child(entity.node, 3), 4);
    if !matches!(tree.kind(body), K::Block | K::ExprBody) {
        return inst.f;
    }
    let of = crate::units::entity::InstanceOf {
        f: inst.f,
        binders: inst.binders.clone(),
        const_binders: inst.const_binders.clone(),
        ext: inst.ext.clone(),
        run: None,
    };
    let inst_e = s.entities.get_or_create_instance(stages, of, entity);
    if let Some(cf) = caller_file
        && cf != entity.file
    {
        s.entities.set_instance_call_site(inst_e, cf);
    }
    inst_e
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

/// A read-only constant global blob emitted at module level, with optional pointer relocations
/// `(patch_byte_offset, target_symbol, addend)`.
pub(super) struct ConstGlobal {
    pub(super) name: String,
    pub(super) bytes: Vec<u8>,
    pub(super) align: u32,
    pub(super) relocs: Vec<(u32, String, i64)>,
    pub(super) constant: bool,
    pub(super) thread_local: bool,
    /// When `Some`, marks this constant global as a `private` trait vtable for devirtualization & compaction.
    pub(super) vtable_trait: Option<String>,
    /// A vtable's `thread` marks (`send`, `sync`) of its concrete type.
    pub(super) thread: Option<String>,
}

/// A thin private `inline` wrapper adapting a plain function `@target_sym(T0, ...) -> R`
/// to the uniform closure calling convention `@wrap_sym(%env: !llvm.ptr, T0, ...) -> R`.
pub(in crate::lower) struct FnEnvWrapper {
    pub(super) contextless: bool,
    pub(super) wrap_sym: String,
    pub(super) target_sym: String,
    pub(super) inputs: smallvec::SmallVec<[Ty; 8]>,
    pub(super) ret_tys: smallvec::SmallVec<[Ty; 1]>,
}

impl FnEnvWrapper {
    fn emit(&self, b: &mut Builder) {
        let ptr_ty = b.ptr();
        let mut arg_names: smallvec::SmallVec<[String; 8]> = smallvec::SmallVec::with_capacity(1 + self.inputs.len());
        arg_names.push("env".to_owned());
        for i in 0..self.inputs.len() {
            arg_names.push(format!("a{i}"));
        }
        let mut args: smallvec::SmallVec<[(&str, Ty); 8]> = smallvec::SmallVec::with_capacity(1 + self.inputs.len());
        args.push((arg_names[0].as_str(), ptr_ty));
        for (i, &ty) in self.inputs.iter().enumerate() {
            args.push((arg_names[1 + i].as_str(), ty));
        }
        let mut f = b.func(&self.wrap_sym);
        f.private()
            .args(&args)
            .returns(&self.ret_tys)
            .attr("inline", Attr::unit())
            .attr("closure_abi", Attr::unit());
        if self.contextless {
            f.attr("contextless", Attr::unit());
        }
        f.define(|b, values| {
            let call_args: smallvec::SmallVec<[Value; 8]> = values.iter().skip(1).copied().collect();
            let res = b
                .op("func.call")
                .attr("callee", Attr::sym(&self.target_sym))
                .operands(&call_args)
                .results(&self.ret_tys)
                .build();
            let ret_vals: smallvec::SmallVec<[Value; 1]> = res.iter().copied().collect();
            b.ret(&ret_vals);
            Values::new()
        });
    }
}

/// A thin private `cc = "c"` trampoline adapting a captureless Dark closure `@target_sym(%env: !llvm.ptr, T0, ...) -> R`
/// (or a plain Dark function / thin closure `@target_sym(T0, ...) -> R`) to a thin 8-byte C callback `(T0, ...) -> R` with no `%env`.
pub(in crate::lower) struct FnCWrapper {
    pub(super) wrap_sym: String,
    pub(super) target_sym: String,
    pub(super) pass_null_env: bool,
    pub(super) inputs: smallvec::SmallVec<[Ty; 8]>,
    pub(super) ret_tys: smallvec::SmallVec<[Ty; 1]>,
}

impl FnCWrapper {
    fn emit(&self, b: &mut Builder) {
        let ptr_ty = b.ptr();
        let mut arg_names: smallvec::SmallVec<[String; 8]> = smallvec::SmallVec::with_capacity(self.inputs.len());
        for i in 0..self.inputs.len() {
            arg_names.push(format!("a{i}"));
        }
        let mut args: smallvec::SmallVec<[(&str, Ty); 8]> = smallvec::SmallVec::with_capacity(self.inputs.len());
        for (i, &ty) in self.inputs.iter().enumerate() {
            args.push((arg_names[i].as_str(), ty));
        }
        let mut f = b.func(&self.wrap_sym);
        f.private()
            .args(&args)
            .returns(&self.ret_tys)
            .attr("cc", Attr::str("c"))
            // it calls Dark code for a C caller, which has no context to give
            .attr("context_root", Attr::unit());
        f.define(|b, values| {
            let mut call_args: smallvec::SmallVec<[Value; 8]> =
                smallvec::SmallVec::with_capacity(values.len() + usize::from(self.pass_null_env));
            if self.pass_null_env {
                let null_env = b
                    .op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("null env");
                call_args.push(null_env);
            }
            call_args.extend(values.iter().copied());
            let res = b
                .op("func.call")
                .attr("callee", Attr::sym(&self.target_sym))
                .operands(&call_args)
                .results(&self.ret_tys)
                .build();
            let ret_vals: smallvec::SmallVec<[Value; 1]> = res.iter().copied().collect();
            b.ret(&ret_vals);
            Values::new()
        });
    }
}

/// Resolved lowering layout of an opaque concrete value-closure return type (`Type::SomeFn`).
#[derive(Clone, Debug)]
pub(super) struct SomeFnLayout {
    /// Lambda-lifted closure symbol (`@owner_sym$clN`).
    pub(super) cl_sym: String,
    /// Inline capture environment struct type (`None` when captureless / 0 bytes).
    pub(super) env_ty: Option<Ty>,
    /// The captures it holds by value that need dropping: each one's field in `env_ty`, and its type.
    pub(super) owned: Vec<(usize, TypeId)>,
    pub(super) params: Box<[TypeId]>,
    pub(super) result: TypeId,
}

/// Concrete Dark & DIL signature recorded for each lowered function instance (used by generic `@rewrite` specialization).
#[derive(Clone, Debug)]
pub(super) struct FnSigInfo {
    pub(super) dark_params: smallvec::SmallVec<[TypeId; 4]>,
    pub(super) dark_ret: TypeId,
    pub(super) dil_params: smallvec::SmallVec<[Ty; 4]>,
    pub(super) dil_ret: Option<Ty>,
}

pub(super) struct Lowerer {
    /// The module is for the session's VM: what it holds is declared, not defined.
    pub(super) reuse: bool,
    /// This module's number (its string globals' prefix: names unique in the session's VM).
    pub(super) module: u32,
    /// Dense arena of lowered instances and their symbols, indexed by `usize` (`InstanceId`).
    pub(super) instances: Vec<(Instance, String)>,
    /// Call-site file that enqueued each instance (parallel to `instances`).
    pub(super) instance_callers: Vec<Option<FileId>>,
    /// Call-site file of the function currently being lowered.
    pub(super) current_caller_file: Option<FileId>,
    /// Each instance and its symbol.
    pub(super) names: FastMap<Instance, String>,
    /// For a module built for output, how many symbols have been made from each name. They are numbered in the order
    /// the code reaches them, which unlike an entity's index is the same in every build.
    ordinals: FastMap<String, u32>,
    /// Concrete Dark + DIL signatures of lowered instances (for type-directed generic `@rewrite` lowering).
    pub(super) fn_sigs: FastMap<Instance, FnSigInfo>,
    /// The `@export` symbols given so far, and whose: two functions can't have one.
    pub(super) exported: FastMap<String, EntityId>,
    /// `@import` declarations named before their library's name was known: checked against the session's first
    /// declaration of their symbol (`agrees`) at the end.
    pub(super) unchecked: Vec<EntityId>,
    /// The `@import` symbols declared so far in this module, and the declaration that made each.
    pub(super) externs: FastMap<String, EntityId>,
    /// The string literals' bytes, each a constant global (made at the end, at the module's level), by their bytes.
    pub(super) strings: FastMap<Vec<u8>, String>,
    /// The places this module's `Loc`s name.
    pub(super) locs: loc::Locs,
    /// Relocatable constant blobs (pointer arenas and non-byte constant slices), emitted at the module's level.
    pub(super) globals: Vec<ConstGlobal>,
    /// Deduplication map for mutable `@static` / `@threadLocal` globals (`GlobalRef -> sym`).
    pub(super) static_globals: FastMap<crate::desugar::core::GlobalRef, String>,
    /// Those of them the standard library declares.
    pub(super) runtime_globals: FastSet<String>,
    /// Deduplication map for read-only constant aggregate globals (`(bytes, align, relocs) -> sym`).
    pub(super) const_globals: FastMap<(Vec<u8>, u32, Vec<(u32, String, i64)>), String>,
    /// Deduplication map for concrete outlined `#for` helpers shared across monomorphizations.
    pub(super) outlined_helpers: FastMap<Arc<crate::desugar::outline::OutlineKey>, String>,
    /// Deduplication map for [`ConstArena`]s so shared pointers into the same arena emit one global.
    pub(super) arenas: FastMap<Arc<crate::comptime::value::ConstArena>, String>,
    /// Deduplicated constant vtable globals per `(concrete_type, trait_entity)`.
    pub(super) vtables: FastMap<(TypeId, EntityId), String>,
    /// Deduplicated static `.rodata` `TypeInfo` globals per concrete `TypeId`.
    pub(super) type_infos: FastMap<TypeId, String>,
    /// The next `ti$` symbol number: never reused, so a type whose record was given up (and removed from
    /// `type_infos`) cannot hand its number to another type while a child still holds it.
    pub(super) next_type_info: usize,
    /// The `detail` global of each distinct value: records stay each type's own and may point at one detail.
    pub(super) type_details: FastMap<CtValue, String>,
    /// Deduplicated type-erased drop glue wrappers (`(%env, %ptr) -> ()`) per concrete `TypeId`.
    pub(super) drop_thunks: FastMap<TypeId, String>,
    /// Deduplicated recursive drop-glue functions (`(!llvm.ptr) -> ()`) per concrete `TypeId`.
    pub(super) drop_glues: FastMap<TypeId, Option<String>>,
    /// Wrappers taking a value to the drop glue that takes its place (`(T) -> ()`), by glue symbol.
    pub(super) value_drops: FastMap<String, (String, Ty)>,
    /// Recursive drop-glue functions queued for module-level emission.
    pub(in crate::lower) pending_drop_glues: Vec<typeinfo::DropGluePlan>,
    /// Counter for unique `drop_glue$...` symbol names.
    pub(super) next_drop_glue: u32,
    /// Deduplicated erased dynamic-dispatch thunks per `(concrete_type, trait_entity, method_name)`.
    pub(super) dyn_thunks: FastMap<(TypeId, EntityId, dark_lang_common::value_store::IdentifierId), String>,
    /// Thunks queued during function lowering and emitted at module level before globals.
    pub(in crate::lower) pending_thunks: Vec<dyn_::DynThunk>,
    /// Deduplicated closure-ABI wrappers (`(%env, ...args) -> ret`) per target symbol.
    pub(super) fn_wrappers: FastMap<String, String>,
    /// Closure-ABI wrappers queued for module-level emission.
    pub(in crate::lower) pending_fn_wrappers: Vec<FnEnvWrapper>,
    /// Deduplicated thin C callback wrappers (`cc = "c"`, no `%env`) per `(target_sym, pass_null_env)`.
    pub(super) c_wrappers: FastMap<(String, bool), String>,
    /// Thin C callback wrappers queued for module-level emission.
    pub(in crate::lower) pending_c_wrappers: Vec<FnCWrapper>,
    /// Compile-time VM host intrinsic symbols (`@__ct_*`) already declared in this module.
    pub(super) ct_host_decls: FastSet<std::borrow::Cow<'static, str>>,
    /// Queued `@__ct_*` host intrinsic declarations emitted at module level before `b.finish()`.
    pub(super) pending_ct_hosts: Vec<(std::borrow::Cow<'static, str>, smallvec::SmallVec<[Ty; 4]>, Option<Ty>)>,
    /// Symbol names of non-root concrete vtable methods that can be emitted `private` so
    /// `compact-vtables` + `symbol-dce` can eliminate unused trait method implementations.
    pub(super) private_fns: FastSet<String>,
    /// Closure symbols passed to `@compiler(Gpu.run)` (stamped with `schedule = "gpu"` for affine-to-GPU offload).
    pub(super) gpu_run_closures: FastSet<String>,
    /// Whether `std/gpu/rt.dk` runtime hooks were lazily demanded by GPU/linalg ops in this module.
    pub(super) gpu_rt_demanded: bool,
    /// True if at least one DIL-generic `func.func` (`!gen.t<...>`) was emitted in this module.
    pub(super) has_dil_generics: bool,
    /// Root function entities requested by the caller (must remain public).
    pub(super) root_entities: FastSet<EntityId>,
    /// The instances named and not lowered yet.
    pub(super) queue: VecDeque<usize>,
    /// Each file's buffer in the IR context's `SourceRegistry`.
    pub(super) sources: FastMap<FileId, u32>,
    /// Cached concrete frontend `TypeId` -> DIL `Option<Ty>` (`None` for `()` / `never`), avoiding repeated eager sizing.
    pub(super) ir_types: FastMap<TypeId, Option<Ty>>,
    /// Cached [`crate::types::layout::EnumLayout`] per concrete enum `TypeId`, avoiding repeated niche/layout analysis.
    pub(super) enum_layouts: FastMap<TypeId, crate::types::layout::EnumLayout>,
    /// Cached resolved layouts for opaque concrete value-closure types (`Type::SomeFn`).
    pub(super) some_fn_layouts: FastMap<TypeId, SomeFnLayout>,
    /// Cached empty-struct IR type for `()` fields/elements.
    pub(super) empty_ty: Option<Ty>,
    /// Counter for unique `~assert_N` capture table names.
    pub(super) next_capture: u32,
    /// Stages lowering found unreached on the way (a type's header): it stops, they are run, and it starts over.
    pub(super) need: Vec<Key>,
}

impl Lowerer {
    /// Interns a raw byte buffer as a read-only string global, returning its content-hashed symbol name.
    pub(super) fn intern_string(&mut self, bytes: &[u8]) -> String {
        if let Some(g) = self.strings.get(bytes) {
            return g.clone();
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        let g = format!("str${}${h:016x}_{}", self.module, bytes.len());
        self.strings.insert(bytes.to_vec(), g.clone());
        g
    }

    /// Interns a relocatable [`ConstArena`] as a single read-only global with self-relocations, returning its symbol name.
    pub(super) fn intern_arena(&mut self, arena: &Arc<crate::comptime::value::ConstArena>) -> String {
        if let Some(name) = self.arenas.get(arena) {
            return name.clone();
        }
        let name = format!("ct${}${}", self.module, self.globals.len());
        let relocs = arena
            .relocs
            .iter()
            .map(|&(patch, target)| (patch, name.clone(), i64::from(target)))
            .collect();
        self.globals.push(ConstGlobal {
            name: name.clone(),
            bytes: arena.bytes.to_vec(),
            align: arena.align,
            relocs,
            constant: true,
            thread_local: false,
            vtable_trait: None,
            thread: None,
        });
        self.arenas.insert(arena.clone(), name.clone());
        name
    }

    /// Adds a custom relocatable constant global blob and returns its symbol name.
    pub(super) fn add_global(&mut self, bytes: Vec<u8>, align: u32, relocs: Vec<(u32, String, i64)>) -> String {
        let name = format!("ct${}${}", self.module, self.globals.len());
        self.globals.push(ConstGlobal { name: name.clone(), bytes, align, relocs, constant: true, thread_local: false, vtable_trait: None, thread: None });
        name
    }

    /// Deduplicates a read-only constant aggregate global by its exact `(bytes, align, relocs)`.
    pub(super) fn intern_const_global(
        &mut self,
        bytes: Vec<u8>,
        align: u32,
        relocs: Vec<(u32, String, i64)>,
    ) -> String {
        let key = (bytes, align, relocs);
        if let Some(existing) = self.const_globals.get(&key) {
            return existing.clone();
        }
        let name = format!("ct${}${}", self.module, self.globals.len());
        self.globals.push(ConstGlobal {
            name: name.clone(),
            bytes: key.0.clone(),
            align: key.1,
            relocs: key.2.clone(),
            constant: true,
            thread_local: false,
            vtable_trait: None,
            thread: None,
        });
        self.const_globals.insert(key, name.clone());
        name
    }

    /// Adds a custom relocatable constant global blob under a pre-allocated symbol name.
    pub(super) fn add_named_global(
        &mut self,
        name: String,
        bytes: Vec<u8>,
        align: u32,
        relocs: Vec<(u32, String, i64)>,
    ) {
        if let Some(existing) = self.globals.iter_mut().find(|g| g.name == name) {
            existing.bytes = bytes;
            existing.align = align;
            existing.relocs = relocs;
            return;
        }
        self.globals.push(ConstGlobal { name, bytes, align, relocs, constant: true, thread_local: false, vtable_trait: None, thread: None });
    }

    /// Adds a `private` constant trait vtable global tagged with `vtable_trait` and returns its symbol name.
    pub(super) fn add_vtable_global(
        &mut self,
        trait_key: String,
        bytes: Vec<u8>,
        align: u32,
        relocs: Vec<(u32, String, i64)>,
        thread: String,
    ) -> String {
        let name = format!("vt${}${}", self.module, self.globals.len());
        self.globals.push(ConstGlobal {
            name: name.clone(),
            bytes,
            align,
            relocs,
            constant: true,
            thread_local: false,
            vtable_trait: Some(trait_key),
            thread: Some(thread),
        });
        name
    }

    /// Registers a mutable `@static` or `@threadLocal` global for `gref` and returns its symbol name.
    pub(super) fn add_static_global(
        &mut self,
        gref: crate::desugar::core::GlobalRef,
        base_name: &str,
        bytes: Vec<u8>,
        align: u32,
        relocs: Vec<(u32, String, i64)>,
        thread_local: bool,
    ) -> String {
        if let Some(existing) = self.static_globals.get(&gref) {
            return existing.clone();
        }
        let prefix = if thread_local { "tls" } else { "static" };
        let name = format!("{prefix}${base_name}${}${}", self.module, self.globals.len());
        self.globals.push(ConstGlobal {
            name: name.clone(),
            bytes,
            align,
            relocs,
            constant: false,
            thread_local,
            vtable_trait: None,
            thread: None,
        });
        self.static_globals.insert(gref, name.clone());
        name
    }

    /// Resolves a concrete `Type::SomeFn { owner, args, params, result }` to its closure symbol and inline env type,
    /// queuing `owner` for lowering so `@owner_sym$clN` is emitted into the module.
    pub(super) fn resolve_some_fn(
        &mut self,
        s: &Session,
        stages: &Stages,
        ty: TypeId,
    ) -> Result<SomeFnLayout, String> {
        if let Some(cached) = self.some_fn_layouts.get(&ty) {
            return Ok(cached.clone());
        }
        let crate::types::ty::Type::SomeFn { owner, args, closure, params, result, .. } = s.types.get(ty).clone() else {
            return Err("expected `some fn` type".to_owned());
        };
        let owner_inst = if args.is_empty() {
            Instance { f: owner, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) }
        } else {
            let mut binders = Vec::with_capacity(args.len());
            let mut const_binders = Vec::new();
            for (i, a) in args.iter().enumerate() {
                match a {
                    CtValue::Type(t) => binders.push(Some(*t)),
                    CtValue::Tuple(es) if es.is_empty() => binders.push(None),
                    v => {
                        binders.push(None);
                        const_binders.push((i as u16, v.clone()));
                    }
                }
            }
            let b = if binders.iter().any(Option::is_some) {
                binders.into_boxed_slice()
            } else {
                Box::new([])
            };
            Instance { f: owner, binders: b, const_binders: const_binders.into_boxed_slice(), ext: Box::new([]) }
        };
        let body_e = body_of(s, stages, &owner_inst, self.current_caller_file);
        match stages.check_stage(UnitId::Entity(body_e), EntityStage::Desugared) {
            Ok(()) => {}
            Err(Some(key)) => {
                if !self.need.contains(&key) {
                    self.need.push(key);
                }
                return Err(format!("waits on {key:?}"));
            }
            Err(None) => return Err("owner of `some fn` did not check".to_owned()),
        }
        let owner_sym = self.name(s, owner_inst.clone())?;
        let Some(Ok(owner_core)) = s.cores.get(&body_e) else {
            return Err("owner of `some fn` has no desugared body".to_owned());
        };
        // Recursively locate the exact `MakeClosure` (including nested closures like `Scope.spawn` inside `thread.scope`)
        // and build its full mangled symbol path (`@owner$cl2$cl0`).
        fn find_some_fn_closure<'a>(
            s: &Session,
            core: &'a crate::desugar::core::Body,
            sym_prefix: &str,
            owner: EntityId,
            closure: Option<crate::syntax::NodeId>,
            target_ty: TypeId,
            exact_ty: bool,
        ) -> Option<(String, &'a crate::desugar::core::ClosureBody)> {
            for node in &core.nodes {
                if let crate::desugar::core::Kind::MakeClosure { closure: idx, .. } = node.kind {
                    let matches = if exact_ty {
                        node.ty == target_ty
                    } else {
                        match closure {
                            Some(cl_node) => {
                                node.at == cl_node
                                    || matches!(
                                        s.types.get(node.ty),
                                        crate::types::ty::Type::SomeFn { owner: o, closure: c, .. }
                                        if *o == owner && *c == Some(cl_node)
                                    )
                            }
                            None => matches!(
                                s.types.get(node.ty),
                                crate::types::ty::Type::SomeFn { owner: o, .. } if *o == owner
                            ),
                        }
                    };
                    if matches {
                        return Some((format!("{sym_prefix}$cl{idx}"), &core.closures[idx as usize]));
                    }
                }
            }
            for (i, cl) in core.closures.iter().enumerate() {
                let child_sym = format!("{sym_prefix}$cl{i}");
                if let Some(found) = find_some_fn_closure(s, &cl.body, &child_sym, owner, closure, target_ty, exact_ty) {
                    return Some(found);
                }
            }
            None
        }

        let (cl_sym, cl) = find_some_fn_closure(s, owner_core, &owner_sym, owner, closure, ty, true)
            .or_else(|| find_some_fn_closure(s, owner_core, &owner_sym, owner, closure, ty, false))
            .or_else(|| {
                (closure.is_none() && !owner_core.closures.is_empty())
                    .then(|| (format!("{owner_sym}$cl0"), &owner_core.closures[0]))
            })
            .ok_or_else(|| "owner of `some fn` does not contain matching closure".to_owned())?;
        let ctx = s.vm.context();
        let ptr_ty = Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Ptr));
        let mut owned = Vec::new();
        let mut env_field_tys: smallvec::SmallVec<[Ty; 4]> = smallvec::SmallVec::new();
        let sizer = crate::types::layout::Sizer::eager(s, stages);
        for cap in cl.captures.iter() {
            if cap.by_ref {
                env_field_tys.push(ptr_ty);
                continue;
            }
            let mut cty = cap.ty;
            if !owner_inst.binders.is_empty() && s.types.has_param(cty) {
                let b_args: smallvec::SmallVec<[CtValue; 4]> = owner_inst
                    .binders
                    .iter()
                    .enumerate()
                    .map(|(i, b)| match b {
                        Some(t) => CtValue::Type(*t),
                        None => CtValue::Type(s.types.intern(crate::types::ty::Type::Param {
                            owner,
                            index: i as u16,
                        })),
                    })
                    .collect();
                cty = crate::types::subst::subst(s, cty, owner, &b_args);
            }
            if !owner_inst.const_binders.is_empty() && s.types.has_param(cty) {
                cty = crate::types::subst::subst_const(s, cty, owner, &owner_inst.const_binders);
            }
            if matches!(s.types.get(cty), crate::types::ty::Type::Unit | crate::types::ty::Type::Never) {
                continue;
            }
            if matches!(s.types.get(cty), crate::types::ty::Type::SomeFn { .. }) {
                let nested = self.resolve_some_fn(s, stages, cty)?;
                if let Some(ft) = nested.env_ty {
                    if !nested.owned.is_empty() {
                        owned.push((env_field_tys.len(), cty));
                    }
                    env_field_tys.push(ft);
                }
                continue;
            }
            if !cap.by_ref && sizer.needs_drop(cty).unwrap_or(false) {
                owned.push((env_field_tys.len(), cty));
            }
            match sizer.ir(cty) {
                Ok(ir) => env_field_tys.push(Ty::from_ir(ir)),
                Err(crate::types::layout::SizeStop::Wait(key)) => {
                    if !self.need.contains(&key) {
                        self.need.push(key);
                    }
                    return Err(format!("waits on {key:?}"));
                }
                Err(_) => return Err(format!("cannot size capture type `{}`", crate::types::display::name(s, cty))),
            }
        }
        let env_ty = if env_field_tys.is_empty() {
            None
        } else {
            use dark_lang_dil::parser::ir::types::{Field, StructLayout, Type as Ir};
            let strs = s.stores.string_literals();
            let fields = env_field_tys
                .iter()
                .enumerate()
                .map(|(i, t)| Field { name: strs.intern(i.to_string()), ty: t.ir() })
                .collect();
            Some(Ty::from_ir(ctx.intern_type(Ir::Struct { fields, layout: StructLayout::empty() })))
        };
        let layout = SomeFnLayout { cl_sym, env_ty, owned, params, result };
        self.some_fn_layouts.insert(ty, layout.clone());
        self.ir_types.insert(ty, env_ty);
        Ok(layout)
    }

    /// Interns a private `cc = "c"` thin callback wrapper (no `%env` arg) for a captureless closure or plain function.
    pub(super) fn intern_c_callback_wrapper(
        &mut self,
        target_sym: &str,
        pass_null_env: bool,
        inputs: &[Ty],
        ret_tys: &[Ty],
    ) -> String {
        let key = (target_sym.to_owned(), pass_null_env);
        if let Some(existing) = self.c_wrappers.get(&key) {
            return existing.clone();
        }
        let wrap_sym = format!("{target_sym}$c_cb");
        self.c_wrappers.insert(key, wrap_sym.clone());
        self.pending_c_wrappers.push(FnCWrapper {
            wrap_sym: wrap_sym.clone(),
            target_sym: target_sym.to_owned(),
            pass_null_env,
            inputs: inputs.iter().copied().collect(),
            ret_tys: ret_tys.iter().copied().collect(),
        });
        wrap_sym
    }

    /// Interns a private `inline` closure-ABI wrapper taking a leading `%env: !llvm.ptr` for `target_sym`. `contextless`:
    /// the value is of a `@contextless fn` type, so the wrapper takes no context either.
    /// The function `gen.drop` calls for a type dropped by `glue`: it takes the value, where the glue takes a place.
    pub(super) fn intern_value_drop(&mut self, glue: &str, ty: Ty) -> String {
        if let Some((existing, _)) = self.value_drops.get(glue) {
            return existing.clone();
        }
        let sym = if self.reuse { format!("vdrop${}${glue}", self.module) } else { format!("vdrop${glue}") };
        self.value_drops.insert(glue.to_owned(), (sym.clone(), ty));
        sym
    }

    pub(super) fn intern_fn_env_wrapper(
        &mut self,
        target_sym: &str,
        inputs: &[Ty],
        ret_tys: &[Ty],
        contextless: bool,
    ) -> String {
        let key = if contextless { format!("@contextless {target_sym}") } else { target_sym.to_owned() };
        if let Some(existing) = self.fn_wrappers.get(&key) {
            return existing.clone();
        }
        let kind = if contextless { "fnwrapn" } else { "fnwrap" };
        let wrap_sym = if self.reuse {
            format!("{kind}${}${target_sym}", self.module)
        } else {
            format!("{kind}${target_sym}")
        };
        self.fn_wrappers.insert(key, wrap_sym.clone());
        self.pending_fn_wrappers.push(FnEnvWrapper {
            contextless,
            wrap_sym: wrap_sym.clone(),
            target_sym: target_sym.to_owned(),
            inputs: inputs.iter().copied().collect(),
            ret_tys: ret_tys.iter().copied().collect(),
        });
        wrap_sym
    }

    fn push_instance(&mut self, inst: Instance, name: String) {
        let id = self.instances.len();
        self.names.insert(inst.clone(), name.clone());
        self.instances.push((inst, name));
        self.instance_callers.push(self.current_caller_file);
        self.queue.push_back(id);
    }

    /// The symbol of `inst`, queued for lowering the first time it is asked for: its `@export` name, or one made from its
    /// name and entity (an instance's numbered too).
    pub(super) fn name(&mut self, s: &Session, inst: Instance) -> Result<String, String> {
        if let Some(n) = self.names.get(&inst) {
            return Ok(n.clone());
        }
        // a function of another library is its symbol there; two declarations of it from one library are one
        if let Some(Header::Function(FnHeader { extern_: Some(ext), .. })) = s.entities.header(inst.f) {
            // what it says of the symbol (its library, `@pure`) is checked once its library is known
            if ext.library.is_none_or(|l| matches!(s.entities.header(l), Some(Header::Library(_)))) {
                self.agrees(s, inst.f)?;
            } else {
                self.unchecked.push(inst.f);
            }
            if let Some(other) = self.externs.get(&ext.symbol) {
                let name = self.names[&Instance { f: *other, binders: Box::new([]), const_binders: Box::new([]), ext: Box::new([]) }].clone();
                self.names.insert(inst, name.clone());
                return Ok(name);
            }
            self.externs.insert(ext.symbol.clone(), inst.f);
            self.push_instance(inst, ext.symbol.clone());
            return Ok(ext.symbol.clone());
        }
        if let Some(Header::Function(FnHeader { export: Some(exp), .. })) = s.entities.header(inst.f) {
            let symbol = &exp.symbol;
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
            self.push_instance(inst, symbol.clone());
            return Ok(symbol.clone());
        }
        if let Some(&(_, sym)) = s.well_known.gpu_rt.iter().find(|&&(id, _)| id == inst.f) {
            let symbol = sym.to_owned();
            self.push_instance(inst, symbol.clone());
            return Ok(symbol);
        }
        let entity = s.entities.get(inst.f);
        let base: String = entity
            .name
            .map(|n| s.stores.identifiers().get(n))
            .unwrap_or_default()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .collect();
        let generic = !inst.binders.is_empty() || !inst.const_binders.is_empty() || !inst.ext.is_empty();
        let name = if !self.reuse {
            let n = self.ordinals.entry(base.clone()).or_insert(0);
            *n += 1;
            format!("{base}${}", *n - 1)
        } else if generic {
            // numbered for the session: the same name in every module is the same instance
            let loaded = s.vm.loaded();
            let key = (inst.f, inst.binders.clone(), inst.const_binders.clone(), inst.ext.clone());
            let n = *loaded
                .instances
                .entry(key)
                .or_insert_with(|| loaded.instance_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            format!("{base}${}${n}", inst.f.index())
        } else {
            format!("{base}${}", inst.f.index())
        };
        self.push_instance(inst, name.clone());
        Ok(name)
    }

    fn source(&mut self, s: &Session, file: FileId) -> u32 {
        *self.sources.entry(file).or_insert_with(|| {
            let tokens: Arc<Tokens> = s.sources.lexed_arc(file).clone();
            s.vm.context().extension::<SourceRegistry>().add_keyed(file.index(), tokens)
        })
    }

    /// Defines the function `inst` is, called `name`.
    fn function(
        &mut self,
        s: &Session,
        stages: &Stages,
        b: &mut Builder,
        inst: &Instance,
        body_entity: EntityId,
        name: &str,
    ) -> Result<(), FnFail> {
        let entity = s.entities.get(inst.f);
        let file = entity.file;
        let tree = s.sources.tree(file);
        let Some(Header::Function(h)) = s.entities.header(inst.f) else {
            return Err(FnFail::Fail(format!("`{name}` is not a function")));
        };
        let core = match s.cores.get(&body_entity) {
            Some(Ok(core)) => &**core,
            // what isn't desugared yet, unless it needs no body (a declaration from a library, the VM's, or a VM host compiler binding)
            Some(Err(e))
                if h.extern_.is_none()
                    // an `fn.ir` has no body to check, so nothing may have made its file's side
                    && tree
                        .nodes(entity.node)
                        .nth(3)
                        .and_then(|n| tree.nodes(n).nth(4))
                        .is_none_or(|n| tree.kind(n) != K::IrBody)
                    && !(self.reuse && crate::comptime::host::is_vm_compiler_binding(s, inst.f))
                    && !(self.reuse && s.vm.made().is_some_and(|vm| vm.has_function(name))) =>
            {
                return Err(FnFail::Fail(e.clone()));
            }
            _ => &EMPTY,
        };
        let mut fx = FnCx {
            s,
            stages,
            file,
            tree,
            tokens: s.sources.lexed(file),
            h,
            inst,
            me: inst.f,
            ext: entity.owner,
            sym_name: name,
            is_closure: false,
            in_generator_step: false,
            comptime_vm: self.reuse,
            dil_generic_params: smallvec::SmallVec::new(),
            dil_value_params: smallvec::SmallVec::new(),
            dil_unsigned_mask: 0,
            closure_param_by_ptr: None,
                closure_moves: 0,
            restore: None,
            core,
            params: Vec::new(),
            slots: Vec::new(),
            drop_flags: FastMap::default(),
            param_drop_slots: FastMap::default(),
            iter_arg_locals: smallvec::SmallVec::new(),
            has_mem_slots: false,
            loops: FastMap::default(),
            single_block: false,
            top: true,
            ivs: FastMap::default(),
            affine_ivs: Default::default(),
            scratch: FastMap::default(),
            affine_depth: 0,
            entry_block: None,
            affine_preheader: None,
            top_locals: Default::default(),
            last_loc: NodeId::INVALID,
            last_exp_loc: None,
        };
        // a computed argument (section 3) is a function of no parameters whose body is its expression
        let comptime = s.entities.is_computed(inst.f);
        let dil_unsigned_mask = generic::dil_gen_unsigned_mask(&inst.const_binders);
        let dil_generic_map = if !comptime
            && !self.reuse
            && inst.binders.is_empty()
            && dil_unsigned_mask.is_some()
            && inst.ext.is_empty()
        {
            generic::generic_param_map(s, inst.f, h)
        } else {
            None
        };
        if let Some(ref gmap) = dil_generic_map {
            fx.dil_unsigned_mask = dil_unsigned_mask.unwrap_or(0);
            let ctx = s.vm.context();
            let idx_ty = b.index().ir();
            for gp in gmap {
                if gp.is_value {
                    let var = dark_lang_dil::parser::ir::types::GenericVar::of_value(gp.dil_pos, idx_ty);
                    fx.dil_value_params.push((gp.owner, gp.dark_index, var));
                } else {
                    let constraint = generic::dil_constraint_for(s, core, inst.f, gp.dark_index);
                    let var = dark_lang_dil::parser::ir::types::GenericVar::of_trait(ctx, gp.dil_pos, constraint);
                    let ty = Ty::from_ir(ctx.intern_type(dark_lang_dil::parser::ir::types::Type::Generic(var)));
                    fx.dil_generic_params.push((gp.owner, gp.dark_index, ty));
                }
            }
            self.has_dil_generics = true;
        }
        let map_pre = |lw: &Self, e: String| {
            if !lw.need.is_empty() { FnFail::NeedBeforeEmit } else { FnFail::Fail(e) }
        };
        // a computed expression has no run-time parameters, even as the instance of a function that has some: that
        // function's aren't looked at
        let params = if comptime {
            vec![None; fx.h.params.len()]
        } else {
            fx.param_types(self).map_err(|e| map_pre(self, e))?
        };
        let result = if comptime {
            match &core.node(core.root).kind {
                crate::desugar::core::Kind::Return(Some(v)) => {
                    fx.ir(self, entity.node, core.node(*v).ty).map_err(|e| map_pre(self, e))?
                }
                _ => None,
            }
        } else {
            fx.result_type(self).map_err(|e| map_pre(self, e))?
        };
        let func = if comptime { entity.node } else { tree.child(entity.node, 3) };
        let body = if comptime { entity.node } else { tree.child(func, 4) };
        // the session's VM holds it already (an earlier run loaded it): declared, called by name
        if self.reuse && s.vm.made().is_some_and(|vm| vm.has_function(name)) {
            let ids = s.stores.identifiers();
            let args: smallvec::SmallVec<[(&str, Ty); 8]> =
                h.params.iter().zip(&params).filter_map(|(p, &t)| Some((ids.get(p.name), t?))).collect();
            let returns: smallvec::SmallVec<[Ty; 1]> = result.into_iter().collect();
            let mut f = b.func(name);
            f.args(&args).returns(&returns);
            if let Some(arg_attrs) = fx.param_arg_attrs(&params) {
                f.attr("arg_attrs", arg_attrs);
            }
            if let Some(res_attrs) = fx.result_res_attrs(&params, result) {
                f.attr("res_attrs", res_attrs);
            }
            if crate::comptime::host::is_impure_compiler_binding(s, inst.f) {
                f.attr("ct_impure", Attr::unit());
            }
            // what the function promises is checked of its callers in this module too
            if h.pure || s.vm.loaded().pure_functions.contains(name) {
                f.attr("pure", Attr::unit());
            } else if h.noexit {
                f.attr("noexit", Attr::unit());
            }
            f.declare();
            return Ok(());
        }
        // `@import`: a declaration the VM (or the linker) finds in the library, called by the convention it says
        if let Some(ext) = &h.extern_ {
            let ids = s.stores.identifiers();
            let args: smallvec::SmallVec<[(&str, Ty); 8]> = h
                .params
                .iter()
                .zip(&params)
                .filter_map(|(p, &t)| Some((ids.get(p.name), t?)))
                .collect();
            let lib = match ext.library.map(|l| s.entities.header(l)) {
                None => None,
                Some(Some(Header::Library(l))) if !l.is_empty() => Some(l.as_str()),
                // reported where the library is declared
                _ => return Err(FnFail::Fail(format!("`{name}`'s library has no name"))),
            };
            let source = self.source(s, file);
            fx.locate(b, source, func);
            let returns: smallvec::SmallVec<[Ty; 1]> = result.into_iter().collect();
            let mut f = b.func(name);
            f.args(&args).returns(&returns);
            if let Some(lib) = lib {
                f.attr("lib", Attr::str(lib));
            }
            f.attr("cc", Attr::str(ext.cc.as_str()))
                .attr("symbol", Attr::str(ext.symbol.as_str()));
            // nothing checks a declaration's clauses in native code: a verified caller proves the `pre` ranges and takes the
            // `post` ranges on trust. (Attributes of their own: the optimizer is told nothing)
            if let Some(facts) = fx.semantic_facts(&h.pre, false) {
                f.attr("declared_pre", Attr::str(&facts));
            }
            if let Some(facts) = fx.semantic_facts(&h.post, true) {
                f.attr("declared_post", Attr::str(&facts));
            }
            if ext.pure {
                f.attr("pure", Attr::unit());
            } else if h.noexit {
                f.attr("noexit", Attr::unit());
            }
            if let Some(res) = &h.resource {
                match res {
                    crate::types::header::ResourceAttr::Acquire { release, invalid, args } => {
                        f.attr("resource_release", Attr::str(release.as_str()));
                        if let Some(inv) = invalid {
                            f.attr("resource_invalid", Attr::int(*inv));
                        }
                        if let Some(a) = args {
                            f.attr("resource_args", Attr::str(a.as_str()));
                        }
                    }
                    crate::types::header::ResourceAttr::Release { arg_index } => {
                        f.attr("resource_releases", Attr::int(*arg_index as i64));
                    }
                }
            }
            f.declare();
            return Ok(());
        }
        if !comptime && !matches!(tree.kind(body), K::Block | K::ExprBody | K::IrBody) {
            // In comptime VM mode, bodyless `@compiler(...)` bindings (Diag.*, TokenStream.*, Token.*, Code.*,
            // Schema.*, Target.*, Loc.of) declare and register as zero-FFI DIL VM host functions on demand!
            if self.reuse && crate::comptime::host::is_vm_compiler_binding(s, inst.f) {
                let ids = s.stores.identifiers();
                let args: smallvec::SmallVec<[(&str, Ty); 8]> = h
                    .params
                    .iter()
                    .zip(&params)
                    .filter_map(|(p, &t)| Some((ids.get(p.name), t?)))
                    .collect();
                let returns: smallvec::SmallVec<[Ty; 1]> = result.into_iter().collect();
                let mut f = b.func(name);
                f.private().args(&args).returns(&returns);
                if crate::comptime::host::is_impure_compiler_binding(s, inst.f) {
                    f.attr("ct_impure", Attr::unit());
                }
                f.declare();
                let dark_params: Box<[(TypeId, bool)]> = h
                    .params
                    .iter()
                    .enumerate()
                    .zip(&params)
                    .filter_map(|((i, p), t)| t.map(|_| (fx.concrete(p.ty), fx.param_by_ptr(i as u16))))
                    .collect();
                let dark_ret = fx.concrete(s.fn_result(inst.f, h));
                crate::comptime::host::ensure_compiler_binding_registered(
                    s,
                    name,
                    inst.f,
                    dark_params,
                    inst.binders.clone(),
                    inst.const_binders.clone(),
                    dark_ret,
                );
                return Ok(());
            }
            // a declaration (a compiler binding, `fn.ir`): called, not lowered here
            return Err(FnFail::Fail(fx.not_yet(func, "a function with no body (a compiler binding or `fn.ir`)")));
        }
        // Pre-warm IR types for all locals and nodes in the body BEFORE touching `Builder`, so any unreached type
        // header cleanly defers this function without emitting partial IR.
        fx.prewarm_core_types(self);
        if !self.need.is_empty() {
            return Err(FnFail::NeedBeforeEmit);
        }
        let ids = s.stores.identifiers();
        let args: smallvec::SmallVec<[(&str, Ty); 8]> = h
            .params
            .iter()
            .zip(&params)
            .filter_map(|(p, &t)| Some((ids.get(p.name), t?)))
            .collect();
        if !comptime {
            let dark_params: smallvec::SmallVec<[TypeId; 4]> = h
                .params
                .iter()
                .zip(&params)
                .filter_map(|(p, t)| t.map(|_| fx.concrete(p.ty)))
                .collect();
            let dil_params: smallvec::SmallVec<[Ty; 4]> = args.iter().map(|(_, t)| *t).collect();
            let dark_ret = fx.concrete(s.fn_result(inst.f, h));
            self.fn_sigs.insert(
                inst.clone(),
                FnSigInfo {
                    dark_params,
                    dark_ret,
                    dil_params,
                    dil_ret: result,
                },
            );
        }
        let source = self.source(s, file);
        let mut failed = None;
        let returns: smallvec::SmallVec<[Ty; 1]> = result.into_iter().collect();
        // the function op points at its declaration
        fx.locate(b, source, func);
        let ckpt = b.func_checkpoint();
        let mut emitted: smallvec::SmallVec<[dark_lang_dil::builder::FuncRef; 4]> = smallvec::SmallVec::new();
        let idx_ty = b.index();
        let mut f = b.func(name);
        if !self.reuse && h.export.is_none() && !self.root_entities.contains(&inst.f) {
            f.private();
        }
        if let Some(ref gmap) = dil_generic_map {
            for gp in gmap {
                let pname = h
                    .params
                    .get(gp.dark_index as usize)
                    .map(|p| ids.get(p.name))
                    .unwrap_or(if gp.is_value { "N" } else { "T" });
                if gp.is_value {
                    f.const_generic(pname, idx_ty);
                } else {
                    let constraint = generic::dil_constraint_for(s, core, inst.f, gp.dark_index);
                    f.generic(pname, constraint);
                }
            }
        }
        f.args(&args).returns(&returns);
        // for verified callers: the contract as functions of its own, which `verify-contracts` reads at a call and then
        // erases. Not where a parameter is given away (the copy would have to drop it), and a `post` only of an integer or
        // a `bool` result, as the verifier knows nothing of others
        let apart = !comptime && s.build.verify != Verify::Off && h.params.iter().all(|p| p.mode != crate::types::header::Mode::Move);
        let plain_result = result.is_none_or(|t| {
            use dark_lang_dil::parser::ir::types::Type;
            matches!(s.vm.context().get_type(t.ir()), Some(Type::Integer(_) | Type::Index { .. }))
        });
        let pre_name = (apart && !core.contract.is_empty()).then(|| format!("{name}$pre"));
        let post_name = (apart && plain_result && !core.posts.is_empty()).then(|| format!("{name}$post"));
        let measure = match core.measure {
            Some((value, bound, up)) if !comptime && s.build.verify != Verify::Off => {
                let node = core.node(value);
                let ty = fx.concrete(node.ty);
                let values: smallvec::SmallVec<[_; 2]> = std::iter::once(value).chain(bound).collect();
                fx.ir(self, node.at, ty).map_err(FnFail::Fail)?.map(|ty| (values, ty, format!("{name}$measure"), up))
            }
            _ => None,
        };
        let measure_name = measure.as_ref().map(|m| m.2.clone());
        for (key, function) in [("contract_pre", &pre_name), ("contract_post", &post_name), ("contract_measure", &measure_name)] {
            if let Some(function) = function {
                f.attr(key, Attr::sym(function));
            }
        }
        if let Some(arg_attrs) = fx.param_arg_attrs(&params) {
            f.attr("arg_attrs", arg_attrs);
        }
        if let Some(res_attrs) = fx.result_res_attrs(&params, result) {
            f.attr("res_attrs", res_attrs);
        }
        if let Some(exp) = &h.export
            && exp.cc != "dark"
        {
            f.attr("cc", Attr::str(exp.cc.as_str()));
        }
        if h.pure {
            f.attr("pure", Attr::unit());
        } else if h.noexit {
            f.attr("noexit", Attr::unit());
        }
        if let Some(cost) = &h.cost
            && let Some(cattr) = rewrite::cost_attr(cost)
        {
            f.attr("cost", cattr);
        }
        // Inline attributes on the lowered DIL/MLIR function (never on `cc = .naked` or comptime wrappers):
        // - `@inline(never)` -> `noinline`
        // - `@inline(always)` or an IR-only body (`= #ir { ... }`) -> `alwaysinline`
        // - `@inline` / `@inline(hint)` -> `inlinehint`
        if h.contextless {
            f.attr("contextless", Attr::unit());
        }
        for (key, value) in crate::types::header::fact_attrs(h.loans, &h.semantics, &h.contract) {
            f.attr(key, Attr::str(&value));
        }
        // (a clause the build doesn't check promises nothing either)
        if s.build.contracts {
            if let Some(facts) = fx.semantic_facts(&h.pre, false) {
                f.attr("assumes", Attr::str(&facts));
            }
            if let Some(facts) = fx.semantic_facts(&h.post, true) {
                f.attr("ensures", Attr::str(&facts));
            }
        }
        if s.well_known.unreachable == Some(inst.f) {
            f.attr(CLAIMS_UNREACHABLE, Attr::unit());
        }
        if let Some(blocks) = fx.no_resize_blocks(body, source) {
            f.attr("no_resize_in", Attr::str(&blocks));
        }
        if !comptime && !h.is_naked() {
            use crate::types::header::InlineMode;
            match h.inline {
                InlineMode::Never => {
                    f.attr("noinline", Attr::unit());
                }
                InlineMode::Always => {
                    f.attr("alwaysinline", Attr::unit());
                }
                InlineMode::Hint if fx.is_ir_only(body) => {
                    f.attr("alwaysinline", Attr::unit());
                }
                InlineMode::Hint => {
                    f.attr("inlinehint", Attr::unit());
                }
                InlineMode::Default if fx.is_ir_only(body) => {
                    f.attr("alwaysinline", Attr::unit());
                }
                InlineMode::Default => {}
            }
            if h.cold {
                f.attr("cold", Attr::unit());
            }
            if h.hot {
                f.attr("hot", Attr::unit());
            }
            use crate::types::header::TailCallMode;
            match h.tailcall {
                TailCallMode::Hint => {
                    f.attr("tailcall", Attr::unit());
                }
                TailCallMode::Always => {
                    f.attr("musttail", Attr::unit());
                }
                TailCallMode::Never => {
                    f.attr("notail", Attr::unit());
                }
                TailCallMode::Default => {}
            }
        }
        if !comptime && tree.kind(body) == K::IrBody {
            let param_idents: smallvec::SmallVec<[dark_lang_common::value_store::IdentifierId; 8]> = h
                .params
                .iter()
                .zip(&params)
                .filter_map(|(p, t)| t.map(|_| p.name))
                .collect();
            let mut ir_types: smallvec::SmallVec<[(&str, Ty); 4]> = smallvec::SmallVec::new();
            for (i, p) in h.params.iter().enumerate() {
                if let Some(Some(t)) = inst.binders.get(i) {
                    let concrete = fx.concrete(*t);
                    if let Ok(Some(ir_t)) = fx.ir(self, func, concrete) {
                        ir_types.push((ids.get(p.name), ir_t));
                    }
                }
            }
            if let Some(ext_e) = entity.owner
                && let Some(Header::Extension { target, binders: eb, .. }) = s.entities.header(ext_e)
            {
                let self_ty = if !inst.ext.is_empty() {
                    crate::types::subst::subst(s, *target, ext_e, &inst.ext)
                } else {
                    *target
                };
                if let Ok(Some(ir_t)) = fx.ir(self, func, self_ty) {
                    ir_types.push(("Self", ir_t));
                }
                for (k, &b_name) in eb.iter().enumerate() {
                    if let Some(CtValue::Type(bt)) = inst.ext.get(k)
                        && let Ok(Some(ir_t)) = fx.ir(self, func, *bt)
                    {
                        ir_types.push((ids.get(b_name), ir_t));
                    }
                }
            }
            let tokens = s.sources.lexed_arc(file).clone();
            let open = dark_lang_common::lexer::token_buffer::TokenIndex::new(
                tree.span(body).start_index().value() + 1,
            );
            let cst = tree
                .ir_section(body)
                .ok_or_else(|| FnFail::Fail(format!("the IR at {} didn't parse", place(s, file, open))))?;
            let consumer = s.consumer.clone();
            let section = dark_lang_dil::parser::convert::Section {
                buf: tokens,
                cst,
                source,
            };
            if f.define_from_ir(section, &param_idents, &ir_types, &consumer, s.codes.clone()).is_none() {
                return Err(FnFail::Fail(format!("the IR at {} doesn't convert", place(s, file, open))));
            }
            return Ok(());
        }
        let is_gen_body = !comptime
            && result.is_some()
            && h.result.is_some_and(|r| {
                let concrete_r = fx.concrete(r);
                s.well_known.coroutine.is_some_and(|ge| {
                    matches!(s.types.get(concrete_r), crate::types::ty::Type::Nominal { entity, .. } if *entity == ge)
                })
            })
            && core.nodes.iter().any(|n| matches!(n.kind, crate::desugar::core::Kind::Yield(_)));

        if is_gen_body {
            let gen_ty = result.expect("generator return type");
            let step_name = format!("{name}$step");
            let ctx = s.vm.context();
            let rules = dark_lang_dil::parser::ir::layout::Rules::of(&s.build.target);
            // Compute byte offsets for captured runtime parameters inside `buf` starting at offset 8
            // (after `state: i32` at 0..4 and `pad: i32` at 4..8).
            let mut cur_off: u64 = 8;
            let mut param_offsets: smallvec::SmallVec<[Option<(Ty, u64)>; 8]> = smallvec::SmallVec::with_capacity(params.len());
            for &pt in &params {
                if let Some(ty) = pt {
                    let lay = dark_lang_dil::parser::ir::layout::layout_for(rules, &ctx, ty.ir())
                        .unwrap_or(dark_lang_dil::parser::ir::layout::TypeLayout { size: 8, align: 8 });
                    let align = lay.align.max(1);
                    let off = cur_off.div_ceil(align) * align;
                    cur_off = off + lay.size;
                    param_offsets.push(Some((ty, off)));
                } else {
                    param_offsets.push(None);
                }
            }
            let header_size = cur_off.div_ceil(8) * 8;

            // 1. Emit the user-callable constructor `@{name}(params...) -> Coroutine(Y, ...)`.
            let fref = f.define(|b, values| {
                let ptr_ty = b.ptr();
                let i1_ty = b.i1();
                let i8_ty = b.i8();
                let i32_ty = b.i32();
                let step_fn_ty = fx.fn_ir_type(&[ptr_ty, ptr_ty], &[i1_ty]);
                let c1 = b.const_int(b.i64(), 1);
                let gen_slot = b
                    .op("llvm.alloca")
                    .operand(c1)
                    .attr("elem_type", Attr::ty(gen_ty))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("alloca");
                let zero32 = b.const_int(i32_ty, 0);
                b.op("llvm.store").operand(zero32).operand(gen_slot).build();
                let mut given = values.iter().copied();
                for po in &param_offsets {
                    if let Some((_, off)) = po {
                        if let Some(v) = given.next() {
                            let idx = Attr::List(vec![Attr::Int((*off as i128).into())]);
                            let dst = b
                                .op("llvm.getelementptr")
                                .operand(gen_slot)
                                .attr("elem_type", Attr::ty(i8_ty))
                                .attr("rawConstantIndices", idx)
                                .result(ptr_ty)
                                .build()
                                .iter()
                                .next()
                                .copied()
                                .expect("gep");
                            b.op("llvm.store").operand(v).operand(dst).build();
                        }
                    }
                }
                // Field 1 of `Coroutine` is `step: fn.thin(Ptr(u8), Ptr(T)) -> bool`.
                let step_ptr = b
                    .op("llvm.getelementptr")
                    .operand(gen_slot)
                    .attr("elem_type", Attr::ty(gen_ty))
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(0i128.into()), Attr::Int(1i128.into())]))
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("gep step");
                let step_fn = b
                    .op("func.constant")
                    .attr("value", Attr::sym(&step_name))
                    .result(step_fn_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("func.constant");
                let step_raw = b
                    .op("builtin.unrealized_conversion_cast")
                    .operand(step_fn)
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("cast step_fn to ptr");
                b.op("llvm.store").operand(step_raw).operand(step_ptr).build();
                let gen_val = b
                    .op("llvm.load")
                    .operand(gen_slot)
                    .result(gen_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("load gen");
                b.ret(&[gen_val]);
                Values::new()
            });
            emitted.push(fref);

            // 2. Emit the state-machine step function `@{name}$step(%frame, %out) -> i1`,
            //    which `CoroSplitPass` splits at every `coro.yield` into a `cf.switch`.
            let ptr_ty = b.ptr();
            let i1_ty = b.i1();
            let i8_ty = b.i8();
            let mut sf = b.func(&step_name);
            sf.private()
                .args(&[("frame", ptr_ty), ("out", ptr_ty)])
                .returns(&[i1_ty])
                .attr("generator", Attr::unit())
                .attr("coro_frame_header", Attr::Int((header_size as i128).into()));
            let sref = sf.define(|b, values| {
                let frame_ptr = values[0];
                fx.in_generator_step = true;
                fx.params = param_offsets
                    .iter()
                    .map(|po| {
                        let (ty, off) = (*po)?;
                        let idx = Attr::List(vec![Attr::Int((off as i128).into())]);
                        let src = b
                            .op("llvm.getelementptr")
                            .operand(frame_ptr)
                            .attr("elem_type", Attr::ty(i8_ty))
                            .attr("rawConstantIndices", idx)
                            .result(ptr_ty)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .expect("gep param");
                        b.op("llvm.load").operand(src).result(ty).build().iter().next().copied()
                    })
                    .collect();
                let out = fx.slots(self, b).and_then(|()| fx.lower(self, b, source, core.root));
                if let Err(e) = out {
                    failed = Some(e);
                } else if !b.is_terminated() {
                    let z = b.const_int(i1_ty, 0);
                    b.ret(&[z]);
                }
                Values::new()
            });
            emitted.push(sref);
            match failed {
                Some(_) if !self.need.is_empty() => {
                    b.rollback_funcs(&emitted, ckpt);
                    return Err(FnFail::NeedBeforeEmit);
                }
                Some(e) => return Err(FnFail::Fail(e)),
                None => {}
            }
            return Ok(());
        }

        let fref = f.define(|b, values| {
            // each run-time parameter's value, by its place in the signature
            let mut given = values.iter().copied();
            fx.params = params.iter().map(|t| t.and_then(|_| given.next())).collect();
            let out = fx.slots(self, b).and_then(|()| fx.lower(self, b, source, core.root));
            if let Err(e) = out {
                failed = Some(e);
            } else if !b.is_terminated() {
                let returns_never = h.result.is_some_and(|r| matches!(s.types.get(r), crate::types::ty::Type::Never));
                if result.is_none() && !returns_never {
                    if let Err(e) = fx.lower_posts(self, b, source, None, false) {
                        failed = Some(e);
                    }
                    b.ret(&[]);
                } else {
                    b.op("llvm.unreachable").build();
                }
            }
            Values::new()
        });
        emitted.push(fref);
        if let Some(pre) = &pre_name
            && failed.is_none()
        {
            let mut g = b.func(pre);
            g.private().args(&args).attr("contract_of", Attr::sym(name));
            emitted.push(g.define(|b, values| {
                let mut given = values.iter().copied();
                fx.params = params.iter().map(|t| t.and_then(|_| given.next())).collect();
                let out = fx.slots(self, b).and_then(|()| core.contract.iter().try_for_each(|&st| fx.lower(self, b, source, st).map(|_| ())));
                if let Err(e) = out {
                    failed = Some(e);
                }
                b.ret(&[]);
                Values::new()
            }));
        }
        if let Some((parts, ty, measure, up)) = &measure
            && failed.is_none()
        {
            let mut g = b.func(measure);
            let returns: smallvec::SmallVec<[Ty; 2]> = parts.iter().map(|_| *ty).collect();
            g.private().args(&args).returns(&returns).attr("contract_of", Attr::sym(name));
            if *up {
                g.attr("increases", Attr::unit());
            }
            emitted.push(g.define(|b, values| {
                let mut given = values.iter().copied();
                fx.params = params.iter().map(|t| t.and_then(|_| given.next())).collect();
                let lowered = fx.slots(self, b).and_then(|()| parts.iter().map(|&p| fx.lower(self, b, source, p)).collect::<Result<smallvec::SmallVec<[Option<Value>; 2]>, String>>());
                match lowered.map(|values| values.into_iter().collect::<Option<smallvec::SmallVec<[Value; 2]>>>()) {
                    Ok(Some(values)) => b.ret(&values),
                    Ok(None) => failed = Some("a measure of no run-time value".to_owned()),
                    Err(e) => failed = Some(e),
                }
                Values::new()
            }));
        }
        if let Some(post) = &post_name
            && failed.is_none()
        {
            let mut inputs = args.clone();
            inputs.extend(result.map(|t| ("result", t)));
            let mut g = b.func(post);
            g.private().args(&inputs).attr("contract_of", Attr::sym(name));
            emitted.push(g.define(|b, values| {
                let mut given = values.iter().copied();
                fx.params = params.iter().map(|t| t.and_then(|_| given.next())).collect();
                let returned = given.next();
                let out = fx.slots(self, b).and_then(|()| {
                    for &st in &core.olds {
                        fx.lower(self, b, source, st)?;
                    }
                    // what comes after reads memory as the call left it
                    let i1 = b.i1();
                    b.op("arith.constant").attr("value", Attr::Bool(true)).attr("oldsRead", Attr::unit()).result(i1).build();
                    for &(local, check) in &core.posts {
                        if let Some(v) = returned {
                            fx.slots[local.0 as usize] = Slot::Value(v);
                        }
                        fx.lower(self, b, source, check)?;
                    }
                    Ok(())
                });
                if let Err(e) = out {
                    failed = Some(e);
                }
                b.ret(&[]);
                Values::new()
            }));
        }
        match failed {
            Some(_) if !self.need.is_empty() => {
                b.rollback_funcs(&emitted, ckpt);
                return Err(FnFail::NeedBeforeEmit);
            }
            Some(e) => return Err(FnFail::Fail(e)),
            None => {}
        }
        if !core.closures.is_empty() {
            if let Err(err) = self.lower_closures(s, stages, b, inst, file, tree, h, entity.owner, source, name, &core.nodes, &core.closures, &mut emitted) {
                if matches!(err, FnFail::NeedBeforeEmit | FnFail::NeedDuringEmit) {
                    b.rollback_funcs(&emitted, ckpt);
                    return Err(FnFail::NeedBeforeEmit);
                }
                return Err(err);
            }
        }
        Ok(())
    }

    /// Recursively lowers all lambda-lifted [`ClosureBody`]s owned by `parent_sym`.
    #[allow(clippy::too_many_arguments)]
    fn lower_closures(
        &mut self,
        s: &Session,
        stages: &Stages,
        b: &mut Builder,
        inst: &Instance,
        file: FileId,
        tree: &Tree,
        h: &FnHeader,
        ext: Option<EntityId>,
        source: u32,
        parent_sym: &str,
        parent_nodes: &[crate::desugar::core::Node],
        closures: &[crate::desugar::core::ClosureBody],
        emitted: &mut smallvec::SmallVec<[dark_lang_dil::builder::FuncRef; 4]>,
    ) -> Result<(), FnFail> {
        let ptr_ty = b.ptr();
        for (idx, cl) in closures.iter().enumerate() {
            let cl_sym = format!("{parent_sym}$cl{idx}");
            if let Some(key) = &cl.outline_key {
                if let Some(owner) = self.outlined_helpers.get(key) {
                    if owner != &cl_sym {
                        continue;
                    }
                } else {
                    self.outlined_helpers.insert(key.clone(), cl_sym.clone());
                }
            }
            let mut param_by_ptr_flags = smallvec::SmallVec::<[bool; 4]>::with_capacity(1 + cl.params.len());
            // Param 0 is `%env: !llvm.ptr` (raw pointer, not a Dark param-by-ptr)
            param_by_ptr_flags.push(false);
            let mut fx = FnCx {
                s,
                stages,
                file,
                tree,
                tokens: s.sources.lexed(file),
                h,
                inst,
                me: inst.f,
                ext,
                sym_name: &cl_sym,
                is_closure: true,
                in_generator_step: false,
                comptime_vm: self.reuse,
                dil_generic_params: smallvec::SmallVec::new(),
            dil_value_params: smallvec::SmallVec::new(),
            dil_unsigned_mask: 0,
                closure_param_by_ptr: None,
                closure_moves: 0,
                restore: None,
                core: &cl.body,
                params: Vec::new(),
                slots: Vec::new(),
                drop_flags: FastMap::default(),
                param_drop_slots: FastMap::default(),
                iter_arg_locals: smallvec::SmallVec::new(),
                has_mem_slots: false,
                loops: FastMap::default(),
                single_block: false,
                top: true,
                ivs: FastMap::default(),
                affine_ivs: Default::default(),
                scratch: FastMap::default(),
                affine_depth: 0,
                entry_block: None,
                affine_preheader: None,
                top_locals: Default::default(),
                last_loc: NodeId::INVALID,
                last_exp_loc: None,
            };
            let map_err = |lw: &Self, e: String| {
                if !lw.need.is_empty() { FnFail::NeedDuringEmit } else { FnFail::Fail(e) }
            };
            let mut param_ir_tys: smallvec::SmallVec<[Option<Ty>; 8]> =
                smallvec::SmallVec::with_capacity(1 + cl.params.len());
            // Thin closures (`fn.thin(...)`) have no captures and emit directly with NO `%env` parameter.
            param_ir_tys.push(if cl.is_thin { None } else { Some(ptr_ty) });
            for (pi, &pty) in cl.params.iter().enumerate() {
                let cty = fx.concrete(pty);
                let mode = cl.param_modes.get(pi).copied().unwrap_or(crate::types::header::Mode::Default);
                let by_ptr = matches!(mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                    || fx.type_pass_by_ptr(cty);
                param_by_ptr_flags.push(by_ptr);
                // (`Param(0)` is the environment)
                if mode == crate::types::header::Mode::Move && pi < 63 {
                    fx.closure_moves |= 1 << (1 + pi);
                }
                let ir = fx.ir(self, cl.at, cty).map_err(|e| map_err(self, e))?;
                param_ir_tys.push(ir.map(|t| if by_ptr { ptr_ty } else { t }));
            }
            fx.closure_param_by_ptr = Some(param_by_ptr_flags);
            let res_ty = fx.concrete(cl.result);
            let result = fx.ir(self, cl.at, res_ty).map_err(|e| map_err(self, e))?;
            let returns: smallvec::SmallVec<[Ty; 1]> = result.into_iter().collect();

            // Compute env struct type and field byte offsets (matching `lower_make_closure` field order).
            let mut cap_ir_tys: smallvec::SmallVec<[(usize, Option<Ty>); 4]> =
                smallvec::SmallVec::with_capacity(cl.captures.len());
            let mut env_field_tys: smallvec::SmallVec<[Ty; 4]> = smallvec::SmallVec::new();
            for (ci, cap) in cl.captures.iter().enumerate() {
                let cty = fx.concrete(cap.ty);
                let field_ty = if cap.by_ref {
                    Some(ptr_ty)
                } else {
                    fx.ir(self, cl.at, cty).map_err(|e| map_err(self, e))?
                };
                if let Some(ft) = field_ty {
                    cap_ir_tys.push((ci, Some(ft)));
                    env_field_tys.push(ft);
                } else {
                    cap_ir_tys.push((ci, None));
                }
            }
            let used_as_some_fn = parent_nodes.iter().any(|nd| {
                matches!(nd.kind, crate::desugar::core::Kind::MakeClosure { closure, .. } if closure == idx as u32)
                    && matches!(s.types.get(fx.concrete(nd.ty)), crate::types::ty::Type::SomeFn { .. })
            });
            let inline_env = (env_field_tys.len() == 1).then(|| {
                let cap_ty = fx.concrete(cl.captures[0].ty);
                expr::closure_inline_env(s, cl, used_as_some_fn, cap_ty)
            }).flatten();
            // (a `fn` environment starts with what drops it, so its captures are a field further on)
            let header = usize::from(!used_as_some_fn);
            let env_struct_ty = (!env_field_tys.is_empty() && inline_env.is_none()).then(|| {
                if used_as_some_fn { fx.tuple_ir_type(&env_field_tys) } else { fx.env_ir_type(ptr_ty, &env_field_tys) }
            });
            let env_offsets = env_struct_ty.and_then(|et| {
                dark_lang_dil::parser::ir::layout::field_offsets(b.module(), s.vm.context(), et.ir())
            });

            let mut arg_names: smallvec::SmallVec<[String; 8]> = smallvec::SmallVec::new();
            let mut sig_args: smallvec::SmallVec<[(&str, Ty); 8]> = smallvec::SmallVec::new();
            for (pi, opt_ty) in param_ir_tys.iter().enumerate() {
                if opt_ty.is_some() {
                    arg_names.push(if pi == 0 { "env".to_owned() } else { format!("p{}", pi - 1) });
                }
            }
            let mut name_i = 0usize;
            for opt_ty in &param_ir_tys {
                if let Some(ty) = *opt_ty {
                    sig_args.push((arg_names[name_i].as_str(), ty));
                    name_i += 1;
                }
            }

            // Direct single-`by_ref` env optimization: when a borrowed `Type::Fn` closure has
            // exactly one capture and it is `by_ref`, the caller passes the captured variable's
            // pointer directly in `%env` (skipping env-struct alloca, store, and reload).

            fx.locate(b, source, cl.at);
            let mut failed = None;
            let is_gpu_run = self.gpu_run_closures.contains(&cl_sym);
            let mut f = b.func(&cl_sym);
            f.private()
                .args(&sig_args)
                .returns(&returns);
            if is_gpu_run {
                f.attr("schedule", Attr::str("gpu"))
                    .attr("noinline", Attr::unit());
            } else {
                f.attr(if cl.inline_hint { "inlinehint" } else { "inline" }, Attr::unit());
            }
            if cl.contextless {
                f.attr("contextless", Attr::unit());
            }
            // (it takes its environment first, so C cannot call it: only a C callback wrapper is handed to C)
            if !cl.is_thin {
                f.attr("closure_abi", Attr::unit());
            }
            // Emit `arg_attrs` for the closure (`nocapture` + `noundef` on `%env`, plus scalar hints on user params)
            // and `res_attrs` on the return so DIL's `vrp`/`mem_opt`/`pea` and LLVM optimize closure calls cleanly.
            {
                let sizer = fx.sizer_self();
                let mut entries: Vec<Attr> = Vec::with_capacity(sig_args.len());
                let mut any = false;
                for (pi, opt_ty) in param_ir_tys.iter().enumerate() {
                    let Some(ir_ty) = *opt_ty else { continue };
                    if pi == 0 {
                        any = true;
                        let mut env_attrs = vec![("nocapture", Attr::Unit), ("noundef", Attr::Unit)];
                        if !cl.captures.is_empty() && !matches!(inline_env, Some(expr::InlineEnv::DirectWord { .. })) {
                            env_attrs.push(("nonnull", Attr::Unit));
                        }
                        entries.push(Attr::dict(env_attrs));
                    } else if let Some(&raw_pty) = cl.params.get(pi - 1) {
                        let pty = fx.concrete(raw_pty);
                        let hints = sizer.scalar_hints(pty, ir_ty.ir());
                        let mut pattrs: Vec<(&str, Attr)> = Vec::new();
                        if let Some((lo_u, hi_u, bits)) = hints.range {
                            let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
                            let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
                            pattrs.push(("lo", Attr::int_of(ir_ty, lo)));
                            pattrs.push(("hi", Attr::int_of(ir_ty, hi)));
                        }
                        if hints.nonnull {
                            pattrs.push(("nonnull", Attr::Unit));
                        }
                        if hints.noundef {
                            pattrs.push(("noundef", Attr::Unit));
                        }
                        if !pattrs.is_empty() {
                            any = true;
                        }
                        entries.push(Attr::dict(pattrs));
                    } else {
                        entries.push(Attr::dict(Vec::<(&str, Attr)>::new()));
                    }
                }
                if any {
                    f.attr("arg_attrs", Attr::List(entries));
                }
                if let Some(res_ir) = result {
                    let rty = fx.concrete(cl.result);
                    let hints = sizer.scalar_hints(rty, res_ir.ir());
                    let mut rattrs: Vec<(&str, Attr)> = Vec::new();
                    if let Some((lo_u, hi_u, bits)) = hints.range {
                        let lo = crate::types::ty::pattern_to_i128(lo_u, bits, true);
                        let hi = crate::types::ty::pattern_to_i128(hi_u, bits, true);
                        rattrs.push(("lo", Attr::int_of(res_ir, lo)));
                        rattrs.push(("hi", Attr::int_of(res_ir, hi)));
                    }
                    if hints.nonnull {
                        rattrs.push(("nonnull", Attr::Unit));
                    }
                    if hints.noundef {
                        rattrs.push(("noundef", Attr::Unit));
                    }
                    if !rattrs.is_empty() {
                        f.attr("res_attrs", Attr::List(vec![Attr::dict(rattrs)]));
                    }
                }
            }
            let heap = !used_as_some_fn && inline_env.is_none() && expr::closure_on_heap(cl);
            let cl_ref = f.define(|b, values| {
                let mut given = values.iter().copied();
                fx.params = param_ir_tys.iter().map(|t| t.and_then(|_| given.next())).collect();
                let out = fx.slots(self, b).and_then(|()| {
                    // Unpack captured outer bindings lazily per field from `%env` into their closure locals
                    // (avoids loading the entire env struct when only a subset of fields are read or mutated).
                    if let (Some(inline), Some(env_ptr)) = (inline_env, fx.params[0]) {
                        let cap = cl.captures[0];
                        let ft = env_field_tys[0];
                        let unpacked = fx.unpack_inline_env(b, cl.at, env_ptr, ft, inline)?;
                        fx.store_local_slot(b, cap.local, unpacked);
                    } else if let (Some(_), Some(env_ptr)) = (env_struct_ty, fx.params[0]) {
                        let mut field_idx = 0usize;
                        for &(ci, info) in &cap_ir_tys {
                            let Some(ft) = info else { continue };
                            let cap = cl.captures[ci];
                            let cap_local = cap.local;
                            let byte_off = env_offsets
                                .as_ref()
                                .and_then(|offs| offs.get(field_idx + header).copied())
                                .ok_or_else(|| fx.not_yet(cl.at, "closure env field offset"))?;
                            let field_ptr = fx.gep_byte_offset(b, cl.at, env_ptr, byte_off)?;
                            if !cap.by_ref && cl.body.locals[cap_local.0 as usize].assigned {
                                // Mutated by-value capture (e.g. `{ [count = 0] count = count + 1 }`):
                                // point directly into `%env` using the exact reordered struct field offset!
                                fx.slots[cap_local.0 as usize] = Slot::Ptr(field_ptr, ft);
                            } else {
                                let loaded = b
                                    .op("llvm.load")
                                    .operand(field_ptr)
                                    .result(ft)
                                    .build()
                                    .iter()
                                    .next()
                                    .copied()
                                    .ok_or_else(|| fx.not_yet(cl.at, "closure env field load"))?;
                                fx.store_local_slot(b, cap_local, loaded);
                            }
                            if (cl.consumes_captures || cl.called_once) && !cap.by_ref {
                                fx.set_drop_flag(b, crate::desugar::core::DropTarget::Local(cap_local), true);
                            }
                            field_idx += 1;
                        }
                        if cl.consumes_captures && !cl.called_once && !used_as_some_fn && !cl.is_thin {
                            // This one-shot body now owns all by-value captures (dropping any unmoved ones
                            // itself). Swap the env's drop hook so `drop_glue` only frees the heap block.
                            let next_hook = fx.env_header(b, cl.at, heap.then(|| format!("{cl_sym}$free")))?;
                            b.op("llvm.store").operand(next_hook).operand(env_ptr).build();
                        }
                    }
                    fx.lower(self, b, source, cl.body.root)
                });
                if let Err(e) = out {
                    failed = Some(e);
                } else if !b.is_terminated() {
                    if result.is_none() {
                        if let Err(e) = fx.lower_posts(self, b, source, None, false) {
                            failed = Some(e);
                        }
                        b.ret(&[]);
                    } else {
                        b.op("llvm.unreachable").build();
                    }
                }
                Values::new()
            });
            emitted.push(cl_ref);
            if used_as_some_fn && !cl.is_thin && !is_gpu_run {
                let mut args: smallvec::SmallVec<[(&str, Ty); 8]> = sig_args.clone();
                args[0] = ("env", ptr_ty);
                let mut view = b.func(&format!("{cl_sym}$view"));
                view.private().args(&args).returns(&returns).attr("inline", Attr::unit());
                if cl.contextless {
                    view.attr("contextless", Attr::unit());
                }
                emitted.push(view.define(|b, values| {
                    let at = typeinfo::emit_byte_gep_to(b, values[0], 8);
                    let held = b.op("llvm.load").operand(at).result(ptr_ty).build().iter().next().copied().unwrap_or(Value::POISON);
                    let mut given: smallvec::SmallVec<[Value; 8]> = values.iter().copied().collect();
                    given[0] = held;
                    let mut call = b.op("func.call").attr("callee", Attr::sym(&cl_sym));
                    for &v in &given {
                        call = call.operand(v);
                    }
                    for &ty in &returns {
                        call = call.result(ty);
                    }
                    let back: smallvec::SmallVec<[Value; 1]> = call.build().iter().copied().collect();
                    b.ret(&back);
                    Values::new()
                }));
            }
            // a view that was given the value (not lent it) drops the fields it holds
            if used_as_some_fn
                && !is_gpu_run
                && let Some(held) = fx.closure_drop_hook(self, cl.at, cl).map_err(|e| if self.need.is_empty() { FnFail::Fail(e) } else { FnFail::NeedDuringEmit })?
                && let Some(offsets) = env_offsets.as_ref()
            {
                let mut drop_view = b.func(&format!("{cl_sym}$viewdrop"));
                drop_view
                    .private()
                    .args(&[("env", ptr_ty)])
                    .returns(&[])
                    .attr("inline", Attr::unit())
                    .attr("env_drop", Attr::unit())
                    .attr("arg_attrs", Attr::List(vec![Attr::dict(vec![("mut", Attr::Unit)])]));
                if cl.contextless {
                    drop_view.attr("contextless", Attr::unit());
                }
                emitted.push(drop_view.define(|b, values| {
                    let at = typeinfo::emit_byte_gep_to(b, values[0], 8);
                    let value = b.op("llvm.load").operand(at).result(ptr_ty).build().iter().next().copied().unwrap_or(Value::POISON);
                    for (field, glue) in &held {
                        let at = typeinfo::emit_byte_gep_to(b, value, offsets[*field]);
                        b.op("func.call").attr("callee", Attr::sym(glue)).operand(at).build();
                    }
                    b.ret(&[]);
                    Values::new()
                }));
            }
            // what drops the values its environment holds: a `fn` value calls it, a `some fn` value is dropped by its type
            let hook = if used_as_some_fn || cl.called_once || inline_env.is_some() || failed.is_some() {
                None
            } else {
                let held = fx.closure_drop_hook(self, cl.at, cl).map_err(|e| if self.need.is_empty() { FnFail::Fail(e) } else { FnFail::NeedDuringEmit })?;
                held.or_else(|| heap.then(Vec::new))
            };
            // the bytes of a heap environment, to give back
            let env_size = env_struct_ty
                .and_then(|t| dark_lang_dil::parser::ir::layout::layout_of(b.module(), s.vm.context(), t.ir()))
                .map_or(0, |l| l.size);
            if let (Some(held), Some(offsets)) = (hook, env_offsets.as_ref()) {
                let mut drop_fn = b.func(&format!("{cl_sym}$drop"));
                drop_fn
                    .private()
                    .args(&[("env", ptr_ty)])
                    .returns(&[])
                    .attr("inline", Attr::unit())
                    .attr("env_drop", Attr::unit())
                    .attr("arg_attrs", Attr::List(vec![Attr::dict(vec![("mut", Attr::Unit)])]));
                if cl.contextless {
                    drop_fn.attr("contextless", Attr::unit());
                }
                emitted.push(drop_fn.define(|b, values| {
                    for (field, glue) in &held {
                        let at = typeinfo::emit_byte_gep_to(b, values[0], offsets[*field + 1]);
                        b.op("func.call").attr("callee", Attr::sym(glue)).operand(at).build();
                    }
                    if heap {
                        let i8_ty = b.i8();
                        let bytes = b.memref(&[-1i64], i8_ty);
                        let len = b.const_index(env_size as i64);
                        let block = b.op("memref.from_ptr").operand(values[0]).operand(len).result(bytes).build();
                        let block = block.iter().next().copied().unwrap_or(Value::POISON);
                        b.op("memref.dealloc").operand(block).attr("unchecked", Attr::unit()).build();
                    }
                    b.ret(&[]);
                    Values::new()
                }));
                if cl.consumes_captures && heap {
                    let mut free_fn = b.func(&format!("{cl_sym}$free"));
                    free_fn
                        .private()
                        .args(&[("env", ptr_ty)])
                        .returns(&[])
                        .attr("inline", Attr::unit())
                        .attr("env_drop", Attr::unit())
                        .attr("arg_attrs", Attr::List(vec![Attr::dict(vec![("mut", Attr::Unit)])]));
                    if cl.contextless {
                        free_fn.attr("contextless", Attr::unit());
                    }
                    emitted.push(free_fn.define(|b, values| {
                        let i8_ty = b.i8();
                        let bytes = b.memref(&[-1i64], i8_ty);
                        let len = b.const_index(env_size as i64);
                        let block = b.op("memref.from_ptr").operand(values[0]).operand(len).result(bytes).build();
                        let block = block.iter().next().copied().unwrap_or(Value::POISON);
                        b.op("memref.dealloc").operand(block).attr("unchecked", Attr::unit()).build();
                        b.ret(&[]);
                        Values::new()
                    }));
                }
            }
            match failed {
                Some(_) if !self.need.is_empty() => return Err(FnFail::NeedDuringEmit),
                Some(e) => return Err(FnFail::Fail(e)),
                None => {}
            }
            if !cl.body.closures.is_empty() {
                self.lower_closures(s, stages, b, inst, file, tree, h, ext, source, &cl_sym, &cl.body.nodes, &cl.body.closures, emitted)?;
            }
        }
        Ok(())
    }
}

/// The core of a function that has none (a declaration).
static EMPTY: std::sync::LazyLock<crate::desugar::core::Body> = std::sync::LazyLock::new(|| crate::desugar::core::Body {
    posts: Box::default(),
    contract: Box::default(),
    olds: Box::default(),
    measure: None,
    file: FileId::INVALID,
    nodes: vec![crate::desugar::core::Node {
        kind: crate::desugar::core::Kind::Return(None),
        ty: TypeId::INVALID,
        at: NodeId::INVALID,
    }],
    locals: Vec::new(),
    args: Vec::new(),
    items: Vec::new(),
    fields: Vec::new(),
    exp_locs: Vec::new(),
    closures: Vec::new(),
    ct_quotes: Vec::new(),
    ct_token_quotes: Vec::new(),
    ct_interps: Vec::new(),
    const_args: Vec::new(),
    local_consts: Box::new([]),
    call_tailcalls: Box::new([]),
    loop_hints: Box::new([]),
    root: crate::desugar::core::CoreId(0),
    owned: Box::default(),
    copies: Box::default(),
});

/// One function's lowering.
pub(super) struct FnCx<'a> {
    pub(super) s: &'a Session,
    pub(super) stages: &'a Stages,
    pub(super) file: FileId,
    pub(super) tree: &'a Tree,
    pub(super) tokens: &'a Tokens,
    pub(super) h: &'a FnHeader,
    pub(super) inst: &'a Instance,
    pub(super) me: EntityId,
    pub(super) ext: Option<EntityId>,
    /// Current DIL function/closure symbol name (prefix for nested lambda-lifted closures).
    pub(super) sym_name: &'a str,
    /// True while lowering a lambda-lifted [`ClosureBody`].
    pub(super) is_closure: bool,
    pub(super) in_generator_step: bool,
    /// True when lowering for the comptime DIL VM (`Lowerer::reuse == true`).
    pub(super) comptime_vm: bool,
    /// Active DIL `!gen.t<pos: bound>` parameters when lowering a generic template once (`(owner, dark_param_index, dil_ty)`).
    pub(super) dil_generic_params: smallvec::SmallVec<[(EntityId, u16, Ty); 4]>,
    pub(super) dil_value_params:
        smallvec::SmallVec<[(EntityId, u16, dark_lang_dil::parser::ir::types::GenericVar); 2]>,
    pub(super) dil_unsigned_mask: u64,
    /// Per-parameter by-ptr flags when lowering a [`ClosureBody`] (`param 0 = %env` is `false`).
    pub(super) closure_param_by_ptr: Option<smallvec::SmallVec<[bool; 4]>>,
    /// Bit `i`: the closure body being lowered takes its `Param(i)`, and frees it.
    pub(super) closure_moves: u64,
    /// Where this body shows the `@invariant`s it breaks again (found when first needed).
    pub(super) restore: Option<Box<invariant::Restore>>,
    /// The body without its sugar: what is lowered.
    pub(super) core: &'a crate::desugar::core::Body,
    pub(super) params: Vec<Option<Value>>,
    /// Each local's value or slot, by its number.
    pub(super) slots: Vec<Slot>,
    /// Entry-block `i1` drop flags allocated only for locals/move-params whose concrete type `needs_drop`.
    pub(super) drop_flags: FastMap<crate::desugar::core::DropTarget, Value>,
    /// Entry-block stack spill slots for by-value `move` parameters whose concrete type `needs_drop`.
    pub(super) param_drop_slots: FastMap<u16, Value>,
    /// Outer `Slot::Mem` accumulators temporarily promoted to `scf.for` `iter_args` SSA values.
    pub(super) iter_arg_locals: smallvec::SmallVec<[crate::desugar::core::LocalId; 4]>,
    /// True iff `self.slots` contains at least one `Slot::Mem` (O(1) bypass for `collect_scf_iter_args`).
    pub(super) has_mem_slots: bool,
    /// The `cf` loops' targets, for their `break`s and `continue`s.
    pub(super) loops: FastMap<crate::desugar::core::LoopId, control::Targets>,
    /// Building in a region that must stay one block (a structured loop's body): an `if` goes in `scf.execute_region`.
    pub(super) single_block: bool,
    /// Building in the function's own region: a value made here is a valid affine symbol.
    pub(super) top: bool,
    /// The counters of the loops around, as `index` (an affine loop's are valid dimensions).
    pub(super) ivs: FastMap<crate::desugar::core::LocalId, Value>,
    /// Which of those are `affine.for` counters: valid affine dimensions (an `scf.for`'s isn't).
    pub(super) affine_ivs: dark_lang_adt::map::FastSet<crate::desugar::core::LocalId>,
    /// How many `affine.for`s are around.
    pub(super) affine_depth: u32,
    /// Entry block of the function/closure being lowered, used to hoist temporary `llvm.alloca`s.
    pub(super) entry_block: Option<dark_lang_dil::builder::Block>,
    /// Block immediately enclosing the outermost `affine.for`, used to hoist loop-invariant inner bounds.
    pub(super) affine_preheader: Option<dark_lang_dil::builder::Block>,
    /// Immutable locals bound at `self.top == true` (valid affine symbols inside nested `affine.for`s).
    pub(super) top_locals: dark_lang_adt::map::FastSet<crate::desugar::core::LocalId>,
    /// A slot per enum payload storage type, made at the function's start: where a payload is put in and read out of it.
    pub(super) scratch: FastMap<Ty, Value>,
    /// Last AST node passed to `locate()`, avoiding duplicate `b.loc_tokens` calls for adjacent core nodes.
    pub(super) last_loc: NodeId,
    /// Last expansion-file range passed to `locate_core()`, avoiding duplicate `b.loc_callsite` calls.
    pub(super) last_exp_loc: Option<crate::comptime::expansion::ExpansionRange>,
}

/// Where a local lives.
#[derive(Clone, Copy)]
pub(super) enum Slot {
    /// No run-time value (`()`), or not bound yet.
    None,
    Value(Value),
    /// A one-element `memref` (assigned after it is declared).
    Mem(Value),
    /// An address-taken stack slot (`llvm.alloca 1 x !T`), used when borrowed into a dynamic container (`Dyn`).
    Ptr(Value, Ty),
}

impl<'a> FnCx<'a> {
    pub(super) fn not_yet(&self, n: NodeId, what: &str) -> String {
        self.not_yet_in(self.file, n, what)
    }

    pub(super) fn not_yet_in(&self, file: FileId, n: NodeId, what: &str) -> String {
        let tree = self.s.sources.tree(file);
        if n.index() < tree.len() {
            let at = tree.span(n).start_index();
            format!("{what} isn't lowered yet ({})", place(self.s, file, at))
        } else {
            format!("{what} isn't lowered yet (in expanded code)")
        }
    }
}
