//! Deterministic parallel task execution (`ParallelDriver` for `Session`, frontend-arch.md section 11).
//!
//! `Lex`, `Parse`, `Header`, `Size`, `Check`, and `Desugar` tasks run concurrently across rayon worker threads with
//! read-only access to `&Session` and thread-local [`WorkerScratch`] (caches, pooled `Walk`s). Outputs are collected
//! in exact `TaskId` order and committed sequentially so diagnostics, `Side` tables, `Header`s, and `Body` cores are
//! byte-identical to single-threaded execution.
//!
//! `Declare` (entity ID assignment) and `Run` (shared mutable compile-time VM) stay sequential.

use std::sync::{Arc, Mutex};

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::basic::Diagnostic;
use dark_lang_diagnostics::consumer::Consumer;
use smallvec::SmallVec;

use crate::check::report::report_checked;
use crate::check::side::{Iteration, Side, SideSlab};
use crate::check::{CheckCaches, Checker, Problem, Walk};
use crate::comptime::fold::{Folder, Located, Stop};
use crate::desugar::core::Body;
use crate::ids::{EntityId, FileId};
use crate::report::report_fold_problems;
use crate::sched::task::{AnyTask, CheckTask, DesugarTask, HeaderTask, LexTask, ParseTask, SizeTask};
use crate::sched::{Cx, ParallelDriver, Step};
use crate::session::Session;
use crate::syntax::forms::Forms;
use crate::syntax::{self, NodeId, NodeKind, ParseCx, Tokens, Tree};
use crate::types::header::{self, Header};
use crate::types::layout::{Layout, SizeStop, Sizer};
use crate::units::entity::{EntityKind, Flavour};
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// Captures diagnostics emitted during a parallel `Lex` or `Parse` task for deterministic replay at commit time.
#[derive(Default)]
struct BufferConsumer(Mutex<Vec<Diagnostic>>);

impl BufferConsumer {
    fn take(&self) -> Vec<Diagnostic> {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    }
}

impl Consumer for BufferConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(d);
        Ok(())
    }
}

/// Per-chunk scratch reused across waves in `Scheduler::run_parallel` so worker caches, `Walk` buffers,
/// working `Side` buffer, and completed-body `SideSlab` all stay warm with minimal heap allocations.
pub struct WorkerScratch {
    caches: CheckCaches,
    walk_pool: Vec<Walk>,
    /// Reusable working `Side` buffer for a `CheckTask` inside this chunk (avoiding per-function heap allocs).
    side_buf: Side,
    /// Flat per-chunk slab holding completed bodies' dense side-table slices until sequential commit.
    slab: SideSlab,
}

impl Default for WorkerScratch {
    fn default() -> Self {
        WorkerScratch {
            caches: CheckCaches::default(),
            walk_pool: Vec::new(),
            side_buf: Side::slice(0, 0),
            slab: SideSlab::default(),
        }
    }
}

/// Rare side-table maps and diagnostics produced by a completed `CheckTask` (boxed only when non-empty).
pub struct CheckExtras {
    iterations: dark_lang_adt::map::FastMap<NodeId, Iteration>,
    known: dark_lang_adt::map::FastMap<NodeId, bool>,
    problems: Vec<(TokenIndex, Problem)>,
    foreign: Vec<Located>,
}

/// Compact deterministic output of one parallel task, committed sequentially in `TaskId` order.
/// Heavy variants are boxed so `Vec<Option<TaskOut>>` stays small and cache-friendly.
pub enum TaskOut {
    /// Task parked, failed, or needs no session mutation.
    Step(Step),
    /// Task needs only to advance `key` and finish.
    Advance(Key),
    Lex(Box<LexOut>),
    Parse(Box<ParseOut>),
    Header(Box<HeaderOut>),
    Size(Box<SizeOut>),
    /// Completed `CheckTask`: dense side arrays live in the chunk's `WorkerScratch::slab` at `(offset, base, len)`.
    CheckDone {
        entity: EntityId,
        file: FileId,
        is_instance: bool,
        slab_offset: u32,
        base: u32,
        len: u32,
        extras: Option<Box<CheckExtras>>,
    },
    Desugar {
        entity: EntityId,
        core: Result<Arc<Body>, String>,
    },
}

pub struct LexOut {
    file: FileId,
    tokens: Arc<Tokens>,
    diags: Vec<Diagnostic>,
}

pub struct ParseOut {
    file: FileId,
    tree: Tree,
    cache_forms: Option<Arc<Forms>>,
    diags: Vec<Diagnostic>,
}

pub struct HeaderOut {
    entity: EntityId,
    built: Result<Header, Stop>,
    problems: Vec<Located>,
}

pub struct SizeOut {
    entity: EntityId,
    sized: Result<Layout, SizeStop>,
}

fn replay_diags(s: &Session, diags: Vec<Diagnostic>) {
    for d in diags {
        let _ = s.consumer.consume(d);
    }
}

impl ParallelDriver for Session {
    type Scratch = WorkerScratch;
    type Output = TaskOut;

    #[inline]
    fn can_parallel(&self, task: &AnyTask) -> bool {
        match task {
            AnyTask::Lex(_)
            | AnyTask::Parse(_)
            | AnyTask::Header(_)
            | AnyTask::Size(_)
            | AnyTask::Desugar(_) => true,
            // A `CheckTask` that already started sequentially wrote into `s.sides[file]`; finish it sequentially.
            AnyTask::Check(c) => c.walk.is_none() || c.local_side.is_some(),
            AnyTask::Declare(_) | AnyTask::Run(_) => false,
        }
    }

    #[inline]
    fn min_chunk(&self, task: &AnyTask) -> usize {
        match task {
            AnyTask::Lex(_) | AnyTask::Parse(_) => 1,
            AnyTask::Check(_) => 16,
            AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Desugar(_) => 64,
            AnyTask::Declare(_) | AnyTask::Run(_) => 1,
        }
    }

    fn prepare_wave(&mut self, stages: &Stages) {
        // Flip `trusted_declared` once before a parallel `CheckTask` wave so workers skip scanning trusted files.
        if !self.trusted_declared && !self.workspace.trusted.is_empty() {
            let ready = self.workspace.trusted.iter().all(|&p| {
                self.sources.files_of(p).into_iter().all(|f| {
                    let key = stages.key(UnitId::File(f), FileStage::Declared);
                    stages.status(key) != (false, false)
                })
            });
            if ready {
                self.trusted_declared = true;
            }
        }
        // Pre-build the shared trusted `Forms` table once before a parallel `ParseTask` wave when all trusted
        // syntax-exporting files have already reached `Grammar`.
        if self.forms.is_none() && !self.workspace.trusted.is_empty() {
            let trusted_files: SmallVec<[FileId; 16]> = self
                .workspace
                .trusted
                .iter()
                .flat_map(|&p| self.sources.files_of(p))
                .collect();
            let all_lexed = trusted_files.iter().all(|&f| {
                let key = stages.key(UnitId::File(f), FileStage::Lexed);
                stages.status(key).0
            });
            if all_lexed {
                let implicit: SmallVec<[FileId; 4]> = trusted_files
                    .into_iter()
                    .filter(|&f| self.sources.get(f).exports_syntax())
                    .collect();
                let all_grammar = implicit.iter().all(|&f| {
                    let key = stages.key(UnitId::File(f), FileStage::Grammar);
                    stages.status(key).0
                });
                if all_grammar {
                    let mut forms = Forms::default();
                    for &f in &implicit {
                        let source = self.sources.get(f);
                        if let (Some(tree), Some(tokens)) = (source.tree.get(), source.lexed.get()) {
                            forms.add_file(tree, tokens, 0, false);
                        }
                    }
                    self.forms = Some(Arc::new(forms));
                }
            }
        }
    }

    fn make_scratch(&self) -> WorkerScratch {
        WorkerScratch {
            caches: CheckCaches {
                lookups: self.check_caches.lookups.clone(),
                type_names: self.check_caches.type_names.clone(),
                ..CheckCaches::default()
            },
            walk_pool: Vec::new(),
            side_buf: Side::slice(0, 0),
            slab: SideSlab::default(),
        }
    }

    fn clear_wave_scratch(&self, scratch: &mut WorkerScratch) {
        scratch.slab.clear();
    }

    fn step_parallel(
        &self,
        stages: &Stages,
        task: &mut AnyTask,
        _made_for: Key,
        scratch: &mut WorkerScratch,
    ) -> TaskOut {
        match task {
            AnyTask::Lex(t) => lex_parallel(self, t),
            AnyTask::Parse(t) => parse_parallel(self, stages, t),
            AnyTask::Header(t) => header_parallel(self, stages, t, scratch),
            AnyTask::Size(t) => size_parallel(self, stages, t),
            AnyTask::Check(t) => check_parallel(self, stages, t, scratch),
            AnyTask::Desugar(t) => desugar_parallel(self, stages, t),
            AnyTask::Declare(_) | AnyTask::Run(_) => unreachable!("sequential task dispatched in parallel"),
        }
    }

    fn commit(&mut self, _task: &mut AnyTask, out: TaskOut, scratch: &mut WorkerScratch, cx: &mut Cx<'_>) -> Step {
        match out {
            TaskOut::Step(step) => step,
            TaskOut::Advance(key) => {
                cx.advance(key);
                Step::Done
            }
            TaskOut::Lex(out) => {
                let LexOut { file, tokens, diags } = *out;
                replay_diags(self, diags);
                if self.sources.get(file).lexed.set(tokens).is_err() {
                    unreachable!("{file} lexed twice");
                }
                cx.advance(cx.stages().key(UnitId::File(file), FileStage::Lexed));
                Step::Done
            }
            TaskOut::Parse(out) => {
                let ParseOut { file, tree, cache_forms, diags } = *out;
                replay_diags(self, diags);
                if self.forms.is_none()
                    && let Some(forms) = cache_forms
                {
                    self.forms = Some(forms);
                }
                if self.sources.get(file).tree.set(tree).is_err() {
                    unreachable!("{file} parsed twice");
                }
                cx.advance(cx.stages().key(UnitId::File(file), FileStage::Parsed));
                Step::Done
            }
            TaskOut::Header(out) => {
                let HeaderOut { entity, built, problems } = *out;
                match built {
                    Ok(h) => {
                        if !problems.is_empty() {
                            report_fold_problems(self, problems);
                        }
                        self.entities.set_header(entity, h);
                        cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Header));
                        Step::Done
                    }
                    Err(Stop::Wait(key)) => Step::wait(key),
                    Err(Stop::Failed | Stop::Generic) => Step::Fail,
                }
            }
            TaskOut::Size(out) => {
                let SizeOut { entity, sized } = *out;
                match sized {
                    Ok(layout) => {
                        self.entities.set_layout(entity, layout);
                        cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Sized));
                        Step::Done
                    }
                    Err(SizeStop::Wait(key)) => Step::wait(key),
                    Err(SizeStop::Unsized(why, field)) => {
                        SizeTask::report_unsized(self, entity, why, field);
                        Step::Fail
                    }
                }
            }
            TaskOut::CheckDone { entity, file, is_instance, slab_offset, base, len, extras } => {
                let tree_len = self.sources.tree(file).len();
                let dst = if is_instance {
                    self.instance_sides.entry(entity).or_insert_with(|| Side::new(tree_len))
                } else {
                    self.sides.get_or_insert_with(file, || Side::new(tree_len))
                };
                scratch.slab.merge_range_into(slab_offset, base, len, dst);
                if let Some(ex) = extras {
                    let CheckExtras { iterations, known, mut problems, foreign } = *ex;
                    if !iterations.is_empty() {
                        dst.iterations.extend(iterations);
                    }
                    if !known.is_empty() {
                        dst.known.extend(known);
                    }
                    if !problems.is_empty() {
                        problems.sort_by_key(|(at, _)| at.index());
                        report_checked(self, file, problems);
                    }
                    if !foreign.is_empty() {
                        report_fold_problems(self, foreign);
                    }
                }
                cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Body));
                Step::Done
            }
            TaskOut::Desugar { entity, core } => {
                self.cores.insert(entity, core);
                cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Desugared));
                Step::Done
            }
        }
    }
}

fn lex_parallel(s: &Session, t: &LexTask) -> TaskOut {
    let file = s.sources.get(t.file);
    let buf = Arc::new(BufferConsumer::default());
    let lexed = syntax::lex(s.stores.clone(), &file.text, buf.clone(), s.codes.clone());
    TaskOut::Lex(Box::new(LexOut {
        file: t.file,
        tokens: Arc::new(lexed),
        diags: buf.take(),
    }))
}

fn parse_parallel(s: &Session, stages: &Stages, t: &ParseTask) -> TaskOut {
    let unit = UnitId::File(t.file);
    let lexed = stages.key(unit, FileStage::Lexed);
    match stages.status(lexed) {
        (true, _) => {}
        (false, false) => return TaskOut::Step(Step::wait(lexed)),
        (false, true) => return TaskOut::Step(Step::Fail),
    }
    let (forms, cacheable) = match t.forms_readonly(s, stages) {
        Ok(res) => res,
        Err(wait) => return TaskOut::Step(wait),
    };
    let file = s.sources.get(t.file);
    let tokens = file.lexed.get().expect("the file is lexed");
    let buf = Arc::new(BufferConsumer::default());
    let parse_cx = ParseCx {
        ops: &s.ops,
        words: &s.words,
        forms: &forms,
        vm: &s.vm,
        consumer: buf.clone(),
        codes: s.codes.clone(),
    };
    let (tree, _) = syntax::parse(tokens, parse_cx);
    TaskOut::Parse(Box::new(ParseOut {
        file: t.file,
        tree,
        cache_forms: cacheable.then_some(forms),
        diags: buf.take(),
    }))
}

fn header_parallel(s: &Session, stages: &Stages, t: &HeaderTask, scratch: &mut WorkerScratch) -> TaskOut {
    let mut folder = Folder::with_caches(s, stages, &mut scratch.caches);
    let built = header::build(&mut folder, t.entity);
    let problems = std::mem::take(&mut folder.problems);
    TaskOut::Header(Box::new(HeaderOut { entity: t.entity, built, problems }))
}

fn size_parallel(s: &Session, stages: &Stages, t: &SizeTask) -> TaskOut {
    let e = t.entity;
    let header = stages.key(UnitId::Entity(e), EntityStage::Header);
    match stages.status(header) {
        (true, _) => {}
        (false, false) => return TaskOut::Step(Step::wait(header)),
        (false, true) => return TaskOut::Step(Step::Fail),
    }
    let sized = Sizer::new(s, stages).entity(e);
    TaskOut::Size(Box::new(SizeOut { entity: e, sized }))
}

fn check_parallel(s: &Session, stages: &Stages, t: &mut CheckTask, scratch: &mut WorkerScratch) -> TaskOut {
    let e = t.entity;
    let entity = *s.entities.get(e);
    let body_key = stages.key(UnitId::Entity(e), EntityStage::Body);
    let header_key = stages.key(UnitId::Entity(e), EntityStage::Header);
    match stages.status(header_key) {
        (true, _) => {}
        (false, false) => return TaskOut::Step(Step::wait(header_key)),
        (false, true) => return TaskOut::Step(Step::Fail),
    }
    let tree = s.sources.tree(entity.file);
    let comptime = entity.kind == EntityKind::Comptime;
    let func = if comptime { entity.node } else { tree.child(entity.node, 3) };
    let body = if comptime {
        Some(entity.node)
    } else {
        matches!(entity.kind, EntityKind::Function(Flavour::Plain | Flavour::Op | Flavour::Pure | Flavour::Suffix) | EntityKind::Instance)
            .then(|| tree.child(func, 4))
            .filter(|&b| matches!(tree.kind(b), NodeKind::Block | NodeKind::ExprBody))
    };
    let Some(body) = body else {
        return TaskOut::Advance(body_key);
    };
    if !s.trusted_declared {
        let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
        for &p in &s.workspace.trusted {
            for f in s.sources.files_of(p) {
                let key = stages.key(UnitId::File(f), FileStage::Declared);
                if stages.status(key) == (false, false) {
                    wait.push(key);
                }
            }
        }
        if !wait.is_empty() {
            return TaskOut::Step(Step::Wait(wait));
        }
    }

    let file = entity.file;
    let instance = s.entities.instance_of(e);
    let Some(Header::Function(h)) = s.entities.header(e) else {
        return TaskOut::Step(Step::Fail);
    };

    // Reuse `scratch.side_buf` in the common (unparked) path so finishing bodies allocate zero `Side` vectors.
    let from_task = t.local_side.is_some();
    let mut owned_side = t.local_side.take();
    let side: &mut Side = match owned_side.as_mut() {
        Some(local) => local,
        None => {
            let start = crate::check::first(tree, body).index();
            let len = body.index() - start + 1;
            scratch.side_buf.reset_slice(start, len);
            &mut scratch.side_buf
        }
    };
    let walk = t.walk.get_or_insert_with(|| {
        let mut w = scratch.walk_pool.pop().unwrap_or_else(Walk::empty);
        w.reset(file, tree, side, body, instance.is_some());
        w
    });
    let has_builtin = s.sources.get(file).scope.get().is_some_and(|sc| sc.has_builtin());
    let params_node = if comptime { crate::syntax::NodeId::INVALID } else { tree.child(func, 1) };
    let param_nodes: SmallVec<[crate::syntax::NodeId; 8]> = if params_node.is_valid() {
        tree.nodes(params_node).collect()
    } else {
        SmallVec::new()
    };
    let keys = {
        let mut c = Checker {
            s,
            stages,
            side,
            caches: &mut scratch.caches,
            tree,
            tokens: s.sources.lexed(file),
            header: h,
            me: instance.as_ref().map_or(e, |of| of.f),
            params: params_node,
            param_nodes,
            extension: entity.owner,
            instances: SmallVec::new(),
            has_builtin,
            instance: instance.clone(),
            walk,
        };
        let keys = Walk::resume(&mut c);
        if comptime && keys.is_empty() && c.walk.is_done() {
            c.settle_root(body);
        }
        keys
    };
    if !walk.is_done() {
        // Task parked: detach its side buffer so `scratch.side_buf` can be reused by subsequent tasks in this chunk.
        t.local_side = Some(if from_task {
            owned_side.expect("from_task")
        } else {
            std::mem::replace(&mut scratch.side_buf, Side::slice(0, 0))
        });
        debug_assert!(!keys.is_empty(), "a deferred node waits on a key");
        return TaskOut::Step(Step::Wait(keys));
    }
    let (slab_offset, base, len) = scratch.slab.push(side);
    let problems = std::mem::take(&mut walk.problems);
    let foreign = std::mem::take(&mut walk.foreign);
    let has_extras = !side.iterations.is_empty()
        || !side.known.is_empty()
        || !problems.is_empty()
        || !foreign.is_empty();
    let extras = has_extras.then(|| {
        Box::new(CheckExtras {
            iterations: std::mem::take(&mut side.iterations),
            known: std::mem::take(&mut side.known),
            problems,
            foreign,
        })
    });
    if let Some(done_walk) = t.walk.take()
        && scratch.walk_pool.len() < 16
    {
        scratch.walk_pool.push(done_walk);
    }
    TaskOut::CheckDone {
        entity: e,
        file,
        is_instance: instance.is_some(),
        slab_offset,
        base,
        len,
        extras,
    }
}

fn desugar_parallel(s: &Session, stages: &Stages, t: &DesugarTask) -> TaskOut {
    let e = t.entity;
    let body = stages.key(UnitId::Entity(e), EntityStage::Body);
    match stages.status(body) {
        (true, _) => {}
        (false, false) => return TaskOut::Step(Step::wait(body)),
        (false, true) => return TaskOut::Step(Step::Fail),
    }
    let entity = *s.entities.get(e);
    let side = match entity.kind {
        EntityKind::Instance => s.instance_sides.get(&e),
        _ => s.sides.get(&entity.file),
    };
    let core = match (side, s.entities.header(e)) {
        (Some(side), Some(Header::Function(h))) => match crate::desugar::desugar(s, stages, e, side, h) {
            Ok(core) => Ok(Arc::new(core)),
            Err(crate::desugar::Stop::Need(keys)) => return TaskOut::Step(Step::Wait(keys.into_iter().collect())),
            Err(crate::desugar::Stop::Fail(why)) => Err(why),
        },
        _ => Err("not a checked function".to_owned()),
    };
    TaskOut::Desugar { entity: e, core }
}
