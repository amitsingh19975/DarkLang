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
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::check::report::report_checked;
use crate::check::side::{DirectSide, Iteration, Side, SideSlab};
use crate::check::{CheckCaches, Checker, Problem, Walk};
use crate::comptime::fold::{Folder, Located, Stop};
use crate::desugar::core::Body;
use crate::ids::{EntityId, FileId, TaskId};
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

/// Per-worker scratch reused across waves and `run_parallel` calls so worker caches, `Walk` buffers,
/// working `Side` buffer, completed-header slab, and completed-body `SideSlab` all stay warm with minimal
/// heap allocations.
pub struct WorkerScratch {
    caches: CheckCaches,
    seeded_lookups: usize,
    seeded_type_names: usize,
    seeded_ops: usize,
    walk_pool: Vec<Walk>,
    /// Reusable working `Side` buffer for a `CheckTask` inside this worker (avoiding per-function heap allocs).
    side_buf: Side,
    /// Flat per-worker slab holding completed `HeaderOut`s until sequential commit (zero `Box<HeaderOut>` allocs).
    headers: Vec<Option<HeaderOut>>,
    /// Flat per-worker slab holding completed bodies' dense side-table slices until sequential commit.
    slab: SideSlab,
}

impl Default for WorkerScratch {
    fn default() -> Self {
        WorkerScratch {
            caches: CheckCaches::default(),
            seeded_lookups: 0,
            seeded_type_names: 0,
            seeded_ops: 0,
            walk_pool: Vec::new(),
            side_buf: Side::slice(0, 0),
            headers: Vec::new(),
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
/// Heavy variants are boxed or stored in per-worker slabs so `Vec<Option<TaskOut>>` stays small and cache-friendly.
pub enum TaskOut {
    /// Task parked, failed, or needs no session mutation.
    Step(Step),
    /// Task needs only to advance `key` and finish.
    Advance(Key),
    /// Task advances `key` after reporting buffered fold problems (e.g. extension trait conformance).
    AdvanceWithProblems {
        key: Key,
        problems: Vec<Located>,
    },
    Lex(Box<LexOut>),
    Parse(Box<ParseOut>),
    /// Completed `HeaderTask`: `HeaderOut` lives in the executing worker's `WorkerScratch::headers[idx]`.
    Header(u32),
    Size(Box<SizeOut>),
    /// Completed `CheckTask` whose dense side arrays were written directly into pre-allocated `Session::sides[file]`.
    CheckDirect {
        entity: EntityId,
        file: FileId,
        extras: Option<Box<CheckExtras>>,
    },
    /// Completed `CheckTask`: dense side arrays live in the executing worker's `WorkerScratch::slab`.
    CheckDone {
        entity: EntityId,
        file: FileId,
        is_instance: bool,
        has_jumps: bool,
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
    header: Header,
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
            AnyTask::Check(_) | AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Desugar(_) => 8,
            AnyTask::Declare(_) | AnyTask::Run(_) => 1,
        }
    }

    #[inline]
    fn work_grain(&self, task: &AnyTask) -> usize {
        match task {
            AnyTask::Lex(_) | AnyTask::Parse(_) => 1,
            AnyTask::Check(_) => 4,
            AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Desugar(_) => 8,
            AnyTask::Declare(_) | AnyTask::Run(_) => 1,
        }
    }

    #[inline]
    fn uses_scratch(&self, task: &AnyTask) -> bool {
        matches!(task, AnyTask::Header(_) | AnyTask::Check(_))
    }

    #[inline]
    fn should_scout(&self, stages: &Stages, task: &AnyTask) -> bool {
        match task {
            AnyTask::Lex(_) | AnyTask::Parse(_) => false,
            AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Check(_) => true,
            AnyTask::Desugar(t) => !stages.reached(stages.key(UnitId::Entity(t.entity), EntityStage::Body)),
            AnyTask::Declare(_) | AnyTask::Run(_) => false,
        }
    }

    #[inline]
    fn wave_tier(&self, task: &AnyTask) -> u8 {
        match task {
            // Types, constants, libraries, and traits resolve before extensions and function signatures
            // so intra-file type references don't park thousands of function headers in the same wave.
            AnyTask::Header(t) => match self.entities.get(t.entity).kind {
                EntityKind::Struct
                | EntityKind::Enum
                | EntityKind::Union
                | EntityKind::Constant
                | EntityKind::Library
                | EntityKind::Trait
                | EntityKind::Function(Flavour::Trait) => 0,
                _ => 1,
            },
            // Non-body entities (`Struct`/`Enum`/`Const`/`Trait`) are trivial `Advance` no-ops; draining them
            // first lets Check scouting start directly on real function bodies and extensions.
            AnyTask::Check(t) => match self.entities.get(t.entity).kind {
                EntityKind::Function(
                    Flavour::Plain | Flavour::Op | Flavour::Pure | Flavour::Suffix | Flavour::Prefix,
                )
                | EntityKind::Instance
                | EntityKind::Comptime
                | EntityKind::Extension => 1,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn prepare_wave(&mut self, stages: &Stages, batch: &[(TaskId, Key, AnyTask)]) {
        let first = &batch[0].2;
        if matches!(first, AnyTask::Desugar(_)) {
            self.cores.ensure_len(self.entities.len());
            return;
        }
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
        // For parallel `CheckTask` waves, pre-allocate missing per-file `Side` tables in parallel and expose
        // disjoint-write handles when no `#run` (`Comptime`) entity exists to read `s.sides` mid-wave.
        if matches!(first, AnyTask::Check(_)) {
            let num_files = self.sources.len();
            let mut touched = vec![false; num_files];
            let mut missing: Vec<(FileId, usize)> = Vec::new();
            let mut touched_files: Vec<FileId> = Vec::new();
            for (_, _, task) in batch {
                if let AnyTask::Check(c) = task {
                    let ent = self.entities.get(c.entity);
                    if ent.kind == EntityKind::Instance {
                        continue;
                    }
                    let idx = ent.file.index();
                    if idx < num_files && !touched[idx] {
                        touched[idx] = true;
                        touched_files.push(ent.file);
                        if self.sides.get(&ent.file).is_none() {
                            missing.push((ent.file, self.sources.tree(ent.file).len()));
                        }
                    }
                }
            }
            if !missing.is_empty() {
                let built: Vec<(FileId, Side)> = if missing.len() >= 2 {
                    missing.into_par_iter().map(|(f, len)| (f, Side::new(len))).collect()
                } else {
                    missing.into_iter().map(|(f, len)| (f, Side::new(len))).collect()
                };
                for (f, side) in built {
                    self.sides.insert(f, side);
                }
            }
            self.direct_sides.clear();
            if !self.entities.has_computed() {
                self.direct_sides.resize(num_files, None);
                for f in touched_files {
                    if let Some(side) = self.sides.get_mut(&f) {
                        self.direct_sides[f.index()] = Some(DirectSide::from_side(side));
                    }
                }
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

    fn finish_wave(&mut self) {
        self.direct_sides.clear();
    }

    fn take_scratches(&mut self) -> Vec<WorkerScratch> {
        std::mem::take(&mut self.parallel_scratches)
    }

    fn put_scratches(&mut self, scratches: Vec<WorkerScratch>) {
        self.parallel_scratches = scratches;
    }

    fn make_scratch(&self) -> WorkerScratch {
        WorkerScratch::default()
    }

    fn sync_scratch(&self, scratch: &mut WorkerScratch) {
        let lookups_len = self.check_caches.lookups.len();
        if lookups_len > scratch.seeded_lookups {
            let extra = lookups_len.saturating_sub(scratch.caches.lookups.len());
            scratch.caches.lookups.reserve(extra);
            for (&k, v) in &self.check_caches.lookups {
                scratch.caches.lookups.entry(k).or_insert_with(|| v.clone());
            }
            scratch.seeded_lookups = lookups_len;
        }
        let type_names_len = self.check_caches.type_names.len();
        if type_names_len > scratch.seeded_type_names {
            let extra = type_names_len.saturating_sub(scratch.caches.type_names.len());
            scratch.caches.type_names.reserve(extra);
            for (&k, v) in &self.check_caches.type_names {
                scratch.caches.type_names.entry(k).or_insert_with(|| v.clone());
            }
            scratch.seeded_type_names = type_names_len;
        }
        let ops_len = self.check_caches.resolved_ops.len();
        if ops_len > scratch.seeded_ops {
            let extra = ops_len.saturating_sub(scratch.caches.resolved_ops.len());
            scratch.caches.resolved_ops.reserve(extra);
            for (&k, v) in &self.check_caches.resolved_ops {
                scratch.caches.resolved_ops.entry(k).or_insert_with(|| v.clone());
            }
            scratch.seeded_ops = ops_len;
        }
    }

    fn clear_wave_scratch(&self, scratch: &mut WorkerScratch) {
        scratch.headers.clear();
        scratch.slab.clear();
    }

    fn step_parallel(
        &self,
        stages: &Stages,
        task: &mut AnyTask,
        _made_for: Key,
        scratch: Option<&mut WorkerScratch>,
    ) -> TaskOut {
        match task {
            AnyTask::Lex(t) => lex_parallel(self, t),
            AnyTask::Parse(t) => parse_parallel(self, stages, t),
            AnyTask::Header(t) => header_parallel(self, stages, t, scratch.expect("header scratch")),
            AnyTask::Size(t) => size_parallel(self, stages, t),
            AnyTask::Check(t) => check_parallel(self, stages, t, scratch.expect("check scratch")),
            AnyTask::Desugar(t) => desugar_parallel(self, stages, t),
            AnyTask::Declare(_) | AnyTask::Run(_) => unreachable!("sequential task dispatched in parallel"),
        }
    }

    fn commit(
        &mut self,
        _task: &mut AnyTask,
        out: TaskOut,
        scratch: Option<&mut WorkerScratch>,
        cx: &mut Cx<'_>,
    ) -> Step {
        match out {
            TaskOut::Step(step) => step,
            TaskOut::Advance(key) => {
                cx.advance(key);
                Step::Done
            }
            TaskOut::AdvanceWithProblems { key, problems } => {
                if !problems.is_empty() {
                    report_fold_problems(self, problems);
                }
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
            TaskOut::Header(idx) => {
                let scratch = scratch.expect("header scratch");
                let HeaderOut { entity, header, problems } = scratch.headers[idx as usize]
                    .take()
                    .expect("header slab entry");
                if !problems.is_empty() {
                    report_fold_problems(self, problems);
                }
                self.entities.set_header(entity, header);
                cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Header));
                Step::Done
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
            TaskOut::CheckDirect { entity, file, extras } => {
                if let Some(ex) = extras {
                    let CheckExtras { iterations, known, mut problems, foreign } = *ex;
                    if !iterations.is_empty() || !known.is_empty() {
                        let dst = self.sides.get_mut(&file).expect("pre-allocated side");
                        if !iterations.is_empty() {
                            dst.iterations.extend(iterations);
                        }
                        if !known.is_empty() {
                            dst.known.extend(known);
                        }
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
            TaskOut::CheckDone { entity, file, is_instance, has_jumps, slab_offset, base, len, extras } => {
                let scratch = scratch.expect("check scratch");
                let tree_len = self.sources.tree(file).len();
                let dst = if is_instance {
                    self.instance_sides.entry(entity).or_insert_with(|| Side::new(tree_len))
                } else {
                    self.sides.get_or_insert_with(file, || Side::new(tree_len))
                };
                scratch.slab.merge_range_into(slab_offset, base, len, has_jumps, dst);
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
    match header::build(&mut folder, t.entity) {
        Ok(header) => {
            let problems = std::mem::take(&mut folder.problems);
            let idx = scratch.headers.len() as u32;
            scratch.headers.push(Some(HeaderOut { entity: t.entity, header, problems }));
            TaskOut::Header(idx)
        }
        Err(Stop::Wait(key)) => TaskOut::Step(Step::wait(key)),
        Err(Stop::Failed | Stop::Generic) => TaskOut::Step(Step::Fail),
    }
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
    // an extension (and any declaration that isn't a function) has no slot 3 to read
    let func = if comptime || !matches!(entity.kind, EntityKind::Function(_) | EntityKind::Instance) { entity.node } else { tree.child(entity.node, 3) };
    let body = if comptime {
        Some(entity.node)
    } else {
        matches!(entity.kind, EntityKind::Function(Flavour::Plain | Flavour::Op | Flavour::Pure | Flavour::Suffix | Flavour::Prefix) | EntityKind::Instance)
            .then(|| tree.child(func, 4))
            .filter(|&b| matches!(tree.kind(b), NodeKind::Block | NodeKind::ExprBody))
    };
    let Some(body) = body else {
        if entity.kind == EntityKind::Extension {
            let mut folder = Folder::with_caches(s, stages, &mut scratch.caches);
            match crate::types::traits::conforms(&mut folder, e) {
                Err(Stop::Wait(k)) => return TaskOut::Step(Step::wait(k)),
                _ => {
                    let problems = std::mem::take(&mut folder.problems);
                    if !problems.is_empty() {
                        return TaskOut::AdvanceWithProblems { key: body_key, problems };
                    }
                }
            }
        }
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
    let has_jumps = !walk.jumps.is_empty();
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
    let wrote_direct = !has_jumps
        && !comptime
        && instance.is_none()
        && match s.direct_sides.get(file.index()).copied().flatten() {
            Some(direct) => {
                // SAFETY: `direct_sides` is only populated when no `Comptime` entity exists to read `s.sides`
                // mid-wave, `s.sides[file]` is pre-allocated and stationary during `rayon::scope`, and each
                // top-level function body owns a strictly disjoint `[first(body)..=body]` node-id range.
                unsafe { direct.write_disjoint(side) };
                true
            }
            None => false,
        };
    let out = if wrote_direct {
        TaskOut::CheckDirect { entity: e, file, extras }
    } else {
        let (slab_offset, base, len) = scratch.slab.push(side);
        TaskOut::CheckDone {
            entity: e,
            file,
            is_instance: instance.is_some(),
            has_jumps,
            slab_offset,
            base,
            len,
            extras,
        }
    };
    if let Some(done_walk) = t.walk.take()
        && scratch.walk_pool.len() < 16
    {
        scratch.walk_pool.push(done_walk);
    }
    out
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
