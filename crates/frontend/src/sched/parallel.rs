//! Deterministic parallel task execution (`ParallelDriver` for `Session`, frontend-arch.md section 11).
//!
//! `Lex`, `Parse`, `Header`, `Size`, `Check`, and `Desugar` tasks run concurrently across rayon worker threads with
//! read-only access to `&Session` and thread-local [`WorkerScratch`] (caches, pooled `Walk`s). Outputs are collected
//! in exact `TaskId` order and committed sequentially so diagnostics, `Side` tables, `Header`s, and `Body` cores are
//! byte-identical to single-threaded execution.
//!
//! `Declare` (entity ID assignment) and `Run` (shared mutable compile-time VM) stay sequential.

use std::sync::Arc;

use dark_lang_adt::atomic_stack::AtomicStack;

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
use crate::names::declare::{self, Declared};
use crate::report::report_fold_problems;
use crate::sched::task::{
    AnyTask, CheckParked, CheckTask, DeclareTask, DesugarTask, HeaderTask, LexTask, ParseTask, SizeTask,
};
use crate::sched::{Cx, Need, ParallelDriver, Step};
use crate::session::Session;
use crate::syntax::forms::Forms;
use crate::syntax::{self, NodeId, NodeKind, ParseCx, Tokens, Tree};
use crate::types::header::{self, Header};
use crate::types::layout::{Layout, SizeStop, Sizer};
use crate::units::entity::{Entity, EntityKind, Flavour, Import};
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// Captures diagnostics emitted during a parallel `Lex` or `Parse` task for deterministic replay at commit time.
#[derive(Default)]
struct BufferConsumer(AtomicStack<Diagnostic>);

impl BufferConsumer {
    fn take(&self) -> Vec<Diagnostic> {
        self.0.take_all()
    }
}

impl Consumer for BufferConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.0.push(d);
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
    seeded_module_methods: usize,
    merged_type_names: usize,
    merged_ops: usize,
    merged_module_methods: usize,
    walk_pool: Vec<Walk>,
    /// Reusable working `Side` buffer for a `CheckTask` inside this worker (avoiding per-function heap allocs).
    side_buf: Side,
    /// Flat per-worker slab holding completed `HeaderOut`s until sequential commit (zero `Box<HeaderOut>` allocs).
    headers: Vec<Option<HeaderOut>>,
    /// Flat per-worker slab holding rare `CheckExtras` until sequential commit (zero `Box<CheckExtras>` allocs).
    check_extras: Vec<Option<CheckExtras>>,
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
            seeded_module_methods: 0,
            merged_type_names: 0,
            merged_ops: 0,
            merged_module_methods: 0,
            walk_pool: Vec::new(),
            side_buf: Side::slice(0, 0),
            headers: Vec::new(),
            check_extras: Vec::new(),
            slab: SideSlab::default(),
        }
    }
}

/// Rare side-table maps and diagnostics produced by a completed `CheckTask` (stored in `WorkerScratch::check_extras`).
pub struct CheckExtras {
    iterations: SmallVec<[(NodeId, Iteration); 4]>,
    known: SmallVec<[(NodeId, bool); 4]>,
    keypaths: SmallVec<[(NodeId, crate::comptime::value::CtKeyPath); 2]>,
    dyn_ops: SmallVec<[(NodeId, crate::check::side::DynInfo); 2]>,
    view_coerces: SmallVec<[(NodeId, crate::check::side::ViewCoerce); 2]>,
    deref_plans: SmallVec<[(NodeId, crate::check::side::DerefPlan); 2]>,
    call_modes: SmallVec<[(NodeId, (u16, crate::check::side::ModeSource)); 2]>,
    variadic_calls: SmallVec<[(NodeId, crate::check::side::VariadicCall); 2]>,
    expansions: SmallVec<[(NodeId, crate::check::side::ExpandedCode); 2]>,
    closure_flags: SmallVec<[(NodeId, u8); 2]>,
    curried_bodies: SmallVec<[(NodeId, crate::ids::TypeId); 2]>,
    hole_indices: SmallVec<[(NodeId, u16); 4]>,
    partial_calls: SmallVec<[(NodeId, crate::check::side::PartialCallPlan); 2]>,
    caller_calls: SmallVec<[(NodeId, crate::check::side::CallerCallInfo); 2]>,
    caller_returns: SmallVec<[(NodeId, u16); 2]>,
    ct_block_cuts: SmallVec<[(NodeId, u32); 2]>,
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
    DeclarePhase1(Box<DeclarePhase1Out>),
    DeclareImported {
        file: FileId,
        diags: Vec<Diagnostic>,
    },
    /// Completed `HeaderTask`: `HeaderOut` lives in the executing worker's `WorkerScratch::headers[idx]`.
    Header(u32),
    Size(Box<SizeOut>),
    /// Completed `CheckTask` whose dense side arrays were written directly into pre-allocated `Session::sides[file]`.
    /// `extras_idx == u32::MAX` when there are no extras; otherwise index into `WorkerScratch::check_extras`.
    CheckDirect {
        entity: EntityId,
        file: FileId,
        extras_idx: u32,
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
        extras_idx: u32,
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

pub struct DeclarePhase1Out {
    file: FileId,
    entities: Vec<Entity>,
    declared: Declared,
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
            AnyTask::Declare(t) => !t.has_pending_ct_ifs(),
            // A `CheckTask` that already started sequentially wrote into `s.sides[file]`; finish it sequentially.
            AnyTask::Check(c) => c.parked.as_ref().is_none_or(|p| p.local_side.is_some()),
            AnyTask::Run(_) => false,
        }
    }

    #[inline]
    fn min_chunk(&self, task: &AnyTask) -> usize {
        match task {
            AnyTask::Lex(_) | AnyTask::Parse(_) | AnyTask::Declare(_) => 16,
            AnyTask::Check(_) | AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Desugar(_) => 16,
            AnyTask::Run(_) => 1,
        }
    }

    #[inline]
    fn work_grain(&self, task: &AnyTask) -> usize {
        match task {
            AnyTask::Lex(_) | AnyTask::Parse(_) | AnyTask::Declare(_) => 4,
            AnyTask::Check(_) => 8,
            AnyTask::Header(_) | AnyTask::Size(_) | AnyTask::Desugar(_) => 8,
            AnyTask::Run(_) => 1,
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
            // Tier 0: types, constants, libraries, and traits.
            // Tier 1: extensions (need tier-0 target types & traits).
            // Tier 2: functions and globals (need tier-0 types and tier-1 extension `Self`/binders).
            AnyTask::Header(t) => match self.entities.get(t.entity).kind {
                EntityKind::Struct
                | EntityKind::Enum
                | EntityKind::Union
                | EntityKind::Constant
                | EntityKind::Library
                | EntityKind::Trait
                | EntityKind::Function(Flavour::Trait) => 0,
                EntityKind::Extension => 1,
                _ => 2,
            },
            // Tier 0: non-body no-ops (`Struct`/`Enum`/`Const`/`Trait`, plus `@extern`/body-less functions).
            // Tier 1: real function bodies (first scout settles `trusted_declared` and warms `core`/`std` headers).
            // Tier 2: extensions (trait conformance checks, which don't need `trusted_declared`).
            AnyTask::Check(t) => {
                let ent = self.entities.get(t.entity);
                match ent.kind {
                    EntityKind::Function(
                        Flavour::Plain | Flavour::Gpu | Flavour::Op | Flavour::Suffix | Flavour::Prefix,
                    ) => {
                        let tree = self.sources.tree(ent.file);
                        let func = tree.child(ent.node, 3);
                        let body = tree.child(func, 4);
                        if matches!(tree.kind(body), NodeKind::Block | NodeKind::ExprBody) {
                            1
                        } else {
                            0
                        }
                    }
                    EntityKind::Instance | EntityKind::Comptime => 1,
                    EntityKind::Extension => 2,
                    _ => 0,
                }
            }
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
                let built: Vec<(FileId, Side)> = if missing.len() >= 16 {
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
        // and `addSyntax(..., prelude = true)` files have already reached `Grammar`.
        let has_prelude_syntax = self.workspace.syntax_files.iter().any(|&(_, p)| p);
        if self.forms.is_none() && (!self.workspace.trusted.is_empty() || has_prelude_syntax) {
            let has_explicit_syntax = |p| {
                self.workspace
                    .syntax_files
                    .iter()
                    .any(|&(sf, _)| self.sources.get(sf).package == p)
            };
            let mut trusted_files: SmallVec<[FileId; 16]> = self
                .workspace
                .trusted
                .iter()
                .filter(|&&p| !has_explicit_syntax(p))
                .flat_map(|&p| self.sources.files_of(p))
                .collect();
            for &(sf, is_prelude) in &self.workspace.syntax_files {
                if is_prelude && !trusted_files.contains(&sf) {
                    trusted_files.push(sf);
                }
            }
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
                            forms.add_file(f, tree, tokens, 0, false);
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

    fn put_scratches(&mut self, mut scratches: Vec<WorkerScratch>) {
        // Merge hot read-only resolution caches discovered by workers back into `self.check_caches`
        // so sibling workers in subsequent waves reuse them instead of re-resolving stdlib methods/ops.
        // Skip maps that didn't grow since the worker's last sync/merge to avoid O(Waves * Workers * N) scans.
        for s in &mut scratches {
            if s.caches.resolved_ops.len() > s.merged_ops {
                for (&k, v) in &s.caches.resolved_ops {
                    self.check_caches
                        .resolved_ops
                        .entry(k)
                        .or_insert_with(|| *v);
                }
                s.merged_ops = s.caches.resolved_ops.len();
            }
            if s.caches.module_methods.len() > s.merged_module_methods {
                for (&k, v) in &s.caches.module_methods {
                    self.check_caches
                        .module_methods
                        .entry(k)
                        .or_insert_with(|| v.clone());
                }
                s.merged_module_methods = s.caches.module_methods.len();
            }
            if s.caches.type_names.len() > s.merged_type_names {
                for (&k, &v) in &s.caches.type_names {
                    self.check_caches.type_names.entry(k).or_insert(v);
                }
                s.merged_type_names = s.caches.type_names.len();
            }
        }
        self.parallel_scratches = scratches;
    }

    fn make_scratch(&self) -> WorkerScratch {
        WorkerScratch::default()
    }

    fn sync_scratch(&self, scratch: &mut WorkerScratch) {
        const RESYNC_DELTA: usize = 32;
        let lookups_len = self.check_caches.lookups.len();
        if (scratch.seeded_lookups == 0 && lookups_len > 0) || lookups_len >= scratch.seeded_lookups + RESYNC_DELTA {
            let extra = lookups_len.saturating_sub(scratch.caches.lookups.len());
            scratch.caches.lookups.reserve(extra);
            for (&k, v) in &self.check_caches.lookups {
                scratch.caches.lookups.entry(k).or_insert_with(|| v.clone());
            }
            scratch.seeded_lookups = lookups_len;
        }
        let type_names_len = self.check_caches.type_names.len();
        if (scratch.seeded_type_names == 0 && type_names_len > 0)
            || type_names_len >= scratch.seeded_type_names + RESYNC_DELTA
        {
            let extra = type_names_len.saturating_sub(scratch.caches.type_names.len());
            scratch.caches.type_names.reserve(extra);
            for (&k, &v) in &self.check_caches.type_names {
                scratch.caches.type_names.entry(k).or_insert(v);
            }
            scratch.seeded_type_names = type_names_len;
            scratch.merged_type_names = scratch.caches.type_names.len();
        }
        let ops_len = self.check_caches.resolved_ops.len();
        if (scratch.seeded_ops == 0 && ops_len > 0) || ops_len >= scratch.seeded_ops + RESYNC_DELTA {
            let extra = ops_len.saturating_sub(scratch.caches.resolved_ops.len());
            scratch.caches.resolved_ops.reserve(extra);
            for (&k, &v) in &self.check_caches.resolved_ops {
                scratch.caches.resolved_ops.entry(k).or_insert(v);
            }
            scratch.seeded_ops = ops_len;
            scratch.merged_ops = scratch.caches.resolved_ops.len();
        }
        let mm_len = self.check_caches.module_methods.len();
        if (scratch.seeded_module_methods == 0 && mm_len > 0)
            || mm_len >= scratch.seeded_module_methods + RESYNC_DELTA
        {
            let extra = mm_len.saturating_sub(scratch.caches.module_methods.len());
            scratch.caches.module_methods.reserve(extra);
            for (&k, v) in &self.check_caches.module_methods {
                scratch
                    .caches
                    .module_methods
                    .entry(k)
                    .or_insert_with(|| v.clone());
            }
            scratch.seeded_module_methods = mm_len;
            scratch.merged_module_methods = scratch.caches.module_methods.len();
        }
    }

    fn clear_wave_scratch(&self, scratch: &mut WorkerScratch) {
        scratch.headers.clear();
        scratch.check_extras.clear();
        scratch.slab.clear();
    }

    fn step_parallel(
        &self,
        stages: &Stages,
        task: &mut AnyTask,
        _made_for: Key,
        scratch: Option<&mut WorkerScratch>,
    ) -> TaskOut {
        let phase = match task {
            AnyTask::Lex(_) => "fe.lex",
            AnyTask::Parse(_) => "fe.parse",
            AnyTask::Declare(_) => "fe.declare",
            AnyTask::Header(_) => "fe.header",
            AnyTask::Size(_) => "fe.size",
            AnyTask::Check(_) => "fe.check",
            AnyTask::Desugar(_) => "fe.desugar",
            AnyTask::Run(_) => unreachable!("sequential task dispatched in parallel"),
        };
        crate::profile::span(phase, || match task {
            AnyTask::Lex(t) => lex_parallel(self, t),
            AnyTask::Parse(t) => parse_parallel(self, stages, t),
            AnyTask::Declare(t) => declare_parallel(self, stages, t),
            AnyTask::Header(t) => header_parallel(self, stages, t, scratch.expect("header scratch")),
            AnyTask::Size(t) => size_parallel(self, stages, t),
            AnyTask::Check(t) => check_parallel(self, stages, t, scratch.expect("check scratch")),
            AnyTask::Desugar(t) => desugar_parallel(self, stages, t),
            AnyTask::Run(_) => unreachable!("sequential task dispatched in parallel"),
        })
    }

    fn commit(
        &mut self,
        task: &mut AnyTask,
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
            TaskOut::DeclarePhase1(out) => {
                let DeclarePhase1Out { file, entities, mut declared, diags } = *out;
                replay_diags(self, diags);
                let mut base = 0i32;
                let mut made: SmallVec<[EntityId; 64]> = SmallVec::with_capacity(entities.len());
                for (i, mut entity) in entities.into_iter().enumerate() {
                    let id = cx.stages().add_entity();
                    if i == 0 {
                        base = id.value();
                    }
                    debug_assert_eq!(id.value(), base + i as i32);
                    if let Some(ref mut owner) = entity.owner {
                        *owner = EntityId::new(owner.value() + base);
                    }
                    self.entities.push(id, entity);
                    made.push(id);
                }
                if base != 0 {
                    declared.scope.rebase(base);
                    for check in &mut declared.checks {
                        check.entity = EntityId::new(check.entity.value() + base);
                    }
                    for (_, id) in &mut declared.bindings {
                        *id = EntityId::new(id.value() + base);
                    }
                    if let Some(pending) = declared.pending.as_mut() {
                        for (subject, _, _) in &mut pending.macros {
                            *subject = EntityId::new(subject.value() + base);
                        }
                    }
                }
                for id in made {
                    cx.advance(cx.stages().key(UnitId::Entity(id), EntityStage::Declared));
                }
                let unit = UnitId::File(file);
                let AnyTask::Declare(dt) = task else {
                    unreachable!("DeclarePhase1 commit on non-Declare task");
                };
                if declared.pending.is_some() {
                    if self.workspace.trusted.contains(&self.sources.get(file).package) {
                        for (path, id) in std::mem::take(&mut declared.bindings) {
                            self.register_binding(path, id);
                        }
                    }
                    self.sources
                        .get(file)
                        .set_staging_scope(Some(Arc::new(declared.scope.clone())));
                    dt.state = Some(Box::new(crate::sched::task::DeclarePhase::CtIfs(declared)));
                    if let Some(step) = dt.step_ct_ifs(self, cx) {
                        return step;
                    }
                } else {
                    dt.finalize_declared(self, cx, declared);
                }
                let checks = dt.checks_slice().expect("declared");
                let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
                for check in checks {
                    if let EntityKind::Import(Import::Item { from, .. }) = self.entities.get(check.entity).kind {
                        let key = cx.stages().key(UnitId::File(from), FileStage::Declared);
                        if cx.need(key) == Need::Wait && !wait.contains(&key) {
                            wait.push(key);
                        }
                    }
                }
                if !wait.is_empty() {
                    return Step::Wait(wait);
                }
                dt.check_imports(self);
                cx.advance(cx.stages().key(unit, FileStage::Imported));
                Step::Done
            }
            TaskOut::DeclareImported { file, diags } => {
                replay_diags(self, diags);
                cx.advance(cx.stages().key(UnitId::File(file), FileStage::Imported));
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
                        if let Err(key) = crate::types::layout::ensure_send_sync_markers_ready(self, cx.stages(), entity) {
                            return Step::wait(key);
                        }
                        self.entities.set_layout(entity, layout);
                        cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Sized));
                        let _ = crate::types::layout::verify_type_markers(self, cx.stages(), entity);
                        Step::Done
                    }
                    Err(SizeStop::Wait(key)) => Step::wait(key),
                    Err(SizeStop::Unsized(crate::types::layout::Unsized::Scalable, _))
                        if Sizer::new(self, cx.stages()).allows_scalable_value(entity) =>
                    {
                        if let Err(key) = crate::types::layout::ensure_send_sync_markers_ready(self, cx.stages(), entity) {
                            return Step::wait(key);
                        }
                        cx.advance(cx.stages().key(UnitId::Entity(entity), EntityStage::Sized));
                        let _ = crate::types::layout::verify_type_markers(self, cx.stages(), entity);
                        Step::Done
                    }
                    Err(SizeStop::Unsized(why, field)) => {
                        SizeTask::report_unsized(self, entity, why, field);
                        Step::Fail
                    }
                }
            }
            TaskOut::CheckDirect { entity, file, extras_idx } => {
                if extras_idx != u32::MAX {
                    let scratch = scratch.expect("check scratch");
                    let CheckExtras { iterations, known, keypaths, dyn_ops, view_coerces, deref_plans, call_modes, variadic_calls, mut expansions, closure_flags, curried_bodies, hole_indices, partial_calls, caller_calls, caller_returns, ct_block_cuts, mut problems, foreign } = scratch.check_extras
                        [extras_idx as usize]
                        .take()
                        .expect("check extras slab entry");
                    if !expansions.is_empty() {
                        crate::check::side::register_side_expansions(self, file, &mut expansions);
                    }
                    if !iterations.is_empty()
                        || !known.is_empty()
                        || !keypaths.is_empty()
                        || !dyn_ops.is_empty()
                        || !view_coerces.is_empty()
                        || !deref_plans.is_empty()
                        || !call_modes.is_empty()
                        || !variadic_calls.is_empty()
                        || !expansions.is_empty()
                        || !closure_flags.is_empty()
                        || !curried_bodies.is_empty()
                        || !hole_indices.is_empty()
                        || !partial_calls.is_empty()
                        || !caller_calls.is_empty()
                        || !caller_returns.is_empty()
                        || !ct_block_cuts.is_empty()
                    {
                        let dst = self.sides.get_mut(&file).expect("pre-allocated side");
                        if !iterations.is_empty() {
                            dst.extend_iterations(iterations);
                        }
                        if !known.is_empty() {
                            dst.extend_known(known);
                        }
                        if !keypaths.is_empty() {
                            dst.extend_keypaths(keypaths);
                        }
                        if !dyn_ops.is_empty() {
                            dst.extend_dyn_ops(dyn_ops);
                        }
                        if !view_coerces.is_empty() {
                            dst.extend_view_coerces(view_coerces);
                        }
                        if !deref_plans.is_empty() {
                            dst.extend_deref_plans(deref_plans);
                        }
                        if !call_modes.is_empty() {
                            dst.extend_call_modes(call_modes);
                        }
                        if !variadic_calls.is_empty() {
                            dst.extend_variadic_calls(variadic_calls);
                        }
                        if !expansions.is_empty() {
                            dst.extend_expansions(expansions);
                        }
                        if !closure_flags.is_empty() {
                            dst.extend_closure_flags(closure_flags);
                        }
                        if !curried_bodies.is_empty() {
                            dst.extend_curried_bodies(curried_bodies);
                        }
                        if !hole_indices.is_empty() {
                            dst.extend_hole_indices(hole_indices);
                        }
                        if !partial_calls.is_empty() {
                            dst.extend_partial_calls(partial_calls);
                        }
                        if !caller_calls.is_empty() {
                            dst.extend_caller_calls(caller_calls);
                        }
                        if !caller_returns.is_empty() {
                            dst.extend_caller_returns(caller_returns);
                        }
                        if !ct_block_cuts.is_empty() {
                            dst.extend_ct_block_cuts(ct_block_cuts);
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
            TaskOut::CheckDone { entity, file, is_instance, has_jumps, slab_offset, base, len, extras_idx } => {
                let scratch = scratch.expect("check scratch");
                let tree_len = self.sources.tree(file).len();
                {
                    let dst = if is_instance {
                        self.instance_sides.entry(entity).or_insert_with(|| Side::new(tree_len))
                    } else {
                        self.sides.get_or_insert_with(file, || Side::new(tree_len))
                    };
                    scratch.slab.merge_range_into(slab_offset, base, len, has_jumps, dst);
                }
                if extras_idx != u32::MAX {
                    let CheckExtras { iterations, known, keypaths, dyn_ops, view_coerces, deref_plans, call_modes, variadic_calls, mut expansions, closure_flags, curried_bodies, hole_indices, partial_calls, caller_calls, caller_returns, ct_block_cuts, mut problems, foreign } = scratch.check_extras
                        [extras_idx as usize]
                        .take()
                        .expect("check extras slab entry");
                    if !expansions.is_empty() {
                        crate::check::side::register_side_expansions(self, file, &mut expansions);
                    }
                    let dst = if is_instance {
                        self.instance_sides.entry(entity).or_insert_with(|| Side::new(tree_len))
                    } else {
                        self.sides.get_or_insert_with(file, || Side::new(tree_len))
                    };
                    if !iterations.is_empty() {
                        dst.extend_iterations(iterations);
                    }
                    if !known.is_empty() {
                        dst.extend_known(known);
                    }
                    if !keypaths.is_empty() {
                        dst.extend_keypaths(keypaths);
                    }
                    if !dyn_ops.is_empty() {
                        dst.extend_dyn_ops(dyn_ops);
                    }
                    if !view_coerces.is_empty() {
                        dst.extend_view_coerces(view_coerces);
                    }
                    if !deref_plans.is_empty() {
                        dst.extend_deref_plans(deref_plans);
                    }
                    if !call_modes.is_empty() {
                        dst.extend_call_modes(call_modes);
                    }
                    if !variadic_calls.is_empty() {
                        dst.extend_variadic_calls(variadic_calls);
                    }
                    if !expansions.is_empty() {
                        dst.extend_expansions(expansions);
                    }
                    if !closure_flags.is_empty() {
                        dst.extend_closure_flags(closure_flags);
                    }
                    if !curried_bodies.is_empty() {
                        dst.extend_curried_bodies(curried_bodies);
                    }
                    if !hole_indices.is_empty() {
                        dst.extend_hole_indices(hole_indices);
                    }
                    if !partial_calls.is_empty() {
                        dst.extend_partial_calls(partial_calls);
                    }
                    if !caller_calls.is_empty() {
                        dst.extend_caller_calls(caller_calls);
                    }
                    if !caller_returns.is_empty() {
                        dst.extend_caller_returns(caller_returns);
                    }
                    if !ct_block_cuts.is_empty() {
                        dst.extend_ct_block_cuts(ct_block_cuts);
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
    let (forms, import_groups, cacheable) = match t.forms_readonly(s, stages) {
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
        import_groups: &import_groups,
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

fn declare_parallel(s: &Session, stages: &Stages, t: &DeclareTask) -> TaskOut {
    let unit = UnitId::File(t.file);
    if t.state.is_none() {
        let parsed = stages.key(unit, FileStage::Parsed);
        match stages.status(parsed) {
            (true, _) => {}
            (false, false) => return TaskOut::Step(Step::wait(parsed)),
            (false, true) => return TaskOut::Step(Step::Fail),
        }
        let buf = Arc::new(BufferConsumer::default());
        let mut entities: Vec<Entity> = Vec::new();
        let file_pkg = s.sources.get(t.file).package;
        let declared = declare::declare(
            &s.sources,
            &s.common,
            t.file,
            s.workspace.preludes.as_deref(),
            buf.clone(),
            s.codes.clone(),
            |entity| {
                let id = EntityId::new(entities.len() as i32);
                entities.push(entity);
                id
            },
            &mut |spec| s.resolve_c_import(stages, file_pkg, spec),
        );
        return TaskOut::DeclarePhase1(Box::new(DeclarePhase1Out {
            file: t.file,
            entities,
            declared,
            diags: buf.take(),
        }));
    }

    let checks = t.checks_slice().expect("declared");
    let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
    for check in checks {
        if let EntityKind::Import(Import::Item { from, .. }) = s.entities.get(check.entity).kind {
            let key = stages.key(UnitId::File(from), FileStage::Declared);
            if stages.status(key) == (false, false) && !wait.contains(&key) {
                wait.push(key);
            }
        }
    }
    if !wait.is_empty() {
        return TaskOut::Step(Step::Wait(wait));
    }
    let buf = Arc::new(BufferConsumer::default());
    let consumer: Arc<dyn Consumer> = buf.clone();
    t.check_imports_into(s, &consumer);
    TaskOut::DeclareImported {
        file: t.file,
        diags: buf.take(),
    }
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
    let run_of = s.entities.instance_of(e).filter(|of| of.run.is_some());
    // an extension (and any declaration that isn't a function) has no slot 3 to read
    let func = if let Some(of) = &run_of {
        tree.child(s.entities.get(of.f).node, 3)
    } else if comptime || !matches!(entity.kind, EntityKind::Function(_) | EntityKind::Instance) {
        entity.node
    } else {
        tree.child(entity.node, 3)
    };
    let body = if comptime {
        Some(entity.node)
    } else if let Some(of) = &run_of {
        of.run
    } else {
        matches!(entity.kind, EntityKind::Function(Flavour::Plain | Flavour::Gpu | Flavour::Op | Flavour::Suffix | Flavour::Prefix) | EntityKind::Instance)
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
                if stages.status(key) == (false, false) && s.sources.get(f).lookup_scope().is_none() {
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

    // Reuse `scratch.side_buf` and `scratch.walk_pool` in the common (unparked) path so finishing bodies
    // allocate zero `Side` vectors and zero `Box<CheckParked>`.
    let parked = t.parked.take();
    let (mut owned_walk, mut owned_side) = match parked {
        Some(p) => (Some(p.walk), p.local_side),
        None => (None, None),
    };
    let from_task = owned_side.is_some();
    let side: &mut Side = match owned_side.as_mut() {
        Some(local) => local,
        None => {
            let start = crate::check::first(tree, body).index();
            let len = body.index() - start + 1;
            scratch.side_buf.reset_slice(start, len);
            &mut scratch.side_buf
        }
    };
    let mut walk = match owned_walk.take() {
        Some(w) => w,
        None => {
            let mut w = scratch.walk_pool.pop().unwrap_or_else(Walk::empty);
            if instance.is_some() {
                w.reset_cached(&mut scratch.caches, file, tree, s.sources.lexed(file), side, body, true);
            } else {
                w.reset(file, tree, s.sources.lexed(file), side, body, false);
            }
            w
        }
    };
    let has_builtin = s.sources.get(file).scope.get().is_some_and(|sc| sc.has_builtin());
    let params_node = if comptime { crate::syntax::NodeId::INVALID } else { tree.child(func, 1) };
    let param_nodes: SmallVec<[crate::syntax::NodeId; 8]> = if params_node.is_valid() {
        let mut out = SmallVec::with_capacity(h.params.len());
        for p in tree.nodes(params_node) {
            if tree.kind(p) == crate::syntax::NodeKind::ParamSplice {
                if let Some(pack) = h.packs.iter().find(|pk| pk.decl == p) {
                    for _ in 0..pack.len {
                        out.push(p);
                    }
                }
            } else {
                out.push(p);
            }
        }
        out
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
            walk: &mut walk,
            quote_splices: None,
            quote_id: 0,
            outer_sides: SmallVec::new(),
            ct_locals: &[],
            callsite_scope: None,
        };
        let mut keys = Walk::resume(&mut c);
        if (comptime || run_of.is_some()) && keys.is_empty() && c.walk.is_done() {
            keys.extend(c.settle_root(body));
        }
        keys
    };
    if !walk.is_done() || !keys.is_empty() {
        // Task parked: detach its side buffer so `scratch.side_buf` can be reused by subsequent tasks in this chunk.
        let local_side = if from_task {
            owned_side.expect("from_task")
        } else {
            std::mem::replace(&mut scratch.side_buf, Side::slice(0, 0))
        };
        t.parked = Some(Box::new(CheckParked {
            walk,
            local_side: Some(local_side),
        }));
        debug_assert!(!keys.is_empty(), "a deferred node waits on a key");
        return TaskOut::Step(Step::Wait(keys));
    }
    if comptime && let Some(ty) = side.ty(body) {
        s.entities.set_const_type(e, ty);
    }
    let has_jumps = !walk.jumps.is_empty();
    let problems = std::mem::take(&mut walk.problems);
    let foreign = std::mem::take(&mut walk.foreign);
    let has_extras = !side.iterations.is_empty()
        || !side.known.is_empty()
        || !side.keypaths.is_empty()
        || !side.dyn_ops.is_empty()
        || !side.view_coerces.is_empty()
        || !side.deref_plans.is_empty()
        || !side.call_modes.is_empty()
        || !side.variadic_calls.is_empty()
        || !side.expansions.is_empty()
        || !side.closure_flags.is_empty()
        || !side.curried_bodies.is_empty()
        || !side.hole_indices.is_empty()
        || !side.partial_calls.is_empty()
        || !side.caller_calls.is_empty()
        || !side.caller_returns.is_empty()
        || !side.ct_block_cuts.is_empty()
        || !problems.is_empty()
        || !foreign.is_empty();
    let extras_idx = if has_extras {
        // Drain rather than `mem::take` so `scratch.side_buf`'s `Vec` capacities stay allocated across bodies.
        let iterations: SmallVec<[(NodeId, Iteration); 4]> = side.iterations.drain(..).collect();
        let known: SmallVec<[(NodeId, bool); 4]> = side.known.drain(..).collect();
        let keypaths: SmallVec<[(NodeId, crate::comptime::value::CtKeyPath); 2]> = side.keypaths.drain(..).collect();
        let dyn_ops: SmallVec<[(NodeId, crate::check::side::DynInfo); 2]> = side.dyn_ops.drain(..).collect();
        let view_coerces: SmallVec<[(NodeId, crate::check::side::ViewCoerce); 2]> =
            side.view_coerces.drain(..).collect();
        let deref_plans: SmallVec<[(NodeId, crate::check::side::DerefPlan); 2]> =
            side.deref_plans.drain(..).collect();
        let call_modes: SmallVec<[(NodeId, (u16, crate::check::side::ModeSource)); 2]> =
            side.call_modes.drain(..).collect();
        let variadic_calls: SmallVec<[(NodeId, crate::check::side::VariadicCall); 2]> =
            side.variadic_calls.drain(..).collect();
        let expansions: SmallVec<[(NodeId, crate::check::side::ExpandedCode); 2]> =
            side.expansions.drain(..).collect();
        let closure_flags: SmallVec<[(NodeId, u8); 2]> = side.closure_flags.drain(..).collect();
        let curried_bodies: SmallVec<[(NodeId, crate::ids::TypeId); 2]> = side.curried_bodies.drain(..).collect();
        let hole_indices: SmallVec<[(NodeId, u16); 4]> = side.hole_indices.drain(..).collect();
        let partial_calls: SmallVec<[(NodeId, crate::check::side::PartialCallPlan); 2]> =
            side.partial_calls.drain(..).collect();
        let caller_calls: SmallVec<[(NodeId, crate::check::side::CallerCallInfo); 2]> =
            side.caller_calls.drain(..).collect();
        let caller_returns: SmallVec<[(NodeId, u16); 2]> = side.caller_returns.drain(..).collect();
        let ct_block_cuts: SmallVec<[(NodeId, u32); 2]> = side.ct_block_cuts.drain(..).collect();
        let idx = scratch.check_extras.len() as u32;
        scratch.check_extras.push(Some(CheckExtras {
            iterations,
            known,
            keypaths,
            dyn_ops,
            view_coerces,
            deref_plans,
            call_modes,
            variadic_calls,
            expansions,
            closure_flags,
            curried_bodies,
            hole_indices,
            partial_calls,
            caller_calls,
            caller_returns,
            ct_block_cuts,
            problems,
            foreign,
        }));
        idx
    } else {
        u32::MAX
    };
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
        TaskOut::CheckDirect { entity: e, file, extras_idx }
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
            extras_idx,
        }
    };
    if scratch.walk_pool.len() < 16 {
        scratch.walk_pool.push(walk);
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
        _ => Err(format!(
            "not a checked function ({:?}, kind={:?}, has_side={}, has_hdr={})",
            s.entities.get(e).name.map(|id| s.stores.identifiers().get(id).to_owned()),
            entity.kind,
            side.is_some(),
            s.entities.header(e).is_some(),
        )),
    };
    TaskOut::Desugar { entity: e, core }
}
