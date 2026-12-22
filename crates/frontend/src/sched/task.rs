//! Compiler tasks (frontend-arch.md section 4): one enum dispatched by `match`, no vtable calls.

use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenDiagnosticConverter;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{NoSize, PrivateImport, UnknownImport};
use smallvec::SmallVec;

use crate::check::report::report_checked;
use crate::check::side::Side;
use crate::check::{Checker, Walk};
use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId};
use crate::names::declare::{self, Declared, ImportCheck};
use crate::names::scope::{Offered, offered};
use crate::report::{did_you_mean, report_fold_problems};
use crate::sched::{Cx, Need, Step};
use crate::session::Session;
use crate::syntax::forms::{Forms, MAX_GROUP};
use crate::syntax::{self, NodeKind, ParseCx};
use crate::types::header::{self, Header};
use crate::types::layout::{SizeStop, Sizer, Unsized};
use crate::units::entity::{EntityKind, Flavour, Import, Visibility};
use crate::units::{EntityStage, FileStage, Key, UnitId};

pub enum AnyTask {
    Lex(LexTask),
    Parse(ParseTask),
    Declare(DeclareTask),
    Header(HeaderTask),
    Size(SizeTask),
    Check(CheckTask),
    Desugar(DesugarTask),
    Run(RunTask),
}

const _: () = assert!(std::mem::size_of::<AnyTask>() <= 24);

impl AnyTask {
    pub fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let phase = match self {
            AnyTask::Lex(_) => "fe.lex",
            AnyTask::Parse(_) => "fe.parse",
            AnyTask::Declare(_) => "fe.declare",
            AnyTask::Header(_) => "fe.header",
            AnyTask::Size(_) => "fe.size",
            AnyTask::Check(_) => "fe.check",
            AnyTask::Desugar(_) => "fe.desugar",
            AnyTask::Run(_) => "fe.comptime_run",
        };
        crate::profile::span(phase, || match self {
            AnyTask::Lex(t) => t.step(s, cx),
            AnyTask::Parse(t) => t.step(s, cx),
            AnyTask::Declare(t) => t.step(s, cx),
            AnyTask::Header(t) => t.step(s, cx),
            AnyTask::Size(t) => t.step(s, cx),
            AnyTask::Check(t) => t.step(s, cx),
            AnyTask::Desugar(t) => t.step(s, cx),
            AnyTask::Run(t) => t.step(s, cx),
        })
    }
}

pub struct LexTask {
    pub file: FileId,
}

impl LexTask {
    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let file = s.sources.get(self.file);
        let lexed = syntax::lex(
            s.stores.clone(),
            &file.text,
            s.consumer.clone(),
            s.codes.clone(),
        );
        if file.lexed.set(Arc::new(lexed)).is_err() {
            unreachable!("{} lexed twice", self.file);
        }
        // a file with lexer errors still has tokens (errors are tokens), so the parse goes on and reports more
        cx.advance(cx.stages().key(UnitId::File(self.file), FileStage::Lexed));
        Step::Done
    }
}

/// Parses one file into its tree, once the file is lexed and the grammar it is parsed with exists: the forms of the
/// trusted packages before its own (frontend-syntax.md section 23) and of every module it imports with `use.syntax`
/// (section 6), each of those files having reached `Grammar`. A syntax import blocks the parse; a plain `use` never
/// does. The file reaches `Grammar` with `Parsed`.
pub struct ParseTask {
    pub file: FileId,
}

impl ParseTask {
    /// The forms this file is parsed with, or the files to wait for. Group 0 is the trusted packages' (kept for the
    /// session, for the files that import no syntax), group `i + 1` the file's `i`-th syntax import.
    /// Returns `(forms, import_groups, cacheable)` where `cacheable` is true when `forms` is the shared trusted-only table.
    pub(crate) fn forms_readonly(
        &self,
        s: &Session,
        stages: &crate::units::Stages,
    ) -> Result<(Arc<Forms>, SmallVec<[(usize, Option<u8>); 4]>, bool), Step> {
        let file = s.sources.get(self.file);
        let trusted = &s.workspace.trusted;
        // a trusted package sees only the trusted packages listed before it
        let upto = trusted
            .iter()
            .position(|&p| p == file.package)
            .unwrap_or(trusted.len());
        let syntax_pos = s.workspace.syntax_files.iter().position(|&(f, _)| f == self.file);
        let imports = file.syntax_imports();
        if imports.is_empty()
            && upto == trusted.len()
            && syntax_pos.is_none()
            && let Some(forms) = &s.forms
        {
            return Ok((forms.clone(), SmallVec::new(), false));
        }

        // which trusted files export syntax is read from their tokens: they are lexed first.
        // Trusted packages that explicitly register `addSyntax(...)` (like `std/pkg.dk`) skip scanning all their files.
        let has_explicit_syntax = |p| {
            s.workspace
                .syntax_files
                .iter()
                .any(|&(sf, _)| s.sources.get(sf).package == p)
        };
        let mut trusted_files: SmallVec<[FileId; 16]> = trusted[..upto]
            .iter()
            .filter(|&&p| !has_explicit_syntax(p))
            .flat_map(|&p| s.sources.files_of(p))
            .collect();
        // Explicit `addSyntax(..., prelude = true)` files: a trusted package (`upto < trusted.len()`) only sees
        // prelude syntax files from earlier trusted packages (or its own when outside `core/`); non-trusted packages
        // see all earlier prelude syntax files.
        let syntax_upto = syntax_pos.unwrap_or(s.workspace.syntax_files.len());
        for &(sf, is_prelude) in &s.workspace.syntax_files[..syntax_upto] {
            if !is_prelude {
                continue;
            }
            let sf_pkg = s.sources.get(sf).package;
            if upto < trusted.len()
                && !trusted[..upto].contains(&sf_pkg)
                && !(sf_pkg == file.package && !file.is_core_module())
            {
                continue;
            }
            if !trusted_files.contains(&sf) {
                trusted_files.push(sf);
            }
        }
        // Fallback for tests that construct `Workspace::std` without registering `std/pkg.dk` syntax files.
        if s.workspace.std == Some(file.package)
            && !file.is_core_module()
            && !has_explicit_syntax(file.package)
        {
            trusted_files.extend(
                s.sources
                    .files_of(file.package)
                    .filter(|&f| s.sources.get(f).is_core_module()),
            );
        }
        let mut wait = SmallVec::new();
        for &f in &trusted_files {
            let key = stages.key(UnitId::File(f), FileStage::Lexed);
            if stages.status(key) == (false, false) {
                wait.push(key);
            }
        }
        if !wait.is_empty() {
            return Err(Step::Wait(wait));
        }
        let implicit: SmallVec<[FileId; 4]> = trusted_files
            .into_iter()
            .filter(|&f| s.sources.get(f).exports_syntax())
            .collect();
        let targets: SmallVec<[Option<FileId>; 4]> = imports
            .iter()
            .map(|i| s.sources.resolve(self.file, i).filter(|&f| f != self.file))
            .collect();
        for &f in implicit.iter().chain(targets.iter().flatten()) {
            let key = stages.key(UnitId::File(f), FileStage::Grammar);
            if stages.status(key) == (false, false) {
                wait.push(key);
            }
        }
        if !wait.is_empty() {
            return Err(Step::Wait(wait));
        }

        // Fast path 1: single non-namespaced syntax import with no implicit trusted forms (e.g. every `core/*.dk`
        // file with `use.syntax .syntax`): share one `Arc<Forms>` with zero cloning and pass `import_groups` out-of-band.
        if implicit.is_empty()
            && imports.len() == 1
            && !imports[0].namespaced
            && let [Some(target_file)] = &targets[..]
        {
            let target_sf = s.sources.get(*target_file);
            let forms = Arc::clone(target_sf.exported_forms_g1.get_or_init(|| {
                let mut f = Forms::default();
                if let (Some(tree), Some(tokens)) = (target_sf.tree.get(), target_sf.lexed.get()) {
                    f.add_file(*target_file, tree, tokens, 1, false);
                }
                Arc::new(f)
            }));
            return Ok((forms, smallvec::smallvec![(imports[0].at, Some(1))], false));
        }

        // Fast path 2: no explicit `use.syntax` imports and a single implicit syntax file (e.g. all 80+ non-core
        // `std/*.dk` files sharing `core/syntax.dk` as group 0): share one `Arc<Forms>` with zero rebuild/clone.
        if imports.is_empty() && implicit.len() == 1 {
            let target_file = implicit[0];
            let target_sf = s.sources.get(target_file);
            let forms = Arc::clone(target_sf.exported_forms_g0.get_or_init(|| {
                let mut f = Forms::default();
                if let (Some(tree), Some(tokens)) = (target_sf.tree.get(), target_sf.lexed.get()) {
                    f.add_file(target_file, tree, tokens, 0, false);
                }
                Arc::new(f)
            }));
            let cacheable = upto == trusted.len() && syntax_pos.is_none();
            return Ok((forms, SmallVec::new(), cacheable));
        }

        let mut forms = Forms::default();
        let add = |forms: &mut Forms, f: FileId, group: u8, namespaced: bool| {
            let source = s.sources.get(f);
            if let (Some(tree), Some(tokens)) = (source.tree.get(), source.lexed.get()) {
                forms.add_file(f, tree, tokens, group, namespaced);
            }
        };
        // the trusted packages' first: of two forms with one pattern, the first added wins
        for &f in &implicit {
            add(&mut forms, f, 0, false);
        }
        let mut groups: SmallVec<[(usize, Option<u8>); 4]> = SmallVec::with_capacity(imports.len());
        for (i, (import, target)) in imports.iter().zip(&targets).enumerate() {
            let group = (i + 1).min(MAX_GROUP as usize) as u8;
            if let Some(f) = *target {
                add(&mut forms, f, group, import.namespaced);
            }
            groups.push((import.at, target.map(|_| group)));
        }
        let forms = Arc::new(forms);
        let cacheable = imports.is_empty() && upto == trusted.len() && syntax_pos.is_none();
        Ok((forms, groups, cacheable))
    }

    fn forms(&self, s: &mut Session, cx: &mut Cx<'_>) -> Result<(Arc<Forms>, SmallVec<[(usize, Option<u8>); 4]>), Step> {
        let (forms, groups, cacheable) = self.forms_readonly(s, cx.stages())?;
        if cacheable {
            s.forms = Some(forms.clone());
        }
        Ok((forms, groups))
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let unit = UnitId::File(self.file);
        let lexed = cx.stages().key(unit, FileStage::Lexed);
        match cx.need(lexed) {
            Need::Ready => {}
            Need::Wait => return Step::wait(lexed),
            Need::Failed => return Step::Fail,
        }
        let (forms, import_groups) = match self.forms(s, cx) {
            Ok(res) => res,
            Err(wait) => return wait,
        };
        let file = s.sources.get(self.file);
        let tokens = file.lexed.get().expect("the file is lexed");
        let parse_cx = ParseCx {
            ops: &s.ops,
            words: &s.words,
            forms: &forms,
            import_groups: &import_groups,
            vm: &s.vm,
            consumer: s.consumer.clone(),
            codes: s.codes.clone(),
        };
        let (tree, _) = syntax::parse(tokens, parse_cx);
        if file.tree.set(tree).is_err() {
            unreachable!("{} parsed twice", self.file);
        }
        // a file with syntax errors still has a tree (errors are nodes), so declaring goes on and reports more
        cx.advance(cx.stages().key(unit, FileStage::Parsed));
        Step::Done
    }
}

/// Internal phase of `DeclareTask` (kept behind a single `Option<Box<_>>` so `AnyTask` stays `<= 24` bytes).
pub(crate) enum DeclarePhase {
    /// Expanding top-level `using #if` item blocks before finalizing the file's scope and advancing `FileStage::Declared`.
    CtIfs(Declared),
    /// File is `Declared`; waiting on imported modules to check explicit item imports and reach `FileStage::Imported`.
    Checks(Vec<ImportCheck>),
}

/// Declares one parsed file (frontend-arch.md section 9): an entity per top-level declaration, the file's scope, and its
/// `use` paths resolved to modules. When the file has no top-level `using #if` blocks, that needs nothing from other
/// files, so the file and its entities reach `Declared` at once. When it has top-level `using #if` blocks, their
/// compile-time conditions are folded first (waiting on any imported compile-time definitions as needed), their chosen
/// branches' items are declared into the file's scope, and only then does the file reach `Declared`.
/// Finally, each item import (`use m.{x}`, `x :: use m.y`) is checked against its module to reach `Imported`.
pub struct DeclareTask {
    pub file: FileId,
    /// Current post-Phase-1 state (boxed to keep `AnyTask` compact).
    pub(crate) state: Option<Box<DeclarePhase>>,
}

enum CtIfEval {
    Wait(Key),
    Chosen(Option<crate::syntax::NodeId>, Vec<Located>),
}

fn eval_ct_if_branch(
    s: &Session,
    stages: &crate::units::Stages,
    file: FileId,
    ct_if: crate::syntax::NodeId,
) -> CtIfEval {
    let mut folder = Folder::new(s, stages);
    let env = Env::new(file);
    let tree = s.sources.tree(file);
    let captures: SmallVec<[crate::syntax::NodeId; 4]> = tree.nodes(ct_if).collect();
    if captures.len() < 4 {
        return CtIfEval::Chosen(None, folder.problems);
    }
    match folder.fold(&env, captures[0]) {
        Ok(CtValue::Bool(true)) => return CtIfEval::Chosen(Some(captures[1]), folder.problems),
        Ok(CtValue::Bool(false)) => {}
        Ok(_) => {
            folder.problems.push(Located {
                file,
                at: tree.span(captures[0]).start_index(),
                node: Some(captures[0]),
                problem: Problem::NeedsVm,
            });
            return CtIfEval::Chosen(None, folder.problems);
        }
        Err(Stop::Wait(k)) => return CtIfEval::Wait(k),
        Err(Stop::Failed | Stop::Generic) => return CtIfEval::Chosen(None, folder.problems),
    }
    let elifs: SmallVec<[crate::syntax::NodeId; 4]> = tree.nodes(captures[2]).collect();
    for arm in elifs {
        let parts: SmallVec<[crate::syntax::NodeId; 2]> = tree.nodes(arm).collect();
        if parts.len() < 2 {
            continue;
        }
        match folder.fold(&env, parts[0]) {
            Ok(CtValue::Bool(true)) => return CtIfEval::Chosen(Some(parts[1]), folder.problems),
            Ok(CtValue::Bool(false)) => {}
            Ok(_) => {
                folder.problems.push(Located {
                    file,
                    at: tree.span(parts[0]).start_index(),
                    node: Some(parts[0]),
                    problem: Problem::NeedsVm,
                });
                return CtIfEval::Chosen(None, folder.problems);
            }
            Err(Stop::Wait(k)) => return CtIfEval::Wait(k),
            Err(Stop::Failed | Stop::Generic) => return CtIfEval::Chosen(None, folder.problems),
        }
    }
    if tree.kind(captures[3]) != NodeKind::None {
        CtIfEval::Chosen(Some(captures[3]), folder.problems)
    } else {
        CtIfEval::Chosen(None, folder.problems)
    }
}

impl DeclareTask {
    pub fn new(file: FileId) -> Self {
        DeclareTask { file, state: None }
    }

    #[inline]
    pub(crate) fn has_pending_ct_ifs(&self) -> bool {
        matches!(self.state.as_deref(), Some(DeclarePhase::CtIfs(_)))
    }

    #[inline]
    pub(crate) fn checks_slice(&self) -> Option<&[ImportCheck]> {
        match self.state.as_deref() {
            Some(DeclarePhase::Checks(checks)) => Some(checks.as_slice()),
            _ => None,
        }
    }

    /// Commits a finalized `Declared` (with no remaining `using #if` blocks) into `s`, advancing `FileStage::Declared`.
    pub(crate) fn finalize_declared(&mut self, s: &mut Session, cx: &mut Cx<'_>, declared: Declared) {
        s.sources.get(self.file).set_staging_scope(None);
        if declared.scope.has_explicit_drop() {
            s.has_any_explicit_drop
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if !declared.failed_c.is_empty() {
            s.held_imports.push((self.file, declared.failed_c));
        }
        if s.sources.get(self.file).scope.set(declared.scope).is_err() {
            unreachable!("{} declared twice", self.file);
        }
        // `@compiler` counts in the trusted packages only (the compiler tree, section 14); the first one wins
        if s.workspace.trusted.contains(&s.sources.get(self.file).package) {
            for (path, id) in declared.bindings {
                s.register_binding(path, id);
            }
        }
        cx.advance(cx.stages().key(UnitId::File(self.file), FileStage::Declared));
        self.state = Some(Box::new(DeclarePhase::Checks(declared.checks)));
    }

    /// Expands pending top-level `using #if` item blocks and `#[macro]` hooks; returns `Some(Step::Wait(..))` if
    /// evaluation needs another unit, or `None` once all expansions finish and `FileStage::Declared` has been advanced.
    pub(crate) fn step_ct_ifs(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Option<Step> {
        loop {
            let next_ct_if = match self.state.as_deref() {
                Some(DeclarePhase::CtIfs(d)) => d.pending.as_ref().and_then(|p| p.queue.front().copied()),
                _ => return None,
            };
            let Some(ct_if) = next_ct_if else {
                if let Some(step) = self.step_macros(s, cx) {
                    return Some(step);
                }
                let Some(box_state) = self.state.take() else { return None };
                let DeclarePhase::CtIfs(declared) = *box_state else { unreachable!() };
                self.finalize_declared(s, cx, declared);
                return None;
            };
            match eval_ct_if_branch(s, cx.stages(), self.file, ct_if) {
                CtIfEval::Wait(key) => {
                    match cx.need(key) {
                        Need::Ready => continue,
                        Need::Wait => return Some(Step::wait(key)),
                        Need::Failed => {
                            if let Some(DeclarePhase::CtIfs(d)) = self.state.as_deref_mut()
                                && let Some(p) = d.pending.as_mut()
                            {
                                p.queue.pop_front();
                            }
                            continue;
                        }
                    }
                }
                CtIfEval::Chosen(branch, problems) => {
                    if !problems.is_empty() {
                        report_fold_problems(s, problems);
                    }
                    let Some(DeclarePhase::CtIfs(declared)) = self.state.as_deref_mut() else {
                        unreachable!();
                    };
                    if let Some(p) = declared.pending.as_mut() {
                        p.queue.pop_front();
                    }
                    if let Some(branch_node) = branch {
                        let mut made = Vec::new();
                        let file_pkg = s.sources.get(self.file).package;
                        let stages = cx.stages();
                        declare::declare_branch_items(
                            &s.sources,
                            &s.common,
                            self.file,
                            branch_node,
                            declared,
                            s.consumer.clone(),
                            s.codes.clone(),
                            |entity| {
                                let id = stages.add_entity();
                                s.entities.push(id, entity);
                                made.push(id);
                                id
                            },
                            &mut |spec| s.resolve_c_import(stages, file_pkg, spec),
                        );
                        for id in made {
                            cx.advance(cx.stages().key(UnitId::Entity(id), EntityStage::Declared));
                        }
                        s.sources
                            .get(self.file)
                            .set_staging_scope(Some(Arc::new(declared.scope.clone())));
                    }
                }
            }
        }
    }

    /// Expands pending declaration-attached `#[macro]` hooks on top-level declarations (struct, enum, union,
    /// function, trait, constant). Runs after `using #if` expansion and before `FileStage::Declared` finalization.
    fn step_macros(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Option<Step> {
        loop {
            let next_macro = match self.state.as_deref() {
                Some(DeclarePhase::CtIfs(d)) => d.pending.as_ref().and_then(|p| p.macros.front().copied()),
                _ => return None,
            };
            let Some((subject, mark_file, mark_node)) = next_macro else {
                return None;
            };
            let pop_current = |state: &mut Option<Box<DeclarePhase>>| {
                if let Some(DeclarePhase::CtIfs(d)) = state.as_deref_mut()
                    && let Some(p) = d.pending.as_mut()
                {
                    p.macros.pop_front();
                }
            };

            let tree = s.sources.tree(mark_file);
            let is_call = tree.kind(mark_node) == NodeKind::Call;
            let path = if is_call { tree.child(mark_node, 0) } else { mark_node };
            let macro_fn = match resolve_macro_path(s, mark_file, path) {
                MacroPath::Wait(file) => {
                    let key = cx.stages().key(UnitId::File(file), FileStage::Declared);
                    match cx.need(key) {
                        Need::Ready => continue,
                        Need::Wait => return Some(Step::wait(key)),
                        Need::Failed => {
                            pop_current(&mut self.state);
                            continue;
                        }
                    }
                }
                MacroPath::NotMacro => {
                    pop_current(&mut self.state);
                    continue;
                }
                MacroPath::Fn(f) => f,
            };

            // Require macro function header to inspect event parameter and return type.
            let fn_header_key = cx.stages().key(UnitId::Entity(macro_fn), EntityStage::Header);
            match cx.need(fn_header_key) {
                Need::Ready => {}
                Need::Wait => return Some(Step::wait(fn_header_key)),
                Need::Failed => {
                    pop_current(&mut self.state);
                    continue;
                }
            }
            let Some(Header::Function(fh)) = s.entities.header(macro_fn) else {
                pop_current(&mut self.state);
                continue;
            };
            let m = &s.well_known.meta;
            let is_change_ret = fh.result.is_some_and(|rt| {
                matches!(
                    s.types.get(rt),
                    crate::types::ty::Type::Nominal { entity, .. } if Some(*entity) == m.change
                )
            });
            if !is_change_ret || fh.params.is_empty() {
                pop_current(&mut self.state);
                continue;
            }
            let ev_param_ty = fh.params[0].ty;
            let (ev_entity, ev_args) = match s.types.get(ev_param_ty) {
                crate::types::ty::Type::Nominal { entity, args } => (*entity, args.clone()),
                _ => {
                    pop_current(&mut self.state);
                    continue;
                }
            };
            enum MacroEvKind {
                Declared,
                Header,
                Sized,
            }
            let ev_kind = if Some(ev_entity) == m.declared {
                MacroEvKind::Declared
            } else if Some(ev_entity) == m.header {
                MacroEvKind::Header
            } else if Some(ev_entity) == m.sized {
                MacroEvKind::Sized
            } else {
                pop_current(&mut self.state);
                continue;
            };
            if let Some(crate::comptime::value::CtValue::Variant { index, .. }) = ev_args.first()
                && !decl_kind_matches(*index, s.entities.get(subject).kind)
            {
                let expected_kind = decl_kind_label(*index);
                let found_kind = entity_kind_label(s.entities.get(subject).kind);
                let macro_name = s
                    .entities
                    .get(macro_fn)
                    .name
                    .map_or("macro", |id| s.stores.identifiers().get(id));
                let subject_name = s
                    .entities
                    .get(subject)
                    .name
                    .map_or("declaration", |id| s.stores.identifiers().get(id));
                let span = s.sources.tree(mark_file).span(mark_node);
                let at = span.start_index();
                let len = crate::report::single_line_len(s.sources.lexed(mark_file), at, span.end_index());
                let summary = format!("macro `{macro_name}` expects {expected_kind}, found {found_kind}");
                let macro_ent = *s.entities.get(macro_fn);
                s.emit(subject, |emitter| {
                    let mut b = crate::report::with_primary_label(
                        emitter.error(at, dark_lang_diagnostics::errors::diganostic_error::ComptimeFailed::diag(&summary)),
                        at,
                        len,
                        diag_msg!(
                            "macro " code(macro_name) " expects " expected(expected_kind)
                            ", but " code(subject_name) " is " found(found_kind)
                        ),
                    );
                    if macro_ent.file == mark_file {
                        let mname = s.sources.tree(macro_ent.file).child(macro_ent.node, 1);
                        let mat = s.sources.tree(macro_ent.file).span(mname).start_index();
                        b = b.note_at_loc(mat, diag_msg!("macro " code(macro_name) " is declared here"));
                    }
                    b.help(diag_msg!(
                        "change the first parameter of " code(macro_name) " to accept " expected(found_kind)
                        " (or " code(".any") "), or remove " code(format!("#[{macro_name}]")) " from " code(subject_name)
                    ))
                });
                pop_current(&mut self.state);
                continue;
            }

            // For `Header` and `Sized` events, ensure the subject declaration's Header is resolved first.
            if matches!(ev_kind, MacroEvKind::Header | MacroEvKind::Sized) {
                let subj_hdr = cx.stages().key(UnitId::Entity(subject), EntityStage::Header);
                match cx.need(subj_hdr) {
                    Need::Ready => {}
                    Need::Wait => return Some(Step::wait(subj_hdr)),
                    Need::Failed => {
                        pop_current(&mut self.state);
                        continue;
                    }
                }
            }

            // Ensure the macro function is compiled & loaded into the comptime VM.
            let fn_run_key = cx.stages().key(UnitId::Entity(macro_fn), EntityStage::Runnable);
            match cx.need(fn_run_key) {
                Need::Ready => {}
                Need::Wait => return Some(Step::wait(fn_run_key)),
                Need::Failed => {
                    let why = s
                        .run_errors
                        .get(&macro_fn)
                        .cloned()
                        .unwrap_or_else(|| "failed to compile for compile-time execution".to_owned());
                    emit_macro_failure(s, subject, macro_fn, mark_file, mark_node, &why, None, true);
                    pop_current(&mut self.state);
                    continue;
                }
            }

            // Build arg 0 (event value) and args 1.. (extra macro arguments).
            let ev_val = match ev_kind {
                MacroEvKind::Declared => {
                    let Some(decl_ent) = m.declared else {
                        pop_current(&mut self.state);
                        continue;
                    };
                    let decl_hdr_key = cx.stages().key(UnitId::Entity(decl_ent), EntityStage::Header);
                    match cx.need(decl_hdr_key) {
                        Need::Ready => {}
                        Need::Wait => return Some(Step::wait(decl_hdr_key)),
                        Need::Failed => {
                            pop_current(&mut self.state);
                            continue;
                        }
                    }
                    let ent = *s.entities.get(subject);
                    let decl_id = s.stores.identifiers().intern("decl");
                    let code_id = s.stores.identifiers().intern("code");
                    crate::comptime::value::CtValue::Record(Arc::from([
                        (decl_id, crate::comptime::value::CtValue::Decl(subject)),
                        (
                            code_id,
                            crate::comptime::value::CtValue::Code(Box::new(
                                crate::comptime::value::CtCode::Node {
                                    file: ent.file,
                                    node: ent.node,
                                },
                            )),
                        ),
                    ]))
                }
                MacroEvKind::Header | MacroEvKind::Sized => crate::comptime::value::CtValue::Decl(subject),
            };

            let mut arg_vals: Vec<crate::comptime::value::CtValue> = Vec::with_capacity(fh.params.len());
            arg_vals.push(ev_val);
            let param_tys: Vec<Option<crate::ids::TypeId>> = fh.params.iter().map(|p| Some(p.ty)).collect();
            let extra_args_result = fold_macro_extra_args(s, cx.stages(), macro_fn, mark_file, mark_node, is_call, &fh);
            match extra_args_result {
                Ok(extras) => arg_vals.extend(extras),
                Err(Stop::Wait(key)) => match cx.need(key) {
                    Need::Ready => continue,
                    Need::Wait => return Some(Step::wait(key)),
                    Need::Failed => {
                        pop_current(&mut self.state);
                        continue;
                    }
                },
                Err(Stop::Failed | Stop::Generic) => {
                    pop_current(&mut self.state);
                    continue;
                }
            }

            let Some(entry) = s.vm.loaded().fn_entries.get(&macro_fn).map(|e| e.clone()) else {
                pop_current(&mut self.state);
                continue;
            };
            let ret_ty = fh.result.unwrap();
            let call_at = s.sources.tree(mark_file).span(mark_node).start_index();
            let call_res = crate::comptime::run::call_loaded_fn(
                s,
                cx.stages(),
                macro_fn,
                &fh,
                &entry,
                &param_tys,
                &arg_vals,
                ret_ty,
                mark_file,
                call_at,
            );
            match call_res {
                Err(crate::comptime::run::CallError::Wait(key)) => match cx.need(key) {
                    Need::Ready => continue,
                    Need::Wait => return Some(Step::wait(key)),
                    Need::Failed => {
                        pop_current(&mut self.state);
                        continue;
                    }
                },
                Err(crate::comptime::run::CallError::VmTrap(why, trap_pos)) => {
                    emit_macro_failure(s, subject, macro_fn, mark_file, mark_node, &why, trap_pos.as_ref(), false);
                    pop_current(&mut self.state);
                    continue;
                }
                Err(crate::comptime::run::CallError::Marshal(why)) => {
                    emit_macro_failure(s, subject, macro_fn, mark_file, mark_node, &why, None, false);
                    pop_current(&mut self.state);
                    continue;
                }
                Err(crate::comptime::run::CallError::Generic) => {
                    pop_current(&mut self.state);
                    continue;
                }
                Ok((change_val, emitted)) => {
                    for d in emitted {
                        crate::comptime::diag::emit_user_diag(s, d.fallback_file, d.fallback_at, &d.diag);
                    }
                    pop_current(&mut self.state);
                    if let Some(DeclarePhase::CtIfs(declared)) = self.state.as_deref_mut() {
                        apply_macro_change(s, cx, self.file, declared, &change_val);
                    }
                }
            }
        }
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let unit = UnitId::File(self.file);
        if self.state.is_none() {
            let parsed = cx.stages().key(unit, FileStage::Parsed);
            match cx.need(parsed) {
                Need::Ready => {}
                Need::Wait => return Step::wait(parsed),
                Need::Failed => return Step::Fail,
            }
            let mut made = Vec::new();
            let file_pkg = s.sources.get(self.file).package;
            let stages = cx.stages();
            let mut declared = declare::declare(
                &s.sources,
                &s.common,
                self.file,
                s.workspace.preludes.as_deref(),
                s.consumer.clone(),
                s.codes.clone(),
                |entity| {
                    let id = stages.add_entity();
                    s.entities.push(id, entity);
                    made.push(id);
                    id
                },
                &mut |spec| s.resolve_c_import(stages, file_pkg, spec),
            );
            for id in made {
                cx.advance(cx.stages().key(UnitId::Entity(id), EntityStage::Declared));
            }
            if declared.pending.is_some() {
                if s.workspace.trusted.contains(&file_pkg) {
                    for (path, id) in std::mem::take(&mut declared.bindings) {
                        s.register_binding(path, id);
                    }
                }
                s.sources
                    .get(self.file)
                    .set_staging_scope(Some(Arc::new(declared.scope.clone())));
                self.state = Some(Box::new(DeclarePhase::CtIfs(declared)));
            } else {
                self.finalize_declared(s, cx, declared);
            }
        }

        if self.has_pending_ct_ifs()
            && let Some(step) = self.step_ct_ifs(s, cx)
        {
            return step;
        }

        let checks = self.checks_slice().expect("declared");
        let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
        let mut queue: SmallVec<[FileId; 16]> = SmallVec::new();
        let mut seen: SmallVec<[FileId; 16]> = SmallVec::new();
        seen.push(self.file);
        for check in checks {
            if let EntityKind::Import(Import::Item { from, .. }) = s.entities.get(check.entity).kind
                && !seen.contains(&from)
            {
                seen.push(from);
                queue.push(from);
            }
        }
        if let Some(scope) = s.sources.get(self.file).scope.get() {
            for &g in scope.globs() {
                if !seen.contains(&g) {
                    seen.push(g);
                    queue.push(g);
                }
            }
            for &(m, _) in scope.reexport_globs() {
                if !seen.contains(&m) {
                    seen.push(m);
                    queue.push(m);
                }
            }
            for &prelude in scope.preludes() {
                let pkey = cx.stages().key(UnitId::File(prelude), FileStage::Declared);
                if cx.need(pkey) == Need::Wait {
                    if !wait.contains(&pkey) {
                        wait.push(pkey);
                    }
                    continue;
                }
                if let Some(pscope) = s.sources.get(prelude).scope.get() {
                    for &m in pscope.globs().iter().chain(pscope.imported_modules().iter()) {
                        if !seen.contains(&m) {
                            seen.push(m);
                            queue.push(m);
                        }
                    }
                }
            }
        }
        let mut qi = 0;
        while qi < queue.len() {
            let f = queue[qi];
            qi += 1;
            let fkey = cx.stages().key(UnitId::File(f), FileStage::Declared);
            if cx.need(fkey) == Need::Wait {
                if !wait.contains(&fkey) {
                    wait.push(fkey);
                }
                continue;
            }
            if let Some(fscope) = s.sources.get(f).scope.get() {
                for &(rm, _) in fscope.reexport_globs() {
                    if !seen.contains(&rm) {
                        seen.push(rm);
                        queue.push(rm);
                    }
                }
                for &(rm, _, _) in fscope.reexported_items() {
                    if !seen.contains(&rm) {
                        seen.push(rm);
                        queue.push(rm);
                    }
                }
            }
        }
        if !wait.is_empty() {
            return Step::Wait(wait);
        }
        self.check_imports(s);
        cx.advance(cx.stages().key(unit, FileStage::Imported));
        Step::Done
    }

    /// Each item import names a declaration its module offers this file; what doesn't is reported at the item.
    pub(crate) fn check_imports(&self, s: &Session) {
        self.check_imports_into(s, &s.consumer);
    }

    pub(crate) fn check_imports_into(&self, s: &Session, consumer: &Arc<dyn dark_lang_diagnostics::consumer::Consumer>) {
        let checks = self.checks_slice().unwrap_or_default();
        if checks.is_empty() {
            return;
        }
        let tokens = s.sources.lexed(self.file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(consumer, &converter, s.codes.clone());
        for check in checks {
            let EntityKind::Import(Import::Item { from, item }) = s.entities.get(check.entity).kind else {
                continue;
            };
            let name = tokens.get_token_text(check.at);
            let import_vis = s.entities.get(check.entity).visibility;
            let report = match offered(&s.sources, &s.entities, from, item, self.file) {
                Offered::Found(targets) => {
                    // Reject publicly re-exporting a package-private (`@private`) item.
                    if import_vis == Visibility::Public
                        && check.reexport_at.is_some()
                        && targets.iter().all(|&t| s.entities.get(t).visibility != Visibility::Public)
                    {
                        let mut b = emitter
                            .error(check.at, PrivateImport::diag(&name, &check.module, "package"))
                            .found_at_loc(
                                check.at,
                                diag_msg!("cannot publicly re-export " code("@private") " item " found(&name)),
                            )
                            .help(crate::report::rich_text(&format!(
                                "cannot publicly re-export `@private` item `{name}`; use `@private use.export` to keep it package-private, or make `{name}` public"
                            )));
                        if let Some(use_tok) = check.reexport_at {
                            b = b.fix(
                                crate::report::insert_before(
                                    tokens,
                                    use_tok,
                                    "@private ",
                                    "restrict re-export to this package".into(),
                                )
                                .with_applicability(dark_lang_diagnostics::basic::Applicability::MaybeIncorrect)
                                .with_confidence(dark_lang_diagnostics::basic::Confidence::Medium),
                            );
                        }
                        b
                    } else {
                        continue;
                    }
                }
                Offered::Wait(_) => continue,
                Offered::Private(to) => {
                    let to = if to == Visibility::File { "file" } else { "package" };
                    emitter
                        .error(check.at, PrivateImport::diag(&name, &check.module, to))
                        .found_at_loc(check.at, diag_msg!(found(&name) " is private to its " code(to)))
                }
                Offered::Missing => {
                    let suggestion = crate::names::scope::suggest_offered(
                        &s.sources,
                        &s.entities,
                        from,
                        item,
                        self.file,
                    );
                    let label = match &suggestion {
                        Some(s) => diag_msg!("not found in " code(&check.module) " (did you mean " expected(s) "?)"),
                        None => diag_msg!("no item " found(&name) " exported by " code(&check.module)),
                    };
                    let b = emitter
                        .error(check.at, UnknownImport::diag(&name, &check.module))
                        .found_at_loc(check.at, label);
                    did_you_mean(b, tokens, check.at, suggestion.as_deref())
                }
            };
            report.emit().expect("emits");
        }
    }
}

/// Makes one entity's header (`types::header`): its value, signature, fields or variants, folded from its
/// declaration. What it needs of other entities (a constant's value, a type function's header) it waits for; what
/// can't be folded is reported once the header is made, and becomes the error type.
pub struct HeaderTask {
    pub entity: EntityId,
}

impl HeaderTask {
    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let mut caches = std::mem::take(&mut s.check_caches);
        let (built, problems, emitted) = {
            let mut folder = Folder::with_caches(s, cx.stages(), &mut caches);
            let built = header::build(&mut folder, e);
            let problems = std::mem::take(&mut folder.problems);
            let emitted = std::mem::take(&mut folder.emitted_diags);
            (built, problems, emitted)
        };
        s.check_caches = caches;
        match built {
            Ok(h) => {
                if !problems.is_empty() {
                    report_fold_problems(s, problems);
                }
                for item in emitted {
                    crate::comptime::diag::emit_user_diag(s, item.fallback_file, item.fallback_at, &item.diag);
                }
                s.entities.set_header(e, h);
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Header));
                Step::Done
            }
            Err(Stop::Wait(key)) => Step::wait(key),
            Err(Stop::Failed | Stop::Generic) => {
                for item in emitted {
                    crate::comptime::diag::emit_user_diag(s, item.fallback_file, item.fallback_at, &item.diag);
                }
                Step::Fail
            }
        }
    }
}

/// Lays out one type declaration (`types::layout`): its IR type, size, alignment and field offsets, by DIL's rules for
/// the target. It waits for its header, and for the layout of each declared type it holds by value; one that holds
/// itself that way is a wait cycle, reported by the session as such.
pub struct SizeTask {
    pub entity: EntityId,
}

impl SizeTask {
    pub(crate) fn report_unsized(
        s: &Session,
        e: EntityId,
        why: Unsized,
        field: Option<dark_lang_common::value_store::IdentifierId>,
    ) {
        if why == Unsized::Error {
            return;
        }
        let reason = match why {
            Unsized::Generic => "it is generic: each instance of it has its own",
            Unsized::Instance => "it holds an instance of a generic type, which has no layout until generics are built",
            Unsized::CompileTime => "it holds a compile-time-only value",
            Unsized::Opaque => "it is opaque: use it behind a pointer",
            Unsized::NotOneField => "`@repr(transparent)` struct has exactly one field",
            Unsized::Scalable => {
                "scalable SIMD vector has runtime width and no compile-time size; use a fixed width like `Simd(T, .fixed(N))` for memory layouts"
            }
            Unsized::Error => unreachable!(),
        };
        let help = match why {
            Unsized::CompileTime => diag_msg!(
                "remove the compile-time-only field or mark it as a compile-time field with " code("::")
            ),
            Unsized::Opaque => diag_msg!(
                "store opaque types behind a pointer such as " code("Ptr(T)") " or " code("MutPtr(T)")
            ),
            Unsized::NotOneField => diag_msg!(
                code("@repr(transparent)") " requires exactly one non-zero-sized runtime field"
            ),
            Unsized::Scalable => diag_msg!(
                "use a fixed-width vector such as " code("Simd(T, .fixed(N))") " inside memory layouts"
            ),
            Unsized::Generic => diag_msg!(
                "instantiate the generic type with concrete type arguments to obtain a concrete layout"
            ),
            Unsized::Instance => diag_msg!(
                "generic type instances receive their layout when monomorphized with concrete arguments"
            ),
            Unsized::Error => unreachable!(),
        };
        let reason = match field {
            Some(f) => format!("field `{}`: {reason}", s.stores.identifiers().get(f)),
            None => reason.to_string(),
        };
        let (at, name) = s.name_of(e);
        s.emit(e, |emitter| {
            emitter
                .error(at, NoSize::diag(&name, &reason))
                .found_at_loc(at, diag_msg!(found(&name) " cannot be laid out in memory"))
                .help(help)
        });
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let header = cx.stages().key(UnitId::Entity(e), EntityStage::Header);
        match cx.need(header) {
            Need::Ready => {}
            Need::Wait => return Step::wait(header),
            Need::Failed => return Step::Fail,
        }
        let sizer = Sizer::new(s, cx.stages());
        let sized = sizer.entity(e);
        match sized {
            Ok(layout) => {
                if let Err(key) = crate::types::layout::ensure_send_sync_markers_ready(s, cx.stages(), e) {
                    return Step::wait(key);
                }
                s.entities.set_layout(e, layout);
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Sized));
                let _ = crate::types::layout::verify_type_markers(s, cx.stages(), e);
                Step::Done
            }
            Err(SizeStop::Wait(key)) => Step::wait(key),
            Err(SizeStop::Unsized(Unsized::Scalable, _)) if sizer.allows_scalable_value(e) => {
                if let Err(key) = crate::types::layout::ensure_send_sync_markers_ready(s, cx.stages(), e) {
                    return Step::wait(key);
                }
                // Register-only `!Sized` scalable struct/enum/alias: no static byte layout, valid in SSA/registers.
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Sized));
                let _ = crate::types::layout::verify_type_markers(s, cx.stages(), e);
                Step::Done
            }
            Err(SizeStop::Unsized(why, field)) => {
                Self::report_unsized(s, e, why, field);
                Step::Fail
            }
        }
    }
}

/// Parked state of a [`CheckTask`] that yielded mid-walk waiting on another unit's stage.
/// Boxed inside `CheckTask` so unparked tasks (and every other `AnyTask` variant) stay 16 bytes.
pub(crate) struct CheckParked {
    pub(crate) walk: Walk,
    /// Local sliced `Side` (`base = start`) held while a parallel `CheckTask` is parked across waves.
    pub(crate) local_side: Option<Side>,
}

/// Checks one function's body (`check`): the walk resumes where it stopped each time a key it waits on is reached.
/// A body that isn't the language's (an `fn.ir` body is DIL's, a form's is run by the VM) and a declaration with no
/// body (a constant's value is its header) reach `Body` at once.
pub struct CheckTask {
    pub entity: EntityId,
    pub(crate) parked: Option<Box<CheckParked>>,
}

impl CheckTask {
    pub fn new(entity: EntityId) -> Self {
        CheckTask { entity, parked: None }
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let entity = *s.entities.get(e);
        let body_key = cx.stages().key(UnitId::Entity(e), EntityStage::Body);
        let header_key = cx.stages().key(UnitId::Entity(e), EntityStage::Header);
        match cx.need(header_key) {
            Need::Ready => {}
            Need::Wait => return Step::wait(header_key),
            Need::Failed => return Step::Fail,
        }
        let tree = s.sources.tree(entity.file);
        // a computed argument is its own body: the expression (no parameters)
        let comptime = entity.kind == EntityKind::Comptime;
        // the instance of a `#run` that reads its function's `$` parameters: the expression, checked with the function
        // instance's binders (it is the instance's, and its function's parameters are what it may read)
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
            // `extend T: A, B`: checked against each trait once every header can be read (members written elsewhere count)
            if entity.kind == EntityKind::Extension {
                let mut caches = std::mem::take(&mut s.check_caches);
                let (res, problems) = {
                    let mut folder = Folder::with_caches(s, cx.stages(), &mut caches);
                    let res = crate::types::traits::conforms(&mut folder, e);
                    let problems = std::mem::take(&mut folder.problems);
                    (res, problems)
                };
                s.check_caches = caches;
                match res {
                    Err(Stop::Wait(k)) => return Step::wait(k),
                    _ => {
                        if !problems.is_empty() {
                            report_fold_problems(s, problems);
                        }
                    }
                }
            }
            cx.advance(body_key);
            return Step::Done;
        };
        // the trusted packages' declarations: their bindings give the literals' default types
        if !s.trusted_declared {
            let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
            let mut all_final = true;
            for &p in &s.workspace.trusted {
                for f in s.sources.files_of(p) {
                    let key = cx.stages().key(UnitId::File(f), FileStage::Declared);
                    if cx.need(key) == Need::Wait {
                        all_final = false;
                        if s.sources.get(f).lookup_scope().is_none() {
                            wait.push(key);
                        }
                    }
                }
            }
            if !wait.is_empty() {
                return Step::Wait(wait);
            }
            if all_final {
                s.trusted_declared = true;
            }
        }

        let file = entity.file;
        // an instance's body is checked apart from its file's (its generic function's check stays as it is)
        let instance = s.entities.instance_of(e);
        let parked = self.parked.take();
        let (mut walk, local_side) = match parked {
            Some(p) => (Some(p.walk), p.local_side),
            None => (None, None),
        };
        let using_local = local_side.is_some();
        let mut side = if let Some(local) = local_side {
            local
        } else {
            match instance {
                Some(_) => s.instance_sides.remove(&e).unwrap_or_else(|| {
                    let start = crate::check::first(tree, body).index();
                    Side::slice(start, body.index() - start + 1)
                }),
                None => s.sides.remove(&file).unwrap_or_else(|| Side::new(tree.len())),
            }
        };
        let mut caches = std::mem::take(&mut s.check_caches);
        let mut walk = match walk.take() {
            Some(w) => w,
            None => {
                if comptime {
                    let start = crate::check::first(tree, body).index();
                    for idx in start..=body.index() {
                        let nid = crate::syntax::NodeId::new(idx as i32);
                        if side.state(nid) == crate::check::side::NodeState::Skipped {
                            side.set(nid, crate::check::side::NodeState::Unvisited, None);
                        }
                    }
                }
                let mut w = s.walk_pool.pop().unwrap_or_else(Walk::empty);
                if instance.is_some() {
                    w.reset_cached(&mut caches, file, tree, s.sources.lexed(file), &mut side, body, true);
                } else {
                    w.reset(file, tree, s.sources.lexed(file), &mut side, body, false);
                }
                w
            }
        };
        let Some(Header::Function(h)) = s.entities.header(e) else {
            s.check_caches = caches;
            if using_local {
                self.parked = Some(Box::new(CheckParked { walk, local_side: Some(side) }));
            } else {
                match instance {
                    Some(_) => {
                        s.instance_sides.insert(e, side);
                    }
                    None => {
                        s.sides.insert(file, side);
                    }
                }
                if s.walk_pool.len() < 16 {
                    s.walk_pool.push(walk);
                }
            }
            return Step::Fail;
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
                stages: cx.stages(),
                side: &mut side,
                caches: &mut caches,
                tree,
                tokens: s.sources.lexed(file),
                header: h,
                // an instance's binders are its generic function's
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
            // a computed argument's value, settled: a literal takes its default type
            if (comptime || run_of.is_some()) && keys.is_empty() && c.walk.is_done() {
                keys.extend(c.settle_root(body));
            }
            keys
        };
        s.check_caches = caches;
        if !walk.is_done() || !keys.is_empty() {
            if using_local {
                self.parked = Some(Box::new(CheckParked { walk, local_side: Some(side) }));
            } else {
                match instance {
                    Some(_) => {
                        s.instance_sides.insert(e, side);
                    }
                    None => {
                        s.sides.insert(file, side);
                    }
                }
                self.parked = Some(Box::new(CheckParked { walk, local_side: None }));
            }
            debug_assert!(!keys.is_empty(), "a deferred node waits on a key");
            return Step::Wait(keys);
        }
        if comptime && let Some(ty) = side.ty(body) {
            s.entities.set_const_type(e, ty);
        }
        let tree_len = tree.len();
        if !side.expansions.is_empty() {
            crate::check::side::register_side_expansions(s, file, &mut side.expansions);
        }
        if using_local {
            let dst = match instance {
                Some(_) => s.instance_sides.entry(e).or_insert_with(|| Side::new(tree_len)),
                None => s.sides.get_or_insert_with(file, || Side::new(tree_len)),
            };
            side.merge_into(dst);
        } else {
            match instance {
                Some(_) => {
                    s.instance_sides.insert(e, side);
                }
                None => {
                    s.sides.insert(file, side);
                }
            }
        }
        let mut problems = std::mem::take(&mut walk.problems);
        let foreign = std::mem::take(&mut walk.foreign);
        if s.walk_pool.len() < 16 {
            s.walk_pool.push(walk);
        }
        if !problems.is_empty() {
            problems.sort_by_key(|(at, _)| at.index());
            report_checked(s, file, problems);
        }
        if !foreign.is_empty() {
            report_fold_problems(s, foreign);
        }
        cx.advance(body_key);
        Step::Done
    }
}

/// Desugars a checked body into its core (`desugar`): what lowering reads. What isn't desugared yet is kept as the error,
/// for lowering to report when it reaches the function (a body nothing lowers never says it).
pub struct DesugarTask {
    pub entity: EntityId,
}

impl DesugarTask {
    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let body = cx.stages().key(UnitId::Entity(e), EntityStage::Body);
        match cx.need(body) {
            Need::Ready => {}
            Need::Wait => return Step::wait(body),
            Need::Failed => return Step::Fail,
        }
        let entity = *s.entities.get(e);
        let side = match entity.kind {
            EntityKind::Instance => s.instance_sides.get(&e),
            _ => s.sides.get(&entity.file),
        };
        let core = match (side, s.entities.header(e)) {
            (Some(side), Some(crate::types::header::Header::Function(h))) => match crate::desugar::desugar(s, cx.stages(), e, side, h) {
                Ok(core) => Ok(std::sync::Arc::new(core)),
                // the headers it reads first
                Err(crate::desugar::Stop::Need(keys)) => return Step::Wait(keys.into_iter().collect()),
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
        s.cores.insert(e, core);
        cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Desugared));
        Step::Done
    }
}

/// Runs a computed argument (`Comptime` entity, section 3) at compile time: once its expression is checked, it is lowered
/// with what it calls (using a resumable [`LowerSession`], preserving lowered functions across `Step::Wait` pauses), run
/// on the session's VM, and its value kept (`Session::comptime`). A failure is reported at the expression.
pub struct RunTask {
    pub entity: EntityId,
    lower: Option<Box<crate::lower::LowerSession>>,
}

impl RunTask {
    pub fn new(entity: EntityId) -> Self {
        RunTask { entity, lower: None }
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let entity = *s.entities.get(e);
        // the instance of a `#run` that reads its function's `$` parameters is computed like any `#run`, with its binders
        let run_instance = s.entities.instance_of(e).is_some_and(|of| of.run.is_some());
        // On-demand lowering and VM loading for plain functions and concrete generic instances called at comptime.
        if !run_instance && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Instance) {
            let desugared = cx.stages().key(UnitId::Entity(e), EntityStage::Desugared);
            match cx.need(desugared) {
                Need::Ready => {}
                Need::Wait => return Step::wait(desugared),
                Need::Failed => return Step::Fail,
            }
            let lower = self.lower.get_or_insert_with(|| Box::new(crate::lower::LowerSession::new(&[e], true)));
            let program = match lower.step(s, cx.stages()) {
                Ok(p) => p,
                Err(crate::lower::LowerStop::Need(keys)) => {
                    for &k in &keys {
                        if cx.need(k) == Need::Failed {
                            s.run_errors.insert(e, format!("dependency {:?} failed", k));
                            return Step::Fail;
                        }
                    }
                    return Step::Wait(keys.into_iter().collect());
                }
                Err(crate::lower::LowerStop::Fail(why)) => {
                    s.run_errors.insert(e, why);
                    return Step::Fail;
                }
            };
            self.lower = None;
            let name = program.roots[0].1.clone();
            s.vm_epoch += 1;
            match crate::comptime::run::load_fn(s, e, std::sync::Arc::new(program.built), name) {
                Ok(_) => {
                    cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Runnable));
                    return Step::Done;
                }
                Err(why) => {
                    s.run_errors.insert(e, why);
                    return Step::Fail;
                }
            }
        }
        let body = cx.stages().key(UnitId::Entity(e), EntityStage::Body);
        match cx.need(body) {
            Need::Ready => {}
            Need::Wait => return Step::wait(body),
            Need::Failed => return Step::Fail,
        }
        // its expression didn't check: that is reported, and there is nothing to run
        let checked = if run_instance {
            s.instance_sides.get(&e).is_some_and(|side| side.state(entity.node) == crate::check::side::NodeState::Done)
        } else {
            s.sides.get(&entity.file).is_some_and(|side| side.state(entity.node) == crate::check::side::NodeState::Done)
        };
        if !checked {
            return Step::Fail;
        }
        // a pure call already run, with these arguments: its value (section 3's cache)
        let key = if run_instance {
            None
        } else {
            match self.call_key(s, cx) {
                Ok(k) => k,
                Err(Stop::Wait(k)) => return Step::wait(k),
                Err(_) => None,
            }
        };
        if let Some(v) = key.as_ref().and_then(|k| s.comptime_cache.get(k)) {
            s.comptime.insert(e, v.clone());
            cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Runnable));
            return Step::Done;
        }
        let lower = self.lower.get_or_insert_with(|| Box::new(crate::lower::LowerSession::new(&[e], true)));
        let program = match lower.step(s, cx.stages()) {
            Ok(p) => p,
            Err(crate::lower::LowerStop::Need(keys)) => return Step::Wait(keys.into_iter().collect()),
            Err(crate::lower::LowerStop::Fail(why)) => {
                if s.entities.is_implicit_comptime(e) {
                    return Step::Fail;
                }
                return self.fail(s, &why);
            }
        };
        self.lower = None;
        let name = program.roots[0].1.clone();
        s.comptime_runs += 1;
        s.vm_epoch += 1;
        match crate::comptime::run::run(s, cx.stages(), e, &program.built, &name) {
            Ok(ran) => {
                if let Some(k) = key
                    && ran.pure
                {
                    s.comptime_cache.insert(k, ran.value.clone());
                }
                s.comptime.insert(e, ran.value);
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Runnable));
                Step::Done
            }
            // a lookup made while it ran needs something not ready yet: run again once it is
            Err(why) => match crate::comptime::host::take_wait_key() {
                Some(key) => Step::wait(key),
                None => {
                    if s.entities.is_implicit_comptime(e) {
                        Step::Fail
                    } else {
                        self.fail(s, &why)
                    }
                }
            },
        }
    }

    /// What the computed argument calls and with what, when that is a call of a function whose arguments are known at
    /// compile time (literals, constants, other computed arguments): the cache's key. None for anything else.
    fn call_key(&self, s: &Session, cx: &Cx<'_>) -> Result<Option<crate::comptime::run::CallKey>, Stop> {
        let entity = *s.entities.get(self.entity);
        let tree = s.sources.tree(entity.file);
        let Some(side) = s.sides.get(&entity.file) else { return Ok(None) };
        let n = entity.node;
        if tree.kind(n) != NodeKind::Call {
            return Ok(None);
        }
        let callee = tree.child(n, 0);
        let f = match (side.res(n), side.res(callee)) {
            (crate::check::side::Resolution::Entity(f), _) | (_, crate::check::side::Resolution::Entity(f)) => f,
            _ => return Ok(None),
        };
        let mut folder = Folder::new(s, cx.stages());
        let env = crate::comptime::fold::Env::new(entity.file);
        let (mut types, mut values) = (Vec::new(), Vec::new());
        // Method call `recv.method(args...)`: include the receiver value & type in the cache key so
        // `#run a.len()` and `#run b.len()` never collide in `Session::comptime_cache`.
        if tree.kind(callee) == NodeKind::Member
            && !matches!(side.res(callee), crate::check::side::Resolution::Entity(_))
        {
            let recv = tree.child(callee, 0);
            match folder.fold(&env, recv) {
                Ok(v) => values.push(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => return Ok(None),
            }
            match side.ty(recv) {
                Some(t) => types.push(t),
                None => return Ok(None),
            }
        }
        for a in tree.nodes(n).skip(1) {
            let a = if tree.kind(a) == NodeKind::NamedArg { tree.child(a, 1) } else { a };
            match folder.fold(&env, a) {
                Ok(v) => values.push(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => return Ok(None),
            }
            match side.ty(a) {
                Some(t) => types.push(t),
                None => return Ok(None),
            }
        }
        Ok(Some((f, types.into(), values.into())))
    }

    fn fail(&self, s: &mut Session, why: &str) -> Step {
        let entity = *s.entities.get(self.entity);
        let tree = s.sources.tree(entity.file);
        let tokens = s.sources.lexed(entity.file);
        let span = tree.span(entity.node);
        let at = span.start_index();
        let len = crate::report::single_line_len(tokens, span.start_index(), span.end_index());
        s.emit(self.entity, |emitter| {
            crate::report::with_primary_label(
                emitter.error(at, dark_lang_diagnostics::errors::diganostic_error::ComptimeFailed::diag(why)),
                at,
                len,
                diag_msg!("compile-time evaluation failed here: " found(why)),
            )
        });
        Step::Fail
    }
}

enum MacroPath {
    Fn(EntityId),
    Wait(FileId),
    NotMacro,
}

fn resolve_macro_path(s: &Session, file: FileId, path: crate::syntax::NodeId) -> MacroPath {
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let (lookup_file, name_node) = match tree.kind(path) {
        NodeKind::Name => (file, path),
        NodeKind::Member => match resolve_macro_path_entity(s, file, tree.child(path, 0)) {
            Ok(Some(mod_ent)) => match s.entities.get(mod_ent).kind {
                EntityKind::Import(Import::Module(mfile)) => (mfile, tree.child(path, 1)),
                _ => return MacroPath::NotMacro,
            },
            Ok(None) => return MacroPath::NotMacro,
            Err(wait_file) => return MacroPath::Wait(wait_file),
        },
        _ => return MacroPath::NotMacro,
    };
    let Some(tok) = tree.token(name_node) else {
        return MacroPath::NotMacro;
    };
    let id = tokens.get_identifier(tok);
    match crate::names::scope::lookup(&s.sources, &s.entities, lookup_file, id) {
        crate::names::scope::Lookup::Found(ids) if ids.len() == 1 => {
            let e = ids[0];
            if matches!(s.entities.get(e).kind, EntityKind::Function(_)) {
                MacroPath::Fn(e)
            } else {
                MacroPath::NotMacro
            }
        }
        crate::names::scope::Lookup::Wait(wait_file) => MacroPath::Wait(wait_file),
        _ => MacroPath::NotMacro,
    }
}

fn resolve_macro_path_entity(s: &Session, file: FileId, path: crate::syntax::NodeId) -> Result<Option<EntityId>, FileId> {
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let (lookup_file, name_node) = match tree.kind(path) {
        NodeKind::Name => (file, path),
        NodeKind::Member => match resolve_macro_path_entity(s, file, tree.child(path, 0))? {
            Some(mod_ent) => match s.entities.get(mod_ent).kind {
                EntityKind::Import(Import::Module(mfile)) => (mfile, tree.child(path, 1)),
                _ => return Ok(None),
            },
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    let Some(tok) = tree.token(name_node) else {
        return Ok(None);
    };
    let id = tokens.get_identifier(tok);
    match crate::names::scope::lookup(&s.sources, &s.entities, lookup_file, id) {
        crate::names::scope::Lookup::Found(ids) if ids.len() == 1 => Ok(Some(ids[0])),
        crate::names::scope::Lookup::Wait(wait_file) => Err(wait_file),
        _ => Ok(None),
    }
}

/// Matches `std.core.meta.DeclKind` variant index against `EntityKind`.
fn decl_kind_matches(decl_kind_index: u32, kind: EntityKind) -> bool {
    match decl_kind_index {
        0 => matches!(kind, EntityKind::Function(_)),
        1 => matches!(kind, EntityKind::Struct | EntityKind::Union),
        2 => matches!(kind, EntityKind::Enum),
        3 => matches!(kind, EntityKind::Struct | EntityKind::Union | EntityKind::Enum | EntityKind::Trait),
        4 => matches!(kind, EntityKind::Constant | EntityKind::Variable),
        5 => true, // `.any`
        _ => true,
    }
}

fn decl_kind_label(decl_kind_index: u32) -> &'static str {
    match decl_kind_index {
        0 => "a function (`.function`)",
        1 => "a struct or union (`.record`)",
        2 => "an enum (`.variants`)",
        3 => "a type declaration (`.type`)",
        4 => "a constant (`.constant`)",
        _ => "any declaration (`.any`)",
    }
}

fn entity_kind_label(kind: EntityKind) -> &'static str {
    match kind {
        EntityKind::Function(_) => "a function",
        EntityKind::Struct => "a struct",
        EntityKind::Union => "a union",
        EntityKind::Enum => "an enum",
        EntityKind::Trait => "a trait",
        EntityKind::Constant => "a constant",
        EntityKind::Variable => "a variable",
        _ => "a declaration",
    }
}

/// Strips internal `$NNNN` VM symbol suffixes from a leading `<fn>$<id>: ` prefix in VM trap messages.
fn clean_vm_trap_message<'a>(why: &'a str, macro_name: &str) -> &'a str {
    if let Some(rest) = why.strip_prefix(macro_name)
        && let Some(after_dollar) = rest.strip_prefix('$')
        && let Some(colon) = after_dollar.find(": ")
        && after_dollar[..colon].bytes().all(|b| b.is_ascii_digit())
    {
        return &after_dollar[colon + 2..];
    }
    why
}

fn token_at_source_pos(
    s: &Session,
    file: FileId,
    pos: &dark_lang_dil::parser::ir::source::SourcePosition,
) -> Option<(dark_lang_common::lexer::token_buffer::TokenIndex, usize)> {
    use dark_lang_common::lexer::token_buffer::TokenIndex;
    let src = s.sources.get(file);
    let src_id = src.text.id();
    if pos.file != src_id && !pos.file.ends_with(src_id) && !src_id.ends_with(&pos.file) {
        return None;
    }
    let tokens = s.sources.lexed(file);
    let target_line = pos.line as u32;
    let target_col = (pos.col + 1) as u32;
    let mut best: Option<(u32, TokenIndex)> = None;
    let count = tokens.size();
    for i in 0..count {
        let tok = TokenIndex::new(i as i32);
        if tokens.get_line_number_from_token_index(tok) == target_line {
            let col = tokens.get_column_number(tok);
            let dist = col.abs_diff(target_col);
            if best.is_none_or(|(d, _)| dist < d) {
                best = Some((dist, tok));
            }
            if col >= target_col {
                break;
            }
        }
    }
    let tok = best?.1;
    let mut start = tok;
    let mut len = pos.len;
    // If the VM trap location is a single token (e.g. `(` from `#loc` on a call), expand to the enclosing call on that line.
    if len <= 1 {
        let tree = s.sources.tree(file);
        for idx in 0..tree.len() {
            let nid = crate::syntax::NodeId::new(idx as i32);
            if tree.kind(nid) == NodeKind::Call {
                let sp = tree.span(nid);
                if sp.is_valid()
                    && sp.start_index().value() <= tok.value()
                    && tok.value() <= sp.end_index().value()
                    && tokens.get_line_number_from_token_index(sp.start_index()) == target_line
                {
                    let call_len = crate::report::single_line_len(tokens, sp.start_index(), sp.end_index());
                    if call_len > len {
                        start = sp.start_index();
                        len = call_len;
                    }
                }
            }
        }
    }
    Some((start, len.max(1)))
}

#[allow(clippy::too_many_arguments)]
fn emit_macro_failure(
    s: &Session,
    subject: EntityId,
    macro_fn: EntityId,
    mark_file: FileId,
    mark_node: crate::syntax::NodeId,
    why: &str,
    trap_pos: Option<&dark_lang_dil::parser::ir::source::SourcePosition>,
    is_compile_failure: bool,
) {
    let macro_ent = *s.entities.get(macro_fn);
    let macro_name = macro_ent
        .name
        .map_or("macro", |id| s.stores.identifiers().get(id));
    let subject_ent = *s.entities.get(subject);
    let subject_name = subject_ent
        .name
        .map_or("declaration", |id| s.stores.identifiers().get(id));
    let clean = clean_vm_trap_message(why, macro_name);
    let span = s.sources.tree(mark_file).span(mark_node);
    let at = span.start_index();
    let len = crate::report::single_line_len(s.sources.lexed(mark_file), at, span.end_index());
    let summary = format!("macro `{macro_name}` failed on `{subject_name}`: {clean}");
    s.emit(subject, |emitter| {
        let primary = if is_compile_failure {
            diag_msg!(
                "macro " code(macro_name) " could not be compiled for compile-time execution: " found(clean)
            )
        } else {
            diag_msg!(
                "macro " code(macro_name) " failed while expanding " code(subject_name) ": " found(clean)
            )
        };
        let mut b = crate::report::with_primary_label(
            emitter.error(at, dark_lang_diagnostics::errors::diganostic_error::ComptimeFailed::diag(&summary)),
            at,
            len,
            primary,
        );
        if let Some(tp) = trap_pos {
            if let Some((tat, tlen)) = token_at_source_pos(s, mark_file, tp) {
                let trap_msg = if clean.contains("assertion failed") {
                    diag_msg!("assertion failed here inside " code(macro_name))
                } else {
                    diag_msg!("failed here inside " code(macro_name))
                };
                b = b.note_at_loc(tat, trap_msg).set_label_marker_len(tlen);
            } else {
                b = b.note(diag_msg!(
                    "failed at " code(format!("{}:{}:{}", tp.file, tp.line, tp.col)) " inside " code(macro_name)
                ));
            }
        } else if macro_ent.file == mark_file {
            let mname = s.sources.tree(macro_ent.file).child(macro_ent.node, 1);
            let mat = s.sources.tree(macro_ent.file).span(mname).start_index();
            b = b.note_at_loc(mat, diag_msg!("macro " code(macro_name) " is declared here"));
        } else {
            let msrc = s.sources.get(macro_ent.file);
            let mspan = s.sources.tree(macro_ent.file).span(macro_ent.node);
            let mline = s.sources.lexed(macro_ent.file).get_line_number_from_token_index(mspan.start_index()) + 1;
            b = b.note(diag_msg!(
                "macro " code(macro_name) " is declared at " code(format!("{}:{mline}", msrc.text.id()))
            ));
        }
        if clean.contains("assertion failed") {
            b = b.help(diag_msg!(
                "check the assertion inside " code(macro_name) " or verify the inputs from " code(subject_name)
            ));
        } else if clean.contains("cyclic dependency") {
            b = b.help(diag_msg!(
                "a declaration macro cannot depend on a module that transitively imports this file before its declarations are finalized"
            ));
        } else if is_compile_failure {
            b = b.help(diag_msg!(
                "declaration macros execute at compile time and can only call compile-time-safe functions"
            ));
        }
        b
    });
}

fn fold_macro_extra_args(
    s: &Session,
    stages: &crate::units::Stages,
    macro_fn: EntityId,
    mark_file: FileId,
    mark_node: crate::syntax::NodeId,
    is_call: bool,
    fh: &crate::types::header::FnHeader,
) -> Result<Vec<crate::comptime::value::CtValue>, Stop> {
    let extra_params = &fh.params[1..];
    if extra_params.is_empty() {
        return Ok(Vec::new());
    }
    let tree = s.sources.tree(mark_file);
    let tokens = s.sources.lexed(mark_file);
    let call_args: SmallVec<[crate::syntax::NodeId; 8]> = if is_call {
        tree.nodes(mark_node).skip(1).collect()
    } else {
        SmallVec::new()
    };
    let mut folder = Folder::new(s, stages);
    let env = crate::comptime::fold::Env::new(mark_file);
    let mut out: Vec<Option<crate::comptime::value::CtValue>> = vec![None; extra_params.len()];
    let mut pos = 0usize;
    for arg in call_args {
        let (slot, val_node) = if tree.kind(arg) == NodeKind::NamedArg {
            let key = tree.child(arg, 0);
            let Some(tok) = tree.token(key) else {
                return Err(Stop::Failed);
            };
            let id = tokens.get_identifier(tok);
            let Some(idx) = extra_params.iter().position(|p| p.name == id) else {
                return Err(Stop::Failed);
            };
            (idx, tree.child(arg, 1))
        } else {
            if pos >= extra_params.len() {
                return Err(Stop::Failed);
            }
            let idx = pos;
            pos += 1;
            (idx, arg)
        };
        let v = folder.fold_expected(&env, val_node, Some(extra_params[slot].ty))?;
        out[slot] = Some(v);
    }
    let mut final_args = Vec::with_capacity(extra_params.len());
    for (i, p) in extra_params.iter().enumerate() {
        if let Some(v) = out[i].take() {
            final_args.push(v);
        } else if let Some(crate::comptime::value::CtDefault::Value(v)) = &p.default_val {
            final_args.push((**v).clone());
        } else if let Some(def_node) = p.default {
            let def_env = crate::comptime::fold::Env::new(s.entities.get(macro_fn).file);
            let v = folder.fold_expected(&def_env, def_node, Some(p.ty))?;
            final_args.push(v);
        } else {
            return Err(Stop::Failed);
        }
    }
    Ok(final_args)
}

fn render_macro_code(s: &Session, code: &crate::comptime::value::CtCode) -> String {
    use crate::comptime::value::CtCode;
    match code {
        CtCode::Empty => String::new(),
        CtCode::Node { file, node } => {
            let tree = s.sources.tree(*file);
            let tokens = s.sources.lexed(*file);
            let src = s.sources.get(*file).text.as_str();
            let sp = tree.span(*node);
            let start = tokens.get_token_offset(sp.start_index()) as usize;
            let end_tok = sp.end_index();
            let end = (tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len()).min(src.len());
            let raw = src.get(start..end).unwrap_or("").trim();
            if tree.kind(*node) == NodeKind::Block && raw.starts_with('{') && raw.ends_with('}') {
                raw[1..raw.len() - 1].trim().to_owned()
            } else {
                raw.to_owned()
            }
        }
        CtCode::Quote { file, body, splices } => {
            let (rendered, _) = crate::comptime::expansion::render_quote_expansion(s, *file, *body, splices);
            let trimmed = rendered.trim();
            if s.sources.tree(*file).kind(*body) == NodeKind::Block
                && trimmed.starts_with('{')
                && trimmed.ends_with('}')
            {
                trimmed[1..trimmed.len() - 1].trim().to_owned()
            } else {
                trimmed.to_owned()
            }
        }
    }
}

fn apply_macro_change(
    s: &mut Session,
    cx: &mut Cx<'_>,
    host_file: FileId,
    declared: &mut Declared,
    change: &crate::comptime::value::CtValue,
) {
    use crate::comptime::value::CtValue;
    match change {
        // `Change.none`
        CtValue::Variant { index: 0, .. } => {}
        // `Change.add(Code)`
        CtValue::VariantOf { index: 1, payload, .. } => {
            let Some(CtValue::Code(code)) = payload.first() else {
                return;
            };
            let src_text = render_macro_code(s, code);
            if src_text.trim().is_empty() {
                return;
            }
            let host_src = s.sources.get(host_file);
            let pkg = host_src.package;
            let forms = s.sources.tree(host_file).forms.clone();
            let text = Arc::new(dark_lang_common::lexer::source_manager::SourceManager::from_string(
                format!("<macro:{}>", host_src.text.id()),
                src_text,
            ));
            let lexed = Arc::new(crate::syntax::lex::lex(
                s.stores.clone(),
                &text,
                s.consumer.clone(),
                s.codes.clone(),
            ));
            let (tree, had_err) = crate::syntax::parse(
                &lexed,
                crate::syntax::ParseCx {
                    ops: &s.ops,
                    words: &s.words,
                    forms: &forms,
                    import_groups: &[],
                    vm: &s.vm,
                    consumer: s.consumer.clone(),
                    codes: s.codes.clone(),
                },
            );
            if had_err {
                return;
            }
            let mut syn_scope = declared.scope.clone();
            syn_scope.add_glob(host_file);
            let syn_file = s
                .sources
                .add_synthetic_macro_file(cx.stages(), pkg, text, lexed, tree, syn_scope);
            let mut made = Vec::new();
            let stages = cx.stages();
            declare::declare_macro_items(
                &s.sources,
                &s.common,
                syn_file,
                declared,
                s.consumer.clone(),
                s.codes.clone(),
                |entity| {
                    let id = stages.add_entity();
                    s.entities.push(id, entity);
                    made.push(id);
                    id
                },
                &mut |spec| s.resolve_c_import(stages, pkg, spec),
            );
            for id in made {
                cx.advance(cx.stages().key(UnitId::Entity(id), EntityStage::Declared));
            }
            s.sources
                .get(host_file)
                .set_staging_scope(Some(Arc::new(declared.scope.clone())));
        }
        // `Change.many(Slice(Change))`
        CtValue::VariantOf { index: 13, payload, .. } => {
            if let Some(CtValue::Array(items)) = payload.first() {
                for item in items.iter() {
                    apply_macro_change(s, cx, host_file, declared, item);
                }
            }
        }
        _ => {}
    }
}
