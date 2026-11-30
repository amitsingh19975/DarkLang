use crate::ids::FileId;
use crate::sched::{Cx, Step};
use crate::session::Session;
use crate::syntax::{self, ParseCx};
use std::sync::Arc;

use smallvec::SmallVec;

use crate::names::declare::{self, ImportCheck};
use crate::names::scope::{Offered, offered};
use crate::sched::Need;
use crate::units::entity::{EntityKind, Import, Visibility};
use crate::units::{EntityStage, Key};
use dark_lang_common::lexer::token_buffer::TokenDiagnosticConverter;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{PrivateImport, UnknownImport};
use crate::syntax::forms::{Forms, MAX_GROUP};
use crate::units::{FileStage, UnitId};

pub enum AnyTask {
    Lex(LexTask),
    Parse(ParseTask),
    Declare(DeclareTask),
}

impl AnyTask {
    pub fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        match self {
            AnyTask::Lex(t) => t.step(s, cx),
            AnyTask::Parse(t) => t.step(s, cx),
            AnyTask::Declare(t) => t.step(s, cx),
        }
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
        if file.lexed.set(lexed).is_err() {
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
    fn forms(&self, s: &mut Session, cx: &mut Cx<'_>) -> Result<Arc<Forms>, Step> {
        let file = s.sources.get(self.file);
        let trusted = &s.workspace.trusted;
        // a trusted package sees only the trusted packages listed before it
        let upto = trusted
            .iter()
            .position(|&p| p == file.package)
            .unwrap_or(trusted.len());
        let imports = file.syntax_imports();
        if imports.is_empty()
            && upto == trusted.len()
            && let Some(forms) = &s.forms
        {
            return Ok(forms.clone());
        }

        // which trusted files export syntax is read from their tokens: they are lexed first
        let trusted_files: SmallVec<[FileId; 16]> = trusted[..upto]
            .iter()
            .flat_map(|&p| s.sources.files_of(p))
            .collect();
        let mut wait = SmallVec::new();
        for &f in &trusted_files {
            let key = cx.stages().key(UnitId::File(f), FileStage::Lexed);
            if cx.need(key) == Need::Wait {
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
            let key = cx.stages().key(UnitId::File(f), FileStage::Grammar);
            if cx.need(key) == Need::Wait {
                wait.push(key);
            }
        }
        if !wait.is_empty() {
            return Err(Step::Wait(wait));
        }

        let mut forms = Forms::default();
        let add = |forms: &mut Forms, f: FileId, group: u8, namespaced: bool| {
            let source = s.sources.get(f);
            if let (Some(tree), Some(tokens)) = (source.tree.get(), source.lexed.get()) {
                forms.add_file(tree, tokens, group, namespaced);
            }
        };
        // the trusted packages' first: of two forms with one pattern, the first added wins
        for &f in &implicit {
            add(&mut forms, f, 0, false);
        }
        let mut groups = Vec::with_capacity(imports.len());
        for (i, (import, target)) in imports.iter().zip(&targets).enumerate() {
            let group = (i + 1).min(MAX_GROUP as usize) as u8;
            if let Some(f) = *target {
                add(&mut forms, f, group, import.namespaced);
            }
            groups.push((import.at, target.map(|_| group)));
        }
        forms.set_imports(groups);
        let forms = Arc::new(forms);
        if imports.is_empty() && upto == trusted.len() {
            s.forms = Some(forms.clone());
        }
        Ok(forms)
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let unit = UnitId::File(self.file);
        let lexed = cx.stages().key(unit, FileStage::Lexed);
        match cx.need(lexed) {
            Need::Ready => {}
            Need::Wait => return Step::wait(lexed),
            Need::Failed => return Step::Fail,
        }
        let forms = match self.forms(s, cx) {
            Ok(forms) => forms,
            Err(wait) => return wait,
        };
        let file = s.sources.get(self.file);
        let tokens = file.lexed.get().expect("the file is lexed");
        let parse_cx = ParseCx {
            ops: &s.ops,
            forms: &forms,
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

/// Declares one parsed file (frontend-arch.md section 9): an entity per top-level declaration, the file's scope, and its
/// `use` paths resolved to modules. That needs nothing from other files, so the file and its entities reach `Declared`
/// at once. Then each item import (`use m.{x}`, `x :: use m.y`) is checked against its module, which waits for that
/// module's `Declared` (never its `Imported`, so modules that import from each other don't wait in a cycle), and the
/// file reaches `Imported`.
pub struct DeclareTask {
    pub file: FileId,
    /// The item imports to check, once declared.
    checks: Option<Vec<ImportCheck>>,
}

impl DeclareTask {
    pub fn new(file: FileId) -> Self {
        DeclareTask { file, checks: None }
    }

    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let unit = UnitId::File(self.file);
        if self.checks.is_none() {
            let parsed = cx.stages().key(unit, FileStage::Parsed);
            match cx.need(parsed) {
                Need::Ready => {}
                Need::Wait => return Step::wait(parsed),
                Need::Failed => return Step::Fail,
            }
            let mut made = Vec::new();
            let (scope, checks) = declare::declare(
                &s.sources,
                self.file,
                s.consumer.clone(),
                s.codes.clone(),
                |entity| {
                    let id = cx.stages().add_entity();
                    s.entities.push(id, entity);
                    made.push(id);
                    id
                },
            );
            if s.sources.get(self.file).scope.set(scope).is_err() {
                unreachable!("{} declared twice", self.file);
            }
            for id in made {
                cx.advance(cx.stages().key(UnitId::Entity(id), EntityStage::Declared));
            }
            cx.advance(cx.stages().key(unit, FileStage::Declared));
            self.checks = Some(checks);
        }

        let checks = self.checks.as_ref().expect("declared");
        let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
        for check in checks {
            if let EntityKind::Import(Import::Item { from, .. }) = s.entities.get(check.entity).kind {
                let key = cx.stages().key(UnitId::File(from), FileStage::Declared);
                if cx.need(key) == Need::Wait && !wait.contains(&key) {
                    wait.push(key);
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
    fn check_imports(&self, s: &Session) {
        let tokens = s.sources.lexed(self.file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        for check in self.checks.as_deref().unwrap_or_default() {
            let EntityKind::Import(Import::Item { from, item }) = s.entities.get(check.entity).kind else {
                continue;
            };
            let name = tokens.get_token_text(check.at);
            let report = match offered(&s.sources, &s.entities, from, item, self.file) {
                Offered::Found(_) | Offered::Wait => continue,
                Offered::Private(to) => {
                    let to = if to == Visibility::File { "file" } else { "package" };
                    emitter.error(check.at, PrivateImport::diag(&name, &check.module, to))
                }
                Offered::Missing { suggestion } => {
                    let b = emitter.error(check.at, UnknownImport::diag(&name, &check.module));
                    match suggestion {
                        Some(n) => b.help(format!("did you mean `{n}`?")),
                        None => b,
                    }
                }
            };
            report.emit().expect("emits");
        }
    }
}
