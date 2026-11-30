use crate::ids::FileId;
use crate::sched::{Cx, Step};
use crate::session::Session;
use crate::syntax::{self, ParseCx};
use std::sync::Arc;

use smallvec::SmallVec;

use crate::comptime::fold::{Folder, Located, Problem, Stop};
use crate::ids::EntityId;
use crate::names::declare::{self, ImportCheck};
use crate::check::side::Side;
use crate::check::{self, Checker, Walk};
use crate::report::did_you_mean;
use crate::types::header::{self, Header};
use crate::units::entity::Flavour;
use crate::syntax::NodeKind;
use crate::types::layout::{SizeStop, Sizer, Unsized};
use crate::names::scope::{Offered, offered};
use crate::sched::Need;
use crate::units::entity::{EntityKind, Import, Visibility};
use crate::units::{EntityStage, Key};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::basic::DiagnosticBuilder;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousName, AmbiguousOverload, BadArguments, ClosureNeedsTypes, LiteralDoesntFit, MemberNeedsType, MissingField, NoOverload,
    NoSuchField, NoVariant, NotAssignable, NotExhaustive, PatternMismatch, PayloadCount, NeedsVm, NoDefaultType, NoSize, NotAType, NotAValue, NotCallable,
    NotCheckedYet, NotCompileTime, PrivateImport, TooDeep, UnknownBuilder, UnknownImport, UnknownName,
    ValueTypeMismatch,
};
use crate::syntax::forms::{Forms, MAX_GROUP};
use crate::units::{FileStage, UnitId};

pub enum AnyTask {
    Lex(LexTask),
    Parse(ParseTask),
    Declare(DeclareTask),
    Header(HeaderTask),
    Size(SizeTask),
    Check(CheckTask),
}

impl AnyTask {
    pub fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        match self {
            AnyTask::Lex(t) => t.step(s, cx),
            AnyTask::Parse(t) => t.step(s, cx),
            AnyTask::Declare(t) => t.step(s, cx),
            AnyTask::Header(t) => t.step(s, cx),
            AnyTask::Size(t) => t.step(s, cx),
            AnyTask::Check(t) => t.step(s, cx),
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
            let declared = declare::declare(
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
            if s.sources.get(self.file).scope.set(declared.scope).is_err() {
                unreachable!("{} declared twice", self.file);
            }
            // `@compiler` counts in the trusted packages only (the compiler tree, section 14); the first one wins
            if s.workspace.trusted.contains(&s.sources.get(self.file).package) {
                for (path, id) in declared.bindings {
                    s.bindings.entry(path).or_insert(id);
                }
            }
            let checks = declared.checks;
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
        let mut folder = Folder::new(s, cx.stages());
        let built = header::build(&mut folder, e);
        let problems = std::mem::take(&mut folder.problems);
        match built {
            Ok(h) => {
                report_problems(s, problems);
                s.entities.set_header(e, h);
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Header));
                Step::Done
            }
            Err(Stop::Wait(key)) => Step::wait(key),
            Err(Stop::Failed | Stop::Generic) => Step::Fail,
        }
    }
}

/// Reports what the folder found, each place once: a problem in a type function's body is found by every call of it.
pub fn report_problems(s: &mut Session, problems: Vec<Located>) {
    for p in problems {
        if !s.reported.insert((p.file, p.at)) {
            continue;
        }
        let tokens = s.sources.lexed(p.file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        fold_report(&emitter, tokens, p.at, &p.problem).emit().expect("emits");
    }
}

/// A folder's problem as a report.
fn fold_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &crate::syntax::Tokens,
    at: TokenIndex,
    problem: &Problem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    match problem {
        Problem::UnknownName { name, suggestion } => {
            did_you_mean(emitter.error(at, UnknownName::diag(name)), tokens, at, suggestion.as_deref())
        }
        Problem::AmbiguousName { name } => emitter.error(at, AmbiguousName::diag(name)),
        Problem::NotCompileTime { name } => emitter.error(at, NotCompileTime::diag(name)),
        Problem::NotAType => emitter.error(at, NotAType::diag()),
        Problem::NeedsVm => emitter.error(at, NeedsVm::diag()),
        Problem::UnknownBuilder { path } => emitter.error(at, UnknownBuilder::diag(path)),
        Problem::BadArguments { what } => emitter.error(at, BadArguments::diag(what)),
        Problem::TooDeep => emitter.error(at, TooDeep::diag()),
    }
}

/// Lays out one type declaration (`types::layout`): its IR type, size, alignment and field offsets, by DIL's rules for
/// the target. It waits for its header, and for the layout of each declared type it holds by value; one that holds
/// itself that way is a wait cycle, reported by the session as such.
pub struct SizeTask {
    pub entity: EntityId,
}

impl SizeTask {
    fn step(&mut self, s: &mut Session, cx: &mut Cx<'_>) -> Step {
        let e = self.entity;
        let header = cx.stages().key(UnitId::Entity(e), EntityStage::Header);
        match cx.need(header) {
            Need::Ready => {}
            Need::Wait => return Step::wait(header),
            Need::Failed => return Step::Fail,
        }
        let sized = Sizer::new(s, cx.stages()).entity(e);
        match sized {
            Ok(layout) => {
                s.entities.set_layout(e, layout);
                cx.advance(cx.stages().key(UnitId::Entity(e), EntityStage::Sized));
                Step::Done
            }
            Err(SizeStop::Wait(key)) => Step::wait(key),
            Err(SizeStop::Unsized(why, field)) => {
                if why != Unsized::Error {
                    let reason = match why {
                        Unsized::Generic => "it is generic: each instance of it has its own",
                        Unsized::Instance => "it holds an instance of a generic type, which has no layout until generics are built",
                        Unsized::CompileTime => "it holds a compile-time-only value",
                        Unsized::Opaque => "it is opaque: use it behind a pointer",
                        Unsized::NotOneField => "`struct(transparent)` has exactly one field",
                        Unsized::Error => unreachable!(),
                    };
                    let reason = match field {
                        Some(f) => format!("field `{}`: {reason}", s.stores.identifiers().get(f)),
                        None => reason.to_string(),
                    };
                    let (at, name) = s.name_of(e);
                    s.emit(e, |emitter| emitter.error(at, NoSize::diag(&name, &reason)));
                }
                Step::Fail
            }
        }
    }
}

/// Checks one function's body (`check`): the walk resumes where it stopped each time a key it waits on is reached.
/// A body that isn't the language's (an `fn.ir` body is DIL's, a form's is run by the VM) and a declaration with no
/// body (a constant's value is its header) reach `Body` at once.
pub struct CheckTask {
    pub entity: EntityId,
    walk: Option<Walk>,
}

impl CheckTask {
    pub fn new(entity: EntityId) -> Self {
        CheckTask { entity, walk: None }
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
        let func = tree.child(entity.node, 3);
        let body = (entity.kind == EntityKind::Function(Flavour::Plain) || entity.kind == EntityKind::Function(Flavour::Op))
            .then(|| tree.child(func, 4))
            .filter(|&b| matches!(tree.kind(b), NodeKind::Block | NodeKind::ExprBody));
        let Some(body) = body else {
            cx.advance(body_key);
            return Step::Done;
        };
        // the trusted packages' declarations: their bindings give the literals' default types
        let mut wait: SmallVec<[Key; 4]> = SmallVec::new();
        for &p in &s.workspace.trusted {
            for f in s.sources.files_of(p) {
                let key = cx.stages().key(UnitId::File(f), FileStage::Declared);
                if cx.need(key) == Need::Wait {
                    wait.push(key);
                }
            }
        }
        if !wait.is_empty() {
            return Step::Wait(wait);
        }

        let file = entity.file;
        let mut side = s.sides.remove(&file).unwrap_or_else(|| Side::new(tree.len()));
        let walk = self.walk.get_or_insert_with(|| Walk::new(file, tree, &mut side, body));
        let Some(Header::Function(h)) = s.entities.header(e) else {
            s.sides.insert(file, side);
            return Step::Fail;
        };
        let keys = {
            let mut c = Checker {
                s,
                stages: cx.stages(),
                side: &mut side,
                tree,
                tokens: s.sources.lexed(file),
                header: h,
                params: tree.child(func, 1),
                self_type: entity.owner.and_then(|x| match s.entities.header(x) {
                    Some(Header::Extension(t)) => Some(*t),
                    _ => None,
                }),
                walk,
            };
            Walk::resume(&mut c)
        };
        s.sides.insert(file, side);
        if !walk.is_done() {
            debug_assert!(!keys.is_empty(), "a deferred node waits on a key");
            return Step::Wait(keys);
        }
        let mut problems = std::mem::take(&mut walk.problems);
        let foreign = std::mem::take(&mut walk.foreign);
        problems.sort_by_key(|(at, _)| at.index());
        report_checked(s, file, problems);
        report_problems(s, foreign);
        cx.advance(body_key);
        Step::Done
    }
}

/// Reports what the checker found in `file`, in source order, each place once.
fn report_checked(s: &mut Session, file: FileId, problems: Vec<(TokenIndex, check::Problem)>) {
    for (at, p) in problems {
        if !s.reported.insert((file, at)) {
            continue;
        }
        let tokens = s.sources.lexed(file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        let b = checked_report(&emitter, tokens, at, &p);
        b.emit().expect("emits");
    }
}

/// A checker's problem as a report, with its help and fix-it.
fn checked_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &crate::syntax::Tokens,
    at: TokenIndex,
    p: &check::Problem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    {
        match p {
            check::Problem::Help(inner, help) => checked_report(emitter, tokens, at, inner).help(help.clone()),
            check::Problem::Fixed(inner, fix) => checked_report(emitter, tokens, at, inner).fix(fix.clone()),
            check::Problem::Note(inner, note_at, note) => {
                checked_report(emitter, tokens, at, inner).note_at_loc(*note_at, note.clone())
            }
            check::Problem::Mismatch { expected, found } => emitter.error(at, ValueTypeMismatch::diag(expected, found)),
            check::Problem::NotCallable(name) => emitter.error(at, NotCallable::diag(name)),
            check::Problem::NotCheckedYet(what) => emitter.error(at, NotCheckedYet::diag(what)),
            check::Problem::DoesntFit { value, ty } => emitter.error(at, LiteralDoesntFit::diag(&value.to_string(), ty)),
            check::Problem::NoDefault(path) => emitter.error(at, NoDefaultType::diag(path)),
            check::Problem::NotAValue(name) => emitter.error(at, NotAValue::diag(name)),
            check::Problem::Arguments(what) => emitter.error(at, BadArguments::diag(what)),
            check::Problem::Fold(p) => fold_report(&emitter, tokens, at, p),
            check::Problem::NoOverload { what, args } => emitter.error(at, NoOverload::diag(what, args)),
            check::Problem::NeedsType(what) => emitter.error(at, MemberNeedsType::diag(what)),
            check::Problem::ClosureNeedsTypes => emitter.error(at, ClosureNeedsTypes::diag()),
            check::Problem::NotExhaustive(missing) => emitter.error(at, NotExhaustive::diag(missing)),
            check::Problem::PatternMismatch(ty) => emitter.error(at, PatternMismatch::diag(ty)),
            check::Problem::PayloadCount { variant, expected, found } => {
                emitter.error(at, PayloadCount::diag(variant, *expected, *found))
            }
            check::Problem::MissingField { name, ty } => emitter.error(at, MissingField::diag(name, ty)),
            check::Problem::NoField { name, ty, suggestion } => {
                did_you_mean(emitter.error(at, NoSuchField::diag(name, ty)), tokens, at, suggestion.as_deref())
            }
            check::Problem::NotAssignable(what) => emitter.error(at, NotAssignable::diag(what)),
            check::Problem::NoVariant { name, ty, suggestion } => {
                did_you_mean(emitter.error(at, NoVariant::diag(name, ty)), tokens, at, suggestion.as_deref())
            }
            check::Problem::Ambiguous(what) => emitter.error(at, AmbiguousOverload::diag(what)),
        }
    }
}
