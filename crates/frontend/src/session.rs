use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;

use crate::ids::{FileId, PackageId};
use crate::sched::task::{AnyTask, DeclareTask, LexTask, ParseTask};
use crate::sched::{Cx, Driver, Outcome, Scheduler, Step};
use crate::source::Sources;
use crate::syntax::Operators;
use crate::syntax::forms::Forms;
use crate::units::entity::Entities;
use crate::units::{EntityStage, FileStage, Key, Stage, Stages, UnitId};
use crate::vm::CompileVm;
use crate::workspace::Workspace;

pub struct Session {
    pub stores: Arc<SharedValueStores>,
    pub consumer: Arc<dyn Consumer>,
    pub codes: Arc<DiagnosticCodeRegistry>,
    pub sources: Sources,
    /// The operators the grammar knows: the stdlib's until `@operator` declarations are read.
    pub ops: Operators,
    /// The build's packages and libraries (the driver's or the build program's choice).
    pub workspace: Workspace,
    /// The trusted packages' forms, for a file of no trusted package that imports no syntax: gathered once.
    pub forms: Option<Arc<Forms>>,
    /// Where compile-time code runs: one VM for the session, made on first use.
    pub vm: CompileVm,
    /// Every declaration's entity (made by the files' `DeclareTask`s).
    pub entities: Entities,
}

impl Session {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        let stores = Arc::new(SharedValueStores::new());
        let vm = CompileVm::new(stores.clone());
        Session {
            ops: Operators::standard(&stores),
            stores,
            consumer,
            codes: dark_lang_diagnostics::code_registry(),
            sources: Sources::new(),
            workspace: Workspace::default(),
            forms: None,
            vm,
            entities: Entities::default(),
        }
    }
}

impl Driver for Session {
    type Task = AnyTask;

    fn producer(&self, stages: &Stages, key: Key) -> Option<Key> {
        let generation = stages.generation(key.unit());
        match key.unit() {
            UnitId::File(f) if key.stage() <= FileStage::Lexed as u8 => {
                Some(Key::file(f, FileStage::Lexed, generation))
            }
            UnitId::File(f) if key.stage() <= FileStage::Parsed as u8 => {
                Some(Key::file(f, FileStage::Parsed, generation))
            }
            UnitId::File(f) => Some(Key::file(f, FileStage::Imported, generation)),
            // an entity is made declared by its file's task
            UnitId::Entity(e) if key.stage() <= EntityStage::Declared as u8 => {
                let f = self.entities.get(e).file;
                Some(Key::file(f, FileStage::Imported, stages.generation(UnitId::File(f))))
            }
            _ => None,
        }
    }

    fn make(&mut self, _: &Stages, producer: Key) -> AnyTask {
        match producer.unit() {
            UnitId::File(file) if producer.stage() == FileStage::Lexed as u8 => {
                AnyTask::Lex(LexTask { file })
            }
            UnitId::File(file) if producer.stage() == FileStage::Parsed as u8 => {
                AnyTask::Parse(ParseTask { file })
            }
            UnitId::File(file) => AnyTask::Declare(DeclareTask::new(file)),
            unit => unreachable!("no task makes {unit}"),
        }
    }

    fn step(&mut self, task: &mut AnyTask, cx: &mut Cx<'_>) -> Step {
        task.step(self, cx)
    }
}

pub struct Frontend {
    pub session: Session,
    pub sched: Scheduler<AnyTask>,
}

impl Frontend {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        Frontend {
            session: Session::new(consumer),
            sched: Scheduler::new(),
        }
    }

    /// A package called `name` (what a `use` path starts with).
    pub fn add_package(&self, name: &str) -> PackageId {
        let id = self.sched.stages().add_package();
        self.session.sources.add_package(id, name);
        id
    }

    /// The build's workspace: its libraries are in force in every file. Set before any file is parsed (section
    /// 15: what changes the grammar is frozen at the first file).
    pub fn set_workspace(&mut self, workspace: Workspace) {
        self.session.workspace = workspace;
    }

    /// Adds every `.dk` file of the folder `dir` to `package`, in name order: how a driver loads a library (the stdlib
    /// it bundles, or one it is told about).
    pub fn add_dir(&self, package: PackageId, dir: &Path) -> io::Result<Vec<FileId>> {
        let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<_>>()?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "dk"));
        paths.sort();
        paths
            .iter()
            .map(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                Ok(self.add_file(package, name, fs::read_to_string(p)?))
            })
            .collect()
    }

    pub fn add_file(&self, package: PackageId, name: &str, text: impl Into<String>) -> FileId {
        let id = self.sched.stages().add_file();
        let source = Arc::new(SourceManager::from_string(name, text.into()));
        self.session.sources.insert(id, package, name, source);
        id
    }

    pub fn run(&mut self, roots: &[Key]) -> Outcome {
        self.sched.run(&mut self.session, roots)
    }

    pub fn key<S: Stage>(&self, unit: UnitId, stage: S) -> Key {
        self.sched.stages().key(unit, stage)
    }
}
