use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::basic::DiagnosticBuilder;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{ContainsItself, DependsOnItself, TraitCycle};
use dark_lang_dil::parser::ir::layout::Rules;
use dark_lang_features::target::TargetSpec;

use crate::check::side::Side;
use crate::check::{CheckCaches, Walk};
use crate::comptime::fold::CallMemo;
use crate::ids::{CommonIds, EntityId, FileId, PackageId, TaskId};
use crate::sched::task::{AnyTask, CheckTask, DeclareTask, HeaderTask, LexTask, ParseTask, SizeTask};
use crate::sched::{Cx, Driver, Outcome, Scheduler, Step};
use crate::source::Sources;
use crate::syntax::forms::Forms;
use crate::syntax::parse::Words;
use crate::syntax::Operators;
use crate::types::ty::TypeTable;
use crate::units::entity::Entities;
use crate::units::{EntityStage, FileStage, Key, Stage, Stages, UnitId};
use crate::vm::CompileVm;
use crate::workspace::{BuildConfig, Workspace};

/// Cached `@compiler(Meta.*)` struct entities for metaprogramming events and AST nodes.
#[derive(Default)]
pub struct MetaBindings {
    pub package: Option<EntityId>,
    pub declared: Option<EntityId>,
    pub lowered: Option<EntityId>,
    pub missing: Option<EntityId>,
    pub diagnostic: Option<EntityId>,
    pub output: Option<EntityId>,
    pub signature: Option<EntityId>,
    pub param_decl: Option<EntityId>,
    pub local: Option<EntityId>,
    pub call_node: Option<EntityId>,
    pub member_node: Option<EntityId>,
    pub assign_node: Option<EntityId>,
    pub binary_node: Option<EntityId>,
    pub unary_node: Option<EntityId>,
    pub literal_node: Option<EntityId>,
    pub name_node: Option<EntityId>,
    pub block_node: Option<EntityId>,
    pub other_node: Option<EntityId>,
    pub ir: Option<EntityId>,
}

/// Cached `@compiler(Build.*)` struct entities for build scripts.
#[derive(Default)]
pub struct BuildBindings {
    pub args: Option<EntityId>,
    pub result: Option<EntityId>,
    pub artifact: Option<EntityId>,
    pub idle: Option<EntityId>,
}

/// Cached well-known `@compiler(...)` binding entities so hot paths never hash path strings.
#[derive(Default)]
pub struct WellKnownBindings {
    pub default_int: Option<EntityId>,
    pub default_bool: Option<EntityId>,
    pub default_string: Option<EntityId>,
    pub default_float: Option<EntityId>,
    pub default_interp: Option<EntityId>,
    pub text: Option<EntityId>,
    pub fixed_array: Option<EntityId>,
    pub ptr: Option<EntityId>,
    pub code: Option<EntityId>,
    pub code_span: Option<EntityId>,
    pub code_text: Option<EntityId>,
    pub code_kind: Option<EntityId>,
    pub span: Option<EntityId>,
    pub loc: Option<EntityId>,
    pub loc_of: Option<EntityId>,
    pub slice: Option<EntityId>,
    pub range: Option<EntityId>,
    pub range_inclusive: Option<EntityId>,
    pub option: Option<EntityId>,
    pub key_path: Option<EntityId>,
    pub key_path_name: Option<EntityId>,
    pub key_path_path: Option<EntityId>,
    pub key_path_info: Option<EntityId>,
    pub key_path_offset_of: Option<EntityId>,
    pub member_path: Option<EntityId>,
    pub member_path_name: Option<EntityId>,
    pub case_path: Option<EntityId>,
    pub case_path_name: Option<EntityId>,
    pub case_path_extract: Option<EntityId>,
    pub case_path_embed: Option<EntityId>,
    pub vtable: Option<EntityId>,
    pub vtable_size: Option<EntityId>,
    pub vtable_align: Option<EntityId>,
    pub witness: Option<EntityId>,
    pub witness_vtable: Option<EntityId>,
    pub witness_method: Option<EntityId>,
    pub witness_field_offset: Option<EntityId>,
    pub witness_size: Option<EntityId>,
    pub witness_align: Option<EntityId>,
    pub witness_drop_fn: Option<EntityId>,
    pub dyn_from_borrowed: Option<EntityId>,
    pub dyn_from_owned: Option<EntityId>,
    pub dyn_dispatch: Option<EntityId>,
    pub default_dyn: Option<EntityId>,
    pub pinned: Option<EntityId>,
    pub type_info: Option<EntityId>,
    pub calling_convention: Option<EntityId>,
    pub target_current: Option<EntityId>,
    pub target_host: Option<EntityId>,
    pub target_build_info: Option<EntityId>,
    pub target_in_comptime: Option<EntityId>,
    pub target_has_feature: Option<EntityId>,
    pub target_simd_lanes: Option<EntityId>,
    pub target_define: Option<EntityId>,
    pub meta: MetaBindings,
    pub build: BuildBindings,
}

/// Dense per-file side-table storage indexed directly by [`FileId`] (O(1) array indexing, zero hashing).
#[derive(Default)]
pub struct FileSides(Vec<Option<Side>>);

impl FileSides {
    #[inline]
    pub fn get(&self, file: &FileId) -> Option<&Side> {
        self.0.get(file.index())?.as_ref()
    }

    #[inline]
    pub fn get_mut(&mut self, file: &FileId) -> Option<&mut Side> {
        self.0.get_mut(file.index())?.as_mut()
    }

    #[inline]
    pub fn remove(&mut self, file: &FileId) -> Option<Side> {
        self.0.get_mut(file.index())?.take()
    }

    #[inline]
    pub fn insert(&mut self, file: FileId, side: Side) -> Option<Side> {
        let i = file.index();
        if i >= self.0.len() {
            self.0.resize_with(i + 1, || None);
        }
        self.0[i].replace(side)
    }

    #[inline]
    pub fn get_or_insert_with(&mut self, file: FileId, f: impl FnOnce() -> Side) -> &mut Side {
        let i = file.index();
        if i >= self.0.len() {
            self.0.resize_with(i + 1, || None);
        }
        self.0[i].get_or_insert_with(f)
    }
}

impl std::ops::Index<&FileId> for FileSides {
    type Output = Side;

    #[inline]
    fn index(&self, file: &FileId) -> &Side {
        self.get(file).expect("no side table for file")
    }
}

/// Dense entity-indexed map of desugared function bodies (`EntityStage::Desugared`), replacing `FastMap<EntityId, _>`
/// with O(1) array indexing during parallel commit and lowering.
#[derive(Default)]
pub struct EntityCores(Vec<Option<Result<std::sync::Arc<crate::desugar::core::Body>, String>>>);

impl EntityCores {
    #[inline]
    pub fn ensure_len(&mut self, len: usize) {
        if self.0.len() < len {
            self.0.resize_with(len, || None);
        }
    }

    #[inline]
    pub fn get(&self, entity: &EntityId) -> Option<&Result<std::sync::Arc<crate::desugar::core::Body>, String>> {
        self.0.get(entity.index())?.as_ref()
    }

    #[inline]
    pub fn insert(
        &mut self,
        entity: EntityId,
        core: Result<std::sync::Arc<crate::desugar::core::Body>, String>,
    ) {
        let i = entity.index();
        if i >= self.0.len() {
            self.0.resize_with(i + 1, || None);
        }
        self.0[i] = Some(core);
    }
}

pub struct Session {
    pub stores: Arc<SharedValueStores>,
    pub common: CommonIds,
    /// Pre-interned parser keywords and operator spellings (built once per session).
    pub words: Words,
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
    pub types: TypeTable,
    /// The type functions' results, by (function, arguments).
    pub memo: CallMemo,
    /// Cached module lookups, extension methods, and solved generic signatures (arch section 9).
    pub check_caches: CheckCaches,
    /// The places a compile-time problem was reported at: each is reported once.
    pub reported: FastSet<(FileId, TokenIndex)>,
    /// Each file's side tables (what the checker found of each node), made when a body of it is first checked.
    pub sides: FileSides,
    /// Pre-extracted disjoint write handles into `sides` active only during a parallel `CheckTask` wave.
    pub(crate) direct_sides: Vec<Option<crate::check::side::DirectSide>>,
    /// Pooled `Walk` buffers recycled across completed `CheckTask`s to preserve map/vector capacities.
    pub(crate) walk_pool: Vec<Walk>,
    /// Persistent per-worker scratches reused across parallel waves and across separate `Frontend::run` calls.
    pub(crate) parallel_scratches: Vec<crate::sched::parallel::WorkerScratch>,
    /// Each instance's side table (its body checked with its arguments), apart from its file's.
    pub instance_sides: FastMap<EntityId, Side>,
    /// Each function's core (its `Desugared` stage), or what in it isn't desugared yet.
    pub cores: EntityCores,
    /// Each computed argument's value, once run (its `Runnable` stage).
    pub comptime: FastMap<EntityId, crate::comptime::value::CtValue>,
    /// Pure compile-time calls already run, by what they call and with what (section 3): one run each.
    pub comptime_cache: FastMap<crate::comptime::run::CallKey, crate::comptime::value::CtValue>,
    /// How many compile-time runs the VM made (a cached call makes none).
    pub comptime_runs: u64,
    /// The trusted packages' compiler bindings (`@compiler(Literal.default.int)`), by path.
    pub bindings: FastMap<String, EntityId>,
    /// Fast direct slots for the most-queried compiler bindings.
    pub well_known: WellKnownBindings,
    /// Set once every file of every trusted package has reached `Declared`.
    pub(crate) trusted_declared: bool,
    /// How the target lays values out (sizes, alignments): tracks `build.target`.
    pub rules: Rules,
    /// Target and build metadata exposed through `core.build` (`@compiler(Target.*)`).
    pub build: BuildConfig,
    /// Lazy side cache of extracted documentation (empty on normal builds).
    pub docs: crate::doc::DocCache,
    /// Single Jai-style generated code-expansion file collecting all compile-time `Code` expansions.
    pub expansions: crate::comptime::expansion::ExpansionFile,
}

impl Session {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        let stores = Arc::new(SharedValueStores::new());
        let common = CommonIds::new(&stores);
        let words = Words::new(&stores);
        let vm = CompileVm::new(stores.clone());
        let build = BuildConfig::host();
        let rules = Rules::of(&build.target);
        Session {
            ops: Operators::standard(&stores),
            common,
            words,
            stores,
            consumer,
            codes: dark_lang_diagnostics::code_registry(),
            sources: Sources::new(),
            workspace: Workspace::default(),
            forms: None,
            vm,
            entities: Entities::default(),
            types: TypeTable::new(),
            memo: CallMemo::default(),
            check_caches: CheckCaches::default(),
            reported: FastSet::default(),
            rules,
            build,
            bindings: FastMap::default(),
            well_known: WellKnownBindings::default(),
            trusted_declared: false,
            sides: FileSides::default(),
            direct_sides: Vec::new(),
            walk_pool: Vec::new(),
            parallel_scratches: Vec::new(),
            cores: EntityCores::default(),
            instance_sides: FastMap::default(),
            comptime: FastMap::default(),
            comptime_cache: FastMap::default(),
            comptime_runs: 0,
            docs: crate::doc::DocCache::default(),
            expansions: crate::comptime::expansion::ExpansionFile::default(),
        }
    }

    /// Lazy file/module-level `//!` doc comment for `file` (requires `FileStage::Parsed`).
    pub fn file_doc(&self, file: FileId) -> Option<Arc<crate::doc::DocBlock>> {
        if let Some(cached) = self.docs.files.get(&file) {
            return cached.clone();
        }
        let tokens = self.sources.lexed(file);
        let tree = self.sources.tree(file);
        let extracted = crate::doc::extract_file_doc(tokens, tree).map(Arc::new);
        self.docs.files.insert(file, extracted.clone());
        extracted
    }

    /// Lazy item doc comment (`///` + `@doc(...)`) for `entity` (requires its file to be `Parsed`).
    pub fn entity_doc(&self, entity: EntityId) -> Option<Arc<crate::doc::DocBlock>> {
        if let Some(cached) = self.docs.entities.get(&entity) {
            return cached.clone();
        }
        let e = *self.entities.get(entity);
        let tokens = self.sources.lexed(e.file);
        let tree = self.sources.tree(e.file);
        let path = Path::new(tokens.source.id());
        let extracted = crate::doc::extract_node_doc(
            tokens,
            tree,
            &self.common,
            Some(path),
            e.node,
        )
        .map(Arc::new);
        self.docs.entities.insert(entity, extracted.clone());
        extracted
    }

    /// Lazy full function doc (item doc, per-parameter docs, unified return doc, named tuple return
    /// field docs) for a function entity.
    pub fn fn_doc(&self, entity: EntityId) -> Option<Arc<crate::doc::FnDoc>> {
        if let Some(cached) = self.docs.fns.get(&entity) {
            return cached.clone();
        }
        let e = *self.entities.get(entity);
        let tokens = self.sources.lexed(e.file);
        let tree = self.sources.tree(e.file);
        let path = Path::new(tokens.source.id());
        let extracted = crate::doc::extract_fn_doc(
            tokens,
            tree,
            &self.common,
            Some(path),
            e.node,
        )
        .map(Arc::new);
        self.docs.fns.insert(entity, extracted.clone());
        extracted
    }

    /// Lazy doc block attached to any member CST node (`Field`, `CtField`, `UsingField`, `Variant`,
    /// `TupleField`, `Param`, `SyntaxItem`).
    pub fn member_doc(&self, file: FileId, node: crate::syntax::NodeId) -> Option<Arc<crate::doc::DocBlock>> {
        let tokens = self.sources.lexed(file);
        let tree = self.sources.tree(file);
        let path = Path::new(tokens.source.id());
        crate::doc::extract_node_doc(tokens, tree, &self.common, Some(path), node).map(Arc::new)
    }

    /// Checks `file` for detached `///`, misplaced `//!`, duplicate return docs, and invalid `@doc(...)`.
    pub fn check_file_docs(&self, file: FileId) -> Vec<crate::doc::DocDiagnostic> {
        let tokens = self.sources.lexed(file);
        let tree = self.sources.tree(file);
        let path = Path::new(tokens.source.id());
        crate::doc::check_file_docs(tokens, tree, &self.common, Some(path))
    }

    /// Resolves an intra-doc link target (`` [`...`] ``) written in `file`, optionally scoped to `owner`.
    pub fn resolve_doc_link(
        &self,
        file: FileId,
        owner: Option<EntityId>,
        target: &str,
    ) -> crate::doc::ResolvedLink {
        crate::doc::resolve_link(self, file, owner, target)
    }

    /// Validates all intra-doc links in `file` (requires `FileStage::Declared` / `Imported`).
    pub fn check_file_doc_links(&self, file: FileId) -> Vec<crate::doc::DocDiagnostic> {
        crate::doc::check_file_links(self, file)
    }

    /// Auto-surfaced compiler facts for `entity` (visibility, `pure`, `noexit`, `@unsafe`, `cc`,
    /// `Layout` size/align, trait conformances, `fn.syntax` usage line).
    pub fn entity_facts(&self, entity: EntityId) -> crate::doc::CompilerFacts {
        crate::doc::extract_facts(self, entity)
    }

    /// Checks `file` for public `@unsafe` items missing a `> [!SAFETY]` callout.
    pub fn check_safety_docs(&self, file: FileId) -> Vec<crate::doc::DocDiagnostic> {
        crate::doc::check_safety_docs(self, file)
    }

    /// Checks `file` (structure + intra-doc links) and emits any doc diagnostics through the
    /// session's diagnostic consumer.
    pub fn report_file_docs(&self, file: FileId) -> usize {
        let mut diags = self.check_file_docs(file);
        diags.extend(self.check_file_doc_links(file));
        let count = diags.len();
        let tokens = self.sources.lexed(file);
        crate::doc::report_diagnostics(tokens, &diags, &self.consumer, &self.codes);
        count
    }

    /// Looks up a trusted package `@compiler(...)` binding entity by path.
    #[inline]
    pub fn binding(&self, path: &str) -> Option<EntityId> {
        self.bindings.get(path).copied()
    }

    pub(crate) fn register_binding(&mut self, path: String, id: EntityId) {
        if self.bindings.contains_key(&path) {
            return;
        }
        match path.as_str() {
            "Literal.default.int" => self.well_known.default_int = Some(id),
            "Literal.default.bool" => self.well_known.default_bool = Some(id),
            "Literal.default.string" => self.well_known.default_string = Some(id),
            "Literal.default.float" => self.well_known.default_float = Some(id),
            "Literal.default.interp" => self.well_known.default_interp = Some(id),
            "Interp.Text" => self.well_known.text = Some(id),
            "Option" => self.well_known.option = Some(id),
            "KeyPath" => self.well_known.key_path = Some(id),
            "KeyPath.name" => self.well_known.key_path_name = Some(id),
            "KeyPath.path" => self.well_known.key_path_path = Some(id),
            "KeyPath.info" => self.well_known.key_path_info = Some(id),
            "KeyPath.offsetOf" => self.well_known.key_path_offset_of = Some(id),
            "MemberPath" => self.well_known.member_path = Some(id),
            "MemberPath.name" => self.well_known.member_path_name = Some(id),
            "CasePath" => self.well_known.case_path = Some(id),
            "CasePath.name" => self.well_known.case_path_name = Some(id),
            "CasePath.extract" => self.well_known.case_path_extract = Some(id),
            "CasePath.embed" => self.well_known.case_path_embed = Some(id),
            "VTable" => self.well_known.vtable = Some(id),
            "VTable.size" => self.well_known.vtable_size = Some(id),
            "VTable.align" => self.well_known.vtable_align = Some(id),
            "Witness" => self.well_known.witness = Some(id),
            "Witness.vtable" => self.well_known.witness_vtable = Some(id),
            "Witness.method" => self.well_known.witness_method = Some(id),
            "Witness.fieldOffset" => self.well_known.witness_field_offset = Some(id),
            "Witness.size" => self.well_known.witness_size = Some(id),
            "Witness.align" => self.well_known.witness_align = Some(id),
            "Witness.dropFn" => self.well_known.witness_drop_fn = Some(id),
            "Dyn.fromBorrowed" => self.well_known.dyn_from_borrowed = Some(id),
            "Dyn.fromOwned" => self.well_known.dyn_from_owned = Some(id),
            "Dyn.dispatch" => self.well_known.dyn_dispatch = Some(id),
            "Dyn.default" => self.well_known.default_dyn = Some(id),
            "Pinned" => self.well_known.pinned = Some(id),
            "FixedArray" => self.well_known.fixed_array = Some(id),
            "Ptr" => self.well_known.ptr = Some(id),
            "Code" => self.well_known.code = Some(id),
            "Code.span" => self.well_known.code_span = Some(id),
            "Code.text" => self.well_known.code_text = Some(id),
            "Code.kind" => self.well_known.code_kind = Some(id),
            "Span" => self.well_known.span = Some(id),
            "Loc" => self.well_known.loc = Some(id),
            "Loc.of" => self.well_known.loc_of = Some(id),
            "Slice" => self.well_known.slice = Some(id),
            "Range" => self.well_known.range = Some(id),
            "RangeInclusive" => self.well_known.range_inclusive = Some(id),
            "Type.info" => self.well_known.type_info = Some(id),
            "CallingConvention" => self.well_known.calling_convention = Some(id),
            "Target.current" => self.well_known.target_current = Some(id),
            "Target.host" => self.well_known.target_host = Some(id),
            "Target.buildInfo" => self.well_known.target_build_info = Some(id),
            "Target.inComptime" => self.well_known.target_in_comptime = Some(id),
            "Target.hasFeature" => self.well_known.target_has_feature = Some(id),
            "Target.simdLanes" => self.well_known.target_simd_lanes = Some(id),
            "Target.define" => self.well_known.target_define = Some(id),
            "Meta.Package" => self.well_known.meta.package = Some(id),
            "Meta.Declared" => self.well_known.meta.declared = Some(id),
            "Meta.Lowered" => self.well_known.meta.lowered = Some(id),
            "Meta.Missing" => self.well_known.meta.missing = Some(id),
            "Meta.Diagnostic" => self.well_known.meta.diagnostic = Some(id),
            "Meta.Output" => self.well_known.meta.output = Some(id),
            "Meta.Signature" => self.well_known.meta.signature = Some(id),
            "Meta.ParamDecl" => self.well_known.meta.param_decl = Some(id),
            "Meta.Local" => self.well_known.meta.local = Some(id),
            "Meta.CallNode" => self.well_known.meta.call_node = Some(id),
            "Meta.MemberNode" => self.well_known.meta.member_node = Some(id),
            "Meta.AssignNode" => self.well_known.meta.assign_node = Some(id),
            "Meta.BinaryNode" => self.well_known.meta.binary_node = Some(id),
            "Meta.UnaryNode" => self.well_known.meta.unary_node = Some(id),
            "Meta.LiteralNode" => self.well_known.meta.literal_node = Some(id),
            "Meta.NameNode" => self.well_known.meta.name_node = Some(id),
            "Meta.BlockNode" => self.well_known.meta.block_node = Some(id),
            "Meta.OtherNode" => self.well_known.meta.other_node = Some(id),
            "Meta.Ir" => self.well_known.meta.ir = Some(id),
            "Build.Args" => self.well_known.build.args = Some(id),
            "Build.Result" => self.well_known.build.result = Some(id),
            "Build.Artifact" => self.well_known.build.artifact = Some(id),
            "Build.Idle" => self.well_known.build.idle = Some(id),
            _ => {}
        }
        self.bindings.insert(path, id);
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
            UnitId::Entity(e) if key.stage() <= EntityStage::Header as u8 => {
                Some(Key::entity(e, EntityStage::Header, generation))
            }
            UnitId::Entity(e) if key.stage() == EntityStage::Sized as u8 => {
                Some(Key::entity(e, EntityStage::Sized, generation))
            }
            UnitId::Entity(e) if key.stage() == EntityStage::Body as u8 => {
                Some(Key::entity(e, EntityStage::Body, generation))
            }
            // the checked body without its sugar (`desugar`), what lowering reads
            UnitId::Entity(e) if key.stage() == EntityStage::Desugared as u8 => {
                Some(Key::entity(e, EntityStage::Desugared, generation))
            }
            // a computed argument run (section 3): lowered and run by one task
            UnitId::Entity(e) if self.entities.get(e).kind == crate::units::entity::EntityKind::Comptime => {
                Some(Key::entity(e, EntityStage::Runnable, generation))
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
            UnitId::Entity(entity) if producer.stage() == EntityStage::Header as u8 => {
                AnyTask::Header(HeaderTask { entity })
            }
            UnitId::Entity(entity) if producer.stage() == EntityStage::Sized as u8 => {
                AnyTask::Size(SizeTask { entity })
            }
            UnitId::Entity(entity) if producer.stage() == EntityStage::Body as u8 => {
                AnyTask::Check(CheckTask::new(entity))
            }
            UnitId::Entity(entity) if producer.stage() == EntityStage::Desugared as u8 => {
                AnyTask::Desugar(crate::sched::task::DesugarTask { entity })
            }
            UnitId::Entity(entity) if producer.stage() == EntityStage::Runnable as u8 => {
                AnyTask::Run(crate::sched::task::RunTask::new(entity))
            }
            unit => unreachable!("no task makes {unit}"),
        }
    }

    fn step(&mut self, task: &mut AnyTask, cx: &mut Cx<'_>) -> Step {
        task.step(self, cx)
    }

    /// A cycle can't finish: its first member's wait is reported and failed, so the rest finish (with the error type,
    /// or no layout). Headers that need each other (`a :: b`, `b :: a`) depend on themselves; layouts that need each
    /// other are types that contain themselves by value.
    fn quiesce(&mut self, cx: &mut Cx<'_>, _waited: &[Key], cycles: &[Vec<(TaskId, Key)>]) -> bool {
        let mut broke = false;
        for cycle in cycles {
            let Some(&(_, key)) = cycle.first() else { continue };
            let UnitId::Entity(e) = key.unit() else { continue };
            let header = key.stage() == EntityStage::Header as u8;
            if !(header || key.stage() == EntityStage::Sized as u8) || !cx.fail(key) {
                continue;
            }
            let (at, name) = self.name_of(e);
            // traits refining each other in a circle: said as such, with the way around it
            let others: Vec<String> = cycle
                .iter()
                .filter_map(|(_, k)| match k.unit() {
                    UnitId::Entity(o) if o != e && crate::types::traits::is_trait(self.entities.get(o).kind) => Some(self.name_of(o).1),
                    _ => None,
                })
                .collect();
            if header && crate::types::traits::is_trait(self.entities.get(e).kind) && !others.is_empty() {
                let help = "a trait can't refine itself, even through others: move what they share into a trait both refine";
                self.emit(e, |emitter| emitter.error(at, TraitCycle::diag(&name, &others.join("`, `"))).help(help));
            } else if header {
                self.emit(e, |emitter| emitter.error(at, DependsOnItself::diag(&name)));
            } else {
                self.emit(e, |emitter| emitter.error(at, ContainsItself::diag(&name)));
            }
            broke = true;
        }
        broke
    }
}

impl Session {
    /// Where `e`'s name is written, and the name: what a report about the declaration points at.
    pub fn name_of(&self, e: EntityId) -> (TokenIndex, String) {
        let entity = self.entities.get(e);
        let tree = self.sources.tree(entity.file);
        let at = tree
            .token(tree.child(entity.node, 1))
            .unwrap_or_else(|| tree.span(entity.node).start_index());
        (at, self.sources.lexed(entity.file).get_token_text(at).into_owned())
    }

    /// Emits a report about `e`, built against its file's tokens.
    pub fn emit<'a>(
        &'a self,
        e: EntityId,
        build: impl for<'e> FnOnce(&'e Emitter<'e, TokenIndex>) -> DiagnosticBuilder<'e, TokenIndex>,
    ) {
        let tokens = self.sources.lexed(self.entities.get(e).file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&self.consumer, &converter, self.codes.clone());
        build(&emitter).emit().expect("emits");
    }
}

pub struct Frontend {
    pub session: Session,
    pub sched: Scheduler<AnyTask>,
    /// Worker thread count for [`run`](Self::run): `1` = strict deterministic single-threaded, `0` = rayon global pool,
    /// `n >= 2` = pool of `n` threads. Defaults to `0` (parallel waves when >=2 tasks are ready, byte-identical output).
    threads: usize,
}

impl Frontend {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        Frontend {
            session: Session::new(consumer),
            sched: Scheduler::new(),
            threads: 0,
        }
    }

    /// Sets the worker thread count (`1` = single-threaded deterministic, `0` = all cores, `n` = `n` threads).
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads;
    }

    pub fn threads(&self) -> usize {
        self.threads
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
        self.session.trusted_declared = false;
    }

    /// Overrides the compilation target (updating layout rules and default `link_libc` accordingly).
    /// Call before running type-checking or lowering.
    pub fn set_target(&mut self, target: TargetSpec) {
        self.session.build.link_libc = BuildConfig::default_link_libc(&target);
        self.session.rules = Rules::of(&target);
        self.session.build.target = target;
    }

    /// Replaces the full [`BuildConfig`] (updating layout rules from `build.target`).
    pub fn set_build_config(&mut self, build: BuildConfig) {
        self.session.rules = Rules::of(&build.target);
        self.session.build = build;
    }

    /// Registers a compile-time constant queryable via `core.build.define($T, name)`.
    pub fn define(&mut self, name: impl Into<String>, value: crate::comptime::value::CtValue) {
        self.session.build.defines.insert(name.into(), value);
    }

    /// Sets the display/output path of the single generated code-expansion file (default `.dark/expansions.dk`).
    pub fn set_expansion_path(&mut self, path: impl Into<String>) {
        self.session.expansions.set_path(path);
    }

    /// Returns the full generated text of the single code-expansion file (empty when no `Code` expansions ran).
    pub fn expansion_source(&self) -> &str {
        self.session.expansions.text()
    }

    /// Writes the single code-expansion file to disk if any expansions were produced.
    pub fn write_expansion_file(&self) -> io::Result<Option<PathBuf>> {
        self.session.expansions.write_if_non_empty()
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
        self.sched.run_parallel(&mut self.session, roots, self.threads)
    }

    /// Runs `roots` with an explicit thread count (`1` = single-threaded, `0` = rayon global pool, `n` = `n` threads).
    pub fn run_parallel(&mut self, roots: &[Key], threads: usize) -> Outcome {
        self.sched.run_parallel(&mut self.session, roots, threads)
    }

    pub fn key<S: Stage>(&self, unit: UnitId, stage: S) -> Key {
        self.sched.stages().key(unit, stage)
    }
}
