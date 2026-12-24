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
use dark_lang_diagnostics::consumer::{Consumer, ErrorTrackingConsumer};
use dark_lang_diagnostics::errors::diganostic_error::UnknownModule;
use dark_lang_diagnostics::diag_msg;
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
    pub decl: Option<EntityId>,
    pub decl_kind: Option<EntityId>,
    pub decl_of: Option<EntityId>,
    pub decl_name: Option<EntityId>,
    pub decl_ident: Option<EntityId>,
    pub decl_kind_fn: Option<EntityId>,
    pub decl_span: Option<EntityId>,
    pub decl_loc: Option<EntityId>,
    pub decl_doc: Option<EntityId>,
    pub decl_is_public: Option<EntityId>,
    pub decl_module: Option<EntityId>,
    pub decl_is_generic: Option<EntityId>,
    pub decl_params: Option<EntityId>,
    pub decl_repr: Option<EntityId>,
    pub decl_attrs: Option<EntityId>,
    pub decl_code: Option<EntityId>,
    pub decl_align_override: Option<EntityId>,
    pub decl_is_unsafe: Option<EntityId>,
    pub decl_is_pure: Option<EntityId>,
    pub decl_traits: Option<EntityId>,
    pub decl_opted_out: Option<EntityId>,
    pub decl_where_clause: Option<EntityId>,
    pub decl_package: Option<EntityId>,
    pub decl_has: Option<EntityId>,
    pub decl_tag: Option<EntityId>,
    pub package: Option<EntityId>,
    /// `@compiler(Meta.tag)`: what declares a tag.
    pub tag: Option<EntityId>,
    /// `@compiler(Meta.Tag)`: the type of a tag, `Tag(T)`.
    pub tag_type: Option<EntityId>,
    pub declared: Option<EntityId>,
    pub header: Option<EntityId>,
    pub sized: Option<EntityId>,
    pub checked: Option<EntityId>,
    pub change: Option<EntityId>,
    pub member_decl: Option<EntityId>,
    pub event_decl: Vec<EntityId>,
    pub event_value: Vec<EntityId>,
    pub event_type: Vec<EntityId>,
    pub event_info: Vec<EntityId>,
    pub event_members: Vec<EntityId>,
    pub event_sig: Vec<EntityId>,
    pub event_size: Option<EntityId>,
    pub event_align: Option<EntityId>,
    pub event_body: Option<EntityId>,
    pub event_locals: Option<EntityId>,
    pub event_facts: Option<EntityId>,
    pub sig_params_type: Option<EntityId>,
    pub sig_param_names: Option<EntityId>,
    pub body_node_count: Option<EntityId>,
    pub body_code: Option<EntityId>,
    pub body_tree: Option<EntityId>,
    pub body_calls: Option<EntityId>,
    pub body_members: Option<EntityId>,
    pub body_map: Option<EntityId>,
    pub body_map_blocks: Option<EntityId>,
    pub call_node_args: Option<EntityId>,
    pub member_node_name_span: Option<EntityId>,
    pub all_items: Option<EntityId>,
    pub facts_has: Option<EntityId>,
    pub facts_why: Option<EntityId>,
    pub ir_text: Option<EntityId>,
    pub member_name: Option<EntityId>,
    pub member_ident: Option<EntityId>,
    pub member_type: Option<EntityId>,
    pub member_span: Option<EntityId>,
    pub member_offset: Option<EntityId>,
    pub member_doc: Option<EntityId>,
    pub member_is_public: Option<EntityId>,
    pub member_is_using: Option<EntityId>,
    pub member_is_comptime: Option<EntityId>,
    pub member_mode: Option<EntityId>,
    pub member_default_code: Option<EntityId>,
    pub member_discriminant: Option<EntityId>,
    pub member_payload_types: Option<EntityId>,
    pub member_attrs: Option<EntityId>,
    pub member_has: Option<EntityId>,
    pub member_tag: Option<EntityId>,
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
    pub args_list: Option<EntityId>,
    pub result: Option<EntityId>,
    pub result_symbols: Option<EntityId>,
    pub artifact: Option<EntityId>,
    pub artifact_run: Option<EntityId>,
}

/// Compiler bindings for `core.schema` (`Schema`, `FieldSpec`, `Default`, `fieldsOf`, `paramsOf`).
#[derive(Default)]
pub struct SchemaBindings {
    pub schema: Option<EntityId>,
    pub field_spec: Option<EntityId>,
    pub default: Option<EntityId>,
    pub ct_val: Option<EntityId>,
    pub default_of: Option<EntityId>,
    pub empty: Option<EntityId>,
    pub from: Option<EntityId>,
    pub from_pairs: Option<EntityId>,
    pub from_triples: Option<EntityId>,
    pub field: Option<EntityId>,
    pub field_default: Option<EntityId>,
    pub field_default_code: Option<EntityId>,
    pub omit: Option<EntityId>,
    pub pick: Option<EntityId>,
    pub omit_named: Option<EntityId>,
    pub pick_named: Option<EntityId>,
    pub rename: Option<EntityId>,
    pub update: Option<EntityId>,
    pub filter: Option<EntityId>,
    pub map: Option<EntityId>,
    pub concat: Option<EntityId>,
    pub append: Option<EntityId>,
    pub public_only: Option<EntityId>,
    pub partial: Option<EntityId>,
    pub required: Option<EntityId>,
    pub len: Option<EntityId>,
    pub fields: Option<EntityId>,
    pub fields_of: Option<EntityId>,
    pub params_of: Option<EntityId>,
}

/// Cached `@compiler(TokenStream.*)` and `@compiler(Token.*)` bindings.
#[derive(Default)]
pub struct TokenStreamBindings {
    pub token: Option<EntityId>,
    pub token_new: Option<EntityId>,
    pub token_text: Option<EntityId>,
    pub token_kind: Option<EntityId>,
    pub token_spacing: Option<EntityId>,
    pub token_span: Option<EntityId>,
    pub token_semantic: Option<EntityId>,
    pub token_modifier: Option<EntityId>,
    pub token_with_semantic: Option<EntityId>,
    pub token_with_modifier: Option<EntityId>,
    pub token_with_span: Option<EntityId>,
    pub stream: Option<EntityId>,
    pub empty: Option<EntityId>,
    pub lex: Option<EntityId>,
    pub from_code: Option<EntityId>,
    pub from_trees: Option<EntityId>,
    pub trees: Option<EntityId>,
    pub at: Option<EntityId>,
    pub len: Option<EntityId>,
    pub push: Option<EntityId>,
    pub append: Option<EntityId>,
    pub slice: Option<EntityId>,
    pub span: Option<EntityId>,
    pub comments: Option<EntityId>,
    pub all_tokens: Option<EntityId>,
    pub semantic_tokens: Option<EntityId>,
    pub text: Option<EntityId>,
    pub to_code: Option<EntityId>,
}

/// Cached `@compiler(Diag.*)` and `@compiler(Meta.report)` bindings.
#[derive(Default)]
pub struct DiagBindings {
    pub diag: Option<EntityId>,
    pub new: Option<EntityId>,
    pub at: Option<EntityId>,
    pub code: Option<EntityId>,
    pub label: Option<EntityId>,
    pub note: Option<EntityId>,
    pub help: Option<EntityId>,
    pub fix: Option<EntityId>,
    pub emit: Option<EntityId>,
    pub meta_report: Option<EntityId>,
}

/// Cached well-known `@compiler(...)` binding entities so hot paths never hash path strings.
#[derive(Default)]
pub struct WellKnownBindings {
    /// `@compiler(Context)`: a parameter written `Ptr(Context)` is the function's context slot.
    pub context: Option<EntityId>,
    /// `@compiler(Context.current)`: reads the current context, so a program that lowers it has its context passed along.
    pub context_current: Option<EntityId>,
    /// `@compiler(Context.default)`: makes the context an entry point starts with.
    pub context_default: Option<EntityId>,
    /// `@compiler(Context.set)`: makes a context the current one, for what `context = …` is made of.
    pub context_set: Option<EntityId>,
    /// `@compiler(panic)`: the library's `panic`.
    pub panic: Option<EntityId>,
    /// `@compiler(Context.onPanic)`: what `panic` runs the context's handler with.
    pub context_on_panic: Option<EntityId>,
    /// `@compiler(Context.variable)`: the declaration of `context`.
    pub context_variable: Option<EntityId>,
    /// `@compiler(Context.fork)`: makes a block's own copy of the context.
    pub context_fork: Option<EntityId>,
    pub default_int: Option<EntityId>,
    pub default_bool: Option<EntityId>,
    pub default_char: Option<EntityId>,
    pub default_string: Option<EntityId>,
    pub default_float: Option<EntityId>,
    pub default_interp: Option<EntityId>,
    pub char_type: Option<EntityId>,
    pub text: Option<EntityId>,
    pub fixed_array: Option<EntityId>,
    pub fixed_array_as_ptr: Option<EntityId>,
    pub ptr: Option<EntityId>,
    pub view: Option<EntityId>,
    pub access_ty: Option<EntityId>,
    pub safety_ty: Option<EntityId>,
    pub deref: Option<EntityId>,
    pub code: Option<EntityId>,
    pub code_span: Option<EntityId>,
    pub code_text: Option<EntityId>,
    pub code_kind: Option<EntityId>,
    pub code_tokens: Option<EntityId>,
    pub code_parse: Option<EntityId>,
    pub code_statements: Option<EntityId>,
    pub code_nodes: Option<EntityId>,
    pub code_form: Option<EntityId>,
    pub token_stream: TokenStreamBindings,
    pub diag: DiagBindings,
    pub span: Option<EntityId>,
    pub loc: Option<EntityId>,
    pub loc_of: Option<EntityId>,
    pub loc_file: Option<EntityId>,
    pub loc_line: Option<EntityId>,
    pub loc_col: Option<EntityId>,
    pub label_value: Option<EntityId>,
    pub slice: Option<EntityId>,
    pub slice_from_raw: Option<EntityId>,
    pub slice_as_ptr: Option<EntityId>,
    pub slice_len: Option<EntityId>,
    pub range: Option<EntityId>,
    pub range_inclusive: Option<EntityId>,
    pub option: Option<EntityId>,
    pub coroutine: Option<EntityId>,
    pub result: Option<EntityId>,
    pub return_scope: Option<EntityId>,
    pub loop_options: Option<EntityId>,
    pub parallel_options: Option<EntityId>,
    pub vec: Option<EntityId>,
    pub vec_from_slice: Option<EntityId>,
    pub tensor: Option<EntityId>,
    pub tensor_from_slice: Option<EntityId>,
    pub dict: Option<EntityId>,
    pub dict_new: Option<EntityId>,
    pub dict_insert: Option<EntityId>,
    pub key_path: Option<EntityId>,
    pub key_path_name: Option<EntityId>,
    pub key_path_path: Option<EntityId>,
    pub key_path_info: Option<EntityId>,
    pub key_path_offset_of: Option<EntityId>,
    pub field_path: Option<EntityId>,
    pub field_path_name: Option<EntityId>,
    pub field_path_path: Option<EntityId>,
    pub field_path_info: Option<EntityId>,
    pub member_path: Option<EntityId>,
    pub member_path_name: Option<EntityId>,
    pub case_path: Option<EntityId>,
    pub case_path_name: Option<EntityId>,
    pub case_path_extract: Option<EntityId>,
    pub case_path_embed: Option<EntityId>,
    pub vtable: Option<EntityId>,
    pub vtable_size: Option<EntityId>,
    pub vtable_align: Option<EntityId>,
    pub vtable_info: Option<EntityId>,
    /// `@compiler(Ptr.deref)`: what `p.*` of a `Ptr` is; the address of what it gives is `p` itself.
    pub ptr_deref: Option<EntityId>,
    pub ptr_of: Option<EntityId>,
    pub mem_forget: Option<EntityId>,
    pub any_view_ty: Option<EntityId>,
    pub any_view: Option<EntityId>,
    pub any_view_of: Option<EntityId>,
    pub any_drop_thunk: Option<EntityId>,
    /// `mem.dropFn($T)`: the function that drops a `T` through a pointer.
    pub drop_fn: Option<EntityId>,
    pub member_ident: Option<EntityId>,
    pub variant_ident: Option<EntityId>,
    /// `satisfies(T, Trait)`: whether `T` satisfies `Trait`, asked by code running at compile time (`core.base`).
    pub satisfies: Option<EntityId>,
    /// `hasOp(T, op, Rhs)`: whether operator `op` is defined for `(T)` or `(T, Rhs)` (`core.ops`).
    pub has_op: Option<EntityId>,
    /// `record.asType()`: the type a record pointer stands for (`core.reflection`).
    pub type_of_record: Option<EntityId>,
    pub param_ident: Option<EntityId>,
    pub ident_text: Option<EntityId>,
    pub type_fn_params: Option<EntityId>,
    pub type_fn_result: Option<EntityId>,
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
    pub dyn_ty: Option<EntityId>,
    pub default_dyn: Option<EntityId>,
    pub move_trait: Option<EntityId>,
    pub copy_trait: Option<EntityId>,
    pub clone_trait: Option<EntityId>,
    pub send_trait: Option<EntityId>,
    pub sync_trait: Option<EntityId>,
    /// `@compiler(Default)`: the `Default` trait.
    pub default_trait: Option<EntityId>,
    /// `@compiler(DynamicMember)`: marker trait enabling `getMember` / `setMember` compile-time member hooks.
    pub dynamic_member: Option<EntityId>,
    /// `@compiler(Default.canAuto)`: comptime predicate whether `T` gets automatic structural `Default`.
    pub default_can_auto: Option<EntityId>,
    /// `@compiler(Default.isTrivialZero)`: comptime predicate whether `T`'s auto `Default` is all-zero bytes (`memset(0)`).
    pub default_is_zero: Option<EntityId>,
    pub type_info: Option<EntityId>,
    pub type_kind: Option<EntityId>,
    pub align_ty: Option<EntityId>,
    pub float_format: Option<EntityId>,
    pub calling_convention: Option<EntityId>,
    pub target_current: Option<EntityId>,
    pub target_host: Option<EntityId>,
    pub target_build_info: Option<EntityId>,
    pub target_in_comptime: Option<EntityId>,
    pub target_has_feature: Option<EntityId>,
    pub target_simd_lanes: Option<EntityId>,
    pub target_define: Option<EntityId>,
    pub fmt_writer: Option<EntityId>,
    pub fmt_format: Option<EntityId>,
    pub fmt_text_align: Option<EntityId>,
    pub fmt_sign: Option<EntityId>,
    pub fmt_style: Option<EntityId>,
    pub fmt_debug_fields: Option<EntityId>,
    pub uninit: Option<EntityId>,
    pub uninit_as_out_slice: Option<EntityId>,
    /// `@compiler(Gpu.launch)`: kernel launch overloads in `std.gpu`.
    pub gpu_launch: Vec<EntityId>,
    /// `@compiler(Gpu.launchAsync)`: async kernel launch overloads returning `gpu.Token`.
    pub gpu_launch_async: Vec<EntityId>,
    /// `@compiler(Gpu.run)`: GPU execution scope wrapper in `std.gpu`.
    pub gpu_run: Option<EntityId>,
    /// `@compiler(Gpu.rt.*)`: AOT/JIT GPU runtime hooks in `std.gpu.rt` (`(entity, runtime_symbol)`).
    pub gpu_rt: Vec<(EntityId, &'static str)>,
    /// `@compiler(Tensor.view)`: N-D `memref.view` builder in `std.core.tensor`.
    pub tensor_view: Option<EntityId>,
    pub meta: MetaBindings,
    pub build: BuildBindings,
    pub schema: SchemaBindings,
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

/// Captured-variable metadata recorded by `check::modes` for each closure (`(owner_entity, closure_node)`),
/// used by `traits` (`Send`/`Sync` auto-trait derivation) and `Sizer` (`Type::SomeFn` layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosureCaptureMeta {
    pub ty: crate::ids::TypeId,
    /// `true` for `ByValue` (owned/moved or `CLOSURE_ESCAPE_COPY` copy), `false` for `InBorrow`/`InoutBorrow`.
    pub by_val: bool,
    /// `true` for `InoutBorrow`.
    pub is_mut: bool,
}

pub struct Session {
    pub stores: Arc<SharedValueStores>,
    pub common: CommonIds,
    /// Pre-interned parser keywords and operator spellings (built once per session).
    pub words: Words,
    pub consumer: Arc<dyn Consumer>,
    /// `consumer`, remembering whether an error went through it.
    pub errors: Arc<ErrorTrackingConsumer>,
    /// Failed header imports of files nothing has reached yet (see [`Session::report_held_imports`]).
    pub(crate) held_imports: Vec<(FileId, Vec<(TokenIndex, String)>)>,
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
    /// Cross-thread shared L2 cache for trait satisfaction, extension `where` clauses, and inferred assocs.
    pub trait_cache: crate::types::traits::TraitCache,
    /// Cached module lookups, extension methods, and solved generic signatures (arch section 9).
    pub check_caches: CheckCaches,
    /// Per-`TypeId` cached hot `TypeInfo` summaries (`size`, `align`, `kind`, `flags`, `bits`, `lanes`, `format`, `id`).
    pub type_summaries: crate::types::layout::TypeSummaryCache,
    /// Per-`TypeId` cached compile-time `TypeDetail` `CtValue` trees (`T.Info.detail`, `.record()`, `.variants()`).
    pub type_detail_ct: dark_lang_adt::map::ConcurrentMap<crate::ids::TypeId, Option<crate::comptime::value::CtValue>>,
    /// Per-record `EntityId` map of `field_name -> CST NodeId`, avoiding O(N^2) CST scans during `#for` reflection.
    pub member_field_nodes: dark_lang_adt::map::ConcurrentMap<
        EntityId,
        Arc<FastMap<dark_lang_common::value_store::IdentifierId, crate::syntax::NodeId>>,
    >,
    /// Cached `Member.doc()` / `Member.defaultValue(F)` / `Member.tag(T)` `CtValue` results.
    pub member_meta_ct: dark_lang_adt::map::ConcurrentMap<crate::types::tags::MemberMetaKey, crate::comptime::value::CtValue>,
    /// Cross-thread session cache for `Sizer::ir` and `Sizer::enum_layout_of`.
    pub layout_caches: crate::types::layout::LayoutCaches,
    /// Captured-variable metadata per `(owner_entity, Option<closure_node>)` for `Type::SomeFn` layout and `Send`/`Sync`.
    pub closure_captures: dark_lang_adt::map::ConcurrentMap<(EntityId, Option<crate::syntax::NodeId>), Arc<[ClosureCaptureMeta]>>,
    /// Concrete inferred return type for functions declared with opaque `-> some Trait`.
    pub opaque_returns: dark_lang_adt::map::ConcurrentMap<EntityId, crate::ids::TypeId>,
    /// The places a compile-time problem was reported at: each is reported once.
    pub reported: FastSet<(FileId, TokenIndex)>,
    /// Deduplication hashes for user-emitted compile-time `Diag`s (so retries never duplicate
    /// while distinct diagnostics from the same macro call are all preserved).
    pub reported_custom: FastSet<u64>,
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
    pub run_errors: FastMap<EntityId, String>,
    /// Pure compile-time calls already run, by what they call and with what (section 3): one run each.
    pub comptime_cache: FastMap<crate::comptime::run::CallKey, crate::comptime::value::CtValue>,
    /// How many compile-time runs the VM made (a cached call makes none).
    pub comptime_runs: u64,
    /// Whether code lowered for the compile-time VM has read the context: every entry there sets one from then on.
    pub context_read_at_compile_time: std::sync::atomic::AtomicBool,
    /// Cached `use @c(...)` Clang-imported synthetic Dark modules keyed by import spec.
    pub c_imports: std::sync::Mutex<FastMap<dark_lang_clang_import::CImportSpec, FileId>>,
    /// Monotonic counter incremented whenever any module is loaded into the session VM (invalidates `LowerSession` reuse).
    pub vm_epoch: u64,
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
    /// Imports may run `swiftc` ([`Frontend::allow_foreign_builds`]).
    build_foreign: bool,
    /// Lazy side cache of extracted documentation (empty on normal builds).
    pub docs: crate::doc::DocCache,
    /// Single Jai-style generated code-expansion file collecting all compile-time `Code` expansions.
    pub expansions: crate::comptime::expansion::ExpansionFile,
    /// Cached concrete field lists for generic structs with deferred `..Schema` field splices.
    pub record_splices: dark_lang_adt::map::ConcurrentMap<(EntityId, Box<[crate::comptime::value::CtValue]>), Arc<[crate::types::header::Field]>>,
    /// Set once any file in the session declares a `@drop(.explicit)` method; enables O(1) bypass of
    /// linear-type checks on programs with zero linear types.
    pub has_any_explicit_drop: std::sync::atomic::AtomicBool,
    /// Cross-caller cache of monomorphized generic linear checks `(callee, subst) -> errors`.
    pub(crate) linear_inst_cache: dark_lang_adt::map::ConcurrentMap<
        (EntityId, crate::check::modes::LinearSubst),
        Arc<[crate::check::modes::LinearInstError]>,
    >,
}

impl Session {
    pub fn new(consumer: Arc<dyn Consumer>) -> Self {
        let errors = Arc::new(ErrorTrackingConsumer::new(consumer));
        let consumer: Arc<dyn Consumer> = errors.clone();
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
            errors,
            held_imports: Vec::new(),
            codes: dark_lang_diagnostics::code_registry(),
            sources: Sources::new(),
            workspace: Workspace::default(),
            forms: None,
            vm,
            entities: Entities::default(),
            types: TypeTable::new(),
            memo: CallMemo::default(),
            trait_cache: crate::types::traits::TraitCache::default(),
            check_caches: CheckCaches::default(),
            type_summaries: crate::types::layout::TypeSummaryCache::default(),
            type_detail_ct: dark_lang_adt::map::ConcurrentMap::default(),
            member_field_nodes: dark_lang_adt::map::ConcurrentMap::default(),
            member_meta_ct: dark_lang_adt::map::ConcurrentMap::default(),
            layout_caches: crate::types::layout::LayoutCaches::default(),
            closure_captures: dark_lang_adt::map::ConcurrentMap::default(),
            opaque_returns: dark_lang_adt::map::ConcurrentMap::default(),
            reported: FastSet::default(),
            reported_custom: FastSet::default(),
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
            run_errors: FastMap::default(),
            comptime_cache: FastMap::default(),
            comptime_runs: 0,
            context_read_at_compile_time: Default::default(),
            build_foreign: false,
            c_imports: std::sync::Mutex::new(FastMap::default()),
            vm_epoch: 0,
            docs: crate::doc::DocCache::default(),
            expansions: crate::comptime::expansion::ExpansionFile::default(),
            record_splices: dark_lang_adt::map::ConcurrentMap::default(),
            has_any_explicit_drop: std::sync::atomic::AtomicBool::new(false),
            linear_inst_cache: dark_lang_adt::map::ConcurrentMap::default(),
        }
    }

    /// Imports a C header specification via Clang (cached session-wide) and registers the
    /// generated Dark bindings as a synthetic module `FileId` in `package`.
    pub(crate) fn resolve_c_import(
        &self,
        stages: &crate::units::Stages,
        package: PackageId,
        mut spec: dark_lang_clang_import::CImportSpec,
    ) -> Result<FileId, String> {
        spec.build_foreign = self.build_foreign;
        let target = self.build.target.triple.llvm_string();
        if target != self.build.host.triple.llvm_string() {
            spec.target = Some(target);
        }
        let mut cache = self.c_imports.lock().expect("c_imports mutex");
        if let Some(&existing) = cache.get(&spec) {
            return Ok(existing);
        }
        let dark_src = dark_lang_clang_import::import_c_to_dark(&spec)?;
        let mod_idx = cache.len();
        let name = format!("__c_import_{mod_idx}.dk");
        let source = Arc::new(SourceManager::from_string(&name, dark_src));
        let id = stages.add_file();
        self.sources.insert(id, package, &name, source);
        cache.insert(spec, id);
        Ok(id)
    }

    /// Resolves the concrete field list of `entity` instantiated with `args` (expanding any deferred
    /// generic `..Schema` splices once and caching them in `self.record_splices`).
    pub fn resolve_record_fields_cached<'a>(
        &'a self,
        stages: &crate::units::Stages,
        entity: EntityId,
        args: &[crate::comptime::value::CtValue],
        h: &'a crate::types::header::RecordHeader,
    ) -> Result<std::borrow::Cow<'a, [crate::types::header::Field]>, crate::comptime::fold::Stop> {
        let has_dependent = h
            .fields
            .iter()
            .any(|f| matches!(self.types.get(f.ty), crate::types::ty::Type::Dependent { .. }));
        if h.splices.is_empty() && !has_dependent {
            return Ok(std::borrow::Cow::Borrowed(&h.fields));
        }
        let key = (entity, args.to_vec().into_boxed_slice());
        if let Some(cached) = self.record_splices.get(&key) {
            return Ok(std::borrow::Cow::Owned(cached.to_vec()));
        }
        let entity_file = self.entities.get(entity).file;
        let mut folder = crate::comptime::fold::Folder::new(self, stages);
        let resolved = folder.resolve_record_fields(entity, args, entity_file, h)?;
        let arc: Arc<[crate::types::header::Field]> = Arc::from(resolved.clone());
        self.record_splices.insert(key, arc);
        Ok(std::borrow::Cow::Owned(resolved))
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

    /// Resolves `std.collections.vec.Vec` (from `well_known.vec`, or from `std.collections.vec`'s declared scope when `std` isn't trusted).
    pub fn vec_entity(&self) -> Option<EntityId> {
        if let Some(e) = self.well_known.vec {
            return Some(e);
        }
        let std_pkg = self.sources.package_named("std")?;
        let vec_file = self.sources.module(std_pkg, "collections.vec")?;
        let scope = self.sources.get(vec_file).scope.get()?;
        let ids = scope.get(self.common.vec_type);
        (ids.len() == 1).then(|| ids[0])
    }

    /// Resolves `std.collections.dict.Dict` (from `well_known.dict`, or from `std.collections.dict`'s declared scope when `std` isn't trusted).
    pub fn dict_entity(&self) -> Option<EntityId> {
        if let Some(e) = self.well_known.dict {
            return Some(e);
        }
        let std_pkg = self.sources.package_named("std")?;
        let dict_file = self.sources.module(std_pkg, "collections.dict")?;
        let scope = self.sources.get(dict_file).scope.get()?;
        let ids = scope.get(self.common.dict_type);
        (ids.len() == 1).then(|| ids[0])
    }

    /// Looks up a method entity by name in a `std` module's extensions (fallback when `std` isn't trusted).
    fn std_extension_method(&self, module: &str, method_name: &str) -> Option<EntityId> {
        let std_pkg = self.sources.package_named("std")?;
        let file = self.sources.module(std_pkg, module)?;
        let scope = self.sources.get(file).scope.get()?;
        let wanted = self.stores.identifiers().intern(method_name);
        for (_, members) in scope.extensions() {
            for &(name, id) in members {
                if name == wanted {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Resolves `std.collections.vec.Vec.fromSlice`.
    pub fn vec_from_slice_entity(&self) -> Option<EntityId> {
        self.well_known
            .vec_from_slice
            .or_else(|| self.std_extension_method("collections.vec", "fromSlice"))
    }

    /// Resolves `std.tensor.Tensor`.
    pub fn tensor_entity(&self) -> Option<EntityId> {
        self.well_known.tensor
    }

    /// Resolves `std.tensor.Tensor.fromSlice`.
    pub fn tensor_from_slice_entity(&self) -> Option<EntityId> {
        self.well_known
            .tensor_from_slice
            .or_else(|| self.std_extension_method("tensor", "fromSlice"))
    }

    /// Resolves `std.collections.dict.Dict.new`.
    pub fn dict_new_entity(&self) -> Option<EntityId> {
        self.well_known
            .dict_new
            .or_else(|| self.std_extension_method("collections.dict", "new"))
    }

    /// Resolves `std.collections.dict.Dict.withCapacity`.
    pub fn dict_with_capacity_entity(&self) -> Option<EntityId> {
        self.std_extension_method("collections.dict", "withCapacity")
    }

    /// Resolves `std.collections.dict.Dict.insert`.
    pub fn dict_insert_entity(&self) -> Option<EntityId> {
        self.well_known
            .dict_insert
            .or_else(|| self.std_extension_method("collections.dict", "insert"))
    }

    /// `f` is `@borrows(self)` in a blanket `extend $T`: its result points into `self` (an adapter holding its
    /// source, which may be a value that can't be copied), so `self` has to be the caller's own value and not a copy
    /// made for the call. (A call names the generic `f`, so this is not asked of each `T`; an address suits them all.)
    fn borrows_a_generic_receiver(&self, f: EntityId) -> bool {
        use crate::types::header::{FromTarget, Header, Mode};
        let Some(Header::Function(h)) = self.entities.header(f) else { return false };
        let receiver = h.params.first().is_some_and(|p| {
            p.name == self.common.self_ && matches!(p.mode, Mode::Default | Mode::In)
        });
        if !receiver || !h.has_explicit_result_from || !h.result_from.contains(&FromTarget::Param(0)) {
            return false;
        }
        let Some(owner) = self.entities.get(f).owner else { return false };
        let Some(Header::Extension { target, .. }) = self.entities.header(owner) else { return false };
        matches!(self.types.get(*target), crate::types::ty::Type::Param { .. })
    }

    /// True when `f` borrows a generic receiver, or is `FixedArray.asPtr`, a view-returning method on `FixedArray`
    /// (such as `asSlice`),
    /// or an `asView` witness on an extension conforming to `core.view.View`.
    /// Its `self` parameter is always passed by pointer so views over inline values never dangle.
    pub fn is_view_receiver_by_ptr(&self, f: EntityId) -> bool {
        if Some(f) == self.well_known.fixed_array_as_ptr {
            return true;
        }
        if self.borrows_a_generic_receiver(f) {
            return true;
        }
        let ent = self.entities.get(f);
        let Some(ext) = ent.owner else { return false };
        let Some(crate::types::header::Header::Extension { target, traits, .. }) =
            self.entities.header(ext)
        else {
            return false;
        };
        if matches!(
            self.types.get(*target),
            crate::types::ty::Type::Nominal { entity, .. }
                if Some(*entity) == self.well_known.fixed_array
        ) && let Some(crate::types::header::Header::Function(h)) = self.entities.header(f)
            && h.result
                .is_some_and(|r| crate::types::header::is_view_type(self, r))
        {
            return true;
        }
        if ent.name != Some(self.common.as_view) {
            return false;
        }
        traits.iter().any(|&tr| {
            matches!(
                self.types.get(tr),
                crate::types::ty::Type::Nominal { entity, .. }
                    if Some(*entity) == self.well_known.view
            )
        })
    }

    /// Resolves the nominal struct/enum entity extended by `method_id`'s enclosing `extend T(...) { ... }` block,
    /// using the file's already-populated `Declared` scope (O(1), zero header evaluation).
    fn extend_target_entity(&self, method_id: EntityId) -> Option<EntityId> {
        let ent = self.entities.get(method_id);
        let ext_id = ent.owner?;
        let ext = self.entities.get(ext_id);
        let tree = self.sources.tree(ext.file);
        let tokens = self.sources.lexed(ext.file);
        let mut target = tree.child(ext.node, 0);
        if tree.kind(target) == crate::syntax::NodeKind::Call {
            target = tree.child(target, 0);
        }
        if tree.kind(target) != crate::syntax::NodeKind::Name {
            return None;
        }
        let at = tree.token(target)?;
        let name = tokens.get_identifier(at);
        let scope = self.sources.get(ext.file).scope.get()?;
        let ids = scope.get(name);
        (ids.len() == 1).then(|| ids[0])
    }

    /// Whether a parameter written with the type `ty` is the context slot: `Ptr(Context)`, spelled so. A `Context`
    /// passed as data is passed as a `Context`, and a `Ptr($T)` that happens to be given one is not the slot.
    pub(crate) fn is_context_slot(&self, ty: crate::ids::TypeId) -> bool {
        use crate::types::ty::Type;
        let Type::Nominal { entity, args } = self.types.get(ty) else { return false };
        if Some(*entity) != self.well_known.ptr {
            return false;
        }
        let Some(crate::comptime::value::CtValue::Type(to)) = args.first() else { return false };
        matches!(self.types.get(*to), Type::Nominal { entity, .. } if Some(*entity) == self.well_known.context)
    }

    /// Effective return type of function `f`: its written return type, its inferred `-> some Trait` return type,
    /// or `()` when omitted.
    #[inline]
    pub fn fn_result(&self, f: EntityId, h: &crate::types::header::FnHeader) -> crate::ids::TypeId {
        h.result
            .or_else(|| {
                if h.result_bound.is_some() {
                    self.opaque_returns.get(&f).map(|r| *r)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| self.types.unit())
    }

    /// The type `Context`, and `Ptr(Context)`.
    pub(crate) fn context_types(&self) -> Option<(crate::ids::TypeId, crate::ids::TypeId)> {
        use crate::types::ty::Type;
        let context = self.types.intern(Type::Nominal { entity: self.well_known.context?, args: Default::default() });
        let args = [crate::comptime::value::CtValue::Type(context)];
        let ptr = self.types.intern(Type::Nominal { entity: self.well_known.ptr?, args: args.into_iter().collect() });
        Some((context, ptr))
    }

    pub(crate) fn register_binding(&mut self, path: String, id: EntityId) {
        if path == "Gpu.launch" {
            if !self.well_known.gpu_launch.contains(&id) {
                self.well_known.gpu_launch.push(id);
            }
            self.bindings.entry(path).or_insert(id);
            return;
        }
        if path == "Gpu.launchAsync" {
            if !self.well_known.gpu_launch_async.contains(&id) {
                self.well_known.gpu_launch_async.push(id);
            }
            if !self.well_known.gpu_launch.contains(&id) {
                self.well_known.gpu_launch.push(id);
            }
            self.bindings.entry(path).or_insert(id);
            return;
        }
        if matches!(
            path.as_str(),
            "Meta.decl" | "Meta.value" | "Meta.type" | "Meta.info" | "Meta.members" | "Meta.sig"
        ) {
            let list = match path.as_str() {
                "Meta.decl" => &mut self.well_known.meta.event_decl,
                "Meta.value" => &mut self.well_known.meta.event_value,
                "Meta.type" => &mut self.well_known.meta.event_type,
                "Meta.info" => &mut self.well_known.meta.event_info,
                "Meta.members" => &mut self.well_known.meta.event_members,
                "Meta.sig" => &mut self.well_known.meta.event_sig,
                _ => unreachable!(),
            };
            if !list.contains(&id) {
                list.push(id);
            }
            self.bindings.entry(path).or_insert(id);
            return;
        }
        if self.bindings.contains_key(&path) {
            return;
        }
        match path.as_str() {
            "Literal.default.int" => self.well_known.default_int = Some(id),
            "Literal.default.bool" => self.well_known.default_bool = Some(id),
            "Literal.default.char" => self.well_known.default_char = Some(id),
            "Literal.default.string" => self.well_known.default_string = Some(id),
            "Literal.default.float" => self.well_known.default_float = Some(id),
            "Literal.default.interp" => self.well_known.default_interp = Some(id),
            "Char" => self.well_known.char_type = Some(id),
            "Context" => self.well_known.context = Some(id),
            "Context.current" => self.well_known.context_current = Some(id),
            "Context.default" => self.well_known.context_default = Some(id),
            "Context.set" => self.well_known.context_set = Some(id),
            "panic" => self.well_known.panic = Some(id),
            "Context.onPanic" => self.well_known.context_on_panic = Some(id),
            "Context.variable" => self.well_known.context_variable = Some(id),
            "Context.fork" => self.well_known.context_fork = Some(id),
            "Interp.Text" => self.well_known.text = Some(id),
            "Interp.writeTo" => {
                if self.well_known.text.is_none() {
                    self.well_known.text = self.extend_target_entity(id);
                }
            }
            "Fmt.Writer" => self.well_known.fmt_writer = Some(id),
            "Fmt.Format" => self.well_known.fmt_format = Some(id),
            "Fmt.TextAlign" => self.well_known.fmt_text_align = Some(id),
            "Fmt.Sign" => self.well_known.fmt_sign = Some(id),
            "Fmt.Style" => self.well_known.fmt_style = Some(id),
            "Fmt.debugFields" => self.well_known.fmt_debug_fields = Some(id),
            "Uninit" => self.well_known.uninit = Some(id),
            "Uninit.asOutSlice" => self.well_known.uninit_as_out_slice = Some(id),
            "Gpu.run" => self.well_known.gpu_run = Some(id),
            hook @ ("Gpu.rt.launch"
            | "Gpu.rt.alloc"
            | "Gpu.rt.dealloc"
            | "Gpu.rt.memcpy"
            | "Gpu.rt.wait"
            | "Gpu.rt.waitOn"
            | "Gpu.rt.isReady"
            | "Gpu.rt.createStream"
            | "Gpu.rt.destroyStream"
            | "Gpu.rt.deviceCount"
            | "Gpu.rt.deviceProp"
            | "Gpu.rt.deviceName"
            | "Gpu.rt.gemm"
            | "Gpu.rt.gemv"
            | "Gpu.rt.gemmBatched") => {
                let sym = match hook {
                    "Gpu.rt.launch" => "__dark_gpu_launch",
                    "Gpu.rt.alloc" => "__dark_gpu_alloc",
                    "Gpu.rt.dealloc" => "__dark_gpu_dealloc",
                    "Gpu.rt.memcpy" => "__dark_gpu_memcpy",
                    "Gpu.rt.wait" => "__dark_gpu_wait",
                    "Gpu.rt.waitOn" => "__dark_gpu_wait_on",
                    "Gpu.rt.isReady" => "__dark_gpu_is_ready",
                    "Gpu.rt.createStream" => "__dark_gpu_create_stream",
                    "Gpu.rt.destroyStream" => "__dark_gpu_destroy_stream",
                    "Gpu.rt.deviceCount" => "__dark_gpu_device_count",
                    "Gpu.rt.deviceProp" => "__dark_gpu_device_prop",
                    "Gpu.rt.deviceName" => "__dark_gpu_device_name",
                    "Gpu.rt.gemm" => "__dark_gpu_gemm",
                    "Gpu.rt.gemv" => "__dark_gpu_gemv",
                    "Gpu.rt.gemmBatched" => "__dark_gpu_gemm_batched",
                    _ => unreachable!(),
                };
                if !self.well_known.gpu_rt.iter().any(|&(e, _)| e == id) {
                    self.well_known.gpu_rt.push((id, sym));
                }
            }
            "Tensor.view" => self.well_known.tensor_view = Some(id),
            "Option" => self.well_known.option = Some(id),
            "Coroutine" => self.well_known.coroutine = Some(id),
            "Result" => self.well_known.result = Some(id),
            "Return" => self.well_known.return_scope = Some(id),
            "LoopOptions" => self.well_known.loop_options = Some(id),
            "ParallelOptions" => self.well_known.parallel_options = Some(id),
            "Vec" => self.well_known.vec = Some(id),
            "Vec.new" => {
                if self.well_known.vec.is_none() {
                    self.well_known.vec = self.extend_target_entity(id);
                }
            }
            "Vec.fromSlice" => {
                self.well_known.vec_from_slice = Some(id);
                if self.well_known.vec.is_none() {
                    self.well_known.vec = self.extend_target_entity(id);
                }
            }
            "Tensor" => self.well_known.tensor = Some(id),
            "Tensor.fromSlice" => {
                self.well_known.tensor_from_slice = Some(id);
                if self.well_known.tensor.is_none() {
                    self.well_known.tensor = self.extend_target_entity(id);
                }
            }
            "Dict" => self.well_known.dict = Some(id),
            "Dict.new" => {
                self.well_known.dict_new = Some(id);
                if self.well_known.dict.is_none() {
                    self.well_known.dict = self.extend_target_entity(id);
                }
            }
            "Dict.insert" => {
                self.well_known.dict_insert = Some(id);
                if self.well_known.dict.is_none() {
                    self.well_known.dict = self.extend_target_entity(id);
                }
            }
            "KeyPath" => self.well_known.key_path = Some(id),
            "KeyPath.name" => {
                self.well_known.key_path_name = Some(id);
                if self.well_known.key_path.is_none() {
                    self.well_known.key_path = self.extend_target_entity(id);
                }
            }
            "KeyPath.path" => self.well_known.key_path_path = Some(id),
            "KeyPath.info" => self.well_known.key_path_info = Some(id),
            "KeyPath.offsetOf" => self.well_known.key_path_offset_of = Some(id),
            "FieldPath" => self.well_known.field_path = Some(id),
            "FieldPath.name" => {
                self.well_known.field_path_name = Some(id);
                if self.well_known.field_path.is_none() {
                    self.well_known.field_path = self.extend_target_entity(id);
                }
            }
            "FieldPath.path" => self.well_known.field_path_path = Some(id),
            "FieldPath.info" => self.well_known.field_path_info = Some(id),
            "Schema" => self.well_known.schema.schema = Some(id),
            "Schema.FieldSpec" => self.well_known.schema.field_spec = Some(id),
            "Schema.Default" => self.well_known.schema.default = Some(id),
            "Schema.CtVal" => self.well_known.schema.ct_val = Some(id),
            "Schema.Default.of" => {
                self.well_known.schema.default_of = Some(id);
                if self.well_known.schema.default.is_none() {
                    self.well_known.schema.default = self.extend_target_entity(id);
                }
            }
            "Schema.empty" => {
                self.well_known.schema.empty = Some(id);
                if self.well_known.schema.schema.is_none() {
                    self.well_known.schema.schema = self.extend_target_entity(id);
                }
            }
            "Schema.from" => self.well_known.schema.from = Some(id),
            "Schema.fromPairs" => self.well_known.schema.from_pairs = Some(id),
            "Schema.fromTriples" => self.well_known.schema.from_triples = Some(id),
            "Schema.field" => self.well_known.schema.field = Some(id),
            "Schema.fieldDefault" => self.well_known.schema.field_default = Some(id),
            "Schema.fieldDefaultCode" => self.well_known.schema.field_default_code = Some(id),
            "Schema.omit" => self.well_known.schema.omit = Some(id),
            "Schema.pick" => self.well_known.schema.pick = Some(id),
            "Schema.omitNamed" => self.well_known.schema.omit_named = Some(id),
            "Schema.pickNamed" => self.well_known.schema.pick_named = Some(id),
            "Schema.rename" => self.well_known.schema.rename = Some(id),
            "Schema.update" => self.well_known.schema.update = Some(id),
            "Schema.filter" => self.well_known.schema.filter = Some(id),
            "Schema.map" => self.well_known.schema.map = Some(id),
            "Schema.concat" => self.well_known.schema.concat = Some(id),
            "Schema.append" => self.well_known.schema.append = Some(id),
            "Schema.publicOnly" => self.well_known.schema.public_only = Some(id),
            "Schema.partial" => self.well_known.schema.partial = Some(id),
            "Schema.required" => self.well_known.schema.required = Some(id),
            "Schema.len" => self.well_known.schema.len = Some(id),
            "Schema.fields" => self.well_known.schema.fields = Some(id),
            "Schema.fieldsOf" => self.well_known.schema.fields_of = Some(id),
            "Schema.paramsOf" => self.well_known.schema.params_of = Some(id),
            "MemberPath" => self.well_known.member_path = Some(id),
            "MemberPath.name" => {
                self.well_known.member_path_name = Some(id);
                if self.well_known.member_path.is_none() {
                    self.well_known.member_path = self.extend_target_entity(id);
                }
            }
            "CasePath" => self.well_known.case_path = Some(id),
            "CasePath.name" => {
                self.well_known.case_path_name = Some(id);
                if self.well_known.case_path.is_none() {
                    self.well_known.case_path = self.extend_target_entity(id);
                }
            }
            "CasePath.extract" => self.well_known.case_path_extract = Some(id),
            "CasePath.embed" => self.well_known.case_path_embed = Some(id),
            "VTable" => self.well_known.vtable = Some(id),
            "VTable.size" => {
                self.well_known.vtable_size = Some(id);
                if self.well_known.vtable.is_none() {
                    self.well_known.vtable = self.extend_target_entity(id);
                }
            }
            "VTable.align" => self.well_known.vtable_align = Some(id),
            "VTable.info" => self.well_known.vtable_info = Some(id),
            "Ptr.of" => self.well_known.ptr_of = Some(id),
            "Ptr.deref" => self.well_known.ptr_deref = Some(id),
            "mem.forget" => self.well_known.mem_forget = Some(id),
            "AnyView" => self.well_known.any_view_ty = Some(id),
            "Any.view" => self.well_known.any_view = Some(id),
            "AnyView.of" => {
                self.well_known.any_view_of = Some(id);
                if self.well_known.any_view_ty.is_none() {
                    self.well_known.any_view_ty = self.extend_target_entity(id);
                }
            }
            "Any.dropThunk" => self.well_known.any_drop_thunk = Some(id),
            "mem.dropFn" => self.well_known.drop_fn = Some(id),
            "Member.ident" => self.well_known.member_ident = Some(id),
            "Variant.ident" => self.well_known.variant_ident = Some(id),
            "Type.satisfies" => self.well_known.satisfies = Some(id),
            "Ops.hasOp" => self.well_known.has_op = Some(id),
            "Type.ofRecord" => self.well_known.type_of_record = Some(id),
            "Param.ident" => self.well_known.param_ident = Some(id),
            "Ident.text" => self.well_known.ident_text = Some(id),
            "Type.fn_params" => self.well_known.type_fn_params = Some(id),
            "Type.fn_result" => self.well_known.type_fn_result = Some(id),
            "Witness" => self.well_known.witness = Some(id),
            "Witness.vtable" => {
                self.well_known.witness_vtable = Some(id);
                if self.well_known.witness.is_none() {
                    self.well_known.witness = self.extend_target_entity(id);
                }
            }
            "Witness.method" => self.well_known.witness_method = Some(id),
            "Witness.fieldOffset" => self.well_known.witness_field_offset = Some(id),
            "Witness.size" => self.well_known.witness_size = Some(id),
            "Witness.align" => self.well_known.witness_align = Some(id),
            "Witness.dropFn" => self.well_known.witness_drop_fn = Some(id),
            "Dyn.fromBorrowed" => self.well_known.dyn_from_borrowed = Some(id),
            "Dyn.fromOwned" => self.well_known.dyn_from_owned = Some(id),
            "Dyn.dispatch" => self.well_known.dyn_dispatch = Some(id),
            "Dyn" => self.well_known.dyn_ty = Some(id),
            "Dyn.default" => self.well_known.default_dyn = Some(id),
            "Move" => self.well_known.move_trait = Some(id),
            "Copy" => self.well_known.copy_trait = Some(id),
            "Clone" => self.well_known.clone_trait = Some(id),
            "Send" => self.well_known.send_trait = Some(id),
            "Sync" => self.well_known.sync_trait = Some(id),
            "Default" => self.well_known.default_trait = Some(id),
            "DynamicMember" => self.well_known.dynamic_member = Some(id),
            "Default.canAuto" => self.well_known.default_can_auto = Some(id),
            "Default.isTrivialZero" => self.well_known.default_is_zero = Some(id),
            "FixedArray" => self.well_known.fixed_array = Some(id),
            "FixedArray.asPtr" => self.well_known.fixed_array_as_ptr = Some(id),
            "View" => self.well_known.view = Some(id),
            "Access" => self.well_known.access_ty = Some(id),
            "Safety" => self.well_known.safety_ty = Some(id),
            "Deref" => self.well_known.deref = Some(id),
            "Ptr" => self.well_known.ptr = Some(id),
            "Code" => self.well_known.code = Some(id),
            "Code.span" => {
                self.well_known.code_span = Some(id);
                if self.well_known.code.is_none() {
                    self.well_known.code = self.extend_target_entity(id);
                }
            }
            "Code.text" => self.well_known.code_text = Some(id),
            "Code.kind" => self.well_known.code_kind = Some(id),
            "Code.tokens" => self.well_known.code_tokens = Some(id),
            "Code.parse" => self.well_known.code_parse = Some(id),
            "Code.statements" => self.well_known.code_statements = Some(id),
            "Code.nodes" => self.well_known.code_nodes = Some(id),
            "Code.form" => self.well_known.code_form = Some(id),
            "Token" => self.well_known.token_stream.token = Some(id),
            "Token.new" => {
                self.well_known.token_stream.token_new = Some(id);
                if self.well_known.token_stream.token.is_none() {
                    self.well_known.token_stream.token = self.extend_target_entity(id);
                }
            }
            "Token.text" => self.well_known.token_stream.token_text = Some(id),
            "Token.kind" => self.well_known.token_stream.token_kind = Some(id),
            "Token.spacing" => self.well_known.token_stream.token_spacing = Some(id),
            "Token.span" => self.well_known.token_stream.token_span = Some(id),
            "Token.semantic" => self.well_known.token_stream.token_semantic = Some(id),
            "Token.modifier" => self.well_known.token_stream.token_modifier = Some(id),
            "Token.withSemantic" => self.well_known.token_stream.token_with_semantic = Some(id),
            "Token.withModifier" => self.well_known.token_stream.token_with_modifier = Some(id),
            "Token.withSpan" => self.well_known.token_stream.token_with_span = Some(id),
            "TokenStream.empty" => {
                self.well_known.token_stream.empty = Some(id);
                if self.well_known.token_stream.stream.is_none() {
                    self.well_known.token_stream.stream = self.extend_target_entity(id);
                }
            }
            "TokenStream.lex" => self.well_known.token_stream.lex = Some(id),
            "TokenStream.fromCode" => self.well_known.token_stream.from_code = Some(id),
            "TokenStream.fromTrees" => self.well_known.token_stream.from_trees = Some(id),
            "TokenStream.trees" => self.well_known.token_stream.trees = Some(id),
            "TokenStream.at" => self.well_known.token_stream.at = Some(id),
            "TokenStream.len" => self.well_known.token_stream.len = Some(id),
            "TokenStream.push" => self.well_known.token_stream.push = Some(id),
            "TokenStream.append" => self.well_known.token_stream.append = Some(id),
            "TokenStream.slice" => self.well_known.token_stream.slice = Some(id),
            "TokenStream.span" => self.well_known.token_stream.span = Some(id),
            "TokenStream.comments" => self.well_known.token_stream.comments = Some(id),
            "TokenStream.allTokens" => self.well_known.token_stream.all_tokens = Some(id),
            "TokenStream.semanticTokens" => self.well_known.token_stream.semantic_tokens = Some(id),
            "TokenStream.text" => self.well_known.token_stream.text = Some(id),
            "TokenStream.toCode" => self.well_known.token_stream.to_code = Some(id),
            "Diag.new" => {
                self.well_known.diag.new = Some(id);
                if self.well_known.diag.diag.is_none() {
                    self.well_known.diag.diag = self.extend_target_entity(id);
                }
            }
            "Diag.at" => self.well_known.diag.at = Some(id),
            "Diag.code" => self.well_known.diag.code = Some(id),
            "Diag.label" => self.well_known.diag.label = Some(id),
            "Diag.note" => self.well_known.diag.note = Some(id),
            "Diag.help" => self.well_known.diag.help = Some(id),
            "Diag.fix" => self.well_known.diag.fix = Some(id),
            "Diag.emit" => self.well_known.diag.emit = Some(id),
            "Meta.report" => self.well_known.diag.meta_report = Some(id),
            "Meta.Decl" => self.well_known.meta.decl = Some(id),
            "Meta.DeclKind" => self.well_known.meta.decl_kind = Some(id),
            "Meta.declOf" => self.well_known.meta.decl_of = Some(id),
            "Meta.Decl.name" => self.well_known.meta.decl_name = Some(id),
            "Meta.Decl.ident" => self.well_known.meta.decl_ident = Some(id),
            "Meta.Decl.kind" => self.well_known.meta.decl_kind_fn = Some(id),
            "Meta.Decl.span" => self.well_known.meta.decl_span = Some(id),
            "Meta.Decl.loc" => self.well_known.meta.decl_loc = Some(id),
            "Meta.Decl.doc" => self.well_known.meta.decl_doc = Some(id),
            "Meta.Decl.isPublic" => self.well_known.meta.decl_is_public = Some(id),
            "Meta.Decl.module" => self.well_known.meta.decl_module = Some(id),
            "Meta.Decl.isGeneric" => self.well_known.meta.decl_is_generic = Some(id),
            "Meta.Decl.params" => self.well_known.meta.decl_params = Some(id),
            "Meta.Decl.repr" => self.well_known.meta.decl_repr = Some(id),
            "Meta.Decl.attrs" => self.well_known.meta.decl_attrs = Some(id),
            "Meta.Decl.code" => self.well_known.meta.decl_code = Some(id),
            "Meta.Decl.alignOverride" => self.well_known.meta.decl_align_override = Some(id),
            "Meta.Decl.isUnsafe" => self.well_known.meta.decl_is_unsafe = Some(id),
            "Meta.Decl.isPure" => self.well_known.meta.decl_is_pure = Some(id),
            "Meta.Decl.traits" => self.well_known.meta.decl_traits = Some(id),
            "Meta.Decl.optedOut" => self.well_known.meta.decl_opted_out = Some(id),
            "Meta.Decl.whereClause" => self.well_known.meta.decl_where_clause = Some(id),
            "Meta.Decl.package" => self.well_known.meta.decl_package = Some(id),
            "Meta.Decl.has" => self.well_known.meta.decl_has = Some(id),
            "Meta.Decl.tag" => self.well_known.meta.decl_tag = Some(id),
            "Meta.tag" => self.well_known.meta.tag = Some(id),
            "Meta.Tag" => self.well_known.meta.tag_type = Some(id),
            "Span" => self.well_known.span = Some(id),
            "Loc" => self.well_known.loc = Some(id),
            "Loc.of" => {
                self.well_known.loc_of = Some(id);
                if self.well_known.loc.is_none() {
                    self.well_known.loc = self.extend_target_entity(id);
                }
            }
            "Loc.file" => self.well_known.loc_file = Some(id),
            "Loc.line" => self.well_known.loc_line = Some(id),
            "Loc.col" => self.well_known.loc_col = Some(id),
            "Label.value" => self.well_known.label_value = Some(id),
            "Slice" => self.well_known.slice = Some(id),
            "Slice.fromRaw" => {
                self.well_known.slice_from_raw = Some(id);
                if self.well_known.slice.is_none() {
                    self.well_known.slice = self.extend_target_entity(id);
                }
            }
            "Slice.asPtr" => {
                self.well_known.slice_as_ptr = Some(id);
                if self.well_known.slice.is_none() {
                    self.well_known.slice = self.extend_target_entity(id);
                }
            }
            "Slice.len" => {
                self.well_known.slice_len = Some(id);
                if self.well_known.slice.is_none() {
                    self.well_known.slice = self.extend_target_entity(id);
                }
            }
            "Range" => self.well_known.range = Some(id),
            "RangeInclusive" => self.well_known.range_inclusive = Some(id),
            "Type.info" => self.well_known.type_info = Some(id),
            "Type.kind" => self.well_known.type_kind = Some(id),
            "Type.align" => self.well_known.align_ty = Some(id),
            "Float.Format" => self.well_known.float_format = Some(id),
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
            "Meta.Header" => self.well_known.meta.header = Some(id),
            "Meta.Sized" => self.well_known.meta.sized = Some(id),
            "Meta.Checked" => self.well_known.meta.checked = Some(id),
            "Meta.Change" => self.well_known.meta.change = Some(id),
            "Meta.MemberDecl" => self.well_known.meta.member_decl = Some(id),
            "Meta.size" => self.well_known.meta.event_size = Some(id),
            "Meta.align" => self.well_known.meta.event_align = Some(id),
            "Meta.body" => self.well_known.meta.event_body = Some(id),
            "Meta.locals" => self.well_known.meta.event_locals = Some(id),
            "Meta.facts" => self.well_known.meta.event_facts = Some(id),
            "Meta.Signature.paramsType" => self.well_known.meta.sig_params_type = Some(id),
            "Meta.Signature.paramNames" => self.well_known.meta.sig_param_names = Some(id),
            "Meta.Body.nodeCount" => self.well_known.meta.body_node_count = Some(id),
            "Meta.Body.code" => self.well_known.meta.body_code = Some(id),
            "Meta.Body.tree" => self.well_known.meta.body_tree = Some(id),
            "Meta.Body.calls" => self.well_known.meta.body_calls = Some(id),
            "Meta.Body.members" => self.well_known.meta.body_members = Some(id),
            "Meta.Body.map" => self.well_known.meta.body_map = Some(id),
            "Meta.Body.mapBlocks" => self.well_known.meta.body_map_blocks = Some(id),
            "Meta.CallNode.args" => self.well_known.meta.call_node_args = Some(id),
            "Meta.MemberNode.nameSpan" => self.well_known.meta.member_node_name_span = Some(id),
            "Meta.All.items" => self.well_known.meta.all_items = Some(id),
            "Meta.Facts.has" => self.well_known.meta.facts_has = Some(id),
            "Meta.Facts.why" => self.well_known.meta.facts_why = Some(id),
            "Meta.Ir.text" => self.well_known.meta.ir_text = Some(id),
            "Meta.MemberDecl.name" => self.well_known.meta.member_name = Some(id),
            "Meta.MemberDecl.ident" => self.well_known.meta.member_ident = Some(id),
            "Meta.MemberDecl.type" => self.well_known.meta.member_type = Some(id),
            "Meta.MemberDecl.span" => self.well_known.meta.member_span = Some(id),
            "Meta.MemberDecl.offset" => self.well_known.meta.member_offset = Some(id),
            "Meta.MemberDecl.doc" => self.well_known.meta.member_doc = Some(id),
            "Meta.MemberDecl.isPublic" => self.well_known.meta.member_is_public = Some(id),
            "Meta.MemberDecl.isUsing" => self.well_known.meta.member_is_using = Some(id),
            "Meta.MemberDecl.isComptime" => self.well_known.meta.member_is_comptime = Some(id),
            "Meta.MemberDecl.mode" => self.well_known.meta.member_mode = Some(id),
            "Meta.MemberDecl.defaultCode" => self.well_known.meta.member_default_code = Some(id),
            "Meta.MemberDecl.discriminant" => self.well_known.meta.member_discriminant = Some(id),
            "Meta.MemberDecl.payloadTypes" => self.well_known.meta.member_payload_types = Some(id),
            "Meta.MemberDecl.attrs" => self.well_known.meta.member_attrs = Some(id),
            "Meta.MemberDecl.has" => self.well_known.meta.member_has = Some(id),
            "Meta.MemberDecl.tag" => self.well_known.meta.member_tag = Some(id),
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
            "Build.Args.list" => self.well_known.build.args_list = Some(id),
            "Build.Result" => self.well_known.build.result = Some(id),
            "Build.Result.symbols" => self.well_known.build.result_symbols = Some(id),
            "Build.Artifact" => self.well_known.build.artifact = Some(id),
            "Build.Artifact.run" => self.well_known.build.artifact_run = Some(id),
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
            // a computed argument run (section 3), or a function / concrete generic instance loaded on demand for comptime VM calls
            UnitId::Entity(e)
                if key.stage() == EntityStage::Runnable as u8
                    && matches!(
                        self.entities.get(e).kind,
                        crate::units::entity::EntityKind::Comptime
                            | crate::units::entity::EntityKind::Function(_)
                            | crate::units::entity::EntityKind::Instance
                    ) =>
            {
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
            let key = cycle
                .iter()
                .map(|&(_, k)| k)
                .find(|k| k.stage() == EntityStage::Runnable as u8)
                .or_else(|| {
                    cycle
                        .iter()
                        .map(|&(_, k)| k)
                        .find(|k| k.stage() == EntityStage::Header as u8 || k.stage() == EntityStage::Sized as u8)
                })
                .or_else(|| cycle.first().map(|&(_, k)| k));
            let Some(key) = key else { continue };
            let UnitId::Entity(e) = key.unit() else { continue };
            if key.stage() == EntityStage::Runnable as u8 {
                if cx.fail(key) {
                    let chain: Vec<String> = cycle
                        .iter()
                        .map(|&(_, k)| match k.unit() {
                            UnitId::File(f) => format!("File({}:{:?})", self.sources.get(f).module, k.stage()),
                            UnitId::Entity(ent) => {
                                let name = self.entities.get(ent).name.map_or("?", |id| self.stores.identifiers().get(id));
                                format!("Entity({name}#{}:{:?})", ent.value(), k.stage())
                            }
                            UnitId::Package(p) => format!("Pkg({:?}:{})", p, k.stage()),
                        })
                        .collect();
                    self.run_errors.entry(e).or_insert_with(|| format!("cyclic dependency: {}", chain.join(" -> ")));
                    broke = true;
                }
                continue;
            }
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
                let others_joined = others.join("`, `");
                self.emit(e, |emitter| {
                    emitter
                        .error(at, TraitCycle::diag(&name, &others_joined))
                        .found_at_loc(at, diag_msg!("trait " found(&name) " participates in a refinement cycle"))
                        .help(diag_msg!(
                            "a trait cannot refine itself (directly or indirectly); extract the shared requirements into a base trait that both refine"
                        ))
                });
            } else if header {
                self.emit(e, |emitter| {
                    emitter
                        .error(at, DependsOnItself::diag(&name))
                        .found_at_loc(at, diag_msg!("cyclic compile-time dependency involving " found(&name)))
                });
            } else {
                self.emit(e, |emitter| {
                    emitter
                        .error(at, ContainsItself::diag(&name))
                        .found_at_loc(at, diag_msg!(found(&name) " has infinite size because it contains itself by value"))
                });
            }
            broke = true;
        }
        broke
    }
}

impl Session {
    /// Reports the failed header imports of the files the program reaches: its own files and all they import. A library file
    /// nothing imports was only declared because the library is checked as a whole.
    fn report_held_imports(&mut self) {
        if self.held_imports.is_empty() {
            return;
        }
        let mut reached = vec![false; self.sources.len()];
        let mut next: Vec<FileId> = (0..self.sources.len())
            .map(|i| FileId::new(i as i32))
            .filter(|&f| !self.workspace.trusted.contains(&self.sources.get(f).package))
            .collect();
        while let Some(file) = next.pop() {
            if std::mem::replace(&mut reached[file.index()], true) {
                continue;
            }
            if let Some(scope) = self.sources.get(file).lookup_scope() {
                next.extend(scope.globs().iter().chain(scope.imported_modules()).chain(scope.preludes()).copied());
            }
        }
        for (file, failed) in std::mem::take(&mut self.held_imports) {
            if !reached[file.index()] {
                self.held_imports.push((file, failed));
                continue;
            }
            let source = self.sources.get(file);
            let converter = TokenDiagnosticConverter::new(source.lexed.get().expect("the file is lexed"));
            let emitter = Emitter::with_registry(&self.consumer, &converter, self.codes.clone());
            for (at, msg) in failed {
                emitter
                    .error(at, UnknownModule::diag(&msg))
                    .found_at_loc(at, diag_msg!(found(&msg)))
                    .emit()
                    .expect("emits");
            }
        }
    }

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

    /// Returns the declared 0-based variant index of `variant_name` on enum `enum_entity`.
    ///
    /// Uses `Header::Enum` when already built; otherwise inspects the enum's CST variant
    /// declarations directly so callers never hardcode variant indices for any enum.
    pub fn enum_variant_index(
        &self,
        enum_entity: EntityId,
        variant_name: dark_lang_common::value_store::IdentifierId,
    ) -> Option<u32> {
        if let Some(crate::types::header::Header::Enum(eh)) = self.entities.header(enum_entity) {
            return eh
                .variants
                .iter()
                .position(|v| v.name == variant_name)
                .map(|i| i as u32);
        }
        if !enum_entity.is_valid() {
            return None;
        }
        let ent = self.entities.get(enum_entity);
        let tree = self.sources.tree(ent.file);
        let tokens = self.sources.lexed(ent.file);
        let mut idx = 0u32;
        let mut stack: smallvec::SmallVec<[crate::syntax::NodeId; 16]> = smallvec::smallvec![ent.node];
        while let Some(node) = stack.pop() {
            if tree.kind(node) == crate::syntax::NodeKind::Variant {
                if let Some(tok) = tree.token(tree.child(node, 1))
                    && tokens.get_identifier(tok) == variant_name
                {
                    return Some(idx);
                }
                idx += 1;
            } else {
                let kids: smallvec::SmallVec<[crate::syntax::NodeId; 8]> = tree.nodes(node).collect();
                for &k in kids.iter().rev() {
                    stack.push(k);
                }
            }
        }
        None
    }

    /// Constructs a unit `CtValue::Variant` for `variant_name` on `enum_entity`.
    pub fn ct_enum_unit(
        &self,
        enum_entity: EntityId,
        variant_name: dark_lang_common::value_store::IdentifierId,
    ) -> crate::comptime::value::CtValue {
        let index = self.enum_variant_index(enum_entity, variant_name).unwrap_or(0);
        crate::comptime::value::CtValue::Variant { ty: enum_entity, index }
    }

    /// Constructs a payload `CtValue::VariantOf` for `variant_name` on `enum_entity`.
    pub fn ct_enum_payload(
        &self,
        enum_entity: EntityId,
        variant_name: dark_lang_common::value_store::IdentifierId,
        payload: impl Into<Arc<[crate::comptime::value::CtValue]>>,
    ) -> crate::comptime::value::CtValue {
        let index = self.enum_variant_index(enum_entity, variant_name).unwrap_or(0);
        crate::comptime::value::CtValue::VariantOf {
            ty: enum_entity,
            index,
            payload: payload.into(),
        }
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
        self.session.forms = None;
    }

    /// Registers `file` as a priority syntax-form file (`addSyntax`): parsed first and blocking
    /// before other files. When `prelude` is `true`, its exported syntax forms are auto-imported
    /// globally (group 0) without requiring `use.syntax`.
    pub fn add_syntax_file(&mut self, file: FileId, prelude: bool) {
        if let Some(existing) = self.session.workspace.syntax_files.iter_mut().find(|(f, _)| *f == file) {
            existing.1 |= prelude;
        } else {
            self.session.workspace.syntax_files.push((file, prelude));
        }
        self.session.forms = None;
    }

    /// Overrides the compilation target (updating layout rules and default `link_libc` accordingly).
    /// Call before running type-checking or lowering.
    pub fn set_target(&mut self, target: TargetSpec) {
        self.session.build.link_libc = BuildConfig::default_link_libc(&target);
        self.session.rules = Rules::of(&target);
        self.session.type_summaries.clear();
        self.session.type_detail_ct.clear();
        self.session.member_field_nodes.clear();
        self.session.member_meta_ct.clear();
        self.session.layout_caches.clear();
        self.session.build.target = target;
    }

    /// Lets the program's own code run while it compiles: `use @swift` builds what it imports, and
    /// compile-time code may call into C. Only for a program that is being built to run, as it all runs as you; a
    /// program that is only checked runs none of it. Call before adding files.
    pub fn allow_project_code(&mut self) {
        self.session.build_foreign = true;
        self.session.vm.allow_foreign_calls();
    }

    /// Replaces the full [`BuildConfig`] (updating layout rules from `build.target`).
    /// Called once the files are imported and before any body is checked: where one of `files` has something to prove and the
    /// build leaves checks out, the library emits them all the same, and `strip-checks` takes them out after the proofs.
    pub fn prepare_proofs(&mut self, files: &[FileId]) {
        let build = &self.session.build;
        if build.verify == crate::workspace::Verify::Off || build.keeps_debug_checks() {
            return;
        }
        let proving = self.has_proofs(files);
        self.session.build.proving = proving;
    }

    /// Whether `files` have a function to prove.
    pub fn has_proofs(&self, files: &[FileId]) -> bool {
        self.session.build.verify == crate::workspace::Verify::All
            || (0..self.session.entities.len()).map(|i| EntityId::new(i as i32)).any(|e| {
                let entity = *self.session.entities.get(e);
                if !files.contains(&entity.file) || !matches!(entity.kind, crate::units::entity::EntityKind::Function(_)) {
                    return false;
                }
                let tree = self.session.sources.tree(entity.file);
                let attrs = tree.child(entity.node, 0);
                tree.attr(self.session.sources.lexed(entity.file), attrs, self.session.common.verified).is_some()
            })
    }

    pub fn set_build_config(&mut self, build: BuildConfig) {
        self.session.rules = Rules::of(&build.target);
        self.session.type_summaries.clear();
        self.session.type_detail_ct.clear();
        self.session.member_field_nodes.clear();
        self.session.member_meta_ct.clear();
        self.session.layout_caches.clear();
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

    /// Adds every `.dk` file inside `dir` (recursively across subdirectories) to `package`, in sorted path order.
    /// Files in subdirectories register nested module paths (e.g. `core/base.dk` becomes module `core.base`).
    /// Unchanged directories/files reuse cached [`SourceManager`] buffers across sessions.
    pub fn add_dir(&self, package: PackageId, dir: &Path) -> io::Result<Vec<FileId>> {
        self.add_dir_with_prefix(package, "", dir)
    }

    /// Adds every `.dk` file inside `dir` (recursively) to `package` under the given submodule prefix
    /// (e.g. `add_dir_under(std, "core", ".../stdlib/std/core")` mounts `base.dk` as module `core.base`).
    pub fn add_dir_under(&self, package: PackageId, prefix: &str, dir: &Path) -> io::Result<Vec<FileId>> {
        self.add_dir_with_prefix(package, prefix, dir)
    }

    fn add_dir_with_prefix(&self, package: PackageId, prefix: &str, dir: &Path) -> io::Result<Vec<FileId>> {
        use std::sync::OnceLock;
        use std::time::SystemTime;
        use dark_lang_adt::map::ConcurrentMap;

        struct CachedDir {
            dirs: Vec<(PathBuf, Option<SystemTime>)>,
            files: Vec<(String, PathBuf, Option<SystemTime>, u64, Arc<SourceManager>)>,
        }

        static DIR_CACHE: OnceLock<ConcurrentMap<(PathBuf, String), Arc<CachedDir>>> = OnceLock::new();
        let cache = DIR_CACHE.get_or_init(ConcurrentMap::default);

        let key = (dir.to_path_buf(), prefix.to_owned());
        if let Some(entry) = cache.get(&key) {
            let cached = entry.value().clone();
            drop(entry);
            let dirs_fresh = cached
                .dirs
                .iter()
                .all(|(d, mt)| fs::metadata(d).ok().and_then(|m| m.modified().ok()) == *mt);
            if dirs_fresh {
                let all_fresh = cached.files.iter().all(|(_, p, mt, len, _)| {
                    fs::metadata(p).ok().is_some_and(|m| m.len() == *len && m.modified().ok() == *mt)
                });
                if all_fresh {
                    return Ok(cached
                        .files
                        .iter()
                        .map(|(name, _, _, _, src)| self.add_file_source(package, name, src.clone()))
                        .collect());
                }
            }
        }

        fn walk_dk(
            dir: &Path,
            rel_prefix: &str,
            dirs: &mut Vec<(PathBuf, Option<SystemTime>)>,
            out: &mut Vec<(String, PathBuf)>,
        ) -> io::Result<()> {
            let mtime = fs::metadata(dir).ok().and_then(|m| m.modified().ok());
            dirs.push((dir.to_path_buf(), mtime));
            let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
                .map(|e| e.map(|e| e.path()))
                .collect::<io::Result<_>>()?;
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    let Some(sub) = p.file_name().and_then(|n| n.to_str()) else { continue };
                    // hidden folders hold generated files (the build program's `.runner`), not modules
                    if sub.starts_with('.') {
                        continue;
                    }
                    let next_prefix = if rel_prefix.is_empty() {
                        sub.to_owned()
                    } else {
                        format!("{rel_prefix}/{sub}")
                    };
                    walk_dk(&p, &next_prefix, dirs, out)?;
                } else if p.extension().is_some_and(|e| e == "dk") {
                    let Some(fname) = p.file_name().and_then(|n| n.to_str()) else { continue };
                    if rel_prefix.is_empty() && fname == "pkg.dk" {
                        continue;
                    }
                    let rel = if rel_prefix.is_empty() {
                        fname.to_owned()
                    } else {
                        format!("{rel_prefix}/{fname}")
                    };
                    out.push((rel, p));
                }
            }
            Ok(())
        }

        let mut dirs = Vec::new();
        let mut found = Vec::new();
        walk_dk(dir, prefix, &mut dirs, &mut found)?;
        let mut cached_files = Vec::with_capacity(found.len());
        let mut ids = Vec::with_capacity(found.len());
        for (rel_name, p) in found {
            let meta = fs::metadata(&p).ok();
            let mtime = meta.as_ref().and_then(|m| m.modified().ok());
            let text = fs::read_to_string(&p)?;
            let len = text.len() as u64;
            let source = Arc::new(SourceManager::from_string(&rel_name, text));
            ids.push(self.add_file_source(package, &rel_name, source.clone()));
            cached_files.push((rel_name, p, mtime, len, source));
        }
        if cache.len() < 128 {
            cache.insert(key, Arc::new(CachedDir { dirs, files: cached_files }));
        }
        Ok(ids)
    }

    pub fn add_file(&self, package: PackageId, name: &str, text: impl Into<String>) -> FileId {
        let source = Arc::new(SourceManager::from_string(name, text.into()));
        self.add_file_source(package, name, source)
    }

    fn add_file_source(&self, package: PackageId, name: &str, source: Arc<SourceManager>) -> FileId {
        let id = self.sched.stages().add_file();
        self.session.sources.insert(id, package, name, source);
        id
    }

    pub fn run(&mut self, roots: &[Key]) -> Outcome {
        self.run_parallel(roots, self.threads)
    }

    /// Runs `roots` with an explicit thread count (`1` = single-threaded, `0` = rayon global pool, `n` = `n` threads).
    pub fn run_parallel(&mut self, roots: &[Key], threads: usize) -> Outcome {
        self.session.errors.hold();
        let outcome = self.sched.run_parallel(&mut self.session, roots, threads);
        self.session.report_held_imports();
        crate::laws::check_rewrite_names(&mut self.session);
        self.session.errors.release();
        outcome
    }

    pub fn key<S: Stage>(&self, unit: UnitId, stage: S) -> Key {
        self.sched.stages().key(unit, stage)
    }

    /// The `#run` statements written at the top level of `file`, in source order. Nothing reads their values, so a
    /// compiler that means to execute them has to ask for them (a tool that only analyses, like a language server, doesn't:
    /// editing must not run code). Call after the file is declared.
    pub fn top_level_runs(&self, file: FileId) -> Vec<EntityId> {
        let tree = self.session.sources.tree(file);
        if !tree.has_run || tree.is_empty() {
            return Vec::new();
        }
        tree.nodes(tree.root())
            .filter(|&n| tree.kind(n) == crate::syntax::NodeKind::Run)
            .filter_map(|n| self.session.entities.computed(file, tree.child(n, 0)))
            .collect()
    }

    /// Validates all `struct`, `enum`, and `union` declarations in `files`: builds their headers
    /// (`: Copy`, `: ~Copy`, `: ~Move` checks) and lays out every concrete runtime type so
    /// declarative marker assertions (`: Pod`, `: Zst`, `: Move`, `: Sized`, `: ZeroValid`,
    /// `: NoPadding`, `: AllBitPatternsValid`, `: NeedsDrop`) are checked even before lowering.
    pub fn check_type_decls(&mut self, files: &[FileId]) {
        use crate::types::header::Header;
        use crate::units::entity::EntityKind;
        let mut type_entities: Vec<EntityId> = Vec::new();
        for &file in files {
            if let Some(scope) = self.session.sources.get(file).scope.get() {
                for e in scope.entities() {
                    let ent = self.session.entities.get(e);
                    if ent.file == file
                        && matches!(ent.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
                    {
                        type_entities.push(e);
                    }
                }
                for (_, members) in scope.extensions() {
                    for &(_, e) in members {
                        let ent = self.session.entities.get(e);
                        if ent.file == file
                            && matches!(ent.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
                        {
                            type_entities.push(e);
                        }
                    }
                }
            }
        }
        if type_entities.is_empty() {
            return;
        }
        let header_keys: Vec<Key> = type_entities
            .iter()
            .map(|&e| self.key(UnitId::Entity(e), EntityStage::Header))
            .collect();
        let _ = self.run(&header_keys);

        let c = &self.session.common;
        let mut size_keys = Vec::new();
        let mut opaque_marker_checks = Vec::new();
        for &e in &type_entities {
            match self.session.entities.header(e) {
                Some(Header::Record(h)) if h.params.is_empty() => {
                    if h.variant == Some(c.opaque) || h.variant == Some(c.comptime) {
                        if !h.marker_checks.is_empty() {
                            opaque_marker_checks.push(e);
                        }
                    } else {
                        size_keys.push(self.key(UnitId::Entity(e), EntityStage::Sized));
                    }
                }
                Some(Header::Enum(h)) if h.params.is_empty() => {
                    if h.variant == Some(c.opaque) || h.variant == Some(c.comptime) {
                        if !h.marker_checks.is_empty() {
                            opaque_marker_checks.push(e);
                        }
                    } else {
                        size_keys.push(self.key(UnitId::Entity(e), EntityStage::Sized));
                    }
                }
                _ => {}
            }
        }
        if !size_keys.is_empty() {
            let _ = self.run(&size_keys);
        }
        for e in opaque_marker_checks {
            while let Err(k) = crate::types::layout::verify_type_markers(&self.session, self.sched.stages(), e) {
                if !matches!(self.run(&[k]), Outcome::Done) {
                    break;
                }
            }
        }
    }
}
