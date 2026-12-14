//! The compile-time VM (frontend-arch.md section 12.7): where host code runs while the program is being built. That is
//! a `fn.syntax` body that isn't one `builtin.node.X(...)` call or one capture, `#run`, meta functions, the build
//! program, and functions with `Code` parameters. They are lowered to DIL and run on the DIL VM.
//!
//! One VM per session, shared by every task and the parser: the functions loaded into it (the library's host code, the
//! bodies already lowered) are loaded once and called from anywhere. With it, the IR context its modules are built in,
//! over the session's value store: the lexer already lexed `fn.ir` bodies and `#ir` snippets as IR tokens in it, so
//! lowering parses them here as they are. Each is made on first use, so a build that lowers no IR text and runs no
//! compile-time code pays for neither.
//!
//! What is loaded is kept (`Loaded`): a later run declares what an earlier one loaded and calls it, rather than loading it
//! again (the VM refuses a name twice). Each loaded function's purity is kept too: one that reaches another library's
//! function or a mutable global (directly or through what it calls) reads or writes the world outside its arguments, and
//! its value can't be cached by them.

use std::sync::atomic::AtomicU32;
use std::sync::{Arc, OnceLock};

use dark_lang_adt::map::{AppendVec, ConcurrentMap, ConcurrentSet};

use dark_lang_common::value_store::{IdentifierId, SharedValueStores};
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::vm::Vm;

use crate::comptime::value::CtValue;

/// Lock-free append-only handle arena for opaque compile-time objects (`Diag`, `Code`, `TokenStream`,
/// `Token`, `Span`, `Loc`, `Schema`, `CtVal`, etc.) passed as non-zero `i64` handles inside the DIL VM.
#[derive(Default)]
pub struct CtHandles {
    items: AppendVec<CtValue>,
    empty_code: OnceLock<i64>,
    empty_token_stream: OnceLock<i64>,
    code_token_streams: ConcurrentMap<(crate::ids::FileId, crate::syntax::NodeId), i64>,
    token_quote_templates: ConcurrentMap<(crate::ids::FileId, crate::syntax::NodeId), Arc<crate::comptime::token_stream::TokenQuoteTemplate>>,
}

impl CtHandles {
    /// Interns `val` and returns its 1-based non-zero `i64` handle ID.
    #[inline]
    pub fn intern(&self, val: CtValue) -> i64 {
        (self.items.push(val) + 1) as i64
    }

    /// Borrows the [`CtValue`] for a 1-based handle ID without cloning.
    #[inline]
    pub fn get_ref(&self, handle: i64) -> Option<&CtValue> {
        if handle <= 0 {
            return None;
        }
        self.items.get((handle - 1) as usize)
    }

    /// Looks up and clones the [`CtValue`] for a 1-based handle ID.
    #[inline]
    pub fn get(&self, handle: i64) -> Option<CtValue> {
        self.get_ref(handle).cloned()
    }

    /// Returns the shared singleton handle for `Code.empty()` (zero allocations after first call).
    #[inline]
    pub fn empty_code(&self) -> i64 {
        *self
            .empty_code
            .get_or_init(|| self.intern(CtValue::Code(Box::new(crate::comptime::value::CtCode::Empty))))
    }

    /// Returns the shared singleton handle for `TokenStream.empty()` (zero allocations after first call).
    #[inline]
    pub fn empty_token_stream(&self) -> i64 {
        *self
            .empty_token_stream
            .get_or_init(|| self.intern(CtValue::TokenStream(Box::default())))
    }

    /// Cached `TokenStream.fromCode` handle for an unspliced CST `(file, node)` pair.
    #[inline]
    pub fn cached_code_token_stream(&self, file: crate::ids::FileId, node: crate::syntax::NodeId) -> Option<i64> {
        self.code_token_streams.get(&(file, node)).map(|v| *v)
    }

    /// Inserts a cached `TokenStream.fromCode` handle for `(file, node)`.
    #[inline]
    pub fn cache_code_token_stream(&self, file: crate::ids::FileId, node: crate::syntax::NodeId, handle: i64) {
        self.code_token_streams.insert((file, node), handle);
    }

    /// Cached pre-compiled `#tokens { ... }` template for `(file, quote_node)`.
    #[inline]
    pub fn cached_token_quote_template(
        &self,
        file: crate::ids::FileId,
        node: crate::syntax::NodeId,
    ) -> Option<Arc<crate::comptime::token_stream::TokenQuoteTemplate>> {
        self.token_quote_templates.get(&(file, node)).map(|v| Arc::clone(v.value()))
    }

    /// Inserts a pre-compiled `#tokens { ... }` template for `(file, quote_node)`.
    #[inline]
    pub fn cache_token_quote_template(
        &self,
        file: crate::ids::FileId,
        node: crate::syntax::NodeId,
        tmpl: Arc<crate::comptime::token_stream::TokenQuoteTemplate>,
    ) {
        self.token_quote_templates.insert((file, node), tmpl);
    }
}

/// Cache key for a compile-time folded `#ir` snippet: its CST node plus the concrete DIL types of its bound values,
/// bound type aliases, and result.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct IrFoldKey {
    pub file: crate::ids::FileId,
    pub node: crate::syntax::NodeId,
    pub val_tys: Box<[(IdentifierId, IrType)]>,
    pub type_tys: Box<[(IdentifierId, IrType)]>,
    pub ret_ty: Option<IrType>,
    pub attrs: Box<[(IdentifierId, crate::comptime::value::CtValue, Option<IrType>)]>,
}

/// Session-wide cache of comptime VM IR types, byte layouts, and enum layouts so repeated host
/// callbacks (`TokenStream.push`, `TokenStream.at`, `Code.form`, etc.) avoid recomputing `Sizer`
/// and `EnumLayout` from scratch on every call.
#[derive(Default)]
pub struct HostLayoutCache {
    pub ir_types: ConcurrentMap<crate::ids::TypeId, IrType>,
    pub vm_ir_types: ConcurrentMap<IrType, IrType>,
    pub ir_layouts: ConcurrentMap<IrType, (usize, usize)>,
    pub enum_layouts: ConcurrentMap<crate::ids::TypeId, Arc<crate::types::layout::EnumLayout>>,
}

/// Bytes kept for each type's record. Fixed, so a type has its value before the layout of `TypeInfo` is known.
pub const TYPE_RECORD_SIZE: usize = 256;

/// A handle to the session's compile-time VM and IR context. Cloning shares them.
#[derive(Clone)]
pub struct CompileVm {
    stores: Arc<SharedValueStores>,
    vm: Arc<OnceLock<Vm>>,
    /// Compile-time code may call C ([`CompileVm::allow_foreign_calls`]).
    foreign_calls: Arc<std::sync::atomic::AtomicBool>,
    ir: Arc<OnceLock<Arc<Context>>>,
    loaded: Arc<Loaded>,
    handles: Arc<CtHandles>,
    empty_built: Arc<OnceLock<Arc<Built>>>,
    host_layouts: Arc<HostLayoutCache>,
    /// A compile-time `type` value is the address of the type's record: where each type's is.
    type_slots: Arc<ConcurrentMap<crate::ids::TypeId, usize>>,
    /// Each record's address back to its type.
    record_types: Arc<ConcurrentMap<usize, crate::ids::TypeId>>,
    /// The types whose slot has been written.
    written_records: Arc<ConcurrentSet<crate::ids::TypeId>>,
    /// Where each `detail` written is, by its value: types that describe alike share one.
    type_details: Arc<ConcurrentMap<CtValue, usize>>,
}

/// A lowered and VM-loaded function or concrete generic instance ready for direct compile-time invocation.
#[derive(Clone)]
pub struct FnEntry {
    pub name: String,
    pub built: Arc<Built>,
    pub pure: bool,
}

/// What the session's VM holds, and what lowering numbered.
#[derive(Default)]
pub struct Loaded {
    /// Each generic instance's number (`f$<entity>$<n>`), session-wide: one name is one instance in every module.
    pub instances: ConcurrentMap<crate::lower::InstanceKey, u32>,
    /// Monotonic counter for unique generic instance numbers.
    pub instance_counter: AtomicU32,
    /// The loaded symbols a pure function doesn't reach: other libraries' functions, mutable globals, and the
    /// functions that reach one of those.
    pub impure: ConcurrentSet<String>,
    /// The loaded functions the IR found pure: a later module that only declares one says so of the declaration.
    pub pure_functions: ConcurrentSet<String>,
    /// Each `@extern` symbol's first declaration in the session: every other declaration of it must agree (its library,
    /// `@pure`), in this module or another.
    pub externs: ConcurrentMap<String, crate::ids::EntityId>,
    /// How many modules were lowered (their string globals' prefix).
    pub modules: AtomicU32,
    /// Pure `#ir` snippets built and loaded for compile-time folding (`Folder::fold_ir`): `(symbol_name, built)`.
    pub ir_folds: ConcurrentMap<IrFoldKey, (String, Arc<Built>)>,
    /// Monotonic counter for unique `__fold_ir$N` symbol names in the session VM.
    pub ir_fold_counter: AtomicU32,
    /// Per-file source IDs registered in the session IR context's `SourceRegistry` for `#ir` folding.
    pub ir_fold_sources: ConcurrentMap<crate::ids::FileId, u32>,
    /// Functions and concrete generic instances lowered and loaded into the session VM for direct comptime calls.
    pub fn_entries: ConcurrentMap<crate::ids::EntityId, FnEntry>,
}

impl CompileVm {
    /// Over the session's value store (`Session::stores`).
    pub fn new(stores: Arc<SharedValueStores>) -> Self {
        CompileVm {
            stores,
            vm: Arc::default(),
            foreign_calls: Arc::default(),
            ir: Arc::default(),
            loaded: Arc::default(),
            handles: Arc::default(),
            empty_built: Arc::default(),
            host_layouts: Arc::default(),
            type_slots: Arc::default(),
            record_types: Arc::default(),
            written_records: Arc::default(),
            type_details: Arc::default(),
        }
    }

    /// Handle arena for opaque compile-time objects passed across the DIL VM boundary as `i64`.
    pub fn handles(&self) -> &CtHandles {
        &self.handles
    }

    /// What `ty` is as a value in compile-time code: the address of its record. The memory is kept the first time the
    /// type is asked for and written when something reads it (`comptime::run::type_record`).
    pub fn type_value(&self, ty: crate::ids::TypeId) -> usize {
        if let Some(at) = self.type_slots.get(&ty) {
            return *at;
        }
        let at = *self.type_slots.entry(ty).or_insert_with(|| {
            let block = self.vm().heap().aligned_alloc(16, TYPE_RECORD_SIZE);
            assert!(!block.is_null(), "out of memory for a type record");
            // SAFETY: a fresh writable block of that size
            unsafe { std::ptr::write_bytes(block as *mut u8, 0, TYPE_RECORD_SIZE) };
            block as usize
        });
        self.record_types.insert(at, ty);
        at
    }

    /// The type whose record is at `address`.
    pub fn type_at(&self, address: usize) -> Result<crate::ids::TypeId, String> {
        self.record_types
            .get(&address)
            .map(|ty| *ty)
            .ok_or_else(|| "this pointer is not a type's record".to_owned())
    }

    /// The `detail`s written, by value. Only what a record points at is shared: the record itself, whose address is the
    /// type, is each type's own.
    pub fn type_details(&self) -> &ConcurrentMap<CtValue, usize> {
        &self.type_details
    }

    /// The types whose records have been written into their slots.
    pub fn written_records(&self) -> &ConcurrentSet<crate::ids::TypeId> {
        &self.written_records
    }

    /// Session-wide layout cache for comptime VM host marshaling.
    pub fn host_layouts(&self) -> &HostLayoutCache {
        &self.host_layouts
    }

    /// Minimal empty `Built` sharing the session's IR context, used by VM host callbacks to read/write
    /// structured VM values (`str`, `Slice`, structs, enums) without allocating per call.
    pub fn host_built(&self) -> &Arc<Built> {
        self.empty_built.get_or_init(|| {
            let b = dark_lang_dil::builder::Builder::with_context(self.context().clone());
            Arc::new(b.finish().expect("empty module finishes"))
        })
    }

    /// Lets compile-time code call into C libraries. Without it such a call is an error.
    pub fn allow_foreign_calls(&self) {
        self.foreign_calls.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(vm) = self.vm.get() {
            vm.refuse_foreign_calls(false);
        }
    }

    /// The VM, made on the first call (with compile-time `type` host intrinsics registered once).
    pub fn vm(&self) -> &Vm {
        self.vm.get_or_init(|| {
            let vm = Vm::new();
            vm.set_compile_time();
            vm.refuse_foreign_calls(!self.foreign_calls.load(std::sync::atomic::Ordering::Relaxed));
            crate::comptime::host::register_host_fns(&vm);
            vm
        })
    }

    /// The VM when it was made: none before the first compile-time run.
    pub fn made(&self) -> Option<&Vm> {
        self.vm.get()
    }

    /// What is loaded and numbered.
    pub fn loaded(&self) -> &Loaded {
        &self.loaded
    }

    /// The IR context, made on the first call: its dialects parse IR text, and its value store is the session's.
    pub fn context(&self) -> &Arc<Context> {
        self.ir.get_or_init(|| {
            let ctx = Arc::new(Context::with_value_store(self.stores.clone()));
            ctx.extension::<dark_lang_dil::parser::report::MapperSlot>()
                .set(Some(Arc::new(crate::lower::diagnostics::DarkDiagnosticMapper)));
            ctx
        })
    }
}
