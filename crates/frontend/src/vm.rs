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

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use dark_lang_adt::map::{FastMap, FastSet};

use dark_lang_common::value_store::{IdentifierId, SharedValueStores};
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::vm::Vm;

/// Cache key for a compile-time folded `#ir` snippet: its CST node plus the concrete DIL types of its bound values,
/// bound type aliases, and result.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct IrFoldKey {
    pub file: crate::ids::FileId,
    pub node: crate::syntax::NodeId,
    pub val_tys: Box<[(IdentifierId, IrType)]>,
    pub type_tys: Box<[(IdentifierId, IrType)]>,
    pub ret_ty: Option<IrType>,
}

/// A handle to the session's compile-time VM and IR context. Cloning shares them.
#[derive(Clone)]
pub struct CompileVm {
    stores: Arc<SharedValueStores>,
    vm: Arc<OnceLock<Vm>>,
    ir: Arc<OnceLock<Arc<Context>>>,
    loaded: Arc<Mutex<Loaded>>,
}

/// What the session's VM holds, and what lowering numbered.
#[derive(Default)]
pub struct Loaded {
    /// Each generic instance's number (`f$<entity>$<n>`), session-wide: one name is one instance in every module.
    pub instances: FastMap<crate::lower::InstanceKey, u32>,
    /// The loaded symbols a pure function doesn't reach: other libraries' functions, mutable globals, and the
    /// functions that reach one of those.
    pub impure: FastSet<String>,
    /// Each `@extern` symbol's first declaration in the session: every other declaration of it must agree (its library,
    /// `@pure`), in this module or another.
    pub externs: FastMap<String, crate::ids::EntityId>,
    /// How many modules were lowered (their string globals' prefix).
    pub modules: u32,
    /// Pure `#ir` snippets built and loaded for compile-time folding (`Folder::fold_ir`): `(symbol_name, built)`.
    pub ir_folds: FastMap<IrFoldKey, (String, Arc<Built>)>,
    /// Monotonic counter for unique `__fold_ir$N` symbol names in the session VM.
    pub ir_fold_counter: u32,
    /// Per-file source IDs registered in the session IR context's `SourceRegistry` for `#ir` folding.
    pub ir_fold_sources: FastMap<crate::ids::FileId, u32>,
}

impl CompileVm {
    /// Over the session's value store (`Session::stores`).
    pub fn new(stores: Arc<SharedValueStores>) -> Self {
        CompileVm {
            stores,
            vm: Arc::default(),
            ir: Arc::default(),
            loaded: Arc::default(),
        }
    }

    /// The VM, made on the first call.
    pub fn vm(&self) -> &Vm {
        self.vm.get_or_init(Vm::new)
    }

    /// The VM when it was made: none before the first compile-time run.
    pub fn made(&self) -> Option<&Vm> {
        self.vm.get()
    }

    /// What is loaded and numbered.
    pub fn loaded(&self) -> MutexGuard<'_, Loaded> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The IR context, made on the first call: its dialects parse IR text, and its value store is the session's.
    pub fn context(&self) -> &Arc<Context> {
        self.ir
            .get_or_init(|| Arc::new(Context::with_value_store(self.stores.clone())))
    }
}
