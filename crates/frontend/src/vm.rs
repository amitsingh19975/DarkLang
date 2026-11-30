//! The compile-time VM (frontend-arch.md section 12.7): where host code runs while the program is being built. That is
//! a `fn.syntax` body that isn't one `builtin.node.X(...)` call or one capture, `#run`, meta functions, the build
//! program, and functions with `Code` parameters. They are lowered to DIL and run on the DIL VM.
//!
//! One VM per session, shared by every task and the parser: the functions loaded into it (the library's host code, the
//! bodies already lowered) are loaded once and called from anywhere. With it, the IR context its modules are built in,
//! over the session's value store: the lexer already lexed `fn.ir` bodies and `#ir` snippets as IR tokens in it, so
//! lowering parses them here as they are. Each is made on first use, so a build that lowers no IR text and runs no
//! compile-time code pays for neither.

use std::sync::{Arc, OnceLock};

use dark_lang_common::value_store::SharedValueStores;
use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::vm::Vm;

/// A handle to the session's compile-time VM and IR context. Cloning shares them.
#[derive(Clone)]
pub struct CompileVm {
    stores: Arc<SharedValueStores>,
    vm: Arc<OnceLock<Vm>>,
    ir: Arc<OnceLock<Arc<Context>>>,
}

impl CompileVm {
    /// Over the session's value store (`Session::stores`).
    pub fn new(stores: Arc<SharedValueStores>) -> Self {
        CompileVm {
            stores,
            vm: Arc::default(),
            ir: Arc::default(),
        }
    }

    /// The VM, made on the first call.
    pub fn vm(&self) -> &Vm {
        self.vm.get_or_init(Vm::new)
    }

    /// The IR context, made on the first call: its dialects parse IR text, and its value store is the session's.
    pub fn context(&self) -> &Arc<Context> {
        self.ir
            .get_or_init(|| Arc::new(Context::with_value_store(self.stores.clone())))
    }
}
