//! MLIR: the module (built by [`crate::build`]) is lowered to the `llvm` dialect by MLIR's own passes, added with the pass manager's API.
//! What compiles the result is [`crate::orc`].

use melior::{
    Context,
    dialect::DialectRegistry,
    ir::Module,
    pass::{self, PassManager},
    utility::{register_all_dialects, register_all_llvm_translations},
};

/// An MLIR context with every dialect and the translations to LLVM IR loaded.
pub fn context() -> Context {
    let registry = DialectRegistry::new();
    register_all_dialects(&registry);
    let context = Context::new();
    context.append_dialect_registry(&registry);
    context.load_all_available_dialects();
    register_all_llvm_translations(&context);
    context
}

/// Lowers a module to the `llvm` dialect: canonicalize, affine to loops, loops to branches, everything to `llvm`, and the casts that
/// the conversions left are reconciled.
pub fn lower(context: &Context, module: &mut Module) -> Result<(), String> {
    let manager = PassManager::new(context);
    manager.add_pass(pass::transform::create_canonicalizer());
    manager.add_pass(pass::conversion::create_lower_affine());
    // vector transfers become loops, and the lowerings of the vector dialect (masks, shapes, transposes, products) are the vector pass's
    manager.add_pass(pass::conversion::create_vector_to_scf());
    manager.add_pass(pass::conversion::create_scf_to_control_flow());
    manager.add_pass(pass::conversion::create_vector_to_llvm());
    manager.add_pass(pass::conversion::create_to_llvm());
    manager.add_pass(pass::conversion::create_reconcile_unrealized_casts());
    manager.run(module).map_err(|e| format!("{e}"))
}

/// Gives every function of a module in the `llvm` dialect a `DISubprogram` (from the file and line of its location): translated to LLVM IR the
/// module then carries line tables, which the debugger support of the JIT ([`crate::orc::OrcJit::enable_debugger_support`]) hands to `lldb`/`gdb`.
pub fn add_debug_info(context: &Context, module: &mut Module) -> Result<(), String> {
    let manager = PassManager::new(context);
    manager.add_pass(pass::llvm::create_di_scope_for_llvm_func_op_pass());
    manager.run(module).map_err(|e| format!("{e}"))
}
