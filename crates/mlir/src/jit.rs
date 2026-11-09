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
    // parallel loops become `omp` regions, which call the OpenMP runtime linked in (`build.rs`); the rest of the loops become branches
    // a `scf.forall` is a parallel loop that combines nothing: MLIR's own pass makes it a `scf.parallel`, which the next one makes an `omp` loop (melior has
    // no function for this pass, so it is made with the C function of MLIR's)
    // SAFETY: the function returns a new pass, which the pass manager takes
    manager.add_pass(unsafe { pass::Pass::from_raw(mlir_sys::mlirCreateSCFSCFForallToParallelLoop()) });
    #[cfg(dark_omp)]
    {
        manager.add_pass(pass::conversion::create_scf_to_open_mp());
        // the conversion puts the body of an `omp` loop in a `memref.alloca_scope`, which may not have several blocks, as it gets when the loops inside it
        // become branches: canonicalizing takes the scope away (the `omp` region is one already)
        manager.add_pass(pass::transform::create_canonicalizer());
    }
    manager.add_pass(pass::conversion::create_scf_to_control_flow());
    manager.add_pass(pass::conversion::create_vector_to_llvm());
    #[cfg(dark_omp)]
    manager.add_pass(pass::conversion::create_open_mp_to_llvm());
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
