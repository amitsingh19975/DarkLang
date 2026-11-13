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
    // (the dialects the bridge makes ops of, and the ones the lowering passes need to find loaded: loading every dialect there is costs milliseconds a
    // short run feels; the passes load what else they make)
    for dialect in ["builtin", "func", "arith", "cf", "llvm", "memref", "scf", "vector", "math", "affine", "omp", "ub", "index", "tensor", "complex"] {
        context.get_or_load_dialect(dialect);
    }
    register_all_llvm_translations(&context);
    context
}

/// Lowers a module to the `llvm` dialect: canonicalize, affine to loops, loops to branches, everything to `llvm`, and the casts that
/// the conversions left are reconciled.
pub fn lower(context: &Context, module: &mut Module) -> Result<(), String> {
    let has = dialects_in(module);
    let (affine, vector, math, memref) = (has.contains("affine"), has.contains("vector"), has.contains("math"), has.contains("memref"));
    // (loops are made by the lowering of the affine and vector ops too)
    let scf = has.contains("scf") || affine || vector;
    let manager = PassManager::new(context);
    manager.add_pass(pass::transform::create_canonicalizer());
    // (a pass for a dialect the module does not use has nothing to do: it is not made to run)
    if affine {
        manager.add_pass(pass::conversion::create_lower_affine());
    }
    // vector transfers become loops, and the lowerings of the vector dialect (masks, shapes, transposes, products) are the vector pass's
    if vector {
        manager.add_pass(pass::conversion::create_vector_to_scf());
    }
    // a `scf.forall` is a parallel loop that combines nothing: MLIR's own pass makes it a `scf.parallel`; parallel loops become `omp` regions, which call
    // the OpenMP runtime linked in (`build.rs`); the rest of the loops become branches
    if scf {
        manager.add_pass(pass::scf::create_scf_forall_to_parallel_loop());
        #[cfg(dark_omp)]
        {
            manager.add_pass(pass::conversion::create_scf_to_open_mp());
            // the conversion puts the body of an `omp` loop in a `memref.alloca_scope`, which may not have several blocks, as it gets when the loops inside it
            // become branches: canonicalizing takes the scope away (the `omp` region is one already)
            manager.add_pass(pass::transform::create_canonicalizer());
        }
        manager.add_pass(pass::conversion::create_scf_to_control_flow());
    }
    // The `math` functions that have no instruction are expanded into simpler ones (`tanh`, `asinh`, `ipowi`, …), and the ops that reshape or window a memref
    // (`collapse_shape`, `subview`, `transpose`, …), which are written with the strided metadata of their source, are expanded too: these work on a function.
    if math || memref {
        let functions = manager.nested_under("func.func");
        if math {
            functions.add_pass(pass::math::create_math_expand_ops_pass());
        }
        if memref {
            functions.add_pass(pass::memref::create_expand_ops_pass());
            functions.add_pass(pass::memref::create_expand_strided_metadata_pass());
        }
    }
    // what has an LLVM form becomes it, and what is left becomes calls of libm (`erf`, `cbrt`, …: that pass takes the whole `math` dialect, so it comes last)
    if math {
        manager.add_pass(pass::conversion::create_math_to_funcs());
        manager.add_pass(pass::conversion::create_math_to_llvm());
        manager.add_pass(pass::conversion::create_math_to_libm());
    }
    if vector {
        manager.add_pass(pass::conversion::create_vector_to_llvm());
    }
    #[cfg(dark_omp)]
    if scf {
        manager.add_pass(pass::conversion::create_open_mp_to_llvm());
    }
    manager.add_pass(pass::conversion::create_to_llvm());
    manager.add_pass(pass::conversion::create_reconcile_unrealized_casts());
    manager.run(module).map_err(|e| format!("{e}"))
}

/// The dialects whose ops a module holds (the part of an op's name before the dot).
fn dialects_in(module: &Module) -> std::collections::HashSet<String> {
    use melior::ir::{BlockLike, OperationRef, RegionLike, operation::OperationLike};
    fn walk(op: OperationRef<'_, '_>, out: &mut std::collections::HashSet<String>) {
        if let Ok(name) = op.name().as_string_ref().as_str() {
            out.insert(name.split('.').next().unwrap_or(name).to_owned());
        }
        for region in op.regions() {
            let mut block = region.first_block();
            while let Some(b) = block {
                let mut inner = b.first_operation();
                while let Some(i) = inner {
                    walk(i, out);
                    inner = i.next_in_block();
                }
                block = b.next_in_region();
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(module.as_operation(), &mut out);
    out
}

/// Gives every function of a module in the `llvm` dialect a `DISubprogram` (from the file and line of its location): translated to LLVM IR the
/// module then carries line tables, which the debugger support of the JIT ([`crate::orc::OrcJit::enable_debugger_support`]) hands to `lldb`/`gdb`.
pub fn add_debug_info(context: &Context, module: &mut Module) -> Result<(), String> {
    let manager = PassManager::new(context);
    manager.add_pass(pass::llvm::create_di_scope_for_llvm_func_op_pass());
    manager.run(module).map_err(|e| format!("{e}"))
}
