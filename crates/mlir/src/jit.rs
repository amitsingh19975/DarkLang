//! MLIR: lowers a module built by [`crate::build`] into the `llvm` dialect.

use melior::{
    Context,
    dialect::DialectRegistry,
    ir::Module,
    pass::{self, PassManager},
    utility::{register_all_dialects, register_all_llvm_translations},
};

#[derive(Default, Clone, Copy)]
struct DialectFlags {
    affine: bool,
    vector: bool,
    math: bool,
    memref: bool,
    memref_realloc: bool,
    scf: bool,
}

/// An MLIR context with the dialects we lower and LLVM translations loaded.
pub fn context() -> Context {
    let registry = DialectRegistry::new();
    register_all_dialects(&registry);
    let context = Context::new();
    context.append_dialect_registry(&registry);
    for dialect in [
        "builtin", "func", "arith", "cf", "llvm", "memref", "scf", "vector", "math", "affine",
        "omp", "ub", "index", "tensor", "complex",
    ] {
        context.get_or_load_dialect(dialect);
    }
    register_all_llvm_translations(&context);
    // our own `gen` dialect (`shim/gen`): generic bodies keep their parameters as `!gen.param<i>` until `gen-specialize`
    // SAFETY: a context we own, and a dialect built against the same MLIR
    unsafe { crate::gen_dialect::dark_mlir_load_gen(context.to_raw()) };
    context
}

/// Lowers `module` to the `llvm` dialect, including canonicalization.
pub fn lower(context: &Context, module: &mut Module) -> Result<(), String> {
    lower_with(context, module, true)
}

/// Lowers `module` to the `llvm` dialect; quick-tier callers pass `canonicalize = false` to skip
/// MLIR's canonicalizer when fast compilation matters more than folding.
pub fn lower_with(context: &Context, module: &mut Module, canonicalize: bool) -> Result<(), String> {
    // generic functions first: instances with concrete types, so nothing after this sees a type parameter
    crate::gen_dialect::specialize(module)?;
    let has = dialects_in(module);
    let scf = has.scf || has.affine || has.vector || has.memref_realloc || has.math;
    let manager = PassManager::new(context);
    manager.enable_verifier(std::env::var_os("DARK_VERIFY_MLIR").is_some());
    if canonicalize {
        manager.add_pass(pass::transform::create_sccp());
        if has.memref {
            manager
                .nested_under("func.func")
                .add_pass(pass::memref::create_fold_mem_ref_alias_ops_pass());
        }
        if has.affine {
            let f = manager.nested_under("func.func");
            // Simplify affine maps/bounds, normalize to 0-based unit step, fuse producer-consumer
            // nests, then scalar-replace load-after-store pairs into SSA registers.
            // (Not `affine-loop-invariant-code-motion`: with a branch in the loop body it can lift
            // an instruction out while leaving what it reads inside; SCF LICM handles that below.)
            f.add_pass(pass::affine::create_simplify_affine_structures());
            f.add_pass(pass::affine::create_affine_loop_normalize());
            f.add_pass(pass::affine::create_affine_loop_fusion());
            f.add_pass(pass::affine::create_affine_scalar_replacement());
        }
        manager.add_pass(pass::transform::create_canonicalizer());
        manager.add_pass(pass::transform::create_cse());
    }
    if has.affine {
        manager.add_pass(pass::conversion::create_lower_affine());
    }
    if has.vector {
        manager.add_pass(pass::conversion::create_vector_to_scf());
    }
    if has.memref_realloc {
        manager
            .nested_under("func.func")
            .add_pass(pass::memref::create_expand_realloc_pass());
    }
    if has.math {
        // Run `math-to-funcs` before `scf-to-control-flow` because it lowers ops like `math.ipowi`
        // into helper functions containing `scf` loops.
        manager.add_pass(pass::conversion::create_math_to_funcs());
    }
    if scf {
        if canonicalize {
            let f = manager.nested_under("func.func");
            f.add_pass(pass::scf::create_scf_for_loop_range_folding());
            f.add_pass(pass::scf::create_scf_for_loop_canonicalization());
            f.add_pass(pass::transform::create_loop_invariant_code_motion());
            f.add_pass(pass::transform::create_loop_invariant_subset_hoisting());
            f.add_pass(pass::scf::create_scf_for_loop_peeling());
            // `scf-for-loop-peeling` introduces `affine.min`/`affine.apply` for peeled bounds.
            manager.add_pass(pass::conversion::create_lower_affine());
        }
        manager.add_pass(pass::scf::create_scf_forall_to_parallel_loop());
        #[cfg(dark_omp)]
        {
            manager.add_pass(pass::conversion::create_scf_to_open_mp());
            manager.add_pass(pass::transform::create_canonicalizer());
        }
        manager.add_pass(pass::conversion::create_scf_to_control_flow());
    }
    if has.memref {
        let functions = manager.nested_under("func.func");
        functions.add_pass(pass::memref::create_expand_ops_pass());
        functions.add_pass(pass::memref::create_expand_strided_metadata_pass());
        // `expand-strided-metadata` emits `affine.apply` ops for strided offset calculations.
        manager.add_pass(pass::conversion::create_lower_affine());
    }
    if has.math {
        manager.add_pass(pass::conversion::create_math_to_llvm());
        manager.add_pass(pass::conversion::create_math_to_libm());
    }
    if canonicalize && (scf || has.memref) {
        manager.add_pass(pass::transform::create_canonicalizer());
        manager.add_pass(pass::transform::create_cse());
    }
    if has.vector {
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

/// Scans `module` with zero allocations to find which dialects need lowering passes.
fn dialects_in(module: &Module) -> DialectFlags {
    use melior::ir::{BlockLike, OperationRef, RegionLike, operation::OperationLike};
    fn walk(op: OperationRef<'_, '_>, out: &mut DialectFlags) {
        if let Ok(name) = op.name().as_string_ref().as_str() {
            match name.split('.').next().unwrap_or(name) {
                "affine" => out.affine = true,
                "vector" => out.vector = true,
                "math" => out.math = true,
                "memref" => {
                    out.memref = true;
                    if name == "memref.realloc" {
                        out.memref_realloc = true;
                    }
                }
                "scf" => out.scf = true,
                _ => {}
            }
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
    let mut out = DialectFlags::default();
    walk(module.as_operation(), &mut out);
    out
}

/// Attaches DWARF `DISubprogram` scopes so ORC's debugger support can hand line tables to `lldb`/`gdb`.
pub fn add_debug_info(context: &Context, module: &mut Module) -> Result<(), String> {
    let manager = PassManager::new(context);
    manager.enable_verifier(std::env::var_os("DARK_VERIFY_MLIR").is_some());
    manager.add_pass(pass::llvm::create_di_scope_for_llvm_func_op_pass());
    manager.run(module).map_err(|e| format!("{e}"))
}
