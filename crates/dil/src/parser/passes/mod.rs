//! The standard pipeline, and the passes it is made of that are not general purpose.
//!
//! ```text
//! verify-structure   what holds of any IR: terminators, branches, visibility, symbols
//! verify-types       every value has a type, ops against their descriptions, returns
//! simplify           round 1: `target-eval` + `fold-constants` in one walk (a `target.if` becomes the
//!                      arm its target takes, a function named for another target goes, arithmetic on
//!                      constants becomes constants). On a generic function this is done once, for
//!                      what does not depend on its parameters, and not once per instance
//! specialize         a generic function called with real types gets an instance, its `gen` ops lowered
//! simplify-instances round 2: the same, but only on the instances `specialize` made (the rest has
//!                      not changed since round 1), where the types are known
//! lower-math         (not in the standard pipelines) a `math` function on a float is a call of the C library function
//! bufferize          tensors become memrefs: `tensor` ops become `memref` ops, a tensor parameter a `{borrow}`
//!                      buffer and a tensor result an `{own}` one (with `memref.dealloc` at the last use of temporaries)
//! ownership          verifies ownership modes, borrows, moves, and leaks (`verify-ownership`; read-only)
//! ownership-instances  the same on the instances: a generic body's values of a type
//! verify-ownership-instances  the ownership of the instances: a generic body's values of a type
//!                      parameter cannot be followed until the type is known
//! verify-dialects    every dialect checks its own ops, on what is left
//! ```
//!
//! **Two rounds, specialization between them.** Optimizing before specializing does the work that
//! every instance shares (the ops a type parameter does not touch) once, and makes the copies
//! smaller and likelier to come out identical (which `specialize` then merges). Optimizing after
//! does what only the real types make possible, such as folding arithmetic whose type was `T`.
//!
//! The dialects are checked last, after the target is settled and the branches that cannot be
//! taken are gone, so a check that depends on the target (assembly against the architecture it is
//! for) never sees a branch meant for another one, and every dialect gets that, not only `asm`.
//! The structure is checked first, because everything after it reads the IR assuming it holds.

mod affine_opt;
mod aos_to_soa;
mod arena_promote;
pub(crate) mod asm_to_llvm;
pub mod assume;
mod bufferize;
pub mod check_access;
mod cold_outline;
mod closure_opt;
mod const_fold;
pub(crate) mod region_tree;
mod coro;
mod dead_fields;
mod devirt;
pub mod egraph;
mod erase_generics;
mod cell_reuse;
mod facts;
mod flatten;
mod forward_context;
mod gvn;
pub mod hl_egraph;
mod inline;
mod ipa;
mod licm;
mod loop_raise;
mod lower;
pub mod lower_asserts;
mod flatten_modules;
mod flatten_symbols;
mod legalize_gpu_vectors;
mod lower_math;
mod lower_scalable_vectors;
mod target_ops;
mod mem2reg;
mod mem_opt;
mod memref_types;
mod niche_simd;
mod ownership;
mod pea;
mod promote;
mod effects;
mod purity;
mod rls;
mod gpu_to_runtime;
mod linalg_to_gpu;
mod shaped_schedule;
mod simplify;
mod simplify_cfg;
mod specialize;
mod speculate_guards;
mod packed;
mod split_slots;
mod sroa;
mod symbol_dce;
pub(crate) mod target_eval;
pub mod to_mlir;
pub mod trace;
mod tco;
pub(crate) mod place_infer;
pub(crate) mod place_tree;
mod threads;
mod thread_context;
pub use forward_context::ForwardContextPass;
pub use thread_context::{ThreadContextPass, CELL_OR, GET_CELL, SET_CELL};
mod strip_checks;
pub mod verify_contracts;
mod vrp;

pub use affine_opt::{
    distribution, fusion, permutation, register_tiling, scalar_replacement, skewing, tiling, unrolling,
    unrolling_and_jamming,
};
pub use aos_to_soa::AosToSoaPass;
pub use arena_promote::ArenaPromotePass;
pub use bufferize::BufferizePass;
pub use cell_reuse::CellReusePass;
pub use closure_opt::ClosureOptPass;
pub use cold_outline::ColdOutlinePass;
pub use const_fold::{ArithFolder, fold_constants};
pub use coro::{
    CoroSplitPass, ExecMode, NeedModes, analyze_suspend_effects, compute_reachable_modes,
};
pub use dead_fields::{DeadFieldsPass, ElimEmptyStructsPass};
pub use devirt::{CompactVTablesPass, DedupVTablesPass, DevirtualizePass, SpeculateDevirtPass};
pub use crate::parser::dialects::dyn_::lower::LowerDynPass;
pub(crate) use const_fold::constant as int_constant;
pub(crate) use const_fold::{exact_reciprocal, float_value, float_zero};
pub use erase_generics::{EraseGenericsPass, LowerGenPass};
pub use facts::ExportFactsPass;
pub use flatten::FlattenAggregatesPass;
pub use gvn::GvnPass;
pub use inline::{number_made_names, InlinePass};
mod check_elim;
pub use check_elim::{CheckElimPass, TRAPPED, USER_ASSERT};
pub use ipa::IpaPass;
pub use licm::LicmPass;
pub use linalg_to_gpu::LinalgToGpuPass;
pub use loop_raise::LoopRaisePass;
pub use lower::{LowerPass, VerifyLoweredPass};
pub use legalize_gpu_vectors::LegalizeGpuVectorsPass;
pub use lower_math::lower_math;
pub use lower_scalable_vectors::{LowerScalableVectorsPass, has_scalable, target_vscale_factor};
pub use target_ops::VerifyTargetOpsPass;
pub use mem2reg::Mem2RegPass;
pub use memref_types::ConvertMemrefTypesPass;
pub use niche_simd::NicheSimdPass;
pub use ownership::{AuditOwnershipPass, OwnershipVerifyPass, StripOwnershipPass};
pub use pea::PeaPass;
pub use promote::PromoteAllocsPass;
pub use purity::{PurityPass, PurityVerifyPass, pure_function_names};
pub use rls::{RlsFinalPass, RlsPass};
pub use gpu_to_runtime::{
    AotMslArtifact, AotParamSource, GpuToRuntimePass, HoistGpuExtractsPass, InlineGpuLaunchesPass,
    call_msl_emitter, has_msl_emitter, install_msl_emitter, set_precomputed_msl,
};
pub use shaped_schedule::ShapedSchedulePass;
pub use simplify::{simplify, simplify_instances, simplify_patterns};
pub use simplify_cfg::SimplifyCfgPass;
pub use specialize::{SpecializePass, defer_for_mlir, kept_for_mlir};
pub use speculate_guards::SpeculateGuardsPass;
pub use packed::LowerPackedPass;
pub use split_slots::split_slots;
pub use sroa::SroaPass;
pub use symbol_dce::SymbolDcePass;
pub(crate) use symbol_dce::find_dead;
pub use target_eval::target_eval;
pub use to_mlir::{CheckMlirPass, MlirFallbackPass};
pub use tco::TcoPass;
pub use strip_checks::StripChecksPass;
pub use verify_contracts::{VerifyContractsPass, proof_cache_dir};
pub use vrp::VrpPass;

use crate::parser::{
    pass::{PassRegistry, PassTarget, Pipeline},
    verify::{DialectVerifyPass, StructuralVerifyPass, TypeVerifyPass},
};

/// The first pipeline, written as pass names: check, then optimize what needs no instance.
pub const OPTIMIZE: &str =
    "verify-structure, verify-types, verify-target-ops, bufferize, ownership, verify-purity, verify-effects, simplify";

/// The second pipeline: specialize, apply the optimizing round again to what that made, check.
pub const SPECIALIZE: &str = "specialize, simplify-instances, ownership-instances, verify-dialects";

/// The second pipeline of the native path: MLIR specializes what it can hold generically (`gen-specialize`), so this makes instances
/// only of the rest (`specialize-for-mlir`).
/// The attribute of an `llvm.unreachable` that follows a call of a function returning `never`: the types say it is not
/// reached, so it is no claim for `verify-contracts` to prove.
pub const AFTER_NEVER: &str = "after_never";
/// The attribute of a function whose call claims that it is not reached, to be proved by `verify-contracts`.
pub const CLAIMS_UNREACHABLE: &str = "claims_unreachable";
/// The attribute of a `cf.panic` that stands for an `assert` still to be proved.
pub const ASSERT_SINK: &str = "assert_sink";

pub const SPECIALIZE_FOR_MLIR: &str = "specialize-for-mlir, simplify-instances, ownership-instances, verify-dialects, check-elim-asked";

/// Both, one after the other: the pass names the standard pipeline is written with.
pub const STANDARD: &str = "verify-structure, verify-types, verify-target-ops, bufferize, ownership, verify-purity, verify-effects, simplify, specialize, simplify-instances, ownership-instances, verify-dialects";

/// The lowering pipeline, after the standard one (`dark --check --lower`), for what runs the IR itself (the VM, a
/// debug build): the generic functions nothing reaches go first (only concrete code runs, and a template is not lowered) and a `gen` op on a
/// concrete type becomes the op it means (`lower-gen`), then every dialect but `memref` is lowered until none is left (structured control flow becomes blocks
/// and branches), then the stack slots that are only loaded and stored become values, which they can only be once
/// every access is in one CFG region, and last `memref` becomes `ptr` (what was not promoted). Only cheap clean-up
/// besides: what a backend that optimizes (MLIR, Cranelift) does better is left to it, and structs stay values (MLIR has
/// them; a backend that has none runs `flatten-aggregates` itself), and it takes the IR from the
/// standard pipeline as it is, without lowering.
pub const LOWER: &str = "semantics-facts, erase-generics, lower-gen, flatten-symbols, lower-control-vm, lower-packed, simplify-cfg, promote-allocs, split-slots, mem2reg, devirtualize, compact-vtables, lower-vm, convert-memref-types, sroa, strip-ownership, simplify, simplify-cfg, symbol-dce, verify-structure, verify-types, verify-lowered";

/// Optimizing pipeline for devirtualization, hot-loop virtual specialization & inlining,
/// vtable compaction & deduplication, dead struct field & empty tag struct elimination,
/// loop-invariant hoisting, and dead-symbol elimination.
pub const OPT: &str = "semantics-facts, lower-scalable-vectors, flatten-scalable-aggregates, forward-context, devirtualize, hl-egraph, tco, inline, forward-context, simplify, simplify-cfg, closure-opt, simplify, simplify-cfg, loop-raise, sroa, mem2reg, speculate-guards, vrp, purity, hl-egraph, licm-early, pea, cell-reuse, arena-promote, rls, aos-to-soa, niche-simd, shaped-schedule, cold-outline, closure-opt, ipa, inline, simplify, simplify-cfg, loop-raise, sroa, mem2reg, promote-allocs, arena-promote, gvn, vrp, simplify-cfg, purity, gvn, simplify, forward-context, devirtualize, hl-egraph, licm-early, pea, cell-reuse, rls, aos-to-soa, niche-simd, shaped-schedule, closure-opt, ipa, inline, simplify-cfg, simplify, compact-vtables, dedup-vtables, forward-context, devirtualize, speculate-devirt-loops, inline, simplify-cfg, simplify, mem2reg, promote-allocs, arena-promote, simplify-cfg, simplify, closure-opt, simplify, ipa, inline, closure-opt, simplify, inline, simplify-cfg, gvn, vrp, simplify-cfg, purity, gvn, simplify, dead-fields, elim-empty-structs, licm, rls-final, symbol-dce";

/// Like [`OPT`], plus guarded polymorphic inline-cache devirtualization (`speculate-devirt`)
/// across all call sites (not only hot loops) for closed-world traits with 2 live implementors.
pub const OPT_SPECULATE: &str = "semantics-facts, lower-scalable-vectors, flatten-scalable-aggregates, forward-context, devirtualize, hl-egraph, tco, inline, forward-context, simplify, simplify-cfg, closure-opt, simplify, simplify-cfg, loop-raise, sroa, mem2reg, speculate-guards, vrp, purity, hl-egraph, licm-early, pea, cell-reuse, arena-promote, rls, aos-to-soa, niche-simd, shaped-schedule, cold-outline, closure-opt, ipa, inline, simplify, simplify-cfg, loop-raise, sroa, mem2reg, promote-allocs, arena-promote, gvn, vrp, simplify-cfg, purity, gvn, simplify, forward-context, devirtualize, hl-egraph, licm-early, pea, cell-reuse, rls, aos-to-soa, niche-simd, shaped-schedule, closure-opt, ipa, inline, simplify-cfg, simplify, compact-vtables, dedup-vtables, forward-context, devirtualize, speculate-devirt, inline, simplify-cfg, simplify, mem2reg, promote-allocs, arena-promote, simplify-cfg, simplify, closure-opt, simplify, ipa, inline, closure-opt, simplify, inline, simplify-cfg, gvn, vrp, simplify-cfg, purity, gvn, simplify, dead-fields, elim-empty-structs, licm, rls-final, symbol-dce";

/// What the VM runs first: the checks and the passes the meaning of the program needs (tensors to buffers, generics to instances), and no
/// optimization. The VM starts fast and the JIT, which takes the hot functions, has the optimizing passes (`STANDARD`, `LOWER`).
/// [`VM_CHECKS`] for a module that was optimized: ownership and loans are about the program as written, and an optimizer takes that apart
/// (a callee's body inlined into its caller has none of the callee's signature). The program is checked before it is optimized.
pub const VM_CHECKS_OPTIMIZED: &str =
    "verify-structure, verify-types, verify-target-ops, bufferize, verify-purity, verify-effects, target-eval, specialize, target-eval, verify-dialects, check-elim-asked";
pub const VM_CHECKS: &str = "verify-structure, verify-types, verify-target-ops, bufferize, ownership, verify-purity, verify-effects, target-eval, specialize, target-eval, ownership-instances, verify-dialects, check-elim-asked";

/// What the VM runs to lower: only the lowerings it needs to run the IR (`LOWER` without its clean-up and its promotions), after dropping
/// the generic functions nothing reaches.
pub const VM_LOWER: &str = "semantics-facts, erase-generics, lower-gen, flatten-symbols, lower-control-vm, tco-annotated, lower-packed, check-ranges, simplify-cfg, mem2reg, lower-vm, convert-memref-types, strip-ownership, symbol-dce, verify-structure, verify-types, verify-lowered";

/// Fast VM lowering pipeline for compiler-emitted comptime IR: skips the three trailing
/// verifier passes in release builds while keeping full verification in debug builds.
#[cfg(not(debug_assertions))]
pub const VM_LOWER_COMPTIME: &str = "semantics-facts, erase-generics, lower-gen, flatten-symbols, lower-control-vm, tco-annotated, lower-packed, check-ranges, simplify-cfg, mem2reg, lower-vm, convert-memref-types, strip-ownership, symbol-dce";

#[cfg(debug_assertions)]
pub const VM_LOWER_COMPTIME: &str = VM_LOWER;

/// The first pipeline: the structure and the types are checked, then the code is optimized as far
/// as it can be without knowing the types a generic function gets (the ops
/// a type parameter does not touch, target selection, constant folding). Nothing is specialized.
pub fn optimize_pipeline() -> Pipeline {
    let mut pipeline = Pipeline::new(PassTarget::Module);
    pipeline
        .add(StructuralVerifyPass)
        .add(TypeVerifyPass)
        .add(VerifyTargetOpsPass)
        .add(BufferizePass)
        .add(OwnershipVerifyPass::default())
        .add(PurityVerifyPass)
        .add(effects::VerifyEffectsPass)
        .add(simplify());
    pipeline
}

/// The lowering pipeline: [`LOWER`]. Optimizing is the backend's job (MLIR), so no pipeline runs the optimizing passes
/// (`affine-loop-*`, `licm`, `inline`, `gvn`, ...); they stay registered by name for a pipeline written by hand.
pub fn lower_pipeline() -> Pipeline {
    let mut pipeline = Pipeline::new(PassTarget::Module);
    pipeline
        .add(assume::semantics_facts())
        .add(EraseGenericsPass::default())
        .add(LowerGenPass)
        .add(flatten_symbols::FlattenSymbolsPass)
        .add(LowerPass::control_for_vm())
        .add(LowerPackedPass)
        .add(SimplifyCfgPass)
        .add(PromoteAllocsPass::default())
        .add(split_slots())
        .add(Mem2RegPass)
        .add(DevirtualizePass::default())
        .add(CompactVTablesPass)
        .add(LowerPass::for_vm())
        .add(ConvertMemrefTypesPass)
        .add(SroaPass)
        .add(StripOwnershipPass)
        .add(simplify())
        .add(SimplifyCfgPass)
        .add(SymbolDcePass)
        .add(StructuralVerifyPass)
        .add(TypeVerifyPass)
        .add(VerifyLoweredPass);
    pipeline
}

/// The second pipeline: generic functions are specialized, the optimizing round of the first
/// pipeline is applied again, now to the instances, where the types are known (only when there are
/// instances), and the dialects check what is left.
pub fn specialize_pipeline() -> Pipeline {
    let mut pipeline = Pipeline::new(PassTarget::Module);
    pipeline
        .add(SpecializePass::default())
        .add(simplify_instances())
        .add(OwnershipVerifyPass {
            instances: true,
            ..OwnershipVerifyPass::default()
        })
        .add(DialectVerifyPass::new());
    pipeline
}

/// The first pipeline and then the second (see the module docs for why two rounds).
pub fn standard_pipeline() -> Pipeline {
    let mut pipeline = optimize_pipeline();
    pipeline.append(specialize_pipeline());
    pipeline
}

/// Makes the standard passes available by name (`Pipeline::parse(STANDARD, &registry)`).
pub fn register_standard(registry: &mut PassRegistry) {
    registry
        .register("verify-structure", || StructuralVerifyPass)
        .register("verify-types", || TypeVerifyPass)
        .register("specialize", SpecializePass::default)
        .register("specialize-for-mlir", SpecializePass::for_mlir)
        .register("erase-generics", EraseGenericsPass::default)
        .register("erase-generics-for-library", EraseGenericsPass::for_library)
        .register("lower-gen", LowerGenPass::default)
        .register("simplify", simplify)
        .register("simplify-patterns", simplify_patterns)
        .register("simplify-instances", simplify_instances)
        .register("target-eval", target_eval)
        .register("fold-constants", fold_constants)
        .register("devirtualize", DevirtualizePass::default)
        .register("closure-opt", ClosureOptPass::default)
        .register("devirtualize-local", DevirtualizePass::local_only)
        .register("compact-vtables", CompactVTablesPass::default)
        .register("dedup-vtables", DedupVTablesPass::default)
        .register("speculate-devirt-loops", SpeculateDevirtPass::loops_only)
        .register("speculate-devirt", SpeculateDevirtPass::default)
        .register("speculate-devirt-3", || SpeculateDevirtPass {
            max_targets: 3,
            loops_only: false,
        })
        .register("speculate-devirt-4", SpeculateDevirtPass::defunc)
        .register("defunc-dyn", SpeculateDevirtPass::defunc)
        .register("dead-fields", DeadFieldsPass::default)
        .register("elim-empty-structs", ElimEmptyStructsPass::default)
        .register("lower-dyn", LowerDynPass::default)
        .register("mem2reg", Mem2RegPass::default)
        .register("lower", LowerPass::default)
        .register("licm", LicmPass::default)
        .register("licm-early", LicmPass::without_dyn_hoist)
        .register("inline", InlinePass::default)
        .register("check-elim", CheckElimPass::default)
        .register("check-elim-trap", || CheckElimPass { trap: true, ..CheckElimPass::default() })
        .register("check-elim-asked", || CheckElimPass { asked: true, ..CheckElimPass::default() })
        .register("sroa", SroaPass::default)
        .register("legalize-gpu-vectors", LegalizeGpuVectorsPass::default)
        .register("lower-scalable-vectors", LowerScalableVectorsPass::default)
        .register("flatten-scalable-aggregates", FlattenAggregatesPass::scalable_only)
        .register("gvn", GvnPass::default)
        .register("hl-egraph", hl_egraph::HlEGraphPass::default)
        .register("speculate-guards", SpeculateGuardsPass::default)
        .register("rls", RlsPass::default)
        .register("rls-final", RlsFinalPass::default)
        .register("cell-reuse", CellReusePass::default)
        .register("pea", PeaPass::default)
        .register("aos-to-soa", AosToSoaPass::default)
        .register("arena-promote", ArenaPromotePass::default)
        .register("niche-simd", NicheSimdPass::default)
        .register("gpu-to-runtime", GpuToRuntimePass::default)
        .register("linalg-to-gpu", LinalgToGpuPass::default)
        .register("inline-gpu-launches", InlineGpuLaunchesPass::default)
        .register("hoist-gpu-extracts", HoistGpuExtractsPass::default)
        .register("shaped-schedule", ShapedSchedulePass::default)
        .register("egraph", egraph::EGraphPass::default)
        .register("hoist-common", egraph::HoistPass::default)
        .register("float-egraph", egraph::FloatEGraphPass::default)
        .register("export-facts", ExportFactsPass::default)
        .register("affine-loop-fusion", fusion)
        .register("affine-loop-fission", distribution)
        .register("affine-loop-interchange", permutation)
        .register("affine-loop-tile", tiling)
        .register("affine-loop-unroll", unrolling)
        .register("affine-loop-register-tile", register_tiling)
        .register("affine-scalrep", scalar_replacement)
        .register("affine-loop-skew", skewing)
        .register("affine-loop-unroll-jam", unrolling_and_jamming)
        .register("lower-packed", LowerPackedPass::default)
        .register("split-slots", split_slots)
        .register("flatten-aggregates", FlattenAggregatesPass::default)
        .register("check-mlir", CheckMlirPass::default)
        .register("mlir-fallback", MlirFallbackPass::default)
        .register("verify-lowered", VerifyLoweredPass::default)
        .register("purity", PurityPass::default)
        .register("strip-checks", StripChecksPass::default)
        .register("verify-contracts", VerifyContractsPass::default)
        .register("vrp", VrpPass::default)
        .register("tco", TcoPass::default)
        .register("tco-annotated", || TcoPass { annotated_only: true })
        .register("thread-context", ThreadContextPass::default)
        .register("forward-context", ForwardContextPass::default)
        .register("region-summary", region_tree::RegionSummaryPass::default)
        .register("loop-raise", LoopRaisePass::default)
        .register("ipa", IpaPass::default)
        .register("cold-outline", ColdOutlinePass::default)
        .register("coro-split", CoroSplitPass::default)
        .register("verify-purity", PurityVerifyPass::default)
        .register("verify-effects", effects::VerifyEffectsPass::default)
        .register("symbol-dce", SymbolDcePass::default)
        .register("promote-allocs", PromoteAllocsPass::default)
        .register("simplify-cfg", SimplifyCfgPass::default)
        .register("convert-memref-types", ConvertMemrefTypesPass::default)
        .register("bufferize", BufferizePass::default)
        .register("lower-math", lower_math)
        .register("verify-target-ops", VerifyTargetOpsPass::default)
        .register("check-accesses", check_access::check_accesses)
        .register(
            "check-accesses-in-place",
            check_access::check_accesses_in_place,
        )
        .register("check-indices", check_access::check_indices)
        .register("lower-asserts", lower_asserts::lower_asserts)
        .register("flatten-modules", flatten_modules::flatten_modules)
        .register("flatten-symbols", || flatten_symbols::FlattenSymbolsPass)
        .register("assume-ranges", assume::assume_ranges)
        .register("check-ranges", assume::check_ranges)
        .register("semantics-facts", assume::semantics_facts)
        .register("strip-ownership", StripOwnershipPass::default)
        .register("verify-ownership", OwnershipVerifyPass::default)
        .register("ownership", OwnershipVerifyPass::default)
        .register("ownership-instances", || OwnershipVerifyPass {
            instances: true,
            ..OwnershipVerifyPass::default()
        })
        .register("verify-ownership-instances", || OwnershipVerifyPass {
            instances: true,
            ..OwnershipVerifyPass::default()
        })
        .register("explain-ownership", || OwnershipVerifyPass {
            explain: true,
            ..OwnershipVerifyPass::default()
        })
        .register("audit-ownership", || AuditOwnershipPass)
        .register("explain-places", place_infer::ExplainPlacesPass::default)
        .register("lower-control", LowerPass::control)
        .register("lower-control-vm", LowerPass::control_for_vm)
        .register("lower-vm", LowerPass::for_vm)
        .register("verify-dialects", DialectVerifyPass::new);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        parser::{ir::module::Module, pass::PassManager},
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use dark_lang_features::{
        cpu::CpuArch, os::OperatingSystem, target::TargetSpec, triple::TargetTriple,
    };

    /// What running the standard pipeline on `src` for `arch` gives: the module as text, the
    /// diagnostics (boxes and wrapping flattened), and whether it ran clean.
    fn standard(src: &str, arch: CpuArch) -> (String, String, bool) {
        standard_for(
            src,
            TargetSpec::new(TargetTriple::new(arch, OperatingSystem::Linux)),
        )
    }

    fn standard_for(src: &str, spec: TargetSpec) -> (String, String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        c.module.target = spec;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.set_pipeline(standard_pipeline()).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
    }

    fn text_of(ctx: &crate::parser::ir::context::Context, module: &Module) -> String {
        text(ctx, module)
    }

    fn text(ctx: &crate::parser::ir::context::Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(ctx, module)
            .unwrap();
        out
    }

    fn flatten(report: &str) -> String {
        report
            .chars()
            .map(|c| {
                if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎".contains(c) {
                    ' '
                } else {
                    c
                }
            })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Assembly for two architectures, each in the branch for its own target.
    const GUARDED: &str = "func.func @f(%a: i64) {\n\
        target.if {arch = \"aarch64\"} {\n\
          asm.block aarch64 ins(x0 = %a) {\n    add x0, x0, x0\n  }\n\
        } else {\n\
          asm.block x86_64 ins(rax = %a) {\n    add rax, rax\n  }\n\
        }\n\
        func.return\n}";

    #[test]
    fn the_branch_for_another_target_is_gone_before_the_dialects_are_checked() {
        let (text, report, ok) = standard(GUARDED, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(
            text.contains("asm.block aarch64") && !text.contains("x86_64"),
            "{text}"
        );
        assert!(!text.contains("target.if"), "the query is gone: {text}");

        let (text, report, ok) = standard(GUARDED, CpuArch::X86_64);
        assert!(ok, "{report}");
        assert!(
            text.contains("asm.block x86_64") && !text.contains("aarch64"),
            "{text}"
        );
    }

    /// One body per architecture, chosen by a `target.if` chain.
    const CHAIN: &str = "func.func @f(%a: i64) {\n\
        target.if {arch = \"aarch64\"} {\n    asm.block aarch64 ins(x0 = %a) { nop }\n  } \
        else if {arch = \"x86_64\", os = \"linux\"} {\n    asm.block x86_64 ins(rax = %a) { nop }\n  } \
        else {\n    asm.block riscv64 ins(a0 = %a) { nop }\n  }\n\
        func.return\n}";

    #[test]
    fn a_target_if_chain_keeps_the_first_arm_that_holds() {
        for (arch, kept, gone) in [
            (CpuArch::AArch64, "asm.block aarch64", ["x86_64", "riscv64"]),
            (CpuArch::X86_64, "asm.block x86_64", ["aarch64", "riscv64"]),
            (CpuArch::RiscV64, "asm.block riscv64", ["aarch64", "x86_64"]),
        ] {
            let (text, report, ok) = standard(CHAIN, arch);
            assert!(ok, "{report}");
            assert!(
                text.contains(kept) && gone.iter().all(|g| !text.contains(g)),
                "{text}"
            );
            assert!(
                !text.contains("target.if") && !text.contains("target.yield"),
                "{text}"
            );
        }
        // no arm holds and there is no `else`: nothing is left
        let src = "func.func @f(%a: i64) {\n target.if {arch = \"aarch64\"} { asm.block aarch64 ins(x0 = %a) { nop } }\n func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::X86_64);
        assert!(ok, "{report}");
        assert!(
            !text.contains("asm.block") && !text.contains("target.if"),
            "{text}"
        );
    }

    #[test]
    fn target_ifs_nest() {
        let src = "func.func @f(%a: i64) {\n target.if {os = \"linux\"} {\n  target.if {arch = \"aarch64\"} { asm.block aarch64 ins(x0 = %a) { nop } } else { asm.block x86_64 ins(rax = %a) { nop } }\n }\n func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(
            text.contains("asm.block aarch64")
                && !text.contains("x86_64")
                && !text.contains("target.if"),
            "{text}"
        );
    }

    /// A generic body says what it does to a parameter with `gen` ops (`doc/generics.md`), checked once where it is written.
    const ADD: &str = "func.func @add(%a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %s = gen.add %a, %b : !gen.t<0: number>\n func.return %s : !gen.t<0: number>\n}\n";

    #[test]
    fn a_generic_body_works_for_every_type_its_bound_allows() {
        for ty in ["i32", "f32", "i64", "f64"] {
            let src = format!(
                "{ADD}func.func @main(%x: {ty}) {{\n %r = func.call @add(%x, %x) : ({ty}, {ty}) -> {ty}\n func.return\n}}"
            );
            let (_, report, ok) = standard(&src, CpuArch::AArch64);
            assert!(ok, "{ty}: {report}");
        }
    }

    #[test]
    fn a_concrete_op_on_a_parameter_is_refused_where_it_is_written() {
        let src = "func.func @add(%a: !gen.t<0: integer>, %b: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %s = arith.addi %a, %b : !gen.t<0: integer>\n func.return %s : !gen.t<0: integer>\n}";
        // it is refused when the function is converted, at the op
        let c = run(src);
        assert!(
            c.has_error && c.diagnostics.contains("E244") && c.diagnostics.contains("gen.add"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn an_unbounded_parameter_is_type_and_can_only_be_passed_on() {
        let id = "func.func @id(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\nfunc.func @m(%x: f64) -> f64 {\n %r = func.call @id(%x) : (f64) -> f64\n func.return %r : f64\n}";
        let (_, report, ok) = standard(id, CpuArch::AArch64);
        assert!(ok, "{report}");
        // `!gen.t<0>` is bounded by `type`, and prints as it was written
        assert!(crate::testing::convert::round_trip(id).contains("@id(%a: !gen.t<0>) -> !gen.t<0>"));
        let add = "func.func @add(%a: !gen.t<0>) -> !gen.t<0> {\n %s = gen.add %a, %a : !gen.t<0>\n func.return %s : !gen.t<0>\n}";
        let (_, report, ok) = standard(add, CpuArch::AArch64);
        assert!(!ok && report.contains("E241"), "`type` gives no operation: {report}");
    }

    #[test]
    fn a_pointer_reads_writes_and_steps_over_the_type_the_op_names() {
        let src = "func.func @f(%n: index) -> i64 {\n %m = memref.alloca(%n) : memref<?xi64>\n %a_aligned = memref.extract_aligned_pointer_as_index %m : memref<?xi64>\n %a = llvm.inttoptr %a_aligned : index to !llvm.ptr\n %one = arith.constant 1 : index\n %z = arith.constant 7 : i64\n \
            llvm.store %z, %a : i64, !llvm.ptr\n %q = llvm.getelementptr %a[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = llvm.load %q : !llvm.ptr -> i64\n %i = llvm.ptrtoint %q : !llvm.ptr to i64\n \
            %p = llvm.inttoptr %i : i64 to !llvm.ptr\n %null = llvm.mlir.zero : !llvm.ptr\n func.return %v : i64\n}";
        let text = crate::testing::convert::round_trip(src);
        for line in [
            "memref.extract_aligned_pointer_as_index %m : memref<?xi64>",
            "llvm.store %z, %a : i64, !llvm.ptr",
            "llvm.getelementptr %a[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64",
            "llvm.load %q : !llvm.ptr -> i64",
            "llvm.ptrtoint %q : !llvm.ptr to i64",
            "llvm.inttoptr %i : i64 to !llvm.ptr",
            "llvm.mlir.zero",
        ] {
            assert!(text.contains(line), "{line} in\n{text}");
        }
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        // the trait `type` fits it
        let src = "func.func @id(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\nfunc.func @m(%p: !llvm.ptr) {\n %q = func.call @id(%p) : (!llvm.ptr) -> !llvm.ptr\n func.return\n}";
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
    }

    #[test]
    fn an_array_may_have_a_length_that_is_a_parameter() {
        let src = "func.func @first(%a: array<#gen.v<1>x!gen.t<0>>) -> !gen.t<0> {\n %x = array.extract %a, 0 : array<#gen.v<1>x!gen.t<0>>\n func.return %x : !gen.t<0>\n}\n\
            func.func @m(%p: i32, %q: i32) -> i32 {\n %a = array.make %p, %q : array<2xi32>\n %r = func.call @first(%a) : (array<2xi32>) -> i32\n func.return %r : i32\n}";
        let text = crate::testing::convert::round_trip(src);
        assert!(text.contains("array<#gen.v<1>x!gen.t<0>>"), "{text}");
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
    }

    #[test]
    fn a_buffers_address_converts_and_only_a_memref_has_one() {
        let src = "func.func @f(%m: memref<4xi32>) {\n %a_aligned = memref.extract_aligned_pointer_as_index %m : memref<4xi32>\n %a = llvm.inttoptr %a_aligned : index to !llvm.ptr\n func.return\n}";
        let text = crate::testing::convert::round_trip(src);
        for line in ["%a_aligned = memref.extract_aligned_pointer_as_index %m : memref<4xi32>", "llvm.inttoptr %a_aligned : index to !llvm.ptr"] {
            assert!(text.contains(line), "{line} in\n{text}");
        }
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");

        let said = |src: &str| {
            let c = crate::testing::convert::run(src);
            assert!(c.has_error, "{src}");
            c.diagnostics
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert!(
            said("func.func @f(%x: i32) {\n %a_aligned = memref.extract_aligned_pointer_as_index %x : i32\n %a = llvm.inttoptr %a_aligned : index to !llvm.ptr\n func.return\n}")
                .contains("memref")
        );
    }

    const OPTION: &str = "type.def @Option = struct<tag: i1, some: !gen.t<0>>\n\
        type.def @Result = struct<tag: i1, ok: !gen.t<0>, err: !gen.t<1>>\n";

    #[test]
    fn option_and_result_are_a_struct_of_a_tag_and_the_payloads() {
        // written with the alias everywhere, over a type parameter, and called with real types
        let src = format!(
            "{OPTION}\
            func.func @some(%x: !gen.t<0>) -> @Option<!gen.t<0>> {{\n\
             %t = arith.constant true\n\
             %o = struct.make %t, %x : @Option<!gen.t<0>>\n\
             func.return %o : @Option<!gen.t<0>>\n}}\n\
            func.func @unwrap_or(%o: @Option<!gen.t<0>>, %d: !gen.t<0>) -> !gen.t<0> {{\n\
             %tag = struct.extract %o, tag : @Option<!gen.t<0>>\n\
             cf.cond_br %tag, ^yes, ^no\n\
            ^yes:\n\
             %v = struct.extract %o, some : @Option<!gen.t<0>>\n\
             func.return %v : !gen.t<0>\n\
            ^no:\n func.return %d : !gen.t<0>\n}}\n\
            func.func @ok(%x: !gen.t<0>, %e: !gen.t<1>) -> @Result<!gen.t<0>, !gen.t<1>> {{\n\
             %t = arith.constant true\n\
             %r = struct.make %t, %x, %e : @Result<!gen.t<0>, !gen.t<1>>\n\
             func.return %r : @Result<!gen.t<0>, !gen.t<1>>\n}}\n\
            func.func @main(%x: i32, %d: i32, %f: f32) -> i32 {{\n\
             %o = func.call @some<i32>(%x) : (i32) -> @Option<i32>\n\
             %v = func.call @unwrap_or<i32>(%o, %d) : (@Option<i32>, i32) -> i32\n\
             %r = func.call @ok<i32, f32>(%x, %f) : (i32, f32) -> @Result<i32, f32>\n\
             func.return %v : i32\n}}"
        );
        let (text, report, ok) = standard(&src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        // each generic function got an instance with the real payload type
        assert!(
            text.contains("func.func @\"some$i32\"")
                && text.contains("func.func @\"unwrap_or$i32\""),
            "{text}"
        );
    }

    #[test]
    fn a_wrong_field_of_an_option_is_caught() {
        let src = format!("{OPTION}func.func @f(%o: @Option<i32>) {{\n %t = struct.extract %o, kind : @Option<i32>\n func.return\n}}");
        let c = crate::testing::convert::run(&src);
        assert!(c.has_error && c.diagnostics.contains("kind"), "{}", c.diagnostics);
    }

    #[test]
    fn a_slot_used_in_a_loop_is_promoted_after_the_loop_is_lowered() {
        let src = "func.func @sum(%n: index) -> i32 {\n %m = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n %c0 = arith.constant 0 : index\n \
            %c1 = arith.constant 1 : index\n %zero = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n memref.store %zero, %m[%z] : memref<1xi32>\n \
            scf.for %i = %c0 to %n step %c1 {\n %t = memref.load %m[%z] : memref<1xi32>\n %u = arith.addi %t, %one : i32\n memref.store %u, %m[%z] : memref<1xi32>\n }\n \
            %r = memref.load %m[%z] : memref<1xi32>\n func.return %r : i32\n}";
        // before the lowering the accesses are in a nested region: the slot stays in memory
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("memref.alloca") && text.contains("scf.for"),
            "{text}"
        );
        // after it they are in one CFG region
        let mut c = run(src);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.set_pipeline(lower_pipeline()).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let text = text_of(&c.ctx, &c.module);
        assert!(ok, "{}\n{text}", flatten(&capture.take()));
        assert!(
            !text.contains("memref.") && !text.contains("scf."),
            "{text}"
        );
    }

    #[test]
    fn a_big_module_is_checked_from_its_arenas_and_finds_what_a_walk_would() {
        // past the size from which the verifiers take the ops and regions from the arenas
        let mut src: String = (0..7000)
            .map(|k| format!("func.func @f{k}(%a: i32) -> i32 {{\n %c = arith.addi %a, %a : i32\n func.return %c : i32\n}}\n"))
            .collect();
        // a value used where its definition does not dominate the use: the structure check's
        src += "func.func @bad(%a: i32) -> i32 {\n cf.br ^b\n^c:\n %x = arith.addi %a, %a : i32\n cf.br ^b\n^b:\n func.return %x : i32\n}\n";
        let (_, report, ok) = standard(&src, CpuArch::AArch64);
        assert!(
            !ok,
            "the mistake is found among thousands of correct functions"
        );
        assert_eq!(report.matches("E070").count(), 1, "{report}");
        // and a module with nothing wrong in it passes
        let clean: String = (0..7000)
            .map(|k| format!("func.func @f{k}(%a: i32) -> i32 {{\n %c = arith.addi %a, %a : i32\n func.return %c : i32\n}}\n"))
            .collect();
        let (_, report, ok) = standard(&clean, CpuArch::AArch64);
        assert!(ok, "{report}");
    }

    #[test]
    fn what_a_pointer_op_takes_is_checked() {
        let said = |src: &str| {
            let c = crate::testing::convert::run(src);
            assert!(c.has_error, "{src}");
            c.diagnostics
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert!(
            said("func.func @f(%x: i32) {\n %v = llvm.load %x : i32 -> i32\n func.return\n}")
                .contains("must be !llvm.ptr, found i32")
        );
        assert!(
            said("func.func @f(%x: i32) {\n %r = llvm.ptrtoint %x : i32 to i64\n func.return\n}")
                .contains("must be !llvm.ptr, found i32")
        );
        assert!(
            said("func.func @f(%p: !llvm.ptr) {\n %r = llvm.inttoptr %p : !llvm.ptr to !llvm.ptr\n func.return\n}")
                .contains("must be an integer type, found !llvm.ptr")
        );
        assert!(
            said("func.func @f(%p: !llvm.ptr) {\n %v = llvm.load %p : !llvm.ptr -> (i32) -> i32\n func.return\n}")
                .contains("cannot lead to")
        );
        // arithmetic on an address goes through an integer
        assert!(
            said("func.func @f(%p: !llvm.ptr) {\n %s = arith.addi %p, %p : !llvm.ptr\n func.return\n}")
                .contains("must be an integer type, found !llvm.ptr")
        );
    }

    const MIX: &str = "func.func @mix(%a: !gen.t<0: number>, %b: !gen.t<0: number>) -> !gen.t<0: number> {\n %s = gen.add %a, %b : !gen.t<0: number>\n func.return %s : !gen.t<0: number>\n}\n";

    #[test]
    fn a_generic_function_called_with_real_types_gets_an_instance_per_set_of_types() {
        let src = format!(
            "{MIX}func.func @main(%x: i32, %y: f32) {{\n %p = func.call @mix(%x, %x) : (i32, i32) -> i32\n %q = func.call @mix(%y, %y) : (f32, f32) -> f32\n func.return\n}}"
        );
        let (text, report, ok) = standard(&src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        // each instance holds the meaning of `gen.add` for its type, and no `gen` op
        let instance = |name: &str| {
            let at = text
                .find(&format!("@\"{name}\"("))
                .unwrap_or_else(|| panic!("no {name} in\n{text}"));
            text[at..].split("\n}").next().unwrap().to_owned()
        };
        let int = instance("mix$i32");
        assert!(
            int.contains("arith.addi") && !int.contains("arith.addf") && !int.contains("gen."),
            "{int}"
        );
        let float = instance("mix$f32");
        assert!(
            float.contains("arith.addf")
                && !float.contains("arith.addi")
                && !float.contains("gen."),
            "{float}"
        );
        // the calls name them, and the generic function is still there
        assert!(
            text.contains("func.call @\"mix$i32\"(%x, %x)")
                && text.contains("func.call @\"mix$f32\"(%y, %y)"),
            "{text}"
        );
        assert!(text.contains("func.func @mix("), "{text}");
    }

    #[test]
    fn calls_with_the_same_types_share_one_instance() {
        let src = format!(
            "{MIX}func.func @main(%x: i32) {{\n %a = func.call @mix(%x, %x) : (i32, i32) -> i32\n %b = func.call @mix(%a, %x) : (i32, i32) -> i32\n %c = func.call @mix(%b, %a) : (i32, i32) -> i32\n func.return\n}}"
        );
        let (text, report, ok) = standard(&src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert_eq!(text.matches("func.func @\"mix$i32\"").count(), 1, "{text}");
        assert_eq!(text.matches("func.call @\"mix$i32\"").count(), 3, "{text}");
    }

    #[test]
    fn instances_that_come_out_identical_are_one_function() {
        // position 0 is not used, so `g<f32, i32>` and `g<i64, i32>` are the same function
        let src = "func.func @g(%a: !gen.t<1: number>) -> !gen.t<1: number> {\n %s = gen.add %a, %a : !gen.t<1: number>\n func.return %s : !gen.t<1: number>\n}\n\
            func.func @main(%x: i32) {\n %p = func.call @g<f32, i32>(%x) : (i32) -> i32\n %q = func.call @g<i64, i32>(%x) : (i32) -> i32\n func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        assert_eq!(
            text.matches("func.func @\"g$").count(),
            1,
            "one instance for both: {text}"
        );
        let named = text.matches("func.call @\"g$").count();
        assert_eq!(named, 2, "{text}");
    }

    /// Runs the standard passes with `erase-generics` after `specialize`.
    fn erasing(src: &str) -> (String, String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        c.module.target =
            TargetSpec::new(TargetTriple::new(CpuArch::AArch64, OperatingSystem::Linux));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("verify-structure, verify-types, simplify, specialize, erase-generics, simplify-instances, verify-dialects", &registry).unwrap();
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
    }

    #[test]
    fn generic_functions_nothing_reaches_are_erased_after_specializing() {
        let src = format!(
            "{MIX}func.func @unused(%a: !gen.t<0>) -> !gen.t<0> {{\n func.return %a : !gen.t<0>\n}}\n\
             func.func @main(%x: i32) {{\n %p = func.call @mix(%x, %x) : (i32, i32) -> i32\n func.return\n}}"
        );
        let (text, report, ok) = erasing(&src);
        assert!(ok, "{report}\n{text}");
        // `mix` was specialized and nothing else refers to it; `unused` was never called
        assert!(
            !text.contains("func.func @mix<") && !text.contains("@unused"),
            "{text}"
        );
        assert!(
            text.contains("func.func @\"mix$i32\"") && text.contains("func.call @\"mix$i32\""),
            "{text}"
        );
    }

    #[test]
    fn a_generic_function_a_kept_one_still_calls_stays() {
        // `outer` is generic and uncalled, so it goes, and `inner`, which only it calls, goes with it
        let src = "func.func @inner(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\n\
            func.func @outer(%a: !gen.t<0>) -> !gen.t<0> {\n %r = func.call @inner<!gen.t<0>>(%a) : (!gen.t<0>) -> !gen.t<0>\n func.return %r : !gen.t<0>\n}\n\
            func.func @main(%x: i32) {\n func.return\n}";
        let (text, report, ok) = erasing(src);
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("@inner") && !text.contains("@outer") && text.contains("@main"),
            "{text}"
        );
        // a generic function that a function which stays refers to is kept, even uninstantiated
        let src = "func.func @g(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\n\
            func.func @main(%x: i32) {\n \"x.use\"() {callee = @g} : () -> ()\n func.return\n}";
        let (text, report, ok) = erasing(src);
        assert!(ok, "{report}\n{text}");
        assert!(text.contains("func.func @g("), "{text}");
    }

    #[test]
    fn calls_inside_an_instance_are_specialized_in_turn() {
        let src = "func.func @inner(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\n\
            func.func @outer(%a: !gen.t<0>) -> !gen.t<0> {\n %r = func.call @inner(%a) : (!gen.t<0>) -> !gen.t<0>\n func.return %r : !gen.t<0>\n}\n\
            func.func @main(%x: i64) {\n %y = func.call @outer(%x) : (i64) -> i64\n func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("func.func @\"outer$i64\"") && text.contains("func.func @\"inner$i64\""),
            "{text}"
        );
        assert!(text.contains("func.call @\"inner$i64\"(%a)"), "{text}");
    }

    #[test]
    fn a_recursive_instance_calls_itself() {
        let src = "func.func @f(%a: !gen.t<0>, %n: i32) -> !gen.t<0> {\n %r = func.call @f<!gen.t<0>>(%a, %n) : (!gen.t<0>, i32) -> !gen.t<0>\n func.return %r : !gen.t<0>\n}\n\
            func.func @main(%x: f32, %n: i32) {\n %y = func.call @f(%x, %n) : (f32, i32) -> f32\n func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}\n{text}");
        assert_eq!(text.matches("func.func @\"f$f32\"").count(), 1, "{text}");
        assert!(text.contains("func.call @\"f$f32\"(%a, %n)"), "{text}");
    }

    #[test]
    fn a_call_that_names_a_parameter_of_its_own_function_is_left_for_later() {
        // `outer` is not called, so its call of `inner<T>` has no real types to answer with
        let src = "func.func @inner(%a: !gen.t<0>) -> !gen.t<0> {\n func.return %a : !gen.t<0>\n}\n\
            func.func @outer(%a: !gen.t<0>) -> !gen.t<0> {\n %r = func.call @inner(%a) : (!gen.t<0>) -> !gen.t<0>\n func.return %r : !gen.t<0>\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(!text.contains("$"), "{text}");
    }

    #[test]
    fn a_target_if_prints_as_it_is_written() {
        let text = crate::testing::convert::round_trip(CHAIN);
        assert!(
            text.contains(r#"target.if {arch = "aarch64"} {"#)
                && text.contains(r#"else if {arch = "x86_64", os = "linux"} {"#),
            "{text}"
        );
        assert!(
            text.contains("} else {") && !text.contains("target.yield"),
            "{text}"
        );
    }

    #[test]
    fn every_query_of_a_target_if_is_checked() {
        let src = "func.func @f() {\n target.if {flavour = \"x\"} { } else if {os = \"plan10\"} { }\n func.return\n}";
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(!ok);
        assert!(
            report.contains("flavour is not a property")
                && report.contains("plan10 is not a value of the target property os"),
            "{report}"
        );
    }

    #[test]
    fn a_mistake_in_a_branch_that_is_removed_is_not_held_against_the_module() {
        // the x86 branch uses a register that does not exist; on aarch64 it never exists
        let src = GUARDED.replace("add rax, rax", "add rax, r99");
        let (_, report, ok) = standard(&src, CpuArch::AArch64);
        assert!(ok, "{report}");
        // on x86 it is the code that runs
        let (_, report, ok) = standard(&src, CpuArch::X86_64);
        assert!(!ok);
        assert!(report.contains("r99 is not a register"), "{report}");
    }

    #[test]
    fn assembly_with_no_guard_is_wrong_for_the_other_target() {
        let src = "func.func @f() {\n  asm.block x86_64 { nop }\n  func.return\n}";
        let (_, report, ok) = standard(src, CpuArch::AArch64);
        assert!(!ok);
        assert!(report.contains("put the block in a target.if"), "{report}");
        let (_, report, ok) = standard(src, CpuArch::X86_64);
        assert!(ok, "{report}");
    }

    #[test]
    fn structural_mistakes_are_reported_before_anything_else_runs() {
        // a branch that passes nothing to a block that takes a value (the converter would stop
        // this one; IR built some other way is not stopped)
        use crate::builder::prelude::*;
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").define(|b, _| {
            let next = b.block(&[i32]);
            b.op("cf.br").successor(next, &[]).build();
            b.at(next);
        });
        let mut built = b.finish_lenient().0;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.set_pipeline(standard_pipeline());
        assert!(
            manager
                .run(&built.ctx, &mut built.module, &consumer, &codes)
                .is_err()
        );
        let report = flatten(&capture.take());
        assert!(
            report.contains("passes 0 argument(s), but the block declares 1"),
            "{report}"
        );
        // it stopped there: the dialects were not asked
        assert!(!report.contains("warning"), "{report}");
    }

    #[test]
    fn an_unanswerable_query_is_reported_by_the_dialect_check() {
        let src = "func.func @f() {\n  target.if {flavour = \"x\"} { }\n  func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(!ok);
        assert!(text.contains("target.if"), "left alone: {text}");
        assert!(
            report.contains("flavour is not a property of the target"),
            "{report}"
        );
        assert!(
            report.contains("properties and values: arch"),
            "with how to write it: {report}"
        );
    }

    #[test]
    fn constants_fold() {
        let src = "func.func @f() -> (i32, i1, i8, i32) {\n\
            %a = arith.constant 6 : i32\n\
            %b = arith.constant 7 : i32\n\
            %p = arith.muli %a, %b : i32\n\
            %c = arith.cmpi slt, %a, %b : i32\n\
            %x = arith.constant 255 : i8\n\
            %one = arith.constant 1 : i8\n\
            %w = arith.addi %x, %one : i8\n\
            %zero = arith.constant 0 : i32\n\
            %d = arith.divsi %a, %zero : i32\n\
            func.return %p, %c, %w, %d : i32, i1, i8, i32\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(text.contains("arith.constant 42 : i32"), "6 * 7: {text}");
        assert!(text.contains("arith.constant true"), "6 < 7: {text}");
        assert!(
            text.contains("arith.constant 0 : i8"),
            "255 + 1 wraps in i8: {text}"
        );
        assert!(
            text.contains("arith.divsi"),
            "a division by zero is not folded: {text}"
        );
        assert!(
            !text.contains("arith.muli") && !text.contains("arith.cmpi"),
            "{text}"
        );
    }

    #[test]
    fn select_on_a_constant_collapses() {
        let src = "func.func @f(%x: i32, %y: i32) -> i32 {\n\
            %t = arith.constant true\n\
            %s = arith.select %t, %x, %y : i32\n\
            func.return %s : i32\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(text.contains("func.return %x : i32"), "{text}");
    }

    #[test]
    fn the_taken_branch_is_spliced_in_place() {
        let src = "func.func @f(%x: i32) {\n\
            target.if {pointer_width = 64, endian = \"little\"} {\n  \"x.then\"(%x) : (i32) -> ()\n} else {\n  \"x.else\"(%x) : (i32) -> ()\n}\n\
            func.return\n}";
        let (text, report, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{report}");
        assert!(
            text.contains("x.then") && !text.contains("x.else") && !text.contains("target.if"),
            "{text}"
        );
        crate::testing::convert::round_trip(&text);
    }

    #[test]
    fn the_standard_pipeline_is_the_two_pipelines_in_a_row() {
        assert_eq!(
            optimize_pipeline().describe(),
            "module(verify-structure, verify-types, verify-target-ops, bufferize, verify-ownership, verify-purity, verify-effects, simplify)"
        );
        assert_eq!(
            specialize_pipeline().describe(),
            "module(specialize, simplify-instances, verify-ownership-instances, verify-dialects)"
        );
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        for (text, pipeline) in [
            (OPTIMIZE, optimize_pipeline()),
            (SPECIALIZE, specialize_pipeline()),
        ] {
            assert_eq!(
                Pipeline::parse(text, &registry).unwrap().describe(),
                pipeline.describe()
            );
        }
        assert_eq!(format!("{OPTIMIZE}, {SPECIALIZE}"), STANDARD);
        for text in [LOWER] {
            assert_eq!(
                Pipeline::parse(text, &registry).unwrap().describe(),
                lower_pipeline().describe()
            );
        }
    }

    #[test]
    fn the_second_round_visits_only_what_specialization_made() {
        // run `specialize, simplify-instances` with no first round: the instance is simplified, a
        // function that was always there is not (it would have been in the first round)
        let src = "func.func @plain() -> i32 {\n %a = arith.constant 6 : i32\n %b = arith.constant 7 : i32\n %p = arith.muli %a, %b : i32\n func.return %p : i32\n}\n\
            func.func @g(%x: !gen.t<0>) -> i32 {\n %a = arith.constant 6 : i32\n %b = arith.constant 7 : i32\n %p = arith.muli %a, %b : i32\n func.return %p : i32\n}\n\
            func.func @main(%n: i32) {\n %r = func.call @g(%n) : (i32) -> i32\n func.return\n}";
        let mut c = run(src);
        c.module.target =
            TargetSpec::new(TargetTriple::new(CpuArch::AArch64, OperatingSystem::Linux));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("specialize, simplify-instances", &registry).unwrap());
        assert!(
            manager
                .run(&c.ctx, &mut c.module, &consumer, &codes)
                .is_ok()
        );
        let out = text(&c.ctx, &c.module);
        let body = |name: &str| {
            let at = out.find(name).unwrap_or_else(|| panic!("{name} in\n{out}"));
            out[at..].split("\n}").next().unwrap().to_owned()
        };
        let instance = body("func.func @\"g$i32\"");
        assert!(
            instance.contains("arith.constant 42") && !instance.contains("arith.muli"),
            "{instance}"
        );
        let plain = body("func.func @plain");
        assert!(
            plain.contains("arith.muli"),
            "the round does not walk what was already there: {plain}"
        );
        assert!(c.module.instances.is_empty(), "looked at once");
    }

    #[test]
    fn the_first_pipeline_alone_leaves_generic_functions_alone() {
        // the first pipeline optimizes without specializing: no instance appears
        let mut c = run(&format!(
            "{MIX}func.func @main(%x: i32) {{\n %p = func.call @mix(%x, %x) : (i32, i32) -> i32\n func.return\n}}"
        ));
        c.module.target =
            TargetSpec::new(TargetTriple::new(CpuArch::AArch64, OperatingSystem::Linux));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.set_pipeline(optimize_pipeline());
        assert!(
            manager
                .run(&c.ctx, &mut c.module, &consumer, &codes)
                .is_ok()
        );
        let out = text(&c.ctx, &c.module);
        assert!(!out.contains("mix$") && out.contains("gen.add"), "{out}");
    }

    #[test]
    fn the_standard_pipeline_can_be_written_as_text() {
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let parsed = Pipeline::parse(STANDARD, &registry).expect("the standard names parse");
        assert_eq!(parsed.describe(), standard_pipeline().describe());
        assert_eq!(
            parsed.describe(),
            "module(verify-structure, verify-types, verify-target-ops, bufferize, verify-ownership, verify-purity, verify-effects, simplify, specialize, simplify-instances, verify-ownership-instances, verify-dialects)"
        );
    }

    #[test]
    fn verify_each_follows_every_transform_with_a_type_check() {
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut pipeline = Pipeline::parse(STANDARD, &registry).unwrap();
        pipeline.verify_each(&|| Box::new(crate::parser::verify::TypeVerifyPass));
        assert_eq!(
            pipeline.describe(),
            "module(verify-structure, verify-types, verify-target-ops, bufferize, verify-types, verify-ownership, verify-purity, verify-effects, simplify, verify-types, specialize, verify-types, simplify-instances, verify-types, verify-ownership-instances, verify-dialects)"
        );
    }

    /// `simplify` is the two stages in one walk: it must leave what the three left, one after the other.
    #[test]
    fn simplify_matches_the_stages_it_fuses() {
        const STAGES: &str = "verify-structure, verify-types, target-eval, fold-constants, specialize, target-eval, fold-constants, verify-dialects";
        let fused = |src: &str, arch: CpuArch| standard(src, arch);
        let staged = |src: &str, arch: CpuArch| {
            let mut c = run(src);
            c.module.target = TargetSpec::new(TargetTriple::new(arch, OperatingSystem::Linux));
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager
                .set_pipeline(Pipeline::parse(STAGES, &registry).unwrap())
                .keep_going(true);
            let ok = manager
                .run(&c.ctx, &mut c.module, &consumer, &codes)
                .is_ok();
            (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
        };
        let sources = [
            GUARDED,
            BY_ATTRIBUTE,
            CHAIN,
            "func.func @f(%x: i32, %y: i32) -> i32 {\n  %t = arith.constant true\n  %s = arith.select %t, %x, %y : i32\n  func.return %s : i32\n}",
            "func.func @f() -> (i32, i1) {\n  %a = arith.constant 6 : i32\n  %b = arith.constant 7 : i32\n  %p = arith.muli %a, %b : i32\n  %c = arith.cmpi slt, %a, %b : i32\n  func.return %p, %c : i32, i1\n}",
        ];
        for src in sources {
            for arch in [CpuArch::AArch64, CpuArch::X86_64, CpuArch::RiscV64] {
                assert_eq!(fused(src, arch), staged(src, arch), "{src}");
            }
        }
    }

    /// Functions for two architectures, each with the `target` attribute that selects it.
    const BY_ATTRIBUTE: &str = "func.func @f(%a: i64) -> i64 #{target = {arch = \"aarch64\"}} {\n\
          %s = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n    add x0, x0, x0\n  }\n\
          func.return %s : i64\n}\n\
        func.func @g(%a: i64) -> i64 attributes {target = {arch = \"x86_64\", os = \"linux\"}} {\n\
          %t = asm.block x86_64 ins(rax = %a) outs(rax : i64) {\n    add rax, rax\n  }\n\
          func.return %t : i64\n}\n\
        func.func @h(%a: i64) -> i64 {\n  func.return %a : i64\n}";

    #[test]
    fn a_function_stays_only_on_the_targets_its_attribute_names() {
        let (aarch64, diagnostics, ok) = standard(BY_ATTRIBUTE, CpuArch::AArch64);
        assert!(ok, "{diagnostics}");
        assert!(
            aarch64.contains("@f") && !aarch64.contains("@g") && aarch64.contains("@h"),
            "{aarch64}"
        );

        let (x86, diagnostics, ok) = standard(BY_ATTRIBUTE, CpuArch::X86_64);
        assert!(ok, "{diagnostics}");
        assert!(
            x86.contains("@g") && !x86.contains("@f") && x86.contains("@h"),
            "{x86}"
        );

        // no function for this target is fine, and the assembly of the others is not checked
        let (riscv, diagnostics, ok) = standard(BY_ATTRIBUTE, CpuArch::RiscV64);
        assert!(ok, "{diagnostics}");
        assert!(
            !riscv.contains("@f") && !riscv.contains("@g") && riscv.contains("@h"),
            "{riscv}"
        );
    }

    #[test]
    fn a_target_attribute_that_cannot_be_answered_is_reported() {
        let src = "func.func @f() #{target = {arch = \"x87\"}} {\n  func.return\n}";
        let (_, diagnostics, ok) = standard(src, CpuArch::X86_64);
        assert!(
            !ok && diagnostics.contains("x87 is not a value of the target property arch"),
            "{diagnostics}"
        );
    }

    #[test]
    fn calling_a_function_removed_for_the_target_is_reported() {
        let src = "func.func @gone(%a: i64) -> i64 #{target = {arch = \"aarch64\"}} {\n  func.return %a : i64\n}\n\
            func.func @user(%a: i64) -> i64 {\n  %r = func.call @gone(%a) : (i64) -> i64\n  func.return %r : i64\n}";
        let (_, diagnostics, ok) = standard(src, CpuArch::X86_64);
        assert!(
            !ok && diagnostics.contains("the callee @gone does not exist for the target"),
            "{diagnostics}"
        );
        let (_, diagnostics, ok) = standard(src, CpuArch::AArch64);
        assert!(ok, "{diagnostics}");
    }

    /// The query language of the `features` crate: lists, negation, CPU features, GPU chips.
    #[test]
    fn functions_can_be_selected_by_family_feature_and_gpu() {
        const SRC: &str = "func.func @any_of(%a: i32) -> i32 #{target = {arch = [\"aarch64\", \"x86_64\"], os = \"!windows\"}} {\n  func.return %a : i32\n}\n\
            func.func @avx512(%a: i32) -> i32 #{target = {family = \"x86\", feature = \"avx512bw\"}} {\n  func.return %a : i32\n}\n\
            func.func @tensor(%a: i32) -> i32 #{target = {gpu = \"nvidia\", compute_capability = \">=8.0\"}} {\n  func.return %a : i32\n}\n\
            func.func @metal(%a: i32) -> i32 #{target = {gpu = \"apple\", gpu_feature = \"simdgroup_matrix\"}} {\n  func.return %a : i32\n}";
        let kept = |target: &str| {
            let (text, diagnostics, ok) = standard_for(SRC, target.parse().unwrap());
            assert!(ok, "{target}: {diagnostics}");
            ["any_of", "avx512", "tensor", "metal"]
                .into_iter()
                .filter(|f| text.contains(&format!("@{f}(")))
                .collect::<Vec<_>>()
        };
        assert_eq!(kept("aarch64-apple-darwin:apple-m4"), ["any_of"]);
        assert_eq!(kept("x86_64-unknown-linux-gnu"), ["any_of"]);
        assert_eq!(
            kept("x86_64-unknown-linux-gnu:znver4"),
            ["any_of", "avx512"]
        );
        assert_eq!(kept("x86_64-pc-windows-msvc:znver4"), ["avx512"]);
        assert_eq!(kept("nvptx64-nvidia-cuda:sm_90"), ["tensor"]);
        assert_eq!(kept("nvptx64-nvidia-cuda:sm_70"), Vec::<&str>::new());
        assert_eq!(kept("air64-apple-macosx14.0:apple9"), ["metal"]);
    }
}
