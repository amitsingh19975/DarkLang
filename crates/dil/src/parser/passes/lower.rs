//! `lower`: turn every dialect that can be lowered into the dialects it lowers to, until none of
//! its ops is left.
//!
//! A dialect says what it lowers to (`IrDialect::lowers_to`) and gives the rewrites
//! (`lowering_patterns`). What it lowers to may be lowered in turn (`affine` into `scf`, `scf` into
//! `cf`), so one round is not enough: each round collects the patterns of every lowerable dialect
//! the module still has, applies them once, and looks again. It ends when no op of such a dialect
//! is left, and fails (`E161`, for each op that is) when a round changes nothing, or when it has
//! gone on for as many rounds as a chain of lowerings could need (two dialects that lower into
//! each other never end).

use crate::parser::{
    ir::{context::Context, dialect::reg::ArcDialect, ids::OpId, module::Module, walk::ops_under},
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{ConversionTarget, PatternSet, apply_patterns_once, report_illegal},
};

/// More rounds than any chain of dialects is long.
const MAX_ROUNDS: usize = 16;

/// Lowers every dialect that has a lowering, until none is left. [`LowerPass::control`] leaves the
/// memory dialects, so that `mem2reg` sees the slots before they become pointers.
#[derive(Default)]
pub struct LowerPass {
    skip: &'static [&'static str],
    /// The VM runs `scf.parallel` and `scf.forall` itself, on several threads, so they are not made loops.
    keep_parallel: bool,
}

/// The ops of a parallel loop that the VM interprets: these are not lowered by a pass that keeps parallel loops.
const PARALLEL: &[&str] = &[
    "scf.parallel",
    "scf.forall",
    "scf.reduce",
    "scf.reduce.return",
    "scf.yield",
    "scf.forall.in_parallel",
];

impl LowerPass {
    /// Everything but `memref` and `dyn`: the structured control flow and the maps, down to blocks.
    pub fn control() -> Self {
        LowerPass {
            skip: &["memref", "dyn"],
            keep_parallel: false,
        }
    }

    /// [`LowerPass::control`] for the VM, which keeps the parallel loops.
    pub fn control_for_vm() -> Self {
        LowerPass {
            keep_parallel: true,
            ..Self::control()
        }
    }

    /// Everything, for the VM, which keeps the parallel loops.
    pub fn for_vm() -> Self {
        LowerPass {
            keep_parallel: true,
            ..Self::default()
        }
    }
}

/// The dialects with ops under `root` that have a lowering and still have an op it removes.
fn lowerable(module: &Module, ctx: &Context, root: OpId, keep_parallel: bool) -> Vec<ArcDialect> {
    // each dialect met, once: whether it is lowered, and the ops a backend takes
    struct Known {
        id: crate::parser::ir::dialect::reg::DialectId,
        dialect: Option<ArcDialect>,
        backend: &'static [&'static str],
        found: bool,
    }
    let mut known: Vec<Known> = Vec::new();
    let mut found = Vec::new();
    let mut look = |op: &crate::parser::ir::op::Op| {
        let at = match known.iter().position(|k| k.id == op.dialect) {
            Some(at) => at,
            None => {
                let dialect = module
                    .resolve_dialect(ctx, op.dialect)
                    .filter(|d| !d.lowers_to().is_empty());
                let backend = dialect.as_ref().map_or(&[][..], |d| d.backend_ops());
                known.push(Known {
                    id: op.dialect,
                    dialect,
                    backend,
                    found: false,
                });
                known.len() - 1
            }
        };
        let k = &mut known[at];
        if k.found || k.dialect.is_none() {
            return;
        }
        if keep_parallel && PARALLEL.contains(&module.get_string(op.name)) {
            return;
        }
        // an op a backend takes does not count
        if k.backend.is_empty() || !k.backend.contains(&module.get_string(op.name)) {
            k.found = true;
            found.push(k.dialect.clone().expect("checked above"));
        }
    };
    if root == module.root {
        // the whole module: the arena is the cheapest walk
        module.ops.iter().for_each(|(_, op)| look(op));
    } else {
        ops_under(module, root)
            .into_iter()
            .for_each(|op| look(module.op(op)));
    }
    found
}

impl Pass for LowerPass {
    fn name(&self) -> &'static str {
        match (self.skip.is_empty(), self.keep_parallel) {
            (true, false) => "lower",
            (true, true) => "lower-vm",
            (false, false) => "lower-control",
            (false, true) => "lower-control-vm",
        }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<crate::parser::pass::ShardFactory> {
        let (skip, keep_parallel) = (self.skip, self.keep_parallel);
        Some(std::sync::Arc::new(move || {
            Box::new(LowerPass {
                skip,
                keep_parallel,
            })
        }))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let skip = self.skip;
        let keep_parallel = self.keep_parallel;
        let find = |cx: &PassCx<'_>| {
            let mut found = lowerable(cx.module(), cx.ctx(), target, keep_parallel);
            found.retain(|d| !skip.contains(&d.name()));
            found
        };
        let mut dialects = find(cx);
        for _ in 0..MAX_ROUNDS {
            if dialects.is_empty() {
                return Ok(());
            }
            let mut patterns = PatternSet::new();
            for dialect in &dialects {
                let to = dialect.lowers_to()[0];
                dialect.lowering_patterns(to, &mut patterns);
            }
            if keep_parallel {
                patterns.without(&["scf-parallel-to-cf", "scf-forall-to-cf"]);
            }
            let applied = apply_patterns_once(cx, target, patterns)?;
            dialects = find(cx);
            if applied == 0 && !dialects.is_empty() {
                break;
            }
        }
        // what is left cannot be lowered (or never ends): say which ops
        for dialect in &dialects {
            let to = dialect.lowers_to()[0];
            let leftover = dialect
                .backend_ops()
                .iter()
                .chain(PARALLEL.iter().filter(|_| keep_parallel))
                .fold(
                ConversionTarget::new(to).illegal_dialect(dialect.name()),
                |t, op| t.legal_op(op),
            );
            report_illegal(cx, target, &leftover);
        }
        Err(PassFailure)
    }
}

/// What a backend that runs lowered code takes: the dialects whose ops are final. Everything else is a step on the way
/// (`tensor` is bufferized, `scf` and `affine` are blocks, `memref` is pointers, `target` and `type` are chosen), so an
/// op of one of them that is still there means a lowering is missing.
const FINAL: &[&str] = &[
    "arith", "cf", "func", "ub", "math", "vector", "builtin", "complex",
    // a kernel: the VM runs it on a device or on the CPU (`vm::gpu`)
    "gpu",
];
// (and `struct.*` and `layout.*`: a backend takes structs by value, or runs `flatten-aggregates` first. A union has no
// backend form, so `union.*` is not final.)

/// `verify-lowered`: after the lowering pipeline, every op is one a backend takes (`E161` otherwise, naming the op).
#[derive(Clone, Copy, Default)]
pub struct VerifyLoweredPass;

impl Pass for VerifyLoweredPass {
    fn name(&self) -> &'static str {
        "verify-lowered"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let module = cx.module();
        let (generics, func_name) = (module.keys.generics, module.intern_string("func.func"));
        // the functions that are code: a generic one is a template, and stays as it is
        let functions: Vec<OpId> = crate::parser::ir::walk::collect(
            module,
            target,
            false,
            |op, out| {
                let generic = matches!(
                    ctx.get_attr(module.op(op).attrs),
                    Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics)
                );
                if module.op(op).name == func_name && !generic {
                    out.push(op);
                }
            },
        );
        let mut left = 0;
        for f in functions {
            for op in ops_under(module, f) {
                use crate::parser::ir::dialect::op_id::{DialectKind, LlvmOp, ScfOp};
                let od = module.op(op);
                let id = od.op_id;
                if id.is_known() {
                    let ok = match id.dialect() {
                        d if d == DialectKind::Arith as u16
                            || d == DialectKind::Cf as u16
                            || d == DialectKind::Contract as u16
                            || d == DialectKind::Func as u16
                            || d == DialectKind::Ub as u16
                            || d == DialectKind::Math as u16
                            || d == DialectKind::Vector as u16
                            || d == DialectKind::Builtin as u16
                            || d == DialectKind::Gpu as u16
                            || d == DialectKind::Aggregate as u16 =>
                        {
                            true
                        }
                        d if d == DialectKind::Llvm as u16 => matches!(
                            id,
                            LlvmOp::INLINE_ASM
                                | LlvmOp::UNREACHABLE
                                | LlvmOp::INTR_ASSUME
                                | LlvmOp::INTR_PREFETCH
                                | LlvmOp::INTR_MEMCPY
                                | LlvmOp::LOAD
                                | LlvmOp::STORE
                                | LlvmOp::GEP
                                | LlvmOp::ALLOCA
                                | LlvmOp::PTRTOINT
                                | LlvmOp::INTTOPTR
                                | LlvmOp::ATOMICRMW
                                | LlvmOp::CMPXCHG
                                | LlvmOp::MLIR_GLOBAL
                                | LlvmOp::MLIR_ADDRESSOF
                        ),
                        d if d == DialectKind::Scf as u16 => matches!(
                            id,
                            ScfOp::PARALLEL
                                | ScfOp::FORALL
                                | ScfOp::REDUCE
                                | ScfOp::REDUCE_RETURN
                                | ScfOp::FORALL_IN_PARALLEL
                                | ScfOp::YIELD
                        ),
                        _ => false,
                    };
                    if ok {
                        continue;
                    }
                }
                let name = module.op_name(op);
                let dialect = name.split('.').next().unwrap_or(name);
                if FINAL.contains(&dialect)
                    || name.starts_with("asm.")
                    || name == "llvm.intr.memcpy"
                    || name == "llvm.intr.debugtrap"
                    || PARALLEL.contains(&name)
                    || (name.starts_with("target.")
                        && super::target_eval::inside_launch(module, op))
                {
                    continue;
                }
                cx.diagnostics().error_at(
                    op,
                    dark_lang_diagnostics::errors::diganostic_error::NoLowering::diag(
                        name,
                        "what a backend takes",
                    ),
                );
                left += 1;
            }
        }
        if left == 0 { Ok(()) } else { Err(PassFailure) }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        parser::{
            ir::{context::Context, module::Module},
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    /// The module as text after `passes`, the diagnostics, and whether the run was clean.
    fn lowered(src: &str, passes: &str) -> (String, String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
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

    fn text(ctx: &Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(ctx, module)
            .expect("prints");
        out
    }

    const SUM: &str = "func.func @sum(%n: index) -> index {\n\
        %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
        %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (index) {\n\
          %a = arith.addi %acc, %i : index\n scf.yield %a : index\n }\n\
        func.return %s : index\n}";

    const PRELUDE: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\nfunc.func private @realloc(!llvm.ptr, index) -> !llvm.ptr\n";

    #[test]
    fn a_global_is_static_bytes_and_an_atomic_update_is_one_on_the_address() {
        let (text, report, ok) = lowered(
            "memref.global @table {constant} : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>\n\
             func.func @f(%v: f32, %i: index, %m: memref<?xf32> {mut}) -> f32 {\n %g = memref.get_global @table : memref<2xf32>\n \
             %c = memref.load %g[%i] : memref<2xf32>\n %o = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32\n \
             %s = arith.addf %c, %o : f32\n func.return %s : f32\n}",
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(
            text.contains(
                "llvm.mlir.global external constant @table(dense<[1.0, 2.0]> : tensor<2xf32>) : array<2xf32>"
            ),
            "{text}"
        );
        assert!(
            text.contains("llvm.mlir.addressof @table : !llvm.ptr")
                && text.contains("llvm.atomicrmw fadd ")
                && text.contains(", %v seq_cst : !llvm.ptr, f32"),
            "{text}"
        );
    }

    #[test]
    fn metadata_and_the_aligned_pointer_are_fields_of_the_descriptor() {
        let (text, report, ok) = lowered(
            "func.func @f(%m: memref<?x4xf32> {borrow}) -> index {\n %b, %o, %s0, %s1, %t0, %t1 = memref.extract_strided_metadata %m : memref<?x4xf32>\n \
             %p = memref.extract_aligned_pointer_as_index %m : memref<?x4xf32>\n %r = arith.addi %p, %s0 : index\n func.return %r : index\n}",
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("llvm.ptrtoint"), "{text}");
    }

    #[test]
    fn a_constant_a_lowering_needs_twice_is_one_value() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<4x4xf32> {{mut}}, %i: index, %v: f32) {{\n memref.store %v, %m[%i, %i] : memref<4x4xf32>\n \
                 %x = memref.load %m[%i, %i] : memref<4x4xf32>\n memref.store %x, %m[%i, %i] : memref<4x4xf32>\n func.return\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        // the strides 4 and 1 are each made once, though three accesses need them
        assert_eq!(
            text.matches("arith.constant 4 : index").count(),
            1,
            "{text}"
        );
        assert_eq!(
            text.matches("arith.constant 1 : index").count(),
            1,
            "{text}"
        );
    }

    #[test]
    fn a_generic_atomic_update_is_a_compare_and_swap_loop() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{mut}}, %i: index, %v: f32) -> f32 {{\n \
                 %r = memref.generic_atomic_rmw %m[%i] : memref<?xf32> {{\n ^bb0(%c: f32):\n %n = arith.addf %c, %v : f32\n memref.atomic_yield %n : f32\n }}\n func.return %r : f32\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref.")
                && text.contains("llvm.cmpxchg")
                && text.contains("cf.cond_br"),
            "{text}"
        );
    }

    #[test]
    fn an_atomic_product_is_a_while_loop_of_compare_and_swaps() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xi32> {{mut}}, %i: index, %v: i32) -> i32 {{\n \
                 %o = memref.atomic_rmw muli %v, %m[%i] : (i32, memref<?xi32>) -> i32\n func.return %o : i32\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref.") && !text.contains("llvm.atomicrmw"), "{text}");
        assert!(text.contains("llvm.cmpxchg") && (text.contains("scf.while") || text.contains("cf.cond_br")), "{text}");
    }

    #[test]
    fn affine_loads_stores_and_extremes_become_memref_and_arith_ops() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{mut}}, %i: index, %n: index, %v: f32) -> index {{\n \
                 %x = affine.load %m, #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n] : memref<?xf32>\n \
                 affine.store %x, %m, #affine.map<(d0) -> (d0 * 2)>(%i) : memref<?xf32>\n \
                 %lo = affine.min #affine.map<(d0)[s0] -> (d0 + 4, s0)>(%i)[%n]\n \
                 %hi = affine.max #affine.map<(d0) -> (d0, 0)>(%i)\n \
                 %r = arith.addi %lo, %hi : index\n func.return %r : index\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("affine."), "{text}");
        assert!(
            text.contains("llvm.load")
                && text.contains("llvm.store")
                && text.contains("arith.minsi")
                && text.contains("arith.maxsi"),
            "{text}"
        );
    }

    #[test]
    fn an_affine_if_is_a_conditional_branch_and_yields_into_the_block_after() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%i: index, %n: index, %a: f32, %b: f32) -> f32 {{\n \
                 %r = affine.if #affine.set<(d0)[s0] : (d0 - s0 >= 0, d0 == 0)>(%i)[%n] -> (f32) {{\n affine.yield %a : f32\n }} else {{\n affine.yield %b : f32\n }}\n func.return %r : f32\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("affine."), "{text}");
        assert!(
            text.contains("cf.cond_br")
                && text.contains("arith.andi")
                && text.contains("sge")
                && text.contains("eq"),
            "{text}"
        );
    }

    #[test]
    fn an_affine_if_with_no_else_and_no_results_skips_its_body() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{mut}}, %i: index, %v: f32) {{\n \
                 affine.if #affine.set<(d0) : (d0 >= 0)>(%i) {{\n memref.store %v, %m[%i] : memref<?xf32>\n }}\n func.return\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && text.contains("cf.cond_br"),
            "{text}"
        );
    }

    #[test]
    fn a_map_with_the_wrong_number_of_results_for_the_memref_is_reported() {
        let c = crate::testing::convert::run(
            "func.func @f(%m: memref<4x4xf32>, %i: index) -> f32 {\n %x = affine.load %m, #affine.map<(d0) -> (d0)>(%i) : memref<4x4xf32>\n func.return %x : f32\n}",
        );
        assert!(
            c.has_error && c.diagnostics.contains("map results"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn the_rest_of_the_affine_ops_lower_too() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{mut}}, %t: memref<1xi32> {{mut}}, %i: index, %n: index, %v: vector<4xf32>) -> index {{\n \
                 affine.prefetch %m, #affine.map<(d0) -> (d0 + 8)>(%i), read, locality<3>, data : memref<?xf32>\n \
                 %k = affine.linearize_index [%i, %n] by (3, 4)\n \
                 %a, %b = affine.delinearize_index %k into (3, 4)\n \
                 %w = affine.vector_load %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>\n \
                 affine.vector_store %w, %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>\n \
                 affine.parallel (%p, %q) = (0, %i) to (8, %n) step (1, 2) {{\n affine.yield\n }}\n \
                 affine.dma_start %m, #affine.map<(d0) -> (d0)>(%i), %m, #affine.map<(d0) -> (d0 + 1)>(%i), %t, #affine.map<() -> (0)>(), %n : memref<?xf32>, memref<?xf32>, memref<1xi32>\n \
                 affine.dma_wait %t, #affine.map<() -> (0)>(), %n : memref<1xi32>\n \
                 %r = arith.addi %a, %b : index\n func.return %r : index\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("affine."), "{text}");
        assert!(
            text.contains("vector.load")
                && text.contains("vector.store")
                && text.contains("func.call @memcpy")
                && text.contains("arith.floordivsi"),
            "{text}"
        );
    }

    #[test]
    fn linearizing_then_delinearizing_gives_the_strides_of_the_basis() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%i: index, %j: index) -> index {{\n %k = affine.linearize_index [%i, %j] by (3, 4)\n func.return %k : index\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        // i * 4 + j
        assert!(
            text.contains("arith.constant 4")
                && text.contains("arith.muli")
                && text.contains("arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn an_affine_parallel_that_reduces_starts_from_the_identity_and_combines_in_a_region() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{borrow}}, %n: index) -> (f32, i32) {{\n \
                 %s, %c = affine.parallel (%i) = (0) to (%n) reduce (\"addf\", \"maxs\") -> (f32, i32) {{\n \
                 %x = memref.load %m[%i] : memref<?xf32>\n %k = arith.constant 1 : i32\n affine.yield %x, %k : f32, i32\n }}\n func.return %s, %c : f32, i32\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
        // the starts: 0.0 for the sum, the smallest i32 for the maximum
        assert!(
            text.contains("arith.addf")
                && text.contains("arith.maxsi")
                && text.contains("-2147483648"),
            "{text}"
        );
    }

    #[test]
    fn an_access_may_say_how_its_address_is_aligned_and_it_goes_through_lowering() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xi8> {{borrow}}, %p: !llvm.ptr, %i: index) -> i8 {{\n %a = llvm.load %p {{alignment = 1 : i64}} : !llvm.ptr -> i32\n %b = memref.load %m[%i] {{align = 1}} : memref<?xi8>\n llvm.store %a, %p {{alignment = 2 : i64}} : i32, !llvm.ptr\n func.return %b : i8\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert_eq!(text.matches("{alignment = 1").count(), 2, "{text}");
        assert!(text.contains("{alignment = 2"), "{text}");
    }

    #[test]
    fn a_bad_alignment_is_reported() {
        for body in [
            "%a = llvm.load %p {alignment = 3 : i64} : !llvm.ptr -> i32",
            "%a = llvm.load %p {alignment = 0 : i64} : !llvm.ptr -> i32",
            "%a = llvm.atomicrmw add %p, %v seq_cst {alignment = 2 : i64} : !llvm.ptr, i32",
        ] {
            let (_, report, ok) = lowered(
                &format!("{PRELUDE}func.func @f(%p: !llvm.ptr, %v: i32) {{\n {body}\n func.return\n}}"),
                "verify-structure, verify-types",
            );
            assert!(!ok && report.contains("E186"), "{body}: {report}");
        }
    }

    #[test]
    fn a_float_maximum_reduction_starts_from_minus_infinity() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{borrow}}, %n: index) -> (f32, f32) {{\n \
                 %hi, %lo = affine.parallel (%i) = (0) to (%n) reduce (\"maximumf\", \"minnumf\") -> (f32, f32) {{\n \
                 %x = memref.load %m[%i] : memref<?xf32>\n affine.yield %x, %x : f32, f32\n }}\n func.return %hi, %lo : f32, f32\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
        assert!(
            text.contains("arith.maximumf")
                && text.contains("arith.minnumf")
                && text.contains("arith.divf")
                && text.contains("arith.subf"),
            "{text}"
        );
    }

    #[test]
    fn subscripts_written_as_mlir_does_make_the_map() {
        let src = format!(
            "{PRELUDE}func.func @f(%m: memref<?x?xf32> {{mut}}, %i: index, %j: index, %n: index, %v: vector<4xf32>) -> f32 {{\n \
             %x = affine.load %m[%i + 1, %j * 2] : memref<?x?xf32>\n affine.store %x, %m[symbol(%n) + %i, 0] : memref<?x?xf32>\n \
             %w = affine.vector_load %m[%i floordiv 2, -%j + 3] : memref<?x?xf32>, vector<4xf32>\n \
             affine.prefetch %m[%i, %j], read, locality<3>, data : memref<?x?xf32>\n func.return %x : f32\n}}"
        );
        // read back as the maps they stand for
        let c = crate::testing::convert::run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let mut printed = String::new();
        crate::parser::ir::dumper::Writer::new(&mut printed)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(
            printed.contains("affine.load %m, #affine.map<(d0, d1) -> (d0 + 1, d1 * 2)>(%i, %j)"),
            "{printed}"
        );
        assert!(
            printed.contains("affine.store %x, %m, #affine.map<(d0)[s0] -> (s0 + d0, 0)>(%i)[%n]"),
            "{printed}"
        );
        // and the printed text is read back as the same thing
        let again = crate::testing::convert::run(&printed);
        assert!(!again.has_error, "{}\n{printed}", again.diagnostics);
        let (text, report, ok) = lowered(&src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.")
                && text.contains("arith.muli")
                && text.contains("vector.load"),
            "{text}"
        );
    }

    #[test]
    fn a_subscript_that_is_not_affine_is_reported() {
        let c = crate::testing::convert::run(
            "func.func @f(%m: memref<?xf32>, %i: index, %j: index) -> f32 {\n %x = affine.load %m[%i * %j] : memref<?xf32>\n func.return %x : f32\n}",
        );
        assert!(c.has_error, "{}", c.diagnostics);
        // a rank that does not fit the memref
        let c = crate::testing::convert::run(
            "func.func @f(%m: memref<?x?xf32>, %i: index) -> f32 {\n %x = affine.load %m[%i] : memref<?x?xf32>\n func.return %x : f32\n}",
        );
        assert!(
            c.has_error && c.diagnostics.contains("map results"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn an_assign_reduction_takes_what_the_iteration_gives() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%n: index, %v: i32) -> i32 {{\n %r = affine.parallel (%i) = (0) to (%n) reduce (\"assign\") -> (i32) {{\n affine.yield %v : i32\n }}\n func.return %r : i32\n}}"
            ),
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
    }

    #[test]
    fn a_dma_is_a_memcpy_of_the_elements() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%s: memref<64xf32> {{borrow}}, %d: memref<64xf32> {{mut}}, %t: memref<1xi32> {{mut}}, %i: index, %j: index, %n: index, %k: index) {{\n \
                 memref.dma_start %s[%i], %d[%j], %n, %t[%k] : memref<64xf32>, memref<64xf32>, memref<1xi32>\n memref.dma_wait %t[%k], %n : memref<1xi32>\n func.return\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref.") && text.contains("func.call @memcpy"),
            "{text}"
        );
    }

    #[test]
    fn views_that_change_the_shape_are_descriptors_over_the_same_buffer() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%m: memref<?xf32> {{mut}}, %c: memref<2x3x4xf32> {{borrow}}, %e: memref<6x4xf32> {{borrow}}, %t: memref<4x8xf32> {{borrow}}, \
                 %src: memref<4x4xf32> {{borrow}}, %shape: memref<2xindex> {{borrow}}, %bytes: memref<2048xi8> {{borrow}}, %n: index, %i: index, %v: f32) -> f32 {{\n \
                 %r = memref.rank %m : memref<?xf32>\n \
                 %a = memref.collapse_shape %c [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>\n \
                 %b = memref.expand_shape %e [[0, 1], [2]] [2, 3, 4] : memref<6x4xf32> into memref<2x3x4xf32>\n \
                 %d = memref.transpose %t [1, 0] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>\n \
                 %q = memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>\n \
                 %k = memref.reinterpret_cast %m to offset: [0], sizes: [10, %n], strides: [%n, 1] : memref<?xf32> to memref<?x?xf32, strided<[?, 1]>>\n \
                 %w = memref.view %bytes[%i][%n, %n] : memref<2048xi8> to memref<?x?xf32>\n \
                 %z = memref.assume_alignment %m, 16 : memref<?xf32>\n memref.prefetch %m[%i], read, locality<3>, data : memref<?xf32>\n \
                 %c0 = arith.constant 0 : index\n memref.store %v, %k[%c0, %c0] : memref<?x?xf32, strided<[?, 1]>>\n \
                 %x = memref.load %d[%c0, %c0] : memref<8x4xf32, strided<[1, 8]>>\n func.return %x : f32\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // a transpose steps the other way: the sizes and strides are those of the source in the order written
        assert!(text.contains("struct.make"), "{text}");
    }

    #[test]
    fn a_copy_between_views_is_a_loop_and_a_realloc_calls_the_allocator() {
        let (text, report, ok) = lowered(
            &format!(
                "{PRELUDE}func.func @f(%t: memref<8x16xf32> {{borrow}}, %n: index) -> memref<?xf32> attributes {{res_attrs = [{{own}}]}} {{\n \
                 %o = memref.alloc() : memref<4x8xf32>\n %w = memref.subview %t[0, 0][4, 8][1, 2] : memref<8x16xf32> to memref<4x8xf32, strided<[16, 2], offset: 0>>\n \
                 memref.copy %w, %o : memref<4x8xf32, strided<[16, 2], offset: 0>> to memref<4x8xf32>\n memref.dealloc %o : memref<4x8xf32>\n \
                 %a = memref.alloc(%n) : memref<?xf32>\n %g = memref.realloc %a(%n) : memref<?xf32> to memref<?xf32>\n func.return %g : memref<?xf32>\n}}"
            ),
            "lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // the copy walks the elements; a contiguous copy would call memcpy
        assert!(
            text.contains("arith.cmpi slt")
                && text.contains("llvm.load")
                && text.contains("llvm.store")
                && !text.contains("func.call @memcpy"),
            "{text}"
        );
        assert!(text.contains("func.call @realloc"), "{text}");
    }

    #[test]
    fn execute_region_and_index_switch_become_blocks_and_a_switch() {
        let (text, report, ok) = lowered(
            "func.func @f(%i: index, %x: i32, %c: i1) -> i32 {\n \
             %a = scf.execute_region -> i32 {\n cf.cond_br %c, ^p, ^q\n ^p:\n scf.yield %x : i32\n ^q:\n scf.yield %x : i32\n }\n \
             %r = scf.index_switch %i -> i32\n case 2 {\n scf.yield %a : i32\n }\n case 5 {\n scf.yield %x : i32\n }\n default {\n scf.yield %x : i32\n }\n \
             func.return %r : i32\n}",
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert!(
            text.contains("cf.switch %i : index, [default:")
                && text.contains("2: ")
                && text.contains("5: "),
            "{text}"
        );
    }

    #[test]
    fn parallel_loops_and_foralls_become_one_loop_over_all_the_iterations() {
        let (text, report, ok) = lowered(
            "func.func @f(%m: memref<?x?xf32> {mut}, %n: index, %k: index, %z: f32) -> f32 {\n \
             %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
             scf.forall (%i, %j) in (%n, %k) {\n %v = memref.load %m[%i, %j] : memref<?x?xf32>\n }\n \
             %s = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%z) -> (f32) {\n %v = memref.load %m[%i, %c0] : memref<?x?xf32>\n \
             scf.reduce(%v : f32) {\n ^bb0(%a: f32, %b: f32):\n %d = arith.addf %a, %b : f32\n scf.reduce.return %d : f32\n }\n }\n \
             func.return %s : f32\n}",
            "lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        // the reduction is the accumulator and the new value added in the loop, not a call
        assert!(
            text.contains("arith.addf")
                && text.contains("arith.remsi")
                && text.contains("arith.divsi"),
            "{text}"
        );
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
    }

    #[test]
    fn a_for_loop_becomes_blocks_and_branches() {
        let (text, report, ok) = lowered(SUM, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert!(
            text.contains("arith.cmpi slt")
                && text.contains("cf.cond_br")
                && text.contains("cf.br"),
            "{text}"
        );
        // the result is read from the block the loop exits to
        assert!(text.contains("func.return"), "{text}");
    }

    #[test]
    fn a_while_loop_becomes_blocks_and_branches() {
        let src = "func.func @count(%n: i32) -> i32 {\n\
            %w = scf.while (%a = %n) : (i32) -> i32 {\n\
              %z = arith.constant 0 : i32\n %go = arith.cmpi sgt, %a, %z : i32\n\
              scf.condition(%go) %a : i32\n\
            } do {\n\
            ^bb0(%b: i32):\n %one = arith.constant 1 : i32\n %d = arith.subi %b, %one : i32\n scf.yield %d : i32\n }\n\
            func.return %w : i32\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert!(
            text.matches("cf.br").count() >= 2 && text.contains("cf.cond_br"),
            "{text}"
        );
    }

    #[test]
    fn nested_loops_all_lower() {
        let src = "func.func @nest(%n: index) {\n\
            %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
            scf.for %i = %c0 to %n step %c1 {\n\
              scf.for %j = %c0 to %n step %c1 {\n }\n }\n\
            func.return\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
    }

    #[test]
    fn code_without_scf_is_left_alone() {
        let src = "func.func @f(%x: i32) -> i32 {\n func.return %x : i32\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure");
        assert!(ok, "{report}\n{text}");
        assert!(text.contains("func.return %x"), "{text}");
    }

    #[test]
    fn an_op_that_survives_is_reported() {
        // a yield outside any loop has nothing to lower it
        let src = "func.func @f(%x: i32) {\n scf.yield\n}";
        let (_, report, ok) = lowered(src, "lower");
        assert!(!ok, "{report}");
        assert!(report.contains("E161"), "{report}");
    }
    // A dialect for the tests that lowers its one op into an op of another dialect, or into nothing.
    macro_rules! step {
        ($ty:ident, $name:literal, $op:literal, $into:expr, $becomes:expr) => {
            #[derive(Debug, Default)]
            struct $ty;

            impl crate::parser::ir::dialect::dialect::IrDialect for $ty {
                fn name(&self) -> &'static str {
                    $name
                }

                fn match_rules(
                    &self,
                ) -> &'static [crate::parser::ir::dialect::match_rule::MatchRule] {
                    &[crate::parser::ir::dialect::match_rule::MatchRule::Prefix(
                        concat!($name, "."),
                    )]
                }

                fn valid_ops(&self) -> &'static [&'static str] {
                    &[$op]
                }

                fn lowers_to(&self) -> &'static [&'static str] {
                    $into
                }

                fn lowering_patterns(
                    &self,
                    _to: &str,
                    patterns: &mut crate::parser::rewrite::PatternSet,
                ) -> bool {
                    patterns.on($op).run(|rw, op| {
                        if let Some(next) = $becomes {
                            rw.create_before(op, crate::parser::rewrite::OpSpec::new(next));
                        }
                        rw.erase(op)
                    });
                    true
                }
            }
        };
    }

    step!(Hop, "hop", "hop.make", &["hop2"], Some("hop2.make"));
    step!(Hop2, "hop2", "hop2.make", &["cf"], None::<&'static str>);
    step!(Ping, "ping", "ping.x", &["pong"], Some("pong.x"));
    step!(Pong, "pong", "pong.x", &["ping"], Some("ping.x"));

    fn lowered_with(
        src: &str,
        passes: &str,
        dialects: &[Arc<dyn crate::parser::ir::dialect::dialect::IrDialect>],
    ) -> (String, String, bool) {
        let mut c = crate::testing::convert::run_with_dialects(src, dialects);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
    }

    #[test]
    fn a_dialect_that_lowers_to_another_that_lowers_on_is_lowered_all_the_way() {
        let src = "func.func @g(%a: index, %b: index, %c: index) {\n \"hop.make\"() : () -> ()\n scf.for %i = %a to %b step %c {\n }\n func.return\n}";
        let (text, report, ok) = lowered_with(
            src,
            "lower, verify-structure",
            &[Arc::new(Hop), Arc::new(Hop2)],
        );
        assert!(ok, "{report}\n{text}");
        // hop -> hop2 -> nothing in one pass, and the loop beside it became blocks
        assert!(!text.contains("hop") && !text.contains("scf."), "{text}");
    }

    #[test]
    fn an_affine_map_becomes_index_arithmetic() {
        let src = "func.func @f(%i: index, %n: index) -> index {\n \
            %r = affine.apply #affine.map<(d0)[s0] -> (d0 * 2 + s0)>(%i)[%n]\n func.return %r : index\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("affine."), "{text}");
        assert!(
            text.contains("arith.muli")
                && text.contains("arith.addi")
                && text.contains("arith.constant 2 : index"),
            "{text}"
        );
        // the division and remainder operators
        for (map, op) in [
            ("d0 floordiv 3", "arith.floordivsi"),
            ("d0 ceildiv 3", "arith.ceildivsi"),
            ("d0 mod 4", "arith.remsi"),
        ] {
            let src = format!(
                "func.func @f(%i: index) -> index {{\n %r = affine.apply #affine.map<(d0) -> ({map})>(%i)\n func.return %r : index\n}}"
            );
            let (text, report, ok) = lowered(&src, "lower, verify-structure, verify-types");
            assert!(ok, "{map}: {report}\n{text}");
            assert!(
                text.contains(op) && !text.contains("affine."),
                "{map}: {text}"
            );
        }
        // a remainder by a positive number is never negative: taken again after adding it back
        let src = "func.func @f(%i: index) -> index {\n %r = affine.apply #affine.map<(d0) -> (d0 mod 4)>(%i)\n func.return %r : index\n}";
        let (text, _, _) = lowered(src, "lower");
        assert_eq!(text.matches("arith.remsi").count(), 2, "{text}");
    }

    #[test]
    fn an_affine_loop_goes_all_the_way_to_blocks_in_one_lower() {
        let src = "func.func @f(%a: memref<10xf32>, %n: index) {\n \
            affine.for %i = 0 to 10 step 2 {\n %v = memref.load %a[%i] : memref<10xf32>\n }\n \
            affine.for %j = 1 to %n {\n %w = affine.apply #affine.map<(d0) -> (d0 + 1)>(%j)\n }\n func.return\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
        // two loops: a test and a branch each, with the bounds as constants or the value given
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
        assert!(
            text.contains("arith.constant 10 : index") && text.contains("arith.constant 2 : index"),
            "{text}"
        );
        assert!(text.contains("%n"), "{text}");
    }

    #[test]
    fn affine_and_scf_loops_side_by_side_lower_in_one_run() {
        // the `scf` rewrites may reach a loop the `affine` ones have just renamed, in the same round
        let src = "func.func @f(%n: index) {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
            scf.for %i = %c0 to %n step %c1 {\n affine.for %j = 0 to 4 {\n }\n }\n \
            affine.for %k = 0 to 3 {\n %m = affine.apply #affine.map<(d0) -> (d0 + 1)>(%k)\n %w = arith.addi %m, %m : index\n }\n \
            scf.for %l = %c0 to %n step %c1 {\n }\n func.return\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
        assert_eq!(text.matches("arith.cmpi slt").count(), 4, "{text}");
    }

    #[test]
    fn nested_affine_loops_lower_too() {
        let src = "func.func @f() {\n affine.for %i = 0 to 4 {\n affine.for %j = 0 to 4 {\n \
            %s = affine.apply #affine.map<(d0, d1) -> (d0 * 4 + d1)>(%i, %j)\n }\n }\n func.return\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("affine.") && !text.contains("scf."),
            "{text}"
        );
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
    }

    const RUNTIME: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n";
    const FULL: &str = "lower, convert-memref-types, verify-structure, verify-types";

    #[test]
    fn a_load_and_a_store_become_row_major_pointer_math() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<4x8xf32>, %i: index, %j: index, %x: f32) -> f32 {{\n \
            memref.store %x, %m[%i, %j] : memref<4x8xf32>\n %v = memref.load %m[%i, %j] : memref<4x8xf32>\n func.return %v : f32\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert_eq!(text.matches("llvm.getelementptr").count(), 2, "{text}");
        assert!(
            text.contains("llvm.load") && text.contains("llvm.store"),
            "{text}"
        );
        assert!(
            text.contains("arith.constant 8 : index") && text.contains("arith.muli"),
            "{text}"
        );
    }

    #[test]
    fn a_dynamic_dimension_is_read_with_dim_and_rank_zero_needs_no_offset() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<?x4xi32>, %z: memref<i32>, %i: index, %j: index) -> i32 {{\n \
            %v = memref.load %m[%i, %j] : memref<?x4xi32>\n %w = memref.load %z[] : memref<i32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        // the row length is fixed (4); the loads need no `dim`, and the scalar no `llvm.getelementptr`
        assert_eq!(text.matches("llvm.getelementptr").count(), 1, "{text}");
        let src = format!(
            "{RUNTIME}func.func @g(%m: memref<4x?xi32>, %i: index, %j: index) -> i32 {{\n \
            %v = memref.load %m[%i, %j] : memref<4x?xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        // a `?` after the first dimension makes the first stride a field to read
        assert!(text.contains("struct.extract %m, strides"), "{text}");
    }

    #[test]
    fn alloc_dealloc_and_copy_call_the_runtime() {
        let src = format!(
            "{RUNTIME}func.func @f(%n: index, %o: memref<?xi32>) {{\n \
            %m = memref.alloc(%n) : memref<?xi32>\n memref.copy %o, %m : memref<?xi32> to memref<?xi32>\n \
            memref.dealloc %m : memref<?xi32>\n func.return\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref.alloc")
                && !text.contains("memref.dealloc")
                && !text.contains("memref.copy"),
            "{text}"
        );
        for callee in ["@malloc(", "@memcpy(", "@free("] {
            assert!(
                text.contains(&format!("func.call {callee}")),
                "{callee}: {text}"
            );
        }
        assert!(
            text.contains("struct.make") && !text.contains("memref."),
            "{text}"
        );
    }

    #[test]
    fn alloca_dim_and_cast_lower_too() {
        let src = format!(
            "{RUNTIME}func.func @f(%n: index) -> index {{\n %c = arith.constant 0 : index\n \
            %s = memref.alloca() : memref<4xi32>\n %t = memref.cast %s : memref<4xi32> to memref<?xi32>\n \
            %d = memref.dim %t, %c : memref<?xi32>\n func.return %d : index\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("llvm.alloca") && !text.contains("memref."),
            "{text}"
        );
    }

    #[test]
    fn a_memref_in_a_signature_a_call_and_a_branch_becomes_its_descriptor() {
        let src = format!(
            "{RUNTIME}func.func private @g(memref<?xi32>)\n\
            func.func @f(%m: memref<?xi32>, %c: i1) -> memref<?xi32> {{\n func.call @g(%m) : (memref<?xi32>) -> ()\n \
            cf.cond_br %c, ^a(%m : memref<?xi32>), ^a(%m : memref<?xi32>)\n^a(%x: memref<?xi32>):\n func.return %x : memref<?xi32>\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref"), "{text}");
        assert!(
            text.contains(
                "%m: struct<alloc: !llvm.ptr, aligned: !llvm.ptr, offset: index, sizes: array<1xindex>, strides: array<1xindex>>"
            ),
            "{text}"
        );
    }

    #[test]
    fn the_address_of_a_buffer_lowers() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<4xi32>) -> !llvm.ptr {{\n \
            %a_aligned = memref.extract_aligned_pointer_as_index %m : memref<4xi32>\n %a = llvm.inttoptr %a_aligned : index to !llvm.ptr\n func.return %a : !llvm.ptr\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref") && !text.contains("memref.extract_aligned_pointer_as_index"),
            "{text}"
        );
    }

    #[test]
    fn a_local_buffer_loses_its_descriptor_after_simplify() {
        let src = format!(
            "{RUNTIME}func.func @f(%x: i32) -> i32 {{\n %z = arith.constant 0 : index\n \
            %m = memref.alloc() : memref<4xi32>\n memref.store %x, %m[%z] : memref<4xi32>\n \
            %v = memref.load %m[%z] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(
            &src,
            "lower, convert-memref-types, simplify, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref") && !text.contains("struct."),
            "{text}"
        );
        assert!(text.contains("@malloc") && text.contains("@free"), "{text}");
    }

    #[test]
    fn dim_with_an_index_known_at_run_time_selects_the_size() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<?x4x?xi32>, %k: index) -> index {{\n \
            %d = memref.dim %m, %k : memref<?x4x?xi32>\n func.return %d : index\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert_eq!(text.matches("arith.select").count(), 2, "{text}");
        assert!(!text.contains("memref"), "{text}");
    }

    const WINDOW: &str = "memref<4x?xf32, strided<[16, 2], offset: ?>>";

    #[test]
    fn a_subview_prints_as_it_is_read_and_lowers_to_a_new_descriptor() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<8x16xf32>, %i: index, %n: index) -> {WINDOW} {{\n \
            %w = memref.subview %m[%i, 0][4, %n][1, 2] : memref<8x16xf32> to {WINDOW}\n func.return %w : {WINDOW}\n}}"
        );
        let text = crate::testing::convert::round_trip(&src);
        assert!(
            text.contains("memref.subview %m[%i, 0][4, %n][1, 2] : memref<8x16xf32> to"),
            "{text}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref"), "{text}");
        // the offset is `i · 16` and the strides are the source's times the steps
        assert!(text.contains("arith.muli %i"), "{text}");
        assert!(text.contains("struct.make"), "{text}");
    }

    #[test]
    fn a_subview_that_is_read_from_goes_through_its_strides() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<8x16xf32>, %i: index) -> f32 {{\n \
            %w = memref.subview %m[2, 4][4, 4][1, 2] : memref<8x16xf32> to memref<4x4xf32, strided<[16, 2], offset: 36>>\n \
            %v = memref.load %w[%i, %i] : memref<4x4xf32, strided<[16, 2], offset: 36>>\n func.return %v : f32\n}}"
        );
        let (text, report, ok) = lowered(
            &src,
            "lower, convert-memref-types, simplify, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        // the window's descriptor is never built; the source's is a parameter, read for its address
        assert!(
            !text.contains("memref") && !text.contains("struct.make"),
            "{text}"
        );
    }

    #[test]
    fn an_unranked_memref_holds_the_address_of_a_ranked_descriptor() {
        let src = format!(
            "{RUNTIME}func.func private @take(memref<*xf32>)\n\
            func.func @f(%m: memref<4x?xf32>, %n: memref<*xf32>) -> memref<2x2xf32> {{\n \
            %u = memref.cast %m : memref<4x?xf32> to memref<*xf32>\n func.call @take(%u) : (memref<*xf32>) -> ()\n \
            %r = memref.cast %n : memref<*xf32> to memref<2x2xf32>\n func.return %r : memref<2x2xf32>\n}}"
        );
        let text = crate::testing::convert::round_trip(&src);
        assert!(text.contains("memref<*xf32>"), "{text}");
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref"), "{text}");
        // the ranked one is kept in the frame; the unranked one is its rank and that address
        assert!(
            text.contains("llvm.alloca") && text.contains("llvm.store") && text.contains("llvm.load"),
            "{text}"
        );
        assert!(
            text.contains("struct<rank: index, descriptor: !llvm.ptr>"),
            "{text}"
        );
    }

    #[test]
    fn a_memref_carried_round_a_loop_is_its_descriptor_in_the_loop_blocks() {
        let src = format!(
            "{RUNTIME}func.func @f(%n: index, %m: memref<4xi32>) -> memref<4xi32> {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
            %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %m) -> (memref<4xi32>) {{\n scf.yield %a : memref<4xi32>\n }}\n func.return %r : memref<4xi32>\n}}"
        );
        let (text, report, ok) = lowered(
            &src,
            "lower-control, lower, convert-memref-types, sroa, simplify, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref"), "{text}");
    }

    #[test]
    fn a_window_carried_round_a_loop_keeps_its_offset_and_size_as_loop_arguments_not_arrays() {
        // each trip moves the window on by one: the offset and the size change, so they are carried; the arrays are taken apart
        let src = format!(
            "{RUNTIME}func.func @f(%n: index, %m: memref<16xi32>) -> i32 {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
            %w0 = memref.subview %m[0][8][1] : memref<16xi32> to memref<8xi32, strided<[1]>>\n \
            %w1 = memref.cast %w0 : memref<8xi32, strided<[1]>> to memref<?xi32, strided<[1], offset: ?>>\n \
            %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %w1) -> (memref<?xi32, strided<[1], offset: ?>>) {{\n \
            %b = memref.subview %a[1][4][1] : memref<?xi32, strided<[1], offset: ?>> to memref<4xi32, strided<[1], offset: ?>>\n \
            %c = memref.cast %b : memref<4xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>\n \
            scf.yield %c : memref<?xi32, strided<[1], offset: ?>>\n }}\n \
            %v = memref.load %r[%c0] : memref<?xi32, strided<[1], offset: ?>>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(
            &src,
            "lower-control, lower, convert-memref-types, sroa, simplify, verify-structure, verify-types",
        );
        eprintln!("{text}");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref"), "{text}");
        assert!(!text.contains("array."), "{text}");
    }

    const PAIR: &str = "struct<a: i8, b: i32, c: f64>";

    #[test]
    fn a_field_of_a_struct_in_memory_is_a_view_at_its_byte_offset() {
        let src = format!(
            "{RUNTIME}func.func @f(%s: memref<{PAIR}>, %x: i32) {{\n %b = memref.field %s, b : memref<{PAIR}> to memref<i32>\n \
            %one = arith.constant 1 : i32\n %v = memref.load %b[] : memref<i32>\n %n = arith.addi %v, %one : i32\n memref.store %n, %b[] : memref<i32>\n func.return\n}}"
        );
        let text = crate::testing::convert::round_trip(&src);
        assert!(
            text.contains(
                "memref.field %s, b : memref<struct<a: i8, b: i32, c: f64>> to memref<i32>"
            ),
            "{text}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        // b is at 4 (after the byte and its padding): the address is moved on by that many bytes
        assert!(
            !text.contains("memref") && text.contains("llvm.getelementptr") && text.contains(", i8"),
            "{text}"
        );
        assert!(text.contains("arith.constant 4 : index"), "{text}");
    }

    #[test]
    fn a_missing_field_or_wrong_type_is_an_error() {
        for bad in [
            "%f = memref.field %s, nope : memref<struct<a: i32>> to memref<i32>",
            "%f = memref.field %s, a : memref<struct<a: i32>> to memref<i64>",
        ] {
            let c = crate::testing::convert::run(&format!(
                "func.func @f(%s: memref<struct<a: i32>>) {{\n {bad}\n func.return\n}}"
            ));
            assert!(c.has_error, "{bad}");
        }
        let c = crate::testing::convert::run(
            "func.func @f(%s: memref<4xi32>) {\n %f = memref.field %s, a : memref<4xi32> to memref<i32>\n func.return\n}",
        );
        assert!(c.has_error);
    }

    #[test]
    fn a_struct_in_a_buffer_that_is_not_promoted_has_the_size_the_layout_gives() {
        // 16 bytes: the alloc is asked for them
        let src = format!(
            "{RUNTIME}func.func @f(%n: index) {{\n %m = memref.alloc() : memref<{PAIR}>\n memref.dealloc %m : memref<{PAIR}>\n func.return\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(text.contains("arith.constant 16 : index"), "{text}");
    }

    #[test]
    fn a_leak_prints_as_written_and_lowers_to_the_buffer_itself() {
        let src = format!(
            "{RUNTIME}func.func @f(%n: index) -> memref<?xi32> {{\n %a = memref.alloc(%n) : memref<?xi32>\n %b = memref.alloc(%n) : memref<?xi32>\n memref.leak %a : memref<?xi32>\n \
            %s = memref.leak %b : memref<?xi32>\n func.return %s : memref<?xi32>\n}}"
        );
        let text = crate::testing::convert::round_trip(&src);
        assert!(
            text.contains("memref.leak %a : memref<?xi32>")
                && text.contains("%s = memref.leak %b : memref<?xi32>"),
            "{text}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref") && !text.contains("leak") && !text.contains("func.call @free"),
            "{text}"
        );
    }

    #[test]
    fn a_strided_memref_is_addressed_by_its_strides_and_offset() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<4x8xi32, strided<[16, 2], offset: 4>>, %i: index, %j: index) -> i32 {{\n \
            %v = memref.load %m[%i, %j] : memref<4x8xi32, strided<[16, 2], offset: 4>>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("arith.constant 16 : index")
                && text.contains("arith.constant 2 : index")
                && text.contains("arith.constant 4 : index"),
            "{text}"
        );
        // what is not known until the program runs is read from the descriptor
        let src = format!(
            "{RUNTIME}func.func @g(%m: memref<?x?xi32, strided<[?, 1], offset: ?>>, %i: index, %j: index) -> i32 {{\n \
            %v = memref.load %m[%i, %j] : memref<?x?xi32, strided<[?, 1], offset: ?>>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("array.extract") && text.contains("struct.extract %m, offset"),
            "{text}"
        );
        assert!(!text.contains("memref"), "{text}");
    }

    #[test]
    fn the_offset_of_a_strided_memref_is_the_one_in_its_type_and_the_address_is_the_aligned_pointer() {
        let src = format!(
            "{RUNTIME}func.func @f(%m: memref<4xi32, strided<[1], offset: 8>>) -> (index, !llvm.ptr) {{\n \
            %b, %o, %s, %t = memref.extract_strided_metadata %m : memref<4xi32, strided<[1], offset: 8>>\n \
            %a_aligned = memref.extract_aligned_pointer_as_index %m : memref<4xi32, strided<[1], offset: 8>>\n %a = llvm.inttoptr %a_aligned : index to !llvm.ptr\n func.return %o, %a : index, !llvm.ptr\n}}"
        );
        let (text, report, ok) = lowered(&src, FULL);
        assert!(ok, "{report}\n{text}");
        assert!(
            text.contains("llvm.ptrtoint") && text.contains("llvm.inttoptr") && !text.contains("memref"),
            "{text}"
        );
    }

    #[test]
    fn a_memref_with_a_layout_or_odd_elements_is_reported() {
        // a buffer is made with the identity layout: nothing says what its strides would be
        let src =
            "func.func @f() {\n %m = memref.alloc() : memref<4xi32, strided<[2]>>\n func.return\n}";
        let (_, report, ok) = lowered(src, "lower");
        assert!(!ok && report.contains("E161"), "{report}");
        let src =
            "func.func @f(%n: index) {\n %m = memref.alloc() : memref<4xf80>\n func.return\n}";
        let (_, report, ok) = lowered(src, "lower");
        assert!(!ok && report.contains("E161"), "{report}");
    }

    #[test]
    fn a_slot_that_is_promoted_never_becomes_a_pointer_and_one_that_is_not_does() {
        let src = format!(
            "{RUNTIME}func.func @f(%x: i32, %i: index) -> i32 {{\n \
            %s = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n memref.store %x, %s[%z] : memref<1xi32>\n \
            %v = memref.load %s[%z] : memref<1xi32>\n %t = memref.alloca() : memref<4xi32>\n \
            memref.store %v, %t[%i] : memref<4xi32>\n %w = memref.load %t[%i] : memref<4xi32>\n func.return %w : i32\n}}"
        );
        let (text, report, ok) = lowered(
            &src,
            "lower-control, mem2reg, lower, verify-structure, verify-types",
        );
        assert!(ok, "{report}\n{text}");
        assert!(
            !text.contains("memref.load") && !text.contains("memref.store"),
            "{text}"
        );
    }

    #[test]
    fn two_dialects_that_lower_into_each_other_are_reported() {
        let src = "func.func @f() {\n \"ping.x\"() : () -> ()\n func.return\n}";
        let (_, report, ok) = lowered_with(src, "lower", &[Arc::new(Ping), Arc::new(Pong)]);
        assert!(!ok, "{report}");
        assert!(report.contains("E161"), "{report}");
    }
}
