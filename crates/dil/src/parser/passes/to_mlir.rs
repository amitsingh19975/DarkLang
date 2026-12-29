//! The IR for MLIR, without changing it: what is checked (`check-mlir`) and what is lowered on a scratch copy (`mlir-fallback`).
//!
//! The JIT takes the IR as it is, before the VM lowers it in place, and builds an MLIR module from it (`dark-lang-mlir`). Building does not
//! change the IR; the dialects say what each op becomes through the hooks of [`IrDialect`](crate::parser::ir::dialect::dialect::IrDialect):
//!
//! * `mlir_convert` converts an op into the ops MLIR gets in its place ([`MlirEmit`]), or says it crosses as it is;
//! * `mlir_ops` lists the ops of the dialect that MLIR has, `mlir_op_attrs` edits the attributes MLIR gets on them, `mlir_type` writes a type;
//! * what a dialect neither converts nor lists has no MLIR form: the normal lowering (`lowers_to`, the one the VM gets, in the order of
//!   `mlir_lowers_to`) is applied to it, on a copy of its function ([`fallback_copy`]), and the result is converted.
//!
//! `check-mlir` is a read-only pass that asks every dialect about every op, so that what cannot be converted is a diagnostic at the op
//! (`E191` a conversion that fails, `E189` attributes that cannot be made, `E190` an op that goes the normal way first, `E161` one that has
//! no way) and a note a conversion made is a warning (`E192`).

use ahash::AHashMap;
use rayon::prelude::*;
use dark_lang_diagnostics::errors::diganostic_error::{
    MlirAttrsFailed, MlirConvertFailed, MlirFallback, MlirNote, NoLowering,
};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::reg::ArcDialect,
        ids::OpId,
        mlir::{MlirAttr, MlirAttrs, MlirEmit, NamedGlobals},
        module::Module,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
};

/// What the dialect of an op does with it for MLIR.
pub enum Disposition {
    /// It is converted into these ops.
    Converted(MlirEmit),
    /// It crosses as it is (its dialect lists it).
    Crosses,
    /// It has no MLIR form: it needs the normal lowering first.
    Left,
    /// Its dialect could not convert it.
    Failed(String),
}

/// Asks the dialect of `op` what MLIR gets in its place.
pub fn classify(dialect: &ArcDialect, ctx: &Context, module: &Module, op: OpId, named: &NamedGlobals) -> Disposition {
    let mut emit = MlirEmit { named: named.clone(), ..MlirEmit::default() };
    match dialect.mlir_convert(ctx, module, op, &mut emit) {
        Err(why) => Disposition::Failed(why),
        Ok(true) => Disposition::Converted(emit),
        Ok(false)
            if dialect
                .mlir_ops()
                .contains(&module.get_string(module.op(op).name))
                && !dialect.mlir_needs_lowering(ctx, module, op) =>
        {
            Disposition::Crosses
        }
        Ok(false) => Disposition::Left,
    }
}

/// Visits `root` and the ops under it, in order, handing each to `f`; `f` says whether to go into the op (an op that is converted takes its
/// body with it: the instructions of an `asm.block` are not ops for MLIR).
pub fn visit(module: &Module, root: OpId, f: &mut dyn FnMut(OpId) -> bool) {
    if !f(root) {
        return;
    }
    for &region in &module.op(root).regions {
        for &block in &module.region(region).blocks {
            for op in module.block_ops(block).collect::<Vec<_>>() {
                visit(module, op, f);
            }
        }
    }
}

/// The ops under `root` with no MLIR form: `(op, dialect name, op name)`.
pub fn leftovers(ctx: &Context, module: &Module, root: OpId, named: &NamedGlobals) -> Vec<(OpId, &'static str, String)> {
    let mut dialects: AHashMap<crate::parser::ir::dialect::reg::DialectId, Option<ArcDialect>> =
        AHashMap::new();
    let mut out = Vec::new();
    visit(module, root, &mut |op| {
        let id = module.op(op).dialect;
        let Some(d) = dialects
            .entry(id)
            .or_insert_with(|| module.resolve_dialect(ctx, id))
            .clone()
        else {
            return true;
        };
        match classify(&d, ctx, module, op, named) {
            Disposition::Left => {
                out.push((
                    op,
                    d.name(),
                    module.get_string(module.op(op).name).to_owned(),
                ));
                true
            }
            Disposition::Converted(_) => false,
            _ => true,
        }
    });
    out
}

/// The first target the dialect prefers for MLIR that lowers `name`.
fn fallback_target(dialect: &ArcDialect, name: &str) -> Option<&'static str> {
    dialect.mlir_lowers_to().iter().copied().find(|&to| {
        let mut set = crate::parser::rewrite::PatternSet::new();
        dialect.lowering_patterns(to, &mut set) && {
            set.retain_roots(&[name]);
            !set.is_empty()
        }
    })
}

/// The attributes an op starts with for MLIR: its own, as they are.
pub fn own_attrs(ctx: &Context, module: &Module, op: OpId) -> MlirAttrs {
    let mut own = Vec::new();
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) {
        for (key, value) in items {
            if let Some(value) = ctx.get_attr(*value) {
                own.push((
                    module.get_string(*key).to_owned(),
                    MlirAttr::Ir(value.clone()),
                ));
            }
        }
    }
    MlirAttrs::new(own)
}

#[derive(Clone, Copy, Default)]
pub struct CheckMlirPass;

impl Pass for CheckMlirPass {
    fn name(&self) -> &'static str {
        "check-mlir"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let module = cx.module();
        let named = NamedGlobals::default();
        let mut found: Vec<(OpId, Finding)> = Vec::new();
        let mut dialects = Dialects::new();
        // one look at every op, which changes nothing: what is directly under the target is checked side by side
        if check_op(module, &ctx, &mut dialects, &named, target, &mut found) {
            let tops: Vec<OpId> = module
                .op(target)
                .regions
                .iter()
                .flat_map(|&region| &module.region(region).blocks)
                .flat_map(|&block| module.block_ops(block))
                .collect();
            let under: Vec<Vec<(OpId, Finding)>> = tops
                .par_iter()
                .map_init(Dialects::new, |dialects, &top| {
                    let mut found = Vec::new();
                    visit(module, top, &mut |op| check_op(module, &ctx, dialects, &named, op, &mut found));
                    found
                })
                .collect();
            found.extend(under.into_iter().flatten());
        }
        // said in program order, whatever order they were found in
        let mut failed = false;
        for (op, finding) in found {
            let name = module.get_string(module.op(op).name);
            match finding {
                Finding::Failed(why) => cx.diagnostics().error_at(op, MlirConvertFailed::diag(name, &why)),
                Finding::Attrs(why) => cx.diagnostics().error_at(op, MlirAttrsFailed::diag(name, &why)),
                Finding::NoLowering => cx.diagnostics().error_at(op, NoLowering::diag(name, "an MLIR op, or a lowering to one")),
                Finding::Note(note) => {
                    cx.diagnostics().warning_at(op, MlirNote::diag(name, &note));
                    continue;
                }
                // the op is lowered the way the VM gets it (or the way the dialect prefers for MLIR): say so, as MLIR may have
                // optimized the original better
                Finding::Fallback(to) => {
                    cx.diagnostics().warning_at(op, MlirFallback::diag(name, to));
                    continue;
                }
            };
            failed = true;
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// The dialects looked up so far.
type Dialects = AHashMap<crate::parser::ir::dialect::reg::DialectId, Option<ArcDialect>>;

/// What [`CheckMlirPass`] has to say of an op.
enum Finding {
    Failed(String),
    Attrs(String),
    Note(String),
    Fallback(&'static str),
    NoLowering,
}

/// Puts what there is to say of `op` on `found`; whether what is inside it is to be looked at too.
fn check_op(
    module: &Module,
    ctx: &Context,
    dialects: &mut Dialects,
    named: &NamedGlobals,
    op: OpId,
    found: &mut Vec<(OpId, Finding)>,
) -> bool {
    let id = module.op(op).dialect;
    let Some(d) = dialects.entry(id).or_insert_with(|| module.resolve_dialect(ctx, id)).clone() else {
        return true;
    };
    match classify(&d, ctx, module, op, named) {
        Disposition::Failed(why) => {
            found.push((op, Finding::Failed(why.to_string())));
            false
        }
        Disposition::Converted(emit) => {
            found.extend(emit.warnings.into_iter().map(|note| (op, Finding::Note(note))));
            false
        }
        Disposition::Crosses => {
            // what the dialect asks for, now, so that a failure is a diagnostic at the op and not an error of the build
            let mut attrs = own_attrs(ctx, module, op);
            if let Err(why) = d.mlir_op_attrs(ctx, module, op, &mut attrs) {
                found.push((op, Finding::Attrs(why.to_string())));
            }
            true
        }
        Disposition::Left => {
            let finding = fallback_target(&d, module.get_string(module.op(op).name)).map_or(Finding::NoLowering, Finding::Fallback);
            found.push((op, finding));
            true
        }
    }
}

/// Rounds of "the normal lowering of what has no MLIR form" (a lowering can make ops of another dialect).
const MAX_ROUNDS: usize = 8;

/// Lowers the ops with no MLIR form the normal way, until none is left or nothing changes. Run on a copy ([`fallback_copy`]): it changes the IR.
#[derive(Clone, Copy, Default)]
pub struct MlirFallbackPass;

impl Pass for MlirFallbackPass {
    fn name(&self) -> &'static str {
        "mlir-fallback"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let dialects: Vec<ArcDialect> = ctx.registry.read().dialects().to_vec();
        for _ in 0..MAX_ROUNDS {
            // (a new one each round: the lowering changes the module)
            let left = leftovers(&ctx, cx.module(), target, &NamedGlobals::default());
            if left.is_empty() {
                return Ok(());
            }
            let mut applied = 0;
            for d in &dialects {
                let names: Vec<&str> = left
                    .iter()
                    .filter(|(_, dialect, _)| *dialect == d.name())
                    .map(|(_, _, n)| n.as_str())
                    .collect();
                if names.is_empty() {
                    continue;
                }
                // the first target the dialect prefers for MLIR that has a lowering of these ops
                for &to in d.mlir_lowers_to() {
                    let mut set = crate::parser::rewrite::PatternSet::new();
                    if !d.lowering_patterns(to, &mut set) {
                        continue;
                    }
                    set.retain_roots(&names);
                    if set.is_empty() {
                        continue;
                    }
                    applied += crate::parser::rewrite::apply_patterns_once(cx, target, set)?;
                    break;
                }
            }
            if applied == 0 {
                break;
            }
        }
        for (op, _, name) in leftovers(&ctx, cx.module(), target, &NamedGlobals::default()) {
            cx.diagnostics().error_at(
                op,
                NoLowering::diag(&name, "an MLIR op, or a lowering to one"),
            );
        }
        Err(PassFailure)
    }
}

/// A copy of the function `func` of `module` in a module of its own, with the ops that have no MLIR form lowered the normal way. The IR
/// of `module` is not changed. The copy's locations are not those of the original.
pub fn fallback_copy(
    ctx: &std::sync::Arc<Context>,
    module: &Module,
    func: OpId,
) -> Result<(Module, OpId), String> {
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    let mut scratch = Module::new(
        module.buf.clone(),
        module.loc_reg.clone(),
        module.target.triple.clone(),
    );
    scratch.target = module.target.clone();
    // the declarations the constructs of `omp` and `acc` name (a privatizer, a reducer, a recipe) are read where the construct is lowered
    let top: Vec<OpId> = module.block_ops(module.module_block()).collect();
    for decl in top {
        let name = module.get_string(module.op(decl).name);
        if matches!(name, "omp.private" | "omp.declare_reduction" | "acc.private.recipe" | "acc.firstprivate.recipe" | "acc.reduction.recipe") {
            let made = module.copy_subtree_to(&mut scratch, decl);
            let at = scratch.module_block();
            scratch.append_op(at, made);
        }
    }
    let copy = module.copy_subtree_to(&mut scratch, func);
    let block = scratch.module_block();
    scratch.append_op(block, copy);

    let capture = StringConsumer::new();
    let consumer: std::sync::Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut manager = crate::parser::pass::PassManager::new();
    manager.add(MlirFallbackPass);
    manager
        .run(ctx, &mut scratch, &consumer, &codes)
        .map_err(|_| capture.take())?;
    Ok((scratch, copy))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        parser::{
            ir::{
                mlir::{MlirAttr, MlirAttrs},
                walk::ops_under,
            },
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::{Converted, run},
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use super::*;

    /// Runs `check-mlir` (after the passes the MLIR path starts with) on `src`: the report and whether it was clean.
    fn checked(src: &str) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        check(&mut c)
    }

    fn check(c: &mut Converted) -> (String, bool) {
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager
            .set_pipeline(
                Pipeline::parse("export-facts, strip-ownership, check-mlir", &registry).unwrap(),
            )
            .keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (capture.take(), ok)
    }

    /// The attributes the dialect of the first op called `name` asks for, after the passes the MLIR path starts with.
    fn asked(src: &str, name: &str) -> MlirAttrs {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let (report, ok) = check(&mut c);
        assert!(ok, "{report}");
        let op = ops_under(&c.module, c.module.root)
            .into_iter()
            .find(|&o| c.module.get_string(c.module.op(o).name) == name)
            .unwrap_or_else(|| panic!("no {name}"));
        let mut attrs = own_attrs(&c.ctx, &c.module, op);
        let dialect = c
            .module
            .resolve_dialect(&c.ctx, c.module.op(op).dialect)
            .expect("a dialect");
        dialect
            .mlir_op_attrs(&c.ctx, &c.module, op, &mut attrs)
            .unwrap();
        attrs
    }

    #[test]
    fn mlir_dialects_cross_as_they_are() {
        let (report, ok) = checked(
            "func.func @f(%a: i64, %b: i64) -> i64 {\n %c = arith.addi %a, %b : i64\n func.return %c : i64\n}",
        );
        assert!(ok && report.is_empty(), "{report}");
    }

    #[test]
    fn an_op_with_no_mlir_form_is_announced_when_the_normal_lowering_has_one() {
        let (report, ok) = checked(
            "func.func @f(%s: memref<struct<a: i8, b: i32>>) -> memref<i32> {\n %b = memref.field %s, b : memref<struct<a: i8, b: i32>> to memref<i32>\n func.return %b : memref<i32>\n}",
        );
        assert!(ok, "{report}");
        assert!(
            report.contains("E190") && report.contains("memref.field"),
            "{report}"
        );
    }

    /// A dialect of one op that has no MLIR form and no lowering.
    #[derive(Debug)]
    struct Nothing;

    impl crate::parser::ir::dialect::dialect::IrDialect for Nothing {
        fn name(&self) -> &'static str {
            "nothing"
        }
        fn match_rules(&self) -> &'static [crate::parser::ir::dialect::match_rule::MatchRule] {
            &[crate::parser::ir::dialect::match_rule::MatchRule::Prefix(
                "nothing.",
            )]
        }
        fn valid_ops(&self) -> &'static [&'static str] {
            &["nothing.op"]
        }
    }

    #[test]
    fn what_has_neither_form_is_reported() {
        use crate::testing::convert::run_with;
        let mut c = run_with(
            "func.func @f() -> i32 {\n %v = \"nothing.op\"() : () -> i32\n func.return %v : i32\n}",
            Arc::new(Nothing),
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let (report, ok) = check(&mut c);
        assert!(
            !ok && report.contains("E161") && report.contains("nothing.op"),
            "{report}"
        );
    }

    #[test]
    fn a_conversion_that_fails_is_a_diagnostic_at_the_op() {
        let (report, ok) = checked(
            "func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(frob $a = %a) outs(x0 : i64) {\n mov x0, $a\n }\n func.return %r : i64\n}",
        );
        assert!(
            !ok && report.contains("E191") && report.contains("frob"),
            "{report}"
        );
    }

    #[test]
    fn a_note_a_conversion_makes_is_a_warning() {
        let (report, ok) = checked(
            "func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(gp64 $a = %a) outs(x0 : i64) {\n add $a, $a, #1\n mov x0, $a\n }\n func.return %r : i64\n}",
        );
        assert!(
            ok && report.contains("E192") && report.contains("$a"),
            "{report}"
        );
    }

    #[test]
    fn a_hook_that_fails_is_a_diagnostic_at_the_op() {
        // the generic form is not checked by the dialect's syntax: a predicate that is no name MLIR knows reaches the hook
        let (report, ok) = checked(
            "func.func @f(%a: i32, %b: i32) -> i1 {\n %c = \"arith.cmpi\"(%a, %b) {predicate = \"bogus\"} : (i32, i32) -> i1\n func.return %c : i1\n}",
        );
        assert!(
            !ok && report.contains("E189") && report.contains("bogus"),
            "{report}"
        );
    }

    #[test]
    fn the_fallback_lowers_a_copy_and_leaves_the_function_alone() {
        let c = run(
            "func.func @f(%s: memref<struct<a: i8, b: i32>>) -> memref<i32> {\n %b = memref.field %s, b : memref<struct<a: i8, b: i32>> to memref<i32>\n func.return %b : memref<i32>\n}",
        );
        let f = ops_under(&c.module, c.module.root)
            .into_iter()
            .find(|&o| c.module.get_string(c.module.op(o).name) == "func.func")
            .unwrap();
        let before = c.text.clone();
        let (copy, root) = fallback_copy(&c.ctx, &c.module, f).unwrap();
        // the original is as it was, the copy has the ops of the lowering of `memref.field`
        let mut after = String::new();
        crate::parser::ir::dumper::Writer::new(&mut after)
            .write_module(&c.ctx, &c.module)
            .unwrap();
        assert_eq!(after, before);
        assert!(leftovers(&c.ctx, &copy, root, &Default::default()).is_empty());
        let names: Vec<_> = ops_under(&copy, root)
            .into_iter()
            .map(|o| copy.get_string(copy.op(o).name))
            .collect();
        assert!(
            names.contains(&"llvm.getelementptr") && !names.contains(&"memref.field"),
            "{names:?}"
        );
    }

    // ── what each dialect says MLIR wants on its ops (`mlir_op_attrs`): testable here, without MLIR ──────────────────────────────

    #[test]
    fn a_comparison_asks_for_the_integer_of_its_predicate() {
        let a = asked(
            "func.func @f(%a: i32, %b: i32) -> i1 {\n %c = arith.cmpi slt, %a, %b : i32\n func.return %c : i1\n}",
            "arith.cmpi",
        );
        assert_eq!(a.get("predicate"), Some(&MlirAttr::Int(2, None)));
        let f = asked(
            "func.func @f(%a: f32, %b: f32) -> i1 {\n %c = arith.cmpf olt, %a, %b : f32\n func.return %c : i1\n}",
            "arith.cmpf",
        );
        assert_eq!(f.get("predicate"), Some(&MlirAttr::Int(4, None)));
    }

    #[test]
    fn a_conditional_branch_and_an_allocation_ask_for_their_segment_sizes() {
        let a = asked(
            "func.func @f(%c: i1, %x: i32) -> i32 {\n cf.cond_br %c, ^t(%x : i32), ^f\n ^t(%a: i32):\n func.return %a : i32\n ^f:\n func.return %x : i32\n}",
            "cf.cond_br",
        );
        assert_eq!(
            a.get("operandSegmentSizes"),
            Some(&MlirAttr::DenseI32(vec![1, 1, 0]))
        );
        let m = asked(
            "func.func @f(%n: index) {\n %m = memref.alloca(%n) : memref<?xf32>\n func.return\n}",
            "memref.alloca",
        );
        assert_eq!(
            m.get("operandSegmentSizes"),
            Some(&MlirAttr::DenseI32(vec![1, 0]))
        );
    }

    #[test]
    fn a_vector_extract_asks_for_a_static_position() {
        let a = asked(
            "func.func @f(%v: vector<4xi32>) -> i32 {\n %e = vector.extract %v[2] : i32 from vector<4xi32>\n func.return %e : i32\n}",
            "vector.extract",
        );
        assert_eq!(a.get("static_position"), Some(&MlirAttr::DenseI64(vec![2])));
        assert!(a.get("position").is_none());
    }

    #[test]
    fn an_affine_loop_asks_for_its_maps_and_segments() {
        let constant = asked(
            "func.func @f() {\n affine.for %i = 0 to 8 {\n }\n func.return\n}",
            "affine.for",
        );
        assert_eq!(
            constant.get("operandSegmentSizes"),
            Some(&MlirAttr::DenseI32(vec![0, 0, 0]))
        );
        assert!(
            matches!(constant.get("lowerBoundMap"), Some(MlirAttr::AffineMap(_)))
                && matches!(constant.get("upperBoundMap"), Some(MlirAttr::AffineMap(_)))
        );
        let valued = asked(
            "func.func @f(%n: index) {\n affine.for %i = 0 to %n {\n }\n func.return\n}",
            "affine.for",
        );
        assert_eq!(
            valued.get("operandSegmentSizes"),
            Some(&MlirAttr::DenseI32(vec![0, 1, 0]))
        );
    }

    #[test]
    fn a_function_asks_for_hints_on_the_pointer_and_nothing_on_its_parameters() {
        let a = asked(
            "func.func @f(%a: memref<8xf32> {mut}, %p: !llvm.ptr {borrow}, %v: f32) attributes {pure} {\n func.return\n}",
            "func.func",
        );
        assert!(a.get("arg_attrs").is_none());
        // the memref is five arguments (the aligned pointer is the second), the pointer comes after them
        let expected = MlirAttr::Array(vec![
            MlirAttr::Array(vec![
                MlirAttr::Int(1, None),
                MlirAttr::Str("llvm.noalias".into()),
                MlirAttr::Str("llvm.nocapture".into()),
            ]),
            MlirAttr::Array(vec![
                MlirAttr::Int(5, None),
                MlirAttr::Str("llvm.readonly".into()),
                MlirAttr::Str("llvm.nocapture".into()),
            ]),
        ]);
        assert_eq!(a.get("dark.pointer_hints"), Some(&expected));
        // a pure function that takes addresses reads through them
        assert_eq!(a.get("dark.memory"), Some(&MlirAttr::Int(1, None)));
        assert!(a.get("memory").is_none());
        assert!(a.get("pure").is_none());
    }

    #[test]
    fn known_function_arith_llvm_and_memref_attributes_map_to_mlir() {
        // 1. Function attributes (`noinline`, `cold`, `nounwind`, `readonly`) -> `passthrough` + `dark.memory`.
        // Use a bodyless declaration so automatic purity inference does not upgrade `readonly` to `memory = "none"`.
        let fn_attrs = asked(
            "func.func private @f(i64) -> i64 attributes {noinline, cold, nounwind, readonly}",
            "func.func",
        );
        assert_eq!(
            fn_attrs.get("passthrough"),
            Some(&MlirAttr::Array(vec![
                MlirAttr::Str("noinline".into()),
                MlirAttr::Str("cold".into()),
                MlirAttr::Str("nounwind".into()),
            ]))
        );
        assert_eq!(fn_attrs.get("dark.memory"), Some(&MlirAttr::Int(4, None)));
        assert!(fn_attrs.get("noinline").is_none());
        assert!(fn_attrs.get("cold").is_none());
        assert!(fn_attrs.get("readonly").is_none());

        // 1b. `inlinehint` and `alwaysinline` map to LLVM `passthrough` and are stripped (defined pure
        // non-allocating functions also receive `nounwind`, `nofree`, and `willreturn`).
        let hint_attrs = asked(
            "func.func @h(%x: i64) -> i64 attributes {inlinehint} {\n func.return %x : i64\n}",
            "func.func",
        );
        assert_eq!(
            hint_attrs.get("passthrough"),
            Some(&MlirAttr::Array(vec![
                MlirAttr::Str("inlinehint".into()),
                MlirAttr::Str("nounwind".into()),
                MlirAttr::Str("nofree".into()),
                MlirAttr::Str("willreturn".into()),
            ]))
        );
        assert!(hint_attrs.get("inlinehint").is_none());

        let always_attrs = asked(
            "func.func @a(%x: i64) -> i64 attributes {alwaysinline} {\n func.return %x : i64\n}",
            "func.func",
        );
        assert_eq!(
            always_attrs.get("passthrough"),
            Some(&MlirAttr::Array(vec![
                MlirAttr::Str("alwaysinline".into()),
                MlirAttr::Str("nounwind".into()),
                MlirAttr::Str("nofree".into()),
                MlirAttr::Str("willreturn".into()),
            ]))
        );
        assert!(always_attrs.get("alwaysinline").is_none());

        // 1c. Bodyless `@import` with `@semantics(no_alloc, no_unwind)` propagates `nounwind` + `nofree`.
        let ext_attrs = asked(
            "func.func private @ext_math(f64) -> f64 attributes {semantics = \"no_alloc,no_unwind\"}",
            "func.func",
        );
        assert_eq!(
            ext_attrs.get("passthrough"),
            Some(&MlirAttr::Array(vec![
                MlirAttr::Str("nounwind".into()),
                MlirAttr::Str("nofree".into()),
            ]))
        );

        // 2. `arith.cmpf` with `fastmath` converts BOTH `fastmath` AND `predicate`.
        let cmpf = asked(
            "func.func @f(%a: f32, %b: f32) -> i1 {\n %c = arith.cmpf olt, %a, %b {fastmath = \"nnan\"} : f32\n func.return %c : i1\n}",
            "arith.cmpf",
        );
        assert_eq!(cmpf.get("fastmath"), Some(&MlirAttr::FastMath("nnan".into())));
        assert_eq!(cmpf.get("predicate"), Some(&MlirAttr::Int(4, None)));

        // 3. `arith.addi` `overflowFlags` -> `MlirAttr::OverflowFlags`.
        let addi = asked(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %r = arith.addi %a, %b {overflowFlags = \"nsw, nuw\"} : i32\n func.return %r : i32\n}",
            "arith.addi",
        );
        assert_eq!(
            addi.get("overflowFlags"),
            Some(&MlirAttr::OverflowFlags("nsw,nuw".into()))
        );

        // 4. `llvm.load` maps `volatile` -> `volatile_`, `readonly` -> `invariant`, `ordering` -> i64, `alignment` -> i64.
        let load = asked(
            "func.func @f(%p: !llvm.ptr) -> i64 {\n %v = llvm.load %p {volatile, nontemporal, readonly, alignment = 8, ordering = \"acquire\"} : !llvm.ptr -> i64\n func.return %v : i64\n}",
            "llvm.load",
        );
        assert_eq!(load.get("volatile_"), Some(&MlirAttr::Unit));
        assert!(load.get("volatile").is_none());
        assert_eq!(load.get("nontemporal"), Some(&MlirAttr::Unit));
        assert_eq!(load.get("invariant"), Some(&MlirAttr::Unit));
        assert!(load.get("readonly").is_none());
        assert!(matches!(load.get("alignment"), Some(MlirAttr::Int(8, Some(_)))));
        assert!(matches!(load.get("ordering"), Some(MlirAttr::Int(4, Some(_)))));

        // 5. `swiftself` parameter hint -> `dark.pointer_hints`, and SME ZA/streaming attrs -> `passthrough`.
        let sme_swift = asked(
            "func.func @k(%x: i64, %ctx: !llvm.ptr {swiftself}) -> i64 attributes {aarch64_pstate_sm_enabled, aarch64_out_za} {\n func.return %x : i64\n}",
            "func.func",
        );
        assert_eq!(
            sme_swift.get("dark.pointer_hints"),
            Some(&MlirAttr::Array(vec![MlirAttr::Array(vec![
                MlirAttr::Int(1, None),
                MlirAttr::Str("llvm.swiftself".into()),
            ])]))
        );
        assert_eq!(
            sme_swift.get("passthrough"),
            Some(&MlirAttr::Array(vec![
                MlirAttr::Str("nounwind".into()),
                MlirAttr::Str("nofree".into()),
                MlirAttr::Str("aarch64_pstate_sm_enabled".into()),
                MlirAttr::Str("aarch64_out_za".into()),
                MlirAttr::Str("willreturn".into()),
            ]))
        );
    }

    /// A dialect of one op that lowers to `ptr` (the VM's choice) or to `arith` (the one it prefers for MLIR), to tell which is taken.
    #[derive(Debug)]
    struct Fb;

    impl crate::parser::ir::dialect::dialect::IrDialect for Fb {
        fn name(&self) -> &'static str {
            "fb"
        }
        fn match_rules(&self) -> &'static [crate::parser::ir::dialect::match_rule::MatchRule] {
            &[crate::parser::ir::dialect::match_rule::MatchRule::Prefix(
                "fb.",
            )]
        }
        fn valid_ops(&self) -> &'static [&'static str] {
            &["fb.op"]
        }
        fn lowers_to(&self) -> &'static [&'static str] {
            &["llvm", "arith"]
        }
        fn mlir_lowers_to(&self) -> &'static [&'static str] {
            &["arith"]
        }
        fn lowering_patterns(
            &self,
            to: &str,
            patterns: &mut crate::parser::rewrite::PatternSet,
        ) -> bool {
            if !matches!(to, "llvm" | "arith") {
                return false;
            }
            patterns.on("fb.op").named("fb-op").run(|rw, op| {
                let ty = rw.module().value(rw.results(op)[0]).ty;
                rw.replace_with(
                    op,
                    crate::parser::rewrite::OpSpec::new("llvm.mlir.zero").result(ty),
                )
            });
            true
        }
    }

    #[test]
    fn a_dialect_chooses_what_its_ops_are_lowered_to_for_mlir() {
        use crate::testing::convert::run_with;
        let mut c = run_with(
            "func.func @f() -> !llvm.ptr {\n %p = \"fb.op\"() : () -> !llvm.ptr\n func.return %p : !llvm.ptr\n}",
            Arc::new(Fb),
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let (report, ok) = check(&mut c);
        assert!(ok, "{report}");
        // the VM would have gone to `ptr`; MLIR's preference is `arith`
        assert!(
            report.contains("lowered to arith") || report.contains("lowered to `arith`"),
            "{report}"
        );
    }
}
