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

use ahash::AHashSet;

use crate::parser::{
    ir::{context::Context, dialect::reg::ArcDialect, ids::OpId, module::Module, walk::ops_under},
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{ConversionTarget, PatternSet, apply_patterns_once, report_illegal},
};

/// More rounds than any chain of dialects is long.
const MAX_ROUNDS: usize = 16;

#[derive(Default)]
pub struct LowerPass;

/// The dialects with ops under `root` that have a lowering.
fn lowerable(module: &Module, ctx: &Context, root: OpId) -> Vec<ArcDialect> {
    let mut seen = AHashSet::new();
    let mut found = Vec::new();
    let mut look = |op: &crate::parser::ir::op::Op| {
        if seen.insert(op.dialect) {
            if let Some(dialect) = module.resolve_dialect(ctx, op.dialect) {
                if !dialect.lowers_to().is_empty() {
                    found.push(dialect);
                }
            }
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
        "lower"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<crate::parser::pass::ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(LowerPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let mut dialects = lowerable(cx.module(), cx.ctx(), target);
        for _ in 0..MAX_ROUNDS {
            if dialects.is_empty() {
                return Ok(());
            }
            let mut patterns = PatternSet::new();
            for dialect in &dialects {
                let to = dialect.lowers_to()[0];
                dialect.lowering_patterns(to, &mut patterns);
            }
            let applied = apply_patterns_once(cx, target, patterns)?;
            dialects = lowerable(cx.module(), cx.ctx(), target);
            if applied == 0 && !dialects.is_empty() {
                break;
            }
        }
        // what is left cannot be lowered (or never ends): say which ops
        for dialect in &dialects {
            let to = dialect.lowers_to()[0];
            report_illegal(
                cx,
                target,
                &ConversionTarget::new(to).illegal_dialect(dialect.name()),
            );
        }
        Err(PassFailure)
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
        assert!(text.contains("arith.muli") && text.contains("arith.addi") && text.contains("arith.constant 2 : index"), "{text}");
        // the division and remainder operators
        for (map, op) in [("d0 floordiv 3", "arith.floordivsi"), ("d0 ceildiv 3", "arith.ceildivsi"), ("d0 mod 4", "arith.remsi")] {
            let src = format!(
                "func.func @f(%i: index) -> index {{\n %r = affine.apply #affine.map<(d0) -> ({map})>(%i)\n func.return %r : index\n}}"
            );
            let (text, report, ok) = lowered(&src, "lower, verify-structure, verify-types");
            assert!(ok, "{map}: {report}\n{text}");
            assert!(text.contains(op) && !text.contains("affine."), "{map}: {text}");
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
        assert!(!text.contains("affine.") && !text.contains("scf."), "{text}");
        // two loops: a test and a branch each, with the bounds as constants or the value given
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
        assert!(text.contains("arith.constant 10 : index") && text.contains("arith.constant 2 : index"), "{text}");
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
        assert!(!text.contains("affine.") && !text.contains("scf."), "{text}");
        assert_eq!(text.matches("arith.cmpi slt").count(), 4, "{text}");
    }

    #[test]
    fn nested_affine_loops_lower_too() {
        let src = "func.func @f() {\n affine.for %i = 0 to 4 {\n affine.for %j = 0 to 4 {\n \
            %s = affine.apply #affine.map<(d0, d1) -> (d0 * 4 + d1)>(%i, %j)\n }\n }\n func.return\n}";
        let (text, report, ok) = lowered(src, "lower, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("affine.") && !text.contains("scf."), "{text}");
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
    }

    #[test]
    fn two_dialects_that_lower_into_each_other_are_reported() {
        let src = "func.func @f() {\n \"ping.x\"() : () -> ()\n func.return\n}";
        let (_, report, ok) = lowered_with(src, "lower", &[Arc::new(Ping), Arc::new(Pong)]);
        assert!(!ok, "{report}");
        assert!(report.contains("E161"), "{report}");
    }
}
