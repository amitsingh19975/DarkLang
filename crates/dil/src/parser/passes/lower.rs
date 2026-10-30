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
    fn two_dialects_that_lower_into_each_other_are_reported() {
        let src = "func.func @f() {\n \"ping.x\"() : () -> ()\n func.return\n}";
        let (_, report, ok) = lowered_with(src, "lower", &[Arc::new(Ping), Arc::new(Pong)]);
        assert!(!ok, "{report}");
        assert!(report.contains("E161"), "{report}");
    }
}
