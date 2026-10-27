//! `lower-<from>-to-<to>`: turn the ops of one dialect into ops of another.

use crate::parser::{
    ir::ids::OpId,
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{ConversionTarget, PatternSet, apply_conversion},
};
use dark_lang_diagnostics::errors::diganostic_error::NoLowering;

/// Runs the patterns `from` offers for lowering to `to` (`IrDialect::lowering_patterns`) and fails
/// if any op of `from` is left (`E161`).
pub struct LowerPass {
    name: &'static str,
    from: &'static str,
    to: &'static str,
}

impl LowerPass {
    pub fn new(name: &'static str, from: &'static str, to: &'static str) -> Self {
        LowerPass { name, from, to }
    }
}

impl Pass for LowerPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let dialect = cx.ctx().registry.read().by_name(self.from);
        let mut patterns = PatternSet::new();
        let offered = dialect.is_some_and(|d| d.lowering_patterns(self.to, &mut patterns));
        let conversion = ConversionTarget::new(self.to).illegal_dialect(self.from);
        if !offered {
            // nothing to apply: whatever is there cannot be lowered
            let module = cx.module();
            let left: Vec<OpId> = crate::parser::ir::walk::ops_under(module, target)
                .into_iter()
                .filter(|&op| conversion.is_illegal(module.get_string(module.op(op).name)))
                .collect();
            for &op in &left {
                let name = module.get_string(module.op(op).name);
                cx.diagnostics().error_at(op, NoLowering::diag(name, self.to));
            }
            return if left.is_empty() { Ok(()) } else { Err(PassFailure) };
        }
        apply_conversion(cx, target, &conversion, patterns).map(|_| ())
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
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (text(&c.ctx, &c.module), flatten(&capture.take()), ok)
    }

    fn flatten(report: &str) -> String {
        report
            .chars()
            .map(|c| if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎".contains(c) { ' ' } else { c })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn text(ctx: &Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out).write_module(ctx, module).expect("prints");
        out
    }

    const SUM: &str = "func.func @sum(%n: index) -> index {\n\
        %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
        %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (index) {\n\
          %a = arith.addi %acc, %i : index\n scf.yield %a : index\n }\n\
        func.return %s : index\n}";

    #[test]
    fn a_for_loop_becomes_blocks_and_branches() {
        let (text, report, ok) = lowered(SUM, "lower-scf-to-cf, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert!(text.contains("arith.cmpi slt") && text.contains("cf.cond_br") && text.contains("cf.br"), "{text}");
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
        let (text, report, ok) = lowered(src, "lower-scf-to-cf, verify-structure, verify-types");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert!(text.matches("cf.br").count() >= 2 && text.contains("cf.cond_br"), "{text}");
    }

    #[test]
    fn nested_loops_all_lower() {
        let src = "func.func @nest(%n: index) {\n\
            %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n\
            scf.for %i = %c0 to %n step %c1 {\n\
              scf.for %j = %c0 to %n step %c1 {\n }\n }\n\
            func.return\n}";
        let (text, report, ok) = lowered(src, "lower-scf-to-cf, verify-structure");
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("scf."), "{text}");
        assert_eq!(text.matches("arith.cmpi slt").count(), 2, "{text}");
    }

    #[test]
    fn code_without_scf_is_left_alone() {
        let src = "func.func @f(%x: i32) -> i32 {\n func.return %x : i32\n}";
        let (text, report, ok) = lowered(src, "lower-scf-to-cf, verify-structure");
        assert!(ok, "{report}\n{text}");
        assert!(text.contains("func.return %x"), "{text}");
    }

    #[test]
    fn an_op_that_survives_is_reported() {
        // a yield outside any loop has nothing to lower it
        let src = "func.func @f(%x: i32) {\n scf.yield\n}";
        let (_, report, ok) = lowered(src, "lower-scf-to-cf");
        assert!(!ok, "{report}");
        assert!(report.contains("E161"), "{report}");
    }
}
