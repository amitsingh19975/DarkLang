use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MathDialect;

impl IrDialect for MathDialect {
    fn name(&self) -> &'static str {
        "math"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("math.")]
    }

    fn flags(&self, _name: &str) -> OpFlags {
        // All math ops are pure (no memory, no control-flow side effects).
        // Conservatively set MAY_RAISE_FP_EXC — the dialect is dominated by
        // transcendental functions (sqrt, sin, exp, …) that can raise IEEE 754
        // exceptions for out-of-domain inputs.  Integer ops (ctpop, ctlz, …)
        // are over-approximated, which is safe.
        OpFlags::PURE | OpFlags::MAY_RAISE_FP_EXC
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op, func)
    }
}
