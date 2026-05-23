use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrDialect, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArithDialect;

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            // Integer arithmetic
            "arith.const",
            "arith.addi",
            "arith.subi",
            "arith.muli",
            "arith.divui",
            "arith.divsi",
            "arith.remui",
            "arith.remsi",
            "arith.ceildivsi",
            "arith.ceildivui",
            "arith.floordivsi",
            "arith.muli_extended",
            "arith.mulsi_extended",
            "arith.addui_extended",
            // Integer bitwise
            "arith.andi",
            "arith.ori",
            "arith.xori",
            "arith.shli",
            "arith.shrui",
            "arith.shrsi",
            // Integer comparisons
            "arith.cmpi",
            // Integer min/max
            "arith.maxsi",
            "arith.maxui",
            "arith.minsi",
            "arith.minui",
            // Floating-point arithmetic
            "arith.addf",
            "arith.subf",
            "arith.mulf",
            "arith.divf",
            "arith.remf",
            "arith.negf",
            "arith.maximumf",
            "arith.minimumf",
            "arith.maxnumf",
            "arith.minnumf",
            // Floating-point comparisons
            "arith.cmpf",
            // Casts
            "arith.extsi",
            "arith.extui",
            "arith.extf",
            "arith.truncf",
            "arith.trunci",
            "arith.sitofp",
            "arith.uitofp",
            "arith.fptosi",
            "arith.fptoui",
            "arith.bitcast",
            "arith.index_cast",
            "arith.index_castui",
            "arith.scaling_extf",
            "arith.scaling_truncf",
            // Misc
            "arith.select",
        ];
        OPS
    }

    fn matches(&self, op_name: &str, ctx: ParseContext) -> bool {
        match ctx {
            // Arith ops are executable — not structural module items.
            ParseContext::ModuleItem => false,
            // All other contexts: prefix match.
            _ => op_name.starts_with("arith."),
        }
    }

    fn flags(&self, _name: &str) -> crate::parser::op::OpFlags {
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn crate::parser::op::IrCstParser> {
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
