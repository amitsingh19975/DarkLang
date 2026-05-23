use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BufferizationDialect;

impl IrDialect for BufferizationDialect {
    fn name(&self) -> &'static str {
        "bufferization"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("bufferization.")]
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            "bufferization.to_tensor" | "bufferization.to_memref" => OpFlags::PURE,
            _ => OpFlags::empty(),
        }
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
