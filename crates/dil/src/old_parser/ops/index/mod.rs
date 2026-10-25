use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexDialect;

impl IrDialect for IndexDialect {
    fn name(&self) -> &'static str {
        "index"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("index.")]
    }

    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }
}
