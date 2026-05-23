use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ShapeDialect;

impl IrDialect for ShapeDialect {
    fn name(&self) -> &'static str {
        "shape"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("shape.")]
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            "shape.assuming.yield" => OpFlags::IS_TERMINATOR,
            "shape.shape_of"
            | "shape.get_extent"
            | "shape.const_shape"
            | "shape.const_size"
            | "shape.num_elements"
            | "shape.from_extents"
            | "shape.from_extent_tensor"
            | "shape.to_extent_tensor"
            | "shape.is_broadcastable"
            | "shape.index_to_size"
            | "shape.size_to_index" => OpFlags::PURE,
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
