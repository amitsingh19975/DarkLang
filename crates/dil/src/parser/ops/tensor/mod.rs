use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorOp {
    Empty,
    Extract,
    Insert,
    FromElements,
    Reshape,
    ExpandShape,
    CollapseShape,
    Pad,
    ExtractSlice,
    InsertSlice,
    Rank,
    Dim,
    Splat,
    Concat,
    Gather,
    Scatter,
    Generate,
    Cast,
    Pack,
    Unpack,
    ParallelInsertSlice,
    Yield,
}

impl TensorOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "tensor.empty" => Self::Empty,
            "tensor.extract" => Self::Extract,
            "tensor.insert" => Self::Insert,
            "tensor.from_elements" => Self::FromElements,
            "tensor.reshape" => Self::Reshape,
            "tensor.expand_shape" => Self::ExpandShape,
            "tensor.collapse_shape" => Self::CollapseShape,
            "tensor.pad" => Self::Pad,
            "tensor.extract_slice" => Self::ExtractSlice,
            "tensor.insert_slice" => Self::InsertSlice,
            "tensor.rank" => Self::Rank,
            "tensor.dim" => Self::Dim,
            "tensor.splat" => Self::Splat,
            "tensor.concat" => Self::Concat,
            "tensor.gather" => Self::Gather,
            "tensor.scatter" => Self::Scatter,
            "tensor.generate" => Self::Generate,
            "tensor.cast" => Self::Cast,
            "tensor.pack" => Self::Pack,
            "tensor.unpack" => Self::Unpack,
            "tensor.parallel_insert_slice" => Self::ParallelInsertSlice,
            "tensor.yield" => Self::Yield,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "tensor.empty",
            Self::Extract => "tensor.extract",
            Self::Insert => "tensor.insert",
            Self::FromElements => "tensor.from_elements",
            Self::Reshape => "tensor.reshape",
            Self::ExpandShape => "tensor.expand_shape",
            Self::CollapseShape => "tensor.collapse_shape",
            Self::Pad => "tensor.pad",
            Self::ExtractSlice => "tensor.extract_slice",
            Self::InsertSlice => "tensor.insert_slice",
            Self::Rank => "tensor.rank",
            Self::Dim => "tensor.dim",
            Self::Splat => "tensor.splat",
            Self::Concat => "tensor.concat",
            Self::Gather => "tensor.gather",
            Self::Scatter => "tensor.scatter",
            Self::Generate => "tensor.generate",
            Self::Cast => "tensor.cast",
            Self::Pack => "tensor.pack",
            Self::Unpack => "tensor.unpack",
            Self::ParallelInsertSlice => "tensor.parallel_insert_slice",
            Self::Yield => "tensor.yield",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TensorDialect;

impl IrDialect for TensorDialect {
    fn name(&self) -> &'static str {
        "tensor"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("tensor.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            TensorOp::Empty.as_str(),
            TensorOp::Extract.as_str(),
            TensorOp::Insert.as_str(),
            TensorOp::FromElements.as_str(),
            TensorOp::Reshape.as_str(),
            TensorOp::ExpandShape.as_str(),
            TensorOp::CollapseShape.as_str(),
            TensorOp::Pad.as_str(),
            TensorOp::ExtractSlice.as_str(),
            TensorOp::InsertSlice.as_str(),
            TensorOp::Rank.as_str(),
            TensorOp::Dim.as_str(),
            TensorOp::Splat.as_str(),
            TensorOp::Concat.as_str(),
            TensorOp::Gather.as_str(),
            TensorOp::Scatter.as_str(),
            TensorOp::Generate.as_str(),
            TensorOp::Cast.as_str(),
            TensorOp::Pack.as_str(),
            TensorOp::Unpack.as_str(),
            TensorOp::ParallelInsertSlice.as_str(),
            TensorOp::Yield.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        TensorOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match TensorOp::parse(name) {
            Some(TensorOp::Yield) => OpFlags::IS_TERMINATOR,
            Some(
                TensorOp::Extract
                | TensorOp::Dim
                | TensorOp::Rank
                | TensorOp::Empty
                | TensorOp::FromElements
                | TensorOp::Cast
                | TensorOp::Splat,
            ) => OpFlags::PURE,
            // tensor.generate and tensor.pad have SSA CFG body regions.
            Some(TensorOp::Generate | TensorOp::Pad) => OpFlags::HAS_REGION,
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
