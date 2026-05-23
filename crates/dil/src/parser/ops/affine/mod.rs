use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AffineOp {
    For,
    If,
    Parallel,
    Yield,
    Store,
    Load,
    Apply,
    Min,
    Max,
    Prefetch,
    DmaStart,
    DmaWait,
    VectorLoad,
    VectorStore,
    DelinearizeIndex,
    LinearizeIndex,
}

impl AffineOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "affine.for" => Self::For,
            "affine.if" => Self::If,
            "affine.parallel" => Self::Parallel,
            "affine.yield" => Self::Yield,
            "affine.store" => Self::Store,
            "affine.load" => Self::Load,
            "affine.apply" => Self::Apply,
            "affine.min" => Self::Min,
            "affine.max" => Self::Max,
            "affine.prefetch" => Self::Prefetch,
            "affine.dma_start" => Self::DmaStart,
            "affine.dma_wait" => Self::DmaWait,
            "affine.vector_load" => Self::VectorLoad,
            "affine.vector_store" => Self::VectorStore,
            "affine.delinearize_index" => Self::DelinearizeIndex,
            "affine.linearize_index" => Self::LinearizeIndex,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::For => "affine.for",
            Self::If => "affine.if",
            Self::Parallel => "affine.parallel",
            Self::Yield => "affine.yield",
            Self::Store => "affine.store",
            Self::Load => "affine.load",
            Self::Apply => "affine.apply",
            Self::Min => "affine.min",
            Self::Max => "affine.max",
            Self::Prefetch => "affine.prefetch",
            Self::DmaStart => "affine.dma_start",
            Self::DmaWait => "affine.dma_wait",
            Self::VectorLoad => "affine.vector_load",
            Self::VectorStore => "affine.vector_store",
            Self::DelinearizeIndex => "affine.delinearize_index",
            Self::LinearizeIndex => "affine.linearize_index",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AffineDialect;

impl IrDialect for AffineDialect {
    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            AffineOp::For.as_str(),
            AffineOp::If.as_str(),
            AffineOp::Parallel.as_str(),
            AffineOp::Yield.as_str(),
            AffineOp::Store.as_str(),
            AffineOp::Load.as_str(),
            AffineOp::Apply.as_str(),
            AffineOp::Min.as_str(),
            AffineOp::Max.as_str(),
            AffineOp::Prefetch.as_str(),
            AffineOp::DmaStart.as_str(),
            AffineOp::DmaWait.as_str(),
            AffineOp::VectorLoad.as_str(),
            AffineOp::VectorStore.as_str(),
            AffineOp::DelinearizeIndex.as_str(),
            AffineOp::LinearizeIndex.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, ctx: crate::parser::op::ParseContext) -> bool {
        use crate::parser::op::ParseContext;
        match ctx {
            ParseContext::AttrAlias => name == "affine.map",
            _ => AffineOp::parse(name).is_some(),
        }
    }

    fn flags(&self, name: &str) -> OpFlags {
        match AffineOp::parse(name) {
            Some(AffineOp::For | AffineOp::If | AffineOp::Parallel) => OpFlags::HAS_REGION,
            Some(
                AffineOp::Load
                | AffineOp::Apply
                | AffineOp::Min
                | AffineOp::Max
                | AffineOp::DelinearizeIndex
                | AffineOp::LinearizeIndex,
            ) => OpFlags::PURE,
            Some(AffineOp::Yield) => OpFlags::IS_TERMINATOR,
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
        // Affine map expressions (loop bounds, index maps) are stored as
        // unresolved `IrOperand::Dialect` until an AffineDialectConverter is
        // implemented. SSA operands and type sigs are emitted correctly.
        let _ = AffineOp::parse(Writer::string(module, op.op_name));
        writer.write_generic_op(ctx, module, op, func)
    }
}
