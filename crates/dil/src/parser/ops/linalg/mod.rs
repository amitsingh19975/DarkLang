use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinalgOp {
    Generic,
    Matmul,
    MatmulTransposeA,
    MatmulTransposeB,
    Matvec,
    Vecmat,
    Dot,
    Fill,
    Copy,
    Yield,
    BatchMatmul,
    BatchMatvec,
    BatchVecmat,
    BatchReduceMatmul,
    Conv1dNcwFcw,
    Conv1dNwcWcf,
    Conv2dNchwFchw,
    Conv2dNhwcFhwc,
    Conv2dNhwcHwcf,
    DepthwiseConv1dNwcWc,
    DepthwiseConv2dNhwcHwc,
    PoolingNchwMax,
    PoolingNhwcMax,
    PoolingNhwcMin,
    PoolingNhwcSum,
    ElemwiseUnary,
    ElemwiseBinary,
    Abs,
    Ceil,
    Floor,
    Negf,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Square,
    Tanh,
    Relu,
    Index,
    Map,
    Reduce,
    Transpose,
}

impl LinalgOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "linalg.generic" => Self::Generic,
            "linalg.matmul" => Self::Matmul,
            "linalg.matmul_transpose_a" => Self::MatmulTransposeA,
            "linalg.matmul_transpose_b" => Self::MatmulTransposeB,
            "linalg.matvec" => Self::Matvec,
            "linalg.vecmat" => Self::Vecmat,
            "linalg.dot" => Self::Dot,
            "linalg.fill" => Self::Fill,
            "linalg.copy" => Self::Copy,
            "linalg.yield" => Self::Yield,
            "linalg.batch_matmul" => Self::BatchMatmul,
            "linalg.batch_matvec" => Self::BatchMatvec,
            "linalg.batch_vecmat" => Self::BatchVecmat,
            "linalg.batch_reduce_matmul" => Self::BatchReduceMatmul,
            "linalg.conv_1d_ncw_fcw" => Self::Conv1dNcwFcw,
            "linalg.conv_1d_nwc_wcf" => Self::Conv1dNwcWcf,
            "linalg.conv_2d_nchw_fchw" => Self::Conv2dNchwFchw,
            "linalg.conv_2d_nhwc_fhwc" => Self::Conv2dNhwcFhwc,
            "linalg.conv_2d_nhwc_hwcf" => Self::Conv2dNhwcHwcf,
            "linalg.depthwise_conv_1d_nwc_wc" => Self::DepthwiseConv1dNwcWc,
            "linalg.depthwise_conv_2d_nhwc_hwc" => Self::DepthwiseConv2dNhwcHwc,
            "linalg.pooling_nchw_max" => Self::PoolingNchwMax,
            "linalg.pooling_nhwc_max" => Self::PoolingNhwcMax,
            "linalg.pooling_nhwc_min" => Self::PoolingNhwcMin,
            "linalg.pooling_nhwc_sum" => Self::PoolingNhwcSum,
            "linalg.elemwise_unary" => Self::ElemwiseUnary,
            "linalg.elemwise_binary" => Self::ElemwiseBinary,
            "linalg.abs" => Self::Abs,
            "linalg.ceil" => Self::Ceil,
            "linalg.floor" => Self::Floor,
            "linalg.negf" => Self::Negf,
            "linalg.exp" => Self::Exp,
            "linalg.log" => Self::Log,
            "linalg.sqrt" => Self::Sqrt,
            "linalg.rsqrt" => Self::Rsqrt,
            "linalg.square" => Self::Square,
            "linalg.tanh" => Self::Tanh,
            "linalg.relu" => Self::Relu,
            "linalg.index" => Self::Index,
            "linalg.map" => Self::Map,
            "linalg.reduce" => Self::Reduce,
            "linalg.transpose" => Self::Transpose,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "linalg.generic",
            Self::Matmul => "linalg.matmul",
            Self::MatmulTransposeA => "linalg.matmul_transpose_a",
            Self::MatmulTransposeB => "linalg.matmul_transpose_b",
            Self::Matvec => "linalg.matvec",
            Self::Vecmat => "linalg.vecmat",
            Self::Dot => "linalg.dot",
            Self::Fill => "linalg.fill",
            Self::Copy => "linalg.copy",
            Self::Yield => "linalg.yield",
            Self::BatchMatmul => "linalg.batch_matmul",
            Self::BatchMatvec => "linalg.batch_matvec",
            Self::BatchVecmat => "linalg.batch_vecmat",
            Self::BatchReduceMatmul => "linalg.batch_reduce_matmul",
            Self::Conv1dNcwFcw => "linalg.conv_1d_ncw_fcw",
            Self::Conv1dNwcWcf => "linalg.conv_1d_nwc_wcf",
            Self::Conv2dNchwFchw => "linalg.conv_2d_nchw_fchw",
            Self::Conv2dNhwcFhwc => "linalg.conv_2d_nhwc_fhwc",
            Self::Conv2dNhwcHwcf => "linalg.conv_2d_nhwc_hwcf",
            Self::DepthwiseConv1dNwcWc => "linalg.depthwise_conv_1d_nwc_wc",
            Self::DepthwiseConv2dNhwcHwc => "linalg.depthwise_conv_2d_nhwc_hwc",
            Self::PoolingNchwMax => "linalg.pooling_nchw_max",
            Self::PoolingNhwcMax => "linalg.pooling_nhwc_max",
            Self::PoolingNhwcMin => "linalg.pooling_nhwc_min",
            Self::PoolingNhwcSum => "linalg.pooling_nhwc_sum",
            Self::ElemwiseUnary => "linalg.elemwise_unary",
            Self::ElemwiseBinary => "linalg.elemwise_binary",
            Self::Abs => "linalg.abs",
            Self::Ceil => "linalg.ceil",
            Self::Floor => "linalg.floor",
            Self::Negf => "linalg.negf",
            Self::Exp => "linalg.exp",
            Self::Log => "linalg.log",
            Self::Sqrt => "linalg.sqrt",
            Self::Rsqrt => "linalg.rsqrt",
            Self::Square => "linalg.square",
            Self::Tanh => "linalg.tanh",
            Self::Relu => "linalg.relu",
            Self::Index => "linalg.index",
            Self::Map => "linalg.map",
            Self::Reduce => "linalg.reduce",
            Self::Transpose => "linalg.transpose",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LinalgDialect;

impl IrDialect for LinalgDialect {
    fn name(&self) -> &'static str {
        "linalg"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("linalg.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            LinalgOp::Generic.as_str(),
            LinalgOp::Matmul.as_str(),
            LinalgOp::MatmulTransposeA.as_str(),
            LinalgOp::MatmulTransposeB.as_str(),
            LinalgOp::Matvec.as_str(),
            LinalgOp::Vecmat.as_str(),
            LinalgOp::Dot.as_str(),
            LinalgOp::Fill.as_str(),
            LinalgOp::Copy.as_str(),
            LinalgOp::Yield.as_str(),
            LinalgOp::BatchMatmul.as_str(),
            LinalgOp::BatchMatvec.as_str(),
            LinalgOp::BatchVecmat.as_str(),
            LinalgOp::BatchReduceMatmul.as_str(),
            LinalgOp::Conv1dNcwFcw.as_str(),
            LinalgOp::Conv1dNwcWcf.as_str(),
            LinalgOp::Conv2dNchwFchw.as_str(),
            LinalgOp::Conv2dNhwcFhwc.as_str(),
            LinalgOp::Conv2dNhwcHwcf.as_str(),
            LinalgOp::DepthwiseConv1dNwcWc.as_str(),
            LinalgOp::DepthwiseConv2dNhwcHwc.as_str(),
            LinalgOp::PoolingNchwMax.as_str(),
            LinalgOp::PoolingNhwcMax.as_str(),
            LinalgOp::PoolingNhwcMin.as_str(),
            LinalgOp::PoolingNhwcSum.as_str(),
            LinalgOp::ElemwiseUnary.as_str(),
            LinalgOp::ElemwiseBinary.as_str(),
            LinalgOp::Abs.as_str(),
            LinalgOp::Ceil.as_str(),
            LinalgOp::Floor.as_str(),
            LinalgOp::Negf.as_str(),
            LinalgOp::Exp.as_str(),
            LinalgOp::Log.as_str(),
            LinalgOp::Sqrt.as_str(),
            LinalgOp::Rsqrt.as_str(),
            LinalgOp::Square.as_str(),
            LinalgOp::Tanh.as_str(),
            LinalgOp::Relu.as_str(),
            LinalgOp::Index.as_str(),
            LinalgOp::Map.as_str(),
            LinalgOp::Reduce.as_str(),
            LinalgOp::Transpose.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        LinalgOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match LinalgOp::parse(name) {
            Some(LinalgOp::Yield) => OpFlags::IS_TERMINATOR,
            Some(LinalgOp::Index) => OpFlags::PURE,
            // Structured ops with a computation body region (SsaCfg).
            Some(
                LinalgOp::Generic
                | LinalgOp::Map
                | LinalgOp::Reduce
                | LinalgOp::ElemwiseUnary
                | LinalgOp::ElemwiseBinary,
            ) => OpFlags::HAS_REGION,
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
