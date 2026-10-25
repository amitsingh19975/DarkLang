use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VectorOp {
    Load,
    Store,
    Broadcast,
    TransferRead,
    TransferWrite,
    Extract,
    Insert,
    Contract,
    ShapeCast,
    Splat,
    Print,
    CreateMask,
    ExtractElement,
    InsertElement,
    ExtractStridedSlice,
    InsertStridedSlice,
    FlatTranspose,
    Outerproduct,
    Reduction,
    MultiReduction,
    Transpose,
    TypeCast,
    Bitcast,
    Interleave,
    Deinterleave,
    FromElements,
    Gather,
    Scatter,
    Expandload,
    Compressstore,
    Vscale,
    Step,
    Yield,
    Mask,
    WarpExecuteOnLane0,
    ConstantMask,
    ScalableInsert,
    ScalableExtract,
}

impl VectorOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "vector.load" => Self::Load,
            "vector.store" => Self::Store,
            "vector.broadcast" => Self::Broadcast,
            "vector.transfer_read" => Self::TransferRead,
            "vector.transfer_write" => Self::TransferWrite,
            "vector.extract" => Self::Extract,
            "vector.insert" => Self::Insert,
            "vector.contract" => Self::Contract,
            "vector.shape_cast" => Self::ShapeCast,
            "vector.splat" => Self::Splat,
            "vector.print" => Self::Print,
            "vector.create_mask" => Self::CreateMask,
            "vector.extract_element" => Self::ExtractElement,
            "vector.insert_element" => Self::InsertElement,
            "vector.extract_strided_slice" => Self::ExtractStridedSlice,
            "vector.insert_strided_slice" => Self::InsertStridedSlice,
            "vector.flat_transpose" => Self::FlatTranspose,
            "vector.outerproduct" => Self::Outerproduct,
            "vector.reduction" => Self::Reduction,
            "vector.multi_reduction" => Self::MultiReduction,
            "vector.transpose" => Self::Transpose,
            "vector.type_cast" => Self::TypeCast,
            "vector.bitcast" => Self::Bitcast,
            "vector.interleave" => Self::Interleave,
            "vector.deinterleave" => Self::Deinterleave,
            "vector.from_elements" => Self::FromElements,
            "vector.gather" => Self::Gather,
            "vector.scatter" => Self::Scatter,
            "vector.expandload" => Self::Expandload,
            "vector.compressstore" => Self::Compressstore,
            "vector.vscale" => Self::Vscale,
            "vector.step" => Self::Step,
            "vector.yield" => Self::Yield,
            "vector.mask" => Self::Mask,
            "vector.warp_execute_on_lane_0" => Self::WarpExecuteOnLane0,
            "vector.constant_mask" => Self::ConstantMask,
            "vector.scalable.insert" => Self::ScalableInsert,
            "vector.scalable.extract" => Self::ScalableExtract,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Load => "vector.load",
            Self::Store => "vector.store",
            Self::Broadcast => "vector.broadcast",
            Self::TransferRead => "vector.transfer_read",
            Self::TransferWrite => "vector.transfer_write",
            Self::Extract => "vector.extract",
            Self::Insert => "vector.insert",
            Self::Contract => "vector.contract",
            Self::ShapeCast => "vector.shape_cast",
            Self::Splat => "vector.splat",
            Self::Print => "vector.print",
            Self::CreateMask => "vector.create_mask",
            Self::ExtractElement => "vector.extract_element",
            Self::InsertElement => "vector.insert_element",
            Self::ExtractStridedSlice => "vector.extract_strided_slice",
            Self::InsertStridedSlice => "vector.insert_strided_slice",
            Self::FlatTranspose => "vector.flat_transpose",
            Self::Outerproduct => "vector.outerproduct",
            Self::Reduction => "vector.reduction",
            Self::MultiReduction => "vector.multi_reduction",
            Self::Transpose => "vector.transpose",
            Self::TypeCast => "vector.type_cast",
            Self::Bitcast => "vector.bitcast",
            Self::Interleave => "vector.interleave",
            Self::Deinterleave => "vector.deinterleave",
            Self::FromElements => "vector.from_elements",
            Self::Gather => "vector.gather",
            Self::Scatter => "vector.scatter",
            Self::Expandload => "vector.expandload",
            Self::Compressstore => "vector.compressstore",
            Self::Vscale => "vector.vscale",
            Self::Step => "vector.step",
            Self::Yield => "vector.yield",
            Self::Mask => "vector.mask",
            Self::WarpExecuteOnLane0 => "vector.warp_execute_on_lane_0",
            Self::ConstantMask => "vector.constant_mask",
            Self::ScalableInsert => "vector.scalable.insert",
            Self::ScalableExtract => "vector.scalable.extract",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VectorDialect;

impl IrDialect for VectorDialect {
    fn name(&self) -> &'static str {
        "vector"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("vector.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            VectorOp::Load.as_str(),
            VectorOp::Store.as_str(),
            VectorOp::Broadcast.as_str(),
            VectorOp::TransferRead.as_str(),
            VectorOp::TransferWrite.as_str(),
            VectorOp::Extract.as_str(),
            VectorOp::Insert.as_str(),
            VectorOp::Contract.as_str(),
            VectorOp::ShapeCast.as_str(),
            VectorOp::Splat.as_str(),
            VectorOp::Print.as_str(),
            VectorOp::CreateMask.as_str(),
            VectorOp::ExtractElement.as_str(),
            VectorOp::InsertElement.as_str(),
            VectorOp::ExtractStridedSlice.as_str(),
            VectorOp::InsertStridedSlice.as_str(),
            VectorOp::FlatTranspose.as_str(),
            VectorOp::Outerproduct.as_str(),
            VectorOp::Reduction.as_str(),
            VectorOp::MultiReduction.as_str(),
            VectorOp::Transpose.as_str(),
            VectorOp::TypeCast.as_str(),
            VectorOp::Bitcast.as_str(),
            VectorOp::Interleave.as_str(),
            VectorOp::Deinterleave.as_str(),
            VectorOp::FromElements.as_str(),
            VectorOp::Gather.as_str(),
            VectorOp::Scatter.as_str(),
            VectorOp::Expandload.as_str(),
            VectorOp::Compressstore.as_str(),
            VectorOp::Vscale.as_str(),
            VectorOp::Step.as_str(),
            VectorOp::Yield.as_str(),
            VectorOp::Mask.as_str(),
            VectorOp::WarpExecuteOnLane0.as_str(),
            VectorOp::ConstantMask.as_str(),
            VectorOp::ScalableInsert.as_str(),
            VectorOp::ScalableExtract.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
        VectorOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match VectorOp::parse(name) {
            Some(VectorOp::Yield) => OpFlags::IS_TERMINATOR,
            Some(
                VectorOp::Broadcast
                | VectorOp::Extract
                | VectorOp::Insert
                | VectorOp::ShapeCast
                | VectorOp::Splat
                | VectorOp::ExtractElement
                | VectorOp::InsertElement
                | VectorOp::ExtractStridedSlice
                | VectorOp::InsertStridedSlice
                | VectorOp::FlatTranspose
                | VectorOp::Transpose
                | VectorOp::TypeCast
                | VectorOp::Bitcast
                | VectorOp::Vscale
                | VectorOp::Step
                | VectorOp::FromElements
                | VectorOp::ConstantMask
                | VectorOp::Interleave
                | VectorOp::Deinterleave,
            ) => OpFlags::PURE,
            // vector.warp_execute_on_lane_0 has an SSA CFG warp body region.
            Some(VectorOp::WarpExecuteOnLane0) => OpFlags::HAS_REGION,
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    /// Comptime lowering: only the DIRECT vector primitives → vm. The rest of the
    /// MLIR vector dialect (contract/reductions/transfer/gather/scatter/strided/
    /// masks/shape ops) is structural — legalized to simpler vector+scalar ops,
    /// not a 1:1 swap → `None`. Vector *arithmetic* is `arith.*` on vector TYPES,
    /// lowered by arith's `to_vm` (operand-type dispatch), not here.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp;
        Some(match VectorOp::parse(module.get_string(op.op_name))? {
            VectorOp::Splat | VectorOp::Broadcast => VmOp::Splat,
            VectorOp::Load => VmOp::VLoad,
            VectorOp::Store => VmOp::VStore,
            VectorOp::ExtractElement => VmOp::Extract,
            VectorOp::InsertElement => VmOp::Insert,
            _ => return None,
        })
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
