use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemrefOp {
    Alloc,
    Alloca,
    Load,
    Store,
    Dealloc,
    Cast,
    View,
    Subview,
    Copy,
    Dim,
    Rank,
    ReinterpretCast,
    Reshape,
    CollapseShape,
    ExpandShape,
    Transpose,
    AssumeAlignment,
    AtomicRmw,
    AtomicYield,
    Prefetch,
    DmaStart,
    DmaWait,
    GetGlobal,
    Global,
    AllocaScope,
    AllocaScopeReturn,
}

impl MemrefOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "memref.alloc" => Self::Alloc,
            "memref.alloca" => Self::Alloca,
            "memref.load" => Self::Load,
            "memref.store" => Self::Store,
            "memref.dealloc" => Self::Dealloc,
            "memref.cast" => Self::Cast,
            "memref.view" => Self::View,
            "memref.subview" => Self::Subview,
            "memref.copy" => Self::Copy,
            "memref.dim" => Self::Dim,
            "memref.rank" => Self::Rank,
            "memref.reinterpret_cast" => Self::ReinterpretCast,
            "memref.reshape" => Self::Reshape,
            "memref.collapse_shape" => Self::CollapseShape,
            "memref.expand_shape" => Self::ExpandShape,
            "memref.transpose" => Self::Transpose,
            "memref.assume_alignment" => Self::AssumeAlignment,
            "memref.atomic_rmw" => Self::AtomicRmw,
            "memref.atomic_yield" => Self::AtomicYield,
            "memref.prefetch" => Self::Prefetch,
            "memref.dma_start" => Self::DmaStart,
            "memref.dma_wait" => Self::DmaWait,
            "memref.get_global" => Self::GetGlobal,
            "memref.global" => Self::Global,
            "memref.alloca_scope" => Self::AllocaScope,
            "memref.alloca_scope.return" => Self::AllocaScopeReturn,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alloc => "memref.alloc",
            Self::Alloca => "memref.alloca",
            Self::Load => "memref.load",
            Self::Store => "memref.store",
            Self::Dealloc => "memref.dealloc",
            Self::Cast => "memref.cast",
            Self::View => "memref.view",
            Self::Subview => "memref.subview",
            Self::Copy => "memref.copy",
            Self::Dim => "memref.dim",
            Self::Rank => "memref.rank",
            Self::ReinterpretCast => "memref.reinterpret_cast",
            Self::Reshape => "memref.reshape",
            Self::CollapseShape => "memref.collapse_shape",
            Self::ExpandShape => "memref.expand_shape",
            Self::Transpose => "memref.transpose",
            Self::AssumeAlignment => "memref.assume_alignment",
            Self::AtomicRmw => "memref.atomic_rmw",
            Self::AtomicYield => "memref.atomic_yield",
            Self::Prefetch => "memref.prefetch",
            Self::DmaStart => "memref.dma_start",
            Self::DmaWait => "memref.dma_wait",
            Self::GetGlobal => "memref.get_global",
            Self::Global => "memref.global",
            Self::AllocaScope => "memref.alloca_scope",
            Self::AllocaScopeReturn => "memref.alloca_scope.return",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MemrefDialect;

impl IrDialect for MemrefDialect {
    fn name(&self) -> &'static str {
        "memref"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("memref.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            MemrefOp::Alloc.as_str(),
            MemrefOp::Alloca.as_str(),
            MemrefOp::Load.as_str(),
            MemrefOp::Store.as_str(),
            MemrefOp::Dealloc.as_str(),
            MemrefOp::Cast.as_str(),
            MemrefOp::View.as_str(),
            MemrefOp::Subview.as_str(),
            MemrefOp::Copy.as_str(),
            MemrefOp::Dim.as_str(),
            MemrefOp::Rank.as_str(),
            MemrefOp::ReinterpretCast.as_str(),
            MemrefOp::Reshape.as_str(),
            MemrefOp::CollapseShape.as_str(),
            MemrefOp::ExpandShape.as_str(),
            MemrefOp::Transpose.as_str(),
            MemrefOp::AssumeAlignment.as_str(),
            MemrefOp::AtomicRmw.as_str(),
            MemrefOp::AtomicYield.as_str(),
            MemrefOp::Prefetch.as_str(),
            MemrefOp::DmaStart.as_str(),
            MemrefOp::DmaWait.as_str(),
            MemrefOp::GetGlobal.as_str(),
            MemrefOp::Global.as_str(),
            MemrefOp::AllocaScope.as_str(),
            MemrefOp::AllocaScopeReturn.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        MemrefOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match MemrefOp::parse(name) {
            // ── Terminators ───────────────────────────────────────────────────
            Some(MemrefOp::AtomicYield) => OpFlags::IS_TERMINATOR,
            Some(MemrefOp::AllocaScopeReturn) => OpFlags::IS_TERMINATOR | OpFlags::IS_RETURN,

            // ── Memory reads ──────────────────────────────────────────────────
            Some(MemrefOp::Load) => OpFlags::MAY_LOAD,
            Some(MemrefOp::Prefetch) => OpFlags::MAY_LOAD,

            // ── Memory writes ─────────────────────────────────────────────────
            Some(MemrefOp::Store) => OpFlags::MAY_STORE,
            // Allocation ops mutate memory layout (stack / heap).
            Some(MemrefOp::Alloc | MemrefOp::Alloca) => OpFlags::MAY_STORE,
            Some(MemrefOp::Dealloc) => OpFlags::MAY_STORE,

            // ── Read + write ──────────────────────────────────────────────────
            Some(MemrefOp::AtomicRmw) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            Some(MemrefOp::Copy) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            Some(MemrefOp::DmaStart | MemrefOp::DmaWait) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,

            // ── Pure shape / metadata ops ─────────────────────────────────────
            // Dim and Rank query shape metadata — no data read.
            Some(MemrefOp::Dim | MemrefOp::Rank) => OpFlags::PURE,
            // View / cast ops produce a new view without touching data.
            Some(
                MemrefOp::Cast
                | MemrefOp::View
                | MemrefOp::Subview
                | MemrefOp::ReinterpretCast
                | MemrefOp::Reshape
                | MemrefOp::CollapseShape
                | MemrefOp::ExpandShape
                | MemrefOp::Transpose
                | MemrefOp::GetGlobal,
            ) => OpFlags::PURE,

            // ── Structural ────────────────────────────────────────────────────
            // memref.alloca_scope has an SSA CFG body region.
            Some(MemrefOp::AllocaScope) => OpFlags::HAS_REGION,

            // memref.global, memref.assume_alignment — module-level / hints.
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
