use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemOp {
    Alloc,
    AllocGc,
    Free,
    Gep,
    Load,
    Store,
    Copy,
    Move,
    Realloc,
    ReallocSafe,
    Prefetch,
    Fence,
    AtomicLoad,
    AtomicStore,
    AtomicCas,
    AtomicRmw,
}

impl MemOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "mem.alloc" => Self::Alloc,
            "mem.alloc.gc" => Self::AllocGc,
            "mem.free" => Self::Free,
            "mem.gep" => Self::Gep,
            "mem.load" => Self::Load,
            "mem.store" => Self::Store,
            "mem.copy" => Self::Copy,
            "mem.move" => Self::Move,
            "mem.realloc" => Self::Realloc,
            "mem.realloc.safe" => Self::ReallocSafe,
            "mem.prefetch" => Self::Prefetch,
            "mem.fence" => Self::Fence,
            "mem.atomic.load" => Self::AtomicLoad,
            "mem.atomic.store" => Self::AtomicStore,
            "mem.atomic.cas" => Self::AtomicCas,
            "mem.atomic.rmw" => Self::AtomicRmw,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alloc => "mem.alloc",
            Self::AllocGc => "mem.alloc.gc",
            Self::Free => "mem.free",
            Self::Gep => "mem.gep",
            Self::Load => "mem.load",
            Self::Store => "mem.store",
            Self::Copy => "mem.copy",
            Self::Move => "mem.move",
            Self::Realloc => "mem.realloc",
            Self::ReallocSafe => "mem.realloc.safe",
            Self::Prefetch => "mem.prefetch",
            Self::Fence => "mem.fence",
            Self::AtomicLoad => "mem.atomic.load",
            Self::AtomicStore => "mem.atomic.store",
            Self::AtomicCas => "mem.atomic.cas",
            Self::AtomicRmw => "mem.atomic.rmw",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MemDialect;

impl IrDialect for MemDialect {
    fn name(&self) -> &'static str {
        "mem"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("mem.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            MemOp::Alloc.as_str(),
            MemOp::AllocGc.as_str(),
            MemOp::Free.as_str(),
            MemOp::Gep.as_str(),
            MemOp::Load.as_str(),
            MemOp::Store.as_str(),
            MemOp::Copy.as_str(),
            MemOp::Move.as_str(),
            MemOp::Realloc.as_str(),
            MemOp::ReallocSafe.as_str(),
            MemOp::Prefetch.as_str(),
            MemOp::Fence.as_str(),
            MemOp::AtomicLoad.as_str(),
            MemOp::AtomicStore.as_str(),
            MemOp::AtomicCas.as_str(),
            MemOp::AtomicRmw.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
        MemOp::parse(name).is_some()
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    /// Comptime lowering: `mem.* → vm.*`.
    ///   alloc/alloc.gc → vm.alloc (heap; comptime is no-GC)   free → vm.drop
    ///   load/store → vm.load/store   fence → vm.fence
    ///   copy/move → vm.memcpy/memmove   atomic.* → vm.atomic_*
    /// `mem.gep` (None): folded into the consuming `vm.array_load`/field by a later
    /// peephole, not a standalone vm op. `prefetch` (None): a perf hint, dropped at
    /// comptime. `realloc`/`realloc.safe` (None): no vm realloc yet — deferred.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp;
        Some(match MemOp::parse(module.get_string(op.op_name))? {
            MemOp::Alloc | MemOp::AllocGc => VmOp::Alloc,
            MemOp::Free => VmOp::Drop,
            MemOp::Load => VmOp::Load,
            MemOp::Store => VmOp::Store,
            MemOp::Copy => VmOp::MemCpy,
            MemOp::Move => VmOp::MemMove,
            MemOp::Fence => VmOp::Fence,
            MemOp::AtomicLoad => VmOp::AtomicLoad,
            MemOp::AtomicStore => VmOp::AtomicStore,
            MemOp::AtomicRmw => VmOp::AtomicRmw,
            MemOp::AtomicCas => VmOp::AtomicCas,
            // gep → folded into array_load/field; prefetch → dropped (hint);
            // realloc(.safe) → deferred (no vm realloc).
            MemOp::Gep | MemOp::Prefetch | MemOp::Realloc | MemOp::ReallocSafe => return None,
        })
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        // All mem ops use standard SSA operands + attrs + type sig.
        // The generic writer handles every variant correctly.
        let _ = MemOp::parse(Writer::string(module, op.op_name)); // parsed for future specialisation
        writer.write_generic_op(ctx, module, op)
    }
}
