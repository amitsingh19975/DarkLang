use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuOp {
    Alloc,
    Barrier,
    BlockDim,
    BlockId,
    Dealloc,
    Func,
    GlobalId,
    GridDim,
    HostRegister,
    HostUnregister,
    Launch,
    LaunchFunc,
    Memcpy,
    Module,
    NumSubgroups,
    Return,
    SetDefaultDevice,
    Shuffle,
    SubgroupId,
    SubgroupSize,
    Terminator,
    ThreadId,
    Wait,
    WarpExecuteOnLane0,
    Yield,
    Printf,
    MemPrefetch,
    CreateBlasHandle,
    DestroyBlasHandle,
    SetCsrPointers,
}

impl GpuOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "gpu.alloc" => Self::Alloc,
            "gpu.barrier" => Self::Barrier,
            "gpu.block_dim" => Self::BlockDim,
            "gpu.block_id" => Self::BlockId,
            "gpu.dealloc" => Self::Dealloc,
            "gpu.func" => Self::Func,
            "gpu.global_id" => Self::GlobalId,
            "gpu.grid_dim" => Self::GridDim,
            "gpu.host_register" => Self::HostRegister,
            "gpu.host_unregister" => Self::HostUnregister,
            "gpu.launch" => Self::Launch,
            "gpu.launch_func" => Self::LaunchFunc,
            "gpu.memcpy" => Self::Memcpy,
            "gpu.module" => Self::Module,
            "gpu.num_subgroups" => Self::NumSubgroups,
            "gpu.return" => Self::Return,
            "gpu.set_default_device" => Self::SetDefaultDevice,
            "gpu.shuffle" => Self::Shuffle,
            "gpu.subgroup_id" => Self::SubgroupId,
            "gpu.subgroup_size" => Self::SubgroupSize,
            "gpu.terminator" => Self::Terminator,
            "gpu.thread_id" => Self::ThreadId,
            "gpu.wait" => Self::Wait,
            "gpu.warp_execute_on_lane_0" => Self::WarpExecuteOnLane0,
            "gpu.yield" => Self::Yield,
            "gpu.printf" => Self::Printf,
            "gpu.mem_prefetch" => Self::MemPrefetch,
            "gpu.create_blas_handle" => Self::CreateBlasHandle,
            "gpu.destroy_blas_handle" => Self::DestroyBlasHandle,
            "gpu.set_csr_pointers" => Self::SetCsrPointers,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alloc => "gpu.alloc",
            Self::Barrier => "gpu.barrier",
            Self::BlockDim => "gpu.block_dim",
            Self::BlockId => "gpu.block_id",
            Self::Dealloc => "gpu.dealloc",
            Self::Func => "gpu.func",
            Self::GlobalId => "gpu.global_id",
            Self::GridDim => "gpu.grid_dim",
            Self::HostRegister => "gpu.host_register",
            Self::HostUnregister => "gpu.host_unregister",
            Self::Launch => "gpu.launch",
            Self::LaunchFunc => "gpu.launch_func",
            Self::Memcpy => "gpu.memcpy",
            Self::Module => "gpu.module",
            Self::NumSubgroups => "gpu.num_subgroups",
            Self::Return => "gpu.return",
            Self::SetDefaultDevice => "gpu.set_default_device",
            Self::Shuffle => "gpu.shuffle",
            Self::SubgroupId => "gpu.subgroup_id",
            Self::SubgroupSize => "gpu.subgroup_size",
            Self::Terminator => "gpu.terminator",
            Self::ThreadId => "gpu.thread_id",
            Self::Wait => "gpu.wait",
            Self::WarpExecuteOnLane0 => "gpu.warp_execute_on_lane_0",
            Self::Yield => "gpu.yield",
            Self::Printf => "gpu.printf",
            Self::MemPrefetch => "gpu.mem_prefetch",
            Self::CreateBlasHandle => "gpu.create_blas_handle",
            Self::DestroyBlasHandle => "gpu.destroy_blas_handle",
            Self::SetCsrPointers => "gpu.set_csr_pointers",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GpuDialect;

impl IrDialect for GpuDialect {
    fn name(&self) -> &'static str {
        "gpu"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("gpu.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            GpuOp::Alloc.as_str(),
            GpuOp::Barrier.as_str(),
            GpuOp::BlockDim.as_str(),
            GpuOp::BlockId.as_str(),
            GpuOp::Dealloc.as_str(),
            GpuOp::Func.as_str(),
            GpuOp::GlobalId.as_str(),
            GpuOp::GridDim.as_str(),
            GpuOp::HostRegister.as_str(),
            GpuOp::HostUnregister.as_str(),
            GpuOp::Launch.as_str(),
            GpuOp::LaunchFunc.as_str(),
            GpuOp::Memcpy.as_str(),
            GpuOp::Module.as_str(),
            GpuOp::NumSubgroups.as_str(),
            GpuOp::Return.as_str(),
            GpuOp::SetDefaultDevice.as_str(),
            GpuOp::Shuffle.as_str(),
            GpuOp::SubgroupId.as_str(),
            GpuOp::SubgroupSize.as_str(),
            GpuOp::Terminator.as_str(),
            GpuOp::ThreadId.as_str(),
            GpuOp::Wait.as_str(),
            GpuOp::WarpExecuteOnLane0.as_str(),
            GpuOp::Yield.as_str(),
            GpuOp::Printf.as_str(),
            GpuOp::MemPrefetch.as_str(),
            GpuOp::CreateBlasHandle.as_str(),
            GpuOp::DestroyBlasHandle.as_str(),
            GpuOp::SetCsrPointers.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        GpuOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match GpuOp::parse(name) {
            // ── Terminators ───────────────────────────────────────────────────
            // gpu.return terminates a GPU kernel function — IS_RETURN, not NORETURN.
            Some(GpuOp::Return) => OpFlags::IS_TERMINATOR | OpFlags::IS_RETURN,
            Some(GpuOp::Terminator | GpuOp::Yield) => OpFlags::IS_TERMINATOR,

            // ── Calls / launches ──────────────────────────────────────────────
            // gpu.launch / gpu.launch_func dispatch a kernel — treated as calls
            // that may read/write any device memory.
            Some(GpuOp::Launch | GpuOp::LaunchFunc) => {
                OpFlags::HAS_REGION | OpFlags::IS_CALL | OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }

            // ── Memory ────────────────────────────────────────────────────────
            Some(GpuOp::Alloc) => OpFlags::MAY_STORE,
            Some(GpuOp::Dealloc) => OpFlags::MAY_STORE,
            Some(GpuOp::Memcpy) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            Some(GpuOp::MemPrefetch) => OpFlags::MAY_LOAD,
            Some(GpuOp::HostRegister | GpuOp::HostUnregister) => {
                OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }
            Some(GpuOp::SetCsrPointers) => OpFlags::MAY_STORE,
            // gpu.wait synchronises pending async ops — conservatively may_load.
            Some(GpuOp::Wait) => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            // Printf writes to output — MAY_STORE.
            Some(GpuOp::Printf) => OpFlags::MAY_STORE,
            Some(GpuOp::SetDefaultDevice | GpuOp::CreateBlasHandle | GpuOp::DestroyBlasHandle) => {
                OpFlags::MAY_STORE
            }

            // ── Pure query ops ────────────────────────────────────────────────
            Some(
                GpuOp::BlockId
                | GpuOp::ThreadId
                | GpuOp::BlockDim
                | GpuOp::GridDim
                | GpuOp::GlobalId
                | GpuOp::SubgroupId
                | GpuOp::SubgroupSize
                | GpuOp::NumSubgroups,
            ) => OpFlags::PURE,

            // ── Shuffle — pure warp-level exchange ────────────────────────────
            Some(GpuOp::Shuffle) => OpFlags::PURE,

            // ── Structural ────────────────────────────────────────────────────
            Some(GpuOp::Module) => OpFlags::HAS_GRAPH_REGION,
            Some(GpuOp::Func) => OpFlags::HAS_CALLABLE_REGION,
            Some(GpuOp::WarpExecuteOnLane0) => OpFlags::HAS_REGION,

            // gpu.barrier — synchronisation point; no memory classification here.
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
