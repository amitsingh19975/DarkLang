use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{CallInterface, IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsyncOp {
    Execute,
    Await,
    Return,
    Yield,
    Func,
    Call,
    AddToGroup,
    CreateGroup,
    RuntimeAddRef,
    RuntimeDropRef,
    RuntimeIsError,
    RuntimeSetError,
    RuntimeAwait,
    RuntimeAwaitAndResume,
    RuntimeResume,
    RuntimeNumWorkerThreads,
}

impl AsyncOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "async.execute" => Self::Execute,
            "async.await" => Self::Await,
            "async.return" => Self::Return,
            "async.yield" => Self::Yield,
            "async.func" => Self::Func,
            "async.call" => Self::Call,
            "async.add_to_group" => Self::AddToGroup,
            "async.create_group" => Self::CreateGroup,
            "async.runtime.add_ref" => Self::RuntimeAddRef,
            "async.runtime.drop_ref" => Self::RuntimeDropRef,
            "async.runtime.is_error" => Self::RuntimeIsError,
            "async.runtime.set_error" => Self::RuntimeSetError,
            "async.runtime.await" => Self::RuntimeAwait,
            "async.runtime.await_and_resume" => Self::RuntimeAwaitAndResume,
            "async.runtime.resume" => Self::RuntimeResume,
            "async.runtime.num_worker_threads" => Self::RuntimeNumWorkerThreads,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Execute => "async.execute",
            Self::Await => "async.await",
            Self::Return => "async.return",
            Self::Yield => "async.yield",
            Self::Func => "async.func",
            Self::Call => "async.call",
            Self::AddToGroup => "async.add_to_group",
            Self::CreateGroup => "async.create_group",
            Self::RuntimeAddRef => "async.runtime.add_ref",
            Self::RuntimeDropRef => "async.runtime.drop_ref",
            Self::RuntimeIsError => "async.runtime.is_error",
            Self::RuntimeSetError => "async.runtime.set_error",
            Self::RuntimeAwait => "async.runtime.await",
            Self::RuntimeAwaitAndResume => "async.runtime.await_and_resume",
            Self::RuntimeResume => "async.runtime.resume",
            Self::RuntimeNumWorkerThreads => "async.runtime.num_worker_threads",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AsyncDialect;

impl IrDialect for AsyncDialect {
    fn name(&self) -> &'static str {
        "async"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("async.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            AsyncOp::Execute.as_str(),
            AsyncOp::Await.as_str(),
            AsyncOp::Return.as_str(),
            AsyncOp::Yield.as_str(),
            AsyncOp::Func.as_str(),
            AsyncOp::Call.as_str(),
            AsyncOp::AddToGroup.as_str(),
            AsyncOp::CreateGroup.as_str(),
            AsyncOp::RuntimeAddRef.as_str(),
            AsyncOp::RuntimeDropRef.as_str(),
            AsyncOp::RuntimeIsError.as_str(),
            AsyncOp::RuntimeSetError.as_str(),
            AsyncOp::RuntimeAwait.as_str(),
            AsyncOp::RuntimeAwaitAndResume.as_str(),
            AsyncOp::RuntimeResume.as_str(),
            AsyncOp::RuntimeNumWorkerThreads.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
        AsyncOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match AsyncOp::parse(name) {
            Some(AsyncOp::Return | AsyncOp::Yield) => OpFlags::IS_TERMINATOR,
            // async.execute body is an SSA CFG region.
            Some(AsyncOp::Execute) => OpFlags::HAS_REGION,
            // async.func is a callable region (has params + body).
            Some(AsyncOp::Func) => OpFlags::HAS_CALLABLE_REGION,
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
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }

    fn call_info(&self, module: &IrModule, op: &Op) -> Option<CallInterface> {
        match AsyncOp::parse(module.get_string(op.op_name))? {
            AsyncOp::Call => CallInterface::from_generic(op),
            _ => None,
        }
    }
}
