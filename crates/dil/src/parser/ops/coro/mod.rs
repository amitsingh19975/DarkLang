use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoroOp {
    Begin,
    End,
    Suspend,
    Resume,
    Transfer,
    Done,
    Promise,
    Current,
    Destroy,
    StackAlloc,
    StackFree,
    Yield,
    Await,
}

impl CoroOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "coro.begin" => Self::Begin,
            "coro.end" => Self::End,
            "coro.suspend" => Self::Suspend,
            "coro.resume" => Self::Resume,
            "coro.transfer" => Self::Transfer,
            "coro.done" => Self::Done,
            "coro.promise" => Self::Promise,
            "coro.current" => Self::Current,
            "coro.destroy" => Self::Destroy,
            "coro.stack.alloc" => Self::StackAlloc,
            "coro.stack.free" => Self::StackFree,
            "coro.yield" => Self::Yield,
            "coro.await" => Self::Await,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Begin => "coro.begin",
            Self::End => "coro.end",
            Self::Suspend => "coro.suspend",
            Self::Resume => "coro.resume",
            Self::Transfer => "coro.transfer",
            Self::Done => "coro.done",
            Self::Promise => "coro.promise",
            Self::Current => "coro.current",
            Self::Destroy => "coro.destroy",
            Self::StackAlloc => "coro.stack.alloc",
            Self::StackFree => "coro.stack.free",
            Self::Yield => "coro.yield",
            Self::Await => "coro.await",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CoroDialect;

impl IrDialect for CoroDialect {
    fn name(&self) -> &'static str {
        "coro"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("coro.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            CoroOp::Begin.as_str(),
            CoroOp::End.as_str(),
            CoroOp::Suspend.as_str(),
            CoroOp::Resume.as_str(),
            CoroOp::Transfer.as_str(),
            CoroOp::Done.as_str(),
            CoroOp::Promise.as_str(),
            CoroOp::Current.as_str(),
            CoroOp::Destroy.as_str(),
            CoroOp::StackAlloc.as_str(),
            CoroOp::StackFree.as_str(),
            CoroOp::Yield.as_str(),
            CoroOp::Await.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        CoroOp::parse(name).is_some() || name.starts_with("coro.")
    }

    fn flags(&self, name: &str) -> OpFlags {
        match CoroOp::parse(name) {
            Some(CoroOp::Suspend | CoroOp::End | CoroOp::Transfer) => OpFlags::IS_TERMINATOR,
            Some(CoroOp::Done | CoroOp::Promise | CoroOp::Current) => OpFlags::PURE,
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
        let _ = CoroOp::parse(Writer::string(module, op.op_name));
        writer.write_generic_op(ctx, module, op, func)
    }
}
