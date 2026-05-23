use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnOp {
    Alloca,
    Move,
    Copy,
    Borrow,
    BorrowMut,
    Reborrow,
    EndBorrow,
    Drop,
    Consume,
}

impl OwnOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "own.alloca" => Self::Alloca,
            "own.move" => Self::Move,
            "own.copy" => Self::Copy,
            "own.borrow" => Self::Borrow,
            "own.borrow.mut" => Self::BorrowMut,
            "own.reborrow" => Self::Reborrow,
            "own.end.borrow" => Self::EndBorrow,
            "own.drop" => Self::Drop,
            "own.consume" => Self::Consume,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alloca => "own.alloca",
            Self::Move => "own.move",
            Self::Copy => "own.copy",
            Self::Borrow => "own.borrow",
            Self::BorrowMut => "own.borrow.mut",
            Self::Reborrow => "own.reborrow",
            Self::EndBorrow => "own.end.borrow",
            Self::Drop => "own.drop",
            Self::Consume => "own.consume",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OwnDialect;

impl IrDialect for OwnDialect {
    fn name(&self) -> &'static str {
        "own"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("own.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            OwnOp::Alloca.as_str(),
            OwnOp::Move.as_str(),
            OwnOp::Copy.as_str(),
            OwnOp::Borrow.as_str(),
            OwnOp::BorrowMut.as_str(),
            OwnOp::Reborrow.as_str(),
            OwnOp::EndBorrow.as_str(),
            OwnOp::Drop.as_str(),
            OwnOp::Consume.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        OwnOp::parse(name).is_some()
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
        let _ = OwnOp::parse(Writer::string(module, op.op_name));
        writer.write_generic_op(ctx, module, op, func)
    }
}
