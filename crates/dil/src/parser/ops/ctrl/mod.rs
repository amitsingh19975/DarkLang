use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, func::IrFunction, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtrlOp {
    Ret,
    Br,
    CondBr,
    Switch,
    Unreachable,
    Trap,
}

impl CtrlOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "ctrl.ret" => Self::Ret,
            "ctrl.br" => Self::Br,
            "ctrl.cond_br" => Self::CondBr,
            "ctrl.switch" => Self::Switch,
            "ctrl.unreachable" => Self::Unreachable,
            "ctrl.trap" => Self::Trap,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ret => "ctrl.ret",
            Self::Br => "ctrl.br",
            Self::CondBr => "ctrl.cond_br",
            Self::Switch => "ctrl.switch",
            Self::Unreachable => "ctrl.unreachable",
            Self::Trap => "ctrl.trap",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CtrlDialect;

impl IrDialect for CtrlDialect {
    fn name(&self) -> &'static str {
        "ctrl"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ctrl.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            CtrlOp::Ret.as_str(),
            CtrlOp::Br.as_str(),
            CtrlOp::CondBr.as_str(),
            CtrlOp::Switch.as_str(),
            CtrlOp::Unreachable.as_str(),
            CtrlOp::Trap.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        CtrlOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match CtrlOp::parse(name) {
            Some(CtrlOp::Br | CtrlOp::CondBr | CtrlOp::Switch | CtrlOp::Ret) => {
                OpFlags::IS_TERMINATOR
            }
            Some(CtrlOp::Unreachable | CtrlOp::Trap) => {
                OpFlags::IS_TERMINATOR | OpFlags::NORETURN
            }
            None => OpFlags::empty(),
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

