use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtrlOp {
    Ret,
    Yield,
    Br,
    CondBr,
    Switch,
    Unreachable,
    Trap,
    /// `ctrl.assert %cond [, "msg"]` — trap if the condition is false; control
    /// falls through when it holds. (Moved here from the removed `cf` dialect.)
    Assert,
}

impl CtrlOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "ctrl.ret" => Self::Ret,
            "ctrl.yield" => Self::Yield,
            "ctrl.br" => Self::Br,
            "ctrl.cond_br" => Self::CondBr,
            "ctrl.switch" => Self::Switch,
            "ctrl.unreachable" => Self::Unreachable,
            "ctrl.trap" => Self::Trap,
            "ctrl.assert" => Self::Assert,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ret => "ctrl.ret",
            Self::Yield => "ctrl.yield",
            Self::Br => "ctrl.br",
            Self::CondBr => "ctrl.cond_br",
            Self::Switch => "ctrl.switch",
            Self::Unreachable => "ctrl.unreachable",
            Self::Trap => "ctrl.trap",
            Self::Assert => "ctrl.assert",
        }
    }
}

// == Dialect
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
            CtrlOp::Yield.as_str(),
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
            Some(CtrlOp::Br | CtrlOp::CondBr | CtrlOp::Switch) => {
                OpFlags::IS_TERMINATOR | OpFlags::IS_BRANCH
            }
            Some(CtrlOp::Ret) => OpFlags::IS_TERMINATOR | OpFlags::IS_RETURN,
            // Region-result terminator → enclosing op, not the caller.
            Some(CtrlOp::Yield) => OpFlags::IS_TERMINATOR | OpFlags::IS_YIELD,
            Some(CtrlOp::Unreachable | CtrlOp::Trap) => {
                OpFlags::IS_TERMINATOR | OpFlags::NORETURN | OpFlags::IS_TRAP
            }
            // Conditional trap: may trap, but control falls through when the
            // condition holds — IS_TRAP, NOT a terminator.
            Some(CtrlOp::Assert) => OpFlags::IS_TRAP,
            None => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    /// Comptime lowering: `ctrl.* → vm.*` terminators (1:1). `ctrl.yield` (a
    /// region-result terminator) is NOT mapped — the scf→cf structural lowering
    /// dissolves it into `cond_br` + block-arg passing, so it never becomes a vm op.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::parser::ops::vm::VmOp> {
        use crate::parser::ops::vm::VmOp;
        Some(match CtrlOp::parse(module.get_string(op.op_name))? {
            CtrlOp::Ret => VmOp::Ret,
            CtrlOp::Br => VmOp::Br,
            CtrlOp::CondBr => VmOp::CondBr,
            CtrlOp::Switch => VmOp::Switch,
            CtrlOp::Trap => VmOp::Trap,
            CtrlOp::Unreachable => VmOp::Unreachable,
            // Region-result yield — eliminated by scf→cf, not translated.
            CtrlOp::Yield => return None,
            // Conditional trap — lowered to cond_br + a trap block (structural),
            // not a single vm op.
            CtrlOp::Assert => return None,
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

