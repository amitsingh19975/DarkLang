use crate::old_parser::{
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

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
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

    /// Comptime lowering: only the terminal control ops (`ret`/`trap`/
    /// `unreachable`) lower early to `vm.*` — they carry no block args.
    ///
    /// The BRANCHES (`br`/`cond_br`/`switch`) are kept as `ctrl.*` through the
    /// backend: they carry block args, which the **out-of-SSA + register-alloc**
    /// passes eliminate into register copies on the edges. Only afterwards does a
    /// late pass convert `ctrl.br → vm.br` with a SIMPLE target (label/PC, no
    /// args) — so `vm.br` is born flat, never holding block args it would just
    /// strip. `ctrl.yield`/`assert` are structural (→ `None`) as before.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp;
        Some(match CtrlOp::parse(module.get_string(op.op_name))? {
            CtrlOp::Ret => VmOp::Ret,
            CtrlOp::Trap => VmOp::Trap,
            CtrlOp::Unreachable => VmOp::Unreachable,
            // Branches keep block args → stay `ctrl.*` until out-of-SSA + regalloc;
            // a late pass then emits arg-less `vm.br`/`cond_br`/`switch`.
            CtrlOp::Br | CtrlOp::CondBr | CtrlOp::Switch => return None,
            // Region-result yield / conditional trap — structural.
            CtrlOp::Yield | CtrlOp::Assert => return None,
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
