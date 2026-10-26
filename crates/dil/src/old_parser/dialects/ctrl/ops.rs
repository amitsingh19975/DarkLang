//! The `ctrl` op set — block terminators / control flow.

use crate::parser::op_flags::OpFlags;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CtrlOp {
    /// `ctrl.ret [%a, %b : (!T, !U)]` — return from a function.
    Ret,
    /// `ctrl.yield [%a, %b : (!T, !U)]` — hand values to the ENCLOSING op (region
    /// result: `scf.if` merge, loop iter-args), not to a caller.
    Yield,
    /// `ctrl.br ^bb(%a, %b)` — unconditional branch.
    Br,
    /// `ctrl.cond_br %cond, ^then(%a), ^else(%b)` — conditional branch.
    CondBr,
    /// `ctrl.switch %val, ^default, [ (0, ^a), (1, ^b) ]` — multi-way branch.
    Switch,
    /// `ctrl.unreachable` — control never reaches here.
    Unreachable,
    /// `ctrl.trap [ #{ … } ]` — abort execution.
    Trap,
    /// `ctrl.assert %cond [, "msg"]` — trap if the condition is false.
    Assert,
}

impl CtrlOp {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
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

    /// Terminators / branches — not `PURE` (they transfer control).
    pub fn flags(self) -> OpFlags {
        match self {
            Self::Ret => OpFlags::TERMINATOR | OpFlags::RETURN,
            Self::Yield => OpFlags::TERMINATOR | OpFlags::YIELD,
            Self::Br | Self::CondBr | Self::Switch => OpFlags::TERMINATOR | OpFlags::BRANCH,
            Self::Unreachable => OpFlags::TERMINATOR | OpFlags::NORETURN,
            Self::Trap => OpFlags::TERMINATOR | OpFlags::NORETURN | OpFlags::MAY_TRAP,
            Self::Assert => OpFlags::MAY_TRAP,
        }
    }
}

pub const VALID_OPS: &[&str] = &[
    "ctrl.ret",
    "ctrl.yield",
    "ctrl.br",
    "ctrl.cond_br",
    "ctrl.switch",
    "ctrl.unreachable",
    "ctrl.trap",
    "ctrl.assert",
];
