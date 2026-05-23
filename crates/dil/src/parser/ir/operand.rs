use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};

use super::ids::{TypeId, ValueId};

#[derive(Debug, Clone)]
pub enum IrOperand {
    Ssa(ValueId),
    Global(IdentifierId),
    IntLit {
        id: IntId,
        ty: TypeId,
        /// True when the literal was written as `-N` (negative).
        neg: bool,
    },
    RealLit {
        id: RealId,
        ty: TypeId,
        /// True when the literal was written as `-N` (negative).
        neg: bool,
    },
    BoolLit(bool),
    StrLit(StringLiteralId),
    /// A block reference operand: `^label` or `^label(%arg0, %arg1, ...)`.
    ///
    /// Used by `ctrl.br`, `ctrl.cond_br`, `ctrl.switch` for branch targets, and
    /// by `ctrl.phi` for incoming-block entries (where `args` holds the one
    /// incoming value for that predecessor).
    BlockRef {
        label: IdentifierId,
        /// Jump args (`^label(%a, %b)`) or phi incoming value (`^label: %v`).
        args: Vec<IrOperand>,
    },
    Dialect {
        kind: StringLiteralId,
        dialect: &'static str,
        first_token: i32,
        last_token: i32,
        payload: u64,
        resolved: bool,
    },
}

impl IrOperand {
    pub fn resolve_dialect(&mut self, p: u64) {
        if let Self::Dialect {
            payload, resolved, ..
        } = self
        {
            *payload = p;
            *resolved = true;
        }
    }
}
