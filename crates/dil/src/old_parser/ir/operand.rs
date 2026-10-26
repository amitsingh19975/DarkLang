use dark_lang_common::value_store::{IdentifierId, IntId, Radix, RealId, StringLiteralId};
use smallvec::SmallVec;

use crate::parser::{dialect::DialectPayload, dialect_reg::DialectId};

use super::{
    ids::{TypeId, ValueId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    Ssa(ValueId),

    /// name or namespace path. ["a"] or ["a", "b", ..]
    Global(SmallVec<[IdentifierId; 1]>),

    /// Physical register reference, e.g. `x0`, `w1`, `sp`.
    PhysReg(IdentifierId),

    /// Register list operand, e.g. `{v0.2d, v1.2d, v2.2d}`.
    RegList(SmallVec<[IdentifierId; 4]>),

    MemAddr {
        /// Base register.
        base: IdentifierId,
        /// Immediate byte offset and sign flag, if any.
        imm_offset: Option<(IntId, bool)>,
        /// Register offset, if any (mutually exclusive with `imm_offset` and `ssa_offset`).
        reg_offset: Option<IdentifierId>,
        /// Shift/extend applied to `reg_offset`: `LSL #n`, `SXTW #n`, …
        ///
        /// `(kind_name, amount)` where `kind_name` is the interned lowercase
        /// shift keyword (e.g. `"lsl"`) and `amount` is the interned shift value.
        reg_shift: Option<(IdentifierId, IntId)>,
        /// SSA value used as address offset in IR form: `[x0 + %val]`.
        ///
        /// Mutually exclusive with `imm_offset` and `reg_offset`.
        ssa_offset: Option<ValueId>,
        /// Pre-index writeback — `[Rn, #x]!`.
        pre_index: bool,
    },

    IntLit {
        id: IntId,
        ty: TypeId,
        /// Source spelling radix. Preserved so dialects may distinguish an
        /// integer value from syntax with special meaning, such as MLIR-style
        /// hexadecimal float representation bits.
        radix: Radix,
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
    BlockRef {
        label: IdentifierId,
        /// Jump args (`^label(%a, %b)`) or phi incoming value (`^label: %v`).
        args: Vec<Operand>,
        /// Source span of each arg, parallel to `args` — for per-arg diagnostics
        /// (e.g. branch-arg type mismatch points at the offending value).
        arg_spans: Vec<TokenSpanIndex>,
    },
    TypeVal(TypeId),

    /// A symbolic immediate: a bare identifier that encodes a named constant
    /// in AArch64 assembly, e.g. a condition code (`eq`, `ne`, …) or a barrier
    /// option (`ish`, `sy`, …).  Printed without prefix or brackets.
    SymImm(IdentifierId),
    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        token: TokenSpanIndex,
        payload: DialectPayload,
        resolved: bool,
    },
}

impl Operand {
    pub fn resolve_dialect(&mut self, p: u64) {
        if let Self::Dialect {
            payload, resolved, ..
        } = self
        {
            *payload = DialectPayload::from_bits(p);
            *resolved = true;
        }
    }
}
