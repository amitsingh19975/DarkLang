use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};
use smallvec::SmallVec;

use super::ids::{TypeId, ValueId};
use super::loc::TokenSpanIndex;

#[derive(Debug, Clone)]
pub enum IrOperand {
    Ssa(ValueId),
    Global(IdentifierId),
    /// Physical register reference, e.g. `x0`, `w1`, `sp`.
    ///
    /// Used by arch-specific ops (`arm64.from_ir`, `arm64.to_ir`, `arm64.add`,
    /// …) to refer to machine registers.  Printed as a bare identifier (no `%`
    /// prefix) so the round-tripped source is valid assembly syntax.
    PhysReg(IdentifierId),
    /// Register list operand, e.g. `{v0.2d, v1.2d, v2.2d}`.
    ///
    /// Used by NEON/SVE load-store-multiple ops (`ld1`, `st1`, …).
    /// Each element is an interned register name (arrangement suffixes included).
    /// Inline capacity of 4 covers all AArch64 multi-register forms without heap.
    RegList(SmallVec<[IdentifierId; 4]>),
    /// Memory address operand: `[Rn]`, `[Rn, #imm]`, `[Rn, Rm]`, `[Rn, #imm]!`.
    ///
    /// Post-index form `[Rn], #imm` is represented as two separate operands:
    /// `MemAddr { base: Rn, .. }` followed by an `IntLit` immediate.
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
        /// Source span of each arg, parallel to `args` — for per-arg diagnostics
        /// (e.g. branch-arg type mismatch points at the offending value).
        arg_spans: Vec<TokenSpanIndex>,
    },
    /// A symbolic immediate: a bare identifier that encodes a named constant
    /// in AArch64 assembly, e.g. a condition code (`eq`, `ne`, …) or a barrier
    /// option (`ish`, `sy`, …).  Printed without prefix or brackets.
    SymImm(IdentifierId),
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
