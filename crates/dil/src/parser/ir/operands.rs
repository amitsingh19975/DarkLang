use dark_lang_common::value_store::{IdentifierId, IntId, Radix, RealId, StringLiteralId};
use smallvec::SmallVec;

use super::{
    ids::{TypeId, ValueId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    /// `%x`: an SSA value. Never appears inside an asm body: values enter an `asm.block`
    /// only through its `ins(...)` bindings.
    Ssa(ValueId, TokenSpanIndex),

    /// name or namespace path: ["a"] or ["a", "b", "c"] <= "a::b::c"
    SymbolRef(SmallVec<[(IdentifierId, TokenSpanIndex); 1]>),

    /// A register inside an asm body, by its spelling: `x0`, `rax`, `v0.4s`, a virtual `$a`, a
    /// PTX `%r1`. The block's architecture table says what the spelling means; the verifier
    /// checks it. Physical registers are not SSA values, so this is not a `ValueId`.
    Reg(IdentifierId, TokenSpanIndex),

    /// `{v0.4s, v1.4s}` inside an asm body.
    RegList(SmallVec<[(IdentifierId, TokenSpanIndex); 4]>),

    /// `[x1, #8]!`, `[rbx + rcx*4 + 8] : i64`, `8(a1)` inside an asm body.
    Mem(Box<AsmMem>),

    /// `lsl #2`, `sxtw` inside an asm body (outside a memory operand).
    Shift {
        kind: IdentifierId,
        amount: Option<IntId>,
        span: TokenSpanIndex,
    },

    IntLiteral {
        id: IntId,
        ty: TypeId,

        /// Source spelling radix.
        radix: Radix,
        neg: bool,
        span: TokenSpanIndex,
    },
    RealLiteral {
        id: RealId,
        ty: TypeId,
        neg: bool,
        span: TokenSpanIndex,
    },
    BoolLiteral(bool, TokenSpanIndex),
    StringLiteral(StringLiteralId, TokenSpanIndex),

    /// A block reference operand: `^label` or `^label(%a0, %a1, ...)`.
    BlockRef {
        label: IdentifierId,
        /// Span for the label.
        span: TokenSpanIndex,
        args: Vec<Operand>,
    },

    /// A symbolic immediate: `eq`, `ne`, `ish`, `sy`, ...
    SymbolicImm(IdentifierId),
    // TODO: come back when we need custom dialect for operands
    // Dialect {
    //     name: StringLiteralId,
    //     dialect:
    // }
}

/// A memory operand of an asm instruction, in source order.
///
/// The structure is arch neutral: which term is the base, the index or the displacement is the
/// arch table's call (`[x1, x2, lsl 3]` and `[rbx + rcx*4 + 8]` both fit), and so is whether a
/// following `, #8` post-indexes (that is a separate operand, as written).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmMem {
    /// Access size from `: type`; invalid when a register operand already fixes it.
    pub ty: TypeId,
    pub terms: SmallVec<[AsmMemTerm; 3]>,
    /// `!` after the bracket: pre-indexed writeback.
    pub writeback: bool,
    pub span: TokenSpanIndex,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsmMemTerm {
    Reg {
        name: IdentifierId,
        neg: bool,
        span: TokenSpanIndex,
    },
    Imm {
        value: IntId,
        neg: bool,
        span: TokenSpanIndex,
    },
    /// `rcx*4`
    Scaled {
        reg: IdentifierId,
        scale: IntId,
        span: TokenSpanIndex,
    },
    /// `lsl 3`, `sxtw`
    Shift {
        kind: IdentifierId,
        amount: Option<IntId>,
        span: TokenSpanIndex,
    },
    /// A label or symbol used as a displacement: `[rip + counter]`.
    Symbol(IdentifierId, TokenSpanIndex),
}
