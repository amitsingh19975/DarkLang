use dark_lang_common::value_store::{IdentifierId, IntId, Radix, RealId, StringLiteralId};
use smallvec::SmallVec;

use super::{
    ids::TypeId,
    loc::TokenSpanIndex,
};

/// An operand of an asm instruction. SSA values never appear here: they enter an `asm.block`
/// only through its `ins(...)` bindings, and ordinary ops keep plain `ValueId` operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsmOperand {
    /// A register by its spelling: `x0`, `rax`, `v0.4s`, a virtual `$a`, a PTX `%r1`. The
    /// block's architecture table says what the spelling means; the verifier checks it. Physical
    /// registers are not SSA values, so this is not a `ValueId`.
    Reg(IdentifierId, TokenSpanIndex),

    /// `{v0.4s, v1.4s}`
    RegList(SmallVec<[(IdentifierId, TokenSpanIndex); 4]>),

    /// `[x1, #8]!`, `[rbx + rcx*4 + 8] : i64`, `8(a1)`
    Mem(Box<AsmMem>),

    /// `lsl #2`, `sxtw` (outside a memory operand).
    Shift {
        kind: IdentifierId,
        amount: Option<IntId>,
        hash: bool,
        span: TokenSpanIndex,
    },

    /// An immediate integer.
    Imm {
        id: IntId,
        ty: TypeId,

        /// Source spelling radix.
        radix: Radix,
        neg: bool,
        /// Written with a leading `#` (`#8`), as AArch64 and ARM do.
        hash: bool,
        span: TokenSpanIndex,
    },
    /// An immediate float.
    Real {
        id: RealId,
        ty: TypeId,
        neg: bool,
        hash: bool,
        span: TokenSpanIndex,
    },
    /// A string, for directives (`.asciz "text"`).
    Str(StringLiteralId, TokenSpanIndex),

    /// name or namespace path: ["a"] or ["a", "b", "c"] <= "a::b::c"
    SymbolRef(SmallVec<[(IdentifierId, TokenSpanIndex); 1]>),

    /// A label reference: `1b`, `.Lloop`, `done`.
    Label(IdentifierId, TokenSpanIndex),

    /// A symbolic immediate: `eq`, `ne`, `ish`, `sy`, ...
    SymbolicImm(IdentifierId),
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
    /// Written `8(a1)` (displacement then base in parentheses, as RISC-V and MIPS do) instead
    /// of in brackets.
    pub disp_form: bool,
    pub span: TokenSpanIndex,
}

/// One term of a memory operand. `comma` says it was separated from the previous term by a
/// comma (`[x1, x2]`) rather than a sign (`[rbx + rcx]`), which only affects how it prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsmMemTerm {
    Reg {
        name: IdentifierId,
        neg: bool,
        comma: bool,
        span: TokenSpanIndex,
    },
    Imm {
        value: IntId,
        neg: bool,
        hash: bool,
        comma: bool,
        span: TokenSpanIndex,
    },
    /// `rcx*4`
    Scaled {
        reg: IdentifierId,
        scale: IntId,
        comma: bool,
        span: TokenSpanIndex,
    },
    /// `lsl 3`, `sxtw`: always after a comma.
    Shift {
        kind: IdentifierId,
        amount: Option<IntId>,
        hash: bool,
        span: TokenSpanIndex,
    },
    /// A label or symbol used as a displacement: `[rip + counter]`.
    Symbol {
        name: IdentifierId,
        comma: bool,
        span: TokenSpanIndex,
    },
}
