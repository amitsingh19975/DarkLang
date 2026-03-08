use dark_lang_adt::dual_mapped_vec::{CodePtr, VecError};

use super::regs::RegView;

// pub mod arm32;
pub mod arm64;
// pub mod risc32;
pub mod risc64;
// pub mod wasm32;
pub mod wasm64;
// pub mod x86;
pub mod x86_64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub(crate) u32);

/// Pending relocation inside an emitter's code buffer.
#[derive(Debug, Clone)]
pub(crate) struct Reloc {
    /// Byte offset of the field to patch.
    pub at: CodePtr,
    pub kind: RelocKind,
    pub target: RelocTarget,
}

#[derive(Debug, Clone, Copy)]
pub enum RelocKind {
    /// AArch64 B / BL: imm26 field, unit = 4 bytes, range ±128 MiB
    Rel26,
    /// AArch64 B.cond / CBZ / CBNZ: imm19 field, unit = 4 bytes, range ±1 MiB
    Rel19,
    /// TBZ / TBNZ: 14-bit instruction-offset, ±32 KiB.
    /// Field lives at bits [18:5] (shift = field::IMM14 = 5).
    Rel14,
    /// Absolute 64-bit address (e.g. LDR literal pool entry)
    Abs64,
}

#[derive(Debug, Clone)]
pub(crate) enum RelocTarget {
    Label(Label),
}

#[derive(Debug)]
pub enum AsmError {
    UnboundLabel(Label),
    BranchOutOfRange {
        kind: RelocKind,
        at: CodePtr,
        target: CodePtr,
        delta: i64,
    },
    Write(VecError),
    ConstantTooWide {
        dst: RegView,
        value: i128,
    },
    InvalidDst {
        dst: RegView,
        reason: &'static str,
    },
}

impl From<VecError> for AsmError {
    fn from(e: VecError) -> Self {
        AsmError::Write(e)
    }
}

/// Returned by `build()` — describes where the function was written.
pub struct EmittedFn {
    /// CodePtr to the first byte of the function (pass to `DualMappedVec::rx_at`).
    pub start: CodePtr,
    /// CodePtr one past the last byte.
    pub end: CodePtr,
}
