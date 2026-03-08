use crate::cpu::regs::{RegClass, RegView};

// GPRs r0-r12 (general purpose)
pub const R0: RegView = RegView::new(RegClass::GPR, 0, 32);
pub const R1: RegView = RegView::new(RegClass::GPR, 1, 32);
pub const R2: RegView = RegView::new(RegClass::GPR, 2, 32);
pub const R3: RegView = RegView::new(RegClass::GPR, 3, 32);
pub const R4: RegView = RegView::new(RegClass::GPR, 4, 32);
pub const R5: RegView = RegView::new(RegClass::GPR, 5, 32);
pub const R6: RegView = RegView::new(RegClass::GPR, 6, 32);
pub const R7: RegView = RegView::new(RegClass::GPR, 7, 32);
pub const R8: RegView = RegView::new(RegClass::GPR, 8, 32);
pub const R9: RegView = RegView::new(RegClass::GPR, 9, 32);
pub const R10: RegView = RegView::new(RegClass::GPR, 10, 32);
pub const R11: RegView = RegView::new(RegClass::GPR, 11, 32); // FP
pub const R12: RegView = RegView::new(RegClass::GPR, 12, 32); // IP (scratch)

// Special registers
pub const SP: RegView = RegView::new(RegClass::Special, 13, 32); // r13
pub const LR: RegView = RegView::new(RegClass::Special, 14, 32); // r14
pub const PC: RegView = RegView::new(RegClass::Special, 15, 32); // r15
pub const CPSR: RegView = RegView::new(RegClass::Special, 16, 32); // integer flags
pub const FPSCR: RegView = RegView::new(RegClass::Special, 17, 32); // float status+control

// Aliases
pub const FP: RegView = RegView::new(RegClass::GPR, 11, 32); // alias for R11
pub const IP: RegView = RegView::new(RegClass::GPR, 12, 32); // alias for R12

// S registers - 32-bit scalar VFP (s0-s31)
// s(2n) is the low  half of d(n)
// s(2n+1) is the high half of d(n) — requires bit_offset=32
pub const S0: RegView = RegView::new_with_offset(RegClass::Float, 0, 32, 0);
pub const S1: RegView = RegView::new_with_offset(RegClass::Float, 0, 32, 32);
pub const S2: RegView = RegView::new_with_offset(RegClass::Float, 1, 32, 0);
pub const S3: RegView = RegView::new_with_offset(RegClass::Float, 1, 32, 32);
pub const S4: RegView = RegView::new_with_offset(RegClass::Float, 2, 32, 0);
pub const S5: RegView = RegView::new_with_offset(RegClass::Float, 2, 32, 32);
pub const S6: RegView = RegView::new_with_offset(RegClass::Float, 3, 32, 0);
pub const S7: RegView = RegView::new_with_offset(RegClass::Float, 3, 32, 32);
pub const S8: RegView = RegView::new_with_offset(RegClass::Float, 4, 32, 0);
pub const S9: RegView = RegView::new_with_offset(RegClass::Float, 4, 32, 32);
pub const S10: RegView = RegView::new_with_offset(RegClass::Float, 5, 32, 0);
pub const S11: RegView = RegView::new_with_offset(RegClass::Float, 5, 32, 32);
pub const S12: RegView = RegView::new_with_offset(RegClass::Float, 6, 32, 0);
pub const S13: RegView = RegView::new_with_offset(RegClass::Float, 6, 32, 32);
pub const S14: RegView = RegView::new_with_offset(RegClass::Float, 7, 32, 0);
pub const S15: RegView = RegView::new_with_offset(RegClass::Float, 7, 32, 32);
pub const S16: RegView = RegView::new_with_offset(RegClass::Float, 8, 32, 0);
pub const S17: RegView = RegView::new_with_offset(RegClass::Float, 8, 32, 32);
pub const S18: RegView = RegView::new_with_offset(RegClass::Float, 9, 32, 0);
pub const S19: RegView = RegView::new_with_offset(RegClass::Float, 9, 32, 32);
pub const S20: RegView = RegView::new_with_offset(RegClass::Float, 10, 32, 0);
pub const S21: RegView = RegView::new_with_offset(RegClass::Float, 10, 32, 32);
pub const S22: RegView = RegView::new_with_offset(RegClass::Float, 11, 32, 0);
pub const S23: RegView = RegView::new_with_offset(RegClass::Float, 11, 32, 32);
pub const S24: RegView = RegView::new_with_offset(RegClass::Float, 12, 32, 0);
pub const S25: RegView = RegView::new_with_offset(RegClass::Float, 12, 32, 32);
pub const S26: RegView = RegView::new_with_offset(RegClass::Float, 13, 32, 0);
pub const S27: RegView = RegView::new_with_offset(RegClass::Float, 13, 32, 32);
pub const S28: RegView = RegView::new_with_offset(RegClass::Float, 14, 32, 0);
pub const S29: RegView = RegView::new_with_offset(RegClass::Float, 14, 32, 32);
pub const S30: RegView = RegView::new_with_offset(RegClass::Float, 15, 32, 0);
pub const S31: RegView = RegView::new_with_offset(RegClass::Float, 15, 32, 32);

// D registers - 64-bit VFP/NEON (d0-d31)
// d0-d15 overlap with s0-s31; d16-d31 are NEON-only (no s-register alias)
pub const D0: RegView = RegView::new(RegClass::Float, 0, 64);
pub const D1: RegView = RegView::new(RegClass::Float, 1, 64);
pub const D2: RegView = RegView::new(RegClass::Float, 2, 64);
pub const D3: RegView = RegView::new(RegClass::Float, 3, 64);
pub const D4: RegView = RegView::new(RegClass::Float, 4, 64);
pub const D5: RegView = RegView::new(RegClass::Float, 5, 64);
pub const D6: RegView = RegView::new(RegClass::Float, 6, 64);
pub const D7: RegView = RegView::new(RegClass::Float, 7, 64);
pub const D8: RegView = RegView::new(RegClass::Float, 8, 64);
pub const D9: RegView = RegView::new(RegClass::Float, 9, 64);
pub const D10: RegView = RegView::new(RegClass::Float, 10, 64);
pub const D11: RegView = RegView::new(RegClass::Float, 11, 64);
pub const D12: RegView = RegView::new(RegClass::Float, 12, 64);
pub const D13: RegView = RegView::new(RegClass::Float, 13, 64);
pub const D14: RegView = RegView::new(RegClass::Float, 14, 64);
pub const D15: RegView = RegView::new(RegClass::Float, 15, 64);
// d16-d31: NEON only, no s-register aliases
pub const D16: RegView = RegView::new(RegClass::Float, 16, 64);
pub const D17: RegView = RegView::new(RegClass::Float, 17, 64);
pub const D18: RegView = RegView::new(RegClass::Float, 18, 64);
pub const D19: RegView = RegView::new(RegClass::Float, 19, 64);
pub const D20: RegView = RegView::new(RegClass::Float, 20, 64);
pub const D21: RegView = RegView::new(RegClass::Float, 21, 64);
pub const D22: RegView = RegView::new(RegClass::Float, 22, 64);
pub const D23: RegView = RegView::new(RegClass::Float, 23, 64);
pub const D24: RegView = RegView::new(RegClass::Float, 24, 64);
pub const D25: RegView = RegView::new(RegClass::Float, 25, 64);
pub const D26: RegView = RegView::new(RegClass::Float, 26, 64);
pub const D27: RegView = RegView::new(RegClass::Float, 27, 64);
pub const D28: RegView = RegView::new(RegClass::Float, 28, 64);
pub const D29: RegView = RegView::new(RegClass::Float, 29, 64);
pub const D30: RegView = RegView::new(RegClass::Float, 30, 64);
pub const D31: RegView = RegView::new(RegClass::Float, 31, 64);

// Q registers - 128-bit NEON (q0-q15)
// q(n) = d(2n) + d(2n+1), so q0 = d0:d1, q1 = d2:d3, etc.
pub const Q0: RegView = RegView::new(RegClass::Vector, 0, 128);
pub const Q1: RegView = RegView::new(RegClass::Vector, 1, 128);
pub const Q2: RegView = RegView::new(RegClass::Vector, 2, 128);
pub const Q3: RegView = RegView::new(RegClass::Vector, 3, 128);
pub const Q4: RegView = RegView::new(RegClass::Vector, 4, 128);
pub const Q5: RegView = RegView::new(RegClass::Vector, 5, 128);
pub const Q6: RegView = RegView::new(RegClass::Vector, 6, 128);
pub const Q7: RegView = RegView::new(RegClass::Vector, 7, 128);
pub const Q8: RegView = RegView::new(RegClass::Vector, 8, 128);
pub const Q9: RegView = RegView::new(RegClass::Vector, 9, 128);
pub const Q10: RegView = RegView::new(RegClass::Vector, 10, 128);
pub const Q11: RegView = RegView::new(RegClass::Vector, 11, 128);
pub const Q12: RegView = RegView::new(RegClass::Vector, 12, 128);
pub const Q13: RegView = RegView::new(RegClass::Vector, 13, 128);
pub const Q14: RegView = RegView::new(RegClass::Vector, 14, 128);
pub const Q15: RegView = RegView::new(RegClass::Vector, 15, 128);
