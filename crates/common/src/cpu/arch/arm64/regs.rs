use crate::cpu::regs::{RegClass, RegView};

// =============================================================================
// MARK: GPR — 64-bit (X) and 32-bit (W)
// =============================================================================

pub const X0: RegView = RegView::new(RegClass::GPR, 0, 64);
pub const X1: RegView = RegView::new(RegClass::GPR, 1, 64);
pub const X2: RegView = RegView::new(RegClass::GPR, 2, 64);
pub const X3: RegView = RegView::new(RegClass::GPR, 3, 64);
pub const X4: RegView = RegView::new(RegClass::GPR, 4, 64);
pub const X5: RegView = RegView::new(RegClass::GPR, 5, 64);
pub const X6: RegView = RegView::new(RegClass::GPR, 6, 64);
pub const X7: RegView = RegView::new(RegClass::GPR, 7, 64);
pub const X8: RegView = RegView::new(RegClass::GPR, 8, 64);
pub const X9: RegView = RegView::new(RegClass::GPR, 9, 64);
pub const X10: RegView = RegView::new(RegClass::GPR, 10, 64);
pub const X11: RegView = RegView::new(RegClass::GPR, 11, 64);
pub const X12: RegView = RegView::new(RegClass::GPR, 12, 64);
pub const X13: RegView = RegView::new(RegClass::GPR, 13, 64);
pub const X14: RegView = RegView::new(RegClass::GPR, 14, 64);
pub const X15: RegView = RegView::new(RegClass::GPR, 15, 64);
pub const X16: RegView = RegView::new(RegClass::GPR, 16, 64); // IP0 / scratch
pub const X17: RegView = RegView::new(RegClass::GPR, 17, 64); // IP1 / scratch
pub const X18: RegView = RegView::new(RegClass::GPR, 18, 64); // platform register
pub const X19: RegView = RegView::new(RegClass::GPR, 19, 64);
pub const X20: RegView = RegView::new(RegClass::GPR, 20, 64);
pub const X21: RegView = RegView::new(RegClass::GPR, 21, 64);
pub const X22: RegView = RegView::new(RegClass::GPR, 22, 64);
pub const X23: RegView = RegView::new(RegClass::GPR, 23, 64);
pub const X24: RegView = RegView::new(RegClass::GPR, 24, 64);
pub const X25: RegView = RegView::new(RegClass::GPR, 25, 64);
pub const X26: RegView = RegView::new(RegClass::GPR, 26, 64);
pub const X27: RegView = RegView::new(RegClass::GPR, 27, 64);
pub const X28: RegView = RegView::new(RegClass::GPR, 28, 64);
pub const X29: RegView = RegView::new(RegClass::GPR, 29, 64); // FP
pub const X30: RegView = RegView::new(RegClass::GPR, 30, 64); // LR

pub const W0: RegView = RegView::new(RegClass::GPR, 0, 32);
pub const W1: RegView = RegView::new(RegClass::GPR, 1, 32);
pub const W2: RegView = RegView::new(RegClass::GPR, 2, 32);
pub const W3: RegView = RegView::new(RegClass::GPR, 3, 32);
pub const W4: RegView = RegView::new(RegClass::GPR, 4, 32);
pub const W5: RegView = RegView::new(RegClass::GPR, 5, 32);
pub const W6: RegView = RegView::new(RegClass::GPR, 6, 32);
pub const W7: RegView = RegView::new(RegClass::GPR, 7, 32);
pub const W8: RegView = RegView::new(RegClass::GPR, 8, 32);
pub const W9: RegView = RegView::new(RegClass::GPR, 9, 32);
pub const W10: RegView = RegView::new(RegClass::GPR, 10, 32);
pub const W11: RegView = RegView::new(RegClass::GPR, 11, 32);
pub const W12: RegView = RegView::new(RegClass::GPR, 12, 32);
pub const W13: RegView = RegView::new(RegClass::GPR, 13, 32);
pub const W14: RegView = RegView::new(RegClass::GPR, 14, 32);
pub const W15: RegView = RegView::new(RegClass::GPR, 15, 32);
pub const W16: RegView = RegView::new(RegClass::GPR, 16, 32);
pub const W17: RegView = RegView::new(RegClass::GPR, 17, 32);
pub const W18: RegView = RegView::new(RegClass::GPR, 18, 32);
pub const W19: RegView = RegView::new(RegClass::GPR, 19, 32);
pub const W20: RegView = RegView::new(RegClass::GPR, 20, 32);
pub const W21: RegView = RegView::new(RegClass::GPR, 21, 32);
pub const W22: RegView = RegView::new(RegClass::GPR, 22, 32);
pub const W23: RegView = RegView::new(RegClass::GPR, 23, 32);
pub const W24: RegView = RegView::new(RegClass::GPR, 24, 32);
pub const W25: RegView = RegView::new(RegClass::GPR, 25, 32);
pub const W26: RegView = RegView::new(RegClass::GPR, 26, 32);
pub const W27: RegView = RegView::new(RegClass::GPR, 27, 32);
pub const W28: RegView = RegView::new(RegClass::GPR, 28, 32);
pub const W29: RegView = RegView::new(RegClass::GPR, 29, 32);
pub const W30: RegView = RegView::new(RegClass::GPR, 30, 32);

// Zero / null registers (index 31 in the GPR file).
pub const XZR: RegView = RegView::new(RegClass::GPR, 31, 64);
pub const WZR: RegView = RegView::new(RegClass::GPR, 31, 32);

// =============================================================================
// MARK: Special registers
// =============================================================================

pub const SP: RegView = RegView::new(RegClass::Special, 31, 64);
pub const LR: RegView = RegView::new(RegClass::GPR, 30, 64); // alias X30
pub const FP: RegView = RegView::new(RegClass::GPR, 29, 64); // alias X29
pub const PC: RegView = RegView::new(RegClass::Special, 32, 64);
pub const NZCV: RegView = RegView::new(RegClass::Special, 33, 32);
pub const FPSR: RegView = RegView::new(RegClass::Special, 34, 32);
pub const FPCR: RegView = RegView::new(RegClass::Special, 35, 32);

// =============================================================================
// MARK: FP / SIMD — scalar views of the V register file
//
// All scalar float registers (Hn, Sn, Dn, Qn) alias into the same physical
// file as the vector Vn registers; only the width differs.
// RegClass::Float with width 16/32/64/128 → Hn/Sn/Dn/Qn.
// =============================================================================

// H registers — 16-bit scalar (f16 / bf16)
pub const H0: RegView = RegView::new(RegClass::Float, 0, 16);
pub const H1: RegView = RegView::new(RegClass::Float, 1, 16);
pub const H2: RegView = RegView::new(RegClass::Float, 2, 16);
pub const H3: RegView = RegView::new(RegClass::Float, 3, 16);
pub const H4: RegView = RegView::new(RegClass::Float, 4, 16);
pub const H5: RegView = RegView::new(RegClass::Float, 5, 16);
pub const H6: RegView = RegView::new(RegClass::Float, 6, 16);
pub const H7: RegView = RegView::new(RegClass::Float, 7, 16);
pub const H8: RegView = RegView::new(RegClass::Float, 8, 16);
pub const H9: RegView = RegView::new(RegClass::Float, 9, 16);
pub const H10: RegView = RegView::new(RegClass::Float, 10, 16);
pub const H11: RegView = RegView::new(RegClass::Float, 11, 16);
pub const H12: RegView = RegView::new(RegClass::Float, 12, 16);
pub const H13: RegView = RegView::new(RegClass::Float, 13, 16);
pub const H14: RegView = RegView::new(RegClass::Float, 14, 16);
pub const H15: RegView = RegView::new(RegClass::Float, 15, 16);
pub const H16: RegView = RegView::new(RegClass::Float, 16, 16);
pub const H17: RegView = RegView::new(RegClass::Float, 17, 16);
pub const H18: RegView = RegView::new(RegClass::Float, 18, 16);
pub const H19: RegView = RegView::new(RegClass::Float, 19, 16);
pub const H20: RegView = RegView::new(RegClass::Float, 20, 16);
pub const H21: RegView = RegView::new(RegClass::Float, 21, 16);
pub const H22: RegView = RegView::new(RegClass::Float, 22, 16);
pub const H23: RegView = RegView::new(RegClass::Float, 23, 16);
pub const H24: RegView = RegView::new(RegClass::Float, 24, 16);
pub const H25: RegView = RegView::new(RegClass::Float, 25, 16);
pub const H26: RegView = RegView::new(RegClass::Float, 26, 16);
pub const H27: RegView = RegView::new(RegClass::Float, 27, 16);
pub const H28: RegView = RegView::new(RegClass::Float, 28, 16);
pub const H29: RegView = RegView::new(RegClass::Float, 29, 16);
pub const H30: RegView = RegView::new(RegClass::Float, 30, 16);
pub const H31: RegView = RegView::new(RegClass::Float, 31, 16);

// S registers — 32-bit scalar (f32)
pub const S0: RegView = RegView::new(RegClass::Float, 0, 32);
pub const S1: RegView = RegView::new(RegClass::Float, 1, 32);
pub const S2: RegView = RegView::new(RegClass::Float, 2, 32);
pub const S3: RegView = RegView::new(RegClass::Float, 3, 32);
pub const S4: RegView = RegView::new(RegClass::Float, 4, 32);
pub const S5: RegView = RegView::new(RegClass::Float, 5, 32);
pub const S6: RegView = RegView::new(RegClass::Float, 6, 32);
pub const S7: RegView = RegView::new(RegClass::Float, 7, 32);
pub const S8: RegView = RegView::new(RegClass::Float, 8, 32);
pub const S9: RegView = RegView::new(RegClass::Float, 9, 32);
pub const S10: RegView = RegView::new(RegClass::Float, 10, 32);
pub const S11: RegView = RegView::new(RegClass::Float, 11, 32);
pub const S12: RegView = RegView::new(RegClass::Float, 12, 32);
pub const S13: RegView = RegView::new(RegClass::Float, 13, 32);
pub const S14: RegView = RegView::new(RegClass::Float, 14, 32);
pub const S15: RegView = RegView::new(RegClass::Float, 15, 32);
pub const S16: RegView = RegView::new(RegClass::Float, 16, 32);
pub const S17: RegView = RegView::new(RegClass::Float, 17, 32);
pub const S18: RegView = RegView::new(RegClass::Float, 18, 32);
pub const S19: RegView = RegView::new(RegClass::Float, 19, 32);
pub const S20: RegView = RegView::new(RegClass::Float, 20, 32);
pub const S21: RegView = RegView::new(RegClass::Float, 21, 32);
pub const S22: RegView = RegView::new(RegClass::Float, 22, 32);
pub const S23: RegView = RegView::new(RegClass::Float, 23, 32);
pub const S24: RegView = RegView::new(RegClass::Float, 24, 32);
pub const S25: RegView = RegView::new(RegClass::Float, 25, 32);
pub const S26: RegView = RegView::new(RegClass::Float, 26, 32);
pub const S27: RegView = RegView::new(RegClass::Float, 27, 32);
pub const S28: RegView = RegView::new(RegClass::Float, 28, 32);
pub const S29: RegView = RegView::new(RegClass::Float, 29, 32);
pub const S30: RegView = RegView::new(RegClass::Float, 30, 32);
pub const S31: RegView = RegView::new(RegClass::Float, 31, 32);

// D registers — 64-bit scalar (f64)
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

// =============================================================================
// MARK: AdvSIMD — 128-bit vector (V)
// =============================================================================

pub const V0: RegView = RegView::new(RegClass::Vector, 0, 128);
pub const V1: RegView = RegView::new(RegClass::Vector, 1, 128);
pub const V2: RegView = RegView::new(RegClass::Vector, 2, 128);
pub const V3: RegView = RegView::new(RegClass::Vector, 3, 128);
pub const V4: RegView = RegView::new(RegClass::Vector, 4, 128);
pub const V5: RegView = RegView::new(RegClass::Vector, 5, 128);
pub const V6: RegView = RegView::new(RegClass::Vector, 6, 128);
pub const V7: RegView = RegView::new(RegClass::Vector, 7, 128);
pub const V8: RegView = RegView::new(RegClass::Vector, 8, 128);
pub const V9: RegView = RegView::new(RegClass::Vector, 9, 128);
pub const V10: RegView = RegView::new(RegClass::Vector, 10, 128);
pub const V11: RegView = RegView::new(RegClass::Vector, 11, 128);
pub const V12: RegView = RegView::new(RegClass::Vector, 12, 128);
pub const V13: RegView = RegView::new(RegClass::Vector, 13, 128);
pub const V14: RegView = RegView::new(RegClass::Vector, 14, 128);
pub const V15: RegView = RegView::new(RegClass::Vector, 15, 128);
pub const V16: RegView = RegView::new(RegClass::Vector, 16, 128);
pub const V17: RegView = RegView::new(RegClass::Vector, 17, 128);
pub const V18: RegView = RegView::new(RegClass::Vector, 18, 128);
pub const V19: RegView = RegView::new(RegClass::Vector, 19, 128);
pub const V20: RegView = RegView::new(RegClass::Vector, 20, 128);
pub const V21: RegView = RegView::new(RegClass::Vector, 21, 128);
pub const V22: RegView = RegView::new(RegClass::Vector, 22, 128);
pub const V23: RegView = RegView::new(RegClass::Vector, 23, 128);
pub const V24: RegView = RegView::new(RegClass::Vector, 24, 128);
pub const V25: RegView = RegView::new(RegClass::Vector, 25, 128);
pub const V26: RegView = RegView::new(RegClass::Vector, 26, 128);
pub const V27: RegView = RegView::new(RegClass::Vector, 27, 128);
pub const V28: RegView = RegView::new(RegClass::Vector, 28, 128);
pub const V29: RegView = RegView::new(RegClass::Vector, 29, 128);
pub const V30: RegView = RegView::new(RegClass::Vector, 30, 128);
pub const V31: RegView = RegView::new(RegClass::Vector, 31, 128);

// =============================================================================
// MARK: SVE — scalable Z registers (Z0-Z31)
//
// Width is 0 here as a sentinel meaning "runtime SVL".
// The emitter uses RegClass::ScalableVec and ignores the width field for
// encoding; the actual vector length is queried via RDVL/RDSVL at JIT init.
// =============================================================================

pub const Z0: RegView = RegView::new(RegClass::ScalableVec, 0, 0);
pub const Z1: RegView = RegView::new(RegClass::ScalableVec, 1, 0);
pub const Z2: RegView = RegView::new(RegClass::ScalableVec, 2, 0);
pub const Z3: RegView = RegView::new(RegClass::ScalableVec, 3, 0);
pub const Z4: RegView = RegView::new(RegClass::ScalableVec, 4, 0);
pub const Z5: RegView = RegView::new(RegClass::ScalableVec, 5, 0);
pub const Z6: RegView = RegView::new(RegClass::ScalableVec, 6, 0);
pub const Z7: RegView = RegView::new(RegClass::ScalableVec, 7, 0);
pub const Z8: RegView = RegView::new(RegClass::ScalableVec, 8, 0);
pub const Z9: RegView = RegView::new(RegClass::ScalableVec, 9, 0);
pub const Z10: RegView = RegView::new(RegClass::ScalableVec, 10, 0);
pub const Z11: RegView = RegView::new(RegClass::ScalableVec, 11, 0);
pub const Z12: RegView = RegView::new(RegClass::ScalableVec, 12, 0);
pub const Z13: RegView = RegView::new(RegClass::ScalableVec, 13, 0);
pub const Z14: RegView = RegView::new(RegClass::ScalableVec, 14, 0);
pub const Z15: RegView = RegView::new(RegClass::ScalableVec, 15, 0);
pub const Z16: RegView = RegView::new(RegClass::ScalableVec, 16, 0);
pub const Z17: RegView = RegView::new(RegClass::ScalableVec, 17, 0);
pub const Z18: RegView = RegView::new(RegClass::ScalableVec, 18, 0);
pub const Z19: RegView = RegView::new(RegClass::ScalableVec, 19, 0);
pub const Z20: RegView = RegView::new(RegClass::ScalableVec, 20, 0);
pub const Z21: RegView = RegView::new(RegClass::ScalableVec, 21, 0);
pub const Z22: RegView = RegView::new(RegClass::ScalableVec, 22, 0);
pub const Z23: RegView = RegView::new(RegClass::ScalableVec, 23, 0);
pub const Z24: RegView = RegView::new(RegClass::ScalableVec, 24, 0);
pub const Z25: RegView = RegView::new(RegClass::ScalableVec, 25, 0);
pub const Z26: RegView = RegView::new(RegClass::ScalableVec, 26, 0);
pub const Z27: RegView = RegView::new(RegClass::ScalableVec, 27, 0);
pub const Z28: RegView = RegView::new(RegClass::ScalableVec, 28, 0);
pub const Z29: RegView = RegView::new(RegClass::ScalableVec, 29, 0);
pub const Z30: RegView = RegView::new(RegClass::ScalableVec, 30, 0);
pub const Z31: RegView = RegView::new(RegClass::ScalableVec, 31, 0);

// =============================================================================
// MARK: SVE — predicate registers (P0-P15)
//
// Predicates are VL/8 bytes wide at runtime.  Width sentinel = 0.
// P0-P7 are callee-saved; P8-P15 are caller-saved.
// P0-P7 can also serve as governing predicates in SME outer-product ops.
// =============================================================================

pub const P0: RegView = RegView::new(RegClass::Predicate, 0, 0);
pub const P1: RegView = RegView::new(RegClass::Predicate, 1, 0);
pub const P2: RegView = RegView::new(RegClass::Predicate, 2, 0);
pub const P3: RegView = RegView::new(RegClass::Predicate, 3, 0);
pub const P4: RegView = RegView::new(RegClass::Predicate, 4, 0);
pub const P5: RegView = RegView::new(RegClass::Predicate, 5, 0);
pub const P6: RegView = RegView::new(RegClass::Predicate, 6, 0);
pub const P7: RegView = RegView::new(RegClass::Predicate, 7, 0);
pub const P8: RegView = RegView::new(RegClass::Predicate, 8, 0);
pub const P9: RegView = RegView::new(RegClass::Predicate, 9, 0);
pub const P10: RegView = RegView::new(RegClass::Predicate, 10, 0);
pub const P11: RegView = RegView::new(RegClass::Predicate, 11, 0);
pub const P12: RegView = RegView::new(RegClass::Predicate, 12, 0);
pub const P13: RegView = RegView::new(RegClass::Predicate, 13, 0);
pub const P14: RegView = RegView::new(RegClass::Predicate, 14, 0);
pub const P15: RegView = RegView::new(RegClass::Predicate, 15, 0);

// =============================================================================
// MARK: SVE — First Fault Register (FFR)
//
// Behaves like a predicate; index 16 is used as a sentinel since P0-P15
// exhaust the predicate file.  Written by SETFFR, read by RDFFR.
// =============================================================================

pub const FFR: RegView = RegView::new(RegClass::Predicate, 16, 0);
