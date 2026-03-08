use crate::cpu::regs::{RegClass, RegView};

pub const RAX: RegView = RegView::new(RegClass::GPR, 0, 64);
pub const RCX: RegView = RegView::new(RegClass::GPR, 1, 64);
pub const RDX: RegView = RegView::new(RegClass::GPR, 2, 64);
pub const RBX: RegView = RegView::new(RegClass::GPR, 3, 64);
pub const RSP: RegView = RegView::new(RegClass::GPR, 4, 64);
pub const RBP: RegView = RegView::new(RegClass::GPR, 5, 64);
pub const RSI: RegView = RegView::new(RegClass::GPR, 6, 64);
pub const RDI: RegView = RegView::new(RegClass::GPR, 7, 64);
pub const R8: RegView = RegView::new(RegClass::GPR, 8, 64);
pub const R9: RegView = RegView::new(RegClass::GPR, 9, 64);
pub const R10: RegView = RegView::new(RegClass::GPR, 10, 64);
pub const R11: RegView = RegView::new(RegClass::GPR, 11, 64);
pub const R12: RegView = RegView::new(RegClass::GPR, 12, 64);
pub const R13: RegView = RegView::new(RegClass::GPR, 13, 64);
pub const R14: RegView = RegView::new(RegClass::GPR, 14, 64);
pub const R15: RegView = RegView::new(RegClass::GPR, 15, 64);

// 32-bit GPRs
pub const EAX: RegView = RegView::new(RegClass::GPR, 0, 32);
pub const ECX: RegView = RegView::new(RegClass::GPR, 1, 32);
pub const EDX: RegView = RegView::new(RegClass::GPR, 2, 32);
pub const EBX: RegView = RegView::new(RegClass::GPR, 3, 32);
pub const ESP: RegView = RegView::new(RegClass::GPR, 4, 32);
pub const EBP: RegView = RegView::new(RegClass::GPR, 5, 32);
pub const ESI: RegView = RegView::new(RegClass::GPR, 6, 32);
pub const EDI: RegView = RegView::new(RegClass::GPR, 7, 32);
pub const R8D: RegView = RegView::new(RegClass::GPR, 8, 32);
pub const R9D: RegView = RegView::new(RegClass::GPR, 9, 32);
pub const R10D: RegView = RegView::new(RegClass::GPR, 10, 32);
pub const R11D: RegView = RegView::new(RegClass::GPR, 11, 32);
pub const R12D: RegView = RegView::new(RegClass::GPR, 12, 32);
pub const R13D: RegView = RegView::new(RegClass::GPR, 13, 32);
pub const R14D: RegView = RegView::new(RegClass::GPR, 14, 32);
pub const R15D: RegView = RegView::new(RegClass::GPR, 15, 32);

// 16-bit GPRs
pub const AX: RegView = RegView::new(RegClass::GPR, 0, 16);
pub const CX: RegView = RegView::new(RegClass::GPR, 1, 16);
pub const DX: RegView = RegView::new(RegClass::GPR, 2, 16);
pub const BX: RegView = RegView::new(RegClass::GPR, 3, 16);
pub const SP: RegView = RegView::new(RegClass::GPR, 4, 16);
pub const BP: RegView = RegView::new(RegClass::GPR, 5, 16);
pub const SI: RegView = RegView::new(RegClass::GPR, 6, 16);
pub const DI: RegView = RegView::new(RegClass::GPR, 7, 16);
pub const R8W: RegView = RegView::new(RegClass::GPR, 8, 16);
pub const R9W: RegView = RegView::new(RegClass::GPR, 9, 16);
pub const R10W: RegView = RegView::new(RegClass::GPR, 10, 16);
pub const R11W: RegView = RegView::new(RegClass::GPR, 11, 16);
pub const R12W: RegView = RegView::new(RegClass::GPR, 12, 16);
pub const R13W: RegView = RegView::new(RegClass::GPR, 13, 16);
pub const R14W: RegView = RegView::new(RegClass::GPR, 14, 16);
pub const R15W: RegView = RegView::new(RegClass::GPR, 15, 16);

// 8-bit low GPRs
pub const AL: RegView = RegView::new(RegClass::GPR, 0, 8);
pub const CL: RegView = RegView::new(RegClass::GPR, 1, 8);
pub const DL: RegView = RegView::new(RegClass::GPR, 2, 8);
pub const BL: RegView = RegView::new(RegClass::GPR, 3, 8);
pub const SPL: RegView = RegView::new(RegClass::GPR, 4, 8);
pub const BPL: RegView = RegView::new(RegClass::GPR, 5, 8);
pub const SIL: RegView = RegView::new(RegClass::GPR, 6, 8);
pub const DIL: RegView = RegView::new(RegClass::GPR, 7, 8);
pub const R8B: RegView = RegView::new(RegClass::GPR, 8, 8);
pub const R9B: RegView = RegView::new(RegClass::GPR, 9, 8);
pub const R10B: RegView = RegView::new(RegClass::GPR, 10, 8);
pub const R11B: RegView = RegView::new(RegClass::GPR, 11, 8);
pub const R12B: RegView = RegView::new(RegClass::GPR, 12, 8);
pub const R13B: RegView = RegView::new(RegClass::GPR, 13, 8);
pub const R14B: RegView = RegView::new(RegClass::GPR, 14, 8);
pub const R15B: RegView = RegView::new(RegClass::GPR, 15, 8);

// 8-bit high GPRs
pub const AH: RegView = RegView::new_with_offset(RegClass::GPR, 0, 8, 8);
pub const CH: RegView = RegView::new_with_offset(RegClass::GPR, 1, 8, 8);
pub const DH: RegView = RegView::new_with_offset(RegClass::GPR, 2, 8, 8);
pub const BH: RegView = RegView::new_with_offset(RegClass::GPR, 3, 8, 8);

// Special registers
pub const RIP: RegView = RegView::new(RegClass::Special, 1, 64);
pub const EIP: RegView = RegView::new(RegClass::Special, 1, 32);
pub const IP: RegView = RegView::new(RegClass::Special, 1, 16);

pub const RFLAGS: RegView = RegView::new(RegClass::Special, 0, 64);
pub const EFLAGS: RegView = RegView::new(RegClass::Special, 0, 32);
pub const FLAGS: RegView = RegView::new(RegClass::Special, 0, 16);

pub const MXCSR: RegView = RegView::new(RegClass::Special, 2, 32);

// XMM (128-bit)
pub const XMM0: RegView = RegView::new(RegClass::Vector, 0, 128);
pub const XMM1: RegView = RegView::new(RegClass::Vector, 1, 128);
pub const XMM2: RegView = RegView::new(RegClass::Vector, 2, 128);
pub const XMM3: RegView = RegView::new(RegClass::Vector, 3, 128);
pub const XMM4: RegView = RegView::new(RegClass::Vector, 4, 128);
pub const XMM5: RegView = RegView::new(RegClass::Vector, 5, 128);
pub const XMM6: RegView = RegView::new(RegClass::Vector, 6, 128);
pub const XMM7: RegView = RegView::new(RegClass::Vector, 7, 128);
pub const XMM8: RegView = RegView::new(RegClass::Vector, 8, 128);
pub const XMM9: RegView = RegView::new(RegClass::Vector, 9, 128);
pub const XMM10: RegView = RegView::new(RegClass::Vector, 10, 128);
pub const XMM11: RegView = RegView::new(RegClass::Vector, 11, 128);
pub const XMM12: RegView = RegView::new(RegClass::Vector, 12, 128);
pub const XMM13: RegView = RegView::new(RegClass::Vector, 13, 128);
pub const XMM14: RegView = RegView::new(RegClass::Vector, 14, 128);
pub const XMM15: RegView = RegView::new(RegClass::Vector, 15, 128);

// YMM (256-bit)
pub const YMM0: RegView = RegView::new(RegClass::Vector, 0, 256);
pub const YMM1: RegView = RegView::new(RegClass::Vector, 1, 256);
pub const YMM2: RegView = RegView::new(RegClass::Vector, 2, 256);
pub const YMM3: RegView = RegView::new(RegClass::Vector, 3, 256);
pub const YMM4: RegView = RegView::new(RegClass::Vector, 4, 256);
pub const YMM5: RegView = RegView::new(RegClass::Vector, 5, 256);
pub const YMM6: RegView = RegView::new(RegClass::Vector, 6, 256);
pub const YMM7: RegView = RegView::new(RegClass::Vector, 7, 256);
pub const YMM8: RegView = RegView::new(RegClass::Vector, 8, 256);
pub const YMM9: RegView = RegView::new(RegClass::Vector, 9, 256);
pub const YMM10: RegView = RegView::new(RegClass::Vector, 10, 256);
pub const YMM11: RegView = RegView::new(RegClass::Vector, 11, 256);
pub const YMM12: RegView = RegView::new(RegClass::Vector, 12, 256);
pub const YMM13: RegView = RegView::new(RegClass::Vector, 13, 256);
pub const YMM14: RegView = RegView::new(RegClass::Vector, 14, 256);
pub const YMM15: RegView = RegView::new(RegClass::Vector, 15, 256);

// ZMM (512-bit, 0-15 baseline AVX-512, 16-31 require AVX-512)
pub const ZMM0: RegView = RegView::new(RegClass::Vector, 0, 512);
pub const ZMM1: RegView = RegView::new(RegClass::Vector, 1, 512);
pub const ZMM2: RegView = RegView::new(RegClass::Vector, 2, 512);
pub const ZMM3: RegView = RegView::new(RegClass::Vector, 3, 512);
pub const ZMM4: RegView = RegView::new(RegClass::Vector, 4, 512);
pub const ZMM5: RegView = RegView::new(RegClass::Vector, 5, 512);
pub const ZMM6: RegView = RegView::new(RegClass::Vector, 6, 512);
pub const ZMM7: RegView = RegView::new(RegClass::Vector, 7, 512);
pub const ZMM8: RegView = RegView::new(RegClass::Vector, 8, 512);
pub const ZMM9: RegView = RegView::new(RegClass::Vector, 9, 512);
pub const ZMM10: RegView = RegView::new(RegClass::Vector, 10, 512);
pub const ZMM11: RegView = RegView::new(RegClass::Vector, 11, 512);
pub const ZMM12: RegView = RegView::new(RegClass::Vector, 12, 512);
pub const ZMM13: RegView = RegView::new(RegClass::Vector, 13, 512);
pub const ZMM14: RegView = RegView::new(RegClass::Vector, 14, 512);
pub const ZMM15: RegView = RegView::new(RegClass::Vector, 15, 512);
pub const ZMM16: RegView = RegView::new(RegClass::Vector, 16, 512);
pub const ZMM17: RegView = RegView::new(RegClass::Vector, 17, 512);
pub const ZMM18: RegView = RegView::new(RegClass::Vector, 18, 512);
pub const ZMM19: RegView = RegView::new(RegClass::Vector, 19, 512);
pub const ZMM20: RegView = RegView::new(RegClass::Vector, 20, 512);
pub const ZMM21: RegView = RegView::new(RegClass::Vector, 21, 512);
pub const ZMM22: RegView = RegView::new(RegClass::Vector, 22, 512);
pub const ZMM23: RegView = RegView::new(RegClass::Vector, 23, 512);
pub const ZMM24: RegView = RegView::new(RegClass::Vector, 24, 512);
pub const ZMM25: RegView = RegView::new(RegClass::Vector, 25, 512);
pub const ZMM26: RegView = RegView::new(RegClass::Vector, 26, 512);
pub const ZMM27: RegView = RegView::new(RegClass::Vector, 27, 512);
pub const ZMM28: RegView = RegView::new(RegClass::Vector, 28, 512);
pub const ZMM29: RegView = RegView::new(RegClass::Vector, 29, 512);
pub const ZMM30: RegView = RegView::new(RegClass::Vector, 30, 512);
pub const ZMM31: RegView = RegView::new(RegClass::Vector, 31, 512);
