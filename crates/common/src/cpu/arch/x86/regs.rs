use crate::cpu::regs::{RegClass, RegView};

// 32-bit GPRs
pub const EAX: RegView = RegView::new(RegClass::GPR, 0, 32);
pub const ECX: RegView = RegView::new(RegClass::GPR, 1, 32);
pub const EDX: RegView = RegView::new(RegClass::GPR, 2, 32);
pub const EBX: RegView = RegView::new(RegClass::GPR, 3, 32);
pub const ESP: RegView = RegView::new(RegClass::GPR, 4, 32);
pub const EBP: RegView = RegView::new(RegClass::GPR, 5, 32);
pub const ESI: RegView = RegView::new(RegClass::GPR, 6, 32);
pub const EDI: RegView = RegView::new(RegClass::GPR, 7, 32);

// 16-bit GPRs
pub const AX: RegView = RegView::new(RegClass::GPR, 0, 16);
pub const CX: RegView = RegView::new(RegClass::GPR, 1, 16);
pub const DX: RegView = RegView::new(RegClass::GPR, 2, 16);
pub const BX: RegView = RegView::new(RegClass::GPR, 3, 16);
pub const SP: RegView = RegView::new(RegClass::GPR, 4, 16);
pub const BP: RegView = RegView::new(RegClass::GPR, 5, 16);
pub const SI: RegView = RegView::new(RegClass::GPR, 6, 16);
pub const DI: RegView = RegView::new(RegClass::GPR, 7, 16);

// 8-bit low GPRs
pub const AL: RegView = RegView::new(RegClass::GPR, 0, 8);
pub const CL: RegView = RegView::new(RegClass::GPR, 1, 8);
pub const DL: RegView = RegView::new(RegClass::GPR, 2, 8);
pub const BL: RegView = RegView::new(RegClass::GPR, 3, 8);

pub const AH: RegView = RegView::new_with_offset(RegClass::GPR, 0, 8, 8);
pub const CH: RegView = RegView::new_with_offset(RegClass::GPR, 1, 8, 8);
pub const DH: RegView = RegView::new_with_offset(RegClass::GPR, 2, 8, 8);
pub const BH: RegView = RegView::new_with_offset(RegClass::GPR, 3, 8, 8);

// Special registers
pub const EIP: RegView = RegView::new(RegClass::Special, 1, 32);
pub const IP: RegView = RegView::new(RegClass::Special, 1, 16);
pub const EFLAGS: RegView = RegView::new(RegClass::Special, 0, 32);
pub const FLAGS: RegView = RegView::new(RegClass::Special, 0, 16);
pub const MXCSR: RegView = RegView::new(RegClass::Special, 2, 32);

// XMM (128-bit, 8 registers only — no REX, no XMM8-15)
pub const XMM0: RegView = RegView::new(RegClass::Vector, 0, 128);
pub const XMM1: RegView = RegView::new(RegClass::Vector, 1, 128);
pub const XMM2: RegView = RegView::new(RegClass::Vector, 2, 128);
pub const XMM3: RegView = RegView::new(RegClass::Vector, 3, 128);
pub const XMM4: RegView = RegView::new(RegClass::Vector, 4, 128);
pub const XMM5: RegView = RegView::new(RegClass::Vector, 5, 128);
pub const XMM6: RegView = RegView::new(RegClass::Vector, 6, 128);
pub const XMM7: RegView = RegView::new(RegClass::Vector, 7, 128);
