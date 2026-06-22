use crate::target::{TargetArch, TargetTriple};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegClass {
    GPR,         // General Purpose
    Float,       // Floating Point (usually Scalar)
    Vector,      // SIMD (XMM, YMM, ZMM, Neon, V-Ext)
    Special,     // PC, SP
    ScalableVec, // SVE scalable Z registers (Z0-Z31). Width is runtime-determined (SVL).

    /// SVE predicate registers (P0-P15) and FFR (index 16).
    /// Predicate width = SVL / 8 bits at runtime; stored as 0 here.
    Predicate,

    /// Condition flags register (RFLAGS on x86-64, NZCV on ARM64).
    /// Never freely allocated — always locked to the physical flags register.
    /// Produced by ICmp/FCmp, consumed by SetCC/CondBranch.
    Flags,
}

impl RegClass {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::GPR),
            1 => Some(Self::Float),
            2 => Some(Self::Vector),
            3 => Some(Self::Special),
            4 => Some(Self::ScalableVec),
            5 => Some(Self::Predicate),
            6 => Some(Self::Flags),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysReg {
    pub class: RegClass,
    pub index: u8,
}

impl PhysReg {
    pub fn is_special(&self) -> bool {
        matches!(self.class, RegClass::Special)
    }
    pub fn is_gpr(&self) -> bool {
        matches!(self.class, RegClass::GPR)
    }
    pub fn is_float(&self) -> bool {
        matches!(self.class, RegClass::Float)
    }
    pub fn is_vector(&self) -> bool {
        matches!(self.class, RegClass::Vector)
    }
    pub fn is_scalable_vec(&self) -> bool {
        matches!(self.class, RegClass::ScalableVec)
    }
    pub fn is_predicate(&self) -> bool {
        matches!(self.class, RegClass::Predicate)
    }
    pub fn is_flags(&self) -> bool {
        matches!(self.class, RegClass::Flags)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegView {
    pub reg: PhysReg,
    pub width: u16,
    pub bit_offset: u8,
}

impl RegView {
    pub const fn new(class: RegClass, index: u8, width: u16) -> Self {
        Self {
            reg: PhysReg { class, index },
            width,
            bit_offset: 0,
        }
    }

    pub const fn new_with_offset(class: RegClass, index: u8, width: u16, bit_offset: u8) -> Self {
        Self {
            reg: PhysReg { class, index },
            width,
            bit_offset,
        }
    }

    /// Returns the register used as the Stack Pointer.
    pub fn sp(target: &TargetTriple) -> Self {
        match target.arch {
            TargetArch::X86_64 => Self::new(RegClass::GPR, 4, 64),
            // TargetArch::X86 => Self::new(RegClass::GPR, 4, 32),
            TargetArch::Arm64 => Self::new(RegClass::Special, 31, 64),
            // TargetArch::Arm => Self::new(RegClass::Special, 13, 32),
            TargetArch::RiscV64 => Self::new(RegClass::GPR, 2, 64),
            // TargetArch::RiscV32 => Self::new(RegClass::GPR, 2, 32),
            // TargetArch::Wasm32 | TargetArch::Wasm64 => {
            // Self::new(RegClass::Special, 0, target.pointer_width() as u16)
            // }
            _ => Self::new(RegClass::Special, 0, target.pointer_width() as u16),
        }
    }

    /// Returns the register used for the Return Address (Link Register).
    /// Returns None for architectures that primarily use the stack (x86).
    pub fn lr(target: &TargetTriple) -> Option<Self> {
        match target.arch {
            TargetArch::Arm64 => Some(Self::new(RegClass::GPR, 30, 64)),
            // TargetArch::Arm => Some(Self::new(RegClass::Special, 14, 32)),
            TargetArch::RiscV64 => Some(Self::new(RegClass::GPR, 1, 64)),
            // TargetArch::RiscV32 => Some(Self::new(RegClass::GPR, 1, 32)),
            _ => None,
        }
    }

    /// Returns the Program Counter register.
    pub fn pc(target: &TargetTriple) -> Self {
        let w = target.pointer_width() as u16;
        match target.arch {
            // TargetArch::X86 |
            TargetArch::X86_64 => Self::new(RegClass::Special, 1, w),
            TargetArch::Arm64 => Self::new(RegClass::Special, 32, 64),
            // TargetArch::Arm => Self::new(RegClass::Special, 15, 32),
            _ => Self::new(RegClass::Special, 0, w),
        }
    }

    /// Returns the Flags/Condition register (e.g., RFLAGS, NZCV).
    /// Returns None for architectures that don't use a dedicated flags register (RISC-V).
    pub fn flags(target: &TargetTriple) -> Option<Self> {
        match target.arch {
            TargetArch::X86_64 => Some(Self::new(RegClass::Special, 0, 64)),
            // TargetArch::X86 => Some(Self::new(RegClass::Special, 0, 32)),
            TargetArch::Arm64 => Some(Self::new(RegClass::Special, 33, 32)),
            // TargetArch::Arm => Some(Self::new(RegClass::Special, 16, 32)),
            TargetArch::RiscV64 => None,
            // TargetArch::RiscV32 => None, // RISC-V uses direct GPR comparison
            _ => None,
        }
    }

    /// Returns the Hardware Zero register if it exists.
    pub fn zero(target: &TargetTriple) -> Option<Self> {
        match target.arch {
            TargetArch::Arm64 => Some(Self::new(RegClass::GPR, 31, 64)),
            TargetArch::RiscV64 => Some(Self::new(RegClass::GPR, 0, 64)),
            // TargetArch::RiscV32 => Some(Self::new(RegClass::GPR, 0, 32)),
            _ => None,
        }
    }
}
