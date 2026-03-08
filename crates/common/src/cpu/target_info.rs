use dark_lang_common::target::{TargetArch, TargetTriple, VecExt};
use dark_lang_features::cpu::CpuArch;

use super::regs::{PhysReg, RegClass};

pub struct TargetRegisterInfo {
    pub gpr_count: u8,
    pub vec_count: u8,
    pub has_zero_reg: bool, // True for RISC-V (x0), ARM64 (xzr)
    pub stack_pointer: PhysReg,
    pub frame_pointer: Option<PhysReg>,
    pub link_register: Option<PhysReg>,
}

impl TargetRegisterInfo {
    pub fn get(triple: &TargetTriple) -> Self {
        use RegClass::*;
        match triple.arch {
            TargetArch::X86_64 => {
                let vec_count = match triple.vec_ext {
                    VecExt::Avx512F | VecExt::Avx512Bw => 32,
                    _ => 16,
                };

                Self {
                    gpr_count: 16,
                    vec_count,
                    has_zero_reg: false,
                    stack_pointer: PhysReg {
                        class: GPR,
                        index: 4,
                    }, // RSP
                    frame_pointer: Some(PhysReg {
                        class: GPR,
                        index: 5,
                    }), // RBP
                    link_register: None,
                }
            }
            TargetArch::X86 => Self {
                gpr_count: 8, // Only 8 GPRs (EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI)
                vec_count: 8, // Standard x86 SSE/AVX provides 8 XMM/YMM registers
                has_zero_reg: false,
                stack_pointer: PhysReg {
                    class: GPR,
                    index: 4,
                }, // ESP
                frame_pointer: Some(PhysReg {
                    class: GPR,
                    index: 5,
                }), // EBP
                link_register: None, // Uses stack
            },
            TargetArch::Arm64 => Self {
                gpr_count: 31,
                vec_count: 32,
                has_zero_reg: true, // xzr
                stack_pointer: PhysReg {
                    class: Special,
                    index: 31,
                }, // SP
                frame_pointer: Some(PhysReg {
                    class: GPR,
                    index: 29,
                }), // x29
                link_register: Some(PhysReg {
                    class: GPR,
                    index: 30,
                }), // x30/LR
            },
            TargetArch::Arm => Self {
                gpr_count: 13,
                // NEON/VFPv3-D32 has 32 'd' registers, but baseline VFP has 16.
                vec_count: if triple.vec_ext >= VecExt::Neon {
                    32
                } else {
                    16
                },
                has_zero_reg: false,
                stack_pointer: PhysReg {
                    class: Special,
                    index: 13,
                }, // r13
                frame_pointer: Some(PhysReg {
                    class: GPR,
                    index: 11,
                }), // r11
                link_register: Some(PhysReg {
                    class: Special,
                    index: 14,
                }), // r14
            },
            TargetArch::RiscV64 | TargetArch::RiscV32 => Self {
                gpr_count: 32,
                vec_count: if triple.vec_ext == VecExt::RvV { 32 } else { 0 },
                has_zero_reg: true, // x0
                stack_pointer: PhysReg {
                    class: GPR,
                    index: 2,
                }, // x2/sp
                frame_pointer: Some(PhysReg {
                    class: GPR,
                    index: 8,
                }), // x8/s0/fp
                link_register: Some(PhysReg {
                    class: GPR,
                    index: 1,
                }), // x1/ra
            },

            TargetArch::Wasm32 | TargetArch::Wasm64 => Self {
                gpr_count: 128, // WASM uses virtual locals; 128 is a sane internal limit
                vec_count: if triple.vec_ext == VecExt::Simd128 {
                    128
                } else {
                    0
                },
                has_zero_reg: false,
                stack_pointer: PhysReg {
                    class: Special,
                    index: 0,
                },
                frame_pointer: None,
                link_register: None,
            },
            TargetArch::Unknown(_) => {
                // Fallback for MIPS/PPC if they are tucked into TargetArch::Unknown
                let cpu_arch: CpuArch = triple.arch.clone().into();
                match cpu_arch {
                    CpuArch::MIPS64 | CpuArch::MIPS32 => Self {
                        gpr_count: 32,
                        vec_count: 32,
                        has_zero_reg: true,
                        stack_pointer: PhysReg {
                            class: GPR,
                            index: 29,
                        },
                        frame_pointer: Some(PhysReg {
                            class: GPR,
                            index: 30,
                        }),
                        link_register: Some(PhysReg {
                            class: GPR,
                            index: 31,
                        }),
                    },
                    _ => panic!("Unsupported register info for arch: {:?}", triple.arch),
                }
            }
        }
    }
}
