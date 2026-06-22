use dark_lang_features::cpu::CpuArch;

use super::regs::{RegClass, RegView};

pub fn resolve_reg(arch: CpuArch, name: &str) -> Option<RegView> {
    use RegClass::*;
    if name.is_empty() {
        return None;
    }

    let n = name.to_lowercase();

    match arch {
        CpuArch::X86_64 | CpuArch::X86_32 => match n.as_str() {
            // GPRs: RAX hierarchy
            "rax" | "eax" | "ax" | "al" | "ah" => {
                let (width, offset) = x86_gpr_props(&n);
                Some(RegView::new_with_offset(GPR, 0, width, offset))
            }
            "rcx" | "ecx" | "cx" | "cl" | "ch" => {
                let (width, offset) = x86_gpr_props(&n);
                Some(RegView::new_with_offset(GPR, 1, width, offset))
            }
            "rdx" | "edx" | "dx" | "dl" | "dh" => {
                let (width, offset) = x86_gpr_props(&n);
                Some(RegView::new_with_offset(GPR, 2, width, offset))
            }
            "rbx" | "ebx" | "bx" | "bl" | "bh" => {
                let (width, offset) = x86_gpr_props(&n);
                Some(RegView::new_with_offset(GPR, 3, width, offset))
            }
            "rsp" | "esp" | "spl" => Some(RegView::new(
                GPR,
                4,
                if n == "spl" {
                    8
                } else if n.starts_with('r') {
                    64
                } else {
                    32
                },
            )),
            "rbp" | "ebp" | "bpl" => Some(RegView::new(
                GPR,
                5,
                if n == "bpl" {
                    8
                } else if n.starts_with('r') {
                    64
                } else {
                    32
                },
            )),
            "rsi" | "esi" | "sil" => Some(RegView::new(
                GPR,
                6,
                if n == "sil" {
                    8
                } else if n.starts_with('r') {
                    64
                } else {
                    32
                },
            )),
            "rdi" | "edi" | "dil" => Some(RegView::new(
                GPR,
                7,
                if n == "dil" {
                    8
                } else if n.starts_with('r') {
                    64
                } else {
                    32
                },
            )),
            "rflags" => Some(RegView::new(Flags, 0, 64)),
            "eflags" => Some(RegView::new(Flags, 0, 32)),
            "flags" => Some(RegView::new(Flags, 0, 16)),
            "rip" => Some(RegView::new(Special, 1, 64)),
            "eip" => Some(RegView::new(Special, 1, 32)),
            "ip" => Some(RegView::new(Special, 1, 16)),
            "pc" => Some(RegView::new(
                Special,
                1,
                if arch == CpuArch::X86_64 { 64 } else { 32 },
            )),
            "mxcsr" => Some(RegView::new(Flags, 1, 32)),

            // x64 Extended GPRs (r8-r15)
            name if name.starts_with('r')
                && name[1..]
                    .as_bytes()
                    .get(0)
                    .map_or(false, |s| s.is_ascii_digit()) =>
            {
                let idx = name[1..]
                    .trim_end_matches(|c| c == 'd' || c == 'w' || c == 'b')
                    .parse::<u8>()
                    .ok()?;
                Some(RegView::new(GPR, idx, x86_r_w(name)))
            }
            // Vector Hierarchy: ZMM > YMM > XMM
            name if name[1..].starts_with("mm") => {
                let prefix = &name[0..1];
                let idx = name[3..].parse::<u8>().ok()?;
                let width = match prefix {
                    "z" => 512,
                    "y" => 256,
                    "x" => 128,
                    _ => return None,
                };
                Some(RegView::new(Vector, idx, width))
            }
            _ => None,
        },
        CpuArch::AArch64 => match n.as_str() {
            // Special / named
            "sp" => Some(RegView::new(Special, 31, 64)),
            "xzr" => Some(RegView::new(GPR, 31, 64)),
            "wzr" => Some(RegView::new(GPR, 31, 32)),
            "lr" => Some(RegView::new(GPR, 30, 64)), // alias X30
            "fp" => Some(RegView::new(GPR, 29, 64)), // alias X29
            "pc" => Some(RegView::new(Special, 32, 64)),
            "nzcv" | "flags" => Some(RegView::new(Flags, 0, 64)),
            "fpsr" => Some(RegView::new(Flags, 1, 64)),
            "fpcr" => Some(RegView::new(Special, 35, 64)),
            "ffr" => Some(RegView::new(Predicate, 16, 0)),

            // GPR
            name if name.starts_with('x') => Some(RegView::new(GPR, name[1..].parse().ok()?, 64)),
            name if name.starts_with('w') => Some(RegView::new(GPR, name[1..].parse().ok()?, 32)),

            // AdvSIMD — scalar float views
            name if name.starts_with('h') => Some(RegView::new(Float, name[1..].parse().ok()?, 16)),
            name if name.starts_with('s') => Some(RegView::new(Float, name[1..].parse().ok()?, 32)),
            name if name.starts_with('d') => Some(RegView::new(Float, name[1..].parse().ok()?, 64)),
            name if name.starts_with('q') => {
                Some(RegView::new(Float, name[1..].parse().ok()?, 128))
            }

            // AdvSIMD — 128-bit vector
            name if name.starts_with('v') => {
                Some(RegView::new(Vector, name[1..].parse().ok()?, 128))
            }

            // SVE — scalable Z registers (Z0-Z31)
            name if name.starts_with('z') => {
                let idx: u8 = name[1..].parse().ok()?;
                if idx > 31 {
                    return None;
                }
                Some(RegView::new(ScalableVec, idx, 0))
            }

            // SVE — predicate registers (P0-P15)
            name if name.starts_with('p') => {
                let idx: u8 = name[1..].parse().ok()?;
                if idx > 15 {
                    return None;
                }
                Some(RegView::new(Predicate, idx, 0))
            }

            _ => None,
        },
        CpuArch::AArch32 => match n.as_str() {
            // Special Registers
            "r13" | "sp" => Some(RegView::new(Special, 13, 32)),
            "r14" | "lr" => Some(RegView::new(Special, 14, 32)),
            "r15" | "pc" => Some(RegView::new(Special, 15, 32)),
            "cpsr" => Some(RegView::new(Flags, 0, 32)), // integer flags
            "fpscr" => Some(RegView::new(Flags, 1, 32)), // float status AND control combined

            // GPRs: r0 - r12 are general purpose
            n if n.starts_with('r') => {
                let idx = n[1..].parse::<u8>().ok().filter(|&i| i <= 12)?;
                Some(RegView::new(GPR, idx, 32))
            }

            // Floating Point & NEON Aliasing
            // s0-s31 (32-bit scalar)
            n if n.starts_with('s') => {
                let sidx = n[1..].parse::<u8>().ok()?;
                Some(RegView::new_with_offset(
                    Float,
                    sidx / 2,
                    32,
                    (sidx % 2) * 32,
                ))
            }
            // d0-d31 (64-bit float/vec)
            n if n.starts_with('d') => {
                let idx = n[1..].parse::<u8>().ok()?;
                Some(RegView::new(Float, idx, 64))
            }
            // q0-q15 (128-bit SIMD)
            n if n.starts_with('q') => {
                let idx = n[1..].parse::<u8>().ok()?;
                Some(RegView::new(Vector, idx, 128))
            }
            _ => None,
        },
        CpuArch::RiscV64 | CpuArch::RiscV32 => {
            let width = if arch == CpuArch::RiscV64 { 64 } else { 32 };
            match n.as_str() {
                "pc" => return Some(RegView::new(Special, 0, width)),
                "fcsr" => return Some(RegView::new(Special, 1, 32)),
                _ => {}
            }
            if let Some(idx) = resolve_riscv_int(n.as_str()) {
                Some(RegView::new(GPR, idx, width))
            } else if n.starts_with('f') {
                Some(RegView::new(Float, n[1..].parse().ok()?, width))
            } else if n.starts_with('v') {
                Some(RegView::new(Vector, n[1..].parse().ok()?, 512)) // Typical V-ext width
            } else {
                None
            }
        }
        CpuArch::Mips64 | CpuArch::Mips32 => {
            let width = if arch == CpuArch::Mips64 { 64 } else { 32 };
            let n = n.trim_start_matches('$');

            if let Some(idx) = resolve_mips_int_abi(n) {
                Some(RegView::new(GPR, idx, width))
            } else if n.starts_with('f') {
                let idx = n[1..].parse().ok()?;
                Some(RegView::new(Float, idx, width))
            } else if n.starts_with('w') {
                // MIPS MSA (Vector)
                let idx = n[1..].parse().ok()?;
                Some(RegView::new(Vector, idx, 128))
            } else {
                match n {
                    "pc" => Some(RegView::new(Special, 0, width)),
                    "hi" => Some(RegView::new(Special, 1, width)),
                    "lo" => Some(RegView::new(Special, 2, width)),
                    _ => None,
                }
            }
        }
        CpuArch::Ppc64 | CpuArch::Ppc32 => {
            let width = if arch == CpuArch::Ppc64 { 64 } else { 32 };

            match n.as_str() {
                // Fixed Special Names
                "sp" => Some(RegView::new(GPR, 1, width)), // r1 is standard SP
                "lr" => Some(RegView::new(Special, 0, width)),
                "ctr" => Some(RegView::new(Special, 1, width)),

                // GPRs: r0 - r31
                s if s.starts_with('r') => {
                    let idx = s[1..].parse::<u8>().ok().filter(|&i| i < 32)?;
                    Some(RegView::new(GPR, idx, width))
                }
                // Floating Point: f0 - f31
                s if s.starts_with('f') => {
                    let idx = s[1..].parse::<u8>().ok().filter(|&i| i < 32)?;
                    Some(RegView::new(Float, idx, 64))
                }
                // Vector (Altivec): v0 - v31
                s if s.starts_with('v') => {
                    let idx = s[1..].parse::<u8>().ok().filter(|&i| i < 32)?;
                    Some(RegView::new(Vector, idx, 128))
                }
                // Condition Fields cr0..cr8
                s if s.starts_with("cr") => {
                    let idx = s[2..].parse::<u8>().ok().filter(|&i| i < 8)?;
                    Some(RegView::new(Special, idx + 10, 4))
                }
                _ => None,
            }
        }
        CpuArch::Wasm32 | CpuArch::Wasm64 => {
            let idx = n.trim_start_matches("local").parse().ok()?;
            Some(RegView::new(
                GPR,
                idx,
                if arch == CpuArch::Wasm64 { 64 } else { 32 },
            ))
        }
        CpuArch::Unknown => None,
    }
}

fn x86_gpr_props(name: &str) -> (u16, u8) {
    if name.starts_with('r') {
        (64, 0)
    } else if name.starts_with('e') {
        (32, 0)
    } else if name.ends_with('h') {
        (8, 8)
    } else if name.ends_with('l') {
        (8, 0)
    } else {
        (16, 0)
    }
}

fn x86_r_w(name: &str) -> u16 {
    if name.ends_with('d') {
        32
    } else if name.ends_with('w') {
        16
    } else if name.ends_with('b') {
        8
    } else {
        64
    }
}

fn resolve_riscv_int(name: &str) -> Option<u8> {
    match name {
        "zero" => Some(0),
        "ra" => Some(1),
        "sp" => Some(2),
        "gp" => Some(3),
        "tp" => Some(4),
        "t0" | "t1" | "t2" => Some(name[1..].parse::<u8>().ok()? + 5),
        "s0" | "fp" => Some(8),
        "s1" => Some(9),
        "a0" | "a1" | "a2" | "a3" | "a4" | "a5" | "a6" | "a7" => {
            Some(name[1..].parse::<u8>().ok()? + 10)
        }
        "t3" | "t4" | "t5" | "t6" => Some(name[1..].parse::<u8>().ok()? + 25),
        "s2" | "s3" | "s4" | "s5" | "s6" | "s7" | "s8" | "s9" | "s10" | "s11" => {
            Some(name[1..].parse::<u8>().ok()? + 16)
        }
        n if n.starts_with('x') => n[1..].parse().ok(),
        _ => None,
    }
}

fn resolve_mips_int_abi(name: &str) -> Option<u8> {
    match name {
        "zero" | "0" | "r0" => Some(0),
        "at" | "1" => Some(1),
        s if ["v0", "v1"].contains(&s) => Some(s[1..].parse::<u8>().ok()? + 2),
        s if ("a0".."a4").contains(&s) => Some(s[1..].parse::<u8>().ok()? + 4),
        s if ("t0".."t8").contains(&s) => Some(s[1..].parse::<u8>().ok()? + 8),
        s if ("s0".."s8").contains(&s) => Some(s[1..].parse::<u8>().ok()? + 16),
        s if ["t8", "t9"].contains(&s) => Some(s[1..].parse::<u8>().ok()? + 16),
        "gp" => Some(28),
        "sp" => Some(29),
        "fp" | "s8" => Some(30),
        "ra" => Some(31),
        _ => name.parse::<u8>().ok().filter(|&i| i < 32),
    }
}

pub fn reg_to_string(arch: CpuArch, view: RegView) -> String {
    let RegView {
        reg,
        width,
        bit_offset,
    } = view;
    let idx = reg.index;

    match arch {
        CpuArch::X86_64 | CpuArch::X86_32 => {
            match reg.class {
                RegClass::GPR => match idx {
                    0..=7 => {
                        let names = [
                            ["al", "ax", "eax", "rax"],  // 0
                            ["cl", "cx", "ecx", "rcx"],  // 1
                            ["dl", "dx", "edx", "rdx"],  // 2
                            ["bl", "bx", "ebx", "rbx"],  // 3
                            ["spl", "sp", "esp", "rsp"], // 4
                            ["bpl", "bp", "ebp", "rbp"], // 5
                            ["sil", "si", "esi", "rsi"], // 6
                            ["dil", "di", "edi", "rdi"], // 7
                        ];
                        let width_idx = match width {
                            8 => {
                                if bit_offset == 8 && idx <= 3 {
                                    let high_names = ["ah", "ch", "dh", "bh"];
                                    return high_names[idx as usize].to_string();
                                }
                                0
                            }
                            16 => 1,
                            32 => 2,
                            64 => 3,
                            _ => 3,
                        };
                        names[idx as usize][width_idx].to_string()
                    }
                    8..=15 => {
                        let suffix = match width {
                            8 => "b",
                            16 => "w",
                            32 => "d",
                            64 => "",
                            _ => "",
                        };
                        format!("r{}{}", idx, suffix)
                    }
                    _ => format!("gpr{}", idx),
                },
                RegClass::Special => match idx {
                    0 => "rflags".to_string(),
                    1 => "rip".to_string(),
                    _ => format!("spec{}", idx),
                },
                RegClass::Vector => {
                    let prefix = match width {
                        512 => "zmm",
                        256 => "ymm",
                        _ => "xmm",
                    };
                    format!("{}{}", prefix, idx)
                }
                RegClass::Flags => {
                    if idx == 0 {
                        let reg = match width {
                            64 => "rflags",
                            32 => "eflags",
                            16 => "flags",
                            _ => unreachable!(),
                        };
                        reg.to_owned()
                    } else {
                        format!("mxcsr")
                    }
                }
                _ => format!("reg{}", idx),
            }
        }

        CpuArch::AArch64 | CpuArch::AArch32 => {
            let is_64 = matches!(arch, CpuArch::AArch64);

            match reg.class {
                RegClass::GPR => {
                    if is_64 {
                        if idx == 31 {
                            return if width == 32 {
                                "wzr".to_string()
                            } else {
                                "xzr".to_string()
                            };
                        }
                        let prefix = if width == 32 { "w" } else { "x" };
                        format!("{}{}", prefix, idx)
                    } else {
                        // ARM32 specific names for R13-R15 if treated as GPRs
                        match idx {
                            13 => "sp".to_string(),
                            14 => "lr".to_string(),
                            15 => "pc".to_string(),
                            _ => format!("r{}", idx),
                        }
                    }
                }
                RegClass::Float => {
                    // Scalar FP: b(8) h(16) s(32) d(64) q(128)
                    let prefix = match width {
                        8 => "b",
                        16 => "h",
                        32 => "s",
                        64 => "d",
                        128 => "q",
                        _ => "d",
                    };
                    format!("{}{}", prefix, idx)
                }
                RegClass::Vector => {
                    // NEON/AdvSIMD: "v" on AArch64, "q" on AArch32
                    let prefix = if is_64 { "v" } else { "q" };
                    format!("{}{}", prefix, idx)
                }
                RegClass::Special => {
                    if is_64 {
                        match idx {
                            31 => "sp".to_string(),
                            30 => "lr".to_string(),
                            32 => "pc".to_string(),
                            33 => "nzcv".to_string(),
                            _ => format!("spec{}", idx),
                        }
                    } else {
                        match idx {
                            13 => "sp".to_string(),
                            14 => "lr".to_string(),
                            15 => "pc".to_string(),
                            16 => "cpsr".to_string(),
                            _ => format!("spec{}", idx),
                        }
                    }
                }
                RegClass::ScalableVec => {
                    // SVE Z-registers: z0..z31
                    // width is the element size in bits; 0 means untyped (full vector).
                    let base = format!("z{}", idx);
                    match width {
                        8 => format!("{}.b", base),
                        16 => format!("{}.h", base),
                        32 => format!("{}.s", base),
                        64 => format!("{}.d", base),
                        128 => format!("{}.q", base),
                        _ => base, // width==0 → untyped, just "zN"
                    }
                }
                RegClass::Predicate => {
                    // SVE P-registers: p0..p15
                    // idx==16 is the FFR (First-Fault Register).
                    // merge/zero qualifier ("/m" or "/z") is call-site context,
                    // not stored on the register itself.
                    if idx == 16 {
                        "ffr".to_string()
                    } else {
                        format!("p{}", idx)
                    }
                }
                RegClass::Flags => {
                    if idx == 0 {
                        format!("{}", if width == 64 { "ncvz" } else { "cpsr" })
                    } else {
                        format!("{}", if width == 64 { "fpsr" } else { "fpscr" })
                    }
                }
            }
        }

        CpuArch::RiscV64 | CpuArch::RiscV32 => match reg.class {
            RegClass::GPR => match idx {
                0 => "zero".to_string(),
                1 => "ra".to_string(),
                2 => "sp".to_string(),
                8 => "fp".to_string(),
                10..=17 => format!("a{}", idx - 10),
                _ => format!("x{}", idx),
            },
            RegClass::Float => format!("f{}", idx),
            RegClass::Vector => format!("v{}", idx),
            RegClass::Flags => unreachable!("risc{} does not have flag register", width),
            _ => format!("x{}", idx),
        },

        CpuArch::Mips64 | CpuArch::Mips32 => match reg.class {
            RegClass::GPR => match idx {
                0 => "zero".to_string(),
                2..=3 => format!("v{}", idx - 2),
                4..=7 => format!("a{}", idx - 4),
                29 => "sp".to_string(),
                31 => "ra".to_string(),
                _ => format!("${}", idx),
            },
            RegClass::Float => format!("$f{}", idx),
            RegClass::Special => match idx {
                0 => "pc",
                1 => "hi",
                2 => "lo",
                _ => "spec",
            }
            .to_string(),
            RegClass::Flags => unreachable!("mips{} does not have flag register", width),
            _ => format!("${}", idx),
        },

        CpuArch::Wasm64 | CpuArch::Wasm32 => {
            if reg.class == RegClass::Flags {
                unreachable!("wasm{} does not have flag register", width)
            } else {
                format!("local{}", idx)
            }
        }

        _ => format!("reg{}", idx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_x86_64_symmetry() {
        let arch = CpuArch::X86_64;
        let cases = vec![
            ("rax", 0, 64),
            ("eax", 0, 32),
            ("al", 0, 8),
            ("r8", 8, 64),
            ("r8d", 8, 32),
            ("zmm0", 0, 512),
            ("ymm15", 15, 256),
        ];

        for (name, idx, width) in cases {
            let view = resolve_reg(arch, name).expect("Should resolve");
            assert_eq!(view.reg.index, idx);
            assert_eq!(view.width, width);
            assert_eq!(reg_to_string(arch, view), name);
        }
    }

    #[test]
    fn test_arm_aliasing() {
        let arch = CpuArch::AArch64;
        // Test that s0/d0/q0 all share index 0 but have different widths
        let s0 = resolve_reg(arch, "s0").unwrap();
        let d0 = resolve_reg(arch, "d0").unwrap();
        let q0 = resolve_reg(arch, "q0").unwrap();

        assert_eq!(s0.reg.index, 0);
        assert_eq!(d0.reg.index, 0);
        assert_eq!(q0.reg.index, 0);

        assert_eq!(s0.width, 32);
        assert_eq!(d0.width, 64);
        assert_eq!(q0.width, 128);
    }

    #[test]
    fn test_riscv_abi_names() {
        let arch = CpuArch::RiscV64;
        let sp = resolve_reg(arch, "sp").unwrap();
        assert_eq!(sp.reg.index, 2);
        assert_eq!(reg_to_string(arch, sp), "sp");

        let a0 = resolve_reg(arch, "a0").unwrap();
        assert_eq!(a0.reg.index, 10);
        assert_eq!(reg_to_string(arch, a0), "a0");
    }
}
