#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Abi {
    SysV,      // System V (Linux, BSD, macOS)
    Microsoft, // Microsoft x64 (Windows)
    AAPCS,     // ARM AAPCS
    EABI,      // Embedded ABI
    Unknown,
}

impl Abi {
    pub const fn current() -> Self {
        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        return Abi::Microsoft;

        #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
        return Abi::SysV;

        #[cfg(target_arch = "aarch64")]
        return Abi::AAPCS;

        #[cfg(target_arch = "arm")]
        return Abi::EABI;

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm",)))]
        return Abi::Unknown;
    }

    pub fn from_str(s: &str) -> Option<Self> {
        crate::with_lower(s, |s| match s {
            "sysv" | "systemv" => Some(Abi::SysV),
            "ms" | "microsoft" | "msabi" => Some(Abi::Microsoft),
            "aapcs" => Some(Abi::AAPCS),
            "eabi" => Some(Abi::EABI),
            _ => None,
        })
    }

    /// The ABI of a target: what its architecture and system use for calls.
    pub fn for_target(target: &crate::triple::TargetTriple) -> Self {
        use crate::{cpu::CpuArch, os::OperatingSystem};
        match target.arch {
            CpuArch::X86_64 if target.os == OperatingSystem::Windows => Abi::Microsoft,
            CpuArch::X86_64 => Abi::SysV,
            CpuArch::AArch64 | CpuArch::AArch64Be | CpuArch::Arm64_32 => Abi::AAPCS,
            CpuArch::AArch32 | CpuArch::AArch32Be => Abi::EABI,
            _ => Abi::Unknown,
        }
    }

    pub fn is_current(self) -> bool {
        self == Self::current()
    }
}

impl std::fmt::Display for Abi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Abi::SysV => write!(f, "sysv"),
            Abi::Microsoft => write!(f, "microsoft"),
            Abi::AAPCS => write!(f, "aapcs"),
            Abi::EABI => write!(f, "eabi"),
            Abi::Unknown => write!(f, "unknown"),
        }
    }
}
