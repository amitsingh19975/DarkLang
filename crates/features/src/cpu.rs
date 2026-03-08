use once_cell::sync::Lazy;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuArch {
    X86_64,
    X86_32,
    ARM64,
    ARM32,
    AARCH64,
    ARMV7,
    RISCV64,
    RISCV32,
    MIPS64,
    MIPS32,
    PowerPC64,
    PowerPC32,
    WASM32,
    WASM64,
    Unknown,
}

impl CpuArch {
    /// Get the current CPU architecture at compile time
    pub const fn current() -> Self {
        #[cfg(target_arch = "x86_64")]
        return CpuArch::X86_64;

        #[cfg(target_arch = "x86")]
        return CpuArch::X86_32;

        #[cfg(target_arch = "aarch64")]
        return CpuArch::ARM64;

        #[cfg(target_arch = "arm")]
        return CpuArch::ARM32;

        #[cfg(target_arch = "riscv64")]
        return CpuArch::RISCV64;

        #[cfg(target_arch = "riscv32")]
        return CpuArch::RISCV32;

        #[cfg(target_arch = "mips64")]
        return CpuArch::MIPS64;

        #[cfg(target_arch = "mips")]
        return CpuArch::MIPS32;

        #[cfg(target_arch = "powerpc64")]
        return CpuArch::PowerPC64;

        #[cfg(target_arch = "powerpc")]
        return CpuArch::PowerPC32;

        #[cfg(target_arch = "wasm32")]
        return CpuArch::WASM32;

        #[cfg(target_arch = "wasm64")]
        return CpuArch::WASM64;

        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "mips64",
            target_arch = "mips",
            target_arch = "powerpc64",
            target_arch = "powerpc",
            target_arch = "wasm32",
            target_arch = "wasm64",
        )))]
        return CpuArch::Unknown;
    }

    /// Parse CPU architecture from string
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "x86_64" | "x86-64" | "amd64" => Some(CpuArch::X86_64),
            "x86_32" | "x86" | "i686" | "i386" => Some(CpuArch::X86_32),
            "arm64" | "aarch64" => Some(CpuArch::ARM64),
            "arm32" | "arm" | "armv7" => Some(CpuArch::ARM32),
            "riscv64" => Some(CpuArch::RISCV64),
            "riscv32" => Some(CpuArch::RISCV32),
            "mips64" => Some(CpuArch::MIPS64),
            "mips32" | "mips" => Some(CpuArch::MIPS32),
            "powerpc64" | "ppc64" => Some(CpuArch::PowerPC64),
            "powerpc" | "ppc" => Some(CpuArch::PowerPC32),
            "wasm32" => Some(CpuArch::WASM32),
            "wasm64" => Some(CpuArch::WASM64),
            _ => None,
        }
    }

    /// Check if this matches the current architecture
    pub fn is_current(self) -> bool {
        self == Self::current()
    }
}

impl std::fmt::Display for CpuArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CpuArch::X86_64 => write!(f, "x86_64"),
            CpuArch::X86_32 => write!(f, "x86_32"),
            CpuArch::ARM64 | CpuArch::AARCH64 => write!(f, "arm64"),
            CpuArch::ARM32 | CpuArch::ARMV7 => write!(f, "arm32"),
            CpuArch::RISCV64 => write!(f, "riscv64"),
            CpuArch::RISCV32 => write!(f, "riscv32"),
            CpuArch::MIPS64 => write!(f, "mips64"),
            CpuArch::MIPS32 => write!(f, "mips32"),
            CpuArch::PowerPC64 => write!(f, "powerpc64"),
            CpuArch::PowerPC32 => write!(f, "powerpc32"),
            CpuArch::WASM32 => write!(f, "wasm32"),
            CpuArch::WASM64 => write!(f, "wasm64"),
            CpuArch::Unknown => write!(f, "unknown"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_current_arch() {
        let arch = CpuArch::current();
        println!("Current architecture: {}", arch);
        assert!(arch.is_current());
    }

    #[test]
    fn test_parse_arch() {
        assert_eq!(CpuArch::from_str("x86_64"), Some(CpuArch::X86_64));
        assert_eq!(CpuArch::from_str("amd64"), Some(CpuArch::X86_64));
        assert_eq!(CpuArch::from_str("arm64"), Some(CpuArch::ARM64));
        assert_eq!(CpuArch::from_str("aarch64"), Some(CpuArch::ARM64));
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuVersion {
    // x86/x86-64: Family, Model, Stepping
    X86FamilyModel {
        family: u32,
        model: u32,
        stepping: u32,
    },

    // x86 Microarchitectures (Intel)
    X86_Nehalem,     // Family 6, Model 26
    X86_SandyBridge, // Family 6, Model 42
    X86_IvyBridge,   // Family 6, Model 58
    X86_Haswell,     // Family 6, Model 60
    X86_Broadwell,   // Family 6, Model 61
    X86_Skylake,     // Family 6, Model 78/94
    X86_KabyLake,    // Family 6, Model 142/158
    X86_CoffeeLake,  // Family 6, Model 142/158 (stepping differs)
    X86_CometLake,   // Family 6, Model 165/166
    X86_IceLake,     // Family 6, Model 126
    X86_TigerLake,   // Family 6, Model 140/141
    X86_AlderLake,   // Family 6, Model 151/154
    X86_RaptorLake,  // Family 6, Model 183/191

    // x86 Microarchitectures (AMD)
    X86_Bulldozer,   // Family 21
    X86_Piledriver,  // Family 21
    X86_Steamroller, // Family 21
    X86_Excavator,   // Family 21
    X86_Zen,         // Family 23, Model 1
    X86_ZenPlus,     // Family 23, Model 8
    X86_Zen2,        // Family 23, Model 49/113
    X86_Zen3,        // Family 25, Model 33/80
    X86_Zen4,        // Family 25, Model 97/104

    // ARM versions (ARMv7, ARMv8.0, ARMv8.1, ARMv8.2, etc.)
    ArmV7,
    ArmV8_0,
    ArmV8_1,
    ArmV8_2,
    ArmV8_3,
    ArmV8_4,
    ArmV8_5,
    ArmV8_6,
    ArmV8_7,
    ArmV8_8,
    ArmV8_9,
    ArmV9_0,
    ArmV9_1,
    ArmV9_2,
    ArmV9_3,

    // RISC-V versions
    RiscV1_0,
    RiscV2_0,

    Unknown,
}

impl CpuVersion {
    /// Parse CPU version from string
    pub fn from_str(s: &str) -> Option<Self> {
        let s_lower = s.to_lowercase().replace(".", "_").replace("-", "_");

        match s_lower.as_str() {
            // ARM versions
            "armv7" => Some(CpuVersion::ArmV7),
            "armv8" | "armv8_0" => Some(CpuVersion::ArmV8_0),
            "armv8_1" => Some(CpuVersion::ArmV8_1),
            "armv8_2" => Some(CpuVersion::ArmV8_2),
            "armv8_3" => Some(CpuVersion::ArmV8_3),
            "armv8_4" => Some(CpuVersion::ArmV8_4),
            "armv8_5" => Some(CpuVersion::ArmV8_5),
            "armv8_6" => Some(CpuVersion::ArmV8_6),
            "armv8_7" => Some(CpuVersion::ArmV8_7),
            "armv8_8" => Some(CpuVersion::ArmV8_8),
            "armv8_9" => Some(CpuVersion::ArmV8_9),
            "armv9" | "armv9_0" => Some(CpuVersion::ArmV9_0),
            "armv9_1" => Some(CpuVersion::ArmV9_1),
            "armv9_2" => Some(CpuVersion::ArmV9_2),
            "armv9_3" => Some(CpuVersion::ArmV9_3),

            // Intel microarchitectures
            "nehalem" => Some(CpuVersion::X86_Nehalem),
            "sandybridge" | "sandy_bridge" => Some(CpuVersion::X86_SandyBridge),
            "ivybridge" | "ivy_bridge" => Some(CpuVersion::X86_IvyBridge),
            "haswell" => Some(CpuVersion::X86_Haswell),
            "broadwell" => Some(CpuVersion::X86_Broadwell),
            "skylake" => Some(CpuVersion::X86_Skylake),
            "kabylake" | "kaby_lake" => Some(CpuVersion::X86_KabyLake),
            "coffeelake" | "coffee_lake" => Some(CpuVersion::X86_CoffeeLake),
            "cometlake" | "comet_lake" => Some(CpuVersion::X86_CometLake),
            "icelake" | "ice_lake" => Some(CpuVersion::X86_IceLake),
            "tigerlake" | "tiger_lake" => Some(CpuVersion::X86_TigerLake),
            "alderlake" | "alder_lake" => Some(CpuVersion::X86_AlderLake),
            "raptorlake" | "raptor_lake" => Some(CpuVersion::X86_RaptorLake),

            // AMD microarchitectures
            "bulldozer" => Some(CpuVersion::X86_Bulldozer),
            "piledriver" => Some(CpuVersion::X86_Piledriver),
            "steamroller" => Some(CpuVersion::X86_Steamroller),
            "excavator" => Some(CpuVersion::X86_Excavator),
            "zen" | "zen1" => Some(CpuVersion::X86_Zen),
            "zen+" | "zenplus" | "zen_plus" => Some(CpuVersion::X86_ZenPlus),
            "zen2" | "zen_2" => Some(CpuVersion::X86_Zen2),
            "zen3" | "zen_3" => Some(CpuVersion::X86_Zen3),
            "zen4" | "zen_4" => Some(CpuVersion::X86_Zen4),

            // RISC-V versions
            "riscv1_0" | "riscv_1_0" => Some(CpuVersion::RiscV1_0),
            "riscv2_0" | "riscv_2_0" => Some(CpuVersion::RiscV2_0),

            _ => {
                // Try to parse family_model format: "family6_model142"
                Self::parse_x86_family_model(&s_lower)
            }
        }
    }

    /// Parse x86 family/model string like "family6_model142" or "f6m142"
    fn parse_x86_family_model(s: &str) -> Option<Self> {
        // Try format: "family6_model142"
        if let Some(rest) = s.strip_prefix("family") {
            if let Some(model_pos) = rest.find("_model") {
                let family_str = &rest[..model_pos];
                let model_str = &rest[model_pos + 6..]; // "_model" is 6 chars

                if let (Ok(family), Ok(model)) = (family_str.parse(), model_str.parse()) {
                    return Some(CpuVersion::X86FamilyModel {
                        family,
                        model,
                        stepping: 0,
                    });
                }
            }
        }

        // Try compact format: "f6m142" or "f6m142s3"
        if s.starts_with('f') {
            let s = &s[1..]; // Skip 'f'
            if let Some(m_pos) = s.find('m') {
                let family_str = &s[..m_pos];
                let rest = &s[m_pos + 1..]; // Skip 'm'

                let (model_str, stepping_str) = if let Some(s_pos) = rest.find('s') {
                    (&rest[..s_pos], Some(&rest[s_pos + 1..]))
                } else {
                    (rest, None)
                };

                if let Ok(family) = family_str.parse() {
                    if let Ok(model) = model_str.parse() {
                        let stepping = stepping_str.and_then(|s| s.parse().ok()).unwrap_or(0);

                        return Some(CpuVersion::X86FamilyModel {
                            family,
                            model,
                            stepping,
                        });
                    }
                }
            }
        }

        None
    }

    /// Create from x86 family, model, stepping
    pub fn from_x86_fms(family: u32, model: u32, stepping: u32) -> Self {
        // Map to known microarchitectures
        match (family, model) {
            // Intel processors
            (6, 26) => CpuVersion::X86_Nehalem,
            (6, 42) => CpuVersion::X86_SandyBridge,
            (6, 58) => CpuVersion::X86_IvyBridge,
            (6, 60) | (6, 69) | (6, 70) => CpuVersion::X86_Haswell,
            (6, 61) | (6, 71) => CpuVersion::X86_Broadwell,
            (6, 78) | (6, 94) => CpuVersion::X86_Skylake,
            (6, 142) | (6, 158) if stepping <= 9 => CpuVersion::X86_KabyLake,
            (6, 142) | (6, 158) if stepping >= 10 => CpuVersion::X86_CoffeeLake,
            (6, 165) | (6, 166) => CpuVersion::X86_CometLake,
            (6, 126) => CpuVersion::X86_IceLake,
            (6, 140) | (6, 141) => CpuVersion::X86_TigerLake,
            (6, 151) | (6, 154) => CpuVersion::X86_AlderLake,
            (6, 183) | (6, 191) => CpuVersion::X86_RaptorLake,

            // AMD processors
            (21, _) => CpuVersion::X86_Bulldozer, // Simplified, could be more specific
            (23, 1) => CpuVersion::X86_Zen,
            (23, 8) => CpuVersion::X86_ZenPlus,
            (23, 49) | (23, 113) => CpuVersion::X86_Zen2,
            (25, 33) | (25, 80) => CpuVersion::X86_Zen3,
            (25, 97) | (25, 104) => CpuVersion::X86_Zen4,

            // Unknown - return raw family/model
            (f, m) => CpuVersion::X86FamilyModel {
                family: f,
                model: m,
                stepping,
            },
        }
    }

    /// Check if current CPU meets this version requirement
    pub fn is_supported(&self) -> bool {
        let current = Self::detect();
        self.is_compatible_with(&current)
    }

    /// Check if this version is compatible with another version
    pub fn is_compatible_with(&self, other: &CpuVersion) -> bool {
        match (self, other) {
            // ARM compatibility - newer versions support older features
            (CpuVersion::ArmV8_0, arm)
                if matches!(
                    arm,
                    CpuVersion::ArmV8_0
                        | CpuVersion::ArmV8_1
                        | CpuVersion::ArmV8_2
                        | CpuVersion::ArmV8_3
                        | CpuVersion::ArmV8_4
                        | CpuVersion::ArmV8_5
                        | CpuVersion::ArmV8_6
                        | CpuVersion::ArmV8_7
                        | CpuVersion::ArmV8_8
                        | CpuVersion::ArmV8_9
                        | CpuVersion::ArmV9_0
                        | CpuVersion::ArmV9_1
                        | CpuVersion::ArmV9_2
                        | CpuVersion::ArmV9_3
                ) =>
            {
                true
            }

            (CpuVersion::ArmV8_1, arm)
                if matches!(
                    arm,
                    CpuVersion::ArmV8_1
                        | CpuVersion::ArmV8_2
                        | CpuVersion::ArmV8_3
                        | CpuVersion::ArmV8_4
                        | CpuVersion::ArmV8_5
                        | CpuVersion::ArmV8_6
                        | CpuVersion::ArmV8_7
                        | CpuVersion::ArmV8_8
                        | CpuVersion::ArmV8_9
                        | CpuVersion::ArmV9_0
                        | CpuVersion::ArmV9_1
                        | CpuVersion::ArmV9_2
                        | CpuVersion::ArmV9_3
                ) =>
            {
                true
            }

            (CpuVersion::ArmV8_2, arm)
                if matches!(
                    arm,
                    CpuVersion::ArmV8_2
                        | CpuVersion::ArmV8_3
                        | CpuVersion::ArmV8_4
                        | CpuVersion::ArmV8_5
                        | CpuVersion::ArmV8_6
                        | CpuVersion::ArmV8_7
                        | CpuVersion::ArmV8_8
                        | CpuVersion::ArmV8_9
                        | CpuVersion::ArmV9_0
                        | CpuVersion::ArmV9_1
                        | CpuVersion::ArmV9_2
                        | CpuVersion::ArmV9_3
                ) =>
            {
                true
            }

            // x86 microarchitecture compatibility
            // Haswell or newer
            (CpuVersion::X86_Haswell, x86)
                if matches!(
                    x86,
                    CpuVersion::X86_Haswell
                        | CpuVersion::X86_Broadwell
                        | CpuVersion::X86_Skylake
                        | CpuVersion::X86_KabyLake
                        | CpuVersion::X86_CoffeeLake
                        | CpuVersion::X86_CometLake
                        | CpuVersion::X86_IceLake
                        | CpuVersion::X86_TigerLake
                        | CpuVersion::X86_AlderLake
                        | CpuVersion::X86_RaptorLake
                ) =>
            {
                true
            }

            // Skylake or newer
            (CpuVersion::X86_Skylake, x86)
                if matches!(
                    x86,
                    CpuVersion::X86_Skylake
                        | CpuVersion::X86_KabyLake
                        | CpuVersion::X86_CoffeeLake
                        | CpuVersion::X86_CometLake
                        | CpuVersion::X86_IceLake
                        | CpuVersion::X86_TigerLake
                        | CpuVersion::X86_AlderLake
                        | CpuVersion::X86_RaptorLake
                ) =>
            {
                true
            }

            // AMD Zen or newer
            (CpuVersion::X86_Zen, x86)
                if matches!(
                    x86,
                    CpuVersion::X86_Zen
                        | CpuVersion::X86_ZenPlus
                        | CpuVersion::X86_Zen2
                        | CpuVersion::X86_Zen3
                        | CpuVersion::X86_Zen4
                ) =>
            {
                true
            }

            (CpuVersion::X86_Zen2, x86)
                if matches!(
                    x86,
                    CpuVersion::X86_Zen2 | CpuVersion::X86_Zen3 | CpuVersion::X86_Zen4
                ) =>
            {
                true
            }

            // x86 family/model comparison
            (
                CpuVersion::X86FamilyModel {
                    family: f1,
                    model: m1,
                    ..
                },
                CpuVersion::X86FamilyModel {
                    family: f2,
                    model: m2,
                    ..
                },
            ) => {
                // Same family and model or newer
                (*f1, *m1) <= (*f2, *m2)
            }

            // Exact match for same version
            (a, b) if a == b => true,

            _ => false,
        }
    }

    /// Detect current CPU version
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            Self::detect_x86()
        }

        #[cfg(target_arch = "aarch64")]
        {
            Self::detect_arm64()
        }

        #[cfg(target_arch = "arm")]
        {
            Self::detect_arm32()
        }

        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm",
        )))]
        {
            CpuVersion::Unknown
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn detect_x86() -> Self {
        use raw_cpuid::CpuId;

        let cpuid = CpuId::new();

        if let Some(info) = cpuid.get_feature_info() {
            CpuVersion::X86FamilyModel {
                family: info.family_id() as u32,
                model: info.model_id() as u32,
                stepping: info.stepping_id() as u32,
            }
        } else {
            CpuVersion::Unknown
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn detect_arm64() -> Self {
        // Read ID_AA64ISAR0_EL1 and ID_AA64ISAR1_EL1 to determine ARM version

        #[cfg(target_os = "macos")]
        {
            // Apple Silicon detection
            use std::process::Command;

            // Try to get CPU info from sysctl
            if let Ok(output) = Command::new("sysctl")
                .arg("-n")
                .arg("machdep.cpu.brand_string")
                .output()
            {
                if let Ok(brand) = String::from_utf8(output.stdout) {
                    let brand_lower = brand.to_lowercase();

                    // Apple M1/M2/M3/M4 are ARMv8.4-A or later
                    if brand_lower.contains("apple m") {
                        // M1: ARMv8.5-A
                        // M2: ARMv8.6-A
                        // M3: ARMv8.6-A (with more features)
                        // M4: ARMv8.7-A or ARMv9

                        if brand_lower.contains("m4") {
                            return CpuVersion::ArmV9_0;
                        } else if brand_lower.contains("m3") {
                            return CpuVersion::ArmV8_6;
                        } else if brand_lower.contains("m2") {
                            return CpuVersion::ArmV8_6;
                        } else if brand_lower.contains("m1") {
                            return CpuVersion::ArmV8_5;
                        }
                    }
                }
            }

            // Default for ARM64 macOS
            CpuVersion::ArmV8_5
        }

        #[cfg(target_os = "linux")]
        {
            use std::fs;

            // Try to read /proc/cpuinfo
            if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
                for line in cpuinfo.lines() {
                    if line.starts_with("CPU architecture:") {
                        if let Some(arch) = line.split(':').nth(1) {
                            let arch_trimmed = arch.trim();
                            if arch_trimmed == "8" || arch_trimmed.starts_with("8.") {
                                // Parse 8.x version
                                if let Some(minor) = arch_trimmed.strip_prefix("8.") {
                                    return match minor.chars().next() {
                                        Some('0') => CpuVersion::ArmV8_0,
                                        Some('1') => CpuVersion::ArmV8_1,
                                        Some('2') => CpuVersion::ArmV8_2,
                                        Some('3') => CpuVersion::ArmV8_3,
                                        Some('4') => CpuVersion::ArmV8_4,
                                        Some('5') => CpuVersion::ArmV8_5,
                                        Some('6') => CpuVersion::ArmV8_6,
                                        Some('7') => CpuVersion::ArmV8_7,
                                        Some('8') => CpuVersion::ArmV8_8,
                                        Some('9') => CpuVersion::ArmV8_9,
                                        _ => CpuVersion::ArmV8_0,
                                    };
                                }
                                return CpuVersion::ArmV8_0;
                            }
                        }
                    }
                }
            }

            // Default for ARM64 Linux
            CpuVersion::ArmV8_0
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            CpuVersion::ArmV8_0
        }
    }

    #[cfg(target_arch = "arm")]
    fn detect_arm32() -> Self {
        CpuVersion::ArmV7
    }
}

impl std::fmt::Display for CpuVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CpuVersion::X86FamilyModel {
                family,
                model,
                stepping,
            } => {
                write!(
                    f,
                    "x86 Family {}, Model {}, Stepping {}",
                    family, model, stepping
                )
            }

            // Intel
            CpuVersion::X86_Nehalem => write!(f, "Intel Nehalem"),
            CpuVersion::X86_SandyBridge => write!(f, "Intel Sandy Bridge"),
            CpuVersion::X86_IvyBridge => write!(f, "Intel Ivy Bridge"),
            CpuVersion::X86_Haswell => write!(f, "Intel Haswell"),
            CpuVersion::X86_Broadwell => write!(f, "Intel Broadwell"),
            CpuVersion::X86_Skylake => write!(f, "Intel Skylake"),
            CpuVersion::X86_KabyLake => write!(f, "Intel Kaby Lake"),
            CpuVersion::X86_CoffeeLake => write!(f, "Intel Coffee Lake"),
            CpuVersion::X86_CometLake => write!(f, "Intel Comet Lake"),
            CpuVersion::X86_IceLake => write!(f, "Intel Ice Lake"),
            CpuVersion::X86_TigerLake => write!(f, "Intel Tiger Lake"),
            CpuVersion::X86_AlderLake => write!(f, "Intel Alder Lake"),
            CpuVersion::X86_RaptorLake => write!(f, "Intel Raptor Lake"),

            // AMD
            CpuVersion::X86_Bulldozer => write!(f, "AMD Bulldozer"),
            CpuVersion::X86_Piledriver => write!(f, "AMD Piledriver"),
            CpuVersion::X86_Steamroller => write!(f, "AMD Steamroller"),
            CpuVersion::X86_Excavator => write!(f, "AMD Excavator"),
            CpuVersion::X86_Zen => write!(f, "AMD Zen"),
            CpuVersion::X86_ZenPlus => write!(f, "AMD Zen+"),
            CpuVersion::X86_Zen2 => write!(f, "AMD Zen 2"),
            CpuVersion::X86_Zen3 => write!(f, "AMD Zen 3"),
            CpuVersion::X86_Zen4 => write!(f, "AMD Zen 4"),

            // ARM
            CpuVersion::ArmV7 => write!(f, "ARMv7"),
            CpuVersion::ArmV8_0 => write!(f, "ARMv8.0"),
            CpuVersion::ArmV8_1 => write!(f, "ARMv8.1"),
            CpuVersion::ArmV8_2 => write!(f, "ARMv8.2"),
            CpuVersion::ArmV8_3 => write!(f, "ARMv8.3"),
            CpuVersion::ArmV8_4 => write!(f, "ARMv8.4"),
            CpuVersion::ArmV8_5 => write!(f, "ARMv8.5"),
            CpuVersion::ArmV8_6 => write!(f, "ARMv8.6"),
            CpuVersion::ArmV8_7 => write!(f, "ARMv8.7"),
            CpuVersion::ArmV8_8 => write!(f, "ARMv8.8"),
            CpuVersion::ArmV8_9 => write!(f, "ARMv8.9"),
            CpuVersion::ArmV9_0 => write!(f, "ARMv9.0"),
            CpuVersion::ArmV9_1 => write!(f, "ARMv9.1"),
            CpuVersion::ArmV9_2 => write!(f, "ARMv9.2"),
            CpuVersion::ArmV9_3 => write!(f, "ARMv9.3"),

            // RISC-V
            CpuVersion::RiscV1_0 => write!(f, "RISC-V 1.0"),
            CpuVersion::RiscV2_0 => write!(f, "RISC-V 2.0"),

            CpuVersion::Unknown => write!(f, "Unknown"),
        }
    }
}

// Cached CPU version
static CPU_VERSION: Lazy<CpuVersion> = Lazy::new(|| CpuVersion::detect());

/// Get the detected CPU version (cached)
pub fn get_cpu_version() -> &'static CpuVersion {
    &CPU_VERSION
}

/// Default fallback for modern architectures if detection fails.
const DEFAULT_CACHE_LINE: usize = 64;

static CACHE_LINE_SIZE: Lazy<usize> = Lazy::new(|| {
    #[cfg(target_os = "macos")]
    {
        // On macOS (Apple Silicon/Intel), sysctlbyname provides the authoritative answer.
        use std::mem;
        use std::ptr;
        let mut line_size: usize = 0;
        let mut size = mem::size_of::<usize>();
        unsafe {
            let name = std::ffi::CString::new("hw.cachelinesize").unwrap();
            if libc::sysctlbyname(
                name.as_ptr(),
                &mut line_size as *mut _ as *mut _,
                &mut size,
                ptr::null_mut(),
                0,
            ) == 0
            {
                return line_size;
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        // On Linux, we check the sysconf API.
        let val = unsafe { libc::sysconf(libc::_SC_LEVEL1_DCACHE_LINESIZE) };
        if val > 0 {
            return val as usize;
        }
    }

    #[cfg(target_os = "windows")]
    {
        // Windows requires iterating over Logical Processor Information.
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformation, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        };
        unsafe {
            let mut needed_len = 0;
            GetLogicalProcessorInformation(ptr::null_mut(), &mut needed_len);
            let mut buffer = vec![
                mem::zeroed::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
                needed_len as usize
                    / mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>()
            ];
            if GetLogicalProcessorInformation(buffer.as_mut_ptr(), &mut needed_len) != 0 {
                for info in buffer {
                    if info.Relationship == RelationCache && info.Anonymous.Cache.Level == 1 {
                        return info.Anonymous.Cache.LineSize as usize;
                    }
                }
            }
        }
    }

    // Fallback logic for specialized architectures
    match CpuArch::current() {
        CpuArch::ARM64 | CpuArch::AARCH64 => {
            // Apple M4 is 128 bytes, but M1-M3 and most server chips are 128.
            // However, 64 is the safe minimum for alignment.
            128
        }
        _ => DEFAULT_CACHE_LINE,
    }
});

/// Returns the detected L1 Data Cache line size in bytes.
pub fn get_cache_line_size() -> usize {
    *CACHE_LINE_SIZE
}
