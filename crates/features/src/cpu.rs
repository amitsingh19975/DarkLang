use once_cell::sync::Lazy;

// =============================================================================
// CPU ARCH
// =============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuArch {
    X86_64,
    X86_32,
    AArch64, // ARM64 / ARMv8+ 64-bit
    AArch32, // ARMv7 / Thumb2 32-bit
    RiscV64,
    RiscV32,
    Mips64,
    Mips32,
    Ppc64,
    Ppc32,
    Wasm32,
    Wasm64,
    Unknown,
    // Appended after `Unknown` so existing `target_id` values stay put.
    Sparc32,
    Sparc64,
    SystemZ,
    Avr,
    Msp430,
    Hexagon,
    Bpf,
    Lanai,
    XCore,
    Ve,
    LoongArch32,
    LoongArch64,
    Nvptx32,
    Nvptx64,
    Spirv32,
    Spirv64,
    Amdgcn,
    /// Big-endian AArch64 (`aarch64_be`).
    AArch64Be,
    /// Big-endian ARM (`armeb`).
    AArch32Be,
    /// AArch64 with 32-bit pointers (`arm64_32`, watchOS).
    Arm64_32,
    /// Apple's GPU intermediate representation for Metal (`air64-apple-macosx`).
    Air32,
    Air64,
}

impl CpuArch {
    pub const fn current() -> Self {
        #[cfg(target_arch = "x86_64")]
        return CpuArch::X86_64;
        #[cfg(target_arch = "x86")]
        return CpuArch::X86_32;
        #[cfg(target_arch = "aarch64")]
        return CpuArch::AArch64;
        #[cfg(target_arch = "arm")]
        return CpuArch::AArch32;
        #[cfg(target_arch = "riscv64")]
        return CpuArch::RiscV64;
        #[cfg(target_arch = "riscv32")]
        return CpuArch::RiscV32;
        #[cfg(target_arch = "mips64")]
        return CpuArch::Mips64;
        #[cfg(target_arch = "mips")]
        return CpuArch::Mips32;
        #[cfg(target_arch = "powerpc64")]
        return CpuArch::Ppc64;
        #[cfg(target_arch = "powerpc")]
        return CpuArch::Ppc32;
        #[cfg(target_arch = "wasm32")]
        return CpuArch::Wasm32;
        #[cfg(target_arch = "wasm64")]
        return CpuArch::Wasm64;
        #[cfg(target_arch = "s390x")]
        return CpuArch::SystemZ;
        #[cfg(target_arch = "sparc64")]
        return CpuArch::Sparc64;
        #[cfg(target_arch = "sparc")]
        return CpuArch::Sparc32;
        #[cfg(target_arch = "loongarch64")]
        return CpuArch::LoongArch64;
        #[cfg(target_arch = "loongarch32")]
        return CpuArch::LoongArch32;
        #[cfg(target_arch = "hexagon")]
        return CpuArch::Hexagon;
        #[cfg(target_arch = "bpf")]
        return CpuArch::Bpf;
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
            target_arch = "s390x",
            target_arch = "sparc64",
            target_arch = "sparc",
            target_arch = "loongarch64",
            target_arch = "loongarch32",
            target_arch = "hexagon",
            target_arch = "bpf",
        )))]
        return CpuArch::Unknown;
    }

    pub fn from_str(s: &str) -> Option<Self> {
        crate::with_lower(s, |s| match s {
            "x86_64" | "x86-64" | "amd64" => Some(CpuArch::X86_64),
            "x86_32" | "x86" | "i686" | "i386" => Some(CpuArch::X86_32),
            "aarch64" | "arm64" => Some(CpuArch::AArch64),
            "aarch32" | "arm32" | "arm" | "armv7" => Some(CpuArch::AArch32),
            "riscv64" => Some(CpuArch::RiscV64),
            "riscv32" => Some(CpuArch::RiscV32),
            "mips64" => Some(CpuArch::Mips64),
            "mips32" | "mips" => Some(CpuArch::Mips32),
            "powerpc64" | "ppc64" => Some(CpuArch::Ppc64),
            "powerpc" | "ppc" | "ppc32" => Some(CpuArch::Ppc32),
            "wasm32" => Some(CpuArch::Wasm32),
            "wasm64" => Some(CpuArch::Wasm64),
            "sparc" | "sparc32" => Some(CpuArch::Sparc32),
            "sparc64" | "sparcv9" => Some(CpuArch::Sparc64),
            "s390x" | "systemz" => Some(CpuArch::SystemZ),
            "avr" => Some(CpuArch::Avr),
            "msp430" => Some(CpuArch::Msp430),
            "hexagon" => Some(CpuArch::Hexagon),
            "bpf" | "bpfel" => Some(CpuArch::Bpf),
            "lanai" => Some(CpuArch::Lanai),
            "xcore" => Some(CpuArch::XCore),
            "ve" => Some(CpuArch::Ve),
            "loongarch32" => Some(CpuArch::LoongArch32),
            "loongarch64" => Some(CpuArch::LoongArch64),
            "nvptx" | "nvptx32" => Some(CpuArch::Nvptx32),
            "nvptx64" => Some(CpuArch::Nvptx64),
            "spirv32" => Some(CpuArch::Spirv32),
            "spirv64" => Some(CpuArch::Spirv64),
            "amdgcn" | "amdgpu" => Some(CpuArch::Amdgcn),
            "aarch64_be" | "arm64_be" => Some(CpuArch::AArch64Be),
            "armeb" | "armv7eb" | "thumbeb" => Some(CpuArch::AArch32Be),
            "arm64_32" | "aarch64_32" => Some(CpuArch::Arm64_32),
            "air" | "air32" => Some(CpuArch::Air32),
            "air64" => Some(CpuArch::Air64),
            _ => None,
        })
    }

    pub fn is_current(self) -> bool {
        self == Self::current()
    }

    /// The architecture component of an LLVM triple (`aarch64`, `i686`, `powerpc64`, …).
    pub const fn llvm_name(self) -> &'static str {
        use CpuArch::*;
        match self {
            X86_64 => "x86_64",
            X86_32 => "i686",
            AArch64 => "aarch64",
            AArch32 => "armv7",
            RiscV64 => "riscv64",
            RiscV32 => "riscv32",
            Mips64 => "mips64",
            Mips32 => "mips",
            Ppc64 => "powerpc64",
            Ppc32 => "powerpc",
            Wasm32 => "wasm32",
            Wasm64 => "wasm64",
            Unknown => "unknown",
            Sparc32 => "sparc",
            Sparc64 => "sparcv9",
            SystemZ => "s390x",
            Avr => "avr",
            Msp430 => "msp430",
            Hexagon => "hexagon",
            Bpf => "bpfel",
            Lanai => "lanai",
            XCore => "xcore",
            Ve => "ve",
            LoongArch32 => "loongarch32",
            LoongArch64 => "loongarch64",
            Nvptx32 => "nvptx",
            Nvptx64 => "nvptx64",
            Spirv32 => "spirv32",
            Spirv64 => "spirv64",
            Amdgcn => "amdgcn",
            AArch64Be => "aarch64_be",
            AArch32Be => "armeb",
            Arm64_32 => "arm64_32",
            Air32 => "air",
            Air64 => "air64",
        }
    }

    /// Widest integer the target keeps in a register pair or a register (what a backend can
    /// treat as one machine operation).
    pub const fn max_native_int_bits(self) -> u32 {
        use CpuArch::*;
        match self {
            X86_64 | AArch64 => 128,
            Unknown => 0,
            Avr | Msp430 => 16,
            _ => 64,
        }
    }

    /// Architecture width in bits (`0` for `Unknown`).
    pub const fn bits(self) -> u32 {
        use CpuArch::*;
        match self {
            X86_64 | AArch64 | RiscV64 | Mips64 | Ppc64 | Wasm64 | Sparc64 | SystemZ | Bpf | Ve
            | LoongArch64 | Nvptx64 | Spirv64 | Amdgcn | AArch64Be | Air64 => 64,
            X86_32 | AArch32 | RiscV32 | Mips32 | Ppc32 | Wasm32 | Sparc32 | Hexagon | Lanai
            | XCore | LoongArch32 | Nvptx32 | Spirv32 | AArch32Be | Arm64_32 | Air32 => 32,
            Avr | Msp430 => 16,
            Unknown => 0,
        }
    }

    /// The largest alignment, in bytes, the C ABI gives a scalar or a 16-byte vector: SystemZ aligns `i128`, `f128` and 16-byte vectors to 8
    /// (LLVM's `f128:64`, `v128:64`, and no rule for `i128`); the rest go up to 16.
    pub const fn max_align(self) -> u64 {
        match self {
            CpuArch::SystemZ => 8,
            _ => 16,
        }
    }

    /// Pointer size in bytes for this arch.
    pub const fn pointer_size(self) -> usize {
        (self.bits() / 8) as usize
    }

    /// Default byte order. MIPS, PowerPC, SPARC, SystemZ and Lanai default big-endian; the rest little (`AArch64Be` and
    /// `AArch32Be` are their own architectures). The little endian variants of the big endian ones (`powerpc64le`, `mipsel`) are
    /// told by the triple: use `TargetTriple::is_little_endian`.
    pub const fn is_little_endian(self) -> bool {
        use CpuArch::*;
        !matches!(
            self,
            Mips64
                | Mips32
                | Ppc64
                | Ppc32
                | Sparc32
                | Sparc64
                | SystemZ
                | Lanai
                | AArch64Be
                | AArch32Be
        )
    }

    /// The bytes of a line of the data cache the architecture's usual cores have, which is the grain the cache moves memory in.
    /// A core that differs says so (`CpuModel::cache_line_bytes`: Apple's are 128). 1 for a target with no data cache.
    pub const fn cache_line_bytes(self) -> usize {
        use CpuArch::*;
        match self {
            X86_64 | X86_32 | AArch64 | AArch64Be | AArch32 | AArch32Be | Arm64_32 | RiscV64
            | RiscV32 | LoongArch64 | LoongArch32 | Mips64 | Sparc64 | Wasm32 | Wasm64 | Lanai
            | Hexagon | Ve | Spirv32 | Spirv64 | Unknown => 64,
            Mips32 | Ppc32 | Sparc32 | XCore => 32,
            Ppc64 => 128,
            SystemZ => 256,
            // GPUs: the line of the L2
            Nvptx32 | Nvptx64 | Amdgcn | Air32 | Air64 => 128,
            // microcontrollers and a VM without a cache in front of memory
            Avr | Msp430 | Bpf => 1,
        }
    }

    /// The distance data written by different threads should be apart to not share a line, as `crossbeam` and C++'s
    /// `hardware_destructive_interference_size` take it: a line, or two where the hardware fetches lines in pairs (x86-64's
    /// adjacent line prefetcher, AArch64 server and Apple cores).
    pub const fn false_sharing_bytes(self) -> usize {
        use CpuArch::*;
        match self {
            X86_64 | AArch64 | AArch64Be => 128,
            other => other.cache_line_bytes(),
        }
    }

    /// The family of architectures this one belongs to: every ARM architecture is `arm`, both x86
    /// widths are `x86`, and so on. What a query that does not care about width or endianness asks.
    pub const fn family(self) -> &'static str {
        use CpuArch::*;
        match self {
            X86_64 | X86_32 => "x86",
            AArch64 | AArch32 | AArch64Be | AArch32Be | Arm64_32 => "arm",
            RiscV64 | RiscV32 => "riscv",
            Mips64 | Mips32 => "mips",
            Ppc64 | Ppc32 => "powerpc",
            Wasm32 | Wasm64 => "wasm",
            Sparc32 | Sparc64 => "sparc",
            LoongArch32 | LoongArch64 => "loongarch",
            Nvptx32 | Nvptx64 => "nvptx",
            Spirv32 | Spirv64 => "spirv",
            SystemZ => "systemz",
            Avr => "avr",
            Msp430 => "msp430",
            Hexagon => "hexagon",
            Bpf => "bpf",
            Lanai => "lanai",
            XCore => "xcore",
            Ve => "ve",
            Amdgcn => "amdgpu",
            Air32 | Air64 => "air",
            Unknown => "unknown",
        }
    }

    /// Every name [`family`](Self::family) returns.
    pub const FAMILIES: &'static [&'static str] = &[
        "x86",
        "arm",
        "riscv",
        "mips",
        "powerpc",
        "wasm",
        "sparc",
        "loongarch",
        "nvptx",
        "spirv",
        "systemz",
        "avr",
        "msp430",
        "hexagon",
        "bpf",
        "lanai",
        "xcore",
        "ve",
        "amdgpu",
        "air",
    ];

    /// Stable numeric ID for the `target.arch` query (declaration order). This
    /// is an ABI between the compiler and the runtime target-info table — do not
    /// reorder the enum.
    pub const fn target_id(self) -> u32 {
        self as u32
    }
}

impl std::fmt::Display for CpuArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CpuArch::X86_64 => write!(f, "x86_64"),
            CpuArch::X86_32 => write!(f, "x86_32"),
            CpuArch::AArch64 => write!(f, "aarch64"),
            CpuArch::AArch32 => write!(f, "aarch32"),
            CpuArch::RiscV64 => write!(f, "riscv64"),
            CpuArch::RiscV32 => write!(f, "riscv32"),
            CpuArch::Mips64 => write!(f, "mips64"),
            CpuArch::Mips32 => write!(f, "mips32"),
            CpuArch::Ppc64 => write!(f, "powerpc64"),
            CpuArch::Ppc32 => write!(f, "powerpc32"),
            CpuArch::Wasm32 => write!(f, "wasm32"),
            CpuArch::Wasm64 => write!(f, "wasm64"),
            CpuArch::Unknown => write!(f, "unknown"),
            CpuArch::Sparc32 => write!(f, "sparc32"),
            CpuArch::Sparc64 => write!(f, "sparc64"),
            CpuArch::SystemZ => write!(f, "s390x"),
            CpuArch::Avr => write!(f, "avr"),
            CpuArch::Msp430 => write!(f, "msp430"),
            CpuArch::Hexagon => write!(f, "hexagon"),
            CpuArch::Bpf => write!(f, "bpf"),
            CpuArch::Lanai => write!(f, "lanai"),
            CpuArch::XCore => write!(f, "xcore"),
            CpuArch::Ve => write!(f, "ve"),
            CpuArch::LoongArch32 => write!(f, "loongarch32"),
            CpuArch::LoongArch64 => write!(f, "loongarch64"),
            CpuArch::Nvptx32 => write!(f, "nvptx32"),
            CpuArch::Nvptx64 => write!(f, "nvptx64"),
            CpuArch::Spirv32 => write!(f, "spirv32"),
            CpuArch::Spirv64 => write!(f, "spirv64"),
            CpuArch::Amdgcn => write!(f, "amdgcn"),
            CpuArch::AArch64Be => write!(f, "aarch64_be"),
            CpuArch::AArch32Be => write!(f, "armeb"),
            CpuArch::Arm64_32 => write!(f, "arm64_32"),
            CpuArch::Air32 => write!(f, "air"),
            CpuArch::Air64 => write!(f, "air64"),
        }
    }
}

// =============================================================================
// CPU MODEL
// =============================================================================

macro_rules! cpu_models {
    ($($variant:ident => $name:literal,)*) => {
        /// A named microarchitecture to generate code for. `Generic` lets the backend pick safe
        /// defaults; the others unlock their scheduling tables and implied features. The name is
        /// the string a backend takes as `-mcpu=<name>`.
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
        pub enum CpuModel {
            #[default]
            Generic,
            /// Whatever the host is (only meaningful when compiling for the host).
            Native,
            $($variant,)*
            /// A name this table does not know, passed through verbatim.
            Custom(String),
        }

        impl CpuModel {
            /// Every model the table names.
            pub const NAMED: &'static [CpuModel] = &[$(CpuModel::$variant,)*];

            /// The line of the data cache of this core, when it is not the architecture's usual one.
            pub fn cache_line_bytes(&self) -> Option<usize> {
                match self {
                    CpuModel::AppleM1 | CpuModel::AppleM2 | CpuModel::AppleM3 | CpuModel::AppleM4 => Some(128),
                    _ => None,
                }
            }

            pub fn as_str(&self) -> &str {
                match self {
                    CpuModel::Generic => "generic",
                    CpuModel::Native => "native",
                    $(CpuModel::$variant => $name,)*
                    CpuModel::Custom(s) => s,
                }
            }
        }

        impl std::str::FromStr for CpuModel {
            type Err = std::convert::Infallible;

            /// Never fails: an unknown name is `Custom`.
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                let lower = s.trim().to_ascii_lowercase();
                Ok(match lower.as_str() {
                    "" | "generic" => CpuModel::Generic,
                    "native" => CpuModel::Native,
                    $($name => CpuModel::$variant,)*
                    _ => CpuModel::Custom(lower),
                })
            }
        }
    };
}

cpu_models! {
    // Apple Silicon
    AppleM1 => "apple-m1",
    AppleM2 => "apple-m2",
    AppleM3 => "apple-m3",
    AppleM4 => "apple-m4",
    // ARM cores
    CortexA55 => "cortex-a55",
    CortexA76 => "cortex-a76",
    CortexA710 => "cortex-a710",
    NeoverseV1 => "neoverse-v1",
    NeoverseN2 => "neoverse-n2",
    // AMD
    Znver3 => "znver3",
    Znver4 => "znver4",
    // Intel
    Skylake => "skylake",
    Alderlake => "alderlake",
    Sapphirerapids => "sapphirerapids",
    // RISC-V
    SifiveU74 => "sifive-u74",
}

impl std::fmt::Display for CpuModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

// =============================================================================
// CPU VERSION
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuVersion {
    // x86: raw family/model/stepping
    X86FamilyModel {
        family: u32,
        model: u32,
        stepping: u32,
    },

    // Intel microarchitectures
    X86Nehalem,
    X86SandyBridge,
    X86IvyBridge,
    X86Haswell,
    X86Broadwell,
    X86Skylake,
    X86KabyLake,
    X86CoffeeLake,
    X86CometLake,
    X86IceLake,
    X86TigerLake,
    X86AlderLake,
    X86RaptorLake,

    // AMD microarchitectures
    X86Bulldozer,
    X86Piledriver,
    X86Steamroller,
    X86Excavator,
    X86Zen,
    X86ZenPlus,
    X86Zen2,
    X86Zen3,
    X86Zen4,

    // ARM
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

    // RISC-V
    RiscV1_0,
    RiscV2_0,

    Unknown,
}

impl CpuVersion {
    pub fn from_str(s: &str) -> Option<Self> {
        let s = s.to_lowercase().replace('.', "_").replace('-', "_");
        match s.as_str() {
            "armv7" => Some(Self::ArmV7),
            "armv8" | "armv8_0" => Some(Self::ArmV8_0),
            "armv8_1" => Some(Self::ArmV8_1),
            "armv8_2" => Some(Self::ArmV8_2),
            "armv8_3" => Some(Self::ArmV8_3),
            "armv8_4" => Some(Self::ArmV8_4),
            "armv8_5" => Some(Self::ArmV8_5),
            "armv8_6" => Some(Self::ArmV8_6),
            "armv8_7" => Some(Self::ArmV8_7),
            "armv8_8" => Some(Self::ArmV8_8),
            "armv8_9" => Some(Self::ArmV8_9),
            "armv9" | "armv9_0" => Some(Self::ArmV9_0),
            "armv9_1" => Some(Self::ArmV9_1),
            "armv9_2" => Some(Self::ArmV9_2),
            "armv9_3" => Some(Self::ArmV9_3),
            "nehalem" => Some(Self::X86Nehalem),
            "sandybridge" | "sandy_bridge" => Some(Self::X86SandyBridge),
            "ivybridge" | "ivy_bridge" => Some(Self::X86IvyBridge),
            "haswell" => Some(Self::X86Haswell),
            "broadwell" => Some(Self::X86Broadwell),
            "skylake" => Some(Self::X86Skylake),
            "kabylake" | "kaby_lake" => Some(Self::X86KabyLake),
            "coffeelake" | "coffee_lake" => Some(Self::X86CoffeeLake),
            "cometlake" | "comet_lake" => Some(Self::X86CometLake),
            "icelake" | "ice_lake" => Some(Self::X86IceLake),
            "tigerlake" | "tiger_lake" => Some(Self::X86TigerLake),
            "alderlake" | "alder_lake" => Some(Self::X86AlderLake),
            "raptorlake" | "raptor_lake" => Some(Self::X86RaptorLake),
            "bulldozer" => Some(Self::X86Bulldozer),
            "piledriver" => Some(Self::X86Piledriver),
            "steamroller" => Some(Self::X86Steamroller),
            "excavator" => Some(Self::X86Excavator),
            "zen" | "zen1" => Some(Self::X86Zen),
            "zen+" | "zenplus" | "zen_plus" => Some(Self::X86ZenPlus),
            "zen2" | "zen_2" => Some(Self::X86Zen2),
            "zen3" | "zen_3" => Some(Self::X86Zen3),
            "zen4" | "zen_4" => Some(Self::X86Zen4),
            "riscv1_0" | "riscv_1_0" => Some(Self::RiscV1_0),
            "riscv2_0" | "riscv_2_0" => Some(Self::RiscV2_0),
            _ => Self::parse_x86_family_model(&s),
        }
    }

    fn parse_x86_family_model(s: &str) -> Option<Self> {
        // "family6_model142" format
        if let Some(rest) = s.strip_prefix("family") {
            if let Some(pos) = rest.find("_model") {
                let (f, m) = (&rest[..pos], &rest[pos + 6..]);
                if let (Ok(family), Ok(model)) = (f.parse(), m.parse()) {
                    return Some(Self::X86FamilyModel {
                        family,
                        model,
                        stepping: 0,
                    });
                }
            }
        }
        // "f6m142s3" compact format
        if let Some(rest) = s.strip_prefix('f') {
            if let Some(m_pos) = rest.find('m') {
                let (family_s, rest) = rest.split_at(m_pos);
                let rest = &rest[1..]; // skip 'm'
                let (model_s, step_s) = match rest.find('s') {
                    Some(p) => (&rest[..p], Some(&rest[p + 1..])),
                    None => (rest, None),
                };
                if let (Ok(family), Ok(model)) = (family_s.parse(), model_s.parse()) {
                    let stepping = step_s.and_then(|s| s.parse().ok()).unwrap_or(0);
                    return Some(Self::X86FamilyModel {
                        family,
                        model,
                        stepping,
                    });
                }
            }
        }
        None
    }

    pub fn from_x86_fms(family: u32, model: u32, stepping: u32) -> Self {
        match (family, model, stepping) {
            (6, 26, _) => Self::X86Nehalem,
            (6, 42, _) => Self::X86SandyBridge,
            (6, 58, _) => Self::X86IvyBridge,
            (6, 60, _) | (6, 69, _) | (6, 70, _) => Self::X86Haswell,
            (6, 61, _) | (6, 71, _) => Self::X86Broadwell,
            (6, 78, _) | (6, 94, _) => Self::X86Skylake,
            (6, 142, s) | (6, 158, s) if s <= 9 => Self::X86KabyLake,
            (6, 142, _) | (6, 158, _) => Self::X86CoffeeLake,
            (6, 165, _) | (6, 166, _) => Self::X86CometLake,
            (6, 126, _) => Self::X86IceLake,
            (6, 140, _) | (6, 141, _) => Self::X86TigerLake,
            (6, 151, _) | (6, 154, _) => Self::X86AlderLake,
            (6, 183, _) | (6, 191, _) => Self::X86RaptorLake,
            (21, _, _) => Self::X86Bulldozer,
            (23, 1, _) => Self::X86Zen,
            (23, 8, _) => Self::X86ZenPlus,
            (23, 49, _) | (23, 113, _) => Self::X86Zen2,
            (25, 33, _) | (25, 80, _) => Self::X86Zen3,
            (25, 97, _) | (25, 104, _) => Self::X86Zen4,
            (f, m, s) => Self::X86FamilyModel {
                family: f,
                model: m,
                stepping: s,
            },
        }
    }

    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        return Self::detect_x86();

        #[cfg(target_arch = "aarch64")]
        return Self::detect_arm64();

        #[cfg(target_arch = "arm")]
        return Self::ArmV7;

        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm",
        )))]
        return Self::Unknown;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn detect_x86() -> Self {
        use raw_cpuid::CpuId;
        let cpuid = CpuId::new();
        cpuid.get_feature_info().map_or(Self::Unknown, |info| {
            Self::from_x86_fms(
                info.family_id() as u32,
                info.model_id() as u32,
                info.stepping_id() as u32,
            )
        })
    }

    #[cfg(target_arch = "aarch64")]
    fn detect_arm64() -> Self {
        #[cfg(target_os = "macos")]
        {
            use std::process::Command;
            if let Ok(out) = Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
            {
                if let Ok(brand) = String::from_utf8(out.stdout) {
                    let b = brand.to_lowercase();
                    if b.contains("apple m") {
                        return if b.contains("m4") {
                            Self::ArmV9_0
                        } else if b.contains("m3") {
                            Self::ArmV8_6
                        } else if b.contains("m2") {
                            Self::ArmV8_6
                        } else {
                            Self::ArmV8_5
                        }; // m1
                    }
                }
            }
            Self::ArmV8_5
        }

        #[cfg(target_os = "linux")]
        {
            if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
                for line in info.lines() {
                    if let Some(val) = line.strip_prefix("CPU architecture:") {
                        return match val.trim() {
                            "8" | "8.0" => Self::ArmV8_0,
                            "8.1" => Self::ArmV8_1,
                            "8.2" => Self::ArmV8_2,
                            "8.3" => Self::ArmV8_3,
                            "8.4" => Self::ArmV8_4,
                            "8.5" => Self::ArmV8_5,
                            "8.6" => Self::ArmV8_6,
                            "8.7" => Self::ArmV8_7,
                            "8.8" => Self::ArmV8_8,
                            "8.9" => Self::ArmV8_9,
                            "9" | "9.0" => Self::ArmV9_0,
                            "9.1" => Self::ArmV9_1,
                            "9.2" => Self::ArmV9_2,
                            "9.3" => Self::ArmV9_3,
                            _ => Self::ArmV8_0,
                        };
                    }
                }
            }
            Self::ArmV8_0
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        Self::ArmV8_0
    }

    pub fn is_compatible_with(&self, other: &Self) -> bool {
        // Ordered ARM versions: just compare ordinal
        fn arm_ord(v: &CpuVersion) -> Option<u8> {
            match v {
                CpuVersion::ArmV7 => Some(0),
                CpuVersion::ArmV8_0 => Some(1),
                CpuVersion::ArmV8_1 => Some(2),
                CpuVersion::ArmV8_2 => Some(3),
                CpuVersion::ArmV8_3 => Some(4),
                CpuVersion::ArmV8_4 => Some(5),
                CpuVersion::ArmV8_5 => Some(6),
                CpuVersion::ArmV8_6 => Some(7),
                CpuVersion::ArmV8_7 => Some(8),
                CpuVersion::ArmV8_8 => Some(9),
                CpuVersion::ArmV8_9 => Some(10),
                CpuVersion::ArmV9_0 => Some(11),
                CpuVersion::ArmV9_1 => Some(12),
                CpuVersion::ArmV9_2 => Some(13),
                CpuVersion::ArmV9_3 => Some(14),
                _ => None,
            }
        }

        if let (Some(a), Some(b)) = (arm_ord(self), arm_ord(other)) {
            return b >= a;
        }

        // x86 family/model: newer or equal
        if let (
            Self::X86FamilyModel {
                family: f1,
                model: m1,
                ..
            },
            Self::X86FamilyModel {
                family: f2,
                model: m2,
                ..
            },
        ) = (self, other)
        {
            return (*f2, *m2) >= (*f1, *m1);
        }

        self == other
    }

    pub fn is_supported(&self) -> bool {
        self.is_compatible_with(&Self::detect())
    }
}

impl std::fmt::Display for CpuVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::X86FamilyModel {
                family,
                model,
                stepping,
            } => write!(f, "x86 Family {family}, Model {model}, Stepping {stepping}"),
            Self::X86Nehalem => write!(f, "Intel Nehalem"),
            Self::X86SandyBridge => write!(f, "Intel Sandy Bridge"),
            Self::X86IvyBridge => write!(f, "Intel Ivy Bridge"),
            Self::X86Haswell => write!(f, "Intel Haswell"),
            Self::X86Broadwell => write!(f, "Intel Broadwell"),
            Self::X86Skylake => write!(f, "Intel Skylake"),
            Self::X86KabyLake => write!(f, "Intel Kaby Lake"),
            Self::X86CoffeeLake => write!(f, "Intel Coffee Lake"),
            Self::X86CometLake => write!(f, "Intel Comet Lake"),
            Self::X86IceLake => write!(f, "Intel Ice Lake"),
            Self::X86TigerLake => write!(f, "Intel Tiger Lake"),
            Self::X86AlderLake => write!(f, "Intel Alder Lake"),
            Self::X86RaptorLake => write!(f, "Intel Raptor Lake"),
            Self::X86Bulldozer => write!(f, "AMD Bulldozer"),
            Self::X86Piledriver => write!(f, "AMD Piledriver"),
            Self::X86Steamroller => write!(f, "AMD Steamroller"),
            Self::X86Excavator => write!(f, "AMD Excavator"),
            Self::X86Zen => write!(f, "AMD Zen"),
            Self::X86ZenPlus => write!(f, "AMD Zen+"),
            Self::X86Zen2 => write!(f, "AMD Zen 2"),
            Self::X86Zen3 => write!(f, "AMD Zen 3"),
            Self::X86Zen4 => write!(f, "AMD Zen 4"),
            Self::ArmV7 => write!(f, "ARMv7"),
            Self::ArmV8_0 => write!(f, "ARMv8.0"),
            Self::ArmV8_1 => write!(f, "ARMv8.1"),
            Self::ArmV8_2 => write!(f, "ARMv8.2"),
            Self::ArmV8_3 => write!(f, "ARMv8.3"),
            Self::ArmV8_4 => write!(f, "ARMv8.4"),
            Self::ArmV8_5 => write!(f, "ARMv8.5"),
            Self::ArmV8_6 => write!(f, "ARMv8.6"),
            Self::ArmV8_7 => write!(f, "ARMv8.7"),
            Self::ArmV8_8 => write!(f, "ARMv8.8"),
            Self::ArmV8_9 => write!(f, "ARMv8.9"),
            Self::ArmV9_0 => write!(f, "ARMv9.0"),
            Self::ArmV9_1 => write!(f, "ARMv9.1"),
            Self::ArmV9_2 => write!(f, "ARMv9.2"),
            Self::ArmV9_3 => write!(f, "ARMv9.3"),
            Self::RiscV1_0 => write!(f, "RISC-V 1.0"),
            Self::RiscV2_0 => write!(f, "RISC-V 2.0"),
            Self::Unknown => write!(f, "Unknown"),
        }
    }
}

// =============================================================================
// GLOBALS
// =============================================================================

static CPU_VERSION: Lazy<CpuVersion> = Lazy::new(CpuVersion::detect);

pub fn get_cpu_version() -> &'static CpuVersion {
    &CPU_VERSION
}

const DEFAULT_CACHE_LINE: usize = 64;

static CACHE_LINE_SIZE: Lazy<usize> = Lazy::new(|| {
    #[cfg(target_os = "macos")]
    {
        use std::{ffi::CString, mem, ptr};
        let mut line_size: usize = 0;
        let mut size = mem::size_of::<usize>();
        let name = CString::new("hw.cachelinesize").unwrap();
        unsafe {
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
        let val = unsafe { libc::sysconf(libc::_SC_LEVEL1_DCACHE_LINESIZE) };
        if val > 0 {
            return val as usize;
        }
    }

    #[cfg(target_os = "windows")]
    {
        use std::{mem, ptr};
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformation, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        };
        unsafe {
            let mut needed = 0u32;
            GetLogicalProcessorInformation(ptr::null_mut(), &mut needed);
            let count = needed as usize / mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
            let mut buf = vec![mem::zeroed::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>(); count];
            if GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut needed) != 0 {
                for info in &buf {
                    if info.Relationship == RelationCache && info.Anonymous.Cache.Level == 1 {
                        return info.Anonymous.Cache.LineSize as usize;
                    }
                }
            }
        }
    }

    match CpuArch::current() {
        CpuArch::AArch64 => 128,
        _ => DEFAULT_CACHE_LINE,
    }
});

pub fn get_cache_line_size() -> usize {
    *CACHE_LINE_SIZE
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_current_arch() {
        let arch = CpuArch::current();
        assert!(arch.is_current());
    }

    #[test]
    fn test_parse_arch() {
        assert_eq!(CpuArch::from_str("x86_64"), Some(CpuArch::X86_64));
        assert_eq!(CpuArch::from_str("amd64"), Some(CpuArch::X86_64));
        assert_eq!(CpuArch::from_str("arm64"), Some(CpuArch::AArch64));
        assert_eq!(CpuArch::from_str("aarch64"), Some(CpuArch::AArch64));
        assert_eq!(CpuArch::from_str("armv7"), Some(CpuArch::AArch32));
    }

    #[test]
    fn test_arm_compat() {
        assert!(CpuVersion::ArmV8_0.is_compatible_with(&CpuVersion::ArmV8_5));
        assert!(!CpuVersion::ArmV8_5.is_compatible_with(&CpuVersion::ArmV8_0));
    }
}
