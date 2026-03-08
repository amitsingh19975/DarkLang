use dark_lang_features::{
    cpu::CpuArch,
    features::{self, CpuFeature},
    predicate::{Predicate, PredicateContext},
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TargetArch {
    X86_64,
    // X86,
    Arm64,
    // Arm,
    RiscV64,
    // RiscV32,
    // Wasm32,
    Wasm64,
    Unknown(String),
}

impl TargetArch {
    pub fn pointer_width(&self) -> u32 {
        match self {
            TargetArch::X86_64 | TargetArch::Arm64 | TargetArch::RiscV64 | TargetArch::Wasm64 => 64,
            // TargetArch::X86 | TargetArch::Arm | TargetArch::RiscV32 | TargetArch::Wasm32 => 32,
            TargetArch::Unknown(_) => 64,
        }
    }

    fn from_triple_component(s: &str) -> Self {
        match s {
            "x86_64" | "amd64" => TargetArch::X86_64,
            // "x86" | "i686" | "i386" => TargetArch::X86,
            "aarch64" | "arm64" => TargetArch::Arm64,
            // "arm" | "armv7" | "armv6" => TargetArch::Arm,
            "riscv64" => TargetArch::RiscV64,
            // "riscv32" => TargetArch::RiscV32,
            // "wasm32" => TargetArch::Wasm32,
            "wasm64" => TargetArch::Wasm64,
            other => TargetArch::Unknown(other.to_string()),
        }
    }

    fn from_cpu_arch(cpu: &CpuArch) -> Self {
        cpu.clone().into()
    }

    pub fn as_str(&self) -> &str {
        match self {
            TargetArch::X86_64 => "x86_64",
            // TargetArch::X86 => "x86",
            TargetArch::Arm64 => "aarch64",
            // TargetArch::Arm => "arm",
            TargetArch::RiscV64 => "riscv64",
            // TargetArch::RiscV32 => "riscv32",
            // TargetArch::Wasm32 => "wasm32",
            TargetArch::Wasm64 => "wasm64",
            TargetArch::Unknown(s) => s.as_str(),
        }
    }
}

impl From<CpuArch> for TargetArch {
    fn from(value: CpuArch) -> Self {
        match value {
            CpuArch::X86_64 => TargetArch::X86_64,
            // CpuArch::X86_32 => TargetArch::X86,
            CpuArch::ARM64 | CpuArch::AARCH64 => TargetArch::Arm64, // same arch, two names
            // CpuArch::ARM32 | CpuArch::ARMV7 => TargetArch::Arm,     // ARMV7 is a 32-bit ARM variant
            CpuArch::RISCV64 => TargetArch::RiscV64,
            // CpuArch::RISCV32 => TargetArch::RiscV32,
            // CpuArch::WASM32 => TargetArch::Wasm32,
            CpuArch::WASM64 => TargetArch::Wasm64,
            // No TargetArch variants for these — fold into Unknown.
            CpuArch::MIPS64 => TargetArch::Unknown("mips64".into()),
            CpuArch::MIPS32 => TargetArch::Unknown("mips32".into()),
            CpuArch::PowerPC64 => TargetArch::Unknown("powerpc64".into()),
            CpuArch::PowerPC32 => TargetArch::Unknown("powerpc32".into()),
            _ => TargetArch::Unknown("unknown".into()),
        }
    }
}

impl From<TargetArch> for CpuArch {
    fn from(value: TargetArch) -> Self {
        match value {
            TargetArch::X86_64 => CpuArch::X86_64,
            // TargetArch::X86 => CpuArch::X86_32,
            TargetArch::Arm64 => CpuArch::ARM64,
            // TargetArch::Arm => CpuArch::ARM32,
            TargetArch::RiscV64 => CpuArch::RISCV64,
            // TargetArch::RiscV32 => CpuArch::RISCV32,
            // TargetArch::Wasm32 => CpuArch::WASM32,
            TargetArch::Wasm64 => CpuArch::WASM64,
            TargetArch::Unknown(_) => CpuArch::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum VecExt {
    None,
    // x86
    Sse2,
    Sse4_2,
    Avx,
    Avx2,
    Avx512F,
    Avx512Bw,
    // ARM
    Neon,
    Sve,
    Sve2,
    // RISC-V
    RvV,
    // Wasm
    Simd128,
}

impl VecExt {
    pub fn register_bits(&self) -> Option<u32> {
        match self {
            VecExt::None => Some(0),
            VecExt::Sse2 => Some(128),
            VecExt::Sse4_2 => Some(128),
            VecExt::Avx => Some(256),
            VecExt::Avx2 => Some(256),
            VecExt::Avx512F => Some(512),
            VecExt::Avx512Bw => Some(512),
            VecExt::Neon => Some(128),
            VecExt::Sve => None,
            VecExt::Sve2 => None,
            VecExt::RvV => None,
            VecExt::Simd128 => Some(128),
        }
    }

    pub fn max_f32_lanes(&self) -> u32 {
        self.register_bits().map(|b| (b / 32).max(1)).unwrap_or(1)
    }

    fn baseline(arch: &TargetArch) -> Self {
        match arch {
            TargetArch::X86_64 => VecExt::Sse2, // SSE2 mandatory on x86_64
            TargetArch::Arm64 => VecExt::Neon,  // NEON mandatory on AArch64
            // TargetArch::Wasm32 |
            TargetArch::Wasm64 => VecExt::Simd128,
            _ => VecExt::None,
        }
    }

    fn detect_native() -> Self {
        let f = features::get_features();

        // x86 — descending: AVX-512BW > AVX-512F > AVX2 > AVX > SSE4.2 > SSE2
        if f.has_feature(CpuFeature::AVX512BW) {
            return VecExt::Avx512Bw;
        }
        if f.has_feature(CpuFeature::AVX512F) {
            return VecExt::Avx512F;
        }
        if f.has_feature(CpuFeature::AVX2) {
            return VecExt::Avx2;
        }
        if f.has_feature(CpuFeature::AVX) {
            return VecExt::Avx;
        }
        if f.has_feature(CpuFeature::SSE4_2) {
            return VecExt::Sse4_2;
        }
        if f.has_feature(CpuFeature::SSE2) {
            return VecExt::Sse2;
        }

        // ARM — SVE2 > SVE > NEON/ASIMD
        if f.has_feature(CpuFeature::SVE2) {
            return VecExt::Sve2;
        }
        if f.has_feature(CpuFeature::SVE) {
            return VecExt::Sve;
        }
        if f.has_feature(CpuFeature::NEON) || f.has_feature(CpuFeature::ASIMD) {
            return VecExt::Neon;
        }

        // RISC-V
        if f.has_feature(CpuFeature::RVV) {
            return VecExt::RvV;
        }

        VecExt::None
        // Note: Wasm Simd128 is a compile-time target feature, not runtime-detectable,
        // so it is set via VecExt::baseline() for Wasm targets rather than here.
    }
}

#[derive(Debug, Clone)]
pub struct TargetTriple {
    pub arch: TargetArch,
    pub vendor: String, // "unknown", "apple", "pc", ...
    pub os: String,     // "linux", "darwin", "windows", ...
    pub env: String,    // "gnu", "musl", "msvc", "" (bare metal)
    pub vec_ext: VecExt,
    pub native_vec: bool,
}

impl TargetTriple {
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();

        if s == "native" {
            return Ok(Self::native(false));
        }
        if s == "native-vec" {
            return Ok(Self::native(true));
        }

        // arch-vendor-os[-env]
        let parts: Vec<&str> = s.splitn(4, '-').collect();
        if parts.len() < 3 {
            return Err(format!(
                "invalid target triple '{s}': expected arch-vendor-os[-env] or 'native[‑vec]'"
            ));
        }

        let arch = TargetArch::from_triple_component(parts[0]);
        let vendor = parts[1].to_string();
        let os = parts[2].to_string();
        let env = if parts.len() == 4 {
            parts[3].to_string()
        } else {
            String::new()
        };
        let vec_ext = VecExt::baseline(&arch);

        Ok(Self {
            arch,
            vendor,
            os,
            env,
            vec_ext,
            native_vec: false,
        })
    }

    pub fn native(native_vec: bool) -> Self {
        let arch = TargetArch::from_cpu_arch(&CpuArch::current());

        let vendor = native_vendor_str();
        let os = native_os_str();
        let env = native_env_str();

        let vec_ext = if native_vec {
            VecExt::detect_native()
        } else {
            VecExt::baseline(&arch)
        };

        Self {
            arch,
            vendor,
            os,
            env,
            vec_ext,
            native_vec,
        }
    }

    pub fn pointer_width(&self) -> u32 {
        self.arch.pointer_width()
    }

    pub fn recommended_lanes(&self, lane_bits: u32) -> u32 {
        match self.vec_ext.register_bits() {
            Some(reg_bits) if reg_bits >= lane_bits => reg_bits / lane_bits,
            _ => 1,
        }
    }

    pub fn has_native_bf16(&self) -> bool {
        let f = features::get_features();
        match self.arch {
            TargetArch::Arm64 => f.has_feature(CpuFeature::DOTPROD),
            TargetArch::X86_64 => f.has_feature(CpuFeature::AVX512BW),
            _ => false,
        }
    }

    pub fn has_red_zone(&self) -> bool {
        matches!(self.arch, TargetArch::X86_64)
            && (self.os == "linux" || self.os == "darwin" || self.os == "freebsd")
    }

    pub fn predicate_context(&self) -> PredicateContext {
        Default::default()
    }

    pub fn evaluate(&self, predicate: &Predicate) -> bool {
        self.predicate_context().evaluate(predicate)
    }

    pub fn as_triple_string(&self) -> String {
        if self.env.is_empty() {
            format!("{}-{}-{}", self.arch.as_str(), self.vendor, self.os)
        } else {
            format!(
                "{}-{}-{}-{}",
                self.arch.as_str(),
                self.vendor,
                self.os,
                self.env
            )
        }
    }

    pub fn max_integer_bits(&self) -> u32 {
        match self.arch {
            // x86_64 and arm64 support 128-bit via register pairs.
            TargetArch::X86_64 | TargetArch::Arm64 => 128,
            // 32-bit targets top out at 64-bit (register pair).
            // TargetArch::X86 | TargetArch::Arm => 64,
            _ => 64,
        }
    }

    pub fn has_native_f16(&self) -> bool {
        let f = features::get_features();
        match self.arch {
            TargetArch::Arm64 => f.has_feature(CpuFeature::FP),
            TargetArch::X86_64 => f.has_feature(CpuFeature::AVX512F),
            _ => false,
        }
    }
}

impl std::fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_triple_string())?;
        if self.native_vec {
            write!(f, "  [vec: {:?}]", self.vec_ext)?;
        }
        Ok(())
    }
}

fn native_vendor_str() -> String {
    #[cfg(target_vendor = "apple")]
    {
        return "apple".into();
    }
    #[cfg(target_vendor = "pc")]
    {
        return "pc".into();
    }
    "unknown".into()
}

fn native_os_str() -> String {
    #[cfg(target_os = "linux")]
    {
        return "linux".into();
    }
    #[cfg(target_os = "macos")]
    {
        return "darwin".into();
    }
    #[cfg(target_os = "windows")]
    {
        return "windows".into();
    }
    #[cfg(target_os = "freebsd")]
    {
        return "freebsd".into();
    }
    "unknown".into()
}

fn native_env_str() -> String {
    #[cfg(target_env = "gnu")]
    {
        return "gnu".into();
    }
    #[cfg(target_env = "musl")]
    {
        return "musl".into();
    }
    #[cfg(target_env = "msvc")]
    {
        return "msvc".into();
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_explicit() {
        let t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(t.arch, TargetArch::X86_64);
        assert_eq!(t.os, "linux");
        assert_eq!(t.env, "gnu");
        assert_eq!(t.vec_ext, VecExt::Sse2); // baseline for x86_64
        assert!(!t.native_vec);
    }

    #[test]
    fn parse_native_is_ok() {
        let t = TargetTriple::parse("native").unwrap();
        assert!(!t.native_vec);
    }

    #[test]
    fn parse_native_vec_detects_features() {
        let t = TargetTriple::parse("native-vec").unwrap();
        assert!(t.native_vec);
        // vec_ext must be at least the arch baseline.
        assert!(t.vec_ext >= VecExt::baseline(&t.arch));
    }

    #[test]
    fn recommended_lanes_sse2() {
        let t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        // SSE2 = 128-bit → 4 f32 lanes, 2 f64 lanes.
        assert_eq!(t.recommended_lanes(32), 4);
        assert_eq!(t.recommended_lanes(64), 2);
    }

    #[test]
    fn recommended_lanes_avx2() {
        let mut t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        t.vec_ext = VecExt::Avx2;
        assert_eq!(t.recommended_lanes(32), 8); // 256 / 32
        assert_eq!(t.recommended_lanes(64), 4); // 256 / 64
    }

    #[test]
    fn triple_roundtrip() {
        let s = "aarch64-apple-darwin";
        let t = TargetTriple::parse(s).unwrap();
        assert_eq!(t.as_triple_string(), s);
    }

    #[test]
    fn invalid_triple_rejected() {
        assert!(TargetTriple::parse("x86_64-linux").is_err());
        assert!(TargetTriple::parse("").is_err());
    }
}
