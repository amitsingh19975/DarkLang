use dark_lang_features::{
    cpu::CpuArch,
    features::{self, CpuFeature},
    predicate::{Predicate, PredicateContext},
};

// =============================================================================
// TARGET ARCH
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TargetArch {
    // ── 64-bit ────────────────────────────────────────────────────────────────
    X86_64,
    Arm64, // AArch64 / ARMv8+
    RiscV64,
    Wasm64,
    // ── 32-bit ────────────────────────────────────────────────────────────────
    X86,   // i686 / i386
    Arm32, // ARMv7 / Thumb2
    RiscV32,
    Wasm32,
    // ── Passthrough ───────────────────────────────────────────────────────────
    /// Any arch without a dedicated variant — forwarded verbatim to LLVM.
    Unknown(String),
}

impl TargetArch {
    pub fn pointer_width(&self) -> u32 {
        match self {
            TargetArch::X86_64 | TargetArch::Arm64 | TargetArch::RiscV64 | TargetArch::Wasm64 => 64,

            TargetArch::X86 | TargetArch::Arm32 | TargetArch::RiscV32 | TargetArch::Wasm32 => 32,

            // Conservative: treat unknown as 64-bit.
            TargetArch::Unknown(_) => 64,
        }
    }

    pub fn is_64bit(&self) -> bool {
        self.pointer_width() == 64
    }
    pub fn is_32bit(&self) -> bool {
        self.pointer_width() == 32
    }

    pub fn as_str(&self) -> &str {
        match self {
            TargetArch::X86_64 => "x86_64",
            TargetArch::Arm64 => "aarch64",
            TargetArch::RiscV64 => "riscv64",
            TargetArch::Wasm64 => "wasm64",
            TargetArch::X86 => "i686",
            TargetArch::Arm32 => "armv7",
            TargetArch::RiscV32 => "riscv32",
            TargetArch::Wasm32 => "wasm32",
            TargetArch::Unknown(s) => s.as_str(),
        }
    }

    pub(crate) fn from_triple_component(s: &str) -> Self {
        match s {
            "x86_64" | "amd64" => TargetArch::X86_64,
            "aarch64" | "arm64" => TargetArch::Arm64,
            "riscv64" => TargetArch::RiscV64,
            "wasm64" => TargetArch::Wasm64,
            "i686" | "i386" | "x86" => TargetArch::X86,
            "arm" | "armv7" | "armv6" => TargetArch::Arm32,
            "riscv32" => TargetArch::RiscV32,
            "wasm32" => TargetArch::Wasm32,
            other => TargetArch::Unknown(other.to_string()),
        }
    }
}

// ── Conversions ───────────────────────────────────────────────────────────────

impl From<CpuArch> for TargetArch {
    fn from(c: CpuArch) -> Self {
        match c {
            CpuArch::X86_64 => TargetArch::X86_64,
            CpuArch::X86_32 => TargetArch::X86,
            CpuArch::AArch64 => TargetArch::Arm64,
            CpuArch::AArch32 => TargetArch::Arm32,
            CpuArch::RiscV64 => TargetArch::RiscV64,
            CpuArch::RiscV32 => TargetArch::RiscV32,
            CpuArch::Wasm32 => TargetArch::Wasm32,
            CpuArch::Wasm64 => TargetArch::Wasm64,
            CpuArch::Mips64 => TargetArch::Unknown("mips64".into()),
            CpuArch::Mips32 => TargetArch::Unknown("mips32".into()),
            CpuArch::Ppc64 => TargetArch::Unknown("powerpc64".into()),
            CpuArch::Ppc32 => TargetArch::Unknown("powerpc32".into()),
            _ => TargetArch::Unknown("unknown".into()),
        }
    }
}

impl From<TargetArch> for CpuArch {
    fn from(t: TargetArch) -> Self {
        match t {
            TargetArch::X86_64 => CpuArch::X86_64,
            TargetArch::X86 => CpuArch::X86_32,
            TargetArch::Arm64 => CpuArch::AArch64,
            TargetArch::Arm32 => CpuArch::AArch32,
            TargetArch::RiscV64 => CpuArch::RiscV64,
            TargetArch::RiscV32 => CpuArch::RiscV32,
            TargetArch::Wasm32 => CpuArch::Wasm32,
            TargetArch::Wasm64 => CpuArch::Wasm64,
            TargetArch::Unknown(_) => CpuArch::Unknown,
        }
    }
}

// =============================================================================
// VECTOR EXTENSION
// =============================================================================

/// Best available SIMD capability on a target.
///
/// Ordered weakest → strongest within each family so `>=` comparisons work.
/// Cross-family comparisons are valid Rust but meaningless at runtime.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum VecExt {
    None,
    // ── x86 / x86_64 ─────────────────────────────────────────────────────────
    Sse2,     // 128-bit; mandatory on x86_64
    Sse4_2,   // 128-bit
    Avx,      // 256-bit
    Avx2,     // 256-bit + integer ops
    Avx512F,  // 512-bit foundation
    Avx512Bw, // 512-bit + byte/word
    // ── ARM 32-bit ────────────────────────────────────────────────────────────
    Neon32, // ARMv7 NEON — 128-bit but with 32-bit lane semantics
    // ── ARM 64-bit ────────────────────────────────────────────────────────────
    Neon, // AArch64 NEON — 128-bit; mandatory
    Sve,  // Scalable Vector Extension
    Sve2, // SVE2
    // ── RISC-V ───────────────────────────────────────────────────────────────
    RvV, // V extension (scalable)
    // ── Wasm ─────────────────────────────────────────────────────────────────
    Simd128, // 128-bit fixed; compile-time only
}

impl VecExt {
    // ── Queries ───────────────────────────────────────────────────────────────

    /// Fixed register width in bits.
    /// Returns `None` for scalable-vector ISAs (SVE, SVE2, RVV) whose
    /// register width is determined at runtime.
    pub fn register_bits(&self) -> Option<u32> {
        match self {
            VecExt::None => None,
            VecExt::Sse2 | VecExt::Sse4_2 | VecExt::Neon32 | VecExt::Neon | VecExt::Simd128 => {
                Some(128)
            }
            VecExt::Avx | VecExt::Avx2 => Some(256),
            VecExt::Avx512F | VecExt::Avx512Bw => Some(512),
            // Scalable — no fixed compile-time width.
            VecExt::Sve | VecExt::Sve2 | VecExt::RvV => None,
        }
    }

    /// True for scalable-vector ISAs whose register width varies at runtime.
    pub fn is_scalable(&self) -> bool {
        matches!(self, VecExt::Sve | VecExt::Sve2 | VecExt::RvV)
    }

    /// Maximum `f32` lanes per register (1 if scalable or no SIMD).
    pub fn max_f32_lanes(&self) -> u32 {
        self.register_bits().map(|b| b / 32).unwrap_or(1).max(1)
    }

    // ── LLVM feature strings ──────────────────────────────────────────────────

    /// Comma-separated LLVM feature flags for this extension level.
    /// Each string is *cumulative* — it includes all prerequisite features
    /// so LLVM doesn't complain about missing dependencies.
    pub fn as_llvm_features(&self) -> &'static str {
        match self {
            VecExt::None => "",
            VecExt::Sse2 => "+sse,+sse2",
            VecExt::Sse4_2 => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2",
            VecExt::Avx => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx",
            VecExt::Avx2 => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2",
            VecExt::Avx512F => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2,+avx512f",
            VecExt::Avx512Bw => {
                "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2,+avx512f,+avx512bw"
            }
            VecExt::Neon32 => "+neon", // ARMv7 NEON
            VecExt::Neon => "+neon",   // AArch64 (always on)
            VecExt::Sve => "+neon,+sve",
            VecExt::Sve2 => "+neon,+sve,+sve2",
            VecExt::RvV => "+v",
            VecExt::Simd128 => "+simd128",
        }
    }

    // ── Construction ──────────────────────────────────────────────────────────

    /// Minimum guaranteed extension for an arch — no runtime detection needed.
    pub fn baseline(arch: &TargetArch) -> Self {
        match arch {
            TargetArch::X86_64 => VecExt::Sse2,  // mandatory on x86_64
            TargetArch::Arm64 => VecExt::Neon,   // mandatory on AArch64
            TargetArch::Arm32 => VecExt::Neon32, // baseline for ARMv7 targets
            TargetArch::Wasm32 | TargetArch::Wasm64 => VecExt::Simd128,
            _ => VecExt::None,
        }
    }

    /// Detect best available extension at runtime via `CpuFeature` flags.
    pub fn detect_native() -> Self {
        let f = features::get_features();

        let candidates: &[(CpuFeature, VecExt)] = &[
            // x86 — weakest to strongest (max() picks the best)
            (CpuFeature::SSE2, VecExt::Sse2),
            (CpuFeature::SSE4_2, VecExt::Sse4_2),
            (CpuFeature::AVX, VecExt::Avx),
            (CpuFeature::AVX2, VecExt::Avx2),
            (CpuFeature::AVX512F, VecExt::Avx512F),
            (CpuFeature::AVX512BW, VecExt::Avx512Bw),
            // ARM 32-bit
            (CpuFeature::NEON, VecExt::Neon32), // on ARM32 targets
            // ARM 64-bit (same feature flag but different arch context —
            // TargetTriple uses arch to pick baseline, detect_native picks max)
            (CpuFeature::ASIMD, VecExt::Neon),
            (CpuFeature::SVE, VecExt::Sve),
            (CpuFeature::SVE2, VecExt::Sve2),
            // RISC-V
            (CpuFeature::RVV, VecExt::RvV),
            // Wasm: Simd128 is compile-time only → set via baseline(), not here.
        ];

        candidates
            .iter()
            .filter(|(feat, _)| f.has_feature(*feat))
            .map(|(_, ext)| ext.clone())
            .max()
            .unwrap_or(VecExt::None)
    }
}

// =============================================================================
// TARGET CPU
// =============================================================================

/// CPU microarchitecture within a target.
///
/// `Generic` lets LLVM choose safe defaults; named variants unlock
/// arch-specific scheduling tables and feature auto-enablement.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum TargetCpu {
    /// No specific CPU — LLVM uses safe generic scheduling.
    #[default]
    Generic,

    /// Tell LLVM to probe the host CPU at compile time (`-mcpu=native`).
    /// Only valid when compiling for the host — panics at runtime on
    /// cross-compilation targets.
    Native,

    // ── Apple Silicon ─────────────────────────────────────────────────────────
    AppleM1,
    AppleM2,
    AppleM3,
    AppleM4,

    // ── ARM server / embedded ─────────────────────────────────────────────────
    CortexA55,  // efficient core, ARMv8.2
    CortexA76,  // performance core, ARMv8.2
    CortexA710, // ARMv9.0
    NeoverseV1, // AWS Graviton3, ARMv8.4
    NeoverseN2, // ARMv9.0

    // ── AMD ───────────────────────────────────────────────────────────────────
    Znver3, // Zen 3
    Znver4, // Zen 4

    // ── Intel ─────────────────────────────────────────────────────────────────
    Skylake,
    Alderlake,
    Sapphirerapids,

    // ── RISC-V ───────────────────────────────────────────────────────────────
    SifiveU74,

    /// Arbitrary CPU name — forwarded verbatim to LLVM.
    /// Use this for CPUs not yet listed above.
    Custom(String),
}

impl TargetCpu {
    /// The string LLVM expects for `-mcpu=<value>`.
    pub fn as_llvm_str(&self) -> &str {
        match self {
            TargetCpu::Generic => "generic",
            TargetCpu::Native => "native",
            TargetCpu::AppleM1 => "apple-m1",
            TargetCpu::AppleM2 => "apple-m2",
            TargetCpu::AppleM3 => "apple-m3",
            TargetCpu::AppleM4 => "apple-m4",
            TargetCpu::CortexA55 => "cortex-a55",
            TargetCpu::CortexA76 => "cortex-a76",
            TargetCpu::CortexA710 => "cortex-a710",
            TargetCpu::NeoverseV1 => "neoverse-v1",
            TargetCpu::NeoverseN2 => "neoverse-n2",
            TargetCpu::Znver3 => "znver3",
            TargetCpu::Znver4 => "znver4",
            TargetCpu::Skylake => "skylake",
            TargetCpu::Alderlake => "alderlake",
            TargetCpu::Sapphirerapids => "sapphirerapids",
            TargetCpu::SifiveU74 => "sifive-u74",
            TargetCpu::Custom(s) => s.as_str(),
        }
    }

    /// Parse a CPU name string into a `TargetCpu`.
    /// Unrecognised strings become `Custom`.
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "" | "generic" => TargetCpu::Generic,
            "native" => TargetCpu::Native,
            "apple-m1" => TargetCpu::AppleM1,
            "apple-m2" => TargetCpu::AppleM2,
            "apple-m3" => TargetCpu::AppleM3,
            "apple-m4" => TargetCpu::AppleM4,
            "cortex-a55" => TargetCpu::CortexA55,
            "cortex-a76" => TargetCpu::CortexA76,
            "cortex-a710" => TargetCpu::CortexA710,
            "neoverse-v1" => TargetCpu::NeoverseV1,
            "neoverse-n2" => TargetCpu::NeoverseN2,
            "znver3" => TargetCpu::Znver3,
            "znver4" => TargetCpu::Znver4,
            "skylake" => TargetCpu::Skylake,
            "alderlake" => TargetCpu::Alderlake,
            "sapphirerapids" => TargetCpu::Sapphirerapids,
            "sifive-u74" => TargetCpu::SifiveU74,
            other => TargetCpu::Custom(other.to_string()),
        }
    }

    /// Best-effort detection of the host CPU.
    pub fn detect_native() -> Self {
        // "native" tells LLVM to probe the host — most accurate option.
        TargetCpu::Native
    }
}

impl std::fmt::Display for TargetCpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_llvm_str())
    }
}

// =============================================================================
// TARGET TRIPLE
// =============================================================================

#[derive(Debug, Clone)]
pub struct TargetTriple {
    pub arch: TargetArch,
    pub vendor: String, // "unknown", "apple", "pc", ...
    pub os: String,     // "linux", "darwin", "windows", ...
    pub env: String,    // "gnu", "musl", "msvc", "" (bare metal)
    pub cpu: TargetCpu,
    pub vec_ext: VecExt,
    pub native_vec: bool,
}

impl TargetTriple {
    /// Parse a target triple string.
    ///
    /// Accepted forms:
    /// - `"native"`          — host arch, no vec detection
    /// - `"native-vec"`      — host arch + detect SIMD extensions
    /// - `"arch-vendor-os"`
    /// - `"arch-vendor-os-env"`
    /// - `"arch-vendor-os-env:cpu"`  — with explicit CPU after colon
    ///
    /// ```text
    /// aarch64-apple-darwin
    /// aarch64-apple-darwin:apple-m4
    /// x86_64-unknown-linux-gnu:znver4
    /// i686-unknown-linux-gnu
    /// armv7-unknown-linux-gnueabihf
    /// ```
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();

        if s == "native" {
            return Ok(Self::native(false));
        }
        if s == "native-vec" {
            return Ok(Self::native(true));
        }

        // Optional ":cpu" suffix.
        let (triple_part, cpu_part) = match s.split_once(':') {
            Some((t, c)) => (t, Some(c)),
            None => (s, None),
        };

        // arch-vendor-os[-env]
        let parts: Vec<&str> = triple_part.splitn(4, '-').collect();
        if parts.len() < 3 {
            return Err(format!(
                "invalid target triple '{s}': \
                 expected arch-vendor-os[-env][:cpu] or 'native[-vec]'"
            ));
        }

        let arch = TargetArch::from_triple_component(parts[0]);
        let vendor = parts[1].to_string();
        let os = parts[2].to_string();
        let env = parts.get(3).map(|s| s.to_string()).unwrap_or_default();
        let cpu = cpu_part.map(TargetCpu::from_str).unwrap_or_default();
        let vec_ext = VecExt::baseline(&arch);

        Ok(Self {
            arch,
            vendor,
            os,
            env,
            cpu,
            vec_ext,
            native_vec: false,
        })
    }

    /// Construct a triple representing the current host.
    pub fn native(native_vec: bool) -> Self {
        let arch = CpuArch::current().into();
        let vendor = native_vendor_str();
        let os = native_os_str();
        let env = native_env_str();
        let cpu = TargetCpu::detect_native();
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
            cpu,
            vec_ext,
            native_vec,
        }
    }

    // ── Queries ───────────────────────────────────────────────────────────────

    pub fn pointer_width(&self) -> u32 {
        self.arch.pointer_width()
    }
    pub fn is_64bit(&self) -> bool {
        self.arch.is_64bit()
    }
    pub fn is_32bit(&self) -> bool {
        self.arch.is_32bit()
    }

    pub fn recommended_lanes(&self, lane_bits: u32) -> u32 {
        match self.vec_ext.register_bits() {
            Some(reg_bits) if reg_bits >= lane_bits => reg_bits / lane_bits,
            _ => 1,
        }
    }

    pub fn max_integer_bits(&self) -> u32 {
        match self.arch {
            TargetArch::X86_64 | TargetArch::Arm64 => 128, // register pairs
            TargetArch::X86 | TargetArch::Arm32 => 64,
            _ => 64,
        }
    }

    pub fn has_red_zone(&self) -> bool {
        // Only x86_64 System V and Darwin ABIs define a 128-byte red zone.
        matches!(self.arch, TargetArch::X86_64)
            && matches!(self.os.as_str(), "linux" | "darwin" | "freebsd")
    }

    pub fn has_native_f16(&self) -> bool {
        let f = features::get_features();
        match self.arch {
            TargetArch::Arm64 => f.has_feature(CpuFeature::FP),
            TargetArch::X86_64 => f.has_feature(CpuFeature::AVX512F),
            _ => false,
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

    pub fn predicate_context(&self) -> PredicateContext {
        Default::default()
    }

    pub fn evaluate(&self, predicate: &Predicate) -> bool {
        self.predicate_context().evaluate(predicate)
    }

    // ── Formatting ────────────────────────────────────────────────────────────

    /// Standard LLVM triple string, e.g. `"aarch64-apple-darwin"`.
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

    /// Full string including optional CPU suffix, e.g.
    /// `"aarch64-apple-darwin:apple-m4"`.
    pub fn as_full_string(&self) -> String {
        match &self.cpu {
            TargetCpu::Generic => self.as_triple_string(),
            cpu => format!("{}:{}", self.as_triple_string(), cpu),
        }
    }
}

impl std::fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_full_string())?;
        if self.native_vec {
            write!(f, "  [vec: {:?}]", self.vec_ext)?;
        }
        Ok(())
    }
}

// =============================================================================
// NATIVE HELPERS
// =============================================================================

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

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_x86_64() {
        let t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(t.arch, TargetArch::X86_64);
        assert_eq!(t.os, "linux");
        assert_eq!(t.env, "gnu");
        assert_eq!(t.vec_ext, VecExt::Sse2);
        assert_eq!(t.cpu, TargetCpu::Generic);
        assert!(t.is_64bit());
    }

    #[test]
    fn parse_x86_32() {
        let t = TargetTriple::parse("i686-unknown-linux-gnu").unwrap();
        assert_eq!(t.arch, TargetArch::X86);
        assert_eq!(t.vec_ext, VecExt::None); // no SSE2 guarantee on i686
        assert!(t.is_32bit());
        assert_eq!(t.max_integer_bits(), 64); // register pair
    }

    #[test]
    fn parse_arm64_with_cpu() {
        let t = TargetTriple::parse("aarch64-apple-darwin:apple-m4").unwrap();
        assert_eq!(t.arch, TargetArch::Arm64);
        assert_eq!(t.cpu, TargetCpu::AppleM4);
        assert_eq!(t.vendor, "apple");
        assert_eq!(t.os, "darwin");
        assert_eq!(t.as_full_string(), "aarch64-apple-darwin:apple-m4");
    }

    #[test]
    fn parse_armv7() {
        let t = TargetTriple::parse("armv7-unknown-linux-gnueabihf").unwrap();
        assert_eq!(t.arch, TargetArch::Arm32);
        assert_eq!(t.vec_ext, VecExt::Neon32);
        assert!(t.is_32bit());
    }

    #[test]
    fn parse_riscv32() {
        let t = TargetTriple::parse("riscv32-unknown-none-elf").unwrap();
        assert_eq!(t.arch, TargetArch::RiscV32);
        assert!(t.is_32bit());
    }

    #[test]
    fn parse_wasm32() {
        let t = TargetTriple::parse("wasm32-unknown-unknown").unwrap();
        assert_eq!(t.arch, TargetArch::Wasm32);
        assert_eq!(t.vec_ext, VecExt::Simd128);
        assert!(t.is_32bit());
    }

    #[test]
    fn parse_native_is_ok() {
        let t = TargetTriple::parse("native").unwrap();
        assert!(!t.native_vec);
        assert_eq!(t.cpu, TargetCpu::Native);
    }

    #[test]
    fn parse_native_vec_detects_features() {
        let t = TargetTriple::parse("native-vec").unwrap();
        assert!(t.native_vec);
        assert!(t.vec_ext >= VecExt::baseline(&t.arch));
    }

    #[test]
    fn recommended_lanes_sse2() {
        let t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(t.recommended_lanes(32), 4); // 128/32
        assert_eq!(t.recommended_lanes(64), 2); // 128/64
    }

    #[test]
    fn recommended_lanes_avx2() {
        let mut t = TargetTriple::parse("x86_64-unknown-linux-gnu").unwrap();
        t.vec_ext = VecExt::Avx2;
        assert_eq!(t.recommended_lanes(32), 8); // 256/32
        assert_eq!(t.recommended_lanes(64), 4); // 256/64
    }

    #[test]
    fn recommended_lanes_scalable() {
        let mut t = TargetTriple::parse("aarch64-unknown-linux-gnu").unwrap();
        t.vec_ext = VecExt::Sve2;
        // Scalable — no fixed width — safe fallback is 1.
        assert_eq!(t.recommended_lanes(32), 1);
    }

    #[test]
    fn triple_roundtrip() {
        let s = "aarch64-apple-darwin";
        assert_eq!(TargetTriple::parse(s).unwrap().as_triple_string(), s);
    }

    #[test]
    fn full_string_roundtrip() {
        let s = "x86_64-unknown-linux-gnu:znver4";
        let t = TargetTriple::parse(s).unwrap();
        assert_eq!(t.as_full_string(), s);
    }

    #[test]
    fn invalid_triple_rejected() {
        assert!(TargetTriple::parse("x86_64-linux").is_err());
        assert!(TargetTriple::parse("").is_err());
    }

    #[test]
    fn cpu_arch_roundtrip() {
        let pairs = [
            (CpuArch::X86_64, TargetArch::X86_64),
            (CpuArch::X86_32, TargetArch::X86),
            (CpuArch::AArch64, TargetArch::Arm64),
            (CpuArch::AArch32, TargetArch::Arm32),
            (CpuArch::RiscV64, TargetArch::RiscV64),
            (CpuArch::RiscV32, TargetArch::RiscV32),
        ];
        for (cpu, expected_ta) in pairs {
            let ta: TargetArch = cpu.clone().into();
            assert_eq!(ta, expected_ta);
            let back: CpuArch = ta.into();
            assert_eq!(back, cpu);
        }
    }

    #[test]
    fn vec_ext_llvm_features_cumulative() {
        // Each level must include its prerequisites.
        assert!(VecExt::Avx2.as_llvm_features().contains("+avx"));
        assert!(VecExt::Avx2.as_llvm_features().contains("+sse2"));
        assert!(VecExt::Sve2.as_llvm_features().contains("+sve"));
        assert!(VecExt::Sve2.as_llvm_features().contains("+neon"));
        assert!(VecExt::Avx512Bw.as_llvm_features().contains("+avx512f"));
    }

    #[test]
    fn target_cpu_roundtrip() {
        let cpus = [
            TargetCpu::AppleM4,
            TargetCpu::Znver4,
            TargetCpu::Skylake,
            TargetCpu::NeoverseV1,
        ];
        for cpu in &cpus {
            assert_eq!(TargetCpu::from_str(cpu.as_llvm_str()), *cpu);
        }
    }
}
