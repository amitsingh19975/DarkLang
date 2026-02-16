use std::collections::HashSet;

use once_cell::sync::Lazy;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuFeature {
    // x86/x86-64 features
    SSE,
    SSE2,
    SSE3,
    SSSE3,
    SSE4_1,
    SSE4_2,
    AVX,
    AVX2,
    AVX512F,
    AVX512DQ,
    AVX512VL,
    AVX512BW,
    FMA,
    BMI1,
    BMI2,
    AES,
    SHA,
    POPCNT,
    LZCNT,

    // ARM features
    NEON,
    SVE,
    SVE2,
    ASIMD,
    CRC32,
    CRYPTO,
    FP,      // Floating point
    ATOMICS, // Atomic instructions
    DOTPROD, // Dot product
    SHA256,  // SHA256 instructions
    SHA512,  // SHA512 instructions

    // RISC-V extensions
    RVV, // Vector extension
    RVC, // Compressed instructions
    RVM, // Multiply/divide
    RVA, // Atomics
    RVF, // Single-precision float
    RVD, // Double-precision float

    Unknown,
}

impl CpuFeature {
    pub fn from_str(s: &str) -> Option<Self> {
        match s
            .to_lowercase()
            .replace(".", "_")
            .replace("-", "_")
            .as_str()
        {
            "sse" => Some(CpuFeature::SSE),
            "sse2" => Some(CpuFeature::SSE2),
            "sse3" => Some(CpuFeature::SSE3),
            "ssse3" => Some(CpuFeature::SSSE3),
            "sse4_1" | "sse41" => Some(CpuFeature::SSE4_1),
            "sse4_2" | "sse42" => Some(CpuFeature::SSE4_2),
            "avx" => Some(CpuFeature::AVX),
            "avx2" => Some(CpuFeature::AVX2),
            "avx512f" => Some(CpuFeature::AVX512F),
            "avx512dq" => Some(CpuFeature::AVX512DQ),
            "avx512vl" => Some(CpuFeature::AVX512VL),
            "avx512bw" => Some(CpuFeature::AVX512BW),
            "fma" => Some(CpuFeature::FMA),
            "bmi1" => Some(CpuFeature::BMI1),
            "bmi2" => Some(CpuFeature::BMI2),
            "aes" => Some(CpuFeature::AES),
            "sha" => Some(CpuFeature::SHA),
            "popcnt" => Some(CpuFeature::POPCNT),
            "lzcnt" => Some(CpuFeature::LZCNT),
            "neon" => Some(CpuFeature::NEON),
            "sve" => Some(CpuFeature::SVE),
            "sve2" => Some(CpuFeature::SVE2),
            "asimd" => Some(CpuFeature::ASIMD),
            "crc32" => Some(CpuFeature::CRC32),
            "crypto" => Some(CpuFeature::CRYPTO),
            "fp" => Some(CpuFeature::FP),
            "atomics" => Some(CpuFeature::ATOMICS),
            "dotprod" => Some(CpuFeature::DOTPROD),
            "sha256" => Some(CpuFeature::SHA256),
            "sha512" => Some(CpuFeature::SHA512),
            "rvv" => Some(CpuFeature::RVV),
            "rvc" => Some(CpuFeature::RVC),
            "rvm" => Some(CpuFeature::RVM),
            "rva" => Some(CpuFeature::RVA),
            "rvf" => Some(CpuFeature::RVF),
            "rvd" => Some(CpuFeature::RVD),
            _ => None,
        }
    }
}

// Static feature detection - done once at startup
static DETECTED_FEATURES: Lazy<CpuFeatures> = Lazy::new(|| detect_cpu_features());

/// Detect available CPU features
pub fn detect_cpu_features() -> CpuFeatures {
    let mut features = HashSet::new();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use raw_cpuid::CpuId;

        let cpuid = CpuId::new();

        // Feature Information
        if let Some(finfo) = cpuid.get_feature_info() {
            if finfo.has_sse() {
                features.insert(CpuFeature::SSE);
            }
            if finfo.has_sse2() {
                features.insert(CpuFeature::SSE2);
            }
            if finfo.has_sse3() {
                features.insert(CpuFeature::SSE3);
            }
            if finfo.has_ssse3() {
                features.insert(CpuFeature::SSSE3);
            }
            if finfo.has_sse41() {
                features.insert(CpuFeature::SSE4_1);
            }
            if finfo.has_sse42() {
                features.insert(CpuFeature::SSE4_2);
            }
            if finfo.has_avx() {
                features.insert(CpuFeature::AVX);
            }
            if finfo.has_fma() {
                features.insert(CpuFeature::FMA);
            }
            if finfo.has_aesni() {
                features.insert(CpuFeature::AES);
            }
            if finfo.has_popcnt() {
                features.insert(CpuFeature::POPCNT);
            }
        }

        // Extended Features
        if let Some(efinfo) = cpuid.get_extended_feature_info() {
            if efinfo.has_avx2() {
                features.insert(CpuFeature::AVX2);
            }
            if efinfo.has_bmi1() {
                features.insert(CpuFeature::BMI1);
            }
            if efinfo.has_bmi2() {
                features.insert(CpuFeature::BMI2);
            }
            if efinfo.has_avx512f() {
                features.insert(CpuFeature::AVX512F);
            }
            if efinfo.has_avx512dq() {
                features.insert(CpuFeature::AVX512DQ);
            }
            if efinfo.has_avx512vl() {
                features.insert(CpuFeature::AVX512VL);
            }
            if efinfo.has_avx512bw() {
                features.insert(CpuFeature::AVX512BW);
            }
            if efinfo.has_sha() {
                features.insert(CpuFeature::SHA);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_os = "macos")]
        {
            // All Apple Silicon chips have these features
            features.insert(CpuFeature::NEON);
            features.insert(CpuFeature::ASIMD);
            features.insert(CpuFeature::FP);
            features.insert(CpuFeature::CRC32);
            features.insert(CpuFeature::CRYPTO);
            features.insert(CpuFeature::AES);
            features.insert(CpuFeature::SHA256);

            // M1 and later have these
            features.insert(CpuFeature::ATOMICS);
            features.insert(CpuFeature::DOTPROD);

            // Try to detect using sysctl
            #[cfg(target_os = "macos")]
            {
                use std::process::Command;

                // Check for specific CPU features using sysctl
                if let Ok(output) = Command::new("sysctl")
                    .arg("-n")
                    .arg("hw.optional.arm.FEAT_SHA512")
                    .output()
                {
                    if output.stdout.starts_with(b"1") {
                        features.insert(CpuFeature::SHA512);
                    }
                }
            }
        }

        // Linux ARM64
        #[cfg(target_os = "linux")]
        {
            use libc::{AT_HWCAP, AT_HWCAP2, getauxval};

            unsafe {
                let hwcap = getauxval(AT_HWCAP);

                // Check for NEON (ASIMD)
                const HWCAP_ASIMD: libc::c_ulong = 1 << 1;
                if hwcap & HWCAP_ASIMD != 0 {
                    features.insert(CpuFeature::NEON);
                    features.insert(CpuFeature::ASIMD);
                }

                // Check for CRC32
                const HWCAP_CRC32: libc::c_ulong = 1 << 7;
                if hwcap & HWCAP_CRC32 != 0 {
                    features.insert(CpuFeature::CRC32);
                }

                // Check for crypto
                const HWCAP_AES: libc::c_ulong = 1 << 3;
                if hwcap & HWCAP_AES != 0 {
                    features.insert(CpuFeature::CRYPTO);
                }

                // Check for SVE
                const HWCAP_SVE: libc::c_ulong = 1 << 22;
                if hwcap & HWCAP_SVE != 0 {
                    features.insert(CpuFeature::SVE);
                }

                let hwcap2 = getauxval(AT_HWCAP2);

                // Check for SVE2
                const HWCAP2_SVE2: libc::c_ulong = 1 << 1;
                if hwcap2 & HWCAP2_SVE2 != 0 {
                    features.insert(CpuFeature::SVE2);
                }
            }
        }
    }

    CpuFeatures(features)
}

#[derive(Debug)]
pub struct CpuFeatures(HashSet<CpuFeature>);

impl CpuFeatures {
    /// Check if a CPU feature is available
    pub fn has_feature(&self, feature: CpuFeature) -> bool {
        self.0.contains(&feature)
    }

    /// Check if a feature is available by name
    pub fn has_feature_str(&self, feature: &str) -> bool {
        if let Some(feat) = CpuFeature::from_str(feature) {
            self.has_feature(feat)
        } else {
            false
        }
    }
}

/// Get all detected features
pub fn get_features() -> &'static CpuFeatures {
    &DETECTED_FEATURES
}
