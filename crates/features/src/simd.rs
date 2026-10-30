macro_rules! select_native_simd {
    () => {
        // =====================================================================
        // x86 / x86_64 — AVX2
        //
        // 256-bit YMM registers. All types are natively supported by the
        // `wide` crate.
        // =====================================================================
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "avx2"
        ))]
        pub mod native {
            pub const BITS: usize = 256;
            pub const ALIGN: usize = 32;

            pub const I8_LANES: usize = 32;
            pub const I16_LANES: usize = 16;
            pub const I32_LANES: usize = 8;
            pub const I64_LANES: usize = 4;
            pub const U8_LANES: usize = 32;
            pub const U16_LANES: usize = 16;
            pub const U32_LANES: usize = 8;
            pub const U64_LANES: usize = 4;
            pub const F32_LANES: usize = 8;
            pub const F64_LANES: usize = 4;

            pub type I8 = wide::i8x32;
            pub type I16 = wide::i16x16;
            pub type I32 = wide::i32x8;
            pub type I64 = wide::i64x4;

            pub type U8 = wide::u8x32;
            pub type U16 = wide::u16x16;
            pub type U32 = wide::u32x8;
            pub type U64 = wide::u64x4;

            pub type F32 = wide::f32x8;
            pub type F64 = wide::f64x4;

            pub type B8 = wide::i8x32;
            pub type B16 = wide::i16x16;
            pub type B32 = wide::i32x8;
            pub type B64 = wide::i64x4;
        }

        // =====================================================================
        // x86 / x86_64 — SSE2 / SSE4.1 baseline (no AVX2, no AVX-512)
        //
        // 128-bit XMM registers. SSE2 is the guaranteed baseline for all
        // x86_64 targets; SSE4.1 is required for integer min/max ops but the
        // `wide` crate abstracts over this.
        // =====================================================================
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2"),
            not(target_feature = "avx512f")
        ))]
        pub mod native {
            pub const BITS: usize = 128;
            pub const ALIGN: usize = 16;

            pub const I8_LANES: usize = 16;
            pub const I16_LANES: usize = 8;
            pub const I32_LANES: usize = 4;
            pub const I64_LANES: usize = 2;
            pub const U8_LANES: usize = 16;
            pub const U16_LANES: usize = 8;
            pub const U32_LANES: usize = 4;
            pub const U64_LANES: usize = 2;
            pub const F32_LANES: usize = 4;
            pub const F64_LANES: usize = 2;

            pub type I8 = wide::i8x16;
            pub type I16 = wide::i16x8;
            pub type I32 = wide::i32x4;
            pub type I64 = wide::i64x2;

            pub type U8 = wide::u8x16;
            pub type U16 = wide::u16x8;
            pub type U32 = wide::u32x4;
            pub type U64 = wide::u64x2;

            pub type F32 = wide::f32x4;
            pub type F64 = wide::f64x2;

            pub type B8 = wide::i8x16;
            pub type B16 = wide::i16x8;
            pub type B32 = wide::i32x4;
            pub type B64 = wide::i64x2;
        }

        // =====================================================================
        // ARM / AArch64 — NEON
        //
        // 128-bit NEON registers (both arm and aarch64 expose 128-bit vectors).
        // The `wide` crate uses NEON intrinsics automatically when the target
        // supports them; no additional feature flag is required.
        // =====================================================================
        #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
        pub mod native {
            pub const BITS: usize = 128;
            pub const ALIGN: usize = 16;

            pub const I8_LANES: usize = 16;
            pub const I16_LANES: usize = 8;
            pub const I32_LANES: usize = 4;
            pub const I64_LANES: usize = 2;
            pub const U8_LANES: usize = 16;
            pub const U16_LANES: usize = 8;
            pub const U32_LANES: usize = 4;
            pub const U64_LANES: usize = 2;
            pub const F32_LANES: usize = 4;
            pub const F64_LANES: usize = 2;

            pub type I8 = wide::i8x16;
            pub type I16 = wide::i16x8;
            pub type I32 = wide::i32x4;
            pub type I64 = wide::i64x2;

            pub type U8 = wide::u8x16;
            pub type U16 = wide::u16x8;
            pub type U32 = wide::u32x4;
            pub type U64 = wide::u64x2;

            pub type F32 = wide::f32x4;
            pub type F64 = wide::f64x2;

            pub type B8 = wide::i8x16;
            pub type B16 = wide::i16x8;
            pub type B32 = wide::i32x4;
            pub type B64 = wide::i64x2;
        }

        // =====================================================================
        // WASM32 — simd128
        //
        // WebAssembly 128-bit SIMD (simd128 proposal). Enabled with
        // RUSTFLAGS="-C target-feature=+simd128" or via .cargo/config.toml.
        // The `wide` crate lowers to wasm SIMD intrinsics automatically.
        // =====================================================================
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        pub mod native {
            pub const BITS: usize = 128;
            pub const ALIGN: usize = 16;

            pub const I8_LANES: usize = 16;
            pub const I16_LANES: usize = 8;
            pub const I32_LANES: usize = 4;
            pub const I64_LANES: usize = 2;
            pub const U8_LANES: usize = 16;
            pub const U16_LANES: usize = 8;
            pub const U32_LANES: usize = 4;
            pub const U64_LANES: usize = 2;
            pub const F32_LANES: usize = 4;
            pub const F64_LANES: usize = 2;

            pub type I8 = wide::i8x16;
            pub type I16 = wide::i16x8;
            pub type I32 = wide::i32x4;
            pub type I64 = wide::i64x2;

            pub type U8 = wide::u8x16;
            pub type U16 = wide::u16x8;
            pub type U32 = wide::u32x4;
            pub type U64 = wide::u64x2;

            pub type F32 = wide::f32x4;
            pub type F64 = wide::f64x2;

            pub type B8 = wide::i8x16;
            pub type B16 = wide::i16x8;
            pub type B32 = wide::i32x4;
            pub type B64 = wide::i64x2;
        }

        // =====================================================================
        // RISC-V — V extension
        //
        // RISC-V Vector (RVV) is a scalable-vector ISA; physical register width
        // (VLEN) ranges from 128 to 65536 bits and is discovered at runtime.
        // The `wide` crate has limited RVV support and always falls back to
        // 128-bit fixed-width vectors, which is safe on any RVV implementation
        // since VLEN >= 128 is guaranteed by the spec.
        // =====================================================================
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        pub mod native {
            pub const BITS: usize = 128;
            pub const ALIGN: usize = 16;

            pub const I8_LANES: usize = 16;
            pub const I16_LANES: usize = 8;
            pub const I32_LANES: usize = 4;
            pub const I64_LANES: usize = 2;
            pub const U8_LANES: usize = 16;
            pub const U16_LANES: usize = 8;
            pub const U32_LANES: usize = 4;
            pub const U64_LANES: usize = 2;
            pub const F32_LANES: usize = 4;
            pub const F64_LANES: usize = 2;

            pub type I8 = wide::i8x16;
            pub type I16 = wide::i16x8;
            pub type I32 = wide::i32x4;
            pub type I64 = wide::i64x2;

            pub type U8 = wide::u8x16;
            pub type U16 = wide::u16x8;
            pub type U32 = wide::u32x4;
            pub type U64 = wide::u64x2;

            pub type F32 = wide::f32x4;
            pub type F64 = wide::f64x2;

            pub type B8 = wide::i8x16;
            pub type B16 = wide::i16x8;
            pub type B32 = wide::i32x4;
            pub type B64 = wide::i64x2;
        }

        // =====================================================================
        // Scalar fallback
        //
        // Covers: wasm32 without simd128, wasm64, PowerPC, MIPS, s390x,
        // SPARC, LoongArch, bare-metal / embedded targets, and anything else.
        // `wide` will emit portable Rust which LLVM may or may not auto-vectorise
        // depending on the target's capabilities.
        // =====================================================================
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )))]
        pub mod native {
            pub const BITS: usize = 128;
            pub const ALIGN: usize = 16;

            pub const I8_LANES: usize = 16;
            pub const I16_LANES: usize = 8;
            pub const I32_LANES: usize = 4;
            pub const I64_LANES: usize = 2;
            pub const U8_LANES: usize = 16;
            pub const U16_LANES: usize = 8;
            pub const U32_LANES: usize = 4;
            pub const U64_LANES: usize = 2;
            pub const F32_LANES: usize = 4;
            pub const F64_LANES: usize = 2;

            pub type I8 = wide::i8x16;
            pub type I16 = wide::i16x8;
            pub type I32 = wide::i32x4;
            pub type I64 = wide::i64x2;

            pub type U8 = wide::u8x16;
            pub type U16 = wide::u16x8;
            pub type U32 = wide::u32x4;
            pub type U64 = wide::u64x2;

            pub type F32 = wide::f32x4;
            pub type F64 = wide::f64x2;

            pub type B8 = wide::i8x16;
            pub type B16 = wide::i16x8;
            pub type B32 = wide::i32x4;
            pub type B64 = wide::i64x2;
        }
    };
}

select_native_simd!();

// =============================================================================
// Vector extensions
// =============================================================================

use crate::{
    cpu::CpuArch,
    features::{CpuFeature, get_features},
};

/// The best SIMD capability of a target. Ordered weakest to strongest within a family, so `>=`
/// works inside one; comparing across families compiles but means nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    Neon32,
    Neon,
    Sve,
    Sve2,
    // RISC-V
    RvV,
    // Wasm
    Simd128,
}

impl VecExt {
    /// Every extension.
    pub const ALL: &'static [VecExt] = &[
        VecExt::None,
        VecExt::Sse2,
        VecExt::Sse4_2,
        VecExt::Avx,
        VecExt::Avx2,
        VecExt::Avx512F,
        VecExt::Avx512Bw,
        VecExt::Neon32,
        VecExt::Neon,
        VecExt::Sve,
        VecExt::Sve2,
        VecExt::RvV,
        VecExt::Simd128,
    ];

    /// Whether `arch` can have this extension.
    pub const fn fits(self, arch: CpuArch) -> bool {
        use VecExt::*;
        match self {
            None => true,
            Sse2 | Sse4_2 | Avx | Avx2 | Avx512F | Avx512Bw => {
                matches!(arch, CpuArch::X86_64 | CpuArch::X86_32)
            }
            Neon32 | Neon | Sve | Sve2 => {
                matches!(
                    arch,
                    CpuArch::AArch64
                        | CpuArch::AArch32
                        | CpuArch::AArch64Be
                        | CpuArch::AArch32Be
                        | CpuArch::Arm64_32
                )
            }
            RvV => matches!(arch, CpuArch::RiscV64 | CpuArch::RiscV32),
            Simd128 => matches!(arch, CpuArch::Wasm32 | CpuArch::Wasm64),
        }
    }

    /// Register width in bits; `None` for none and for scalable extensions (SVE, SVE2, RVV),
    /// whose width is a property of the running core.
    pub const fn register_bits(self) -> Option<u32> {
        use VecExt::*;
        match self {
            None | Sve | Sve2 | RvV => Option::None,
            Sse2 | Sse4_2 | Neon32 | Neon | Simd128 => Some(128),
            Avx | Avx2 => Some(256),
            Avx512F | Avx512Bw => Some(512),
        }
    }

    pub const fn is_scalable(self) -> bool {
        matches!(self, VecExt::Sve | VecExt::Sve2 | VecExt::RvV)
    }

    /// Lanes of `lane_bits` that fit one register (1 when scalable, absent, or too narrow).
    pub const fn lanes(self, lane_bits: u32) -> u32 {
        match self.register_bits() {
            Some(bits) if bits >= lane_bits && lane_bits > 0 => bits / lane_bits,
            _ => 1,
        }
    }

    /// Backend feature flags for this level, cumulative (each includes its prerequisites).
    pub const fn llvm_features(self) -> &'static str {
        use VecExt::*;
        match self {
            None => "",
            Sse2 => "+sse,+sse2",
            Sse4_2 => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2",
            Avx => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx",
            Avx2 => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2",
            Avx512F => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2,+avx512f",
            Avx512Bw => "+sse,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,+avx,+avx2,+avx512f,+avx512bw",
            Neon32 | Neon => "+neon",
            Sve => "+neon,+sve",
            Sve2 => "+neon,+sve,+sve2",
            RvV => "+v",
            Simd128 => "+simd128",
        }
    }

    /// What every CPU of the architecture has: no detection needed.
    pub const fn baseline(arch: CpuArch) -> Self {
        match arch {
            CpuArch::X86_64 => VecExt::Sse2,
            CpuArch::AArch64 => VecExt::Neon,
            CpuArch::AArch32 => VecExt::Neon32,
            CpuArch::Wasm32 | CpuArch::Wasm64 => VecExt::Simd128,
            _ => VecExt::None,
        }
    }

    /// The best extension of the host's own architecture that this CPU has.
    pub fn detect_host() -> Self {
        let f = get_features();
        const CANDIDATES: &[(CpuFeature, VecExt)] = &[
            (CpuFeature::SSE2, VecExt::Sse2),
            (CpuFeature::SSE4_2, VecExt::Sse4_2),
            (CpuFeature::AVX, VecExt::Avx),
            (CpuFeature::AVX2, VecExt::Avx2),
            (CpuFeature::AVX512F, VecExt::Avx512F),
            (CpuFeature::AVX512BW, VecExt::Avx512Bw),
            (CpuFeature::NEON, VecExt::Neon32),
            (CpuFeature::ASIMD, VecExt::Neon),
            (CpuFeature::SVE, VecExt::Sve),
            (CpuFeature::SVE2, VecExt::Sve2),
            (CpuFeature::RVV, VecExt::RvV),
        ];
        CANDIDATES
            .iter()
            .filter(|(feature, _)| f.has_feature(*feature))
            .map(|&(_, ext)| ext)
            .max()
            .unwrap_or(VecExt::None)
    }
}

#[cfg(test)]
mod vec_ext_tests {
    use super::*;

    #[test]
    fn feature_strings_are_cumulative() {
        assert!(VecExt::Avx2.llvm_features().contains("+avx,"));
        assert!(VecExt::Avx2.llvm_features().contains("+sse2"));
        assert!(VecExt::Sve2.llvm_features().contains("+sve,"));
        assert!(VecExt::Sve2.llvm_features().contains("+neon"));
        assert!(VecExt::Avx512Bw.llvm_features().contains("+avx512f"));
    }

    #[test]
    fn lanes() {
        assert_eq!(VecExt::Sse2.lanes(32), 4);
        assert_eq!(VecExt::Avx2.lanes(64), 4);
        assert_eq!(VecExt::Sve2.lanes(32), 1);
        assert_eq!(VecExt::None.lanes(32), 1);
        assert_eq!(VecExt::Sse2.lanes(256), 1);
    }

    #[test]
    fn baselines() {
        assert_eq!(VecExt::baseline(CpuArch::X86_64), VecExt::Sse2);
        assert_eq!(VecExt::baseline(CpuArch::X86_32), VecExt::None);
        assert_eq!(VecExt::baseline(CpuArch::AArch64), VecExt::Neon);
    }
}
