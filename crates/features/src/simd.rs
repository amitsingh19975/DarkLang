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
