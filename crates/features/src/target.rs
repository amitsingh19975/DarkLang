//! A complete code generation target: where the code runs ([`TargetTriple`]), on which core
//! ([`CpuModel`]), with which vector extension ([`VecExt`]).
//!
//! The string form is `arch-vendor-os[-env][:cpu]`, or `native` / `native-vec` for the host
//! (`-vec` also probes the CPU for its best vector extension).
//!
//! ```text
//! aarch64-apple-darwin:apple-m4
//! x86_64-unknown-linux-gnu:znver4
//! native-vec
//! ```

use std::{fmt, str::FromStr};

use crate::{
    cpu::{CpuArch, CpuModel},
    features::{CpuFeature, get_features},
    simd::VecExt,
    triple::{ParseTargetError, TargetTriple},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    pub triple: TargetTriple,
    pub cpu: CpuModel,
    pub vec_ext: VecExt,
    /// `vec_ext` was probed from the host rather than taken from the architecture's baseline.
    pub probed: bool,
}

impl TargetSpec {
    /// A target with the architecture's baseline vector extension and the generic CPU.
    pub fn new(triple: TargetTriple) -> Self {
        TargetSpec { triple, cpu: CpuModel::Generic, vec_ext: VecExt::baseline(triple.arch), probed: false }
    }

    /// The machine the compiler runs on. `probe` also asks the CPU what vector extensions it has.
    pub fn host(probe: bool) -> Self {
        let triple = TargetTriple::current();
        TargetSpec {
            triple,
            cpu: CpuModel::Native,
            vec_ext: if probe { VecExt::detect_host() } else { VecExt::baseline(triple.arch) },
            probed: probe,
        }
    }

    pub fn arch(&self) -> CpuArch {
        self.triple.arch
    }

    pub fn pointer_width(&self) -> u32 {
        self.triple.pointer_width()
    }

    /// Lanes of `lane_bits` bits per vector register (1 when scalable or none).
    pub fn recommended_lanes(&self, lane_bits: u32) -> u32 {
        self.vec_ext.lanes(lane_bits)
    }

    pub fn max_integer_bits(&self) -> u32 {
        self.triple.arch.max_native_int_bits()
    }

    /// Hardware `f16` arithmetic (as opposed to conversion only). Judged from the host's features,
    /// so only meaningful when the target is the host.
    pub fn has_native_f16(&self) -> bool {
        let f = get_features();
        match self.triple.arch {
            CpuArch::AArch64 => f.has_feature(CpuFeature::FP),
            CpuArch::X86_64 => f.has_feature(CpuFeature::AVX512F),
            _ => false,
        }
    }

    pub fn has_native_bf16(&self) -> bool {
        let f = get_features();
        match self.triple.arch {
            CpuArch::AArch64 => f.has_feature(CpuFeature::DOTPROD),
            CpuArch::X86_64 => f.has_feature(CpuFeature::AVX512BW),
            _ => false,
        }
    }
}

impl FromStr for TargetSpec {
    type Err = ParseTargetError;

    fn from_str(s: &str) -> Result<Self, ParseTargetError> {
        let s = s.trim();
        match s {
            "native" => return Ok(Self::host(false)),
            "native-vec" => return Ok(Self::host(true)),
            _ => {}
        }
        let (triple, cpu) = match s.split_once(':') {
            Some((t, c)) => (t, c.parse::<CpuModel>().unwrap_or_default()),
            None => (s, CpuModel::Generic),
        };
        Ok(TargetSpec { cpu, ..TargetSpec::new(triple.parse()?) })
    }
}

impl fmt::Display for TargetSpec {
    /// `triple[:cpu]`, the form `FromStr` reads back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.triple.llvm_string())?;
        match &self.cpu {
            CpuModel::Generic => Ok(()),
            cpu => write!(f, ":{cpu}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu_and_derives_the_baseline() {
        let t: TargetSpec = "aarch64-apple-darwin:apple-m4".parse().unwrap();
        assert_eq!(t.cpu, CpuModel::AppleM4);
        assert_eq!(t.vec_ext, VecExt::Neon);
        assert_eq!(t.to_string(), "aarch64-apple-darwin:apple-m4");
        let t: TargetSpec = "i686-unknown-linux-gnu".parse().unwrap();
        assert_eq!(t.vec_ext, VecExt::None);
        assert_eq!(t.max_integer_bits(), 64);
        let t: TargetSpec = "wasm32-unknown-none".parse().unwrap();
        assert_eq!(t.vec_ext, VecExt::Simd128);
    }

    #[test]
    fn round_trips() {
        for s in ["x86_64-unknown-linux-gnu:znver4", "aarch64-apple-darwin", "x86_64-pc-windows-msvc"] {
            assert_eq!(s.parse::<TargetSpec>().unwrap().to_string(), s);
        }
    }

    #[test]
    fn unknown_cpu_is_passed_through() {
        let t: TargetSpec = "x86_64-unknown-linux-gnu:futurelake".parse().unwrap();
        assert_eq!(t.cpu, CpuModel::Custom("futurelake".into()));
    }

    #[test]
    fn native_specs() {
        let t: TargetSpec = "native".parse().unwrap();
        assert!(!t.probed && t.cpu == CpuModel::Native);
        let t: TargetSpec = "native-vec".parse().unwrap();
        assert!(t.probed && t.vec_ext >= VecExt::baseline(t.arch()));
    }

    #[test]
    fn errors_are_typed() {
        assert!(matches!("x86_64-linux".parse::<TargetSpec>(), Err(ParseTargetError::Shape(_))));
    }

    #[test]
    fn lanes() {
        let mut t: TargetSpec = "x86_64-unknown-linux-gnu".parse().unwrap();
        assert_eq!(t.recommended_lanes(32), 4);
        t.vec_ext = VecExt::Avx2;
        assert_eq!(t.recommended_lanes(64), 4);
        t.vec_ext = VecExt::Sve2;
        assert_eq!(t.recommended_lanes(32), 1);
    }
}
