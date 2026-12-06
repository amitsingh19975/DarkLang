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
    target_features,
    triple::{ParseTargetError, TargetTriple},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    pub triple: TargetTriple,
    pub cpu: CpuModel,
    pub vec_ext: VecExt,
    /// `vec_ext` was probed from the host rather than taken from the architecture's baseline.
    pub probed: bool,
    /// Features asked for by name (`+avx2`) or taken away (`-aes`) on top of what the core has,
    /// as `-mattr` does, in the order written.
    pub features: Vec<String>,
}

impl TargetSpec {
    /// A target with the architecture's baseline vector extension and the generic CPU.
    pub fn new(triple: TargetTriple) -> Self {
        TargetSpec {
            triple,
            cpu: CpuModel::Generic,
            vec_ext: VecExt::baseline(triple.arch),
            probed: false,
            features: Vec::new(),
        }
    }

    /// The machine the compiler runs on. `probe` also asks the CPU what vector extensions it has.
    pub fn host(probe: bool) -> Self {
        let triple = TargetTriple::current();
        TargetSpec {
            triple,
            cpu: CpuModel::Native,
            vec_ext: if probe {
                VecExt::detect_host()
            } else {
                VecExt::baseline(triple.arch)
            },
            probed: probe,
            features: Vec::new(),
        }
    }

    pub fn arch(&self) -> CpuArch {
        self.triple.arch
    }

    /// Whether memory holds a multi-byte integer least significant byte first: what the triple says (`powerpc64le`,
    /// `aarch64_be`), else what the architecture does.
    pub fn is_little_endian(&self) -> bool {
        self.triple.is_little_endian()
    }

    /// The bytes of a line of the data cache: the core's if the table knows it, else every Apple silicon Mac's, iPhone's and
    /// the like 128, else what the architecture usually has.
    pub fn cache_line_bytes(&self) -> usize {
        if let Some(bytes) = self.cpu.cache_line_bytes() {
            return bytes;
        }
        let apple = matches!(
            self.triple.os,
            crate::os::OperatingSystem::MacOS
                | crate::os::OperatingSystem::Darwin
                | crate::os::OperatingSystem::IOS
                | crate::os::OperatingSystem::TvOS
                | crate::os::OperatingSystem::WatchOS
                | crate::os::OperatingSystem::VisionOS
        );
        if apple && matches!(self.triple.arch, CpuArch::AArch64) {
            return 128;
        }
        self.triple.arch.cache_line_bytes()
    }

    /// The data caches, closest first. The host (`native`, compiling for the machine it runs on) asks the system what it has; every
    /// other target gets the same generic levels, with its architecture's line, until it is tuned.
    pub fn cache_levels(&self) -> Vec<crate::cache::CacheLevel> {
        if self.cpu == CpuModel::Native && self.triple.arch.is_current() {
            if let Some((levels, _)) = crate::cache::host() {
                return levels;
            }
        }
        crate::cache::for_target(
            self.triple.arch,
            self.triple.os,
            self.vec_ext,
            self.cache_line_bytes(),
        )
    }

    /// The bytes of the closest data cache, 0 when there is none: what a tile of a loop nest should fit in.
    pub fn l1_data_bytes(&self) -> usize {
        self.cache_levels().first().map_or(0, |l| l.size)
    }

    /// How far apart data written by different threads should be to not share a line (at least the line; see
    /// [`CpuArch::false_sharing_bytes`]).
    pub fn false_sharing_bytes(&self) -> usize {
        self.cache_line_bytes()
            .max(self.triple.arch.false_sharing_bytes())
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

    /// Whether the target has the CPU feature `name` (`avx2`, `sse4.2`, `neon`, `sve`, `fp16`):
    /// one the architecture always has, the core it names has, its vector extension implies, or
    /// that was asked for (`+name`), unless it was taken away (`-name`). A target that is the host
    /// (`native`) asks the CPU itself, which knows features no table lists.
    pub fn has_feature(&self, name: &str) -> bool {
        self.feature(name).unwrap_or(false)
    }

    /// [`has_feature`](Self::has_feature), or `None` when nothing is known about `name` for this
    /// target: a feature no table lists, or one the host's detection cannot see. A check that must
    /// not reject what it cannot judge (an instruction's required features) uses this.
    pub fn feature(&self, name: &str) -> Option<bool> {
        // the last mention of the feature in the target string wins
        for entry in self.features.iter().rev() {
            let (enabled, feature) = match entry.as_bytes().first() {
                Some(b'-') => (false, &entry[1..]),
                Some(b'+') => (true, &entry[1..]),
                _ => (true, entry.as_str()),
            };
            if target_features::same_feature(feature, name) {
                return Some(enabled);
            }
        }
        if self.cpu == CpuModel::Native && self.triple.arch.is_current() {
            return CpuFeature::from_str(name).map(|_| get_features().has_feature_str(name));
        }
        // what LLVM says the core has; the vector extension is what is left for architectures
        // it has no processors for
        let listed = target_features::core_has(self.triple.arch, self.cpu.as_str(), name);
        if listed == Some(true) {
            return Some(true);
        }
        let wanted = name.trim().to_ascii_lowercase().replace(['.', '-'], "_");
        let by_extension = self
            .vec_ext
            .llvm_features()
            .split(',')
            .filter_map(|f| f.strip_prefix('+'))
            .any(|f| f.to_ascii_lowercase().replace(['.', '-'], "_") == wanted);
        match (listed, by_extension) {
            (_, true) => Some(true),
            (Some(false), false) => Some(false),
            (None, false) => None,
            (Some(true), _) => unreachable!("returned above"),
        }
    }

    /// Whether `name` is a feature [`has_feature`](Self::has_feature) can answer for some target:
    /// one a CPU feature, an LLVM table or a vector extension calls that.
    pub fn knows_feature(name: &str) -> bool {
        let wanted = name.trim().to_ascii_lowercase().replace(['.', '-'], "_");
        CpuFeature::from_str(name).is_some()
            || target_features::is_known(name)
            || VecExt::ALL.iter().any(|ext| {
                ext.llvm_features()
                    .split(',')
                    .filter_map(|f| f.strip_prefix('+'))
                    .any(|f| f.to_ascii_lowercase().replace(['.', '-'], "_") == wanted)
            })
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
        // `triple[:cpu[,+feature][,-feature]...]`
        let (triple, tail) = match s.split_once(':') {
            Some((t, rest)) => (t, rest),
            None => (s, ""),
        };
        let mut parts = tail.split(',').map(str::trim);
        let cpu = parts
            .next()
            .map(|c| c.parse::<CpuModel>().unwrap_or_default())
            .unwrap_or_default();
        let features: Vec<String> = parts.filter(|f| !f.is_empty()).map(str::to_owned).collect();
        let mut spec = TargetSpec::new(triple.parse()?);
        // a named core says more than its architecture's baseline does
        if let Some(ext) = target_features::vec_ext_of(spec.triple.arch, cpu.as_str())
            .filter(|ext| ext.fits(spec.triple.arch))
        {
            if ext > spec.vec_ext || spec.vec_ext == VecExt::None {
                spec.vec_ext = ext;
            }
        }
        Ok(TargetSpec {
            cpu,
            features,
            ..spec
        })
    }
}

impl fmt::Display for TargetSpec {
    /// `triple[:cpu[,+feature...]]`, the form `FromStr` reads back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.triple.llvm_string())?;
        if self.cpu == CpuModel::Generic && self.features.is_empty() {
            return Ok(());
        }
        write!(f, ":{}", self.cpu)?;
        for feature in &self.features {
            write!(f, ",{feature}")?;
        }
        Ok(())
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
        for s in [
            "x86_64-unknown-linux-gnu:znver4",
            "aarch64-apple-darwin",
            "x86_64-pc-windows-msvc",
        ] {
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
        assert!(matches!(
            "x86_64-linux".parse::<TargetSpec>(),
            Err(ParseTargetError::Shape(_))
        ));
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

    #[test]
    fn any_llvm_core_answers_from_the_generated_tables() {
        // cores the `CpuModel` table has no variant for: LLVM's own tables decide
        let haswell: TargetSpec = "x86_64-unknown-linux-gnu:haswell".parse().unwrap();
        assert!(
            haswell.has_feature("avx2")
                && haswell.has_feature("fma")
                && haswell.has_feature("bmi2")
        );
        assert!(!haswell.has_feature("avx512f"));
        assert_eq!(
            haswell.vec_ext,
            VecExt::Avx2,
            "derived from the core's features"
        );
        let icl: TargetSpec = "x86_64-unknown-linux-gnu:icelake-server".parse().unwrap();
        assert!(icl.has_feature("avx512bw") && icl.has_feature("vaes"));
        assert_eq!(icl.vec_ext, VecExt::Avx512Bw);
        let m4: TargetSpec = "aarch64-apple-darwin:apple-m4".parse().unwrap();
        assert!(m4.has_feature("sme") && m4.has_feature("bf16") && m4.has_feature("dotprod"));
        assert!(m4.has_feature("fp16"), "an alias of LLVM's fullfp16");
        let a53: TargetSpec = "aarch64-unknown-linux-gnu:cortex-a53".parse().unwrap();
        assert!(a53.has_feature("crc") && !a53.has_feature("dotprod") && !a53.has_feature("sve"));
        let v2: TargetSpec = "aarch64-unknown-linux-gnu:neoverse-v2".parse().unwrap();
        assert!(v2.has_feature("sve2") && v2.vec_ext == VecExt::Sve2);
        let rv: TargetSpec = "riscv64-unknown-linux-gnu:sifive-u74".parse().unwrap();
        assert!(rv.has_feature("c") && rv.has_feature("zicsr"));
        // a core LLVM does not know is the architecture's baseline
        let odd: TargetSpec = "x86_64-unknown-linux-gnu:futurelake".parse().unwrap();
        assert!(odd.has_feature("sse2") && !odd.has_feature("avx2"));
        assert!(TargetSpec::knows_feature("avx512vnni") && TargetSpec::knows_feature("sve2"));
        assert!(!TargetSpec::knows_feature("flux-capacitor"));
    }

    #[test]
    fn the_cache_line_follows_the_architecture_and_the_core() {
        let line = |t: &str| t.parse::<TargetSpec>().unwrap().cache_line_bytes();
        assert_eq!(line("x86_64-unknown-linux-gnu"), 64);
        assert_eq!(line("aarch64-unknown-linux-gnu"), 64);
        // Apple silicon has 128 byte lines, by the system or by the core
        assert_eq!(line("aarch64-apple-darwin"), 128);
        assert_eq!(line("aarch64-apple-ios"), 128);
        // a core that differs from its architecture says so
        let mut spec: TargetSpec = "aarch64-unknown-linux-gnu".parse().unwrap();
        spec.cpu = CpuModel::AppleM2;
        assert_eq!(spec.cache_line_bytes(), 128);
        spec.cpu = CpuModel::NeoverseV1;
        assert_eq!(spec.cache_line_bytes(), 64);
        assert_eq!(line("powerpc64le-unknown-linux-gnu"), 128);
        assert_eq!(line("s390x-ibm-linux-gnu"), 256);
        assert_eq!(line("mips-unknown-linux-gnu"), 32);
        assert_eq!(line("riscv64-unknown-linux-gnu"), 64);
        assert_eq!(line("wasm32-unknown-wasi"), 64);
        assert_eq!(line("avr-unknown-none"), 1);
        assert_eq!(line("nvptx64-nvidia-cuda"), 128);
        // data written by different threads is kept two lines apart where the hardware fetches them in pairs
        let spec: TargetSpec = "x86_64-unknown-linux-gnu".parse().unwrap();
        assert_eq!(
            (spec.cache_line_bytes(), spec.false_sharing_bytes()),
            (64, 128)
        );
        let spec: TargetSpec = "riscv64-unknown-linux-gnu".parse().unwrap();
        assert_eq!(spec.false_sharing_bytes(), 64);
    }
}
