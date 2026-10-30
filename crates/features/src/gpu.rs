//! What a GPU target is: the vendor its architecture belongs to, the chip it names, and what that
//! chip can do.
//!
//! A GPU is a target like any other (`nvptx64-nvidia-cuda:sm_90`, `amdgcn-amd-amdhsa:gfx942`,
//! `spirv64-unknown-vulkan1.3`); the chip is its CPU name. NVIDIA chips are `sm_XY` with the
//! compute capability `X.Y` (`sm_90` is 9.0, `sm_100` is 10.0, a trailing `a` or `f` marks a variant
//! with more features); AMD chips are `gfx` followed by the generation, minor version and stepping
//! (`gfx90a` is 9.0 stepping `a`, `gfx1100` is 11.0.0). SPIR-V has no chip: what the device does is
//! decided when the module is loaded.

use std::cmp::Ordering;

use crate::{cpu::CpuArch, target::TargetSpec, target_features};

/// Whose GPUs an architecture runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    /// Apple GPUs, programmed through Metal.
    Apple,
    /// SPIR-V: any vendor's, decided when the module is loaded.
    Khronos,
}

impl GpuVendor {
    pub const fn as_str(self) -> &'static str {
        match self {
            GpuVendor::Nvidia => "nvidia",
            GpuVendor::Amd => "amd",
            GpuVendor::Apple => "apple",
            GpuVendor::Khronos => "khronos",
        }
    }

    /// The vendor of a device architecture; `None` for a CPU.
    pub const fn of(arch: CpuArch) -> Option<Self> {
        match arch {
            CpuArch::Nvptx32 | CpuArch::Nvptx64 => Some(GpuVendor::Nvidia),
            CpuArch::Amdgcn => Some(GpuVendor::Amd),
            CpuArch::Air32 | CpuArch::Air64 => Some(GpuVendor::Apple),
            CpuArch::Spirv32 | CpuArch::Spirv64 => Some(GpuVendor::Khronos),
            _ => None,
        }
    }

    /// The names a query may use for a vendor (`spirv` for `khronos`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "nvidia" | "cuda" => Some(GpuVendor::Nvidia),
            "amd" | "amdgpu" | "rocm" => Some(GpuVendor::Amd),
            "apple" | "metal" | "air" => Some(GpuVendor::Apple),
            "khronos" | "spirv" | "vulkan" | "opencl" => Some(GpuVendor::Khronos),
            _ => None,
        }
    }
}

/// A comparison for a version-like value: `>=8.0`, `<9`, `8.6` (which means `==`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Cmp {
    /// `>=8.0` as the comparison and the number: `major.minor`, the minor being 0 when left out.
    pub fn parse(text: &str) -> Option<(Cmp, u32, u32)> {
        let text = text.trim();
        let (cmp, rest) = match text.as_bytes() {
            [b'>', b'=', ..] => (Cmp::Ge, &text[2..]),
            [b'<', b'=', ..] => (Cmp::Le, &text[2..]),
            [b'!', b'=', ..] => (Cmp::Ne, &text[2..]),
            [b'=', b'=', ..] => (Cmp::Eq, &text[2..]),
            [b'>', ..] => (Cmp::Gt, &text[1..]),
            [b'<', ..] => (Cmp::Lt, &text[1..]),
            [b'=', ..] => (Cmp::Eq, &text[1..]),
            _ => (Cmp::Eq, text),
        };
        let rest = rest.trim();
        let (major, minor) = match rest.split_once('.') {
            Some((major, minor)) => (major, minor),
            None => (rest, "0"),
        };
        Some((cmp, major.parse().ok()?, minor.parse().ok()?))
    }

    pub fn holds(self, have: (u32, u32), want: (u32, u32)) -> bool {
        let order = have.cmp(&want);
        match self {
            Cmp::Eq => order == Ordering::Equal,
            Cmp::Ne => order != Ordering::Equal,
            Cmp::Lt => order == Ordering::Less,
            Cmp::Le => order != Ordering::Greater,
            Cmp::Gt => order == Ordering::Greater,
            Cmp::Ge => order != Ordering::Less,
        }
    }
}

/// The GPU a target is: vendor, the chip it names, and what follows from the chip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub vendor: GpuVendor,
    pub arch: CpuArch,
    /// The chip (`sm_90`, `gfx942`); empty when the target names none.
    pub chip: String,
    /// NVIDIA: the compute capability, `(9, 0)` for `sm_90`.
    pub capability: Option<(u32, u32)>,
    /// AMD: the generation, minor version and stepping, `(9, 4, 2)` for `gfx942`.
    pub gfx: Option<(u32, u32, u32)>,
    /// Apple: the Metal GPU family, `9` for `apple9` (A17 Pro, M3, M4).
    pub family: Option<u32>,
}

impl GpuInfo {
    /// What `spec` is as a GPU, or `None` when it is a CPU.
    pub fn of(spec: &TargetSpec) -> Option<Self> {
        let vendor = GpuVendor::of(spec.arch())?;
        let chip = match spec.cpu.as_str() {
            "generic" | "native" => String::new(),
            name => name.to_owned(),
        };
        let (capability, gfx, family) = match vendor {
            GpuVendor::Nvidia => (parse_sm(&chip), None, None),
            GpuVendor::Amd => (None, parse_gfx(&chip), None),
            GpuVendor::Apple => (None, None, parse_apple(&chip)),
            GpuVendor::Khronos => (None, None, None),
        };
        Some(GpuInfo {
            vendor,
            arch: spec.arch(),
            chip,
            capability,
            gfx,
            family,
        })
    }

    /// Every name [`has`](Self::has) knows.
    pub const CAPABILITIES: &'static [&'static str] = &[
        // NVIDIA
        "fp16",
        "bf16",
        "tf32",
        "fp8",
        "tensor_cores",
        "async_copy",
        "cluster",
        "tma",
        "dp4a",
        "cooperative_groups",
        // AMD
        "wave32",
        "wave64",
        "mfma",
        "wmma",
        "dot_product",
        // Apple (Metal)
        "simdgroup_matrix",
        "mesh_shaders",
        "ray_tracing",
        "hw_ray_tracing",
        "dynamic_caching",
        "tile_shaders",
    ];

    /// Whether `name` is a capability [`has`](Self::has) can answer: one of
    /// [`CAPABILITIES`](Self::CAPABILITIES), or a feature name of LLVM's AMDGPU or NVPTX tables.
    pub fn knows(name: &str) -> bool {
        Self::CAPABILITIES.contains(&name)
            || target_features::is_known_for(CpuArch::Amdgcn, name)
            || target_features::is_known_for(CpuArch::Nvptx64, name)
    }

    /// Whether LLVM says the chip enables the feature `name`.
    fn llvm_has(&self, name: &str) -> bool {
        target_features::core_has(self.arch, &self.chip, name) == Some(true)
    }

    /// Whether the chip has `capability`: one of [`CAPABILITIES`](Self::CAPABILITIES), or any feature
    /// LLVM lists for the chip (`fp8-insts`, `dot7-insts`). A target that names no chip has none of
    /// them, as nothing is known about the device. AMD answers come from LLVM's tables; NVIDIA's
    /// are by compute capability, from NVIDIA's documentation, as LLVM lists only `sm_XY` and the
    /// PTX version; Apple's are by Metal GPU family, from Apple's feature-set tables.
    pub fn has(&self, capability: &str) -> bool {
        if self.chip.is_empty() {
            return false;
        }
        let cc =
            |major: u32, minor: u32| self.capability.is_some_and(|have| have >= (major, minor));
        match (self.vendor, capability) {
            (GpuVendor::Nvidia, "fp16") => cc(5, 3),
            (GpuVendor::Nvidia, "dp4a") => cc(6, 1),
            (GpuVendor::Nvidia, "cooperative_groups") => cc(6, 0),
            (GpuVendor::Nvidia, "tensor_cores") => cc(7, 0),
            (GpuVendor::Nvidia, "bf16" | "tf32" | "async_copy") => cc(8, 0),
            (GpuVendor::Nvidia, "fp8") => cc(8, 9),
            (GpuVendor::Nvidia, "cluster" | "tma") => cc(9, 0),
            (GpuVendor::Amd, "wave64") => {
                self.llvm_has("wavefrontsize64") || self.llvm_has("gfx10-insts")
            }
            (GpuVendor::Amd, "wave32") => self.llvm_has("gfx10-insts"),
            (GpuVendor::Amd, "wmma") => self.llvm_has("gfx11-insts"),
            (GpuVendor::Amd, "mfma") => self.llvm_has("mai-insts"),
            (GpuVendor::Amd, "dot_product") => {
                target_features::core_features(self.arch, &self.chip)
                    .iter()
                    .any(|f| f.starts_with("dot") && f.ends_with("-insts"))
            }
            (GpuVendor::Apple, "fp16") => self.family.is_some(),
            (GpuVendor::Apple, "tile_shaders") => self.family.is_some_and(|n| n >= 4),
            (GpuVendor::Apple, "ray_tracing") => self.family.is_some_and(|n| n >= 6),
            (GpuVendor::Apple, "simdgroup_matrix" | "mesh_shaders") => {
                self.family.is_some_and(|n| n >= 7)
            }
            (GpuVendor::Apple, "hw_ray_tracing" | "dynamic_caching") => {
                self.family.is_some_and(|n| n >= 9)
            }
            // any other name is a feature LLVM lists for the chip
            (GpuVendor::Amd | GpuVendor::Nvidia, name) => self.llvm_has(name),
            _ => false,
        }
    }

    /// `compute_capability = ">=8.0"`: the capability against `want`; false for a chip that is not
    /// an NVIDIA one.
    pub fn capability_is(&self, cmp: Cmp, want: (u32, u32)) -> bool {
        self.capability.is_some_and(|have| cmp.holds(have, want))
    }
}

/// `sm_90`, `sm_90a`, `sm_100`: the compute capability.
fn parse_sm(chip: &str) -> Option<(u32, u32)> {
    let digits = chip
        .strip_prefix("sm_")?
        .trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let n: u32 = digits.parse().ok()?;
    Some((n / 10, n % 10))
}

/// `apple7`, `apple9`: the Metal GPU family.
fn parse_apple(chip: &str) -> Option<u32> {
    chip.strip_prefix("apple")?.parse().ok()
}

/// `gfx942`, `gfx90a`, `gfx1100`: generation, minor version, stepping.
fn parse_gfx(chip: &str) -> Option<(u32, u32, u32)> {
    let id = chip.strip_prefix("gfx")?;
    if id.len() < 3 || !id.is_ascii() {
        return None;
    }
    let (rest, step) = id.split_at(id.len() - 1);
    let (major, minor) = rest.split_at(rest.len() - 1);
    Some((
        major.parse().ok()?,
        minor.parse().ok()?,
        u32::from_str_radix(step, 16).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(spec: &str) -> GpuInfo {
        GpuInfo::of(&spec.parse().unwrap()).expect("a GPU")
    }

    #[test]
    fn chips_are_read() {
        assert_eq!(gpu("nvptx64-nvidia-cuda:sm_90").capability, Some((9, 0)));
        assert_eq!(gpu("nvptx64-nvidia-cuda:sm_90a").capability, Some((9, 0)));
        assert_eq!(gpu("nvptx64-nvidia-cuda:sm_86").capability, Some((8, 6)));
        assert_eq!(gpu("nvptx64-nvidia-cuda:sm_100").capability, Some((10, 0)));
        assert_eq!(gpu("amdgcn-amd-amdhsa:gfx942").gfx, Some((9, 4, 2)));
        assert_eq!(gpu("amdgcn-amd-amdhsa:gfx90a").gfx, Some((9, 0, 10)));
        assert_eq!(gpu("amdgcn-amd-amdhsa:gfx1100").gfx, Some((11, 0, 0)));
        assert_eq!(gpu("spirv64-unknown-vulkan1.3").vendor, GpuVendor::Khronos);
        assert_eq!(gpu("air64-apple-macosx14.0:apple9").family, Some(9));
        assert_eq!(
            gpu("air64-apple-macosx14.0:apple9").vendor,
            GpuVendor::Apple
        );
        assert!(GpuInfo::of(&"x86_64-unknown-linux-gnu".parse().unwrap()).is_none());
    }

    #[test]
    fn capabilities_follow_the_chip() {
        let hopper = gpu("nvptx64-nvidia-cuda:sm_90");
        for cap in [
            "fp16",
            "bf16",
            "tf32",
            "fp8",
            "tensor_cores",
            "async_copy",
            "cluster",
            "tma",
        ] {
            assert!(hopper.has(cap), "{cap}");
        }
        let volta = gpu("nvptx64-nvidia-cuda:sm_70");
        assert!(volta.has("tensor_cores") && volta.has("fp16"));
        assert!(!volta.has("bf16") && !volta.has("cluster"));
        assert!(
            !gpu("nvptx64-nvidia-cuda").has("fp16"),
            "no chip named, nothing known"
        );

        assert!(gpu("amdgcn-amd-amdhsa:gfx942").has("mfma"));
        assert!(!gpu("amdgcn-amd-amdhsa:gfx942").has("wmma"));
        assert!(gpu("amdgcn-amd-amdhsa:gfx1100").has("wmma"));
        assert!(
            gpu("amdgcn-amd-amdhsa:gfx1100").has("wave32")
                && gpu("amdgcn-amd-amdhsa:gfx1100").has("wave64")
        );
        assert!(!gpu("amdgcn-amd-amdhsa:gfx90a").has("wave32"));

        // AMD answers come from LLVM's tables, so a feature LLVM lists for the chip is a capability
        assert!(
            gpu("amdgcn-amd-amdhsa:gfx942").has("fp8-insts")
                && gpu("amdgcn-amd-amdhsa:gfx942").has("dot_product")
        );
        assert!(
            !gpu("amdgcn-amd-amdhsa:gfx1100").has("fp8-insts")
                && gpu("amdgcn-amd-amdhsa:gfx1100").has("dot_product")
        );
        assert!(gpu("amdgcn-amd-amdhsa:gfx1200").has("fp8-conversion-insts"));
        assert!(
            GpuInfo::knows("fp8-insts")
                && GpuInfo::knows("tensor_cores")
                && !GpuInfo::knows("warp_drive")
        );

        let m1 = gpu("air64-apple-macosx14.0:apple7");
        assert!(
            m1.has("simdgroup_matrix")
                && m1.has("mesh_shaders")
                && m1.has("ray_tracing")
                && m1.has("fp16")
        );
        assert!(!m1.has("hw_ray_tracing") && !m1.has("dynamic_caching"));
        let m3 = gpu("air64-apple-macosx14.0:apple9");
        assert!(m3.has("hw_ray_tracing") && m3.has("dynamic_caching"));
        assert!(
            !gpu("air64-apple-ios17.0").has("simdgroup_matrix"),
            "no family named, nothing known"
        );
    }

    #[test]
    fn versions_compare() {
        assert_eq!(Cmp::parse(">=8.0"), Some((Cmp::Ge, 8, 0)));
        assert_eq!(Cmp::parse("<9"), Some((Cmp::Lt, 9, 0)));
        assert_eq!(Cmp::parse("8.6"), Some((Cmp::Eq, 8, 6)));
        assert_eq!(Cmp::parse("!=7.5"), Some((Cmp::Ne, 7, 5)));
        assert_eq!(Cmp::parse("big"), None);
        let ada = gpu("nvptx64-nvidia-cuda:sm_89");
        assert!(ada.capability_is(Cmp::Ge, (8, 0)));
        assert!(ada.capability_is(Cmp::Lt, (9, 0)));
        assert!(!ada.capability_is(Cmp::Eq, (8, 0)));
    }
}
