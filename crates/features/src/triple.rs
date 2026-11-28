//! Target triple — the (arch, os, env) a compilation targets.
//!
//! Stored on the IR module. Drives conditional compilation (`cfg` evaluation selects code by this
//! triple) and codegen. Defaults to the host ([`TargetTriple::current`]); set explicitly when
//! cross-compiling.
//!
//! Note the two triples in play: this *target* triple (what the final binary is for) vs the *host*
//! the comptime VM actually runs on ([`CpuArch::current`]). They differ only when cross-compiling;
//! the comptime asm-blocker compares against the host, `cfg` against the target.

use std::{fmt, str::FromStr};

use crate::{cpu::CpuArch, os::OperatingSystem};

/// The C-library / toolchain flavor, the fourth component of a triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetEnv {
    /// Nothing to say (bare metal, wasm, macOS).
    None,
    Gnu,
    Musl,
    Msvc,
    Android,
    Eabi,
    EabiHf,
}

impl TargetEnv {
    pub const fn as_str(self) -> &'static str {
        match self {
            TargetEnv::None => "",
            TargetEnv::Gnu => "gnu",
            TargetEnv::Musl => "musl",
            TargetEnv::Msvc => "msvc",
            TargetEnv::Android => "android",
            TargetEnv::Eabi => "eabi",
            TargetEnv::EabiHf => "eabihf",
        }
    }

    /// `gnueabihf` and the like are read as their base: the float-ABI suffix is not kept.
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            // the shader stage of a Vulkan triple (`spirv64-unknown-vulkan1.3-compute`)
            "" | "compute" | "vertex" | "fragment" | "pixel" | "geometry" | "library" | "mesh"
            | "amplification" | "callable" | "raygeneration" | "intersection" | "anyhit"
            | "closesthit" | "miss" | "hull" | "domain" => TargetEnv::None,
            "gnu" | "gnueabi" | "gnueabihf" | "gnuabi64" | "gnuabin32" | "gnux32" | "gnuspe" => {
                TargetEnv::Gnu
            }
            "musl" | "musleabi" | "musleabihf" => TargetEnv::Musl,
            "msvc" => TargetEnv::Msvc,
            "android" | "androideabi" => TargetEnv::Android,
            "eabi" | "elf" => TargetEnv::Eabi,
            "eabihf" => TargetEnv::EabiHf,
            _ => return None,
        })
    }

    /// What a triple for `os` means without saying.
    pub const fn default_for(os: OperatingSystem) -> Self {
        match os {
            OperatingSystem::Linux => TargetEnv::Gnu,
            OperatingSystem::Windows => TargetEnv::Msvc,
            OperatingSystem::Android => TargetEnv::Android,
            _ => TargetEnv::None,
        }
    }

    pub const fn current() -> Self {
        #[cfg(target_env = "gnu")]
        return TargetEnv::Gnu;
        #[cfg(target_env = "musl")]
        return TargetEnv::Musl;
        #[cfg(target_env = "msvc")]
        return TargetEnv::Msvc;
        #[cfg(not(any(target_env = "gnu", target_env = "musl", target_env = "msvc")))]
        return TargetEnv::None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetTriple {
    pub arch: CpuArch,
    pub os: OperatingSystem,
    pub env: TargetEnv,
    /// The byte order when the triple says it against the architecture's default: `powerpc64le`, `mipsel`, `mips64el`,
    /// `powerpcle`, `sparcel` are little endian. `None` is the default of `arch` (see [`CpuArch::is_little_endian`]).
    pub little: Option<bool>,
}

/// Why a triple string was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseTargetError {
    /// Fewer than `arch-vendor-os`.
    Shape(String),
    UnknownArch(String),
    UnknownOs(String),
    UnknownEnv(String),
}

impl fmt::Display for ParseTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseTargetError::Shape(s) => {
                write!(
                    f,
                    "invalid target `{s}`: expected arch-vendor-os[-env][:cpu], or `native`"
                )
            }
            ParseTargetError::UnknownArch(s) => write!(f, "unknown architecture `{s}`"),
            ParseTargetError::UnknownOs(s) => write!(f, "unknown operating system `{s}`"),
            ParseTargetError::UnknownEnv(s) => write!(f, "unknown environment `{s}`"),
        }
    }
}

impl std::error::Error for ParseTargetError {}

impl TargetTriple {
    /// The host triple the compiler is running on.
    pub const fn current() -> Self {
        let arch = CpuArch::current();
        let little = cfg!(target_endian = "little");
        Self {
            arch,
            os: OperatingSystem::current(),
            env: TargetEnv::current(),
            // the byte order this program was built for, kept only when the architecture's default is the other (`powerpc64le`)
            little: if arch.is_little_endian() == little { None } else { Some(little) },
        }
    }

    /// `arch` and `os` with the environment that `os` implies.
    pub const fn new(arch: CpuArch, os: OperatingSystem) -> Self {
        Self {
            arch,
            os,
            env: TargetEnv::default_for(os),
            little: None,
        }
    }

    /// Whether memory holds a multi-byte integer least significant byte first: what the triple says, else what the
    /// architecture does.
    pub const fn is_little_endian(&self) -> bool {
        match self.little {
            Some(little) => little,
            None => self.arch.is_little_endian(),
        }
    }

    pub const fn with_env(mut self, env: TargetEnv) -> Self {
        self.env = env;
        self
    }

    pub const fn pointer_width(&self) -> u32 {
        self.arch.bits()
    }

    pub const fn is_64bit(&self) -> bool {
        self.arch.bits() == 64
    }

    pub const fn is_32bit(&self) -> bool {
        self.arch.bits() == 32
    }

    /// Only the x86-64 System V and Darwin ABIs reserve a 128-byte red zone below the stack
    /// pointer.
    pub fn has_red_zone(&self) -> bool {
        use OperatingSystem::*;
        self.arch == CpuArch::X86_64 && matches!(self.os, Linux | MacOS | Darwin | FreeBSD)
    }

    /// The vendor a triple for this target would carry.
    fn vendor(&self) -> &'static str {
        use OperatingSystem::*;
        match self.os {
            MacOS | Darwin | IOS | TvOS | WatchOS | VisionOS => "apple",
            Cuda => "nvidia",
            AmdHsa => "amd",
            Windows if matches!(self.arch, CpuArch::X86_64 | CpuArch::X86_32) => "pc",
            _ => "unknown",
        }
    }

    /// The full `arch-vendor-os[-env]` string a backend expects (`aarch64-apple-darwin`).
    pub fn llvm_string(&self) -> String {
        let os = match self.os {
            OperatingSystem::MacOS => "darwin".to_owned(),
            other => other.to_string(),
        };
        match self.env {
            TargetEnv::None => format!("{}-{}-{}", self.arch.llvm_name(), self.vendor(), os),
            env => format!(
                "{}-{}-{}-{}",
                self.arch.llvm_name(),
                self.vendor(),
                os,
                env.as_str()
            ),
        }
    }
}

impl FromStr for TargetTriple {
    type Err = ParseTargetError;

    /// `arch-vendor-os[-env]`. The vendor is ignored. The environment may carry an ABI suffix
    /// (`gnueabihf`), which is read as its base.
    fn from_str(s: &str) -> Result<Self, ParseTargetError> {
        let s = s.trim();
        let parts: Vec<&str> = s.splitn(4, '-').collect();
        if parts.len() < 3 {
            return Err(ParseTargetError::Shape(s.to_owned()));
        }
        // the architectures that are big endian unless the name says `le` or `el`
        let (arch_name, little) = match parts[0].to_ascii_lowercase().as_str() {
            "powerpc64le" | "ppc64le" => ("powerpc64", Some(true)),
            "powerpcle" | "ppcle" | "ppc32le" => ("powerpc", Some(true)),
            "mipsel" => ("mips", Some(true)),
            "mips64el" => ("mips64", Some(true)),
            "sparcel" => ("sparc", Some(true)),
            _ => (parts[0], None),
        };
        let arch = CpuArch::from_str(arch_name)
            .ok_or_else(|| ParseTargetError::UnknownArch(parts[0].to_owned()))?;
        // `vulkan1.3`, `ios17.0`, `freebsd14`: the version is not part of the system
        let os_name = parts[2].trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
        let os = OperatingSystem::from_str(os_name)
            .ok_or_else(|| ParseTargetError::UnknownOs(parts[2].to_owned()))?;
        let env = match parts.get(3) {
            Some(e) => {
                TargetEnv::parse(e).ok_or_else(|| ParseTargetError::UnknownEnv((*e).to_owned()))?
            }
            None => TargetEnv::default_for(os),
        };
        Ok(Self {
            arch,
            os,
            env,
            little,
        })
    }
}

impl Default for TargetTriple {
    fn default() -> Self {
        Self::current()
    }
}

impl fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // a byte order other than the architecture's default is part of its name
        match (self.little, self.arch) {
            (Some(true), CpuArch::Ppc64) => write!(f, "powerpc64le-{}", self.os),
            (Some(true), CpuArch::Ppc32) => write!(f, "powerpcle-{}", self.os),
            (Some(true), CpuArch::Mips32) => write!(f, "mipsel-{}", self.os),
            (Some(true), CpuArch::Mips64) => write!(f, "mips64el-{}", self.os),
            (Some(true), CpuArch::Sparc32) => write!(f, "sparcel-{}", self.os),
            _ => write!(f, "{}-{}", self.arch, self.os),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_print() {
        let t: TargetTriple = "x86_64-unknown-linux-gnu".parse().unwrap();
        assert_eq!(
            (t.arch, t.os, t.env),
            (CpuArch::X86_64, OperatingSystem::Linux, TargetEnv::Gnu)
        );
        assert_eq!(t.llvm_string(), "x86_64-unknown-linux-gnu");
        let t: TargetTriple = "aarch64-apple-darwin".parse().unwrap();
        assert_eq!(t.llvm_string(), "aarch64-apple-darwin");
        let t: TargetTriple = "armv7-unknown-linux-gnueabihf".parse().unwrap();
        assert_eq!(t.arch, CpuArch::AArch32);
        assert!(t.is_32bit());
        let t: TargetTriple = "wasm32-unknown-none".parse().unwrap();
        assert_eq!(t.env, TargetEnv::None);
    }

    #[test]
    fn llvm_architectures_parse() {
        for arch in [
            "sparc",
            "sparcv9",
            "s390x",
            "avr",
            "msp430",
            "hexagon",
            "bpfel",
            "lanai",
            "xcore",
            "ve",
            "loongarch32",
            "loongarch64",
            "nvptx",
            "nvptx64",
            "spirv32",
            "spirv64",
            "amdgcn",
        ] {
            let t: TargetTriple = format!("{arch}-unknown-none")
                .parse()
                .unwrap_or_else(|e| panic!("{arch}: {e}"));
            assert_eq!(t.arch.llvm_name(), arch);
        }
        let t: TargetTriple = "s390x-ibm-linux-gnu".parse().unwrap();
        assert!(t.is_64bit() && !t.arch.is_little_endian() && !t.is_little_endian());
        // the little endian variants of the architectures that default to big endian
        for (triple, little, bits) in [
            ("powerpc64le-unknown-linux-gnu", true, 64),
            ("powerpc64-unknown-linux-gnu", false, 64),
            ("mipsel-unknown-linux-gnu", true, 32),
            ("mips64el-unknown-linux-gnuabi64", true, 64),
            ("mips-unknown-linux-gnu", false, 32),
            ("aarch64_be-unknown-linux-gnu", false, 64),
            ("aarch64-unknown-linux-gnu", true, 64),
        ] {
            let t: TargetTriple = triple.parse().unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                (t.is_little_endian(), t.pointer_width()),
                (little, bits),
                "{triple}"
            );
        }
        assert_eq!(
            "powerpc64le-unknown-linux-gnu"
                .parse::<TargetTriple>()
                .unwrap()
                .to_string(),
            "powerpc64le-linux"
        );
        for (triple, bits, little) in [
            ("aarch64_be-unknown-linux-gnu", 64, false),
            ("armeb-unknown-linux-gnueabi", 32, false),
            ("arm64_32-apple-watchos", 32, true),
        ] {
            let t: TargetTriple = triple.parse().unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                (t.pointer_width(), t.arch.is_little_endian()),
                (bits, little),
                "{triple}"
            );
        }
        for triple in [
            "nvptx64-nvidia-cuda",
            "amdgcn-amd-amdhsa",
            "wasm32-unknown-wasi",
            "wasm32-unknown-emscripten",
            "aarch64-unknown-fuchsia",
            "x86_64-unknown-uefi",
            "aarch64-apple-tvos",
            "aarch64-apple-visionos",
        ] {
            let t: TargetTriple = triple.parse().unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                t.llvm_string().split('-').next(),
                triple.split('-').next(),
                "{triple}"
            );
        }
        for triple in [
            "spirv64-unknown-unknown",
            "spirv64-unknown-vulkan1.3-compute",
            "spirv32-unknown-opencl",
            "aarch64-apple-ios17.0",
        ] {
            let t: TargetTriple = triple.parse().unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                t.arch.llvm_name().starts_with("spirv"),
                triple.starts_with("spirv"),
                "{triple}"
            );
        }
        let t: TargetTriple = "avr-unknown-none".parse().unwrap();
        assert_eq!(t.pointer_width(), 16);
    }

    #[test]
    fn rejects_bad_triples() {
        assert!(matches!(
            "x86_64-linux".parse::<TargetTriple>(),
            Err(ParseTargetError::Shape(_))
        ));
        assert!(matches!(
            "vax-unknown-linux".parse::<TargetTriple>(),
            Err(ParseTargetError::UnknownArch(_))
        ));
        assert!(matches!(
            "x86_64-unknown-plan9".parse::<TargetTriple>(),
            Err(ParseTargetError::UnknownOs(_))
        ));
        assert!(matches!(
            "".parse::<TargetTriple>(),
            Err(ParseTargetError::Shape(_))
        ));
    }

    #[test]
    fn queries() {
        let t: TargetTriple = "x86_64-unknown-linux-gnu".parse().unwrap();
        assert!(t.is_64bit() && t.has_red_zone());
        let t: TargetTriple = "x86_64-pc-windows-msvc".parse().unwrap();
        assert!(!t.has_red_zone());
        assert_eq!(t.llvm_string(), "x86_64-pc-windows-msvc");
    }
}
