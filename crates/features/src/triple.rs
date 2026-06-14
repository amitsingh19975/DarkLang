//! Target triple — the (arch, os) the compilation targets.
//!
//! Stored on the IR module. Drives conditional compilation (`cfg` evaluation
//! selects code by this triple) and codegen. Defaults to the host
//! ([`TargetTriple::current`]); set explicitly when cross-compiling.
//!
//! Note the two triples in play: this *target* triple (what the final binary is
//! for) vs the *host* the comptime VM actually runs on ([`CpuArch::current`]).
//! They differ only when cross-compiling; the comptime asm-blocker compares
//! against the host, `cfg` against the target.

use crate::cpu::CpuArch;
use crate::os::OperatingSystem;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetTriple {
    pub arch: CpuArch,
    pub os: OperatingSystem,
}

impl TargetTriple {
    /// The host triple the compiler is running on.
    pub const fn current() -> Self {
        Self {
            arch: CpuArch::current(),
            os: OperatingSystem::current(),
        }
    }

    pub const fn new(arch: CpuArch, os: OperatingSystem) -> Self {
        Self { arch, os }
    }
}

impl Default for TargetTriple {
    fn default() -> Self {
        Self::current()
    }
}

impl std::fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}-{}", self.arch, self.os)
    }
}
