use std::collections::HashMap;

use crate::{
    abi::Abi,
    cpu::{CpuArch, CpuVersion},
    features,
    os::OperatingSystem,
    triple::TargetTriple,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Predicate {
    Cpu(String),
    Os(String),
    Feature(String),
    Arch(u32),
    Abi(String),
    Endian(String),
    Config(String),
    PointerSize(u32),
    CpuVersion(String),
    OsVersion(String, u32, u32), // OS, major, minor (patch ignored for compatibility)
    OsVersionFull(String, u32, u32, u32), // OS, major, minor, patch
    UserDefined(String),
    And(Box<Predicate>, Box<Predicate>),
    Or(Box<Predicate>, Box<Predicate>),
    Not(Box<Predicate>),
}

pub struct PredicateContext {
    user_predicates: HashMap<String, bool>,
    /// The triple `cfg` predicates resolve against. Defaults to the host; set to
    /// the compile target so conditional compilation is correct when
    /// cross-compiling (an arm64 host building for x86 must see
    /// `cfg(target_arch="x86")` as true).
    target: TargetTriple,
}

impl Default for PredicateContext {
    fn default() -> Self {
        Self::new()
    }
}

impl PredicateContext {
    /// Context resolving against the host triple (legacy behaviour).
    pub fn new() -> Self {
        Self::for_target(TargetTriple::current())
    }

    /// Context resolving `cfg` against an explicit target triple.
    pub fn for_target(target: TargetTriple) -> Self {
        PredicateContext {
            user_predicates: HashMap::new(),
            target,
        }
    }

    pub fn define(&mut self, name: String, value: bool) {
        self.user_predicates.insert(name, value);
    }

    pub fn evaluate(&self, predicate: &Predicate) -> bool {
        match predicate {
            // ── Target-triple-derived: resolved against `self.target` ──────────
            Predicate::Cpu(cpu) => CpuArch::from_str(cpu) == Some(self.target.arch),
            Predicate::Os(os) => OperatingSystem::from_str(os) == Some(self.target.os),
            Predicate::Arch(bits) => self.target.arch.bits() == *bits,
            Predicate::PointerSize(size) => self.target.arch.pointer_size() == *size as usize,
            Predicate::Endian(e) => {
                (e.eq_ignore_ascii_case("little")) == self.target.arch.is_little_endian()
            }
            // ── Capability / build queries: still host-based (need a target ────
            //    capability spec for full cross-compile; correct when target=host)
            Predicate::Feature(f) => features::get_features().has_feature_str(f),
            Predicate::Abi(abi) => {
                if let Some(abi_val) = Abi::from_str(abi) {
                    abi_val.is_current()
                } else {
                    false
                }
            }
            Predicate::Config(cfg) => {
                use crate::config::BuildConfig;
                if let Some(config) = BuildConfig::from_str(cfg) {
                    config.is_current()
                } else {
                    false
                }
            }
            Predicate::CpuVersion(version) => {
                if let Some(required_version) = CpuVersion::from_str(version) {
                    required_version.is_supported()
                } else {
                    false
                }
            }
            Predicate::OsVersion(os, major, minor) => {
                if let Some(os_val) = OperatingSystem::from_str(os) {
                    if !os_val.is_current() {
                        return false;
                    }

                    if let Some((detected_major, detected_minor, _)) = OperatingSystem::version() {
                        detected_major >= *major
                            && (detected_major > *major || detected_minor >= *minor)
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            Predicate::OsVersionFull(os, major, minor, patch) => {
                if let Some(os_val) = OperatingSystem::from_str(os) {
                    if !os_val.is_current() {
                        return false;
                    }

                    if let Some((detected_major, detected_minor, detected_patch)) =
                        OperatingSystem::version()
                    {
                        (detected_major, detected_minor, detected_patch) >= (*major, *minor, *patch)
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            Predicate::UserDefined(name) => {
                self.user_predicates.get(name).copied().unwrap_or(false)
            }
            Predicate::And(left, right) => self.evaluate(left) && self.evaluate(right),
            Predicate::Or(left, right) => self.evaluate(left) || self.evaluate(right),
            Predicate::Not(inner) => !self.evaluate(inner),
        }
    }
}

/// Convenience function to evaluate a predicate
pub fn evaluate_predicate(predicate: &Predicate) -> bool {
    let ctx = PredicateContext::new();
    ctx.evaluate(predicate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::OperatingSystem;

    #[test]
    fn target_triple_drives_cfg_independent_of_host() {
        // Resolve against an explicit x86_64/linux target, regardless of the host
        // this test runs on.
        let target = TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux);
        let ctx = PredicateContext::for_target(target);

        assert!(ctx.evaluate(&Predicate::Cpu("x86_64".into())));
        assert!(!ctx.evaluate(&Predicate::Cpu("aarch64".into())));
        assert!(ctx.evaluate(&Predicate::Os("linux".into())));
        assert!(!ctx.evaluate(&Predicate::Os("windows".into())));
        assert!(ctx.evaluate(&Predicate::Arch(64)));
        assert!(!ctx.evaluate(&Predicate::Arch(32)));
        assert!(ctx.evaluate(&Predicate::PointerSize(8)));
        assert!(ctx.evaluate(&Predicate::Endian("little".into())));
    }

    #[test]
    fn cross_compile_32bit_target() {
        let ctx = PredicateContext::for_target(TargetTriple::new(
            CpuArch::AArch32,
            OperatingSystem::Linux,
        ));
        assert!(ctx.evaluate(&Predicate::Arch(32)));
        assert!(ctx.evaluate(&Predicate::PointerSize(4)));
        assert!(ctx.evaluate(&Predicate::Cpu("arm32".into())));
    }
}
