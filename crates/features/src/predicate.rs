use std::collections::HashMap;

use crate::{
    abi::Abi,
    cpu::{CpuArch, CpuVersion},
    features,
    os::OperatingSystem,
    target::TargetSpec,
    triple::TargetTriple,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Predicate {
    /// The target's architecture (`aarch64`, `x86_64`, `wasm32`, …).
    Cpu(String),
    /// The family of the target's architecture (`x86`, `arm`, `riscv`, …).
    Family(String),
    /// The named core being compiled for (`apple-m4`, `znver4`; `generic` when none).
    Model(String),
    Os(String),
    /// The target's environment (`gnu`, `musl`, `msvc`, …; empty when it has none).
    Env(String),
    /// The target is a GPU of this vendor (`nvidia`, `amd`, `khronos`), or any (`any`).
    Gpu(String),
    /// A GPU capability of the chip the target names (`tensor_cores`, `bf16`, `mfma`, …).
    GpuFeature(String),
    /// The compute capability of an NVIDIA chip, compared: `Ge`, 8, 0 is `sm_80` or later.
    ComputeCapability(crate::gpu::Cmp, u32, u32),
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
    /// The whole target (core and vector extension, not only the triple), when known: `Feature`
    /// and `Abi` are then answered for it instead of for the host.
    spec: Option<TargetSpec>,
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
            spec: None,
        }
    }

    /// Context resolving everything about `spec`, the CPU features and the ABI too: what a
    /// cross-compile asks, as the host's CPU says nothing about the target's.
    pub fn for_spec(spec: TargetSpec) -> Self {
        PredicateContext {
            user_predicates: HashMap::new(),
            target: spec.triple,
            spec: Some(spec),
        }
    }

    pub fn define(&mut self, name: String, value: bool) {
        self.user_predicates.insert(name, value);
    }

    pub fn evaluate(&self, predicate: &Predicate) -> bool {
        match predicate {
            // ── Target-triple-derived: resolved against `self.target` ──────────
            Predicate::Cpu(cpu) => CpuArch::from_str(cpu) == Some(self.target.arch),
            Predicate::Os(os) => {
                OperatingSystem::from_str(os).is_some_and(|os| same_os(os, self.target.os))
            }
            Predicate::Gpu(vendor) => {
                match (&self.spec, crate::gpu::GpuVendor::of(self.target.arch)) {
                    (_, None) => false,
                    (_, Some(_)) if vendor.eq_ignore_ascii_case("any") => true,
                    (_, Some(own)) => crate::gpu::GpuVendor::from_name(vendor) == Some(own),
                }
            }
            Predicate::GpuFeature(name) => self
                .spec
                .as_ref()
                .and_then(crate::gpu::GpuInfo::of)
                .is_some_and(|gpu| gpu.has(name)),
            Predicate::ComputeCapability(cmp, major, minor) => self
                .spec
                .as_ref()
                .and_then(crate::gpu::GpuInfo::of)
                .is_some_and(|gpu| gpu.capability_is(*cmp, (*major, *minor))),
            Predicate::Family(family) => self.target.arch.family().eq_ignore_ascii_case(family),
            Predicate::Env(env) => self.target.env.as_str().eq_ignore_ascii_case(env),
            Predicate::Model(model) => {
                let own = self.spec.as_ref().map_or("generic", |s| s.cpu.as_str());
                own.eq_ignore_ascii_case(model)
            }
            Predicate::Arch(bits) => self.target.arch.bits() == *bits,
            Predicate::PointerSize(size) => self.target.arch.pointer_size() == *size as usize,
            Predicate::Endian(e) => {
                (e.eq_ignore_ascii_case("little")) == self.target.arch.is_little_endian()
            }
            // ── Capability / build queries: still host-based (need a target ────
            //    capability spec for full cross-compile; correct when target=host)
            Predicate::Feature(f) => match &self.spec {
                Some(spec) => spec.has_feature(f),
                None => features::get_features().has_feature_str(f),
            },
            Predicate::Abi(abi) => match Abi::from_str(abi) {
                Some(abi_val) if self.spec.is_some() => abi_val == Abi::for_target(&self.target),
                Some(abi_val) => abi_val.is_current(),
                None => false,
            },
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

/// Whether two operating systems are the same one: macOS and Darwin are.
fn same_os(a: OperatingSystem, b: OperatingSystem) -> bool {
    let apple = |os| matches!(os, OperatingSystem::MacOS | OperatingSystem::Darwin);
    a == b || (apple(a) && apple(b))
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

    #[test]
    fn a_target_spec_answers_features_family_and_model_for_itself() {
        let spec: TargetSpec = "aarch64-apple-darwin:apple-m4".parse().unwrap();
        let ctx = PredicateContext::for_spec(spec);
        assert!(ctx.evaluate(&Predicate::Family("arm".into())));
        assert!(!ctx.evaluate(&Predicate::Family("x86".into())));
        assert!(ctx.evaluate(&Predicate::Model("apple-m4".into())));
        assert!(!ctx.evaluate(&Predicate::Model("znver4".into())));
        // the target's features, not the machine this runs on
        assert!(ctx.evaluate(&Predicate::Feature("neon".into())));
        assert!(!ctx.evaluate(&Predicate::Feature("avx2".into())));
        assert!(ctx.evaluate(&Predicate::Abi("aapcs".into())));
        assert!(ctx.evaluate(&Predicate::Os("darwin".into())));
        assert!(ctx.evaluate(&Predicate::Os("macos".into())));

        let zen: TargetSpec = "x86_64-unknown-linux-gnu:znver4".parse().unwrap();
        let ctx = PredicateContext::for_spec(zen);
        assert!(ctx.evaluate(&Predicate::Feature("avx2".into())));
        assert!(ctx.evaluate(&Predicate::Feature("sse4.2".into())));
        assert!(ctx.evaluate(&Predicate::Feature("avx512bw".into())));
        assert!(!ctx.evaluate(&Predicate::Feature("neon".into())));
        assert!(ctx.evaluate(&Predicate::Env("gnu".into())));
        assert!(ctx.evaluate(&Predicate::Abi("sysv".into())));

        let plain: TargetSpec = "x86_64-unknown-linux-gnu".parse().unwrap();
        let ctx = PredicateContext::for_spec(plain);
        assert!(ctx.evaluate(&Predicate::Feature("sse2".into())));
        assert!(!ctx.evaluate(&Predicate::Feature("avx2".into())));
        assert!(ctx.evaluate(&Predicate::Model("generic".into())));
    }
}
