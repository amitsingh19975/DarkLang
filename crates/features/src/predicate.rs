use std::collections::HashMap;

use crate::{
    abi::Abi,
    arch, config,
    cpu::{CpuArch, CpuVersion},
    features,
    os::OperatingSystem,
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
}

impl Default for PredicateContext {
    fn default() -> Self {
        Self::new()
    }
}

impl PredicateContext {
    pub fn new() -> Self {
        PredicateContext {
            user_predicates: HashMap::new(),
        }
    }

    pub fn define(&mut self, name: String, value: bool) {
        self.user_predicates.insert(name, value);
    }

    pub fn evaluate(&self, predicate: &Predicate) -> bool {
        match predicate {
            Predicate::Cpu(cpu) => {
                if let Some(arch) = CpuArch::from_str(cpu) {
                    arch.is_current()
                } else {
                    false
                }
            }
            Predicate::Os(os) => {
                if let Some(os_val) = OperatingSystem::from_str(os) {
                    os_val.is_current()
                } else {
                    false
                }
            }
            Predicate::Feature(f) => features::get_features().has_feature_str(f),
            Predicate::Arch(bits) => arch::is_arch(*bits),
            Predicate::Abi(abi) => {
                if let Some(abi_val) = Abi::from_str(abi) {
                    abi_val.is_current()
                } else {
                    false
                }
            }
            Predicate::Endian(e) => config::is_endian(e),
            Predicate::Config(cfg) => {
                use crate::config::BuildConfig;
                if let Some(config) = BuildConfig::from_str(cfg) {
                    config.is_current()
                } else {
                    false
                }
            }
            Predicate::PointerSize(size) => arch::pointer_size() == *size as usize,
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
