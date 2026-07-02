use std::{collections::BTreeSet, sync::RwLock};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeRegistryError {
    Invalid(String),
    Duplicate(String),
    Unknown(String),
}

impl std::fmt::Display for CodeRegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(code) => write!(f, "invalid diagnostic code `{code}`"),
            Self::Duplicate(code) => write!(f, "diagnostic code `{code}` is already registered"),
            Self::Unknown(code) => write!(f, "diagnostic code `{code}` is not registered"),
        }
    }
}

impl std::error::Error for CodeRegistryError {}

pub struct DiagnosticCodeRegistry {
    codes: RwLock<BTreeSet<String>>,
}

impl DiagnosticCodeRegistry {
    pub fn new() -> Self {
        Self {
            codes: RwLock::new(BTreeSet::new()),
        }
    }

    pub fn register(&self, code: impl Into<String>) -> Result<(), CodeRegistryError> {
        let code = code.into();
        if code.is_empty()
            || !code.chars().all(|character| {
                character.is_ascii_uppercase() || character.is_ascii_digit() || character == '-'
            })
        {
            return Err(CodeRegistryError::Invalid(code));
        }
        if !self
            .codes
            .write()
            .expect("diagnostic code registry")
            .insert(code.clone())
        {
            return Err(CodeRegistryError::Duplicate(code));
        }
        Ok(())
    }

    pub fn contains(&self, code: &str) -> bool {
        self.codes
            .read()
            .expect("diagnostic code registry")
            .contains(code)
    }

    pub fn require(&self, code: &str) -> Result<(), CodeRegistryError> {
        if self.contains(code) {
            Ok(())
        } else {
            Err(CodeRegistryError::Unknown(code.to_owned()))
        }
    }

    pub fn codes(&self) -> Vec<String> {
        self.codes
            .read()
            .expect("diagnostic code registry")
            .iter()
            .cloned()
            .collect()
    }
}

impl Default for DiagnosticCodeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_and_duplicate_codes() {
        let registry = DiagnosticCodeRegistry::new();
        registry.register("E001").unwrap();
        assert_eq!(
            registry.register("E001"),
            Err(CodeRegistryError::Duplicate("E001".into()))
        );
        assert!(matches!(
            registry.register("bad code"),
            Err(CodeRegistryError::Invalid(_))
        ));
        assert_eq!(
            registry.require("E404"),
            Err(CodeRegistryError::Unknown("E404".into()))
        );
    }
}
