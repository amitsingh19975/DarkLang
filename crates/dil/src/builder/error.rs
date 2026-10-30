//! What can go wrong while building, and how it is told.

use std::{fmt, panic::Location};

/// One problem found while building or when finishing.
///
/// Building never stops at a problem: the call that found it returns a value that stands for
/// "no value" (see [`Value::is_poison`](super::Value::is_poison)) and anything built from that is
/// quietly skipped, so one mistake is one error, not a pile. Every error remembers the line of
/// *your* code that made the call.
#[derive(Debug, Clone)]
pub struct BuildError {
    /// What is wrong.
    pub message: String,
    /// The op being built, if there was one (`arith.addi`).
    pub op: Option<String>,
    /// The call in the caller's code.
    pub at: &'static Location<'static>,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.op {
            Some(op) => write!(
                f,
                "{}:{}: `{op}`: {}",
                self.at.file(),
                self.at.line(),
                self.message
            ),
            None => write!(f, "{}:{}: {}", self.at.file(), self.at.line(), self.message),
        }
    }
}

impl std::error::Error for BuildError {}

/// Every error a build produced, in the order they were found.
#[derive(Debug, Clone)]
pub struct BuildErrors(pub Vec<BuildError>);

impl BuildErrors {
    pub fn iter(&self) -> impl Iterator<Item = &BuildError> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether any error's message contains `text`.
    pub fn mentions(&self, text: &str) -> bool {
        self.0.iter().any(|e| e.message.contains(text))
    }
}

impl fmt::Display for BuildErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, e) in self.0.iter().enumerate() {
            if i != 0 {
                writeln!(f)?;
            }
            write!(f, "{e}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BuildErrors {}
