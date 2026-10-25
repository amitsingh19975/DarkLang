use ahash::AHashMap;

use super::{manager::PassManager, pass::Pass};

/// Factory function type for creating passes by name.
type PassFactory = Box<dyn Fn() -> Box<dyn Pass>>;

/// Registry mapping pass names to their factory functions.
pub struct PassRegistry {
    passes: AHashMap<&'static str, PassFactory>,
}

impl PassRegistry {
    pub fn new() -> Self {
        Self {
            passes: AHashMap::new(),
        }
    }

    pub fn register<P: Pass>(&mut self, name: &'static str, factory: impl Fn() -> P + 'static) {
        self.passes
            .insert(name, Box::new(move || Box::new(factory())));
    }

    pub fn create(&self, name: &str) -> Result<Box<dyn Pass>, PipelineError> {
        self.passes
            .get(name)
            .map(|f| f())
            .ok_or_else(|| PipelineError::UnknownPass(name.to_owned()))
    }
}

impl Default for PassRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
pub enum PipelineError {
    UnknownPass(String),
    ParseError(String),
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownPass(name) => write!(f, "unknown pass: '{name}'"),
            Self::ParseError(msg) => write!(f, "pipeline parse error: {msg}"),
        }
    }
}

/// Parses a pipeline string into a `PassManager`.
///
/// Syntax (simplified — no nesting yet):
/// ```text
/// verify,type-check,arm64-verify
/// ```
pub struct PipelineParser {
    pub registry: PassRegistry,
}

impl PipelineParser {
    pub fn new(registry: PassRegistry) -> Self {
        Self { registry }
    }

    pub fn parse(&self, s: &str, pm: &mut PassManager) -> Result<(), PipelineError> {
        for token in s.split(',') {
            let name = token.trim();
            if name.is_empty() {
                continue;
            }
            let pass = self.registry.create(name)?;
            pm.add_pass_boxed(pass);
        }
        Ok(())
    }
}
