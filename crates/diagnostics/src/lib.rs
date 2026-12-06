// The renderer is built ahead of its callers (layout, styles, fix preview): not every helper is
// used yet.
#![recursion_limit = "256"]

use std::sync::{Arc, OnceLock};

use code_registry::DiagnosticCodeRegistry;
use errors::diganostic_error::register_all_codes;

pub mod annotated_string;
pub mod basic;
pub mod code_registry;
pub mod collection;
pub mod config;
pub mod consumer;
pub mod converter;
pub mod emitter;
pub mod errors;
pub mod location;
pub mod machine;
pub mod renderer;
pub mod span;
pub mod stacktrace;
pub mod theme;

pub type Style = renderer::style::Style;
pub type Color = renderer::style::Color;

pub fn code_registry() -> Arc<DiagnosticCodeRegistry> {
    static REGISTRY: OnceLock<Arc<DiagnosticCodeRegistry>> = OnceLock::new();
    Arc::clone(REGISTRY.get_or_init(|| {
        let codes = Arc::new(DiagnosticCodeRegistry::new());
        register_all_codes(&codes);
        codes
    }))
}
