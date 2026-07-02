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
