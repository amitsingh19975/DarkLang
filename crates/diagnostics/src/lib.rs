//! Structured diagnostics for terminal and machine consumers.
//!
//! Fixes are validated before application, including UTF-8 boundaries and
//! overlapping edits:
//!
//! ```
//! use dark_lang_diagnostics::{
//!     basic::Fix,
//!     span::Span,
//! };
//!
//! let fix = Fix::replace(Span::new(0, 3), "new", Some("rename"));
//! assert_eq!(fix.apply_to("old value", None)?, "new value");
//! # Ok::<(), dark_lang_diagnostics::basic::EditValidationError>(())
//! ```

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

pub type Style = renderer::style::Style;
pub type Color = renderer::style::Color;
