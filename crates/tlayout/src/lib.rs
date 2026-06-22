//! `tlayout` — a from-scratch, CSS-inspired (de-warted) terminal layout engine.
//!
//! This crate currently scaffolds the **text engine**: the measure-leaf of the
//! eventual layout protocol, and a standalone subsystem reusable by diagnostics.
//!
//! Pipeline: ① itemize → ② measure → ③ wrap → ④ align → ⑤ render.
//!
//! Design principle: CSS vocabulary, corrected semantics — correct behaviour is
//! the default (e.g. text never overflows its box; long words emergency-break).
//!
//! NOTE: all pass bodies are `todo!()` stubs pending implementation.
#![allow(dead_code)]

pub mod anim;
pub mod annotated;
pub mod backend;
pub mod cell;
pub mod config;
pub mod engine;
pub mod events;
pub mod geom;
pub mod layout;
#[cfg(feature = "live")]
pub mod live;
pub mod measure;
pub mod reactive;
pub mod render;
pub mod source;
pub mod style;
pub mod text_style;
pub mod view;
pub mod wrap;

pub use annotated::{Builder as AnnotatedBuilder, SpanStyle, annotated};
pub use engine::TextEngine;
pub use style::{Attrs, Color, Style};
pub use text_style::TextStyle;
