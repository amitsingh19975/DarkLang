//! Language Server Protocol implementation for Dark (`.dk`) and Dark Intermediate Language (`.dil`).

pub mod analysis;
pub mod diagnostics;
pub mod document;
pub mod frontend_assists;
pub mod frontend_calls;
pub mod frontend_complete;
pub mod frontend_doc;
pub mod frontend_fixes;
pub mod frontend_expand;
pub mod frontend_impl;
pub mod frontend_import;
pub mod frontend_interop;
pub mod frontend_lens;
pub mod frontend_refactor;
pub mod frontend_rename;
pub mod frontend_sem;
pub mod handlers;
pub mod index;
pub mod project;
pub mod server;
pub mod workspace;

pub use server::{run_connection, server_capabilities};
