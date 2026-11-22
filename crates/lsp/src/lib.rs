//! Language Server Protocol implementation for Dark Intermediate Language (`.dil`).

pub mod analysis;
pub mod diagnostics;
pub mod document;
pub mod handlers;
pub mod index;
pub mod server;
pub mod workspace;

pub use server::{run_connection, server_capabilities};
