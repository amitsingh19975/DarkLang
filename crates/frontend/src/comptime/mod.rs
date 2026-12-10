//! Compile-time values and the code that computes them before the VM can (frontend-arch.md section 12.9).

pub mod code;
pub mod diag;
pub mod expansion;
pub mod fold;
pub mod host;
pub(crate) mod ir_fold;
pub mod meta;
pub mod run;
pub mod schema;
pub mod target;
pub mod token_stream;
pub mod value;
