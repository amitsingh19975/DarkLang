//! Compile-time values and the code that computes them before the VM can (frontend-arch.md section 12.9).

pub mod code;
pub mod expansion;
pub mod fold;
pub mod meta;
pub mod run;
pub mod schema;
pub mod target;
pub mod value;
