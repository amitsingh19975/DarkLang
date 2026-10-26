//! LLVM-free ISA database. Loads a committed `*.isa.blob.zz` (produced by the
//! Python `isa_gen/` tool) into an [`Isa`] with zero-copy string access.
//!
//! Split into its own crate so the embedded blobs + loader compile independently
//! of the parser — changes there don't re-embed these bytes.

#[rustfmt::skip]
mod isa_gen;
mod blob;
mod forms;

pub use blob::*;
pub use forms::{Given, OperandCheck, Wanted};
pub use isa_gen::{arrangement, flags, optype, role};
