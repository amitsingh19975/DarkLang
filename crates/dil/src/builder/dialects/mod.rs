//! The dialects as extension traits on [`Builder`](super::Builder): `use` the trait, call the op.
//! A dialect of your own is one more trait like these.

pub(crate) mod affine;
pub mod asm;
pub(crate) mod aggregate;
pub(crate) mod arith;
pub(crate) mod cf;
pub(crate) mod memref;
pub(crate) mod scf;
mod shaped;
pub(crate) mod tensor;

pub use affine::{Aff, AffMap, AffSet, AffineCx, AffineOps, Bound};
pub use aggregate::AggregateOps;
pub use asm::{AsmArg, AsmBlock, AsmBody, AsmInst, AsmMemory, AsmOps};
pub use arith::ArithOps;
pub use cf::CfOps;
pub use memref::MemrefOps;
pub use scf::ScfOps;
pub use tensor::TensorOps;
