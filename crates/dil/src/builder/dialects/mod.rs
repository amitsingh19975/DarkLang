//! The dialects as extension traits on [`Builder`](super::Builder): `use` the trait, call the op.
//! A dialect of your own is one more trait like these.

pub(crate) mod affine;
pub(crate) mod aggregate;
pub(crate) mod arith;
pub mod asm;
pub(crate) mod cf;
pub(crate) mod generic;
pub(crate) mod math;
pub(crate) mod memref;
pub(crate) mod scf;
mod shaped;
pub(crate) mod tensor;

pub use affine::{Aff, AffMap, AffSet, AffineCx, AffineOps, Bound};
pub use aggregate::AggregateOps;
pub use arith::ArithOps;
pub use asm::{AsmArg, AsmBlock, AsmBody, AsmInst, AsmMemory, AsmOps};
pub use cf::CfOps;
pub use generic::GenOps;
pub use math::MathOps;
pub use memref::{IntOrValue, MemrefOps};
pub use scf::{CaseBody, ScfOps};
pub use tensor::TensorOps;
