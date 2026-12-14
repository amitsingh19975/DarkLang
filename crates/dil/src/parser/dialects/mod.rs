pub mod affine;
pub mod aggregate;
pub mod arith;
pub mod asm;
pub mod builtin;
pub mod cf;
pub mod complex;
pub mod coro;
/// The `dyn` dialect (`dyn` is a keyword in Rust).
pub mod dyn_;
pub mod func;
/// The `gen` dialect (`gen` is a reserved word in Rust 2024).
pub mod generic;
pub mod index;
pub mod gpu;
pub mod linalg;
pub mod llvm;
pub mod math;
pub mod memref;
pub mod rewrite;
pub mod scf;
pub(crate) mod shaped;
pub mod tables;
pub mod target;
pub mod tensor;
pub mod typedef;
pub mod ub;
pub mod vector;
