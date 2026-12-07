//! The MLIR and LLVM side of the compiler.
//!
//! The IR is kept as it is until the compiler forks: one path lowers it for the VM, the other goes here. [`frontend`]
//! takes source through the checks to the IR that MLIR gets (`asm.block` already `llvm.inline_asm`), and [`jit`] hands it
//! to MLIR (through `melior`): the dialects MLIR has are lowered by its own conversion passes to the `llvm` dialect, MLIR
//! translates that to LLVM IR, and [`orc`] compiles it with LLVM's ORCv2 `LLJIT` (called directly, so what is compiled, when and
//! on which thread is ours to decide). Our IR prints the core dialects (`func`, `arith`, `cf`, `scf`, ...) in
//! MLIR's own syntax, so [`build`] needs no encoding for most of them. The module is built with MLIR's builder API, not printed and parsed.

pub mod aot;
pub mod asm_jit;
pub mod boxed;
pub mod build;
pub mod costs;
pub mod diff;
pub mod dilm;
pub mod frontend;
pub mod gen_dialect;
pub mod guard;
pub mod inline;
pub mod inspect;
pub mod jit;
pub mod orc;
mod softfloat;
mod speculate;
pub mod tier;

#[cfg(test)]
mod lowering_tests;
#[cfg(test)]
mod dialect_tests;
#[cfg(test)]
mod dilm_tests;
#[cfg(test)]
mod unit_tests;
#[cfg(test)]
mod tests;
