//! Native code for the IR without LLVM.
//!
//! LLVM spends most of a debug build's time in its debug-metadata and DWARF writers and in the passes that run on code nobody will optimize. This crate is the
//! other way: [`debug`] describes what a debugger needs to know (files, lines, types, variables, where they live) and writes it as DWARF 5; [`macho`] puts code,
//! symbols and that DWARF into an object file the system linker takes. Nothing here depends on the IR or on MLIR: an emitter fills in the model while it writes
//! code, and the model is written once at the end.

pub mod debug;
pub mod macho;
