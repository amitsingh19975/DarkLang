//! # DIL language reference
//!
#![doc = include_str!("overview.md")]

/// Tokens, literals, comments, glued tokens.
pub mod lexical {
    #![doc = include_str!("lexical.md")]
}

/// `#name = attribute` and `!name = type`.
pub mod aliases {
    #![doc = include_str!("aliases.md")]
}

/// Every attribute value.
pub mod attributes {
    #![doc = include_str!("attributes.md")]
}

/// Scalar, shaped, function and dialect types.
pub mod types {
    #![doc = include_str!("types.md")]
}

/// Generic and custom operations, regions, blocks, locations.
pub mod operations {
    #![doc = include_str!("operations.md")]
}

/// Format strings, capture tables, `cf.panic` and `cf.assert`.
pub mod panics {
    #![doc = include_str!("panics.md")]
}

/// Affine maps and sets.
pub mod affine {
    #![doc = include_str!("affine.md")]
}

/// Inline assembly blocks.
pub mod asm {
    #![doc = include_str!("asm.md")]
}

/// GPU kernels: `gpu.launch`, choosing a device, native and WebGPU kernels.
pub mod gpu {
    #![doc = include_str!("gpu.md")]
}

/// CST to IR.
pub mod converter {
    #![doc = include_str!("converter.md")]
}

/// Making IR from Rust code.
pub mod builder {
    #![doc = include_str!("builder.md")]
}

/// Checking IR: the standard pipeline.
pub mod verify {
    #![doc = include_str!("verify.md")]
}

/// Generic functions: positional parameters, the `gen` dialect, bounds, specialization.
pub mod generics {
    #![doc = include_str!("generics.md")]
}

/// Describing an op once.
pub mod declarative {
    #![doc = include_str!("declarative.md")]
}

/// The standard dialects.
pub mod stdlib {
    #![doc = include_str!("stdlib.md")]
}

/// What is missing, limited or not done yet.
pub mod leftovers {
    #![doc = include_str!("leftovers.md")]
}

/// Writing a dialect.
pub mod dialects {
    #![doc = include_str!("dialects.md")]
}

/// Error recovery.
pub mod recovery {
    #![doc = include_str!("recovery.md")]
}

/// The whole grammar.
pub mod grammar {
    #![doc = include_str!("grammar.md")]
}

/// The test harness and suites.
pub mod testing {
    #![doc = include_str!("testing.md")]
}

/// Differences from MLIR, planned work, limits.
pub mod differences {
    #![doc = include_str!("differences.md")]
}

/// The VM and its bytecode engine.
pub mod vm {
    #![doc = include_str!("vm.md")]
}

/// Tiering, loop continuation, bets, inlining, the two levels.
pub mod jit {
    #![doc = include_str!("jit.md")]
}

/// The perf tool and its numbers.
pub mod performance {
    #![doc = include_str!("performance.md")]
}
