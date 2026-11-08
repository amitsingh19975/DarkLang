//! What the code pane shows.

/// The representation of the code in the main pane. More come with the JIT (MLIR, LLVM IR, machine code).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// The IR the VM interprets (after lowering).
    Ir,
    /// The program as written, where the ops know their place in it.
    Source,
    /// Source and IR next to each other; just the IR when they are the same text or there is no source mapping.
    Both,
    /// Machine code (for code the JIT compiled).
    Asm,
}

impl View {
    pub fn next(self) -> View {
        match self {
            View::Ir => View::Source,
            View::Source => View::Both,
            View::Both => View::Asm,
            View::Asm => View::Ir,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            View::Ir => "ir",
            View::Source => "source",
            View::Both => "source+ir",
            View::Asm => "asm",
        }
    }
}
