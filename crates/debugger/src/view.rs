//! What the code pane shows.

/// The representation of the code in the main pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// The IR the VM interprets (after lowering).
    Ir,
    /// The program as written, where the ops know their place in it.
    Source,
    /// Source and IR next to each other; just the IR when they are the same text or there is no source mapping.
    Both,
    /// A stage of the native pipeline (see [`NativeViews`]): MLIR, LLVM IR, machine code...
    Native(usize),
}

impl View {
    /// The next view in the tab order, given how many native stages there are.
    pub fn next(self, native: usize) -> View {
        match self {
            View::Ir => View::Source,
            View::Source => View::Both,
            View::Both if native > 0 => View::Native(0),
            View::Both => View::Ir,
            View::Native(i) if i + 1 < native => View::Native(i + 1),
            View::Native(_) => View::Ir,
        }
    }
}

/// How the native code of a function looks at each stage of the pipeline (the debugger itself does not depend on the JIT; whoever has one
/// gives these).
pub trait NativeViews: Send + Sync {
    /// The names of the stages, in order (they are the tabs).
    fn stages(&self) -> Vec<String>;
    /// `function` at `stage`, or why there is none (the optimizer inlined it, say).
    fn function(&self, stage: usize, function: &str) -> Result<NativeCode, String>;
}

/// A function at one stage of the native pipeline.
pub struct NativeCode {
    pub text: String,
    /// For each line of `text`, the line (0 based) of the program source it comes from, if it has one: what the code pane follows and highlights.
    pub lines: Vec<Option<usize>>,
}
