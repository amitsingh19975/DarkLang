use crate::parser::ir::{flags::OpFlags, ids::OpId, module::Module};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassTarget {
    /// The module op. Once.
    Module,
    /// Every `func.func`.
    Function,
    /// Every op with this name, `"scf.for"`.
    Named(&'static str),
    /// Every op carrying all of these flags (`OpFlags::SYMBOL_TABLE`, `OpFlags::ISOLATED_FROM_ABOVE`).
    Flagged(OpFlags),
    /// Every op in the searched subtree.
    Any,
}

impl PassTarget {
    pub fn matches(&self, module: &Module, op: OpId) -> bool {
        match self {
            PassTarget::Module => op == module.root,
            // `func.func` is an ordinary op in this IR: there is no function detail to look for
            PassTarget::Function => module.get_string(module.op(op).name) == "func.func",
            PassTarget::Named(name) => module.get_string(module.op(op).name) == *name,
            PassTarget::Flagged(flags) => module.op(op).flags.contains(*flags),
            PassTarget::Any => true,
        }
    }

    pub fn is_isolated(&self) -> bool {
        match self {
            PassTarget::Function => true,
            PassTarget::Flagged(f) => f.contains(OpFlags::ISOLATED_FROM_ABOVE),
            _ => false,
        }
    }
}
