//! Which ops a pipeline runs on.

use crate::parser::ir::{flags::OpFlags, ids::OpId, module::Module};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassTarget {
    /// The module op. Once.
    Module,
    /// Every op with function detail (`func.func`).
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
            PassTarget::Function => module.op_func(op).is_some(),
            PassTarget::Named(name) => module.get_string(module.op(op).name) == *name,
            PassTarget::Flagged(flags) => module.op(op).flags.contains(*flags),
            PassTarget::Any => true,
        }
    }

    /// Whether targets of this kind cannot see each other's ops, so a read-only pass may run on
    /// them at the same time. True for `Function` and for `Flagged(ISOLATED_FROM_ABOVE)`.
    pub fn is_isolated(&self) -> bool {
        match self {
            PassTarget::Function => true,
            PassTarget::Flagged(f) => f.contains(OpFlags::ISOLATED_FROM_ABOVE),
            _ => false,
        }
    }
}
