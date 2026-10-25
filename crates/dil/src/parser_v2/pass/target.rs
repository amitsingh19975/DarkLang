use crate::parser::ir::{ids::OpId, module::Module};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassTarget {
    /// The synthetic root operation. Runs once.
    Module,
    /// Every operation with function detail attached.
    Function,
    /// Every operation with this fully-qualified operation name.
    Named(&'static str),
    /// Every operation in the searched subtree.
    Any,
}

impl PassTarget {
    pub fn matches(&self, module: &Module, op: OpId) -> bool {
        match self {
            Self::Module => op == module.root,
            Self::Function => module.op_func(op).is_some(),
            Self::Named(expected) => module.get_string(module.op(op).op_name) == *expected,
            Self::Any => true,
        }
    }
}
