use super::op_ref::OpRef;

/// Predicate over an IR node. Used by Pass::matches() as a helper,
/// but passes may also override matches() with custom logic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpAnchor {
    Module,
    Function,
    /// Matches any op with this dialect-qualified name inside a function.
    OpName(&'static str),
    /// Always matches.
    Any,
}

impl OpAnchor {
    pub fn matches(&self, op: OpRef<'_>) -> bool {
        match (self, op) {
            (Self::Module, OpRef::Module(_)) => true,
            (Self::Function, OpRef::Function(_, _)) => true,
            (Self::OpName(name), OpRef::Op(op, module)) => ir_op_name_matches(module, op, name),
            (Self::Any, _) => true,
            _ => false,
        }
    }
}

fn ir_op_name_matches(
    module: &crate::old_parser::ir::module::IrModule,
    op: &crate::old_parser::ir::block::Op,
    name: &str,
) -> bool {
    module.get_string(op.op_name) == name
}
