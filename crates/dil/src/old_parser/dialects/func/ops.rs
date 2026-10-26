//! The `func` op set — function definition and calls.

use crate::parser::op_flags::OpFlags;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FuncOp {
    /// `func.def [vis] @name(params) -> !ret { body }` — a module-item decl.
    Def,
    /// `%r = func.call @callee(%a, %b) : (!T, !U) -> !V` — direct call.
    Call,
    /// `%r = func.call_indirect %f(%a) : (!T) -> !V` — call through a value.
    CallIndirect,
    /// `%f = func.ref @foo : !fn<...>` — load a function as a first-class value.
    Ref,
    /// `%f = func.closure (%x: !i32) -> !i32 { ^entry: ... }` — a closure value
    /// (anonymous; captures values from the enclosing scope).
    Closure,
    /// `%r = func.graph { ^n1: ... ^n2: ... }` — a dataflow (graph) region: blocks
    /// may reference each other's values with no SSA dominance requirement.
    Graph,
}

impl FuncOp {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "func.def" => Self::Def,
            "func.call" => Self::Call,
            "func.call_indirect" => Self::CallIndirect,
            "func.ref" => Self::Ref,
            "func.closure" => Self::Closure,
            "func.graph" => Self::Graph,
            _ => return None,
        })
    }

    /// `ref`/`closure` are pure (no effects); calls/def/graph are not.
    pub fn flags(self) -> OpFlags {
        match self {
            Self::Def => OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL,
            // Until interprocedural effect summaries exist, a call is allowed
            // to touch arbitrary memory.
            Self::Call | Self::CallIndirect => {
                OpFlags::CALL | OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }
            Self::Ref | Self::Closure => OpFlags::PURE,
            Self::Graph => OpFlags::empty(),
        }
    }
}

pub const VALID_OPS: &[&str] = &[
    "func.def",
    "func.call",
    "func.call_indirect",
    "func.ref",
    "func.closure",
    "func.graph",
];
