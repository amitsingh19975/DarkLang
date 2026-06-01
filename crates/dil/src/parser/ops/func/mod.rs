use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FuncOp {
    /// Module-level function definition: `func.def @name(...) -> !T { ... }`
    Def,
    /// Direct call: `func.call @foo(%a, %b) : (!i32, !i32) -> !i32`
    Call,
    /// Load function as a value: `func.ref @foo : !fn<!i32, !i32>`
    Ref,
    /// Indirect call through a function value: `func.call_indirect %f, %x : (...) -> !T`
    CallIndirect,
    /// First-class closure value: `%f = func.closure (%x: !i32) -> !i32 { ... }`
    Closure,
    /// Dataflow graph region: `%r = func.graph { ^n1: ... ^n2: ... }`
    /// Blocks inside a graph region may reference values defined in any other
    /// block — no SSA dominance required (unlike `SsaCfg` regions).
    Graph,
}

impl FuncOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "func.def" => Self::Def,
            "func.call" => Self::Call,
            "func.ref" => Self::Ref,
            "func.call_indirect" => Self::CallIndirect,
            "func.closure" => Self::Closure,
            "func.graph" => Self::Graph,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Def => "func.def",
            Self::Call => "func.call",
            Self::Ref => "func.ref",
            Self::CallIndirect => "func.call_indirect",
            Self::Closure => "func.closure",
            Self::Graph => "func.graph",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FuncDialect;

impl IrDialect for FuncDialect {
    fn name(&self) -> &'static str {
        "func"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("func.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            FuncOp::Def.as_str(),
            FuncOp::Call.as_str(),
            FuncOp::Ref.as_str(),
            FuncOp::CallIndirect.as_str(),
            FuncOp::Closure.as_str(),
            FuncOp::Graph.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, ctx: ParseContext) -> bool {
        match ctx {
            ParseContext::ModuleItem => name == "func.def",
            ParseContext::BlockOp => matches!(
                FuncOp::parse(name),
                Some(
                    FuncOp::Call
                        | FuncOp::Ref
                        | FuncOp::CallIndirect
                        | FuncOp::Closure
                        | FuncOp::Graph
                )
            ),
            _ => false,
        }
    }

    fn flags(&self, name: &str) -> OpFlags {
        match FuncOp::parse(name) {
            Some(FuncOp::Ref) => OpFlags::PURE,
            Some(FuncOp::Closure) => OpFlags::HAS_CALLABLE_REGION,
            Some(FuncOp::Graph) => OpFlags::HAS_GRAPH_REGION,
            // Conservatively: calls may read/write memory through the callee.
            Some(FuncOp::Call | FuncOp::CallIndirect) => {
                OpFlags::IS_CALL | OpFlags::MAY_LOAD | OpFlags::MAY_STORE
            }
            // `func.def` is a function boundary: IsolatedFromAbove — SSA values
            // from enclosing regions are not visible inside the body.
            Some(FuncOp::Def) => OpFlags::ISOLATED_FROM_ABOVE,
            None => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }
}
