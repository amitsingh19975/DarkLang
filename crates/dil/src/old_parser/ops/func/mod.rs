use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::old_parser::{
    ir::{
        block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule, types::IrType,
    },
    op::{
        CallInterface, InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags,
        ParseContext,
    },
};

pub mod cst_parser;

/// `func.closure` result type = the closure's function type, built from its
/// Callable-region params (inputs) and return signature (outputs).
struct ClosureTypeInfer;

impl IrTypeInfer for ClosureTypeInfer {
    fn infer(
        &self,
        op: &Op,
        module: &IrModule,
        _operand_types: &[TypeId],
        ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        let (inputs, outputs): (Vec<TypeId>, Vec<TypeId>) = op
            .regions
            .first()
            .map(|&r| {
                let region = module.region(r);
                (
                    region.params.iter().map(|p| p.ty).collect(),
                    region.ret.clone(),
                )
            })
            .unwrap_or_default();
        // Params carry explicit annotations; defer only if something is unresolved.
        if inputs.iter().chain(&outputs).any(|t| !t.is_valid()) {
            return InferResult::Deferred;
        }
        let ft = ctx.intern_type(IrType::FuncType { inputs, outputs });
        InferResult::Inferred(smallvec![ft])
    }
}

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
            ParseContext::Op => matches!(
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
            // from enclosing regions are not visible inside the body. It is also
            // a named symbol (`@name`) in its enclosing symbol table.
            Some(FuncOp::Def) => OpFlags::ISOLATED_FROM_ABOVE | OpFlags::IS_SYMBOL,
            None => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        match FuncOp::parse(op_name) {
            Some(FuncOp::Closure) => Some(&ClosureTypeInfer),
            _ => None,
        }
    }

    /// Comptime lowering: `func.call/call_indirect/ref → vm.*`. `func.def` is NOT
    /// lowered — the comptime function stays a `#const func.def` with a vm body
    /// (no vm.func container). `func.closure` (capture region) and `func.graph`
    /// (dataflow region) need structural lowering, so they're left for that pass.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        use crate::old_parser::ops::vm::VmOp;
        Some(match FuncOp::parse(module.get_string(op.op_name))? {
            FuncOp::Call => VmOp::Call,
            FuncOp::CallIndirect => VmOp::CallIndirect,
            FuncOp::Ref => VmOp::Ref,
            // Container / structural — not 1:1 lowered.
            FuncOp::Def | FuncOp::Closure | FuncOp::Graph => return None,
        })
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

    fn call_info(&self, module: &IrModule, op: &Op) -> Option<CallInterface> {
        debug_assert!(op.dialect == Some(self.name()));
        // `func.call` (direct `@callee`) + `func.call_indirect` (`%fn` value).
        match FuncOp::parse(module.get_string(op.op_name))? {
            FuncOp::Call | FuncOp::CallIndirect => CallInterface::from_generic(op),
            _ => None,
        }
    }
}
