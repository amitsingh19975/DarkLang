use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule},
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;

/// The full MLIR `math` op set (op name = `"math."` + suffix). Used to validate
/// ops, recognise them for lowering, and (the suffix) as the `vm.math` function
/// selector. Every op takes its result type from operand 0.
pub(crate) const MATH_OPS: &[&str] = &[
    // unary float — transcendental
    "math.sin",
    "math.cos",
    "math.tan",
    "math.asin",
    "math.acos",
    "math.atan",
    "math.sinh",
    "math.cosh",
    "math.tanh",
    "math.asinh",
    "math.acosh",
    "math.atanh",
    "math.exp",
    "math.exp2",
    "math.expm1",
    "math.log",
    "math.log2",
    "math.log10",
    "math.log1p",
    "math.sqrt",
    "math.rsqrt",
    "math.cbrt",
    "math.erf",
    "math.erfc",
    // unary float — rounding
    "math.ceil",
    "math.floor",
    "math.round",
    "math.roundeven",
    "math.trunc",
    // abs (generic + typed) + integer bit ops
    "math.abs",
    "math.absf",
    "math.absi",
    "math.ctlz",
    "math.cttz",
    "math.ctpop",
    // binary float
    "math.atan2",
    "math.copysign",
    "math.powf",
    // mixed pow
    "math.fpowi",
    "math.ipowi",
    // ternary
    "math.fma",
];

/// Is `name` a recognised math op?
pub(crate) fn is_math_op(name: &str) -> bool {
    MATH_OPS.contains(&name)
}

/// Result type = type of operand 0 (sin: f32→f32, powf/fma/copysign → arg0 type,
/// absi/ctlz/ctpop: int→int, fpowi: (float,int)→float). Uniform across the set.
struct MathTypeInfer;

impl IrTypeInfer for MathTypeInfer {
    fn infer(
        &self,
        _op: &Op,
        _module: &IrModule,
        operand_types: &[TypeId],
        _ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        match operand_types.first().copied() {
            Some(ty) if ty.is_valid() => InferResult::Inferred(smallvec![ty]),
            _ => InferResult::Deferred,
        }
    }
}

static INFER_MATH: MathTypeInfer = MathTypeInfer;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MathDialect;

impl IrDialect for MathDialect {
    fn name(&self) -> &'static str {
        "math"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("math.")]
    }

    /// Only recognised math ops match — rejects typos (`math.foo`) as unknown ops.
    fn matches(&self, op_name: &str, _ctx: ParseContext) -> bool {
        is_math_op(op_name)
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        MATH_OPS
    }

    fn flags(&self, _name: &str) -> OpFlags {
        // Pure; transcendentals dominate → conservatively MAY_RAISE_FP_EXC.
        OpFlags::PURE | OpFlags::MAY_RAISE_FP_EXC
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        is_math_op(op_name).then_some(&INFER_MATH as &dyn IrTypeInfer)
    }

    /// Comptime lowering: every math op → the single `vm.math` opcode. The function
    /// selector (`sin`/`cos`/`fma`/…) is attached as a `#{ fn = "<name>" }`
    /// attribute by the lowering pass (from the original op-name suffix); the
    /// interp / encoder dispatch on it.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        is_math_op(module.get_string(op.op_name)).then_some(crate::old_parser::ops::vm::VmOp::Math)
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
