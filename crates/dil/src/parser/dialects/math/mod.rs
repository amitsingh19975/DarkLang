//! The `math` dialect: elementwise functions on floats (and a few on integers), on scalars and on shaped
//! values (`vector`, `tensor`) of them. Syntax follows MLIR, and every op is described by a table:
//! syntax, conversion, printing and type checks all come from it.
//!
//! ```text
//! %r = math.sqrt %a : f32                  one float: absf, ceil, cos, exp, floor, log, sin, tanh, ...
//! %r = math.atan2 %a, %b : f32             two floats: atan2, copysign, powf
//! %r = math.fma %a, %b, %c : f32           a * b + c, rounded once
//! %r = math.fpowi %a, %n : f32, i32        a float to an integer power
//! %r = math.absi %a : i32                  one integer: absi, ctlz, cttz, ctpop, bswap (the bytes in the other order: how
//!                                          data in the other byte order is read and written; the width is a multiple of 8)
//! %r = math.ipowi %a, %b : i32             an integer to an integer power
//! %b = math.isnan %a : f32                 -> i1 (or a shaped i1): isfinite, isinf, isnan, isnormal
//! ```
//!
//! None of them traps. Nothing is evaluated at compile time yet.

use crate::parser::{
    cst::dialect::{CstParserResult, IrCstParser},
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

const fn operand(name: &'static str, arity: Arity, constraint: Constraint) -> OperandSpec {
    OperandSpec {
        name,
        arity,
        constraint,
        ty: TypeRule::Free,
    }
}

macro_rules! same_type {
    ($(($ident:ident, $name:literal, $constraint:expr, $n:expr)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[operand("operands", Arity::Exactly($n), $constraint)],
            results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
            format: "$operands attr-dict : type($operands)",
            flags: OpFlags::PURE,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

macro_rules! float_test {
    ($(($ident:ident, $name:literal)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[operand("operand", Arity::One, Constraint::FloatLike)],
            results: &[ResultSpec { name: "result", ty: TypeRule::BoolLike("operand"), constraint: Constraint::Any }],
            format: "$operand attr-dict : type($operand)",
            flags: OpFlags::PURE,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

same_type! {
    (ABSF, "math.absf", Constraint::FloatLike, 1),
    (ACOS, "math.acos", Constraint::FloatLike, 1),
    (ACOSH, "math.acosh", Constraint::FloatLike, 1),
    (ASIN, "math.asin", Constraint::FloatLike, 1),
    (ASINH, "math.asinh", Constraint::FloatLike, 1),
    (ATAN, "math.atan", Constraint::FloatLike, 1),
    (ATANH, "math.atanh", Constraint::FloatLike, 1),
    (CBRT, "math.cbrt", Constraint::FloatLike, 1),
    (CEIL, "math.ceil", Constraint::FloatLike, 1),
    (COS, "math.cos", Constraint::FloatLike, 1),
    (COSH, "math.cosh", Constraint::FloatLike, 1),
    (ERF, "math.erf", Constraint::FloatLike, 1),
    (ERFC, "math.erfc", Constraint::FloatLike, 1),
    (EXP, "math.exp", Constraint::FloatLike, 1),
    (EXP2, "math.exp2", Constraint::FloatLike, 1),
    (EXPM1, "math.expm1", Constraint::FloatLike, 1),
    (FLOOR, "math.floor", Constraint::FloatLike, 1),
    (LOG, "math.log", Constraint::FloatLike, 1),
    (LOG10, "math.log10", Constraint::FloatLike, 1),
    (LOG1P, "math.log1p", Constraint::FloatLike, 1),
    (LOG2, "math.log2", Constraint::FloatLike, 1),
    (ROUND, "math.round", Constraint::FloatLike, 1),
    (ROUNDEVEN, "math.roundeven", Constraint::FloatLike, 1),
    (RSQRT, "math.rsqrt", Constraint::FloatLike, 1),
    (SIN, "math.sin", Constraint::FloatLike, 1),
    (SINH, "math.sinh", Constraint::FloatLike, 1),
    (SQRT, "math.sqrt", Constraint::FloatLike, 1),
    (TAN, "math.tan", Constraint::FloatLike, 1),
    (TANH, "math.tanh", Constraint::FloatLike, 1),
    (TRUNC, "math.trunc", Constraint::FloatLike, 1),
    (ATAN2, "math.atan2", Constraint::FloatLike, 2),
    (COPYSIGN, "math.copysign", Constraint::FloatLike, 2),
    (POWF, "math.powf", Constraint::FloatLike, 2),
    (FMA, "math.fma", Constraint::FloatLike, 3),
    (ABSI, "math.absi", Constraint::IntLike, 1),
    (CTLZ, "math.ctlz", Constraint::IntLike, 1),
    (CTTZ, "math.cttz", Constraint::IntLike, 1),
    (CTPOP, "math.ctpop", Constraint::IntLike, 1),
    (IPOWI, "math.ipowi", Constraint::IntLike, 2),
    (BSWAP, "math.bswap", Constraint::IntLike, 1),
}

float_test! {
    (ISFINITE, "math.isfinite"),
    (ISINF, "math.isinf"),
    (ISNAN, "math.isnan"),
    (ISNORMAL, "math.isnormal"),
}

/// `%r = math.fpowi %a, %n : f32, i32`: a float to an integer power.
static FPOWI: OpSpec = OpSpec {
    name: "math.fpowi",
    operands: &[
        operand("base", Arity::One, Constraint::FloatLike),
        operand("power", Arity::One, Constraint::IntLike),
    ],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("base"),
        constraint: Constraint::Any,
    }],
    format: "$base, $power attr-dict : type($base), type($power)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static ALL: &[&OpSpec] = &[
    &ABSF, &ACOS, &ACOSH, &ASIN, &ASINH, &ATAN, &ATANH, &CBRT, &CEIL, &COS, &COSH, &ERF, &ERFC,
    &EXP, &EXP2, &EXPM1, &FLOOR, &LOG, &LOG10, &LOG1P, &LOG2, &ROUND, &ROUNDEVEN, &RSQRT, &SIN,
    &SINH, &SQRT, &TAN, &TANH, &TRUNC, &ATAN2, &COPYSIGN, &POWF, &FMA, &ABSI, &CTLZ, &CTTZ, &CTPOP,
    &IPOWI, &BSWAP, &ISFINITE, &ISINF, &ISNAN, &ISNORMAL, &FPOWI,
];

const NAMES: &[&str] = &[
    "math.absf",
    "math.acos",
    "math.acosh",
    "math.asin",
    "math.asinh",
    "math.atan",
    "math.atanh",
    "math.cbrt",
    "math.ceil",
    "math.cos",
    "math.cosh",
    "math.erf",
    "math.erfc",
    "math.exp",
    "math.exp2",
    "math.expm1",
    "math.floor",
    "math.log",
    "math.log10",
    "math.log1p",
    "math.log2",
    "math.round",
    "math.roundeven",
    "math.rsqrt",
    "math.sin",
    "math.sinh",
    "math.sqrt",
    "math.tan",
    "math.tanh",
    "math.trunc",
    "math.atan2",
    "math.copysign",
    "math.powf",
    "math.fma",
    "math.absi",
    "math.ctlz",
    "math.cttz",
    "math.ctpop",
    "math.ipowi",
    "math.bswap",
    "math.isfinite",
    "math.isinf",
    "math.isnan",
    "math.isnormal",
    "math.fpowi",
];

fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}

crate::define_dialect_ops!(
    MathOp,
    crate::parser::ir::dialect::op_id::DialectKind::Math,
    "math",
    {
        ABSF => "absf",
        ACOS => "acos",
        ACOSH => "acosh",
        ASIN => "asin",
        ASINH => "asinh",
        ATAN => "atan",
        ATANH => "atanh",
        CBRT => "cbrt",
        CEIL => "ceil",
        COS => "cos",
        COSH => "cosh",
        ERF => "erf",
        ERFC => "erfc",
        EXP => "exp",
        EXP2 => "exp2",
        EXPM1 => "expm1",
        FLOOR => "floor",
        LOG => "log",
        LOG10 => "log10",
        LOG1P => "log1p",
        LOG2 => "log2",
        ROUND => "round",
        ROUNDEVEN => "roundeven",
        RSQRT => "rsqrt",
        SIN => "sin",
        SINH => "sinh",
        SQRT => "sqrt",
        TAN => "tan",
        TANH => "tanh",
        TRUNC => "trunc",
        ATAN2 => "atan2",
        COPYSIGN => "copysign",
        POWF => "powf",
        FMA => "fma",
        ABSI => "absi",
        CTLZ => "ctlz",
        CTTZ => "cttz",
        CTPOP => "ctpop",
        IPOWI => "ipowi",
        BSWAP => "bswap",
        ISFINITE => "isfinite",
        ISINF => "isinf",
        ISNAN => "isnan",
        ISNORMAL => "isnormal",
        FPOWI => "fpowi",
    }
);

#[derive(Debug, Default)]
pub struct MathDialect;

impl crate::parser::declarative::Declarative for MathDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

mod vm;

impl IrDialect for MathDialect {
    fn op_dialect_id(&self) -> u16 {
        MathOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        MathOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        MathOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        if crate::vm::emu::convert(ctx, module, op, emit)? {
            return Ok(true);
        }
        let name = module.get_string(module.op(op).name);
        // MLIR's integer `math.*` ops (`ctlz`, `cttz`, `ctpop`, `bswap`, `absi`, `ipowi`) require
        // signless integer types rather than `index`. Cast `index` operands/results via the target
        // pointer width so Dark's `usize`/`isize` bit intrinsics lower cleanly to MLIR/LLVM.
        if matches!(
            name,
            "math.ctlz" | "math.cttz" | "math.ctpop" | "math.bswap" | "math.absi" | "math.ipowi"
        ) {
            use crate::parser::ir::{
                mlir::{operands_of, result_type},
                types::Type,
            };
            let ty = result_type(module, op, 0).ok_or("no result")?;
            if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                let word = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let operands: Vec<_> = operands_of(module, op)
                    .into_iter()
                    .map(|v| emit.op("arith.index_cast", &[v], &[word], vec![])[0])
                    .collect();
                let target_op = if name == "math.bswap" {
                    "llvm.intr.bswap"
                } else {
                    name
                };
                let raw = emit.op(target_op, &operands, &[word], vec![])[0];
                let res = emit.op("arith.index_cast", &[raw], &[ty], vec![])[0];
                emit.replace_with(&[res]);
                return Ok(true);
            }
        }
        // MLIR has no `math.bswap`: the bytes in the other order is the intrinsic `bswap`
        if name == "math.bswap" {
            use crate::parser::ir::mlir::{operands_of, result_type};
            let operands = operands_of(module, op);
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let made = emit.op("llvm.intr.bswap", &operands, &[ty], vec![]);
            emit.replace_with(&made);
            return Ok(true);
        }
        // MLIR has no lowering of `isinf` and `isnormal`: LLVM's `is.fpclass` with the classes (bits: 0x4 negative infinity, 0x200 positive infinity, 0x8 and
        // 0x100 the normal numbers)
        if name == "math.isinf" || name == "math.isnormal" {
            use crate::parser::ir::{
                mlir::{MlirAttr, operands_of, result_type},
                types::Type,
            };
            let operands = operands_of(module, op);
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let i32t = ctx.intern_type(Type::Integer(32));
            let classes = if name == "math.isinf" { 0x204 } else { 0x108 };
            let made = emit.op(
                "llvm.intr.is.fpclass",
                &operands,
                &[ty],
                vec![("bit", MlirAttr::Int(classes, Some(i32t)))],
            );
            emit.replace_with(&made);
            return Ok(true);
        }
        Ok(false)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn mlir_op_attrs(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        crate::parser::dialects::arith::fastmath::to_mlir(module, attrs).map(|_| ())
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn name(&self) -> &'static str {
        "math"
    }

    fn op_spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("math.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        NAMES
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        find(name).map_or(OpFlags::empty(), |s| s.flags)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
    }
}

impl IrCstParser for MathDialect {
    fn parse_op(&self, p: &mut crate::parser::cst::parser::Parser, name: &str) -> CstParserResult {
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl crate::parser::convert::dialect::IrConverter for MathDialect {
    fn convert_op(
        &self,
        cx: &mut crate::parser::convert::dialect::OpConv<'_, '_>,
        name: &str,
    ) -> crate::parser::convert::dialect::ConvertResult {
        use crate::parser::convert::dialect::ConvertResult;
        match find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for MathDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "math.absf" => "Floating-point absolute value.",
            "math.absi" => "Integer absolute value.",
            "math.acos" | "math.acosh" | "math.asin" | "math.asinh" | "math.atan" | "math.atanh"
            | "math.cos" | "math.cosh" | "math.sin" | "math.sinh" | "math.tan" | "math.tanh" => {
                "Elementwise trigonometric / hyperbolic function on floats."
            }
            "math.atan2" => "Two-argument arc tangent `atan2(y, x)`.",
            "math.cbrt" => "Cube root.",
            "math.ceil" => "Rounds upward toward `+inf`.",
            "math.floor" => "Rounds downward toward `-inf`.",
            "math.round" => "Rounds to nearest integer, halfway cases away from zero.",
            "math.roundeven" => "Rounds to nearest integer, halfway cases to even.",
            "math.trunc" => "Truncates fractional part toward zero.",
            "math.copysign" => "Returns magnitude of first operand with sign of second.",
            "math.erf" => "Gauss error function.",
            "math.erfc" => "Complementary error function `1 - erf(x)`.",
            "math.exp" => "Base-e exponential `e^x`.",
            "math.exp2" => "Base-2 exponential `2^x`.",
            "math.expm1" => "Computes `e^x - 1` accurately for small `x`.",
            "math.log" => "Natural logarithm `ln(x)`.",
            "math.log2" => "Base-2 logarithm.",
            "math.log10" => "Base-10 logarithm.",
            "math.log1p" => "Computes `ln(1 + x)` accurately for small `x`.",
            "math.sqrt" => "Square root.",
            "math.rsqrt" => "Reciprocal square root `1 / sqrt(x)`.",
            "math.powf" => "Floating-point power `a^b`.",
            "math.fpowi" => "Floating-point base raised to an integer power.",
            "math.ipowi" => "Integer base raised to an integer power.",
            "math.fma" => "Fused multiply-add `a * b + c` with a single rounding.",
            "math.ctlz" => "Count leading zero bits.",
            "math.cttz" => "Count trailing zero bits.",
            "math.ctpop" => "Population count (number of set 1-bits).",
            "math.bswap" => "Byte-swaps an integer whose bit width is a multiple of 8.",
            "math.isfinite" => "Returns `i1` (or shaped `i1`) true when operand is finite (not NaN or Inf).",
            "math.isinf" => "Returns `i1` (or shaped `i1`) true when operand is `+Inf` or `-Inf`.",
            "math.isnan" => "Returns `i1` (or shaped `i1`) true when operand is NaN.",
            "math.isnormal" => "Returns `i1` (or shaped `i1`) true when operand is a normal floating-point number.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_snippets};
        if line_prefix.contains("math.") {
            if let Some(brace) = line_prefix.rfind('{') {
                let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
                if !line_prefix[brace + 1..].contains('}') && !before.ends_with('=') {
                    push_matching_snippets(
                        &[(
                            "fastmath",
                            "fastmath = \"${1|fast,reassoc,nnan,ninf,nsz,arcp,contract,afn,none|}\"",
                            "IEEE float fast-math flags (maps to #arith.fastmath<...>)",
                        )],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                }
            }
        }
    }
}
