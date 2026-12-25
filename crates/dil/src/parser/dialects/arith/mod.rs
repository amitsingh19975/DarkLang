//! The `arith` dialect: integer and floating point arithmetic on scalars and on shaped values
//! (`vector`, `tensor`) of them. Syntax follows MLIR:
//!
//! ```text
//! %c = arith.constant 42 : i32            arith.constant dense<[1, 2]> : tensor<2xi32>
//! %r = arith.addi %a, %b : i32            (any integer binary op; also addf, mulf, ...)
//! %b = arith.cmpi slt, %a, %b : i32       -> i1 (or a shaped i1)
//! %r = arith.select %c, %a, %b : i32
//! %w = arith.extsi %a : i32 to i64        (and the other casts)
//! ```
//!
//! Every op accepts a trailing `{attrs}` dictionary before its type.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod algebra;
/// The rewrites of the rows and of the float flags.
pub fn algebra_patterns(set: &mut crate::parser::rewrite::PatternSet) {
    algebra::add_patterns(set);
    floatpoly::add_patterns(set);
}
pub(crate) use algebra::identity as algebra_identity;
pub(crate) use algebra::{Algebra, Elem, Same, of as algebra_of};
mod convert;
mod cst_parser;
mod dump;
mod identity;
pub mod fastmath;
mod floatpoly;
mod specs;

mod ops;
pub(crate) use ops::{OpClass, classify};

mod mlir;

crate::define_dialect_ops!(
    ArithOp,
    crate::parser::ir::dialect::op_id::DialectKind::Arith,
    "arith",
    {
        CONSTANT => "constant",
        ADDI => "addi",
        SUBI => "subi",
        MULI => "muli",
        DIVSI => "divsi",
        DIVUI => "divui",
        REMSI => "remsi",
        REMUI => "remui",
        CEILDIVSI => "ceildivsi",
        CEILDIVUI => "ceildivui",
        FLOORDIVSI => "floordivsi",
        ANDI => "andi",
        ORI => "ori",
        XORI => "xori",
        SHLI => "shli",
        SHRSI => "shrsi",
        SHRUI => "shrui",
        MAXSI => "maxsi",
        MAXUI => "maxui",
        MINSI => "minsi",
        MINUI => "minui",
        ADDF => "addf",
        SUBF => "subf",
        MULF => "mulf",
        DIVF => "divf",
        REMF => "remf",
        MAXIMUMF => "maximumf",
        MINIMUMF => "minimumf",
        MAXNUMF => "maxnumf",
        MINNUMF => "minnumf",
        NEGF => "negf",
        SCALEB => "scaleb",
        ADDUI_EXTENDED => "addui_extended",
        MULSI_EXTENDED => "mulsi_extended",
        MULUI_EXTENDED => "mului_extended",
        CMPI => "cmpi",
        CMPF => "cmpf",
        SELECT => "select",
        EXTSI => "extsi",
        EXTUI => "extui",
        TRUNCI => "trunci",
        EXTF => "extf",
        TRUNCF => "truncf",
        SITOFP => "sitofp",
        UITOFP => "uitofp",
        FPTOSI => "fptosi",
        FPTOUI => "fptoui",
        INDEX_CAST => "index_cast",
        INDEX_CASTUI => "index_castui",
        BITCAST => "bitcast",
        ASSUME_RANGE => "assume_range",
    }
);

#[derive(Debug, Default)]
pub struct ArithDialect;

impl crate::parser::declarative::Declarative for ArithDialect {
    fn spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }
}

pub(crate) mod vm;

impl IrDialect for ArithDialect {
    fn op_dialect_id(&self) -> u16 {
        ArithOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        ArithOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        ArithOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn name(&self) -> &'static str {
        "arith"
    }

    fn identity(
        &self,
        m: &crate::parser::rewrite::Matchers<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Option<crate::parser::ir::dialect::dialect::Identity> {
        identity::identity(m, op)
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn op_spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::ALL
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if let Some(spec) = specs::find(name) {
            return spec.flags;
        }
        match classify(name) {
            Some(OpClass::Constant) => OpFlags::PURE | OpFlags::IS_CONST,
            Some(OpClass::IntBinary) => {
                let mut flags = match name {
                    "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui"
                    | "arith.ceildivsi" | "arith.floordivsi" => OpFlags::MAY_TRAP,
                    _ => OpFlags::PURE,
                };
                if matches!(
                    name,
                    "arith.addi"
                        | "arith.muli"
                        | "arith.andi"
                        | "arith.ori"
                        | "arith.xori"
                        | "arith.maxsi"
                        | "arith.maxui"
                        | "arith.minsi"
                        | "arith.minui"
                ) {
                    flags |= OpFlags::COMMUTATIVE;
                }
                flags
            }
            Some(_) => {
                let mut flags = OpFlags::PURE;
                if matches!(name, "arith.addf" | "arith.mulf") {
                    flags |= OpFlags::COMMUTATIVE;
                }
                flags
            }
            None => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}

impl crate::parser::verify::TypeVerify for ArithDialect {
    fn checks_op(&self, name: &str) -> bool {
        matches!(name, "arith.cmpi" | "arith.cmpf" | "arith.select")
    }

    /// The ops no description covers: a comparison gives an `i1` (or a shaped one) from two
    /// operands of one type, and a `select` picks between two values of the result's type.
    fn type_findings(
        &self,
        env: &crate::parser::verify::TypeEnv<'_>,
        op: crate::parser::ir::ids::OpId,
        out: &mut Vec<crate::parser::verify::Finding>,
    ) {
        use crate::parser::{
            declarative::Constraint,
            ir::traits::Satisfaction,
            verify::{Finding, bool_like},
        };
        use dark_lang_diagnostics::errors::diganostic_error::{
            OperandTypeMismatch, ResultTypeMismatch,
        };
        let module = env.module;
        let data = module.op(op);
        let name = module.get_string(data.name);

        // only these three need more than their description says; the rest are not looked at
        let class = match name {
            "arith.cmpi" => OpClass::CmpI,
            "arith.cmpf" => OpClass::CmpF,
            "arith.select" => OpClass::Select,
            _ => return,
        };
        let ty = |i: usize| data.operands.get(i).map(|u| env.ty(u.value));
        let result = data.results.first().map(|(v, _)| env.ty(*v));
        let label =
            |i: usize| crate::parser::utils::operand_label(module, data.operands[i].value, i);
        let (constraint, operands, expected): (
            Constraint,
            &[usize],
            Option<crate::parser::ir::ids::TypeId>,
        ) = match class {
            OpClass::CmpI => (
                Constraint::IntLike,
                &[0, 1],
                ty(0).map(|t| bool_like(env.ctx, t)),
            ),
            OpClass::CmpF => (
                Constraint::FloatLike,
                &[0, 1],
                ty(0).map(|t| bool_like(env.ctx, t)),
            ),
            OpClass::Select => (Constraint::Any, &[1, 2], ty(1)),
            _ => return,
        };
        if class == OpClass::Select {
            if let Some(c) = ty(0) {
                if env.satisfies(Constraint::I1Like, c) == Satisfaction::No {
                    out.push(Finding {
                        op,
                        diag: OperandTypeMismatch::diag(&label(0), name, "i1", &env.show(c)),
                    });
                }
            }
        }
        let first = ty(operands[0]);
        for &i in operands {
            let Some(t) = ty(i) else { continue };
            if Some(t) != first {
                let want = first.map(|f| env.show(f)).unwrap_or_default();
                out.push(Finding {
                    op,
                    diag: OperandTypeMismatch::diag(&label(i), name, &want, &env.show(t)),
                });
            } else if let Some(diag) = env.constraint_diag(constraint, t, &label(i), name) {
                out.push(Finding { op, diag });
            }
        }
        if let (Some(expected), Some(actual)) = (expected, result) {
            if expected != actual {
                out.push(Finding {
                    op,
                    diag: ResultTypeMismatch::diag(0, name, &env.show(expected), &env.show(actual)),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests_small;

const CMPI_PREDICATES: &[(&str, &str)] = &[
    ("eq", "equal"),
    ("ne", "not equal"),
    ("slt", "signed less than"),
    ("sle", "signed less than or equal"),
    ("sgt", "signed greater than"),
    ("sge", "signed greater than or equal"),
    ("ult", "unsigned less than"),
    ("ule", "unsigned less than or equal"),
    ("ugt", "unsigned greater than"),
    ("uge", "unsigned greater than or equal"),
];

const CMPF_PREDICATES: &[(&str, &str)] = &[
    ("oeq", "ordered equal"),
    ("ogt", "ordered greater than"),
    ("oge", "ordered greater than or equal"),
    ("olt", "ordered less than"),
    ("ole", "ordered less than or equal"),
    ("one", "ordered not equal"),
    ("ord", "ordered (neither operand is NaN)"),
    ("ueq", "unordered or equal"),
    ("ugt", "unordered or greater than"),
    ("uge", "unordered or greater than or equal"),
    ("ult", "unordered or less than"),
    ("ule", "unordered or less than or equal"),
    ("une", "unordered or not equal"),
    ("uno", "unordered (either operand is NaN)"),
    ("true", "always true"),
    ("false", "always false"),
];

impl crate::parser::ir::dialect::lsp::DialectLsp for ArithDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        match op_name {
            "arith.cmpi" => {
                let pred = lsp.op_attr_str(op, "predicate");
                let desc = pred.and_then(|p| {
                    CMPI_PREDICATES
                        .iter()
                        .find(|&&(k, _)| k == p)
                        .map(|&(k, d)| format!("Predicate `{k}`: {d}."))
                });
                Some(desc.unwrap_or_else(|| {
                    "Integer comparison producing `i1` (or shaped `i1`).".to_owned()
                }))
            }
            "arith.cmpf" => {
                let pred = lsp.op_attr_str(op, "predicate");
                let desc = pred.and_then(|p| {
                    CMPF_PREDICATES
                        .iter()
                        .find(|&&(k, _)| k == p)
                        .map(|&(k, d)| format!("Predicate `{k}`: {d}."))
                });
                Some(desc.unwrap_or_else(|| {
                    "Floating-point comparison producing `i1` (or shaped `i1`).".to_owned()
                }))
            }
            "arith.addi" => Some("Integer addition; it wraps on overflow.".to_owned()),
            "arith.subi" => Some("Integer subtraction; it wraps on overflow.".to_owned()),
            "arith.muli" => Some("Integer multiplication, keeping the low bits.".to_owned()),
            "arith.divsi" => Some("Signed division, rounding toward zero. Dividing by zero is a trap.".to_owned()),
            "arith.divui" => Some("Unsigned division. Dividing by zero is a trap.".to_owned()),
            "arith.ceildivsi" => Some("Signed division, rounding up.".to_owned()),
            "arith.ceildivui" => Some("Unsigned division, rounding up.".to_owned()),
            "arith.floordivsi" => Some("Signed division, rounding down.".to_owned()),
            "arith.remsi" => Some("Signed remainder; its sign is that of the left operand.".to_owned()),
            "arith.remui" => Some("Unsigned remainder.".to_owned()),
            "arith.andi" => Some("Bitwise and.".to_owned()),
            "arith.ori" => Some("Bitwise or.".to_owned()),
            "arith.xori" => Some("Bitwise exclusive or.".to_owned()),
            "arith.shli" => Some("Shift left.".to_owned()),
            "arith.shrsi" => Some("Shift right, copying the sign bit.".to_owned()),
            "arith.shrui" => Some("Shift right, filling with zeros.".to_owned()),
            "arith.maxsi" => Some("The larger of two signed integers.".to_owned()),
            "arith.maxui" => Some("The larger of two unsigned integers.".to_owned()),
            "arith.minsi" => Some("The smaller of two signed integers.".to_owned()),
            "arith.minui" => Some("The smaller of two unsigned integers.".to_owned()),
            "arith.addui_extended" => Some("Unsigned addition that also gives the carry.".to_owned()),
            "arith.mulsi_extended" => Some("Signed multiplication giving the low and high halves.".to_owned()),
            "arith.mului_extended" => Some("Unsigned multiplication giving the low and high halves.".to_owned()),
            "arith.addf" => Some("Floating-point addition.".to_owned()),
            "arith.subf" => Some("Floating-point subtraction.".to_owned()),
            "arith.mulf" => Some("Floating-point multiplication.".to_owned()),
            "arith.divf" => Some("Floating-point division.".to_owned()),
            "arith.remf" => Some("Floating-point remainder.".to_owned()),
            "arith.negf" => Some("Flips the sign of a floating-point value.".to_owned()),
            "arith.maximumf" => Some("The larger of two floats; NaN if either is NaN.".to_owned()),
            "arith.minimumf" => Some("The smaller of two floats; NaN if either is NaN.".to_owned()),
            "arith.maxnumf" => Some("The larger of two floats; the other one if one is NaN.".to_owned()),
            "arith.minnumf" => Some("The smaller of two floats; the other one if one is NaN.".to_owned()),
            "arith.extsi" => Some("Widens an integer, copying the sign bit.".to_owned()),
            "arith.extui" => Some("Widens an integer, filling with zeros.".to_owned()),
            "arith.trunci" => Some("Narrows an integer, keeping the low bits.".to_owned()),
            "arith.extf" => Some("Converts to a wider floating-point type.".to_owned()),
            "arith.truncf" => Some("Converts to a narrower floating-point type.".to_owned()),
            "arith.sitofp" => Some("Signed integer to floating point.".to_owned()),
            "arith.uitofp" => Some("Unsigned integer to floating point.".to_owned()),
            "arith.fptosi" => Some("Floating point to signed integer, rounding toward zero.".to_owned()),
            "arith.fptoui" => Some("Floating point to unsigned integer, rounding toward zero.".to_owned()),
            "arith.index_cast" => Some("Converts between `index` and an integer, extending the sign.".to_owned()),
            "arith.index_castui" => Some("Converts between `index` and an integer, extending with zeros.".to_owned()),
            "arith.bitcast" => Some("Reads the same bits as another type of the same width.".to_owned()),
            "arith.select" => Some("The first value when the `i1` is true, else the second.".to_owned()),
            "arith.scaleb" => Some("Multiplies a float by a power of two.".to_owned()),
            "arith.constant" => Some("Materializes a scalar, dense, or splat constant SSA value.".to_owned()),
            "arith.assume_range" => Some(
                "The same integer, which the program promises is in `lo ..= hi` (bit patterns, unsigned order; a range with `lo > hi` wraps, so `{lo = 1, hi = -1}` is every integer but 0). \
                 It is undefined behaviour when the value is outside: LLVM is told (`llvm.intr.assume`), and the VM stops there and names the value."
                    .to_owned(),
            ),
            _ => None,
        }
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionItem, LspCompletionKind, push_matching_snippets,
        };

        let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
        if before.ends_with("arith.cmpi") {
            for &(pred, desc) in CMPI_PREDICATES {
                if token.is_empty() || pred.starts_with(token) {
                    out.push(
                        LspCompletionItem::new(pred, LspCompletionKind::EnumMember)
                            .with_detail(desc),
                    );
                }
            }
            return;
        }
        if before.ends_with("arith.cmpf") {
            for &(pred, desc) in CMPF_PREDICATES {
                if token.is_empty() || pred.starts_with(token) {
                    out.push(
                        LspCompletionItem::new(pred, LspCompletionKind::EnumMember)
                            .with_detail(desc),
                    );
                }
            }
            return;
        }
        // Inside trailing `{ ... }` attribute dict on an `arith.*` op.
        if line_prefix.contains("arith.") {
            if let Some(brace) = line_prefix.rfind('{') {
                if !line_prefix[brace + 1..].contains('}') && !before.ends_with('=') {
                    push_matching_snippets(
                        &[
                            (
                                "fastmath",
                                "fastmath = \"${1|fast,reassoc,nnan,ninf,nsz,arcp,contract,afn,none|}\"",
                                "IEEE float fast-math flags (maps to #arith.fastmath<...>)",
                            ),
                            (
                                "lo",
                                "lo = ${1:0} : ${2:i32}",
                                "`arith.assume_range`: the lowest value, as a bit pattern (the range wraps when lo > hi)",
                            ),
                            (
                                "hi",
                                "hi = ${1:0} : ${2:i32}",
                                "`arith.assume_range`: the highest value, as a bit pattern",
                            ),
                            (
                                "overflowFlags",
                                "overflowFlags = \"${1|nsw,nuw,nsw,nuw,none|}\"",
                                "integer overflow flags (maps to #arith.overflow<...>)",
                            ),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                }
            }
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::LspSignature;

        let rest = match line_prefix.find('=') {
            Some(eq) => line_prefix[eq + 1..].trim_start(),
            None => line_prefix.trim_start(),
        };
        let (op, sig_label, doc) = if let Some(after) = rest.strip_prefix("arith.cmpi ") {
            (
                after,
                "arith.cmpi <predicate>, %lhs, %rhs : <int-like>",
                "Integer comparison producing i1 (or shaped i1).",
            )
        } else if let Some(after) = rest.strip_prefix("arith.cmpf ") {
            (
                after,
                "arith.cmpf <predicate>, %lhs, %rhs : <float-like>",
                "Floating-point comparison producing i1 (or shaped i1).",
            )
        } else if let Some(after) = rest.strip_prefix("arith.assume_range ") {
            (
                after,
                "arith.assume_range %x {lo = <pattern>, hi = <pattern>} : <int>",
                "The same integer, promised to be in lo ..= hi (bit patterns, unsigned order; wraps when lo > hi).",
            )
        } else {
            return None;
        };
        let commas = op.bytes().filter(|&b| b == b',').count() as u32;
        Some(LspSignature {
            label: sig_label.to_owned(),
            documentation: Some(doc.to_owned()),
            parameters: vec![
                "predicate".to_owned(),
                "%lhs".to_owned(),
                "%rhs".to_owned(),
            ],
            active_parameter: Some(commas.min(2)),
        })
    }
}
