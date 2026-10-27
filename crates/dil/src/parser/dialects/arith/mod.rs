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

mod convert;
mod cst_parser;
mod dump;
mod specs;

mod ops;
pub(crate) use ops::{OpClass, classify};

#[derive(Debug, Default)]
pub struct ArithDialect;

impl crate::parser::declarative::Declarative for ArithDialect {
    fn spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }
}

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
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
                    "arith.addi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori"
                        | "arith.maxsi" | "arith.maxui" | "arith.minsi" | "arith.minui"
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
    /// The ops no description covers: a comparison gives an `i1` (or a shaped one) from two
    /// operands of one type, and a `select` picks between two values of the result's type.
    fn verify_types(&self, cx: &crate::parser::verify::VerifyCx<'_>, ops: &[crate::parser::ir::ids::OpId]) {
        use crate::parser::{declarative::Constraint, verify::{bool_like, holds, type_string}};
        use dark_lang_diagnostics::errors::diganostic_error::{OperandTypeMismatch, ResultTypeMismatch};
        let (module, ctx) = (cx.module(), cx.ctx());
        for &op in ops {
            let data = module.op(op);
            let name = module.get_string(data.name);
            let Some(class) = classify(name) else { continue };
            let ty = |i: usize| data.operands.get(i).map(|u| module.value(u.value).ty);
            let result = data.results.first().map(|(v, _)| module.value(*v).ty);
            let (constraint, operands, expected): (Constraint, &[usize], Option<crate::parser::ir::ids::TypeId>) = match class {
                OpClass::CmpI => (Constraint::IntLike, &[0, 1], ty(0).map(|t| bool_like(ctx, t))),
                OpClass::CmpF => (Constraint::FloatLike, &[0, 1], ty(0).map(|t| bool_like(ctx, t))),
                OpClass::Select => (Constraint::Any, &[1, 2], ty(1)),
                _ => continue,
            };
            if class == OpClass::Select {
                if let Some(c) = ty(0) {
                    if !holds(ctx, Constraint::I1Like, c) {
                        cx.diagnostics().error_at(op, OperandTypeMismatch::diag(&crate::parser::utils::operand_label(module, data.operands[0].value, 0), name, "i1", &type_string(cx, c)));
                    }
                }
            }
            let first = ty(operands[0]);
            for &i in operands {
                let Some(t) = ty(i) else { continue };
                if Some(t) != first {
                    let want = first.map(|f| type_string(cx, f)).unwrap_or_default();
                    cx.diagnostics().error_at(op, OperandTypeMismatch::diag(&crate::parser::utils::operand_label(module, data.operands[i].value, i), name, &want, &type_string(cx, t)));
                } else if !holds(ctx, constraint, t) {
                    cx.diagnostics().error_at(op, OperandTypeMismatch::diag(&crate::parser::utils::operand_label(module, data.operands[i].value, i), name, constraint.describe(), &type_string(cx, t)));
                }
            }
            if let (Some(expected), Some(actual)) = (expected, result) {
                if expected != actual {
                    cx.diagnostics()
                        .error_at(op, ResultTypeMismatch::diag(0, name, &type_string(cx, expected), &type_string(cx, actual)));
                }
            }
        }
    }
}
