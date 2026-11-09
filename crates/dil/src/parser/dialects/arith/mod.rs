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
mod identity;
mod specs;

mod ops;
pub(crate) use ops::{OpClass, classify};

mod mlir;

#[derive(Debug, Default)]
pub struct ArithDialect;

impl crate::parser::declarative::Declarative for ArithDialect {
    fn spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }
}

pub(crate) mod vm;

impl IrDialect for ArithDialect {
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
        matches!(name, "arith.cmpi" | "arith.cmpf" | "arith.select") || sign_of(name).is_some()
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
        // an operation for one sign does not take the other
        {
            use crate::parser::ir::types::Type;
            let predicate = match crate::parser::rewrite::Matchers::new(module, env.ctx)
                .attr(op, "predicate")
            {
                Some(crate::parser::ir::attr::AttrValue::Str(p, _)) => Some(module.get_string(*p)),
                _ => None,
            };
            let wants = if name == "arith.cmpi" {
                predicate.and_then(predicate_sign)
            } else {
                sign_of(name)
            };
            if let Some((signed, at_result)) = wants {
                let checked = if at_result {
                    data.results.first().map(|(v, _)| env.ty(*v))
                } else {
                    data.operands.first().map(|u| env.ty(u.value))
                };
                if let Some(t) = checked {
                    let elem = match env.ctx.get_type(t) {
                        Some(
                            Type::Vector { elem, .. }
                            | Type::Tensor { elem, .. }
                            | Type::Memref { elem, .. },
                        ) => *elem,
                        _ => t,
                    };
                    let wrong = match env.ctx.get_type(elem) {
                        Some(Type::Unsigned(_)) => signed,
                        Some(Type::Signed(_)) => !signed,
                        _ => false,
                    };
                    if wrong {
                        out.push(Finding {
                            op,
                            diag:
                                dark_lang_diagnostics::errors::diganostic_error::SignMismatch::diag(
                                    name,
                                    if signed { "signed" } else { "unsigned" },
                                    &env.show(t),
                                ),
                        });
                    }
                }
            }
        }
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

/// Which sign an arith op is for: `Some((signed, checked at the result))`, or `None` when it takes either.
fn sign_of(name: &str) -> Option<(bool, bool)> {
    Some(match name {
        "arith.divsi"
        | "arith.remsi"
        | "arith.floordivsi"
        | "arith.ceildivsi"
        | "arith.shrsi"
        | "arith.maxsi"
        | "arith.minsi"
        | "arith.extsi"
        | "arith.sitofp"
        | "arith.mulsi_extended" => (true, false),
        "arith.divui"
        | "arith.remui"
        | "arith.ceildivui"
        | "arith.shrui"
        | "arith.maxui"
        | "arith.minui"
        | "arith.extui"
        | "arith.uitofp"
        | "arith.addui_extended"
        | "arith.mului_extended" => (false, false),
        // what a float turns into
        "arith.fptosi" => (true, true),
        "arith.fptoui" => (false, true),
        _ => return None,
    })
}

/// The sign a comparison predicate is for.
fn predicate_sign(predicate: &str) -> Option<(bool, bool)> {
    match predicate {
        "slt" | "sle" | "sgt" | "sge" => Some((true, false)),
        "ult" | "ule" | "ugt" | "uge" => Some((false, false)),
        _ => None,
    }
}

#[cfg(test)]
mod sign_tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn checked(src: &str) -> (bool, String) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager
            .set_pipeline(Pipeline::parse("verify-structure, verify-types", &registry).unwrap())
            .keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (ok, capture.take())
    }

    #[test]
    fn a_signed_and_an_unsigned_integer_use_their_own_operations() {
        let (ok, report) = checked(
            "func.func @f(%a: si32, %b: si32, %c: ui8, %d: ui8) -> (si32, ui8, i1, i1) {\n %q = arith.divsi %a, %b : si32\n %u = arith.divui %c, %d : ui8\n %l = arith.cmpi slt, %a, %b : si32\n %m = arith.cmpi ult, %c, %d : ui8\n func.return %q, %u, %l, %m : si32, ui8, i1, i1\n}",
        );
        assert!(ok, "{report}");
    }

    #[test]
    fn a_signless_integer_takes_either() {
        let (ok, report) = checked(
            "func.func @f(%a: i32, %b: i32) -> (i32, i32, i1, i1) {\n %q = arith.divsi %a, %b : i32\n %u = arith.divui %a, %b : i32\n %l = arith.cmpi slt, %a, %b : i32\n %m = arith.cmpi ult, %a, %b : i32\n func.return %q, %u, %l, %m : i32, i32, i1, i1\n}",
        );
        assert!(ok, "{report}");
    }

    #[test]
    fn the_operation_for_the_other_sign_is_refused() {
        for body in [
            "%r = arith.divsi %a, %a : ui32",
            "%r = arith.shrui %b, %b : si32",
            "%r = arith.maxsi %a, %a : ui32",
        ] {
            let (ok, report) = checked(&format!(
                "func.func @f(%a: ui32, %b: si32) {{\n {body}\n func.return\n}}"
            ));
            assert!(!ok && report.contains("E185"), "{body}: {report}");
        }
        let (ok, report) = checked(
            "func.func @f(%a: ui32) -> i1 {\n %r = arith.cmpi slt, %a, %a : ui32\n func.return %r : i1\n}",
        );
        assert!(!ok && report.contains("E185"), "{report}");
    }

    #[test]
    fn operands_of_different_sign_are_different_types() {
        let c = run(
            "func.func @f(%a: si32, %b: ui32) -> si32 {\n %r = arith.addi %a, %b : si32\n func.return %r : si32\n}",
        );
        assert!(
            c.has_error && c.diagnostics.contains("E051"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn bitcast_changes_the_sign_and_extensions_keep_the_width_rules() {
        let (ok, report) = checked(
            "func.func @f(%a: si32, %b: si8, %c: ui8) -> (ui32, si32, ui32) {\n %u = arith.bitcast %a : si32 to ui32\n %w = arith.extsi %b : si8 to si32\n %x = arith.extui %c : ui8 to ui32\n func.return %u, %w, %x : ui32, si32, ui32\n}",
        );
        assert!(ok, "{report}");
        // widening the other way round is the other operation
        let (ok, report) = checked(
            "func.func @f(%b: ui8) -> si32 {\n %w = arith.extsi %b : ui8 to si32\n func.return %w : si32\n}",
        );
        assert!(!ok && report.contains("E185"), "{report}");
    }

    #[test]
    fn constants_of_any_sign_fold() {
        let (ok, report) = checked(
            "func.func @f() -> (si8, ui8) {\n %a = arith.constant 100 : si8\n %b = arith.constant 27 : si8\n %s = arith.addi %a, %b : si8\n %c = arith.constant 200 : ui8\n %d = arith.constant 55 : ui8\n %t = arith.addi %c, %d : ui8\n func.return %s, %t : si8, ui8\n}",
        );
        assert!(ok, "{report}");
    }
}
