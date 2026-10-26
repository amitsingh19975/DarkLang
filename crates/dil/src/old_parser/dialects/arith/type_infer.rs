use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{OperandTypeMismatch, UnexpectedOperandCount, UnknownOp},
};
use smallvec::smallvec;

use crate::parser::{
    dialect::{InferCtx, InferOutcome, TypeInfer},
    dialects::arith::{ArithDialect, ops::ArithOp},
    ir::{ids::TypeId, types::Type},
    pass::IrDiagnosticLoc,
};

impl TypeInfer for ArithDialect {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let op_name = cx.module.get_string(cx.op.op_name);
        let Some(shape) = ArithOp::parse(op_name) else {
            cx.diagnostics.error(op_loc(cx), UnknownOp::diag(op_name));
            return InferOutcome::Failed;
        };

        match shape {
            ArithOp::Binary => infer_binary(cx, op_name),
            ArithOp::Unary => infer_unary(cx, op_name),
            ArithOp::Select => infer_select(cx, op_name),
            ArithOp::Cmp => infer_cmp(cx, op_name),
            ArithOp::Const => infer_const(cx, op_name),
            ArithOp::Cast => infer_cast(cx, op_name),
        }
    }
}

fn infer_binary(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if !expect_arity(cx, op_name, 2) {
        return InferOutcome::Failed;
    }
    let Some([lhs, rhs]) = known::<2>(cx, [0, 1]) else {
        return InferOutcome::Deferred;
    };
    if lhs.base() != rhs.base() {
        return matching_mismatch(cx, op_name, 0, lhs, 1, rhs);
    }

    let ty = lhs.base();
    let valid = match op_name {
        "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.remf" => {
            is_float_like(cx, ty)
        }
        "arith.addi" | "arith.subi" | "arith.muli" | "arith.divi" | "arith.divsi"
        | "arith.divui" | "arith.remsi" | "arith.remui" | "arith.andi" | "arith.ori"
        | "arith.xori" | "arith.shli" | "arith.shrsi" | "arith.shrui" => is_integer_like(cx, ty),
        "arith.and" | "arith.or" | "arith.xor" | "arith.shl" | "arith.shr" => {
            is_integer_like(cx, ty)
        }
        _ => is_numeric_like(cx, ty),
    };
    if !valid {
        let expected = match op_name.ends_with('f') {
            true => "a floating-point type",
            false if is_integer_op(op_name) => "an integer or index type",
            false => "a numeric type",
        };
        return mismatch(cx, op_name, 0, expected, ty);
    }

    InferOutcome::Inferred {
        outputs: smallvec![ty],
    }
}

fn infer_unary(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if !expect_arity(cx, op_name, 1) {
        return InferOutcome::Failed;
    }
    let Some([ty]) = known::<1>(cx, [0]) else {
        return InferOutcome::Deferred;
    };
    let ty = ty.base();
    let (valid, expected) = if op_name == "arith.negf" {
        (is_float_like(cx, ty), "a floating-point type")
    } else {
        (is_numeric_like(cx, ty), "a numeric type")
    };
    if !valid {
        return mismatch(cx, op_name, 0, expected, ty);
    }
    InferOutcome::Inferred {
        outputs: smallvec![ty],
    }
}

fn infer_select(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if !expect_arity(cx, op_name, 3) {
        return InferOutcome::Failed;
    }
    let Some([cond, on_true, on_false]) = known::<3>(cx, [0, 1, 2]) else {
        return InferOutcome::Deferred;
    };
    if !matches!(cx.ctx.get_type(cond.base()), Some(Type::Bool)) {
        return mismatch(cx, op_name, 0, "!bool", cond);
    }
    if on_true.base() != on_false.base() {
        return matching_mismatch(cx, op_name, 1, on_true, 2, on_false);
    }
    InferOutcome::Inferred {
        outputs: smallvec![on_true.base()],
    }
}

fn infer_cmp(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    // Operand zero is the symbolic predicate; the two SSA operands follow it.
    if !expect_arity(cx, op_name, 3) {
        return InferOutcome::Failed;
    }
    let Some([lhs, rhs]) = known::<2>(cx, [1, 2]) else {
        return InferOutcome::Deferred;
    };
    if lhs.base() != rhs.base() {
        return matching_mismatch(cx, op_name, 1, lhs, 2, rhs);
    }

    let ty = lhs.base();
    let (valid, expected) = match op_name {
        "arith.cmpi" => (is_integer_like(cx, ty), "an integer or index type"),
        "arith.cmpf" => (is_float_like(cx, ty), "a floating-point type"),
        _ => (is_numeric_like(cx, ty), "a numeric type"),
    };
    if !valid {
        return mismatch(cx, op_name, 1, expected, ty);
    }

    InferOutcome::Inferred {
        outputs: smallvec![cx.ctx.intern_type(Type::Bool)],
    }
}

fn infer_const(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if !expect_arity(cx, op_name, 1) {
        return InferOutcome::Failed;
    }
    let Some([ty]) = known::<1>(cx, [0]) else {
        // An unannotated numeric literal has no default type.
        return InferOutcome::Deferred;
    };
    let ty = ty.base();
    if !is_numeric_like(cx, ty) && !matches!(cx.ctx.get_type(ty), Some(Type::Bool)) {
        return mismatch(cx, op_name, 0, "a numeric or boolean type", ty);
    }
    InferOutcome::Inferred {
        outputs: smallvec![ty],
    }
}

fn infer_cast(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if !expect_arity(cx, op_name, 1) {
        return InferOutcome::Failed;
    }
    let Some([source]) = known::<1>(cx, [0]) else {
        return InferOutcome::Deferred;
    };
    let Some(destination) = cx
        .op
        .type_sig
        .as_ref()
        .and_then(|signature| signature.outputs.first())
        .copied()
        .filter(|ty| ty.is_valid())
        .map(TypeId::base)
    else {
        return InferOutcome::Deferred;
    };
    let source = source.base();

    let valid = match op_name {
        "arith.extsi" | "arith.extui" | "arith.trunci" => {
            is_integer_like(cx, source) && is_integer_like(cx, destination)
        }
        "arith.extf" | "arith.truncf" => {
            is_float_like(cx, source) && is_float_like(cx, destination)
        }
        "arith.sitofp" | "arith.uitofp" => {
            is_integer_like(cx, source) && is_float_like(cx, destination)
        }
        "arith.fptosi" | "arith.fptoui" => {
            is_float_like(cx, source) && is_integer_like(cx, destination)
        }
        "arith.index_cast" => is_integer_like(cx, source) && is_integer_like(cx, destination),
        "arith.bitcast" => is_numeric_like(cx, source) && is_numeric_like(cx, destination),
        _ => false,
    };
    if !valid {
        let expected = cast_source_description(op_name, cx, destination);
        return mismatch(cx, op_name, 0, expected, source);
    }

    InferOutcome::Inferred {
        outputs: smallvec![destination],
    }
}

fn known<const N: usize>(cx: &InferCtx<'_>, indices: [usize; N]) -> Option<[TypeId; N]> {
    let mut values = [TypeId::INVALID; N];
    for (slot, index) in values.iter_mut().zip(indices) {
        let ty = cx.operands.get(index).copied().unwrap_or(TypeId::INVALID);
        if !ty.is_valid() {
            return None;
        }
        *slot = ty;
    }
    Some(values)
}

fn expect_arity(cx: &InferCtx<'_>, op_name: &str, expected: usize) -> bool {
    if cx.operands.len() == expected {
        return true;
    }
    cx.diagnostics.error_with(
        op_loc(cx),
        UnexpectedOperandCount::diag(op_name, &expected.to_string(), cx.operands.len()),
        |diagnostic| {
            diagnostic
                .group(|group| {
                    group.note_at_loc(
                        op_loc(cx),
                        AnnotatedString::builder()
                            .code(op_name)
                            .plain(" has a fixed ")
                            .expected(format!("{expected}-operand"))
                            .plain(" typing rule")
                            .build(),
                    )
                })
                .help(syntax_help(op_name))
        },
    );
    false
}

fn mismatch(
    cx: &InferCtx<'_>,
    op_name: &str,
    index: usize,
    expected: &str,
    found: TypeId,
) -> InferOutcome {
    let found_name = type_name(cx, found);
    cx.diagnostics.error_with(
        operand_loc(cx, index),
        OperandTypeMismatch::diag(index, op_name, expected, &found_name),
        |diagnostic| {
            diagnostic
                .found_at_loc(
                    operand_loc(cx, index),
                    AnnotatedString::builder()
                        .plain("operand resolves to ")
                        .found(found_name.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        op_loc(cx),
                        AnnotatedString::builder()
                            .plain("the typing rule for ")
                            .code(op_name)
                            .plain(" requires ")
                            .expected(expected)
                            .plain(" here")
                            .build(),
                    )
                })
                .help(syntax_help(op_name))
        },
    );
    InferOutcome::Failed
}

fn matching_mismatch(
    cx: &InferCtx<'_>,
    op_name: &str,
    expected_index: usize,
    expected_ty: TypeId,
    found_index: usize,
    found_ty: TypeId,
) -> InferOutcome {
    let expected_name = type_name(cx, expected_ty);
    let found_name = type_name(cx, found_ty);
    cx.diagnostics.error_with(
        operand_loc(cx, found_index),
        OperandTypeMismatch::diag(found_index, op_name, &expected_name, &found_name),
        |diagnostic| {
            diagnostic
                .expected_at_loc(
                    operand_loc(cx, expected_index),
                    AnnotatedString::builder()
                        .plain("establishes ")
                        .expected(expected_name.clone())
                        .build(),
                )
                .found_at_loc(
                    operand_loc(cx, found_index),
                    AnnotatedString::builder()
                        .plain("found ")
                        .found(found_name.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        op_loc(cx),
                        AnnotatedString::builder()
                            .plain("operands of ")
                            .code(op_name)
                            .plain(" must have the ")
                            .emphasis("same type")
                            .build(),
                    )
                })
                .help(syntax_help(op_name))
        },
    );
    InferOutcome::Failed
}

fn operand_loc(cx: &InferCtx<'_>, index: usize) -> IrDiagnosticLoc {
    IrDiagnosticLoc::Operand {
        op: cx.op_id,
        index,
        source: cx
            .op
            .operand_spans
            .get(index)
            .copied()
            .unwrap_or(cx.op.src_token),
    }
}

fn op_loc(cx: &InferCtx<'_>) -> IrDiagnosticLoc {
    IrDiagnosticLoc::OpName {
        op: cx.op_id,
        source: cx.op.op_name_token,
    }
}

fn type_name(cx: &InferCtx<'_>, ty: TypeId) -> String {
    cx.module.type_to_string(cx.ctx, ty.base())
}

fn syntax_help(op_name: &str) -> AnnotatedString {
    ArithOp::parse(op_name)
        .map(super::syntax_example)
        .unwrap_or_else(|| {
            AnnotatedString::builder()
                .plain("check the operation spelling and operand types")
                .build()
        })
}

fn is_numeric_like(cx: &InferCtx<'_>, ty: TypeId) -> bool {
    is_integer_like(cx, ty) || is_float_like(cx, ty)
}

fn is_integer_like(cx: &InferCtx<'_>, ty: TypeId) -> bool {
    match cx.ctx.get_type(ty.base()) {
        Some(Type::Integer(_) | Type::Index) => true,
        Some(Type::Vec(element, _)) => is_integer_like(cx, *element),
        _ => false,
    }
}

fn is_float_like(cx: &InferCtx<'_>, ty: TypeId) -> bool {
    match cx.ctx.get_type(ty.base()) {
        Some(Type::Float(_)) => true,
        Some(Type::Vec(element, _)) => is_float_like(cx, *element),
        _ => false,
    }
}

fn is_integer_op(op_name: &str) -> bool {
    matches!(
        op_name,
        "arith.addi"
            | "arith.subi"
            | "arith.muli"
            | "arith.divi"
            | "arith.divsi"
            | "arith.divui"
            | "arith.remsi"
            | "arith.remui"
            | "arith.andi"
            | "arith.ori"
            | "arith.xori"
            | "arith.shli"
            | "arith.shrsi"
            | "arith.shrui"
            | "arith.and"
            | "arith.or"
            | "arith.xor"
            | "arith.shl"
            | "arith.shr"
    )
}

fn cast_source_description<'a>(
    op_name: &str,
    cx: &'a InferCtx<'_>,
    destination: TypeId,
) -> &'a str {
    match op_name {
        "arith.extsi" | "arith.extui" | "arith.trunci" | "arith.sitofp" | "arith.uitofp"
        | "arith.index_cast" => "an integer or index type",
        "arith.extf" | "arith.truncf" | "arith.fptosi" | "arith.fptoui" => "a floating-point type",
        "arith.bitcast" if is_numeric_like(cx, destination) => "a numeric type",
        _ => "a valid cast source type",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use crate::{
        parser::{ir::types::Type, pass::PassManager, passes::TypeInferencePass},
        testing::{Compiled, compile},
    };

    fn infer(source: &str) -> (Compiled, String) {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before inference:\n{}",
            compiled.diagnostics
        );
        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(TypeInferencePass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        (
            Compiled {
                ctx: compiled.ctx,
                module,
                diagnostics: String::new(),
            },
            capture.take(),
        )
    }

    fn result_type(compiled: &Compiled, op_name: &str) -> crate::parser::ir::ids::TypeId {
        compiled
            .module
            .ops
            .iter()
            .map(|(_, op)| op)
            .find(|op| compiled.module.get_string(op.op_name) == op_name)
            .and_then(|op| op.type_sig.as_ref())
            .and_then(|signature| signature.outputs.first())
            .copied()
            .unwrap_or_else(|| panic!("{op_name} should have an inferred result type"))
    }

    #[test]
    fn binary_infers_matching_operand_type() {
        let (compiled, diagnostics) = infer(
            "func.def @f(%a: !i32, %b: !i32) -> !i32 {
^entry:
  %r = arith.add %a, %b
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
        assert_eq!(
            compiled.ctx.get_type(result_type(&compiled, "arith.add")),
            Some(&Type::Integer(32))
        );
    }

    #[test]
    fn comparison_infers_bool_result() {
        let (compiled, diagnostics) = infer(
            "func.def @f(%a: !i32, %b: !i32) -> !bool {
^entry:
  %r = arith.cmpi eq, %a, %b
  ctrl.ret %r : !bool
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
        assert_eq!(
            compiled.ctx.get_type(result_type(&compiled, "arith.cmpi")),
            Some(&Type::Bool)
        );
    }

    #[test]
    fn mismatched_binary_operands_emit_e051() {
        let (_, diagnostics) = infer(
            "func.def @f(%a: !i32, %b: !f32) -> !i32 {
^entry:
  %r = arith.add %a, %b
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.contains("E051"), "{diagnostics}");
        assert!(diagnostics.contains("operand 1"), "{diagnostics}");
        assert!(diagnostics.contains("same type"), "{diagnostics}");
        assert!(diagnostics.contains("syntax:"), "{diagnostics}");
    }
}
