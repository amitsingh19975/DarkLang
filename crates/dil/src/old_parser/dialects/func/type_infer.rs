use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Applicability, Confidence, Fix},
    errors::diganostic_error::{
        CallArityMismatch, CallTypeMismatch, OperandTypeMismatch, UnexpectedOperandCount,
    },
};

use crate::parser::{
    dialect::{InferCtx, InferOutcome, TypeInfer},
    dialects::func::{FuncDialect, ops::FuncOp},
    ir::{ids::TypeId, operand::Operand, types::Type},
    pass::{IrDiagnosticLoc, token_source_span},
    type_match::{TypeMatch, TypeSubst, assignable, substitute},
};

impl TypeInfer for FuncDialect {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let op_name = cx.module.get_string(cx.op.op_name);
        match FuncOp::parse(op_name) {
            Some(FuncOp::Call | FuncOp::CallIndirect) => infer_call(cx, op_name),
            Some(FuncOp::Ref) => infer_ref(cx, op_name),
            _ => InferOutcome::Deferred,
        }
    }
}

fn infer_call(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    let Some(callee_ty) = cx.operands.first().copied() else {
        return arity_error(cx, op_name, 1, 0);
    };
    if !callee_ty.is_valid() {
        return InferOutcome::Deferred;
    }
    let Some(Type::FuncType(signature)) = cx.ctx.get_type(callee_ty.base()) else {
        return type_error(cx, op_name, 0, "a function value", callee_ty);
    };

    let actual = cx.operands.len() - 1;
    if actual != signature.inputs.len() {
        let callee = callee_name(cx);
        cx.diagnostics.error_with(
            op_loc(cx),
            CallArityMismatch::diag(&callee, &signature.inputs.len().to_string(), actual),
            |diagnostic| {
                diagnostic
                    .group(|group| {
                        group.note_at_loc(
                            operand_loc(cx, 0),
                            AnnotatedString::builder()
                                .identifier(callee.clone())
                                .plain(" has function type ")
                                .code(cx.module.type_to_string(cx.ctx, callee_ty))
                                .build(),
                        )
                    })
                    .help(call_syntax(op_name))
            },
        );
        return InferOutcome::Failed;
    }

    let mut subst = TypeSubst::default();
    for (argument, &expected) in signature.inputs.iter().enumerate() {
        let index = argument + 1;
        let found = cx.operands[index];
        if !found.is_valid() {
            return InferOutcome::Deferred;
        }
        if assignable(cx.ctx, found, expected, &mut subst) == TypeMatch::Mismatch {
            let callee = callee_name(cx);
            let expected = substitute(cx.ctx, expected, &subst);
            let expected_name = cx.module.type_to_string(cx.ctx, expected);
            let found_name = cx.module.type_to_string(cx.ctx, found);
            let source_type = ssa_type_source(cx, index);
            cx.diagnostics.error_with(
                operand_loc(cx, index),
                CallTypeMismatch::diag(
                    &format!("argument {argument}"),
                    &callee,
                    &expected_name,
                    &found_name,
                ),
                |diagnostic| {
                    let diagnostic = diagnostic
                        .found_at_loc(
                            operand_loc(cx, index),
                            AnnotatedString::builder()
                                .plain("found ")
                                .found(found_name.clone())
                                .build(),
                        )
                        .group(|group| {
                            group.note_at_loc(
                                operand_loc(cx, 0),
                                AnnotatedString::builder()
                                    .plain("the callee signature requires ")
                                    .expected(expected_name.clone())
                                    .plain(" for this argument")
                                    .build(),
                            )
                        })
                        .help(call_syntax(op_name));
                    if let Some((source_loc, source_span)) = source_type {
                        diagnostic
                            .group(|group| {
                                group.note_at_loc(
                                    source_loc,
                                    AnnotatedString::builder()
                                        .plain("SSA value is declared as ")
                                        .found(found_name.clone())
                                        .build(),
                                )
                            })
                            .fix(
                                Fix::replace(
                                    source_span,
                                    expected_name.clone(),
                                    Some(
                                        AnnotatedString::builder()
                                            .plain("change the source type of the SSA value to ")
                                            .expected(expected_name.clone())
                                            .build(),
                                    ),
                                )
                                .with_confidence(Confidence::Medium)
                                .with_applicability(Applicability::MaybeIncorrect),
                            )
                    } else {
                        diagnostic
                    }
                },
            );
            return InferOutcome::Failed;
        }
    }

    InferOutcome::Inferred {
        outputs: signature
            .outputs
            .iter()
            .map(|&ty| substitute(cx.ctx, ty, &subst).base())
            .collect(),
    }
}

fn infer_ref(cx: &InferCtx<'_>, op_name: &str) -> InferOutcome {
    if cx.operands.len() != 1 {
        return arity_error(cx, op_name, 1, cx.operands.len());
    }
    let ty = cx.operands[0];
    if !ty.is_valid() {
        return InferOutcome::Deferred;
    }
    if !matches!(cx.ctx.get_type(ty.base()), Some(Type::FuncType(_))) {
        return type_error(cx, op_name, 0, "a function symbol", ty);
    }
    InferOutcome::Inferred {
        outputs: smallvec::smallvec![ty.base()],
    }
}

fn arity_error(cx: &InferCtx<'_>, op_name: &str, expected: usize, got: usize) -> InferOutcome {
    cx.diagnostics.error_with(
        op_loc(cx),
        UnexpectedOperandCount::diag(op_name, &expected.to_string(), got),
        |diagnostic| diagnostic.help(call_syntax(op_name)),
    );
    InferOutcome::Failed
}

fn type_error(
    cx: &InferCtx<'_>,
    op_name: &str,
    index: usize,
    expected: &str,
    found: TypeId,
) -> InferOutcome {
    let found_name = cx.module.type_to_string(cx.ctx, found);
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
                            .plain("the typing rule requires ")
                            .expected(expected)
                            .plain(" here")
                            .build(),
                    )
                })
                .help(call_syntax(op_name))
        },
    );
    InferOutcome::Failed
}

fn callee_name(cx: &InferCtx<'_>) -> String {
    match cx.op.operands.first() {
        Some(Operand::Global(path)) => path
            .iter()
            .map(|id| cx.module.get_ident(*id))
            .collect::<Vec<_>>()
            .join("::"),
        Some(Operand::Ssa(value)) => {
            format!("%{}", cx.module.get_ident(cx.module.value(*value).name))
        }
        _ => "<callee>".to_owned(),
    }
}

fn call_syntax(op_name: &str) -> AnnotatedString {
    let indirect = op_name == "func.call_indirect";
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|syntax| {
            let syntax = syntax.value("%r").punct(" = ").op(op_name).plain(" ");
            let syntax = if indirect {
                syntax.value("%callee")
            } else {
                syntax.global("@callee")
            };
            syntax
                .punct("(")
                .value("%arg")
                .punct(") : (")
                .ty("!T")
                .punct(") -> ")
                .ty("!R")
        })
        .build()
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

fn ssa_type_source(
    cx: &InferCtx<'_>,
    index: usize,
) -> Option<(IrDiagnosticLoc, dark_lang_diagnostics::span::Span)> {
    let Operand::Ssa(value) = cx.op.operands.get(index)? else {
        return None;
    };
    let token = cx.module.values.get(*value)?.ty_token;
    let span = token_source_span(cx.module, token)?;
    Some((IrDiagnosticLoc::Source(token), span))
}

fn op_loc(cx: &InferCtx<'_>) -> IrDiagnosticLoc {
    IrDiagnosticLoc::OpName {
        op: cx.op_id,
        source: cx.op.op_name_token,
    }
}
