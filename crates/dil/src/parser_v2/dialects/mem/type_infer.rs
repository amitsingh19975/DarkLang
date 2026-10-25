use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{OperandTypeMismatch, UnexpectedOperandCount},
};
use smallvec::{SmallVec, smallvec};

use crate::parser::{
    dialect::{InferCtx, InferOutcome, TypeInfer},
    dialects::mem::{MemDialect, ops::MemOp},
    ir::{ids::TypeId, types::Type},
    pass::IrDiagnosticLoc,
};

impl TypeInfer for MemDialect {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let op_name = cx.module.get_string(cx.op.op_name);
        let Some(shape) = MemOp::parse(op_name) else {
            return InferOutcome::Deferred;
        };
        if cx.operands.is_empty() {
            return missing_base(cx, op_name, shape);
        }
        let base = cx.operands[0];
        if !base.is_valid() {
            return InferOutcome::Deferred;
        }

        match shape {
            MemOp::Load => infer_load(cx, op_name, base),
            MemOp::Gep => infer_gep(cx, op_name, base),
            MemOp::Realloc => infer_realloc(cx, op_name, base),
            MemOp::Atomic => infer_atomic(cx, op_name, base),
            MemOp::Meta => infer_meta(cx, op_name, base),
            _ => InferOutcome::Deferred,
        }
    }
}

fn infer_load(cx: &InferCtx<'_>, op_name: &str, base: TypeId) -> InferOutcome {
    let Some(element) = element_type(cx, base) else {
        return memory_type_error(cx, op_name, base);
    };
    InferOutcome::Inferred {
        outputs: smallvec![element],
    }
}

fn infer_gep(cx: &InferCtx<'_>, op_name: &str, base: TypeId) -> InferOutcome {
    let output = match cx.ctx.get_type(base.base()) {
        Some(Type::Ptr(_)) => base.base(),
        Some(Type::Memref(element, ..)) => cx.ctx.intern_type(Type::Ptr(*element)),
        _ => return memory_type_error(cx, op_name, base),
    };
    InferOutcome::Inferred {
        outputs: smallvec![output],
    }
}

fn infer_realloc(cx: &InferCtx<'_>, op_name: &str, base: TypeId) -> InferOutcome {
    if element_type(cx, base).is_none() {
        return memory_type_error(cx, op_name, base);
    }
    let mut outputs = SmallVec::from_slice(&[base.base()]);
    if op_name == "mem.realloc.safe" {
        outputs.push(cx.ctx.intern_type(Type::Bool));
    }
    InferOutcome::Inferred { outputs }
}

fn infer_atomic(cx: &InferCtx<'_>, op_name: &str, base: TypeId) -> InferOutcome {
    let Some(element) = element_type(cx, base) else {
        return memory_type_error(cx, op_name, base);
    };
    let mut outputs = SmallVec::from_slice(&[element]);
    if op_name == "mem.atomic.cas" {
        outputs.push(cx.ctx.intern_type(Type::Bool));
    }
    InferOutcome::Inferred { outputs }
}

fn infer_meta(cx: &InferCtx<'_>, op_name: &str, base: TypeId) -> InferOutcome {
    if !matches!(cx.ctx.get_type(base.base()), Some(Type::Memref(..))) {
        return type_error(cx, op_name, base, "a memref type");
    }
    InferOutcome::Inferred {
        outputs: smallvec![cx.ctx.intern_type(Type::Index)],
    }
}

fn element_type(cx: &InferCtx<'_>, ty: TypeId) -> Option<TypeId> {
    match cx.ctx.get_type(ty.base()) {
        Some(Type::Ptr(element) | Type::Memref(element, ..)) => Some(*element),
        _ => None,
    }
}

fn missing_base(cx: &InferCtx<'_>, op_name: &str, shape: MemOp) -> InferOutcome {
    cx.diagnostics.error_with(
        op_loc(cx),
        UnexpectedOperandCount::diag(op_name, "at least 1", 0),
        |diagnostic| diagnostic.help(super::syntax_example(shape)),
    );
    InferOutcome::Failed
}

fn memory_type_error(cx: &InferCtx<'_>, op_name: &str, found: TypeId) -> InferOutcome {
    type_error(cx, op_name, found, "a pointer or memref type")
}

fn type_error(cx: &InferCtx<'_>, op_name: &str, found: TypeId, expected: &str) -> InferOutcome {
    let found_name = cx.module.type_to_string(cx.ctx, found);
    let shape = MemOp::parse(op_name).unwrap_or(MemOp::Load);
    cx.diagnostics.error_with(
        operand_loc(cx, 0),
        OperandTypeMismatch::diag(0, op_name, expected, &found_name),
        |diagnostic| {
            diagnostic
                .found_at_loc(
                    operand_loc(cx, 0),
                    AnnotatedString::builder()
                        .plain("the base operand resolves to ")
                        .found(found_name.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        op_loc(cx),
                        AnnotatedString::builder()
                            .plain("the memory typing rule requires ")
                            .expected(expected)
                            .plain(" to infer an element type")
                            .build(),
                    )
                })
                .help(super::syntax_example(shape))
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
