use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    emitter::Emitter,
    errors::diganostic_error::{FieldTypeMismatch, UnknownField},
};
use smallvec::smallvec;

use crate::parser::{
    ir::{
        block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule,
        operand::IrOperand,
    },
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags, ParseContext},
    passes::{
        aggregate_util::{aggregate_def, field_attr_name},
        subtype::{Subst, assignable},
        type_inference::fmt_ty,
    },
    state::diag,
};

pub mod cst_parser;

/// The `struct` dialect: accessors over nominal structs (`struct.def`).
///
///   `%v = struct.extract %s #{ field = "x" } : !S -> !T`        — read a field
///   `%s2 = struct.insert %s, %v #{ field = "x" } : !S -> !S`    — functional set
///   `%s = struct.build %a, %b : !A, !B -> !S`                   — construct
///
/// Fields are addressed by name (the `field` attr); the result type is the sig
/// output. `struct.def` itself is a *type* definition (core), not an op here —
/// this dialect only owns the value-level accessors.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StructDialect;

/// Infers an op's single result as the `dst` of its `... -> !dst` sig (stored
/// in `outputs`); falls back to a bare `: !T` sig in `inputs`.
#[derive(Debug)]
struct StructTypeInfer;

static INFER_RESULT: StructTypeInfer = StructTypeInfer;

impl IrTypeInfer for StructTypeInfer {
    fn infer(
        &self,
        op: &Op,
        _module: &IrModule,
        _operand_types: &[TypeId],
        _ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        let ty = op
            .type_sig
            .as_ref()
            .and_then(|s| s.outputs.first().or_else(|| s.inputs.first()))
            .copied()
            .unwrap_or(TypeId::INVALID);
        if !ty.is_valid() {
            return InferResult::Deferred;
        }
        InferResult::Inferred(smallvec![ty])
    }
}

impl IrDialect for StructDialect {
    fn name(&self) -> &'static str {
        "struct"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("struct.")]
    }

    fn flags(&self, _name: &str) -> OpFlags {
        // Pure value-level field access (no memory side effects).
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, _op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        Some(&INFER_RESULT)
    }

    /// Comptime lowering: value-level aggregate access → vm element ops.
    /// `struct.extract`/`insert` are the same shape as vector lane extract/insert
    /// (extract/insert element N of an aggregate). `struct.def` is a type
    /// definition (a container, like `func.def`) → not a runtime op (`None`).
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::parser::ops::vm::VmOp> {
        use crate::parser::ops::vm::VmOp;
        Some(match module.get_string(op.op_name) {
            "struct.extract" => VmOp::Extract,
            "struct.insert" => VmOp::Insert,
            _ => return None,
        })
    }

    fn aggregate_kind(
        &self,
        op_name: &str,
    ) -> Option<crate::parser::ir::block::AggregateKind> {
        (op_name == "struct.def").then_some(crate::parser::ir::block::AggregateKind::Struct)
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

    /// Verify struct accessors: the named field exists on the aggregate and the
    /// accessed/declared types line up.
    ///   `struct.extract %s #{field="x"} : !S -> !T`  → !S has `x`, `x: !T`
    ///   `struct.insert  %s,%v #{field="x"} : !S -> !S` → !S has `x`, `%v: !T(x)`
    ///   `struct.build   %a,%b : (!A,!B) -> !S`        → arity = #fields
    fn verify_op(
        &self,
        op: &Op,
        module: &IrModule,
        ctx: &Context,
        emitter: &Emitter<'_, TokenIndex>,
        errors: &mut usize,
    ) {
        let name = module.get_string(op.op_name);
        let Some(sig) = op.type_sig.as_ref() else {
            return;
        };

        match name {
            "struct.extract" | "struct.insert" => {
                // Aggregate is the first sig input (`!S`).
                let Some(agg_ty) = sig.inputs.first().copied() else {
                    return;
                };
                let Some(agg) = aggregate_def(ctx, module, agg_ty) else {
                    return; // not a (resolved) struct — a type pass owns that
                };
                let Some(field) = field_attr_name(ctx, module, op.attrs) else {
                    return;
                };
                let agg_name = module.get_ident(agg.name);

                let Some(f) = agg.fields.iter().find(|f| module.get_ident(f.name) == field) else {
                    *errors += 1;
                    let span = module.get_token_span(op.src_token);
                    emitter
                        .error(span.start_index(), UnknownField::message(field, agg_name))
                        .code(UnknownField::CODE)
                        .set_primary_marker_len(name.chars().count())
                        .emit()
                        .ok();
                    return;
                };

                // extract: declared result == field type. insert: the inserted
                // value (`%v`, operand 1) type == field type.
                let accessed = match name {
                    "struct.extract" => sig.outputs.first().copied(),
                    _ => match op.operands.get(1) {
                        Some(IrOperand::Ssa(v)) => Some(module.value(*v).ty),
                        _ => None,
                    },
                };
                if let Some(ty) = accessed.filter(|t| t.is_valid() && f.ty.is_valid()) {
                    if !assignable(ctx, f.ty, ty, &mut Subst::default()) {
                        *errors += 1;
                        // Point at the operand whose type is at issue: the struct
                        // `%s` for extract, the inserted value `%v` for insert.
                        let val_idx = if name == "struct.insert" { 1 } else { 0 };
                        let (span, marker) = op
                            .operand_spans
                            .get(val_idx)
                            .filter(|s| s.is_valid())
                            .map(|&s| {
                                let sp = module.get_token_span(s);
                                (sp, sp.len().max(1))
                            })
                            .unwrap_or_else(|| {
                                (module.get_token_span(op.src_token), name.chars().count())
                            });
                        emitter
                            .error(
                                span.start_index(),
                                FieldTypeMismatch::message(
                                    field,
                                    agg_name,
                                    &fmt_ty(ctx, module, f.ty),
                                    &fmt_ty(ctx, module, ty),
                                ),
                            )
                            .code(FieldTypeMismatch::CODE)
                            .set_primary_marker_len(marker)
                            .help(
                                AnnotatedString::builder()
                                    .plain("field ")
                                    .styled(format!("`{field}`"), diag::EXAMPLE)
                                    .plain(" is declared ")
                                    .styled(
                                        format!("`{}`", fmt_ty(ctx, module, f.ty)),
                                        diag::TYPE,
                                    )
                                    .build(),
                            )
                            .emit()
                            .ok();
                    }
                }
            }
            _ => {}
        }
    }
}
