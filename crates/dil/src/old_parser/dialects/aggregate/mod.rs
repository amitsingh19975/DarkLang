//! The `aggregate` dialect — structural `struct`/`union` types and field access.
//!
//! Types: `struct.def { … }` / `union.def { … }` (syntax only; the core builds
//! the `Type::Aggregate`). Generics come from the binding alias.
//!
//! Ops (value-SSA, immutable):
//! - `%v = agg.get %s #{ field = "x" } : !T`      — extract a field
//! - `%s2 = agg.set %s, %v #{ field = "x" } : !S` — a copy with `x` replaced
//! - `%s = agg.make %a, %b : !S`                  — build from field values

use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Applicability, Fix},
    errors::diganostic_error::{
        AggregateInitArity, FieldTypeMismatch, NotAUnionMember, OperandTypeMismatch, UnknownField,
    },
};
use smallvec::smallvec;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            kind::NodeKind,
            parser::Parser,
        },
        dialect::{
            InferCtx, InferOutcome, IrDialect, MatchRule, ParseContext, TypeInfer, VerifyCtx,
        },
        ir::{
            attr::{AttrKey, AttrValue},
            ids::TypeId,
            loc::TokenSpanIndex,
            operand::Operand,
            types::{AggregateField, AggregateKind, Type},
        },
        op_flags::OpFlags,
        pass::{IrDiagnosticLoc, token_source_span},
        type_match::{TypeMatch, TypeSubst, assignable},
        utils::closest_match,
    },
};

#[derive(Debug, Default)]
pub struct AggregateDialect;

impl IrDialect for AggregateDialect {
    fn name(&self) -> &'static str {
        "aggregate"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[
            MatchRule::Exacts(&["struct.def", "union.def"]),
            MatchRule::Prefix("agg."),
        ]
    }

    /// `struct.def`/`union.def` are types (see [`Self::matches`] on `TypeInner`);
    /// `agg.*` are operations. Types in alias-body position must NOT match here —
    /// see the type-parse comment.
    fn matches(&self, op_name: &str, ctx: ParseContext) -> bool {
        match ctx {
            ParseContext::TypeInner => op_name == "struct.def" || op_name == "union.def",
            ParseContext::Op | ParseContext::ModuleItem => op_name.starts_with("agg."),
            _ => false,
        }
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["struct.def", "union.def", "agg.get", "agg.set", "agg.make"]
    }

    fn flags(&self, name: &str) -> OpFlags {
        if name.starts_with("agg.") {
            OpFlags::PURE
        } else {
            OpFlags::empty()
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn type_infer(&self, op_name: &str) -> Option<&'static dyn TypeInfer> {
        match op_name {
            "agg.get" => Some(&AggGet),
            "agg.set" => Some(&AggSet),
            _ => None,
        }
    }

    /// `agg.make` gets its aggregate type from the `: !S` annotation, so type
    /// inference seeds the result and never fires a hook — validate the field
    /// values here instead: arity + per-field types (struct), or single-member
    /// (union).
    fn verify(&self, cx: &VerifyCtx<'_>) -> bool {
        if cx.module.get_string(cx.op.op_name) != "agg.make" {
            return true;
        }
        // Result type is the annotated aggregate; without it, generic checks
        // (E085/E086) already fired — nothing to add.
        let Some(sig) = &cx.op.type_sig else {
            return true;
        };
        let Some(&agg_ty) = sig.outputs.first() else {
            return true;
        };
        let Some(Type::Aggregate { kind, fields }) = cx.ctx.get_type(agg_ty) else {
            return true;
        };
        let agg_text = cx.module.type_to_string(cx.ctx, agg_ty);
        match kind {
            AggregateKind::Struct => verify_struct_make(cx, &agg_text, fields),
            AggregateKind::Union => verify_union_make(cx, &agg_text, fields),
        }
    }
}

/// A struct is built from one value per field, positionally: arity must match
/// (E092) and each value's type must equal its field's type (E072).
fn verify_struct_make(cx: &VerifyCtx<'_>, agg_text: &str, fields: &[AggregateField]) -> bool {
    if cx.op.operands.len() != fields.len() {
        cx.diagnostics.error_with(
            IrDiagnosticLoc::OpName {
                op: cx.op_id,
                source: cx.op.op_name_token,
            },
            AggregateInitArity::diag(agg_text, fields.len(), cx.op.operands.len()),
            |diagnostic| {
                diagnostic.group(|group| {
                    group.note_at_loc(
                        aggregate_annotation_loc(cx),
                        AnnotatedString::builder()
                            .code(agg_text)
                            .plain(" declares ")
                            .expected(format!("{} fields", fields.len()))
                            .build(),
                    )
                })
            },
        );
        return false;
    }
    let mut ok = true;
    let mut subst = TypeSubst::default();
    for (index, (operand, field)) in cx.op.operands.iter().zip(fields).enumerate() {
        let value_ty = operand_ty(cx, operand);
        if assignable(cx.ctx, value_ty, field.ty, &mut subst) != TypeMatch::Mismatch {
            continue;
        }
        ok = false;
        let found = cx.module.type_to_string(cx.ctx, value_ty);
        let expected = cx.module.type_to_string(cx.ctx, field.ty);
        cx.diagnostics.error_with(
            operand_loc(cx, index),
            FieldTypeMismatch::diag(cx.module.get_ident(field.name), agg_text, &found, &expected),
            |diagnostic| {
                diagnostic
                    .found_at_loc(
                        operand_loc(cx, index),
                        AnnotatedString::builder()
                            .plain("initializer has type ")
                            .found(found.clone())
                            .build(),
                    )
                    .group(|group| {
                        group.note_at_loc(
                            aggregate_annotation_loc(cx),
                            AnnotatedString::builder()
                                .plain("field ")
                                .identifier(cx.module.get_ident(field.name))
                                .plain(" of ")
                                .code(agg_text)
                                .plain(" requires ")
                                .expected(expected.clone())
                                .build(),
                        )
                    })
            },
        );
    }
    ok
}

/// A union is built from exactly one value, which must be one of its members'
/// types (E092 arity, E073 non-member).
fn verify_union_make(cx: &VerifyCtx<'_>, agg_text: &str, fields: &[AggregateField]) -> bool {
    if cx.op.operands.len() != 1 {
        cx.diagnostics.error_with(
            IrDiagnosticLoc::OpName {
                op: cx.op_id,
                source: cx.op.op_name_token,
            },
            AggregateInitArity::diag(agg_text, 1, cx.op.operands.len()),
            |diagnostic| {
                diagnostic.group(|group| {
                    group.note_at_loc(
                        aggregate_annotation_loc(cx),
                        AnnotatedString::builder()
                            .code(agg_text)
                            .plain(" is a union and accepts ")
                            .expected("one initializer")
                            .build(),
                    )
                })
            },
        );
        return false;
    }
    let value_ty = operand_ty(cx, &cx.op.operands[0]);
    if fields.iter().any(|field| {
        assignable(cx.ctx, value_ty, field.ty, &mut TypeSubst::default()) != TypeMatch::Mismatch
    }) {
        return true;
    }
    let found = cx.module.type_to_string(cx.ctx, value_ty);
    let members = fields
        .iter()
        .map(|field| cx.module.type_to_string(cx.ctx, field.ty))
        .collect::<Vec<_>>()
        .join(", ");
    cx.diagnostics.error_with(
        operand_loc(cx, 0),
        NotAUnionMember::diag(&found, agg_text),
        |diagnostic| {
            diagnostic
                .found_at_loc(
                    operand_loc(cx, 0),
                    AnnotatedString::builder()
                        .plain("initializer has type ")
                        .found(found.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        aggregate_annotation_loc(cx),
                        AnnotatedString::builder()
                            .plain("union members accept ")
                            .expected(members.clone())
                            .build(),
                    )
                })
        },
    );
    false
}

fn operand_ty(cx: &VerifyCtx<'_>, operand: &Operand) -> TypeId {
    match operand {
        Operand::Ssa(value) => cx
            .module
            .values
            .get(*value)
            .map(|v| v.ty)
            .unwrap_or(TypeId::INVALID),
        Operand::IntLit { ty, .. } | Operand::RealLit { ty, .. } | Operand::TypeVal(ty) => *ty,
        Operand::BoolLit(_) => cx.ctx.intern_type(Type::Bool),
        _ => TypeId::INVALID,
    }
}

fn operand_loc(cx: &VerifyCtx<'_>, index: usize) -> IrDiagnosticLoc {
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

fn aggregate_annotation_loc(cx: &VerifyCtx<'_>) -> IrDiagnosticLoc {
    cx.op
        .output_type_tokens
        .first()
        .copied()
        .filter(|span| span.is_valid())
        .map(IrDiagnosticLoc::Source)
        .unwrap_or(IrDiagnosticLoc::OpName {
            op: cx.op_id,
            source: cx.op.op_name_token,
        })
}

impl IrCstParser for AggregateDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, ctx: ParseContext) -> bool {
        match ctx {
            // `struct.def`/`union.def { name: type, … }` — one ParamItem per field.
            ParseContext::TypeInner if op == "struct.def" || op == "union.def" => {
                let body = p.start();
                p.expect(T::LBrace);
                while !p.at(T::RBrace) && !p.at_eof() {
                    let field = p.start();
                    grammar::name(p);
                    p.expect(T::Colon);
                    grammar::type_expr(p);
                    field.complete(p, NodeKind::ParamItem);
                    if !p.eat(T::Comma) {
                        break;
                    }
                }
                p.expect(T::RBrace);
                body.complete(p, NodeKind::ParamList);
                true
            }
            // `agg.get`/`agg.set`/`agg.make` — SSA operands, then `#{…}` and `: sig`.
            ParseContext::Op | ParseContext::ModuleItem if op.starts_with("agg.") => {
                grammar::value_list(p);
                self.op_tail(p, Tail::ATTR_DICT | Tail::TYPE_SIG);
                true
            }
            _ => false,
        }
    }
}

/// `%v = agg.get %s #{ field = "x" } : !T` — result is field `x`'s type.
struct AggGet;

impl TypeInfer for AggGet {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let Some(&agg_ty) = cx.operands.first() else {
            return InferOutcome::Deferred;
        };
        if !agg_ty.is_valid() {
            return InferOutcome::Deferred;
        }
        let Some(Type::Aggregate { fields, .. }) = cx.ctx.get_type(agg_ty) else {
            return non_aggregate(cx, agg_ty);
        };
        let Some((field, span)) = field_name(cx) else {
            return InferOutcome::Failed;
        };
        match fields.iter().find(|f| cx.module.get_ident(f.name) == field) {
            Some(f) => InferOutcome::Inferred {
                outputs: smallvec![f.ty],
            },
            None => {
                emit_unknown_field(cx, span, field, agg_ty, fields);
                InferOutcome::Failed
            }
        }
    }
}

/// `%s2 = agg.set %s, %v #{ field = "x" } : !S` — result is the aggregate type;
/// `%v` must match field `x`'s type.
struct AggSet;

impl TypeInfer for AggSet {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let (Some(&agg_ty), Some(&value_ty)) = (cx.operands.first(), cx.operands.get(1)) else {
            return InferOutcome::Deferred;
        };
        if !agg_ty.is_valid() || !value_ty.is_valid() {
            return InferOutcome::Deferred;
        }
        let Some(Type::Aggregate { fields, .. }) = cx.ctx.get_type(agg_ty) else {
            return non_aggregate(cx, agg_ty);
        };
        let Some((field, span)) = field_name(cx) else {
            return InferOutcome::Failed;
        };
        let Some(target) = fields.iter().find(|f| cx.module.get_ident(f.name) == field) else {
            emit_unknown_field(cx, span, field, agg_ty, fields);
            return InferOutcome::Failed;
        };
        if target.ty.is_valid()
            && assignable(cx.ctx, value_ty, target.ty, &mut TypeSubst::default())
                == TypeMatch::Mismatch
        {
            // Point at the value operand `%v` (index 1), the thing with the wrong type.
            let value_loc = IrDiagnosticLoc::Operand {
                op: cx.op_id,
                index: 1,
                source: cx
                    .op
                    .operand_spans
                    .get(1)
                    .copied()
                    .unwrap_or(cx.op.src_token),
            };
            let found = cx.module.type_to_string(cx.ctx, value_ty);
            let expected = cx.module.type_to_string(cx.ctx, target.ty);
            cx.diagnostics.error_with(
                value_loc,
                FieldTypeMismatch::diag(
                    field,
                    &cx.module.type_to_string(cx.ctx, agg_ty),
                    &found,
                    &expected,
                ),
                |diagnostic| {
                    diagnostic
                        .found_at_loc(
                            value_loc,
                            AnnotatedString::builder()
                                .plain("replacement value has type ")
                                .found(found.clone())
                                .build(),
                        )
                        .group(|group| {
                            group.note_at_loc(
                                op_loc(cx),
                                AnnotatedString::builder()
                                    .plain("field ")
                                    .identifier(field)
                                    .plain(" requires ")
                                    .expected(expected.clone())
                                    .build(),
                            )
                        })
                },
            );
            return InferOutcome::Failed;
        }
        // The result is the same aggregate, with the field replaced.
        InferOutcome::Inferred {
            outputs: smallvec![agg_ty],
        }
    }
}

/// Read the `field = "…"` attribute's string value and its source span.
fn field_name<'a>(cx: &InferCtx<'a>) -> Option<(&'a str, TokenSpanIndex)> {
    let dict = cx.ctx.get_attr(cx.op.attrs)?;
    dict.iter().find_map(|(key, value)| match (key, value) {
        (AttrKey::Ident(name, _), AttrValue::Str(text, span))
            if cx.module.get_ident(*name) == "field" =>
        {
            Some((cx.module.get_string(*text), *span))
        }
        _ => None,
    })
}

/// E071, anchored at the field name in source, with a did-you-mean / available
/// list. `fields` are the aggregate's actual members.
fn emit_unknown_field(
    cx: &InferCtx<'_>,
    span: TokenSpanIndex,
    field: &str,
    agg_ty: TypeId,
    fields: &[AggregateField],
) {
    let agg_text = cx.module.type_to_string(cx.ctx, agg_ty);
    let names: Vec<&str> = fields.iter().map(|f| cx.module.get_ident(f.name)).collect();
    cx.diagnostics.error_with(
        IrDiagnosticLoc::from(span),
        UnknownField::diag(field, &agg_text),
        |d| match closest_match(field, &names, 3) {
            Some((suggestion, _)) => {
                if let Some(source) = token_source_span(cx.module, span) {
                    d.fix(
                        Fix::replace(
                            source,
                            format!("\"{suggestion}\""),
                            Some(
                                AnnotatedString::builder()
                                    .plain("replace with field ")
                                    .expected(suggestion)
                                    .build(),
                            ),
                        )
                        .with_applicability(Applicability::MachineApplicable),
                    )
                } else {
                    d.help(
                        AnnotatedString::builder()
                            .plain("did you mean ")
                            .expected(format!("`{suggestion}`"))
                            .plain("?")
                            .build(),
                    )
                }
            }
            None => d.help(
                AnnotatedString::builder()
                    .plain("available fields: ")
                    .expected(names.join(", "))
                    .build(),
            ),
        },
    );
}

fn non_aggregate(cx: &InferCtx<'_>, ty: TypeId) -> InferOutcome {
    // A `TypeParam`/`Named` operand isn't resolved yet — defer, don't reject.
    if matches!(
        cx.ctx.get_type(ty),
        Some(Type::TypeParam(_) | Type::Named(_) | Type::Generic(..) | Type::Pending)
    ) {
        return InferOutcome::Deferred;
    }
    let found = cx.module.type_to_string(cx.ctx, ty);
    cx.diagnostics.error_with(
        op_loc(cx),
        OperandTypeMismatch::diag(
            0,
            cx.module.get_string(cx.op.op_name),
            "an aggregate type",
            &found,
        ),
        |diagnostic| {
            diagnostic
                .found_at_loc(
                    infer_operand_loc(cx, 0),
                    AnnotatedString::builder()
                        .plain("base operand has type ")
                        .found(found.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        op_loc(cx),
                        AnnotatedString::builder()
                            .plain("field access requires ")
                            .expected("an aggregate value")
                            .build(),
                    )
                })
        },
    );
    InferOutcome::Failed
}

fn infer_operand_loc(cx: &InferCtx<'_>, index: usize) -> IrDiagnosticLoc {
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
