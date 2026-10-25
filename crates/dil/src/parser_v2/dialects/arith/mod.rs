//! The `arith` dialect — integer/float arithmetic, comparison, casts, constants.
//!
//! Reference implementation of a dialect plugin: `IrDialect` gives the namespace
//! + dispatch rules; `IrCstParser::parse_op` parses each op's body by composing
//! the shared grammar (`value_id`, `type_expr`, …) + the reusable `op_tail`.

mod fold;
mod ops;
mod type_infer;

use std::fmt;

use dark_lang_common::{index::Index, value_store::Radix};
use dark_lang_diagnostics::errors::diganostic_error::{
    FloatBitPatternOutOfRange, IntegerLiteralOutOfRange, InvalidConstantLiteral,
};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Applicability, Fix},
    span::Span,
};
use rug::Integer;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            kind::NodeKind,
            parser::Parser,
        },
        dialect::{IrDialect, MatchRule, ParseContext, VerifyCtx},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            op::Op,
            operand::Operand,
            types::{FloatKind, Type},
        },
        op_flags::OpFlags,
        pass::IrDiagnosticLoc,
    },
};

use ops::ArithOp;

#[derive(Debug, Default)]
pub struct ArithDialect;

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::VALID_OPS
    }

    fn flags(&self, name: &str) -> OpFlags {
        ArithOp::parse(name).map_or(OpFlags::empty(), |op| op.flags(name))
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn verify(&self, cx: &VerifyCtx<'_>) -> bool {
        if cx.position != ParseContext::Op
            || ArithOp::parse(cx.module.get_string(cx.op.op_name)) != Some(ArithOp::Const)
        {
            return true;
        }
        verify_const(cx)
    }

    /// `arith.<cast> %a : !src to !dst` — a cast prints its own `src to dst`
    /// signature (the generic `(in) -> (out)` form its parser wouldn't accept).
    /// Every other arith op round-trips through the generic printer.
    fn dump(
        &self,
        writer: &mut Writer<'_>,
        ctx: &Context,
        module: &Module,
        item: DumpItem<'_>,
    ) -> Option<fmt::Result> {
        let DumpItem::Operation(op) = item else {
            return None;
        };
        match ArithOp::parse(module.get_string(op.op_name))? {
            ArithOp::Cast => Some(write_cast(writer, ctx, module, op)),
            _ => None,
        }
    }

    fn as_fold(&self) -> Option<&dyn crate::parser::passes::fold::basic::DialectFold> {
        Some(self)
    }

    fn type_infer(&self, _op_name: &str) -> Option<&dyn crate::parser::dialect::TypeInfer> {
        Some(self)
    }
}

fn verify_const(cx: &VerifyCtx<'_>) -> bool {
    let Some(operand) = cx.op.operands.first() else {
        return true; // generic arity verification owns this diagnostic
    };
    let Some(ty_id) = cx
        .op
        .results
        .first()
        .and_then(|id| cx.module.values.get(*id))
        .map(|value| value.ty)
        .or_else(|| cx.op.type_sig.as_ref()?.outputs.first().copied())
    else {
        return true;
    };
    let Some(ty) = cx.ctx.get_type(ty_id) else {
        return true;
    };
    let loc = IrDiagnosticLoc::Operand {
        op: cx.op_id,
        index: 0,
        source: cx
            .op
            .operand_spans
            .first()
            .copied()
            .unwrap_or(cx.op.src_token),
    };
    let type_loc = cx
        .op
        .output_type_tokens
        .first()
        .copied()
        .filter(|span| span.is_valid())
        .map(IrDiagnosticLoc::Source)
        .unwrap_or(IrDiagnosticLoc::OpName {
            op: cx.op_id,
            source: cx.op.op_name_token,
        });
    let ty_name = cx.module.type_to_string(cx.ctx, ty_id);

    match (operand, ty) {
        (Operand::BoolLit(_), Type::Bool) => true,
        // `!index` is a platform-width integer: any integer literal constructs one.
        (Operand::IntLit { .. }, Type::Index) => true,
        // `arith.const N : !vec(!int, n)` splats `N` across an integer vector.
        (Operand::IntLit { .. }, Type::Vec(elem, _))
            if matches!(
                cx.ctx.get_type(*elem),
                Some(Type::Integer(_) | Type::Index)
            ) =>
        {
            true
        }
        (Operand::IntLit { id, neg, .. }, Type::Integer(width)) => {
            let Some(value) = cx.module.integer(*id) else {
                return true;
            };
            if integer_fits(value, *neg, *width) {
                true
            } else {
                let rendered = signed_integer(value, *neg);
                let (min, max) = integer_range(*width);
                cx.diagnostics.error_with(
                    loc,
                    IntegerLiteralOutOfRange::diag(&rendered, &ty_name),
                    |builder| {
                        builder
                            .found_at_loc(
                                loc,
                                AnnotatedString::builder()
                                    .plain("literal is outside the range of ")
                                    .found(ty_name.clone())
                                    .build(),
                            )
                            .group(|group| {
                                group.note_at_loc(
                                    type_loc,
                                    AnnotatedString::builder()
                                        .code(ty_name.clone())
                                        .plain(" is a signless ")
                                        .emphasis(format!("{width}-bit"))
                                        .plain(" integer")
                                        .build(),
                                )
                            })
                            .help(
                                AnnotatedString::builder()
                                    .plain("use a value from ")
                                    .expected(min)
                                    .plain(" through ")
                                    .expected(max)
                                    .build(),
                            )
                    },
                );
                false
            }
        }
        // MLIR FloatAttr semantics: decimal float syntax is rounded to the
        // destination semantics. Ordinary inexact conversion is not an error.
        (Operand::RealLit { .. }, Type::Float(_)) => true,
        // A hexadecimal integer token denotes the exact representation bits,
        // including infinities and NaN payloads.
        (
            Operand::IntLit {
                id,
                radix: Radix::Hexadecimal,
                neg: false,
                ..
            },
            Type::Float(kind),
        ) => {
            let Some(value) = cx.module.integer(*id) else {
                return true;
            };
            if value.significant_bits() <= float_storage_bits(*kind) {
                true
            } else {
                let rendered = format!("0x{value:X}");
                let available = float_storage_bits(*kind);
                let required = value.significant_bits();
                cx.diagnostics.error_with(
                    loc,
                    FloatBitPatternOutOfRange::diag(&rendered, &ty_name),
                    |builder| {
                        builder
                            .found_at_loc(
                                loc,
                                AnnotatedString::builder()
                                    .plain("bit pattern requires ")
                                    .found(format!("{required} bits"))
                                    .build(),
                            )
                            .group(|group| {
                                group.note_at_loc(
                                    type_loc,
                                    AnnotatedString::builder()
                                        .code(ty_name.clone())
                                        .plain(" stores only ")
                                        .expected(format!("{available} bits"))
                                        .build(),
                                )
                            })
                            .help(
                                AnnotatedString::builder()
                                    .plain("use at most ")
                                    .expected(format!(
                                        "{} hexadecimal digits",
                                        available.div_ceil(4)
                                    ))
                                    .plain(" or choose a wider floating-point type")
                                    .build(),
                            )
                    },
                );
                false
            }
        }
        (
            Operand::IntLit {
                id,
                radix: Radix::Decimal,
                neg,
                ..
            },
            Type::Float(_),
        ) => {
            let Some(value) = cx.module.integer(*id) else {
                return true;
            };
            let rendered = signed_integer(value, *neg);
            let replacement = format!("{rendered}.0");
            cx.diagnostics.error_with(
                loc,
                InvalidConstantLiteral::diag(&rendered, &ty_name),
                |builder| {
                    builder
                        .found_at_loc(loc, "integer spelling used for a floating-point result")
                        .group(|group| {
                            group.note_at_loc(
                                type_loc,
                                AnnotatedString::builder()
                                    .code(ty_name.clone())
                                    .plain(" requires floating-point literal syntax")
                                    .build(),
                            )
                        })
                        .fix(
                            Fix::rel_replace(
                                Span::from_size(0, rendered.len()),
                                replacement,
                                Some("write the literal using floating-point syntax"),
                            )
                            .with_applicability(Applicability::MachineApplicable),
                        )
                },
            );
            false
        }
        _ => {
            let literal = literal_name(operand);
            cx.diagnostics.error_with(
                loc,
                InvalidConstantLiteral::diag(&literal, &ty_name),
                |diagnostic| {
                    diagnostic
                        .found_at_loc(
                            loc,
                            AnnotatedString::builder()
                                .plain("literal has incompatible form ")
                                .found(literal.clone())
                                .build(),
                        )
                        .group(|group| {
                            group.note_at_loc(
                                type_loc,
                                AnnotatedString::builder()
                                    .plain("result is annotated as ")
                                    .expected(ty_name.clone())
                                    .build(),
                            )
                        })
                },
            );
            false
        }
    }
}

fn integer_fits(magnitude: &Integer, negative: bool, width: u32) -> bool {
    if width == 0 || magnitude < &0 {
        return false;
    }
    let limit = Integer::from(1) << if negative { width - 1 } else { width };
    if negative {
        magnitude <= &limit
    } else {
        magnitude < &limit
    }
}

fn integer_range(width: u32) -> (String, String) {
    if width == 0 {
        return ("no values".into(), "no values".into());
    }
    let min = -(Integer::from(1) << (width - 1));
    let max: Integer = (Integer::from(1) << width) - 1;
    (min.to_string(), max.to_string())
}

fn signed_integer(value: &Integer, negative: bool) -> String {
    if negative && value != &0 {
        format!("-{value}")
    } else {
        value.to_string()
    }
}

fn float_storage_bits(kind: FloatKind) -> u32 {
    match kind {
        FloatKind::F16 | FloatKind::BF16 => 16,
        FloatKind::F32 => 32,
        FloatKind::F64 => 64,
        FloatKind::F80 => 80,
        FloatKind::F128 | FloatKind::PpcF128 => 128,
    }
}

fn literal_name(operand: &Operand) -> String {
    match operand {
        Operand::BoolLit(value) => value.to_string(),
        Operand::IntLit { .. } => "integer".into(),
        Operand::RealLit { .. } => "real".into(),
        Operand::StrLit(_) => "string".into(),
        _ => "operand".into(),
    }
}

/// `<name> <operand> : <src> to <dst> [attrs]`.
fn write_cast(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;
    if let Some(operand) = op.operands.first() {
        writer.write_operand(ctx, module, operand)?;
    }
    if let Some(signature) = &op.type_sig {
        writer.write_str(" : ")?;
        if let Some(&src) = signature.inputs.first() {
            writer.write_type(ctx, module, src)?;
        }
        writer.write_str(" to ")?;
        if let Some(&dst) = signature.outputs.first() {
            writer.write_type(ctx, module, dst)?;
        }
    }
    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    Ok(())
}

impl IrCstParser for ArithDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, ctx: ParseContext) -> bool {
        debug_assert!(matches!(ctx, ParseContext::Op | ParseContext::ModuleItem));

        let Some(shape) = ArithOp::parse(op) else {
            p.emit_unknown_op(op, p.op_name_tok(), self.name(), self.valid_ops());
            return false;
        };

        // One `syntax:` help for the op; every plain `expect` inside carries it.
        p.syntax_scope(syntax_thunk(shape), |p| {
            let sig = Tail::TYPE_SIG | Tail::ATTR_DICT;
            match shape {
                // %a, %b : !T
                ArithOp::Binary => {
                    grammar::value_id(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // %a : !T
                ArithOp::Unary => {
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // %cond, %a, %b : !T
                ArithOp::Select => {
                    grammar::value_id(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::value_id(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // <pred>, %a, %b : !T
                ArithOp::Cmp => {
                    {
                        let m = p.start();
                        if !p.expect(T::Identifier) {
                            m.complete(p, NodeKind::ArithPredicate);
                            return false;
                        }
                        m.complete(p, NodeKind::ArithPredicate);
                    }
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::value_id(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // <literal> : !T
                ArithOp::Const => {
                    grammar::literal(p);
                    self.op_tail(p, sig);
                }
                // %a : !src to !dst  (own `CastTypeSig`, so no generic type sig)
                ArithOp::Cast => {
                    grammar::value_id(p);
                    if p.at(T::Colon) {
                        let m = p.start();
                        p.bump(T::Colon);
                        grammar::type_expr(p);
                        p.expect_kw("to");
                        grammar::type_expr(p);
                        m.complete(p, NodeKind::CastTypeSig);
                    }
                    self.op_tail(p, Tail::ATTR_DICT);
                }
            }
            true
        })
    }
}

/// Fn-pointer thunks that build the `syntax:` help lazily — one per shape, each a
/// non-capturing closure (no allocation to set the scope).
fn syntax_thunk(shape: ArithOp) -> fn() -> AnnotatedString {
    match shape {
        ArithOp::Binary => || syntax_example(ArithOp::Binary),
        ArithOp::Unary => || syntax_example(ArithOp::Unary),
        ArithOp::Select => || syntax_example(ArithOp::Select),
        ArithOp::Cmp => || syntax_example(ArithOp::Cmp),
        ArithOp::Const => || syntax_example(ArithOp::Const),
        ArithOp::Cast => || syntax_example(ArithOp::Cast),
    }
}

/// A `syntax: <form>` help message with the example op SYNTAX-HIGHLIGHTED via the
/// reusable `.syntax(|s| …)` builder — values cyan, op blue, types green, etc.
fn syntax_example(shape: ArithOp) -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ");
    match shape {
        // %r = arith.add %a, %b : !T
        ArithOp::Binary => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.add")
                .plain(" ")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(" : ")
                .ty("!T")
        }),
        // %r = arith.neg %a : !T
        ArithOp::Unary => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.neg")
                .plain(" ")
                .value("%a")
                .punct(" : ")
                .ty("!T")
        }),
        // %r = arith.select %cond, %a, %b : !T
        ArithOp::Select => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.select")
                .plain(" ")
                .value("%cond")
                .punct(", ")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(" : ")
                .ty("!T")
        }),
        // %r = arith.cmp <pred>, %a, %b : !T
        ArithOp::Cmp => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.cmp")
                .plain(" ")
                .keyword("<pred>")
                .punct(", ")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(" : ")
                .ty("!T")
        }),
        // %r = arith.const <value> : !T
        ArithOp::Const => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.const")
                .plain(" ")
                .number("<value>")
                .punct(" : ")
                .ty("!T")
        }),
        // %r = arith.extsi %a : !src to !dst
        ArithOp::Cast => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("arith.extsi")
                .plain(" ")
                .value("%a")
                .punct(" : ")
                .ty("!src")
                .plain(" ")
                .keyword("to")
                .plain(" ")
                .ty("!dst")
        }),
    }
    .build()
}
