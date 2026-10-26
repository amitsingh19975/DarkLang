//! The `ctrl` dialect — block terminators and branches.
//!
//! Shows successor parsing: branch targets are `block_ref` (`^bb(%args)`) — the
//! successor form (values, no types), distinct from a block's own typed params.

mod ops;
mod type_infer;

use std::fmt;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{
        ReturnArityMismatch, ReturnTypeMismatch, YieldArityMismatch, YieldTypeMismatch,
    },
};
use smallvec::SmallVec;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            parser::Parser,
        },
        dialect::{IrDialect, MatchRule, ParseContext, VerifyCtx},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            ids::{OpId, RegionId, TypeId},
            loc::TokenSpanIndex,
            module::Module,
            op::{Op, RegionKind},
            operand::Operand,
            types::Type,
        },
        op_flags::OpFlags,
        pass::IrDiagnosticLoc,
        type_match::{TypeMatch, TypeSubst, assignable},
    },
};

use ops::CtrlOp;

#[derive(Debug, Default)]
pub struct CtrlDialect;

impl IrDialect for CtrlDialect {
    fn name(&self) -> &'static str {
        "ctrl"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ctrl.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::VALID_OPS
    }

    fn flags(&self, name: &str) -> OpFlags {
        CtrlOp::parse(name).map_or(OpFlags::empty(), CtrlOp::flags)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn type_infer(&self, op_name: &str) -> Option<&dyn crate::parser::dialect::TypeInfer> {
        matches!(CtrlOp::parse(op_name), Some(CtrlOp::Ret | CtrlOp::Yield)).then_some(self)
    }

    fn verify(&self, cx: &VerifyCtx<'_>) -> bool {
        if cx.position != ParseContext::Op {
            return true;
        }
        match CtrlOp::parse(cx.module.get_string(cx.op.op_name)) {
            Some(CtrlOp::Ret) => verify_return(cx),
            Some(CtrlOp::Yield) => verify_yield(cx),
            _ => true,
        }
    }

    /// `ctrl.switch %val, ^default, [ (c, ^l), … ]` — the case table's bracketed
    /// `(const, label)` pairs can't be reproduced by the flat generic printer.
    /// The other ctrl ops round-trip through the generic form.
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
        match CtrlOp::parse(module.get_string(op.op_name))? {
            CtrlOp::Switch => Some(write_switch(writer, ctx, module, op)),
            _ => None,
        }
    }
}

struct ReturnContext {
    owner: OpId,
    region: RegionId,
    expected: SmallVec<[(TypeId, TokenSpanIndex); 2]>,
}

fn verify_return(cx: &VerifyCtx<'_>) -> bool {
    let Some(context) = enclosing_return_context(cx) else {
        return true;
    };
    let values = operand_types(cx);
    let expected_tuple = type_tuple(cx, context.expected.iter().map(|(ty, _)| *ty));

    if values.len() != context.expected.len() {
        let got_tuple = type_tuple(cx, values.iter().map(|(ty, _)| *ty));
        let signature_token = context
            .expected
            .iter()
            .map(|(_, token)| *token)
            .find(|token| token.is_valid());
        cx.diagnostics.error_with(
            IrDiagnosticLoc::from(cx.op.src_token),
            ReturnArityMismatch::diag(&got_tuple, &expected_tuple),
            |builder| {
                builder.group(|group| {
                    group.note_at_loc(
                        return_signature_loc(cx, &context, signature_token),
                        AnnotatedString::builder()
                            .plain("the callable is declared to return ")
                            .expected(expected_tuple.clone())
                            .build(),
                    )
                })
            },
        );
        return false;
    }

    let mut valid = true;
    let mut subst = TypeSubst::default();
    for ((found, span), (expected, token)) in values.iter().zip(&context.expected) {
        if assignable(cx.ctx, *found, *expected, &mut subst) != TypeMatch::Mismatch {
            continue;
        }
        valid = false;
        let expected_name = cx.module.type_to_string(cx.ctx, *expected);
        cx.diagnostics.error_with(
            IrDiagnosticLoc::from(*span),
            ReturnTypeMismatch::diag(&cx.module.type_to_string(cx.ctx, *found), &expected_name),
            |builder| {
                builder.group(|group| {
                    group.note_at_loc(
                        return_signature_loc(cx, &context, token.is_valid().then_some(*token)),
                        AnnotatedString::builder()
                            .plain("declared return type ")
                            .expected(expected_name.clone())
                            .plain(" is here")
                            .build(),
                    )
                })
            },
        );
    }
    valid
}

fn verify_yield(cx: &VerifyCtx<'_>) -> bool {
    let block = cx.op.parent;
    if !block.is_valid() {
        return true;
    }
    let region = cx.module.block(block).parent;
    if !region.is_valid() {
        return true;
    }
    let parent = cx.module.region(region).parent;
    let expected: SmallVec<[TypeId; 2]> = cx
        .module
        .op(parent)
        .results
        .iter()
        .map(|result| cx.module.value(*result).ty)
        .collect();
    // Preserve the previous verifier behavior for non-result-bearing parents.
    if expected.is_empty() {
        return true;
    }

    let yielded = operand_types(cx);
    let expected_tuple = type_tuple(cx, expected.iter().copied());
    if yielded.len() != expected.len() {
        let got_tuple = type_tuple(cx, yielded.iter().map(|(ty, _)| *ty));
        cx.diagnostics.error_with(
            IrDiagnosticLoc::from(cx.op.src_token),
            YieldArityMismatch::diag(&got_tuple, &expected_tuple),
            |builder| {
                builder.group(|group| {
                    group.note_at_loc(
                        enclosing_op_loc(cx, parent),
                        AnnotatedString::builder()
                            .plain("the enclosing operation produces ")
                            .expected(expected_tuple.clone())
                            .build(),
                    )
                })
            },
        );
        return false;
    }

    let mut valid = true;
    let mut subst = TypeSubst::default();
    for (index, ((found, span), expected)) in yielded.iter().zip(&expected).enumerate() {
        if assignable(cx.ctx, *found, *expected, &mut subst) != TypeMatch::Mismatch {
            continue;
        }
        valid = false;
        let expected_name = cx.module.type_to_string(cx.ctx, *expected);
        cx.diagnostics.error_with(
            IrDiagnosticLoc::from(*span),
            YieldTypeMismatch::diag(
                index,
                &cx.module.type_to_string(cx.ctx, *found),
                &expected_name,
            ),
            |builder| {
                builder.group(|group| {
                    group.note_at_loc(
                        enclosing_op_loc(cx, parent),
                        AnnotatedString::builder()
                            .plain("enclosing result type ")
                            .expected(expected_name.clone())
                            .plain(" is established here")
                            .build(),
                    )
                })
            },
        );
    }
    valid
}

fn enclosing_op_loc(cx: &VerifyCtx<'_>, op: OpId) -> IrDiagnosticLoc {
    let parent = cx.module.op(op);
    IrDiagnosticLoc::OpName {
        op,
        source: if parent.op_name_token.is_valid() {
            parent.op_name_token
        } else {
            parent.src_token
        },
    }
}

fn enclosing_return_context(cx: &VerifyCtx<'_>) -> Option<ReturnContext> {
    if !cx.op.parent.is_valid() {
        return None;
    }
    let mut region = cx.module.block(cx.op.parent).parent;
    loop {
        let region_data = cx.module.region(region);
        let owner = region_data.parent;

        if region_data.kind == RegionKind::Callable {
            let expected = region_data
                .ret
                .iter()
                .copied()
                .filter(|ty| !matches!(cx.ctx.get_type(*ty), Some(Type::Unit)))
                .map(|ty| (ty, TokenSpanIndex::INVALID))
                .collect();
            return Some(ReturnContext {
                owner,
                region,
                expected,
            });
        }

        if let Some(function) = cx.module.op_func(owner) {
            let expected = function
                .ret_ty
                .iter()
                .enumerate()
                .filter(|(_, ty)| !matches!(cx.ctx.get_type(**ty), Some(Type::Unit)))
                .map(|(index, ty)| {
                    (
                        *ty,
                        function
                            .ret_type_tokens
                            .get(index)
                            .copied()
                            .unwrap_or(TokenSpanIndex::INVALID),
                    )
                })
                .collect();
            return Some(ReturnContext {
                owner,
                region,
                expected,
            });
        }

        let parent_block = cx.module.op(owner).parent;
        if !parent_block.is_valid() {
            return None;
        }
        region = cx.module.block(parent_block).parent;
    }
}

fn return_signature_loc(
    cx: &VerifyCtx<'_>,
    context: &ReturnContext,
    token: Option<TokenSpanIndex>,
) -> IrDiagnosticLoc {
    match token {
        Some(token) if token.is_valid() => IrDiagnosticLoc::Source(token),
        _ if context.owner.is_valid() => IrDiagnosticLoc::OpName {
            op: context.owner,
            source: cx.module.op(context.owner).op_name_token,
        },
        _ => IrDiagnosticLoc::Region(context.region),
    }
}

fn operand_types(cx: &VerifyCtx<'_>) -> SmallVec<[(TypeId, TokenSpanIndex); 2]> {
    cx.op
        .operands
        .iter()
        .enumerate()
        .filter_map(|(index, operand)| match operand {
            Operand::Ssa(value) => Some((
                cx.module.value(*value).ty,
                cx.op
                    .operand_spans
                    .get(index)
                    .copied()
                    .unwrap_or(cx.op.src_token),
            )),
            _ => None,
        })
        .collect()
}

fn type_tuple(cx: &VerifyCtx<'_>, types: impl Iterator<Item = TypeId>) -> String {
    let values: Vec<_> = types
        .map(|ty| cx.module.type_to_string(cx.ctx, ty))
        .collect();
    format!("({})", values.join(", "))
}

/// `ctrl.switch %val, ^default, [ (c0, ^l0), (c1, ^l1), … ] [attrs]`. Operands are
/// `[%val, ^default, c0, ^l0, c1, ^l1, …]`.
fn write_switch(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;

    let mut operands = op.operands.iter();
    if let Some(value) = operands.next() {
        writer.write_operand(ctx, module, value)?;
    }
    writer.write_str(", ")?;
    if let Some(default) = operands.next() {
        writer.write_operand(ctx, module, default)?;
    }

    let cases: Vec<_> = operands.collect();
    if !cases.is_empty() {
        writer.write_str(", [ ")?;
        for (index, pair) in cases.chunks(2).enumerate() {
            if index != 0 {
                writer.write_str(", ")?;
            }
            writer.write_str("(")?;
            writer.write_operand(ctx, module, pair[0])?;
            if let Some(label) = pair.get(1) {
                writer.write_str(", ")?;
                writer.write_operand(ctx, module, label)?;
            }
            writer.write_str(")")?;
        }
        writer.write_str(" ]")?;
    }

    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    Ok(())
}

impl IrCstParser for CtrlDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, _ctx: ParseContext) -> bool {
        let Some(shape) = CtrlOp::parse(op) else {
            p.emit_unknown_op(op, p.op_name_tok(), self.name(), self.valid_ops());
            return false;
        };

        // One `syntax:` help for the op; every plain `expect` inside carries it.
        p.syntax_scope(syntax_thunk(shape), |p| {
            match shape {
                // ctrl.ret / ctrl.yield  [%a, %b : (!T, !U)]  — same operand shape.
                CtrlOp::Ret | CtrlOp::Yield => {
                    grammar::value_list(p); // optional operands
                    self.op_tail(p, Tail::TYPE_SIG | Tail::ATTR_DICT);
                }
                // ctrl.br ^bb(%a, %b)
                CtrlOp::Br => {
                    grammar::block_ref(p);
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // ctrl.cond_br %cond, ^then(%a), ^else(%b)
                CtrlOp::CondBr => {
                    grammar::value_id(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::block_ref(p);
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::block_ref(p);
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // ctrl.switch %val, ^default, [ (0, ^a), (1, ^b) ]
                CtrlOp::Switch => {
                    grammar::value_id(p); // %val
                    if !p.expect(T::Comma) {
                        return false;
                    }
                    grammar::block_ref(p); // ^default
                    if p.eat(T::Comma) && p.eat(T::LBracket) {
                        while !p.at(T::RBracket) && !p.at_eof() {
                            p.expect(T::LParen);
                            grammar::literal(p); // case constant
                            p.expect(T::Comma);
                            grammar::block_ref(p); // ^label
                            p.expect(T::RParen);
                            if !p.eat(T::Comma) {
                                break;
                            }
                        }
                        p.expect(T::RBracket);
                    }
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // ctrl.unreachable  /  ctrl.trap  — no operands.
                CtrlOp::Unreachable | CtrlOp::Trap => {
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // ctrl.assert %cond [, ("msg" | %msg)]  — message is a literal or a
                // comptime value ref.
                CtrlOp::Assert => {
                    grammar::value_id(p);
                    if p.eat(T::Comma) {
                        if p.at(T::Percentage) {
                            grammar::value_id(p); // %msg
                        } else {
                            grammar::literal(p); // "msg"
                        }
                    }
                    self.op_tail(p, Tail::ATTR_DICT);
                }
            }
            true
        })
    }
}

/// Fn-pointer thunks that build the `syntax:` help lazily — one per shape.
fn syntax_thunk(shape: CtrlOp) -> fn() -> AnnotatedString {
    match shape {
        CtrlOp::Ret => || syntax_example(CtrlOp::Ret),
        CtrlOp::Yield => || syntax_example(CtrlOp::Yield),
        CtrlOp::Br => || syntax_example(CtrlOp::Br),
        CtrlOp::CondBr => || syntax_example(CtrlOp::CondBr),
        CtrlOp::Switch => || syntax_example(CtrlOp::Switch),
        CtrlOp::Unreachable => || syntax_example(CtrlOp::Unreachable),
        CtrlOp::Trap => || syntax_example(CtrlOp::Trap),
        CtrlOp::Assert => || syntax_example(CtrlOp::Assert),
    }
}

/// Highlighted `syntax: <form>` help for a ctrl op shape.
fn syntax_example(shape: CtrlOp) -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ");
    match shape {
        CtrlOp::Ret => b.syntax(|s| {
            s.op("ctrl.ret")
                .plain(" ")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(" : (")
                .ty("!T")
                .punct(", ")
                .ty("!U")
                .punct(")")
        }),
        CtrlOp::Yield => b.syntax(|s| {
            s.op("ctrl.yield")
                .plain(" ")
                .value("%a")
                .punct(" : ")
                .ty("!T")
        }),
        CtrlOp::Br => b.syntax(|s| {
            s.op("ctrl.br")
                .plain(" ")
                .block("^bb")
                .punct("(")
                .value("%a")
                .punct(", ")
                .value("%b")
                .punct(")")
        }),
        CtrlOp::CondBr => b.syntax(|s| {
            s.op("ctrl.cond_br")
                .plain(" ")
                .value("%cond")
                .punct(", ")
                .block("^then")
                .punct("(")
                .value("%a")
                .punct("), ")
                .block("^else")
                .punct("(")
                .value("%b")
                .punct(")")
        }),
        CtrlOp::Switch => b.syntax(|s| {
            s.op("ctrl.switch")
                .plain(" ")
                .value("%val")
                .punct(", ")
                .block("^default")
                .punct(", [ (")
                .number("0")
                .punct(", ")
                .block("^a")
                .punct("), (")
                .number("1")
                .punct(", ")
                .block("^b")
                .punct(") ]")
        }),
        CtrlOp::Unreachable => b.syntax(|s| s.op("ctrl.unreachable")),
        CtrlOp::Trap => b.syntax(|s| s.op("ctrl.trap")),
        CtrlOp::Assert => b.syntax(|s| {
            s.op("ctrl.assert")
                .plain(" ")
                .value("%cond")
                .punct(", ")
                .string("\"msg\"")
        }),
    }
    .build()
}
