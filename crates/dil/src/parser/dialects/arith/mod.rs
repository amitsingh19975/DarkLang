//! The `arith` dialect — integer/float arithmetic, comparison, casts, constants.
//!
//! Reference implementation of a dialect plugin: `IrDialect` gives the namespace
//! + dispatch rules; `IrCstParser::parse_op` parses each op's body by composing
//! the shared grammar (`value_id`, `type_expr`, …) + the reusable `op_tail`.

mod ops;

use std::fmt;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            kind::NodeKind,
            parser::Parser,
        },
        dialect::{IrDialect, MatchRule, ParseContext},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            op::Op,
        },
        op_flags::OpFlags,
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

        let sig = Tail::TYPE_SIG | Tail::ATTR_DICT;
        match shape {
            // %a, %b : !T
            ArithOp::Binary => {
                grammar::value_id(p);
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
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
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
                    return false;
                }
                grammar::value_id(p);
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
                    return false;
                }
                grammar::value_id(p);
                self.op_tail(p, sig);
            }
            // <pred>, %a, %b : !T
            ArithOp::Cmp => {
                {
                    let m = p.start();
                    if !p.expect_with(T::Identifier, |d| d.help(syntax_example(shape))) {
                        m.complete(p, NodeKind::ArithPredicate);
                        return false;
                    }
                    m.complete(p, NodeKind::ArithPredicate);
                }
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
                    return false;
                }
                grammar::value_id(p);
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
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
                    p.expect_kw_with("to", |d| d.help(syntax_example(shape)));
                    grammar::type_expr(p);
                    m.complete(p, NodeKind::CastTypeSig);
                }
                self.op_tail(p, Tail::ATTR_DICT);
            }
        }
        true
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
