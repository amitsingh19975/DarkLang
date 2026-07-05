//! The `ctrl` dialect — block terminators and branches.
//!
//! Shows successor parsing: branch targets are `block_ref` (`^bb(%args)`) — the
//! successor form (values, no types), distinct from a block's own typed params.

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
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
                    return false;
                }
                grammar::block_ref(p);
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
                    return false;
                }
                grammar::block_ref(p);
                self.op_tail(p, Tail::ATTR_DICT);
            }
            // ctrl.switch %val, ^default, [ (0, ^a), (1, ^b) ]
            CtrlOp::Switch => {
                grammar::value_id(p); // %val
                if !p.expect_with(T::Comma, |d| d.help(syntax_example(shape))) {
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
