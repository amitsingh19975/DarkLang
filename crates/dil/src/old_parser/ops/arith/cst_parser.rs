use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{emitter::Emitter, errors::diganostic_error::ExpectedToken};

use crate::{
    lexer::tokens::IrTokenKind,
    old_parser::{
        cst::NodeKind,
        op::{IrCstParser, IrDialect, ParseContext},
        state::{Parser, State},
    },
};

use super::{ArithDialect, ArithOp};

impl IrCstParser for ArithDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::Op => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl ArithDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = ArithOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // arith.const <literal> [: !type]
            ArithOp::Const => {
                if !p.eat_literal(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // arith.cmpi <pred>, %a, %b : !type
            ArithOp::CmpI | ArithOp::CmpF => {
                if !self.parse_cmp_op(p, e) {
                    return false;
                }
            }

            // arith.extsi %a : !src to !dst  (and other casts)
            ArithOp::Extsi
            | ArithOp::Extui
            | ArithOp::Extf
            | ArithOp::Truncf
            | ArithOp::Trunci
            | ArithOp::Sitofp
            | ArithOp::Uitofp
            | ArithOp::Fptosi
            | ArithOp::Fptoui
            | ArithOp::Bitcast
            | ArithOp::IndexCast
            | ArithOp::IndexCastui
            | ArithOp::ScalingExtf
            | ArithOp::ScalingTruncf => {
                if !self.parse_cast_op(p, e) {
                    return false;
                }
            }

            // arith.negf %a : !type  (unary)
            ArithOp::Negf | ArithOp::Neg => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // arith.select %cond, %a, %b : !type  (3 operands)
            ArithOp::Select => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // All binary ops: %a, %b : !type
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::Max
            | ArithOp::Min
            | ArithOp::Addi
            | ArithOp::Subi
            | ArithOp::Muli
            | ArithOp::Divui
            | ArithOp::Divsi
            | ArithOp::Remui
            | ArithOp::Remsi
            | ArithOp::Ceildivsi
            | ArithOp::Ceildivui
            | ArithOp::Floordivsi
            | ArithOp::MuliExtended
            | ArithOp::MulsiExtended
            | ArithOp::AdduiExtended
            | ArithOp::Andi
            | ArithOp::Ori
            | ArithOp::Xori
            | ArithOp::Shli
            | ArithOp::Shrui
            | ArithOp::Shrsi
            | ArithOp::Maxsi
            | ArithOp::Maxui
            | ArithOp::Minsi
            | ArithOp::Minui
            | ArithOp::Addf
            | ArithOp::Subf
            | ArithOp::Mulf
            | ArithOp::Divf
            | ArithOp::Remf
            | ArithOp::Maximumf
            | ArithOp::Minimumf
            | ArithOp::Maxnumf
            | ArithOp::Minnumf => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }
        }

        true
    }

    // arith.cmpi <pred>, %a, %b : !type
    fn parse_cmp_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.at(IrTokenKind::Identifier) {
            let found = p.peek_text().to_string();
            e.error(
                p.pos(),
                ExpectedToken::message("a comparison predicate (eq, ne, slt, …)", &found),
            )
            .code(ExpectedToken::CODE)
            .emit()
            .ok();
            return false;
        }
        p.open_node(NodeKind::ArithPredicate);
        p.advance(); // eat predicate keyword
        p.close_and_add_child();

        if !p.expect(IrTokenKind::Comma, e) {
            return false;
        }
        if !p.eat_value_id(e) {
            return false;
        }
        if !p.expect(IrTokenKind::Comma, e) {
            return false;
        }
        if !p.eat_value_id(e) {
            return false;
        }
        self.parse_tail(p, true, false, e);
        true
    }

    // arith.extsi %a : !src to !dst
    fn parse_cast_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.eat_value_id(e) {
            return false;
        }
        if p.at(IrTokenKind::Colon) {
            p.open_node(NodeKind::CastTypeSig);
            p.advance(); // eat `:`
            p.parse_native(State::Type, e);
            if !(p.at(IrTokenKind::Identifier) && p.peek_text() == "to") {
                let found = p.peek_text().to_string();
                e.error(
                    p.pos(),
                    ExpectedToken::message("`to` in cast type signature", &found),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
                p.close_and_add_child(); // CastTypeSig (partial)
                return false;
            }
            p.advance(); // eat `to`
            p.parse_native(State::Type, e);
            p.close_and_add_child(); // CastTypeSig
        }
        self.parse_tail(p, false, false, e);
        true
    }
}
