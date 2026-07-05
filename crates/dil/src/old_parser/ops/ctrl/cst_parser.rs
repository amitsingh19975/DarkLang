use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter,
    errors::diganostic_error::ExpectedToken,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        cst::NodeKind,
        op::{IrCstParser, IrDialect, ParseContext},
        state::Parser,
    },
};

use super::CtrlDialect;

impl CtrlDialect {
    fn parse_block_ref(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        p.open_node(NodeKind::BlockRef);
        if !p.eat_block_label(e) {
            p.mark_error();
            p.close_and_add_child();
            return false;
        }
        if p.eat(IrTokenKind::LParen) {
            while !p.at(IrTokenKind::RParen) && !p.at_eof() {
                if !p.eat_value_id(e) {
                    p.close_and_add_child();
                    return false;
                }
                if !p.eat(IrTokenKind::Comma) {
                    break;
                }
            }
            if !p.expect(IrTokenKind::RParen, e) {
                p.close_and_add_child();
                return false;
            }
        }
        p.close_and_add_child();
        true
    }

    // [ ^label: %value, ... ]
    //
    // Each entry is wrapped in a `NodeKind::BlockRef` node so the converter can
    // produce a proper `IrOperand::BlockRef { label, args: [incoming_val] }`.
    fn parse_phi_entries(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.expect(IrTokenKind::LBracket, e) {
            return false;
        }

        if p.eat(IrTokenKind::RBracket) {
            return true;
        }

        loop {
            p.open_node(NodeKind::BlockRef);

            if !p.eat_block_label(e) {
                p.mark_error();
                p.close_and_add_child();
                return false;
            }
            if !p.expect(IrTokenKind::Colon, e) {
                p.close_and_add_child();
                return false;
            }

            let ok = match p.peek() {
                IrTokenKind::Percentage => p.eat_value_id(e),
                IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::TrueBoolLiteral
                | IrTokenKind::FalseBoolLiteral
                | IrTokenKind::StringLiteral => {
                    p.eat_literal(e);
                    true
                }
                IrTokenKind::At => p.eat_global_ref(e),
                _ => {
                    let got = p.peek_text().to_string();
                    p.mark_error();
                    e.error(p.pos(), ExpectedToken::message("a value in phi entry", &got))
                        .code(ExpectedToken::CODE)
                        .begin_annotation()
                        .help(
                            None,
                            AnnotatedString::builder()
                                .plain("Phi entries take the form ")
                                .styled(
                                    "`^label: %value`",
                                    Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                                )
                                .plain(". Example: ")
                                .styled(
                                    "`[^then: %a, ^else: %b]`",
                                    Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                                )
                                .build(),
                        )
                        .end_annotation()
                        .emit()
                        .ok();
                    false
                }
            };

            p.close_and_add_child();

            if !ok {
                return false;
            }

            if !p.eat(IrTokenKind::Comma) {
                break;
            }
            if p.at(IrTokenKind::RBracket) {
                break; // trailing comma
            }
        }

        p.expect(IrTokenKind::RBracket, e)
    }
}

impl IrCstParser for CtrlDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::Op => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl CtrlDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = super::CtrlOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // ctrl.ret [ %val [ : !type ] ]
            super::CtrlOp::Ret => {
                if p.at(IrTokenKind::Percentage) {
                    if !p.eat_value_id(e) {
                        return false;
                    }
                }
                self.parse_tail(p, true, false, e);
            }

            // ctrl.yield [ %v [, %v ]* [ : types ] ] — region results to the
            // enclosing op (may yield several values).
            super::CtrlOp::Yield => {
                while p.at(IrTokenKind::Percentage) {
                    if !p.eat_value_id(e) {
                        return false;
                    }
                    if !p.eat(IrTokenKind::Comma) {
                        break;
                    }
                }
                self.parse_tail(p, true, false, e);
            }

            // ctrl.br ^label [ ( %arg, ... ) ]
            super::CtrlOp::Br => {
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // ctrl.cond_br %cond, ^true [ ( args ) ], ^false [ ( args ) ]
            super::CtrlOp::CondBr => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // ctrl.switch %val, ^default, [ (cst, ^label), ... ]
            super::CtrlOp::Switch => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                if p.eat(IrTokenKind::Comma) && p.eat(IrTokenKind::LBracket) {
                    while !p.at(IrTokenKind::RBracket) && !p.at_eof() {
                        if !p.expect(IrTokenKind::LParen, e) {
                            return false;
                        }
                        if !p.eat_literal(e) {
                            return false;
                        }
                        if !p.expect(IrTokenKind::Comma, e) {
                            return false;
                        }
                        if !self.parse_block_ref(p, e) {
                            return false;
                        }
                        if !p.expect(IrTokenKind::RParen, e) {
                            return false;
                        }
                        if !p.eat(IrTokenKind::Comma) {
                            break;
                        }
                    }
                    p.expect(IrTokenKind::RBracket, e);
                }
                self.parse_tail(p, false, false, e);
            }

            // ctrl.unreachable
            super::CtrlOp::Unreachable => {
                self.parse_tail(p, false, false, e);
            }

            // ctrl.trap [ { message = "..." } ]
            super::CtrlOp::Trap => {
                self.parse_tail(p, false, false, e);
            }

            // ctrl.assert %cond [, "msg"] [ { ... } ] — generic operand form.
            super::CtrlOp::Assert => {
                p.parse_generic_op(&name, e);
            }
        }

        true
    }
}
