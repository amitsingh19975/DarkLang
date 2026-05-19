use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{emitter::Emitter, span::Span};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrDialect, MatchRule, OpFlags},
        state::Parser,
    },
    register_dialect,
};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CtrlDialect;

impl CtrlDialect {
    fn parse_block_ref(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.eat_block_label(e) {
            return false;
        }
        if p.eat(IrTokenKind::LParen) {
            // %arg , %arg , ...
            while !p.at(IrTokenKind::RParen) && !p.at_eof() {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.eat(IrTokenKind::Comma) {
                    break;
                }
            }
            if !p.expect(IrTokenKind::RParen, e) {
                return false;
            }
        }
        true
    }
}

impl IrDialect for CtrlDialect {
    fn name(&self) -> &'static str {
        "ctrl"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ctrl.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "ctrl.ret",
            "ctrl.br",
            "ctrl.cond_br",
            "ctrl.switch",
            "ctrl.unreachable",
            "ctrl.trap",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::IS_TERMINATOR
    }

    fn parse_op(
        &self,
        p: &mut crate::parser::state::Parser,
        name: &str,
        name_span: Span,
        e: &dark_lang_diagnostics::emitter::Emitter<
            '_,
            dark_lang_common::lexer::token_buffer::TokenIndex,
        >,
    ) -> bool {
        match name {
            // ctrl.ret [ %val [ : !type ] ]
            "ctrl.ret" => {
                if p.at(IrTokenKind::Percentage) {
                    if !p.eat_value_id(e) {
                        return false;
                    }
                }
                self.parse_tail(p, false, false, false, e);
            }

            // ctrl.br ^label [ ( %arg, ... ) ]
            "ctrl.br" => {
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                self.parse_tail(p, false, false, false, e);
            }

            // ctrl.cond_br %cond, ^true_label [ ( args ) ], ^false_label [ ( args ) ]
            "ctrl.cond_br" => {
                if !p.eat_value_id(e) {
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
                self.parse_tail(p, false, false, false, e);
            }

            // ctrl.switch %val, ^default, [ (cst, ^label), ... ]
            "ctrl.switch" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                // Default label
                if !self.parse_block_ref(p, e) {
                    return false;
                }
                // Optional case list: [ (val, ^label), ... ]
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
                self.parse_tail(p, false, false, false, e);
            }

            // ctrl.unreachable
            "ctrl.unreachable" => {
                self.parse_tail(p, false, false, false, e);
            }

            // ctrl.trap [ { message = "..." } ]
            "ctrl.trap" => {
                self.parse_tail(p, true, false, false, e);
            }

            _ => {
                p.emit_unknown_op(name, name_span, "ctrl", self.valid_ops(), e);
                return false;
            }
        }

        true
    }
}

register_dialect!(CtrlDialect);
