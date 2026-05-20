use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter, span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrDialect, MatchRule, OpFlags},
        state::{Parser, State},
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

impl CtrlDialect {
    // == Phi entry: [ ^label: %value, ... ]
    fn parse_phi_entries(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.expect(IrTokenKind::LBracket, e) {
            return false;
        }

        if p.eat(IrTokenKind::RBracket) {
            return true;
        }

        loop {
            if !p.eat_block_label(e) {
                return false;
            }
            if !p.expect(IrTokenKind::Colon, e) {
                return false;
            }

            match p.peek() {
                IrTokenKind::Percentage => {
                    if !p.eat_value_id(e) {
                        return false;
                    }
                }
                IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::TrueBoolLiteral
                | IrTokenKind::FalseBoolLiteral
                | IrTokenKind::StringLiteral => {
                    p.eat_literal(e);
                }
                IrTokenKind::At => {
                    if !p.eat_global_ref(e) {
                        return false;
                    }
                }
                _ => {
                    let got = p.peek_text().to_string();
                    p.mark_error();
                    e.error(
                        p.pos(),
                        AnnotatedString::builder()
                            .plain("expected a value in phi entry but found ")
                            .styled(
                                format!("`{got}`"),
                                Style::new().with_fg(Some(Color::Red)).with_bold(true),
                            )
                            .build(),
                    )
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
                    return false;
                }
            }

            if !p.eat(IrTokenKind::Comma) {
                break;
            }
            if p.at(IrTokenKind::RBracket) {
                break;
            } // trailing comma
        }

        p.expect(IrTokenKind::RBracket, e)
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
            "ctrl.phi",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            // All terminators end a block
            "ctrl.br" | "ctrl.cond_br" | "ctrl.switch" | "ctrl.return" => OpFlags::IS_TERMINATOR,

            "ctrl.unreachable" | "ctrl.trap" => OpFlags::IS_TERMINATOR | OpFlags::NORETURN,

            "ctrl.phi" => OpFlags::PURE | OpFlags::PHI,

            _ => OpFlags::empty(),
        }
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

            // %result = ctrl.phi [ ^bb1: %val1, ^bb2: %val2, ... ] : !T
            "ctrl.phi" => {
                if !self.parse_phi_entries(p, e) {
                    return false;
                }
                // : !T  — the type of the selected value
                if !p.expect(IrTokenKind::Colon, e) {
                    return false;
                }

                p.parse_native(State::Type, e);
                p.close_op_body();
            }

            _ => {
                p.emit_unknown_op(name, name_span, self.name(), self.valid_ops(), e);
                return false;
            }
        }

        true
    }
}

register_dialect!(CtrlDialect);
