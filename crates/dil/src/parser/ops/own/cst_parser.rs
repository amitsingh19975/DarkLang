use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter, span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect},
        state::Parser,
    },
};

use super::OwnDialect;

impl IrCstParser for OwnDialect {
    fn parse_op(
        &self,
        p: &mut Parser,
        name: &str,
        name_span: Span,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool {
        match name {
            // %buf = own.alloca %n : !T [ { align = N } ] -> !ptr<!T>
            // %buf = own.alloca 64 : !T [ { align = N } ] -> !ptr<!T>
            "own.alloca" => {
                match p.peek() {
                    IrTokenKind::Percentage => {
                        if !p.eat_value_id(e) {
                            return false;
                        }
                    }
                    IrTokenKind::IntLiteral => {
                        p.eat_literal(e);
                    }
                    _ => {
                        let got = p.peek_text().to_string();
                        p.mark_error();
                        e.error(
                            p.pos(),
                            AnnotatedString::builder()
                                .plain("expected a stack allocation size but found ")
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
                                .plain("Size must be a runtime SSA value ")
                                .styled(
                                    "`%n`",
                                    Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                                )
                                .plain(" or a compile-time integer constant ")
                                .styled(
                                    "`64`",
                                    Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                                )
                                .plain(". Example: ")
                                .styled(
                                    "`%buf = own.alloca %n : !u8`",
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
                self.parse_tail(p, true, true, true, e);
            }

            // own.move %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            "own.move" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.copy %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            "own.copy" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.borrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            "own.borrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.borrow.mut %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            "own.borrow.mut" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.reborrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            "own.reborrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.end.borrow %borrow
            "own.end.borrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.drop %value
            "own.drop" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.consume %value
            "own.consume" => {
                if !p.eat_value_id(e) {
                    return false;
                }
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
