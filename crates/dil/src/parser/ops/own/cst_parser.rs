use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect, ParseContext},
        state::Parser,
    },
};

use super::OwnDialect;

impl IrCstParser for OwnDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl OwnDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = super::OwnOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // %buf = own.alloca %n : !T [ { align = N } ] -> !ptr<!T>
            // %buf = own.alloca 64 : !T [ { align = N } ] -> !ptr<!T>
            super::OwnOp::Alloca => {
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
                self.parse_tail(p, true, true, e);
            }

            // own.move %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            super::OwnOp::Move => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, e);
            }

            // own.copy %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            super::OwnOp::Copy => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, e);
            }

            // own.borrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            super::OwnOp::Borrow => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, e);
            }

            // own.borrow.mut %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            super::OwnOp::BorrowMut => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, e);
            }

            // own.reborrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            super::OwnOp::Reborrow => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, e);
            }

            // own.end.borrow %borrow
            super::OwnOp::EndBorrow => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.drop %value
            super::OwnOp::Drop => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.consume %value
            super::OwnOp::Consume => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

        }

        true
    }
}
