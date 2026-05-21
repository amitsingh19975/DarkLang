use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{annotated_string::AnnotatedString, emitter::Emitter, span::Span};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect},
        state::{State, diag},
    },
};

use super::MemDialect;

impl IrCstParser for MemDialect {
    fn parse_op(
        &self,
        p: &mut crate::parser::state::Parser,
        name: &str,
        name_span: Span,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool {
        match name {
            // mem.alloc [ { size = N, align = A } ] : !ptr<!T>
            // mem.alloc.gc [ { size = N, align = A } ] : !ptr<!T>
            "mem.alloc" | "mem.alloc.gc" => {
                self.parse_tail(p, true, true, false, e);
            }

            // mem.free %ptr
            "mem.free" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // mem.gep %base, [idx, ...] [ { inbounds = true } ]
            //   : (!ptr<!T>, !idx_type, ...) -> !ptr<!U>
            "mem.gep" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }

                if !p.expect(IrTokenKind::LBracket, e) {
                    return false;
                }
                if p.eat(IrTokenKind::RBracket) {
                    p.mark_error();
                    e.error(
                        p.pos(),
                        AnnotatedString::builder()
                            .plain("expected at least one index in ")
                            .styled("`mem.gep`", diag::KW)
                            .plain(" index list")
                            .build(),
                    )
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Example: ")
                            .styled(
                                "`mem.gep %base, [%i] : (!ptr<!f32>, !i64) -> !ptr<!f32>`",
                                diag::EXAMPLE,
                            )
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                    return false;
                }
                loop {
                    if !p.expect_value_or_int_const(e) {
                        return false;
                    }
                    if !p.eat(IrTokenKind::Comma) {
                        break;
                    }
                    if p.at(IrTokenKind::RBracket) {
                        break; // trailing comma
                    }
                }
                if !p.expect(IrTokenKind::RBracket, e) {
                    return false;
                }

                self.parse_tail(p, true, true, false, e);
            }

            // mem.load %ptr : !T
            // mem.atomic.load %ptr : !T
            "mem.load" | "mem.atomic.load" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, false, e);
            }

            // mem.store %val, %ptr
            // mem.atomic.store %val, %ptr
            "mem.store" | "mem.atomic.store" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, false, e);
            }

            // mem.copy %dst, %src, %size
            // mem.move %dst, %src, %size
            "mem.copy" | "mem.move" => {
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
                self.parse_tail(p, false, false, false, e);
            }

            // mem.realloc %ptr, %size : (!ptr<!u8>, !i64) -> !ptr<!u8>
            // mem.realloc.safe %ptr, %size : (!ptr<!u8>, !i64) -> (!ptr<!u8>, !i1)
            "mem.realloc" | "mem.realloc.safe" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, false, e);
            }

            // mem.prefetch %ptr [ { locality = 3, rw = "read" } ]
            "mem.prefetch" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, false, e);
            }

            // mem.fence [ { ordering = "seq_cst" } ]
            "mem.fence" => {
                self.parse_tail(p, true, false, false, e);
            }

            // mem.atomic.cas %ptr, %expected, %desired
            //   [ { ordering = "seq_cst" } ] : !T -> (!T, !i1)
            "mem.atomic.cas" => {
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
                self.parse_tail(p, true, true, false, e);
            }

            // mem.atomic.rmw %ptr, %val
            //   [ { op = "add", ordering = "seq_cst" } ] : !T -> !T
            "mem.atomic.rmw" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, true, false, e);
            }

            _ => {
                p.emit_unknown_op(name, name_span, self.name(), self.valid_ops(), e);
                return false;
            }
        }

        true
    }
}
