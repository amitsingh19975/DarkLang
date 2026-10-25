use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString, emitter::Emitter, errors::diganostic_error::ExpectedToken,
};

use crate::{
    lexer::tokens::IrTokenKind,
    old_parser::{
        op::{IrCstParser, IrDialect, ParseContext},
        state::{Parser, diag},
    },
};

use super::MemDialect;

impl IrCstParser for MemDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::Op => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl MemDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = super::MemOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // mem.alloc [ { size = N, align = A } ] : !ptr<!T>
            // mem.alloc.gc [ { size = N, align = A } ] : !ptr<!T>
            super::MemOp::Alloc | super::MemOp::AllocGc => {
                self.parse_tail(p, true, false, e);
            }

            // mem.free %ptr
            super::MemOp::Free => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // mem.gep %base, [idx, ...] [ { inbounds = true } ]
            //   : (!ptr<!T>, !idx_type, ...) -> !ptr<!U>
            super::MemOp::Gep => {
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
                        ExpectedToken::message("at least one index in `mem.gep` index list", "`]`"),
                    )
                    .code(ExpectedToken::CODE)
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

                self.parse_tail(p, true, false, e);
            }

            // mem.load %ptr : !T
            // mem.atomic.load %ptr : !T
            super::MemOp::Load | super::MemOp::AtomicLoad => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // mem.store %val, %ptr
            // mem.atomic.store %val, %ptr
            super::MemOp::Store | super::MemOp::AtomicStore => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // mem.copy %dst, %src, %size
            // mem.move %dst, %src, %size
            super::MemOp::Copy | super::MemOp::Move => {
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
                self.parse_tail(p, false, false, e);
            }

            // mem.realloc %ptr, %size : (!ptr<!u8>, !i64) -> !ptr<!u8>
            // mem.realloc.safe %ptr, %size : (!ptr<!u8>, !i64) -> (!ptr<!u8>, !i1)
            super::MemOp::Realloc | super::MemOp::ReallocSafe => {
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

            // mem.prefetch %ptr [ { locality = 3, rw = "read" } ]
            super::MemOp::Prefetch => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // mem.fence [ { ordering = "seq_cst" } ]
            super::MemOp::Fence => {
                self.parse_tail(p, false, false, e);
            }

            // mem.atomic.cas %ptr, %expected, %desired
            //   [ { ordering = "seq_cst" } ] : !T -> (!T, !i1)
            super::MemOp::AtomicCas => {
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

            // mem.atomic.rmw %ptr, %val
            //   [ { op = "add", ordering = "seq_cst" } ] : !T -> !T
            super::MemOp::AtomicRmw => {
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
}
