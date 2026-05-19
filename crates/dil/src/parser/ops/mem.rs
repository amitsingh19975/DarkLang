use dark_lang_diagnostics::{annotated_string::AnnotatedString, span::Span};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrDialect, MatchRule},
        state::{State, diag},
    },
    register_dialect,
};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MemDialect;

impl IrDialect for MemDialect {
    fn name(&self) -> &'static str {
        "mem"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("mem.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "mem.alloc",
            "mem.alloc.gc",
            "mem.free",
            "mem.gep",
            "mem.load",
            "mem.store",
            "mem.copy",
            "mem.move",
            "mem.realloc",
            "mem.realloc.safe",
            "mem.prefetch",
            "mem.fence",
            "mem.atomic.load",
            "mem.atomic.store",
            "mem.atomic.cas",
            "mem.atomic.rmw",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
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
            //
            "mem.gep" => {
                // Base pointer
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }

                // [ idx, idx, ... ] — one or more indices, lexer-balanced
                if !p.expect(IrTokenKind::LBracket, e) {
                    return false;
                }
                if p.eat(IrTokenKind::RBracket) {
                    p.mark_error();
                    // Empty index list [] — emit error, GEP needs at least one index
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
                        break;
                    } // trailing comma
                }
                if !p.expect(IrTokenKind::RBracket, e) {
                    return false;
                }

                // [ { inbounds = true } ]  : ( !ptr<!T>, !i64, ... ) -> !ptr<!U>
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
                if p.eat(IrTokenKind::Colon) {
                    // ( !input_type , !input_type ) -> !result_type
                    if !p.expect(IrTokenKind::LParen, e) {
                        return false;
                    }
                    p.parse_native(State::Type, e); // !ptr<!u8>
                    if !p.expect(IrTokenKind::Comma, e) {
                        return false;
                    }
                    p.parse_native(State::Type, e); // !i64
                    if !p.expect(IrTokenKind::RParen, e) {
                        return false;
                    }
                    if !p.expect(IrTokenKind::Arrow, e) {
                        return false;
                    }
                    if name == "mem.realloc.safe" {
                        // -> (!ptr<!u8>, !i1)  — result ptr + success flag
                        if !p.expect(IrTokenKind::LParen, e) {
                            return false;
                        }
                        p.parse_native(State::Type, e); // !ptr<!u8>
                        if !p.expect(IrTokenKind::Comma, e) {
                            return false;
                        }
                        p.parse_native(State::Type, e); // !i1
                        if !p.expect(IrTokenKind::RParen, e) {
                            return false;
                        }
                    } else {
                        p.parse_native(State::Type, e); // -> !ptr<!u8>
                    }
                }
                p.close_op_body();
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

register_dialect!(MemDialect);
