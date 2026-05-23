// Coroutine dialect — supports both stackless and stackful coroutines.
//
// All ops carry an implicit !meta { coro.kind = "stackless" | "stackful" }
// attribute that drives lowering. The parser accepts both forms; the
// semantic pass verifies consistency within a coroutine.
//
// Stackless: state saved in a frame struct, suspend = store + ret,
//            resume = load + switch dispatch. Frontend splits the function.
//
// Stackful:  state lives on a dedicated stack, suspend = context switch,
//            resume = context switch. No function splitting needed.
//            coro.transfer is stackful-only — direct coroutine-to-coroutine.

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

use super::CoroDialect;

impl IrCstParser for CoroDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl CoroDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = super::CoroOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // Stackless:
            //   %handle = coro.begin : !ptr<!@MyFrame>
            //     [ { coro.id = @unique_id } ]
            //     [ !meta { coro.kind = "stackless" } ]
            //
            // Stackful:
            //   %handle = coro.begin @entry_fn
            //     [ { stack_size = 65536, stack_allocator = "pool" } ]
            //     [ !meta { coro.kind = "stackful" } ]
            //     : !ptr<!@MyFrame>
            super::CoroOp::Begin => {
                // Optional entry function for stackful: @entry_fn
                if p.at(IrTokenKind::At) {
                    if !p.eat_global_ref(e) {
                        return false;
                    }
                }

                // Optional operands passed to entry function
                if p.at(IrTokenKind::LParen) {
                    p.eat_value_operand_list(e);
                }

                self.parse_tail(p, true, false, e);
            }

            // Stackless:
            //   coro.suspend %handle [ { final = true } ]
            //     !meta { coro.kind = "stackless" }
            //
            //   Saves live variables to the frame, stores the next resume point,
            //   and returns to the resumer. The { final = true } form marks this
            //   as the last suspend — coro.done returns true after it.
            //
            // Stackful:
            //   coro.suspend %handle
            //     !meta { coro.kind = "stackful" }
            super::CoroOp::Suspend => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // coro.resume %handle
            //   !meta { coro.kind = "stackless" | "stackful" }
            super::CoroOp::Resume => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // coro.transfer %from, %to
            //   !meta { coro.kind = "stackful" }
            //
            // Passing %from = coro.current is the common case:
            //   %self = coro.current : !ptr<!@Frame>
            //   coro.transfer %self, %next_task
            super::CoroOp::Transfer => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }

                if !p.eat_value_id(e) {
                    return false;
                }

                // Optional value to pass to the target on resume
                if p.eat(IrTokenKind::Comma) {
                    if !p.eat_value_id(e) {
                        return false;
                    }
                }

                self.parse_tail(p, false, false, e);
            }

            // coro.end %handle [ { unwind = true } ]
            //   !meta { coro.kind = "stackless" | "stackful" }
            super::CoroOp::End => {
                if !p.eat_value_id(e) {
                    return false;
                }
                // { unwind = true }
                self.parse_tail(p, false, false, e);
            }

            // %done = coro.done %handle : !bool
            //   !meta { coro.kind = "stackless" | "stackful" }
            super::CoroOp::Done => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // %ptr = coro.promise %handle : !ptr<!@Frame> -> !ptr<!T>
            super::CoroOp::Promise => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // %self = coro.current : !ptr<!@Frame>
            super::CoroOp::Current => {
                self.parse_tail(p, true, false, e);
            }

            // coro.destroy %handle
            //   !meta { coro.kind = "stackless" | "stackful" }
            super::CoroOp::Destroy => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // %stack = coro.stack.alloc { size = 65536, allocator = "mmap" }
            //   : !ptr<!u8>
            super::CoroOp::StackAlloc => {
                // { size = N, allocator = "mmap" | "pool" | "custom" }
                self.parse_tail(p, true, false, e);
            }

            // coro.stack.free %stack { allocator = "mmap" }
            super::CoroOp::StackFree => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, e);
            }

            // coro.yield %handle, %value
            //   [ { final = false } ]
            //   [ !meta { coro.kind = "stackless" | "stackful" } ]
            super::CoroOp::Yield => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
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
                        if !p.eat_literal(e) {
                            return false;
                        }
                    }
                    _ => {
                        let got = p.peek_text().to_string();
                        e.error(
                            p.pos(),
                            AnnotatedString::builder()
                                .plain("expected a yield value but found ")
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
                                .plain("coro.yield takes a coroutine handle and a value: ")
                                .styled(
                                    "`coro.yield %handle, %val`",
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

                self.parse_tail(p, false, false, e);
            }

            // %val = coro.await %handle : !T
            //   [ !meta { coro.kind = "stackless" | "stackful" } ]
            super::CoroOp::Await => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

        }
        true
    }
}

