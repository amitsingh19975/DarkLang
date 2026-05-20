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
pub(crate) struct CoroDialect;

impl IrDialect for CoroDialect {
    fn name(&self) -> &'static str {
        "coro"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("coro.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            // == Lifecycle
            "coro.begin", // allocate coroutine frame (+ stack if stackful)
            "coro.end",   // mark coroutine as done, perform final suspend
            // == Suspension
            "coro.suspend",  // suspend and return to resumer
            "coro.resume",   // resume a suspended coroutine
            "coro.transfer", // stackful only: direct coroutine-to-coroutine switch
            // == Inspection
            "coro.done",    // check if coroutine has finished
            "coro.promise", // get pointer to the yield-value slot in the frame
            "coro.current", // get handle to the currently running coroutine
            // == Cleanup
            "coro.destroy", // free frame (+ stack if stackful)
            // == Stackful stack management ─────────────────────────────────────
            "coro.stack.alloc", // allocate a native stack
            "coro.stack.free",  // release a native stack
            // == Yield value
            "coro.yield", // store a value into the promise slot then suspend
            "coro.await", // resume a coroutine and read its yielded value
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name) || name.starts_with("coro.")
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            // suspend / end / transfer terminate the current execution context
            "coro.suspend" | "coro.end" | "coro.transfer" => OpFlags::IS_TERMINATOR,

            // pure reads / handle ops
            "coro.done" | "coro.promise" | "coro.current" => OpFlags::PURE,

            _ => OpFlags::empty(),
        }
    }

    fn parse_op(
        &self,
        p: &mut Parser,
        name: &str,
        name_span: Span,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool {
        match name {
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
            "coro.begin" => {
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

                self.parse_tail(p, true, true, false, e);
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
            "coro.suspend" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, false, e);
            }

            // coro.resume %handle
            //   !meta { coro.kind = "stackless" | "stackful" }
            "coro.resume" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, false, e);
            }

            // coro.transfer %from, %to
            //   !meta { coro.kind = "stackful" }
            //
            // Passing %from = coro.current is the common case:
            //   %self = coro.current : !ptr<!@Frame>
            //   coro.transfer %self, %next_task
            "coro.transfer" => {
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

                self.parse_tail(p, false, false, false, e);
            }

            // coro.end %handle [ { unwind = true } ]
            //   !meta { coro.kind = "stackless" | "stackful" }
            "coro.end" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                // { unwind = true }
                self.parse_tail(p, true, false, false, e);
            }

            // %done = coro.done %handle : !bool
            //   !meta { coro.kind = "stackless" | "stackful" }
            "coro.done" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, false, e);
            }

            // %ptr = coro.promise %handle : !ptr<!@Frame> -> !ptr<!T>
            "coro.promise" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, false, e);
            }

            // %self = coro.current : !ptr<!@Frame>
            "coro.current" => {
                self.parse_tail(p, false, true, false, e);
            }

            // coro.destroy %handle
            //   !meta { coro.kind = "stackless" | "stackful" }
            "coro.destroy" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, false, false, e);
            }

            // %stack = coro.stack.alloc { size = 65536, allocator = "mmap" }
            //   : !ptr<!u8>
            "coro.stack.alloc" => {
                // { size = N, allocator = "mmap" | "pool" | "custom" }
                self.parse_tail(p, true, true, false, e);
            }

            // coro.stack.free %stack { allocator = "mmap" }
            "coro.stack.free" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, false, e);
            }

            // coro.yield %handle, %value
            //   [ { final = false } ]
            //   [ !meta { coro.kind = "stackless" | "stackful" } ]
            "coro.yield" => {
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

                self.parse_tail(p, true, false, false, e);
            }

            // %val = coro.await %handle : !T
            //   [ !meta { coro.kind = "stackless" | "stackful" } ]
            "coro.await" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, false, e);
            }

            _ => {
                p.emit_unknown_op(name, name_span, self.name(), self.valid_ops(), e);
                return false;
            }
        }
        true
    }
}

register_dialect!(CoroDialect);
