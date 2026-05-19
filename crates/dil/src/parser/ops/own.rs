use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter, span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrDialect, MatchRule},
        state::Parser,
    },
    register_dialect,
};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OpOwnParser;

impl IrDialect for OpOwnParser {
    fn name(&self) -> &'static str {
        "own"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("own.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "own.alloca",
            "own.move",
            "own.copy",
            "own.borrow",
            "own.borrow.mut",
            "own.reborrow",
            "own.end.borrow",
            "own.drop",
            "own.consume",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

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
            //
            // Size operand: runtime SSA value (%n) or compile-time integer constant (64).
            // Type annotation specifies the element type.
            // Attr dict carries allocation hints (align, zero_init).
            // Result type is always a pointer to the element type.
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
                // : !T  [ { align = N, zero_init = true } ]  -> !ptr<!T>
                self.parse_tail(p, true, true, true, e);
            }

            // own.move %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            //
            // Transfers ownership from %src to the result.
            // Source is invalidated after this op — own.pair_check enforces this.
            "own.move" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.copy %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            //
            // Duplicates ownership. Both source and result are valid after.
            // Type must implement the copy lifecycle.
            "own.copy" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.borrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            //
            // Immutable borrow — source remains owned, result is a shared reference.
            // Lifetime of result is bounded by the owning scope.
            "own.borrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.borrow.mut %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            //
            // Mutable borrow — exclusive access, source cannot be used until borrow ends.
            "own.borrow.mut" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.reborrow %src [ : !ptr<!T> ] [ -> !ptr<!T> ]
            //
            // Re-borrow an existing borrow. Useful for passing a borrow into a nested scope.
            "own.reborrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, false, true, true, e);
            }

            // own.end.borrow %borrow
            //
            // Explicitly ends a borrow lifetime. Usually inserted automatically
            // by own.pair_check — only needed when the borrow must end before
            // the enclosing scope exits.
            "own.end.borrow" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.drop %value
            //
            // Destroys a value by calling its lifecycle.destruct function.
            // Inserted automatically by own.pair_check at scope exit.
            "own.drop" => {
                if !p.eat_value_id(e) {
                    return false;
                }
                p.close_op_body();
            }

            // own.consume %value
            //
            // Moves a value out of scope without calling the destructor.
            // Used when ownership is explicitly transferred to an external system
            // (FFI, arena, custom allocator). Marks %value as consumed.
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

register_dialect!(OpOwnParser);
