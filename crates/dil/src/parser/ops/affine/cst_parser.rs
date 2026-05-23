use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    Color, Style, annotated_string::AnnotatedString, emitter::Emitter, span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect, ParseContext},
        state::{Parser, State},
    },
};

use super::AffineDialect;

impl AffineDialect {
    //
    // Consumes a balanced parenthesised affine expression.
    // Full affine map validation belongs in the semantic pass — the parser
    // only records the token span.
    //
    // Forms:
    //   (0)
    //   (%n)
    //   (%offset + %stride * 4)
    //   (affine.map<(d0) -> (d0 * 4)>(%n))   — nested inline map

    fn parse_affine_map(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        match p.peek() {
            // Form: (d0 + s0 * 4, d1)
            IrTokenKind::LParen => {
                p.advance(); // (

                // Empty: ()
                if p.eat(IrTokenKind::RParen) {
                    return true;
                }

                loop {
                    if !self.parse_affine_expr(p, e) {
                        return false;
                    }
                    if !p.eat(IrTokenKind::Comma) {
                        break;
                    }
                    if p.at(IrTokenKind::RParen) {
                        break;
                    } // trailing comma
                }

                p.expect(IrTokenKind::RParen, e)
            }
            // Form: affine.map<(dims)[syms] -> (exprs)>(operands)
            IrTokenKind::Identifier if p.peek_text() == "affine.map" => {
                p.eat_name(e);

                if !p.expect(IrTokenKind::LAngle, e) {
                    return false;
                }

                // (d0, d1, ...)
                if p.at(IrTokenKind::LParen) {
                    if !self.parse_dim_ids(p, e) {
                        return false;
                    }
                }

                // [s0, s1, ...] => optional
                if p.at(IrTokenKind::LBracket) {
                    if !self.parse_symbol_ids(p, e) {
                        return false;
                    }
                }

                // ->
                if !p.expect(IrTokenKind::Arrow, e) {
                    return false;
                }

                // (result_expr, ...)
                if !p.at(IrTokenKind::LParen) {
                    p.mark_error();
                    let got = p.peek_text().to_string();
                    e.error(
                        p.pos(),
                        AnnotatedString::builder()
                            .plain("expected result expression list ")
                            .styled(
                                "`(...)`",
                                Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                            )
                            .plain(" after `->` but found ")
                            .styled(
                                format!("`{got}`"),
                                Style::new().with_fg(Some(Color::Red)).with_bold(true),
                            )
                            .build(),
                    )
                    .emit()
                    .ok();
                    return false;
                }

                if !self.parse_affine_map(p, e) {
                    return false;
                }

                if !p.expect(IrTokenKind::RAngle, e) {
                    return false;
                }

                // Optional (operands) at use site => affine.map<...>(%n, %m)
                if p.at(IrTokenKind::LParen) {
                    p.advance(); // (
                    if !p.at(IrTokenKind::RParen) {
                        // Operands are SSA values or integer constants
                        loop {
                            if !p.expect_value_or_int_const(e) {
                                return false;
                            }
                            if !p.eat(IrTokenKind::Comma) {
                                break;
                            }
                            if p.at(IrTokenKind::RParen) {
                                break;
                            }
                        }
                    }
                    if !p.expect(IrTokenKind::RParen, e) {
                        return false;
                    }
                }
                true
            }

            // Form: @AliasName(operands)
            //   alias MyMap = affine.map<(d0) -> (d0 * 4)>
            //   affine.for %i = @MyMap(%n) to @MyMap(%m) step 1
            IrTokenKind::At => {
                // @AliasName or @"string.name"
                if !p.eat_global_ref(e) {
                    return false;
                }

                // Optional operands
                if p.at(IrTokenKind::LParen) {
                    p.advance(); // (
                    if !p.at(IrTokenKind::RParen) {
                        loop {
                            if !p.expect_value_or_int_const(e) {
                                return false;
                            }
                            if !p.eat(IrTokenKind::Comma) {
                                break;
                            }
                            if p.at(IrTokenKind::RParen) {
                                break;
                            }
                        }
                    }
                    if !p.expect(IrTokenKind::RParen, e) {
                        return false;
                    }
                }

                true
            }

            _ => {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    AnnotatedString::builder()
                        .plain("expected an affine map but found ")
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
                        .plain("Affine maps have three forms:\n")
                        .styled("  bare expression  ", Style::new().with_dimmed(true))
                        .styled(
                            "`(d0 + s0 * 4)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  inline map       ", Style::new().with_dimmed(true))
                        .styled(
                            "`affine.map<(d0)[s0] -> (d0 * s0)>(%n, %stride)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  alias reference  ", Style::new().with_dimmed(true))
                        .styled(
                            "`@MyMap(%n)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
                false
            }
        }
    }

    // == Dimension id list: (d0, d1, ...)
    fn parse_dim_ids(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        p.advance(); // (
        if p.eat(IrTokenKind::RParen) {
            return true;
        } // empty ()

        loop {
            if !p.at(IrTokenKind::Identifier) {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    AnnotatedString::builder()
                        .plain("expected a dimension identifier but found ")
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
                        .plain("Dimension ids are identifiers: ")
                        .styled(
                            "`d0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`d1`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ...")
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
                return false;
            }
            p.eat_name(e); // dim identifier
            if !p.eat(IrTokenKind::Comma) {
                break;
            }
            if p.at(IrTokenKind::RParen) {
                break;
            } // trailing comma
        }

        p.expect(IrTokenKind::RParen, e)
    }

    // == Symbol id list: [s0, s1, ...]
    fn parse_symbol_ids(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        p.advance(); // [
        if p.eat(IrTokenKind::RBracket) {
            return true;
        } // empty []
        loop {
            if !p.at(IrTokenKind::Identifier) {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    AnnotatedString::builder()
                        .plain("expected a symbol identifier but found ")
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
                        .plain("Symbol ids are identifiers: ")
                        .styled(
                            "`s0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`s1`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ...")
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
                return false;
            }
            p.eat_name(e); // symbol identifier
            if !p.eat(IrTokenKind::Comma) {
                break;
            }
            if p.at(IrTokenKind::RBracket) {
                break;
            } // trailing comma
        }
        p.expect(IrTokenKind::RBracket, e)
    }

    // A loop bound is one of:
    //   integer constant     0   128
    //   SSA value            %n  %start
    //   affine map           (%offset + %stride * 4)
    //   inline affine.map    affine.map<(d0) -> (d0 * 4)>(%n)
    //   aliased map          @MyMap(%n)
    fn parse_loop_bound(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        match p.peek() {
            // Simple scalar — no affine map syntax
            IrTokenKind::IntLiteral => {
                p.eat_literal(e);
                true
            }
            IrTokenKind::Percentage => p.expect_value_or_int_const(e),

            // All three affine map forms dispatched through parse_affine.map
            IrTokenKind::LParen | IrTokenKind::At | IrTokenKind::Identifier
                if p.peek_text() == "affine.map" =>
            {
                self.parse_affine_map(p, e)
            }

            _ => {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    AnnotatedString::builder()
                        .plain("expected a loop bound but found ")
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
                        .plain("Loop bounds can be:\n")
                        .styled("  integer constant  ", Style::new().with_dimmed(true))
                        .styled(
                            "`0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`128`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  SSA value         ", Style::new().with_dimmed(true))
                        .styled(
                            "`%n`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`%start`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  affine map        ", Style::new().with_dimmed(true))
                        .styled(
                            "`(d0 + s0 * 4)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  inline affine.map ", Style::new().with_dimmed(true))
                        .styled(
                            "`affine.map<(d0)[s0] -> (d0 * s0)>(%n, %stride)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  alias reference   ", Style::new().with_dimmed(true))
                        .styled(
                            "`@MyMap(%n)`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
                false
            }
        }
    }

    // Single affine expression
    // affine_expr ::= primary (op primary)*
    // op          ::= '+' | '-' | '*' | 'floordiv' | 'ceildiv' | 'mod'
    fn parse_affine_expr(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !self.parse_affine_primary(p, e) {
            return false;
        }
        loop {
            match p.peek() {
                IrTokenKind::Plus | IrTokenKind::Minus | IrTokenKind::Star => {
                    p.advance();
                    if !self.parse_affine_primary(p, e) {
                        return false;
                    }
                }
                IrTokenKind::Identifier
                    if matches!(p.peek_text().as_ref(), "floordiv" | "ceildiv" | "mod") =>
                {
                    p.advance(); // keyword operator
                    if !self.parse_affine_primary(p, e) {
                        return false;
                    }
                }
                _ => break,
            }
        }
        true
    }

    fn parse_affine_primary(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        match p.peek() {
            IrTokenKind::IntLiteral => {
                p.eat_literal(e);
                true
            }
            IrTokenKind::Minus => {
                p.advance(); // unary -
                self.parse_affine_primary(p, e)
            }
            IrTokenKind::Identifier => p.eat_name(e),
            IrTokenKind::Percentage => p.eat_value_id(e),
            IrTokenKind::LParen => {
                p.advance(); // (
                if !self.parse_affine_expr(p, e) {
                    return false;
                }
                p.expect(IrTokenKind::RParen, e)
            }
            _ => {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    AnnotatedString::builder()
                        .plain("invalid token ")
                        .styled(
                            format!("`{got}`"),
                            Style::new().with_fg(Some(Color::Red)).with_bold(true),
                        )
                        .plain(" inside affine expression")
                        .build(),
                )
                .begin_annotation()
                .help(
                    None,
                    AnnotatedString::builder()
                        .plain("Affine expressions may contain:\n")
                        .styled("  dimension vars  ", Style::new().with_dimmed(true))
                        .styled(
                            "`d0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`d1`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  symbol vars     ", Style::new().with_dimmed(true))
                        .styled(
                            "`s0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`s1`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  SSA values      ", Style::new().with_dimmed(true))
                        .styled(
                            "`%n`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`%stride`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  integer literals ", Style::new().with_dimmed(true))
                        .styled(
                            "`0`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain(", ")
                        .styled(
                            "`128`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .plain("\n")
                        .styled("  operators       ", Style::new().with_dimmed(true))
                        .styled(
                            "`+ - * floordiv ceildiv mod`",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
                false
            }
        }
    }

    // == Optional memref index: [affine.map]
    fn parse_memref_index(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.at(IrTokenKind::LBracket) {
            return true;
        }

        p.advance(); // [

        if p.eat(IrTokenKind::RBracket) {
            return true;
        }

        loop {
            if !self.parse_affine_expr(p, e) {
                return false;
            }
            if !p.eat(IrTokenKind::Comma) {
                break;
            }
            if p.at(IrTokenKind::RBracket) {
                break;
            }
        }

        p.expect(IrTokenKind::RBracket, e)
    }

    // == Optional iter_args(%acc = %init, ...)
    fn parse_iter_args(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.at_keyword("iter_args") {
            return true;
        }

        p.advance(); // iter_args

        if !p.expect(IrTokenKind::LParen, e) {
            return false;
        }

        if p.eat(IrTokenKind::RParen) {
            return true;
        }

        loop {
            // %acc = %init
            if !p.eat_value_id(e) {
                return false;
            }

            if !p.expect(IrTokenKind::Eq, e) {
                return false;
            }

            if !p.expect_value_or_numerical_const(e) {
                return false;
            }

            if !p.eat(IrTokenKind::Comma) {
                break;
            }

            if p.at(IrTokenKind::RParen) {
                break;
            }
        }

        p.expect(IrTokenKind::RParen, e)
    }

    // Optional -> !T  or  -> (!T, !T)
    fn parse_return_types(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) {
        if !p.eat(IrTokenKind::Arrow) {
            return;
        }
        p.parse_native(State::GenericOpTypeSig, e);
    }

    // == Optional label %outer
    fn parse_label(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        if !p.at_keyword("label") {
            return true;
        }

        p.advance();

        if !p.eat_value_id(e) {
            return false;
        }

        true
    }
}

impl IrCstParser for AffineDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp => {
                let name = p.op_name().to_owned();
                let name_span = p.op_span();
                self.parse_block_op(p, &name, name_span, e)
            }
            ParseContext::AttrAlias => {
                match p.op_name() {
                    // affine.map<(dims)[syms] -> (exprs)>
                    "affine.map" => {
                        self.parse_alias_rhs_inner(p, e);
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

impl AffineDialect {
    fn parse_alias_rhs_inner(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) {
        if !p.expect(IrTokenKind::LAngle, e) {
            p.recover_to_module_boundary();
            return;
        }

        // (dim_ids)
        if p.at(IrTokenKind::LParen) {
            if !self.parse_affine_map(p, e) {
                p.recover_to_module_boundary();
                return;
            }
        }
        // optional [sym_ids]
        if p.at(IrTokenKind::LBracket) {
            if !self.parse_symbol_ids(p, e) {
                p.recover_to_module_boundary();
                return;
            }
        }
        // ->
        if !p.expect(IrTokenKind::Arrow, e) {
            p.recover_to_module_boundary();
            return;
        }
        // (result_exprs)
        if p.at(IrTokenKind::LParen) {
            if !self.parse_affine_map(p, e) {
                p.recover_to_module_boundary();
                return;
            }
        }
        // >
        p.expect(IrTokenKind::RAngle, e);
    }

    fn parse_block_op(
        &self,
        p: &mut Parser,
        name: &str,
        name_span: Span,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool {
        let Some(op) = super::AffineOp::parse(name) else {
            p.emit_unknown_op(name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // affine.for %i = lower_bound to upper_bound step N
            //   [ iter_args(%acc = %init) ]
            //   [ -> ret_types ]
            //   { region }
            // lower / upper / step:
            //   0 | 128          integer constant
            //   %n               SSA value
            //   (d0 + s0 * 4)   affine map
            //   affine.map<...>  inline map
            //   @Alias(%n)       aliased map
            super::AffineOp::For => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Eq, e) {
                    return false;
                }
                if !self.parse_loop_bound(p, e) {
                    return false;
                }
                if !p.expect_keyword("to", e) {
                    return false;
                }
                if !self.parse_loop_bound(p, e) {
                    return false;
                }
                if !p.expect_keyword("step", e) {
                    return false;
                }
                if !self.parse_loop_bound(p, e) {
                    return false;
                }
                if !self.parse_iter_args(p, e) {
                    return false;
                }
                if !self.parse_label(p, e) {
                    return false;
                }

                self.parse_return_types(p, e);

                p.parse_native(State::Region, e);
                p.close_op_body();
            }

            // affine.if (constraint_set)(%operands)
            //   { then_region }
            //   [ else { else_region } ]
            //   [ -> ret_types ]
            super::AffineOp::If => {
                if !self.parse_affine_map(p, e) {
                    return false;
                }

                p.eat_value_operand_list(e);

                p.parse_native(State::Region, e);

                if p.at_keyword("else") {
                    p.advance();
                    p.parse_native(State::Region, e);
                }
                self.parse_return_types(p, e);
                p.close_op_body();
            }

            // affine.parallel (%i, %j) = lower to upper
            //   [ step step_map
            //   [ iter_args(...) ]
            //   [ -> ret_types ]
            //   { region }
            super::AffineOp::Parallel => {
                // Induction variable list: (%i, %j) — lexer verified ( ) balanced
                if !self.parse_affine_map(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Eq, e) {
                    return false;
                }
                if !self.parse_loop_bound(p, e) {
                    return false;
                }
                if !p.expect_keyword("to", e) {
                    return false;
                }
                if !self.parse_loop_bound(p, e) {
                    return false;
                }
                if p.at_keyword("step") {
                    p.advance();
                    if !self.parse_loop_bound(p, e) {
                        return false;
                    }
                }
                if !self.parse_iter_args(p, e) {
                    return false;
                }

                self.parse_return_types(p, e);

                p.parse_native(State::Region, e);
                p.close_op_body();
            }

            // affine.yield [ %val, ... [ : !T, ... ] ]
            super::AffineOp::Yield => {
                p.eat_value_operand_list(e);

                if p.eat(IrTokenKind::Colon) {
                    loop {
                        p.parse_native(State::GenericOpTypeSig, e);
                        if !p.eat(IrTokenKind::Comma) {
                            break;
                        }
                    }
                }

                p.close_op_body();
            }

            // affine.store %val, %memref [ [index_expr, ...] ] : !memref<...>
            super::AffineOp::Store => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.load %memref [ [index_expr, ...] ] : !memref<...>
            super::AffineOp::Load => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.apply affine.map(%operands) : !index
            super::AffineOp::Apply => {
                if !self.parse_loop_bound(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.min affine.map(%operands) : !index
            // affine.max affine.map(%operands) : !index
            super::AffineOp::Min | super::AffineOp::Max => {
                if !self.parse_loop_bound(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.prefetch %memref [ [index_expr, ...] ],
            //   isWrite, localityHint, isDataCache : !memref<...>
            //
            // isWrite:      0 = read,  1 = write
            // localityHint: 0..3  (0 = no locality, 3 = highest)
            // isDataCache:  0 = instruction cache,  1 = data cache
            super::AffineOp::Prefetch => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }
                for _ in 0..3 {
                    if !p.expect(IrTokenKind::Comma, e) {
                        return false;
                    }
                    if !p.expect_scalar_value(e) {
                        return false;
                    }
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.dma_start %src[[src_map]], %dst[[dst_map]], %num_elements,
            //   %tag[[tag_map]] : !memref<...>, !memref<...>, !memref<...>
            super::AffineOp::DmaStart => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.expect_value_or_int_const(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.dma_wait %tag[[tag_map]], %num_elements : !memref<...>
            super::AffineOp::DmaWait => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.expect_value_or_int_const(e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.vector_load %memref[[index_map]] : !memref<...>, !vector<...>
            super::AffineOp::VectorLoad => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.vector_store %val, %memref[[index_map]]
            //   : !vector<...>, !memref<...>
            super::AffineOp::VectorStore => {
                if !p.eat_value_id(e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Comma, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                if !self.parse_memref_index(p, e) {
                    return false;
                }

                self.parse_tail(p, true, false, e);
            }

            // affine.delinearize_index %linear_index into (%d0, %d1, ...) : index
            // affine.linearize_index disjoint %idx0, %idx1, ... by (%d0, %d1, ...) : index
            super::AffineOp::DelinearizeIndex | super::AffineOp::LinearizeIndex => {
                p.parse_generic_op(name, e);
            }
        }

        true
    }
}

// impl IrDialectConverter for AffineDialect {
//     fn dialect_name(&self) -> &'static str {
//         self.name()
//     }
//
//     fn convert_operand(
//         &self,
//         kind: dark_lang_common::value_store::StringLiteralId,
//         first_token: i32,
//         last_token: i32,
//         module: &mut crate::parser::ir::module::IrModule,
//     ) -> u64 {
//         todo!()
//     }
//
//     fn convert_alias_rhs(
//         &self,
//         kind: dark_lang_common::value_store::StringLiteralId,
//         first_token: i32,
//         last_token: i32,
//         module: &mut crate::parser::ir::module::IrModule,
//     ) -> u64 {
//         todo!()
//     }
// }
