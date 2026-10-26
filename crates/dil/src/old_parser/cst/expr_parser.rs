use crate::lexer::tokens::IrTokenKind;

use super::{
    kind::NodeKind,
    marker::CompletedMarker,
    parser::{Parser, TokenSet},
};

pub trait ExprGrammar {
    /// Binding power `(left, right)` of the infix operator at the cursor, or
    /// `None` if the cursor isn't an infix op in this grammar. May inspect token
    /// TEXT (`p.cur_text()`) for keyword operators. right<left ⇒ left-assoc.
    fn infix(&self, p: &Parser) -> Option<(u8, u8)>;

    /// Right bp of a prefix operator at the cursor, or `None`.
    fn prefix(&self, _p: &Parser) -> Option<u8> {
        None
    }

    /// Left bp of a postfix operator at the cursor, or `None`.
    fn postfix(&self, _p: &Parser) -> Option<u8> {
        None
    }

    /// Parse ONE atom (primary) — the most dialect-specific hook. Return `None`
    /// for "not an atom I recognise" and the driver recovers with an `Error` node.
    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker>;

    /// Tokens that terminate an expression in this position (`,`, `)`, `>`, `]`).
    /// The loop stops cleanly on them instead of erroring. Default: none.
    fn stops(&self) -> TokenSet {
        TokenSet::EMPTY
    }

    fn infix_node(&self) -> NodeKind {
        NodeKind::InfixOp
    }

    fn prefix_node(&self) -> NodeKind {
        NodeKind::PrefixOp
    }

    fn postfix_node(&self) -> NodeKind {
        NodeKind::PostfixOp
    }
}

/// The one driver. `&dyn` (not generic) so grammars are runtime-selectable — a
/// dialect can pick one by `ParseContext`. Parsing isn't hot; the vtable is free.
pub fn parse_expr(p: &mut Parser, g: &dyn ExprGrammar, min_bp: u8) -> CompletedMarker {
    let mut lhs = match g.prefix(p) {
        Some(r_bp) => {
            let m = p.start();
            // skip prefix operator
            p.bump_any();
            parse_expr(p, g, r_bp);
            m.complete(p, g.prefix_node())
        }
        None => g.atom(p).unwrap_or_else(|| {
            let m = p.start();
            p.err_expected("an expression");
            m.complete(p, NodeKind::Error)
        }),
    };

    loop {
        if g.stops().contains(p.peek()) {
            break;
        }

        if let Some(l_bp) = g.postfix(p) {
            if l_bp < min_bp {
                break;
            }

            // wrap `lhs` in a new parent (postfix: node = [lhs, op])
            let m = lhs.precede(p);
            p.bump_any(); // postfix operator
            lhs = m.complete(p, g.postfix_node());
            continue;
        }

        let Some((l_bp, r_bp)) = g.infix(p) else {
            break;
        };

        if l_bp < min_bp {
            break;
        }

        // wrap `lhs` in a new parent, then parse rhs (infix: node = [lhs, op, rhs])
        let m = lhs.precede(p);
        p.bump_any(); // infix operator
        parse_expr(p, g, r_bp);
        lhs = m.complete(p, g.infix_node());
    }

    lhs
}

/// The standard scalar-arithmetic grammar: `+ - * /`, unary `- !`, atoms are
/// `%value`, `@global`, literals, and parenthesised subexpressions.
pub struct StdExpr;

impl ExprGrammar for StdExpr {
    fn infix(&self, p: &Parser) -> Option<(u8, u8)> {
        Some(match p.peek() {
            IrTokenKind::Plus | IrTokenKind::Minus => (5, 6),
            IrTokenKind::Star | IrTokenKind::Divide => (7, 8),
            _ => return None,
        })
    }

    fn prefix(&self, p: &Parser) -> Option<u8> {
        // unary `-` / `+` (identity) / `!`
        matches!(
            p.peek(),
            IrTokenKind::Minus | IrTokenKind::Plus | IrTokenKind::Bang
        )
        .then_some(9)
    }

    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> {
        Some(match p.peek() {
            // `%a` — a COMPTIME value reference (e.g. `%a = arith.const 5`). The
            // parser accepts it losslessly; the const-fold / verify pass enforces
            // that it's actually comptime-known (`!const` / a const op).
            IrTokenKind::Percentage => super::grammar::value_id(p),
            IrTokenKind::At => super::grammar::global_ref(p),
            IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::IntLiteral
            | IrTokenKind::StringLiteral
            | IrTokenKind::FloatLiteral => super::grammar::literal(p),
            IrTokenKind::LParen => {
                let m = p.start();
                p.bump_any();
                parse_expr(p, self, 0);
                p.expect(IrTokenKind::RParen);
                m.complete(p, NodeKind::Paren)
            }
            _ => return None,
        })
    }
}

/// Runtime-configurable grammar (same trait) — the escape hatch for one-off
/// tweaks ("no calls", "stop at `>`", "cap precedence"). Delegates to `StdExpr`.
pub struct ConfigExpr {
    pub allow_calls: bool,
    pub stops: TokenSet,
    pub max_bp: u8,
}

impl ExprGrammar for ConfigExpr {
    fn infix(&self, p: &Parser) -> Option<(u8, u8)> {
        StdExpr.infix(p).filter(|(l, _)| *l <= self.max_bp)
    }
    fn prefix(&self, p: &Parser) -> Option<u8> {
        StdExpr.prefix(p)
    }
    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> {
        if !self.allow_calls && p.at(IrTokenKind::LParen) {
            return None;
        }
        StdExpr.atom(p)
    }
    fn stops(&self) -> TokenSet {
        self.stops
    }
}
