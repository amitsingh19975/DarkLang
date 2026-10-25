//! Pratt expression parsing for dialect syntax.
//!
//! The core owns the loop, parentheses, the nesting limit and error recovery. A dialect
//! describes its operators through [`ExprGrammar`], using precedence *levels* instead of raw
//! binding powers:
//!
//! ```ignore
//! fn infix(&self, p: &Parser) -> Option<Infix> {
//!     Some(match p.peek() {
//!         Plus | Minus => Infix::left(1, 1),   // level 1, left associative, 1 token
//!         Star         => Infix::left(2, 1),
//!         Caret        => Infix::right(4, 1),  // right associative
//!         _ => return None,
//!     })
//! }
//! fn prefix(&self, p: &Parser) -> Option<Prefix> { p.at(Minus).then(|| Prefix::new(3)) }
//! fn postfix(&self, p: &Parser) -> Option<Postfix> { p.at(Bang).then(|| Postfix::new(5, 1)) }
//! ```
//!
//! Higher level binds tighter. The tree shapes (every node keeps its tokens):
//!
//! ```text
//! lhs op rhs   InfixOp    [lhs, op token(s), rhs]
//! op operand   PrefixOp   [op token, operand]
//! lhs op       PostfixOp  [lhs, op token(s), whatever `postfix_rest` parses]
//! ( expr )     Paren      [`(`, expr, `)`]
//! ```
//!
//! Termination: every loop iteration consumes at least one token, and a grammar that claims
//! an operator at EOF is ignored, so a dialect cannot make parsing spin. Nesting (`((((…`,
//! `- - - …`, `a ^ b ^ c …`) is limited to [`MAX_EXPR_DEPTH`] to protect the stack. Left
//! associative chains (`a + b + c + …`) are a loop, not recursion, but they do produce a tree
//! as deep as the chain is long, so code that walks the tree recursively should keep that in
//! mind.

use crate::lexer::tokens::IrTokenKind;

use super::{marker::CompletedMarker, node::NodeKind, parser::Parser, recovery::TokenSet};

/// How deeply expressions may nest; shared with the other recursive rules.
pub use super::recovery::MAX_NESTING as MAX_EXPR_DEPTH;

/// Highest precedence level accepted by the constructors (keeps binding powers in a `u8`).
pub const MAX_PREC: u8 = 100;

/// An infix operator found at the cursor.
///
/// `l_bp` / `r_bp` are the binding powers on its left and right. Prefer [`Infix::left`] and
/// [`Infix::right`], which derive them from a precedence level; set the fields directly only
/// to express something unusual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Infix {
    pub l_bp: u8,
    pub r_bp: u8,
    /// Number of tokens the operator spells (`>=` is 1, `= =` is 2). At least 1.
    pub tokens: u8,
}

impl Infix {
    /// Left associative operator at precedence `level` (`a - b - c` is `(a - b) - c`).
    pub const fn left(level: u8, tokens: u8) -> Self {
        assert!(
            level >= 1 && level <= MAX_PREC,
            "precedence level out of range"
        );
        Self {
            l_bp: level * 2,
            r_bp: level * 2 + 1,
            tokens,
        }
    }

    /// Right associative operator at precedence `level` (`a ^ b ^ c` is `a ^ (b ^ c)`).
    pub const fn right(level: u8, tokens: u8) -> Self {
        assert!(
            level >= 1 && level <= MAX_PREC,
            "precedence level out of range"
        );
        Self {
            l_bp: level * 2 + 1,
            r_bp: level * 2,
            tokens,
        }
    }
}

/// A prefix operator found at the cursor (always one token).
///
/// At level `p` it binds like a left associative infix operator of level `p`: tighter than any
/// lower level, so with `*` at 2 and prefix `-` at 3, `-a * b` is `(-a) * b`; with `^` at 4,
/// `-a ^ b` is `-(a ^ b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefix {
    pub r_bp: u8,
}

impl Prefix {
    pub const fn new(level: u8) -> Self {
        assert!(
            level >= 1 && level <= MAX_PREC,
            "precedence level out of range"
        );
        Self {
            r_bp: level * 2 + 1,
        }
    }
}

/// A postfix operator found at the cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Postfix {
    pub l_bp: u8,
    /// Number of operator tokens the driver consumes before `ExprGrammar::postfix_rest`.
    pub tokens: u8,
}

impl Postfix {
    pub const fn new(level: u8, tokens: u8) -> Self {
        assert!(
            level >= 1 && level <= MAX_PREC,
            "precedence level out of range"
        );
        Self {
            l_bp: level * 2,
            tokens,
        }
    }
}

/// What a dialect supplies to parse its expressions. Only [`infix`](Self::infix) and
/// [`atom`](Self::atom) are required.
pub trait ExprGrammar {
    /// The infix operator at the cursor, if any. Must not consume; may look at token text
    /// for keyword operators (`p.cur_text()`).
    fn infix(&self, p: &Parser) -> Option<Infix>;

    /// The prefix operator at the cursor, if any. Must not consume.
    fn prefix(&self, _p: &Parser) -> Option<Prefix> {
        None
    }

    /// The postfix operator at the cursor, if any. Must not consume.
    fn postfix(&self, _p: &Parser) -> Option<Postfix> {
        None
    }

    /// Parse the rest of a postfix operator after the driver consumed its tokens (an index
    /// `[` expr `]`, call arguments, ...). `op` is the first operator token that was
    /// consumed. Nodes it creates become children of the `PostfixOp`. Default: nothing.
    fn postfix_rest(&self, _p: &mut Parser, _op: IrTokenKind) {}

    /// Parse one atom (literal, name, ...), or return `None` without consuming when none
    /// starts here; the driver then reports `what()` and recovers.
    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker>;

    /// The delimiters of a parenthesised sub-expression, handled by the driver. Return
    /// `None` to treat the opening token yourself (in `atom`), e.g. for tuples.
    fn paren(&self) -> Option<(IrTokenKind, IrTokenKind)> {
        Some((IrTokenKind::LParen, IrTokenKind::RParen))
    }

    /// Tokens that end an expression in this position (`,`, `)`, `>`, ...). The driver stops
    /// cleanly on them, never consumes them while recovering, and a missing operand in front
    /// of one is reported without eating it. Default: none.
    fn stops(&self) -> TokenSet {
        TokenSet::EMPTY
    }

    /// What is missing when no operand starts here.
    fn what(&self) -> &'static str {
        "an expression"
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

impl Parser<'_, '_, '_> {
    /// Parse one expression. Always returns a node; problems become `Error` nodes plus
    /// diagnostics.
    pub fn expr(&mut self, g: &dyn ExprGrammar) -> CompletedMarker {
        self.scope(g.stops(), |p| p.expr_bp(g, 0))
    }

    /// Parse an expression whose operators all bind at least as tightly as `min_bp`
    /// (`0` accepts everything). Use it to parse a sub-expression above some operator the
    /// grammar handles itself, such as a comparison.
    pub fn expr_bp(&mut self, g: &dyn ExprGrammar, min_bp: u8) -> CompletedMarker {
        self.nested(|p| p.expr_loop(g, min_bp))
    }

    fn expr_loop(&mut self, g: &dyn ExprGrammar, min_bp: u8) -> CompletedMarker {
        let mut lhs = self.expr_lhs(g);

        loop {
            if self.at_eof() || g.stops().contains(self.peek()) {
                break;
            }

            if let Some(op) = g.postfix(self) {
                if op.l_bp < min_bp {
                    break;
                }
                let m = lhs.precede(self);
                let first = self.peek();
                for _ in 0..op.tokens.max(1) {
                    self.bump_any();
                }
                g.postfix_rest(self, first);
                lhs = m.complete(self, g.postfix_node());
                continue;
            }

            let Some(op) = g.infix(self) else { break };
            if op.l_bp < min_bp {
                break;
            }
            let m = lhs.precede(self);
            for _ in 0..op.tokens.max(1) {
                self.bump_any();
            }
            self.expr_bp(g, op.r_bp);
            lhs = m.complete(self, g.infix_node());
        }

        lhs
    }

    /// A prefix operator with its operand, a parenthesised expression, or an atom.
    fn expr_lhs(&mut self, g: &dyn ExprGrammar) -> CompletedMarker {
        if let Some(op) = g.prefix(self) {
            let m = self.start();
            self.bump_any();
            self.expr_bp(g, op.r_bp);
            return m.complete(self, g.prefix_node());
        }

        if let Some((open, close)) = g.paren()
            && self.at(open)
        {
            let m = self.start();
            self.bump(open);
            self.scope(TokenSet::EMPTY.with(close), |p| {
                p.expr(g);
            });
            self.expect(close);
            return m.complete(self, NodeKind::Paren);
        }

        if let Some(atom) = g.atom(self) {
            return atom;
        }

        // no operand: leave tokens an enclosing construct (or this grammar) is waiting for
        let m = self.start();
        self.err_expected(g.what());
        if !self.at_recovery() && !g.stops().contains(self.peek()) {
            self.skip_token(); // one stray token, owned by this single `Error` node
        }
        m.complete(self, NodeKind::Error)
    }
}
