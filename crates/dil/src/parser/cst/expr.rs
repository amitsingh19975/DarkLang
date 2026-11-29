//! Pratt expression parsing for dialect syntax, on the shared driver (`dark_lang_common::pratt`, which the front end
//! uses too).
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

use dark_lang_common::{lexer::token_buffer::TokenIndex, pratt};

use crate::lexer::tokens::IrTokenKind;

use super::{
    marker::{CompletedMarker, Marker},
    node::NodeKind,
    parser::Parser,
    recovery::TokenSet,
};

/// How deeply expressions may nest; shared with the other recursive rules.
pub use super::recovery::MAX_NESTING as MAX_EXPR_DEPTH;

pub use dark_lang_common::pratt::MAX_PREC;

/// An infix operator found at the cursor. Prefer [`Infix::left`] and [`Infix::right`], which derive the binding powers
/// from a precedence level.
pub type Infix = pratt::Infix<NodeKind>;

/// A prefix operator found at the cursor (one token). At level `p` it binds like a left-associative infix operator of
/// level `p`: with `*` at 2 and prefix `-` at 3, `-a * b` is `(-a) * b`; with `^` at 4, `-a ^ b` is `-(a ^ b)`.
pub type Prefix = pratt::Prefix<NodeKind>;

/// A postfix operator found at the cursor.
pub type Postfix = pratt::Postfix<NodeKind>;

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
        pratt::expr_bp(self, &Dialect(g), min_bp)
    }
}

/// The IR's parser as the shared driver's host: a finished operand is wrapped with `precede`, so nothing is opened
/// before an operand that turns out to need no wrapping.
impl<'a, 'b, 'c> pratt::Host for Parser<'a, 'b, 'c> {
    type Node = NodeKind;
    type Before = ();
    type Open = Marker;
    type Done = CompletedMarker;

    #[inline(always)]
    fn before(&mut self) {}

    #[inline(always)]
    fn wrap(&mut self, _: (), lhs: CompletedMarker) -> Marker {
        lhs.precede(self)
    }

    #[inline(always)]
    fn open(&mut self) -> Marker {
        self.start()
    }

    #[inline(always)]
    fn close(&mut self, open: Marker, node: NodeKind) -> CompletedMarker {
        open.complete(self, node)
    }

    #[inline(always)]
    fn bump(&mut self) {
        self.bump_any();
    }

    #[inline(always)]
    fn cursor(&self) -> TokenIndex {
        self.pos
    }

    #[inline(always)]
    fn nested(&mut self, f: impl FnOnce(&mut Self) -> CompletedMarker) -> CompletedMarker {
        Parser::nested(self, f)
    }

    // no operand: leave tokens an enclosing construct (or this grammar) is waiting for
    fn missing_operand(&mut self, what: &str, at_stop: bool) -> CompletedMarker {
        let m = self.start();
        self.err_expected(what);
        if !self.at_recovery() && !at_stop {
            self.skip_token(); // one stray token, owned by this single `Error` node
        }
        m.complete(self, NodeKind::Error)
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

/// A dialect's [`ExprGrammar`] as the shared driver's grammar: its node kinds go on its operators, and its parentheses
/// are an atom.
struct Dialect<'g>(&'g dyn ExprGrammar);

impl<'a, 'b, 'c> pratt::Grammar<Parser<'a, 'b, 'c>> for Dialect<'_> {
    #[inline(always)]
    fn infix(&self, p: &Parser<'a, 'b, 'c>) -> Option<Infix> {
        self.0.infix(p)
    }

    #[inline(always)]
    fn prefix(&self, p: &Parser<'a, 'b, 'c>) -> Option<Prefix> {
        self.0.prefix(p)
    }

    #[inline(always)]
    fn postfix(&self, p: &Parser<'a, 'b, 'c>, _: CompletedMarker) -> Option<Postfix> {
        self.0.postfix(p).map(|op| Postfix { tokens: op.tokens.max(1), ..op })
    }

    // the dialect's node kinds, asked only for an operator taken (as before the driver was shared)
    #[inline(always)]
    fn infix_node(&self, _: &Parser<'a, 'b, 'c>, _: &Infix) -> NodeKind {
        self.0.infix_node()
    }

    #[inline(always)]
    fn prefix_node(&self, _: &Parser<'a, 'b, 'c>, _: &Prefix) -> NodeKind {
        self.0.prefix_node()
    }

    #[inline(always)]
    fn postfix_node(&self, _: &Parser<'a, 'b, 'c>, _: &Postfix) -> NodeKind {
        self.0.postfix_node()
    }

    fn postfix_rest(&self, p: &mut Parser<'a, 'b, 'c>, op: TokenIndex) {
        let kind = p.buf.get_kind(op);
        self.0.postfix_rest(p, kind);
    }

    #[inline(always)]
    fn atom(&self, p: &mut Parser<'a, 'b, 'c>) -> Option<CompletedMarker> {
        if let Some((open, close)) = self.0.paren()
            && p.at(open)
        {
            let m = p.start();
            p.bump(open);
            p.scope(TokenSet::EMPTY.with(close), |p| {
                p.expr(self.0);
            });
            p.expect(close);
            return Some(m.complete(p, NodeKind::Paren));
        }
        self.0.atom(p)
    }

    #[inline(always)]
    fn stop(&self, p: &Parser<'a, 'b, 'c>) -> bool {
        p.at_eof() || self.0.stops().contains(p.peek())
    }

    fn what(&self) -> &'static str {
        self.0.what()
    }
}
