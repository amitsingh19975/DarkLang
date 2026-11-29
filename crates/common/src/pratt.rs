//! The Pratt expression driver every parser here shares: the IR's dialect expressions and the front end's language.
//!
//! The driver owns the loop, the nesting limit and the "never spin" guarantee; a [`Grammar`] says which operators are at
//! the cursor and parses atoms, and a [`Host`] is the parser the driver runs on (how a node is opened around an operand
//! and finished). Both are type parameters, so the driver is compiled into each parser with no indirect call of its own:
//! the IR's parser keeps building its tree as it did (`precede` around a finished operand), and the front end's builds
//! post-order (a mark taken before the operand).
//!
//! Precedence is given in *levels*: higher binds tighter.
//!
//! ```text
//! lhs op rhs   infix node     [lhs, op token(s), rhs]
//! op operand   prefix node    [op token(s), operand]
//! lhs op       postfix node   [lhs, op token(s), whatever `postfix_rest` parses]
//! ```
//!
//! Termination: an operator always takes at least one token, or its `*_rest` must; a grammar that claims an operator
//! where its rest takes nothing would loop, so `postfix` must only claim one that consumes. Nesting (`((((…`, `- - - …`,
//! `a ^ b ^ …`) goes through [`Host::nested`], which bounds the stack. Left-associative chains are a loop.

use crate::lexer::token_buffer::TokenIndex;

/// Highest precedence level accepted by the constructors (keeps binding powers in a `u8`).
pub const MAX_PREC: u8 = 100;

const fn check(level: u8) {
    assert!(level >= 1 && level <= MAX_PREC, "precedence level out of range");
}

/// An infix operator at the cursor. `N` is the parser's node kind: `node` chooses the node (none: the host's default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Infix<N> {
    pub l_bp: u8,
    pub r_bp: u8,
    /// Tokens the operator spells (`>=` is 1, `= =` is 2); the driver takes them.
    pub tokens: u8,
    /// It may follow an operator of its own level (`a - b - c`). Not for a comparison: `a < b < c` is reported through
    /// [`Grammar::chained`].
    pub chains: bool,
    pub node: Option<N>,
}

impl<N> Infix<N> {
    /// Left-associative at `level` (`a - b - c` is `(a - b) - c`).
    pub const fn left(level: u8, tokens: u8) -> Self {
        check(level);
        Self { l_bp: level * 2, r_bp: level * 2 + 1, tokens, chains: true, node: None }
    }

    /// Right-associative at `level` (`a ^ b ^ c` is `a ^ (b ^ c)`).
    pub const fn right(level: u8, tokens: u8) -> Self {
        check(level);
        Self { l_bp: level * 2 + 1, r_bp: level * 2, tokens, chains: true, node: None }
    }

    /// Not associative at `level`: one may not follow another of its level.
    pub const fn none(level: u8, tokens: u8) -> Self {
        check(level);
        Self { l_bp: level * 2, r_bp: level * 2 + 1, tokens, chains: false, node: None }
    }

    pub fn node(self, node: N) -> Self {
        Self { node: Some(node), ..self }
    }
}

/// A prefix operator at the cursor. At level `p` it binds like a left-associative infix operator of level `p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefix<N> {
    pub r_bp: u8,
    pub tokens: u8,
    pub node: Option<N>,
}

impl<N> Prefix<N> {
    pub const fn new(level: u8) -> Self {
        check(level);
        Self { r_bp: level * 2 + 1, tokens: 1, node: None }
    }

    pub fn node(self, node: N) -> Self {
        Self { node: Some(node), ..self }
    }
}

/// A postfix operator at the cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Postfix<N> {
    pub l_bp: u8,
    /// Tokens the driver takes before [`Grammar::postfix_rest`] (0 when the rest takes them: an argument list).
    pub tokens: u8,
    pub node: Option<N>,
}

impl<N> Postfix<N> {
    pub const fn new(level: u8, tokens: u8) -> Self {
        check(level);
        Self { l_bp: level * 2, tokens, node: None }
    }

    pub fn node(self, node: N) -> Self {
        Self { node: Some(node), ..self }
    }
}

/// The parser the driver runs on.
pub trait Host: Sized {
    /// A node kind.
    type Node: Copy;
    /// Taken before an operand is parsed (the front end's builder mark; nothing for a parser that wraps afterwards).
    type Before: Copy;
    /// A node being built.
    type Open;
    /// A finished node.
    type Done: Copy;

    fn before(&mut self) -> Self::Before;
    /// Opens a node around `lhs`, which started at `before`.
    fn wrap(&mut self, before: Self::Before, lhs: Self::Done) -> Self::Open;
    /// Opens a node at the cursor.
    fn open(&mut self) -> Self::Open;
    fn close(&mut self, open: Self::Open, node: Self::Node) -> Self::Done;
    /// Takes the token at the cursor.
    fn bump(&mut self);
    fn cursor(&self) -> TokenIndex;
    /// Runs `f` one nesting level deeper, or gives up past the limit with an error node.
    fn nested(&mut self, f: impl FnOnce(&mut Self) -> Self::Done) -> Self::Done;
    /// No operand starts here: report `what`, take a stray token unless `at_stop`, and return an error node.
    fn missing_operand(&mut self, what: &str, at_stop: bool) -> Self::Done;

    fn infix_node(&self) -> Self::Node;
    fn prefix_node(&self) -> Self::Node;
    fn postfix_node(&self) -> Self::Node;
}

/// What a language (or a dialect) supplies. Only [`infix`](Self::infix) and [`atom`](Self::atom) are required.
pub trait Grammar<H: Host> {
    /// The infix operator at the cursor, if any. Must not consume.
    fn infix(&self, p: &H) -> Option<Infix<H::Node>>;

    /// The prefix operator at the cursor, if any. Must not consume.
    fn prefix(&self, _p: &H) -> Option<Prefix<H::Node>> {
        None
    }

    /// The postfix operator at the cursor after `lhs`, if any. Must not consume.
    fn postfix(&self, _p: &H, _lhs: H::Done) -> Option<Postfix<H::Node>> {
        None
    }

    /// The rest of a postfix operator after the driver took its tokens (`op` is the first). Default: nothing.
    fn postfix_rest(&self, _p: &mut H, _op: TokenIndex) {}

    /// The right side of an infix operator after the driver took its tokens. Default: an expression above `r_bp`; a
    /// grammar overrides it for an operator whose right side is not an expression (a pattern, a type).
    fn infix_rest(&self, p: &mut H, _op: TokenIndex, r_bp: u8) {
        expr_bp(p, self, r_bp);
    }

    /// A non-associative operator at `op` follows one of its level (`a < b < c`): report it. The expression still parses.
    fn chained(&self, _p: &mut H, _op: TokenIndex) {}

    /// One atom, or `None` without consuming when none starts here.
    fn atom(&self, p: &mut H) -> Option<H::Done>;

    /// The expression ends at the cursor (the end of the input, or a token an enclosing construct waits for).
    fn stop(&self, _p: &H) -> bool {
        false
    }

    /// What is missing when no operand starts here.
    fn what(&self) -> &'static str {
        "an expression"
    }

    /// The node of an infix operator the driver took: asked only then, not for every operator looked at. Default: the
    /// operator's own, else the host's.
    #[inline(always)]
    fn infix_node(&self, p: &H, op: &Infix<H::Node>) -> H::Node {
        op.node.unwrap_or_else(|| p.infix_node())
    }

    #[inline(always)]
    fn prefix_node(&self, p: &H, op: &Prefix<H::Node>) -> H::Node {
        op.node.unwrap_or_else(|| p.prefix_node())
    }

    #[inline(always)]
    fn postfix_node(&self, p: &H, op: &Postfix<H::Node>) -> H::Node {
        op.node.unwrap_or_else(|| p.postfix_node())
    }
}

/// An expression whose operators all bind at least as tightly as `min_bp` (`0` takes everything).
#[inline]
pub fn expr_bp<H: Host, G: Grammar<H> + ?Sized>(p: &mut H, g: &G, min_bp: u8) -> H::Done {
    p.nested(|p| expr_loop(p, g, min_bp))
}

#[inline]
fn expr_loop<H: Host, G: Grammar<H> + ?Sized>(p: &mut H, g: &G, min_bp: u8) -> H::Done {
    let before = p.before();
    let mut lhs = operand(p, g);
    // the level of the last operator taken, if it doesn't chain
    let mut unchained: Option<u8> = None;

    loop {
        if g.stop(p) {
            break;
        }

        if let Some(op) = g.postfix(p, lhs) {
            if op.l_bp < min_bp {
                break;
            }
            let m = p.wrap(before, lhs);
            let first = p.cursor();
            for _ in 0..op.tokens {
                p.bump();
            }
            g.postfix_rest(p, first);
            let node = g.postfix_node(p, &op);
            lhs = p.close(m, node);
            continue;
        }

        let Some(op) = g.infix(p) else { break };
        if op.l_bp < min_bp {
            break;
        }
        let first = p.cursor();
        if !op.chains && unchained == Some(op.l_bp) {
            g.chained(p, first);
        }
        let m = p.wrap(before, lhs);
        for _ in 0..op.tokens.max(1) {
            p.bump();
        }
        g.infix_rest(p, first, op.r_bp);
        let node = g.infix_node(p, &op);
        lhs = p.close(m, node);
        unchained = (!op.chains).then_some(op.l_bp);
    }

    lhs
}

/// A prefix operator with its operand, or an atom.
#[inline]
fn operand<H: Host, G: Grammar<H> + ?Sized>(p: &mut H, g: &G) -> H::Done {
    if let Some(op) = g.prefix(p) {
        let m = p.open();
        for _ in 0..op.tokens.max(1) {
            p.bump();
        }
        expr_bp(p, g, op.r_bp);
        let node = g.prefix_node(p, &op);
        return p.close(m, node);
    }
    if let Some(atom) = g.atom(p) {
        return atom;
    }
    let at_stop = g.stop(p);
    p.missing_operand(g.what(), at_stop)
}
