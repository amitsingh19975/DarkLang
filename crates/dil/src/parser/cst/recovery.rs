//! Error recovery.
//!
//! Model: every delimited construct pushes its sync tokens with [`Parser::scope`]; the union
//! of all enclosing scopes is the *ambient recovery set*. A construct that fails never decides
//! where to resume on its own: it leaves the offending token alone when an enclosing construct
//! can use it, and wraps it in a `NodeKind::Error` node when nothing can.
//!
//! Termination: grammar code never writes `while !p.at(x)`. Loops go through
//! [`Parser::repeat`] / [`Parser::delimited`], which consume a token (or stop) on every
//! iteration, so a missed `expect` can produce a bad tree but not a hang.

use crate::lexer::tokens::IrTokenKind;

use super::{marker::CompletedMarker, node::NodeKind, parser::Parser};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TokenSet(u64);

const _: () = assert!((IrTokenKind::Error as u8) < 64, "TokenSet is a u64 bitset");

impl TokenSet {
    pub const EMPTY: TokenSet = TokenSet(0);

    pub const fn new(kinds: &[IrTokenKind]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < kinds.len() {
            bits |= 1 << (kinds[i] as u8);
            i += 1;
        }
        Self(bits)
    }

    pub const fn union(self, other: TokenSet) -> TokenSet {
        TokenSet(self.0 | other.0)
    }

    pub const fn with(self, k: IrTokenKind) -> TokenSet {
        TokenSet(self.0 | (1 << (k as u8)))
    }

    pub const fn contains(&self, k: IrTokenKind) -> bool {
        (self.0 & (1 << (k as u8))) != 0
    }
}

/// How deeply recursive rules (expressions, types, attribute values) may nest before parsing
/// gives up with an error. Keeps hostile input from overflowing the stack.
pub const MAX_NESTING: u32 = 128;

impl Parser<'_, '_, '_> {
    /// Run `f` with `set` added to the ambient recovery set.
    pub fn scope<T>(&mut self, set: TokenSet, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.recovery;
        self.recovery = saved.union(set);
        let out = f(self);
        self.recovery = saved;
        out
    }

    /// True at EOF, at a token some enclosing construct is waiting for, or where a new
    /// statement starts (when inside a statement list; see
    /// [`with_statement_start`](Self::with_statement_start)).
    pub fn at_recovery(&self) -> bool {
        self.at_eof()
            || self.recovery.contains(self.peek())
            || self.stmt_start.is_some_and(|starts| starts(self))
    }

    /// Run `f` where `starts` says a new statement begins. Recovery inside stops there, so a
    /// broken statement cannot swallow the next one. Needs lookahead, which a `TokenSet`
    /// cannot express (an identifier is both an operand and the start of an op).
    pub fn with_statement_start<T>(
        &mut self,
        starts: fn(&Parser) -> bool,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let saved = self.stmt_start.replace(starts);
        let out = f(self);
        self.stmt_start = saved;
        out
    }

    /// At EOF or at the closing delimiter of an enclosing construct: someone else's token,
    /// unlike the item-start tokens in the ambient set, which may also begin an element.
    fn at_enclosing_closer(&self) -> bool {
        self.at_eof()
            || (self.recovery.contains(self.peek())
                && matches!(
                    self.peek(),
                    IrTokenKind::RParen
                        | IrTokenKind::RBracket
                        | IrTokenKind::RBrace
                        | IrTokenKind::RAngle
                ))
    }

    /// Skip tokens (into one `Error` node) until `extra`, the ambient set, or EOF.
    /// Consumes nothing if already there.
    pub fn recover(&mut self, extra: TokenSet) {
        if extra.contains(self.peek()) || self.at_recovery() {
            return;
        }
        let m = self.start();
        while !extra.contains(self.peek()) && !self.at_recovery() {
            self.skip_token();
        }
        m.complete(self, NodeKind::Error);
    }

    /// Report `expected` and wrap the offending token in an `Error` node, unless an enclosing
    /// construct is waiting for it. Use where something must be skipped to make progress.
    pub fn err_bump(&mut self, expected: &str) {
        self.err_expected(expected);
        if !self.at_recovery() {
            let m = self.start();
            self.skip_token();
            m.complete(self, NodeKind::Error);
        }
    }

    /// Report `expected`, then always consume at least one token and skip on to `until`
    /// (or the ambient set) in a single `Error` node. Guaranteed to make progress before EOF;
    /// meant for item-level loops where nothing else can handle the token.
    pub fn err_skip(&mut self, expected: &str, until: TokenSet) {
        self.err_expected(expected);
        if self.at_eof() {
            return;
        }
        let m = self.start();
        self.skip_token();
        while !until.contains(self.peek()) && !self.at_recovery() {
            self.skip_token();
        }
        m.complete(self, NodeKind::Error);
    }

    /// Run `body` until `stop` holds, EOF, or `body` makes no progress at a token an enclosing
    /// construct is waiting for. A no-progress iteration elsewhere skips one token as an error.
    pub fn repeat(&mut self, stop: impl Fn(&Self) -> bool, mut body: impl FnMut(&mut Self)) {
        while !self.at_eof() && !stop(self) {
            let before = self.pos;
            body(self);
            if self.pos == before {
                if self.at_recovery() {
                    break;
                }
                self.err_bump("a valid element");
            }
        }
    }

    /// `elem (sep elem)* sep? close`, with `open` already consumed.
    ///
    /// A missing separator is reported without consuming anything, so parsing continues with
    /// the next element. `close` is expected last; a missing one is reported and left to the
    /// enclosing construct. Returns whether `close` was found.
    pub fn delimited(
        &mut self,
        close: IrTokenKind,
        sep: Option<IrTokenKind>,
        mut elem: impl FnMut(&mut Self),
    ) -> bool {
        let mut set = TokenSet::EMPTY.with(close);
        if let Some(s) = sep {
            set = set.with(s);
        }

        self.scope(set, |p| {
            p.repeat(
                |p| p.at(close),
                |p| {
                    elem(p);
                    if let Some(s) = sep {
                        if !p.at(close) && !p.eat(s) && !p.at_enclosing_closer() {
                            let (a, b) = (Self::token_label(s), Self::token_label(close));
                            p.err_expected_one_of(&[&a, &b]);
                        }
                    }
                },
            )
        });

        self.expect(close)
    }
}

impl Parser<'_, '_, '_> {
    /// Run a recursive rule one nesting level deeper. Past [`MAX_NESTING`] it reports an
    /// error, skips the rest of the construct, and returns an `Error` node instead of
    /// recursing, so the stack stays bounded. Wrap every rule that can recurse on its own
    /// output (`((((…`, `[[[[…`, `a ^ b ^ …`).
    pub fn nested(&mut self, f: impl FnOnce(&mut Self) -> CompletedMarker) -> CompletedMarker {
        if self.depth >= MAX_NESTING {
            return self.too_deep();
        }
        self.depth += 1;
        let out = f(self);
        self.depth -= 1;
        out
    }

    #[cold]
    fn too_deep(&mut self) -> CompletedMarker {
        let m = self.start();
        self.err_skip("a shallower construct (nested too deeply)", TokenSet::EMPTY);
        m.complete(self, NodeKind::Error)
    }

    /// An `Error` node standing for a missing `expected`: reports it and swallows one stray
    /// token unless an enclosing construct is waiting for it.
    pub fn err_node(&mut self, expected: &str) -> CompletedMarker {
        let m = self.start();
        self.err_expected(expected);
        if !self.at_recovery() {
            self.skip_token();
        }
        m.complete(self, NodeKind::Error)
    }
}
