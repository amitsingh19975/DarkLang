use std::{borrow::Cow, sync::Arc};

use ahash::HashMap;
use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenIndex, TokenKind},
};
use dark_lang_diagnostics::{annotated_string::AnnotatedString, emitter::Emitter};

use crate::{
    lexer::{lex::TokenizedBuffer, tokens::IrTokenKind},
    parser::{
        cst::{
            event::{Event, EventStream},
            marker::Marker,
        },
        ir::{
            context::Context,
            dialect::reg::{ArcDialect, DialectId, DialectRegistry},
        },
    },
};

pub use super::recovery::TokenSet;

/// Event-based recursive-descent parser state.
///
/// The cursor only moves through [`bump`](Self::bump) / [`eat`](Self::eat) /
/// [`expect`](Self::expect) and the recovery helpers in `recovery.rs`, so a plugin dialect
/// cannot desynchronise the event log from the token position.
pub struct Parser<'buf, 'emit, 'bump> {
    pub alloc: &'bump bumpalo::Bump,
    pub ctx: Arc<Context>,
    pub registry: DialectRegistry,

    pub(super) buf: &'buf TokenizedBuffer,
    pub(super) emitter: &'emit Emitter<'emit, TokenIndex>,
    pub(super) pos: TokenIndex,
    pub(super) events: EventStream,

    // diagnostics
    pub(super) had_error: bool,
    /// Set by a report, cleared by the next normally consumed token: while set, further
    /// reports are noise from the same mistake and are dropped.
    pub(super) panic_mode: bool,
    /// Diagnostics emitted so far; see `diag::MAX_ERRORS`.
    pub(super) error_count: u32,
    pub(super) syntax_help: Vec<fn() -> AnnotatedString>,

    // error recovery: union of every enclosing construct's sync tokens
    pub(super) recovery: TokenSet,
    /// Extra recovery condition that needs lookahead: "an operation or block starts here".
    pub(super) stmt_start: Option<fn(&Parser) -> bool>,
    /// Current nesting of recursive rules (expressions, types, attribute values), bounded by
    /// `recovery::MAX_NESTING`.
    pub(super) depth: u32,

    attr_aliases: HashMap<&'bump str, TokenIndex>,
    type_aliases: HashMap<&'bump str, TokenIndex>,
}

impl<'buf, 'emit, 'bump> Parser<'buf, 'emit, 'bump> {
    pub fn new(
        context: Arc<Context>,
        buf: &'buf TokenizedBuffer,
        emitter: &'emit Emitter<'emit, TokenIndex>,
        alloc: &'bump bumpalo::Bump,
    ) -> Self {
        Self {
            alloc,
            ctx: context,
            registry: Default::default(),
            buf,
            emitter,
            pos: TokenIndex::new(0),
            events: Default::default(),
            had_error: false,
            panic_mode: false,
            error_count: 0,
            syntax_help: Vec::new(),
            recovery: TokenSet::EMPTY,
            stmt_start: None,
            depth: 0,
            attr_aliases: Default::default(),
            type_aliases: Default::default(),
        }
    }

    pub fn finish(self) -> EventStream {
        self.events
    }

    /// Whether any diagnostic was reported so far.
    pub fn had_error(&self) -> bool {
        self.had_error
    }

    /// Open a node. Complete it with `Marker::complete`, or `abandon` it.
    pub fn start(&mut self) -> Marker {
        let pos = self.events.events.len() as u32;
        self.events.events.push(Event::start());
        Marker::new(pos)
    }

    /// Attach `help` to every diagnostic reported while `body` runs.
    pub fn syntax_scope<T>(
        &mut self,
        help: fn() -> AnnotatedString,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.syntax_help.push(help);
        let out = body(self);
        self.syntax_help.pop();
        out
    }

    pub fn token_label(k: IrTokenKind) -> String {
        use IrTokenKind::*;
        let spelling = k.fixed_spelling();
        if !spelling.is_empty() {
            return format!("`{spelling}`");
        }
        match k {
            Identifier => "an identifier",
            IntLiteral => "an integer literal",
            FloatLiteral => "a float literal",
            StringLiteral => "a string literal",
            CharLiteral => "a character literal",
            FileEnd => "end of file",
            _ => "a token",
        }
        .to_owned()
    }

    pub fn resolve_dialect(
        &self,
        name: &str,
        ctx: crate::parser::ir::dialect::dialect::ParseContext,
    ) -> (Option<ArcDialect>, DialectId) {
        let local = self.registry.lookup(name, ctx);
        if local.is_valid() {
            return (self.registry.get_dialect(local), local);
        }

        let global = self.ctx.registry.read();
        let id = global.lookup(name, ctx);
        if id.is_valid() {
            return (global.get_dialect(id), id);
        }

        (None, DialectId::INVALID)
    }
}

// MARK: Aliases
//
// Aliases live in the builtin module only (no nested alias scopes), so one flat table per
// namespace is exact. The first definition of a name wins; a redefinition is reported by the
// grammar and does not replace it.
impl<'bump> Parser<'_, '_, 'bump> {
    /// Declare `name` (defined at token `at`). `Some(first)` if it was already declared.
    pub fn declare_attr_alias(&mut self, name: &'bump str, at: TokenIndex) -> Option<TokenIndex> {
        Self::declare(&mut self.attr_aliases, name, at)
    }

    pub fn declare_type_alias(&mut self, name: &'bump str, at: TokenIndex) -> Option<TokenIndex> {
        Self::declare(&mut self.type_aliases, name, at)
    }

    fn declare(
        table: &mut HashMap<&'bump str, TokenIndex>,
        name: &'bump str,
        at: TokenIndex,
    ) -> Option<TokenIndex> {
        match table.get(name) {
            Some(&first) => Some(first),
            None => {
                table.insert(name, at);
                None
            }
        }
    }

    pub fn is_attr_alias(&self, name: &str) -> bool {
        self.attr_aliases.contains_key(name)
    }

    pub fn is_type_alias(&self, name: &str) -> bool {
        self.type_aliases.contains_key(name)
    }
}

// MARK: Cursor
impl Parser<'_, '_, '_> {
    pub fn pos(&self) -> TokenIndex {
        self.pos
    }

    pub fn nth(&self, n: usize) -> IrTokenKind {
        self.buf
            .get_kind(TokenIndex::new(self.pos.value() + n as i32))
    }

    pub fn peek(&self) -> IrTokenKind {
        self.nth(0)
    }

    pub fn at(&self, k: IrTokenKind) -> bool {
        self.peek() == k
    }

    pub fn nth_at(&self, n: usize, k: IrTokenKind) -> bool {
        self.nth(n) == k
    }

    /// The current token follows the previous one with no whitespace in between (`4x8xf32`
    /// lexes as `4`, `x8xf32` glued together).
    pub fn glued(&self) -> bool {
        !self.buf.has_leading_whitespace(self.pos)
    }

    /// The current token is the first on its source line. Only asm bodies care: their
    /// instructions end at a newline (or `;`).
    pub fn at_line_start(&self) -> bool {
        self.pos.value() > 0
            && self.buf.get_line(self.pos)
                != self.buf.get_line(TokenIndex::new(self.pos.value() - 1))
    }

    /// Whether the token `n` ahead follows its predecessor with no whitespace.
    pub fn glued_nth(&self, n: usize) -> bool {
        !self
            .buf
            .has_leading_whitespace(TokenIndex::new(self.pos.value() + n as i32))
    }

    pub fn at_eof(&self) -> bool {
        self.peek().is_file_end()
    }

    pub fn tok_text(&self, at: TokenIndex) -> Cow<'_, str> {
        self.buf.get_token_text(at)
    }

    /// Text of the token `n` ahead.
    pub fn nth_text(&self, n: usize) -> Cow<'_, str> {
        self.tok_text(TokenIndex::new(self.pos.value() + n as i32))
    }

    pub fn cur_text(&self) -> Cow<'_, str> {
        self.tok_text(self.pos)
    }

    fn do_bump(&mut self) {
        self.panic_mode = false;
        self.skip_token();
    }

    /// Consume without counting as progress for error suppression (error recovery only).
    pub(super) fn skip_token(&mut self) {
        self.events.events.push(Event::Token(self.pos));
        self.pos = TokenIndex::new(self.pos.value() + 1);
    }

    /// Consume the current token, if any is left.
    pub fn bump_any(&mut self) {
        if !self.at_eof() {
            self.do_bump();
        }
    }

    /// Consume a token the caller already checked with `at`.
    pub fn bump(&mut self, k: IrTokenKind) {
        debug_assert!(self.at(k));
        self.do_bump();
    }

    /// Consume iff the kind matches.
    pub fn eat(&mut self, k: IrTokenKind) -> bool {
        if self.at(k) {
            self.do_bump();
            true
        } else {
            false
        }
    }

    /// Consume `k`, or report it missing (consuming nothing).
    pub fn expect(&mut self, k: IrTokenKind) -> bool {
        self.expect_with(k, |b| b)
    }

    /// Consume the identifier `kw`, or report it missing (consuming nothing).
    pub fn expect_kw(&mut self, kw: &str) -> bool {
        self.expect_kw_with(kw, |b| b)
    }
}
