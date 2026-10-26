use std::{borrow::Cow, sync::Arc};

use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenIndex, TokenKind},
};
use dark_lang_diagnostics::{annotated_string::AnnotatedString, emitter::Emitter};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{dialect_reg::DialectRegistry, ir::context::Context},
};

use super::{TokenizedBuffer, event::Event, kind::NodeKind, marker::Marker};

pub struct Parser<'buf, 'emit, 'bump> {
    pub ctx: Arc<Context>,
    pub buf: &'buf TokenizedBuffer,
    pub pos: TokenIndex,
    pub registry: DialectRegistry,
    pub(crate) events: Vec<Event>,
    pub emitter: &'emit Emitter<'emit, TokenIndex>,
    /// First token of the op currently being parsed.
    pub op_name_token: TokenIndex,
    pub has_error: bool,
    /// Stack of active `syntax:` help builders. While non-empty, every plain
    /// parse error (`expect`, `err_expected`, …) attaches the top entry — so a
    /// dialect sets its op's example once (`syntax_scope`) instead of enriching
    /// each `expect`. Stored as fn-pointer thunks, not built strings: the styled
    /// `AnnotatedString` is rendered only when an error actually needs it.
    syntax_help: Vec<fn() -> AnnotatedString>,
    /// Scratch arena for transient parse strings (e.g. a joined op name used only
    /// to reach a `DialectId`). BORROWED so an allocation's `&'bump str` isn't
    /// tied to the `&mut self` cursor — the caller owns the `Bump` for the parse.
    pub alloc: &'bump bumpalo::Bump,
}

impl<'buf, 'emit, 'bump> Parser<'buf, 'emit, 'bump> {
    // MARK: Event
    pub fn new(
        context: Arc<Context>,
        buf: &'buf TokenizedBuffer,
        emitter: &'emit Emitter<'emit, TokenIndex>,
        alloc: &'bump bumpalo::Bump,
    ) -> Self {
        Self {
            ctx: context,
            buf,
            pos: TokenIndex::new(0),
            registry: Default::default(),
            events: Default::default(),
            emitter,
            op_name_token: TokenIndex::new(0),
            has_error: false,
            syntax_help: Vec::new(),
            alloc,
        }
    }

    /// Run `body` with `help` as the active `syntax:` example: any plain parse
    /// error inside it carries the help, so dialects don't hand-enrich each
    /// `expect`. `help` is a fn-pointer thunk — nothing is built unless an error
    /// actually renders it. Nested scopes (op inside a region) shadow correctly.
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

    /// Render the active `syntax:` help — only called when an error needs it.
    pub(super) fn active_syntax_help(&self) -> Option<AnnotatedString> {
        self.syntax_help.last().map(|build| build())
    }

    pub fn start(&mut self) -> Marker {
        let pos = self.events.len() as u32;

        // Provisional start, backpatched by `Marker::complete`.
        self.events.push(Event::error());

        Marker::new(pos)
    }

    pub fn finish(self) -> Vec<Event> {
        self.events
    }

    // !MARK

    // MARK: Cursor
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

    pub fn at_eof(&self) -> bool {
        self.peek().is_file_end()
    }

    pub fn tok_text(&self, at: TokenIndex) -> Cow<'_, str> {
        self.buf.get_token_text(at)
    }

    pub fn cur_text(&self) -> Cow<'_, str> {
        self.tok_text(self.pos)
    }

    pub fn op_name_tok(&self) -> TokenIndex {
        self.op_name_token
    }

    /// Move token cursor to next token
    fn do_bump(&mut self) {
        self.events.push(Event::Token(self.pos));
        self.pos = TokenIndex::new(self.pos.value() + 1);
    }

    /// Consume the current token if any left
    pub fn bump_any(&mut self) {
        if !self.at_eof() {
            self.do_bump();
        }
    }

    /// Consume while asserting the kind
    pub fn bump(&mut self, k: IrTokenKind) {
        debug_assert!(self.at(k));
        self.do_bump();
    }

    /// Consume iff the kind matches
    pub fn eat(&mut self, k: IrTokenKind) -> bool {
        if self.at(k) {
            self.do_bump();
            true
        } else {
            false
        }
    }

    /// Consume k, or emit an error (no consume) and continue.
    pub fn expect(&mut self, k: IrTokenKind) -> bool {
        if self.eat(k) {
            return true;
        }
        self.err_expected(&Self::token_label(k));
        false
    }

    pub fn expect_kw(&mut self, kw: &str) -> bool {
        if self.at(IrTokenKind::Identifier) && self.cur_text() == kw {
            self.do_bump();
            true
        } else {
            self.err_expected(kw);
            false
        }
    }
    // !MARK

    // MARK: Errors / Recovery
    pub fn err_recover(&mut self, expected: &str, recovery: TokenSet) {
        self.err_expected(expected);
        if recovery.contains(self.peek()) || self.at_eof() {
            return;
        }

        let error = self.start();
        while !recovery.contains(self.peek()) && !self.at_eof() {
            self.bump_any();
        }
        error.complete(self, NodeKind::Error);
    }
    // !MARK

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
}

#[derive(Clone, Copy)]
pub struct TokenSet(u64);

impl TokenSet {
    pub const EMPTY: TokenSet = TokenSet::new(&[]);

    pub const fn new(kinds: &[IrTokenKind]) -> Self {
        let mut bits = 0u64;
        let mut i = 0;
        while i < kinds.len() {
            bits |= 1 << (kinds[i] as u8);
            i += 1;
        }
        Self(bits)
    }

    pub fn contains(&self, k: IrTokenKind) -> bool {
        (self.0 & (1 << (k as u8))) != 0
    }
}
