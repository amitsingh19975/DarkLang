use std::{borrow::Cow, sync::Arc};

use dark_lang_adt::map::FastMap;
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
    pub alloc: &'bump dark_lang_adt::sync_bump::SyncBump,
    pub ctx: Arc<Context>,
    pub registry: Arc<DialectRegistry>,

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

    attr_aliases: FastMap<&'bump str, TokenIndex>,
    type_aliases: FastMap<&'bump str, TokenIndex>,

    /// First token index past this parser's range: `at_eof` holds from here (a chunk parsed on
    /// its own stops at its boundary). `i32::MAX` for a whole file.
    pub(super) limit: i32,
    /// Interned op names, so a parser interns each distinct name once and the shared pool is not
    /// hit (by every thread, for the same few names) once per op.
    op_names: FastMap<String, dark_lang_common::value_store::StringLiteralId>,
    /// `resolve_dialect` answers by parse context, so a name is looked up once per parser: the
    /// global registry sits behind a lock, and every token type (`i64`, `f32`) asks it.
    resolved: [std::cell::RefCell<FastMap<String, (Option<ArcDialect>, DialectId)>>; 4],
    /// Token ranges `(start, end)` of chunks parsed apart, sorted: reaching one where a statement
    /// or item starts, the parser leaves a `Splice` event and goes on at `end`. `next_splice` is
    /// the first not reached yet, and `splice_depths` the nesting depth where each was.
    splices: Option<Arc<Vec<(i32, i32)>>>,
    next_splice: usize,
    splice_depths: Vec<u32>,
    /// Aliases defined by other chunks of the file, by the token where each was first named.
    seed: Option<Arc<super::parallel::AliasSeed>>,
}

impl<'buf, 'emit, 'bump> Parser<'buf, 'emit, 'bump> {
    pub fn new(
        context: Arc<Context>,
        buf: &'buf TokenizedBuffer,
        emitter: &'emit Emitter<'emit, TokenIndex>,
        alloc: &'bump dark_lang_adt::sync_bump::SyncBump,
    ) -> Self {
        Self {
            alloc,
            ctx: context,
            registry: Default::default(),
            buf,
            emitter,
            pos: TokenIndex::new(0),
            events: EventStream {
                events: Vec::with_capacity(buf.size().saturating_mul(2).min(1 << 22)),
                ops: Vec::with_capacity((buf.size() / 8).min(1 << 18)),
            },
            had_error: false,
            panic_mode: false,
            error_count: 0,
            syntax_help: Vec::new(),
            recovery: TokenSet::EMPTY,
            stmt_start: None,
            depth: 0,
            attr_aliases: Default::default(),
            type_aliases: Default::default(),
            limit: i32::MAX,
            op_names: Default::default(),
            splices: None,
            next_splice: 0,
            splice_depths: Vec::new(),
            resolved: Default::default(),
            seed: None,
        }
    }

    /// Parse only tokens `start..limit` (a chunk of the file), seeing the aliases other chunks
    /// define through `seed`.
    pub(super) fn set_range(
        &mut self,
        start: TokenIndex,
        limit: TokenIndex,
        seed: Arc<super::parallel::AliasSeed>,
    ) {
        self.pos = start;
        self.limit = limit.value();
        self.seed = Some(seed);
    }

    /// Skip over these token ranges, leaving `Splice` events for them (see `splices`).
    pub(super) fn set_splices(&mut self, splices: Arc<Vec<(i32, i32)>>) {
        self.splices = Some(splices);
    }

    /// At the start of the next range to skip: leaves the event and moves past it.
    pub(super) fn try_splice(&mut self) -> bool {
        let Some(splices) = &self.splices else {
            return false;
        };
        match splices.get(self.next_splice) {
            Some(&(start, end)) if start == self.pos.value() => {
                self.events
                    .events
                    .push(Event::Splice(self.next_splice as u32));
                self.splice_depths.push(self.depth);
                self.next_splice += 1;
                self.pos = TokenIndex::new(end);
                self.panic_mode = false;
                true
            }
            _ => false,
        }
    }

    /// How many ranges were skipped, and the nesting depth at each.
    pub(super) fn spliced(&self) -> (usize, &[u32]) {
        (self.next_splice, &self.splice_depths)
    }

    pub(super) fn set_depth(&mut self, depth: u32) {
        self.depth = depth;
    }

    /// The aliases this parser declared: `(attribute, type)`, each by name and defining token.
    pub(super) fn declared_aliases(
        &self,
    ) -> (Vec<(String, TokenIndex)>, Vec<(String, TokenIndex)>) {
        let own =
            |m: &FastMap<&str, TokenIndex>| m.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        (own(&self.attr_aliases), own(&self.type_aliases))
    }

    /// The interned id of an op's name.
    pub fn intern_op_name(&mut self, name: &str) -> dark_lang_common::value_store::StringLiteralId {
        if let Some(&id) = self.op_names.get(name) {
            return id;
        }
        let id = self.buf.value_store.string_literals().intern(name);
        self.op_names.insert(name.to_owned(), id);
        id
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
        use crate::parser::ir::dialect::dialect::ParseContext as C;
        let slot = &self.resolved[match ctx {
            C::OpBody => 0,
            C::AttrAlias => 1,
            C::AttrValue => 2,
            C::TypeInner => 3,
        }];
        if let Some(hit) = slot.borrow().get(name) {
            return hit.clone();
        }
        let found = self.resolve_uncached(name, ctx);
        slot.borrow_mut().insert(name.to_owned(), found.clone());
        found
    }

    fn resolve_uncached(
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
    pub fn declare_attr_alias(&mut self, name: &str, at: TokenIndex) -> Option<TokenIndex> {
        Self::declare(self.alloc, &mut self.attr_aliases, name, at)
    }

    pub fn declare_type_alias(&mut self, name: &str, at: TokenIndex) -> Option<TokenIndex> {
        Self::declare(self.alloc, &mut self.type_aliases, name, at)
    }

    fn declare(
        alloc: &'bump dark_lang_adt::sync_bump::SyncBump,
        table: &mut FastMap<&'bump str, TokenIndex>,
        name: &str,
        at: TokenIndex,
    ) -> Option<TokenIndex> {
        match table.get(name) {
            Some(&first) => Some(first),
            None => {
                table.insert(alloc.alloc_str(name), at);
                None
            }
        }
    }

    pub fn is_attr_alias(&self, name: &str) -> bool {
        self.attr_aliases.contains_key(name)
            || self
                .seed
                .as_ref()
                .is_some_and(|s| s.attr(name).is_some_and(|at| at < self.pos))
    }

    pub fn is_type_alias(&self, name: &str) -> bool {
        self.type_aliases.contains_key(name)
            || self
                .seed
                .as_ref()
                .is_some_and(|s| s.ty(name).is_some_and(|at| at < self.pos))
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
        self.pos.value() >= self.limit || self.peek().is_file_end()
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

    /// Borrows the current identifier token's interned string directly from the buffer.
    #[inline]
    pub fn cur_ident_str(&self) -> &str {
        let id = self.buf.get_identifier(self.pos);
        self.buf.value_store.identifiers().get(id)
    }

    /// Borrows a contiguous byte range from the underlying source text.
    #[inline]
    pub fn source_slice(&self, start: usize, end: usize) -> &str {
        &self.buf.source.as_str()[start..end]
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
