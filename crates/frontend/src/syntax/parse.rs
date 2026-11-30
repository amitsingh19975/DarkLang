//! The parser (frontend-syntax.md sections 3, 7, 18, 21, 22, 31-33, 37-44): recursive descent, expressions on the shared
//! Pratt driver (`dark_lang_common::pratt`), building the lossless tree in post-order with the shared `CstBuilder` (no event log, no second pass). Every token the
//! parser takes becomes a child of the node being built, and a token it skips goes into an `Error` node, so the tree
//! holds the whole source in order.
//!
//! The lexer balanced every bracket, so a construct inside brackets is bounded by its closing token: an error inside
//! never runs past it. Statement ends follow section 44: inside `( )` and `[ ]` a line end means nothing; elsewhere an
//! expression goes on to the next line only after an operator that is infix by its spaces, or at a leading `.`.
//!
//! Forms (`if`, `for`, `match`, ...) are matched from the table of the forms in force (`forms.rs`, section "Forms"):
//! the trusted libraries' and those of the `use.syntax` imports above. `defer`, `unsafe`, the jumps and labels are the
//! compiler's (section 44).

use std::num::NonZeroU32;
use std::sync::Arc;

use smallvec::SmallVec;

use dark_lang_common::cst::{CstBuilder, CstChild, Mark};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_common::pratt::{self, Grammar, Infix, Postfix, Prefix};
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::basic::DiagnosticBuilder;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::{Consumer, ErrorTrackingConsumer};
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::Diag;
use dark_lang_diagnostics::errors::diganostic_error::{
    StructBaseNotLast,
    ExpectedToken, FormMismatch, MixedTupleNames, NoSuchFixity, NonAssociative, StatementNotEnded,
    UnknownOperator, UnknownSyntaxModule,
};

use super::forms::{Category, Form, Forms, Item, ItemRef, Kind, Leaf, Op, Start};
use super::lex::Tokens;
use super::ops::{Group, OpInfo, Operators};
use super::Tok;
use super::tree::{LocalDecl, NodeId, NodeKind as K, Scope, Tree};
use crate::vm::CompileVm;

/// The words the parser knows. They are names to the lexer; the parser compares interned ids.
struct Words {
    fn_: IdentifierId,
    struct_: IdentifierId,
    enum_: IdentifierId,
    union_: IdentifierId,
    trait_: IdentifierId,
    extend: IdentifierId,
    use_: IdentifierId,
    else_: IdentifierId,
    in_: IdentifierId,
    return_: IdentifierId,
    break_: IdentifierId,
    continue_: IdentifierId,
    defer: IdentifierId,
    unsafe_: IdentifierId,
    where_: IdentifierId,
    is: IdentifierId,
    inout: IdentifierId,
    out: IdentifierId,
    move_: IdentifierId,
    some: IdentifierId,
    using: IdentifierId,
    run: IdentifierId,
    ir: IdentifierId,
    syntax: IdentifierId,
    wildcard: IdentifierId,
    // operator spellings the grammar checks itself (an operator token's payload is its spelling's id)
    bar: IdentifierId,
    bar_bar: IdentifierId,
    dot_dot: IdentifierId,
    dot_dot_eq: IdentifierId,
    bang: IdentifierId,
    percent: IdentifierId,
    minus: IdentifierId,
    ellipsis: IdentifierId,
    dot_star: IdentifierId,
}

impl Words {
    fn new(t: &Tokens) -> Self {
        let ids = t.value_store.identifiers();
        let w = |s: &str| ids.intern(s);
        Words {
            fn_: w("fn"),
            struct_: w("struct"),
            enum_: w("enum"),
            union_: w("union"),
            trait_: w("trait"),
            extend: w("extend"),
            use_: w("use"),
            else_: w("else"),
            in_: w("in"),
            return_: w("return"),
            break_: w("break"),
            continue_: w("continue"),
            defer: w("defer"),
            unsafe_: w("unsafe"),
            where_: w("where"),
            is: w("is"),
            inout: w("inout"),
            out: w("out"),
            move_: w("move"),
            some: w("some"),
            using: w("using"),
            run: w("run"),
            ir: w("ir"),
            syntax: w("syntax"),
            wildcard: w("_"),
            bar: w("|"),
            bar_bar: w("||"),
            dot_dot: w(".."),
            dot_dot_eq: w("..="),
            bang: w("!"),
            percent: w("%"),
            minus: w("-"),
            ellipsis: w("..."),
            dot_star: w(".*"),
        }
    }

    fn is_mode(&self, w: IdentifierId) -> bool {
        w == self.in_ || w == self.inout || w == self.out || w == self.move_
    }
}

/// Parses a lexed file into its tree. Errors are reported to `consumer`; the tree always comes back, with `Error` nodes
/// where the source didn't fit. The flag says whether anything was reported.
pub fn parse(tokens: &Tokens, cx: ParseCx<'_>) -> (Tree, bool) {
    let forms = cx.forms.clone();
    let mut p = Parser::new(tokens, cx);
    p.file();
    debug_assert!(p.open_scopes.is_empty(), "every scope opened closes");
    let had_errors = p.consumer.seen_error();
    (
        Tree {
            cst: p.b.finish_tree(),
            forms,
            scopes: p.scopes,
            decls: p.decls,
        },
        had_errors,
    )
}

/// What the parser works with besides the file's tokens: the session's grammar, forms and VM, and where errors go.
pub struct ParseCx<'t> {
    pub ops: &'t Operators,
    /// The forms the statements and operands are matched against (`forms.rs`): the workspace's syntax files'.
    pub forms: &'t Arc<Forms>,
    /// The session's compile-time VM, for code that runs while parsing.
    pub vm: &'t CompileVm,
    pub consumer: Arc<dyn Consumer>,
    pub codes: Arc<DiagnosticCodeRegistry>,
}

struct Parser<'t> {
    t: &'t Tokens,
    cx: ParseCx<'t>,
    /// `cx.forms`, without the `Arc`: the hot path reads it for every token.
    forms: &'t Forms,
    /// Statements here are items (the file, an item block): a form of category `item` wins a tie with `stmt`.
    items: bool,
    /// Inside the brackets a form's own tokens opened (`match`'s `{ }`): an expression capture there is a full
    /// expression, not a head that a `{` ends.
    in_form_bracket: bool,
    /// The form groups active here (bit `Form::group`): the trusted packages' from the start, and each syntax import's
    /// from its line to the end of its block (an import is scoped to the file or block that wrote it, section 6).
    active: u64,
    /// The namespaced syntax imports in scope (`tensor :: use.syntax ...`): a form of the group is written after the
    /// name and a glued `.` (`tensor.for ...`). Scoped as `active` is.
    namespaces: SmallVec<[(IdentifierId, u8); 2]>,
    /// The expression form a statement chose at its first token (where it is, which form): the operand there takes it
    /// instead of ranking the candidates again.
    chosen: Option<(usize, usize)>,
    w: Words,
    b: CstBuilder<K>,
    pos: usize,
    /// The closing token of the innermost bracketed construct (or the file's end): parsing never passes it.
    end: usize,
    /// Inside `( )` or `[ ]`: a line end means nothing.
    free_lines: bool,
    /// In an `if`, `while`, `match` or loop head: a `{` starts the body, never a struct literal or a closure.
    no_brace: bool,
    /// In a closure's parameters: `|` ends them, so it is not a union type or an or-pattern.
    no_bar: bool,
    /// A report was made since the last statement ended well: more would be noise from the same mistake.
    quiet: bool,
    /// Expression nesting, bounded by `MAX_NESTING`.
    depth: u32,
    /// The bodies' scopes so far, and the open ones (innermost last): `Tree::scopes`.
    scopes: Vec<Scope>,
    open_scopes: SmallVec<[u32; 8]>,
    /// The local declarations so far: `Tree::decls`.
    decls: Vec<LocalDecl>,
    /// `cx.consumer`, tracking whether an error was reported.
    consumer: Arc<ErrorTrackingConsumer>,
}

/// Precedence levels on the shared driver (`dark_lang_common::pratt`): the groups' levels (section 22), then prefix
/// and postfix operators above every infix group.
const PREFIX: u8 = Group::Shift.level() + 1;
const POSTFIX: u8 = PREFIX + 1;
/// A minimum binding power above assignment (and `else`): an expression that `=` ends (a default, `{x=}`, a `where`
/// before `= body`).
const NO_ASSIGN: u8 = Group::Assignment.level() * 2 + 2;
/// A minimum binding power that takes ranges and everything tighter (a pattern's value: `1..=9`).
const RANGE: u8 = Group::Range.level() * 2;
/// Deeper nesting than this is an error, not a stack overflow.
const MAX_NESTING: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fixity {
    Prefix,
    Postfix,
    Infix,
}

// an IR section is a group too: skipped whole, never entered
fn is_opening(k: Tok) -> bool {
    matches!(
        k,
        Tok::LParen | Tok::LBracket | Tok::LBrace | Tok::IrFnBegin | Tok::IrSnippetBegin
    )
}

fn is_closing(k: Tok) -> bool {
    matches!(
        k,
        Tok::RParen | Tok::RBracket | Tok::RBrace | Tok::IrFnEnd | Tok::IrSnippetEnd
    )
}

impl<'t> Parser<'t> {
    fn new(t: &'t Tokens, cx: ParseCx<'t>) -> Self {
        Parser {
            t,
            consumer: Arc::new(ErrorTrackingConsumer::new(cx.consumer.clone())),
            forms: cx.forms,
            cx,
            w: Words::new(t),
            b: CstBuilder::new(),
            pos: 0,
            end: t.size() - 1,
            free_lines: false,
            no_brace: false,
            no_bar: false,
            items: true,
            in_form_bracket: false,
            active: 1,
            namespaces: SmallVec::new(),
            chosen: None,
            quiet: false,
            depth: 0,
            scopes: Vec::new(),
            open_scopes: SmallVec::new(),
            decls: Vec::new(),
        }
    }

    // MARK: Tokens

    fn tok(&self, i: usize) -> TokenIndex {
        TokenIndex::new(i as i32)
    }

    fn kind_at(&self, i: usize) -> Tok {
        if i >= self.end {
            Tok::FileEnd
        } else {
            self.t.get_kind(self.tok(i))
        }
    }

    fn kind(&self) -> Tok {
        self.kind_at(self.pos)
    }

    fn at(&self, k: Tok) -> bool {
        self.kind() == k
    }

    fn at_end(&self) -> bool {
        self.pos >= self.end
    }

    fn word_at(&self, i: usize) -> Option<IdentifierId> {
        (self.kind_at(i) == Tok::Identifier).then(|| self.t.get_identifier(self.tok(i)))
    }

    fn at_word(&self, w: IdentifierId) -> bool {
        self.word_at(self.pos) == Some(w)
    }

    /// The token's spelling, borrowed from the token buffer or the value store (no copy).
    fn text(&self, i: usize) -> std::borrow::Cow<'t, str> {
        self.t.get_token_text(self.tok(i))
    }

    /// An operator token's spelling, as its interned id.
    #[inline]
    fn op(&self, i: usize) -> Option<IdentifierId> {
        (self.kind_at(i) == Tok::Operator).then(|| self.t.get_identifier(self.tok(i)))
    }

    /// The operator at `i` is the one spelled `id`: an integer compare.
    #[inline]
    fn op_is(&self, i: usize, id: IdentifierId) -> bool {
        self.op(i) == Some(id)
    }

    /// What the operator at `i` is (nothing for a token that is no operator, or an undeclared one).
    #[inline]
    fn info(&self, i: usize) -> OpInfo {
        self.op(i)
            .map_or_else(OpInfo::default, |id| self.cx.ops.get(id))
    }

    /// The operator at `i` is a range: `..` or `..=`.
    #[inline]
    fn is_range_op(&self, i: usize) -> bool {
        self.op_is(i, self.w.dot_dot) || self.op_is(i, self.w.dot_dot_eq)
    }

    fn space_before(&self, i: usize) -> bool {
        self.t.get_token_info(self.tok(i)).has_leading_space
    }

    fn newline_before(&self, i: usize) -> bool {
        self.t.has_newline_before(self.tok(i))
    }

    /// The token at `i` is glued to the one before it.
    fn glued(&self, i: usize) -> bool {
        i < self.end && !self.space_before(i)
    }

    /// Takes the token: it becomes a child of the node being built.
    fn bump(&mut self) -> TokenIndex {
        let t = self.tok(self.pos);
        if self.pos < self.t.size() {
            self.b.token(t);
            self.pos += 1;
        }
        t
    }

    fn last(&self) -> TokenIndex {
        self.tok(self.pos.saturating_sub(1))
    }

    fn eat(&mut self, k: Tok) -> bool {
        if self.at(k) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, k: Tok, what: &str) -> bool {
        if self.eat(k) {
            return true;
        }
        self.expected(what);
        false
    }

    /// The token closing the bracket at `i`.
    fn closer(&self, i: usize) -> usize {
        self.t.get_matched_closing_token(self.tok(i)).index()
    }

    // MARK: Nodes

    fn mark(&self) -> Mark {
        self.b.start(self.tok(self.pos))
    }

    fn finish(&mut self, m: Mark, kind: K) -> NodeId {
        let last = self.last();
        let id = self.b.finish(m, kind, last);
        if let Some(&scope) = self.open_scopes.last() {
            self.in_scope(id, kind, scope);
        }
        id
    }

    // MARK: Scopes

    /// A node finished inside a body: a name records its scope, a declaration its name (`Tree::local`).
    fn in_scope(&mut self, id: NodeId, kind: K, scope: u32) {
        let name_slot = match kind {
            K::Name => {
                self.b.set_data(id, NonZeroU32::new(scope + 1).expect("not zero"));
                return;
            }
            K::Var | K::Const | K::PatBind => 1,
            K::Param | K::VariadicParam => 2,
            _ => return,
        };
        let cst = self.b.cst();
        let mut name = cst.children_of(id).iter().filter_map(|c| match c {
            CstChild::Node(n) => Some(n),
            CstChild::Token(_) => None,
        });
        let Some(mut n) = name.nth(name_slot) else { return };
        // `$T: type`: the binder's name
        if matches!(cst.node(n).kind, K::Binder | K::BakeBinder) {
            match cst.children_of(n).iter().find_map(|c| match c {
                CstChild::Node(x) => Some(x),
                CstChild::Token(_) => None,
            }) {
                Some(x) => n = x,
                None => return,
            }
        }
        if cst.node(n).kind != K::Name {
            return;
        }
        let at = cst.node(n).token.start_index();
        if !matches!(self.t.get_kind(at), Tok::Identifier | Tok::RawIdentifier) {
            return;
        }
        let name = self.t.get_identifier(at);
        self.decls.push(LocalDecl { name, node: id, scope });
    }

    /// Opens a scope inside the current one (a function opens the outermost).
    fn open_scope(&mut self) {
        let parent = self.open_scopes.last().copied();
        self.open_scopes.push(self.scopes.len() as u32);
        self.scopes.push(Scope { parent });
    }

    fn close_scope(&mut self) {
        self.open_scopes.pop();
    }

    /// A node of one token.
    fn leaf(&mut self, kind: K) -> NodeId {
        let m = self.mark();
        self.bump();
        self.finish(m, kind)
    }

    /// An absent part, so a construct's sub-nodes keep fixed slots.
    fn none(&mut self) -> NodeId {
        let m = self.mark();
        self.finish(m, K::None)
    }

    fn kind_of(&self, n: NodeId) -> K {
        self.b.cst().node(n).kind
    }

    fn sub_nodes(&self, n: NodeId) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
        self.b.cst().children_of(n).iter().filter_map(|c| match c {
            CstChild::Node(id) => Some(id),
            CstChild::Token(_) => None,
        })
    }

    /// A finished node's first own token.
    fn token_of(&self, n: NodeId) -> Option<TokenIndex> {
        self.b.cst().children_of(n).iter().find_map(|c| match c {
            CstChild::Token(t) => Some(t),
            CstChild::Node(_) => None,
        })
    }

    // MARK: Reports and recovery

    fn report(&mut self, at: usize, diag: Diag) {
        self.report_with(at, diag, |b| b);
    }

    /// The one funnel for reports (one per statement); `enrich` adds labels and help, as the IR parser's `report`.
    fn report_with<F>(&mut self, at: usize, diag: Diag, enrich: F)
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if self.quiet {
            return;
        }
        self.quiet = true;
        let at = self.tok(at.min(self.t.size() - 1));
        let converter = TokenDiagnosticConverter::new(self.t);
        let consumer = self.consumer.clone() as Arc<dyn Consumer>;
        let emitter = Emitter::with_registry(&consumer, &converter, self.cx.codes.clone());
        enrich(emitter.error(at, diag)).emit().expect("emits");
    }

    /// A form's item is not what it should be: E253, with the form's first token labelled and its usage, generated
    /// from the form's items, as the `syntax:` help (the item marked, and the forms that start the same way).
    fn form_error(&mut self, cx: FormCx, item: &Item, what: &str) {
        let found = self.found();
        let forms = self.forms;
        let spelled = forms.at(cx.form).spelling();
        let kw = self.tok(cx.kw);
        let note = AnnotatedString::builder()
            .plain("in this ")
            .code(spelled.clone())
            .build();
        let help = forms.help(cx.form, Some(item));
        self.report_with(self.pos, FormMismatch::diag(&spelled, what, &found), |b| {
            b.note_at_loc(kw, note).help(help)
        });
    }

    fn found(&self) -> String {
        match self.kind() {
            Tok::FileEnd => "the end of the file".into(),
            _ if self.at_end() => "the closing bracket".into(),
            _ => format!("`{}`", self.text(self.pos)),
        }
    }

    fn expected(&mut self, what: &str) {
        let found = self.found();
        self.report(self.pos, ExpectedToken::diag(what, &found));
    }

    /// Takes the tokens up to `to` into an `Error` node.
    fn skip_to(&mut self, to: usize) -> NodeId {
        let m = self.mark();
        while self.pos < to {
            self.bump();
        }
        self.finish(m, K::Error)
    }

    /// An `Error` node over the tokens up to where a statement can start again: a line start, a `;`, or the end of the
    /// enclosing brackets. Bracket groups are taken whole.
    fn recover(&mut self) -> NodeId {
        let first = self.pos;
        let mut to = self.pos;
        while to < self.end
            && self.kind_at(to) != Tok::Semi
            && (to == first || !self.newline_before(to))
        {
            to = if is_opening(self.kind_at(to)) {
                self.closer(to) + 1
            } else {
                to + 1
            };
        }
        self.skip_to(to.min(self.end))
    }

    /// Something the grammar can't take here: reported, and taken as an `Error` node unless it ends the construct.
    fn unexpected(&mut self, what: &str) -> NodeId {
        self.expected(what);
        let m = self.mark();
        if !self.at_end()
            && !is_closing(self.kind())
            && !self.at(Tok::Semi)
            && !self.newline_before(self.pos)
        {
            let to = if is_opening(self.kind()) {
                self.closer(self.pos) + 1
            } else {
                self.pos + 1
            };
            while self.pos < to {
                self.bump();
            }
        }
        self.finish(m, K::Error)
    }

    /// After a report where nothing was taken: takes one token, so a loop goes on.
    fn progress(&mut self, before: usize) {
        if self.pos == before && !self.at_end() {
            self.skip_to(before + 1);
        }
    }

    /// Parses inside the brackets opening at the current token, then takes the closer. What the construct didn't take
    /// becomes an `Error` node.
    fn within<R>(&mut self, free_lines: bool, f: impl FnOnce(&mut Self) -> R) -> R {
        let close = self.closer(self.pos);
        self.bump();
        let saved = (
            self.end,
            self.free_lines,
            self.no_brace,
            self.no_bar,
            self.in_form_bracket,
        );
        self.end = close;
        self.free_lines = free_lines;
        self.no_brace = false;
        self.no_bar = false;
        self.in_form_bracket = false;
        let (active, namespaces) = (self.active, self.namespaces.len());
        let r = f(self);
        // what a syntax import inside activated ends with its block
        self.active = active;
        self.namespaces.truncate(namespaces);
        if self.pos < close {
            self.expected("the closing bracket");
            self.skip_to(close);
        }
        (
            self.end,
            self.free_lines,
            self.no_brace,
            self.no_bar,
            self.in_form_bracket,
        ) = saved;
        self.bump();
        r
    }

    /// Items separated by `,`, a trailing one allowed.
    fn list(&mut self, mut item: impl FnMut(&mut Self)) {
        while !self.at_end() {
            let before = self.pos;
            item(self);
            if self.pos == before && !self.at_end() {
                self.unexpected("a list item");
                self.progress(before);
            }
            if !self.eat(Tok::Comma) {
                break;
            }
        }
    }

    /// Items separated by `,` or line ends (struct fields, enum variants, match arms).
    fn lines(&mut self, mut item: impl FnMut(&mut Self)) {
        while !self.at_end() {
            if self.eat(Tok::Comma) || self.eat(Tok::Semi) {
                continue;
            }
            let before = self.pos;
            item(self);
            if self.pos == before {
                self.unexpected("a member");
                self.progress(before);
            } else if !self.at_end()
                && !self.at(Tok::Comma)
                && !self.at(Tok::Semi)
                && !self.newline_before(self.pos)
            {
                self.report(self.pos, StatementNotEnded::diag());
                self.recover();
            }
            self.quiet = false;
        }
    }

    // MARK: The file and statements

    fn file(&mut self) {
        let m = self.mark();
        self.bump(); // the file's start
        self.statements();
        self.end = self.t.size();
        self.bump(); // its end
        self.finish(m, K::File);
    }

    /// Statements up to `self.end`.
    fn statements(&mut self) {
        while !self.at_end() {
            if self.eat(Tok::Semi) {
                continue;
            }
            let m = self.mark();
            let before = self.pos;
            self.statement();
            if self.pos == before {
                // nothing could start here: take the token, so the loop goes on
                self.unexpected("a statement");
                self.progress(before);
            }
            self.end_statement(m);
        }
    }

    /// After a statement: a `;` (which drops its value), a line end, or the end of the block.
    fn end_statement(&mut self, m: Mark) {
        if self.at(Tok::Semi) {
            self.bump();
            self.finish(m, K::Discard);
        } else if !self.at_end() && !self.newline_before(self.pos) {
            self.report(self.pos, StatementNotEnded::diag());
            self.recover();
        }
        self.quiet = false;
    }

    /// A name (or a raw name, or an operator) and `::` or `:`, or a dotted name and `::` (`fn.syntax :: ...`, a
    /// flavour in the compiler tree): a declaration.
    fn starts_declaration(&self) -> bool {
        match self.kind() {
            Tok::Identifier | Tok::RawIdentifier => {
                let end = self.dotted_name_end(self.pos);
                if end > self.pos + 1 {
                    self.kind_at(end) == Tok::ColonColon
                } else {
                    matches!(self.kind_at(end), Tok::ColonColon | Tok::Colon)
                }
            }
            Tok::Operator => self.kind_at(self.pos + 1) == Tok::ColonColon,
            _ => false,
        }
    }

    /// Past `a.b.c` (glued) starting at the name at `i`.
    fn dotted_name_end(&self, i: usize) -> usize {
        let mut j = i + 1;
        while self.kind_at(j) == Tok::Dot
            && self.glued(j)
            && matches!(self.kind_at(j + 1), Tok::Identifier | Tok::RawIdentifier)
            && self.glued(j + 1)
        {
            j += 2;
        }
        j
    }

    /// `#[`
    fn at_meta_attrs(&self) -> bool {
        self.at(Tok::Hash)
            && self.kind_at(self.pos + 1) == Tok::LBracket
            && self.glued(self.pos + 1)
    }

    fn statement(&mut self) {
        if self.starts_declaration() {
            let m = self.mark();
            self.none();
            return self.declaration(m);
        }
        if self.at(Tok::At) || self.at_meta_attrs() {
            return self.attributed_statement();
        }
        if let Some(w) = self.word_at(self.pos) {
            if w == self.w.use_ {
                self.use_();
                return;
            }
            if w == self.w.extend {
                return self.extend();
            }
            if w == self.w.defer {
                let m = self.mark();
                self.bump();
                if self.at(Tok::LBrace) {
                    self.block()
                } else {
                    self.expr()
                };
                self.finish(m, K::Defer);
                return;
            }
            // `outer@ for ...`
            if self.kind_at(self.pos + 1) == Tok::At
                && self.glued(self.pos + 1)
                && !self.glued(self.pos + 2)
            {
                let m = self.mark();
                self.leaf(K::Name);
                self.bump(); // `@`
                self.statement();
                self.finish(m, K::Labeled);
                return;
            }
        }
        // a statement or item form (`for.parallel`, `using #if`); an expression form comes through `expr`
        if self.statement_form() {
            return;
        }
        self.expr();
    }

    /// `@a #[f]` before a declaration, or one `@name(args)` standing alone (a statement directive).
    fn attributed_statement(&mut self) {
        let m = self.mark();
        let count = self.attrs();
        if self.starts_declaration() {
            return self.declaration(m);
        }
        if count == 1 && (self.at_end() || self.newline_before(self.pos) || self.at(Tok::Semi)) {
            self.finish(m, K::Directive);
            return;
        }
        self.unexpected("a declaration after its attributes");
        self.finish(m, K::Directive);
    }

    /// `@name`, `@a.b(args)` and `#[f, g(x)]`, repeated: one `Attrs` node. Returns how many. Before a declaration they
    /// may stack on lines above it; as a value (`x :: @operator(...)`, `use @compiler(x)`) they end at the line end, so
    /// the next line's attributes belong to the next declaration.
    fn attrs(&mut self) -> usize {
        self.attrs_until(false)
    }

    fn value_attrs(&mut self) -> usize {
        self.attrs_until(true)
    }

    fn attrs_until(&mut self, line_end: bool) -> usize {
        let m = self.mark();
        let mut n = 0;
        loop {
            if n > 0 && line_end && self.newline_before(self.pos) {
                break;
            }
            if self.at(Tok::At) {
                let am = self.mark();
                self.bump();
                self.path();
                if self.at(Tok::LParen) && self.glued(self.pos) {
                    self.within(true, |p| p.list(|p| p.arg()));
                }
                self.finish(am, K::Attr);
            } else if self.at_meta_attrs() {
                let am = self.mark();
                self.bump();
                self.within(true, |p| {
                    p.list(|p| {
                        p.expr();
                    })
                });
                self.finish(am, K::MetaAttrs);
            } else {
                break;
            }
            n += 1;
        }
        self.finish(m, K::Attrs);
        n
    }

    /// A name and its dots: `a.b.c` as `Member` nodes.
    fn path(&mut self) -> NodeId {
        let m = self.mark();
        let mut e = self.name("a name");
        while self.at(Tok::Dot) && self.glued(self.pos) {
            self.bump();
            self.name("a name after `.`");
            e = self.finish(m, K::Member);
        }
        e
    }

    fn name(&mut self, what: &str) -> NodeId {
        if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
            return self.leaf(K::Name);
        }
        self.unexpected(what)
    }

    /// `name :: value`, `name := value`, `name: T = value`, `name: T`, after its attributes (or a `None`) from `m`.
    fn declaration(&mut self, m: Mark) {
        if self.at(Tok::Operator) {
            self.leaf(K::Name);
        } else {
            self.path();
        }
        if self.eat(Tok::ColonColon) {
            self.none();
            self.expr();
            self.finish(m, K::Const);
            return;
        }
        self.bump(); // `:`
        if self.eat(Tok::Eq) {
            self.none();
            self.expr();
        } else {
            self.ty();
            if self.eat(Tok::Eq) {
                self.expr();
            } else {
                self.none();
            }
        }
        self.finish(m, K::Var);
    }

    /// `use a.b`, `use .x.{ y, z }`, and as a value `use @compiler(x)` (section 5).
    fn use_(&mut self) -> NodeId {
        let m = self.mark();
        let at = self.pos;
        self.bump();
        if self.at(Tok::Dot)
            && self.glued(self.pos)
            && self.word_at(self.pos + 1) == Some(self.w.syntax)
            && self.glued(self.pos + 1)
        {
            return self.use_syntax(m, at);
        }
        if self.at(Tok::At) {
            self.value_attrs();
            self.none();
            return self.finish(m, K::Use);
        }
        let pm = self.mark();
        let mut list = false;
        if self.at(Tok::Dot) {
            // relative: `.` and the first segment
            let im = self.mark();
            self.bump();
            if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) && self.glued(self.pos) {
                self.bump();
            }
            self.finish(im, K::ImplicitMember);
        } else {
            self.name("a package or module name");
        }
        while self.at(Tok::Dot) {
            if self.kind_at(self.pos + 1) == Tok::LBrace {
                self.bump();
                list = true;
                break;
            }
            self.bump();
            self.name("a module name");
            self.finish(pm, K::Member);
        }
        if list {
            let lm = self.mark();
            self.within(true, |p| {
                p.list(|p| {
                    p.name("a name to import");
                })
            });
            self.finish(lm, K::UseList);
        } else {
            self.none();
        }
        self.finish(m, K::Use)
    }

    /// `use.syntax .syntax`, `use.syntax pkg.module` (section 6): the module's forms are active from here to the end of
    /// the block. Its parse waited for the module's grammar (the file's syntax imports are found before it is parsed).
    fn use_syntax(&mut self, m: Mark, at: usize) -> NodeId {
        self.bump(); // `.`
        self.bump(); // `syntax`
        let path_at = self.pos;
        let pm = self.mark();
        if self.at(Tok::Dot) {
            // relative: `.` and the module, one leaf as in a plain `use`
            let im = self.mark();
            self.bump();
            if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) && self.glued(self.pos) {
                self.bump();
            } else {
                self.expected("a module name after `.`");
            }
            self.finish(im, K::ImplicitMember);
        } else {
            self.name("a package name");
        }
        while self.at(Tok::Dot) && self.glued(self.pos) {
            self.bump();
            self.name("a module name");
            self.finish(pm, K::Member);
        }
        // `tensor :: use.syntax lib.tensor`: the forms are used as `tensor.for ...`, never unqualified
        let namespace = (at >= 2 && self.kind_at(at - 1) == Tok::ColonColon)
            .then(|| self.word_at(at - 2))
            .flatten();
        match self.forms.import_at(at) {
            Some(Some(group)) => match namespace {
                Some(name) => self.namespaces.push((name, group)),
                None => self.active |= 1 << group,
            },
            _ => {
                let path: String = (path_at..self.pos).map(|i| self.text(i)).collect();
                self.report(path_at, UnknownSyntaxModule::diag(&path));
            }
        }
        self.finish(m, K::UseSyntax)
    }

    /// `extend T: Trait where c { items }`
    fn extend(&mut self) {
        let m = self.mark();
        self.bump();
        self.ty();
        if self.eat(Tok::Colon) {
            self.ty()
        } else {
            self.none()
        };
        self.where_();
        if self.at(Tok::LBrace) {
            self.within(false, |p| p.statements());
        } else {
            self.unexpected("`{` and the extension's members");
        }
        self.finish(m, K::Extend);
    }

    /// `where c`, or a `None`.
    fn where_(&mut self) -> NodeId {
        if self.at_word(self.w.where_) {
            let m = self.mark();
            self.bump();
            let saved = std::mem::replace(&mut self.no_brace, true);
            pratt::expr_bp(self, &Expr, NO_ASSIGN);
            self.no_brace = saved;
            return self.finish(m, K::Where);
        }
        self.none()
    }

    // MARK: Expressions

    fn expr(&mut self) -> NodeId {
        pratt::expr_bp(self, &Expr, 0)
    }

    /// The expression goes on at the token at `i` (section 44).
    fn continues(&self, i: usize) -> bool {
        if i >= self.end {
            return false;
        }
        if self.free_lines || !self.newline_before(i) {
            return true;
        }
        match self.kind_at(i) {
            // a method chain
            Tok::Dot => true,
            // an operator that is infix by its spaces, unless it names a declaration (`- :: @operator(...)`)
            Tok::Operator => {
                self.fixity(i) == Fixity::Infix && self.kind_at(i + 1) != Tok::ColonColon
            }
            _ => false,
        }
    }

    /// Section 22: bound on the left if no space before it and the token before is not an opener or separator; bound on
    /// the right likewise. Unbound left and bound right is prefix, the reverse postfix, otherwise infix.
    fn fixity(&self, i: usize) -> Fixity {
        let separator = |k: Tok| matches!(k, Tok::Comma | Tok::Semi | Tok::Colon | Tok::ColonColon);
        let prev = if i == 0 {
            Tok::FileStart
        } else {
            self.kind_at(i - 1)
        };
        let left = !self.space_before(i)
            && !is_opening(prev)
            && !separator(prev)
            && prev != Tok::FileStart;
        let next = i + 1;
        let right = next < self.end
            && !self.space_before(next)
            && !is_closing(self.kind_at(next))
            && !separator(self.kind_at(next));
        match (left, right) {
            (false, true) => Fixity::Prefix,
            (true, false) => Fixity::Postfix,
            _ => Fixity::Infix,
        }
    }

    /// Whether the token at `i` can start an expression.
    fn starts_expr(&self, i: usize) -> bool {
        if i >= self.end {
            return false;
        }
        match self.kind_at(i) {
            Tok::Identifier => self.word_at(i) != Some(self.w.else_),
            Tok::RawIdentifier
            | Tok::IntLiteral
            | Tok::RealLiteral
            | Tok::StringLiteral
            | Tok::CharLiteral
            | Tok::TrueLiteral
            | Tok::FalseLiteral
            | Tok::FormatBegin
            | Tok::LParen
            | Tok::LBracket
            | Tok::LBrace
            | Tok::Dot
            | Tok::Dollar
            | Tok::At
            | Tok::Hash => true,
            Tok::Operator => self.info(i).prefix,
            _ => false,
        }
    }

    /// `{` after a call's `)`: its trailing closure, unless in a head where `{` is the body.
    fn trailing_closure_here(&self) -> bool {
        self.at(Tok::LBrace)
            && !self.no_brace
            && (self.free_lines || !self.newline_before(self.pos))
    }

    /// A trailing closure goes after a name or member (`xs.sort { ... }`).
    fn takes_trailing_closure(&self, e: NodeId) -> bool {
        matches!(self.kind_of(e), K::Name | K::Member)
    }

    /// `T { a = 1 }`: after a type-like name (PascalCase), a `{` whose first tokens read as fields. Otherwise the `{` is
    /// a trailing closure.
    fn looks_like_struct_literal(&self, e: NodeId) -> bool {
        self.is_type_name(e) && self.fields_follow()
    }

    /// A name, path or call whose last name is PascalCase (section 2's naming: types are PascalCase).
    fn is_type_name(&self, e: NodeId) -> bool {
        let mut n = e;
        // the callee of `T(args)`, then the last name of a path
        if self.kind_of(n) == K::Call {
            n = self.sub_nodes(n).next().expect("a callee");
        }
        if self.kind_of(n) == K::Member {
            n = self.sub_nodes(n).next_back().expect("a member name");
        }
        self.kind_of(n) == K::Name
            && self.token_of(n).is_some_and(|t| {
                self.t
                    .get_token_text(t)
                    .starts_with(|c: char| c.is_ascii_uppercase())
            })
    }

    /// At a `{` whose first tokens read as fields: `a =`, `a,`, `a }`, `..base`, or `}`.
    fn fields_follow(&self) -> bool {
        let i = self.pos + 1;
        match self.kind_at(i) {
            Tok::RBrace => true,
            Tok::Operator => self.op_is(i, self.w.dot_dot),
            Tok::Identifier | Tok::RawIdentifier => {
                matches!(self.kind_at(i + 1), Tok::Eq | Tok::Comma | Tok::RBrace)
            }
            _ => false,
        }
    }

    /// `a = 1`, `a`, or `..base` (Rust's struct update: the fields not written are the base's) in a struct literal.
    fn field_init(&mut self) {
        let m = self.mark();
        if self.op_is(self.pos, self.w.dot_dot) {
            self.bump();
            self.expr();
            self.finish(m, K::StructBase);
            // the base comes last: a field after it would read as overriding it, which it doesn't
            if self.at(Tok::Comma) && self.pos + 1 < self.end && self.kind_at(self.pos + 1) != Tok::RBrace {
                self.report(self.pos + 1, StructBaseNotLast::diag());
            }
            return;
        }
        self.name("a field name");
        if self.eat(Tok::Eq) {
            self.expr();
        } else {
            self.none();
        }
        self.finish(m, K::FieldInit);
    }

    /// One argument: `value`, `name = value`, a hole (`_`, `name = _`), the rest left open (`..`) or a spread (`...xs`).
    fn arg(&mut self) {
        // the argument ends after one token: at a `,` or the list's end
        let alone = |p: &Self, i: usize| i >= p.end || p.kind_at(i) == Tok::Comma;
        if self.op_is(self.pos, self.w.dot_dot) && alone(self, self.pos + 1) {
            self.leaf(K::Rest);
        } else if self.op_is(self.pos, self.w.ellipsis) && self.glued(self.pos + 1) {
            let m = self.mark();
            self.bump();
            self.expr();
            self.finish(m, K::Spread);
        } else if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
            && self.kind_at(self.pos + 1) == Tok::Eq
        {
            let m = self.mark();
            self.leaf(K::Name);
            self.bump();
            self.arg_value(alone);
            self.finish(m, K::NamedArg);
        } else {
            self.arg_value(alone);
        }
    }

    /// An argument's value: a hole when it is `_` alone.
    fn arg_value(&mut self, alone: impl Fn(&Self, usize) -> bool) {
        if self.at_word(self.w.wildcard) && alone(self, self.pos + 1) {
            self.leaf(K::Hole);
        } else {
            self.expr();
        }
    }

    fn primary(&mut self) -> NodeId {
        let i = self.pos;
        if let Some(form) = self.form(&[Category::Expr]) {
            return form;
        }
        match self.kind() {
            Tok::Identifier => {
                let w = self.word_at(i).expect("an identifier");
                if w == self.w.fn_ {
                    return self.fn_();
                }
                if w == self.w.struct_ {
                    return self.record(K::Struct);
                }
                if w == self.w.union_ {
                    return self.record(K::Union);
                }
                if w == self.w.enum_ {
                    return self.enum_();
                }
                if w == self.w.trait_ {
                    return self.trait_();
                }
                if w == self.w.use_ {
                    return self.use_();
                }
                if w == self.w.unsafe_ && self.kind_at(i + 1) == Tok::LBrace {
                    let m = self.mark();
                    self.bump();
                    self.block();
                    return self.finish(m, K::Unsafe);
                }
                if w == self.w.return_ {
                    let m = self.mark();
                    self.bump();
                    self.optional_value();
                    return self.finish(m, K::Return);
                }
                if w == self.w.break_ || w == self.w.continue_ {
                    let m = self.mark();
                    self.bump();
                    if self.at(Tok::At) && self.glued(self.pos) {
                        self.bump();
                        self.name("a label");
                    } else {
                        self.none();
                    }
                    if w == self.w.break_ {
                        self.optional_value();
                        return self.finish(m, K::Break);
                    }
                    return self.finish(m, K::Continue);
                }
                if w == self.w.move_ && self.kind_at(i + 1) == Tok::LBrace {
                    // `move` makes the block or closure one that owns its captures
                    let m = self.mark();
                    self.bump();
                    self.brace_expr();
                    return self.finish(m, K::MoveClosure);
                }
                if w == self.w.some {
                    return self.ty();
                }
                self.leaf(K::Name)
            }
            Tok::RawIdentifier => self.leaf(K::Name),
            Tok::IntLiteral => self.leaf(K::Int),
            Tok::RealLiteral => self.leaf(K::Real),
            Tok::StringLiteral => self.leaf(K::Str),
            Tok::CharLiteral => self.leaf(K::Char),
            Tok::TrueLiteral | Tok::FalseLiteral => self.leaf(K::Bool),
            Tok::FormatBegin => self.interp(),
            Tok::LParen => self.paren(),
            Tok::LBracket => self.bracket(),
            Tok::LBrace => self.brace_expr(),
            Tok::Dot => {
                let m = self.mark();
                self.bump();
                if self.at(Tok::LBrace) && self.glued(self.pos) {
                    self.within(true, |p| p.list(|p| p.field_init()));
                    return self.finish(m, K::ImplicitStruct);
                }
                if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
                    self.bump();
                    return self.finish(m, K::ImplicitMember);
                }
                self.expected("a member name or `{` after `.`");
                self.finish(m, K::Error)
            }
            Tok::Dollar => {
                if self.kind_at(i + 1) == Tok::IntLiteral && self.glued(i + 1) {
                    let m = self.mark();
                    self.bump();
                    self.bump();
                    return self.finish(m, K::PositionalParam);
                }
                self.binder()
            }
            Tok::At => {
                let m = self.mark();
                let count = self.value_attrs();
                if let Some(w) = self.word_at(self.pos)
                    && [
                        self.w.struct_,
                        self.w.enum_,
                        self.w.union_,
                        self.w.trait_,
                        self.w.fn_,
                    ]
                    .contains(&w)
                {
                    self.primary();
                    return self.finish(m, K::Attributed);
                }
                if count != 1 {
                    self.expected("one directive");
                }
                self.finish(m, K::Directive)
            }
            Tok::Hash if self.glued(i + 1) => self.hash(),
            _ => self.unexpected("an expression"),
        }
    }

    /// The value of `return` or `break`: only from the same line (section 44, rule 5).
    fn optional_value(&mut self) {
        if self.starts_expr(self.pos) && (self.free_lines || !self.newline_before(self.pos)) {
            self.expr();
        } else {
            self.none();
        }
    }

    /// `#if`, `#for`, `#match`, `#run e`, `#(e)`, `#{ }`, `#name`
    fn hash(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        match self.kind() {
            Tok::LParen => {
                self.within(true, |p| {
                    p.expr();
                });
                self.finish(m, K::Eval)
            }
            Tok::LBrace => {
                self.block();
                self.finish(m, K::Quote)
            }
            Tok::Identifier => {
                let w = self.word_at(self.pos).expect("a word");
                if w == self.w.run {
                    self.bump();
                    self.expr();
                    return self.finish(m, K::Run);
                }
                self.bump();
                self.finish(m, K::HashName)
            }
            _ => {
                self.expected("a compile-time construct after `#`");
                self.finish(m, K::Error)
            }
        }
    }

    /// `"text {x} more"`
    fn interp(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        loop {
            match self.kind() {
                Tok::FormatText => {
                    self.leaf(K::InterpText);
                }
                Tok::LBrace => self.placeholder(),
                Tok::FormatEnd => {
                    self.bump();
                    break;
                }
                // the lexer reported a string that never ended
                _ => break,
            }
        }
        self.finish(m, K::Interp)
    }

    /// `{x}`, `{x=}`, `{x:spec}`
    fn placeholder(&mut self) {
        let m = self.mark();
        self.within(true, |p| {
            pratt::expr_bp(p, &Expr, NO_ASSIGN);
            p.eat(Tok::Eq);
            if p.eat(Tok::Colon) {
                let sm = p.mark();
                while !p.at_end() {
                    match p.kind() {
                        Tok::FormatSpec => {
                            p.leaf(K::SpecText);
                        }
                        Tok::LBrace => {
                            p.within(true, |p| {
                                p.expr();
                            });
                        }
                        _ => {
                            p.unexpected("a format spec");
                            break;
                        }
                    }
                }
                p.finish(sm, K::FormatSpec);
            } else {
                p.none();
            }
        });
        self.finish(m, K::Placeholder);
    }

    /// `(e)`, `(a, b)`, `()`
    fn paren(&mut self) -> NodeId {
        let m = self.mark();
        if self.closer(self.pos) == self.pos + 1 {
            self.bump();
            self.bump();
            return self.finish(m, K::Unit);
        }
        let mut count = 0;
        let mut trailing = false;
        let mut names = TupleNames::default();
        self.within(true, |p| {
            while !p.at_end() {
                let at = p.pos;
                let named = p.tuple_element();
                names.element(p, at, named);
                count += 1;
                trailing = p.eat(Tok::Comma);
                if !trailing {
                    break;
                }
            }
        });
        // a name makes one element a tuple: `(x = 1)`, `(x: i32)`
        let tuple = count != 1 || trailing || names.named;
        self.finish(m, if tuple { K::Tuple } else { K::Paren })
    }

    /// One element of `( )`: `x = e` (a named tuple), `x: T` (a named tuple type) or `e`. Says whether it was named.
    fn tuple_element(&mut self) -> bool {
        if !matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
            self.expr();
            return false;
        }
        match self.kind_at(self.pos + 1) {
            Tok::Eq => {
                let m = self.mark();
                self.leaf(K::Name);
                self.bump();
                self.expr();
                self.finish(m, K::NamedArg);
                true
            }
            Tok::Colon => {
                let m = self.mark();
                self.leaf(K::Name);
                self.bump();
                self.ty();
                self.finish(m, K::TupleField);
                true
            }
            _ => {
                self.expr();
                false
            }
        }
    }

    /// `[a, b]`, `[k: v]`, `[:]`
    fn bracket(&mut self) -> NodeId {
        let m = self.mark();
        let mut dict = false;
        self.within(true, |p| {
            if p.at(Tok::Colon) {
                p.bump();
                dict = true;
                return;
            }
            p.list(|p| {
                let em = p.mark();
                p.expr();
                if p.eat(Tok::Colon) {
                    p.expr();
                    p.finish(em, K::Entry);
                    dict = true;
                }
            })
        });
        self.finish(m, if dict { K::Dict } else { K::Array })
    }

    /// `{ statements }` or `{ |params| statements }`
    fn brace_expr(&mut self) -> NodeId {
        let next = self.pos + 1;
        if self.op_is(next, self.w.bar) || self.op_is(next, self.w.bar_bar) {
            return self.closure();
        }
        self.block()
    }

    fn block(&mut self) -> NodeId {
        self.block_of(false)
    }

    /// A block of items (`.itemBlock`: the branches of `using #if` at item level).
    fn item_block(&mut self) -> NodeId {
        self.block_of(true)
    }

    fn block_of(&mut self, items: bool) -> NodeId {
        if !self.at(Tok::LBrace) {
            return self.unexpected("`{`");
        }
        let m = self.mark();
        let saved = std::mem::replace(&mut self.items, items);
        self.open_scope();
        self.within(false, |p| p.statements());
        self.close_scope();
        self.items = saved;
        self.finish(m, K::Block)
    }

    /// `{ |a, b: T, name = local| -> R  statements }`
    fn closure(&mut self) -> NodeId {
        let m = self.mark();
        let saved = std::mem::replace(&mut self.items, false);
        self.open_scope();
        self.within(false, |p| {
            p.closure_params();
            if p.eat(Tok::Arrow) {
                p.ty();
            } else {
                p.none();
            }
            let bm = p.mark();
            p.statements();
            p.finish(bm, K::Block);
        });
        self.close_scope();
        self.items = saved;
        self.finish(m, K::Closure)
    }

    /// `|a, b|` or `||`
    fn closure_params(&mut self) {
        let m = self.mark();
        if self.op_is(self.pos, self.w.bar_bar) {
            self.bump();
            self.finish(m, K::ClosureParams);
            return;
        }
        self.bump();
        let saved = (self.no_bar, self.free_lines);
        self.no_bar = true;
        self.free_lines = true;
        while !self.at_end() && !self.op_is(self.pos, self.w.bar) {
            let pm = self.mark();
            if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
                && self.kind_at(self.pos + 1) == Tok::Eq
            {
                // `name = local`
                self.name("a parameter name");
                self.bump();
                self.none();
                self.name("a local name");
            } else {
                self.pattern_one();
                if self.eat(Tok::Colon) {
                    self.ty()
                } else {
                    self.none()
                };
                self.none();
            }
            self.finish(pm, K::ClosureParam);
            if !self.eat(Tok::Comma) {
                break;
            }
        }
        (self.no_bar, self.free_lines) = saved;
        if self.op_is(self.pos, self.w.bar) {
            self.bump();
        } else {
            self.expected("`|` after the closure's parameters");
        }
        self.finish(m, K::ClosureParams);
    }

    // MARK: Forms

    /// The entry form of one of `cats` starting at the cursor, matched and built; `None`, with nothing taken, when no
    /// form starts here. The candidates are the forms whose first token is here (one indexed lookup); the one whose
    /// leading tokens all match and whose first capture can start here wins (section 9's specificity: more leading
    /// tokens, then a token, a block, any other capture), and a tie goes to the category listed first.
    /// The form of one of `cats` at the cursor, matched; `None`, with nothing taken, when none starts here. An operand
    /// first takes the expression form its statement already chose here, so a statement's forms are ranked once.
    #[inline(always)]
    fn form(&mut self, cats: &[Category]) -> Option<NodeId> {
        if self.chosen.is_none() && self.no_form_here() {
            return None;
        }
        self.form_slow(cats)
    }

    /// Nothing can start a form here: no expression form was chosen, no namespaced import is in scope, and no form
    /// starts with this token (two bit tests). The common case, so it is inline and makes no call.
    #[inline(always)]
    fn no_form_here(&self) -> bool {
        if !self.namespaces.is_empty() {
            return false;
        }
        let kind = self.kind();
        if !self.forms.may_start(kind) {
            return true;
        }
        matches!(kind, Tok::Identifier | Tok::Operator)
            && !self
                .forms
                .may_start_word(self.t.get_identifier(self.tok(self.pos)))
    }

    #[inline(never)]
    fn form_slow(&mut self, cats: &[Category]) -> Option<NodeId> {
        if let Some((at, f)) = self.chosen.take()
            && at == self.pos
        {
            return Some(self.match_form(
                f,
                FormCx {
                    form: f,
                    kw: self.pos,
                },
            ));
        }
        if let Some(n) = self.namespaced(cats) {
            return Some(n);
        }
        let (f, _) = self.best_form(cats)?;
        Some(self.match_form(
            f,
            FormCx {
                form: f,
                kw: self.pos,
            },
        ))
    }

    /// At a statement's start: a statement or item form is matched here; an expression form is chosen and left for the
    /// operand that starts the statement's expression (so postfix and infix operators still apply to it).
    #[inline(always)]
    fn statement_form(&mut self) -> bool {
        !self.no_form_here() && self.statement_form_slow()
    }

    #[inline(never)]
    fn statement_form_slow(&mut self) -> bool {
        let cats = if self.items {
            [Category::Item, Category::Stmt, Category::Expr]
        } else {
            [Category::Stmt, Category::Item, Category::Expr]
        };
        if self.namespaced(&cats).is_some() {
            return true;
        }
        match self.best_form(&cats) {
            Some((f, Category::Expr)) => {
                self.chosen = Some((self.pos, f));
                false
            }
            Some((f, _)) => {
                self.match_form(
                    f,
                    FormCx {
                        form: f,
                        kw: self.pos,
                    },
                );
                true
            }
            None => false,
        }
    }

    /// The best form of one of `cats` starting at the cursor, and its category. The common case, a token no form
    /// starts with, is two bit tests and no call.
    #[inline]
    fn best_form(&mut self, cats: &[Category]) -> Option<(usize, Category)> {
        let kind = self.kind();
        if !self.forms.may_start(kind) {
            return None;
        }
        let id = matches!(kind, Tok::Identifier | Tok::Operator)
            .then(|| self.t.get_identifier(self.tok(self.pos)));
        if id.is_some_and(|id| !self.forms.may_start_word(id)) {
            return None;
        }
        self.form_at(kind, id, cats)
    }

    /// A namespaced form at the cursor, matched (`tensor.for ...`): only when a namespaced import is in scope.
    #[inline]
    fn namespaced(&mut self, cats: &[Category]) -> Option<NodeId> {
        if self.namespaces.is_empty() || self.kind() != Tok::Identifier {
            return None;
        }
        self.namespaced_form(cats)
    }

    /// `tensor.for x in ...`: a form of a namespaced import, after its name and a glued `.`. The name and the `.` are the
    /// form node's first tokens.
    fn namespaced_form(&mut self, cats: &[Category]) -> Option<NodeId> {
        let at = self.pos + 2;
        if !(self.kind_at(self.pos + 1) == Tok::Dot && self.glued(self.pos + 1) && self.glued(at)) {
            return None;
        }
        let name = self.word_at(self.pos)?;
        let group = self.namespaces.iter().rev().find(|(n, _)| *n == name)?.1;
        let forms = self.forms;
        let kind = self.kind_at(at);
        let id = matches!(kind, Tok::Identifier | Tok::Operator)
            .then(|| self.t.get_identifier(self.tok(at)));
        let mut best: Option<(usize, (usize, u8), usize)> = None;
        for &f in forms.starting(kind, id).0 {
            let form = forms.at(f);
            if form.group != group {
                continue;
            }
            let Some(c) = cats.iter().position(|&c| Some(c) == form.category) else {
                continue;
            };
            let Some(rank) = self.start_rank(form, at) else {
                continue;
            };
            if best.is_none_or(|(_, r, bc)| rank > r || (rank == r && c < bc)) {
                best = Some((f, rank, c));
            }
        }
        let (f, _, _) = best?;
        let m = self.mark();
        let cx = FormCx {
            form: f,
            kw: self.pos,
        };
        self.bump(); // the namespace
        self.bump(); // `.`
        Some(self.run_form(m, f, cx))
    }

    fn form_at(
        &mut self,
        kind: Tok,
        id: Option<IdentifierId>,
        cats: &[Category],
    ) -> Option<(usize, Category)> {
        let forms = self.forms;
        let (list, in_list) = forms.starting(kind, id);
        let wanted = cats.iter().fold(0u8, |m, &c| m | 1 << c as u8);
        if in_list & wanted == 0 {
            return None;
        }
        let mut best: Option<(usize, (usize, u8), usize)> = None;
        for &f in list {
            let form = forms.at(f);
            if self.active & (1 << form.group) == 0 {
                continue;
            }
            let Some(c) = cats.iter().position(|&c| Some(c) == form.category) else {
                continue;
            };
            let Some(rank) = self.start_rank_from(form, self.pos, 1) else {
                continue;
            };
            if best.is_none_or(|(_, r, bc)| rank > r || (rank == r && c < bc)) {
                best = Some((f, rank, c));
            }
        }
        best.map(|(f, _, c)| (f, cats[c]))
    }

    /// Whether `items` start at `at`: how many leading tokens matched, and how specifically the first capture after
    /// them can start (0: it can't, but the tokens commit to the form). `None` when a leading token doesn't match.
    #[inline]
    fn start_rank(&self, form: &Form, at: usize) -> Option<(usize, u8)> {
        self.start_rank_from(form, at, 0)
    }

    /// `start_rank`, with the leading tokens before the `from`-th known to match (a candidate found by its first).
    #[inline]
    fn start_rank_from(&self, form: &Form, at: usize, from: usize) -> Option<(usize, u8)> {
        if !self.leads_match(form, at, from) {
            return None;
        }
        let n = form.plan.lead.len();
        let rank = match form.plan.first_cap {
            Some(c) => self
                .start_at(form.plan.cap_start, &form.items[c], at + n)
                .unwrap_or(0),
            None => 3,
        };
        Some((n, rank))
    }

    /// The form's leading tokens, from the `from`-th, are at `at`.
    #[inline(always)]
    fn leads_match(&self, form: &Form, at: usize, from: usize) -> bool {
        form.plan
            .lead
            .iter()
            .enumerate()
            .skip(from)
            .all(|(n, lead)| {
                let i = at + n;
                self.kind_at(i) == lead.kind
                    && (lead.id.is_none() || Some(self.t.get_identifier(self.tok(i))) == lead.id)
                    && (!lead.glued || self.glued(i))
            })
    }

    /// How specifically something starting as `start` starts at `at` (`item` holds its kind, for the slow way).
    #[inline]
    fn start_at(&self, start: Start, item: &Item, at: usize) -> Option<u8> {
        match start {
            Start::Leaf(leaf) => self.leaf_rank(leaf, at),
            Start::Lead(f) => self
                .leads_match(self.forms.at(f as usize), at, 0)
                .then_some(3),
            Start::Slow => match item {
                Item::Cap(_, k) => self.kind_rank(k, at),
                _ => None,
            },
        }
    }

    /// How specifically `kind` can start at `at` (a token or a sub-form's leading tokens 3, a block 2, any other
    /// capture 1), or `None`.
    fn kind_rank(&self, kind: &Kind, at: usize) -> Option<u8> {
        match kind {
            Kind::Leaf(leaf) => self.leaf_rank(*leaf, at),
            Kind::Form(f) => {
                let form = self.forms.at(*f);
                match form.plan.start {
                    Start::Lead(_) => self.leads_match(form, at, 0).then_some(3),
                    Start::Leaf(leaf) => self.leaf_rank(leaf, at),
                    Start::Slow => match self.start_rank(form, at)? {
                        (0, 0) => None,
                        (0, r) => Some(r),
                        _ => Some(3),
                    },
                }
            }
            Kind::Opt(k) | Kind::Many(k, _) | Kind::AtLeastOne(k, _) => self.kind_rank(k, at),
            Kind::OneOf(ks) => ks.iter().filter_map(|k| self.kind_rank(k, at)).max(),
        }
    }

    fn leaf_rank(&self, leaf: Leaf, at: usize) -> Option<u8> {
        let k = self.kind_at(at);
        let ok = match leaf {
            Leaf::Block | Leaf::ItemBlock => return (k == Tok::LBrace).then_some(2),
            Leaf::IrRegion => return matches!(k, Tok::IrSnippetBegin | Tok::IrFnBegin).then_some(2),
            Leaf::Ssa => return self.at_ssa(at).then_some(2),
            Leaf::Iden => return matches!(k, Tok::Identifier | Tok::RawIdentifier).then_some(2),
            Leaf::Literal | Leaf::String => {
                return matches!(
                    k,
                    Tok::IntLiteral
                        | Tok::RealLiteral
                        | Tok::StringLiteral
                        | Tok::CharLiteral
                        | Tok::TrueLiteral
                        | Tok::FalseLiteral
                        | Tok::FormatBegin
                )
                .then_some(2);
            }
            // in a form, a `{` after an expression or a pattern is the form's (a body)
            Leaf::Expr | Leaf::Type | Leaf::Pat | Leaf::Other => {
                k != Tok::LBrace && self.starts_expr(at)
            }
            Leaf::Stmt | Leaf::Token => at < self.end && !is_closing(k) && k != Tok::Semi,
        };
        ok.then_some(1)
    }

    /// The form `f` at the cursor (ranked here by the caller): its node, its data the form.
    fn match_form(&mut self, f: usize, cx: FormCx) -> NodeId {
        let m = self.mark();
        self.run_form(m, f, cx)
    }

    /// Runs the form's compiled program (`forms.rs`, `Op`) in one loop: the nodes it opens, the brackets it enters and
    /// where each repeated element started are on explicit stacks, so matching never recurses. Its node is opened at
    /// `m` (before a namespace's tokens, or at the form).
    fn run_form(&mut self, m: Mark, f: usize, cx: FormCx) -> NodeId {
        let forms = self.forms;
        let form = forms.at(f);
        let (prog, choices, parts) = (&form.plan.prog, &form.plan.choices, &form.plan.parts);
        let item = |at: ItemRef| &forms.at(at.form as usize).items[at.item as usize];
        let mut first = Some(m);
        let mut nodes: SmallVec<[Mark; 8]> = SmallVec::new();
        let mut brackets: SmallVec<[(usize, Saved); 2]> = SmallVec::new();
        let mut starts: SmallVec<[usize; 4]> = SmallVec::new();
        let mut last = None;
        let mut pc = 0;
        while let Some(op) = prog.get(pc) {
            pc += 1;
            // by reference: an op is read field by field, never copied whole
            match *op {
                Op::Open(_) => {
                    let m = first.take().unwrap_or_else(|| self.mark());
                    // inside a body, an entry form is a scope: a `for` clause's binding is its body's
                    if nodes.is_empty() && !self.open_scopes.is_empty() {
                        self.open_scope();
                    }
                    nodes.push(m);
                }
                Op::Close(g) => {
                    let m = nodes.pop().expect("an open node");
                    if nodes.is_empty() && !self.open_scopes.is_empty() {
                        self.close_scope();
                    }
                    let id = self.finish(m, K::Form);
                    self.b
                        .set_data(id, NonZeroU32::new(g + 1).expect("not zero"));
                    last = Some(id);
                }
                Op::CloseList => {
                    let m = nodes.pop().expect("an open list");
                    self.finish(m, K::List);
                }
                Op::NoneNode => {
                    self.none();
                }
                Op::Tok {
                    kind,
                    id,
                    glued,
                    at,
                } => {
                    if self.token_is(kind, id, glued) {
                        self.bump();
                    } else {
                        self.form_token_error(cx, item(at));
                    }
                }
                Op::Enter {
                    kind,
                    id,
                    glued,
                    at,
                    fail,
                } => {
                    if !self.token_is(kind, id, glued) {
                        self.form_token_error(cx, item(at));
                        pc = fail as usize;
                        continue;
                    }
                    let close = self.closer(self.pos);
                    self.bump();
                    let saved = (
                        self.end,
                        self.free_lines,
                        self.no_brace,
                        self.no_bar,
                        self.in_form_bracket,
                    );
                    self.end = close;
                    self.free_lines = kind != Tok::LBrace;
                    self.no_brace = false;
                    self.no_bar = false;
                    self.in_form_bracket = true;
                    brackets.push((close, saved));
                }
                Op::Leave { at } => {
                    if let Some((close, saved)) = brackets.pop() {
                        if self.pos < close {
                            self.form_token_error(cx, item(at));
                            self.skip_to(close);
                        }
                        (
                            self.end,
                            self.free_lines,
                            self.no_brace,
                            self.no_bar,
                            self.in_form_bracket,
                        ) = saved;
                        self.bump();
                    }
                }
                Op::Leaf { leaf, at, check } => {
                    if check && self.leaf_rank(leaf, self.pos).is_none() {
                        self.form_error(cx, item(at), leaf.what());
                    }
                    self.leaf_node(leaf);
                }
                Op::Opt { part, skip } => {
                    let p = &parts[part as usize];
                    if !self.part_starts(p.start, p.first, item(p.at)) {
                        self.none();
                        pc = skip as usize;
                    }
                }
                Op::List { part, some, empty } => {
                    let m = self.mark();
                    let p = &parts[part as usize];
                    if !some && !self.part_starts(p.start, p.first, item(p.at)) {
                        // an empty `.many`: its node, and past the loop
                        self.finish(m, K::List);
                        pc = empty as usize;
                    } else {
                        nodes.push(m);
                        starts.push(self.pos);
                    }
                }
                Op::Next {
                    sep,
                    part,
                    body,
                    exit,
                } => {
                    let before = starts.pop().expect("an element's start");
                    if self.in_form_bracket {
                        // one report per element, as for the members of a block
                        self.quiet = false;
                    }
                    let goes_on = self.pos != before
                        && match sep {
                            None => true,
                            Some((kind, id)) if self.token_is(kind, id, false) => {
                                self.bump();
                                true
                            }
                            // the separator may be left out only after an element that ends in `}` (section 37)
                            Some(_) => self.t.get_kind(self.tok(self.pos - 1)) == Tok::RBrace,
                        };
                    let p = &parts[part as usize];
                    if goes_on && self.part_starts(p.start, p.first, item(p.at)) {
                        starts.push(self.pos);
                        pc = body as usize;
                    } else {
                        pc = exit as usize;
                    }
                }
                Op::Jump(to) => pc = to as usize,
                Op::End => break,
                Op::Choose { first, count, at } => {
                    let alternatives = &choices[first as usize..first as usize + count as usize];
                    let mut best: Option<(u8, u32)> = None;
                    for &(start, to) in alternatives {
                        if let Some(r) = self.start_at(start, item(at), self.pos)
                            && best.is_none_or(|(b, _)| r > b)
                        {
                            best = Some((r, to));
                        }
                    }
                    pc = match best {
                        Some((_, to)) => to,
                        None => {
                            let what = match alternatives.first().map(|a| a.0) {
                                Some(Start::Leaf(l)) => l.what(),
                                _ => "an expression",
                            };
                            self.form_error(cx, item(at), what);
                            alternatives[0].1
                        }
                    } as usize;
                }
            }
        }
        // a bracket the form opened and never closes (its closer is missing from the items)
        while let Some((close, saved)) = brackets.pop() {
            if self.pos < close {
                self.skip_to(close);
            }
            (
                self.end,
                self.free_lines,
                self.no_brace,
                self.no_bar,
                self.in_form_bracket,
            ) = saved;
            self.bump();
        }
        last.expect("an entry form builds its node")
    }

    /// An optional or repeated part starts at the cursor: its first token first (one compare, the common miss), then
    /// how it starts.
    #[inline(always)]
    fn part_starts(
        &self,
        start: Start,
        first: Option<(Tok, Option<IdentifierId>)>,
        item: &Item,
    ) -> bool {
        if let Some((kind, id)) = first
            && !self.token_is(kind, id, false)
        {
            return false;
        }
        !self.at_end() && self.start_at(start, item, self.pos).is_some()
    }

    /// The token at the cursor is `kind` (spelled `id`), glued to the one before when asked.
    #[inline(always)]
    fn token_is(&self, kind: Tok, id: Option<IdentifierId>, glued: bool) -> bool {
        self.kind() == kind
            && (id.is_none() || Some(self.t.get_identifier(self.tok(self.pos))) == id)
            && (!glued || self.glued(self.pos))
    }

    fn form_token_error(&mut self, cx: FormCx, item: &Item) {
        let text = match item {
            Item::Tok(p) => format!("`{}`", p.text),
            _ => "a token".to_string(),
        };
        self.form_error(cx, item, &text);
    }

    /// A builtin leaf at the cursor: one node.
    fn leaf_node(&mut self, leaf: Leaf) -> NodeId {
        match leaf {
            // inside the brackets a form opened, an expression is a whole one; elsewhere a `{` ends it (the body)
            Leaf::Expr | Leaf::Other if self.in_form_bracket => self.expr(),
            Leaf::Expr | Leaf::Other => self.head(),
            Leaf::Type => self.ty(),
            Leaf::Pat => self.pattern(),
            Leaf::Block => self.block(),
            Leaf::Ssa => self.ssa(),
            Leaf::IrRegion => self.ir_region(),
            Leaf::ItemBlock => self.item_block(),
            Leaf::Stmt => {
                let before = self.pos;
                self.statement();
                if self.pos == before {
                    self.none()
                } else {
                    self.b.last_node()
                }
            }
            Leaf::Iden => self.name("a name"),
            Leaf::Literal | Leaf::String => self.primary(),
            Leaf::Token => {
                let m = self.mark();
                if !self.at_end() {
                    self.bump();
                }
                self.finish(m, K::Name)
            }
        }
    }

    /// A head expression: a `{` ends it (the body), so no struct literal or trailing closure.
    fn head(&mut self) -> NodeId {
        let saved = (self.no_brace, self.free_lines);
        self.no_brace = true;
        self.free_lines = false;
        let n = self.expr();
        (self.no_brace, self.free_lines) = saved;
        n
    }

    // MARK: Patterns

    fn pattern(&mut self) -> NodeId {
        let m = self.mark();
        let p = self.pattern_one();
        if self.op_is(self.pos, self.w.bar) && !self.no_bar {
            while self.op_is(self.pos, self.w.bar) {
                self.bump();
                self.pattern_one();
            }
            return self.finish(m, K::PatOr);
        }
        p
    }

    fn pattern_one(&mut self) -> NodeId {
        let m = self.mark();
        match self.kind() {
            Tok::Identifier if self.at_word(self.w.wildcard) => self.leaf(K::Wildcard),
            Tok::Identifier
                if self.w.is_mode(self.word_at(self.pos).expect("a word"))
                    && matches!(
                        self.kind_at(self.pos + 1),
                        Tok::Identifier | Tok::RawIdentifier
                    ) =>
            {
                self.leaf(K::Mode);
                self.name("a name to bind");
                self.finish(m, K::PatBind)
            }
            Tok::Identifier | Tok::RawIdentifier => {
                // `Shape.circle(r)`, `Point{ x }`, or a binder
                let upper = self
                    .text(self.pos)
                    .starts_with(|c: char| c.is_ascii_uppercase());
                let next = self.kind_at(self.pos + 1);
                if upper && self.glued(self.pos + 1) && matches!(next, Tok::Dot | Tok::LBrace) {
                    self.path();
                    if self.at(Tok::LBrace) {
                        self.within(true, |p| {
                            p.list(|p| {
                                let fm = p.mark();
                                p.name("a field name");
                                if p.eat(Tok::Eq) {
                                    p.pattern();
                                } else {
                                    p.none();
                                }
                                p.finish(fm, K::PatField);
                            })
                        });
                        return self.finish(m, K::PatStruct);
                    }
                    self.variant_args();
                    return self.finish(m, K::PatVariant);
                }
                self.none();
                self.name("a name");
                self.finish(m, K::PatBind)
            }
            Tok::Dot => {
                // a variant of the scrutinee's type
                let im = self.mark();
                self.bump();
                if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
                    self.bump();
                    self.finish(im, K::ImplicitMember);
                } else {
                    self.expected("a variant name after `.`");
                    self.finish(im, K::Error);
                }
                self.variant_args();
                self.finish(m, K::PatVariant)
            }
            Tok::LParen => {
                let mut names = TupleNames::default();
                self.within(true, |p| {
                    p.list(|p| {
                        let at = p.pos;
                        let named = matches!(p.kind(), Tok::Identifier | Tok::RawIdentifier)
                            && p.kind_at(p.pos + 1) == Tok::Eq;
                        if named {
                            // `x = p`: the element named `x`
                            let fm = p.mark();
                            p.leaf(K::Name);
                            p.bump();
                            p.pattern();
                            p.finish(fm, K::PatField);
                        } else {
                            p.pattern();
                        }
                        names.element(p, at, named);
                    })
                });
                self.finish(m, K::PatTuple)
            }
            Tok::IntLiteral
            | Tok::RealLiteral
            | Tok::StringLiteral
            | Tok::CharLiteral
            | Tok::TrueLiteral
            | Tok::FalseLiteral => {
                pratt::expr_bp(self, &Expr, RANGE);
                self.finish(m, K::PatValue)
            }
            Tok::Operator if self.op_is(self.pos, self.w.minus) || self.is_range_op(self.pos) => {
                pratt::expr_bp(self, &Expr, RANGE);
                self.finish(m, K::PatValue)
            }
            _ => self.unexpected("a pattern"),
        }
    }

    /// `(p, q)` after a variant, if any.
    fn variant_args(&mut self) {
        if self.at(Tok::LParen) && self.glued(self.pos) {
            self.within(true, |p| {
                p.list(|p| {
                    p.pattern();
                })
            });
        }
    }

    // MARK: Types

    /// A type. There is no type sugar (section 5): a type is an expression (`Option(T)`, `Map(K, V)`, `in Allocator`,
    /// `A | B`), read where `=` ends it (a default follows), `{` ends it (a body follows), and in a closure's
    /// parameters `|` ends it. Two forms are a type's own: `fn(params) -> R`, a function type with no body, and
    /// `some Tr` in a result (section 20).
    fn ty(&mut self) -> NodeId {
        if self.at_word(self.w.fn_) {
            let m = self.mark();
            self.bump();
            self.params(true);
            if self.eat(Tok::Arrow) {
                self.ty()
            } else {
                self.none()
            };
            return self.finish(m, K::FnType);
        }
        if self.at_word(self.w.some) {
            let m = self.mark();
            self.bump();
            self.ty();
            return self.finish(m, K::SomeType);
        }
        let saved = std::mem::replace(&mut self.no_brace, true);
        let t = pratt::expr_bp(self, &Expr, NO_ASSIGN);
        self.no_brace = saved;
        t
    }

    /// `$T`, `$$n`. A binder takes no bound here: in a parameter list the `:` is the parameter's type (`$T: Integer`),
    /// and elsewhere a bound is a `where` (`extend $T where Integer(T)`).
    fn binder(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        let kind = if self.at(Tok::Dollar) && self.glued(self.pos) {
            self.bump();
            K::BakeBinder
        } else {
            K::Binder
        };
        self.name("a name after `$`");
        self.finish(m, kind)
    }

    // MARK: Functions and records

    /// `fn(params) -> R where c { }`, `fn.ir(...) { IR }`, `= e`, or no body.
    fn fn_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        // the parameters and the body: one scope
        self.open_scope();
        let (mut ir, mut syntax) = (false, false);
        if self.at(Tok::Dot) && self.glued(self.pos) {
            let vm = self.mark();
            let mut first = true;
            while self.at(Tok::Dot) && self.glued(self.pos) {
                self.bump();
                ir |= first && self.at_word(self.w.ir);
                syntax |= first && self.at_word(self.w.syntax);
                first = false;
                self.name("a flavour name");
            }
            self.finish(vm, K::Member);
        } else {
            self.none();
        }
        if ir {
            self.ir_params();
        } else if syntax {
            self.syntax_items();
        } else {
            self.params(false);
        }
        if self.eat(Tok::Arrow) {
            self.ty();
        } else {
            self.none();
        }
        self.where_();
        if self.at(Tok::IrFnBegin) {
            self.ir_region();
        } else if self.at(Tok::LBrace) {
            self.block();
        } else if self.at(Tok::Eq) {
            let bm = self.mark();
            self.bump();
            self.expr();
            self.finish(bm, K::ExprBody);
        } else {
            self.none();
        }
        self.close_scope();
        self.finish(m, K::Fn)
    }

    /// A form's items (section 9): `name: kind`, `.glued`, or one exact token (`else`, `#`, `->`, `"("`).
    fn syntax_items(&mut self) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the form's items");
            self.finish(m, K::SyntaxItems);
            return;
        }
        self.within(true, |p| {
            p.list(|p| {
                let im = p.mark();
                if matches!(p.kind(), Tok::Identifier | Tok::RawIdentifier)
                    && p.kind_at(p.pos + 1) == Tok::Colon
                {
                    // a capture: its kind is a compile-time expression
                    p.leaf(K::Name);
                    p.bump();
                    p.expr();
                } else if p.at(Tok::Dot) {
                    // `.glued`
                    p.primary();
                    p.none();
                } else if !p.at_end() && p.kind() != Tok::Comma {
                    // an exact token, as the lexer gave it
                    let kind = if p.at(Tok::StringLiteral) {
                        K::Str
                    } else {
                        K::Name
                    };
                    p.leaf(kind);
                    p.none();
                }
                p.finish(im, K::SyntaxItem);
            })
        });
        self.finish(m, K::SyntaxItems);
    }


    // MARK: IR text

    /// `%name`: a `%` and a name glued to it.
    fn at_ssa(&self, at: usize) -> bool {
        self.op_is(at, self.w.percent)
            && matches!(self.kind_at(at + 1), Tok::Identifier | Tok::RawIdentifier | Tok::IntLiteral)
            && self.glued(at + 1)
    }

    /// `%name` (`.ssa`): an IR value's name.
    fn ssa(&mut self) -> NodeId {
        let m = self.mark();
        if !self.at_ssa(self.pos) {
            self.expected("an IR value name (`%x`)");
            return self.finish(m, K::Error);
        }
        self.bump();
        self.bump();
        self.finish(m, K::Ssa)
    }

    /// `fn.ir`'s parameters: `(%name: [mode] T, ...)` (section 7's `IrParam`).
    fn ir_params(&mut self) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the parameters");
            self.finish(m, K::Params);
            return;
        }
        self.within(true, |p| p.list(|p| p.ir_param()));
        self.finish(m, K::Params);
    }

    fn ir_param(&mut self) {
        let m = self.mark();
        self.ssa();
        if !self.eat(Tok::Colon) {
            self.expected("`:` and the parameter's type");
        }
        if let Some(w) = self.word_at(self.pos)
            && self.w.is_mode(w)
            && self.starts_expr(self.pos + 1)
        {
            self.leaf(K::Mode);
        } else {
            self.none();
        }
        self.ty();
        self.finish(m, K::IrParam);
    }

    /// `{ IR }` (`.irRegion`), an `fn.ir` body: the IR section the lexer made of it, kept as its tokens for lowering
    /// to hand to DIL's parser.
    fn ir_region(&mut self) -> NodeId {
        let m = self.mark();
        if !matches!(self.kind(), Tok::IrFnBegin | Tok::IrSnippetBegin) {
            self.expected("an IR body (`{ ... }`)");
            return self.finish(m, K::Error);
        }
        let close = self.closer(self.pos);
        while self.pos <= close {
            self.bump();
        }
        self.finish(m, K::IrBody)
    }

    /// `(a: T, inout self, ...rest: T, $T: type, x: i32 = 1)`; in a function type (`in_type`) a parameter may be only
    /// its type: `fn(i32, Ptr(u8)) -> R`.
    fn params(&mut self, in_type: bool) {
        let m = self.mark();
        if !self.at(Tok::LParen) {
            self.unexpected("`(` and the parameters");
            self.finish(m, K::Params);
            return;
        }
        self.within(true, |p| p.list(|p| p.param(in_type)));
        self.finish(m, K::Params);
    }

    fn param(&mut self, in_type: bool) {
        let m = self.mark();
        if self.at(Tok::At) {
            self.attrs();
        } else {
            self.none();
        }
        if let Some(w) = self.word_at(self.pos)
            && self.w.is_mode(w)
            && matches!(
                self.kind_at(self.pos + 1),
                Tok::Identifier | Tok::RawIdentifier | Tok::Operator
            )
        {
            self.leaf(K::Mode);
        } else {
            self.none();
        }
        let mut kind = K::Param;
        if self.op_is(self.pos, self.w.ellipsis) {
            self.bump();
            kind = K::VariadicParam;
        }
        let named = matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
            && self.kind_at(self.pos + 1) == Tok::Colon;
        if in_type && !named && !self.at(Tok::Dollar) {
            // a function type's unnamed parameter: (.., None, type, None)
            self.none();
            self.ty();
            self.none();
            self.finish(m, kind);
            return;
        }
        if self.at(Tok::Dollar) {
            // `$T: type`, `$N: usize`, `$$n: i32`: the binder, then the parameter's type
            self.binder();
        } else {
            self.name("a parameter name");
        }
        if self.eat(Tok::Colon) {
            self.ty();
        } else {
            self.none();
        }
        if self.eat(Tok::Eq) {
            self.expr();
        } else {
            self.none();
        }
        self.finish(m, kind);
    }

    /// `.variant` and `(c, u8, $T: type)` after `struct`, `enum`, `union`, `trait`: `struct(c)`, `struct.comptime { }`,
    /// `struct.comptime($R: type)`. The slots are (variant `Member` | None, `Repr` | None).
    fn repr_and_variant(&mut self) {
        if self.at(Tok::Dot) && self.glued(self.pos) {
            let vm = self.mark();
            self.bump();
            self.name("a variant name");
            self.finish(vm, K::Member);
        } else {
            self.none();
        }
        self.repr();
    }

    /// `(c, u8, $T: type)`, or a `None`.
    fn repr(&mut self) {
        if self.at(Tok::LParen) && self.glued(self.pos) {
            let m = self.mark();
            self.within(true, |p| {
                p.list(|p| {
                    if p.at(Tok::Dollar) {
                        p.param(false);
                    } else {
                        p.name("a representation word");
                    }
                })
            });
            self.finish(m, K::Repr);
        } else {
            self.none();
        }
    }

    /// `struct(...) { fields }`, `union { fields }`; `struct(opaque)` has no body.
    fn record(&mut self, kind: K) -> NodeId {
        let m = self.mark();
        self.bump();
        self.repr_and_variant();
        if self.at(Tok::LBrace) && !self.no_brace {
            self.within(false, |p| p.lines(|p| p.field()));
        }
        self.finish(m, kind)
    }

    /// `[attrs] name: T = default`, `$name: T`, `using name: T`
    fn field(&mut self) {
        let m = self.mark();
        if self.at(Tok::At) {
            self.attrs();
        } else {
            self.none();
        }
        let mut kind = K::Field;
        if self.at_word(self.w.using) {
            self.bump();
            kind = K::UsingField;
        } else if self.at(Tok::Dollar) {
            self.bump();
            kind = K::CtField;
        }
        self.name("a field name");
        if self.expect(Tok::Colon, "`:` and the field's type") {
            self.ty();
        } else {
            self.none();
        }
        if self.eat(Tok::Eq) {
            self.expr();
        } else {
            self.none();
        }
        self.finish(m, kind);
    }

    /// `enum(u8) { a, b(T), c = 3 }`
    fn enum_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        self.repr_and_variant();
        if self.at(Tok::LBrace) {
            self.within(false, |p| {
                p.lines(|p| {
                    let vm = p.mark();
                    if p.at(Tok::At) {
                        p.attrs();
                    } else {
                        p.none();
                    }
                    p.name("a variant name");
                    if p.at(Tok::LParen) && p.glued(p.pos) {
                        let pm = p.mark();
                        p.within(true, |p| {
                            p.list(|p| {
                                p.ty();
                            })
                        });
                        p.finish(pm, K::Tuple);
                    } else {
                        p.none();
                    }
                    if p.eat(Tok::Eq) {
                        p.expr();
                    } else {
                        p.none();
                    }
                    p.finish(vm, K::Variant);
                })
            });
        }
        self.finish(m, K::Enum)
    }

    /// `trait(...) { items }`
    fn trait_(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        self.repr_and_variant();
        if self.at(Tok::LBrace) {
            self.within(false, |p| p.statements());
        }
        self.finish(m, K::Trait)
    }
}

/// The front end's parser as the shared Pratt driver's host: nodes are built post-order, so a mark taken before an
/// operand is the start of any node that wraps it.
impl pratt::Host for Parser<'_> {
    type Node = K;
    type Before = Mark;
    type Open = Mark;
    type Done = NodeId;

    #[inline(always)]
    fn before(&mut self) -> Mark {
        self.mark()
    }

    #[inline(always)]
    fn wrap(&mut self, before: Mark, _: NodeId) -> Mark {
        before
    }

    #[inline(always)]
    fn open(&mut self) -> Mark {
        self.mark()
    }

    #[inline(always)]
    fn close(&mut self, open: Mark, node: K) -> NodeId {
        self.finish(open, node)
    }

    #[inline(always)]
    fn bump(&mut self) {
        Parser::bump(self);
    }

    #[inline(always)]
    fn cursor(&self) -> TokenIndex {
        self.tok(self.pos)
    }

    fn nested(&mut self, f: impl FnOnce(&mut Self) -> NodeId) -> NodeId {
        if self.depth >= MAX_NESTING {
            self.expected("a shallower expression (nested too deeply)");
            return self.recover();
        }
        self.depth += 1;
        let out = f(self);
        self.depth -= 1;
        out
    }

    fn missing_operand(&mut self, what: &str, at_stop: bool) -> NodeId {
        if at_stop {
            self.expected(what);
            let m = self.mark();
            return self.finish(m, K::Error);
        }
        self.unexpected(what)
    }

    fn infix_node(&self) -> K {
        K::Binary
    }

    fn prefix_node(&self) -> K {
        K::Prefix
    }

    fn postfix_node(&self) -> K {
        K::Postfix
    }
}

/// The language's expressions (sections 21, 22, 44) for the shared driver: operators from the operator table with
/// their fixity from spaces, the line-end rule as `stop`, and the postfix chain (members, calls, indexing, struct
/// literals, trailing closures, `?`, `e#name`).
struct Expr;

impl<'t> Grammar<Parser<'t>> for Expr {
    /// The expression goes on only where section 44 says it does (`continues`).
    #[inline(always)]
    fn stop(&self, p: &Parser<'t>) -> bool {
        !p.continues(p.pos)
    }

    fn infix(&self, p: &Parser<'t>) -> Option<Infix<K>> {
        let i = p.pos;
        match p.kind() {
            Tok::Eq => Some(Group::Assignment.infix(1).node(K::Assign)),
            Tok::Identifier => {
                let w = p.word_at(i)?;
                if w == p.w.is {
                    Some(Group::Comparison.infix(1).node(K::Is))
                } else if w == p.w.else_ {
                    // `e else |err| { ... }`: as loose as assignment
                    Some(Group::Assignment.infix(1).node(K::Else))
                } else {
                    None
                }
            }
            Tok::Operator => {
                // `!is`
                if p.op_is(i, p.w.bang) && p.word_at(i + 1) == Some(p.w.is) && p.glued(i + 1) {
                    return Some(Group::Comparison.infix(2).node(K::NotIs));
                }
                // a prefix operator starts a new operand: the expression ended here
                if p.fixity(i) == Fixity::Prefix {
                    return None;
                }
                // in a closure's parameters `|` ends them (`|x: i32|`)
                if p.no_bar && p.op_is(i, p.w.bar) {
                    return None;
                }
                match p.info(i).infix {
                    Some(group) => Some(group.infix(1)),
                    // reported by `infix_rest`, then parsed as the loosest operator, so the rest of the line is read
                    None => Some(Infix::left(Group::LogicalOr.level(), 1)),
                }
            }
            _ => None,
        }
    }

    fn infix_rest(&self, p: &mut Parser<'t>, op: TokenIndex, r_bp: u8) {
        let i = op.index();
        match p.kind_at(i) {
            Tok::Identifier if p.word_at(i) == Some(p.w.is) => {
                p.pattern();
            }
            Tok::Identifier if p.word_at(i) == Some(p.w.else_) => {
                if p.op_is(p.pos, p.w.bar) || p.op_is(p.pos, p.w.bar_bar) {
                    p.closure_params();
                } else {
                    p.none();
                }
                p.block();
            }
            // `!is`: its pattern
            Tok::Operator if p.word_at(i + 1) == Some(p.w.is) && p.glued(i + 1) => {
                p.pattern();
            }
            Tok::Operator => {
                match p.info(i).infix {
                    None => {
                        let text = p.text(i);
                        p.report(i, UnknownOperator::diag(&text));
                    }
                    Some(group) if group != Group::Range && p.fixity(i) == Fixity::Postfix => {
                        let text = p.text(i);
                        let written = format!("a {text} b");
                        p.report(i, NoSuchFixity::diag(&text, "postfix", &written));
                    }
                    _ => {}
                }
                pratt::expr_bp(p, self, r_bp);
            }
            _ => {
                pratt::expr_bp(p, self, r_bp);
            }
        }
    }

    fn chained(&self, p: &mut Parser<'t>, op: TokenIndex) {
        let i = op.index();
        let text = p.text(i);
        let group = p.info(i).infix.unwrap_or(Group::Comparison);
        let name = format!("{group:?}").to_lowercase();
        p.report(i, NonAssociative::diag(&text, &name));
    }

    fn prefix(&self, p: &Parser<'t>) -> Option<Prefix<K>> {
        let i = p.pos;
        match p.kind() {
            Tok::Operator => {
                // `..` alone is the full range, and an operator alone is its own name: atoms
                let alone = !p.starts_expr(i + 1);
                (p.info(i).prefix && !alone).then(|| Prefix::new(PREFIX).node(K::Prefix))
            }
            // `move b`, `inout x` as a value (`f(buf = move b)`); `move {` is a closure
            Tok::Identifier => {
                let w = p.word_at(i)?;
                let mode = p.w.is_mode(w);
                (mode
                    && p.starts_expr(i + 1)
                    && !p.newline_before(i + 1)
                    && !(w == p.w.move_ && p.kind_at(i + 1) == Tok::LBrace))
                    .then(|| Prefix::new(PREFIX).node(K::WithMode))
            }
            _ => None,
        }
    }

    fn postfix(&self, p: &Parser<'t>, lhs: NodeId) -> Option<Postfix<K>> {
        let i = p.pos;
        match p.kind() {
            Tok::Dot => Some(Postfix::new(POSTFIX, 1).node(K::Member)),
            Tok::LParen => Some(Postfix::new(POSTFIX, 0).node(K::Call)),
            Tok::LBracket => Some(Postfix::new(POSTFIX, 0).node(K::Index)),
            Tok::LBrace if !p.no_brace => {
                if p.looks_like_struct_literal(lhs) {
                    Some(Postfix::new(POSTFIX, 0).node(K::StructLit))
                } else if p.takes_trailing_closure(lhs) {
                    Some(Postfix::new(POSTFIX, 0).node(K::Call))
                } else {
                    None
                }
            }
            Tok::Operator => {
                // `p.*`: the dereference (Zig's), postfix whatever follows it (`p.*.field`, `p.* = v`)
                if p.op_is(i, p.w.dot_star) {
                    return Some(Postfix::new(POSTFIX, 1).node(K::Postfix));
                }
                // `a..`: a range with nothing after it, however it is spaced
                if p.is_range_op(i) {
                    return (!p.starts_expr(i + 1))
                        .then(|| Postfix::new(POSTFIX, 1).node(K::Postfix));
                }
                (p.fixity(i) == Fixity::Postfix && p.info(i).postfix)
                    .then(|| Postfix::new(POSTFIX, 1).node(K::Postfix))
            }
            // `e#name`: glued on both sides
            Tok::Hash if p.glued(i) && p.glued(i + 1) && p.kind_at(i + 1) == Tok::Identifier => {
                Some(Postfix::new(POSTFIX, 1).node(K::Capture))
            }
            _ => None,
        }
    }

    fn postfix_rest(&self, p: &mut Parser<'t>, op: TokenIndex) {
        match p.kind_at(op.index()) {
            Tok::Dot => match p.kind() {
                Tok::Identifier | Tok::RawIdentifier | Tok::IntLiteral => {
                    p.leaf(K::Name);
                }
                // `x.#(name)`: a member named at compile time (section 40)
                Tok::Hash if p.glued(p.pos + 1) && p.kind_at(p.pos + 1) == Tok::LParen => {
                    p.hash();
                }
                _ => {
                    p.unexpected("a member name after `.`");
                }
            },
            Tok::LParen => {
                // the operand the call is on: the last node finished
                let typed = p.is_type_name(p.b.last_node());
                p.within(true, |p| p.list(|p| p.arg()));
                // `Syntax(Kind){ sig = ... }` is a struct literal of the type the call makes, not a trailing closure
                if p.trailing_closure_here() && !(typed && p.fields_follow()) {
                    p.brace_expr();
                }
            }
            Tok::LBracket => {
                p.within(true, |p| {
                    p.list(|p| {
                        p.expr();
                    })
                });
            }
            Tok::LBrace => {
                if p.looks_like_struct_literal(p.b.last_node()) {
                    p.within(true, |p| p.list(|p| p.field_init()));
                } else {
                    p.brace_expr();
                }
            }
            Tok::Hash => {
                p.name("a capture name");
            }
            _ => {}
        }
    }

    fn atom(&self, p: &mut Parser<'t>) -> Option<NodeId> {
        let i = p.pos;
        if p.at(Tok::Operator) {
            if !p.starts_expr(i + 1) {
                // `..` alone: the full range; any other operator alone is its own name (`base = +` in `@operator`)
                if p.is_range_op(i) {
                    let m = p.mark();
                    p.bump();
                    return Some(p.finish(m, K::Prefix));
                }
                return Some(p.leaf(K::Name));
            }
            // an operator that is no prefix one, before an operand
            let m = p.mark();
            let text = p.text(i);
            if p.info(i).is_declared() {
                let written = format!("a {text} b");
                p.report(i, NoSuchFixity::diag(&text, "prefix", &written));
            } else {
                p.report(i, UnknownOperator::diag(&text));
            }
            p.bump();
            pratt::expr_bp(p, self, PREFIX * 2 + 1);
            return Some(p.finish(m, K::Error));
        }
        p.starts_expr(i).then(|| p.primary())
    }
}

/// Whether a tuple's elements are named: all or none (E252, reported at the first element that differs).
#[derive(Default)]
struct TupleNames {
    first: Option<bool>,
    named: bool,
}

impl TupleNames {
    fn element(&mut self, p: &mut Parser<'_>, at: usize, named: bool) {
        match self.first {
            None => self.first = Some(named),
            Some(first) if first != named => p.report(at, MixedTupleNames::diag()),
            Some(_) => {}
        }
        self.named |= named;
    }
}

/// The form being parsed, for its errors: its `syntax.dk` name, and where its first token is (`#` or its word).
/// The entry form being matched, for its errors: its index in the table, and where its first token is.
#[derive(Clone, Copy)]
struct FormCx {
    form: usize,
    kw: usize,
}

/// What a bracket a form opens puts aside: `end`, `free_lines`, `no_brace`, `no_bar`, `in_form_bracket`.
type Saved = (usize, bool, bool, bool, bool);
