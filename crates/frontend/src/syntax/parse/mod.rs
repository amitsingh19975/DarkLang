//! The parser (frontend-syntax.md sections 3, 7, 18, 21, 22, 31-33, 37-44): recursive descent, expressions on the shared
//! Pratt driver (`dark_lang_common::pratt`), building the lossless tree in post-order with the shared `CstBuilder` (no
//! event log, no second pass). Every token the parser takes becomes a child of the node being built, and a token it skips
//! goes into an `Error` node, so the tree holds the whole source in order.
//!
//! The lexer balanced every bracket, so a construct inside brackets is bounded by its closing token: an error inside
//! never runs past it. Statement ends follow section 44: inside `( )` and `[ ]` a line end means nothing; elsewhere an
//! expression goes on to the next line only after an operator that is infix by its spaces, or at a leading `.`.
//!
//! Forms (`if`, `for`, `match`, ...) are matched from the table of the forms in force (`forms.rs`, `form.rs`):
//! the trusted libraries' and those of the `use.syntax` imports above. `defer`, `unsafe`, the jumps and labels are the
//! compiler's (section 44).

mod decl;
mod expr;
mod form;
mod pat;
mod stmt;

use std::num::NonZeroU32;
use std::sync::Arc;

use smallvec::SmallVec;

use dark_lang_common::cst::{CstBuilder, CstChild, Mark};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_common::value_store::{IdentifierId, SharedValueStores};
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::basic::DiagnosticBuilder;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::{Consumer, ErrorTrackingConsumer};
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::Diag;
use dark_lang_diagnostics::errors::diganostic_error::{
    ExpectedToken, FormMismatch, StatementNotEnded,
};

use self::form::FormCx;
use super::Tok;
use super::forms::{Forms, Item};
use super::lex::Tokens;
use super::ops::{Group, OpInfo, Operators};
use super::tree::{LocalDecl, NodeId, NodeKind as K, Scope, Tree, scope_bloom_bit};
use crate::vm::CompileVm;

/// The words the parser knows. They are names to the lexer; the parser compares interned ids.
#[derive(Clone, Copy)]
pub struct Words {
    pub(super) fn_: IdentifierId,
    pub(super) thin: IdentifierId,
    pub(super) once: IdentifierId,
    pub(super) contextless: IdentifierId,
    pub(super) struct_: IdentifierId,
    pub(super) enum_: IdentifierId,
    pub(super) union_: IdentifierId,
    pub(super) trait_: IdentifierId,
    pub(super) extend: IdentifierId,
    pub(super) rewrite: IdentifierId,
    pub(super) if_: IdentifierId,
    pub(super) use_: IdentifierId,
    pub(super) else_: IdentifierId,
    pub(super) in_: IdentifierId,
    pub(super) return_: IdentifierId,
    pub(super) yield_: IdentifierId,
    pub(super) break_: IdentifierId,
    pub(super) continue_: IdentifierId,
    pub(super) defer: IdentifierId,
    pub(super) unsafe_: IdentifierId,
    pub(super) scoped: IdentifierId,
    pub(super) where_: IdentifierId,
    pub(super) pre: IdentifierId,
    pub(super) post: IdentifierId,
    pub(super) decreases: IdentifierId,
    pub(super) invariant: IdentifierId,
    pub(super) increases: IdentifierId,
    pub(super) to: IdentifierId,
    pub(super) result: IdentifierId,
    pub(super) is: IdentifierId,
    pub(super) within: IdentifierId,
    pub(super) inout: IdentifierId,
    pub(super) out: IdentifierId,
    pub(super) move_: IdentifierId,
    pub(super) from: IdentifierId,
    pub(super) some: IdentifierId,
    pub(super) using: IdentifierId,
    pub(super) run: IdentifierId,
    pub(super) code: IdentifierId,
    pub(super) tokens: IdentifierId,
    pub(super) insert: IdentifierId,
    pub(super) ir: IdentifierId,
    pub(super) syntax: IdentifierId,
    pub(super) export: IdentifierId,
    pub(super) import: IdentifierId,
    pub(super) test: IdentifierId,
    pub(super) ident: IdentifierId,
    pub(super) wildcard: IdentifierId,
    pub(super) self_: IdentifierId,
    // operator spellings the grammar checks itself (an operator token's payload is its spelling's id)
    pub(super) bar: IdentifierId,
    pub(super) bar_bar: IdentifierId,
    pub(super) coalesce: IdentifierId,
    pub(super) dot_dot: IdentifierId,
    pub(super) dot_dot_eq: IdentifierId,
    pub(super) amp: IdentifierId,
    pub(super) bang: IdentifierId,
    pub(super) percent: IdentifierId,
    pub(super) minus: IdentifierId,
    pub(super) ellipsis: IdentifierId,
    pub(super) dot_star: IdentifierId,
    pub(super) question: IdentifierId,
    pub(super) iff: IdentifierId,
}

impl Words {
    pub fn new(stores: &SharedValueStores) -> Self {
        let ids = stores.identifiers();
        let w = |s: &str| ids.intern(s);
        Words {
            fn_: w("fn"),
            thin: w("thin"),
            once: w("once"),
            contextless: w("contextless"),
            struct_: w("struct"),
            enum_: w("enum"),
            union_: w("union"),
            trait_: w("trait"),
            extend: w("extend"),
            rewrite: w("rewrite"),
            if_: w("if"),
            use_: w("use"),
            else_: w("else"),
            in_: w("in"),
            return_: w("return"),
            yield_: w("yield"),
            break_: w("break"),
            continue_: w("continue"),
            defer: w("defer"),
            unsafe_: w("unsafe"),
            scoped: w("scoped"),
            where_: w("where"),
            pre: w("pre"),
            post: w("post"),
            decreases: w("decreases"),
            invariant: w("invariant"),
            increases: w("increases"),
            to: w("to"),
            result: w("result"),
            is: w("is"),
            within: w("within"),
            inout: w("inout"),
            out: w("out"),
            move_: w("move"),
            from: w("from"),
            some: w("some"),
            using: w("using"),
            run: w("run"),
            code: w("code"),
            tokens: w("tokens"),
            insert: w("insert"),
            ir: w("ir"),
            syntax: w("syntax"),
            export: w("export"),
            import: w("import"),
            test: w("test"),
            ident: w("ident"),
            wildcard: w("_"),
            self_: w("self"),
            bar: w("|"),
            bar_bar: w("||"),
            coalesce: w("??"),
            dot_dot: w(".."),
            dot_dot_eq: w("..="),
            amp: w("&"),
            bang: w("!"),
            percent: w("%"),
            minus: w("-"),
            ellipsis: w("..."),
            dot_star: w(".*"),
            question: w("?"),
            iff: w("<=>"),
        }
    }

    #[inline(always)]
    pub(super) fn is_mode(&self, w: IdentifierId) -> bool {
        w == self.in_ || w == self.inout || w == self.out || w == self.move_
    }
}

/// Process-wide content + [`Forms`]-keyed parsed CST template (error/warning-free files only).
struct ParsedTemplate {
    source: Arc<dark_lang_common::lexer::source_manager::SourceManager>,
    cst: Arc<dark_lang_common::cst::Cst<K>>,
    scopes: Vec<Scope>,
    decls: Vec<LocalDecl>,
    decl_names: Vec<Arc<str>>,
    prev_in_scope: Arc<[u32]>,
    ir: Vec<(NodeId, dark_lang_dil::parser::cst::Cst)>,
    ir_op_names: Vec<Vec<Arc<str>>>,
    has_run: bool,
    block_members: Vec<(NodeId, NodeId)>,
}

struct ParseCountConsumer {
    inner: Arc<dyn Consumer>,
    count: std::sync::atomic::AtomicUsize,
}

impl Consumer for ParseCountConsumer {
    fn consume(&self, d: dark_lang_diagnostics::basic::Diagnostic) -> std::io::Result<()> {
        self.count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.consume(d)
    }
}

fn instantiate_parsed(tpl: &ParsedTemplate, tokens: &Tokens, forms: Arc<Forms>) -> Tree {
    let ids = tokens.value_store.identifiers();
    let strs = tokens.value_store.string_literals();
    let mut scopes = tpl.scopes.clone();
    for sc in &mut scopes {
        sc.bloom = 0;
    }
    let mut decls = tpl.decls.clone();
    for (d, name) in decls.iter_mut().zip(&tpl.decl_names) {
        let id = ids.intern_arc(name);
        d.name = id;
        scopes[d.scope as usize].bloom |= scope_bloom_bit(id);
    }
    let mut ir = tpl.ir.clone();
    for ((_, ir_cst), op_names) in ir.iter_mut().zip(&tpl.ir_op_names) {
        for (info, op_name) in ir_cst.extra.iter_mut().zip(op_names) {
            let id = strs.intern_arc(op_name);
            match &mut info.kind {
                dark_lang_dil::parser::cst::node::OpKind::Known { name, .. }
                | dark_lang_dil::parser::cst::node::OpKind::Unknown(name) => *name = id,
            }
        }
    }
    Tree {
        cst: Arc::clone(&tpl.cst),
        forms,
        scopes,
        decls,
        prev_in_scope: Arc::clone(&tpl.prev_in_scope),
        ir,
        has_run: tpl.has_run,
        block_members: tpl.block_members.clone(),
    }
}

/// Parses a lexed file into its tree. Errors are reported to `consumer`; the tree always comes back, with `Error` nodes
/// where the source didn't fit. The flag says whether anything was reported.
pub fn parse(tokens: &Tokens, cx: ParseCx<'_>) -> (Tree, bool) {
    // Two-stage process-wide parse cache: skip cloning `ParsedTemplate` on the 1st sight in single-shot CLI runs;
    // populate on the 2nd sight for multi-session runs (`cargo test`, `dark-lsp`).
    static PARSE_CACHE: std::sync::OnceLock<
        dark_lang_adt::map::ConcurrentMap<(usize, u64, u64), Option<Arc<ParsedTemplate>>>,
    > = std::sync::OnceLock::new();

    let text = tokens.source.source();
    let forms = cx.forms.clone();
    let cache_key = if text.len() >= 128 {
        let key = (
            text.len(),
            tokens.source.content_hash(),
            forms.fingerprint_with_imports(cx.import_groups),
        );
        let cache = PARSE_CACHE.get_or_init(dark_lang_adt::map::ConcurrentMap::default);
        if let Some(entry) = cache.get(&key) {
            if let Some(tpl) = entry.value().clone() {
                drop(entry);
                if Arc::ptr_eq(&tpl.source, &tokens.source) || tpl.source.source() == text {
                    return (instantiate_parsed(&tpl, tokens, forms), false);
                }
                None
            } else {
                drop(entry);
                Some((cache, key))
            }
        } else {
            if cache.len() < 1024 {
                cache.insert(key, None);
            }
            None
        }
    } else {
        None
    };

    let counter = cache_key.as_ref().map(|_| {
        Arc::new(ParseCountConsumer {
            inner: cx.consumer.clone(),
            count: std::sync::atomic::AtomicUsize::new(0),
        })
    });
    let mut cx = cx;
    if let Some(ref c) = counter {
        cx.consumer = c.clone();
    }
    let mut p = Parser::new(tokens, cx);
    p.file();
    debug_assert!(p.open_scopes.is_empty(), "every scope opened closes");
    let had_errors = p.consumer.seen_error();
    let link_blocks = std::mem::take(&mut p.link_blocks);
    let mut tree = Tree {
        cst: Arc::new(p.b.finish_tree()),
        forms,
        scopes: p.scopes,
        decls: p.decls,
        prev_in_scope: Arc::from(p.prev_in_scope),
        ir: p.ir,
        has_run: p.has_run,
        block_members: Default::default(),
    };
    tree.record_block_members(&link_blocks);
    if let (Some((cache, key)), Some(c)) = (cache_key, counter)
        && !had_errors
        && c.count.load(std::sync::atomic::Ordering::Relaxed) == 0
        && tree.ir.iter().all(|(_, ir_cst)| {
            ir_cst.extra.iter().all(|info| {
                !matches!(
                    info.kind,
                    dark_lang_dil::parser::cst::node::OpKind::Unknown(_)
                )
            })
        })
    {
        let ids = tokens.value_store.identifiers();
        let strs = tokens.value_store.string_literals();
        let decl_names: Vec<Arc<str>> = tree
            .decls
            .iter()
            .map(|d| ids.get_arc(d.name))
            .collect();
        let ir_op_names: Vec<Vec<Arc<str>>> = tree
            .ir
            .iter()
            .map(|(_, ir_cst)| {
                ir_cst
                    .extra
                    .iter()
                    .map(|info| strs.get_arc(info.kind.name()))
                    .collect()
            })
            .collect();
        cache.insert(
            key,
            Some(Arc::new(ParsedTemplate {
                source: tokens.source.clone(),
                cst: Arc::clone(&tree.cst),
                scopes: tree.scopes.clone(),
                decls: tree.decls.clone(),
                decl_names,
                prev_in_scope: Arc::clone(&tree.prev_in_scope),
                ir: tree.ir.clone(),
                ir_op_names,
                has_run: tree.has_run,
                block_members: tree.block_members.clone(),
            })),
        );
    }
    (tree, had_errors)
}

/// What the parser works with besides the file's tokens: the session's grammar, forms and VM, and where errors go.
pub struct ParseCx<'t> {
    pub ops: &'t Operators,
    pub words: &'t Words,
    /// The forms the statements and operands are matched against (`forms.rs`): the workspace's syntax files'.
    pub forms: &'t Arc<Forms>,
    /// Per-file `use.syntax` token offsets and their activated form groups (kept out-of-band so `forms` can be
    /// shared via `Arc::clone` without cloning the `Forms` table).
    pub import_groups: &'t [(usize, Option<u8>)],
    /// The session's compile-time VM, for code that runs while parsing.
    pub vm: &'t CompileVm,
    pub consumer: Arc<dyn Consumer>,
    pub codes: Arc<DiagnosticCodeRegistry>,
}

pub(super) struct Parser<'t> {
    pub(super) t: &'t Tokens,
    pub(super) cx: ParseCx<'t>,
    /// `cx.forms`, without the `Arc`: the hot path reads it for every token.
    pub(super) forms: &'t Forms,
    /// Statements here are items (the file, an item block): a form of category `item` wins a tie with `stmt`.
    pub(super) items: bool,
    /// Inside the brackets a form's own tokens opened (`match`'s `{ }`): an expression capture there is a full
    /// expression, not a head that a `{` ends.
    pub(super) in_form_bracket: bool,
    /// The form groups active here (bit `Form::group`): the trusted packages' from the start, and each syntax import's
    /// from its line to the end of its block (an import is scoped to the file or block that wrote it, section 6).
    pub(super) active: u64,
    /// The namespaced syntax imports in scope (`tensor :: use.syntax ...`): a form of the group is written after the
    /// name and a glued `.` (`tensor.for ...`). Scoped as `active` is.
    pub(super) namespaces: SmallVec<[(IdentifierId, u8); 2]>,
    /// The `@operator` declarations in scope, scoped as `active` is.
    pub(super) operators: SmallVec<[(IdentifierId, OpInfo); 2]>,
    /// The expression form a statement chose at its first token (where it is, which form): the operand there takes it
    /// instead of ranking the candidates again.
    pub(super) chosen: Option<(usize, usize)>,
    pub(super) w: Words,
    pub(super) b: CstBuilder<K>,
    pub(super) pos: usize,
    /// The closing token of the innermost bracketed construct (or the file's end): parsing never passes it.
    pub(super) end: usize,
    /// Inside `( )` or `[ ]`: a line end means nothing.
    pub(super) free_lines: bool,
    /// In an `if`, `while`, `match` or loop head: a bare `{` starts the body, never a trailing closure (`T.{ ... }` is still allowed).
    pub(super) no_brace: bool,
    /// In a `pre` or `post` clause: no body starts with `{ |x|`, so that is a trailing closure (`forall(r) { |i| .. }`).
    pub(super) in_clause: bool,
    /// In a closure's parameters: `|` ends them, so it is not a union type or an or-pattern.
    pub(super) no_bar: bool,
    /// How many `#code { }` quotes enclose this place (an old `#( )` here meant a splice, not a run).
    pub(super) quotes: u32,
    /// A report was made since the last statement ended well: more would be noise from the same mistake.
    pub(super) quiet: bool,
    /// Expression nesting, bounded by `MAX_NESTING`.
    pub(super) depth: u32,
    /// The bodies' scopes so far, and the open ones (innermost last): `Tree::scopes`.
    pub(super) scopes: Vec<Scope>,
    pub(super) open_scopes: SmallVec<[u32; 8]>,
    /// The local declarations so far: `Tree::decls`.
    pub(super) decls: Vec<LocalDecl>,
    /// Parallel to `decls`: previous declaration in the same scope (`u32::MAX` = none).
    pub(super) prev_in_scope: Vec<u32>,
    /// `cx.consumer`, tracking whether an error was reported.
    pub(super) consumer: Arc<ErrorTrackingConsumer>,
    /// The IR sections parsed so far (`Tree::ir`), and the arena DIL's parser works in (allocated lazily on first IR region).
    pub(super) ir: Vec<(NodeId, dark_lang_dil::parser::cst::Cst)>,
    pub(super) ir_alloc: Option<dark_lang_adt::sync_bump::SyncBump>,
    /// True if any non-quoted `#run` node was emitted.
    pub(super) has_run: bool,
    /// Each `@import` / `@export` block's `Attributed` node.
    pub(super) link_blocks: Vec<NodeId>,
}

/// Precedence levels on the shared driver (`dark_lang_common::pratt`): the groups' levels (section 22), then prefix
/// and postfix operators above every infix group.
pub(super) const PREFIX: u8 = Group::Shift.level() + 1;
pub(super) const POSTFIX: u8 = PREFIX + 1;
/// A minimum binding power above assignment (and `else`): an expression that `=` ends (a default, `{x=}`, a `where`
/// before `= body`).
pub(super) const NO_ASSIGN: u8 = Group::Assignment.level() * 2 + 2;
/// A minimum binding power that takes ranges and everything tighter (a pattern's value: `1..=9`).
pub(super) const RANGE: u8 = Group::Range.level() * 2;
/// Deeper nesting than this is an error, not a stack overflow.
pub(super) const MAX_NESTING: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fixity {
    Prefix,
    Postfix,
    Infix,
}

// an IR section is a group too: skipped whole, never entered
#[inline(always)]
pub(super) fn is_opening(k: Tok) -> bool {
    matches!(
        k,
        Tok::LParen | Tok::LBracket | Tok::LBrace | Tok::IrFnBegin | Tok::IrSnippetBegin
    )
}

#[inline(always)]
pub(super) fn is_closing(k: Tok) -> bool {
    matches!(
        k,
        Tok::RParen | Tok::RBracket | Tok::RBrace | Tok::IrFnEnd | Tok::IrSnippetEnd
    )
}

impl<'t> Parser<'t> {
    fn new(t: &'t Tokens, cx: ParseCx<'t>) -> Self {
        let tok_count = t.size();
        Parser {
            t,
            consumer: Arc::new(ErrorTrackingConsumer::new(cx.consumer.clone())),
            forms: cx.forms,
            w: *cx.words,
            cx,
            // Empirically ~1.1-1.2 nodes and ~2.1 children per token: pre-reserving avoids final-stage Vec reallocs.
            b: CstBuilder::with_capacity((tok_count * 5) / 4, tok_count * 2 + tok_count / 4),
            pos: 0,
            end: tok_count - 1,
            free_lines: false,
            no_brace: false,
            in_clause: false,
            quotes: 0,
            no_bar: false,
            items: true,
            in_form_bracket: false,
            active: 1,
            namespaces: SmallVec::new(),
            operators: SmallVec::new(),
            chosen: None,
            quiet: false,
            depth: 0,
            scopes: Vec::with_capacity((tok_count / 32).max(8)),
            open_scopes: SmallVec::new(),
            decls: Vec::with_capacity((tok_count / 16).max(8)),
            prev_in_scope: Vec::with_capacity((tok_count / 16).max(8)),
            ir: Vec::new(),
            ir_alloc: None,
            has_run: false,
            link_blocks: Vec::new(),
        }
    }

    // MARK: Tokens

    #[inline(always)]
    pub(super) fn tok(&self, i: usize) -> TokenIndex {
        TokenIndex::new(i as i32)
    }

    #[inline(always)]
    pub(super) fn kind_at(&self, i: usize) -> Tok {
        if i >= self.end {
            Tok::FileEnd
        } else {
            self.t.get_kind(self.tok(i))
        }
    }

    #[inline(always)]
    pub(super) fn kind(&self) -> Tok {
        self.kind_at(self.pos)
    }

    #[inline(always)]
    pub(super) fn at(&self, k: Tok) -> bool {
        self.kind() == k
    }

    #[inline(always)]
    pub(super) fn at_end(&self) -> bool {
        self.pos >= self.end
    }

    #[inline(always)]
    pub(super) fn word_at(&self, i: usize) -> Option<IdentifierId> {
        (self.kind_at(i) == Tok::Identifier).then(|| self.t.get_identifier(self.tok(i)))
    }

    #[inline(always)]
    pub(super) fn at_word(&self, w: IdentifierId) -> bool {
        self.word_at(self.pos) == Some(w)
    }

    /// The token's spelling, borrowed from the token buffer or the value store (no copy).
    pub(super) fn text(&self, i: usize) -> std::borrow::Cow<'t, str> {
        self.t.get_token_text(self.tok(i))
    }

    /// An operator token's spelling, as its interned id.
    #[inline(always)]
    pub(super) fn op(&self, i: usize) -> Option<IdentifierId> {
        (self.kind_at(i) == Tok::Operator).then(|| self.t.get_identifier(self.tok(i)))
    }

    /// The operator at `i` is the one spelled `id`: an integer compare.
    #[inline(always)]
    pub(super) fn op_is(&self, i: usize, id: IdentifierId) -> bool {
        self.op(i) == Some(id)
    }

    /// What the operator at `i` is (nothing for a token that is no operator, or an undeclared one).
    #[inline(always)]
    pub(super) fn info(&self, i: usize) -> OpInfo {
        let Some(id) = self.op(i) else { return OpInfo::default() };
        let standard = self.cx.ops.get(id);
        if self.operators.is_empty() && !self.forms.has_operators() {
            return standard;
        }
        standard.or(self.declared_operator(id))
    }

    /// What `@operator` declarations in scope, and the ones syntax imports brought, make of the operator `id`.
    pub(super) fn declared_operator(&self, id: IdentifierId) -> OpInfo {
        let local = self.operators.iter().filter(|(op, _)| *op == id).map(|(_, info)| *info);
        local.chain(self.forms.operators(id, self.active)).fold(OpInfo::default(), OpInfo::or)
    }

    /// The operator at `i` is a range: `..` or `..=`.
    #[inline(always)]
    pub(super) fn is_range_op(&self, i: usize) -> bool {
        self.op_is(i, self.w.dot_dot) || self.op_is(i, self.w.dot_dot_eq)
    }

    #[inline(always)]
    pub(super) fn space_before(&self, i: usize) -> bool {
        self.t.get_token_info(self.tok(i)).has_leading_space
    }

    #[inline(always)]
    pub(super) fn newline_before(&self, i: usize) -> bool {
        self.t.has_newline_before(self.tok(i))
    }

    /// The token at `i` is glued to the one before it.
    #[inline(always)]
    pub(super) fn glued(&self, i: usize) -> bool {
        i < self.end && !self.space_before(i)
    }

    /// Takes the token: it becomes a child of the node being built.
    #[inline(always)]
    pub(super) fn bump(&mut self) -> TokenIndex {
        let t = self.tok(self.pos);
        if self.pos < self.t.size() {
            self.b.token(t);
            self.pos += 1;
        }
        t
    }

    #[inline(always)]
    pub(super) fn last(&self) -> TokenIndex {
        self.tok(self.pos.saturating_sub(1))
    }

    #[inline(always)]
    pub(super) fn eat(&mut self, k: Tok) -> bool {
        if self.at(k) {
            self.bump();
            true
        } else {
            false
        }
    }

    pub(super) fn expect(&mut self, k: Tok, what: &str) -> bool {
        if self.eat(k) {
            return true;
        }
        self.expected(what);
        false
    }

    /// The token closing the bracket at `i`.
    #[inline(always)]
    pub(super) fn closer(&self, i: usize) -> usize {
        self.t.get_matched_closing_token(self.tok(i)).index()
    }

    // MARK: Nodes

    #[inline(always)]
    pub(super) fn mark(&self) -> Mark {
        self.b.start(self.tok(self.pos))
    }

    #[inline(always)]
    pub(super) fn finish(&mut self, m: Mark, kind: K) -> NodeId {
        let last = self.last();
        let id = self.b.finish(m, kind, last);
        if let Some(&scope) = self.open_scopes.last() {
            self.in_scope(id, kind, scope);
        }
        id
    }

    // MARK: Scopes

    /// A node finished inside a body: a name records its scope, a declaration its name (`Tree::local`).
    /// Declares `name` as bound by the node `id`, which writes no name of its own (`result` in a `post` clause).
    pub(super) fn declare_implicit(&mut self, id: NodeId, name: IdentifierId) {
        let Some(&scope) = self.open_scopes.last() else { return };
        let idx = self.decls.len() as u32;
        let sc = &mut self.scopes[scope as usize];
        let prev = sc.last_decl;
        sc.last_decl = idx;
        sc.bloom |= scope_bloom_bit(name);
        self.decls.push(LocalDecl { name, node: id, scope });
        self.prev_in_scope.push(prev);
    }

    fn in_scope(&mut self, id: NodeId, kind: K, scope: u32) {
        let name_slot = match kind {
            K::Name => {
                self.b.set_data(id, NonZeroU32::new(scope + 1).expect("not zero"));
                return;
            }
            K::Var | K::Const | K::PatBind | K::Capture => 1,
            K::Param | K::ParamSplice => 2,
            K::VariadicParam => 3,
            // `Point{ x }`: the field's name is bound
            K::PatField => 0,
            _ => return,
        };
        let cst = self.b.cst();
        let mut name = cst.children_of(id).iter().filter_map(|c| match c {
            CstChild::Node(n) => Some(n),
            CstChild::Token(_) => None,
        });
        let Some(mut n) = name.nth(name_slot) else { return };
        // a field with a pattern of its own (`x = p`) binds nothing itself
        if kind == K::PatField && name.next().is_some_and(|p| cst.node(p).kind != K::None) {
            return;
        }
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
        // `_` discards a binding (`_ := 4`, `_: i32 = 4`, `_ :: 4`, `fn(_: i32)`) and never enters scope.
        if name == self.w.wildcard {
            return;
        }
        let idx = self.decls.len() as u32;
        let sc = &mut self.scopes[scope as usize];
        let prev = sc.last_decl;
        sc.last_decl = idx;
        sc.bloom |= scope_bloom_bit(name);
        self.decls.push(LocalDecl { name, node: id, scope });
        self.prev_in_scope.push(prev);
    }

    /// `if x !is .some(v) { return }`: where the `if`'s block leaves, what `!is` binds is also a name of the block
    /// around it (frontend-syntax.md section 31); the checker says where it may be read.
    pub(super) fn declare_guarded(&mut self, form: NodeId) {
        let Some(&scope) = self.open_scopes.last() else { return };
        let cst = self.b.cst();
        let nodes = |n: NodeId| -> SmallVec<[NodeId; 4]> {
            cst.children_of(n)
                .iter()
                .filter_map(|c| match c {
                    CstChild::Node(x) => Some(x),
                    CstChild::Token(_) => None,
                })
                .collect()
        };
        let captures = nodes(form);
        let [condition, block, ..] = captures[..] else { return };
        // a jump, or `panic(...)`: the checker makes sure of the latter
        let leaves = nodes(block).last().is_some_and(|&s| match cst.node(s).kind {
            K::Return | K::Yield | K::Break | K::Continue => true,
            K::Call => nodes(s).first().is_some_and(|&callee| {
                let callee = cst.node(callee);
                callee.kind == K::Name && self.t.get_token_text(callee.token.start_index()) == "panic"
            }),
            _ => false,
        });
        if !leaves {
            return;
        }
        // the tests known to have held after it: `a !is p || b !is q`, not `&&`
        let mut tests: SmallVec<[NodeId; 4]> = smallvec::smallvec![condition];
        let mut bindings: SmallVec<[(NodeId, K); 4]> = SmallVec::new();
        while let Some(test) = tests.pop() {
            let node = cst.node(test);
            match node.kind {
                K::Paren => tests.extend(nodes(test)),
                K::Binary
                    if cst.children_of(test).iter().any(|c| {
                        matches!(c, CstChild::Token(at) if self.t.get_token_text(at) == "||")
                    }) =>
                {
                    tests.extend(nodes(test))
                }
                K::NotIs => {
                    let mut pattern: SmallVec<[NodeId; 8]> = nodes(test).into_iter().skip(1).collect();
                    while let Some(n) = pattern.pop() {
                        match cst.node(n).kind {
                            kind @ (K::PatBind | K::PatField) => bindings.push((n, kind)),
                            _ => {}
                        }
                        pattern.extend(nodes(n));
                    }
                }
                _ => {}
            }
        }
        for (binding, kind) in bindings {
            self.in_scope(binding, kind, scope);
        }
    }

    /// The names of `pattern`, declared in the current scope.
    pub(super) fn declare_pattern(&mut self, pattern: NodeId) {
        let Some(&scope) = self.open_scopes.last() else { return };
        let cst = self.b.cst();
        let mut pending: SmallVec<[NodeId; 8]> = smallvec::smallvec![pattern];
        let mut bindings: SmallVec<[(NodeId, K); 4]> = SmallVec::new();
        while let Some(n) = pending.pop() {
            if let kind @ (K::PatBind | K::PatField) = cst.node(n).kind {
                bindings.push((n, kind));
            }
            pending.extend(cst.children_of(n).iter().filter_map(|c| match c {
                CstChild::Node(x) => Some(x),
                CstChild::Token(_) => None,
            }));
        }
        for (binding, kind) in bindings {
            self.in_scope(binding, kind, scope);
        }
    }

    /// Registers a [`K::CaptureItem`]'s bound name in `scope` (the closure's scope), after the capture
    /// item's own expression/source name was parsed in the enclosing scope.
    pub(super) fn bind_capture_item(&mut self, id: NodeId, scope: u32) {
        let cst = self.b.cst();
        let Some(name_node) = cst
            .children_of(id)
            .iter()
            .filter_map(|c| match c {
                CstChild::Node(n) => Some(n),
                CstChild::Token(_) => None,
            })
            .nth(1)
        else {
            return;
        };
        if cst.node(name_node).kind != K::Name {
            return;
        }
        let at = cst.node(name_node).token.start_index();
        if !matches!(self.t.get_kind(at), Tok::Identifier | Tok::RawIdentifier) {
            return;
        }
        let name = self.t.get_identifier(at);
        if name == self.w.wildcard {
            return;
        }
        let idx = self.decls.len() as u32;
        let sc = &mut self.scopes[scope as usize];
        let prev = sc.last_decl;
        sc.last_decl = idx;
        sc.bloom |= scope_bloom_bit(name);
        self.decls.push(LocalDecl { name, node: id, scope });
        self.prev_in_scope.push(prev);
    }

    /// Opens a scope inside the current one (a function opens the outermost).
    pub(super) fn open_scope(&mut self) {
        let parent = self.open_scopes.last().copied();
        self.open_scopes.push(self.scopes.len() as u32);
        self.scopes.push(Scope::new(parent));
    }

    pub(super) fn close_scope(&mut self) {
        self.open_scopes.pop();
    }

    /// A node of one token.
    #[inline]
    pub(super) fn leaf(&mut self, kind: K) -> NodeId {
        let m = self.mark();
        self.bump();
        self.finish(m, kind)
    }

    /// An absent part, so a construct's sub-nodes keep fixed slots.
    #[inline]
    pub(super) fn none(&mut self) -> NodeId {
        let m = self.mark();
        self.finish(m, K::None)
    }

    #[inline(always)]
    pub(super) fn kind_of(&self, n: NodeId) -> K {
        self.b.cst().node(n).kind
    }

    // MARK: Reports and recovery

    pub(super) fn report(&mut self, at: usize, diag: Diag) {
        let at_tok = self.tok(at.min(self.t.size() - 1));
        let label = diag.message.clone();
        self.report_with(at, diag, |b| b.found_at_loc(at_tok, label));
    }

    /// The one funnel for reports (one per statement); `enrich` adds labels and help, as the IR parser's `report`.
    pub(super) fn report_with<F>(&mut self, at: usize, diag: Diag, enrich: F)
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
        let at_tok = self.tok(self.pos.min(self.t.size() - 1));
        let note = AnnotatedString::builder()
            .plain("in this ")
            .code(spelled.clone())
            .build();
        let help = forms.help(cx.form, Some(item));
        let found_label = diag_msg!("expected " expected(what) ", found " found(&found));
        self.report_with(self.pos, FormMismatch::diag(&spelled, what, &found), |b| {
            b.found_at_loc(at_tok, found_label).note_at_loc(kw, note).help(help)
        });
    }

    fn found(&self) -> String {
        match self.kind() {
            Tok::FileEnd => "the end of the file".into(),
            _ if self.at_end() => "the closing bracket".into(),
            _ => format!("`{}`", self.text(self.pos)),
        }
    }

    pub(super) fn expected(&mut self, what: &str) {
        let found = self.found();
        let at_tok = self.tok(self.pos.min(self.t.size() - 1));
        let label = diag_msg!("expected " expected(what) " here, found " found(&found));
        self.report_with(self.pos, ExpectedToken::diag(what, &found), |b| {
            b.found_at_loc(at_tok, label)
        });
    }

    /// Takes the tokens up to `to` into an `Error` node.
    pub(super) fn skip_to(&mut self, to: usize) -> NodeId {
        let m = self.mark();
        while self.pos < to {
            self.bump();
        }
        self.finish(m, K::Error)
    }

    /// An `Error` node over the tokens up to where a statement can start again: a line start, a `;`, or the end of the
    /// enclosing brackets. Bracket groups are taken whole.
    pub(super) fn recover(&mut self) -> NodeId {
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
    pub(super) fn unexpected(&mut self, what: &str) -> NodeId {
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
    pub(super) fn progress(&mut self, before: usize) {
        if self.pos == before && !self.at_end() {
            self.skip_to(before + 1);
        }
    }

    /// Parses inside the brackets opening at the current token, then takes the closer. What the construct didn't take
    /// becomes an `Error` node.
    pub(super) fn within<R>(&mut self, free_lines: bool, f: impl FnOnce(&mut Self) -> R) -> R {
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
        let (active, namespaces, operators) = (self.active, self.namespaces.len(), self.operators.len());
        let r = f(self);
        // what a syntax import inside activated ends with its block
        self.active = active;
        self.namespaces.truncate(namespaces);
        self.operators.truncate(operators);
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
    pub(super) fn list(&mut self, mut item: impl FnMut(&mut Self)) {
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
    pub(super) fn lines(&mut self, mut item: impl FnMut(&mut Self)) {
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
}
