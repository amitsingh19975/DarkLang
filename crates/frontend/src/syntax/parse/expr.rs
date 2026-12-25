//! Expressions, Pratt driver (`Host` / `Grammar`), literals, blocks, closures, calls, and struct literals.

use dark_lang_common::cst::CstChild;
use dark_lang_common::cst::Mark;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::pratt::{self, Grammar, Infix, Postfix, Prefix};
use dark_lang_diagnostics::errors::diganostic_error::{
    MixedTupleNames, NoSuchFixity, NonAssociative, OldHash, StructBaseNotLast, UnknownOperator,
};

use super::{Fixity, MAX_NESTING, NO_ASSIGN, POSTFIX, PREFIX, Parser, is_closing, is_opening};
use crate::syntax::Tok;
use crate::syntax::forms::Category;
use crate::syntax::ops::Group;
use crate::syntax::tree::{NodeId, NodeKind as K};

impl Parser<'_> {
    pub(super) fn expr(&mut self) -> NodeId {
        pratt::expr_bp(self, &Expr, 0)
    }

    /// The expression goes on at the token at `i` (section 44).
    pub(super) fn continues(&self, i: usize) -> bool {
        if i >= self.end {
            return false;
        }
        if self.free_lines || !self.newline_before(i) {
            return true;
        }
        match self.kind_at(i) {
            // a method chain (never a standalone `.{ ... }` implicit struct literal on a new line)
            Tok::Dot => !(self.kind_at(i + 1) == Tok::LBrace && self.glued(i + 1)),
            // an operator that is infix by its spaces, unless it names a declaration (`- :: @operator(...)`)
            Tok::Operator => {
                self.fixity(i) == Fixity::Infix && self.kind_at(i + 1) != Tok::ColonColon
            }
            _ => false,
        }
    }

    /// Section 22: bound on the left if no space before it and the token before is not an opener or separator; bound on
    /// the right likewise. Unbound left and bound right is prefix, the reverse postfix, otherwise infix.
    pub(super) fn fixity(&self, i: usize) -> Fixity {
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
    pub(super) fn starts_expr(&self, i: usize) -> bool {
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
            | Tok::Backslash
            | Tok::At
            | Tok::Hash => true,
            Tok::Operator => {
                self.info(i).prefix
                    || (self.glued(i + 1) && {
                        let txt = self.t.get_token_text(self.tok(i));
                        !txt.is_empty() && txt.bytes().all(|b| b == b'?' || b == b'*')
                    })
            }
            _ => false,
        }
    }

    /// Whether `at` starts a labeled block or closure (`name@{ ... }` or `name@ { ... }`).
    #[inline]
    pub(super) fn at_labeled_block(&self, at: usize) -> bool {
        self.kind_at(at) == Tok::Identifier
            && self.kind_at(at + 1) == Tok::At
            && self.glued(at + 1)
            && self.kind_at(at + 2) == Tok::LBrace
    }

    /// Whether `at` starts a `move { ... }` or `move label@{ ... }` closure.
    #[inline]
    pub(super) fn at_move_closure(&self, at: usize) -> bool {
        self.kind_at(at) == Tok::Identifier
            && self.word_at(at) == Some(self.w.move_)
            && (self.kind_at(at + 1) == Tok::LBrace || self.at_labeled_block(at + 1))
    }

    /// Whether `at` starts a closure/block body (`{ ... }`, `label@{ ... }`, or `move { ... }`).
    #[inline]
    fn at_closure_body(&self, at: usize) -> bool {
        self.kind_at(at) == Tok::LBrace || self.at_labeled_block(at) || self.at_move_closure(at)
    }

    /// Whether `at` starts a named trailing closure (`name = { ... }`, `name = move { ... }`, `name = label@{ ... }`).
    #[inline]
    fn at_named_trailing_closure(&self, at: usize) -> bool {
        matches!(self.kind_at(at), Tok::Identifier | Tok::RawIdentifier)
            && self.kind_at(at + 1) == Tok::Eq
            && self.at_closure_body(at + 2)
    }

    /// `{`, `label@{`, `move {`, or `name = {` after a call's `)`: its trailing closure(s), unless in a head where `{`
    /// is the body. Named trailing closures require the same line so they never steal a subsequent line's assignment.
    fn trailing_closure_here(&self) -> bool {
        if self.no_brace {
            let takes_params = self.in_clause
                && self.at(Tok::LBrace)
                && (self.op_is(self.pos + 1, self.w.bar) || self.op_is(self.pos + 1, self.w.bar_bar));
            return takes_params && (self.free_lines || !self.newline_before(self.pos));
        }
        if self.at_named_trailing_closure(self.pos) {
            return !self.newline_before(self.pos);
        }
        self.at_closure_body(self.pos) && (self.free_lines || !self.newline_before(self.pos))
    }

    /// Parses either `label@{ ... }` (supporting blocks and closures) or a plain `{ ... }` brace expression.
    fn labeled_or_brace_expr(&mut self) -> NodeId {
        if self.at_labeled_block(self.pos) {
            let m = self.mark();
            self.leaf(K::Name);
            self.bump(); // `@`
            self.brace_expr();
            self.finish(m, K::Labeled)
        } else {
            self.brace_expr()
        }
    }

    /// Parses `{ ... }`, `label@{ ... }`, or `move { ... }` / `move label@{ ... }`.
    fn closure_body_expr(&mut self) -> NodeId {
        if self.at_move_closure(self.pos) {
            let m = self.mark();
            self.bump(); // `move`
            self.labeled_or_brace_expr();
            self.finish(m, K::MoveClosure)
        } else {
            self.labeled_or_brace_expr()
        }
    }

    /// Parses one trailing closure argument (anonymous or `name = { ... }`).
    fn trailing_closure_arg(&mut self) {
        if self.at_named_trailing_closure(self.pos) {
            let m = self.mark();
            self.leaf(K::Name);
            self.bump(); // `=`
            self.closure_body_expr();
            self.finish(m, K::NamedArg);
        } else {
            self.closure_body_expr();
        }
    }

    /// Parses one trailing closure and, outside comma-separated lists, any comma-continued named trailing closures
    /// (`a.f(1, 2) by = { ... }, f2 = { ... }` or `a.f(1, 2) { ... }, onDone = { ... }`).
    fn trailing_closures(&mut self) {
        self.trailing_closure_arg();
        while !self.free_lines
            && self.at(Tok::Comma)
            && self.at_named_trailing_closure(self.pos + 1)
        {
            self.bump(); // `,`
            self.trailing_closure_arg();
        }
    }

    /// True when `n` is a range expression (`a..b`, `a..=b`, `..`, `..b`, `..=b`, `a..`).
    fn is_range_node(&self, n: NodeId) -> bool {
        matches!(self.kind_of(n), K::Binary | K::Prefix | K::Postfix)
            && self
                .b
                .cst()
                .children_of(n)
                .iter()
                .find_map(|c| match c {
                    dark_lang_common::cst::CstChild::Token(t) => Some(t),
                    dark_lang_common::cst::CstChild::Node(_) => None,
                })
                .is_some_and(|at| self.is_range_op(at.index()))
    }

    /// A trailing closure goes after a name or member (`xs.sort { ... }`).
    fn takes_trailing_closure(&self, e: NodeId) -> bool {
        matches!(self.kind_of(e), K::Name | K::Member)
    }

    /// `a = 1`, `a`, or `..base` (Rust's struct update: the fields not written are the base's) in a struct literal.
    fn field_init(&mut self) {
        let m = self.mark();
        if self.op_is(self.pos, self.w.dot_dot) {
            self.bump();
            if self.pos >= self.end || self.at(Tok::Comma) || self.at(Tok::RBrace) {
                self.none();
            } else {
                self.expr();
            }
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
    pub(super) fn arg(&mut self) {
        // the argument ends after one token: at a `,` or the list's end
        let alone = |p: &Self, i: usize| i >= p.end || p.kind_at(i) == Tok::Comma;
        if self.op_is(self.pos, self.w.dot_dot) && alone(self, self.pos + 1) {
            self.leaf(K::Rest);
        } else if self.op_is(self.pos, self.w.dot_dot) {
            let m = self.mark();
            self.bump();
            self.expr();
            self.finish(m, K::ArgSplice);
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

    pub(super) fn primary(&mut self) -> NodeId {
        let i = self.pos;
        if let Some(form) = self.form(&[Category::Expr]) {
            return form;
        }
        match self.kind() {
            // `found := search@{ ... }`, `work@{ |x| ... }`: a labeled block or closure
            Tok::Identifier if self.at_labeled_block(i) => self.labeled_or_brace_expr(),
            Tok::Identifier => {
                let w = self.word_at(i).expect("an identifier");
                if w == self.w.fn_ {
                    if self.kind_at(i + 1) == Tok::Dot
                        && self.glued(i + 1)
                        && self.word_at(i + 2) == Some(self.w.thin)
                    {
                        return self.ty();
                    }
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
                if w == self.w.rewrite {
                    let m = self.mark();
                    self.none();
                    return self.rewrite_after_attrs(m);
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
                if w == self.w.scoped && self.kind_at(i + 1) == Tok::LBrace {
                    let m = self.mark();
                    self.bump();
                    self.block();
                    return self.finish(m, K::Scoped);
                }
                if w == self.w.return_ {
                    let m = self.mark();
                    self.bump();
                    if self.at(Tok::At) && self.glued(self.pos) {
                        self.bump();
                        self.name("a label");
                    }
                    self.optional_value();
                    return self.finish(m, K::Return);
                }
                if w == self.w.yield_ && self.kind_at(i + 1) != Tok::ColonColon {
                    let m = self.mark();
                    self.bump();
                    self.optional_value();
                    return self.finish(m, K::Yield);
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
                if w == self.w.move_ && (self.kind_at(i + 1) == Tok::LBrace || self.at_labeled_block(i + 1)) {
                    // `move` makes the block or closure one that owns its captures
                    let m = self.mark();
                    self.bump();
                    self.labeled_or_brace_expr();
                    return self.finish(m, K::MoveClosure);
                }
                if w == self.w.some {
                    return self.ty();
                }
                // `sql"select 1"`, `re"a{x}"`: a name glued to a string is its prefix
                if matches!(self.kind_at(i + 1), Tok::StringLiteral | Tok::FormatBegin) && self.glued(i + 1) {
                    let m = self.mark();
                    self.leaf(K::Name);
                    if self.at(Tok::StringLiteral) {
                        self.leaf(K::Str);
                    } else {
                        self.interp();
                    }
                    return self.finish(m, K::Prefixed);
                }
                self.leaf(K::Name)
            }
            Tok::RawIdentifier => self.leaf(K::Name),
            Tok::IntLiteral => self.literal(K::Int),
            Tok::RealLiteral => self.literal(K::Real),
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
            Tok::Backslash => self.keypath(),
            Tok::At => {
                if self.kind_at(i + 1) == Tok::Identifier
                    && self.t.get_identifier(self.tok(i + 1)) == self.w.contextless
                    && self.word_at(i + 2) == Some(self.w.fn_)
                    && self.kind_at(i + 3) == Tok::Dot
                    && self.glued(i + 3)
                    && self.word_at(i + 4) == Some(self.w.thin)
                {
                    return self.ty();
                }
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
                if self.pos < self.end
                    && !self.newline_before(self.pos)
                    && matches!(
                        self.kind_at(self.pos),
                        Tok::Identifier | Tok::LParen | Tok::LBrace | Tok::Dot | Tok::Hash
                    )
                {
                    self.expr();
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

    /// Whether the balanced `(...)` starting at `open` is immediately followed by `.` (e.g. `.Option(i32).some`).
    fn paren_followed_by_dot(&self, open: usize) -> bool {
        if open >= self.end || self.kind_at(open) != Tok::LParen {
            return false;
        }
        let mut depth = 0u32;
        let mut i = open;
        while i < self.end {
            match self.kind_at(i) {
                Tok::LParen => depth += 1,
                Tok::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        let next = i + 1;
                        return next < self.end
                            && self.kind_at(next) == Tok::Dot
                            && (self.free_lines || !self.newline_before(next));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// `\Root.a.b`, `\.a.b`, `\Self`, or `\Self.a.b` (section 47): (root | None, step...).
    /// Each step is `Name` (ident or tuple index), `Real` (chained tuple indices like `\.0.1`), or a generic type
    /// `Call` inside a module-qualified root (`\core.option.Option(i32).some`). Stops before trailing `.method(...)`
    /// calls so `\Point.x.offset()` parses as `(\Point.x).offset()`.
    fn keypath(&mut self) -> NodeId {
        let m = self.mark();
        self.bump(); // `\`
        let mut is_bare_self = false;
        if self.at(Tok::Dot) {
            self.none();
        } else if self.at(Tok::LParen) {
            self.paren();
        } else if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
            if self.kind_at(self.pos + 1) == Tok::LParen
                && (self.free_lines || !self.newline_before(self.pos + 1))
            {
                let cm = self.mark();
                self.leaf(K::Name);
                self.within(true, |p| p.list(|p| p.arg()));
                self.finish(cm, K::Call);
            } else {
                is_bare_self = self.t.get_token_text(self.tok(self.pos)) == "Self";
                self.leaf(K::Name);
            }
        } else {
            self.expected("a root type or `.` after `\\`");
            return self.finish(m, K::Error);
        }

        let mut steps = 0usize;
        while self.at(Tok::Dot) && (self.free_lines || !self.newline_before(self.pos)) {
            let next = self.pos + 1;
            if matches!(self.kind_at(next), Tok::Identifier | Tok::RawIdentifier)
                && self.kind_at(next + 1) == Tok::LParen
                && (self.free_lines || !self.newline_before(next + 1))
                && !self.paren_followed_by_dot(next + 1)
            {
                break;
            }
            self.bump(); // `.`
            if self.at(Tok::IntLiteral) {
                self.leaf(K::Name);
            } else if self.at(Tok::RealLiteral) {
                self.leaf(K::Real);
            } else if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
                && self.kind_at(self.pos + 1) == Tok::LParen
                && (self.free_lines || !self.newline_before(self.pos + 1))
                && self.paren_followed_by_dot(self.pos + 1)
            {
                let cm = self.mark();
                self.leaf(K::Name);
                self.within(true, |p| p.list(|p| p.arg()));
                self.finish(cm, K::Call);
            } else {
                self.name("a field or member name after `.`");
            }
            steps += 1;
        }
        if steps == 0 && !is_bare_self {
            self.expected("`.` and a member name in key path");
            return self.finish(m, K::Error);
        }
        self.finish(m, K::KeyPath)
    }

    /// The value of `return` or `break`: only from the same line (section 44, rule 5).
    fn optional_value(&mut self) {
        if self.starts_expr(self.pos) && (self.free_lines || !self.newline_before(self.pos)) {
            self.expr();
        } else {
            self.none();
        }
    }

    /// `#if`, `#for`, `#match`, `#run e`, `#insert(e)`, `#code { }`, `#name`
    fn hash(&mut self) -> NodeId {
        let m = self.mark();
        self.bump();
        match self.kind() {
            // the old spellings: `#(e)` was a run (a splice in a quote), `#{ }` a quote
            Tok::LParen => {
                let (old, new, fix) = if self.quotes > 0 { ("#(", "#insert(e)", "insert") } else { ("#(", "#run e", "run ") };
                self.old_hash(old, new, fix);
                let kind = if self.quotes > 0 {
                    K::Insert
                } else {
                    self.has_run = true;
                    K::Run
                };
                self.within(true, |p| {
                    p.expr();
                });
                self.finish(m, kind)
            }
            Tok::LBrace => {
                self.old_hash("#{", "#code { }", "code ");
                self.quote_body();
                self.finish(m, K::Quote)
            }
            Tok::Identifier => {
                let w = self.word_at(self.pos).expect("a word");
                if w == self.w.run {
                    if self.quotes == 0 {
                        self.has_run = true;
                    }
                    self.bump();
                    let block = self.kind() == Tok::LBrace
                        && !self.op_is(self.pos + 1, self.w.bar)
                        && !self.op_is(self.pos + 1, self.w.bar_bar);
                    if block {
                        self.run_block();
                    } else {
                        self.expr();
                    }
                    return self.finish(m, K::Run);
                }
                if w == self.w.code && self.kind_at(self.pos + 1) == Tok::LBrace {
                    self.bump();
                    self.quote_body();
                    return self.finish(m, K::Quote);
                }
                if w == self.w.tokens && self.kind_at(self.pos + 1) == Tok::LBrace {
                    self.bump();
                    self.token_quote_body();
                    return self.finish(m, K::TokenQuote);
                }
                if w == self.w.insert && self.kind_at(self.pos + 1) == Tok::LParen && self.glued(self.pos + 1) {
                    self.bump();
                    self.within(true, |p| {
                        p.expr();
                    });
                    return self.finish(m, K::Insert);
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

    /// A quote's block: what is in it is code, and an old `#( )` in it meant a splice.
    fn quote_body(&mut self) {
        self.quotes += 1;
        self.block();
        self.quotes -= 1;
    }

    /// A `#tokens { ... }` body: collects arbitrary balanced tokens (`()`, `[]`, `{}`) and parses
    /// any `#insert(expr)` splices inside as direct `K::Insert` child nodes.
    fn token_quote_body(&mut self) {
        debug_assert!(self.at(Tok::LBrace));
        self.bump(); // `{`
        let mut stack: smallvec::SmallVec<[Tok; 8]> = smallvec::smallvec![Tok::RBrace];
        while !self.at_end() {
            if self.at(Tok::Hash)
                && self.kind_at(self.pos + 1) == Tok::Identifier
                && self.word_at(self.pos + 1) == Some(self.w.insert)
                && self.kind_at(self.pos + 2) == Tok::LParen
                && self.glued(self.pos + 2)
            {
                let im = self.mark();
                self.bump(); // `#`
                self.bump(); // `insert`
                self.within(true, |p| {
                    p.expr();
                });
                self.finish(im, K::Insert);
                continue;
            }
            match self.kind() {
                Tok::LParen => {
                    stack.push(Tok::RParen);
                    self.bump();
                }
                Tok::LBracket => {
                    stack.push(Tok::RBracket);
                    self.bump();
                }
                Tok::LBrace => {
                    stack.push(Tok::RBrace);
                    self.bump();
                }
                close @ (Tok::RParen | Tok::RBracket | Tok::RBrace) => {
                    if stack.len() == 1 {
                        if close == Tok::RBrace {
                            self.bump();
                            return;
                        }
                        self.expected("`}` to close `#tokens { ... }`");
                        self.bump();
                    } else if stack.last() == Some(&close) {
                        stack.pop();
                        self.bump();
                    } else {
                        self.expected("matching closing delimiter inside `#tokens { ... }`");
                        self.bump();
                    }
                }
                _ => {
                    self.bump();
                }
            }
        }
        self.expected("`}` to close `#tokens { ... }`");
    }

    /// `#(` or `#{` at the token after `#`: no longer written; the fix writes `fix` after the `#`.
    fn old_hash(&mut self, old: &str, new: &str, fix: &str) {
        let at = self.tok(self.pos);
        let tokens = self.t;
        let why = format!("write `{new}`");
        let help = "`#run e` runs now, `#code { }` is a quote, `#insert(e)` splices into one";
        self.report_with(self.pos - 1, OldHash::diag(old, new), |b| {
            b.fix(crate::report::insert_before(tokens, at, fix, why)).help(help)
        });
    }

    /// `5`, `2.5`; with a name glued to it, a suffixed literal (`5u8`, `2.5ms`, `3x`): (literal, `Name`).
    pub(super) fn literal(&mut self, kind: K) -> NodeId {
        let m = self.mark();
        let lit = self.leaf(kind);
        if self.at(Tok::Identifier) && self.glued(self.pos) {
            self.leaf(K::Name);
            return self.finish(m, K::Suffixed);
        }
        lit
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

    /// `[a, b]`, `[k: v]`, `[:]`, or type shorthands `[]T`, `[..]T`, `[N]T`.
    fn bracket(&mut self) -> NodeId {
        let m = self.mark();
        if self.kind_at(self.pos + 1) == Tok::RBracket && self.starts_type_after_bracket(self.pos + 2) {
            self.bump(); // `[`
            self.bump(); // `]`
            self.bracket_elem_ty();
            return self.finish(m, K::SliceType);
        }
        if self.op_is(self.pos + 1, self.w.dot_dot)
            && self.kind_at(self.pos + 2) == Tok::RBracket
            && self.starts_type_after_bracket(self.pos + 3)
        {
            self.bump(); // `[`
            self.bump(); // `..`
            self.bump(); // `]`
            self.bracket_elem_ty();
            return self.finish(m, K::VecType);
        }
        let mut dict = false;
        let mut has_dyn = false;
        let mut count = 0usize;
        self.within(true, |p| {
            if p.at(Tok::Colon) {
                p.bump();
                dict = true;
                return;
            }
            p.list(|p| {
                count += 1;
                let em = p.mark();
                if p.at(Tok::Operator)
                    && p.t.get_token_text(p.tok(p.pos)) == "?"
                    && (p.pos + 1 >= p.end || p.kind_at(p.pos + 1) == Tok::Comma)
                {
                    p.bump();
                    p.finish(em, K::DynDim);
                    has_dyn = true;
                    return;
                }
                p.expr();
                if p.eat(Tok::Colon) {
                    p.expr();
                    p.finish(em, K::Entry);
                    dict = true;
                }
            })
        });
        if !dict && count == 1 && !has_dyn && self.starts_type_after_bracket(self.pos) {
            self.bracket_elem_ty();
            return self.finish(m, K::ArrayType);
        }
        if !dict && count >= 1 && (count > 1 || has_dyn) && self.starts_type_after_bracket(self.pos) {
            self.bracket_elem_ty();
            return self.finish(m, K::TensorType);
        }
        self.finish(m, if dict { K::Dict } else { K::Array })
    }

    /// True when the token at `at` (immediately following `]` on the same line) starts an element type `T`
    /// for `[]T`, `[..]T`, or `[N]T` (distinguishing `[3][4]i32` from `[x][0]` indexing).
    fn starts_type_after_bracket(&self, at: usize) -> bool {
        if at >= self.end || self.newline_before(at) {
            return false;
        }
        match self.kind_at(at) {
            Tok::RawIdentifier | Tok::Dollar | Tok::LParen => true,
            Tok::Operator => {
                let txt = self.t.get_token_text(self.tok(at));
                !txt.is_empty()
                    && txt.bytes().all(|b| b == b'?' || b == b'*')
                    && self.glued(at + 1)
                    && self.starts_type_after_bracket(at + 1)
            }
            Tok::Identifier => {
                let Some(w) = self.word_at(at) else { return false };
                !(w == self.w.is
                    || w == self.w.else_
                    || w == self.w.where_
                    || w == self.w.pre
                    || w == self.w.post
                    || w == self.w.decreases
                    || w == self.w.increases
                    || w == self.w.to
                    || w == self.w.within
                    || w == self.w.in_
                    || w == self.w.return_
                    || w == self.w.break_
                    || w == self.w.continue_
                    || w == self.w.defer
                    || w == self.w.unsafe_
                    || w == self.w.use_
                    || w == self.w.extend)
            }
            Tok::LBracket => {
                // Nested `[...]T` or dict type `[K: V]`: scan to matching `]` on the same line.
                let mut depth = 0usize;
                let mut has_colon = false;
                let mut j = at;
                while j < self.end && !self.newline_before(j) {
                    match self.kind_at(j) {
                        Tok::LBracket => depth += 1,
                        Tok::Colon if depth == 1 => has_colon = true,
                        Tok::RBracket => {
                            depth -= 1;
                            if depth == 0 {
                                return has_colon || self.starts_type_after_bracket(j + 1);
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                false
            }
            _ => false,
        }
    }

    /// Parses the element type `T` of `[]T`, `[..]T`, or `[N]T` (stopping before infix `!`, `within`, `=`, `{`, etc.).
    fn bracket_elem_ty(&mut self) {
        if self.at_word(self.w.fn_) || self.at_word(self.w.some) {
            self.ty();
        } else {
            let saved = std::mem::replace(&mut self.no_brace, true);
            pratt::expr_bp(self, &Expr, PREFIX * 2);
            self.no_brace = saved;
        }
    }

    /// `{ statements }`, `{ |params| statements }`, `{ [captures] |params| statements }`, or `{ [captures] statements }`
    fn brace_expr(&mut self) -> NodeId {
        let next = self.pos + 1;
        if self.op_is(next, self.w.bar) || self.op_is(next, self.w.bar_bar) {
            // `a ?? { |err| ... }`: a block that names the error, not a closure (section 42)
            let handler = self.pos > 0 && self.op_is(self.pos - 1, self.w.coalesce);
            let kind = if handler { K::Handler } else { K::Closure };
            return self.closure(false, kind);
        }
        if self.kind_at(next) == Tok::LBracket && self.is_closure_capture_list(next) {
            return self.closure(true, K::Closure);
        }
        self.block()
    }

    /// Lookahead deciding whether `{ [...] ... }` starts a closure capture list rather than a block whose
    /// first statement is an array/dict literal (e.g. `{ [1, 2, 3] }`).
    fn is_closure_capture_list(&self, lbracket: usize) -> bool {
        let close = self.closer(lbracket);
        if close <= lbracket || close >= self.end {
            return false;
        }
        let after = close + 1;
        if after >= self.end {
            return false;
        }
        // `{ [...] |...| ... }`, `{ [...] || ... }`, `{ [...] -> R ... }`: unambiguously a closure.
        if self.op_is(after, self.w.bar)
            || self.op_is(after, self.w.bar_bar)
            || self.kind_at(after) == Tok::Arrow
        {
            return true;
        }
        // Check whether `[...]` contains capture-only syntax (`..`, `move x`, `in x`, `inout x`, `&x`, `x = e`).
        let inside = lbracket + 1;
        let has_capture_marker = inside < close
            && (self.op_is(inside, self.w.dot_dot)
                || self.op_is(inside, self.w.amp)
                || (self.kind_at(inside) == Tok::Identifier
                    && (self.w.is_mode(self.t.get_identifier(self.tok(inside)))
                        || (inside + 1 < close && self.kind_at(inside + 1) == Tok::Eq))));
        if has_capture_marker && self.kind_at(after) != Tok::RBrace {
            return true;
        }
        // Same-line expression immediately after `]` (e.g. `{ [factor] $0 * factor }`, `{ [] 42 }`):
        // an array literal cannot be followed by a space-separated expression on the same line.
        if !self.newline_before(after) && self.starts_expr(after) {
            let k = self.kind_at(after);
            let is_postfix_or_infix = matches!(k, Tok::Dot | Tok::LBracket | Tok::LParen) && self.glued(after)
                || (k == Tok::Operator && self.info(after).infix.is_some());
            if !is_postfix_or_infix {
                return true;
            }
        }
        false
    }

    pub(super) fn block(&mut self) -> NodeId {
        self.block_of(false)
    }

    /// `pre c` and `post c`, one after another, in the scope that is open.
    fn clauses(&mut self) {
        while self.at_word(self.w.pre) || self.at_word(self.w.post) || self.at_word(self.w.decreases) || self.at_word(self.w.increases) {
            let post = self.at_word(self.w.post);
            let kind = if post {
                K::Post
            } else if self.at_word(self.w.decreases) {
                K::Decreases
            } else if self.at_word(self.w.increases) {
                K::Increases
            } else {
                K::Pre
            };
            let clause = self.mark();
            self.bump();
            if post {
                // `result`, in scope for this clause only
                self.open_scope();
                let binder = self.mark();
                let binder = self.finish(binder, K::ResultName);
                self.declare_implicit(binder, self.w.result);
            }
            let no_brace = std::mem::replace(&mut self.no_brace, true);
            let in_clause = std::mem::replace(&mut self.in_clause, true);
            // (a `=` after it starts an `= expr` body, not an assignment)
            pratt::expr_bp(self, &Expr, NO_ASSIGN);
            if kind == K::Increases {
                if self.at_word(self.w.to) {
                    self.bump();
                    pratt::expr_bp(self, &Expr, NO_ASSIGN);
                }
            }
            self.in_clause = in_clause;
            self.no_brace = no_brace;
            if post {
                self.close_scope();
            }
            self.finish(clause, kind);
        }
    }

    /// The clauses of a declaration with no body.
    pub(super) fn bodiless_clauses(&mut self) -> NodeId {
        let m = self.mark();
        self.open_scope();
        self.clauses();
        self.close_scope();
        self.finish(m, K::Clauses)
    }

    /// Whether the clauses at this position are followed by a body (`{` or `=`). One that has none ends with its line: at a line that
    /// starts a name or an attribute after a token that can end an expression.
    pub(super) fn clauses_have_body(&self) -> bool {
        let mut depth = 0i32;
        let mut i = self.pos;
        loop {
            let kind = self.kind_at(i);
            if depth == 0 {
                if matches!(kind, Tok::LBrace | Tok::Eq) {
                    return true;
                }
                let ends = |k: Tok| matches!(k, Tok::Identifier | Tok::RParen | Tok::RBracket | Tok::IntLiteral | Tok::StringLiteral | Tok::TrueLiteral | Tok::FalseLiteral | Tok::CharLiteral);
                if i > self.pos
                    && self.newline_before(i)
                    && !matches!(self.word_at(i), Some(w) if w == self.w.pre || w == self.w.post || w == self.w.decreases || w == self.w.increases)
                    && matches!(kind, Tok::Identifier | Tok::At)
                    && ends(self.kind_at(i - 1))
                {
                    return false;
                }
            }
            match kind {
                Tok::FileEnd => return false,
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => depth -= 1,
                Tok::LBrace => depth += 1,
                Tok::RBrace if depth == 0 => return false,
                Tok::RBrace => depth -= 1,
                _ => {}
            }
            i += 1;
        }
    }

    /// `pre c ... { statements }`: the body of a function that says what its caller owes. The `Block` starts at the first clause and
    /// holds each as a statement of its own, so the parameters are in scope and it is checked as the body is.
    pub(super) fn clause_block(&mut self) -> NodeId {
        let m = self.mark();
        let saved = std::mem::replace(&mut self.items, false);
        self.open_scope();
        let depth = self.open_scopes.len();
        self.clauses();
        if self.at(Tok::LBrace) {
            self.within(false, |p| p.statements());
        } else if self.at(Tok::Eq) {
            // `pre c = e`: the body is what `return e` would be, a statement after the clauses
            self.bump();
            let ret = self.mark();
            self.expr();
            self.finish(ret, K::Return);
        } else {
            self.unexpected("`{` or `=`, a body, after `pre`");
        }
        self.open_scopes.truncate(depth);
        self.close_scope();
        self.items = saved;
        self.finish(m, K::Block)
    }

    /// The block of `#run { ... }`, built as the call of a `fn()` with no parameters: `(fn() { ... })()`. A block of one
    /// expression gives its value (`fn() = expr`); a longer one gives what its `return` says, as any `fn` body does, and
    /// `return` may be written either way.
    fn run_block(&mut self) -> NodeId {
        let call = self.mark();
        let func = self.mark();
        self.open_scope();
        self.none(); // the flavour
        let params = self.mark();
        self.finish(params, K::Params);
        self.none(); // the result type: inferred
        self.none(); // `where`
        let body = self.mark();
        let block = self.block();
        let (first, second) = {
            let mut statements = self.b.cst().children_of(block).iter().filter_map(|c| match c {
                CstChild::Node(n) => Some(n),
                CstChild::Token(_) => None,
            });
            (statements.next(), statements.next())
        };
        let single = match (first, second) {
            (Some(only), None) => !matches!(
                self.kind_of(only),
                K::Var | K::Const | K::Assign | K::Return | K::Yield | K::Break | K::Continue | K::Discard | K::Defer
            ),
            _ => false,
        };
        if single {
            self.finish(body, K::ExprBody);
        }
        self.close_scope();
        self.finish(func, K::Fn);
        self.finish(call, K::Call)
    }

    /// A block of items (`.itemBlock`: the branches of `using #if` at item level).
    pub(super) fn item_block(&mut self) -> NodeId {
        self.block_of(true)
    }

    pub(super) fn block_of(&mut self, items: bool) -> NodeId {
        if !self.at(Tok::LBrace) {
            return self.unexpected("`{`");
        }
        let m = self.mark();
        let saved = std::mem::replace(&mut self.items, items);
        if !items {
            self.open_scope();
        }
        let depth = self.open_scopes.len();
        self.within(false, |p| p.statements());
        if !items {
            // a `.some(x) := v else { }` opened a scope for what follows it
            self.open_scopes.truncate(depth);
            self.close_scope();
        }
        self.items = saved;
        self.finish(m, K::Block)
    }

    /// `{ [captures] |a, b: T| -> R  statements }` or `{ [captures] statements }`
    fn closure(&mut self, has_captures: bool, kind: K) -> NodeId {
        let m = self.mark();
        let saved = std::mem::replace(&mut self.items, false);
        let mut cap_items: smallvec::SmallVec<[NodeId; 4]> = smallvec::SmallVec::new();
        self.within(false, |p| {
            // Parse `[captures]` in the *outer* scope so source names and `n = expr` initializers
            // resolve against the enclosing bindings, then open the closure scope and bind each item.
            if has_captures {
                p.capture_list(&mut cap_items);
            } else {
                p.none();
            }
            p.open_scope();
            if let Some(&scope) = p.open_scopes.last() {
                for &item in &cap_items {
                    p.bind_capture_item(item, scope);
                }
            }
            if p.op_is(p.pos, p.w.bar) || p.op_is(p.pos, p.w.bar_bar) {
                p.closure_params();
            } else {
                p.none();
            }
            if p.eat(Tok::Arrow) {
                p.ty();
            } else {
                p.none();
            }
            let bm = p.mark();
            let depth = p.open_scopes.len();
            p.statements();
            p.finish(bm, K::Block);
            p.open_scopes.truncate(depth);
            p.close_scope();
        });
        self.items = saved;
        self.finish(m, kind)
    }

    /// `[move buf, in cfg, &sum, inout count, n = x + 1, ..]`
    fn capture_list(&mut self, items: &mut smallvec::SmallVec<[NodeId; 4]>) {
        let m = self.mark();
        self.within(true, |p| {
            p.list(|p| {
                if p.op_is(p.pos, p.w.dot_dot) {
                    let rm = p.mark();
                    p.bump();
                    p.finish(rm, K::CaptureRest);
                    return;
                }
                let im = p.mark();
                if p.op_is(p.pos, p.w.amp) {
                    let mm = p.mark();
                    p.bump();
                    p.finish(mm, K::Mode);
                } else if p.at(Tok::Identifier)
                    && p.w.is_mode(p.t.get_identifier(p.tok(p.pos)))
                    && matches!(p.kind_at(p.pos + 1), Tok::Identifier | Tok::RawIdentifier)
                {
                    let mm = p.mark();
                    p.bump();
                    p.finish(mm, K::Mode);
                } else {
                    p.none();
                }
                p.name("a capture variable name");
                if p.eat(Tok::Eq) {
                    p.expr();
                } else {
                    p.none();
                }
                let item = p.finish(im, K::CaptureItem);
                items.push(item);
            });
        });
        self.finish(m, K::CaptureList);
    }

    /// `|a, b|` or `||`
    pub(super) fn closure_params(&mut self) {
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
            self.pattern_one();
            if self.eat(Tok::Colon) {
                self.ty()
            } else {
                self.none()
            };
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
pub(super) struct Expr;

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
                if p.no_brace && p.at_labeled_block(i) {
                    return None;
                }
                let w = p.word_at(i)?;
                if w == p.w.is {
                    Some(Group::Comparison.infix(1).node(K::Is))
                } else if w == p.w.within {
                    // `u32 within 0..=100`: a restricted integer type (section 24)
                    Some(Group::Comparison.infix(1).node(K::Within))
                } else {
                    None
                }
            }
            Tok::Operator => {
                // `<=>` is a bidirectional rewrite-clause arrow, not an expression operator.
                if p.op_is(i, p.w.iff) {
                    return None;
                }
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
                let compound_type_prefix = !alone && p.glued(i + 1) && {
                    let txt = p.t.get_token_text(p.tok(i));
                    !txt.is_empty() && txt.bytes().all(|b| b == b'?' || b == b'*')
                };
                ((p.info(i).prefix && !alone) || compound_type_prefix)
                    .then(|| Prefix::new(PREFIX).node(K::Prefix))
            }
            // `move b`, `inout x` as a value (`f(buf = move b)`); `move {` is a closure. A mode word glued to what follows
            // (`out.m[i]`, `out[0]`, `in(x)`) is a name: a marker is a separate word
            Tok::Identifier => {
                if p.no_brace && p.at_labeled_block(i) {
                    return None;
                }
                let w = p.word_at(i)?;
                let mode = p.w.is_mode(w);
                (mode
                    && p.starts_expr(i + 1)
                    && !p.glued(i + 1)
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
            // `e.(T)`: the type `e` is (a call overloaded on its result picks by it)
            Tok::Dot if p.kind_at(i + 1) == Tok::LParen && p.glued(i + 1) => Some(Postfix::new(POSTFIX, 1).node(K::Ascribe)),
            // `T.{ a = 1 }`: typed struct literal (matches `.{ a = 1 }`, works in heads and for lowercase types)
            Tok::Dot if p.glued(i) && p.kind_at(i + 1) == Tok::LBrace && p.glued(i + 1) => {
                Some(Postfix::new(POSTFIX, 1).node(K::StructLit))
            }
            // Do not chain a newline-leading `.variant` / `.member` onto a block-ending form (`if { ... }\n.some(x)`).
            Tok::Dot if !p.free_lines && p.newline_before(i) && matches!(p.kind_of(lhs), K::Form | K::Block) => None,
            Tok::Dot => Some(Postfix::new(POSTFIX, 1).node(K::Member)),
            Tok::LParen => Some(Postfix::new(POSTFIX, 0).node(K::Call)),
            Tok::LBracket => Some(Postfix::new(POSTFIX, 0).node(K::Index)),
            Tok::LBrace if !p.no_brace && p.takes_trailing_closure(lhs) => {
                Some(Postfix::new(POSTFIX, 0).node(K::Call))
            }
            Tok::Identifier
                if !p.no_brace
                    && p.takes_trailing_closure(lhs)
                    && (p.at_labeled_block(i)
                        || p.at_move_closure(i)
                        || (p.at_named_trailing_closure(i) && !p.newline_before(i))) =>
            {
                Some(Postfix::new(POSTFIX, 0).node(K::Call))
            }
            Tok::RawIdentifier
                if !p.no_brace
                    && p.takes_trailing_closure(lhs)
                    && p.at_named_trailing_closure(i)
                    && !p.newline_before(i) =>
            {
                Some(Postfix::new(POSTFIX, 0).node(K::Call))
            }
            Tok::Operator => {
                // `p.*`: the dereference (Zig's), postfix whatever follows it (`p.*.field`, `p.* = v`)
                if p.op_is(i, p.w.dot_star) {
                    return Some(Postfix::new(POSTFIX, 1).node(K::Postfix));
                }
                // `e?`: postfix propagation operator, always postfix when glued (`x?.field`, `f()?.bar()`, `a()?[0]`)
                if p.op_is(i, p.w.question) && p.glued(i) {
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
            // `a..b:step`, `..:step`, `..b:step`, `a..:step`, `a..=b:step`: range step syntax
            Tok::Colon if p.is_range_node(lhs) && p.starts_expr(i + 1) => {
                Some(Postfix::new(super::RANGE - 1, 1).node(K::Binary))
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
                // `e.(T)`
                Tok::LParen => {
                    p.within(true, |p| {
                        p.ty();
                    });
                }
                // `T.{ a = 1, b = 2 }`
                Tok::LBrace => {
                    p.within(true, |p| p.list(|p| p.field_init()));
                }
                Tok::Identifier | Tok::RawIdentifier | Tok::IntLiteral => {
                    p.leaf(K::Name);
                }
                // `x.#insert(name)`: a member named at compile time (section 40); `x.#(name)` is the old spelling
                Tok::Hash
                    if p.glued(p.pos + 1)
                        && (p.kind_at(p.pos + 1) == Tok::LParen
                            || (p.kind_at(p.pos + 1) == Tok::Identifier && p.word_at(p.pos + 1) == Some(p.w.insert))) =>
                {
                    p.hash();
                }
                _ => {
                    p.unexpected("a member name after `.`");
                }
            },
            Tok::LParen => {
                p.within(true, |p| p.list(|p| p.arg()));
                if p.trailing_closure_here() {
                    p.trailing_closures();
                }
            }
            Tok::LBracket => {
                p.within(true, |p| {
                    p.list(|p| {
                        if p.op_is(p.pos, p.w.ellipsis) && p.glued(p.pos + 1) {
                            let m = p.mark();
                            p.bump();
                            p.expr();
                            p.finish(m, K::Spread);
                        } else {
                            p.expr();
                        }
                    })
                });
            }
            Tok::LBrace | Tok::Identifier | Tok::RawIdentifier => {
                p.trailing_closures();
            }
            Tok::Colon => {
                pratt::expr_bp(p, self, super::RANGE);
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
pub(super) struct TupleNames {
    first: Option<bool>,
    pub(super) named: bool,
}

impl TupleNames {
    pub(super) fn element(&mut self, p: &mut Parser<'_>, at: usize, named: bool) {
        match self.first {
            None => self.first = Some(named),
            Some(first) if first != named => p.report(at, MixedTupleNames::diag()),
            Some(_) => {}
        }
        self.named |= named;
    }
}
