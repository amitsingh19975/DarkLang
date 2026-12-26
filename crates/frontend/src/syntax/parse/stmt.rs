//! File, statements, declarations, attributes, `use` / `use.syntax`, `extend`, and `where`.

use dark_lang_common::cst::Mark;
use dark_lang_common::pratt;
use dark_lang_diagnostics::errors::diganostic_error::{DuplicateOperator, StatementNotEnded, UnknownSyntaxModule};

use super::expr::Expr;
use super::{NO_ASSIGN, Parser};
use crate::syntax::Tok;
use crate::syntax::ops::declaration as operator_declaration;
use crate::syntax::tree::{NodeId, NodeKind as K};

impl Parser<'_> {
    pub(super) fn file(&mut self) {
        let m = self.mark();
        self.bump(); // the file's start
        self.statements();
        self.end = self.t.size();
        self.bump(); // its end
        self.finish(m, K::File);
    }

    /// Statements up to `self.end`.
    pub(super) fn statements(&mut self) {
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
    pub(super) fn at_meta_attrs(&self) -> bool {
        self.at(Tok::Hash)
            && self.kind_at(self.pos + 1) == Tok::LBracket
            && self.glued(self.pos + 1)
    }

    /// `.name(...) :=` / `.name :=` (`Some(false)`) or `.name(...) ::` / `.name ::` (`Some(true)`).
    fn at_let_or_const_else(&self) -> Option<bool> {
        if !(self.at(Tok::Dot) && self.glued(self.pos + 1) && matches!(self.kind_at(self.pos + 1), Tok::Identifier | Tok::RawIdentifier)) {
            return None;
        }
        let mut i = self.pos + 2;
        if self.kind_at(i) == Tok::LParen && self.glued(i) {
            let mut depth = 0usize;
            loop {
                match self.kind_at(i) {
                    Tok::LParen => depth += 1,
                    Tok::RParen => depth -= 1,
                    Tok::LBrace | Tok::RBrace | Tok::Semi => return None,
                    _ => {}
                }
                i += 1;
                if depth == 0 {
                    break;
                }
            }
        }
        if self.kind_at(i) == Tok::Colon && self.kind_at(i + 1) == Tok::Eq {
            Some(false)
        } else if self.kind_at(i) == Tok::ColonColon {
            Some(true)
        } else {
            None
        }
    }

    /// `.some(x) := value else { return }` or `.record(r) :: value else { return }`
    fn let_else(&mut self, is_const: bool) {
        let m = self.mark();
        // the names are the statements' after it, so the value and the `else` block do not see them
        self.open_scope();
        let pattern = self.pattern();
        self.close_scope();
        if is_const {
            self.bump(); // `::`
        } else {
            self.bump(); // `:`
            self.bump(); // `=`
        }
        // (`else` is no operator, so the value ends before it)
        let saved = std::mem::replace(&mut self.no_brace, true);
        pratt::expr_bp(self, &Expr, NO_ASSIGN);
        self.no_brace = saved;
        if self.at_word(self.w.else_) {
            self.bump();
            self.block();
        } else {
            self.unexpected("`else { ... }`, which leaves when the pattern does not match");
        }
        self.finish(m, if is_const { K::ConstElse } else { K::LetElse });
        self.open_scope();
        self.declare_pattern(pattern);
    }

    pub(super) fn statement(&mut self) {
        if !self.open_scopes.is_empty()
            && let Some(is_const) = self.at_let_or_const_else()
        {
            return self.let_else(is_const);
        }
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
            if w == self.w.rewrite {
                let m = self.mark();
                self.none();
                self.rewrite_after_attrs(m);
                return;
            }
            if w == self.w.defer {
                let m = self.mark();
                self.bump();
                if self.at(Tok::LBrace) {
                    self.block();
                } else if self.at_labeled_block(self.pos) {
                    let lm = self.mark();
                    self.leaf(K::Name);
                    self.bump(); // `@`
                    self.block();
                    self.finish(lm, K::Labeled);
                } else if !self.statement_form() {
                    self.expr();
                }
                self.finish(m, K::Defer);
                return;
            }
            // `outer@{ ... }`, `outer@ { ... }`
            if self.at_labeled_block(self.pos) {
                let m = self.mark();
                self.leaf(K::Name);
                self.bump(); // `@`
                self.block();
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
        let first = self.pos;
        let count = self.attrs();
        // `#[test] { ... }` among declarations: a block of tests
        if self.items && self.at(Tok::LBrace) && (first..self.pos).any(|i| self.word_at(i) == Some(self.w.test)) {
            self.block_of(true);
            self.finish(m, K::Attributed);
            return;
        }
        // `@import(lib) { ... }` / `@export(cc = .c) { ... }`: the attribute is every declaration's in the block
        let links = |i| self.kind_at(i) == Tok::At && [Some(self.w.import), Some(self.w.export)].contains(&self.word_at(i + 1));
        if self.items && self.at(Tok::LBrace) && (first..self.pos).any(links) {
            self.block_of(true);
            let block = self.finish(m, K::Attributed);
            self.link_blocks.push(block);
            return;
        }
        if self.starts_declaration() {
            return self.declaration(m);
        }
        if self.at_word(self.w.rewrite) {
            self.rewrite_after_attrs(m);
            return;
        }
        // `@contract(no_resize(a)) unsafe { ... }`: a promise for the block
        if self.at_word(self.w.unsafe_) && self.kind_at(self.pos + 1) == Tok::LBrace {
            self.bump();
            self.block();
            self.finish(m, K::Unsafe);
            return;
        }
        if self.at_word(self.w.use_)
            && self.kind_at(self.pos + 1) == Tok::Dot
            && self.glued(self.pos + 1)
            && self.word_at(self.pos + 2) == Some(self.w.export)
            && self.glued(self.pos + 2)
        {
            self.bump(); // `use`
            self.use_export_tail(m);
            return;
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
    pub(super) fn attrs(&mut self) -> usize {
        self.attrs_until(false)
    }

    pub(super) fn value_attrs(&mut self) -> usize {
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
                if self.kind_at(self.pos + 1) == Tok::LParen && self.glued(self.pos + 1) {
                    self.bump(); // `@`
                    self.within(true, |p| {
                        p.list(|p| {
                            let am = p.mark();
                            p.path();
                            if p.at(Tok::LParen) && p.glued(p.pos) {
                                p.within(true, |p| p.list(|p| p.arg()));
                            }
                            p.finish(am, K::Attr);
                            n += 1;
                        });
                    });
                    continue;
                }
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
    pub(super) fn path(&mut self) -> NodeId {
        let m = self.mark();
        let mut e = self.name("a name");
        while self.at(Tok::Dot) && self.glued(self.pos) {
            self.bump();
            self.name("a name after `.`");
            e = self.finish(m, K::Member);
        }
        e
    }

    pub(super) fn name(&mut self, what: &str) -> NodeId {
        if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier) {
            return self.leaf(K::Name);
        }
        self.unexpected(what)
    }

    /// Puts an `@operator` declaration in force from here to the end of the block.
    fn declare_operator(&mut self, at: usize) {
        let Some((id, info)) = operator_declaration(self.t, at) else { return };
        // the stdlib's own operators may be written again as they are, never regrouped
        let regrouped = matches!((self.cx.ops.get(id).infix, info.infix), (Some(a), Some(b)) if a != b);
        if regrouped || self.declared_operator(id).overlaps(info) {
            let text = self.text(at);
            self.report(at, DuplicateOperator::diag(&text));
            return;
        }
        self.operators.push((id, info));
    }

    /// `name :: value`, `name := value`, `name: T = value`, `name: T`, after its attributes (or a `None`) from `m`.
    fn declaration(&mut self, m: Mark) {
        let at = self.pos;
        if self.at(Tok::Operator) {
            self.leaf(K::Name);
        } else {
            self.path();
        }
        if self.eat(Tok::ColonColon) {
            self.none();
            self.expr();
            self.finish(m, K::Const);
            self.declare_operator(at);
            return;
        }
        self.bump(); // `:`
        if self.eat(Tok::Eq) {
            self.none();
            self.expr();
        } else {
            self.ty();
            if self.eat(Tok::Colon) {
                self.expr();
                self.finish(m, K::Const);
                return;
            }
            if self.eat(Tok::Eq) {
                self.expr();
            } else {
                self.none();
            }
        }
        self.finish(m, K::Var);
    }

    /// `use a.b`, `use .x.{ y, z }`, and as a value `use @compiler(x)` (section 5).
    pub(super) fn use_(&mut self) -> NodeId {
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
        if self.at(Tok::Dot)
            && self.glued(self.pos)
            && self.word_at(self.pos + 1) == Some(self.w.export)
            && self.glued(self.pos + 1)
        {
            self.none();
            return self.use_export_tail(m);
        }
        if self.at(Tok::At) {
            self.value_attrs();
            if self.at(Tok::Dot) && self.kind_at(self.pos + 1) == Tok::LBrace {
                self.bump();
                let lm = self.mark();
                self.within(true, |p| {
                    p.list(Self::imported_name)
                });
                self.finish(lm, K::UseList);
            } else {
                self.none();
            }
            return self.finish(m, K::Use);
        }
        self.use_path_and_list();
        self.finish(m, K::Use)
    }

    /// A name or an operator in a `use` list.
    fn imported_name(&mut self) {
        if self.at(Tok::Operator) {
            self.leaf(K::Name);
        } else {
            self.name("a name to import");
        }
    }

    /// `[@private] use.export a.b`, `use.export .x.{ y, z }`: re-exports names (and extensions / `fn.ident` for globs).
    fn use_export_tail(&mut self, m: Mark) -> NodeId {
        self.bump(); // `.`
        self.bump(); // `export`
        self.use_path_and_list();
        self.finish(m, K::UseExport)
    }

    /// Parses the target module/item path and optional `.{ a, b }` list shared by `use` and `use.export`.
    fn use_path_and_list(&mut self) {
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
                p.list(Self::imported_name)
            });
            self.finish(lm, K::UseList);
        } else {
            self.none();
        }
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
        let found_group = self
            .cx
            .import_groups
            .iter()
            .find(|(i, _)| *i == at)
            .map(|(_, g)| *g)
            .or_else(|| self.forms.import_at(at));
        match found_group {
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

    /// `extend T: A, B where c { items }`
    fn extend(&mut self) {
        let m = self.mark();
        self.bump();
        self.ty();
        self.supers();
        self.where_();
        if self.at(Tok::LBrace) {
            self.within(false, |p| p.statements());
        } else {
            self.unexpected("`{` and the extension's members");
        }
        self.finish(m, K::Extend);
    }

    /// `: A, B(x)`: the traits a trait refines or an extension conforms to (Swift's protocol list), or a `None`.
    pub(super) fn supers(&mut self) {
        if !self.at(Tok::Colon) {
            self.none();
            return;
        }
        let m = self.mark();
        self.bump();
        loop {
            self.ty();
            if !self.eat(Tok::Comma) {
                break;
            }
        }
        self.finish(m, K::Supers);
    }

    /// `where c`, or a `None`.
    pub(super) fn where_(&mut self) -> NodeId {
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

    /// `rewrite(params) [where c] { clauses... }` or `rewrite(params) [where c] => clause`.
    /// Called with `m` already opened and `attrs | None` already emitted.
    pub(super) fn rewrite_after_attrs(&mut self, m: dark_lang_common::cst::Mark) -> NodeId {
        self.bump(); // `rewrite`
        self.open_scope();
        if self.at(Tok::LParen) {
            self.params(false);
        } else {
            self.none();
        }
        self.where_();
        if self.eat(Tok::FatArrow) {
            self.rewrite_clause();
        } else if self.at(Tok::LBrace) {
            self.within(false, |p| {
                while !p.at_end() && !p.at(Tok::RBrace) {
                    let before = p.pos;
                    if p.eat(Tok::Semi) {
                        continue;
                    }
                    p.rewrite_clause();
                    let _ = p.eat(Tok::Semi);
                    let _ = p.eat(Tok::Comma);
                    if p.pos == before {
                        p.bump();
                    }
                }
            });
        } else {
            self.unexpected("`{` or `=>` after `rewrite` header");
        }
        self.close_scope();
        self.finish(m, K::Rewrite)
    }

    /// One rewrite clause: `pat [, pat...] [if guard] (=> | <=>) rhs [if guard]`.
    fn rewrite_clause(&mut self) -> NodeId {
        let m = self.mark();
        let pats_m = self.mark();
        loop {
            self.rewrite_lhs_pat();
            if !self.eat(Tok::Comma) {
                break;
            }
        }
        self.finish(pats_m, K::Tuple);
        // Optional pre-arrow `if guard`
        let has_pre_guard = if self.at_word(self.w.if_) {
            self.bump();
            let saved = std::mem::replace(&mut self.no_brace, true);
            pratt::expr_bp(self, &Expr, NO_ASSIGN);
            self.no_brace = saved;
            true
        } else {
            self.none();
            false
        };
        // `=>` or `<=>`
        let bidir = if self.eat(Tok::FatArrow) {
            false
        } else if self.op_is(self.pos, self.w.iff) {
            self.bump();
            true
        } else {
            self.unexpected("`=>` or `<=>` in rewrite clause");
            false
        };
        if self.at(Tok::LBrace) {
            self.rewrite_rhs_block();
        } else {
            self.expr();
        }
        // Optional trailing `if guard` on the same line (`lhs => rhs if cond`)
        let has_post_guard = if !has_pre_guard && self.at_word(self.w.if_) && !self.newline_before(self.pos) {
            self.bump();
            let saved = std::mem::replace(&mut self.no_brace, true);
            pratt::expr_bp(self, &Expr, NO_ASSIGN);
            self.no_brace = saved;
            true
        } else {
            false
        };
        let id = self.finish(m, K::RewriteClause);
        let flags = (u32::from(bidir)) | (u32::from(has_post_guard) << 1);
        if let Some(nz) = std::num::NonZeroU32::new(flags) {
            self.b.set_data(id, nz);
        }
        id
    }

    /// One LHS pattern in a rewrite clause: either `name := expr` (bound pattern for multi-pattern joins) or `expr`.
    fn rewrite_lhs_pat(&mut self) {
        if matches!(self.kind(), Tok::Identifier | Tok::RawIdentifier)
            && self.kind_at(self.pos + 1) == Tok::Colon
            && self.kind_at(self.pos + 2) == Tok::Eq
        {
            let m = self.mark();
            self.none(); // attrs
            self.leaf(K::Name);
            self.bump(); // `:`
            self.none(); // type
            self.bump(); // `=`
            let saved = std::mem::replace(&mut self.no_brace, true);
            pratt::expr_bp(self, &Expr, NO_ASSIGN);
            self.no_brace = saved;
            self.finish(m, K::Var);
            return;
        }
        let saved = std::mem::replace(&mut self.no_brace, true);
        pratt::expr_bp(self, &Expr, NO_ASSIGN);
        self.no_brace = saved;
    }

    /// `{ stmt; ...; name => expr; ... }`: block on the RHS of a rewrite clause (supports bindings and `bind => expr` arms).
    fn rewrite_rhs_block(&mut self) -> NodeId {
        let m = self.mark();
        self.open_scope();
        self.within(false, |p| {
            while !p.at_end() && !p.at(Tok::RBrace) {
                let before = p.pos;
                if p.eat(Tok::Semi) {
                    continue;
                }
                // Check for `lhs => rhs` inside a multi-pattern RHS block:
                if matches!(p.kind(), Tok::Identifier | Tok::RawIdentifier)
                    && p.kind_at(p.pos + 1) == Tok::FatArrow
                {
                    let cm = p.mark();
                    let pm = p.mark();
                    p.leaf(K::Name);
                    p.finish(pm, K::Tuple);
                    p.none(); // no guard
                    p.bump(); // `=>`
                    p.expr();
                    p.finish(cm, K::RewriteClause);
                } else {
                    p.statement();
                }
                let _ = p.eat(Tok::Semi);
                if p.pos == before {
                    p.bump();
                }
            }
        });
        self.close_scope();
        self.finish(m, K::Block)
    }
}
