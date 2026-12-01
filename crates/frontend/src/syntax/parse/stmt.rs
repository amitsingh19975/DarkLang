//! File, statements, declarations, attributes, `use` / `use.syntax`, `extend`, and `where`.

use dark_lang_common::cst::Mark;
use dark_lang_common::pratt;
use dark_lang_diagnostics::errors::diganostic_error::{StatementNotEnded, UnknownSyntaxModule};

use super::expr::Expr;
use super::{NO_ASSIGN, Parser};
use crate::syntax::Tok;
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
    fn at_meta_attrs(&self) -> bool {
        self.at(Tok::Hash)
            && self.kind_at(self.pos + 1) == Tok::LBracket
            && self.glued(self.pos + 1)
    }

    pub(super) fn statement(&mut self) {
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
}
