//! Syntax form matching and flat bytecode execution (`forms.rs`, `Op`).

use std::num::NonZeroU32;

use dark_lang_common::cst::Mark;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::{Parser, is_closing};
use crate::syntax::Tok;
use crate::syntax::forms::{Category, Form, Item, ItemRef, Kind, Leaf, Op, Start};
use crate::syntax::tree::{NodeId, NodeKind as K};

/// The entry form being matched, for its errors: its index in the table, and where its first token is.
#[derive(Clone, Copy)]
pub(super) struct FormCx {
    pub(super) form: usize,
    pub(super) kw: usize,
}

/// What a bracket a form opens puts aside: `end`, `free_lines`, `no_brace`, `no_bar`, `in_form_bracket`.
type Saved = (usize, bool, bool, bool, bool);

impl Parser<'_> {
    /// The form of one of `cats` at the cursor, matched; `None`, with nothing taken, when none starts here. An operand
    /// first takes the expression form its statement already chose here, so a statement's forms are ranked once.
    #[inline(always)]
    pub(super) fn form(&mut self, cats: &[Category]) -> Option<NodeId> {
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

    /// At `invariant`, `decreases` or `increases` of a loop rather than at a pattern of that name: a line of its own after a
    /// `for`'s clauses is not one more of them.
    fn at_loop_check(&self) -> bool {
        (self.at_word(self.w.invariant) || self.at_word(self.w.decreases) || self.at_word(self.w.increases))
            && self.word_at(self.pos + 1) != Some(self.w.in_)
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
    pub(super) fn statement_form(&mut self) -> bool {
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
            Leaf::Block => return (k == Tok::LBrace || self.at_labeled_block(at)).then_some(2),
            Leaf::ItemBlock => return (k == Tok::LBrace).then_some(2),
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
            // in a form, a `{` or `label@{` after an expression or a pattern is the form's (a body)
            Leaf::Expr | Leaf::Type | Leaf::Pat | Leaf::Other => {
                k != Tok::LBrace && !self.at_labeled_block(at) && self.starts_expr(at)
            }
            Leaf::Stmt | Leaf::Token => at < self.end && !is_closing(k) && k != Tok::Semi,
        };
        ok.then_some(1)
    }

    /// The form `f` at the cursor (ranked here by the caller): its node, its data the form.
    fn match_form(&mut self, f: usize, cx: FormCx) -> NodeId {
        let m = self.mark();
        // A form nested in another form's bracket (`match x { .a => if b { 1 } else { 2 } }`) starts fresh:
        // only the brackets *it* opens make its expressions whole, so its own head (`if b {`) still ends at `{`.
        let outer = std::mem::replace(&mut self.in_form_bracket, false);
        let n = self.run_form(m, f, cx);
        self.in_form_bracket = outer;
        n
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
                    if forms.at(g as usize).builtin == Some(crate::syntax::forms::BuiltinForm::If) {
                        self.declare_guarded(id);
                    }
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
                            // the separator may be left out after an element that ends in `}`, and, where line ends count
                            // (inside `{ }`, not `( )` or `[ ]`), when the next element starts on a new line (section 37)
                            Some(_) => {
                                self.t.get_kind(self.tok(self.pos - 1)) == Tok::RBrace
                                    || (!self.free_lines && self.pos < self.end && self.newline_before(self.pos) && !self.at_loop_check())
                            }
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
            Leaf::Block => {
                if self.at_labeled_block(self.pos) {
                    let m = self.mark();
                    self.leaf(K::Name);
                    self.bump(); // `@`
                    self.block();
                    self.finish(m, K::Labeled)
                } else {
                    self.block()
                }
            }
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

    /// A head expression: a bare `{` ends it (the body), so no trailing closure (`T.{ ... }` is still allowed).
    fn head(&mut self) -> NodeId {
        let saved = (self.no_brace, self.free_lines);
        self.no_brace = true;
        self.free_lines = false;
        let n = self.expr();
        (self.no_brace, self.free_lines) = saved;
        n
    }
}
