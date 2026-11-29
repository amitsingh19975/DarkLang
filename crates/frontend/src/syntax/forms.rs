//! The forms table (frontend-syntax.md sections 6, 9, 13, 18, 23): the `fn.syntax` declarations a file is parsed with,
//! those of the trusted packages (active everywhere) and those of the modules it imports with `use.syntax` (active
//! from the import on), each in its own group. The parser matches statements and expressions
//! against it (`parse.rs`, "forms"), so `if`, `for` and `match` are what `syntax.dk` says they are, and the same items
//! give a form's usage line (`for <p> in <it>, ... [with <opts>] { <body> }`) for its errors, hover and docs: nothing
//! about a form is written twice.
//!
//! What a form builds is read from its body, which in v1 is one `builtin.node.X(captures...)` call: the node is the form
//! (its kind is the form; its children are its tokens and one node per capture, in source order), and `X` and the
//! arguments say what the checker makes of it. A body that is one capture's name (`elseEnd :: fn.syntax(else, body:
//! .block) { body }`) builds no node: the capture stands for the form, and the form's tokens join the enclosing node.

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::{AnnotatedString, AnnotatedStringBuilder};

use super::Tokens;
use super::token::Tok;
use super::tree::{NodeId, NodeKind as K, Tree};

/// A token a form matches: its kind and, for a word or an operator, its interned spelling (so a match is two integer
/// compares); its text, for messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokPat {
    pub kind: Tok,
    pub id: Option<IdentifierId>,
    pub text: String,
}

/// One item of a form (`fn.syntax(item, ...)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    /// An exact token: `for`, `in`, `"\{"`.
    Tok(TokPat),
    /// `.glued`: no whitespace between the previous token and the next.
    Glued,
    /// A capture: `name: kind`.
    Cap(String, Kind),
}

/// A builtin leaf kind (section 9's `Leaf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    Expr,
    Pat,
    Block,
    ItemBlock,
    Stmt,
    Type,
    Iden,
    Literal,
    String,
    Token,
    /// A leaf the parser has no rule for yet (`.ssa`, `.irRegion`, ...): read as an expression.
    Other,
}

impl Leaf {
    fn of(name: &str) -> Leaf {
        match name {
            "expr" => Leaf::Expr,
            "pat" => Leaf::Pat,
            "block" => Leaf::Block,
            "itemBlock" => Leaf::ItemBlock,
            "stmt" => Leaf::Stmt,
            "type" => Leaf::Type,
            "iden" => Leaf::Iden,
            "literal" => Leaf::Literal,
            "string" => Leaf::String,
            "token" => Leaf::Token,
            _ => Leaf::Other,
        }
    }

    /// What is missing, for a message.
    pub fn what(self) -> &'static str {
        match self {
            Leaf::Expr | Leaf::Other => "an expression",
            Leaf::Pat => "a pattern",
            Leaf::Block | Leaf::ItemBlock => "a block",
            Leaf::Stmt => "a statement",
            Leaf::Type => "a type",
            Leaf::Iden => "a name",
            Leaf::Literal => "a literal",
            Leaf::String => "a string",
            Leaf::Token => "a token",
        }
    }
}

/// A capture's kind (section 9's `Kind`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Leaf(Leaf),
    /// Another form used as a sub-pattern, by its index in the table.
    Form(usize),
    /// `.opt(k)`
    Opt(Box<Kind>),
    /// `.many(k, sep)`
    Many(Box<Kind>, Option<TokPat>),
    /// `.some(k, sep)`
    AtLeastOne(Box<Kind>, Option<TokPat>),
    /// `.oneOf(k, ...)`
    OneOf(Vec<Kind>),
}

/// Where an entry form stands (`-> category`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    Expr,
    Stmt,
    Item,
    Type,
    Pat,
}

/// What a form's body builds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Builds {
    /// `builtin.node.X(args)`: the node `X`, with the body's arguments (capture names, `name = value`) as written.
    Node { name: String, args: Vec<String> },
    /// The body is one capture: no node of its own.
    Capture(String),
    /// Anything else (a call to another form, a general body): a node of the form, for a later phase to read.
    Itself,
}

#[derive(Clone, Debug)]
pub struct Form {
    pub name: String,
    /// `-> category`: an entry form. None: a sub-pattern, usable only as a kind.
    pub category: Option<Category>,
    pub items: Vec<Item>,
    pub builds: Builds,
    /// Where it came from: 0 the trusted packages (always active), `i + 1` the file's `i`-th syntax import (active from
    /// that import on). The parser keeps the active groups as bits.
    pub group: u8,
    /// From a namespaced import (`ns :: use.syntax ...`): written `ns.for ...`, so it conflicts with no other group.
    pub namespaced: bool,
    /// `@shadow`: it replaces a form with the same pattern added before it (which would win otherwise).
    pub shadow: bool,
}

impl Form {
    /// How the form is written up to its first capture: `for`, `#for`, `for.parallel`.
    pub fn spelling(&self) -> String {
        let mut out = String::new();
        let mut glue = true;
        for item in &self.items {
            match item {
                Item::Glued => glue = true,
                Item::Tok(t) => {
                    if !glue {
                        break;
                    }
                    out.push_str(&t.text);
                    glue = false;
                }
                Item::Cap(..) => break,
            }
        }
        out
    }

    /// Its first token.
    pub fn first(&self) -> Option<&TokPat> {
        match self.items.first() {
            Some(Item::Tok(t)) => Some(t),
            _ => None,
        }
    }

    /// The word it starts with and whether `#` comes first: entry forms sharing both are alternatives.
    fn head(&self) -> (&str, bool) {
        let mut toks = self.items.iter().filter_map(|i| match i {
            Item::Tok(t) => Some(t.text.as_str()),
            _ => None,
        });
        match toks.next() {
            Some("#") => (toks.next().unwrap_or(""), true),
            Some(t) => (t, false),
            None => ("", false),
        }
    }
}

/// The forms of some files, by name, and the entry forms by their first token.
///
/// Built once per session and shared (`Arc`, read-only), so files parse in parallel against it. The parser asks it at
/// every statement's and operand's start, so that lookup is an index, never a hash: a word or an operator by its
/// interned id (dense), any other token by its kind; a match after it compares token kinds and ids.
#[derive(Clone, Default)]
pub struct Forms {
    forms: Vec<Form>,
    by_name: FastMap<String, usize>,
    /// 1 + the index in `lists` of the entry forms starting with the word or operator of that id; 0 for none.
    by_word: Vec<u32>,
    /// The same by token kind, for a first token that is no word or operator (`#`).
    by_kind: Vec<u32>,
    lists: Vec<Vec<usize>>,
    /// The categories of each list's forms (bit `Category as u8`), so a statement skips a list with no statement form.
    list_cats: Vec<u8>,
    /// The token kinds a form can start with (bit `Tok as u8`): the parser's first test, before any lookup.
    first_kinds: u64,
    /// The file's syntax imports by the token their `use` is at: the group they activate, or none when the module
    /// they name doesn't exist.
    imports: Vec<(usize, Option<u8>)>,
}

/// The most import groups a file has (group 0 is the trusted packages'); later imports share the last.
pub const MAX_GROUP: u8 = 63;

/// At most this many usage rows in one report.
const MAX_ROWS: usize = 3;

/// A line wider than this collapses the optional parts the error is not in (`[<arms>...]`), so the help box doesn't
/// wrap it.
const MAX_WIDTH: usize = 64;

/// Sub-forms are expanded inline (in usage lines) up to this depth.
const MAX_DEPTH: u32 = 4;

impl Forms {
    /// Adds the forms a parsed file declares: each `name :: fn.syntax(items) [-> category] { body }`. A sub-pattern is
    /// named before it is used (section 16), so a form's kinds refer to forms already in the table.
    ///
    /// Forms with the same pattern are allowed (a namespaced import reaches any of them): the first added wins, and the
    /// trusted packages' are added first, so they win over an import's. A `@shadow` form wins over the ones before it.
    /// A namespaced import's forms are compared only among themselves.
    pub fn add_file(&mut self, tree: &Tree, tokens: &Tokens, group: u8, namespaced: bool) {
        for decl in tree.nodes(tree.root()) {
            let read = Reader {
                tree,
                tokens,
                forms: self,
            };
            if let Some(mut form) = read.form(decl) {
                form.group = group.min(MAX_GROUP);
                form.namespaced = namespaced;
                let index = self.forms.len();
                // one pattern, one candidate: the first added, unless this one is `@shadow`
                let mut hidden = false;
                if let Some(with) = self.same_as(&form) {
                    if form.shadow {
                        self.hide(with);
                    } else {
                        hidden = true;
                    }
                }
                if !hidden
                    && form.category.is_some()
                    && let Some(first) = form.first()
                {
                    let (table, slot) = match first.id {
                        Some(id) => (&mut self.by_word, id.index()),
                        None => (&mut self.by_kind, first.kind as usize),
                    };
                    if table.len() <= slot {
                        table.resize(slot + 1, 0);
                    }
                    if table[slot] == 0 {
                        self.lists.push(Vec::new());
                        self.list_cats.push(0);
                        table[slot] = self.lists.len() as u32;
                    }
                    let list = table[slot] as usize - 1;
                    self.lists[list].push(index);
                    self.list_cats[list] |= 1 << form.category.expect("an entry form") as u8;
                    self.first_kinds |= 1 << first.kind as u8;
                }
                self.by_name.insert(form.name.clone(), index);
                self.forms.push(form);
            }
        }
    }

    /// An entry form already a candidate, and active where `form` would be, with the same pattern.
    fn same_as(&self, form: &Form) -> Option<usize> {
        form.category?;
        let first = form.first()?;
        let (list, _) = self.starting(first.kind, first.id);
        list.iter().copied().find(|&i| {
            let other = &self.forms[i];
            let visible = if form.namespaced {
                other.group == form.group
            } else {
                !other.namespaced
            };
            visible && same_pattern(self, other, self, form)
        })
    }

    /// Takes a form out of the candidates (a `@shadow` form replaced it); it stays a sub-pattern by name.
    fn hide(&mut self, index: usize) {
        for list in &mut self.lists {
            list.retain(|&i| i != index);
        }
    }

    /// The file's syntax imports: the token each `use` is at, and the group it activates (none: unresolved).
    pub fn set_imports(&mut self, imports: Vec<(usize, Option<u8>)>) {
        self.imports = imports;
    }

    /// The syntax import whose `use` is at token `at`: `Some(group)`, or `None` when its module doesn't exist.
    pub fn import_at(&self, at: usize) -> Option<Option<u8>> {
        self.imports.iter().find(|(i, _)| *i == at).map(|(_, g)| *g)
    }

    pub fn get(&self, name: &str) -> Option<&Form> {
        self.by_name.get(name).map(|&i| &self.forms[i])
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    pub fn at(&self, index: usize) -> &Form {
        &self.forms[index]
    }

    pub fn iter(&self) -> impl Iterator<Item = &Form> {
        self.forms.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.forms.is_empty()
    }

    /// Whether a form can start with a token of `kind`: one bit test.
    #[inline(always)]
    pub fn may_start(&self, kind: Tok) -> bool {
        self.first_kinds & (1 << kind as u8) != 0
    }

    /// The entry forms whose first token is `kind` (spelled `id`, for a word or an operator), and the categories among
    /// them (bit `Category as u8`): one index.
    #[inline]
    pub fn starting(&self, kind: Tok, id: Option<IdentifierId>) -> (&[usize], u8) {
        let slot = match id {
            Some(id) => self.by_word.get(id.index()),
            None => self.by_kind.get(kind as usize),
        };
        match slot {
            Some(&list) if list != 0 => (
                &self.lists[list as usize - 1],
                self.list_cats[list as usize - 1],
            ),
            _ => (&[], 0),
        }
    }

    /// The help for an error inside the form `form` at `item` (marked): its usage line with a `^` row under the item,
    /// then a row per entry form that starts the same way (`for`, `for { }`, `for.parallel`).
    pub fn help(&self, form: usize, item: Option<&Item>) -> AnnotatedString {
        let form = &self.forms[form];
        let mut b = self.line(
            AnnotatedString::builder().plain("syntax: "),
            "syntax: ".len(),
            form,
            item,
        );
        let start = form.head();
        let others: Vec<&Form> = self
            .forms
            .iter()
            .filter(|f| f.category.is_some() && f.name != form.name && f.head() == start)
            .collect();
        for f in others.iter().take(MAX_ROWS - 1) {
            b = self.line(
                b.plain("\n    ").emphasis("or").plain(": "),
                "    or: ".len(),
                f,
                None,
            );
        }
        if others.len() > MAX_ROWS - 1 {
            b = b
                .plain("\n    ")
                .dimmed(format!("and {} more", others.len() - (MAX_ROWS - 1)));
        }
        b.build()
    }

    /// A form's usage line, plain (hover, docs, tests).
    pub fn plain(&self, form: &str) -> Option<String> {
        let form = self.get(form)?;
        Some(
            self.pieces(form, None)
                .iter()
                .map(|(text, _)| text.as_str())
                .collect(),
        )
    }

    /// `form`'s line after `b`, which already holds `indent` characters of it; with `item`, a `^` row under it, so it
    /// shows without color too.
    fn line(
        &self,
        mut b: AnnotatedStringBuilder,
        indent: usize,
        form: &Form,
        item: Option<&Item>,
    ) -> AnnotatedStringBuilder {
        let mut column = indent;
        // the marked pieces' first and last column
        let mut caret: Option<(usize, usize)> = None;
        for (text, style) in self.pieces(form, item) {
            let width = text.chars().count();
            if style == Style::Marked {
                let start = caret.map_or(column, |(s, _)| s);
                caret = Some((start, column + width));
            }
            column += width;
            b = style.apply(b, text);
        }
        if let Some((start, end)) = caret {
            b = b
                .plain(format!("\n{}", " ".repeat(start)))
                .expected("^".repeat(end - start));
        }
        b
    }

    /// The line's pieces with their spaces; collapsed when it is too wide.
    fn pieces(&self, form: &Form, item: Option<&Item>) -> Vec<(String, Style)> {
        let full = self.render(form, item, false);
        if full.iter().map(|(t, _)| t.chars().count()).sum::<usize>() <= MAX_WIDTH {
            return full;
        }
        self.render(form, item, true)
    }

    fn render(&self, form: &Form, item: Option<&Item>, collapse: bool) -> Vec<(String, Style)> {
        let mut r = Render {
            forms: self,
            item,
            collapse,
            out: Vec::new(),
        };
        r.items(&form.items, 0);
        join(&r.out)
    }

    /// Whether `kind` holds `item`, its sub-forms included.
    fn kind_holds(&self, kind: &Kind, item: &Item, depth: u32) -> bool {
        match kind {
            Kind::Leaf(_) => false,
            Kind::Form(f) => {
                depth < MAX_DEPTH
                    && self.forms[*f]
                        .items
                        .iter()
                        .any(|i| self.item_holds(i, item, depth + 1))
            }
            Kind::Opt(k) | Kind::Many(k, _) | Kind::AtLeastOne(k, _) => {
                self.kind_holds(k, item, depth)
            }
            Kind::OneOf(ks) => ks.iter().any(|k| self.kind_holds(k, item, depth)),
        }
    }

    fn item_holds(&self, at: &Item, item: &Item, depth: u32) -> bool {
        std::ptr::eq(at, item) || matches!(at, Item::Cap(_, k) if self.kind_holds(k, item, depth))
    }
}

/// Reads a form from the tree.
struct Reader<'a> {
    tree: &'a Tree,
    tokens: &'a Tokens,
    forms: &'a Forms,
}

impl Reader<'_> {
    fn text(&self, n: NodeId) -> String {
        self.tree
            .tokens(n)
            .next_back()
            .map(|t| self.tokens.get_token_text(t).into_owned())
            .unwrap_or_default()
    }

    /// `name :: fn.syntax(items) [-> category] { body }`, or nothing.
    fn form(&self, decl: NodeId) -> Option<Form> {
        let t = self.tree;
        if t.kind(decl) != K::Const {
            return None;
        }
        // (attrs | None, name, type | None, value)
        let name = self.text(t.child(decl, 1));
        let value = t.child(decl, 3);
        if t.kind(value) != K::Fn {
            return None;
        }
        // (flavour, items, result | None, where | None, body)
        let items = t.child(value, 1);
        if t.kind(items) != K::SyntaxItems {
            return None;
        }
        let result = t.child(value, 2);
        let category = match t.kind(result) {
            K::None => None,
            _ => Some(match self.text(result).as_str() {
                "stmt" => Category::Stmt,
                "item" => Category::Item,
                "type" => Category::Type,
                "pat" => Category::Pat,
                _ => Category::Expr,
            }),
        };
        let items = t.nodes(items).filter_map(|i| self.item(i)).collect();
        let builds = self.builds(t.child(value, 4));
        let attrs = t.child(decl, 0);
        let shadow = t.kind(attrs) == K::Attrs
            && t.nodes(attrs)
                .any(|a| t.kind(a) == K::Attr && self.path(t.child(a, 0)) == ["shadow"]);
        Some(Form {
            name,
            category,
            items,
            builds,
            group: 0,
            namespaced: false,
            shadow,
        })
    }

    /// `{ builtin.node.X(args) }`, `{ capture }`, or anything else.
    fn builds(&self, body: NodeId) -> Builds {
        let t = self.tree;
        if t.kind(body) != K::Block {
            return Builds::Itself;
        }
        let mut statements = t.nodes(body);
        let (Some(only), None) = (statements.next(), statements.next()) else {
            return Builds::Itself;
        };
        match t.kind(only) {
            K::Name => Builds::Capture(self.text(only)),
            K::Call => {
                let mut parts = t.nodes(only);
                let callee = parts.next().expect("a callee");
                // `builtin.node.X`: (Member (Member builtin node) X)
                let path = self.path(callee);
                if path.len() != 3 || path[0] != "builtin" || path[1] != "node" {
                    return Builds::Itself;
                }
                let args = parts
                    .map(|a| match t.kind(a) {
                        K::NamedArg => format!(
                            "{} = {}",
                            self.text(t.child(a, 0)),
                            self.text(t.child(a, 1))
                        ),
                        _ => self.text(a),
                    })
                    .collect();
                Builds::Node {
                    name: path[2].clone(),
                    args,
                }
            }
            _ => Builds::Itself,
        }
    }

    /// `a.b.c` as its names.
    fn path(&self, n: NodeId) -> Vec<String> {
        let t = self.tree;
        match t.kind(n) {
            K::Name => vec![self.text(n)],
            K::Member => {
                let mut p = self.path(t.child(n, 0));
                p.push(self.text(t.child(n, 1)));
                p
            }
            _ => Vec::new(),
        }
    }

    /// (token | `.glued` | capture name, None | kind)
    fn item(&self, n: NodeId) -> Option<Item> {
        let t = self.tree;
        if t.kind(n) != K::SyntaxItem || t.arity(n) < 2 {
            return None;
        }
        let (first, kind) = (t.child(n, 0), t.child(n, 1));
        Some(match (t.kind(first), t.kind(kind)) {
            (K::ImplicitMember, K::None) if self.text(first) == "glued" => Item::Glued,
            (K::Str, K::None) => Item::Tok(self.spelled(&unquote(&self.text(first)))),
            (K::Name, K::None) => Item::Tok(self.token(first)),
            (K::Name, _) => Item::Cap(self.text(first), self.kind(kind)),
            _ => return None,
        })
    }

    /// A bare token item: the token itself, as the lexer gave it.
    fn token(&self, n: NodeId) -> TokPat {
        let tok = self.tree.tokens(n).next_back().expect("a token");
        let kind = self.tokens.get_kind(tok);
        let id = matches!(kind, Tok::Identifier | Tok::Operator)
            .then(|| self.tokens.get_identifier(tok));
        TokPat {
            kind,
            id,
            text: self.tokens.get_token_text(tok).into_owned(),
        }
    }

    /// A token written as a string (`","`, `"\{"`, `"while"` in a kind position): its kind by its spelling.
    fn spelled(&self, text: &str) -> TokPat {
        let kind = match text {
            "(" => Tok::LParen,
            ")" => Tok::RParen,
            "{" => Tok::LBrace,
            "}" => Tok::RBrace,
            "[" => Tok::LBracket,
            "]" => Tok::RBracket,
            "," => Tok::Comma,
            ";" => Tok::Semi,
            ":" => Tok::Colon,
            "::" => Tok::ColonColon,
            "." => Tok::Dot,
            "@" => Tok::At,
            "#" => Tok::Hash,
            "$" => Tok::Dollar,
            "=" => Tok::Eq,
            "->" => Tok::Arrow,
            "=>" => Tok::FatArrow,
            _ if text.starts_with(|c: char| c.is_alphabetic() || c == '_') => Tok::Identifier,
            _ => Tok::Operator,
        };
        let id = matches!(kind, Tok::Identifier | Tok::Operator)
            .then(|| self.tokens.value_store.identifiers().intern(text));
        TokPat {
            kind,
            id,
            text: text.to_string(),
        }
    }

    fn kind(&self, n: NodeId) -> Kind {
        let t = self.tree;
        match t.kind(n) {
            K::ImplicitMember => Kind::Leaf(Leaf::of(&self.text(n))),
            K::Name => match self.forms.index_of(&self.text(n)) {
                Some(f) => Kind::Form(f),
                None => Kind::Leaf(Leaf::Other),
            },
            K::Call => {
                let mut args = t.nodes(n);
                let callee = args.next().map(|c| self.text(c)).unwrap_or_default();
                let args: Vec<NodeId> = args.collect();
                let sep = |i: usize| args.get(i).map(|&s| self.spelled(&unquote(&self.text(s))));
                let inner = |i: usize| {
                    Box::new(
                        args.get(i)
                            .map_or(Kind::Leaf(Leaf::Other), |&k| self.kind(k)),
                    )
                };
                match callee.as_str() {
                    "opt" => Kind::Opt(inner(0)),
                    "many" => Kind::Many(inner(0), sep(1)),
                    "some" => Kind::AtLeastOne(inner(0), sep(1)),
                    "oneOf" => Kind::OneOf(args.iter().map(|&k| self.kind(k)).collect()),
                    _ => Kind::Leaf(Leaf::Other),
                }
            }
            _ => Kind::Leaf(Leaf::Other),
        }
    }
}

/// A string item's token: `","` is `,`, `"\{"` is `{`.
fn unquote(s: &str) -> String {
    let s = s
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(s);
    s.replace('\\', "")
}

// MARK: Usage lines

/// How a piece is shown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Style {
    /// A token of the form: `for`, `in`, `{`.
    Token,
    /// A capture: `<p>`.
    Hole,
    /// The notation: `[`, `]`, `...`, `|`.
    Notation,
    /// The item that failed.
    Marked,
    Space,
}

impl Style {
    /// Tokens by their syntax role, as the IR parser's syntax help shows them: words as keywords, brackets and
    /// separators as punctuation, the rest as operators.
    fn apply(self, b: AnnotatedStringBuilder, text: String) -> AnnotatedStringBuilder {
        match self {
            Style::Token if text.starts_with(|c: char| c.is_alphabetic()) => {
                b.syntax(|s| s.keyword(text))
            }
            Style::Token if matches!(text.as_str(), "{" | "}" | "(" | ")" | "," | "." | "#") => {
                b.syntax(|s| s.punct(text))
            }
            Style::Token => b.syntax(|s| s.operator(text)),
            Style::Hole => b.syntax(|s| s.plain(text)),
            Style::Notation => b.dimmed(text),
            Style::Marked => b.expected(text),
            Style::Space => b.plain(text),
        }
    }
}

/// One piece of the line, and whether it sticks to the one before.
struct Piece {
    text: String,
    style: Style,
    glued: bool,
}

struct Render<'a> {
    forms: &'a Forms,
    item: Option<&'a Item>,
    collapse: bool,
    out: Vec<Piece>,
}

impl Render<'_> {
    fn push(&mut self, text: impl Into<String>, style: Style, glued: bool) {
        self.out.push(Piece {
            text: text.into(),
            style,
            glued,
        });
    }

    fn is_marked(&self, item: &Item) -> bool {
        self.item.is_some_and(|m| std::ptr::eq(m, item))
    }

    /// Glues the first piece from `at` on, when the group was glued.
    fn glue_from(&mut self, at: usize, glue: bool) {
        if glue && let Some(p) = self.out.get_mut(at) {
            p.glued = true;
        }
    }

    fn items(&mut self, items: &[Item], depth: u32) {
        let mut glue = false;
        for item in items {
            let at = self.out.len();
            match item {
                Item::Glued => {
                    glue = true;
                    continue;
                }
                Item::Tok(t) => {
                    // `,` and a closer stick to what comes before
                    let sticks = matches!(t.kind, Tok::Comma | Tok::RParen);
                    self.push(t.text.clone(), Style::Token, glue || sticks);
                }
                Item::Cap(name, kind) => self.capture(name, kind, glue, depth),
            }
            if self.is_marked(item) {
                // a marked capture or group is marked whole
                for p in &mut self.out[at..] {
                    p.style = Style::Marked;
                }
            }
            glue = false;
        }
    }

    fn capture(&mut self, name: &str, kind: &Kind, glue: bool, depth: u32) {
        match kind {
            Kind::Leaf(Leaf::Block | Leaf::ItemBlock) => {
                self.push("{", Style::Token, glue);
                self.push(format!("<{name}>"), Style::Hole, false);
                self.push("}", Style::Token, false);
            }
            Kind::Leaf(_) => self.push(format!("<{name}>"), Style::Hole, glue),
            Kind::Form(f) => match self.forms.forms.get(*f) {
                Some(f) if depth < MAX_DEPTH => {
                    let at = self.out.len();
                    self.items(&f.items, depth + 1);
                    self.glue_from(at, glue);
                }
                _ => self.push(format!("<{name}>"), Style::Hole, glue),
            },
            Kind::OneOf(ks) => {
                // `.oneOf(.block, .expr)` is one value: `<body>`; alternatives that are forms are written out
                if ks.iter().all(|k| matches!(k, Kind::Leaf(_))) {
                    self.push(format!("<{name}>"), Style::Hole, glue);
                } else {
                    self.push("(", Style::Notation, glue);
                    for (i, k) in ks.iter().enumerate() {
                        if i > 0 {
                            self.push("|", Style::Notation, false);
                        }
                        let at = self.out.len();
                        self.capture(name, k, false, depth);
                        self.glue_from(at, i == 0);
                    }
                    self.push(")", Style::Notation, true);
                }
            }
            Kind::Opt(k) | Kind::Many(k, _) | Kind::AtLeastOne(k, _) => {
                let (open, sep) = match kind {
                    Kind::Opt(_) => (true, None),
                    Kind::Many(_, s) => (true, Some(s)),
                    Kind::AtLeastOne(_, s) => (false, Some(s)),
                    _ => unreachable!(),
                };
                let holds = self
                    .item
                    .is_some_and(|i| self.forms.kind_holds(k, i, depth));
                if open {
                    self.push("[", Style::Notation, glue);
                }
                let at = self.out.len();
                if self.collapse && open && !holds {
                    // the error isn't in it: its name stands for it
                    self.push(format!("<{name}>"), Style::Hole, false);
                } else {
                    self.capture(name, k, false, depth);
                }
                self.glue_from(at, open || glue);
                if let Some(sep) = sep {
                    if let Some(s) = sep {
                        self.push(s.text.clone(), Style::Token, true);
                    }
                    self.push("...", Style::Notation, sep.is_none());
                }
                if open {
                    self.push("]", Style::Notation, true);
                }
            }
        }
    }
}

/// The pieces with the spaces between them; nothing is spaced after `(` or `[`.
fn join(pieces: &[Piece]) -> Vec<(String, Style)> {
    let mut out = Vec::with_capacity(pieces.len() * 2);
    for (i, p) in pieces.iter().enumerate() {
        let after_open = i > 0 && matches!(pieces[i - 1].text.as_str(), "(" | "[");
        if i > 0 && !p.glued && !after_open {
            out.push((" ".to_string(), Style::Space));
        }
        out.push((p.text.clone(), p.style));
    }
    out
}

/// Whether two entry forms (of the tables they are in) have the same pattern: the same category and the same items,
/// capture names and `.glued` aside (forms that differ only in gluing are equally specific, section 9). A sub-pattern is
/// compared by its name.
pub fn same_pattern(ta: &Forms, a: &Form, tb: &Forms, b: &Form) -> bool {
    let items = |f: &Form| {
        f.items
            .iter()
            .filter(|i| !matches!(i, Item::Glued))
            .cloned()
            .collect::<Vec<_>>()
    };
    let (ia, ib) = (items(a), items(b));
    a.category == b.category
        && ia.len() == ib.len()
        && ia.iter().zip(&ib).all(|(x, y)| match (x, y) {
            (Item::Tok(p), Item::Tok(q)) => p.kind == q.kind && p.id == q.id,
            (Item::Cap(_, k), Item::Cap(_, l)) => same_kind(ta, k, tb, l),
            _ => false,
        })
}

fn same_kind(ta: &Forms, a: &Kind, tb: &Forms, b: &Kind) -> bool {
    let sep = |p: &Option<TokPat>, q: &Option<TokPat>| match (p, q) {
        (Some(p), Some(q)) => p.kind == q.kind && p.id == q.id,
        (None, None) => true,
        _ => false,
    };
    match (a, b) {
        (Kind::Leaf(x), Kind::Leaf(y)) => x == y,
        (Kind::Form(x), Kind::Form(y)) => ta.forms[*x].name == tb.forms[*y].name,
        (Kind::Opt(x), Kind::Opt(y)) => same_kind(ta, x, tb, y),
        (Kind::Many(x, s), Kind::Many(y, t)) | (Kind::AtLeastOne(x, s), Kind::AtLeastOne(y, t)) => {
            sep(s, t) && same_kind(ta, x, tb, y)
        }
        (Kind::OneOf(xs), Kind::OneOf(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| same_kind(ta, x, tb, y))
        }
        _ => false,
    }
}
