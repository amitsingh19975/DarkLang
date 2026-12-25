//! The forms table (frontend-syntax.md sections 6, 9, 13, 18, 23): the `fn.syntax` declarations a file is parsed with,
//! those of the trusted packages (active everywhere) and those of the modules it imports with `use.syntax` (active
//! from the import on), each in its own group. The parser matches statements and expressions
//! against it (`parse.rs`, "forms"), so `if`, `for` and `match` are what `syntax.dk` says they are, and the same items
//! give a form's usage line (`for <p> in <it>, ... [with <opts>] { <body> }`) for its errors, hover and docs: nothing
//! about a form is written twice.
//!
//! A form's body is an ordinary function body: any statements, calls to other functions, or `fn.ir`. The parser reads
//! only the two simple ones, as a fast path. One `builtin.node.X(captures...)` call: `X` and the arguments say what the
//! checker makes of the node. One capture's name (`elseEnd :: fn.syntax(else, body: .block) { body }`): no node, the
//! capture stands for the form and the form's tokens join the enclosing node. Any other body is never read: the match is
//! a node of the form (its tokens and one node per capture, in source order), and a later phase runs the body on it.

use dark_lang_adt::bit_vec::BitVector;
use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::annotated_string::{AnnotatedString, AnnotatedStringBuilder};

use super::Tokens;
use super::Tok;
use super::ops::{OpInfo, declaration};
use dark_lang_common::lexer::token_buffer::TokenIndex;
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
    /// `%name`: an IR value's name.
    Ssa,
    /// `{ IR }`: IR text, parsed by DIL's parser.
    IrRegion,
    /// A leaf the parser has no rule for yet (`.binder`, `.callBlock`, ...): read as an expression.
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
            "ssa" => Leaf::Ssa,
            "irRegion" => Leaf::IrRegion,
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
            Leaf::Ssa => "an IR value name (`%x`)",
            Leaf::IrRegion => "an IR body (`{ ... }`)",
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

/// Built-in forms recognized by the checker without string comparisons or allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinForm {
    If,
    ElseIf,
    While,
    Match,
    Arm,
    Loop,
    For,
    LoopClause,
    /// `invariant c`, `decreases e` or `increases e to n` of a loop.
    LoopCheck,
    IrSnippet,
    IrBind,
    IrTypeBind,
    IrAttrBind,
    IrSpread,
    /// `#if`: an `if` whose condition is known at compile time; only the arm it picks is checked and lowered.
    CtIf,
    /// `#match`: a `match` evaluated at compile time; only the matching arm is checked and lowered.
    CtMatch,
    /// `#for`: a loop unrolled at compile time over a compile-time array, tuple, bytes, or range.
    CtFor,
    /// `#continue`: skips the remainder of the current `#for` iteration at compile time.
    CtContinue,
    /// `#break`: stops unrolling the enclosing `#for` loop at compile time.
    CtBreak,
    /// `for.parallel`: a data-parallel loop lowered to `scf.parallel` / `scf.reduce`.
    ForParallel,
    /// `for.reduce`: a reduction block inside `for.parallel`.
    ForReduce,
    Other,
}

impl BuiltinForm {
    pub fn of(name: &str) -> Self {
        match name {
            "if" => BuiltinForm::If,
            "elseIf" => BuiltinForm::ElseIf,
            "while" => BuiltinForm::While,
            "match" => BuiltinForm::Match,
            "arm" => BuiltinForm::Arm,
            "loop" => BuiltinForm::Loop,
            "for" => BuiltinForm::For,
            "loopClause" => BuiltinForm::LoopClause,
            "loopCheck" => BuiltinForm::LoopCheck,
            "irSnippet" => BuiltinForm::IrSnippet,
            "irBind" => BuiltinForm::IrBind,
            "irTypeBind" => BuiltinForm::IrTypeBind,
            "irAttrBind" => BuiltinForm::IrAttrBind,
            "irSpread" => BuiltinForm::IrSpread,
            "ctIf" => BuiltinForm::CtIf,
            "ctMatch" => BuiltinForm::CtMatch,
            "ctFor" => BuiltinForm::CtFor,
            "ctContinue" => BuiltinForm::CtContinue,
            "ctBreak" => BuiltinForm::CtBreak,
            "forParallel" => BuiltinForm::ForParallel,
            "forReduce" => BuiltinForm::ForReduce,
            _ => BuiltinForm::Other,
        }
    }
}

/// What a form's body builds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Builds {
    /// `builtin.node.X(args)`: the node `X`, with the body's arguments (capture names, `name = value`) as written.
    Node { name: String, args: Vec<String> },
    /// The body is one capture: no node of its own.
    Capture(String),
    /// Any other body (several statements, other calls, `fn.ir`): never read here; a node of the form, whose body a later
    /// phase runs on the captures.
    Itself,
}

#[derive(Clone, Debug)]
pub struct Form {
    pub name: String,
    /// `-> category`: an entry form. None: a sub-pattern, usable only as a kind.
    pub category: Option<Category>,
    pub items: Vec<Item>,
    pub builds: Builds,
    /// Pre-classified `Builds::Node` tag, for O(1) dispatch in the checker.
    pub builtin: Option<BuiltinForm>,
    /// File where this `fn.syntax` was declared (populated by [`Forms::add_file`]).
    pub source_file: Option<crate::ids::FileId>,
    /// Body CST node of this `fn.syntax` (for user-defined `#code` forms expanded at check time).
    pub body_node: Option<NodeId>,
    /// Where it came from: 0 the trusted packages (always active), `i + 1` the file's `i`-th syntax import (active from
    /// that import on). The parser keeps the active groups as bits.
    pub group: u8,
    /// From a namespaced import (`ns :: use.syntax ...`): written `ns.for ...`, so it conflicts with no other group.
    pub namespaced: bool,
    /// `@shadow`: it replaces a form with the same pattern added before it (which would win otherwise).
    pub shadow: bool,
    /// What matching reads, computed once when the form is added ([`Form::compile`]), so a match compares small
    /// values and never walks the items or their strings to find them.
    pub plan: Plan,
}

/// A form's leading tokens and where its captures start, for the matcher.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The tokens before the first capture: what decides whether the form starts here.
    pub lead: Vec<Lead>,
    /// The index in `items` of the first capture.
    pub first_cap: Option<usize>,
    /// A token of it opens a bracket (`"\{"`): only then does matching keep bracket state.
    pub brackets: bool,
    /// For a body that is one capture: that capture's index in `items`.
    pub pass: Option<usize>,
    /// How the form starts, flattened through sub-forms that start with a capture: what ranking it tests.
    pub start: Start,
    /// How its first capture (after the leading tokens) starts.
    pub cap_start: Start,
    /// The form compiled to a flat program, its sub-forms inlined: what the parser runs in one loop with an explicit
    /// stack, no recursion (`parse.rs`, `run_form`).
    pub prog: Vec<Op>,
    /// The alternatives of the program's `.oneOf`s: how each starts and where its ops begin.
    pub choices: Vec<(Start, u32)>,
    /// The program's optional and repeated parts: how each starts, for the ops that test them (`Opt`, `List`, `Next`
    /// name one by index, so an op stays small).
    pub parts: Vec<Part>,
}

/// An optional or repeated part: how it starts, the token it must start with (if it has one: the common miss is one
/// compare), and its item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub start: Start,
    pub first: Option<(Tok, Option<IdentifierId>)>,
    pub at: ItemRef,
}

/// An item of a form, by the form's index and the item's: what an error marks in the usage line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemRef {
    pub form: u32,
    pub item: u16,
}

/// One step of a compiled form (`Plan::prog`). Jump targets are op indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Opens the node of the form (a `Form` node whose data is the form).
    Open(u32),
    /// Finishes the node the matching `Open` opened.
    Close(u32),
    /// Finishes the `List` of a `.many` or `.some` (`List` opened it).
    CloseList,
    /// An absent `.opt`, or a capture after a missing bracket: a `None` node.
    NoneNode,
    /// An exact token.
    Tok {
        kind: Tok,
        id: Option<IdentifierId>,
        glued: bool,
        at: ItemRef,
    },
    /// A bracket the form opens (`"\{"`): what follows is bounded by its closer. When it is missing, the rest of the
    /// form's captures are `None` (`fail`).
    Enter {
        kind: Tok,
        id: Option<IdentifierId>,
        glued: bool,
        at: ItemRef,
        fail: u32,
    },
    /// Its closer.
    Leave {
        at: ItemRef,
    },
    /// A builtin leaf: an expression, a pattern, a block, ... `check`: test that it starts here first (false when what
    /// ran before ranked it: the form's own ranking, a test or a loop head).
    Leaf {
        leaf: Leaf,
        at: ItemRef,
        check: bool,
    },
    /// `.opt`: what follows starts here; when it doesn't, a `None` node and go to `skip` (past its ops). `first` is the
    /// token it must start with, if it has one: the common miss is one compare.
    Opt {
        part: u16,
        skip: u32,
    },
    /// Opens the `List` of a `.many` (tested) or a `.some` (`some`: its first element is taken untested). An empty
    /// `.many` is its `List` node at once and a jump to `empty`, past the loop; otherwise the element at the cursor
    /// starts.
    List {
        part: u16,
        some: bool,
        empty: u32,
    },
    /// After an element: its separator (or a `}` before it, section 37), then whether another starts: back to `body`
    /// if so, to `exit` (the `CloseList`) if not. One that took nothing ends the loop.
    Next {
        sep: Option<(Tok, Option<IdentifierId>)>,
        part: u16,
        body: u32,
        exit: u32,
    },
    Jump(u32),
    /// The end of the program (the fail tails follow it).
    End,
    /// `.oneOf`: the alternatives `choices[first..first + count]`; the most specific that starts wins.
    Choose {
        first: u32,
        count: u16,
        at: ItemRef,
    },
}

/// Emits a form's program.
struct Emit<'a> {
    forms: &'a Forms,
    prog: Vec<Op>,
    choices: Vec<(Start, u32)>,
    parts: Vec<Part>,
    /// Fail tails to append: the `Enter` op, how many captures follow it, and where to go after.
    tails: Vec<(usize, usize, usize)>,
    /// The next leaf was ranked by what was emitted just before it.
    ranked: bool,
}

impl Emit<'_> {
    /// The token a part starting as `start` must start with, when it starts with one.
    fn first_token(&self, start: Start) -> Option<(Tok, Option<IdentifierId>)> {
        match start {
            Start::Lead(f) => self.forms.forms[f as usize]
                .plan
                .lead
                .first()
                .map(|l| (l.kind, l.id)),
            _ => None,
        }
    }

    /// A part's entry in the side table.
    fn part(&mut self, start: Start, at: ItemRef) -> u16 {
        let first = self.first_token(start);
        self.parts.push(Part { start, first, at });
        (self.parts.len() - 1) as u16
    }

    fn pc(&self) -> u32 {
        self.prog.len() as u32
    }

    fn push(&mut self, op: Op) -> usize {
        self.prog.push(op);
        self.prog.len() - 1
    }

    /// The items of the form `form` (its index) as ops; `node`: it builds a node of its own.
    fn form(&mut self, form: u32, items: &[Item], node: bool) {
        if node {
            self.push(Op::Open(form));
        }
        let mut glue = false;
        let mut entered = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let at = ItemRef {
                form,
                item: i as u16,
            };
            match item {
                Item::Glued => {
                    glue = true;
                    continue;
                }
                Item::Tok(p) if matches!(p.kind, Tok::LParen | Tok::LBrace | Tok::LBracket) => {
                    let op = self.push(Op::Enter {
                        kind: p.kind,
                        id: p.id,
                        glued: glue,
                        at,
                        fail: 0,
                    });
                    let rest = items[i + 1..]
                        .iter()
                        .filter(|it| matches!(it, Item::Cap(..)))
                        .count();
                    entered.push((op, rest));
                }
                Item::Tok(p)
                    if matches!(p.kind, Tok::RParen | Tok::RBrace | Tok::RBracket)
                        && !entered.is_empty() =>
                {
                    self.push(Op::Leave { at });
                }
                Item::Tok(p) => {
                    self.ranked = false;
                    self.push(Op::Tok {
                        kind: p.kind,
                        id: p.id,
                        glued: glue,
                        at,
                    });
                }
                Item::Cap(_, kind) => {
                    self.kind(kind, at);
                    self.ranked = false;
                }
            }
            glue = false;
        }
        let end = self.prog.len();
        if node {
            self.push(Op::Close(form));
        }
        for (op, rest) in entered {
            self.tails.push((op, rest, end));
        }
    }

    fn kind(&mut self, kind: &Kind, at: ItemRef) {
        match kind {
            Kind::Leaf(leaf) => {
                let check = !std::mem::take(&mut self.ranked);
                self.push(Op::Leaf {
                    leaf: *leaf,
                    at,
                    check,
                });
            }
            Kind::Form(g) => {
                let sub = &self.forms.forms[*g];
                let node = sub.plan.pass.is_none();
                let items = sub.items.clone();
                self.form(*g as u32, &items, node);
            }
            Kind::Opt(k) => {
                let start = Form::start_of(self.forms, k);
                let part = self.part(start, at);
                let test = self.push(Op::Opt { part, skip: 0 });
                self.ranked = matches!(start, Start::Leaf(_));
                self.kind(k, at);
                let end = self.pc();
                if let Op::Opt { skip, .. } = &mut self.prog[test] {
                    *skip = end;
                }
            }
            Kind::Many(k, sep) | Kind::AtLeastOne(k, sep) => {
                let some = matches!(kind, Kind::AtLeastOne(..));
                let start = Form::start_of(self.forms, k);
                let part = self.part(start, at);
                let open = self.push(Op::List {
                    part,
                    some,
                    empty: 0,
                });
                let body = self.pc();
                // a `.many`'s elements are tested before they run (by `List`, then `Next`); a `.some`'s first is not
                self.ranked = !some && matches!(start, Start::Leaf(_));
                self.kind(k, at);
                let sep = sep.as_ref().map(|s| (s.kind, s.id));
                let next = self.push(Op::Next {
                    sep,
                    part,
                    body,
                    exit: 0,
                });
                let exit = self.pc();
                self.push(Op::CloseList);
                let empty = self.pc();
                if let Op::List { empty: e, .. } = &mut self.prog[open] {
                    *e = empty;
                }
                if let Op::Next { exit: e, .. } = &mut self.prog[next] {
                    *e = exit;
                }
            }
            Kind::OneOf(ks) => {
                let first = self.choices.len() as u32;
                self.push(Op::Choose {
                    first,
                    count: ks.len() as u16,
                    at,
                });
                let mut ends = Vec::new();
                for k in ks {
                    let start = Form::start_of(self.forms, k);
                    let pc = self.pc();
                    self.choices.push((start, pc));
                    self.ranked = false;
                    self.kind(k, at);
                    ends.push(self.push(Op::Jump(0)));
                }
                let end = self.pc();
                for j in ends {
                    self.prog[j] = Op::Jump(end);
                }
            }
        }
    }

    /// The fail tails, after the program: `None` for each capture after a missing bracket, then back.
    fn finish(mut self) -> (Vec<Op>, Vec<(Start, u32)>, Vec<Part>) {
        if !self.tails.is_empty() {
            self.push(Op::End);
        }
        for (op, rest, back) in std::mem::take(&mut self.tails) {
            let tail = self.pc();
            if let Op::Enter { fail, .. } = &mut self.prog[op] {
                *fail = tail;
            }
            for _ in 0..rest {
                self.push(Op::NoneNode);
            }
            self.push(Op::Jump(back as u32));
        }
        (self.prog, self.choices, self.parts)
    }
}

/// How a form or a capture can start, flattened when the table is built so ranking never recurses: by the leading
/// tokens of a form (rank 3), by a builtin leaf (its own rank), or, for a `.oneOf` of forms, the slow way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Start {
    Lead(u32),
    Leaf(Leaf),
    #[default]
    Slow,
}

/// A leading token: its kind, its interned spelling for a word or an operator, and whether it is glued to the one
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lead {
    pub kind: Tok,
    pub id: Option<IdentifierId>,
    pub glued: bool,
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

    /// How `kind` starts, through the forms already in `forms` (a sub-form is defined before it is used).
    fn start_of(forms: &Forms, kind: &Kind) -> Start {
        match kind {
            Kind::Leaf(l) => Start::Leaf(*l),
            Kind::Form(f) => forms.forms[*f].plan.start,
            Kind::Opt(k) | Kind::Many(k, _) | Kind::AtLeastOne(k, _) => Form::start_of(forms, k),
            Kind::OneOf(_) => Start::Slow,
        }
    }

    /// Computes its [`Plan`]; it will be the form at `index` of `forms`.
    fn compile(&mut self, forms: &Forms, index: usize) {
        let mut plan = Plan::default();
        let mut glue = false;
        for (i, item) in self.items.iter().enumerate() {
            match item {
                Item::Glued => glue = true,
                Item::Tok(p) => {
                    if plan.first_cap.is_none() {
                        plan.lead.push(Lead {
                            kind: p.kind,
                            id: p.id,
                            glued: glue,
                        });
                    }
                    plan.brackets |= matches!(p.kind, Tok::LParen | Tok::LBrace | Tok::LBracket);
                    glue = false;
                }
                Item::Cap(name, _) => {
                    plan.first_cap.get_or_insert(i);
                    if matches!(&self.builds, Builds::Capture(c) if c == name) {
                        plan.pass = Some(i);
                    }
                    glue = false;
                }
            }
        }
        plan.cap_start = match plan.first_cap.map(|c| &self.items[c]) {
            Some(Item::Cap(_, k)) => Form::start_of(forms, k),
            _ => Start::Slow,
        };
        plan.start = if !plan.lead.is_empty() {
            Start::Lead(index as u32)
        } else if plan.first_cap.is_some() {
            plan.cap_start
        } else {
            Start::Slow
        };
        // an entry form always builds its node; a sub-form whose body is one capture doesn't
        let node = self.category.is_some() || plan.pass.is_none();
        let mut emit = Emit {
            forms,
            prog: Vec::new(),
            choices: Vec::new(),
            parts: Vec::new(),
            tails: Vec::new(),
            ranked: false,
        };
        emit.form(index as u32, &self.items, node);
        (plan.prog, plan.choices, plan.parts) = emit.finish();
        self.plan = plan;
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
    /// The words and operators a form starts with, one bit per interned id: the second test, so an operand that is a
    /// plain name costs a bit test and no lookup.
    first_words: BitVector,
    /// The file's syntax imports by the token their `use` is at: the group they activate, or none when the module
    /// they name doesn't exist.
    imports: Vec<(usize, Option<u8>)>,
    /// The operators the files of this table declare with `@operator`, by the form group that activates them.
    operators: Vec<(IdentifierId, OpInfo, u8)>,
    /// Deterministic 64-bit semantic fingerprint of all forms + syntax imports in this table (store-independent).
    fingerprint: u64,
}

#[inline]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0100_0000_01b3)
}

#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    h = fnv_u64(h, bytes.len() as u64);
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn fnv_tok_pat(mut h: u64, tp: &TokPat) -> u64 {
    h = fnv_u64(h, tp.kind as u64);
    fnv_bytes(h, tp.text.as_bytes())
}

fn fnv_kind(mut h: u64, k: &Kind) -> u64 {
    match k {
        Kind::Leaf(l) => fnv_u64(fnv_u64(h, 1), *l as u64),
        Kind::Form(idx) => fnv_u64(fnv_u64(h, 2), *idx as u64),
        Kind::Opt(inner) => fnv_kind(fnv_u64(h, 3), inner),
        Kind::Many(inner, sep) => {
            h = fnv_kind(fnv_u64(h, 4), inner);
            if let Some(s) = sep {
                h = fnv_tok_pat(fnv_u64(h, 1), s);
            }
            h
        }
        Kind::AtLeastOne(inner, sep) => {
            h = fnv_kind(fnv_u64(h, 5), inner);
            if let Some(s) = sep {
                h = fnv_tok_pat(fnv_u64(h, 1), s);
            }
            h
        }
        Kind::OneOf(ks) => {
            h = fnv_u64(fnv_u64(h, 6), ks.len() as u64);
            for sub in ks {
                h = fnv_kind(h, sub);
            }
            h
        }
    }
}

fn fnv_form(mut h: u64, form: &Form) -> u64 {
    h = fnv_bytes(h, form.name.as_bytes());
    h = fnv_u64(h, u64::from(form.group));
    h = fnv_u64(h, u64::from(form.namespaced));
    h = fnv_u64(h, u64::from(form.shadow));
    h = fnv_u64(h, form.category.map_or(255, |c| c as u64));
    h = fnv_u64(h, form.items.len() as u64);
    for item in &form.items {
        match item {
            Item::Tok(tp) => h = fnv_tok_pat(fnv_u64(h, 1), tp),
            Item::Glued => h = fnv_u64(h, 2),
            Item::Cap(name, kind) => {
                h = fnv_bytes(fnv_u64(h, 3), name.as_bytes());
                h = fnv_kind(h, kind);
            }
        }
    }
    h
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
    pub fn add_file(&mut self, file: crate::ids::FileId, tree: &Tree, tokens: &Tokens, group: u8, namespaced: bool) {
        // an operator can't be written after a namespace, so only a plain import brings it
        if !namespaced {
            self.add_operators(tokens, group.min(MAX_GROUP));
        }
        for decl in tree.nodes(tree.root()) {
            let read = Reader {
                tree,
                tokens,
                forms: self,
            };
            if let Some(mut form) = read.form(decl) {
                form.source_file = Some(file);
                form.group = group.min(MAX_GROUP);
                form.namespaced = namespaced;
                let index = self.forms.len();
                form.compile(self, index);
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
                    if let Some(id) = first.id {
                        self.first_words.set_growing(id.index());
                    }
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
                self.fingerprint = fnv_form(self.fingerprint, &form);
                self.forms.push(form);
            }
        }
    }

    /// The top-level `@operator` declarations of a file.
    fn add_operators(&mut self, tokens: &Tokens, group: u8) {
        let mut depth = 0usize;
        for i in 0..tokens.size() {
            match tokens.get_kind(TokenIndex::new(i as i32)) {
                Tok::LBrace => depth += 1,
                Tok::RBrace => depth = depth.saturating_sub(1),
                Tok::Operator if depth == 0 => {
                    let Some((id, info)) = declaration(tokens, i) else { continue };
                    self.operators.push((id, info, group));
                    // by spelling: the fingerprint does not depend on the store the ids are of
                    let text = tokens.get_token_text(TokenIndex::new(i as i32));
                    for byte in text.bytes() {
                        self.fingerprint = fnv_u64(self.fingerprint, u64::from(byte));
                    }
                    let what = info.infix.map_or(0, |g| u64::from(g.level())) * 4 + u64::from(info.prefix) * 2 + u64::from(info.postfix);
                    self.fingerprint = fnv_u64(self.fingerprint, what * 64 + u64::from(group));
                }
                _ => {}
            }
        }
    }

    pub fn has_operators(&self) -> bool {
        !self.operators.is_empty()
    }

    /// The declarations of `id` in the groups that are `active`.
    pub fn operators(&self, id: IdentifierId, active: u64) -> impl Iterator<Item = OpInfo> + '_ {
        self.operators.iter().filter(move |(op, _, group)| *op == id && active & (1 << *group) != 0).map(|(_, info, _)| *info)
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
        self.fingerprint = fnv_u64(self.fingerprint, imports.len() as u64);
        for &(at, grp) in &imports {
            self.fingerprint = fnv_u64(self.fingerprint, at as u64);
            self.fingerprint = fnv_u64(self.fingerprint, grp.map_or(255, u64::from));
        }
        self.imports = imports;
    }

    /// Deterministic store-independent fingerprint of this [`Forms`] table (forms + syntax imports).
    #[inline]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Deterministic store-independent fingerprint combining this table's forms with out-of-band per-file
    /// syntax import groups (so callers share one `Arc<Forms>` without cloning).
    #[inline]
    pub fn fingerprint_with_imports(&self, imports: &[(usize, Option<u8>)]) -> u64 {
        if imports.is_empty() {
            return self.fingerprint;
        }
        let mut h = fnv_u64(self.fingerprint, imports.len() as u64);
        for &(at, grp) in imports {
            h = fnv_u64(h, at as u64);
            h = fnv_u64(h, grp.map_or(255, u64::from));
        }
        h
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

    /// Whether a form can start with the word or operator spelled `id`: one bit test.
    #[inline(always)]
    pub fn may_start_word(&self, id: IdentifierId) -> bool {
        self.first_words.test_or_false(id.index())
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
/// Whether the constant `decl` is grammar the compiler does not compute: a form written by hand,
/// `name :: Syntax(R).{ sig = ..., build = ... }` (what `fn.syntax` stands for, which the library writes out where
/// `fn.syntax` cannot be written yet: an item's `name = k` is the identifier `k` itself, which no value can name), or
/// what is built from one, as the declaration of the `syntax` flavour is.
pub fn is_written_form(tree: &Tree, tokens: &Tokens, decl: NodeId) -> bool {
    let text = |n: NodeId| tree.token(n).map(|t| tokens.get_token_text(t));
    let written = |d: NodeId| {
        if tree.kind(d) != K::Const {
            return false;
        }
        let value = tree.child(d, 3);
        if tree.kind(value) != K::StructLit {
            return false;
        }
        let ty = tree.child(value, 0);
        tree.kind(ty) == K::Call && text(tree.child(ty, 0)).is_some_and(|t| t == "Syntax")
    };
    if tree.kind(decl) != K::Const {
        return false;
    }
    if written(decl) {
        return true;
    }
    let names: Vec<_> = tree
        .nodes(tree.root())
        .filter(|&d| written(d))
        .filter_map(|d| text(tree.child(d, 1)))
        .collect();
    if names.is_empty() {
        return false;
    }
    let mut pending = vec![tree.child(decl, 3)];
    while let Some(n) = pending.pop() {
        if tree.kind(n) == K::Name && text(n).is_some_and(|t| names.contains(&t)) {
            return true;
        }
        pending.extend(tree.nodes(n));
    }
    false
}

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
        let body = t.child(value, 4);
        let body_node = (t.kind(body) != K::None).then_some(body);
        let builds = self.builds(body);
        let builtin = match &builds {
            Builds::Node { name, .. } => Some(BuiltinForm::of(name)),
            _ => None,
        };
        let attrs = t.child(decl, 0);
        let shadow = t.kind(attrs) == K::Attrs
            && t.nodes(attrs)
                .any(|a| t.kind(a) == K::Attr && self.path(t.child(a, 0)) == ["shadow"]);
        Some(Form {
            name,
            category,
            items,
            builds,
            builtin,
            source_file: None,
            body_node,
            group: 0,
            namespaced: false,
            shadow,
            plan: Plan::default(),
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
            "\\" => Tok::Backslash,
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
            Kind::Leaf(Leaf::Block | Leaf::ItemBlock | Leaf::IrRegion) => {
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
