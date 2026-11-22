//! Assembly bodies: one grammar for every ISA, tables per architecture.
//!
//! ```text
//! body        { stmt* }                          stmts end at a newline or `;`
//! stmt        label | directive | instruction
//! label       name:  1:  .Lloop:
//! directive   .align 4        .reg .pred %p1
//! instruction [@[!]pred] [prefix...] mnemonic[.suffix...] [operand, ...]
//! operand     register  #imm  [mem]  {reglist}  shift  symbolic-imm  label  @symbol
//! mem         [base + index*scale + disp] [: type]     [x1, #8]!     [x1, x2, lsl 3]
//! ```
//!
//! Destination first, comma separated, memory in brackets: the order x86 (Intel), AArch64,
//! RISC-V and PTX already use. There is no AT&T mode. A memory operand carries its access
//! size as an IR type (`[rdi + 8] : i64`), only where no register fixes it.
//!
//! The grammar is arch neutral and purely structural. Everything arch specific is behind
//! [`AsmArch`]: which words are registers, symbolic immediates and shifts, which words are
//! instruction prefixes (`lock`), and an optional hook for syntax this grammar cannot express.
//! The lexer splits `v0.4s` or `ld.global.v4.f32` into glued tokens; the CST keeps them as
//! written (one `RegName` / `Name` node) and the arch table validates the text later, the
//! same way shapes are handled.
//!
//! An instruction ends at a newline or `;`, a rule that applies to asm bodies only: the rest of
//! the language does not look at line breaks.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use dark_lang_adt::map::ConcurrentMap;

use dark_lang_diagnostics::annotated_string::{
    AnnotatedString, AnnotatedStringBuilder, SyntaxScope,
};

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        expr::{ExprGrammar, Infix, Prefix},
        marker::CompletedMarker,
        node::NodeKind,
        parser::{Parser, TokenSet},
    },
};

// MARK: Arch table

/// An operand of an instruction as an architecture without an instruction table sees it: enough to
/// check it against a grammar, not the operand itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmArg<'a> {
    /// A register or an id by its spelling: `%x`, `$a`, `x0`.
    Reg(&'a str),
    /// An integer immediate.
    Int,
    /// A floating-point immediate.
    Real,
    /// A string literal.
    Str,
    /// A bare word: an enumerant (`Function`, `Uniform`) or a label.
    Word(&'a str),
    /// Anything else (memory, a list, a shift).
    Other,
}

/// One instruction of a block, as an architecture without an instruction table sees it.
pub struct BlockInst<'a> {
    pub mnemonic: &'a str,
    pub args: Vec<AsmArg<'a>>,
    /// Written `%r = Op ...`: the first argument is the result.
    pub result_first: bool,
}

/// Something wrong with a block as a whole (an id used before it is defined), at an instruction.
pub struct BlockProblem {
    /// The instruction it is about, as an index into the block's instructions; the block if none.
    pub inst: Option<usize>,
    pub error: bool,
    pub message: dark_lang_diagnostics::errors::Diag,
}

/// What an arch table says about a bare word in operand position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmWord {
    /// A register: `x0`, `rax`, `zmm0`, `a0`.
    Register,
    /// A symbolic immediate: a condition code, barrier option, rounding mode (`eq`, `sy`).
    SymImm,
    /// A shift or extend keyword: `lsl`, `sxtw`.
    Shift,
    /// Anything else: a label or symbol name.
    Name,
}

/// Per architecture facts the structural grammar needs. Implementations answer from data
/// (for example the ISA blob), never by parsing.
pub trait AsmArch: Send + Sync + 'static {
    /// `aarch64`, `x86_64`, `ptx`, ...
    fn name(&self) -> &str;

    /// What the word `word` is in operand position (`v0` for `v0.4s`).
    fn classify(&self, _word: &str) -> AsmWord {
        AsmWord::Name
    }

    /// An instruction prefix that is followed by the real mnemonic: `lock`, `rep`.
    fn is_prefix(&self, _word: &str) -> bool {
        false
    }

    /// A register class word, as in `ins(gp64 $a = %a)`.
    fn is_reg_class(&self, _word: &str) -> bool {
        false
    }

    /// Whether `word` names a register of the architecture itself (not a virtual `$name`).
    fn is_register(&self, word: &str) -> bool {
        self.classify(word) == AsmWord::Register
    }

    /// What is wrong with a mnemonic as written, for architectures verified by structure rather
    /// than by an instruction table. `None` when it is fine, or when the architecture has a table.
    fn mnemonic_problem(&self, _mnemonic: &str) -> Option<dark_lang_diagnostics::errors::Diag> {
        None
    }

    /// Whether an instruction may be written `%r = mnemonic operands`, the result first, with
    /// operands separated by spaces as well as commas (SPIR-V).
    fn result_first(&self) -> bool {
        false
    }

    /// What is wrong with the operands of `mnemonic`, for an architecture whose grammar says what
    /// each operand is. `None` when they fit, or when the architecture has no such grammar.
    fn operand_problem(
        &self,
        _mnemonic: &str,
        _args: &[AsmArg<'_>],
        _result_first: bool,
    ) -> Option<dark_lang_diagnostics::errors::Diag> {
        None
    }

    /// What is wrong with the instructions of a block taken together: in SPIR-V, an id used where
    /// nothing has defined it. `inputs` and `outputs` are the registers `ins(...)` and `outs(...)`
    /// bind, by name.
    fn block_problems(
        &self,
        _insts: &[BlockInst<'_>],
        _inputs: &[&str],
        _outputs: &[&str],
    ) -> Vec<BlockProblem> {
        Vec::new()
    }

    /// The opcodes the architecture is known to have, to suggest the nearest one for a misspelling.
    fn known_opcodes(&self) -> &[&'static str] {
        &[]
    }

    /// The architecture's ISA tables, for architectures that have a blob (verification asks them).
    fn isa_arch(&self) -> Option<&crate::parser::dialects::asm::arch::IsaArch> {
        None
    }

    /// Parse an operand this grammar cannot express (exotic syntax). Return `None` to leave the
    /// token to the shared grammar; return a node after consuming to take over.
    fn parse_operand(&self, _p: &mut Parser) -> Option<CompletedMarker> {
        None
    }
}

/// An arch that knows nothing: every word is a name. Used after an unknown architecture was
/// reported, so the body still produces a tree.
pub struct NoArch;

impl AsmArch for NoArch {
    fn name(&self) -> &str {
        "<unknown>"
    }
}

type MakeArch = Box<dyn Fn() -> Arc<dyn AsmArch> + Send + Sync>;

struct Entry {
    make: MakeArch,
    cell: OnceLock<Arc<dyn AsmArch>>,
    loading: AtomicBool,
}

/// The architectures a context knows, reached with `ctx.extension::<AsmArchs>()`.
///
/// Entries may be registered lazily: loading an ISA blob decompresses hundreds of KiB, which
/// nobody should pay for a context that never assembles for that architecture.
#[derive(Default)]
pub struct AsmArchs {
    entries: ConcurrentMap<String, Arc<Entry>>,
}

impl AsmArchs {
    pub fn register(&self, arch: Arc<dyn AsmArch>) {
        let name = arch.name().to_owned();
        let cell = OnceLock::new();
        let _ = cell.set(arch.clone());
        self.insert(
            name,
            Entry {
                make: Box::new(move || arch.clone()),
                cell,
                loading: AtomicBool::new(true),
            },
        );
    }

    /// Register `make`, run on first lookup and cached.
    pub fn register_lazy(
        &self,
        name: &str,
        make: impl Fn() -> Arc<dyn AsmArch> + Send + Sync + 'static,
    ) {
        self.insert(
            name.to_owned(),
            Entry {
                make: Box::new(make),
                cell: OnceLock::new(),
                loading: AtomicBool::new(false),
            },
        );
    }

    fn insert(&self, name: String, entry: Entry) {
        self.entries.insert(name, Arc::new(entry));
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn AsmArch>> {
        let entry = self.entries.get(name)?.clone();
        Some(entry.cell.get_or_init(|| (entry.make)()).clone())
    }

    /// Returns `Some(arch)` immediately if `name` is already loaded. Otherwise triggers a single
    /// background thread to load and cache it and returns `None` without blocking the caller.
    pub fn try_get_or_preload(&self, name: &str) -> Option<Arc<dyn AsmArch>> {
        let entry = self.entries.get(name)?.clone();
        if let Some(arch) = entry.cell.get() {
            return Some(arch.clone());
        }
        if !entry.loading.swap(true, Ordering::AcqRel) {
            let thread_name = format!("dark-isa-{name}");
            let _ = std::thread::Builder::new().name(thread_name).spawn(move || {
                let _ = entry.cell.get_or_init(|| (entry.make)());
            });
        }
        None
    }

    /// Whether `name` is already loaded in memory.
    pub fn is_loaded(&self, name: &str) -> bool {
        self.entries
            .get(name)
            .is_some_and(|entry| entry.cell.get().is_some())
    }

    /// Registered names, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.entries.iter().map(|e| e.key().clone()).collect();
        names.sort();
        names
    }
}

// MARK: Body

/// Where recovery inside a body resumes: the next line, or after a `;`.
fn at_stmt_start(p: &Parser) -> bool {
    p.at_line_start() || p.at(Semi)
}

/// An instruction ends here: end of input, end of the body, `;`, or a new line.
fn at_inst_end(p: &Parser) -> bool {
    p.at_eof() || p.at(RBrace) || p.at(Semi) || p.at_line_start()
}

fn asm_body(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    if !p.at(LBrace) {
        return p.err_node("an assembly body (`{ ... }`)");
    }
    p.nested(|p| {
        p.syntax_scope(body_syntax, |p| {
            let m = p.start();
            p.bump(LBrace);
            p.scope(TokenSet::EMPTY.with(RBrace), |p| {
                p.with_statement_start(at_stmt_start, |p| {
                    p.repeat(|p| p.at(RBrace), |p| statement(p, arch));
                });
            });
            p.expect(RBrace);
            m.complete(p, NodeKind::AsmBody)
        })
    })
}

fn statement(p: &mut Parser, arch: &dyn AsmArch) {
    if p.at(Semi) {
        p.bump_any();
    } else if at_label(p) {
        label(p);
    } else if p.at(Dot) && p.nth_at(1, Identifier) && p.nth_text(1) == "inst" {
        raw_inst(p);
    } else if p.at(Dot) && p.nth_at(1, Identifier) {
        directive(p, arch);
    } else if p.at(At) || p.at(Identifier) || (arch.result_first() && result_ahead(p)) {
        instruction(p, arch);
    } else {
        p.err_skip("an instruction", TokenSet::EMPTY);
    }
}

/// `name:`, `1:` or `.Lname:`
fn at_label(p: &Parser) -> bool {
    (matches!(p.peek(), Identifier | IntLiteral) && p.nth_at(1, Colon))
        || (p.at(Dot) && p.nth_at(1, Identifier) && p.nth_at(2, Colon))
}

fn label(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if p.at(Dot) {
        p.bump(Dot);
    }
    p.bump_any();
    p.bump(Colon);
    m.complete(p, NodeKind::AsmLabel)
}

/// `.inst 0xd503437f[, 0x...]`: encoded instruction words, as C, C++ and Rust asm blocks allow.
/// Only integer literals make sense here; the arch's word size is the verifier's check.
fn raw_inst(p: &mut Parser) -> CompletedMarker {
    p.syntax_scope(raw_inst_syntax, |p| {
        let m = p.start();
        p.bump(Dot);
        let n = p.start();
        p.bump(Identifier);
        n.complete(p, NodeKind::Name);

        let words = p.start();
        loop {
            if p.at(IntLiteral) {
                let w = p.start();
                p.bump_any();
                w.complete(p, NodeKind::Literal);
            } else {
                p.err_node("an encoded instruction word, such as `0xd503437f`");
            }
            if !p.eat(Comma) {
                break;
            }
        }
        words.complete(p, NodeKind::OperandList);

        if !at_inst_end(p) {
            p.err_expected("a newline or `;` after the instruction");
        }
        m.complete(p, NodeKind::AsmRawInst)
    })
}

/// `.align 4`, `.reg .pred %p1`: operands may be separated by whitespace as well as commas.
fn directive(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    let m = p.start();
    p.bump(Dot);
    let n = p.start();
    glued_run(p);
    n.complete(p, NodeKind::Name);
    if !at_inst_end(p) {
        let ops = p.start();
        loop {
            operand(p, arch);
            if !p.eat(Comma) && at_inst_end(p) {
                break;
            }
        }
        ops.complete(p, NodeKind::OperandList);
    }
    m.complete(p, NodeKind::AsmDirective)
}

fn instruction(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    p.syntax_scope(inst_syntax, |p| {
        let m = p.start();

        if p.at(At) {
            predicate(p, arch);
        }

        while p.at(Identifier)
            && arch.is_prefix(&p.cur_text())
            && matches!(p.nth(1), Identifier)
            && !p.nth_at(1, Colon)
        {
            let pre = p.start();
            p.bump_any();
            pre.complete(p, NodeKind::AsmPrefix);
        }

        if arch.result_first() && result_ahead(p) {
            let r = p.start();
            reg_name(p, arch);
            p.bump(Eq);
            r.complete(p, NodeKind::AsmResult);
        }

        let name = p.start();
        if p.at(Identifier) {
            glued_run(p);
        } else {
            p.err_expected("an instruction mnemonic");
        }
        name.complete(p, NodeKind::Name);

        if !at_inst_end(p) {
            let ops = p.start();
            loop {
                operand(p, arch);
                decorators(p);
                // a result-first architecture separates operands by spaces as well
                if !p.eat(Comma) && !(arch.result_first() && !at_inst_end(p)) {
                    break;
                }
            }
            ops.complete(p, NodeKind::OperandList);
        }

        if !at_inst_end(p) {
            p.err_expected("a newline or `;` after the instruction");
        }
        m.complete(p, NodeKind::AsmInst)
    })
}

/// Whether the instruction starts `%name =`: an id (a few glued words) and then `=`.
fn result_ahead(p: &Parser) -> bool {
    if !matches!(p.peek(), Percentage | Dollar) {
        return false;
    }
    let mut i = 1;
    while matches!(p.nth(i), Identifier | IntLiteral | Dot) && i < 8 {
        i += 1;
    }
    i > 1 && p.nth_at(i, Eq)
}

/// `@%p1`, `@!%p1`
fn predicate(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    let m = p.start();
    p.bump(At);
    p.eat(Bang);
    reg_name(p, arch);
    m.complete(p, NodeKind::AsmPredicate)
}

/// `{k1}`, `{z}`, `{rn-sae}` glued behind an operand.
fn decorators(p: &mut Parser) {
    // after an operand a `{` can only be a decorator: a register list starts an operand
    while p.at(LBrace) && decorator_len(p).is_some() {
        let m = p.start();
        p.bump(LBrace);
        while !p.at(RBrace) {
            p.bump_any();
        }
        p.bump(RBrace);
        m.complete(p, NodeKind::AsmDecorator);
    }
}

/// Tokens between `{` and the closing `}` of a decorator, if the shape is one (a few words,
/// no commas: `{k1}`, `{rn-sae}`), so a register list is never mistaken for one.
fn decorator_len(p: &Parser) -> Option<usize> {
    for i in 1..=4 {
        match p.nth(i) {
            RBrace => return (i > 1).then_some(i),
            Identifier | Minus | IntLiteral => {}
            _ => return None,
        }
    }
    None
}

// MARK: Operands

/// Consume the current token and the tokens glued to it that continue a word: `.4s`, `.f32`,
/// a trailing digit group. (`v0.4s` lexes as `v0` `.` `4` `s`.)
fn glued_run(p: &mut Parser) {
    p.bump_any();
    loop {
        let dotted =
            p.glued() && p.at(Dot) && matches!(p.nth(1), Identifier | IntLiteral) && p.glued_nth(1);
        if dotted {
            p.bump_any();
            p.bump_any();
        } else if p.glued() && matches!(p.peek(), Identifier | IntLiteral) {
            p.bump_any();
        } else {
            break;
        }
    }
}

/// A register spelled `x0`, `v0.4s`, `$a`, `%r1`, `memory`: a `RegName`, kept as written.
/// An element index may follow (`v0.s[1]`).
fn reg_name(p: &mut Parser, _arch: &dyn AsmArch) -> CompletedMarker {
    let m = p.start();
    match p.peek() {
        Dollar | Percentage => {
            p.bump_any();
            if matches!(p.peek(), Identifier | IntLiteral) && p.glued() {
                glued_run(p);
            } else {
                p.err_expected("a register name");
            }
        }
        Identifier => glued_run(p),
        _ => {
            p.err_expected("a register");
        }
    }
    // `v[0:3]`, `s[2:3]`: a register range (AMDGPU)
    if p.at(LBracket)
        && p.glued()
        && p.nth_at(1, IntLiteral)
        && p.nth_at(2, Colon)
        && p.nth_at(3, IntLiteral)
        && p.nth_at(4, RBracket)
    {
        for _ in 0..5 {
            p.bump_any();
        }
    } else if p.at(LBracket) && p.glued() && p.nth_at(1, IntLiteral) && p.nth_at(2, RBracket) {
        p.bump(LBracket);
        p.bump(IntLiteral);
        p.bump(RBracket);
    }
    m.complete(p, NodeKind::RegName)
}

/// `#8`, `8`, `-3`, `#1.5`, `0xff`, `"text"`: the glued `1` `.` `5` of a float stays one node.
fn immediate(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.eat(Hash);
    if p.at(Minus) || p.at(Plus) {
        p.bump_any();
    }
    match p.peek() {
        IntLiteral => {
            p.bump_any();
            while p.at(Dot) && p.glued() && p.nth_at(1, IntLiteral) && p.glued_nth(1) {
                p.bump_any();
                p.bump_any();
            }
        }
        FloatLiteral | StringLiteral | CharLiteral | TrueBoolLiteral | FalseBoolLiteral => {
            p.bump_any()
        }
        _ => {
            p.err_expected("an immediate");
        }
    }
    m.complete(p, NodeKind::Literal)
}

/// `.Lloop`, `.pred`, `L1`, `1b`: a label, a symbol, or a directive word.
fn name_run(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    if p.at(Dot) {
        p.bump_any();
    }
    if matches!(p.peek(), Identifier | IntLiteral) {
        glued_run(p);
    } else {
        p.err_expected("a name");
    }
    m.complete(p, NodeKind::Name)
}

/// `lsl #2`, `lsl 2`, `sxtw`
fn shift(p: &mut Parser) -> CompletedMarker {
    let m = p.start();
    p.bump(Identifier);
    p.eat(Hash);
    if p.at(IntLiteral) {
        p.bump_any();
    }
    m.complete(p, NodeKind::AsmShift)
}

/// One operand. The arch's own hook goes first, then the shared grammar.
fn operand(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    if let Some(done) = arch.parse_operand(p) {
        return done;
    }
    match p.peek() {
        LBracket => memory(p, arch),
        LBrace => reg_list(p, arch),
        // `8(a1)` first: it starts like an immediate
        IntLiteral | Minus | Plus if is_offset_base(p) => offset_base(p, arch),
        Hash | Minus | Plus | FloatLiteral | StringLiteral | CharLiteral | TrueBoolLiteral
        | FalseBoolLiteral => immediate(p),
        // `1b` / `1f` are local label references, other numbers are immediates
        IntLiteral if is_local_label_ref(p) => name_run(p),
        IntLiteral => immediate(p),
        Dollar | Percentage => reg_name(p, arch),
        Dot => name_run(p),
        At => p.symbol_ref(),
        Identifier if is_register_range(p) => reg_name(p, arch),
        Identifier => word(p, arch),
        _ => p.err_node("an operand"),
    }
}

/// `v[0:3]`: a name with a glued range of register numbers.
fn is_register_range(p: &Parser) -> bool {
    p.nth_at(1, LBracket)
        && p.glued_nth(1)
        && p.nth_at(2, IntLiteral)
        && p.nth_at(3, Colon)
        && p.nth_at(4, IntLiteral)
        && p.nth_at(5, RBracket)
}

/// `8(a1)`, `-4(sp)`: RISC-V, MIPS and PowerPC spell memory as `offset(base)`.
fn is_offset_base(p: &Parser) -> bool {
    let mut i = 0;
    if matches!(p.nth(i), Minus | Plus) {
        i += 1;
    }
    p.nth_at(i, IntLiteral) && p.nth_at(i + 1, LParen) && p.glued_nth(i + 1)
}

fn offset_base(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    let m = p.start();
    immediate(p);
    p.bump(LParen);
    reg_name(p, arch);
    p.expect(RParen);
    m.complete(p, NodeKind::AsmMemAddr)
}

fn is_local_label_ref(p: &Parser) -> bool {
    p.nth_at(1, Identifier) && p.glued_nth(1) && matches!(p.nth_text(1).as_ref(), "b" | "f")
}

/// A bare word as an operand: the arch table decides what it is.
fn word(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    let class = arch.classify(&p.cur_text());
    match class {
        AsmWord::Register => reg_name(p, arch),
        AsmWord::Shift => shift(p),
        AsmWord::SymImm => {
            let m = p.start();
            p.bump_any();
            m.complete(p, NodeKind::AsmSymImm)
        }
        AsmWord::Name => name_run(p),
    }
}

/// `{v0.4s, v1.4s}`, `{v0.4s - v3.4s}`, `{%f1, %f2}`
fn reg_list(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    let m = p.start();
    p.bump(LBrace);
    p.delimited(RBrace, Some(Comma), |p| {
        reg_name(p, arch);
        if p.eat(Minus) {
            reg_name(p, arch);
        }
    });
    m.complete(p, NodeKind::AsmRegList)
}

/// `[base + index*scale + disp]`, `[x1, #8]!`, `[x1, x2, lsl 3]`, with an optional `: type`.
fn memory(p: &mut Parser, arch: &dyn AsmArch) -> CompletedMarker {
    p.nested(|p| {
        let m = p.start();
        p.bump(LBracket);
        p.delimited(RBracket, Some(Comma), |p| {
            if p.at(Identifier) && arch.classify(&p.cur_text()) == AsmWord::Shift {
                shift(p);
            } else {
                p.expr(&AddrExpr { arch });
            }
        });
        if p.at(Bang) && p.glued() {
            let w = p.start();
            p.bump_any();
            w.complete(p, NodeKind::AsmPreIndex);
        }
        if p.eat(Colon) {
            p.ty();
        }
        m.complete(p, NodeKind::AsmMemAddr)
    })
}

/// The expression inside a memory operand: `+ - *` over registers and integers.
struct AddrExpr<'a> {
    arch: &'a dyn AsmArch,
}

impl ExprGrammar for AddrExpr<'_> {
    fn infix(&self, p: &Parser) -> Option<Infix> {
        Some(match p.peek() {
            Plus | Minus => Infix::left(1, 1),
            Star => Infix::left(2, 1),
            _ => return None,
        })
    }

    fn prefix(&self, p: &Parser) -> Option<Prefix> {
        p.at(Minus).then(|| Prefix::new(3))
    }

    fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> {
        Some(match p.peek() {
            Hash | IntLiteral | FloatLiteral => immediate(p),
            Dollar | Percentage => reg_name(p, self.arch),
            Identifier => word(p, self.arch),
            _ => return None,
        })
    }

    fn stops(&self) -> TokenSet {
        TokenSet::new(&[Comma, RBracket])
    }

    fn what(&self) -> &'static str {
        "an address component"
    }
}

// MARK: Public API
//
// What a dialect needs to put assembly in its own syntax (`asm.block` is the first user).
impl Parser<'_, '_, '_> {
    /// `{ instructions }` for `arch`.
    pub fn asm_body(&mut self, arch: &dyn AsmArch) -> CompletedMarker {
        asm_body(self, arch)
    }

    /// One assembly operand for `arch`.
    pub fn asm_operand(&mut self, arch: &dyn AsmArch) -> CompletedMarker {
        operand(self, arch)
    }

    /// A register written as `x0`, `v0.4s`, `$a`, `%r1` or a pseudo register (`memory`).
    pub fn asm_reg(&mut self, arch: &dyn AsmArch) -> CompletedMarker {
        reg_name(self, arch)
    }
}

// MARK: Syntax help

type Row = fn(SyntaxScope) -> SyntaxScope;

fn row(b: AnnotatedStringBuilder, label: &str, example: Row) -> AnnotatedStringBuilder {
    b.plain("\n  ")
        .emphasis(format!("{label:<10}"))
        .syntax(example)
}

fn body_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder()
        .plain("an assembly body is statements, one per line or separated by `;`:");
    let b = row(b, "label", |s| {
        s.block("1:")
            .plain("   ")
            .block("done:")
            .plain("   ")
            .block(".Lloop:")
    });
    let b = row(b, "directive", |s| s.keyword(".align").plain(" 4"));
    let b = row(b, "inst", |s| s.keyword("add").plain(" x0, x1, x2"));
    b.build()
}

fn raw_inst_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword(".inst")
                .plain(" ")
                .number("0xd503437f")
                .punct(", ")
                .number("0x...")
        })
        .plain("\n  encoded instruction words, inserted as they are")
        .build()
}

fn inst_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ");
    let b = b.syntax(|s| {
        s.punct("[@pred] ")
            .keyword("mnemonic")
            .plain(" dst, src, ...")
    });
    let b = row(b, "register", |s| {
        s.value("x0")
            .punct(", ")
            .value("rax")
            .punct(", ")
            .value("v0.4s")
            .punct(", ")
            .value("$a")
    });
    let b = row(b, "immediate", |s| {
        s.number("#8")
            .punct(", ")
            .number("8")
            .punct(", ")
            .number("#0xff")
    });
    let b = row(b, "memory", |s| {
        s.punct("[")
            .value("x1")
            .punct(", ")
            .number("#8")
            .punct("]!")
            .plain("   ")
            .punct("[")
            .value("rbx")
            .plain(" + ")
            .value("rcx")
            .plain("*")
            .number("4")
            .plain(" + ")
            .number("8")
            .punct("] : ")
            .ty("i64")
    });
    let b = row(b, "list", |s| {
        s.punct("{")
            .value("v0.4s")
            .punct(", ")
            .value("v1.4s")
            .punct("}")
    });
    b.build()
}
