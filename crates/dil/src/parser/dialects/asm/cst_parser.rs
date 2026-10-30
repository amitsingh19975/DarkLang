//! `asm.block` syntax.
//!
//! ```text
//! asm.block <arch> [ins(...)] [outs(...)] [clobbers [exact](...)] [volatile] [pure] [readonly]
//!                  [attributes {...}] { body }
//!
//! ins(x0 = %a, gp64 $b = %b)       physical register, or class + virtual register, = value
//! outs(x0 : i64, gp64 $r : i64)    result i is read from this register, typed
//! ```
//!
//! The clauses may come in any order. `ins` and `outs` entries are `AsmBinding` nodes.

use std::sync::Arc;

use dark_lang_diagnostics::annotated_string::{
    AnnotatedString, AnnotatedStringBuilder, SyntaxScope,
};

use super::AsmDialect;
use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        asm::{AsmArch, AsmArchs, NoArch},
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

impl IrCstParser for AsmDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            "asm.block" => block(p),
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        (name == "asm.block").then_some(block_syntax as fn() -> AnnotatedString)
    }
}

fn block(p: &mut Parser) {
    let arch = architecture(p);

    loop {
        if at_word(p, "ins") {
            bindings(p, &*arch, false);
        } else if at_word(p, "outs") {
            bindings(p, &*arch, true);
        } else if at_word(p, "clobbers") {
            clobbers(p, &*arch);
        } else if p.opt_keyword("volatile") || p.opt_keyword("pure") || p.opt_keyword("readonly") {
        } else if p.opt_attributes() {
        } else {
            break;
        }
    }

    p.asm_body(&*arch);
}

fn at_word(p: &Parser, word: &str) -> bool {
    p.at(Identifier) && p.cur_text() == word
}

/// The architecture name. An unknown one is reported once, and the body is still parsed (with
/// an arch that knows no names) so the tree stays complete.
fn architecture(p: &mut Parser) -> Arc<dyn AsmArch> {
    if !p.at(Identifier) {
        p.err_expected("an assembly architecture (`aarch64`, `x86_64`, ...)");
        return Arc::new(NoArch);
    }

    let archs = p.ctx.extension::<AsmArchs>();
    let at = p.pos();
    let name = p.cur_text().into_owned();
    let n = p.start();
    p.bump_any();
    n.complete(p, NodeKind::Name);

    match archs.get(&name) {
        Some(arch) => arch,
        None => {
            p.err_unknown_asm_arch(at, &name, &archs.names());
            Arc::new(NoArch)
        }
    }
}

/// `ins(...)` or `outs(...)`
fn bindings(p: &mut Parser, arch: &dyn AsmArch, is_out: bool) {
    let m = p.start();
    p.bump(Identifier);
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| binding(p, arch, is_out));
    }
    m.complete(p, NodeKind::AsmBindingList);
}

/// `x0 = %a`, `gp64 $a = %a` (in); `x0 : i64`, `gp64 $r : i64` (out)
fn binding(p: &mut Parser, arch: &dyn AsmArch, is_out: bool) {
    let m = p.start();

    // a class word in front of a virtual register
    if p.at(Identifier) && p.nth_at(1, Dollar) {
        let class = p.start();
        p.bump_any();
        class.complete(p, NodeKind::Name);
    }
    p.asm_reg(arch);

    if is_out {
        if p.expect(Colon) {
            p.ty();
        }
    } else if p.expect(Eq) {
        p.value_use();
    }
    m.complete(p, NodeKind::AsmBinding);
}

/// `clobbers(x9, memory)` or `clobbers exact(...)`
fn clobbers(p: &mut Parser, arch: &dyn AsmArch) {
    let m = p.start();
    p.bump(Identifier);
    p.opt_keyword("exact");
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            p.asm_reg(arch);
        });
    }
    m.complete(p, NodeKind::ClobberList);
}

// MARK: Syntax help

type Row = fn(SyntaxScope) -> SyntaxScope;

fn row(b: AnnotatedStringBuilder, label: &str, example: Row) -> AnnotatedStringBuilder {
    b.plain("\n  ")
        .emphasis(format!("{label:<10}"))
        .syntax(example)
}

fn block_syntax() -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ");
    let b = b.syntax(|s| {
        s.op("asm.block")
            .plain(" ")
            .keyword("arch")
            .plain(" ins(...) outs(...) clobbers(...) { body }")
    });
    let b = row(b, "example", |s| {
        s.op("asm.block")
            .plain(" aarch64 ")
            .keyword("ins")
            .punct("(")
            .value("x0")
            .operator(" = ")
            .value("%a")
            .punct(") ")
            .keyword("outs")
            .punct("(")
            .value("x0")
            .punct(" : ")
            .ty("i64")
            .punct(") { ... }")
    });
    let b = row(b, "ins", |s| {
        s.value("x0")
            .operator(" = ")
            .value("%a")
            .punct(",  ")
            .ty("gp64")
            .plain(" ")
            .value("$a")
            .operator(" = ")
            .value("%a")
    });
    let b = row(b, "outs", |s| {
        s.value("x0")
            .punct(" : ")
            .ty("i64")
            .punct(",  ")
            .ty("gp64")
            .plain(" ")
            .value("$r")
            .punct(" : ")
            .ty("i64")
    });
    let b = row(b, "clobbers", |s| {
        s.keyword("clobbers")
            .punct("(x9, memory)")
            .plain("   ")
            .keyword("clobbers exact")
            .punct("(x9, nzcv)")
    });
    let b = row(b, "modifiers", |s| {
        s.keyword("volatile")
            .plain("  ")
            .keyword("pure")
            .plain("  ")
            .keyword("readonly")
    });
    b.build()
}
