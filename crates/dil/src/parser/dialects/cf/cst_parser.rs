//! `cf` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::Tok::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::CfDialect;

impl IrCstParser for CfDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // cf.br ^bb1(%x : i32)
            "cf.br" => {
                p.successor();
            }
            // cf.cond_br %c, ^t(%a : i32), ^f
            "cf.cond_br" => {
                p.value_use();
                p.expect(Comma);
                p.successor();
                p.expect(Comma);
                p.successor();
            }
            // cf.switch %flag : i32, [default: ^d, 1: ^a(%x : i32), 2: ^b]
            "cf.switch" => {
                p.value_use();
                if p.expect(Colon) {
                    p.ty();
                }
                if p.expect(Comma) && p.expect(LBracket) {
                    p.delimited(RBracket, Some(Comma), |p| {
                        let case = p.start();
                        if !p.opt_keyword("default") {
                            p.attr_value_untyped();
                        }
                        if p.expect(Colon) {
                            p.successor();
                        }
                        case.complete(p, NodeKind::SwitchCase);
                    });
                }
            }
            // cf.assert %ok, "message {%x}" label part "text"
            "cf.assert" => {
                p.value_use();
                p.expect(Comma);
                message(p);
                panic_tail(p);
                p.opt_attr_dict();
            }
            // cf.panic "message {%x}" label part "text"
            "cf.panic" => {
                message(p);
                panic_tail(p);
                p.opt_attr_dict();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "cf.br" => Some(br_syntax),
            "cf.cond_br" => Some(cond_br_syntax),
            "cf.switch" => Some(switch_syntax),
            "cf.assert" | "cf.panic" => Some(panic_syntax),
            _ => None,
        }
    }
}

fn br_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("cf.br")
                .plain(" ")
                .global("^dest")
                .punct("(")
                .value("%a")
                .plain(" : ")
                .ty("type")
                .punct(")")
        })
        .build()
}

fn cond_br_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("cf.cond_br")
                .plain(" ")
                .value("%cond")
                .plain(", ")
                .global("^true")
                .plain(", ")
                .global("^false")
        })
        .build()
}

fn switch_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("cf.switch")
                .plain(" ")
                .value("%flag")
                .plain(" : ")
                .ty("type")
                .plain(", [default: ")
                .global("^d")
                .plain(", 0: ")
                .global("^zero")
                .plain("]")
        })
        .build()
}

/// The message: a format string (`"index {%i}"`) or a plain string, which is its text as it is.
pub(crate) fn message(p: &mut Parser) {
    if p.at(FormatBegin) {
        format_string(p);
    } else {
        p.expect(StringLiteral);
    }
}

/// `label part "text"`, any number: the parts of the source (the names of the capture table the op is tagged with, `~table`) that the report marks.
pub(crate) fn panic_tail(p: &mut Parser) {
    while p.at(Identifier) && p.cur_text() == "label" {
        let label = p.start();
        p.bump(Identifier);
        name(p);
        message(p);
        label.complete(p, NodeKind::PanicLabel);
    }
}

/// `"text {%value} text {%n:u} {(%ptr, %len):str} {part:src}"`.
fn format_string(p: &mut Parser) {
    let m = p.start();
    p.bump(FormatBegin);
    loop {
        match p.peek() {
            FormatText => p.bump_any(),
            LBrace => placeholder(p),
            FormatEnd => {
                p.bump_any();
                break;
            }
            _ => {
                p.err_expected("the end of the format string");
                break;
            }
        }
    }
    m.complete(p, NodeKind::FormatString);
}

fn placeholder(p: &mut Parser) {
    let m = p.start();
    p.bump(LBrace);
    match p.peek() {
        Percentage => {
            p.value_use();
        }
        LParen => {
            p.bump(LParen);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.expect(RParen);
        }
        Identifier => name(p),
        _ => p.err_expected(
            "a value (`%x`), a pair (`(%ptr, %len)`) or the name of a part of the source",
        ),
    }
    if p.eat(Colon) {
        let spec = p.start();
        if p.at(Identifier) {
            p.bump_any();
        } else {
            p.err_expected("a format spec");
        }
        spec.complete(p, NodeKind::FormatSpec);
    }
    p.expect(RBrace);
    m.complete(p, NodeKind::FormatPlaceholder);
}

fn name(p: &mut Parser) {
    let n = p.start();
    if p.at(Identifier) {
        p.bump_any();
    } else {
        p.err_expected("a name");
    }
    n.complete(p, NodeKind::Name);
}

fn panic_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("cf.assert")
                .plain(" ")
                .value("%ok")
                .plain(", ")
                .string("\"index {")
                .value("%i")
                .string("} is out of range\"")
                .plain(" label ")
                .plain("part ")
                .string("\"this is {")
                .value("%i")
                .string("}\"")
                .plain("   or   cf.panic ")
                .string("\"message\"")
        })
        .build()
}
