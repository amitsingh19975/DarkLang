//! `cf` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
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
            // cf.assert %ok, "message {x}" with (x = %v) label part "text"
            "cf.assert" => {
                p.value_use();
                p.expect(Comma);
                p.expect(StringLiteral);
                panic_tail(p);
            }
            // cf.panic "message {x}" with (x = %v) label part "text"
            "cf.panic" => {
                p.expect(StringLiteral);
                panic_tail(p);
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

/// `with (name = %value, …)` and `label part "text"`, both optional: what the message of a panic is filled in with, and the parts of the source it
/// points at (the names of the capture table the op is tagged with, `~table`).
fn panic_tail(p: &mut Parser) {
    if p.opt_keyword("with") && p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            let binding = p.start();
            name(p);
            if p.expect(Eq) {
                p.value_use();
            }
            binding.complete(p, NodeKind::PanicBinding);
        });
    }
    while p.at(Identifier) && p.cur_text() == "label" {
        let label = p.start();
        p.bump(Identifier);
        name(p);
        p.expect(StringLiteral);
        label.complete(p, NodeKind::PanicLabel);
    }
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
                .string("\"index {i} is out of range\"")
                .plain(" with (")
                .plain("i = ")
                .value("%idx")
                .plain(") label ")
                .plain("part ")
                .string("\"text\"")
                .plain("   or   cf.panic ")
                .string("\"message\"")
        })
        .build()
}
