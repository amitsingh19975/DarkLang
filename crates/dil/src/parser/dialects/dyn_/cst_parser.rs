//! `dyn` op syntax:
//!
//! ```text
//! %w = dyn.slot_word %vt, "Trait"[0] : index
//! %r = dyn.call %data, %vt, "Trait"[2](%a, %b) : (i64, !llvm.ptr) -> i64
//! dyn.call %data, %vt, "Trait"[2]() : () -> ()
//! ```

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::Tok::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
};

use super::DynDialect;

impl IrCstParser for DynDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // %w = dyn.slot_word %vt, "Trait"[slot] {attrs} : index
            "dyn.slot_word" => {
                p.value_use();
                p.expect(Comma);
                p.expect(StringLiteral);
                p.expect(LBracket);
                p.expect(IntLiteral);
                p.expect(RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // [%r =] dyn.call %data, %vt, "Trait"[slot](%a, %b) {attrs} : (T0, T1) -> R
            "dyn.call" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.expect(Comma);
                p.expect(StringLiteral);
                p.expect(LBracket);
                p.expect(IntLiteral);
                p.expect(RBracket);
                p.operands_in(LParen, RParen);
                p.opt_attr_dict();
                p.colon_type();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "dyn.slot_word" => Some(slot_word_syntax),
            "dyn.call" => Some(call_syntax),
            _ => None,
        }
    }
}

fn slot_word_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("dyn.slot_word")
                .plain(" ")
                .value("%vt")
                .punct(", ")
                .plain("\"Trait\"[slot]")
                .plain(" : ")
                .ty("index")
        })
        .build()
}

fn call_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("dyn.call")
                .plain(" ")
                .value("%data")
                .punct(", ")
                .value("%vt")
                .punct(", ")
                .plain("\"Trait\"[slot](")
                .value("%args...")
                .punct(")")
                .plain(" : ")
                .ty("(T...) -> R")
        })
        .build()
}
