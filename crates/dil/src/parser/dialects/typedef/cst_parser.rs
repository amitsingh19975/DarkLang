//! `type` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
};

use super::TypeDialect;

impl IrCstParser for TypeDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // type.def @name[<T: type, N: index>] = type
            "type.def" => {
                p.symbol_ref();
                if p.at(LAngle) {
                    p.generic_header();
                }
                p.expect(Eq);
                p.ty();
            }
            // type.if {query} { … } [else if {query} { … }]… [else { … }]
            "type.if" => return super::guard::parse(p),
            "type.yield" => {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            // type.trait @name = integer, float
            "type.trait" => {
                p.symbol_ref();
                p.expect(Eq);
                loop {
                    let n = p.start();
                    p.expect(Identifier);
                    n.complete(p, crate::parser::cst::node::NodeKind::Name);
                    if !p.eat(Comma) {
                        break;
                    }
                }
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "type.def" => Some(def_syntax as fn() -> AnnotatedString),
            "type.trait" => Some(trait_syntax as fn() -> AnnotatedString),
            _ => None,
        }
    }
}

fn def_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("type.def")
                .plain(" ")
                .global("@name")
                .punct("<T: type, N: index>")
                .plain(" = ")
                .ty("type")
        })
        .plain("\n  the parameters are optional; the body may use them and apply @name itself")
        .build()
}

fn trait_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("type.trait")
                .plain(" ")
                .global("@name")
                .plain(" = ")
                .ty("trait")
                .punct(", ...")
        })
        .plain("\n  the union of the listed traits; `integer`, `float`, `number` and `type` are built in")
        .build()
}
