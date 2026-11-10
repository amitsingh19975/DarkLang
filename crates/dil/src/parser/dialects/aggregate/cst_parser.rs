//! `struct` / `union` op syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::AggregateDialect;

/// A field name: a bare identifier in a `Name` node.
fn field(p: &mut Parser) {
    let n = p.start();
    if !p.eat(IntLiteral) {
        p.expect(Identifier);
    }
    n.complete(p, NodeKind::Name);
}

impl IrCstParser for AggregateDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if super::extra::is_extra(name) {
            return super::extra::parse(p, name);
        }
        match name {
            // struct.make %a, %b : struct<…>
            "struct.make" | "array.make" => {
                p.operands();
                p.opt_attr_dict();
                p.colon_type();
            }
            // struct.extract %p, x : struct<…>      union.extract %u, f : union<…>
            "struct.extract" | "union.extract" | "array.extract" => {
                p.value_use();
                p.expect(Comma);
                field(p);
                p.opt_attr_dict();
                p.colon_type();
            }
            // struct.insert %v into %p, x : struct<…>
            "struct.insert" | "array.insert" => {
                p.value_use();
                p.expect_kw("into");
                p.value_use();
                p.expect(Comma);
                field(p);
                p.opt_attr_dict();
                p.colon_type();
            }
            // union.make %v, f : union<…>
            "union.make" => {
                p.value_use();
                p.expect(Comma);
                field(p);
                p.opt_attr_dict();
                p.colon_type();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "struct.extract" => Some(extract_syntax),
            "struct.insert" => Some(insert_syntax),
            _ => None,
        }
    }
}

fn extract_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("struct.extract")
                .plain(" ")
                .value("%p")
                .punct(", ")
                .plain("field")
                .plain(" : ")
                .ty("struct<…>")
        })
        .build()
}

fn insert_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("struct.insert")
                .plain(" ")
                .value("%v")
                .plain(" into ")
                .value("%p")
                .punct(", ")
                .plain("field")
                .plain(" : ")
                .ty("struct<…>")
        })
        .build()
}
