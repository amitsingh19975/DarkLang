//! `func` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::FuncDialect;

impl IrCstParser for FuncDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // func.func [visibility] @name(%a: i32, ...) [-> types] [attributes {…}] [{ body }]
            // func.func [visibility] @name(i32, ...) [-> types]        (a declaration)
            "func.func" => {
                p.visibility();
                p.symbol_ref();
                // `<T: integer, N: index>`
                if p.at(LAngle) {
                    p.generic_header();
                }
                params(p);
                p.opt_result_types();
                // `where M = tensor<4xT>`
                if p.at(Identifier) && p.cur_text() == "where" {
                    where_clause(p);
                }
                p.opt_attributes();
                if p.at(LBrace) {
                    p.region();
                }
            }
            // %r = func.call @f(%a, %b) : (i32, i32) -> i32
            "func.call" => {
                p.symbol_ref();
                // `@f<i32, 16>`: the generic arguments
                if p.at(LAngle) {
                    p.generic_args();
                }
                p.operands_in(LParen, RParen);
                p.opt_attr_dict();
                p.colon_type();
            }
            // %f = func.constant @add : (i32, i32) -> i32
            "func.constant" => {
                p.symbol_ref();
                p.colon_type();
            }
            // %r = func.call_indirect %f(%a, %b) : (i32, i32) -> i32
            "func.call_indirect" => {
                p.value_use();
                p.operands_in(LParen, RParen);
                p.opt_attr_dict();
                p.colon_type();
            }
            // %c = func.closure @body(%a, %b) : (index) -> i64
            "func.closure" => {
                p.symbol_ref();
                p.operands_in(LParen, RParen);
                p.colon_type();
            }
            // %r = func.call_closure %c(%i) : (index) -> i64
            "func.call_closure" => {
                p.value_use();
                p.operands_in(LParen, RParen);
                p.colon_type();
            }
            // func.return [%a, %b : i32, i64]
            "func.return" => {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "func.func" => Some(func_syntax),
            "func.call" => Some(call_syntax),
            "func.return" => Some(return_syntax),
            _ => None,
        }
    }
}

/// `(%a: i32, %b: f32 {attrs})` for a definition, `(i32, f32)` for a declaration.
fn params(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            let item = p.start();
            if p.at(Percentage) {
                p.value_def();
                if p.expect(Colon) {
                    p.ty();
                }
                if p.at(LBrace) {
                    p.attr_dict();
                }
            } else {
                p.ty();
                // `(memref<?xi32> {own})`: a declaration's parameter has its attributes too
                if p.at(LBrace) {
                    p.attr_dict();
                }
            }
            item.complete(p, NodeKind::ParamItem);
        });
    }
    m.complete(p, NodeKind::ParamList);
}

/// `where M = tensor<4xT>, N = ...`
fn where_clause(p: &mut Parser) {
    let m = p.start();
    p.bump_any();
    loop {
        let b = p.start();
        let n = p.start();
        p.expect(Identifier);
        n.complete(p, NodeKind::Name);
        if p.expect(Eq) {
            p.ty();
        }
        b.complete(p, NodeKind::WhereBinding);
        if !p.eat(Comma) {
            break;
        }
    }
    m.complete(p, NodeKind::WhereClause);
}

fn func_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("func.func")
                .plain(" ")
                .global("@name")
                .punct("<T: integer>")
                .punct("(")
                .value("%arg")
                .plain(": ")
                .ty("type")
                .punct(", ...)")
                .plain(" -> ")
                .ty("type")
                .plain(" { ... }")
        })
        .plain("\n  a declaration has no body and no parameter names: func.func private @f(i32) -> i32")
        .build()
}

fn call_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("func.call")
                .plain(" ")
                .global("@callee")
                .punct("(")
                .value("%a")
                .punct(", ...)")
                .plain(" : ")
                .ty("(types) -> types")
        })
        .build()
}

fn return_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("func.return")
                .plain(" ")
                .value("%a")
                .plain(", ... : ")
                .ty("types")
        })
        .build()
}
