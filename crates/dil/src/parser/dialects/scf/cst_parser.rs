//! `scf` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::ScfDialect;

impl IrCstParser for ScfDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // scf.if %c [-> types] { … } [else { … }]
            "scf.if" => {
                p.value_use();
                p.opt_result_types();
                p.region();
                if p.opt_keyword("else") {
                    p.region();
                }
                p.opt_attributes();
            }
            // scf.for %i = %lb to %ub step %s [: type] [iter_args(%a = %init, …) -> types] { … }
            "scf.for" => {
                p.value_def();
                p.expect(Eq);
                p.value_use();
                p.expect_kw("to");
                p.value_use();
                p.expect_kw("step");
                p.value_use();
                if p.at(Colon) {
                    p.colon_type();
                }
                if p.opt_keyword("iter_args") {
                    bindings(p);
                    p.opt_result_types();
                }
                p.region();
                p.opt_attributes();
            }
            // scf.while (%a = %x, …) : (types) -> types { before } do { after }
            "scf.while" => {
                bindings(p);
                p.colon_type();
                p.region();
                p.expect_kw("do");
                p.region();
                p.opt_attributes();
            }
            // scf.condition(%c) %a, %b : types
            "scf.condition" => {
                if p.expect(LParen) {
                    p.value_use();
                    p.expect(RParen);
                }
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            // scf.yield [%a, %b : types]
            "scf.yield" => {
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
            "scf.if" => Some(if_syntax),
            "scf.for" => Some(for_syntax),
            "scf.while" => Some(while_syntax),
            _ => None,
        }
    }
}

/// `(%a = %init, %b = %init2)`: a `ParamList` of `ParamItem(ValueDef = ValueUse)`.
fn bindings(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            let item = p.start();
            p.value_def();
            if p.expect(Eq) {
                p.value_use();
            }
            item.complete(p, NodeKind::ParamItem);
        });
    }
    m.complete(p, NodeKind::ParamList);
}

fn if_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("scf.if")
                .plain(" ")
                .value("%cond")
                .plain(" -> ")
                .ty("types")
                .plain(" { … } ")
                .keyword("else")
                .plain(" { … }")
        })
        .plain("\n  results and the else region are optional together")
        .build()
}

fn for_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("scf.for")
                .plain(" ")
                .value("%i")
                .plain(" = ")
                .value("%lb")
                .plain(" to ")
                .value("%ub")
                .plain(" step ")
                .value("%step")
                .plain(" iter_args(")
                .value("%acc")
                .plain(" = ")
                .value("%init")
                .plain(") -> ")
                .ty("types")
                .plain(" { … }")
        })
        .build()
}

fn while_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("scf.while")
                .plain(" (")
                .value("%a")
                .plain(" = ")
                .value("%init")
                .plain(") : (types) -> types { … } ")
                .keyword("do")
                .plain(" { … }")
        })
        .build()
}
