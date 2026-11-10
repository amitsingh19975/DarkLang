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
            // scf.execute_region [-> types] { … }
            "scf.execute_region" => {
                p.opt_result_types();
                p.region();
                p.opt_attributes();
            }
            // scf.index_switch %i [-> types] case 2 { … } case 5 { … } default { … }
            "scf.index_switch" => {
                p.value_use();
                p.opt_result_types();
                while p.opt_keyword("case") {
                    let value = p.start();
                    p.attr_value_untyped();
                    value.complete(p, NodeKind::ParamItem);
                    p.region();
                }
                p.expect_kw("default");
                p.region();
                p.opt_attributes();
            }
            // scf.parallel (%i, %j) = (%l0, %l1) to (%u0, %u1) step (%s0, %s1) [init (%z) -> types] { … }
            "scf.parallel" => {
                names(p);
                p.expect(Eq);
                p.operands_in(LParen, RParen);
                p.expect_kw("to");
                p.operands_in(LParen, RParen);
                p.expect_kw("step");
                p.operands_in(LParen, RParen);
                if p.opt_keyword("init") {
                    p.operands_in(LParen, RParen);
                    p.opt_result_types();
                }
                p.region();
                p.opt_attributes();
            }
            // scf.forall (%i, %j) in (%n, %m) { … }     scf.forall (%i) = (%l) to (%u) step (%s) { … }
            "scf.forall" => {
                names(p);
                if p.opt_keyword("in") {
                    p.operands_in(LParen, RParen);
                } else {
                    p.expect(Eq);
                    p.operands_in(LParen, RParen);
                    p.expect_kw("to");
                    p.operands_in(LParen, RParen);
                    p.expect_kw("step");
                    p.operands_in(LParen, RParen);
                }
                // shared_outs(%o = %t) -> (tensor<…>): the tensors the iterations fill in
                if p.opt_keyword("shared_outs") {
                    bindings(p);
                    p.opt_result_types();
                }
                p.region();
                p.opt_attributes();
            }
            // scf.forall.in_parallel { tensor.parallel_insert_slice … }
            "scf.forall.in_parallel" => {
                p.region();
            }
            // scf.reduce(%x : f32, %y : i32) { ^bb0(%a: f32, %b: f32): … scf.reduce.return %c : f32 } { … }
            "scf.reduce" => {
                if p.expect(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        let item = p.start();
                        p.value_use();
                        p.expect(Colon);
                        p.ty();
                        item.complete(p, NodeKind::ParamItem);
                    });
                }
                while p.at(LBrace) {
                    p.region();
                }
            }
            // scf.yield [%a, %b : types]
            "scf.yield" | "scf.reduce.return" => {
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
            "scf.for" => Some(for_syntax),
            "scf.while" => Some(while_syntax),
            _ => None,
        }
    }
}

/// `(%i, %j)`: the induction variables of a `parallel` or `forall`.
fn names(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            p.value_def();
        });
    }
    m.complete(p, NodeKind::ParamList);
}

/// `(%a = %init, %b = %init2)`: a `ParamList` of `ParamItem(ValueDef = ValueUse)`.
pub(crate) fn bindings(p: &mut Parser) {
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
