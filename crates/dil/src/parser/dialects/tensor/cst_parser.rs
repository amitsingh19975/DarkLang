//! `tensor` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::TensorDialect;

impl IrCstParser for TensorDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // tensor.empty(%dyn…) : tensor<…>
            "tensor.empty" => {
                p.operands_in(LParen, RParen);
                p.opt_attr_dict();
                p.colon_type();
            }
            // tensor.extract %t[%i, %j] : tensor<…>
            "tensor.extract" => {
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // tensor.insert %v into %t[%i, %j] : tensor<…>
            "tensor.insert" => {
                p.value_use();
                p.expect_kw("into");
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // tensor.splat %v : tensor<…>
            "tensor.splat" => {
                p.value_use();
                p.colon_type();
            }
            // tensor.from_elements %a, %b : tensor<…>
            "tensor.from_elements" => {
                p.operands();
                p.colon_type();
            }
            // tensor.dim %t, %idx : tensor<…>
            "tensor.dim" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.colon_type();
            }
            // tensor.cast %t : S to D
            "tensor.cast" => {
                p.value_use();
                let m = p.start();
                if p.expect(Colon) {
                    p.ty();
                    p.expect_kw("to");
                    p.ty();
                }
                m.complete(p, NodeKind::CastTypeSig);
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "tensor.extract" => Some(extract_syntax),
            "tensor.insert" => Some(insert_syntax),
            _ => None,
        }
    }
}

fn extract_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("tensor.extract")
                .plain(" ")
                .value("%t")
                .punct("[")
                .value("%i")
                .punct(", ...]")
                .plain(" : ")
                .ty("tensor<…>")
        })
        .build()
}

fn insert_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("tensor.insert")
                .plain(" ")
                .value("%v")
                .plain(" into ")
                .value("%t")
                .punct("[")
                .value("%i")
                .punct(", ...]")
                .plain(" : ")
                .ty("tensor<…>")
        })
        .build()
}
