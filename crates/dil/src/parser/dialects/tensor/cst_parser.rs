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
use crate::parser::dialects::shaped::{
    parse_flat_list, parse_reassociation, parse_slice_lists, parse_type_pair,
};

impl IrCstParser for TensorDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if let Some(done) = super::regions::parse(p, name) {
            return done;
        }
        if let Some(done) = super::more::parse(p, name) {
            return done;
        }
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
                // tensor.splat %v[%n] : tensor<?xf32>: one size for each `?`
                if p.at(LBracket) {
                    p.operands_in(LBracket, RBracket);
                }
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
            // tensor.rank %t : tensor<…>
            "tensor.rank" => {
                p.value_use();
                p.colon_type();
            }
            // tensor.extract_slice %t[offsets][sizes][strides] : S to D
            "tensor.extract_slice" => {
                p.value_use();
                parse_slice_lists(p);
                parse_type_pair(p, "to");
            }
            // tensor.insert_slice %src into %dst[offsets][sizes][strides] : S into D
            "tensor.insert_slice" | "tensor.parallel_insert_slice" => {
                p.value_use();
                p.expect_kw("into");
                p.value_use();
                parse_slice_lists(p);
                parse_type_pair(p, "into");
            }
            // tensor.concat dim(0) %a, %b : (A, B) -> R
            "tensor.concat" => {
                p.expect_kw("dim");
                let list = p.start();
                if p.expect(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        p.attr_value_untyped();
                    });
                }
                list.complete(p, NodeKind::ExprList);
                p.operands();
                p.colon_type();
            }
            // tensor.collapse_shape %t [[0, 1], [2]] : S into D
            "tensor.collapse_shape" => {
                p.value_use();
                parse_reassociation(p);
                parse_type_pair(p, "into");
            }
            // tensor.expand_shape %t [[0, 1], [2]] [2, %n, 4] : S into D
            "tensor.expand_shape" => {
                p.value_use();
                parse_reassociation(p);
                // (MLIR writes the sizes after `output_shape`; the older form without it is read too)
                p.opt_keyword("output_shape");
                parse_flat_list(p);
                parse_type_pair(p, "into");
            }
            // tensor.reshape %t(%shape) : (tensor<…>, tensor<Nxindex>) -> tensor<…>
            "tensor.reshape" => {
                p.value_use();
                p.operands_in(LParen, RParen);
                p.colon_type();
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
