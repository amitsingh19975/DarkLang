//! `arith` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::Tok::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::{
    ArithDialect,
    ops::{Cast, OpClass, classify},
};
use crate::parser::declarative::Declarative;

impl IrCstParser for ArithDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if let Some(spec) = self.spec(name) {
            return crate::parser::declarative::parse(p, spec);
        }
        let Some(class) = classify(name) else {
            return CstParserResult::Skip;
        };
        match class {
            // arith.constant 42 : i32     arith.constant dense<[1]> : tensor<1xi32>
            OpClass::Constant => {
                p.opt_attr_dict();
                p.attr_value();
            }
            // described declaratively (see specs.rs)
            OpClass::IntBinary | OpClass::FloatBinary | OpClass::FloatUnary => {}
            // arith.select %c, %a, %b {attrs} : i32
            OpClass::Select => {
                p.operands();
                p.opt_attr_dict();
                p.colon_type();
            }
            // arith.cmpi slt, %a, %b : i32
            OpClass::CmpI | OpClass::CmpF => {
                // (two of the float predicates are spelled as the literals are)
                if matches!(classify(name), Some(OpClass::CmpF)) && (p.at(TrueLiteral) || p.at(FalseLiteral)) {
                    p.bump_any();
                } else {
                    p.expect(Identifier);
                }
                p.expect(Comma);
                p.operands();
                p.opt_attr_dict();
                p.colon_type();
            }
            // arith.extsi %a : i32 to i64
            OpClass::Cast(Cast::ExtInt)
            | OpClass::Cast(Cast::TruncInt)
            | OpClass::Cast(Cast::ExtFloat)
            | OpClass::Cast(Cast::TruncFloat)
            | OpClass::Cast(Cast::IntToFloat)
            | OpClass::Cast(Cast::FloatToInt)
            | OpClass::Cast(Cast::IndexCast)
            | OpClass::Cast(Cast::Bitcast) => {
                p.operands();
                p.opt_attr_dict();
                let m = p.start();
                if p.expect(Colon) {
                    p.ty();
                    p.expect_kw("to");
                    p.ty();
                }
                m.complete(p, NodeKind::CastTypeSig);
            }
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match classify(name)? {
            OpClass::Constant => Some(constant_syntax),
            OpClass::CmpI | OpClass::CmpF => Some(cmp_syntax),
            OpClass::Cast(_) => Some(cast_syntax),
            _ => Some(binary_syntax),
        }
    }
}

fn constant_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("arith.constant")
                .plain(" ")
                .attr("value")
                .plain(" : ")
                .ty("type")
        })
        .plain("\n  e.g. arith.constant 42 : i32")
        .build()
}

fn binary_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("arith.<op>")
                .plain(" ")
                .value("%a")
                .plain(", ")
                .value("%b")
                .plain(" : ")
                .ty("type")
        })
        .build()
}

fn cmp_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("arith.cmpi")
                .plain(" ")
                .keyword("predicate")
                .plain(", ")
                .value("%a")
                .plain(", ")
                .value("%b")
                .plain(" : ")
                .ty("type")
        })
        .build()
}

fn cast_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("arith.<cast>")
                .plain(" ")
                .value("%a")
                .plain(" : ")
                .ty("from")
                .plain(" to ")
                .ty("to")
        })
        .build()
}
