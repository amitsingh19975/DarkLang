//! `memref` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::MemrefDialect;

impl IrCstParser for MemrefDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if let Some(spec) = super::specs::find(name) {
            return crate::parser::declarative::parse(p, spec);
        }
        match name {
            // memref.alloc(%dyn…) : memref<…>
            "memref.alloc" | "memref.alloca" => {
                p.operands_in(LParen, RParen);
                p.opt_attr_dict();
                p.colon_type();
            }
            // memref.dealloc %m : memref<…>
            "memref.dealloc" => {
                p.value_use();
                p.colon_type();
            }
            // memref.load %m[%i, %j] : memref<…>
            "memref.load" => {
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // memref.store %v, %m[%i, %j] : memref<…>
            "memref.store" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // memref.dim %m, %idx : memref<…>
            "memref.dim" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.colon_type();
            }
            // memref.cast %m : S to D
            "memref.cast" => {
                p.value_use();
                cast_sign(p);
            }
            // memref.copy %src, %dst : S to D
            "memref.copy" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                cast_sign(p);
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "memref.load" => Some(load_syntax),
            "memref.store" => Some(store_syntax),
            "memref.alloc" | "memref.alloca" => Some(alloc_syntax),
            _ => None,
        }
    }
}

/// `: S to D`
fn cast_sign(p: &mut Parser) {
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        p.expect_kw("to");
        p.ty();
    }
    m.complete(p, NodeKind::CastTypeSig);
}

fn load_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("memref.load")
                .plain(" ")
                .value("%m")
                .punct("[")
                .value("%i")
                .punct(", ...]")
                .plain(" : ")
                .ty("memref<…>")
        })
        .plain("\n  one index per dimension")
        .build()
}

fn store_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("memref.store")
                .plain(" ")
                .value("%v")
                .plain(", ")
                .value("%m")
                .punct("[")
                .value("%i")
                .punct(", ...]")
                .plain(" : ")
                .ty("memref<…>")
        })
        .build()
}

fn alloc_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("memref.alloc")
                .punct("(")
                .value("%size")
                .punct(", ...)")
                .plain(" : ")
                .ty("memref<…>")
        })
        .plain("\n  one size per `?` dimension")
        .build()
}
