//! `memref` syntax.

use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::Tok::*,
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
        if let Some(done) = super::extras::parse(p, name) {
            return done;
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
                p.opt_attr_dict();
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
            // memref.leak %b : memref<…>
            "memref.leak" => {
                p.value_use();
                p.colon_type();
            }
            // memref.field %s, name : memref<struct<…>> to memref<T>
            "memref.field" => {
                p.value_use();
                p.expect(Comma);
                let field = p.start();
                if !p.eat(IntLiteral) {
                    p.expect(Identifier);
                }
                field.complete(p, NodeKind::Name);
                cast_sign(p);
            }
            // memref.subview %m[offsets][sizes][strides] : S to D; an entry is a value or an integer
            "memref.subview" => {
                p.value_use();
                crate::parser::dialects::shaped::parse_slice_lists(p);
                cast_sign(p);
            }
            // memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32
            "memref.atomic_rmw" => {
                p.expect(Identifier);
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.opt_attr_dict();
                p.colon_type();
            }
            // memref.realloc %m(%size) {attrs} : memref<?xf32> to memref<?xf32>
            "memref.realloc" => {
                p.value_use();
                if p.at(LParen) {
                    p.operands_in(LParen, RParen);
                }
                p.opt_attr_dict();
                cast_sign(p);
            }
            // memref.global @name {attrs} : memref<2xf32> [= dense<[1.0, 2.0]> : tensor<2xf32>]
            "memref.global" => {
                p.symbol_ref();
                p.opt_attr_dict();
                p.colon_type();
                if p.eat(Eq) {
                    let init = p.start();
                    p.attr_value();
                    init.complete(p, NodeKind::ExprList);
                }
            }
            // memref.get_global @name : memref<2xf32>
            "memref.get_global" => {
                p.symbol_ref();
                p.colon_type();
            }
            // memref.collapse_shape %m [[0, 1], [2]] : S into D
            "memref.collapse_shape" => {
                p.value_use();
                parse_reassociation(p);
                crate::parser::dialects::shaped::parse_type_pair(p, "into");
            }
            // memref.expand_shape %m [[0, 1], [2]] [2, %n, 4] : S into D
            "memref.expand_shape" => {
                p.value_use();
                parse_reassociation(p);
                parse_flat_list(p);
                crate::parser::dialects::shaped::parse_type_pair(p, "into");
            }
            // memref.transpose %m [1, 0] : S to D
            "memref.transpose" => {
                p.value_use();
                parse_flat_list(p);
                cast_sign(p);
            }
            // memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>
            "memref.reshape" => {
                p.value_use();
                p.operands_in(LParen, RParen);
                p.colon_type();
            }
            // memref.reinterpret_cast %src to offset: [0], sizes: [10, %n], strides: [%n, 1] : S to D
            "memref.reinterpret_cast" => {
                p.value_use();
                p.expect_kw("to");
                for (i, word) in ["offset", "sizes", "strides"].into_iter().enumerate() {
                    if i != 0 {
                        p.expect(Comma);
                    }
                    p.expect_kw(word);
                    p.expect(Colon);
                    parse_flat_list(p);
                }
                cast_sign(p);
            }
            // memref.view %src[%byte_shift][%size, …] : S to D
            "memref.view" => {
                p.value_use();
                parse_flat_list(p);
                parse_flat_list(p);
                cast_sign(p);
            }
            // memref.from_ptr %ptr, %len : memref<?xT>
            "memref.from_ptr" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.colon_type();
            }
            // memref.as_ptr %m : memref<?xT>
            "memref.as_ptr" => {
                p.value_use();
                p.colon_type();
            }
            // memref.assume_alignment %m, 16 : memref<…>
            "memref.assume_alignment" => {
                p.value_use();
                p.expect(Comma);
                let alignment = p.start();
                p.attr_value_untyped();
                alignment.complete(p, NodeKind::ExprList);
                p.colon_type();
            }
            // memref.prefetch %m[%i], read, locality<3>, data : memref<…>
            "memref.prefetch" => {
                p.value_use();
                p.operands_in(LBracket, RBracket);
                p.expect(Comma);
                p.expect(Identifier);
                p.expect(Comma);
                p.expect_kw("locality");
                p.expect(LAngle);
                p.expect(IntLiteral);
                p.expect(RAngle);
                p.expect(Comma);
                p.expect(Identifier);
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
                p.opt_attr_dict();
                cast_sign(p);
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }

    fn parse(
        &self,
        p: &mut Parser,
        name: &str,
        ctx: crate::parser::ir::dialect::dialect::ParseContext,
    ) -> CstParserResult {
        use crate::parser::ir::dialect::dialect::ParseContext;
        match (name, ctx) {
            (super::layout::NAME, ParseContext::AttrValue | ParseContext::AttrAlias) => {
                super::layout::parse(p)
            }
            _ => CstParserResult::Skip,
        }
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        match name {
            "memref.load" => Some(load_syntax),
            "memref.store" => Some(store_syntax),
            "memref.alloc" | "memref.alloca" => Some(alloc_syntax),
            "memref.from_ptr" => Some(from_ptr_syntax),
            "memref.as_ptr" => Some(as_ptr_syntax),
            _ => None,
        }
    }
}

/// `: S to D`
use crate::parser::dialects::shaped::{parse_flat_list, parse_reassociation};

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

fn from_ptr_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("memref.from_ptr")
                .plain(" ")
                .value("%ptr")
                .plain(", ")
                .value("%len")
                .plain(" : ")
                .ty("memref<?xT>")
        })
        .plain("\n  `%ptr` is `!llvm.ptr`, `%len` is `index`, result is a contiguous 1D `memref`")
        .build()
}

fn as_ptr_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| {
            s.keyword("memref.as_ptr")
                .plain(" ")
                .value("%m")
                .plain(" : ")
                .ty("memref<…>")
        })
        .plain("\n  returns the aligned base pointer as `!llvm.ptr`")
        .build()
}
