//! `ptr` syntax.

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
};

use super::PtrDialect;

impl IrCstParser for PtrDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            // ptr.null
            "ptr.null" => {}
            // ptr.load %p : T
            "ptr.load" => {
                p.value_use();
                p.opt_attr_dict();
                p.colon_type();
            }
            // ptr.store %v, %p : T        ptr.offset %p, %n : T
            "ptr.store" | "ptr.offset" => {
                p.value_use();
                p.expect(Comma);
                p.value_use();
                p.opt_attr_dict();
                p.colon_type();
            }
            // ptr.alloca [%n] : T
            "ptr.alloca" | "ptr.alloc" => {
                p.operands();
                p.opt_attr_dict();
                p.colon_type();
            }
            // ptr.free %p
            "ptr.free" => {
                p.value_use();
            }
            // ptr.to_int %p : ptr to i64      ptr.from_int %i : i64 to ptr
            "ptr.to_int" | "ptr.from_int" => {
                p.value_use();
                p.opt_attr_dict();
                let m = p.start();
                if p.expect(Colon) {
                    p.ty();
                    p.expect_kw("to");
                    p.ty();
                }
                m.complete(p, NodeKind::CastTypeSig);
            }
            // ptr.from_memref %m : memref<…> to ptr      ptr.to_memref %p, %n : ptr to memref<?xT>
            "ptr.from_memref" | "ptr.to_memref" => {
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
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }
}
