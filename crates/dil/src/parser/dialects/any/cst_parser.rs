//! `any` syntax: `any.make %x : i32 to any`.

use crate::parser::cst::{
    dialect::{CstParserResult, IrCstParser},
    node::NodeKind,
    parser::Parser,
};
use crate::lexer::tokens::IrTokenKind::Colon;

use super::AnyDialect;

impl IrCstParser for AnyDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if !matches!(name, "any.make" | "any.is" | "any.extract") {
            return CstParserResult::Skip;
        }
        p.operands();
        p.opt_attr_dict();
        let m = p.start();
        if p.expect(Colon) {
            p.ty();
            p.expect_kw("to");
            p.ty();
        }
        m.complete(p, NodeKind::CastTypeSig);
        CstParserResult::Success
    }
}
