use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::parser::{
    op::{IrCstParser, ParseContext},
    state::Parser,
};

use super::ArithDialect;

impl IrCstParser for ArithDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp | ParseContext::ModuleOp => {
                let name = p.op_name().to_owned();
                p.parse_generic_op(&name, e);
                true
            }
            _ => false,
        }
    }
}
